"""Generate a long-recording comparison of fast-omniasr and upstream omnilingual-asr.

    python benchmarks/benchmark_long.py --output benchmarks/long_form.json \
        --include-int8 --ctc-revision dcb9aa89cc142268b8de41dd04b8b5a12a55ad4e \
        --build-ctc-batch-export --threads 8

Use --devices cpu on a CPU-only machine. The default matrix uses the published
300M v2 checkpoints, FLEURS test audio, and batches of 1 and 4 chunks. Each row
runs in a fresh process to isolate memory. Use --include-int8 after its graph
has been published, together with the matching --ctc-revision.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from itertools import cycle
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import model_files, peak_rss_mib, sha256, versions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from evaluate_precisions import GpuMemorySampler
from fleurs_eval import MANIFEST, fetch_audio, score

SAMPLE_RATE = 16000
CHUNK_SECONDS = 20
REPOS = {
    "ctc": "EmreAkgul/omniASR-CTC-300M-v2-ONNX",
    "llm": "EmreAkgul/omniASR-LLM-300M-v2-ONNX",
}
REVISIONS = {
    "ctc": "6c1096d65763f1d268a7ed61fe8874596f0a4eb8",
    "llm": "733a90f4b083ddc45a80235fba9491897e51f292",
}


def prepare_recording(args):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    english = manifest["languages"]["en_us"]
    paths = fetch_audio(manifest, args.fleurs_audio_dir or args.work_dir / "fleurs", ["en_us"],
                        len(english["utterances"]), args.work_dir / "cache")["en_us"]
    chunks = []
    for path in paths:
        audio, rate = sf.read(path, dtype="float32")
        length = CHUNK_SECONDS * SAMPLE_RATE
        if rate != SAMPLE_RATE or audio.ndim != 1 or len(audio) > length:
            raise ValueError(f"{path.name} must be mono 16 kHz and at most {CHUNK_SECONDS} seconds")
        chunks.append(np.pad(audio, (0, length - len(audio))))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    path = args.work_dir / "fleurs-english-long.wav"
    references, clip_ids = [], []
    digest = hashlib.sha256()
    with sf.SoundFile(path, "w", samplerate=SAMPLE_RATE, channels=1, subtype="FLOAT") as output:
        for audio, utterance in cycle(zip(chunks, english["utterances"], strict=True)):
            output.write(audio)
            digest.update(audio.astype("<f4", copy=False).tobytes())
            references.append(utterance["reference"])
            clip_ids.append(utterance["file_name"])
            if len(references) * CHUNK_SECONDS >= args.seconds:
                break
    return {
        "dataset": manifest["dataset"], "dataset_revision": manifest["revision"],
        "split": manifest["split"], "language": english["lang"],
        "waveform_sha256": digest.hexdigest(), "sample_rate": SAMPLE_RATE,
        "seconds": len(references) * CHUNK_SECONDS,
        "chunk_seconds": CHUNK_SECONDS, "clips": clip_ids, "references": references,
    }, path


def configurations(args):
    for engine in args.engines:
        for kind in args.models:
            for device in args.devices:
                for precision in args.precisions:
                    if ((device == "cpu" and precision == "bf16" and engine == "fast-omniasr")
                            or (device == "cpu" and precision == "fp16" and engine == "upstream")):
                        continue  # backend lacks required CPU kernels for these modes
                    for batch in args.batch_sizes:
                        yield engine, kind, device, precision, batch, "published"
                        if args.ctc_batch_export and engine == "fast-omniasr" and kind == "ctc":
                            yield engine, kind, device, precision, batch, "batch-export"
                if args.include_int8 and (engine, kind, device) == ("fast-omniasr", "ctc", "cpu"):
                    for batch in args.batch_sizes:
                        yield engine, kind, device, "int8", batch, "published"


def build_ctc_batch_export(args):
    bundle = args.ctc_batch_export
    source = bundle / "model.onnx"
    if not source.is_file():
        subprocess.run([sys.executable, str(ROOT / "export_onnx.py"), "--batch",
                        "--model", "omniASR_CTC_300M_v2", "--output", str(source)], check=True)
    missing = [p for p in args.precisions if p != "fp32" and not (bundle / p / "model.onnx").is_file()]
    if missing:
        subprocess.run([sys.executable, str(ROOT / "tools" / "convert_precision.py"),
                        str(bundle), "--precision", *missing], check=True)


def package_versions():
    from importlib.metadata import PackageNotFoundError, version

    info = versions()
    for name in ("omnilingual-asr", "fairseq2", "torch"):
        try:
            info[name] = version(name)
        except PackageNotFoundError:
            pass
    return info


def run_case(args, spec, input_file, sample):
    from contextlib import nullcontext

    engine, kind, device, precision, batch, graph_kind = spec
    is_llm = kind == "llm"
    identity = {}
    memory = GpuMemorySampler() if device == "cuda" else nullcontext()
    with memory as sampler:
        load_start = time.perf_counter()
        if engine == "fast-omniasr":
            from fast_omniasr import OmniASR
            from fast_omniasr.llm import OmniASRLLM

            model_type = OmniASRLLM if is_llm else OmniASR
            revision = args.llm_revision if is_llm else args.ctc_revision
            load_options = {"device": device, "precision": precision, "threads": args.threads}
            if is_llm:
                load_options["low_memory"] = args.llm_low_memory
            if graph_kind == "batch-export":
                bundle = args.ctc_batch_export
                graph = (bundle if precision == "fp32" else bundle / precision) / "model.onnx"
                tokenizer = bundle / "tokenizer.model"
                model = OmniASR(graph, tokenizer, **load_options)
                identity = {"files_sha256": model_files(graph), "tokenizer_sha256": sha256(tokenizer)}
            else:
                model = model_type.from_pretrained(REPOS[kind], revision=revision,
                                                   cache_dir=args.model_cache, **load_options)
                identity = {"repo": REPOS[kind], "revision": model.snapshot.commit}
            batching_supported = (model._use_batched_decoder() if is_llm
                                  else model.backend.batched)
            decode = {"lang": sample["language"], "max_new_tokens": args.max_new_tokens} if is_llm else {}

            def transcribe():
                result = model.transcribe_long(input_file, batch_size=batch,
                                               chunk_length=CHUNK_SECONDS, **decode)
                reasons = [chunk.stop_reason for chunk in result.chunks] if is_llm else []
                return [chunk.text for chunk in result.chunks], reasons
        else:
            import torch
            from omnilingual_asr.models.inference.pipeline import (
                ASRInferencePipeline,
                Wav2Vec2LlamaBeamSearchConfig,
            )

            card = f"omniASR_{kind.upper()}_300M_v2"
            torch.set_num_threads(args.threads)
            dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
            # Greedy beam width and disabled compression stop to match the fast LLM settings.
            beam = Wav2Vec2LlamaBeamSearchConfig(nbest=1, compression_threshold=float("inf"))
            model = ASRInferencePipeline(card, device=device, dtype=dtype, beam_search_config=beam)
            identity = {"model_card": card}
            batching_supported = True

            def transcribe():
                audio, rate = sf.read(input_file, dtype="float32")
                width = CHUNK_SECONDS * rate
                chunks = [{"waveform": torch.from_numpy(audio[start:start + width]), "sample_rate": rate}
                          for start in range(0, len(audio), width)]
                languages = [sample["language"]] * len(chunks) if is_llm else None
                return model.transcribe(chunks, lang=languages, batch_size=batch), []
        load = time.perf_counter() - load_start
        times, first = [], None
        for _ in range(args.repeats):
            start = time.perf_counter()
            transcripts, stop_reasons = transcribe()
            if engine == "upstream" and device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            if first is None:
                first = (transcripts, stop_reasons)
            elif first != (transcripts, stop_reasons):
                raise RuntimeError("Transcript changed between timed runs")
    if len(transcripts) != len(sample["references"]):
        raise RuntimeError("Transcription produced the wrong number of chunks")
    accuracy = score(sample["references"], transcripts, "wer")
    seconds = statistics.median(times)
    return {
        "engine": engine, "model": kind, "device": device, "precision": precision,
        "batch_size": batch, "batching_supported": batching_supported, "identity": identity,
        "graph": graph_kind,
        "threads": args.threads, "wall_seconds": seconds, "runs_seconds": times,
        "load_seconds_including_download": load, "rtf": seconds / sample["seconds"],
        "peak_rss_mib": peak_rss_mib(), "peak_device_mib": sampler.peak if sampler else None,
        "wer_pct": accuracy["wer"], "cer_pct": accuracy["cer"], "transcripts": transcripts,
        "stop_reasons": stop_reasons, "versions": package_versions(),
        "low_memory": args.llm_low_memory if is_llm and engine == "fast-omniasr" else False,
    }


def render_table(report):
    lines = ["| Runtime | Model | Device | Precision | Batch | WER % | Time (s) | Peak RSS (MiB) | Peak device (MiB) |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["results"]:
        if "error" in row:
            continue
        batch = str(row["batch_size"])
        if not row["batching_supported"] and row["batch_size"] > 1:
            batch += " (serial)"
        rss = round(row["peak_rss_mib"]) if row["peak_rss_mib"] is not None else "—"
        device = round(row["peak_device_mib"]) if row["peak_device_mib"] is not None else "—"
        engine = row["engine"] + (" batch export" if row["graph"] == "batch-export" else "")
        lines.append(f"| {engine} | " + "{model} | {device} | {precision} | ".format(**row)
                     + f"{batch} | {row['wer_pct']:.2f} | {row['wall_seconds']:.2f} | "
                     + f"{rss} | {device} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(".cache/long-benchmark"))
    parser.add_argument("--fleurs-audio-dir", type=Path)
    parser.add_argument("--model-cache", type=Path)
    graph_options = parser.add_mutually_exclusive_group()
    graph_options.add_argument("--ctc-batch-export", type=Path,
                               help="also score a batch-enabled OmniASR CTC 300M v2 export")
    graph_options.add_argument("--build-ctc-batch-export", action="store_true",
                               help="export the batch-enabled CTC graph under the working directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ctc-revision", default=REVISIONS["ctc"])
    parser.add_argument("--llm-revision", default=REVISIONS["llm"])
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--engines", nargs="+", choices=("fast-omniasr", "upstream"),
                        default=["fast-omniasr", "upstream"])
    parser.add_argument("--models", nargs="+", choices=("ctc", "llm"), default=["ctc", "llm"])
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "fp16", "bf16"),
                        default=["fp32", "fp16", "bf16"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--include-int8", action="store_true")
    parser.add_argument("--llm-low-memory", action="store_true",
                        help="reload fast-omniasr LLM sessions in phases to reduce peak device memory")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--case", nargs=6, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.seconds, args.threads, args.repeats, args.max_new_tokens, *args.batch_sizes) < 1:
        parser.error("duration, threads, repetitions, token limit and batch sizes must be positive")

    # Keep model caches and inputs outside version control. Never record device product names.
    os.environ.setdefault("FAIRSEQ2_CACHE_DIR", str(args.work_dir.resolve() / "fairseq2"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.build_ctc_batch_export:
        args.ctc_batch_export = args.work_dir / "ctc-batch-export"
        if not args.case:
            build_ctc_batch_export(args)
    if args.case:
        sample_file = args.work_dir / "sample.json"
        sample = json.loads(sample_file.read_text(encoding="utf-8"))
        spec = (*args.case[:4], int(args.case[4]), args.case[5])
        row = run_case(args, spec, args.work_dir / "fleurs-english-long.wav", sample)
        (args.work_dir / "case.json").write_text(json.dumps(row), encoding="utf-8")
        return 0
    sample, _ = prepare_recording(args)
    (args.work_dir / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    report = {"format": 1, "sample": sample, "cpu_architecture": platform.machine(),
              "logical_cpu_count": os.cpu_count(), "max_new_tokens": args.max_new_tokens, "results": []}
    case_file = args.work_dir / "case.json"
    for index, spec in enumerate(configurations(args)):
        case_file.unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--case", *map(str, spec)]
        print("Running", *spec, file=sys.stderr, flush=True)
        run = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if run.returncode or not case_file.exists():
            log = args.work_dir / f"case-{index}.log"
            log.write_text(run.stderr, encoding="utf-8")
            print(f"Case failed. See {log}.", file=sys.stderr)
            row = dict(zip(("engine", "model", "device", "precision", "batch_size", "graph"),
                           spec, strict=True))
            error = run.stderr.lower()
            row["error"] = ("memory allocation failed" if any(s in error for s in
                            ("out of memory", "failed to allocate memory", "memoryerror"))
                            else f"benchmark process exited with status {run.returncode}")
        else:
            row = json.loads(case_file.read_text(encoding="utf-8"))
        report["results"].append(row)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        args.output.with_suffix(".md").write_text(render_table(report), encoding="utf-8")
    return int(any("error" in row for row in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
