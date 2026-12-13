"""Measure BF16 batch replay and decoder session swaps on pinned FLEURS speech."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import onnxruntime as ort
from fleurs_eval import MANIFEST, fetch_audio

from fast_omniasr.llm import OmniASRLLM

REPO = "EmreAkgul/omniASR-LLM-300M-v2-ONNX"
REVISION = "733a90f4b083ddc45a80235fba9491897e51f292"


def measure(model, groups, *, batched):
    model.onnx.batched = batched
    # Warm up both paths with the same first batch. Capture only the measured pass.
    waveforms, language = groups[0]
    with patch.object(model, "_use_batched_decoder", return_value=batched):
        model.transcribe_batch(waveforms, lang=language)
    loads, replays, results = [], [], []
    initialize = model.onnx._initialize_unified
    decode = model._decode_onnx_context

    def track_session(*, batch_request=False):
        backend = model.onnx
        before = backend._using_batched if backend.decoder is not None else None
        start = time.perf_counter()
        initialize(batch_request=batch_request)
        seconds = time.perf_counter() - start
        if before != backend._using_batched:
            loads.append({"batched": backend._using_batched, "swap": before is not None,
                          "seconds": seconds})

    def track_decode(*args, **kwargs):
        start = time.perf_counter()
        result = decode(*args, **kwargs)
        if batched:
            replays.append(time.perf_counter() - start)
        return result

    with (patch.object(model, "_use_batched_decoder", return_value=batched),
          patch.object(model.onnx, "_initialize_unified", track_session),
          patch.object(model, "_decode_onnx_context", track_decode)):
        start = time.perf_counter()
        for clips, lang in groups:
            results.extend(model.transcribe_batch(clips, lang=lang))
        elapsed = time.perf_counter() - start
    return results, {
        "clips": len(results), "seconds": elapsed, "clips_per_second": len(results) / elapsed,
        "replayed_clips": len(replays), "replay_seconds_including_swaps": sum(replays),
        "decoder_loads": loads,
        "swap_seconds": sum(load["seconds"] for load in loads if load["swap"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--languages", nargs="+", default=["en_us", "tr_tr", "ckb_iq"])
    parser.add_argument("--per-language", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if min(args.per_language, args.batch_size) < 1 or any(
            lang not in manifest["languages"] for lang in args.languages):
        parser.error("Provide positive sample and batch sizes and languages from the FLEURS manifest")
    paths = fetch_audio(manifest, args.audio_dir, args.languages, args.per_language, args.cache_dir)
    groups = [
        (clips[start:start + args.batch_size], manifest["languages"][lang]["lang"])
        for lang, clips in paths.items()
        for start in range(0, len(clips), args.batch_size)
    ]

    def load():
        return OmniASRLLM.from_pretrained(REPO, revision=REVISION, device="cuda",
                                          precision="bf16", cache_dir=args.cache_dir)

    with load() as model:
        assert model.onnx.batched
        serial, serial_stats = measure(model, groups, batched=False)
    with load() as model:
        batch, batch_stats = measure(model, groups, batched=True)
    report = {
        "model": REPO, "revision": REVISION, "onnxruntime": ort.__version__,
        "fleurs_revision": manifest["revision"], "precision": "bf16",
        "batch_size": args.batch_size,
        "clips": {lang: [path.name for path in clips] for lang, clips in paths.items()},
        "serial": serial_stats, "batched": batch_stats,
        "token_and_stop_parity": [a == b for a, b in zip(serial, batch, strict=True)],
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
