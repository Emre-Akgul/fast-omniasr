"""Compare serial and batched long-form decoding on a single recording."""

import argparse
import json
import statistics
import time
from pathlib import Path

import onnxruntime as ort

from fast_omniasr.llm import OmniASRLLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--lang", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-length", type=float, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 2 or args.repeats < 1:
        parser.error("Use --batch-size >= 2 and --repeats >= 1")

    timings = {1: [], args.batch_size: []}
    options = {"lang": args.lang, "chunk_length": args.chunk_length,
               "max_new_tokens": args.max_new_tokens}
    with OmniASRLLM(args.directory, backend="onnx", device=args.device,
                    precision=args.precision) as model:
        if not model.onnx.batched:
            parser.error("The bundle must contain a batched decoder")
        for i in range(args.repeats):
            results = {}
            for size in ((1, args.batch_size) if i % 2 == 0 else (args.batch_size, 1)):
                start = time.perf_counter()
                results[size] = model.transcribe_long(args.audio, batch_size=size, **options)
                timings[size].append(time.perf_counter() - start)
            if results[1] != results[args.batch_size]:
                raise SystemExit("Serial and batched transcripts or chunk metadata differ")
        chunks = results[1].chunks
    serial, batch = (statistics.median(timings[key]) for key in (1, args.batch_size))
    print(json.dumps({
        "device": args.device, "precision": args.precision, "onnxruntime": ort.__version__,
        "audio": args.audio.name, "audio_seconds": chunks[-1].end if chunks else 0,
        "chunk_count": len(chunks), "batch_size": args.batch_size,
        "chunk_length": args.chunk_length, "max_new_tokens": args.max_new_tokens,
        "lang": args.lang, "seconds_by_batch_size": timings,
        "median_speedup": serial / batch, "result_parity": True,
    }, indent=2))


if __name__ == "__main__":
    main()
