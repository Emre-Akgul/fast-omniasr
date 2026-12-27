# fast-omniasr

Run [Meta’s Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) models from Python or the command line. Use **CTC** for a lightweight CPU or CUDA transcription workflow, or **LLM-ASR** for language-conditioned decoding with explicit control over generation.

[Quickstart](#quickstart) · [LLM-ASR models](#llm-asr-models) · [Long recordings and subtitles](#long-recordings-and-subtitles) · [Benchmarks](#benchmarks) · [Reference](docs/reference.md)

## Quickstart

Requires Python 3.10 or newer. Install the CPU ONNX runtime and Hub support, then transcribe a mono 16 kHz WAV:

```bash
python -m pip install "fast-omniasr[onnx,hub]"
fast-omniasr transcribe speech.wav --model EmreAkgul/omniASR-CTC-300M-v2-ONNX
```

In Python:

```python
from fast_omniasr import OmniASR

with OmniASR.from_pretrained("EmreAkgul/omniASR-CTC-300M-v2-ONNX") as model:
    print(model.transcribe("speech.wav").text)
```

The first call downloads the model. Later calls reuse the verified local cache. Pass `revision=` to pin a Hub commit and `local_files_only=True` to load a downloaded revision offline. [Cache management](docs/reference.md#usage)

The examples below describe the current repository. If your installed release lacks a feature, install from a checkout with `python -m pip install ".[onnx,hub,media]"`.

## Choose a model and runtime

| Goal | Start with |
| --- | --- |
| Transcribe on CPU | [CTC 300M v2](https://huggingface.co/EmreAkgul/omniASR-CTC-300M-v2-ONNX) with ONNX Runtime |
| Reduce CPU time and memory | CTC with `precision="int8"`. [Eight published checkpoints and parity reports](benchmarks/quantization/README.md#published-cpu-int8) |
| Use ONNX Runtime on CUDA | Install `fast-omniasr[cuda,hub]` in a separate environment and pass `device="cuda"`. [Precision options](docs/reference.md#precision-fp32-fp16-bf16-int8) |
| Build a TensorRT engine for CTC | Install `fast-omniasr[tensorrt,hub]` and TensorRT, then choose an explicit engine precision. [TensorRT setup and export](docs/reference.md#export-and-engine-building) |

Both model families have published 300M, 1B, 3B and 7B checkpoints in original and v2 variants. [CTC model links](docs/reference.md#license) · [LLM model links](docs/reference.md#llm-asr-models)

## LLM-ASR models

Pass a language code when you know the recording’s language. The LLM result includes a `stop_reason` so you can distinguish normal completion from a token limit.

```python
from fast_omniasr.llm import OmniASRLLM

with OmniASRLLM.from_pretrained("EmreAkgul/omniASR-LLM-300M-v2-ONNX") as model:
    result = model.transcribe("speech.wav", lang="eng_Latn")
    print(result.text)
```

Use `fast-omniasr languages --model EmreAkgul/omniASR-LLM-300M-v2-ONNX` to list the language codes. [LLM reference](docs/reference.md#llm-asr-models) · [Decoding safeguards](docs/reference.md#llm-decoding-safeguards)

## Long recordings and subtitles

Install `fast-omniasr[onnx,hub,media]` to open formats such as MP4, M4A and WebM and resample audio automatically. For a meeting, use `--long` to split it into chunks and `--vad` to cut at speech boundaries and skip non-speech intervals:

```bash
fast-omniasr transcribe meeting.mp4 \
  --model EmreAkgul/omniASR-CTC-300M-v2-ONNX \
  --long --vad --word-timestamps --output-format srt > meeting.srt
```

Use `--output-format vtt` for WebVTT or `--json` for structured results. Add `--output-dir` to write one subtitle file per input. In Python, use `transcribe_long(..., vad_filter=True)` to get the transcript and timed chunks.

For batch jobs, `--batch-size` controls clips or long-form chunks. Supported greedy LLM ONNX bundles can decode groups together. Published CTC bundles process clips one at a time. CTC batching requires a [local batch export](docs/reference.md#export-and-engine-building). [Long-audio guidance](docs/long-audio.md) · [Timestamps](docs/timestamps.md)

## Benchmarks

These are selected results on the same ten-minute English FLEURS recording with the 300M v2 checkpoints. Time is the transcription pass. The full report separates model loading and includes peak memory and model revisions.

| Model | Runtime | Device and precision | Batch | Time | WER |
| --- | --- | --- | ---: | ---: | ---: |
| CTC | upstream | CPU FP32 | 1 | 38.35 s | 21.41% |
| CTC | fast-omniasr | CPU FP32 | 1 | 22.58 s | 21.41% |
| CTC | fast-omniasr | CPU INT8 | 1 | 11.47 s | 21.56% |
| LLM | fast-omniasr | CPU FP32 | 1 | 750.00 s | 10.62% |
| LLM | fast-omniasr | CPU FP32 | 4 | 660.61 s | 10.62% |
| LLM | fast-omniasr | CUDA FP16 | 4 | 24.46 s | 10.62% |
| LLM | upstream | CUDA FP16 | 4 | 13.04 s | 10.62% |

[Reproduce the benchmark](benchmarks/README.md#ten-minute-transcription-comparison) · [Full 56-case JSON](benchmarks/long_form.json) · [TensorRT results](docs/reference.md#performance-and-accuracy)

## Documentation

- [Runtime and export reference](docs/reference.md) covers precision, offline loading, batching, and model export.
- [CTC hotwords and language models](docs/reference.md#beam-search-language-models-and-hotwords-ctc) covers beam search and KenLM.
- [Server example](examples/server) shows a Docker deployment with a preloaded model.
- [Contributing](CONTRIBUTING.md) covers development, testing, and release workflows.

The code is [MIT-licensed](LICENSE). Model assets are distributed separately under the licenses listed in their model cards. [Model license details](docs/reference.md#license)
