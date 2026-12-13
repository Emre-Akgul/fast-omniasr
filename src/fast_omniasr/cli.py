"""The `fast-omniasr` command. Heavy dependencies load only in the commands that need them."""
import argparse
import html
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

# Failures a user can act on, reported as a message rather than a traceback.
EXPECTED_ERRORS = (ValueError, TypeError, RuntimeError, OSError, ImportError)
PACKAGES = ("numpy", "soundfile", "sentencepiece", "onnxruntime", "onnxruntime-gpu", "torch",
            "huggingface-hub", "soxr", "cuda-python")
CTC_ONLY = {"backend": "--backend", "word_timestamps": "--word-timestamps", "lm": "--lm",
            "lm_weight": "--lm-weight", "word_bonus": "--word-bonus", "hotword": "--hotword",
            "hotword_weight": "--hotword-weight",
            "hotword_max_suffix": "--hotword-max-suffix", "hotword_lang": "--hotword-lang",
            "lm_unit": "--lm-unit"}
# Beam-search options that only mean something together with another one.
NEEDS = {"lm_weight": "lm", "word_bonus": "lm", "hotword_weight": "hotword",
         "hotword_max_suffix": "hotword", "lm_unit": "lm"}
LLM_ONLY = {"lang": "--lang", "max_new_tokens": "--max-new-tokens",
            "repetition_penalty": "--repetition-penalty", "low_memory": "--low-memory"}


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _write_json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, default=str), flush=True)


def _given(args, option: str) -> bool:
    value = getattr(args, option, None)
    return value is not None and value is not False


def _check_kind(parser, args) -> None:
    """Refuse options the model kind would ignore."""
    options = CTC_ONLY if args.kind == "llm" else LLM_ONLY
    for option, flag in options.items():
        if _given(args, option):
            parser.error(f"{flag} doesn't apply to --kind {args.kind}")
    for option, needed in NEEDS.items():
        if _given(args, option) and not _given(args, needed):
            parser.error(f"{CTC_ONLY[option]} needs {CTC_ONLY[needed]}")
    if _given(args, "hotword_lang") and not (
            _given(args, "hotword") or getattr(args, "lm_unit", None) == "char"):
        parser.error("--hotword-lang needs --hotword or --lm-unit char")


def _load(args):
    options = {"revision": args.revision, "cache_dir": args.cache_dir,
               "local_files_only": args.local_files_only}
    for option in ("device", "device_index", "threads", "precision"):
        if getattr(args, option) is not None:
            options[option] = getattr(args, option)
    if args.kind == "llm":
        from .llm import OmniASRLLM

        return OmniASRLLM.from_pretrained(args.model, low_memory=args.low_memory, **options)
    from .model import OmniASR

    return OmniASR.from_pretrained(args.model, backend=args.backend or "onnx", **options)


def _request(args) -> tuple[bool, dict]:
    """Whether to use transcribe_long, and its keyword arguments."""
    request = {"convert_audio": args.convert_audio}
    if args.confidence:
        request["confidence"] = True
    if args.kind == "ctc":
        request["word_timestamps"] = args.word_timestamps
        decoder = _decoder(args)
        if decoder is not None:
            request["decoder"] = decoder
    else:
        for option in ("lang", "max_new_tokens", "repetition_penalty", "beam_size"):
            if getattr(args, option) is not None:
                request[option] = getattr(args, option)
    long = args.long or args.vad or args.chunk_length is not None
    if long:
        request["vad_filter"] = args.vad
        if args.chunk_length is not None:
            request["chunk_length"] = args.chunk_length
    return long, request


def _decoder(args):
    """A BeamSearchDecoder if any beam-search option was given, else None (greedy)."""
    if not any(_given(args, option) for option in ("beam_size", "lm", "hotword")):
        return None
    from .beam_search import BeamSearchDecoder, CharacterKenLM

    options = {option: getattr(args, option)
               for option in ("beam_size", "lm", "lm_weight", "word_bonus", "hotword_weight",
                              "hotword_max_suffix")
               if getattr(args, option) is not None}
    if args.lm_unit == "char":
        options["lm"] = CharacterKenLM(args.lm, lang=args.hotword_lang)
    return BeamSearchDecoder(hotwords=args.hotword or (), lang=args.hotword_lang, **options)


def _subtitle_time(seconds: float, separator: str) -> str:
    minutes, rest = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    whole, milliseconds = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{whole:02}{separator}{milliseconds:03}"


def _subtitles(result, output_format: str) -> str:
    separator = "," if output_format == "srt" else "."
    cues = []
    for chunk in result.chunks:
        text = " ".join(chunk.text.split())
        if not text:
            continue
        words = getattr(chunk, "words", ())
        start, end = (words[0].start, words[-1].end) if words else (chunk.start, chunk.end)
        start = max(0.0, start)
        end = max(start + 0.001, end)
        if output_format == "vtt":
            text = html.escape(text, quote=False)
        timecode = f"{_subtitle_time(start, separator)} --> {_subtitle_time(end, separator)}"
        index = f"{len(cues) + 1}\n" if output_format == "srt" else ""
        cues.append(f"{index}{timecode}\n{text}\n\n")
    return ("WEBVTT\n\n" if output_format == "vtt" else "") + "".join(cues)


def _render_result(path, result, output_format, label, confidence):
    if output_format == "json":
        fields = asdict(result, dict_factory=_unguarded_fields if confidence else _unscored_fields)
        return json.dumps({"path": path, **fields}, ensure_ascii=False, default=str) + "\n"
    if output_format in {"srt", "vtt"}:
        return _subtitles(result, output_format)
    text = f"{path}: {result.text}\n" if label else f"{result.text}\n"
    return text + "".join(f"{word.start:.2f}\t{word.end:.2f}\t{word.word}\n"
                          for word in getattr(result, "words", ()))


def _results(model, paths, long, request, batch_size):
    if long:
        if batch_size is not None:
            request = {**request, "batch_size": batch_size}
        transcribe = model.transcribe_long
    else:
        transcribe = model.transcribe
        if batch_size is not None and batch_size > 1 and request.get("beam_size", 1) == 1:
            batch_request = {key: value for key, value in request.items() if key != "beam_size"}
            for offset in range(0, len(paths), batch_size):
                group = paths[offset:offset + batch_size]
                if len(group) > 1:
                    try:
                        results = model.transcribe_batch(group, batch_size=batch_size, **batch_request)
                        paired = list(zip(group, results, strict=True))
                    except Exception:  # noqa: BLE001 -- isolate a bad input in the batch
                        yield from _results(model, group, False, request, None)
                    else:
                        for path, result in paired:
                            yield path, result, None
                else:
                    yield from _results(model, group, False, request, None)
            return
    for path in paths:
        try:
            result = transcribe(path, **request)
        except Exception as exc:  # noqa: BLE001 -- one bad file must not stop the rest
            yield path, None, exc
        else:
            yield path, result, None
def _unscored_fields(items):
    added = {"token_probabilities", "token_logprobs", "avg_logprob", "probability"}
    return _unguarded_fields((key, value) for key, value in items if key not in added)


def _unguarded_fields(items):
    return {key: value for key, value in items
            if key not in ("safeguards_triggered", "fallback_used") or value}




def _transcribe(args) -> int:
    output_format = args.output_format or ("json" if args.json else "text")
    if args.json and output_format != "json":
        raise ValueError("--json conflicts with this --output-format")
    subtitles = output_format in {"srt", "vtt"}
    if subtitles and len(args.audio) > 1 and args.output_dir is None:
        raise ValueError("Use --output-dir to write subtitles for multiple inputs")
    if args.batch_size is not None:
        from .options import check_batch_size

        check_batch_size(args.batch_size)
    long, request = _request(args)
    if subtitles and not long:
        long = True
        request["vad_filter"] = False
    failed = False
    written = set()
    output_dir = args.output_dir
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    with _load(args) as model:
        for path, result, error in _results(model, args.audio, long, request, args.batch_size):
            try:
                if error is not None:
                    raise error
                content = _render_result(path, result, output_format,
                                         output_dir is None and len(args.audio) > 1, args.confidence)
                if output_dir is None:
                    print(content, end="", flush=True)
                else:
                    suffix = "txt" if output_format == "text" else output_format
                    stem = Path(path).stem
                    destination = output_dir / f"{stem}.{suffix}"
                    number = 2
                    while destination in written:
                        destination = output_dir / f"{stem}-{number}.{suffix}"
                        number += 1
                    with destination.open("x", encoding="utf-8", newline="\n") as stream:
                        stream.write(content)
                    written.add(destination)
            except Exception as exc:  # noqa: BLE001 -- keep processing after a per-file error
                failed = True
                if output_format == "json" and output_dir is None:
                    _write_json({"path": path, "error": str(exc)})
                print(f"error: {path}: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def _inspect(args) -> int:
    model = _load(args)
    with model:
        info = {"kind": args.kind, **asdict(model.snapshot)}
        if args.kind == "ctc":
            session = getattr(model.backend, "session", None)
            info["backend"] = args.backend or "onnx"
            info["vocabulary_size"] = model.tokenizer.vocabulary_size
            info["providers"] = session.get_providers() if session is not None else []
        else:
            info["device"] = str(model.device)
            info["precision"] = args.precision or "fp32"
    if args.json:
        _write_json(info)
    else:
        for key, value in info.items():
            print(f"{key}: {value}")
    return 0


def _languages(args) -> int:
    from .llm.runtime import list_languages

    codes = list_languages(args.model, revision=args.revision, cache_dir=args.cache_dir,
                           local_files_only=args.local_files_only)
    if args.json:
        _write_json(codes)
    else:
        print("\n".join(codes))
    return 0


def _onnxruntime_providers() -> list[str] | None:
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    try:
        import onnxruntime
    except Exception:  # noqa: BLE001 -- a broken install is what this command reports
        return None
    return onnxruntime.get_available_providers()


def _tensorrt_available() -> bool:
    if importlib.util.find_spec("tensorrt") is None:
        return False
    try:
        import tensorrt  # noqa: F401
    except Exception:  # noqa: BLE001 -- it needs NVIDIA libraries that may be missing
        return False
    return True


def _diagnose(args) -> int:
    from .hub import _cache_root, list_cached

    bundles = list_cached(args.cache_dir)
    info = {
        "fast_omniasr": _version("fast-omniasr"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {package: _version(package) for package in PACKAGES},
        "onnxruntime_providers": _onnxruntime_providers(),
        "tensorrt_available": _tensorrt_available(),
        "cache_dir": str(_cache_root(args.cache_dir)),
        "cached_models": [asdict(bundle) for bundle in bundles],
    }
    if args.json:
        _write_json(info)
        return 0
    for key in ("fast_omniasr", "python", "platform", "onnxruntime_providers",
                "tensorrt_available", "cache_dir"):
        print(f"{key}: {info[key]}")
    for package, version in info["packages"].items():
        print(f"{package}: {version or 'not installed'}")
    for bundle in bundles:
        print(f"cached: {bundle.repo_id}@{bundle.revision} {bundle.commit} "
              f"{bundle.size_bytes} bytes")
    return 0


def _source_options(parser) -> None:
    parser.add_argument("--model", required=True, help="Hugging Face repo id")
    parser.add_argument("--revision", help="branch, tag or commit (default: main)")
    parser.add_argument("--cache-dir", help="model cache (default: ~/.cache/fast-omniasr/hub)")
    parser.add_argument("--local-files-only", action="store_true",
                        help="use the cached copy and never contact the Hub")
    parser.add_argument("--json", action="store_true", help="write JSON to stdout")


def _load_options(parser) -> None:
    _source_options(parser)
    parser.add_argument("--kind", choices=("ctc", "llm"), default="ctc", help="default: ctc")
    parser.add_argument("--backend", choices=("onnx", "tensorrt"), help="CTC only; default: onnx")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--device-index", type=int, help="GPU number for --device cuda")
    parser.add_argument("--precision", help="fp32, fp16, bf16, int8 (CTC ONNX on CPU), or mixed (TensorRT)")
    parser.add_argument("--threads", type=int, help="CPU threads")
    parser.add_argument("--low-memory", action="store_true",
                        help="LLM only: load one session at a time")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fast-omniasr", description="OmniASR inference")
    parser.add_argument("--version", action="version",
                        version=f"fast-omniasr {_version('fast-omniasr')}")
    commands = parser.add_subparsers(dest="command", required=True)

    transcribe = commands.add_parser("transcribe", help="transcribe audio files")
    transcribe.add_argument("audio", nargs="+", help="audio files")
    _load_options(transcribe)
    conversion = transcribe.add_mutually_exclusive_group()
    conversion.add_argument("--convert-audio", action="store_true", default=True,
                            help="downmix and resample other formats (default)")
    conversion.add_argument("--strict-audio", action="store_false", dest="convert_audio",
                            help="require mono 16 kHz input")
    transcribe.add_argument("--batch-size", type=int,
                            help="maximum clips or long-form chunks per batch")
    transcribe.add_argument("--output-format", choices=("text", "json", "srt", "vtt"),
                            help="write text, JSON, or timestamped subtitles")
    transcribe.add_argument("--output-dir", type=Path, help="write one file per input here")
    transcribe.add_argument("--long", action="store_true",
                            help="cut long recordings into chunks (transcribe_long)")
    transcribe.add_argument("--chunk-length", type=float, help="seconds; implies --long")
    transcribe.add_argument("--vad", action="store_true",
                            help="cut at silence with Silero VAD; implies --long")
    transcribe.add_argument("--confidence", action="store_true", help="include token confidence scores")
    transcribe.add_argument("--word-timestamps", action="store_true", help="CTC only")
    transcribe.add_argument("--lang", help="LLM only: language code such as eng_Latn")
    transcribe.add_argument("--max-new-tokens", type=int, help="LLM only")
    transcribe.add_argument("--repetition-penalty", type=float, help="LLM only")
    transcribe.add_argument("--beam-size", type=int,
                            help="beam search with this many beams (default: greedy decoding)")
    transcribe.add_argument("--lm", help="CTC only: KenLM n-gram model (ARPA or binary) to "
                                         "fuse with beam search (the lm extra)")
    transcribe.add_argument("--lm-weight", type=float, help="CTC only: LM weight (default 0.5)")
    transcribe.add_argument("--word-bonus", type=float,
                            help="CTC only: score added per word with --lm "
                                 "(default 2.0; 0 for a character LM)")
    transcribe.add_argument("--lm-unit", choices=("word", "char"),
                            help="CTC only: what --lm was trained on (default word)")
    transcribe.add_argument("--hotword", action="append",
                            help="CTC only: word or phrase to favour; repeatable")
    transcribe.add_argument("--hotword-weight", type=float,
                            help="CTC only: score of a whole hotword (default 5.0)")
    transcribe.add_argument("--hotword-max-suffix", type=int,
                            help="CTC only: letters that may follow a hotword in the same "
                                 "word, for endings (default 0)")
    transcribe.add_argument("--hotword-lang",
                            help="CTC only: language code of the hotwords, such as tur_Latn, "
                                 "for its casing and endings")
    transcribe.set_defaults(handler=_transcribe)

    inspect = commands.add_parser("inspect", help="load a model and report what was loaded")
    _load_options(inspect)
    inspect.set_defaults(handler=_inspect)

    languages = commands.add_parser("languages", help="list an LLM model's language codes")
    _source_options(languages)
    languages.set_defaults(handler=_languages)

    diagnose = commands.add_parser("diagnose", help="report versions, providers and the cache")
    diagnose.add_argument("--cache-dir", help="model cache (default: ~/.cache/fast-omniasr/hub)")
    diagnose.add_argument("--json", action="store_true", help="write JSON to stdout")
    diagnose.set_defaults(handler=_diagnose)
    return parser


def _utf8_output() -> None:
    """Write UTF-8 whatever the locale: a redirected stdout on Windows otherwise uses the
    ANSI code page, which can't encode most transcripts (JSON Lines is UTF-8 anyway)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):  # replaced or already-used streams
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "kind"):
        _check_kind(parser, args)
    try:
        code = args.handler(args)
        sys.stdout.flush()
        return code
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 -- ONNX Runtime errors don't derive from RuntimeError
        if isinstance(exc, BrokenPipeError):
            # The reader left, as in `| head`. Stop Python failing again on exit.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 0
        if isinstance(exc, EXPECTED_ERRORS):
            print(f"error: {exc}", file=sys.stderr)
        else:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
