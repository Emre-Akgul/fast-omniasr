import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ._confidence import token_log_probability
from .audio import (
    DEFAULT_CHUNK_LENGTH,
    SAMPLE_RATE,
    AudioSource,
    is_audio_source,
    load_audio,
    prepare_chunks,
    prepare_transcription_audio,
    silence_before,
)
from .beam_search import BeamSearchDecoder
from .decoder import FRAME_STRIDE, FRAME_WINDOW, greedy_token_ids, greedy_tokens
from .options import (
    DEFAULT_BATCH_SIZE,
    check_batch_size,
    check_device,
    check_device_index,
    check_flag,
    resolve_threads,
)
from .results import TranscriptionChunkResult, TranscriptionResult
from .tensorrt_builder import (
    DEFAULT_MAX_SAMPLES,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_OPT_SAMPLES,
    TensorRTBuildOptions,
    check_build_options,
)
from .tokenizer import Tokenizer, check_compatible


@dataclass(frozen=True)
class Word:
    start: float  # seconds into the audio
    end: float
    word: str
    probability: float | None = None


@dataclass(frozen=True)
class TranscriptionChunk(TranscriptionChunkResult):
    start: float  # seconds into the recording
    end: float
    text: str
    token_ids: tuple[int, ...]
    words: tuple[Word, ...] = ()  # set by word_timestamps=True
    token_times: tuple[tuple[float, float], ...] = ()
    token_probabilities: tuple[float, ...] = ()
    avg_logprob: float | None = None


@dataclass(frozen=True)
class Transcription(TranscriptionResult):
    text: str
    token_ids: tuple[int, ...]
    logits_shape: tuple[int, ...]
    chunks: tuple[TranscriptionChunk, ...] = ()  # set by transcribe_long
    words: tuple[Word, ...] = ()  # set by word_timestamps=True
    token_times: tuple[tuple[float, float], ...] = ()  # (start, end) of each of token_ids
    token_probabilities: tuple[float, ...] = ()
    avg_logprob: float | None = None


def _frame_time(frame: int) -> float:
    return frame * FRAME_STRIDE / SAMPLE_RATE


def _shifted(start: float, end: float, spans) -> tuple[float, float]:
    # faster-whisper picks the span by the midpoint, so one that crosses a cut stays in one.
    shift = silence_before(spans, (start + end) / 2)
    return round(start + shift, 3), round(end + shift, 3)


def _to_recording(result: Transcription, spans) -> Transcription:
    """Move a chunk's times to the recording it was cut from."""
    words = tuple(replace(word, start=start, end=end) for word in result.words
                  for start, end in [_shifted(word.start, word.end, spans)])
    times = tuple(_shifted(*token, spans) for token in result.token_times)
    return replace(result, words=words, token_times=times)


def _check_decoder(decoder):
    if decoder is not None and not isinstance(decoder, BeamSearchDecoder):
        raise TypeError("decoder must be None (greedy decoding) or a BeamSearchDecoder, "
                        f"got {type(decoder).__name__}")
    return decoder


def _check_backend_options(backend: str, device: str | None, threads: int | None):
    """Resolve `device`/`threads` for a backend; reject options it would ignore.

    ONNX: device "cpu" (default) or "cuda", threads >= 1 (default 4). TensorRT runs on a
    CUDA device (`device_index`, or the current one) and has no thread setting, so device
    must be omitted or "cuda" and threads must be omitted."""
    if backend == "onnx":
        return (check_device("cpu" if device is None else device),
                resolve_threads(threads))
    if backend == "tensorrt":
        if device not in (None, "cuda"):
            raise ValueError(
                f"backend='tensorrt' runs on a CUDA device; got device={device!r}. "
                "Omit device (or pass 'cuda') and select the GPU with device_index"
            )
        if threads is not None:
            raise ValueError("threads only applies to backend='onnx'; TensorRT has no "
                             "CPU thread setting")
        return "cuda", None
    raise ValueError("backend must be 'onnx' or 'tensorrt'")


class OmniASR:
    """Load explicitly supplied ONNX/tokenizer assets; no implicit downloads."""

    snapshot = None  # set by from_pretrained: where the assets came from (hub.Snapshot)

    def __init__(self, model_path: str | Path, tokenizer_path: str | Path,
                 *, backend: str = "onnx", device: str | None = None,
                 threads: int | None = None, precision: str = "fp32",
                 device_index: int | None = None):
        """`device` ("cpu" by default, or "cuda") and `threads` (default 4) apply to the
        ONNX backend; TensorRT runs on a CUDA device and rejects them. `device_index` picks
        the GPU (default: GPU 0 for ONNX Runtime, the current CUDA device for TensorRT).
        `precision` describes an ONNX graph at `model_path` (an fp16/bf16 variant from
        tools/convert_precision.py); TensorRT engines carry their precision themselves, so
        only the default is accepted there."""
        device, threads = _check_backend_options(backend, device, threads)
        device_index = check_device_index(device_index, device)
        if backend != "onnx" and precision != "fp32":
            raise ValueError("precision describes ONNX graphs; a TensorRT engine carries "
                             "its own precision (choose it when building the engine)")
        # The tokenizer and the graph's recorded tokenizer identity are checked first, so a
        # mismatched pair fails before a large graph or engine is loaded.
        self.tokenizer = Tokenizer(tokenizer_path)
        if backend == "onnx":
            check_compatible(self.tokenizer, graph_path=model_path)
        if backend == "onnx":
            from .backends.onnx import ONNXBackend
            self.backend = ONNXBackend(
                model_path, device=device, threads=threads, precision=precision,
                device_index=device_index,
            )
        else:
            from .backends.tensorrt import TensorRTBackend, cuda_device
            with cuda_device(device_index):  # the engine stays on the device it loaded on
                self.backend = TensorRTBackend(model_path)
        try:
            check_compatible(
                self.tokenizer, vocabulary_size=getattr(self.backend, "vocabulary_size", None)
            )
        except BaseException:
            self.backend.close()  # don't leave a loaded session/engine behind
            raise

    @property
    def closed(self) -> bool:
        return getattr(self.backend, "closed", False)

    def _transcribe(self, audio: np.ndarray, word_timestamps: bool = False,
                    decoder: BeamSearchDecoder | None = None,
                    confidence: bool = False) -> Transcription:
        if self.closed:
            raise RuntimeError("This OmniASR model is closed")
        return self._decode(audio, self.backend.infer(audio), word_timestamps, decoder, confidence)

    def _transcribe_many(self, audios: list[np.ndarray], word_timestamps: bool,
                         batch_size: int,
                         decoder: BeamSearchDecoder | None = None,
                         confidence: bool = False) -> list[Transcription]:
        """Transcribe normalized clips in batches of up to `batch_size`, returned in order.
        For batches, clips are sorted by length first, so each batch holds clips of similar length and
        little padding. Backends without infer_batch() run the clips one by one."""
        if self.closed:
            raise RuntimeError("This OmniASR model is closed")
        infer_batch = getattr(self.backend, "infer_batch", None)
        order = list(range(len(audios)))
        if batch_size > 1:
            order.sort(key=lambda index: audios[index].shape[-1], reverse=True)
        results = [None] * len(audios)
        for start in range(0, len(order), batch_size):
            group = order[start:start + batch_size]
            if infer_batch is None or len(group) == 1:
                logits = [self.backend.infer(audios[index]) for index in group]
            else:
                logits = infer_batch([audios[index] for index in group])
            for index, row in zip(group, logits, strict=True):
                results[index] = self._decode(audios[index], row, word_timestamps, decoder, confidence)
        return results

    def _decode(self, audio: np.ndarray, logits: np.ndarray, word_timestamps: bool,
                decoder: BeamSearchDecoder | None = None,
                    confidence: bool = False) -> Transcription:
        if not word_timestamps and not confidence:
            ids = (greedy_token_ids(logits) if decoder is None
                   else decoder.token_ids(logits, self.tokenizer))
            return Transcription(self.tokenizer.decode(ids), tuple(ids), tuple(logits.shape))
        tokens = (greedy_tokens(logits) if decoder is None
                  else decoder.tokens(logits, self.tokenizer))
        ids = tuple(token for token, _, _ in tokens)
        logprobs = [token_log_probability(logits[0, start], token)
                    for token, start, _ in tokens] if confidence else []
        probs = tuple(np.exp(logprobs).tolist()) if logprobs else ()
        mean = float(np.mean(logprobs)) if logprobs else None
        times, words = (), ()
        if word_timestamps:
            if logits.shape[1] != (audio.shape[-1] - FRAME_WINDOW) // FRAME_STRIDE + 1:
                raise ValueError(f"word_timestamps needs a model with {FRAME_STRIDE} samples per "
                                 f"frame, but {audio.shape[-1]} samples gave "
                                 f"{logits.shape[1]} frames")
            times = tuple((_frame_time(start), _frame_time(end)) for _, start, end in tokens)
            words = tuple(Word(times[word[0]][0], times[word[-1]][1],
                               self.tokenizer.decode([ids[index] for index in word]).strip(),
                               float(np.mean([probs[index] for index in word])) if probs else None)
                          for word in self.tokenizer.split_words(ids))
        return Transcription(self.tokenizer.decode(ids), ids, tuple(logits.shape),
                             words=words, token_times=times,
                             token_probabilities=probs, avg_logprob=mean)

    def transcribe(self, audio: AudioSource | np.ndarray | None = None, *,
                   sample_rate: int = SAMPLE_RATE, convert_audio: bool = True,
                   word_timestamps: bool = False,
                   decoder: BeamSearchDecoder | None = None,
                   confidence: bool = False,
                   path: AudioSource | None = None) -> Transcription:
        """Transcribe a file, binary stream, or waveform array at `sample_rate`.
        Downmix and resample by default. Set `convert_audio=False` to require mono 16 kHz audio.
        `word_timestamps=True` also sets `.words` and `.token_times`; see docs/timestamps.md.
        Decoding is greedy unless `decoder` is a BeamSearchDecoder (beam search, optionally
        with a language model and hotwords)."""
        if path is not None:
            if audio is not None:
                raise TypeError("Pass either audio or path to transcribe()")
            warnings.warn("transcribe(path=...) is deprecated. Use transcribe(audio=...).",
                          DeprecationWarning, stacklevel=2)
            audio = path
        if audio is None:
            raise TypeError("transcribe() requires audio")
        check_flag("word_timestamps", word_timestamps)
        check_flag("confidence", confidence)
        _check_decoder(decoder)
        waveform = (load_audio(audio, convert_audio=convert_audio) if is_audio_source(audio)
                    else prepare_transcription_audio(audio, sample_rate, convert_audio=convert_audio))
        return self._transcribe(waveform, word_timestamps, decoder, confidence)

    def transcribe_numpy(self, waveform: np.ndarray, sample_rate: int = 16000,
                         *, convert_audio: bool = True,
                         word_timestamps: bool = False,
                         decoder: BeamSearchDecoder | None = None,
                         confidence: bool = False) -> Transcription:
        """Deprecated alias for `transcribe(waveform, sample_rate=sample_rate)`."""
        warnings.warn("transcribe_numpy() is deprecated. Use transcribe(waveform, sample_rate=...).",
                      DeprecationWarning, stacklevel=2)
        return self.transcribe(waveform, sample_rate=sample_rate, convert_audio=convert_audio,
                               word_timestamps=word_timestamps, decoder=decoder, confidence=confidence)

    def transcribe_batch(self, audios, sample_rate: int = 16000, *,
                         batch_size: int = DEFAULT_BATCH_SIZE, convert_audio: bool = True,
                         word_timestamps: bool = False,
                         decoder: BeamSearchDecoder | None = None,
                         confidence: bool = False) -> list[Transcription]:
        """Transcribe a list of clips (file paths or waveforms at `sample_rate`), returning
        one Transcription per clip in the same order. Clips are sorted by length and run in
        zero-padded batches of up to `batch_size`; each result matches transcribing that
        clip alone. True batching needs a batch graph (`export_onnx.py --batch`) on the ONNX
        backend; other models run the clips one at a time. Memory grows with `batch_size`
        times the longest clip in a batch. Options are as for transcribe()."""
        if self.closed:
            raise RuntimeError("This OmniASR model is closed")
        if is_audio_source(audios) or isinstance(audios, np.ndarray):
            raise TypeError("transcribe_batch takes a list of file paths or waveforms; use "
                            "transcribe() for a single clip")
        batch_size = check_batch_size(batch_size)
        check_flag("word_timestamps", word_timestamps)
        check_flag("confidence", confidence)
        _check_decoder(decoder)
        clips = [load_audio(audio, convert_audio=convert_audio)
                 if is_audio_source(audio)
                 else prepare_transcription_audio(audio, sample_rate, convert_audio=convert_audio)
                 for audio in audios]
        return self._transcribe_many(clips, word_timestamps, batch_size, decoder, confidence)

    def transcribe_long(self, audio: AudioSource | np.ndarray, sample_rate: int = 16000, *,
                        chunk_length: float = DEFAULT_CHUNK_LENGTH,
                        convert_audio: bool = True, vad_filter: bool = False,
                        vad_options=None, word_timestamps: bool = False,
                        batch_size: int = 1,
                        decoder: BeamSearchDecoder | None = None,
                    confidence: bool = False) -> Transcription:
        """Transcribe a recording of any length by cutting it every `chunk_length` seconds
        and joining the text in order. Chunks don't overlap and nothing is reconciled across
        a cut, so a word on a boundary can be damaged; `.chunks` has each chunk's times and
        text. `logits_shape` is that of the last chunk, or () if there are none.

        `vad_filter=True` keeps only speech and cuts at silence, using Silero VAD as
        faster-whisper does (needs onnxruntime); `vad_options` is a `vad.VadOptions` or a
        dict of its fields. A chunk then holds at most `chunk_length` seconds of audio, but
        its `start` and `end` can span more, since silence is left out. If the VAD finds no
        speech, the result has empty text and no chunks.

        `word_timestamps=True` also sets `.words` and `.token_times`, as times in the original
        recording, on the result and on each chunk; see docs/timestamps.md.

        `batch_size` > 1 runs up to that many chunks at once, as transcribe_batch() does;
        the result is the same.

        `decoder` is as for transcribe(). Each chunk is decoded on its own, so a language
        model starts afresh at every cut."""
        if self.closed:
            raise RuntimeError("This OmniASR model is closed")
        check_flag("word_timestamps", word_timestamps)
        check_flag("confidence", confidence)
        batch_size = check_batch_size(batch_size)
        _check_decoder(decoder)
        pieces = prepare_chunks(audio, sample_rate, chunk_length=chunk_length,
                                convert_audio=convert_audio, vad_filter=vad_filter,
                                vad_options=vad_options)
        results = self._transcribe_many([chunk.audio for chunk in pieces], word_timestamps,
                                        batch_size, decoder, confidence)
        chunks = [(chunk.start, chunk.end, _to_recording(result, chunk.spans))
                  for chunk, result in zip(pieces, results, strict=True)]
        probabilities = tuple(prob for *_, result in chunks for prob in result.token_probabilities)
        return Transcription(
            " ".join(text for *_, result in chunks if (text := result.text.strip())),
            tuple(token for *_, result in chunks for token in result.token_ids),
            chunks[-1][2].logits_shape if chunks else (),
            tuple(TranscriptionChunk(start, end, result.text, result.token_ids, result.words,
                                     result.token_times, result.token_probabilities,
                                     result.avg_logprob)
                  for start, end, result in chunks),
            tuple(word for *_, result in chunks for word in result.words),
            tuple(times for *_, result in chunks for times in result.token_times),
            probabilities,
            (sum(result.avg_logprob * len(result.token_ids) for *_, result in chunks
                 if result.avg_logprob is not None) / len(probabilities)
             if probabilities else None),
        )

    def close(self) -> None:
        """Release backend resources: the ONNX Runtime session, or the TensorRT engine,
        context, stream and buffers. Idempotent; `transcribe*()` afterwards raises
        RuntimeError. Also called on leaving a `with OmniASR(...) as model:` block."""
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    @classmethod
    def from_pretrained(cls, repo_id: str, *, backend: str = "onnx", precision: str | None = None,
                         revision: str | None = None, cache_dir: str | Path | None = None,
                         engine_cache_dir: str | Path | None = None,
                         min_samples: int | None = None,
                         opt_samples: int | None = None,
                         max_samples: int | None = None,
                         build_options: TensorRTBuildOptions | None = None,
                         device: str | None = None, threads: int | None = None,
                         local_files_only: bool = False, device_index: int | None = None):
        """Download and verify model/tokenizer assets from a Hugging Face Hub repo.

        `local_files_only=True` loads the cached copy without contacting the Hub (raising
        fast_omniasr.hub.LocalBundleNotFoundError if there is none). The returned model's
        `snapshot` records the repo, revision, resolved commit and local directory.

        The repo must publish `model.onnx`, `tokenizer.model` and a `config.json`
        with a `files` map of expected sha256 checksums. Any ONNX external-data
        files must also be listed in that map (see
        EmreAkgul/omniASR-CTC-300M-v2-ONNX for the reference layout).

        `backend="tensorrt"` requires an explicit `precision`: "fp32", "fp16" (fastest; a
        few transcripts differ slightly from FP32) or "mixed" (FP16 with the
        precision-sensitive convolutional front end kept in FP32: closest to FP32 at about
        twice the FP16 latency; TensorRT 10 only, refused before download on TensorRT 11).
        There is no "auto", so a precision trade-off is never silently opted into and builds a
        local engine on first use using the requested min/opt/max sample profile, cached under
        `engine_cache_dir` (default
        `~/.cache/fast-omniasr/tensorrt`) keyed by the ONNX content, precision, profile and
        local TensorRT/GPU identity. A later call with the same key reuses the cached engine.
        `build_options` (TensorRTBuildOptions) tunes the engine build: workspace size,
        optimization level and a reusable timing cache. Non-default options are part of the key.

        `backend="onnx"` accepts precision "fp32" (default), "fp16", "bf16", or "int8"
        when available in the model repository. INT8 uses dynamic quantization on CPU.
        The half variants keep MatMul weights in half precision. Only the chosen graph, the
        external-data files it references and the tokenizer are downloaded. bf16 needs
        device="cuda" and an Ampere+ GPU.

        `device_index` picks the GPU: ONNX Runtime's `device_id` (default 0), or for TensorRT
        the device the engine is built, cached and loaded on (default: the current one).
        """
        if backend not in ("onnx", "tensorrt"):
            raise ValueError("backend must be 'onnx' or 'tensorrt'")
        # Reject inapplicable device/threads before any download or engine build.
        resolved_device, _ = _check_backend_options(backend, device, threads)
        check_device_index(device_index, resolved_device)
        from .precision import check_precision
        if backend == "onnx":
            precision = check_precision(precision or "fp32", resolved_device, ctc=True)
        if backend == "onnx" and any(
            value is not None for value in (min_samples, opt_samples, max_samples)
        ):
            raise ValueError(
                "min_samples, opt_samples and max_samples are only used with "
                "backend='tensorrt'"
            )
        if backend == "onnx" and build_options is not None:
            raise ValueError("build_options is only used with backend='tensorrt'")
        check_build_options(build_options)
        if backend == "tensorrt" and precision not in ("fp32", "fp16", "mixed"):
            raise ValueError(
                "backend='tensorrt' requires precision='fp32', 'fp16' or 'mixed'"
            )
        strongly_typed = backend == "tensorrt" and _tensorrt_strongly_typed(precision)
        from .hub import download_verified

        check_flag("local_files_only", local_files_only)

        # TensorRT builds its engine from the float32 graph whatever the engine precision.
        graph_precision = precision if backend == "onnx" else "fp32"
        graph = "model.onnx" if graph_precision == "fp32" else f"{graph_precision}/model.onnx"
        _, verified, snapshot = download_verified(
            repo_id, {graph, "tokenizer.model"}, revision=revision, cache_dir=cache_dir,
            dependencies=True,  # the graph, its external data wherever it lives, the tokenizer
            local_files_only=local_files_only, return_snapshot=True,
        )
        tokenizer_path = verified["tokenizer.model"]
        model_path = verified[graph]
        if backend == "tensorrt":
            # The engine has no metadata of its own: check the graph it is built from,
            # before a long engine build.
            check_compatible(Tokenizer(tokenizer_path), graph_path=model_path)
        if backend == "onnx":
            return _attach(snapshot, cls(model_path, tokenizer_path, backend="onnx",
                                         device=device, threads=threads, precision=precision,
                                         device_index=device_index))

        if precision == "fp16":
            import warnings
            hint = ("" if strongly_typed else
                    "precision='mixed' keeps the sensitive layers in FP32. ")
            warnings.warn(
                "TensorRT FP16 can change a few transcripts slightly compared with FP32; "
                f"{hint}See the project's accuracy documentation.",
                stacklevel=2,
            )
        from .backends.tensorrt import EngineDeserializationError, cuda_device
        from .tensorrt_cache import get_or_build_engine, recorded_engine_sha256

        def engine(**rebuild):
            with cuda_device(device_index):  # build and key the engine for that GPU
                return get_or_build_engine(
                    model_path,
                    precision=precision,
                    min_samples=DEFAULT_MIN_SAMPLES if min_samples is None else min_samples,
                    opt_samples=DEFAULT_OPT_SAMPLES if opt_samples is None else opt_samples,
                    max_samples=DEFAULT_MAX_SAMPLES if max_samples is None else max_samples,
                    options=build_options,
                    cache_dir=engine_cache_dir,
                    **rebuild,
                )

        engine_path = engine()
        try:
            return _attach(snapshot, cls(engine_path, tokenizer_path, backend="tensorrt",
                                         device=device, threads=threads,
                                         device_index=device_index))
        except EngineDeserializationError as exc:
            reason = str(exc)  # rebuild outside the handler so the failed backend is freed
        import warnings
        warnings.warn(f"Cached TensorRT engine {engine_path} could not be deserialized "
                      f"({reason}); rebuilding it once. If the GPU was low on memory this "
                      "may be transient.", stacklevel=2)
        failed = recorded_engine_sha256(engine_path)
        rebuilt = engine(discard_sha256=failed) if failed else engine(rebuild=True)
        return _attach(snapshot, cls(rebuilt, tokenizer_path, backend="tensorrt", device=device,
                                     threads=threads, device_index=device_index))


def _tensorrt_strongly_typed(precision: str) -> bool:
    """Refuse a precision TensorRT 11 can't build before anything is downloaded, and say
    whether this TensorRT is strongly typed only. False when TensorRT doesn't import here;
    loading the engine reports that."""
    try:
        import tensorrt as trt
    except ImportError:
        return False
    from .tensorrt_builder import check_strongly_typed_precision, strongly_typed_only

    check_strongly_typed_precision(trt, precision)
    return strongly_typed_only(trt)


def _attach(snapshot, model):
    model.snapshot = snapshot
    return model
