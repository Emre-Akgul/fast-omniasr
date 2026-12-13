"""Greedy or beam-search decoding with full-prefix or explicit-cache OmniASR LLM-ASR graphs."""

import json
import math
import numbers
import threading
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..audio import (
    DEFAULT_CHUNK_LENGTH,
    AudioSource,
    is_audio_source,
    load_audio,
    prepare_chunks,
    prepare_transcription_audio,
)
from ..options import (
    DEFAULT_BATCH_SIZE,
    check_batch_size,
    check_beam_size,
    check_device,
    check_device_index,
    check_flag,
    check_positive_integer,
    resolve_threads,
)
from ..precision import check_precision
from ..results import TranscriptionChunkResult, TranscriptionResult
from ..tokenizer import Tokenizer
from .safeguards import DecodingSafeguards, banned_tokens

# Every value LLMTranscription.stop_reason can take: "eos" means the transcript is
# complete; the other two mean generation was cut off.
STOP_REASONS = ("eos", "max_new_tokens", "context_limit")


def _language_files(config: dict) -> set[str]:
    """The language tables config.json declares, shared by every precision."""
    languages = config.get("languages")
    if not isinstance(languages, dict):
        return set()
    names = {languages.get("mapping"), languages.get("embeddings")}
    if not all(isinstance(name, str) for name in names):
        raise ValueError("config.json languages needs 'mapping' and 'embeddings' file names")
    unlisted = names - config.get("files", {}).keys()
    if unlisted:
        raise ValueError(f"config.json declares language tables it does not list: "
                         f"{', '.join(sorted(unlisted))}")
    return names


def _check_repetition_penalty(penalty) -> float:
    try:
        valid = (isinstance(penalty, numbers.Real) and not isinstance(penalty, (bool, np.bool_))
                 and math.isfinite(penalty) and penalty > 0)
    except OverflowError:  # an integer too large for a float
        valid = False
    if not valid:
        raise ValueError(f"repetition_penalty must be a positive number, got {penalty!r}")
    return float(penalty)


def _penalized_scores(logits, generated, penalty):
    values = logits.float().cpu().numpy() if hasattr(logits, "cpu") else logits
    values = np.array(values, dtype=np.float32, copy=True).reshape(-1)
    ids = np.unique(generated)
    scores = values[ids]
    values[ids] = np.where(scores < 0, scores * penalty, scores / penalty)
    return values


def _next_token(logits, generated, penalty) -> int:
    """Greedy choice with CTranslate2's sign-dependent repetition penalty."""
    if not generated or penalty == 1:
        return int(logits.argmax(-1).item())
    return int(_penalized_scores(logits, generated, penalty).argmax())


def _guarded_token(logits, generated, penalty, size, eos, fired):
    token = _next_token(logits, generated, penalty)
    if not size:
        return token
    banned = banned_tokens(generated, size, eos)
    if token not in banned:
        return token
    fired.add("no_repeat_ngram")
    scores = _penalized_scores(logits, generated, penalty)
    scores[banned] = -np.inf
    return int(scores.argmax())


def _decode_options(confidence, safeguards):
    if safeguards is not None and not isinstance(safeguards, DecodingSafeguards):
        raise TypeError("safeguards must be a DecodingSafeguards instance")
    options = {}
    if confidence or (safeguards is not None and safeguards.avg_logprob_threshold is not None):
        options["confidence"] = True
    if safeguards is not None:
        options["safeguards"] = safeguards
    return options


def _assess(result, safeguards, retry):
    if safeguards is None:
        return result
    failures = safeguards.failures(result)
    fired = (*result.safeguards_triggered, *failures)
    if failures and retry is not None and safeguards.fallback_beam_size is not None:
        result = retry(safeguards.fallback_beam_size)
        fired = (*fired, *result.safeguards_triggered, *safeguards.failures(result))
        return replace(result, safeguards_triggered=tuple(dict.fromkeys(fired)), fallback_used=True)
    return replace(result, safeguards_triggered=fired)


def _bf16_near_tie(logits, generated, penalty):
    """Two bf16 ulps around the winning score, checked after repetition scoring."""
    values = (_penalized_scores(logits, generated, penalty) if generated and penalty != 1
              else logits.reshape(-1))
    second, first = np.partition(values, -2)[-2:]
    _, exponent = math.frexp(float(max(abs(first), abs(second))))
    return first - second <= math.ldexp(1.0, exponent - 7)



def _log_probs(logits, generated, penalty) -> np.ndarray:
    """Log-softmax of one hypothesis's next-token scores, after the repetition penalty."""
    values = logits.float().cpu().numpy() if hasattr(logits, "cpu") else logits
    values = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    if not np.isfinite(values).all():
        raise RuntimeError("Decoder produced non-finite logits")
    if generated and penalty != 1:
        ids = np.unique(generated)
        scores = values[ids]
        values[ids] = np.where(scores < 0, scores * penalty, scores / penalty)
    values -= values.max()
    return values - np.log(np.exp(values).sum())


def _beam_search(logits, state, advance, *, budget, beam_size, eos, penalty, length_norm,
                 confidence=False, ngram_size=0, fired=None):
    """Upstream's beam search (omnilingual_asr Wav2Vec2LlamaBeamSearchSeq2SeqGenerator) on
    batch-one graphs. Each step, every live hypothesis is extended by its log-probabilities
    and the best `beam_size` candidates overall survive. A hypothesis that emits EOS keeps
    its score and stays in the beam, competing with the live ones, until every hypothesis
    has ended or `budget` steps have run; the best-scoring one is returned. With
    `length_norm` a hypothesis scores by its mean log-probability per token instead of the
    sum. Upstream's compression-ratio early stop is not applied.

    `logits` and `state` come from the prefill; `advance(state, tokens)` runs the decoder
    on a hypothesis's latest token and returns its next logits and state. States are never
    modified, so hypotheses that share a parent share its state (its K/V cache).
    Returns (tokens, ended_at_eos, token_logprobs)."""
    # Each hypothesis carries tokens, score, next logits, cache, EOS state and logprobs.
    beams = [[[], 0.0, logits, state, False, ()]]
    for step in range(budget):
        candidates = []
        for rank, (tokens, score, scores, _, ended, _) in enumerate(beams):
            if ended:
                candidates.append((score, rank, eos, 0.0))
                continue
            logprobs = _log_probs(scores, tokens, penalty)
            totals = (score * step + logprobs) / (step + 1) if length_norm else score + logprobs
            if ngram_size:
                banned = banned_tokens(tokens, ngram_size, eos)
                if banned:
                    if set(banned).intersection(np.argsort(-totals, kind="stable")[:beam_size]):
                        fired.add("no_repeat_ngram")
                    totals[banned] = -np.inf
            best = np.argsort(-totals, kind="stable")[:beam_size]
            candidates.extend((float(totals[token]), rank, int(token),
                               float(logprobs[token]) if confidence else 0.0)
                              for token in best if not ngram_size or np.isfinite(totals[token]))
        # Stable sort: ties go to the earlier hypothesis, then the lower token id.
        candidates.sort(key=lambda candidate: -candidate[0])
        survivors = []
        for score, rank, token, selected_logprob in candidates[:beam_size]:
            tokens, _, _, state, ended, logprobs = beams[rank]
            if ended:
                survivors.append(beams[rank])
            elif token == eos:
                survivors.append([tokens, score, None, None, True, logprobs])
            else:
                tokens = [*tokens, token]
                scores = None
                if step + 1 < budget:
                    scores, state = advance(state, tokens)
                if confidence:
                    logprobs = (*logprobs, selected_logprob)
                survivors.append([tokens, score, scores, state, False, logprobs])
        beams = survivors
        if all(beam[4] for beam in beams):
            break
    return beams[0][0], beams[0][4], beams[0][5]


def list_languages(repo_id: str, *, revision: str | None = None,
                   cache_dir: str | Path | None = None,
                   local_files_only: bool = False) -> list[str]:
    """The language codes a published model accepts, sorted. Downloads only the code table."""
    from ..hub import download_verified

    def mapping(config):
        names = {(config.get("languages") or {}).get("mapping")} - {None}
        if not names:
            raise ValueError(f"{repo_id} has no language table")
        return names

    _, verified = download_verified(repo_id, mapping, revision=revision, cache_dir=cache_dir,
                                    dependencies=True, local_files_only=local_files_only)
    path = next(iter(verified.values()))
    return sorted(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class LLMTranscriptionChunk(TranscriptionChunkResult):
    start: float  # seconds into the recording
    end: float
    text: str
    token_ids: list[int]
    stop_reason: str  # one of STOP_REASONS
    token_logprobs: tuple[float, ...] = ()
    avg_logprob: float | None = None
    safeguards_triggered: tuple[str, ...] = ()
    fallback_used: bool = False


@dataclass(frozen=True)
class LLMTranscription(TranscriptionResult):
    text: str
    token_ids: list[int]
    stop_reason: str  # one of STOP_REASONS
    chunks: tuple[LLMTranscriptionChunk, ...] = ()  # set by transcribe_long
    token_logprobs: tuple[float, ...] = ()
    avg_logprob: float | None = None
    safeguards_triggered: tuple[str, ...] = ()
    fallback_used: bool = False


class OmniASRLLM:
    """Load trusted TorchScript assets. PyTorch is an optional runtime dependency.

    The default baseline recomputes the prefix. Set cached=True to load the
    explicit-cache decoder, which processes the prefix once per transcription.
    It supports one mono 16 kHz clip, up to 30 seconds; `transcribe(lang=...)` needs the
    language tables (tools/export_llm_languages.py).

    Thread-safe: an instance may be shared across threads. Its sessions, lazily created
    graphs, low_memory phasing and device buffers are per-instance state, so concurrent
    `transcribe()` calls are serialized -- each request runs encode and the whole decode
    loop alone, and results never mix. For parallel throughput use one instance per
    worker (each holds its own copy of the weights). `close()` waits for an in-flight
    transcription to finish. The guarantee covers `transcribe()`, `close()` and
    `language_embedding()`; the backend object in `.onnx` is not itself thread-safe, so
    don't call its methods directly while the model is in use.
    """

    snapshot = None  # set by from_pretrained: where the assets came from (hub.Snapshot)

    def __init__(
        self,
        directory: str | Path,
        *,
        device: str = "cpu",
        cached: bool = False,
        backend: str = "torch",
        threads: int | None = None,
        low_memory: bool = False,
        precision: str = "fp32",
        device_index: int | None = None,
        shared_cache: bool = False,
    ):
        """`device_index` picks the GPU for device="cuda" (default: ONNX Runtime's GPU 0).
        `threads` (default 4) and `low_memory` apply to backend="onnx"; the TorchScript
        baseline uses PyTorch's process-wide thread setting and loads one copy, so it
        rejects both rather than silently ignoring them. `cached` selects the TorchScript
        baseline's decoder; the ONNX backend always decodes with an explicit KV cache.
        `shared_cache=True` enables the experimental local shared-cache graph for
        greedy ONNX batches on CPU (FP32 or FP16) or CUDA (FP16)."""
        self.closed = False
        self._lock = threading.Lock()
        self._language_lock = threading.Lock()
        if backend not in {"torch", "onnx"}:
            raise ValueError("backend must be torch or onnx")
        check_device(device)
        device_index = check_device_index(device_index, device)
        check_flag("low_memory", low_memory)
        check_flag("cached", cached)
        check_flag("shared_cache", shared_cache)
        if shared_cache and (backend, device, precision) not in (
                ("onnx", "cpu", "fp32"), ("onnx", "cpu", "fp16"), ("onnx", "cuda", "fp16")):
            raise ValueError("shared_cache requires ONNX with FP32/FP16 on CPU or FP16 on CUDA")
        if backend == "onnx":
            threads = resolve_threads(threads)
        else:
            if precision != "fp32":
                raise ValueError("The TorchScript baseline supports precision='fp32' only")
            if threads is not None:
                raise ValueError("threads only applies to backend='onnx'; the TorchScript "
                                 "baseline follows torch.set_num_threads()")
            if low_memory:
                raise ValueError("low_memory only applies to backend='onnx'")
        self.backend = backend

        directory = Path(directory)
        self.directory = directory
        from .validation import (
            InvalidArtifactError,
            validate_config,
            validate_graphs,
            validate_languages,
            validate_tokenizer,
        )

        try:
            self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        except ValueError as exc:
            raise InvalidArtifactError(
                f"Invalid LLM artifact {directory / 'config.json'}: not valid JSON ({exc})"
            ) from exc
        # Everything below is checked before any session or module is loaded.
        validate_config(self.config, directory)
        self.tokenizer = Tokenizer(directory / "tokenizer.model")
        validate_tokenizer(self.tokenizer, self.config, directory)
        if backend == "onnx":
            check_precision(precision, device)
            hidden = validate_graphs(directory, precision, self.config)
            validate_languages(self.config, directory, hidden)
            from .onnx_backend import ONNXLLMBackend

            self.onnx = ONNXLLMBackend(directory, device, threads, low_memory, precision,
                                       device_index)
            if shared_cache:
                self.onnx.enable_shared_cache()
            self.device = device
            self.cached = True
            return
        validate_languages(self.config, directory, None)
        import torch

        self.device = torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("This experimental export supports CPU inference only")
        self.encoder = torch.jit.load(str(directory / "encoder.pt"), map_location=self.device)
        self.cached = cached
        decoder_file = "decoder_cached.pt" if cached else "decoder.pt"
        self.decoder = torch.jit.load(str(directory / decoder_file), map_location=self.device)
        self.encoder.eval()
        self.decoder.eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        device: str = "cpu",
        threads: int | None = None,
        low_memory: bool = False,
        precision: str = "fp32",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        device_index: int | None = None,
    ) -> "OmniASRLLM":
        """Download, verify and load published ONNX assets (no PyTorch needed).

        The repo's config.json is the runtime config plus a `files` map of
        sha256 checksums covering every graph, weight file and the tokenizer
        (see EmreAkgul/omniASR-LLM-300M-v2-ONNX). Encoder external data, when
        present, is listed in the same map and lands beside encoder.onnx.

        Sessions stay loaded across transcribe() calls; on CUDA the encoder and one decoder
        copy stay resident (~10 GiB for 300M in float32). low_memory=True loads one session
        at a time instead, fitting smaller GPUs but reloading weights for every clip.

        precision="fp16" or "bf16" downloads only that variant (MatMul weights in half
        precision, about half the size) plus the shared tokenizer and language tables.
        bf16 needs device="cuda" and an Ampere or newer GPU. `device_index` picks the GPU
        (default: ONNX Runtime's GPU 0).

        `local_files_only=True` loads the cached copy without contacting the Hub (raising
        fast_omniasr.hub.LocalBundleNotFoundError if there is none). The returned model's
        `snapshot` records the repo, revision, resolved commit and local directory.
        """
        check_device(device)
        check_device_index(device_index, device)
        threads = resolve_threads(threads)
        check_flag("low_memory", low_memory)
        check_flag("local_files_only", local_files_only)
        from ..hub import download_verified
        from ..precision import check_precision

        check_precision(precision, device)
        if precision != "fp32":
            required = {f"{precision}/encoder.onnx", f"{precision}/decoder.onnx", "tokenizer.model"}

            def variant_files(config):
                batched = {f"{precision}/decoder_batched.onnx"} & config.get("files", {}).keys()
                return required | _language_files(config) | batched

            _, verified, snapshot = download_verified(
                repo_id, variant_files, revision=revision,
                cache_dir=cache_dir, dependencies=True, local_files_only=local_files_only,
                return_snapshot=True,
            )
            directory = verified["tokenizer.model"].parent
            if any(verified[name].parent != directory / precision for name in required - {"tokenizer.model"}):
                raise RuntimeError("Downloaded assets are not co-located in one snapshot")
            model = cls(
                directory, backend="onnx", device=device, threads=threads,
                low_memory=low_memory, precision=precision, device_index=device_index,
            )
            model.snapshot = snapshot
            return model
        required = {"encoder.onnx", "decoder.weights", "decoder_weights.json", "tokenizer.model"}

        def fp32_files(config):
            # decoder.onnx (one session) is preferred; older repos ship only prefill/step.
            listed = config.get("files", {})
            graphs = {"decoder.onnx"} if "decoder.onnx" in listed else {
                "decoder_prefill.onnx", "decoder_step.onnx"} & listed.keys()
            batched = {"decoder_batched.onnx"} & listed.keys()
            return required | graphs | _language_files(config) | batched

        _, verified, snapshot = download_verified(
            repo_id, fp32_files, revision=revision, cache_dir=cache_dir, dependencies=True,
            local_files_only=local_files_only, return_snapshot=True,
        )
        # decoder.onnx (one session) is preferred; older repos ship only prefill/step graphs.
        graphs = {"decoder.onnx"} & verified.keys() or {"decoder_prefill.onnx", "decoder_step.onnx"}
        if not graphs <= verified.keys():
            raise ValueError("config.json lists no decoder graph")
        directory = verified["encoder.onnx"].parent
        if any(verified[name].parent != directory for name in required | graphs):
            raise RuntimeError("Downloaded assets are not co-located in one snapshot")
        model = cls(
            directory, backend="onnx", device=device, threads=threads, low_memory=low_memory,
            device_index=device_index,
        )
        model.snapshot = snapshot
        return model

    def language_embedding(self, lang: str) -> np.ndarray:
        """Return the learned embedding row for an upstream code such as eng_Latn."""
        languages = self.config.get("languages")
        if not languages:
            raise ValueError("These model assets do not include language conditioning")
        if not hasattr(self, "_lang_embeddings"):
            with self._ensure_lock("_language_lock"):
                if not hasattr(self, "_lang_embeddings"):  # loaded once, even concurrently
                    mapping = json.loads((self.directory / languages["mapping"]).read_text(encoding="utf-8"))
                    embeddings = np.load(self.directory / languages["embeddings"],
                                         mmap_mode="r")
                    self._languages = mapping
                    self._lang_embeddings = embeddings  # published last: readers check it
        index = self._languages.get(lang.lower())
        if index is None:
            raise ValueError(f"Unknown language code {lang!r}; expected e.g. 'eng_Latn'")
        return np.array(self._lang_embeddings[index], dtype=np.float32)

    def _ensure_lock(self, name):
        # Instances built without __init__ (tests, subclasses) get their lock lazily;
        # dict.setdefault is atomic under the GIL, so concurrent first use shares one.
        return self.__dict__.setdefault(name, threading.Lock())

    def close(self) -> None:
        """Release the model: the ONNX Runtime sessions (ONNX backend) or the TorchScript
        modules (torch baseline). Idempotent; `transcribe()` afterwards raises
        RuntimeError. Also called on leaving a `with OmniASRLLM(...) as model:` block."""
        if getattr(self, "closed", False):
            return
        with self._ensure_lock("_lock"):  # wait for an in-flight transcription
            if getattr(self, "closed", False):
                return
            self.closed = True
            onnx = getattr(self, "onnx", None)
            if onnx is not None:
                onnx.close()
            self.encoder = self.decoder = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def transcribe(
        self,
        audio: AudioSource | np.ndarray,
        *,
        sample_rate: int = 16000,
        max_new_tokens: int = 512,
        lang: str | None = None,
        convert_audio: bool = True,
        repetition_penalty: float = 1,
        beam_size: int = 1,
        length_norm: bool = False,
        confidence: bool = False,
        safeguards: DecodingSafeguards | None = None,
    ) -> LLMTranscription:
        """Greedy-decode one clip. `lang` conditions on an upstream language code
        (e.g. "eng_Latn"); without it the model's learned no-language row is used.
        Audio is downmixed and resampled to 16 kHz by default (the `resample` extra).
        Set `convert_audio=False` to require mono 16 kHz input. `repetition_penalty` above 1
        discourages tokens already generated, as in faster-whisper; 1 leaves the model's
        output untouched. It can end loops on audio with no speech, but it can also end a
        transcript early, because a penalized token can lose to EOS, which is never
        penalized.

        `beam_size` above 1 runs upstream's beam search instead of greedy decoding
        (upstream's own pipeline uses 5 beams); `length_norm=True` ranks hypotheses by
        their mean token log-probability, as upstream's `length_norm` option does. Each step
        runs the decoder once per live beam: decoding is up to `beam_size` times slower and
        holds up to `beam_size` K/V caches."""
        check_flag("confidence", confidence)
        decode_options = _decode_options(confidence, safeguards)
        max_new_tokens, repetition_penalty, beam_size = self._check_request(
            max_new_tokens, repetition_penalty, beam_size, length_norm)
        waveform = (
            load_audio(audio, convert_audio=convert_audio)
            if is_audio_source(audio)
            else prepare_transcription_audio(audio, sample_rate, convert_audio=convert_audio)
        )
        if waveform.shape[1] > 30 * 16000:
            raise ValueError("This runtime supports clips of at most 30 seconds")
        self._warn_without_language(lang)
        return self._decode(waveform, max_new_tokens, self._language(lang), repetition_penalty,
                            beam_size, length_norm, **decode_options)

    def transcribe_batch(self, audios, sample_rate=16000, *, max_new_tokens=512,
                         lang=None, convert_audio=True, repetition_penalty=1,
                         batch_size=DEFAULT_BATCH_SIZE, confidence=False,
                         safeguards: DecodingSafeguards | None = None):
        """Greedy-decode clips in input order with a shared or per-clip token budget.

        Updated ONNX bundles batch the decoder across unequal audio lengths.
        The batch_size limits the number of decoder rows (four by default), grouping clips
        of similar duration. BF16, legacy bundles and Torch models process clips sequentially.
        """
        if self.closed:
            raise RuntimeError("This OmniASRLLM model is closed")
        if batch_size is None:
            warnings.warn("batch_size=None is deprecated. Pass an explicit batch size.",
                          DeprecationWarning, stacklevel=2)
        else:
            batch_size = check_batch_size(batch_size)
        check_flag("convert_audio", convert_audio)
        check_flag("confidence", confidence)
        decode_options = _decode_options(confidence, safeguards)
        penalty = _check_repetition_penalty(repetition_penalty)
        if is_audio_source(audios) or isinstance(audios, np.ndarray):
            raise TypeError("Expected an iterable of clips. Wrap a single path or waveform in a list.")
        clips = list(audios)
        if isinstance(max_new_tokens, np.ndarray):
            if max_new_tokens.ndim != 1 or max_new_tokens.dtype.kind not in "iu":
                raise ValueError("max_new_tokens must be a one-dimensional integer array")
            max_new_tokens = max_new_tokens.tolist()
        if isinstance(max_new_tokens, (tuple, list)):
            if len(max_new_tokens) != len(clips):
                raise ValueError("Expected one max_new_tokens value per clip")
            limits = [self._check_request(limit, penalty)[0] for limit in max_new_tokens]
        else:
            limit, _, _ = self._check_request(max_new_tokens, penalty)
            limits = [limit] * len(clips)
        language = self._language(lang)
        waveforms = []
        for index, clip in enumerate(clips):
            try:
                audio = (load_audio(clip, convert_audio=convert_audio)
                         if is_audio_source(clip)
                         else prepare_transcription_audio(clip, sample_rate, convert_audio=convert_audio))
                if audio.shape[1] > 30 * 16000:
                    raise ValueError("This runtime supports clips of at most 30 seconds")
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid audio at index {index}: {exc}") from exc
            waveforms.append(audio)
        if not waveforms:
            return []
        self._warn_without_language(lang)
        return self._decode_many(waveforms, limits, language, penalty, batch_size, **decode_options)

    def _decode_many(self, waveforms, limits, language, penalty, batch_size, *,
                     beam_size=1, length_norm=False, serial=False, confidence=False, safeguards=None):
        decode_options = _decode_options(confidence, safeguards)
        if not waveforms:
            return []
        if serial or beam_size > 1 or not self._use_batched_decoder():
            return [self._decode(audio, limit, language, penalty, beam_size, length_norm, **decode_options)
                    for audio, limit in zip(waveforms, limits, strict=True)]
        with self._ensure_lock("_lock"):
            if self.closed:
                raise RuntimeError("This OmniASRLLM model is closed")
            indices = list(range(len(waveforms)))
            if batch_size is not None and batch_size < len(indices):
                indices.sort(key=lambda i: waveforms[i].shape[1])
            group_size = batch_size or len(indices)
            results = [None] * len(indices)
            for start in range(0, len(indices), group_size):
                group = indices[start:start + group_size]
                contexts = []
                for index in group:
                    ctx = self.onnx.encode(waveforms[index])
                    if language is not None:
                        ctx[:, -1] = language
                    contexts.append(ctx[0])
                decoded = self._decode_batch(contexts, [limits[i] for i in group], penalty, **decode_options)
                for index, result in zip(group, decoded, strict=True):
                    results[index] = result
            return results

    def _use_batched_decoder(self) -> bool:
        return self.backend == "onnx" and self.onnx.batched and self.onnx.precision != "bf16"

    def _decode_batch(self, contexts, limits, penalty, *, confidence=False, safeguards=None):
        lengths = np.array([len(ctx) for ctx in contexts])
        budgets = np.minimum(limits, self.config["max_seq_len"] - lengths - 3)
        if np.any(budgets < 1):
            raise ValueError("Audio prefix exceeds decoder context capacity")
        width = int(max(lengths))
        rows = list(range(len(contexts)))
        batch = np.zeros((len(rows), width, contexts[0].shape[-1]), dtype=np.float32)
        for i, ctx in enumerate(contexts):
            batch[i, -len(ctx):] = ctx
        padding = width - lengths
        tokens = np.full((len(rows), 1), self.config["bos_idx"], dtype=np.int64)
        generated = [[] for _ in rows]
        ngram_size = safeguards.no_repeat_ngram_size if safeguards is not None else 0
        fired = [set() for _ in rows] if ngram_size else None
        logprobs = [[] for _ in rows] if confidence else None
        reasons = ["max_new_tokens" if b == m else "context_limit" for b, m in zip(budgets, limits)]
        replay = []
        decoder = self.onnx.batch_decoder(np.max(lengths + budgets))
        cache, past = None, 0
        while rows:
            logits, cache = decoder.run_batch(batch, tokens, cache, padding, past)
            if not np.isfinite(logits).all():
                raise RuntimeError("Decoder produced non-finite logits")
            past += batch.shape[1] + 1
            active, next_tokens = [], []
            for slot, row in enumerate(rows):
                if self.onnx.precision == "bf16" and _bf16_near_tie(
                        logits[slot], generated[row], penalty):
                    replay.append(row)
                    continue
                token = (_guarded_token(logits[slot:slot + 1], generated[row], penalty,
                                        ngram_size, self.config["eos_idx"], fired[row])
                         if fired is not None else _next_token(logits[slot:slot + 1], generated[row], penalty))
                if token == self.config["eos_idx"]:
                    reasons[row] = "eos"
                    continue
                if logprobs is not None:
                    logprobs[row].append(float(_log_probs(logits[slot], generated[row], penalty)[token]))
                generated[row].append(token)
                if len(generated[row]) < budgets[row]:
                    active.append(slot)
                    next_tokens.append(token)
            if not active:
                break
            if len(active) < len(rows):
                cache = decoder.select_cache_rows(cache, active)
                padding = padding[active]
                rows = [rows[slot] for slot in active]
            batch = np.empty((len(rows), 0, batch.shape[2]), dtype=np.float32)
            tokens = np.asarray(next_tokens, dtype=np.int64)[:, None]
        del cache
        results = [self._result(ids, reason, logprobs[row] if logprobs is not None else ())
                   for row, (ids, reason) in enumerate(zip(generated, reasons, strict=True))]
        decode_options = _decode_options(confidence, safeguards)
        for row in replay:
            results[row] = self._decode_onnx_context(
                contexts[row][None], limits[row], penalty, **decode_options)
        if safeguards is not None:
            for row, result in enumerate(results):
                if fired is not None and fired[row]:
                    result = replace(result, safeguards_triggered=tuple(fired[row]))

                def retry(beam_size, row=row):
                    return self._decode_onnx_context(contexts[row][None], limits[row], penalty,
                                                     beam_size=beam_size, **decode_options)

                results[row] = _assess(result, safeguards, retry)
        return results

    def _result(self, ids, reason, logprobs=(), fired=()):
        return LLMTranscription(self.tokenizer.decode(ids), ids, reason,
                                token_logprobs=tuple(logprobs),
                                avg_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
                                safeguards_triggered=tuple(fired))

    def _check_request(self, max_new_tokens, repetition_penalty, beam_size=1,
                       length_norm=False):
        if getattr(self, "closed", False):
            raise RuntimeError("This OmniASRLLM model is closed")
        repetition_penalty = _check_repetition_penalty(repetition_penalty)
        beam_size = check_beam_size(beam_size)
        check_flag("length_norm", length_norm)
        max_new_tokens = check_positive_integer("max_new_tokens", max_new_tokens)
        return max_new_tokens, repetition_penalty, beam_size

    @staticmethod
    def _warn_without_language(lang):
        if lang is None:
            import warnings

            warnings.warn(
                "Transcribing without a `lang` code can degrade quality, as upstream warns; "
                "pass e.g. lang='eng_Latn'",
                stacklevel=3,
            )

    def _language(self, lang):
        return None if lang is None else self.language_embedding(lang)

    def _decode(self, waveform, max_new_tokens, language, repetition_penalty, beam_size=1,
                length_norm=False, *, confidence=False, safeguards=None):
        with self._ensure_lock("_lock"):  # one request at a time per instance
            if getattr(self, "closed", False):
                raise RuntimeError("This OmniASRLLM model is closed")
            transcribe = (self._transcribe_onnx if getattr(self, "backend", "torch") == "onnx"
                          else self._transcribe_torch)
            if safeguards is None:
                return transcribe(waveform, max_new_tokens, language, repetition_penalty,
                                  beam_size=beam_size, length_norm=length_norm,
                                  **({"confidence": True} if confidence else {}))
            decode_options = _decode_options(confidence, safeguards)

            def run(size):
                return transcribe(waveform, max_new_tokens, language, repetition_penalty,
                                  beam_size=size, length_norm=length_norm, **decode_options)

            return _assess(run(beam_size), safeguards, run if beam_size == 1 else None)

    def transcribe_long(
        self,
        audio: AudioSource | np.ndarray,
        *,
        sample_rate: int = 16000,
        chunk_length: float = DEFAULT_CHUNK_LENGTH,
        max_new_tokens: int = 512,
        lang: str | None = None,
        convert_audio: bool = True,
        repetition_penalty: float = 1,
        beam_size: int = 1,
        length_norm: bool = False,
        confidence: bool = False,
        safeguards: DecodingSafeguards | None = None,
        vad_filter: bool = False,
        vad_options=None,
        batch_size: int = 1,
    ) -> LLMTranscription:
        """Transcribe a recording of any length by cutting it every `chunk_length` seconds
        (at most 30) and joining the text in order. Chunks don't overlap and nothing is
        reconciled across a cut, so a word on a boundary can be damaged. `max_new_tokens`
        and the decoding options (`repetition_penalty`, `beam_size`, `length_norm`, as in
        `transcribe()`) apply per chunk. `.chunks` has each chunk's times, text and stop reason, and
        `stop_reason` is "eos" only if every chunk reached it, otherwise the first other.

        `vad_filter=True` keeps only speech and cuts at silence, using Silero VAD as
        faster-whisper does (needs onnxruntime); `vad_options` is a `vad.VadOptions` or a
        dict of its fields. A chunk then holds at most `chunk_length` seconds of audio, but
        its `start` and `end` can span more, since silence is left out. If the VAD finds no
        speech, the decoder doesn't run and the result has empty text and no chunks.
        Non-speech the VAD mistakes for speech, such as some tones, is still decoded.

        `batch_size` limits the number of chunks decoded together. Supported ONNX
        bundles batch greedy decoding. Beam search, BF16, Torch and older bundles
        process chunks sequentially."""
        check_flag("confidence", confidence)
        decode_options = _decode_options(confidence, safeguards)
        max_new_tokens, repetition_penalty, beam_size = self._check_request(
            max_new_tokens, repetition_penalty, beam_size, length_norm)
        batch_size = check_batch_size(batch_size)
        chunks = prepare_chunks(audio, sample_rate, chunk_length=chunk_length,
                                convert_audio=convert_audio, max_chunk_length=30,
                                vad_filter=vad_filter, vad_options=vad_options)
        self._warn_without_language(lang)
        language = self._language(lang)
        decoded = self._decode_many(
            [chunk.audio for chunk in chunks], [max_new_tokens] * len(chunks), language,
            repetition_penalty, batch_size, beam_size=beam_size, length_norm=length_norm,
            serial=batch_size == 1, **decode_options,
        )
        results = [LLMTranscriptionChunk(chunk.start, chunk.end, result.text, result.token_ids,
                                         result.stop_reason, result.token_logprobs, result.avg_logprob,
                                         result.safeguards_triggered, result.fallback_used)
                   for chunk, result in zip(chunks, decoded, strict=True)]
        reasons = [chunk.stop_reason for chunk in results if chunk.stop_reason != "eos"]
        logprobs = tuple(score for chunk in results for score in chunk.token_logprobs)
        return LLMTranscription(
            " ".join(text for chunk in results if (text := chunk.text.strip())),
            [token for chunk in results for token in chunk.token_ids],
            reasons[0] if reasons else "eos",
            tuple(results), logprobs, sum(logprobs) / len(logprobs) if logprobs else None,
            tuple(dict.fromkeys(check for chunk in results for check in chunk.safeguards_triggered)),
            any(chunk.fallback_used for chunk in results),
        )

    def _transcribe_torch(self, waveform, max_new_tokens, language=None, repetition_penalty=1,
                          *, beam_size=1, length_norm=False, confidence=False, safeguards=None):
        import torch

        with torch.inference_mode():
            context = self.encoder(torch.from_numpy(waveform).to(self.device))
            if language is not None:
                # The encoder output ends with [LID marker, language]; replace the language.
                row = torch.from_numpy(language).to(context)
                context = torch.cat([context[:, :-1], row[None, None]], dim=1)
            tokens = [self.config["bos_idx"]]
            generated, logprobs = [], []
            ngram_size = safeguards.no_repeat_ngram_size if safeguards is not None else 0
            fired = set()
            # Upstream stops at absolute position max_generation_length - 4.
            budget = min(max_new_tokens, self.config["max_seq_len"] - context.shape[1] - 3)
            if budget < 1:
                raise ValueError("Audio prefix exceeds decoder context capacity")
            reason = "max_new_tokens" if budget == max_new_tokens else "context_limit"
            if beam_size > 1:
                generated, ended, logprobs = self._beam_search_torch(
                    context, budget, beam_size, repetition_penalty, length_norm, confidence,
                    ngram_size, fired)
                return self._result(generated, "eos" if ended else reason, logprobs, fired)
            cache = None
            for _ in range(budget):
                if getattr(self, "cached", False):
                    ids = torch.tensor([[tokens[-1]]], dtype=torch.int64, device=self.device)
                    if cache is None:
                        logits, cache = self.decoder.prefill(context, ids)
                    else:
                        logits, cache = self.decoder.decode_step(ids, cache)
                else:
                    ids = torch.tensor([tokens], dtype=torch.int64, device=self.device)
                    logits = self.decoder(context, ids)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Decoder produced non-finite logits")
                token = (_guarded_token(logits, generated, repetition_penalty, ngram_size,
                                        self.config["eos_idx"], fired)
                         if ngram_size else _next_token(logits, generated, repetition_penalty))
                if token == self.config["eos_idx"]:
                    reason = "eos"
                    break
                if confidence:
                    logprobs.append(float(_log_probs(logits, generated, repetition_penalty)[token]))
                generated.append(token)
                tokens.append(token)
        return self._result(generated, reason, logprobs, fired)

    def _beam_search_torch(self, context, budget, beam_size, repetition_penalty, length_norm,
                           confidence, ngram_size=0, fired=None):
        import torch

        def ids(tokens):
            return torch.tensor([tokens], dtype=torch.int64, device=self.device)

        bos = self.config["bos_idx"]
        if getattr(self, "cached", False):
            logits, state = self.decoder.prefill(context, ids([bos]))

            def advance(cache, tokens):
                return self.decoder.decode_step(ids(tokens[-1:]), cache)
        else:
            logits, state = self.decoder(context, ids([bos])), None

            def advance(_, tokens):
                return self.decoder(context, ids([bos, *tokens])), None

        return _beam_search(logits, state, advance, budget=budget, beam_size=beam_size,
                            eos=self.config["eos_idx"], penalty=repetition_penalty,
                            length_norm=length_norm, confidence=confidence,
                            ngram_size=ngram_size, fired=fired)

    def _transcribe_onnx(self, waveform, max_new_tokens, language=None, repetition_penalty=1,
                         *, beam_size=1, length_norm=False, confidence=False, safeguards=None):
        context = self.onnx.encode(waveform)
        if language is not None:
            context = np.array(context, copy=True)
            context[:, -1] = language
        return self._decode_onnx_context(context, max_new_tokens, repetition_penalty,
                                         beam_size=beam_size, length_norm=length_norm,
                                         confidence=confidence,
                                         **({"safeguards": safeguards} if safeguards is not None else {}))

    def _decode_onnx_context(self, context, max_new_tokens, repetition_penalty, *,
                             beam_size=1, length_norm=False, confidence=False, safeguards=None):
        budget = min(max_new_tokens, self.config["max_seq_len"] - context.shape[1] - 3)
        if budget < 1:
            raise ValueError("Audio prefix exceeds decoder context capacity")
        reason = "max_new_tokens" if budget == max_new_tokens else "context_limit"
        token = np.array([[self.config["bos_idx"]]], dtype=np.int64)
        logits, cache = self.onnx.prefill(context, token)
        ngram_size = safeguards.no_repeat_ngram_size if safeguards is not None else 0
        fired = set()
        if beam_size > 1:
            def advance(cache, tokens):
                return self.onnx.decode_step(np.array([tokens[-1:]], dtype=np.int64), cache)

            generated, ended, logprobs = _beam_search(
                logits, cache, advance, budget=budget, beam_size=beam_size,
                eos=self.config["eos_idx"], penalty=repetition_penalty, length_norm=length_norm,
                confidence=confidence, ngram_size=ngram_size, fired=fired)
            return self._result(generated, "eos" if ended else reason, logprobs, fired)
        generated, logprobs = [], []
        for index in range(budget):
            if not np.isfinite(logits).all():
                raise RuntimeError("Decoder produced non-finite logits")
            next_token = (_guarded_token(logits, generated, repetition_penalty, ngram_size,
                                         self.config["eos_idx"], fired)
                          if ngram_size else _next_token(logits, generated, repetition_penalty))
            if next_token == self.config["eos_idx"]:
                reason = "eos"
                break
            if confidence:
                logprobs.append(float(_log_probs(logits, generated, repetition_penalty)[next_token]))
            generated.append(next_token)
            if index + 1 < budget:
                token = np.array([[next_token]], dtype=np.int64)
                logits, cache = self.onnx.decode_step(token, cache)
        return self._result(generated, reason, logprobs, fired)
