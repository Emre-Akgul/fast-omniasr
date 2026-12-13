"""ORT session construction with shared, explicit decoder initializers (no Torch)."""

import gc
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .._memory import release_freed_memory
from .shared_cache import SharedCacheBatch


def options(threads=None):
    from ..options import resolve_threads

    result = ort.SessionOptions()
    result.intra_op_num_threads = resolve_threads(threads)
    # Decoder cache shapes grow every call. A shape-specific memory pattern can
    # retain stale CUDA allocations until this 5 GiB model exhausts a 6 GiB GPU.
    result.enable_mem_pattern = False
    # Avoid separate packed copies of the 5 GiB weights in prefill and step.
    result.add_session_config_entry("session.disable_prepacking", "1")
    return result


def providers(device, arena="kSameAsRequested", device_index=None):
    """`arena` is the CUDA arena extend strategy. kSameAsRequested suits phased, shrinking
    sessions; resident sessions use kNextPowerOfTwo so freed cache chunks coalesce and are
    reused as the cache grows instead of stranding one exact-size chunk per length."""
    from ..options import check_device, cuda_provider_options

    check_device(device)
    name = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if device == "cuda":
        ort.preload_dlls(directory="")
    if name not in ort.get_available_providers():
        raise RuntimeError(f"Required provider {name} is unavailable")
    return (
        [
            (
                name,
                {
                    **cuda_provider_options(device_index),
                    "cudnn_conv_use_max_workspace": "0",
                    "arena_extend_strategy": arena,
                },
            )
        ]
        if device == "cuda"
        else [name]
    )


def run_options(device, device_index=None):
    if device != "cuda":
        return None
    result = ort.RunOptions()
    result.add_run_config_entry("memory.enable_memory_arena_shrinkage", f"gpu:{device_index or 0}")
    return result


def session(path, device="cpu", opts=None, arena="kSameAsRequested", device_index=None):
    result = ort.InferenceSession(
        str(path), sess_options=opts or options(),
        providers=providers(device, arena, device_index),
    )
    # This controls session.run() error recovery. It does not prevent ORT from
    # assigning graph-shape plumbing to the CPU EP when CUDA is requested.
    result.disable_fallback()
    expected = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if result.get_providers()[0] != expected:
        from ..options import provider_failure

        raise RuntimeError(provider_failure(expected, device_index))
    return result


def _decoder_options(directory, threads=4):
    directory = Path(directory)
    metadata = json.loads((directory / "decoder_weights.json").read_text(encoding="utf-8"))
    opts = options(threads)
    keepalive = []
    for name, entry in metadata.items():
        array = np.memmap(
            directory / "decoder.weights",
            dtype=entry["dtype"],
            mode="r",
            offset=entry["offset"],
            shape=tuple(entry["shape"]),
        )
        value = ort.OrtValue.ortvalue_from_numpy(array)
        opts.add_initializer(name, value)
        keepalive.append((array, value))
    return opts, keepalive


def decoder_sessions(directory, device="cpu", threads=4):
    directory = Path(directory)
    providers(device)
    if device != "cpu":
        raise ValueError("Shared decoder sessions are CPU-only; phase CUDA sessions instead")
    opts, keepalive = _decoder_options(directory, threads)
    prefill = session(directory / "decoder_prefill.onnx", device, opts)
    step = session(directory / "decoder_step.onnx", device, opts)
    return prefill, step, keepalive


SHARED_DECODER_FILENAME = "decoder_shared.onnx"


STEP_INPUTS = ["token"] + [f"past_{kind}_{i}" for i in range(12) for kind in ("key", "value")]
UNIFIED_INPUTS = ["context", "tokens", *STEP_INPUTS[1:]]


def decoder_session(directory, graph, device="cpu", threads=4, arena="kSameAsRequested",
                    device_index=None):
    """One decoder graph. On CPU its weights are memory-mapped shared initializers."""
    directory = Path(directory)
    if device == "cpu":
        opts, keepalive = _decoder_options(directory, threads)
        return session(directory / graph, "cpu", opts), keepalive
    return session(directory / graph, device, options(threads), arena, device_index), []


class ONNXLLMBackend:
    """ONNX encoder and cached decoder sessions for single clips and batches.

    With decoder.onnx (the unified graph) one decoder session serves prefill and every
    step, so CUDA holds a single copy of the decoder weights. Older exports fall back to
    separate prefill and step graphs, whose CUDA sessions each hold a copy.

    By default every session stays loaded across calls, and on CUDA the K/V cache stays on
    the GPU between steps through I/O binding: only token ids go in and logits come out.
    low_memory=True keeps one session resident at a time and returns caches as NumPy arrays
    so small GPUs fit, at the cost of reloading weights for every clip.

    precision="fp16"/"bf16" loads the graphs in that subdirectory, whose MatMul weights are
    half precision (see fast_omniasr.precision). Their optional batched graphs use fp16 caches.
    """

    def __init__(self, directory, device="cpu", threads=4, low_memory=False, precision="fp32",
                 device_index=None):
        from ..options import check_device, check_device_index, check_flag, resolve_threads
        from ..precision import check_precision

        check_device(device)
        self.device_index = check_device_index(device_index, device)
        threads = resolve_threads(threads)
        check_flag("low_memory", low_memory)

        self.closed = False
        self.shared_cache = False
        self.directory = Path(directory)
        self.device = device
        self.threads = threads
        self.low_memory = low_memory
        self.precision = check_precision(precision, device)
        self.graphs = self.directory if precision == "fp32" else self.directory / precision
        self.arena = "kSameAsRequested" if low_memory else "kNextPowerOfTwo"
        providers(device)
        self.batched = (self.graphs / "decoder_batched.onnx").is_file()
        self.unified = (self.graphs / "decoder.onnx").is_file()
        self.encoder_session = self.prefill_session = self.step_session = None
        self.decoder = self.cache_gather = self.shared_decoder = None
        self.keepalive = []
        # Shrinking returns arena memory after every run; only phased sessions need it.
        self.run_options = run_options(device, self.device_index) if low_memory else None
        if precision == "fp32":
            graphs = ["decoder.onnx"] if self.unified else ["decoder_prefill.onnx", "decoder_step.onnx"]
            names = ["encoder.onnx", *graphs, "decoder.weights", "decoder_weights.json"]
        else:
            # Half-precision variants ship only the unified decoder, with weights beside it.
            names = ["encoder.onnx", "decoder.onnx"]
        for name in names:
            if not (self.graphs / name).is_file():
                raise FileNotFoundError(self.graphs / name)

    @property
    def bound(self):
        return self.device == "cuda" and not self.low_memory

    def _unload(self):
        """Drop every loaded session; they are re-created lazily on the next call.
        low_memory mode uses this to keep a single session resident at a time."""
        self.encoder_session = self.prefill_session = self.step_session = None
        self.decoder = self.cache_gather = self.shared_decoder = None
        self.keepalive = []
        gc.collect()

    def close(self):
        """Permanently release all sessions and their memory. Idempotent; later calls
        raise RuntimeError instead of silently reloading the graphs."""
        if getattr(self, "closed", False):
            return
        self.closed = True
        self._unload()
        release_freed_memory()

    def _check_open(self):
        if self.closed:
            raise RuntimeError("ONNXLLMBackend is closed")

    def encode(self, audio):
        self._check_open()
        if self.low_memory:
            self._unload()
        if self.encoder_session is None:
            self.encoder_session = session(
                self.graphs / "encoder.onnx", self.device, options(self.threads), self.arena,
                self.device_index,
            )
        context = self.encoder_session.run(
            ["context"], {"audio": np.ascontiguousarray(audio)}, self.run_options
        )[0]
        if self.low_memory:
            self.encoder_session = None
            gc.collect()
        return context

    def enable_shared_cache(self):
        path = self.graphs / SHARED_DECODER_FILENAME
        if not self.batched or not path.is_file():
            raise ValueError(f"shared_cache needs decoder_batched.onnx and {path.name}")
        self.shared_cache = True

    def batch_decoder(self, capacity):
        """Use an optional local shared-cache graph for greedy batches."""
        if not self.shared_cache:
            return self
        if self.shared_decoder is None:
            self.decoder = None
            self.keepalive = []
            if self.precision == "fp32":
                self.shared_decoder, self.keepalive = decoder_session(
                    self.graphs, SHARED_DECODER_FILENAME, "cpu", self.threads)
            else:
                self.shared_decoder = session(self.graphs / SHARED_DECODER_FILENAME,
                                              self.device, options(self.threads), self.arena,
                                              self.device_index)
        return SharedCacheBatch(
            self.shared_decoder, capacity, device=self.device, device_index=self.device_index or 0,
            select_cuda_rows=self._select_cuda_cache_rows,
        )

    def _initialize_unified(self, *, batch_request=False):
        if self.shared_decoder is not None:
            self.shared_decoder = None
            self.keepalive = []
        # BF16 rows close to a decision boundary are replayed on the original graph.
        # Drop the previous session before loading the other graph's shared weights.
        use_batched = self.batched and (batch_request or self.precision != "bf16")
        if self.decoder is not None and self._using_batched != use_batched:
            self.decoder = None
            self.keepalive = []
        if self.decoder is None:
            self._using_batched = use_batched
            name = "decoder_batched.onnx" if use_batched else "decoder.onnx"
            if self.precision == "fp32":
                self.decoder, self.keepalive = decoder_session(
                    self.directory, name, self.device, self.threads, self.arena,
                    self.device_index,
                )
            else:
                self.decoder = session(
                    self.graphs / name, self.device, options(self.threads), self.arena,
                    self.device_index,
                )
            inputs = self.decoder.get_inputs()
            expected = UNIFIED_INPUTS + (["key_padding", "position_ids"] if use_batched else [])
            if [value.name for value in inputs] != expected:
                raise ValueError("Invalid ONNX unified decoder input contract")
            hidden, (heads, dim) = inputs[0].shape[2], inputs[2].shape[2:]
            self.empty_context = np.zeros((1, 0, hidden), np.float32)
            dtype = np.float16 if use_batched and inputs[2].type == "tensor(float16)" else np.float32
            self.empty_cache = [np.zeros((1, 0, heads, dim), dtype)] * 24

    def initialize_decoder(self):
        self._check_open()
        if self.unified:
            self._initialize_unified()
            return
        if self.prefill_session is None:
            if self.device == "cpu":
                self.prefill_session, self.step_session, self.keepalive = decoder_sessions(
                    self.directory, self.device, self.threads
                )
            else:
                self.prefill_session = session(
                    self.directory / "decoder_prefill.onnx",
                    self.device,
                    options(self.threads),
                    self.arena,
                    self.device_index,
                )
                if not self.low_memory:
                    self.step_session = self._step()
            if [v.name for v in self.prefill_session.get_inputs()] != ["context", "bos"]:
                raise ValueError("Invalid ONNX prefill input contract")
            if self.step_session is not None and [
                v.name for v in self.step_session.get_inputs()
            ] != STEP_INPUTS:
                raise ValueError("Invalid ONNX step input contract")

    def _step(self):
        result = session(
            self.directory / "decoder_step.onnx", self.device, options(self.threads), self.arena,
            self.device_index,
        )
        if [value.name for value in result.get_inputs()] != STEP_INPUTS:
            raise ValueError("Invalid ONNX step input contract")
        return result

    def _run_bound(self, graph, host_inputs, device_inputs=()):
        """Run with logits copied to the host and every K/V output left on the GPU."""
        binding = graph.io_binding()
        for name, value in host_inputs.items():
            binding.bind_cpu_input(name, np.ascontiguousarray(value))
        for name, value in device_inputs:
            binding.bind_ortvalue_input(name, value)
        names = [value.name for value in graph.get_outputs()]
        binding.bind_output(names[0], "cpu")
        for name in names[1:]:
            binding.bind_output(name, "cuda", self.device_index or 0)
        graph.run_with_iobinding(binding)
        outputs = binding.get_outputs()
        return outputs[0].numpy(), outputs[1:]

    def _run_unified(self, context, tokens, cache):
        self._initialize_unified()
        if self._using_batched:
            rows = tokens.shape[0]
            past = 0 if cache is None else self.cache_length(cache)
            return self.run_batch(context, tokens, cache, np.zeros(rows, dtype=np.int64), past)
        return self._run_decoder(context, tokens, cache, {})

    @staticmethod
    def cache_length(cache):
        first = cache[0]
        shape = first.shape() if callable(first.shape) else first.shape
        return shape[1]

    def select_cache_rows(self, cache, rows):
        """Keep unfinished requests in their current memory domain."""
        if not self.bound:
            return [value[rows] for value in cache]
        return self._select_cuda_cache_rows(cache, rows)

    def _select_cuda_cache_rows(self, cache, rows):
        if self.cache_gather is None:
            precision = "fp16" if cache[0].data_type() == "tensor(float16)" else "fp32"
            path = Path(__file__).resolve().parents[1] / "assets" / f"llm_cache_gather_{precision}.onnx"
            self.cache_gather = session(path, self.device, options(self.threads), self.arena,
                                        self.device_index)
        binding = self.cache_gather.io_binding()
        indices = np.asarray(rows, dtype=np.int64)
        binding.bind_cpu_input("rows", indices)
        for i, value in enumerate(cache):
            binding.bind_ortvalue_input(f"cache_{i}", value)
            binding.bind_output(f"selected_{i}", "cuda", self.device_index or 0)
        self.cache_gather.run_with_iobinding(binding)
        return binding.get_outputs()

    def run_batch(self, context, tokens, cache, padding, past):
        self._initialize_unified(batch_request=True)
        end = past + context.shape[1] + tokens.shape[1]
        extra = {
            "key_padding": (np.arange(end) < padding[:, None])[:, None, None, :],
            "position_ids": np.maximum(np.arange(past, end, dtype=np.int64) - padding[:, None], 0),
        }
        return self._run_decoder(context, tokens, cache, extra)

    def _run_decoder(self, context, tokens, cache, extra):
        host = {"context": context, "tokens": tokens, **extra}
        device = []
        if cache is None:
            empty = self.empty_cache[0]
            shape = (tokens.shape[0], *empty.shape[1:])
            cache = [np.empty(shape, empty.dtype)] * len(self.empty_cache)
        for name, value in zip(UNIFIED_INPUTS[2:], cache, strict=True):
            if self.bound and not isinstance(value, np.ndarray):
                device.append((name, value))
            else:
                host[name] = value
        if self.bound:
            return self._run_bound(self.decoder, host, device)
        outputs = self.decoder.run(None, host, self.run_options)
        return outputs[0], outputs[1:]

    def prefill(self, context, bos):
        self._check_open()
        if self.unified:
            return self._run_unified(context, bos, None)
        self.initialize_decoder()
        if self.bound:
            return self._run_bound(self.prefill_session, {"context": context, "bos": bos})
        outputs = self.prefill_session.run(
            None, {"context": context, "bos": bos}, self.run_options
        )
        if self.device == "cuda":
            # Detach NumPy outputs from ORT-owned values before destroying the
            # prefill session and reclaiming its CUDA allocator.
            outputs = [np.array(value, copy=True) for value in outputs]
            self.prefill_session = None
            gc.collect()
            self.step_session = self._step()
        return outputs[0], outputs[1:]

    def decode_step(self, token, cache):
        self._check_open()
        if token.shape != (1, 1) or token.dtype != np.int64 or len(cache) != 24:
            raise ValueError("Expected one int64 token and 24 K/V tensors")
        if self.unified:
            self._initialize_unified()
            return self._run_unified(self.empty_context, token, cache)
        if self.step_session is None:
            if self.device == "cuda":
                raise RuntimeError("prefill() must initialize the CUDA step session")
            self.initialize_decoder()
        if self.bound:
            return self._run_bound(
                self.step_session, {"token": token}, zip(STEP_INPUTS[1:], cache, strict=True)
            )
        outputs = self.step_session.run(
            None,
            dict(zip(STEP_INPUTS, [token, *cache], strict=True)),
            self.run_options,
        )
        return outputs[0], outputs[1:]
