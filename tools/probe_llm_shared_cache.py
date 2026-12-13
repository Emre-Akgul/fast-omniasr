"""Compare batched decoder outputs with an experimental shared K/V buffer on CPU."""

import argparse
import json
import os
import statistics
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from fast_omniasr.llm.onnx_backend import SHARED_DECODER_FILENAME, _decoder_options


@contextmanager
def temporary_graph(directory):
    # ONNX reopens the filename. Close the temporary descriptor first on Windows.
    fd, name = tempfile.mkstemp(suffix=".onnx", dir=directory)
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def export(source, output, *, right_padded=False):
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    inputs = {value.name: value for value in graph.input}
    if not {"context", "tokens", "key_padding", "position_ids"} <= inputs.keys():
        raise ValueError("Expected a published batched decoder")
    cache = [value for value in graph.input if value.name.startswith("past_")]
    cache_types = {value.type.tensor_type.elem_type for value in cache}
    if cache_types == {TensorProto.FLOAT16}:
        half_cache = True
    elif cache_types == {TensorProto.FLOAT}:
        half_cache = False
    else:
        raise ValueError("Expected a homogeneous FP32 or FP16 cache")
    heads = cache[0].type.tensor_type.shape.dim[2].dim_value
    producers = {out: node for node in graph.node for out in node.output}
    layers = [node for node in graph.node if node.op_type == "Softmax"]
    if len(cache) != 2 * len(layers):
        raise ValueError("Expected one attention operation per K/V pair")

    def producer(name, op):
        node = producers[name]
        if node.op_type != op:
            raise ValueError(f"Expected {op} producing {name}, found {node.op_type}")
        return node

    def before_cast(name):
        node = producers[name]
        return node.input[0] if node.op_type == "Cast" else name

    attend = {node.input[0]: node for node in graph.node if node.op_type == "MatMul"}
    transposes = {node.input[0]: node for node in graph.node if node.op_type == "Transpose"}
    reshapes = {node.input[0]: node for node in graph.node if node.op_type == "Reshape"}
    replacements = {}
    for i, softmax in enumerate(layers):
        # Recover the three tensors just before the batched export transposes them
        # for attention. Q and K already have rotary positions applied.
        score = producer(softmax.input[0], "Where")
        scaled = producer(score.input[2], "Mul")
        dot = producer(scaled.input[0], "MatMul")
        query = producer(dot.input[0], "Transpose").input[0]
        attention = attend[softmax.output[0]]
        reshape = reshapes[transposes[attention.output[0]].output[0]]
        cache_values = [producer(name, "Transpose").input[0]
                        for name in (dot.input[1], attention.input[1])]
        if half_cache:
            cache_values = [producer(name, "Cast").input[0] for name in cache_values]
        joins = [producer(name, "Concat") for name in cache_values]
        past = [f"past_{kind}_{i}" for kind in ("key", "value")]
        if [join.input[0] for join in joins] != past:
            raise ValueError(f"Unexpected cache order in decoder layer {i}")
        qkv = [f"shared_{kind}_{i}" for kind in ("q", "k", "v")]
        nodes = []
        attention_output = reshape.output[0]
        if half_cache:
            nodes.append(helper.make_node("Cast", [query], [f"shared_query_half_{i}"],
                                          to=TensorProto.FLOAT16))
            query = f"shared_query_half_{i}"
            attention_output += "_shared_half"
        nodes.extend(helper.make_node("Reshape", [value, "shared_qkv_shape"], [name])
                     for value, name in zip([query, *(join.input[1] for join in joins)], qkv,
                                            strict=True))
        attention_inputs = [*qkv, *past, "sequence_ends", "total_length"]
        if not right_padded:
            attention_inputs += ["", "", "", "padding_bias"]
        nodes.append(helper.make_node(
            "GroupQueryAttention", attention_inputs,
            [attention_output, f"present_key_{i}", f"present_value_{i}"],
            domain="com.microsoft", num_heads=heads, kv_num_heads=heads,
        ))
        if half_cache:
            nodes.append(helper.make_node("Cast", [attention_output], [reshape.output[0]],
                                          to=TensorProto.FLOAT))
        replacements[reshape.output[0]] = nodes

    if right_padded:
        joined = next(node for node in graph.node
                      if node.op_type == "Concat" and node.input[0] == "context")
        joined_value = joined.output[0]
        # Place BOS immediately after each row's audio, before its right padding.
        replacements[joined_value] = [
            helper.make_node("Concat", list(joined.input), ["unpacked_prompt"], axis=1),
            helper.make_node("GatherND", ["unpacked_prompt", "prompt_indices"],
                                     [joined_value], batch_dims=1),
        ]
        projection = producer(before_cast(producer("logits", "Identity").input[0]), "MatMul")
        last = producer(before_cast(projection.input[0]), "Gather")
        replacements[last.output[0]] = [
            helper.make_node("GatherND", [last.input[0], "last_positions"], list(last.output),
                             batch_dims=1),
        ]
    nodes = {}
    for node in graph.node:
        if node.output[0] in replacements:
            for replacement in replacements[node.output[0]]:
                nodes.update((out, replacement) for out in replacement.output)
        else:
            nodes.update((out, node) for out in node.output)
    needed = set()
    ordered = []

    def visit(name):
        if name in needed:
            return
        needed.add(name)
        if name in nodes:
            node = nodes[name]
            needed.update(node.output)
            for arg in node.input:
                visit(arg)
            ordered.append(node)

    for value in graph.output:
        visit(value.name)
    del graph.node[:]
    graph.node.extend(ordered)
    constants = [value for value in graph.initializer if value.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(constants)
    graph.initializer.append(numpy_helper.from_array(np.array([0, 0, -1], np.int64),
                                                     "shared_qkv_shape"))
    args = [value for value in graph.input if value.name in needed]
    del graph.input[:]
    graph.input.extend(args)
    graph.input.extend([
        helper.make_tensor_value_info("sequence_ends", TensorProto.INT32, ["batch"]),
        helper.make_tensor_value_info("total_length", TensorProto.INT32, []),
    ])
    if right_padded:
        graph.input.extend([
            helper.make_tensor_value_info("prompt_indices", TensorProto.INT64, ["batch", "query", 1]),
            helper.make_tensor_value_info("last_positions", TensorProto.INT64, ["batch", 1]),
        ])
    else:
        graph.input.append(helper.make_tensor_value_info(
            "padding_bias", TensorProto.FLOAT16 if half_cache else TensorProto.FLOAT,
            ["batch", 1, "query", "total"]))
    for value in [*graph.input, *graph.output]:
        if value.name.startswith(("past_", "present_")):
            dims = value.type.tensor_type.shape.dim
            dims[1].dim_value = heads
            dims[2].dim_param = "capacity"
    graph.ClearField("value_info")
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, output)


def compare(directory, steps, prefix_lengths=(11, 17), *, right_padded=False, device="cpu"):
    source = directory / "decoder_batched.onnx"
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"ONNX Runtime provider unavailable: {provider}")
    if device == "cuda":
        signature = onnx.load(source, load_external_data=False).graph.input
        if not right_padded or signature[2].type.tensor_type.elem_type != TensorProto.FLOAT16:
            raise ValueError("The CUDA probe requires right padding and an FP16 cache")
        ort.preload_dlls()
    # Keep external-data paths relative to the same weight directory.
    with (temporary_graph(directory) as output,
          tempfile.TemporaryDirectory(prefix="shared-cache-profile-") as profiles):
        export(source, output, right_padded=right_padded)
        if device == "cpu" and (directory / "decoder_weights.json").is_file():
            opts, _keepalive = _decoder_options(directory)
        else:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.add_session_config_entry("session.disable_prepacking", "1")
        if device == "cuda":
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(profiles) / "growing-cache")
        reference = ort.InferenceSession(str(source), opts, providers=[provider])
        if device == "cuda":
            opts.profile_file_prefix = str(Path(profiles) / "shared-cache")
        experiment = ort.InferenceSession(str(output), opts, providers=[provider])
        for session in (reference, experiment):
            session.disable_fallback()
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"ONNX Runtime could not initialize {provider}")
        cache_names = [value.name for value in reference.get_inputs()
                       if value.name.startswith("past_")]
        cache_input = reference.get_inputs()[2]
        _, _, heads, width = cache_input.shape
        half_cache = cache_input.type == "tensor(float16)"
        cache_dtype = np.dtype("float16" if half_cache else "float32")
        atol, rtol = (1e-2, 6e-3) if half_cache else (5e-4, 1e-3)
        hidden = reference.get_inputs()[0].shape[-1]
        lengths = np.array(prefix_lengths, dtype=np.int64)
        prefix = int(max(lengths))
        capacity = prefix + steps
        offsets = prefix - lengths
        rng = np.random.default_rng(9)
        context = rng.normal(size=(2, prefix, hidden)).astype(np.float32)
        right_context = np.zeros_like(context)
        for row, (offset, length) in enumerate(zip(offsets, lengths, strict=True)):
            context[row, :offset] = 0
            right_context[row, :length] = context[row, offset:]
        token = np.zeros((2, 1), np.int64)
        initial = [np.empty((2, 0, heads, width), cache_dtype) for _ in cache_names]
        buffers = [ort.OrtValue.ortvalue_from_numpy(
            np.zeros((2, heads, capacity, width), dtype=cache_dtype), device)
                   for _ in cache_names]
        worst = 0.0
        strict_logit_violations = logit_count = 0
        reference_times, shared_times = [], []
        reference_cache_bytes = []
        for step in range(steps):
            past = 0 if not step else prefix + step
            total = prefix + step + 1
            queries = np.arange(past, total)
            keys = np.arange(total)
            padding = (keys < offsets[:, None])[:, None, None, :]
            positions = np.maximum(queries - offsets[:, None], 0)
            inputs = {"context": context, "tokens": token, "position_ids": positions}
            reference_inputs = {**inputs, "key_padding": padding}
            if device == "cuda":
                reference_binding = reference.io_binding()
                reference_binding.bind_output("logits", "cpu")
                for name, value in reference_inputs.items():
                    reference_binding.bind_cpu_input(name, np.ascontiguousarray(value))
                for name, value in zip(cache_names, initial, strict=True):
                    if step:
                        reference_binding.bind_ortvalue_input(name, value)
                    else:
                        reference_binding.bind_cpu_input(name, value)
                    reference_binding.bind_output(name.replace("past_", "present_"), "cuda", 0)
                start = time.perf_counter()
                reference.run_with_iobinding(reference_binding)
                reference_times.append(time.perf_counter() - start)
                reference_logits, *initial = reference_binding.get_outputs()
                expected = reference_logits.numpy()
            else:
                feeds = {**reference_inputs, **dict(zip(cache_names, initial, strict=True))}
                start = time.perf_counter()
                expected, *initial = reference.run(None, feeds)
                reference_times.append(time.perf_counter() - start)
            reference_cache_bytes.append(len(cache_names) * 2 * total * heads * width
                                         * cache_dtype.itemsize)
            io = experiment.io_binding()
            io.bind_output("logits", "cpu")
            if right_padded:
                physical = np.arange(total - past, dtype=np.int64)
                indices = np.broadcast_to(physical, (2, len(physical)))
                if not step:
                    split = lengths[:, None]
                    indices = np.where(indices == split, prefix,
                                       np.where(indices > split, indices - 1, indices))
                inputs.update(
                    context=right_context if not step else right_context[:, :0],
                    position_ids=(np.broadcast_to(physical, indices.shape) if not step
                                  else (lengths + step)[:, None]),
                    prompt_indices=indices[:, :, None],
                    last_positions=lengths[:, None] if not step else np.zeros((2, 1), np.int64),
                    sequence_ends=(lengths + step).astype(np.int32),
                )
            else:
                inputs["padding_bias"] = np.where(
                    padding & (queries[:, None] != keys), -np.inf, 0).astype(cache_dtype)
                inputs["sequence_ends"] = np.full(2, total - 1, np.int32)
            inputs["total_length"] = np.array(total, np.int32)
            for name, value in inputs.items():
                io.bind_cpu_input(name, np.ascontiguousarray(value) if value.ndim else value)
            for name, buffer in zip(cache_names, buffers, strict=True):
                io.bind_ortvalue_input(name, buffer)
                io.bind_ortvalue_output(name.replace("past_", "present_"), buffer)
            start = time.perf_counter()
            experiment.run_with_iobinding(io)
            shared_times.append(time.perf_counter() - start)
            result = io.get_outputs()
            for actual, buffer in zip(result[1:], buffers, strict=True):
                assert actual.data_ptr() == buffer.data_ptr()
            for actual, reference_cache in (zip(result[1:], initial, strict=True)
                                            if step in (0, steps - 1) else ()):
                actual_cache = actual.numpy()[:, :, :total].transpose(0, 2, 1, 3)
                wanted = reference_cache.numpy() if device == "cuda" else reference_cache
                if right_padded:
                    for row, offset in enumerate(offsets):
                        np.testing.assert_allclose(actual_cache[row, :total - offset],
                                                   wanted[row, offset:], rtol=rtol, atol=atol)
                else:
                    np.testing.assert_allclose(actual_cache, wanted, rtol=rtol, atol=atol)
            logits = result[0].numpy()
            worst = max(worst, float(np.max(np.abs(logits - expected))))
            strict_logit_violations += int(np.count_nonzero(
                ~np.isclose(logits, expected, rtol=rtol, atol=atol)))
            logit_count += logits.size
            # The fused CUDA kernel rounds intermediate FP16 values differently.
            # Count deviations from the original tolerance and require exact greedy tokens.
            logits_atol = 2 * atol if half_cache and device == "cuda" else atol
            np.testing.assert_allclose(logits, expected, rtol=rtol, atol=logits_atol)
            np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1))
            token = expected.argmax(axis=1)[:, None]
            context = context[:, :0]
            if device == "cuda" and step == min(1, steps - 1):
                reference.end_profiling()
                events = json.loads(Path(experiment.end_profiling()).read_text())
                kernels = [event["args"].get("provider") for event in events
                           if event.get("args", {}).get("op_name") == "GroupQueryAttention"
                           and event["name"].endswith("_kernel_time")]
                if not kernels or any(kernel != provider for kernel in kernels):
                    raise RuntimeError("The shared-cache attention did not run entirely on CUDA")
        timed_start = 2 if device == "cuda" else 1
        return {
            "device": device,
            "onnxruntime": ort.__version__,
            "threads": 4,
            "prefix_lengths": list(prefix_lengths),
            "padding": "right" if right_padded else "left",
            "token_checks_matched": 2 * steps,
            "max_abs_logit_difference": worst,
            "logits_checked": logit_count,
            "logits_outside_strict_tolerance": strict_logit_violations,
            "reference_prefill_seconds": reference_times[0],
            "shared_prefill_seconds": shared_times[0],
            "reference_decode_median_seconds": (statistics.median(reference_times[timed_start:])
                                                if steps > timed_start else None),
            "shared_decode_median_seconds": (statistics.median(shared_times[timed_start:])
                                             if steps > timed_start else None),
            "timed_decode_steps": max(0, steps - timed_start),
            "reference_cache_bytes_after_prefill": reference_cache_bytes[0],
            "reference_cache_bytes_at_end": reference_cache_bytes[-1],
            "static_capacity_positions": capacity,
            "cache_dtype": cache_dtype.name,
            "static_cache_bytes": len(buffers) * 2 * heads * capacity * width * cache_dtype.itemsize,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--prefix-lengths", nargs=2, type=int, default=(11, 17))
    parser.add_argument("--right-padded", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--export-shared", action="store_true",
                        help="Generate a local decoder_shared.onnx beside the source graph and exit")
    args = parser.parse_args()
    if args.export_shared:
        source = args.directory / "decoder_batched.onnx"
        with temporary_graph(args.directory) as temporary:
            export(source, temporary, right_padded=True)
            os.link(temporary, args.directory / SHARED_DECODER_FILENAME)
        print(args.directory / SHARED_DECODER_FILENAME)
        raise SystemExit(0)
    if args.steps < 1:
        parser.error("--steps must be positive")
    if min(args.prefix_lengths) < 1:
        parser.error("--prefix-lengths must be positive")
    config_path = args.directory / "config.json"
    if config_path.is_file():
        context_limit = json.loads(config_path.read_text())["max_seq_len"]
        if max(args.prefix_lengths) + args.steps > context_limit:
            parser.error("The prefix and decoding steps exceed the model context limit")
    print(json.dumps(compare(args.directory, args.steps, args.prefix_lengths,
                             right_padded=args.right_padded, device=args.device), indent=2))
