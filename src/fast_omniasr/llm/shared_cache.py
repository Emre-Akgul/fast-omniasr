"""Experimental batch decoding with caller-owned ONNX Runtime K/V buffers."""

import numpy as np
import onnxruntime as ort


class SharedCacheBatch:
    """One batch owns its buffers, which the decoder updates through I/O binding."""

    def __init__(self, decoder, capacity, *, device="cpu", device_index=0, select_cuda_rows=None):
        self.decoder = decoder
        self.capacity = int(capacity)
        self.device = device
        self.device_index = device_index
        self.select_cuda_rows = select_cuda_rows
        inputs = decoder.get_inputs()
        self.past_names = [item.name for item in inputs if item.name.startswith("past_")]
        self.present_names = [name.replace("past_", "present_", 1) for name in self.past_names]
        expected = [
            "context", "tokens", *self.past_names, "position_ids", "sequence_ends",
            "total_length", "prompt_indices", "last_positions",
        ]
        if ([item.name for item in inputs] != expected or not self.past_names or
                [item.name for item in decoder.get_outputs()] != ["logits", *self.present_names]):
            raise ValueError("Invalid ONNX shared-cache decoder contract")
        cache_types = {item.type for item in inputs[2:2 + len(self.past_names)]}
        if cache_types == {"tensor(float16)"}:
            self.dtype = np.float16
        elif cache_types == {"tensor(float)"}:
            self.dtype = np.float32
        else:
            raise ValueError("Invalid ONNX shared-cache decoder cache type")
        self.heads, self.width = inputs[2].shape[1], inputs[2].shape[3]

    def select_cache_rows(self, cache, rows):
        # Compact only when a request finishes. Ordinary steps reuse each allocation.
        if self.device == "cuda":
            return self.select_cuda_rows(cache, rows)
        return [np.ascontiguousarray(value[rows]) for value in cache]

    def run_batch(self, context, tokens, cache, padding, past):
        rows, width, hidden = context.shape
        if past == 0:
            lengths = width - padding
            if np.any(lengths + 1 > self.capacity):
                raise ValueError("Audio prefix exceeds shared-cache capacity")
            right_context = np.zeros((rows, width, hidden), dtype=context.dtype)
            for row, (left, length) in enumerate(zip(padding, lengths, strict=True)):
                right_context[row, :length] = context[row, left:]
            context = right_context
            physical = np.arange(width + 1, dtype=np.int64)
            prompt_indices = np.where(physical == lengths[:, None], width,
                                      np.where(physical > lengths[:, None], physical - 1, physical))
            positions = np.broadcast_to(physical, prompt_indices.shape)
            last = lengths
            shape = (rows, self.heads, self.capacity, self.width)
            if self.device == "cuda":
                empty = np.zeros(shape, dtype=self.dtype)
                cache = [ort.OrtValue.ortvalue_from_numpy(empty, "cuda", self.device_index)
                         for _ in self.past_names]
            else:
                cache = [np.zeros(shape, dtype=self.dtype) for _ in self.past_names]
        else:
            positions = (past - padding)[:, None]
            prompt_indices = np.zeros((rows, 1), dtype=np.int64)
            last = prompt_indices[:, 0]

        ends = (past + width - padding).astype(np.int32)
        if int(np.max(ends)) >= self.capacity:
            raise ValueError("Decoding exceeded shared-cache capacity")
        inputs = {
            "context": context,
            "tokens": tokens,
            "position_ids": positions,
            "sequence_ends": ends,
            "total_length": np.array(np.max(ends) + 1, dtype=np.int32),
            "prompt_indices": prompt_indices[:, :, None],
            "last_positions": last[:, None],
        }
        binding = self.decoder.io_binding()
        # Bind a scalar directly. ascontiguousarray would turn it into shape (1,).
        inputs = {name: np.require(value, requirements=["C"]) for name, value in inputs.items()}
        for name, value in inputs.items():
            binding.bind_cpu_input(name, value)
        binding.bind_output("logits", "cpu")
        buffers = (cache if self.device == "cuda" else
                   [ort.OrtValue.ortvalue_from_numpy(value) for value in cache])
        for past_name, present_name, buffer in zip(
                self.past_names, self.present_names, buffers, strict=True):
            binding.bind_ortvalue_input(past_name, buffer)
            binding.bind_ortvalue_output(present_name, buffer)
        self.decoder.run_with_iobinding(binding)
        return binding.get_outputs()[0].numpy(), cache
