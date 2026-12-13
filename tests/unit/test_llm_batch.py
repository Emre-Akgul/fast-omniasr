"""Greedy batching with different prefix lengths and independent stop conditions."""

from types import SimpleNamespace

import numpy as np
import pytest

from fast_omniasr.llm import OmniASRLLM


def test_finished_rows_leave_the_cache_and_results_keep_input_order():
    model = object.__new__(OmniASRLLM)
    model.config = {"bos_idx": 0, "eos_idx": 2, "max_seq_len": 8}
    model.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    calls = []

    def run_batch(context, tokens, cache, padding, past):
        calls.append(tokens.shape[0])
        logits = np.zeros((tokens.shape[0], 8), dtype=np.float32)
        if not past:
            assert padding.tolist() == [1, 0, 2]
            assert context[:, :, 0].tolist() == [[0, 1, 1], [2, 2, 2], [0, 0, 3]]
            logits[np.arange(3), [2, 5, 6]] = 1
            cache = [np.arange(3)[:, None]]
        else:
            assert past == 4
            assert padding.tolist() == [0]
            assert cache[0].tolist() == [[1]]
            assert tokens.tolist() == [[5]]
            logits[0, 7] = 1
        return logits, cache

    model.onnx = SimpleNamespace(precision="fp32", run_batch=run_batch,
                                 select_cache_rows=lambda cache, rows: [v[rows] for v in cache])
    model.onnx.batch_decoder = lambda _: model.onnx
    contexts = [np.full((n, 1), value) for value, n in [(1, 2), (2, 3), (3, 1)]]
    results = model._decode_batch(contexts, [4, 8, 1], 1)
    assert calls == [3, 1]
    assert [r.token_ids for r in results] == [[], [5, 7], [6]]
    assert [r.stop_reason for r in results] == ["eos", "context_limit", "max_new_tokens"]


@pytest.mark.parametrize(("batched", "precision"), [(False, "fp32"), (True, "bf16")])
def test_legacy_and_bf16_models_use_single_clip_path(batched, precision):
    model = object.__new__(OmniASRLLM)
    model.backend = "onnx"
    model.onnx = SimpleNamespace(batched=batched, precision=precision)
    model.closed = False
    model._decode = lambda audio, limit, *_: (audio.shape[-1], limit)
    with pytest.warns(UserWarning):
        assert model.transcribe_batch([np.zeros(400), np.zeros(800)],
                                      max_new_tokens=np.array([1, 3])) == [(400, 1), (800, 3)]


def test_batch_validates_all_audio_before_encoding():
    model = object.__new__(OmniASRLLM)
    model.closed = False
    model.backend = "onnx"
    model.onnx = SimpleNamespace(batched=True, encode=lambda _: pytest.fail("encoded invalid batch"))
    with pytest.raises(ValueError, match="index 1"):
        model.transcribe_batch([np.zeros(400), np.zeros(1)])


@pytest.mark.parametrize("audio", ["file.wav", np.zeros(400)])
def test_batch_rejects_a_single_clip(audio):
    model = object.__new__(OmniASRLLM)
    model.closed = False
    with pytest.raises(TypeError, match="Wrap a single"):
        model.transcribe_batch(audio)


def test_empty_batch_checks_state_and_options():
    model = object.__new__(OmniASRLLM)
    model.closed = False
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.transcribe_batch([], max_new_tokens=0)
    assert model.transcribe_batch([]) == []
    model.closed = True
    with pytest.raises(RuntimeError, match="closed"):
        model.transcribe_batch([])


def test_bf16_tie_replays_only_the_uncertain_row_from_its_unpadded_context():
    from fast_omniasr.llm.runtime import LLMTranscription

    model = object.__new__(OmniASRLLM)
    model.config = {"bos_idx": 0, "eos_idx": 2, "max_seq_len": 8}
    model.tokenizer = SimpleNamespace(decode=str)
    scores = np.array([[1, 1, 0], [0, 0, 4]], dtype=np.float32)
    model.onnx = SimpleNamespace(precision="bf16", run_batch=lambda *args: (scores, []))
    model.onnx.batch_decoder = lambda _: model.onnx
    contexts = [np.ones((1, 1)), np.ones((2, 1))]
    calls = []

    def reference(context, limit, penalty):
        calls.append((context.shape, limit, penalty))
        return LLMTranscription("reference", [1], "max_new_tokens")

    model._decode_onnx_context = reference
    results = model._decode_batch(contexts, [1, 4], 1)
    assert calls == [((1, 1, 1), 1, 1)]
    assert [r.token_ids for r in results] == [[1], []]


def test_batch_size_groups_similar_lengths_and_restores_order():
    model = object.__new__(OmniASRLLM)
    model.closed = False
    model.backend = "onnx"
    model.onnx = SimpleNamespace(batched=True, precision="fp32",
                                 encode=lambda audio: np.ones((1, audio.size, 1)))
    groups = []

    def decode(contexts, limits, penalty):
        groups.append([len(context) for context in contexts])
        return limits

    model._decode_batch = decode
    with pytest.warns(UserWarning):
        results = model.transcribe_batch([np.zeros(n) for n in [800, 410, 900, 400, 700]],
                                        max_new_tokens=[1, 2, 3, 4, 5], batch_size=2)
    assert groups == [[400, 410], [700, 800], [900]]
    assert results == [1, 2, 3, 4, 5]
