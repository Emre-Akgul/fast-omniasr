from types import SimpleNamespace

import numpy as np
import pytest

from fast_omniasr.llm import DecodingSafeguards, OmniASRLLM
from fast_omniasr.llm.safeguards import banned_tokens


class RepeatingDecoder:
    batched = True
    precision = "fp32"
    prefills = 0

    def encode(self, waveform):
        return np.zeros((1, 4, 4), dtype=np.float32)

    def prefill(self, context, bos):
        self.prefills += 1
        return self.initial()

    @staticmethod
    def initial():
        return np.array([[-3., 3., -12.]], dtype=np.float32), []

    def decode_step(self, token, cache):
        return np.array([[-3., 3., 1.]], dtype=np.float32), []

    def batch_decoder(self, capacity):
        return self

    def run_batch(self, context, tokens, cache, padding, past):
        scores, cache = self.decode_step(tokens, cache) if past else self.initial()
        return np.tile(scores, (len(tokens), 1)), cache


@pytest.fixture
def model():
    model = object.__new__(OmniASRLLM)
    model.closed = False
    model.backend = "onnx"
    model.onnx = RepeatingDecoder()
    model.config = {"bos_idx": 0, "eos_idx": 2, "max_seq_len": 40}
    model.tokenizer = SimpleNamespace(decode=lambda tokens: "repeat " * len(tokens))
    model._language = lambda _: None
    return model


def test_ngram_blocking_keeps_eos_available():
    assert banned_tokens([1, 2, 3, 1, 2], 3, eos=9) == [3]
    assert banned_tokens([1, 2, 3, 1, 2], 3, eos=3) == []
    assert set(banned_tokens([1, 2, 1], 1, eos=3)) == {1, 2}
    assert banned_tokens([1, 2], 3, eos=3) == []


def test_no_repeat_ngram_across_entry_points(model):
    audio = np.zeros(16000)
    defaults = {"lang": "eng_Latn", "max_new_tokens": 8}
    options = {**defaults, "safeguards": DecodingSafeguards(no_repeat_ngram_size=2)}
    assert model.transcribe(audio, **defaults).token_ids == [1] * 8
    clip = model.transcribe(audio, **options)
    assert clip.token_ids == [1, 1]
    assert clip.stop_reason == "eos"
    assert clip.safeguards_triggered == ("no_repeat_ngram",)
    assert model.transcribe_batch([audio, audio], **options) == [clip, clip]
    long = model.transcribe_long(np.tile(audio, 2), chunk_length=1, **options)
    assert long.token_ids == clip.token_ids * 2
    assert long.safeguards_triggered == clip.safeguards_triggered
    assert all(chunk.safeguards_triggered == clip.safeguards_triggered for chunk in long.chunks)
    beam = model.transcribe(audio, beam_size=3, **options)
    pairs = list(zip(beam.token_ids, beam.token_ids[1:]))
    assert len(set(pairs)) == len(pairs)
    assert "no_repeat_ngram" in beam.safeguards_triggered


@pytest.mark.parametrize("batch", [False, True])
def test_thresholds_trigger_beam_retry(model, batch):
    audio = np.zeros(16000)
    options = {"lang": "eng_Latn", "max_new_tokens": 24, "safeguards": DecodingSafeguards(
        compression_ratio_threshold=2, avg_logprob_threshold=-0.01, fallback_beam_size=2)}
    results = (model.transcribe_batch([audio, audio], **options) if batch
               else [model.transcribe(audio, **options)])
    assert model.onnx.prefills == 2
    for result in results:
        assert result.fallback_used
        assert result.safeguards_triggered == ("compression_ratio", "avg_logprob")
        assert result.avg_logprob is not None


def test_check_can_mark_without_retry(model):
    safeguards = DecodingSafeguards(avg_logprob_threshold=0)
    result = model.transcribe(np.zeros(800), lang="eng_Latn", max_new_tokens=4, safeguards=safeguards)
    assert result.safeguards_triggered == ("avg_logprob",)
    assert not result.fallback_used
    assert model.onnx.prefills == 1


@pytest.mark.parametrize("options", [{"no_repeat_ngram_size": -1}, {"avg_logprob_threshold": 1},
                                    {"compression_ratio_threshold": 0}, {"fallback_beam_size": 2}])
def test_invalid_safeguard_config(options):
    with pytest.raises(ValueError):
        DecodingSafeguards(**options)
