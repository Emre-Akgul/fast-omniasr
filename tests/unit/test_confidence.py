"""Confidence follows emitted tokens, including after batching and beam selection."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from fast_omniasr import OmniASR
from fast_omniasr.llm import OmniASRLLM


def test_ctc_reports_emission_probability_and_word_mean():
    logits = np.array([[[3, 0, 0], [0, 2, 0], [0, 1, 0], [0, 0, 4]]], dtype=np.float32)
    model = object.__new__(OmniASR)
    model.backend = SimpleNamespace(infer=lambda _: logits)
    model.tokenizer = SimpleNamespace(decode=lambda _: "word", split_words=lambda ids: [range(len(ids))])
    audio = np.zeros(1360, dtype=np.float32)
    opts = {"word_timestamps": True, "confidence": True}
    result = model.transcribe_numpy(audio, **opts)
    assert result.token_ids == (1, 2)
    expected = [math.exp(score) / (2 + math.exp(score)) for score in (2, 4)]
    assert result.token_probabilities == pytest.approx(expected)
    assert result.avg_logprob == pytest.approx(np.log(expected).mean())
    assert result.words[0].probability == pytest.approx(np.mean(expected))
    assert model.transcribe_batch([audio, audio], **opts) == [result, result]
    assert model.transcribe_long(np.tile(audio, 2), chunk_length=0.085, **opts).avg_logprob == pytest.approx(
        result.avg_logprob)
    assert model.transcribe_numpy(audio).token_probabilities == ()


class Onnx:
    batched = True
    precision = "fp32"

    def encode(self, waveform):
        return np.zeros((1, 4, 4), dtype=np.float32)

    def prefill(self, context, bos):
        return np.array([[0., 3., -4.]]), []

    def decode_step(self, token, cache):
        return np.array([[0., -4., 3.]]), []

    def batch_decoder(self, capacity):
        return self

    def run_batch(self, context, tokens, cache, padding, past):
        return np.tile(self.decode_step(None, None)[0] if past else self.prefill(None, None)[0],
                       (len(tokens), 1)), []


def test_llm_confidence_matches_serial_batch_beam_and_long_form():
    model = object.__new__(OmniASRLLM)
    model.closed = False
    model.backend = "onnx"
    model.onnx = Onnx()
    model.config = {"bos_idx": 0, "eos_idx": 2, "max_seq_len": 12}
    model.tokenizer = SimpleNamespace(decode=lambda _: "word")
    model._language = lambda _: None
    audio = np.zeros(16000, dtype=np.float32)
    opts = {"lang": "eng_Latn", "confidence": True}
    result = model.transcribe(audio, **opts)
    assert result.token_ids == [1]
    score = 3 - math.log(1 + math.exp(3) + math.exp(-4))
    assert result.token_logprobs == pytest.approx((score,))
    assert result.avg_logprob == pytest.approx(score)
    assert model.transcribe(audio, beam_size=2, **opts) == result
    assert model.transcribe_batch([audio, audio], **opts) == [result, result]
    long = model.transcribe_long(np.tile(audio, 2), chunk_length=1, **opts)
    assert long.token_logprobs == pytest.approx((score, score))
    assert all(chunk.token_logprobs == result.token_logprobs for chunk in long.chunks)
    assert model.transcribe(audio, lang="eng_Latn").avg_logprob is None
