import io
import wave
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from fast_omniasr import (
    OmniASR,
    TranscriptionChunkResult,
    TranscriptionResult,
    from_pretrained,
)
from fast_omniasr.llm import LLMTranscription, OmniASRLLM


def noise(samples):
    return np.random.default_rng(9).uniform(-0.8, 0.8, samples).astype(np.float32)


def ctc():
    model = object.__new__(OmniASR)
    model.backend = SimpleNamespace(batched=False, infer=lambda _: np.array([[[0., 1.]]]))
    model.tokenizer = SimpleNamespace(decode=str)
    return model


def llm():
    model = object.__new__(OmniASRLLM)
    model._decode = lambda waveform, *_: LLMTranscription(str(waveform.shape[1]), [1], "eos")
    return model


@pytest.mark.parametrize("factory", [ctc, llm])
def test_transcribe_accepts_path_stream_and_array(factory, tmp_path):
    samples = (32767 * noise(800)).astype(np.int16)
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(samples.tobytes())
    with pytest.warns(UserWarning) if factory is llm else nullcontext():
        results = [factory().transcribe(audio=audio, sample_rate=16000)
                   for audio in (path, io.BytesIO(path.read_bytes()), samples)]
    assert all(isinstance(result, TranscriptionResult) for result in results)
    assert results[0] == results[1] == results[2]
    assert results[0].words == results[0].token_times == results[0].chunks == ()
    assert results[0].avg_logprob is None


def test_ctc_old_entry_points_warn_and_still_transcribe(tmp_path):
    samples = noise(800)
    with pytest.warns(DeprecationWarning, match="transcribe_numpy"):
        result = ctc().transcribe_numpy(samples)
    assert result == ctc().transcribe(samples)
    with pytest.warns(DeprecationWarning, match="path="), pytest.raises(FileNotFoundError):
        ctc().transcribe(path=tmp_path / "missing.wav")


def test_both_runtimes_expose_common_chunk_results():
    waveform = noise(32000)
    ctc_result = ctc().transcribe_long(waveform, chunk_length=1)
    with pytest.warns(UserWarning):
        llm_result = llm().transcribe_long(waveform, chunk_length=1)
    for result in (ctc_result, llm_result):
        assert len(result.chunks) == 2
        assert all(isinstance(chunk, TranscriptionChunkResult) for chunk in result.chunks)


@pytest.mark.parametrize("name,kind,model", [
    ("OmniASR-CTC-300M-ONNX", None, OmniASR),
    ("OmniASR-LLM-300M-ONNX", None, OmniASRLLM),
    ("custom", "llm", OmniASRLLM),
])
def test_shared_loader_dispatches(monkeypatch, name, kind, model):
    monkeypatch.setattr(model, "from_pretrained", lambda repo, **kw: (repo, kw))
    repo = "owner/" + name
    assert from_pretrained(repo, kind=kind, local_files_only=True) == (
        repo, {"local_files_only": True})
