"""Compare published batched decoders with the original single-row graphs."""

import os
from pathlib import Path

import pytest
import soundfile as sf

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "fleurs"
MODEL_300M = ("omniASR-LLM-300M-v2-ONNX", "733a90f4b083ddc45a80235fba9491897e51f292")
MODEL_1B = ("omniASR-LLM-1B-v2-ONNX", "7a433ea964bb70050400ad668e61c73ffc3883ae")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("OMNIASR_REAL_MODELS") != "1",
                       reason="Set OMNIASR_REAL_MODELS=1 to run published models"),
]


@pytest.mark.parametrize(("device", "precision", "low_memory", "bundle"), [
    ("cpu", "fp32", False, MODEL_300M),
    ("cpu", "fp32", True, MODEL_300M),
    pytest.param("cuda", "fp16", False, MODEL_300M, marks=pytest.mark.cuda),
    pytest.param("cuda", "fp16", True, MODEL_300M, marks=pytest.mark.cuda),
    pytest.param("cuda", "bf16", False, MODEL_300M, marks=pytest.mark.cuda),
    pytest.param("cuda", "fp16", False, MODEL_1B, marks=pytest.mark.cuda),
])
def test_published_llm_batch_parity(device, precision, low_memory, bundle, monkeypatch):
    import onnxruntime as ort

    from fast_omniasr.llm import OmniASRLLM

    if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        if os.environ.get("OMNIASR_REQUIRE_GPU") == "1":
            pytest.fail("CUDAExecutionProvider is required")
        pytest.skip("CUDAExecutionProvider is unavailable")

    audio, sample_rate = sf.read(next(FIXTURES.glob("en_us_*.flac")), dtype="float32")
    assert sample_rate == 16000
    clips = [audio, audio[:len(audio) // 2]]
    name, revision = bundle

    def load():
        return OmniASRLLM.from_pretrained(
            f"EmreAkgul/{name}", revision=revision, device=device, precision=precision,
            low_memory=low_memory, cache_dir=os.environ.get("OMNIASR_CACHE_DIR"),
        )

    options = {"lang": "eng_Latn", "max_new_tokens": 128}
    with load() as original:
        assert original.onnx.batched
        original.onnx.batched = False
        serial = [original.transcribe(clip, **options) for clip in clips]
        beam = original.transcribe(clips[1], beam_size=2, **options)
    with load() as model:
        assert model.onnx.batched
        assert model.transcribe_batch(clips, **options) == serial
        if precision == "bf16":
            # BF16 uses the original decoder by default. Exercise the experimental
            # batch graph separately so this configuration still checks both paths.
            with monkeypatch.context() as scoped:
                scoped.setattr(model, "_use_batched_decoder", lambda: True)
                assert model.transcribe_batch(clips, **options) == serial
        assert model.transcribe(clips[1], beam_size=2, **options) == beam
    assert serial[0].stop_reason == "eos"
