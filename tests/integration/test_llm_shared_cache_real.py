"""Exercise FP16 shared-cache decoding and row compaction on published speech assets."""

import importlib.util
import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPO = "EmreAkgul/omniASR-LLM-300M-v2-ONNX"
REVISION = "733a90f4b083ddc45a80235fba9491897e51f292"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.cuda,
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("OMNIASR_REAL_MODELS") != "1",
                       reason="Set OMNIASR_REAL_MODELS=1 to run published models"),
]


@pytest.mark.parametrize("low_memory", [False, True])
def test_fp16_shared_cache_matches_growing_cache_on_speech(low_memory):
    import onnxruntime as ort

    from fast_omniasr.llm import OmniASRLLM

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        if os.environ.get("OMNIASR_REQUIRE_GPU") == "1":
            pytest.fail("CUDAExecutionProvider is required")
        pytest.skip("CUDAExecutionProvider is unavailable")

    spec = importlib.util.spec_from_file_location(
        "shared_cache_probe", ROOT / "tools" / "probe_llm_shared_cache.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    clips = sorted((ROOT / "tests" / "fixtures" / "fleurs").glob("*.flac"))
    assert len(clips) == 3
    options = {"lang": "eng_Latn", "max_new_tokens": [3, 32, 64]}
    with OmniASRLLM.from_pretrained(REPO, revision=REVISION, device="cuda", precision="fp16",
                                   cache_dir=os.environ.get("OMNIASR_CACHE_DIR"),
                                   low_memory=low_memory) as original:
        published = original.directory
        expected = original.transcribe_batch(clips, **options)
    with tempfile.TemporaryDirectory(prefix="shared-cache-test-", dir=published.parent) as temp:
        bundle = Path(temp)
        (bundle / "fp16").mkdir()
        for item in [*published.iterdir(), *(published / "fp16").iterdir()]:
            if item.is_file():
                os.link(item, bundle / item.relative_to(published))
        probe.export(bundle / "fp16" / "decoder_batched.onnx",
                     bundle / "fp16" / "decoder_shared.onnx", right_padded=True)
        with OmniASRLLM(bundle, backend="onnx", device="cuda", precision="fp16",
                        shared_cache=True, low_memory=low_memory) as model:
            assert model.transcribe_batch(clips, **options) == expected
            assert model.onnx.shared_decoder is not None
            assert model.onnx.cache_gather is not None
