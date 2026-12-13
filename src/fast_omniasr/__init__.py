"""Standalone OmniASR runtime. Conversion dependencies are deliberately separate."""
from .beam_search import BeamSearchDecoder, CharacterKenLM
from .model import OmniASR, Transcription, TranscriptionChunk, Word
from .results import TranscriptionChunkResult, TranscriptionResult
from .tensorrt_builder import TensorRTBuildOptions

__all__ = ["BeamSearchDecoder", "CharacterKenLM", "OmniASR", "TensorRTBuildOptions", "Transcription",
           "TranscriptionChunk", "TranscriptionChunkResult", "TranscriptionResult", "Word",
           "from_pretrained"]


def from_pretrained(repo_id: str, *, kind: str | None = None, **kwargs):
    """Load the CTC or LLM runtime for a Hub model. Pass kind for custom repo names."""
    if kind is None:
        name = repo_id.rsplit("/", 1)[-1].lower()
        for candidate in ("ctc", "llm"):
            if name.startswith(f"omniasr-{candidate}-"):
                kind = candidate
                break
    if kind == "ctc":
        return OmniASR.from_pretrained(repo_id, **kwargs)
    if kind == "llm":
        from .llm import OmniASRLLM

        return OmniASRLLM.from_pretrained(repo_id, **kwargs)
    raise ValueError("Specify kind='ctc' or kind='llm' for this model repository")
