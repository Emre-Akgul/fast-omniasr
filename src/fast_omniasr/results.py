"""Fields shared by CTC and LLM transcription results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Word


class TranscriptionChunkResult:
    """A decoded span, with positions in seconds in the original recording."""

    start: float
    end: float
    text: str
    token_ids: Sequence[int]
    words: tuple[Word, ...] = ()
    token_times: tuple[tuple[float, float], ...] = ()
    avg_logprob: float | None = None


class TranscriptionResult:
    """Common fields for either runtime, with empty timing when unavailable."""

    text: str
    token_ids: Sequence[int]
    chunks: tuple[TranscriptionChunkResult, ...]
    words: tuple[Word, ...] = ()
    token_times: tuple[tuple[float, float], ...] = ()
    avg_logprob: float | None = None
