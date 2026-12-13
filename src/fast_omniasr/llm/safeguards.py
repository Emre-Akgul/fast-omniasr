"""Opt-in limits and retry thresholds for LLM transcriptions."""

import math
import numbers
import zlib
from dataclasses import dataclass

import numpy as np

from ..options import check_beam_size


@dataclass(frozen=True)
class DecodingSafeguards:
    """Configure per-clip or per-chunk LLM safeguards.

    An optional fallback beam is used once after greedy decoding fails a threshold.
    A value of zero for no_repeat_ngram_size disables token n-gram blocking.
    """

    no_repeat_ngram_size: int = 0
    compression_ratio_threshold: float | None = None
    avg_logprob_threshold: float | None = None
    fallback_beam_size: int | None = None

    def __post_init__(self):
        size = self.no_repeat_ngram_size
        if (isinstance(size, (bool, np.bool_)) or not isinstance(size, numbers.Integral)
                or size < 0):
            raise ValueError("no_repeat_ngram_size must be a non-negative integer")
        if self.fallback_beam_size is not None:
            beam_size = check_beam_size(self.fallback_beam_size)
            if beam_size < 2:
                raise ValueError("fallback_beam_size must be at least 2")
            if self.compression_ratio_threshold is None and self.avg_logprob_threshold is None:
                raise ValueError("fallback_beam_size requires a decoding threshold")
        for name in ("compression_ratio_threshold", "avg_logprob_threshold"):
            value = getattr(self, name)
            if value is None:
                continue
            if (not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_))
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be a finite number")
        if self.compression_ratio_threshold is not None and self.compression_ratio_threshold <= 0:
            raise ValueError("compression_ratio_threshold must be positive")
        if self.avg_logprob_threshold is not None and self.avg_logprob_threshold > 0:
            raise ValueError("avg_logprob_threshold must be zero or negative")

    def failures(self, result):
        failed = []
        if self.compression_ratio_threshold is not None:
            data = result.text.encode("utf-8")
            if len(data) / len(zlib.compress(data)) > self.compression_ratio_threshold:
                failed.append("compression_ratio")
        if (self.avg_logprob_threshold is not None and result.avg_logprob is not None
                and result.avg_logprob < self.avg_logprob_threshold):
            failed.append("avg_logprob")
        return tuple(failed)


def banned_tokens(generated, size, eos):
    """Exclude next tokens that would complete an n-gram already in the output."""
    if not size or len(generated) < size:
        return []
    if size == 1:
        return list(set(generated) - {eos})
    prefix = generated[-(size - 1):]
    return list({generated[end] for end in range(size - 1, len(generated))
                 if generated[end - size + 1:end] == prefix} - {eos})
