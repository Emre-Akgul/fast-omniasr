"""Stable token log-probabilities from unnormalized model scores."""
import numpy as np


def token_log_probability(scores, token: int) -> float:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    maximum = values.max()
    return float(values[token] - maximum - np.log(np.exp(values - maximum).sum()))
