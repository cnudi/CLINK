"""Rules compared with CLINK. Each returns one context length per test question."""
import math

import numpy as np

from .core import calibrate


def top_k(score_lists, k):
    return np.array([min(k, len(s)) for s in score_lists])


def adaptive_k(score_lists, buffer=5, search=0.9):
    """Cut at the largest score gap within the top 90% of the list, plus a buffer of five triples."""
    sizes = []
    for s in score_lists:
        n = len(s)
        if n <= 1:
            sizes.append(n)
            continue
        m = max(2, math.ceil(search * n))
        sizes.append(min(n, int(np.argmax(s[:m - 1] - s[1:m])) + 1 + buffer))
    return np.array(sizes)


def score_threshold(score_lists, values, alpha):
    """Calibrate raw scores. With the score of the first triple holding an answer entity this is
    Answer-CP, and with the pooled scores of all gold triples it is Triple-CP."""
    lam = calibrate(values, alpha)
    return np.array([int(np.searchsorted(-s, -lam, side="right")) for s in score_lists])
