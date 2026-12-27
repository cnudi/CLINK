"""CLINK on made-up lists: calibrate once, then cut each new list at its own length."""
import numpy as np

import clink

rng = np.random.default_rng(0)


def question():
    """A sorted score list and the rank K* at which its reasoning chain completes."""
    scores = np.sort(rng.random(200) ** 3)[::-1] + 1e-6
    return scores, min(200, 1 + rng.geometric(0.08))


def batch(n):
    scores, k_stars = zip(*(question() for _ in range(n)))
    return list(scores), list(k_stars)


rule = clink.fit(learn=batch(200), cal=batch(400), alpha=0.1)
scores, k_stars = batch(2000)
sizes = np.array([clink.retrieve(s, rule) for s in scores])
print(f"beta and threshold: {rule[0]}")
print(f"chain coverage {np.mean(np.array(k_stars) <= sizes):.3f} at target 0.90, mean context {sizes.mean():.1f} triples")
