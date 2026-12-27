"""Chain coverage and context size over random splits, per depth, and under a depth shift.

  python scripts/coverage_table.py --data webqsp
  python scripts/coverage_table.py --data cwq --alpha 0.05
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import clink
from clink import baselines as B
from clink.data import Questions, load_raw

INF = float("inf")


def random_splits(n, repeats, seed=0, learn=0.2, cal=0.4):
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        p = rng.permutation(n)
        a = int(round(learn * n))
        b = a + int(round(cal * n))
        yield p[:a], p[a:b], p[b:]


def shifted_splits(depth, repeats, seed=0, learn=0.2, cal=0.4, share=0.8):
    """Calibration questions are 80% one-hop, test questions 80% multi-hop."""
    rng = np.random.default_rng(seed)
    one, multi = np.flatnonzero(depth == 1), np.flatnonzero(depth != 1)

    def pools(idx):
        p = rng.permutation(idx)
        a = int(learn * len(idx))
        b = a + int(cal * len(idx))
        return p[:a], p[a:b], p[b:]

    def mix(x, y, share_y):
        n = int(min(len(x) / (1 - share_y), len(y) / share_y))
        n_y = int(round(share_y * n))
        return np.concatenate([x[:n - n_y], y[:n_y]])

    for _ in range(repeats):
        (l1, c1, t1), (l2, c2, t2) = pools(one), pools(multi)
        yield np.concatenate([l1, l2]), mix(c1, c2, 1 - share), mix(t1, t2, share)


def sizes_of_all_rules(q, learn, cal, test, alpha):
    test_scores = [q.scores[i] for i in test]
    L, C = q.part(learn), q.part(cal)
    rules = {"CP-TopK": clink.fit(L, C, alpha, betas=(INF,)),
             "CLINK": clink.fit(L, C, alpha),
             "CLINK-hop": clink.fit_per_depth(L, C, q.depth[learn], q.depth[cal], alpha)}
    out = {"Top-50": B.top_k(test_scores, 50),
           "Top-100": B.top_k(test_scores, 100),
           "Adaptive-k": B.adaptive_k(test_scores),
           "Answer-CP": B.score_threshold(test_scores, q.answer_score[cal], alpha),
           "Triple-CP": B.score_threshold(test_scores, np.concatenate([q.gold_scores[i] for i in cal]), alpha)}
    out.update({m: np.array([clink.retrieve(s, rule) for s in test_scores]) for m, rule in rules.items()})
    return out


def run(q, splits, alpha):
    rows = []
    for learn, cal, test in splits:
        for method, size in sizes_of_all_rules(q, learn, cal, test, alpha).items():
            covered = q.k_star[test] <= size
            row = {"method": method, "coverage": covered.mean(), "triples": size.mean(),
                   "multi_hop": covered[q.depth[test] > 1].mean()}
            for d in np.unique(q.depth):
                row[f"depth_{d}"] = covered[q.depth[test] == d].mean()
            rows.append(row)
    return pd.DataFrame(rows).groupby("method", sort=False).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="webqsp", help="webqsp, cwq, or a path to a .pth or .pkl file")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--splits", type=int, default=100)
    p.add_argument("--shift-splits", type=int, default=50)
    p.add_argument("--out", help="optional csv file")
    a = p.parse_args()
    q = Questions(load_raw(a.data))
    print(f"{len(q)} questions with a gold chain; per depth: "
          + ", ".join(f"{d}: {n}" for d, n in zip(*np.unique(q.depth, return_counts=True))))
    std = run(q, random_splits(len(q), a.splits), a.alpha)
    table = std[["coverage"]].copy()
    table["worst_depth"] = std.filter(like="depth_").min(axis=1)
    if a.shift_splits:
        table["shift"] = run(q, shifted_splits(q.depth, a.shift_splits), a.alpha)["multi_hop"]
    table["triples"] = std["triples"]
    print(f"target {1 - a.alpha:.2f}\n" + table.round(3).to_string())
    if a.out:
        table.to_csv(a.out)


if __name__ == "__main__":
    main()
