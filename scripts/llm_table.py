"""LLM accuracy and prompt tokens relative to top-100, from the per-question results in results/.

  python scripts/llm_table.py

Intervals are 95% cluster-bootstrap intervals over questions, since a question can appear in the
test parts of several splits. A rule is non-inferior to top-100 if every lower bound exceeds -2 points.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cluster_bootstrap(diff, question, repeats=2000, seed=0):
    _, inv = np.unique(np.asarray(question, str), return_inverse=True)
    total, count = np.bincount(inv, diff), np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(total), (repeats, len(total)))
    means = total[draws].sum(1) / count[draws].sum(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    d = pd.read_csv(os.path.join(HERE, "results", "llm_per_question.csv.gz"))
    key = ["split", "question"]
    for name, part in d.groupby("dataset", sort=False):
        rows = []
        for method in part.method.unique():
            row, lows = {"method": method, "coverage": 0.0, "tokens_%": 0.0}, []
            for llm, g in part.groupby("llm", sort=False):
                ref = g[g.method == "Top-100"].set_index(key)
                cur = g[g.method == method].set_index(key).loc[ref.index]
                diff = 100 * (cur.hit - ref.hit)
                row["coverage"] = cur.chain.mean()
                if llm == "GPT-4o-mini":
                    row["tokens_%"] = 100 * cur.prompt_tokens.mean() / ref.prompt_tokens.mean()
                if method == "Top-100":
                    row[llm] = f"{ref.hit.mean():.3f}"
                    continue
                lo, hi = cluster_bootstrap(diff.to_numpy(float), ref.index.get_level_values("question"))
                row[llm] = f"{diff.mean():+.1f}" + ("*" if lo > 0 or hi < 0 else "")
                lows.append(lo)
            row["min_lower_bound"] = f"{min(lows):.1f}" if lows else ""
            rows.append(row)
        print(f"\n{name}\n" + pd.DataFrame(rows).round({"coverage": 3, "tokens_%": 0}).to_string(index=False))


if __name__ == "__main__":
    main()
