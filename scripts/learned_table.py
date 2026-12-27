"""CLINK against CLINK-L on the same splits, optionally on demoted lists.

  python scripts/learned_table.py --data webqsp --splits 20
  python scripts/learned_table.py --data cwq --demote

With sentence-transformers installed, the similarity between question and relation is used as a feature.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "scripts")]
import clink
from clink.data import Questions, load_raw
from clink.learned import CAP, LearnedCut
from coverage_table import random_splits


def add_features(q):
    """Score profile of the list, TF-IDF components of the question, and relation similarities."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    text = [x["question"] for x in q.items]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(text)
    topic = TruncatedSVD(min(16, tfidf.shape[1] - 1), random_state=0).fit_transform(tfidf)
    for x, z in zip(q.items, topic):
        s = x["scores"]
        profile = [s[k - 1] if len(s) >= k else 0.0 for k in (1, 5, 10, 20, 50, 100, 200, 500)]
        x["features"] = np.concatenate([profile, [s[:10].mean(), s[:50].std(), np.log1p(len(s)), len(x["topics"])], z])
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers not found: relation similarity is left out")
        return
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    names = sorted({t[1] for x in q.items for t in x["triples"][:CAP]})
    pretty = [r.split(".")[-1].replace("_", " ") + " " + r.replace(".", " ").replace("_", " ") for r in names]
    rel = dict(zip(names, model.encode(pretty, batch_size=256, normalize_embeddings=True)))
    for x, e in zip(q.items, model.encode(text, batch_size=256, normalize_embeddings=True)):
        x["similarity"] = {r: float(rel[r] @ e) for r in {t[1] for t in x["triples"][:CAP]}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="webqsp", help="webqsp, cwq, or a path to a .pth or .pkl file")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--splits", type=int, default=20)
    p.add_argument("--demote", action="store_true")
    a = p.parse_args()
    q = Questions(load_raw(a.data), demoted=a.demote)
    add_features(q)
    rows = []
    for learn, cal, test in random_splits(len(q), a.splits):
        rule = clink.fit(q.part(learn), q.part(cal), a.alpha)
        learned = LearnedCut(a.alpha).fit(*(([q.items[i] for i in idx], q.k_star[idx]) for idx in (learn, cal)))
        for name, size in (("CLINK", [clink.retrieve(q.scores[i], rule) for i in test]),
                           ("CLINK-L", [learned.retrieve(q.items[i]) for i in test])):
            rows.append({"method": name, "coverage": np.mean(q.k_star[test] <= size), "triples": np.mean(size)})
    print(pd.DataFrame(rows).groupby("method").mean().round(3).to_string())


if __name__ == "__main__":
    main()
