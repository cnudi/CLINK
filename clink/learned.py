"""CLINK-L, the learned cut, and demotion, a label-free reordering. CLINK-L needs scikit-learn.

CLINK-L estimates where a chain completes. Scanning a list from the top, a triple is a reach event if it
joins the part connected to a topic entity to a new part. A classifier estimates the chance that the
chain completes at each reach event, which gives an estimated distribution of K* for the question.
The cutting score of a rank is the slope of the least concave majorant of that distribution.
"""
import math
import re

import numpy as np

from .core import calibrate, cut, weakest_link

CAP = 2000                                    # ranks scanned for reach events
WORD = re.compile(r"[a-z0-9]+")


def _named(entity):
    """False for Freebase nodes without a surface name, such as m.0abc12."""
    return not (entity.startswith(("m.", "g.")) and " " not in entity)


class _Components:
    """Union-find over entities that also tracks which components reach a topic entity."""

    def __init__(self, topics):
        self.topics, self.parent, self.members, self.reached = set(topics), {}, {}, {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x], self.members[x], self.reached[x] = x, [x], x in self.topics
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        if len(self.members[a]) < len(self.members[b]):
            a, b = b, a
        self.parent[b] = a
        self.members[a] += self.members[b]
        self.members[b] = []
        self.reached[a] = self.reached[a] or self.reached[b]


def demote(triples, scores, topics):
    """Lower each triple to the best score at which it is connected to a topic entity, and sort again.

    Returns (triples, scores). The needed prefix K* never grows, so compute it on the new list."""
    comp, bottleneck = _Components(topics), {q: math.inf for q in topics}
    for (h, _, t), s in zip(triples, scores):
        a, b = comp.find(h), comp.find(t)
        if a == b:
            continue
        if comp.reached[a] != comp.reached[b]:
            for x in comp.members[b] if comp.reached[a] else comp.members[a]:
                bottleneck[x] = float(s)
        comp.join(a, b)
    low = [min(float(s), max(bottleneck.get(h, 0.0), bottleneck.get(t, 0.0))) for (h, _, t), s in zip(triples, scores)]
    order = sorted(range(len(triples)), key=lambda j: (-low[j], -float(scores[j]), j))
    return [triples[j] for j in order], np.array([max(low[j], 1e-12) for j in order])


def reach_events(triples, scores, topics, question, similarity=None, cap=CAP):
    """Ranks and features of the reach events of one list. No label is used.

    similarity: optional dict from relation to its similarity with the question, e.g. a cosine of
    sentence embeddings."""
    similarity = similarity or {}
    words = set(WORD.findall(question.lower()))
    degree, first, count, order = {}, {}, {}, {}
    for j, (h, r, t) in enumerate(triples):
        degree[h], degree[t] = degree.get(h, 0) + 1, degree.get(t, 0) + 1
        first.setdefault(r, j)
        order.setdefault(r, len(order) + 1)
        count[r] = count.get(r, 0) + 1
    comp, dist, seen = _Components(topics), {q: 0 for q in topics}, {}
    ranks, rows, n_reached = [], [], len(set(topics))
    logs = np.log(np.maximum(np.asarray(scores, float), 1e-12))
    for j, (h, r, t) in enumerate(triples[:cap]):
        a, b = comp.find(h), comp.find(t)
        if a == b:
            continue
        if comp.reached[a] != comp.reached[b]:
            src, dst, new = (h, t, comp.members[b]) if comp.reached[a] else (t, h, comp.members[a])
            hop, named = dist.get(src, 3) + 1, sum(map(_named, new))
            for x in new:
                dist[x] = hop if x == dst else hop + 1
            rel = set(WORD.findall(r.lower()))
            rows.append([
                logs[j], math.log(j + 1), logs[j] - logs[0], logs[j - 1] - logs[j] if j else 0.0,
                math.log1p(len(new)), math.log1p(named), named / len(new), min(hop, 6),
                math.log1p(n_reached), math.log1p(len(ranks)), len(rel & words) / max(1, len(rel)),
                math.log1p(degree[src]), math.log1p(degree[dst]), math.log1p(order[r]), math.log1p(count[r]),
                float(first[r] == j), float(not _named(src)), float(not _named(dst)),
                float(similarity.get(r, 0.0)), math.log1p(seen.get(r, 0))])
            seen[r] = seen.get(r, 0) + 1
            ranks.append(j + 1)
            n_reached += len(new)
        comp.join(a, b)
    return np.array(ranks, int), np.array(rows, np.float32).reshape(-1, 20)


def majorant_slope(ranks, hazard, m):
    """Slope of the least concave majorant of F(k) = 1 - prod(1 - hazard) over ranks 1..m, with F(m) = 1."""
    inside = ranks < m
    x = np.concatenate([[0], ranks[inside], [m]])
    y = np.concatenate([[0.0], (1 - np.cumprod(1 - hazard))[inside], [1.0]])
    hull = []
    for k in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (y[b] - y[a]) * (x[k] - x[a]) > (y[k] - y[a]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(k)
    g = np.empty(m)
    for a, b in zip(hull[:-1], hull[1:]):
        g[x[a]:x[b]] = (y[b] - y[a]) / (x[b] - x[a])
    return g


class LearnedCut:
    """CLINK-L. A question is a dict with triples, scores, topics, question, and optionally
    similarity (see `reach_events`) and features (a fixed-length vector of label-free features)."""

    def __init__(self, alpha=0.1, seed=0):
        self.alpha, self.seed = alpha, seed

    @staticmethod
    def _inputs(q):
        ranks, x = reach_events(q["triples"], q["scores"], q["topics"], q["question"], q.get("similarity"))
        extra = np.asarray(q.get("features", []), np.float32)
        return ranks, np.hstack([x, np.tile(extra, (len(ranks), 1))])

    def fit(self, learn, cal):
        """learn and cal are pairs (questions, k_stars). The model sees learn only."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        x, y = [], []
        for q, k in zip(*learn):
            if np.isfinite(k) and k <= CAP:
                ranks, f = self._inputs(q)
                x.append(f[ranks <= k])
                y.append(ranks[ranks <= k] == k)
        self.model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=self.seed).fit(np.vstack(x), np.concatenate(y).astype(int))
        self.threshold = calibrate([weakest_link(self.cutting_score(q), k) for q, k in zip(*cal)], self.alpha)
        return self

    def cutting_score(self, q):
        ranks, x = self._inputs(q)
        hazard = np.clip(self.model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6) if len(ranks) else np.zeros(0)
        return majorant_slope(ranks, hazard, len(q["scores"]))

    def retrieve(self, q):
        """Context length for one test question."""
        return cut(self.cutting_score(q), self.threshold)
