"""The CLINK method. Only numpy is needed.

A question is described by two things:
  scores  the retriever scores of its candidate list, sorted from high to low
  k_star  the length of the shortest prefix that holds a complete gold chain (labeled questions only)
"""
import math
from collections import defaultdict

import numpy as np

INF = math.inf
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, INF)


# ---------------------------------------------------------------- labels: where a chain completes
def _layers(source, adjacency):
    """Distances from source and, per node, the smallest maximum rank over its shortest paths."""
    dist, best, layer = {source: 0}, {source: 0}, [source]
    while layer:
        reached = {}
        for u in layer:
            for v, rank in adjacency.get(u, ()):
                if v not in dist:
                    reached[v] = min(reached.get(v, INF), max(best[u], rank))
        depth = dist[layer[0]] + 1
        for v, rank in reached.items():
            dist[v], best[v] = depth, rank
        layer = list(reached)
    return dist, best


def needed_prefix(triples, gold_triples, topics, answers):
    """K*: length of the shortest prefix of `triples` that holds one complete gold chain.

    A gold chain is a shortest path between a topic and an answer entity inside `gold_triples`,
    followed in one direction. Returns inf if the list holds no complete chain."""
    rank = {}
    for i, t in enumerate(triples, 1):
        rank.setdefault(tuple(t), i)
    forward, backward = defaultdict(list), defaultdict(list)
    for h, r, t in gold_triples:
        k = rank.get((h, r, t), INF)
        forward[h].append((t, k))
        backward[t].append((h, k))
    k_star = INF
    for q in set(topics):
        (df, bf), (db, bb) = _layers(q, forward), _layers(q, backward)
        for a in set(answers) - {q}:
            d = min(df.get(a, INF), db.get(a, INF))
            if d == INF:
                continue
            if df.get(a, INF) == d:
                k_star = min(k_star, bf[a])
            if db.get(a, INF) == d:
                k_star = min(k_star, bb[a])
    return k_star


# ---------------------------------------------------------------- the calibrated cut
def blend(scores, beta):
    """Cutting score log s_j - beta * log j; beta = inf uses ranks only."""
    ranks = np.arange(1, len(scores) + 1, dtype=float)
    if math.isinf(beta):
        return -np.log(ranks)
    return np.log(np.clip(np.asarray(scores, float), 1e-12, None)) - beta * np.log(ranks)


def weakest_link(g, k_star):
    """Weakest-link score: the cutting score at rank K* (-inf if the list holds no chain)."""
    return float(g[int(k_star) - 1]) if np.isfinite(k_star) else -INF


def calibrate(values, alpha):
    """Split conformal threshold: the ceil((n + 1)(1 - alpha))-th largest value."""
    v = np.sort(np.asarray(values, float))[::-1]
    k = math.ceil((len(v) + 1) * (1 - alpha))
    return -INF if k > len(v) else float(v[k - 1])


def cut(g, threshold):
    """Number of leading triples whose cutting score reaches the threshold."""
    return int(np.searchsorted(-g, -threshold, side="right"))


def _threshold(score_lists, k_stars, beta, alpha):
    return calibrate([weakest_link(blend(s, beta), k) for s, k in zip(score_lists, k_stars)], alpha)


def select_beta(score_lists, k_stars, alpha, betas=BETAS):
    """The beta with the smallest mean context on the learn questions."""
    best, best_size = betas[0], INF
    for beta in betas:
        lam = _threshold(score_lists, k_stars, beta, alpha)
        size = np.mean([cut(blend(s, beta), lam) for s in score_lists])
        if size < best_size - 1e-9:
            best, best_size = beta, size
    return best


def fit(learn, cal, alpha=0.1, betas=BETAS):
    """CLINK. `learn` and `cal` are pairs (score_lists, k_stars). Returns the rule [(beta, threshold)]."""
    beta = select_beta(*learn, alpha, betas)
    return [(beta, _threshold(*cal, beta, alpha))]


def fit_per_depth(learn, cal, learn_depths, cal_depths, alpha=0.1, betas=BETAS, min_learn=30):
    """CLINK-hop: one (beta, threshold) per depth. A test question gets the longest of the prefixes.

    A depth with too few calibration questions for a finite threshold uses ranks only and pools its
    learn and calibration questions. A depth with fewer than `min_learn` learn questions takes the
    beta chosen on all learn questions."""
    learn_depths, cal_depths = np.asarray(learn_depths), np.asarray(cal_depths)

    def pick(data, mask):
        idx = np.flatnonzero(mask)
        return [data[0][i] for i in idx], [data[1][i] for i in idx]

    n_min = next(n for n in range(1, 10 ** 6) if math.ceil((n + 1) * (1 - alpha)) <= n)
    rule = []
    for d in sorted(set(learn_depths) | set(cal_depths)):
        in_learn, in_cal = pick(learn, learn_depths == d), pick(cal, cal_depths == d)
        if len(in_cal[0]) < n_min:
            pooled = in_learn[0] + in_cal[0], in_learn[1] + in_cal[1]
            rule.append((INF, _threshold(*pooled, INF, alpha)))
            continue
        source = in_learn if len(in_learn[0]) >= min_learn else learn
        beta = select_beta(*source, alpha, betas)
        rule.append((beta, _threshold(*in_cal, beta, alpha)))
    return rule


def retrieve(scores, rule):
    """Context length for one test list: keep the top `retrieve(scores, rule)` triples."""
    return max(cut(blend(scores, beta), lam) for beta, lam in rule)
