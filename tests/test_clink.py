import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import clink


def enumerate_prefix(triples, gold, topic, answer):
    """K* by listing every shortest path. Slow, for small graphs only."""
    found = []
    for src, dst in ((topic, answer), (answer, topic)):
        for n in range(1, len(gold) + 1):
            paths = [p for p in itertools.permutations(gold, n)
                     if p[0][0] == src and p[-1][2] == dst and all(x[2] == y[0] for x, y in zip(p, p[1:]))]
            if paths:
                found.append((n, min(max(triples.index(t) + 1 for t in p) for p in paths)))
                break
    if not found:
        return float("inf")
    shortest = min(n for n, _ in found)
    return min(k for n, k in found if n == shortest)


def test_needed_prefix_matches_enumeration():
    rng = np.random.default_rng(1)
    for _ in range(200):
        pairs = {tuple(rng.integers(5, size=2)) for _ in range(6)}
        gold = [(f"e{h}", "r", f"e{t}") for h, t in sorted(pairs) if h != t]
        triples = [gold[i] for i in rng.permutation(len(gold))]
        assert clink.needed_prefix(triples, gold, ["e0"], ["e4"]) == enumerate_prefix(triples, gold, "e0", "e4")


def test_weakest_link_decides_coverage():
    rng = np.random.default_rng(2)
    for beta in clink.BETAS:
        g = clink.blend(np.sort(rng.random(50))[::-1], beta)
        for k_star in range(1, 51):
            for lam in rng.choice(g, 5):
                assert (clink.weakest_link(g, k_star) >= lam) == (k_star <= clink.cut(g, lam))


def _batch(rng, n):
    depth = rng.choice([1, 2], n, p=[0.7, 0.3])
    scores = [np.sort(rng.random(300) ** 3)[::-1] + 1e-9 for _ in range(n)]
    k = [int(min(300, rng.geometric(0.2 if d == 1 else 0.03))) for d in depth]
    return (scores, k), depth


def test_coverage():
    rng, alpha = np.random.default_rng(3), 0.1
    cover, cover_hop = [], {1: [], 2: []}
    for _ in range(40):
        (learn, dl), (cal, dc), (test, dt) = (_batch(rng, n) for n in (120, 240, 240))
        rule, hop = clink.fit(learn, cal, alpha), clink.fit_per_depth(learn, cal, dl, dc, alpha)
        k = np.array(test[1])
        cover.append(np.mean(k <= [clink.retrieve(s, rule) for s in test[0]]))
        ok = k <= np.array([clink.retrieve(s, hop) for s in test[0]])
        for d in (1, 2):
            cover_hop[d].append(ok[dt == d].mean())
    assert abs(np.mean(cover) - (1 - alpha)) < 0.015
    assert all(np.mean(v) > 1 - alpha - 0.015 for v in cover_hop.values())


def _connected_question(rng):
    """A list with a two-hop chain q -> a -> b among distractors, some of them not connected to q."""
    gold = [("q", "r1", "a"), ("a", "r2", "b")]
    noise = [(rng.choice(["q", "a", f"x{j // 2}"]), f"n{j % 5}", f"y{j}") for j in range(60)]
    triples = [tuple(map(str, t)) for t in gold + noise]
    scores = np.concatenate([rng.beta(4, 2, 2), rng.beta(1, 3, 60)]) + 1e-6
    order = np.argsort(-scores)
    triples, scores = [triples[i] for i in order], scores[order]
    q = dict(triples=triples, scores=scores, topics=["q"], question="r1 r2 of q")
    return q, clink.needed_prefix(triples, gold, ["q"], ["b"]), gold


def test_demotion_never_lengthens_the_needed_prefix():
    rng = np.random.default_rng(4)
    for _ in range(100):
        q, k, gold = _connected_question(rng)
        triples, scores = clink.demote(q["triples"], q["scores"], ["q"])
        assert sorted(triples) == sorted(q["triples"]) and np.all(np.diff(scores) <= 0)
        assert clink.needed_prefix(triples, gold, ["q"], ["b"]) <= k


def test_learned_cut_covers():
    rng, cover = np.random.default_rng(5), []
    for _ in range(8):
        part = [list(zip(*(_connected_question(rng)[:2] for _ in range(n)))) for n in (150, 300, 300)]
        model = clink.LearnedCut(0.1).fit(part[0], part[1])
        size = np.array([model.retrieve(q) for q in part[2][0]])
        g = model.cutting_score(part[2][0][0])
        assert np.all(np.diff(g) <= 1e-15) and g[-1] > 0
        cover.append(np.mean(np.array(part[2][1]) <= size))
    assert abs(np.mean(cover) - 0.9) < 0.03
