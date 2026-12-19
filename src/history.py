"""Contrast disjoint review subsets against hard negatives from training products."""

import itertools

import lightgbm as lgb
import numpy as np
from data import grouping


def compare(a, b):
    # Distributional differences, with dispersion estimates shrunk away from zero.
    feats = []
    for j, eps in enumerate([90.0, 0.8, 0.3, 0.25, 0.35]):
        x, y = a[:, :, j], b[:, :, j]
        u, v = x.mean(1), y.mean(1)
        s, t = x.std(1), y.std(1)
        diff = abs(x[:, :, None] - y[:, None, :])
        scale = np.sqrt(eps**2 + s * s / x.shape[1] + t * t / y.shape[1])
        lo = np.maximum(x.min(1), y.min(1))
        hi = np.minimum(x.max(1), y.max(1))
        feats.extend(
            [
                abs(u - v),
                abs(u - v) / scale,
                abs(s - t),
                np.maximum(s, t),
                np.minimum(s, t),
                (hi - lo) / scale,
                abs(x.min(1) - y.min(1)),
                abs(x.max(1) - y.max(1)),
                diff.min((1, 2)),
                diff.min(1).mean(1),
                diff.min(2).mean(1),
                (diff == 0).mean((1, 2)),
                (np.exp(-diff / eps)).mean((1, 2)),
            ]
        )
        if j in (2, 3):
            feats.extend(
                [
                    np.minimum(u, v),
                    np.maximum(u, v),
                    np.minimum(x.min(1), y.min(1)),
                    (x.min(1) == y.min(1)) & (x.max(1) == y.max(1)),
                ]
            )
    return np.column_stack(feats).astype("f")


def train(M, Y, negatives):
    rng = np.random.default_rng(42)
    idx = np.arange(2000, 20000)
    lookup = np.full(50000, -1, "i")
    lookup[Y[idx]] = idx
    rows = []
    targets = []
    for epoch in (2, 4, 5):
        p = negatives[f"step{epoch}"].astype(np.int32)
        h = lookup[p]
        if h.shape != (len(idx), 18) or np.any(h < 0) or np.any(h == idx[:, None]):
            raise ValueError("Expected 18 eligible training neighbors")
        hard = h
        choices = np.column_stack(
            [idx]
            + [
                hard[np.arange(len(idx)), rng.integers(lo, hi, size=len(idx))]
                for lo, hi in [(0, 2), (2, 6), (6, 12), (12, 18)]
            ]
        )
        assert choices.min() >= 2000 and (np.diff(np.sort(choices), axis=1) > 0).all()
        slots = np.argsort(rng.random((20000, 5)), axis=1)
        q = M[5 * idx[:, None] + slots[idx, :3]]
        support = M[5 * choices.ravel()[:, None] + slots[choices.ravel(), 3:]]
        rows.append(compare(q.repeat(5, axis=0), support))
        targets.append((choices == idx[:, None]).ravel())
    x, y = np.vstack(rows), np.concatenate(targets)
    cfg = dict(
        objective="binary",
        num_leaves=13,
        learning_rate=0.055,
        min_data_in_leaf=150,
        lambda_l2=6,
        feature_fraction=0.85,
        seed=42,
        feature_fraction_seed=42,
        num_threads=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    net = lgb.train(cfg, lgb.Dataset(x, label=y.astype("i")), num_boost_round=180)
    print(x.shape, "positives", y.sum(), flush=True)
    return net


def infer(net, k, p, M, Y):
    q, h, keep = grouping(k)
    lookup = np.full(50000, -1, "i")
    lookup[Y[keep]] = np.arange(len(keep))
    pos = lookup[p]
    pos[p < 0] = -1
    known = pos >= 0
    i, j = np.nonzero(known)
    row = pos[i, j]
    fixed = np.zeros(p.shape, "f")
    pairs = list(itertools.combinations(range(5), 2))
    length = 10 if k in ["full", "test"] else 0
    for start in range(0, len(i), 20000):
        s = slice(start, start + 20000)
        a = M[q[i[s]]]
        b = M[h[row[s]]]

        def score(u, v):
            return net.predict(compare(u, v), raw_score=True, num_threads=4) + np.log(4.0)

        if not length:
            value = score(a, b)
        if length:
            value = np.zeros(len(a))
            for split_id, r in enumerate(pairs):
                u = [x for x in range(5) if x not in r]
                v = pairs[(3 * split_id + 1) % 10]
                value += score(a[:, u], b[:, v]) / length
        fixed[i[s], j[s]] = value
    print(k, len(i), np.percentile(fixed[known], [5, 50, 95]).round(2), flush=True)
    return fixed
