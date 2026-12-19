"""Fuse ranked retrieval runs, then align local and cross-query features by item ID."""

from typing import NamedTuple

import numpy as np
from scipy.special import softmax


class Ranking(NamedTuple):
    items: np.ndarray
    scores: np.ndarray


class CandidatePool:
    def __init__(self, rankings, depth):
        if any(rank.items.ndim != 2 or rank.items.shape != rank.scores.shape for rank in rankings):
            raise ValueError("Candidate IDs and scores must have the same two-dimensional shape.")
        rows = len(rankings[0].items)
        methods = len(rankings)
        depth = min(depth, min(rank.items.shape[1] for rank in rankings))
        if depth < 1 or any(len(rank.items) != rows for rank in rankings):
            raise ValueError("Every search method must rank the same queries.")

        self.items = np.full((rows, methods * depth), -1, dtype=np.int32)
        self.ranks = np.zeros((methods, rows, methods * depth), dtype=np.int16)
        self.normalized_scores = np.zeros_like(self.ranks, dtype=np.float32)
        positions = np.arange(1, depth + 1, dtype=np.int16)
        for row, candidates in enumerate(
            zip(*(run.items[:, :depth] for run in rankings), strict=True)
        ):
            unique, columns = np.unique(np.concatenate(candidates), return_inverse=True)
            self.items[row, : len(unique)] = unique
            for method, (run, indices) in enumerate(
                zip(rankings, np.split(columns, methods), strict=True)
            ):
                self.ranks[method, row, indices] = positions
                values = run.scores[row, :depth]
                minimum, maximum = values[-1], values[0]
                if maximum > minimum:
                    self.normalized_scores[method, row, indices] = (values - minimum) / (
                        maximum - minimum
                    )

    def components(self, algorithm, offset):
        if algorithm == "rrf":
            return np.divide(
                1,
                self.ranks + offset,
                out=np.zeros_like(self.normalized_scores),
                where=self.ranks > 0,
            )
        if algorithm == "score":
            return self.normalized_scores
        raise ValueError(f"Unsupported fusion algorithm: {algorithm}")

    def rank(self, components, weights, k):
        weights = np.asarray(weights, dtype=np.float32)[:, None, None]
        scores = (weights * components).sum(axis=0)
        support = ((weights > 0) & (self.ranks > 0)).any(axis=0)
        scores[~support] = -np.inf
        if np.any(support.sum(axis=1) < k):
            raise ValueError(f"Some queries have fewer than {k} candidates from active methods.")
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return Ranking(
            np.take_along_axis(self.items, order, axis=1),
            np.take_along_axis(scores, order, axis=1),
        )


def combine(rankings, weights, depth, algorithm="rrf", offset=30, k=10):
    pool = CandidatePool(rankings, depth)
    return pool.rank(pool.components(algorithm, offset), weights, k)


def merge_lists(sources, size):
    """One column per distinct item in a row. -1 denotes padding, never a product."""
    ids = np.sort(np.hstack(sources), axis=1)
    if ids.min() < 0 or ids.max() >= size:
        raise ValueError("Out-of-catalog ID")
    keep = np.ones(ids.shape, dtype=bool)
    keep[:, 1:] = ids[:, 1:] != ids[:, :-1]
    col = keep.cumsum(axis=1, dtype=np.int32) - 1
    out = np.full((len(ids), col.max() + 1), -1, dtype=np.int32)
    rows, idx = np.nonzero(keep)
    out[rows, col[rows, idx]] = ids[rows, idx]
    return out


def project(source, destination, values, fill=0.0):
    """Align arbitrary source columns to destination IDs, keeping missing values distinct."""
    out = np.full((*destination.shape, *values.shape[2:]), fill, dtype=np.float32)
    for row, ids in enumerate(source):
        order = ids.argsort()
        wanted = destination[row]
        idx = order[np.searchsorted(ids[order], wanted).clip(max=len(ids) - 1)]
        present = (wanted >= 0) & (ids[idx] == wanted)
        out[row, present] = values[row, idx[present]]
    return out


def propose(old, new, pool, count=12):
    # Divide the support of correlated views so several views do not get several full votes.
    sources = [*old, *new]
    weights = np.array([1.0, 0.35, 0.8, 0.8, 0.4, 0.6, 0.85, 0.25, 1.0, 1.0], np.float32)
    selected = np.full((len(pool), count), -1, np.int32)
    for start in range(0, len(pool), 256):
        sl = slice(start, start + 256)
        ranks = [Ranking(r.items[sl], r.scores[sl]) for r in sources]
        batch = CandidatePool(ranks, 200)
        fused = batch.components("rrf", 60)
        score = np.einsum("j,jik->ik", weights, fused)
        score[batch.items < 0] = -np.inf
        order = np.argsort(-score, axis=1, kind="stable")
        ranked = np.take_along_axis(batch.items, order, axis=1)
        for i, (items, base) in enumerate(zip(ranked, pool[sl])):
            valid = items[items >= 0]
            add = valid[~np.isin(valid, base)][:count]
            selected[start + i, : len(add)] = add
    return selected


def candidates(runs):
    """Union of two top-100 sets, followed by 12 distinct RRF candidates."""
    chunks = []
    for start in range(0, len(runs[0].items), 256):
        sub = [
            Ranking(r.items[start : start + 256], r.scores[start : start + 256]) for r in runs[:6]
        ]
        bm, dense, tuned, hard, _, top = sub
        blend = combine([tuned, hard], [0.85, 0.15], 200, algorithm="score", k=200)
        first = combine([bm, dense, blend], [0.45, 0.10, 0.45], 200, algorithm="score", k=100)
        second = combine(
            [bm, dense, blend, top], [0.315, 0.07, 0.315, 0.30], 200, algorithm="score", k=100
        )
        chunks.append(np.column_stack((first.items, second.items)))
    pool = merge_lists([np.vstack(chunks)], 50000)
    extra = propose(runs[:6], runs[6:10], pool)
    return np.column_stack((pool, extra))


def retrieval_features(runs, pool, query_ids):
    """Project 11 score/rank pairs and 6 pairs of leave-one-query-out scores."""
    order = np.argsort(query_ids, kind="stable")
    n = len(pool)
    effective = min(n, 2000)
    size = 50000
    local = np.empty((*pool.shape, 22), np.float32)
    exposure = np.empty((*pool.shape, 12), np.float32)
    for j, (ids, scores) in enumerate(runs):
        gap = scores - scores[:, -1:]
        norm = gap / np.maximum(gap[:, :1], 1.0e-7)
        depth = ids.shape[1]
        disc = np.log((depth + 1) / np.arange(1, depth + 1))
        columns = [norm, np.broadcast_to(disc, ids.shape)]
        if j < 6:
            mass = softmax(6 * norm, axis=1)
            total = np.bincount(ids[order].ravel(), weights=mass[order].ravel(), minlength=size)
            other = np.maximum(total[ids] - mass, 0) * ((effective - 1) / max(n - 1, 1))
            columns.extend(
                [np.log1p(other * size / effective), np.log1p(mass / (other + effective / size))]
            )
        block = project(ids, pool, np.stack(columns, 2))
        local[:, :, 2 * j : 2 * j + 2] = block[:, :, :2]
        if j < 6:
            exposure[:, :, 2 * j : 2 * j + 2] = block[:, :, 2:]
    return local, exposure


def retrieve(archive, view, ids):
    z = archive.arrays(view + ".npz")
    runs = [Ranking(i.astype(np.int32), s) for i, s in zip(z["items"], z["scores"], strict=True)]
    if len(runs) != 11 or runs[0].items.shape != (len(ids), 200):
        raise ValueError("Unexpected retrieval dimensions")
    pool = candidates(runs)
    local, exposure = retrieval_features(runs, pool, ids)
    return pool, local, exposure
