"""Paths and grouping utilities for rebuilding the first-stage artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
from retrieval import BM25, VIEWS, Ranking, clean, read_json

ROOT = Path("work")
REF = ROOT
ENC = ROOT / "embeddings"
CASES = VIEWS[:-1]
DATA = Path("data")
RUNS = (
    "bm",
    "dense",
    "ltr",
    "hard",
    "five",
    "top",
    "field",
    "center",
    "adapt",
    "robust",
    "context",
)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(path, obj):
    if path.is_file() and json.loads(path.read_bytes()) != obj:
        raise ValueError(f"{path} does not match this run. Start with an empty work directory.")
    path.write_text(json.dumps(obj, indent=2), encoding="utf8")


def pool(k):
    with np.load(REF / k / "source.npz") as a:
        return a["pool"]


def batches(n, m):
    for i in range(0, n, m):
        yield slice(i, min(i + m, n))


def read(f):
    return np.load(f, mmap_mode="r")


def arrays(data):
    cat = sorted(read_json(data, "catalog.json"), key=lambda r: r["item_id"])
    rows = read_json(data, "train_gold.json")
    index = {r["item_id"]: i for i, r in enumerate(cat)}
    y = np.array([index[r["item_id"]] for r in rows])
    ids = np.array([r["query_id"] for r in rows])
    assert len(set(y)) == len(rows) == 20000
    held = np.isin(y, np.random.default_rng(42).permutation(sorted(y))[:2000])
    order = np.r_[np.flatnonzero(held), np.flatnonzero(~held)]
    meta = np.array(
        [
            [
                [
                    v["timestamp"] / 86400000,
                    v["rating"],
                    float(v["verified_purchase"]),
                    np.log1p(v["helpful_vote"]),
                    np.log1p(len(clean(v["text"]).split())),
                ]
                for v in r["reviews"]
            ]
            for r in rows
        ],
        np.float64,
    )
    return ids[order], y[order], meta[order], order


def view(name):
    if name == "replay":
        return np.tile(np.arange(5), (20000, 1)), np.arange(2000, 20000)
    rng = np.random.default_rng(42)
    rot = int(name[-1])
    i = rng.permutation(2000)[rot % 2 :: 2]
    slots = np.array([np.roll(rng.permutation(5), rot) for _ in range(20000)])
    return slots, np.r_[np.sort(i), np.arange(2000, 20000)]


def split(x, name):
    slots, keep = view(name)
    if name == "replay":
        return x[:2000], x[keep], keep
    y = x[np.arange(len(x))[:, None], slots]
    return y[:2000, :3], y[keep, 3:], keep


def support_ranking(queries, history, k=200):
    model = BM25([" ".join(q.reviews) for q in history], 1.5, 0.75, 1.8)
    ranking = model.rank_scored(queries, k)
    products = np.array([q.target for q in history], np.int32)
    return Ranking(products[ranking.items], ranking.scores)
