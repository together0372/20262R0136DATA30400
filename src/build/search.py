"""Fit the catalog adapter, reconstruct the candidate pool, then compute query context."""

import sys
from pathlib import Path

import numpy as np
from adaptive import CatalogSearch
from common import CASES, DATA, ENC, ROOT, RUNS, view
from context import context_search, representation
from dense import seed_everything
from retrieval import dataset, load_ranking, save_ranking

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.retrieval import candidates


def main(group):
    seed_everything()
    test = group == "train"
    cat, labeled, fit, views = dataset(DATA)
    ids = {r.id: j for j, r in enumerate(labeled)}
    body, name, emb = [np.load(ENC / (k + ".npy")) for k in ("body", "name", "labeled")]
    emb = emb.reshape(20000, 5, -1)
    train = labeled if test else fit
    selected = emb[[ids[r.id] for r in train]]
    model = CatalogSearch(body, name, selected, [q.target for q in train], "cuda").fit()
    rep = representation(model)
    for k in ["test"] if test else CASES:
        d = ROOT / k
        q = views[k]
        if test:
            z = np.load(ENC / "test.npy").reshape(len(q), 5, -1)
        else:
            slots = view(k)[0][:2000, : 5 if k == "replay" else 3]
            z = emb[np.array([ids[r.id] for r in q])[:, None], slots]
        for key, rank in zip(RUNS[7:10], model.search(z), strict=True):
            save_ranking(d / (key + ".npz"), rank)
        pool = candidates([load_ranking(d / (key + ".npz")) for key in RUNS[:10]])
        rank, features = context_search(model, z, pool, rep)
        save_ranking(d / "context.npz", rank)
        if test:
            # Ranking uses input order. Pair features use the same held-out-first
            # order as the category model. GPU reductions depend on row order.
            ordered = [*views["replay"], *fit]
            rows = emb[[ids[r.id] for r in ordered]]
            pairs = CatalogSearch(body, name, rows, [r.target for r in ordered], "cuda")
            pairs.adapter = model.adapter.detach()
            _, features = context_search(pairs, z, pool, representation(pairs))
        np.save(d / "context.npy", features)
        np.savez(d / "source.npz", pool=pool, ids=[r.id for r in q])
        print("Candidates", k, pool.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
