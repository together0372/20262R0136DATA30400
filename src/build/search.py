"""Fit the catalog adapter, reconstruct the candidate pool, then compute query context."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive import CatalogSearch, unit
from common import CASES, DATA, ENC, ROOT, RUNS, view
from dense import seed_everything

from retrieval import Ranking, dataset, load_ranking, save_ranking

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.retrieval import candidates


@torch.inference_mode()
def representation(model):
    docs = model.docs
    train = unit(model.train.mean(1))
    adapted = unit(train + train @ model.adapter)
    anchors = docs[model.y]
    density = []
    proxy = []
    for start in range(0, len(docs), 512):
        d = docs[start : start + 512]
        own = torch.arange(start, start + len(d), device=d.device)[:, None] == model.y[None, :]
        near = (d @ adapted.T).masked_fill_(own, -torch.inf)
        density.append(near.topk(min(16, len(train) - 1)).values.mean(1))
        sim = (d @ anchors.T).masked_fill_(own, -torch.inf)
        vals, indices = sim.topk(min(48, len(train) - 1))
        soft = torch.softmax(vals * 12.0, 1)
        proxy.append((train[indices] * soft[:, :, None]).sum(1))
    return torch.cat(density), unit(torch.cat(proxy))


@torch.inference_mode()
def context_search(model, emb, pool, rep, k=200):
    density, proxy = rep
    docs = model.docs
    k = min(k, len(docs))
    ids, values, features = [], [], []
    for start in range(0, len(emb), 96):
        sl = slice(start, start + 96)
        x = unit(torch.as_tensor(emb[sl], device=docs.device) - model.offset)
        q = unit(x.mean(1))
        adapted = unit(q + q @ model.adapter)
        raw = adapted @ docs.T
        individual = x @ docs.T
        # A specific review generally has a wider score range than a generic review.
        peak = individual.amax(2)
        reliable = torch.softmax(peak * 6.0, 1)
        focus = (individual * reliable[:, :, None]).sum(1)
        matching = q @ proxy.T
        scaled = raw - 0.5 * density
        score = 0.70 * scaled + 0.18 * focus + 0.12 * matching
        v, j = score.topk(k)
        ids.append(j.cpu().numpy().astype(np.int32))
        values.append(v.cpu().numpy())
        loc = torch.as_tensor(pool[sl], device=docs.device, dtype=torch.long)
        valid = loc >= 0
        loc = loc.clamp_min(0)

        def gather(a):
            return torch.gather(a, 1, loc)

        per = individual.gather(2, loc[:, None].expand(-1, x.shape[1], -1))
        margin = per - peak[:, :, None]
        # All candidates keep real similarities, including items outside any top-200 list.
        feat = (
            torch.stack(
                [
                    gather(raw),
                    gather(scaled),
                    gather(focus),
                    gather(matching),
                    per.mean(1),
                    per.amin(1),
                    per.amax(1),
                    margin.amax(1),
                    torch.logsumexp(margin * 24.0, dim=1) / 24.0,
                    gather(score),
                ],
                2,
            )
            * 10.0
        )
        features.append(feat.masked_fill(~valid[:, :, None], 0.0).cpu().numpy())
    return Ranking(np.vstack(ids), np.vstack(values)), np.vstack(features)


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
