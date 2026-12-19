"""Group-aware historical and catalog evidence from frozen encodings."""

from itertools import combinations

import numpy as np
import torch
from adaptive import CatalogSearch, unit
from common import DATA, ENC, ROOT, arrays, batches, pool, split
from dense import seed_everything
from retrieval import SEED, VIEWS, clean, load_ranking, read_json
from torch.nn import functional as F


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


def signals(ranking, pool):
    x = ranking.scores
    if x.ndim != 2 or np.any(np.diff(x, axis=1) > 0) or not np.isfinite(x).all():
        raise ValueError("Invalid source scores")
    gap = x - x[:, -1:]
    norm = gap / np.maximum(gap[:, :1], 1e-6)
    discount = np.log((x.shape[1] + 1) / np.arange(1, x.shape[1] + 1, dtype=np.float32))
    return project(
        ranking.items, pool, np.stack([norm, np.broadcast_to(discount, x.shape)], axis=2)
    )


def prepare_metadata(data, query_ids, mode, rotation=0, dates_only=False):
    rows = read_json(data, "train_gold.json")
    mapping = {r["query_id"]: r for r in rows}
    index = {
        p: i for i, p in enumerate(sorted(d["item_id"] for d in read_json(data, "catalog.json")))
    }
    if mode == "test":
        lookup = {r["query_id"]: r for r in read_json(data, "test_queries.json")}
        queries = [lookup[q] for q in query_ids]
        history = rows
    else:
        requested = set(query_ids)
        queries = [mapping[q] for q in query_ids]
        history = [r for r in rows if r["query_id"] not in requested]

    def values(row):
        if dates_only:
            return [[v["timestamp"] / 86400000.0] for v in row["reviews"]]
        return [
            [v["timestamp"] / 86400000.0, v["rating"], float(v["verified_purchase"])]
            for v in row["reviews"]
        ]

    if mode == "proxy":
        rng = np.random.default_rng(SEED)
        active = np.zeros(len(queries), bool)
        active[rng.permutation(len(queries))[rotation % 2 :: 2]] = True
        slots = np.array(
            [np.roll(rng.permutation(5), rotation) for _ in range(len(queries) + len(history))]
        )
        data_matrix = np.asarray([values(r) for r in queries + history], np.float64)
        shuffled = np.take_along_axis(data_matrix, slots[:, :, None], axis=1)
        q = shuffled[: len(queries), :3]
        take = np.r_[active, np.ones(len(history), bool)]
        products = np.array([index[r["item_id"]] for r in queries + history])[take]
        hist = shuffled[take, 3:]
    elif mode in ("test", "cold"):
        q = np.asarray([values(r) for r in queries], np.float64)
        products = np.array([index[r["item_id"]] for r in history])
        hist = np.asarray([values(r) for r in history], np.float64)
    else:
        raise ValueError(mode)
    if len(set(products)) != len(products):
        raise ValueError("More than one history per product")
    bank = np.full((len(index), hist.shape[1], hist.shape[2]), np.nan)
    bank[products] = hist
    return q, bank, products


def side_info(q, bank, pool):
    # No candidate receives credit just for its ID. Unknown histories have zero features.
    out = np.zeros(pool.shape + ((4,) if q.shape[-1] == 1 else (6,)), np.float32)
    for start in range(0, len(pool), 256):
        sl = slice(start, start + 256)
        rows, cols = np.nonzero((pool[sl] >= 0) & np.isfinite(bank[pool[sl], 0, 0]))
        a = q[sl][rows]
        b = bank[pool[sl][rows, cols]]
        if not len(rows):
            continue
        gaps = np.abs(a[:, :, None, 0] - b[:, None, :, 0])
        age = np.abs(a[:, :, 0].mean(1) - b[:, :, 0].mean(1))
        fields = [
            np.ones(len(rows)),
            np.exp(-gaps / 180.0).mean((1, 2)),
            np.log1p(age / 90).clip(max=4),
            np.exp(-gaps / 730.0).mean((1, 2)),
        ]
        if q.shape[-1] > 1:
            fields.extend(
                [
                    np.abs(a[:, :, 1].mean(1) - b[:, :, 1].mean(1)) / 4.0,
                    np.abs(a[:, :, 2].mean(1) - b[:, :, 2].mean(1)),
                ]
            )
        out[sl][rows, cols] = np.stack(fields, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Bad review metadata")
    return out


def meta_features(q, h):
    time = q[:, :, 0]
    dates = h[:, :, 0]
    gaps = np.abs(time[:, :, None] - dates[:, None, :])
    m = np.abs(time.mean(1) - dates.mean(1))
    norm = (time.std(1) ** 2 + dates.std(1) ** 2 + 60**2) ** 0.5
    features = [
        np.exp(-gaps.min((1, 2)) / 45),
        np.exp(-gaps.min(2) / 120).mean(1),
        np.exp(-m / norm),
        np.log1p(m / norm),
        np.log1p(norm / 180),
        np.abs(np.log1p(time.std(1) / 100) - np.log1p(dates.std(1) / 100)),
    ]
    for j in range(1, 5):
        a = q[:, :, j]
        b = h[:, :, j]
        features.extend(
            [
                np.abs(a.mean(1) - b.mean(1)),
                (a.mean(1) - b.mean(1)) ** 2,
                np.abs(a[:, :, None] - b[:, None, :]).min(2).mean(1),
            ]
        )
    return np.stack(features, 1).astype(np.float32)


@torch.inference_mode()
def compare_reviews(query, history, products, pool, docs):
    q, h, d = [
        torch.as_tensor(x, dtype=torch.float32, device="cuda") for x in (query, history, docs)
    ]

    def normalize(v):
        return F.normalize(v, dim=-1)

    mean = h.mean((0, 1))
    q = normalize(q - mean)
    h = normalize(h - mean)
    cent = normalize(h.mean(1))
    d = normalize(d - d.mean(0))[products]
    # A review matching many other reviews should not dominate an ambiguous case.
    popularity = []
    for j in range(0, len(h), 512):
        s = cent[j : j + 512] @ cent.T
        popularity.append(s.topk(21).values[:, 1:].mean(1))
    pop = torch.cat(popularity)
    agreement = (cent * d).sum(1)
    consist = (h * cent[:, None]).sum(-1).mean(1)
    ix = np.full(len(docs), -1, np.int64)
    ix[products] = np.arange(len(products))
    loc = ix[pool]
    valid = (loc >= 0) & (pool >= 0)
    result = []
    ranks = []
    values = []
    for start in range(0, len(q), 96):
        sl = slice(start, start + 96)
        pos = torch.as_tensor(loc[sl].clip(0), device="cuda")
        x = q[sl]
        avg = normalize(x.mean(1))
        sim = avg @ cent.T
        score = sim - 0.5 * pop[None]
        val, ind = score.topk(200)
        ranks.append(products[ind.cpu().numpy()])
        values.append(val.cpu().numpy())
        pair = x[:, None] @ h[pos].transpose(-1, -2)
        a = sim.gather(1, pos)
        b = (avg[:, None] * d[pos]).sum(-1)
        c = agreement[pos]
        residual = a - b * c
        rel = score.gather(1, pos) - val[:, 9:10]
        features = [
            a,
            score.gather(1, pos),
            pair.amax((2, 3)),
            pair.amax(3).mean(2),
            pair.amax(2).mean(2),
            pair.mean(3).amin(2),
            residual,
            rel,
            rel.relu(),
            rel.clamp(max=0, min=-0.15),
            (a - b) * c,
            (a - b) * consist[pos],
            (a - b).relu(),
            (b - a).relu(),
        ]
        result.append(torch.stack(features, 2).cpu().numpy() * 5)
    z = np.vstack(result)
    z[~valid] = 0
    return z, np.vstack(ranks), np.vstack(values)


def match(h, r, aligned):
    # Actual gaps and rating differences in provided review histories, never a date predictor.
    mask = h[:, :, 4:5] > 0
    cnt = mask.sum(1, keepdims=True).clip(min=1)
    raw = np.concatenate([h, r], 2)
    assert not raw[~mask[:, :, 0]].any()
    centered = (raw - (raw.sum(1, keepdims=True) / cnt).astype("f")) * mask
    sd = np.sqrt((centered**2).sum(1, keepdims=True) / cnt).astype("f")
    norm = np.clip(centered / np.maximum(0.10, sd), -4, 4)
    norm[:, :, 4] = h[:, :, 4]
    return np.concatenate([norm[:, :, :5], aligned, norm[:, :, 8:]], 2)


def indices(n):
    # Two complementary passes through each possible pair of review positions.
    h = np.asarray(list(combinations(range(5), 2)))
    q = np.stack([np.setdiff1d(np.arange(5), pair) for pair in h])
    assert np.all(np.bincount(q.ravel()) == 6) and np.all(np.bincount(h.ravel()) == 4)
    # Different cyclic orders for the independent query and history banks.
    return q, h[[3, 8, 6, 0, 1, 7, 4, 9, 2, 5]]


@torch.inference_mode()
def extras(model, emb, body, title, pool):
    result = []
    for d in (body, title):
        d = torch.as_tensor(d, device="cuda")
        d = unit(d - d.mean(0))
        arr = []
        for j in range(0, len(emb), 128):
            sl = slice(j, j + 128)
            x = unit(torch.as_tensor(emb[sl], device="cuda") - model.offset)
            loc = torch.as_tensor(pool[sl], device="cuda", dtype=torch.long)
            q = unit(x.mean(1))
            v = x @ d.T
            per = v.gather(2, loc.clamp_min(0)[:, None].expand(-1, x.shape[1], -1))
            conf = v.topk(10).values
            delta = per - conf[:, :, -1:]
            coherence = (x * q[:, None]).sum(2)
            ef = torch.softmax(5 * coherence, 1)
            best = delta.amax(1)
            marg = torch.logsumexp(25 * delta, 1) / 25
            z = (
                torch.stack(
                    [
                        per.mean(1),
                        per.amax(1),
                        per.amin(1),
                        best,
                        marg,
                        (per * ef[:, :, None]).sum(1),
                        delta.relu().mean(1),
                    ],
                    2,
                )
                * 10
            )
            arr.append(z.masked_fill((loc < 0)[:, :, None], 0).cpu().numpy())
        result.append(np.vstack(arr))
    return np.concatenate(result, 2)


def historical(k, p, ids):
    mode = "test" if k == "test" else "cold" if k == "replay" else "proxy"
    q, bank, _ = prepare_metadata(DATA, ids, mode, int(k[-1]) if mode == "proxy" else 0, True)
    rank = [signals(load_ranking(ROOT / k / (file + ".npz")), p) for file in ("words", "meaning")]
    return np.concatenate([*rank, side_info(q, bank, p)], 2)


def statistics(pool, q, h, products, body, qm, hm, matched):
    loc = np.full(len(body), -1, int)
    loc[products] = np.arange(len(products))
    i, j = np.nonzero((pool >= 0) & (loc[pool] >= 0))
    ix = loc[pool[i, j]]
    total = np.zeros((*pool.shape, 32), np.float32)
    cases = list(zip(*indices(len(q)))) if matched else [(slice(None), slice(None))]
    for qs, hs in cases:
        v, _, _ = compare_reviews(q[:, qs], h[:, hs], products, pool, body)
        total[:, :, :14] += v
        qq = qm[:, qs]
        hh = hm[:, hs]
        for a in batches(len(i), 65536):
            total[i[a], j[a], 14:] += meta_features(qq[i[a]], hh[ix[a]])
    return total / len(cases)


def main():
    seed_everything()
    ids, y, meta, order = arrays(DATA)
    body, title = [np.load(ENC / (k + ".npy")) for k in ("body", "name")]
    r = np.load(ENC / "labeled.npy").reshape(20000, 5, -1)[order]
    for k in VIEWS:
        p = pool(k)
        test = k == "test"
        if test:
            rows = read_json(DATA, "test_queries.json")
            qid = np.array([row["query_id"] for row in rows])
            qm = np.array(
                [
                    [
                        [
                            v["timestamp"] / 86400000,
                            v["rating"],
                            float(v["verified_purchase"]),
                            np.log1p(v["helpful_vote"]),
                            np.log1p(len(clean(v["text"]).split())),
                        ]
                        for v in row["reviews"]
                    ]
                    for row in rows
                ]
            )
            q = np.load(ENC / "test.npy").reshape(len(p), 5, -1)
            products, h, hm = y, r, meta
        else:
            qid = ids[:2000]
            q, h, ix = split(r, k)
            qm, hm, _ = split(meta, k)
            products = y[ix]
        raw = historical(k, p, qid)
        assert np.array_equal(raw[:, :, 4] > 0, np.isin(p, products))
        support = statistics(p, q, h, products, body, qm, hm, False)
        aligned = (
            statistics(p, q, h, products, body, qm, hm, True)
            if k in ("test", "replay")
            else support
        )
        np.save(ROOT / k / "history.npy", match(raw, support, aligned))
        del raw, support, aligned
        model = CatalogSearch(body, title, r if test else r[2000:], y if test else y[2000:], "cuda")
        np.save(ROOT / k / "direct.npy", extras(model, q, body, title, p))
        del model
        print("Review comparisons", k, flush=True)


if __name__ == "__main__":
    main()
