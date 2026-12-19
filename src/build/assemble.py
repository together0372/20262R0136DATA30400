"""Package first-stage scores and comparisons without labels, fitted final weights or predictions."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from common import ROOT, RUNS, batches, pool, read
from dense import seed_everything
from retrieval import VIEWS, load_ranking

sys.path.append(str(Path(__file__).resolve().parents[1]))
from compact import encode, shortlist


def enrich(k, x, p, s):
    def f(name):
        return read(ROOT / f"{name}_{k}.npy")[s]

    g = f("geometry")
    a = f("attrs")
    assert np.allclose(x[:, :, 1], np.minimum(2.7, a[:, :, :6].sum(2)), atol=0.0002)
    assert np.allclose(x[:, :, 2], np.minimum(2.7, a[:, :, 6:12].sum(2)), atol=0.0002)
    lexical = []
    att = []
    review = f("review").astype("f")
    weights = f("weights")[:, None, :]
    for mat in [f("headline"), f("body")]:
        v = mat.astype("f")
        m = v.mean(2)
        q = np.partition(v, -2, axis=2)
        largest = np.partition(v, -10, axis=1)[:, -10:-9]
        lead = v - largest
        lexical.extend(
            [
                m,
                q[:, :, -1],
                q[:, :, -2],
                v.min(2),
                v.std(2),
                (v > 0).mean(2),
                np.maximum(lead, 0).mean(2),
                (lead > 0).mean(2),
                lead.max(2),
                (v * review[:, :, :, 2]).mean(2),
            ]
        )
        att.extend(
            [
                (v * weights).sum(2) - m,
                (lead.clip(0) * weights).sum(2),
                ((lead > 0) * weights).sum(2),
                (v * review[:, :, :, 2] * weights).sum(2),
            ]
        )
    # Average competitor proximity and nearest documents are computed on catalog items only.
    columns = [x, a, g[:, :, :7], np.stack(lexical, 2)]
    columns.extend([g[:, :, 7:], np.stack(att, 2)])
    v = np.concatenate(columns, 2).astype("f")
    v[p < 0] = 0
    assert np.isfinite(v).all()
    return v


def feature_blocks(k, p, docs):
    test = k == "test"
    width = 163 if test else 159
    if p.shape[1] > width:
        raise ValueError(f"Unexpected number of retrieved products for {k}: {p.shape}")
    methods = (
        "basic",
        "interaction",
        "bridge",
        "context",
        "direct",
        "title",
        "store",
        "body",
        "phrase",
        "categories",
    )
    columns = [read(ROOT / k / (name + ".npy")) for name in methods]
    ce = read(ROOT / f"ce_{k}.npy")
    tokens = read(ROOT / k / "tokens.npy")
    fields = read(ROOT / k / "field_tokens.npy")
    h = read(ROOT / k / "history.npy")
    dense = ROOT / "contrastive"
    q = torch.tensor(np.load(dense / (k + ".npz"))["q"], device="cuda")
    scores = np.empty(p.shape, np.float32)
    for s in batches(len(p), 256):
        a = q[s] @ docs.T
        col = torch.tensor(p[s].clip(min=0), device="cuda", dtype=torch.long)
        scores[s] = a.gather(1, col).cpu().numpy() * 20
    scores[p < 0] = 0
    for s in batches(len(p), 320 if test else 500):
        matrix = [a[s] for a in columns]
        assert [a.shape[2] for a in matrix] == [3, 3, 4, 10, 14, 10, 10, 8, 8, 11]
        # One masked channel maintains consistent matrix dimensions.
        matrix.extend((np.zeros_like(ce[s, :, None]), ce[s, :, None], tokens[s], fields[s]))
        base = np.concatenate(matrix, axis=2).astype("f")
        base[p[s] < 0] = 0
        pair = enrich(k, base, p[s], s)
        padding = width - p.shape[1]
        items = np.pad(p[s], ((0, 0), (0, padding)), constant_values=-1)

        arrays = encode(p[s], pair, scores[s], h[s])
        assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays.values())
        name = (
            f"predict_{s.start:05d}.npz"
            if test
            else f"fit_{2000 * VIEWS.index(k) + s.start:05d}.npz"
        )
        yield name, items, arrays


def pack(archive, key, arrays):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(name + ".npy")
            info.compress_type = zipfile.ZIP_DEFLATED
            with z.open(info, "w", force_zip64=True) as dest:
                np.lib.format.write_array(dest, np.ascontiguousarray(a), allow_pickle=False)
    archive.writestr(zipfile.ZipInfo(key), stream.getvalue())


def main():
    seed_everything()
    checks = {}
    y = np.load(ROOT / "contrastive" / "ids.npz")["y"]
    dest = ROOT / "retrieval.tmp"
    with zipfile.ZipFile(dest, "w", allowZip64=True) as archive:
        for k, label in zip(VIEWS, ("full", "mix0", "mix1", "mix2", "test"), strict=True):
            runs = [load_ranking(ROOT / k / (name + ".npz")) for name in RUNS]
            items = np.stack([r.items for r in runs])
            scores = np.stack([r.scores for r in runs])
            assert items.min() >= 0 and items.max() < 50000 and np.isfinite(scores).all()
            pack(archive, label + ".npz", dict(items=items.astype("uint16"), scores=scores))
            del items, scores, runs
        hard = {
            f"step{i}": shortlist(np.load(ROOT / "contrastive" / f"epoch{i}.npz")["p"][2000:], y)
            for i in [2, 4, 5]
        }
        pack(archive, "negatives.npz", hard)
        docs = torch.tensor(np.load(ROOT / "contrastive" / "docs.npy"), device="cuda")
        for k in VIEWS:
            for name, p, features in feature_blocks(k, pool(k), docs):
                checks[name] = hashlib.sha256(p.tobytes()).hexdigest()
                pack(archive, name, features)
            print("Packed", k, flush=True)
        assert len(checks) == 79
        archive.writestr(zipfile.ZipInfo("alignment.json"), json.dumps(checks, indent=2))
    dest.replace(ROOT / "retrieval.zip")


if __name__ == "__main__":
    main()
