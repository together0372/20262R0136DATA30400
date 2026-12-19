"""Optional course comparisons. Run from the repository root after the raw build."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data

DATA = Path("data")
VIEWS = ("replay", "r0", "r1", "r2", "test")
EXPECTED = {
    "bm25": (357, 1007, "4af20c2670dc8fe16833a64b0a2208229f29905c8afa9066ceafd87717b11dd7"),
    "dense": (806, 2076, "986f106a98d12f33db0be888004913dff20bea60f04b4b13ff3a7688efb779b5"),
    "tuned": (1230, 3101, "9b62a133ba0859a87af06b0cdb20fd996bc7c6a2060a809c79adb723bd78f14b"),
}


def bm25(catalog, rows):
    from sklearn.feature_extraction.text import CountVectorizer

    fields = ("title", "store", "features", "description")
    docs = [" ".join(data.clean_words(r.get(k)) for k in fields) for r in catalog]
    text = [data.clean_words(r["text"]) for row in rows for r in row["reviews"]]
    vec = CountVectorizer(lowercase=False, token_pattern=r"\b\w+\b", dtype=np.float32)
    x = vec.fit_transform(docs)
    df = np.bincount(x.indices, minlength=x.shape[1])
    idf = np.log1p((len(catalog) - df + 0.5) / (df + 0.5)).astype("f")
    lengths = np.asarray(x.sum(1)).ravel()
    k1, b = 1.2, 0.75
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    x.data[:] = idf[x.indices] * x.data * (1 + k1) / (x.data + np.repeat(norm, np.diff(x.indptr)))
    index = x.T.tocsr()
    for key in ("full", "mix0", "mix1", "mix2", "test"):
        group = data.grouping(key)[0]
        preds = []
        for i in range(0, len(group), 128):
            matrix = vec.transform([" ".join(text[j] for j in row) for row in group[i : i + 128]])
            for row in (matrix @ index).toarray():
                threshold = np.partition(row, -10)[-10]
                best = np.flatnonzero(row > threshold)
                ties = np.flatnonzero(row == threshold)[: 10 - len(best)]
                top = np.r_[best, ties]
                preds.append(top[np.argsort(-row[top], kind="stable")])
        yield np.vstack(preds)


def neural(tuned):
    import contrastive as encoder
    import torch

    encoder.seed()
    if tuned:
        docs = torch.tensor(np.load(encoder.ROOT / "docs.npy"), device="cuda")
    else:
        path = encoder.snapshot_download(encoder.MODEL, revision=encoder.REV, local_files_only=True)
        tokenizer = encoder.AutoTokenizer.from_pretrained(path, local_files_only=True)
        catalog, queries, _ = encoder.prepare(DATA, tokenizer, record=False)
        net = (
            encoder.AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=False)
            .to("cuda")
            .eval()
        )
        docs = encoder.embed(net, catalog)
    for key in VIEWS:
        if tuned:
            with np.load(encoder.ROOT / (key + ".npz")) as z:
                q = torch.tensor(z["q"], device="cuda")
        else:
            batch = queries[20000:] if key == "test" else queries[:2000]
            packed = [encoder.join(r, ix) for r, ix in zip(batch, encoder.slots(key), strict=True)]
            q = encoder.embed(net, packed)
        yield encoder.search(q, docs)[:, :10]


def run(method):
    data.verify(Path(__file__).resolve().parents[2], DATA, cached=False)
    catalog = sorted(json.loads((DATA / "catalog.json").read_bytes()), key=lambda r: r["item_id"])
    items = np.array([r["item_id"] for r in catalog])
    ids = [r["query_id"] for r in json.loads((DATA / "test_queries.json").read_bytes())]
    labels = json.loads((DATA / "train_gold.json").read_bytes())
    y = np.searchsorted(items, [r["item_id"] for r in labels])
    held = np.isin(y, np.random.default_rng(42).permutation(sorted(y))[:2000])
    if method == "bm25":
        rows = [labels[j] for j in np.r_[np.flatnonzero(held), np.flatnonzero(~held)]]
        rows.extend(json.loads((DATA / "test_queries.json").read_bytes()))
        results = list(bm25(catalog, rows))
    else:
        results = list(neural(method == "tuned"))
    hits = [int((a == y[held, None]).any(1).sum()) for a in results[:4]]
    output = Path("output") / method
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / "prediction.tmp"
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", *(f"item_id_{j}" for j in range(1, 11))])
        for q, row in zip(ids, results[4], strict=True):
            w.writerow([q, *items[row]])
    observed = (hits[0], sum(hits[1:]), hashlib.sha256(tmp.read_bytes()).hexdigest())
    print(method, "full hits, mixed hits, CSV digest:", observed)
    if observed != EXPECTED[method]:
        raise ValueError(f"Reference mismatch. Inspect {tmp}")
    dest = output / "submission.csv"
    if dest.exists() and dest.read_bytes() != tmp.read_bytes():
        raise FileExistsError(dest)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=EXPECTED)
    run(parser.parse_args().method)
