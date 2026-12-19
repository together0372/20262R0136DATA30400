"""Lexical overlap, brand and unit attributes, per-review field similarities."""

import re
import unicodedata

import numpy as np
from common import CASES, DATA, REF, ROOT, batches, pool, view
from product_attributes import brand_key, catalog_profile, compare, query_profile
from retrieval import clean, dataset, read_json, tokens
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)


def raw(data, test):
    rows = read_json(data, "test_queries.json" if test else "train_gold.json")
    if not test:
        ids = np.load(REF / "replay/source.npz")["ids"]
        lookup = {r["query_id"]: r for r in rows}
        rows = [lookup[i] for i in ids]
    return np.array([r["query_id"] for r in rows]), np.array(
        [[clean(s["text"]) for s in r["reviews"]] for r in rows], dtype=object
    )


def product(data):
    cat = sorted(read_json(data, "catalog.json"), key=lambda r: r["item_id"])
    brands = {b for c in cat if (b := brand_key(c["store"]))}
    docs = [catalog_profile(c) for c in cat]
    typ = {
        "brand": 0,
        "model": 1,
        "device": 2,
        "pack": 3,
        "clothing": 3,
        "length": 4,
        "mass": 4,
        "volume": 4,
        "dimensions": 4,
    }
    print("parsed catalog", len(docs))
    for test in (False, True):
        ids, txt = raw(data, test)
        for k in ["test"] if test else CASES:
            z = np.load(REF / k / "source.npz")
            p = z["pool"]
            assert np.array_equal(ids, z["ids"])
            queries = (
                txt
                if test or k == "replay"
                else txt[np.arange(2000)[:, None], view(k)[0][:2000, :3]]
            )
            out = np.zeros((*p.shape, 15), "f")
            for i, (texts, row) in enumerate(zip(queries, p)):
                q = query_profile(texts, brands)
                if not q.groups:
                    continue
                for j in np.flatnonzero(row >= 0):
                    a, b, repeated = compare(q, docs[row[j]])
                    for off, group in [(0, a), (6, b)]:
                        for key, val in group.items():
                            out[i, j, off + typ.get(key, 5)] += val
                    out[i, j, 12] = sum(repeated.values())
                    out[i, j, 13] = len(a)
                    out[i, j, 14] = len(b)
            np.save(ROOT / f"attrs_{k}.npy", out)
            print(k, "attributes", out.shape, int((out[:, :, 13] > 0).sum()))


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=[a-z0-9])[-_/](?=\d)", "", text)
    text = re.sub(r"(\d)\s+(gb|tb|oz|ml|mm|cm|mah|inch|kg|watts?)\b", r"\1\2", text)
    return text


def calc(data):
    cat = sorted(read_json(data, "catalog.json"), key=lambda r: r["item_id"])
    for key, fields, grams, df in [
        ("headline", ["title", "store"], (1, 2), 1),
        ("body", ["features", "description"], (1, 2), 2),
    ]:
        corpus = [normalize_text(" ".join(clean(c[f]) for f in fields)) for c in cat]
        vector = TfidfVectorizer(
            stop_words="english",
            dtype=np.float32,
            ngram_range=grams,
            min_df=df,
            max_df=0.28,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w\w+\b",
        )
        docs = vector.fit_transform(corpus)
        print(key, docs.shape)
        for test in (False, True):
            ids, txt = raw(data, test)
            queries = vector.transform(normalize_text(s) for s in txt.ravel())
            # One sparse matrix product per block. Share the same five reviews across validation splits.
            opts = ["test"] if test else CASES
            pools = {k: np.load(REF / k / "source.npz")["pool"] for k in opts}
            slots = {
                k: np.tile(np.arange(5), (len(txt), 1))
                if k in ("replay", "test")
                else view(k)[0][:2000, :3]
                for k in opts
            }
            out = {k: np.zeros((*pools[k].shape, slots[k].shape[1]), dtype="e") for k in opts}
            dt = docs.T.tocsr()
            for s in batches(len(txt), 80):
                a = (queries[s.start * 5 : s.stop * 5] @ dt).toarray().reshape(-1, 5, len(cat))
                for k in opts:
                    p = pools[k][s]
                    v = a[np.arange(len(p))[:, None, None], slots[k][s, None, :], p[:, :, None]]
                    v[p < 0] = 0
                    out[k][s] = v
            for k, v in out.items():
                assert np.array_equal(ids, np.load(REF / k / "source.npz")["ids"])
                np.save(ROOT / f"{key}_{k}.npy", v)
                print(key, k, v.shape)


def words(text):
    return [x for x in tokens(text) if len(x) > 1 and x not in ENGLISH_STOP_WORDS]


def overlap(mat, qmat, pool, padding=0):
    n = len(pool)
    nrev = qmat.shape[0] // n
    freq = np.bincount(mat.indices, minlength=mat.shape[1])
    weight = np.log((len(mat.indptr) + 1) / (1 + freq)).astype(np.float32)
    length = np.diff(mat.indptr)
    avg = max(1, length.mean())
    scores = np.zeros((*pool.shape, 10), np.float32)
    # Only intersect terms present in the candidate text. No validation relevance information.
    for i, group in enumerate(pool):
        mask = group >= 0
        p = group[mask]
        q = qmat[i * nrev : (i + 1) * nrev]
        col, ct = np.unique(q.indices, return_counts=True)
        if not len(col):
            continue
        sub = mat[p][:, col].toarray().astype(np.float32)
        count = sub.sum(0)
        w = weight[col]
        local = np.log((1 + len(p)) / (1 + count))
        rows = q[:, col].toarray().astype(np.float32)
        norm = 0.75 + 0.25 * length[p] / avg
        # Preserve the reduction shape of the original body and bigram matrix.
        # The 20 extra rows are zeros and never receive candidate IDs or scores.
        if padding:
            sub = np.pad(sub, ((0, padding), (0, 0)))
            norm = np.pad(norm, (0, padding), constant_values=1.0)
        per = (sub * w) @ rows.T
        shared = sub @ (w * np.maximum(ct - 1, 0))
        specific = sub @ (local * w * np.sqrt(ct))
        union = sub @ w
        x = np.stack(
            [
                np.log1p(union),
                np.log1p(specific),
                np.log1p(shared),
                np.log1p(per).mean(1),
                np.log1p(per.min(1)),
                np.log1p(per.max(1)),
                np.log1p(union / norm),
                (sub * w).max(1) / 5.0,
                (per > 0).mean(1),
                np.log1p(sub @ (local * (ct > 1))),
            ],
            axis=1,
        )
        scores[i, mask] = x[: len(p)]
    return scores


def fields(data):
    cats = sorted(read_json(data, "catalog.json"), key=lambda r: r["item_id"])
    views = dataset(data)[-1]
    for key, fields, grams in [
        ("title", ["title"], (1, 1)),
        ("store", ["store"], (1, 1)),
        ("body", ["features", "description"], (1, 1)),
        ("phrase", ["title", "features"], (2, 2)),
    ]:
        vec = CountVectorizer(
            binary=True,
            dtype=np.int32,
            tokenizer=words,
            token_pattern=None,
            ngram_range=grams,
            min_df=2 if grams == (2, 2) else 1,
            max_df=0.42,
        )
        mat = vec.fit_transform([" ".join(clean(c[f]) for f in fields) for c in cats])
        for k, queries in views.items():
            width = 5 if k in ("test", "replay") else 3
            reviews = [r for q in queries for r in q.reviews[:width]]
            x = overlap(
                mat, vec.transform(reviews), pool(k), 20 if key in ("body", "phrase") else 0
            )
            if key in ("body", "phrase"):
                x = x[:, :, [0, 2, 3, 4, 5, 6, 7, 8]]
            np.save(ROOT / k / (key + ".npy"), x)
            print("overlap", k, key, flush=True)


if __name__ == "__main__":
    product(DATA)
    calc(DATA)
    fields(DATA)
