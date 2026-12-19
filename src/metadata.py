"""Cross-fitted catalog date profiles and query-to-product style compatibility."""

import re

import lightgbm as lgb
import numpy as np
from data import clean, grouping
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

SEED = 42


def basis(x):
    # Soft time bins; no metadata tokens or review labels at the query side.
    centers = np.arange(2008, 2025, 2)
    raw = np.exp(-0.5 * ((x[..., None] - centers) / 1.4) ** 2)
    return raw / np.maximum(raw.sum(-1, keepdims=True), 1.0e-12)


def matrix(catalog):
    title = [clean(p.get("title")) for p in catalog]
    stores = [clean(p.get("store")) for p in catalog]
    fields = [
        " ".join((t, t, s, s, clean(p.get("features")), clean(p.get("description"))))
        for t, s, p in zip(title, stores, catalog, strict=True)
    ]
    pieces = []
    for texts, n, kwargs, scale in [
        (fields, 180000, dict(ngram_range=(1, 2), min_df=3, max_df=0.45), 1.0),
        (title, 120000, dict(analyzer="char_wb", ngram_range=(3, 5), min_df=5), 0.85),
        (
            [t + " " + s for t, s in zip(title, stores)],
            90000,
            dict(ngram_range=(1, 2), min_df=2),
            0.85,
        ),
    ]:
        vectorizer = TfidfVectorizer(max_features=n, dtype=np.float32, sublinear_tf=True, **kwargs)
        pieces.append(vectorizer.fit_transform(texts) * scale)
        print("Field matrix", pieces[-1].shape, pieces[-1].nnz, flush=True)
    return normalize(hstack(pieces, format="csr"))


def crossfit(x, observed, values):
    result = np.full((x.shape[0], values.shape[1]), np.nan, np.float32)
    folds = np.empty(x.shape[0], int)
    for k, (train, hold) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(x)):
        use = train[observed[train]]
        if np.intersect1d(use, hold).size or len(use) == 0:
            raise ValueError("Misaligned folds")
        model = Ridge(alpha=0.8, solver="lsqr", tol=0.002, max_iter=35)
        model.fit(x[use], values[use])
        result[hold] = model.predict(x[hold])
        folds[hold] = k
        print("Catalog fold", k + 1, "observed products", len(use), flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Invalid profile")
    return result, folds


def temporal_inputs(years, pool, pred, prior):
    # Gaussian proximity for predicted center and log overlap with a smoothed date prior.
    rows = np.maximum(pool, 0)
    avg = years.mean(1, keepdims=True)
    loc = pred[:, 0] + 2018
    score = -0.5 * ((avg - loc[rows]) / 2.4) ** 2
    mass = np.maximum(pred[:, -len(prior) :], prior * 0.1)
    mass /= mass.sum(1, keepdims=True)
    overlap = np.einsum("nk,nmk->nm", basis(years).mean(1), mass[rows] / np.maximum(prior, 0.01))
    density = np.log(np.maximum(overlap, 1e-6))
    inputs = np.stack([score, density], axis=2).astype(np.float32)
    inputs[pool < 0] = 0
    return inputs


def profiles(cat, y, meta):
    matrix_x = matrix(cat)
    years = meta[:20000, :, 0] / 365.2425 + 1970
    labels = np.full((len(cat), 10), np.nan, np.float32)
    labels[y] = np.column_stack((years.mean(1) - 2018, basis(years).mean(1)))
    results = []
    for observed in (y[2000:], y):
        mask = np.zeros(len(cat), bool)
        mask[observed] = True
        prediction, _ = crossfit(matrix_x, mask, labels)
        results.append((prediction, labels[mask, 1:].mean(0)))
    return results


def style(x):
    x = x or ""
    n = max(1, len(x))
    words = x.split()
    years = [int(v) for v in re.findall(r"(?<!\d)(?:19[89]\d|20[012]\d)(?!\d)", x)]
    return [
        n,
        len(words),
        len(set(words)),
        len(set(x)),
        sum(v.isupper() for v in x) / n,
        sum(v.isdigit() for v in x) / n,
        sum(ord(v) > 127 for v in x) / n,
        max(years, default=0),
        min(years, default=0),
        sum(v.istitle() for v in words) / max(len(words), 1),
        *[
            x.count(v)
            for v in (
                " ",
                "-",
                "|",
                ",",
                ".",
                ":",
                "/",
                "(",
                ")",
                "<",
                "&",
                "!",
                "[",
                "™",
                "®",
                "+",
                '"',
                "\n",
            )
        ],
    ]


def signals(meta):
    years = meta[:, :, 0] / 365.2425 + 1970
    gap = np.diff(np.sort(years, 1), axis=1)
    return np.column_stack(
        [
            years.mean(1),
            years.min(1),
            years.max(1),
            years.std(1),
            gap.min(1),
            gap.max(1),
            np.median(years, axis=1),
            meta[:, :, 1:].mean(1),
            meta[:, :, 1:].std(1),
            meta[:, :, 1:].max(1),
            meta[:, :, 1:].min(1),
        ]
    ).astype("f")


def attributes(cat):
    f = []
    stores = np.asarray([clean(a["store"]).casefold() for a in cat])
    _, inv, count = np.unique(stores, return_inverse=True, return_counts=True)
    f.append(count[inv, None])
    for k in ("title", "store", "features", "description"):
        x = np.array([style(r[k]) for r in cat], np.float32)
        f.append(x)
        f.append(
            np.column_stack([np.bincount(inv, weights=v)[inv] / count[inv] for v in x[:, :2].T])
        )
    return np.hstack(f).astype("f")


def products(a, b):
    # a = grouped review summaries. b = length, casing, punctuation and formatting.
    z = np.column_stack(
        [
            (a[:, 0] - 2018) * 0.3,
            a[:, 3] - 1.5,
            a[:, 7] - 4,
            a[:, 8] - 0.7,
            a[:, 9] - 0.5,
            a[:, 10] - 3.5,
        ]
    )
    t = np.log1p(b).astype("f")
    k = np.r_[0, *(np.arange(1 + i * 31, 1 + i * 31 + 12) for i in (0, 2, 3))]
    return np.column_stack(
        [a, b, (z[:, :, None] * (t[:, None, k] - 1)).reshape(len(a), -1)]
    ).astype("f")


def fit_style(cat, labels, y, meta):
    info = attributes(cat)
    m = signals(meta[2000:20000])
    models = []
    rng = np.random.default_rng(42)
    for j, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=42).split(info)):
        idx = np.flatnonzero(np.isin(y[2000:], tr))
        assert not np.intersect1d(y[2000:][idx], np.r_[te, y[:2000]]).size
        pairs = [idx]
        order_c = [np.flatnonzero(labels[idx] == c) for c in np.unique(labels[idx])]
        for _ in range(6):
            dest = np.empty(len(idx), int)
            for v in order_c:
                q = rng.permutation(v)
                dest[q] = idx[np.roll(q, 1)]
            assert not (idx == dest).any()
            pairs.append(dest)
        col = np.argsort(rng.random((len(idx), 7)), axis=1)
        pairs = np.take_along_axis(np.stack(pairs, 1), col, axis=1)
        x = products(np.repeat(m[idx], 7, 0), info[y[2000:][pairs.ravel()]])
        ds = lgb.Dataset(x, label=(col == 0).ravel().astype("f"), group=np.full(len(idx), 7))
        conf = dict(
            objective="lambdarank",
            metric="None",
            num_leaves=19,
            max_bin=63,
            learning_rate=0.055,
            feature_fraction=0.8,
            min_data_in_leaf=120,
            lambda_l2=7,
            verbosity=-1,
            seed=42,
            deterministic=True,
            force_col_wise=True,
            num_threads=6,
        )
        model = lgb.train(conf, ds, num_boost_round=120)
        assert model.num_trees() > 1

        models.append((te, model))
    return info, models


def evaluate(view, p, meta, models, profiles):
    reviews = meta.reshape(-1, 5)[grouping(view)[0]]
    years = reviews[:, :, 0] / 365.2425 + 1970
    time = np.zeros(p.shape, "f")
    for start in range(0, len(p), 512):
        s = slice(start, start + 512)
        a, b = temporal_inputs(years[s], p[s], *profiles[view == "test"]).transpose(2, 0, 1)
        time[s] = np.clip(0.5 * a + 0.75 * b, -2.0, 2.0)
    q = signals(reviews)
    info, folds = models
    scores = np.zeros(p.shape, "f")
    for hold, model in folds:
        mask = np.zeros(len(info) + 1, bool)
        mask[hold] = True
        i, j = np.nonzero(mask[p])
        for start in range(0, len(i), 20000):
            r = i[start : start + 20000]
            c = j[start : start + 20000]
            scores[r, c] = model.predict(products(q[r], info[p[r, c]]), num_threads=6)
    return scores, time
