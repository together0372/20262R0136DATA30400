"""Read the task files and build product-disjoint splits."""

import hashlib
import html
import io
import json
import re
import unicodedata
import zipfile

import numpy as np


class Archive:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.alignment = json.loads(self.zip.read("alignment.json"))

    def arrays(self, name):
        with np.load(io.BytesIO(self.zip.read(name)), allow_pickle=False) as archive:
            return dict(archive)

    def close(self):
        self.zip.close()


def verify(root, data, cached=True):
    for name, digest in json.loads((root / "checksums.json").read_text(encoding="utf8")).items():
        if not cached and name == "retrieval.zip":
            continue
        with (data / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong input bytes for {name}")


TAG = re.compile(r"</?[a-zA-Z][^<>\n]*>")


def clean(s):
    text = unicodedata.normalize("NFKC", html.unescape(s or ""))
    return " ".join(TAG.sub(" ", text).split())


def clean_words(s):
    s = unicodedata.normalize("NFKC", html.unescape(s or "")).casefold()
    return " ".join(re.findall(r"[^\W_]+", re.sub("<[^>]*>", " ", s)))


def load(data):
    def get(name):
        b = (data / (name + ".json")).read_bytes()
        return json.loads(b)

    cat = sorted(get("catalog"), key=lambda z: z["item_id"])
    ids = [r["item_id"] for r in cat]
    idx = {s: i for i, s in enumerate(ids)}
    train = get("train_gold")
    test = get("test_queries")
    assert len(cat) == len(idx) == 50000 and len(train) == 20000 and len(test) == 19858
    assert not any("item_id" in v for v in test)
    y = np.array([idx[r["item_id"]] for r in train])
    assert len(np.unique(y)) == 20000
    held = np.isin(y, np.random.default_rng(42).permutation(sorted(y))[:2000])
    order = np.r_[np.flatnonzero(held), np.flatnonzero(~held)]
    rows = [train[j] for j in order] + test
    assert all(len(q["reviews"]) == 5 for q in rows)
    qid = np.array([q["query_id"] for q in rows])
    assert len(set(qid)) == len(rows)

    labels = np.unique([str(r["category_path"]) for r in rows[2000:20000]], return_inverse=True)[1]

    def metadata(fn):
        return np.array(
            [
                [
                    t["timestamp"] / 86400000,
                    t["rating"],
                    int(t["verified_purchase"]),
                    np.log1p(t["helpful_vote"]),
                    np.log1p(len(fn(t["text"]).split())),
                ]
                for r in rows
                for t in r["reviews"]
            ],
            np.float64,
        )

    return (
        cat,
        y[order],
        qid,
        labels,
        metadata(clean).reshape(-1, 5, 5),
        metadata(clean_words).astype("f").astype("d"),
    )


def grouping(k):
    if k == "test":
        return (
            np.arange(100000, 199290).reshape(-1, 5),
            np.arange(100000).reshape(-1, 5),
            np.arange(20000),
        )
    if k == "full":
        return (
            np.arange(10000).reshape(-1, 5),
            np.arange(10000, 100000).reshape(-1, 5),
            np.arange(2000, 20000),
        )
    rng = np.random.default_rng(42)
    rot = int(k[-1])
    warm = rng.permutation(2000)[rot % 2 :: 2]
    slots = np.array([np.roll(rng.permutation(5), rot) for _ in range(20000)])
    loc = slots + 5 * np.arange(20000)[:, None]
    have = np.r_[np.sort(warm), np.arange(2000, 20000)]
    assert np.intersect1d(loc[:2000, :3], loc[have, 3:]).size == 0
    return loc[:2000, :3], loc[have, 3:], have
