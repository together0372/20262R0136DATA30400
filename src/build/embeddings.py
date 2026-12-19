"""Frozen Contriever vectors for retrieval and E5 vectors for mining training negatives."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from common import DATA, ENC, ROOT, bind, sha
from dense import MODEL, REVISION, Retriever, seed_everything
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from retrieval import clean, load_catalog, load_queries, read_json


@torch.inference_mode()
def encode(data, catalog, train, test, folder, device, local=True):
    folder.mkdir(exist_ok=True, parents=True)
    bind(
        folder / "inputs.json",
        dict(
            model=MODEL,
            revision=REVISION,
            device=device,
            files={
                n: sha(data / n)
                for n in ("train_gold.json", "catalog.json")
                + (("test_queries.json",) if test else ())
            },
            ordered=[
                hashlib.sha256("\n".join(v).encode()).hexdigest()
                for v in (catalog.ids, [q.id for q in train], [q.id for q in test])
            ],
            code={
                n: sha(Path(__file__).with_name(n))
                for n in ("embeddings.py", "dense.py", "retrieval.py")
            },
        ),
    )
    model = None

    def get(key, texts, length):
        nonlocal model
        file = folder / (key + ".npy")
        meta = folder / (key + ".json")
        if not file.is_file() or not meta.exists():
            if model is None:
                model = Retriever(device, 96, local)
                model.model.eval()
            model.document_length = length
            print("Encoding", key, len(texts), length, flush=True)
            vectors = model._encode_documents(texts).cpu().numpy()
            np.save(file, vectors)
            bind(meta, dict(sha256=sha(file)))
        assert sha(file) == json.loads(meta.read_bytes())["sha256"]
        x = np.load(file)
        assert len(x) == len(texts) and np.isfinite(x).all()
        return x

    docs = get("body", catalog.dense_text, 224)
    records = {v["item_id"]: v for v in read_json(data, "catalog.json")}
    titles = get(
        "name",
        [". ".join([clean(records[p][k]) for k in ("title", "store")]) for p in catalog.ids],
        80,
    )

    def reviews(rows, key):
        return get(key, [v for q in rows for v in q.reviews], 192).reshape(len(rows), 5, -1)

    return docs, titles, reviews(train, "labeled"), reviews(test, "test") if test else None


E5_FOLDER = Path("models/e5-large-v2")
E5_REVISION = "f169b11e22de13617baa190a028a32f3493550b6"


@torch.inference_mode()
def encode_e5(data, folder, include_test=False):
    seed_everything()
    folder.mkdir(parents=True, exist_ok=True)
    assert (
        sha(E5_FOLDER / "model.safetensors")
        == "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
    )
    tokenizer = AutoTokenizer.from_pretrained(E5_FOLDER, local_files_only=True)
    model = (
        AutoModel.from_pretrained(E5_FOLDER, local_files_only=True, dtype=torch.bfloat16)
        .eval()
        .cuda()
    )

    def generate(name, texts, limit, source):
        bind(
            folder / (name + "_info.json"),
            dict(
                rev=E5_REVISION,
                code=sha(Path(__file__)),
                data=sha(data / source),
                limit=limit,
                n=len(texts),
            ),
        )
        target = folder / (name + ".npy")
        if target.exists():
            assert sha(target) == json.loads((folder / (name + "_hash.json")).read_bytes())["sha"]
            return
        t = time.time()
        values = np.empty((len(texts), 1024), np.float32)
        order = np.argsort([len(v) for v in texts], kind="stable")
        for start in range(0, len(order), 96):
            ix = order[start : start + 96]
            x = tokenizer(
                [texts[i] for i in ix],
                padding=True,
                truncation=True,
                max_length=limit,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to("cuda")
            v = model(**x).last_hidden_state.float()
            mask = x.attention_mask.unsqueeze(-1)
            values[ix] = F.normalize((v * mask).sum(1) / mask.sum(1), dim=-1).cpu().numpy()
            if start % 9600 == 0:
                print(name, start, len(texts), round(time.time() - t, 1), flush=True)
        assert np.isfinite(values).all()
        np.save(target, values)
        bind(folder / (name + "_hash.json"), dict(sha=sha(target)))
        print(name, "done", round(time.time() - t, 1), flush=True)

    cat = sorted(read_json(data, "catalog.json"), key=lambda r: r["item_id"])
    generate(
        "body",
        [
            "passage: "
            + ". ".join(
                filter(None, (clean(r[k]) for k in ("title", "store", "features", "description")))
            )
            for r in cat
        ],
        224,
        "catalog.json",
    )

    def reviews(name, source):
        generate(
            name,
            ["query: " + clean(r["text"]) for a in read_json(data, source) for r in a["reviews"]],
            160,
            source,
        )

    reviews("reviews", "train_gold.json")
    generate(
        "title",
        ["passage: " + clean(r["title"]) + ". " + clean(r["store"]) for r in cat],
        80,
        "catalog.json",
    )
    if include_test:
        reviews("test", "test_queries.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["e5"]:
        encode_e5(DATA, ROOT / "mining")
    elif len(sys.argv) == 1:
        seed_everything()
        cat = load_catalog(DATA)
        encode(
            DATA, cat, load_queries(DATA, cat, True), load_queries(DATA, cat, False), ENC, "cuda"
        )
    else:
        raise SystemExit("Usage: embeddings.py [e5]")
