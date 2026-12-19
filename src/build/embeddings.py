import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from common import DATA, ENC, bind, sha
from common import bind as save_json
from dense import MODEL, REVISION, Retriever, seed_everything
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
            save_json(meta, dict(sha256=sha(file)))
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


if __name__ == "__main__":
    seed_everything()
    cat = load_catalog(DATA)
    encode(DATA, cat, load_queries(DATA, cat, True), load_queries(DATA, cat, False), ENC, "cuda")
