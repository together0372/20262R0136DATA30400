"""Frozen E5 inference. No review content leaves this machine."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from common import bind, sha
from dense import AutoModel, AutoTokenizer, F, seed_everything, torch
from retrieval import clean, read_json

MODEL = Path("models/e5-large-v2")
REV = "f169b11e22de13617baa190a028a32f3493550b6"
OUT = Path("work")


@torch.inference_mode()
def encode(data, folder, include_test=False):
    seed_everything()
    folder.mkdir(parents=True, exist_ok=True)
    assert (
        sha(MODEL / "model.safetensors")
        == "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16).eval().cuda()
    )

    def generate(name, texts, limit, source):
        bind(
            folder / (name + "_info.json"),
            dict(
                rev=REV,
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
    encode(Path(sys.argv[1]), OUT / "mining", "--test" in sys.argv)
