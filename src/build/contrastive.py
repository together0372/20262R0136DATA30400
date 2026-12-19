"""A single shared encoder trained from the public MS MARCO checkpoint on the supplied data."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import hashlib
import html
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

MODEL = "facebook/contriever-msmarco"
REV = "abe8c1493371369031bcb1e02acb754cf4e162fa"
ROOT = Path("work/contrastive")
EPOCHS = 5
N = 2000
GPU = "cuda"


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def clean(s):
    return " ".join(re.sub(r"<[^>]*>", " ", html.unescape(s or "")).split())


def read(data, record):
    inputs = {}

    def get(key):
        b = (data / (key + ".json")).read_bytes()
        inputs[key] = hashlib.sha256(b).hexdigest()
        return json.loads(b)

    cat = sorted(get("catalog"), key=lambda r: r["item_id"])
    train = get("train_gold")
    test = get("test_queries")
    product = {v["item_id"]: i for i, v in enumerate(cat)}
    y = np.array([product[r["item_id"]] for r in train])
    assert len(product) == 50000 and len(set(y)) == 20000 and len(test) == 19858
    assert not any("item_id" in r for r in test)
    flag = np.isin(y, np.random.default_rng(42).permutation(sorted(y))[:N])
    pos = np.r_[np.flatnonzero(flag), np.flatnonzero(~flag)]
    y = y[pos]
    assert not np.intersect1d(y[:N], y[N:]).size
    rows = [train[i] for i in pos] + test
    assert all(len(r["reviews"]) == 5 for r in rows)
    if record:
        ROOT.mkdir(parents=True, exist_ok=True)
        f = ROOT / "inputs.json"
        if f.exists():
            assert inputs == json.loads(f.read_bytes())
        f.write_text(json.dumps(inputs, indent=2))
    return cat, rows, y


def slots(k):
    if k in ("replay", "test"):
        return np.tile(np.arange(5), (N if k == "replay" else 19858, 1))
    rng = np.random.default_rng(42)
    rng.permutation(N)
    return np.array([np.roll(rng.permutation(5), int(k[-1]))[:3] for _ in range(N)])


def encode_text(tok, lines, limit):
    result = []
    for i in range(0, len(lines), 768):
        result += tok(
            lines[i : i + 768],
            truncation=True,
            max_length=limit,
            add_special_tokens=False,
            verbose=False,
        ).input_ids
    return result


def join(row, which):
    return [101] + [t for i in which for t in [*row[i], 102]]


def prepare(data, tok, record=True):
    cat, rows, y = read(data, record)
    assert tok.cls_token_id == 101 and tok.sep_token_id == 102 and tok.pad_token_id == 0
    docs = [
        ". ".join(
            filter(None, [clean(row.get(a)) for a in ("title", "store", "features", "description")])
        )
        for row in cat
    ]
    d = [[101, *a, 102] for a in encode_text(tok, docs, 222)]
    tokens = encode_text(tok, [clean(v["text"]) for q in rows for v in q["reviews"]], 384)
    rv = [a if len(a) <= 60 else a[:40] + a[-20:] for a in tokens]
    q = [rv[i : i + 5] for i in range(0, len(rv), 5)]
    if record:
        np.savez(ROOT / "ids.npz", y=y)
    return d, q, y


def batch(model, rows):
    n = ((max(map(len, rows)) + 7) // 8) * 8
    ids = np.zeros((len(rows), n), np.int64)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = r
    token = torch.from_numpy(ids).to(GPU)
    mask = token.ne(0).long()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(input_ids=token, attention_mask=mask).last_hidden_state
    return F.normalize((h.float() * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True), dim=1)


@torch.no_grad()
def embed(net, rows, size=80):
    ix = np.argsort([len(a) for a in rows], kind="stable")
    out = torch.empty((len(rows), net.config.hidden_size), device=GPU)
    for j in range(0, len(ix), size):
        m = ix[j : j + size]
        out[m] = batch(net, [rows[i] for i in m])
    return out


def contrast(net, qs, ds, doc_ids, y, opt):
    # Gradient caching. Dropout is disabled for identical forward/recompute embeddings.
    # Random query subsets and randomly drawn negatives provide data augmentation.
    n = len(qs)
    rows = qs + ds
    groups = [rows[j : j + 24] for j in range(0, len(rows), 24)]
    with torch.no_grad():
        cached = torch.cat([batch(net, g) for g in groups])
    cached.requires_grad_(True)
    logits = cached[:n] @ cached[n:].T / 0.035
    gold = torch.as_tensor(doc_ids, device=GPU)[None, :] == torch.as_tensor(y, device=GPU)[:, None]
    assert (gold.sum(1) == 1).all()
    loss = F.cross_entropy(logits, gold.float().argmax(1))
    loss.backward()
    grads = cached.grad.detach()
    opt.zero_grad(set_to_none=True)
    for j, rows in enumerate(groups):
        v = batch(net, rows)
        if j == 0:
            assert torch.allclose(v.detach(), cached[: len(v)], atol=2e-5, rtol=0)
        v.backward(grads[24 * j : 24 * j + len(rows)])
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss.item()


@torch.no_grad()
def search(q, d, k=160):
    return np.vstack(
        [(chunk @ d.T).topk(k).indices.cpu().numpy().astype("i") for chunk in q.split(256)]
    )


def snapshot(net, d, q, y, e):
    start = time.monotonic()
    docs = embed(net, d)
    query = embed(net, [join(row, range(5)) for row in q[:20000]])
    p = search(query, docs)
    order = np.random.default_rng(2026).permutation(N)[500:]
    hit = p[order] == y[order, None]
    scores = [int(hit[:, :k].sum()) for k in [1, 10, 30, 100, 160]]
    if e in (2, 4, 5):
        np.savez(ROOT / f"epoch{e}.npz", p=p.astype("uint16"))
    print(
        "epoch",
        e,
        "dev1500",
        scores,
        "retrieval seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return p, scores[1] + 0.5 * scores[3]


def train(net, d, q, y):
    net.requires_grad_(False)
    for layer in net.encoder.layer[-6:]:
        layer.requires_grad_(True)
    net.eval()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-5, fused=True, weight_decay=0.01)
    rng = np.random.default_rng(42)
    history = []
    best = -1
    path = ROOT / "checkpoint.pt"
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        history, best = ck["history"], ck["best"]
        e0 = len(history)
        p = (
            ck["candidates"].numpy()
            if "candidates" in ck
            else np.load(ROOT / f"epoch{e0}.npz")["p"].astype("i")
        )
        del ck
    else:
        e0 = 0
        p, _ = snapshot(net, d, q, y, 0)
    for e in range(e0 + 1, EPOCHS + 1):
        losses = []
        start = time.monotonic()
        # A fresh full-catalog retrieval after each epoch updates the negative lists.
        neg = p[N:][
            np.arange(18000)[:, None],
            np.argsort(p[N:] == y[N:, None], axis=1, kind="stable")[:, :100],
        ]
        assert not (neg == y[N:, None]).any()
        for j, ix in enumerate(np.split(rng.permutation(18000) + N, 150), 1):
            t = (e - 1) * 150 + j
            opt.param_groups[0]["lr"] = 2e-5 * min(
                t / 50, (EPOCHS * 150 + 1 - t) / (EPOCHS * 150 - 50)
            )
            qs = [join(q[i], rng.permutation(5)[: 3 if rng.random() < 0.35 else 5]) for i in ix]
            neg_ids = neg[
                ix - N,
                np.where(
                    rng.random(len(ix)) < 0.55,
                    rng.integers(0, 10, len(ix)),
                    rng.integers(10, 70, len(ix)),
                ),
            ]
            doc_ids = np.unique(np.r_[y[ix], neg_ids])
            loss = contrast(net, qs, [d[c] for c in doc_ids], doc_ids, y[ix], opt)
            losses.append(loss)
            if j % 25 == 0:
                print(
                    "epoch",
                    e,
                    "step",
                    j,
                    "loss",
                    round(float(np.mean(losses[-25:])), 4),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert np.isfinite(losses).all()
        p, metric = snapshot(net, d, q, y, e)
        state = {k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad}
        history.append(dict(epoch=e, dev_score=metric, loss=float(np.mean(losses))))
        if metric > best:
            best = metric
            torch.save(dict(model=state, epoch=e), ROOT / "best.pt")
        torch.save(
            dict(
                model=state,
                opt=opt.state_dict(),
                candidates=torch.from_numpy(p),
                rng=rng.bit_generator.state,
                history=history,
                best=best,
            ),
            ROOT / "next.pt",
        )
        (ROOT / "next.pt").replace(path)
        (ROOT / "training.json").write_text(json.dumps(history, indent=2))


def evaluate(net, d, q):
    best = torch.load(ROOT / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(best["model"], strict=False)
    net.eval()
    np.save(ROOT / "docs.npy", embed(net, d).cpu().numpy())
    for k in ["replay", "r0", "r1", "r2", "test"]:
        queries = q[20000:] if k == "test" else q[:N]
        v = embed(net, [join(row, ix) for row, ix in zip(queries, slots(k), strict=True)])
        np.savez(ROOT / f"{k}.npz", q=v.cpu().numpy())
        print("Encoded", k, v.shape, flush=True)


if __name__ == "__main__":
    seed()
    path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    d, q, y = prepare(Path(sys.argv[1]), tok)
    net = (
        AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=False).to(GPU).eval()
    )
    train(net, d, q, y)
    evaluate(net, d, q)
