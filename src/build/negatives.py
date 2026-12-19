"""Listwise MiniLM pre-adaptation on products excluded from evaluation."""

import time
from pathlib import Path

import numpy as np
from adaptive import CatalogSearch, unit
from common import DATA, ROOT, arrays
from dense import F, seed_everything, torch
from rerank import CrossReranker
from retrieval import load_catalog, load_queries


def representations(family, order):
    folder, keys = (
        ("work/mining", ("body", "title", "reviews"))
        if family == 0
        else ("work/embeddings", ("body", "name", "labeled"))
    )
    a, b, r = [np.load(Path(folder) / (k + ".npy")) for k in keys]
    return a, b, r.reshape(20000, 5, -1)[order]


@torch.no_grad()
def mine(order, y):
    results = []
    for family in range(2):
        a, b, r = representations(family, order)
        m = CatalogSearch(a, b, r[2000:], y[2000:], "cuda")
        ix = []
        for q in m.train.split(384):
            ix.append((unit(q.mean(1)) @ m.docs.T).topk(101).indices.cpu().numpy())
        s = np.concatenate(ix)
        s = s[
            np.arange(len(s))[:, None],
            np.argsort(s == y[2000:, None], axis=1, kind="stable")[:, :100],
        ]
        assert not (s == y[2000:, None]).any()
        results.append(s)
        del m, a, b, r
    return np.stack(results, 1)


def pack(reviews, slots, sep):
    return [t for i in slots for t in [*reviews[i], sep]][:-1]


def sample(hard, rng):
    neg = []
    for row in hard:
        used = []
        for family, lo, hi in [(0, 0, 4), (1, 0, 6), (0, 5, 21), (1, 20, 70)]:
            for k in rng.permutation(row[family, lo:hi]):
                if k not in used:
                    used.append(k)
                    break
        assert len(used) == 4
        neg.append(used)
    return np.array(neg)


def fit(ce, q, d, y, hard):
    net = ce.model
    net.requires_grad_(False)
    for layer in list(net.bert.encoder.layer[-4:]) + [net.bert.pooler, net.classifier]:
        layer.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.8e-5, weight_decay=0.01, fused=True)
    rng = np.random.default_rng(42)
    batch = 20
    steps = 2 * len(hard) // batch
    sep = ce.tokenizer.sep_token_id
    t = time.monotonic()
    net.train()
    for ep in range(2):
        choices = np.column_stack([y, sample(hard, rng)])
        assert not (choices[:, 1:] == y[:, None]).any()
        qs = [pack(r, rng.permutation(5)[: 3 if rng.random() < 0.30 else 5], sep) for r in q]
        losses = []
        for i, rows in enumerate(np.split(rng.permutation(len(q)), len(q) // batch)):
            step = ep * (steps // 2) + i + 1
            opt.param_groups[0]["lr"] = 1.8e-5 * min(step / 120, (steps + 1 - step) / (steps - 120))
            logits = ce._batch_logits(
                [qs[j] for j in rows for _ in range(5)], [d[c] for c in choices[rows].ravel()]
            ).view(-1, 5)
            loss = -F.log_softmax(logits, dim=1)[:, 0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.detach())
            if step % 150 == 0:
                print(
                    "step",
                    step,
                    round(torch.stack(losses[-150:]).mean().item(), 4),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    ce.save(ROOT / "list2.pt")


def run(data):
    seed_everything()
    ids, y, _, order = arrays(data)
    assert not set(y[:2000]) & set(y[2000:])
    hard = mine(order, y)
    print("mined", hard.shape, flush=True)
    ce = CrossReranker("cuda", True, 160)
    cat = load_catalog(data)
    rows = load_queries(data, cat, True)
    assert np.array_equal([rows[i].target for i in order], y)

    def encode(x, n):
        return [ts for i in range(0, len(x), 1024) for ts in ce._text_tokens(x[i : i + 1024], n)]

    d = encode(cat.dense_text, 112)
    # Keep both the opening and the conclusion of longer reviews.
    rv = encode([s for i in order for s in rows[i].reviews], 256)
    rv = [r if len(r) <= 36 else r[:23] + r[-13:] for r in rv]
    q = [rv[j : j + 5] for j in range(0, len(rv), 5)]
    print("packed", len(q), len(d), flush=True)
    if not (ROOT / "list2.pt").exists():
        fit(ce, q[2000:], d, y[2000:], hard)


if __name__ == "__main__":
    run(DATA)
