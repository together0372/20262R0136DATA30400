"""Mine hard alternatives beyond the first 20 positions and fine-tune a cross encoder."""

import time

import numpy as np
from common import CASES, DATA, ENC, REF, ROOT, arrays, batches, pool, view
from dense import F, seed_everything, torch
from rerank import CrossReranker
from retrieval import load_catalog, load_queries


@torch.no_grad()
def mine(y, order0, slots):
    def norm(a):
        return F.normalize(a, dim=-1)

    def emb(name):
        a = torch.as_tensor(np.load(ENC / f"{name}.npy"), device="cuda")
        return norm(a - a.mean(0))

    d = norm(0.65 * emb("body") + 0.35 * emb("name"))
    r = torch.as_tensor(
        np.load(ENC / "labeled.npy").reshape(20000, 5, -1)[order0[2000:]], device="cuda"
    )
    r = norm(r - r.mean((0, 1)))
    q = norm(torch.stack([r[i, s].mean(0) for i, s in enumerate(slots)]))
    out = []
    pos = []
    for s in batches(len(q), 256):
        v = q[s] @ d.T
        g = torch.as_tensor(y[s], device="cuda")
        a = v.gather(1, g[:, None])
        pos.append((v > a).sum(1).cpu().numpy() + 1)
        # Ranks before removing the target. Sample without including it in negatives.
        out.append(v.topk(50).indices.cpu().numpy())
    top = np.vstack(out)
    position = np.concatenate(pos)
    rng = np.random.default_rng(42)
    picks = [y]
    for lo, hi in [(0, 5), (5, 20), (20, 35), (35, 50)]:
        band = top[:, lo:hi]
        u = rng.random(band.shape)
        u[band == y[:, None]] = -1
        picks.append(band[np.arange(len(y)), u.argmax(1)])
    a = np.stack(picks, 1)
    assert (np.diff(np.sort(a, axis=1), axis=1) > 0).all()
    print("mined", a.shape, "target beyond 20", int((position > 20).sum()), flush=True)
    return a, position


def pack(row, s, sep):
    return [t for j in s for t in [*row[j], sep]][:-1]


def train(ce, q, d, y, ord0):
    rng = np.random.default_rng(42)
    slots = [rng.permutation(5)[: 3 if rng.random() < 0.5 else 5] for _ in y]
    pairs, pos = mine(y, ord0, slots)
    qs = [pack(r, s, ce.tokenizer.sep_token_id) for r, s in zip(q, slots, strict=True)]
    net = ce.model
    net.requires_grad_(False)
    for layer in [*net.bert.encoder.layer[-4:], net.bert.pooler, net.classifier]:
        layer.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.01, fused=True)
    blocks = np.split(rng.permutation(len(y)), 750)
    start = time.monotonic()
    losses = []
    net.train()
    for j, ix in enumerate(blocks, 1):
        opt.param_groups[0]["lr"] = 1e-5 * min(j / 60, (751 - j) / 690)
        logits = ce._batch_logits(
            [qs[i] for i in ix for _ in range(5)], [d[c] for c in pairs[ix].ravel()]
        ).view(-1, 5)
        w = torch.as_tensor(1.0 + 0.6 * (pos[ix] > 20), dtype=torch.float, device="cuda")
        # Listwise term plus comparisons with two less obvious competing products.
        obj = -0.75 * F.log_softmax(logits, dim=1)[:, 0] + 0.25 * F.softplus(
            logits[:, 3:] - logits[:, 0:1]
        ).mean(1)
        loss = (w * obj).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.detach())
        if j % 125 == 0:
            print(
                "train",
                j,
                round(torch.stack(losses[-125:]).mean().item(), 5),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    assert torch.isfinite(torch.stack(losses)).all()
    ce.save(ROOT / "mini.pt")
    print("Boundary loss", torch.stack(losses).view(6, -1).mean(1).cpu().tolist())


def run(data, include_test):
    seed_everything()
    torch.set_num_threads(4)
    ids, y, _, ord0 = arrays(data)
    assert not np.intersect1d(y[:2000], y[2000:]).size
    ce = CrossReranker("cuda", True, 192)
    ce.load(ROOT / "list2.pt")
    cat = load_catalog(data)
    rows = load_queries(data, cat, True)
    assert np.array_equal([rows[i].target for i in ord0], y)

    def enc(x, n):
        return [s for i in range(0, len(x), 512) for s in ce._text_tokens(x[i : i + 512], n)]

    d = enc(cat.dense_text, 112)

    def tokenized(rows):
        rv = enc([s for r in rows for s in r.reviews], 256)
        rv = [r if len(r) <= 36 else r[:23] + r[-13:] for r in rv]
        return [rv[j : j + 5] for j in range(0, len(rv), 5)]

    q = [] if include_test and (ROOT / "mini.pt").exists() else tokenized([rows[i] for i in ord0])
    if not (ROOT / "mini.pt").exists():
        train(ce, q[2000:], d, y[2000:], ord0)
    ce.load(ROOT / "mini.pt")
    for k in ["test"] if include_test else CASES:
        file = ROOT / f"ce_{k}.npy"
        if file.exists():
            continue
        p = pool(k)
        if k == "test":
            rows = load_queries(data, cat, False)
            assert np.array_equal([r.id for r in rows], np.load(REF / k / "source.npz")["ids"])
            q = tokenized(rows)
            slots = np.tile(np.arange(5), (len(q), 1))
        else:
            assert np.array_equal(ids[:2000], np.load(REF / k / "source.npz")["ids"])
            slots = view(k)[0][:2000, : 5 if k == "replay" else 3]
        qs = [pack(r, s, ce.tokenizer.sep_token_id) for r, s in zip(q, slots)]
        start = time.monotonic()
        assert len(qs) == len(p)
        if k == "test":
            parts = []
            for s in batches(len(p), 1000):
                path = ROOT / f"testpart_{s.start:05d}.npy"
                if not path.exists():
                    np.save(path, ce.score_prepared((qs[s], d, p[s])))
                parts.append(np.load(path))
                print("test", s.stop, round(time.monotonic() - start, 1), flush=True)
            scores = np.vstack(parts)
        else:
            scores = ce.score_prepared((qs, d, p))
        assert np.isfinite(scores).all()
        np.save(file, scores)
        print(k, int((p >= 0).sum()), "seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(DATA, False)
    run(DATA, True)
