"""Review-level attention and catalog neighborhood scores."""

import numpy as np
import torch
from common import CASES, DATA, ENC, REF, ROOT, arrays, batches, read_json, view
from dense import seed_everything
from torch.nn import functional as F


def norm(x):
    return F.normalize(x, dim=-1)


def documents():
    a, b = [torch.tensor(np.load(ENC / f"{k}.npy"), device="cuda") for k in ("body", "name")]
    a, b = norm(a - a.mean(0)), norm(b - b.mean(0))
    d = norm(0.65 * a + 0.35 * b)
    return a, b, d


def cue(q, docs):
    avg = norm(q.mean(1))
    agree = (q * avg[:, None]).sum(2)
    z = [agree, agree - agree.mean(1, keepdim=True)]
    mats = []
    for field in docs:
        sim = q @ field.T
        best = sim.topk(20, dim=2)
        high = best.values
        simtop = high[:, :, 0]
        z.extend(
            [simtop, simtop - high[:, :, 1], simtop - high[:, :, 9], high.mean(2), high.std(2)]
        )
        mats.append(sim)
    z.append((mats[0].argmax(2) == mats[1].argmax(2)).float())
    return torch.stack(z, 2), mats


class Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(18, 24), torch.nn.GELU(), torch.nn.Linear(24, 1)
        )

    def forward(self, x):
        # Retain evidence from every review even if one is very informative.
        return 0.8 * torch.softmax(self.net(x).squeeze(2), 1) + 0.2 / x.shape[1]


def fit(q, y, docs):
    train = []
    for m in (3, 5):
        xs = []
        scores = []
        for s in batches(len(q), 96):
            z, v = cue(q[s, :m], docs)
            # Mine negatives on the mean review. The label is only used for supervised training.
            logits = v[2].mean(1)
            gold = y[s]
            logits.scatter_(1, gold[:, None], -torch.inf)
            cols = torch.cat([gold[:, None], logits.topk(48).indices], 1)
            a = v[2].gather(2, cols[:, None].expand(-1, m, -1))
            xs.append(z)
            scores.append(a)
        train.append((torch.cat(xs), torch.cat(scores)))
    mu = torch.cat([x.flatten(0, 1) for x, v in train]).mean(0)
    sd = torch.cat([x.flatten(0, 1) for x, v in train]).std(0).clamp_min(0.001)
    net = Gate().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
    rng = np.random.default_rng(42)
    for epoch in range(8):
        for ix in np.array_split(rng.permutation(len(q)), 70):
            loss = 0
            for x, s in train:
                w = net((x[ix] - mu) / sd)
                z = (s[ix] * w[:, :, None]).sum(1) * 50
                loss = loss + (torch.logsumexp(z, 1) - z[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def neighbor(d):
    out = []
    means = []
    for sl in batches(len(d), 384):
        v = (d[sl] @ d.T).topk(21)
        out.append(
            torch.stack([v.values[:, 1], v.values[:, 1:].mean(1), v.values[:, 1:].std(1)], 1)
        )
        means.append(d[v.indices[:, 1:]].mean(1))
    return torch.cat(out), torch.cat(means)


@torch.no_grad()
def compute(k, q, p, docs, params, geometry):
    net, mu, sd = params
    rho, near = geometry
    out = []
    weights = []
    per = []
    for sl in batches(len(q), 80):
        rv = q[sl]
        idx = torch.tensor(p[sl], device="cuda").long().clamp_min(0)
        z, v = cue(rv, docs)
        w = net((z - mu) / sd)
        weights.append(w.cpu().numpy())
        avg = norm(rv.mean(1))
        weighted = norm((rv * w[:, :, None]).sum(1))
        feat = []
        raw = []
        for mat, field in zip(v, docs):
            g = mat.gather(2, idx[:, None].expand(-1, rv.shape[1], -1))
            raw.append(g.transpose(1, 2))
            peak = mat.topk(10, dim=2).values[:, :, -1:]
            contrast = g - peak
            wm = (g * w[:, :, None]).sum(1)
            full = (weighted @ field.T).gather(1, idx)
            feat.extend(
                [
                    wm,
                    wm - g.mean(1),
                    full,
                    full - (avg @ field.T).gather(1, idx),
                    (contrast.relu() * w[:, :, None]).sum(1),
                    (contrast.gt(0) * w[:, :, None]).sum(1),
                    g.gather(1, w.argmax(1)[:, None, None].expand(-1, 1, g.shape[2])).squeeze(1),
                ]
            )
        sim = (avg @ docs[2].T).gather(1, idx)
        other = (avg @ near.T).gather(1, idx)
        rawf = torch.cat(
            [
                rho[idx],
                torch.stack(
                    [
                        sim,
                        other,
                        sim - other,
                        sim - 0.5 * rho[idx][:, :, 1],
                        (weighted @ near.T).gather(1, idx),
                    ],
                    2,
                ),
            ],
            2,
        )
        learned = torch.stack(feat, 2)
        vout = torch.cat([rawf, learned], 2).cpu().numpy()
        vout[p[sl] < 0] = 0
        out.append(vout)
        per.append(torch.stack(raw, 3).cpu().numpy().astype("e"))
        del v
    x = np.vstack(out)
    weights = np.vstack(weights)
    assert x.shape[2] == 29 and np.isfinite(x).all() and np.allclose(weights.sum(1), 1)
    np.save(ROOT / f"geometry_{k}.npy", x)
    np.save(ROOT / f"review_{k}.npy", np.vstack(per))
    np.save(ROOT / f"weights_{k}.npy", weights)
    print(k, "mean strongest review", weights.max(1).mean())


def run(data):
    seed_everything()
    torch.set_num_threads(4)
    ids, y, _, order = arrays(data)
    docs = documents()
    lab = torch.tensor(np.load(ENC / "labeled.npy").reshape(20000, 5, -1)[order], device="cuda")
    mean = lab[2000:].mean((0, 1))
    lab = norm(lab - mean)
    assert not np.intersect1d(y[:2000], y[2000:]).size
    params = fit(lab[2000:], torch.tensor(y[2000:], device="cuda"), docs)
    print("trained attention")
    geo = neighbor(docs[2])
    for k in CASES + ["test"]:
        z = np.load(REF / k / "source.npz")
        p = z["pool"]
        if k == "test":
            assert np.array_equal(
                z["ids"], [q["query_id"] for q in read_json(data, "test_queries.json")]
            )
            q = norm(
                torch.tensor(np.load(ENC / "test.npy").reshape(len(p), 5, -1), device="cuda") - mean
            )
        else:
            assert np.array_equal(z["ids"], ids[:2000])
            slots = view(k)[0][:2000, : 5 if k == "replay" else 3]
            q = lab[np.arange(2000)[:, None], slots]
        compute(k, q, p, docs, params, geo)


if __name__ == "__main__":
    run(DATA)
