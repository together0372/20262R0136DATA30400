"""Two grouped linear likelihoods: catalog first, then history conditional on catalog."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from scipy.special import expit, logsumexp


def train(p, y, x, h, tm, splits, catalog_mask, history_mass, penalty=35.0, hist_penalty=6.0):
    def gpu(a):
        return torch.as_tensor(a, device="cuda")

    nview = 4
    valid = gpu(p >= 0)
    label = gpu(p == y[:, None])
    n = valid.sum(1, keepdim=True)
    a = gpu(x)
    a -= a.sum(1, keepdim=True) / n[:, :, None]
    a.masked_fill_(~valid[:, :, None], 0)
    b = gpu(h)
    mask = torch.zeros((len(p), len(splits)), device="cuda")
    for j, (tr, te) in enumerate(splits):
        assert not np.intersect1d(y[tr], y[te]).size
        mask[np.concatenate([tr + g * 2000 for g in range(nview)]), j] = 1
    mask *= label.any(1)[:, None]
    mass = mask * gpu(np.repeat([0.5] + [0.5 / 3] * 3, 2000).astype("f"))[:, None]
    sd = (((a.square().sum(1) / n).T @ mass) / mass.sum(0)).sqrt().clamp_min(0.035)
    times = gpu(tm)[:, :, None]
    cm = gpu(catalog_mask.astype("f"))

    def optimize(fixed, feat, coef, m, decay, epochs, lr):
        w = torch.zeros_like(coef, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        for j in range(epochs):
            if j == 195:
                opt.param_groups[0]["lr"] = 0.008
            logits = fixed + feat @ (w * coef)
            pos = logits.masked_fill(~label[:, :, None], 0).sum(1)
            val = (
                (torch.logsumexp(logits.masked_fill(~valid[:, :, None], -torch.inf), 1) - pos) * m
            ).sum()
            obj = val + decay * w.square().sum()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        assert torch.isfinite(obj)
        return w.detach() * coef

    methods = len(cm)
    wc = optimize(
        times,
        a,
        cm.T.repeat_interleave(len(splits), dim=1) / sd.repeat(1, methods),
        mass.repeat(1, methods),
        penalty,
        180,
        0.045,
    )
    fixed = times + a @ wc
    weights = torch.cat(
        [mask * gpu(np.repeat(w, 2000).astype("f"))[:, None] for w in history_mass], 1
    )
    wh = optimize(
        fixed,
        b,
        torch.ones((b.shape[2], weights.shape[1]), device="cuda"),
        weights,
        hist_penalty,
        260,
        0.035,
    )
    return wc.cpu().numpy(), wh.cpu().numpy()


def order(p, val, k):
    return np.argsort(-np.where(p >= 0, val, -np.inf), axis=1, kind="stable")[:, :k]


def apply(p, score, k=10):
    return np.take_along_axis(p, order(p, score, k), axis=1)


def oof(p, x, h, tm, wc, wh, splits):
    c = np.empty(p.shape, "f")
    d = np.empty_like(c)
    for j, (_, te) in enumerate(splits):
        idx = np.concatenate([te + g * 2000 for g in range(4)])
        c[idx] = x[idx] @ wc[:, j] + tm[idx]
        d[idx] = h[idx] @ wh[:, j]
    assert np.isfinite(c + d).all()
    return c, d


def splits():
    # A pre-defined audit partition. Keep all views of each product together.
    ids = np.random.default_rng(2026).permutation(2000)
    train, test = ids[500:], ids[:500]
    return [(np.delete(train, np.arange(i, len(train), 5)), train[i::5]) for i in range(5)] + [
        (train, test)
    ]


def mixed(ix):
    return np.concatenate([ix + g * 2000 for g in (1, 2, 3)])


def nested_splits(folds):
    for train_ids, held in folds:
        for part in np.array_split(train_ids, 3):
            rest = train_ids[~np.isin(train_ids, part)]
            assert not np.intersect1d(rest, np.r_[part, held]).size
            yield rest, part


def history_fraction(p, known):
    valid = p >= 0
    assert not known[~valid].any()
    return (known.sum(1) / valid.sum(1))[:, None]


def calibrate(p, y, k, scores):
    target = p == y[:, None]
    other = (p >= 0) & ~k
    ok = target.any(1) & k.any(1) & other.any(1)
    label = (target & k).any(1)[ok].astype("d")

    def logmass(group):
        return logsumexp(np.where(group, scores, -1e5), axis=1)

    margin = (logmass(k) - logmass(other))[ok].astype("d")
    f = history_fraction(p, k)[ok]
    mu = f.mean(0)
    sd = f.std(0).clip(0.1)
    z = np.column_stack([np.ones(len(f)), ((f - mu) / sd).clip(-3, 3)])
    reg = np.array([0.0, 80.0])
    # Newton updates for two logistic coefficients with a penalty on the slope.
    w = np.zeros(2)
    for _ in range(30):
        prob = expit(margin + (z * w).sum(1))
        g = ((prob - label)[:, None] * z).sum(0) + reg * w
        if np.abs(g).max() < 1e-8:
            break
        v = prob * (1 - prob)
        a, b, c = v.sum(), (v * z[:, 1]).sum(), (v * z[:, 1] ** 2).sum() + reg[1]
        w -= np.array([c * g[0] - b * g[1], a * g[1] - b * g[0]]) / (a * c - b * b)
    else:
        raise ArithmeticError("Calibration failed to converge")
    return dict(mu=mu, sd=sd, w=w)


def adjustment(p, k, params):
    ratio = history_fraction(p, k)
    z = ((ratio - params["mu"]) / params["sd"]).clip(-3, 3)
    w = params["w"]
    return w[0] + (z * w[1]).clip(-1.0, 1.0)


def fit(p, x, h, t, y):
    y = np.tile(y[:2000], 4)
    assert np.array_equal(np.tile(y[:2000], 4), y) and len(set(y)) == 2000
    folds = splits()
    inner = list(nested_splits(folds))
    mask = np.ones((1, x.shape[2]), "f")
    mask[:, [103, 221]] = 0
    wc, wh = train(p, y, x, h, t, folds, mask, [[0.25] * 4])
    uc, uh = train(p, y, x, h, t, inner, mask, [[0.25] * 4])
    c, d = oof(p, x, h, t, wc, wh, folds)
    known = h[:, :, 4] > 0
    shift = np.empty((len(p), 1))
    estimated = []
    for j, (tr, te) in enumerate(folds):
        raw = np.zeros_like(c)
        # Each calibration row is scored by a model trained without that product.
        for g in range(3):
            col = j * 3 + g
            i = mixed(inner[col][1])
            raw[i] = x[i] @ uc[:, col] + t[i] + h[i] @ uh[:, col]
        rows = mixed(tr)
        pars = calibrate(p[rows], y[rows], known[rows], raw[rows])
        test_rows = np.r_[te, mixed(te)]
        shift[test_rows] = adjustment(p[test_rows], known[test_rows], pars)
        estimated.append({k: v.tolist() for k, v in pars.items()})
    top = apply(p, c + d + known * shift)
    cold = apply(p[:2000], c[:2000])
    hits = (top == y[:, None]).any(1)
    counts = [
        int(hits[:2000].sum()),
        int(hits[2000:].sum()),
        int((cold == y[:2000, None]).any(1).sum()),
    ]
    print("validation counts", counts, "calibration", estimated[-1], flush=True)

    return wc[:, 5], wh[:, 5], pars, counts
