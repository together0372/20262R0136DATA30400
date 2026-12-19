"""Five-fold category probabilities from labeled products only."""

import numpy as np
import torch
from adaptive import CatalogSearch, unit
from common import CASES, DATA, ENC, ROOT, arrays, pool, split
from dense import seed_everything
from retrieval import read_json
from sklearn.model_selection import KFold
from torch.nn import functional as F


def predict(x, train, C):
    proto = unit(C.T @ train)
    out = []
    for a in x.split(512):
        s = a @ proto.T
        near, ind = (a @ train.T).topk(48)
        v = (torch.softmax(near * 18, 1)[:, :, None] * C[ind]).sum(1)
        p = 0.7 * torch.softmax(25 * s, 1) + 0.3 * v
        out.append(p)
    return torch.cat(out), proto


@torch.inference_mode()
def categories(m, q, y, C, pool):
    D = m.docs
    R = unit(m.train.mean(1))
    Q = q
    pd = torch.empty((len(D), 500), device="cuda")
    qs = []
    for tr, te in KFold(5, shuffle=True, random_state=42).split(D):
        ix = np.flatnonzero(np.isin(y, tr))
        assert not np.intersect1d(y[ix], te).size
        pd[te], _ = predict(D[te], D[y[ix]], C[ix])
        qs.append(predict(Q, R[ix], C[ix])[0])
    pq = torch.stack(qs).mean(0)
    prior = pd.mean(0).clamp_min(1e-6)
    d0 = unit(D - 0.6 * (pd @ unit(pd.T @ D)))
    q0 = unit(Q - 0.6 * (pq @ unit(C.T @ R)))
    block = []
    for j in range(0, len(q), 80):
        s = slice(j, j + 80)
        col = torch.as_tensor(pool[s], device="cuda").long().clamp_min(0)
        a = pq[s]
        b = pd[col]
        common = a[:, None] * b
        topq = a.argmax(1)
        topd = b.argmax(2)
        fine = (q0[s, None] * d0[col]).sum(2)
        base = (Q[s, None] * D[col]).sum(2)
        f = torch.stack(
            [
                torch.log(common.sum(2) + 0.001),
                torch.log1p((common / prior).sum(2)),
                common.sqrt().sum(2),
                b.max(2).values,
                b.square().sum(2),
                torch.log(prior[topd]),
                (topq[:, None] == topd).float(),
                10 * fine,
                10 * (fine - base),
                torch.log(a.gather(1, topd) + 0.002),
                torch.log(
                    b.gather(2, topq[:, None, None].expand(-1, col.shape[1], 1)).squeeze(2) + 0.002
                ),
            ],
            2,
        )
        block.append(f.cpu().numpy())
    return np.vstack(block)


@torch.inference_mode()
def main():
    seed_everything()
    ids, y, meta, order = arrays(DATA)
    raw = read_json(DATA, "train_gold.json")
    body, title = [np.load(ENC / (k + ".npy")) for k in ("body", "name")]
    r = np.load(ENC / "labeled.npy").reshape(20000, 5, -1)[order]
    for test in [False, True]:
        train = slice(None) if test else slice(2000, None)
        m = CatalogSearch(body, title, r[train], y[train], "cuda")
        labels = np.unique(
            [str(raw[j]["category_path"]) for j in order[train]], return_inverse=True
        )[1]
        C = F.one_hot(torch.as_tensor(labels, device="cuda"), 500).float()
        names = ["test"] if test else CASES

        def reviews(k):
            return np.load(ENC / "test.npy").reshape(-1, 5, 768) if k == "test" else split(r, k)[0]

        q = torch.cat(
            [
                unit(unit(torch.as_tensor(reviews(k), device="cuda") - m.offset).mean(1))
                for k in names
            ]
        )
        candidates = [pool(k) for k in names]
        width = max(p.shape[1] for p in candidates)
        p = np.vstack(
            [np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=-1) for a in candidates]
        )
        x = categories(m, q, y[train], C, p)
        start = 0
        for k, a in zip(names, candidates):
            np.save(ROOT / k / "categories.npy", x[start : start + len(a), : a.shape[1]])
            start += len(a)
            print("Category", k, flush=True)
        del m


if __name__ == "__main__":
    main()
