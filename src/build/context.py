"""Score the complete catalog with review-wise evidence and training-only local scaling."""

import numpy as np
import torch
from adaptive import unit
from retrieval import Ranking


@torch.inference_mode()
def representation(model):
    docs = model.docs
    train = unit(model.train.mean(1))
    adapted = unit(train + train @ model.adapter)
    anchors = docs[model.y]
    density = []
    proxy = []
    for start in range(0, len(docs), 512):
        d = docs[start : start + 512]
        own = torch.arange(start, start + len(d), device=d.device)[:, None] == model.y[None, :]
        near = (d @ adapted.T).masked_fill_(own, -torch.inf)
        density.append(near.topk(min(16, len(train) - 1)).values.mean(1))
        sim = (d @ anchors.T).masked_fill_(own, -torch.inf)
        vals, indices = sim.topk(min(48, len(train) - 1))
        soft = torch.softmax(vals * 12.0, 1)
        proxy.append((train[indices] * soft[:, :, None]).sum(1))
    return torch.cat(density), unit(torch.cat(proxy))


@torch.inference_mode()
def context_search(model, emb, pool, rep, k=200):
    density, proxy = rep
    docs = model.docs
    k = min(k, len(docs))
    ids, values, features = [], [], []
    for start in range(0, len(emb), 96):
        sl = slice(start, start + 96)
        x = unit(torch.as_tensor(emb[sl], device=docs.device) - model.offset)
        q = unit(x.mean(1))
        adapted = unit(q + q @ model.adapter)
        raw = adapted @ docs.T
        individual = x @ docs.T
        # A specific review generally has a wider score range than a generic review.
        peak = individual.amax(2)
        reliable = torch.softmax(peak * 6.0, 1)
        focus = (individual * reliable[:, :, None]).sum(1)
        matching = q @ proxy.T
        scaled = raw - 0.5 * density
        score = 0.70 * scaled + 0.18 * focus + 0.12 * matching
        v, j = score.topk(k)
        ids.append(j.cpu().numpy().astype(np.int32))
        values.append(v.cpu().numpy())
        loc = torch.as_tensor(pool[sl], device=docs.device, dtype=torch.long)
        valid = loc >= 0
        loc = loc.clamp_min(0)

        def gather(a):
            return torch.gather(a, 1, loc)

        per = individual.gather(2, loc[:, None].expand(-1, x.shape[1], -1))
        margin = per - peak[:, :, None]
        # All candidates keep real similarities, including items outside any top-200 list.
        feat = (
            torch.stack(
                [
                    gather(raw),
                    gather(scaled),
                    gather(focus),
                    gather(matching),
                    per.mean(1),
                    per.amin(1),
                    per.amax(1),
                    margin.amax(1),
                    torch.logsumexp(margin * 24.0, dim=1) / 24.0,
                    gather(score),
                ],
                2,
            )
            * 10.0
        )
        features.append(feat.masked_fill(~valid[:, :, None], 0.0).cpu().numpy())
    return Ranking(np.vstack(ids), np.vstack(values)), np.vstack(features)
