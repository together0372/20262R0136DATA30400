"""Bidirectional evidence from frozen tokens. Ignore non-retrieved product IDs."""

import sys

import numpy as np
import torch
from common import DATA, ROOT, batches, pool, view
from dense import Retriever, seed_everything
from retrieval import VIEWS, clean, dataset, read_json
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from torch.nn import functional as F


def valid_tokens(tok):
    names = tok.convert_ids_to_tokens(list(range(tok.vocab_size)))
    return np.array(
        [
            s.removeprefix("##").isalnum()
            and s.removeprefix("##") not in ENGLISH_STOP_WORDS
            and len(s.removeprefix("##")) > 1
            for s in names
        ]
    )


@torch.no_grad()
def encode(net, texts, allowed, limit, keep, idf=None):
    tok = net.tokenizer
    parts = []
    masks = []
    orig = []
    for j in range(0, len(texts), 128):
        a = tok(
            texts[j : j + 128],
            max_length=limit,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net.model(**a).last_hidden_state
        ids = a.input_ids
        valid = allowed[ids] & a.attention_mask.bool()
        weight = torch.ones_like(ids, dtype=torch.float) if idf is None else idf[ids]
        scale = torch.arange(limit, device="cuda").float()
        priority = weight + ((scale < 32) * 1.5 - 0.01 * scale)[None]
        col = priority.masked_fill(~valid, -100.0).topk(keep).indices
        x = p.gather(1, col[:, :, None].expand(-1, -1, p.shape[2]))
        parts.append(F.normalize(x.float(), dim=2).half().cpu())
        masks.append(valid.gather(1, col).cpu())
        orig.append(ids.gather(1, col).cpu())
    return torch.cat(parts), torch.cat(masks), torch.cat(orig)


@torch.no_grad()
def compare(q, d, pool, idf, slots):
    vec, qmask, qids = q
    dv, dm, dids = d
    n, m = slots.shape
    idx = torch.as_tensor(slots, device="cuda") + torch.arange(n, device="cuda")[:, None] * 5
    a = vec[idx].flatten(1, 2)
    mask = qmask[idx]
    w = idf[qids[idx]] * mask
    w = w / w.sum(2, keepdim=True).clamp_min(1)
    r, c = np.nonzero(pool >= 0)
    result = np.zeros((*pool.shape, 12), dtype="f")
    for j in range(0, len(r), 768):
        s = slice(j, j + 768)
        row = torch.as_tensor(r[s], device="cuda")
        col = torch.as_tensor(pool[r[s], c[s]], device="cuda").long()
        product = dv[col]
        valid = dm[col]
        vals = torch.bmm(a[row], product.transpose(1, 2)).view(len(row), m, mask.shape[-1], -1)
        vals.masked_fill_(~valid[:, None, None, :], -1.0)
        vals.masked_fill_(~mask[row, :, :, None], -1.0)
        forward = vals.amax(3).float().clamp_min(0)
        reverse = vals.amax(2).float().clamp_min(0)
        f = (forward * w[row]).sum(2)
        high = ((forward - 0.65).relu() * w[row]).sum(2)
        dw = idf[dids[col]] * valid
        dw = dw / dw.sum(1, keepdim=True).clamp_min(1)
        b = (reverse * dw[:, None, :]).sum(2)
        best = reverse.topk(3, dim=1).values
        support = (best * dw[:, None, :]).sum(2)
        strict = ((best - 0.65).relu() * dw[:, None, :]).sum(2)
        feat = torch.stack(
            [
                f.mean(1),
                f.amax(1),
                f.amin(1),
                high.mean(1),
                high.amax(1),
                b.mean(1),
                b.amin(1),
                *support.T,
                strict[:, 0],
                strict[:, 1],
            ],
            1,
        )
        result[r[s], c[s]] = feat.cpu().numpy() * 20.0
    return result


@torch.inference_mode()
@torch.no_grad()
def match(q, d, pool, idf, ix):
    qv, qm, qi = q
    dv, dm, di = d
    m = ix.shape[1]
    out = []
    for j in range(0, len(pool), 5):
        sl = slice(j, j + 5)
        rows = torch.as_tensor(ix[sl] + np.arange(j, j + len(ix[sl]))[:, None] * 5, device="cuda")
        col = torch.as_tensor(pool[sl], device="cuda").long()
        valid = col >= 0
        loc = col.clamp_min(0)
        n, width = col.shape
        vec = qv[rows]
        a = qi[rows]
        mask = qm[rows]
        z = vec.shape[2]
        w = idf[a] * mask
        w = w / w.sum(2, keepdim=True).clamp_min(1)
        b = di[loc]
        keep = dm[loc] & valid[:, :, None]
        score = torch.matmul(vec.flatten(1, 2)[:, None], dv[loc].transpose(-1, -2)).view(
            n, width, m, z, -1
        )
        score.masked_fill_(~keep[:, :, None, None, :], -1)
        score.masked_fill_(~mask[:, None, :, :, None], -1)
        forward = score.amax(4).float().clamp_min(0)
        # Each query token competes with its six strongest matches in this query only.
        ref = forward.topk(6, dim=1).values.mean(1, keepdim=True)
        dif = forward - ref

        def weighted(x):
            return (x * w[:, None]).sum(3)

        lead = weighted(dif.relu())
        close = weighted((dif + 0.075).relu())
        features = [
            lead.mean(2),
            lead.amax(2),
            lead.topk(2, 2).values[:, :, 1],
            close.mean(2),
            close.amin(2),
        ]
        eq = (a[:, None, :, :, None] == b[:, :, None, None, :]) & (score >= -0.5)
        for s in (slice(0, 24), slice(24, None)):
            wd = idf[b[:, :, s]] * keep[:, :, s]
            wd = wd / wd.sum(2, keepdim=True).clamp_min(1)
            rev = score[:, :, :, :, s].amax(3).float().clamp_min(0)
            f = weighted(score[:, :, :, :, s].amax(4).float().clamp_min(0))
            r = (rev * wd[:, :, None]).sum(3)
            best = rev.topk(2, dim=2).values
            exact = eq[:, :, :, :, s].any(3).sum(2)
            features.extend(
                [
                    f.mean(2),
                    f.amin(2),
                    r.mean(2),
                    r.amin(2),
                    (wd * best[:, :, 0]).sum(2),
                    (wd * best[:, :, 1]).sum(2),
                    (wd * (best[:, :, 1] - 0.60).relu()).sum(2),
                    (wd * (exact > 0)).sum(2),
                    (wd * (exact > 1)).sum(2),
                ]
            )
        x = torch.stack(features, 2) * 20
        x[~valid] = 0
        out.append(x.cpu().numpy())
    return np.vstack(out)


def main(second):
    seed_everything()
    cat, _, _, views = dataset(DATA)
    net = Retriever("cuda", 96, True)
    net.model.eval()
    tok = net.tokenizer
    allow = torch.tensor(
        valid_tokens(tok)
        if second
        else [
            t.removeprefix("##").isalnum() and t not in ENGLISH_STOP_WORDS
            for t in tok.convert_ids_to_tokens(list(range(tok.vocab_size)))
        ],
        device="cuda",
    )
    count = np.zeros(tok.vocab_size, int)
    for j in range(0, len(cat.ids), 512):
        for ids in tok(
            cat.dense_text[j : j + 512], max_length=256 if second else 192, truncation=True
        ).input_ids:
            count[list(set(ids))] += 1
    idf = torch.tensor(
        np.log1p(len(cat.ids) / (1 + count)).clip(1, 9 if second else 11),
        device="cuda",
        dtype=torch.float32,
    )
    print("token frequencies", second)

    if second:
        raw = sorted(read_json(DATA, "catalog.json"), key=lambda r: r["item_id"])
        title = [". ".join([clean(r["title"]), clean(r["store"])]) for r in raw]
        detail = [". ".join([clean(r["features"]), clean(r["description"])]) for r in raw]
        first = encode(net, title, allow, 72, 24, idf)
        last = encode(net, detail, allow, 176, 32, idf)
        docs = [torch.cat([a, b], 1) for a, b in zip(first, last)]
        del first, last, raw, title, detail
    else:
        docs = encode(net, cat.dense_text, allow, 192, 64, idf)
    fn = match if second else compare
    key = "field_tokens" if second else "tokens"
    for phase in ("replay", "test"):
        texts = [t for q in views[phase] for t in q.reviews]
        queries = encode(net, texts, allow, 224 if second else 160, 40, idf)
        for k in ["test"] if phase == "test" else VIEWS[:-1]:
            p = pool(k)
            slots = (
                np.tile(np.arange(5), (len(p), 1))
                if k == "test"
                else view(k)[0][:2000, : 5 if k == "replay" else 3]
            )
            out = []
            for sl in batches(len(p), 100):
                block = p[sl]
                ids = np.unique(block[block >= 0])
                local = np.where(block < 0, -1, np.searchsorted(ids, block))
                a = [x[sl.start * 5 : sl.stop * 5].to("cuda") for x in queries]
                d = [x[ids].to("cuda") for x in docs]
                values = fn(a, d, local, idf, slots[sl])
                out.append(values[:, :, 5:] if second else values)
                del a, d
            np.save(ROOT / k / (key + ".npy"), np.vstack(out))
            print(key, k, flush=True)
        del queries


if __name__ == "__main__":
    main(sys.argv[1] == "fields")
