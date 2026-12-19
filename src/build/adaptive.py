"""Full-catalog training on fixed passage vectors and review-aware field retrieval."""

from collections import Counter

import numpy as np
import torch
from retrieval import SEED, Ranking, _top_sparse, clean, read_json, tokens
from scipy.sparse import csr_matrix
from torch.nn import functional as F


class FieldSearch:
    def __init__(self, data, ids):
        rows = {r["item_id"]: r for r in read_json(data, "catalog.json")}
        self.index = {}
        fields = []
        for key, boost, b in (
            ("title", 3.0, 0.35),
            ("store", 2.0, 0.2),
            ("features", 1.1, 0.65),
            ("description", 0.7, 0.75),
        ):
            offset, cols, counts = [0], [], []
            for p in ids:
                for word, n in Counter(tokens(clean(rows[p][key]))).items():
                    cols.append(self.index.setdefault(word, len(self.index)))
                    counts.append(n)
                offset.append(len(cols))
            fields.append((boost, b, offset, cols, counts))
        self.n = len(ids)
        shape = (self.n, len(self.index))
        tf = csr_matrix(shape, dtype=np.float32)
        for weight, b, offset, cols, counts in fields:
            mat = csr_matrix((np.asarray(counts, np.float32), cols, offset), shape=shape)
            lens = np.asarray(mat.sum(1)).ravel()
            norm = 1 - b + b * lens / max(0.01, lens.mean())
            tf += mat.multiply((weight / norm)[:, None])
        df = np.bincount(tf.indices, minlength=shape[1])
        self.idf = np.log1p((self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf.data = (tf.data * 2.5 / (tf.data + 1.5)) * self.idf[tf.indices]
        self.bank = tf.T.tocsr()

    def search(self, queries, k=200):
        k = min(k, self.n)
        output = []
        for start in range(0, len(queries), 64):
            cols, offset, values = [], [0], []
            for q in queries[start : start + 64]:
                # A term repeated by distinct reviewers counts more than repetition within a review.
                freq = Counter()
                for v in q.reviews:
                    freq.update(set(tokens(v)))
                for t in sorted(freq):
                    c = self.index.get(t)
                    if c is not None and self.idf[c] >= 1.75:
                        cols.append(c)
                        values.append(freq[t] ** 1.35)
                offset.append(len(cols))
            query = csr_matrix(
                (np.asarray(values, np.float32), cols, offset),
                shape=(len(offset) - 1, len(self.index)),
            )
            scores = query @ self.bank
            for a, b in zip(scores.indptr, scores.indptr[1:]):
                output.append(_top_sparse(scores.indices[a:b], scores.data[a:b], k, self.n))
        return Ranking(
            np.array([v[0] for v in output], np.int32), np.array([v[1] for v in output], np.float32)
        )


def unit(x):
    return F.normalize(x, dim=-1)


class CatalogSearch:
    def __init__(self, body, title, training, gold, device):
        self.device = device
        body, title, reviews = [
            torch.as_tensor(v, device=device, dtype=torch.float32) for v in (body, title, training)
        ]
        self.offset = reviews.mean((0, 1))
        self.docs = unit(0.65 * unit(body - body.mean(0)) + 0.35 * unit(title - title.mean(0)))
        self.train = unit(reviews - self.offset)
        self.y = torch.as_tensor(gold, dtype=torch.long, device=device)
        assert len(self.train) == len(self.y) and len(np.unique(gold)) == len(gold)

    def fit(self, epochs=4):
        # Reset dropout even when cached vectors bypass the encoder initialization.
        torch.manual_seed(SEED)
        if self.device != "cpu":
            torch.cuda.manual_seed_all(SEED)
        # Zero initialization preserves the centered encoder at step zero.
        width = self.docs.shape[1]
        self.adapter = torch.zeros((width, width), device=self.device, requires_grad=True)
        opt = torch.optim.AdamW([self.adapter], lr=0.002, weight_decay=0.1)
        rng = np.random.default_rng(SEED)
        for epoch in range(epochs):
            total = 0.0
            for rows in np.array_split(rng.permutation(len(self.y)), max(1, len(self.y) // 256)):
                # Train for both 3-review and 5-review queries. Never use held-out review groups.
                mask = np.ones((len(rows), 5), np.float32)
                three = np.flatnonzero(rng.random(len(rows)) < 0.5)
                drop = np.argsort(rng.random((len(three), 5)), axis=1)[:, :2]
                mask[three[:, None], drop] = 0.0
                q = unit(
                    (self.train[rows] * torch.as_tensor(mask, device=self.device)[:, :, None]).sum(
                        1
                    )
                )
                adapted = unit(q + F.dropout(q, p=0.2, training=True) @ self.adapter)
                # Every product competes in the denominator. No sampled or injected candidates.
                logits = (adapted @ self.docs.T) * 36.0
                loss = F.cross_entropy(logits, self.y[rows]) + 0.0008 * self.adapter.square().sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(rows)
            print("Full catalog epoch", epoch + 1, round(total / len(self.y), 5), flush=True)
        self.adapter = self.adapter.detach()
        return self

    @torch.inference_mode()
    def search(self, emb, k=200):
        k = min(k, len(self.docs))
        result = [[], [], []]
        for i in range(0, len(emb), 128):
            x = unit(torch.as_tensor(emb[i : i + 128], device=self.device) - self.offset)
            q = unit(x.mean(1))
            refined = unit(q + q @ self.adapter)
            direct = q @ self.docs.T
            learned = refined @ self.docs.T
            # Treat every review as a separate piece of evidence as well as using a centroid.
            per_review = x @ self.docs.T
            strong = per_review.topk(2, dim=1).values.mean(1)
            weak = per_review.amin(dim=1)
            robust = 0.60 * learned + 0.15 * direct + 0.16 * strong + 0.09 * weak
            for buf, s in zip(result, (direct, learned, robust)):
                v, j = s.topk(k)
                buf.append((j.cpu().numpy().astype(np.int32), v.cpu().numpy()))
        return [
            Ranking(np.vstack([r[0] for r in buf]), np.vstack([r[1] for r in buf]))
            for buf in result
        ]
