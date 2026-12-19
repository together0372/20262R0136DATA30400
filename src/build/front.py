"""Train two product-disjoint search pipelines for development and test."""

import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from common import DATA, ROOT
from dense import Retriever, seed_everything

sys.path.append(str(Path(__file__).resolve().parents[2]))
from torch.nn import functional as F

from retrieval import (
    SEED,
    Ranking,
    clean,
    dataset,
    history_for,
    load_ranking,
    read_json,
    save_ranking,
)
from src.retrieval import combine


def compact_text(data, catalog):
    indexed = {row["item_id"]: row for row in read_json(data, "catalog.json")}
    return [
        ". ".join(
            filter(
                None, (clean(indexed[item].get(field)) for field in ("title", "store", "features"))
            )
        )
        for item in catalog.ids
    ]


def order_for(query):
    seed = int.from_bytes(hashlib.sha256(query.id.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(5)


def mean_view(vectors, count):
    return F.normalize(vectors[:, :count].mean(dim=1), dim=-1)


def train(model, catalog, compact, queries, bm25, phase, epochs, batch_size, callback):
    model.model.requires_grad_(False)
    for layer in model.model.encoder.layer[-4:]:
        layer.requires_grad_(True)
    parameters = [value for value in model.model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=0.01)
    generator = np.random.default_rng(SEED)
    targets = np.asarray([q.target for q in queries], dtype=np.int32)
    for epoch in range(1, epochs + 1):
        model.model.train()
        order = generator.permutation(len(queries))
        losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            if len(indices) < 2:
                indices = order[-2:]
            reviews = [queries[i].reviews[j] for i in indices for j in generator.permutation(5)]
            hard = [
                int(generator.choice([item for item in bm25[i, :14] if item != targets[i]][:10]))
                for i in indices
            ]
            products = list(dict.fromkeys([*targets[indices].tolist(), *hard]))
            lookup = {int(item): j for j, item in enumerate(products)}
            target = torch.tensor([lookup[targets[i]] for i in indices], device=model.device)
            docs = [
                compact[item] if use_short else catalog.dense_text[item]
                for item, use_short in zip(
                    products, generator.random(len(products)) < 0.35, strict=True
                )
            ]
            embeddings = model._encode(reviews, model.review_length).reshape(len(indices), 5, -1)
            documents = model._encode(docs, model.document_length)
            full = mean_view(embeddings, 5)
            loss = F.cross_entropy(full @ documents.T / 0.05, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(loss.detach())
            if len(losses) % 180 == 0:
                average = torch.stack(losses[-180:]).mean().item()
                print(f"{phase} epoch {epoch}, batch {len(losses)}: {average:.4f}", flush=True)
        print(
            f"{phase} epoch {epoch} mean loss {torch.stack(losses).mean().item():.4f}", flush=True
        )
        callback(model, epoch)


@torch.inference_mode()
def review_rankings(encoder, docs, queries, k):
    result = [[], []]
    for start in range(0, len(queries), 20):
        batch = queries[start : start + 20]
        text = [q.reviews[i] for q in batch for i in order_for(q)]
        vectors = encoder._encode(text, encoder.review_length).reshape(len(batch), 5, -1)
        mean = mean_view(vectors, 5) @ docs.T
        best_two = (vectors @ docs.T).topk(2, dim=1).values.mean(dim=1)
        for rows, scores in zip(result, (mean, 0.75 * mean + 0.25 * best_two), strict=True):
            values, indices = scores.topk(k)
            rows.append((indices.cpu().numpy().astype(np.int32), values.cpu().numpy()))
    return [
        Ranking(np.vstack([r[0] for r in rows]), np.vstack([r[1] for r in rows])) for rows in result
    ]


@torch.inference_mode()
def reviews3(encoder, docs, queries, k):
    results = [[], []]
    for start in range(0, len(queries), 20):
        batch = queries[start : start + 20]
        words = [text for q in batch for text in q.reviews[:3]]
        emb = encoder._encode(words, encoder.review_length).reshape(len(batch), 3, -1)
        mean = F.normalize(emb.mean(1), dim=-1) @ docs.T
        top = (emb @ docs.T).topk(2, dim=1).values.mean(dim=1)
        for group, score in zip(results, (mean, 0.75 * mean + 0.25 * top), strict=True):
            val, ix = score.topk(k)
            group.append((ix.cpu().numpy().astype(np.int32), val.cpu().numpy()))
    return [Ranking(np.vstack([p[0] for p in g]), np.vstack([p[1] for p in g])) for g in results]


@torch.inference_mode()
def review_bank(encoder, queries, history, k=200):
    encoder.model.eval()

    def grouped(records):
        return torch.cat(
            [
                encoder._encode_review_groups([q.reviews for q in records[i : i + 16]])
                for i in range(0, len(records), 16)
            ]
        )

    q = grouped(queries)
    d = grouped(history)
    ids = np.asarray([r.target for r in history], np.int32)
    val, ix = (q @ d.T).topk(k)
    return Ranking(ids[ix.cpu().numpy()], val.cpu().numpy())


def main(group):
    seed_everything()
    data = Path("data")
    catalog, labeled, fit, views = dataset(data)
    test = group == "train"
    train_rows = labeled if test else fit
    root = Path("work", group)
    targets = ["test"] if test else ["replay", "r0", "r1", "r2"]

    def save(name, kind, fn):
        p = Path("work", name, kind + ".npz")
        if not p.exists():
            print("Computing", name, kind, flush=True)
            save_ranking(p, fn())

    @torch.inference_mode()
    def search(net, kind):
        net.model.eval()
        # A single catalog pass per checkpoint. Keep query batches separate for numerical parity.
        net_docs = net._encode_documents(catalog.dense_text)
        for v in targets if kind == "hard" else [*targets, group]:
            q = train_rows if v == group else views[v]
            save(v, kind, lambda: net.rank_encoded(net_docs, q, 200))

    if not (root / "negatives.npy").exists():
        net = Retriever("cuda", 96, True)
        search(net, "dense")
        path = root / "ltr.pt"
        if not path.exists():
            net.train(catalog, train_rows, np.load(root / "lexical.npy"), 4, 24, 4, 2e-5)
            net.save_checkpoint(path)
        else:
            net.load_checkpoint(path)
        search(net, "ltr")
        del net
        mined = []
        ranks = [load_ranking(root / (n + ".npz")) for n in ("bm", "dense", "ltr")]
        for start in range(0, len(train_rows), 512):
            sl = slice(start, start + 512)
            tmp = [Ranking(r.items[sl], r.scores[sl]) for r in ranks]
            r = combine(tmp, [0.45, 0.10, 0.45], 200, "score", k=40)
            mined.extend(
                [
                    [int(x) for x in row if x != q.target][:2]
                    for q, row in zip(train_rows[sl], r.items, strict=True)
                ]
            )
        np.save(root / "negatives.npy", np.array(mined, "i"))
    gc.collect()
    net = Retriever("cuda", 96, True)
    if not (root / "hard.pt").exists():
        net.train(
            catalog,
            train_rows,
            np.load(root / "negatives.npy"),
            2,
            24,
            4,
            2e-5,
            hard_negatives_per_query=2,
        )
        net.save_checkpoint(root / "hard.pt")
    net.load_checkpoint(root / "hard.pt")
    search(net, "hard")
    del net
    net = Retriever("cuda", 96, True, document_length=160, review_length=96)
    short = compact_text(data, catalog)
    if not (root / "reviews.pt").exists():
        train(
            net,
            catalog,
            short,
            train_rows,
            np.load(root / "lexical.npy")[:, :14],
            "five_only",
            2,
            20,
            lambda net, i: net.save_checkpoint(root / "reviews.pt") if i == 2 else None,
        )
    net.load_checkpoint(root / "reviews.pt")
    net.model.eval()
    with torch.inference_mode():
        full = net._encode_documents(catalog.dense_text)
        compact = net._encode_documents(short)
        docs = F.normalize(0.75 * full + 0.25 * compact, dim=-1)
        del full, compact
    for v in targets:
        if (Path("work", v, "top.npz")).exists():
            continue
        a, b = (
            review_rankings(net, docs, views[v], 200)
            if v in ("test", "replay")
            else reviews3(net, docs, views[v], 200)
        )
        save_ranking(Path("work", v, "five.npz"), a)
        save_ranking(Path("work", v, "top.npz"), b)


def index_history():
    cat, train, fit, views = dataset(DATA)
    net = Retriever("cuda", 96, True)
    for k, q in views.items():
        bank = history_for(k, train, fit, views)
        save_ranking(ROOT / k / "meaning.npz", review_bank(net, q, bank))
        print("Encoded support", k, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["history"]:
        index_history()
    else:
        main(sys.argv[1])
