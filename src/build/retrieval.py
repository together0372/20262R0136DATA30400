import html
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

TOP_K = 10
SEED = 42
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
TAG = re.compile(r"</?[a-zA-Z][^<>\n]*>")


def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(text or ""))
    return " ".join(TAG.sub(" ", text).split())


def tokens(text):
    return TOKEN.findall(text.casefold())


@dataclass
class Catalog:
    ids: list[str]
    dense_text: list[str]
    lexical_text: list[str]
    detail_text: list[str] | None = None
    titles: list[str] | None = None


@dataclass
class Ranking:
    items: np.ndarray
    scores: np.ndarray


@dataclass
class Query:
    id: str
    reviews: tuple[str, ...]
    target: int | None


def read_json(folder, name):
    with (folder / name).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def load_catalog(folder):
    rows = sorted(read_json(folder, "catalog.json"), key=lambda row: row["item_id"])
    ids, dense_text, lexical_text, detail_text, titles = [], [], [], [], []
    for row in rows:
        ids.append(row["item_id"])
        title, store, features, description = (
            clean(row.get(field)) for field in ("title", "store", "features", "description")
        )
        dense_text.append(". ".join(filter(None, (title, store, features, description))))
        lexical_text.append(" ".join((title, title, title, store, features, description)))
        detail_text.append(". ".join(filter(None, (title, description or features))))
        titles.append(title)
    if len(ids) < TOP_K or len(ids) != len(set(ids)):
        raise ValueError("catalog.json must contain at least 10 distinct, unique item IDs.")
    return Catalog(ids, dense_text, lexical_text, detail_text, titles)


def load_queries(folder, catalog, labeled):
    name = "train_gold.json" if labeled else "test_queries.json"
    item_indices = {item_id: i for i, item_id in enumerate(catalog.ids)}
    queries = []
    for row in read_json(folder, name):
        reviews = tuple(clean(review.get("text")) for review in row["reviews"])
        if len(reviews) != 5:
            raise ValueError(f"{row['query_id']} must have exactly five reviews.")
        target = item_indices[row["item_id"]] if labeled else None
        queries.append(Query(row["query_id"], reviews, target))
    if not queries or len({query.id for query in queries}) != len(queries):
        raise ValueError(f"{name} must contain nonempty, unique query IDs.")
    return queries


def split_by_item(queries, fraction):
    items = sorted({query.target for query in queries})
    if len(items) < 2 or not 0 < fraction < 1:
        raise ValueError("Validation requires two distinct items and a fraction between 0 and 1.")
    shuffled = np.random.default_rng(SEED).permutation(items)
    size = min(len(items) - 1, max(1, round(len(items) * fraction)))
    validation_items = set(shuffled[:size])
    train = [q for q in queries if q.target not in validation_items]
    validation = [q for q in queries if q.target in validation_items]
    return train, validation


def _top_sparse(indices, scores, k, corpus_size):
    if len(indices) > k:
        threshold = np.partition(scores, -k)[-k]
        subset = np.flatnonzero(scores >= threshold)
        indices, scores = indices[subset], scores[subset]
    order = np.lexsort((indices, -scores))[:k]
    ordered, ranked_scores = indices[order].tolist(), scores[order].tolist()
    if len(ordered) < k:
        used = set(ordered)
        ordered.extend(i for i in range(min(corpus_size, 2 * k)) if i not in used)
        ranked_scores.extend([0.0] * (k - len(ranked_scores)))
    return ordered[:k], ranked_scores


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75, min_idf=1.0):
        self.corpus_size = len(documents)
        self.vocabulary = {}
        self.min_idf = min_idf
        cols, values, offsets, lengths = [], [], [0], []
        for document in documents:
            counts = Counter(tokens(document))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                column = self.vocabulary.setdefault(term, len(self.vocabulary))
                cols.append(column)
                values.append(count)
            offsets.append(len(cols))
        term_count = len(self.vocabulary)
        if not term_count:
            raise ValueError("No searchable catalog text.")
        columns = np.asarray(cols, dtype=np.int32)
        counts = np.asarray(values, dtype=np.float32)
        lengths = np.asarray(lengths, dtype=np.float32)
        df = np.bincount(columns, minlength=term_count)
        self.idf = np.log1p((self.corpus_size - df + 0.5) / (df + 0.5)).astype(np.float32)
        normalizer = k1 * (1 - b + b * lengths / lengths.mean())
        repeated = np.repeat(normalizer, np.diff(offsets))
        counts = counts * (k1 + 1) / (counts + repeated)
        counts *= self.idf[columns]
        by_document = csr_matrix((counts, columns, offsets), shape=(self.corpus_size, term_count))
        self.postings = by_document.T.tocsr()

    def rank(self, queries, k, batch_size=64):
        return self.rank_scored(queries, k, batch_size).items

    def rank_scored(self, queries, k, batch_size=64):
        all_ranks = []
        all_scores = []
        for scores in self.score_batches(queries, batch_size):
            for left, right in zip(scores.indptr, scores.indptr[1:]):
                indices, values = _top_sparse(
                    scores.indices[left:right], scores.data[left:right], k, self.corpus_size
                )
                all_ranks.append(indices)
                all_scores.append(values)
        return Ranking(
            np.asarray(all_ranks, dtype=np.int32), np.asarray(all_scores, dtype=np.float32)
        )

    def score_batches(self, queries, batch_size=64):
        for start in range(0, len(queries), batch_size):
            batch = queries[start : start + batch_size]
            row_offsets, columns, weights = [0], [], []
            for query in batch:
                # Repetition across the five reviews strengthens a term with a logarithmic cap.
                terms = Counter(tokens(" ".join(query.reviews)))
                for term, count in terms.items():
                    col = self.vocabulary.get(term)
                    if col is not None and self.idf[col] >= self.min_idf:
                        columns.append(col)
                        weights.append(1 + math.log(count))
                row_offsets.append(len(columns))
            query_matrix = csr_matrix(
                (np.asarray(weights, dtype=np.float32), columns, row_offsets),
                shape=(len(batch), len(self.vocabulary)),
            )
            yield query_matrix @ self.postings


def save_ranking(path, ranking):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, items=ranking.items, scores=ranking.scores)
    temp.replace(path)


def load_ranking(path):
    with np.load(path) as archive:
        return Ranking(archive["items"], archive["scores"])


def partition(train, validation, rotation=0):
    # Three review slots compose a query. The complementary two can become support.
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(validation))
    active = np.zeros(len(validation), bool)
    active[perm[rotation % 2 :: 2]] = True
    queries, documents, slot_ids = [], [], []
    for i, q in enumerate(validation + train):
        if len(q.reviews) != 5:
            raise ValueError("Expected five reviews")
        ix = np.roll(rng.permutation(5), rotation)
        left = tuple(q.reviews[j] for j in ix[:3])
        right = tuple(q.reviews[j] for j in ix[3:])
        if i < len(validation):
            if set(t for t in left if t) & set(t for t in right if t):
                raise ValueError("Duplicated query and support text")
            queries.append(Query(q.id, left + ("", ""), None))
            slot_ids.append(ix)
        if i >= len(validation) or active[i]:
            documents.append(Query(q.id, right, q.target))
    products = np.array([q.target for q in documents], np.int32)
    if len(np.unique(products)) != len(documents):
        raise ValueError("Duplicate history product")
    return queries, documents, active, np.array(slot_ids)


VIEWS = ["replay", "r0", "r1", "r2", "test"]


def dataset(data):
    cat = load_catalog(data)
    train = load_queries(data, cat, True)
    test = load_queries(data, cat, False)
    fit, held = split_by_item(train, 0.1)
    groups = {"replay": held, "test": test}
    for i in range(3):
        groups[f"r{i}"] = partition(fit, held, i)[0]
    return cat, train, fit, groups


def history_for(view, train, fit, views):
    """Keep both history indexes on the same disjoint review split."""
    if view == "test":
        return train
    if view == "replay":
        return fit
    return partition(fit, views["replay"], int(view[-1]))[1]
