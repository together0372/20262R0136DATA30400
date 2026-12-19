"""Compute the four TF-IDF comparisons actually used, plus attributes and title overlap."""

from collections import Counter
from math import log, sqrt

import numpy as np
from common import DATA, ROOT, batches, pool
from product_attributes import (
    ATTRIBUTE_KINDS,
    brand_key,
    catalog_profile,
    compare,
    query_profile,
)
from sklearn.feature_extraction.text import TfidfVectorizer

from retrieval import clean, dataset, read_json, tokens


def evidence_scores(catalog, queries, candidate_ids):
    title_terms = [set(tokens(title)) for title in catalog.titles]
    frequencies = Counter(term for title in title_terms for term in title)
    rarity = {
        term: log((len(title_terms) + 1) / (df + 1))
        for term, df in frequencies.items()
        if (len(term) > 1 or term.isdigit())
    }
    title_weights = [
        {term: rarity[term] for term in title if rarity.get(term, 0) >= 2.0}
        for title in title_terms
    ]
    scale = [sqrt(max(1.0, sum(terms.values()))) for terms in title_weights]
    result = np.zeros(candidate_ids.shape, dtype=np.float32)
    for i, (query, items) in enumerate(zip(queries, candidate_ids, strict=True)):
        counts = Counter(term for review in query.reviews for term in set(tokens(review)))
        for j, item in enumerate(items):
            if item < 0:
                continue
            matches = title_weights[item].keys() & counts.keys()
            result[i, j] = (
                sum(title_weights[item][term] * (1 + log(counts[term])) for term in sorted(matches))
                / scale[item]
            )
    return result


def vect(**options):
    return TfidfVectorizer(dtype=np.float32, sublinear_tf=True, strip_accents="unicode", **options)


def fields(rows):
    return [[clean(r.get(k)) for r in rows] for k in ("title", "store", "features", "description")]


def collect_attributes(data, catalog, queries, candidates, include_repeated=True):
    source = read_json(data, "catalog.json")
    by_id = {row["item_id"]: row for row in source}
    brands = {brand for row in source if (brand := brand_key(row.get("store")))}
    needed = np.unique(candidates[candidates >= 0])
    print(f"Extracting structured attributes from {len(needed):,} candidate products.", flush=True)
    products = {int(i): catalog_profile(by_id[catalog.ids[i]]) for i in needed}
    del source, by_id
    references = [query_profile(q.reviews, brands) for q in queries]
    shape = (*candidates.shape, len(ATTRIBUTE_KINDS))
    matches = np.zeros(shape, dtype=np.float32)
    conflicts = np.zeros(shape, dtype=np.float32)
    repeated = np.zeros(shape, dtype=np.float32) if include_repeated else None
    index = {name: k for k, name in enumerate(ATTRIBUTE_KINDS)}
    print("Scoring attribute matches and conflicts on the shared candidate lists.", flush=True)
    for i, (query, row) in enumerate(zip(references, candidates, strict=True)):
        for j, item in enumerate(row):
            if item < 0:
                continue
            matching, contradictory, corroborated = compare(
                query, products[int(item)], include_repeated
            )
            for kind, strength in matching.items():
                matches[i, j, index[kind]] = strength
            for kind, strength in contradictory.items():
                conflicts[i, j, index[kind]] = strength
            for kind, strength in corroborated.items():
                repeated[i, j, index[kind]] = strength
        if i and i % 500 == 0:
            print(f"Compared {i:,}/{len(queries):,} validation queries.", flush=True)
    return matches, conflicts, repeated


def run():
    cat, _, _, views = dataset(DATA)
    rows = sorted(read_json(DATA, "catalog.json"), key=lambda r: r["item_id"])
    title, store, feat, desc = fields(rows)
    text = [" ".join(t) for t in zip(title, title, store, feat, desc)]
    lex = vect(min_df=2, max_df=0.3, ngram_range=(1, 2), max_features=300000)
    doc = lex.fit_transform(text)
    char = vect(min_df=3, max_df=0.15, analyzer="char_wb", ngram_range=(3, 5), max_features=160000)
    names = char.fit_transform(title)
    for k, q in views.items():
        p = pool(k)
        a, b, _ = collect_attributes(DATA, cat, q, p, False)
        e = np.log1p(evidence_scores(cat, q, p))
        np.save(
            ROOT / k / "basic.npy",
            np.stack([e, a.sum(2).clip(max=2.7), b.sum(2).clip(max=2.7)], axis=2),
        )
        del a, b
        m = 5 if k in ("test", "replay") else 3
        out = np.zeros((*p.shape, 4), np.float32)
        for sl in batches(len(p), 100):
            texts = [t for query in q[sl] for t in query.reviews[:m]]
            idx, col = np.nonzero(p[sl] >= 0)
            prod = p[sl][idx, col]

            def sim(qry, docs):
                result = np.empty((len(prod), m), np.float32)
                for j in range(m):
                    result[:, j] = np.asarray(qry[idx * m + j].multiply(docs[prod]).sum(1)).ravel()
                return result

            word = sim(lex.transform(texts), doc)
            partial = sim(char.transform(texts), names)
            out[sl][idx, col] = np.column_stack(
                [
                    np.log1p(word * 100).mean(1),
                    np.log1p(word.max(1) * 100),
                    np.log1p(partial * 100).mean(1),
                    np.log1p(partial.max(1) * 100),
                ]
            )
        np.save(ROOT / k / "bridge.npy", out)
        print("Pair overlap", k, flush=True)


if __name__ == "__main__":
    run()
