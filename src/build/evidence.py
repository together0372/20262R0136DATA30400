from collections import Counter
from math import log, sqrt

import numpy as np
from retrieval import tokens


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
