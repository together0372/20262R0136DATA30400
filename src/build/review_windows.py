import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", re.IGNORECASE)
IDENTIFIER = re.compile(r"(?=.*[a-z])(?=.*\d)", re.IGNORECASE)
BOUNDARY = re.compile(r"[.!?]\s+$")


class ReviewWindows:
    def __init__(self, titles):
        self.frequency = Counter()
        for title in titles:
            self.frequency.update({m[0].lower() for m in WORD.finditer(title)})
        self.count = len(titles)

    def _importance(self, term, count):
        document_frequency = self.frequency[term]
        if term in ENGLISH_STOP_WORDS or len(term) < 2:
            return 0
        if document_frequency:
            rarity = min(8, np.log((self.count + 1) / (1 + document_frequency)))
        else:
            rarity = 1.0
        if IDENTIFIER.search(term):
            rarity += 3.0
        return rarity * (1 + 0.5 * min(count - 1, 4))

    def _window(self, text, ids, offsets, review_counts, budget):
        if len(ids) <= budget:
            return ids
        words = list(WORD.finditer(text))
        if not words:
            return ids[:budget]
        starts = np.asarray([match.start() for match in words])
        ends = np.asarray([match.end() for match in words])
        terms = [match[0].lower() for match in words]
        word_scores = np.asarray([self._importance(term, review_counts[term]) for term in terms])
        token_starts = np.asarray([start for start, _ in offsets])
        indices = np.maximum(np.searchsorted(starts, token_starts, side="right") - 1, 0)
        matches = (token_starts >= starts[indices]) & (token_starts < ends[indices])
        # Only assign a word once even when it spans multiple tokenizer pieces.
        previous = np.r_[-1, indices[:-1]]
        weights = np.where(matches & (previous != indices), word_scores[indices], 0.0)
        prefix = np.r_[0.0, np.cumsum(weights)]
        options = prefix[budget:] - prefix[:-budget]
        for i, offset in enumerate(token_starts[: len(options)]):
            if i == 0 or BOUNDARY.search(text[max(0, offset - 4) : offset]):
                options[i] += 1.0
            if offsets[i - 1][1] == offset and i and matches[i] and indices[i - 1] == indices[i]:
                options[i] -= 2
        start = int(np.argmax(options))
        return ids[start : start + budget]

    def encode(self, tokenizer, queries, budget):
        separated = []
        sep = tokenizer.sep_token_id
        reviews_per_query = 5
        for start in range(0, len(queries), 160):
            group = queries[start : start + 160]
            texts = [text for query in group for text in query.reviews]
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=True,
                max_length=1536,
                verbose=False,
            )
            for i in range(0, len(texts), reviews_per_query):
                batch = texts[i : i + reviews_per_query]
                counts = Counter(
                    term
                    for review in batch
                    for term in {m[0].lower() for m in WORD.finditer(review)}
                )
                tokens = [
                    self._window(
                        texts[j], encoded.input_ids[j], encoded.offset_mapping[j], counts, budget
                    )
                    for j in range(i, i + reviews_per_query)
                ]
                separated.append([token for review in tokens for token in [*review, sep]][:-1])
        return separated
