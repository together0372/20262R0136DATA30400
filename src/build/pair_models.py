"""Late token interactions and frozen and pairwise-tuned cross-encoder scores."""

import gc
import re
import sys
from collections import Counter
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from common import DATA, ROOT, batches, pool
from dense import Retriever
from rerank import CrossReranker
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from retrieval import dataset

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


def _pad(tokens, width, pad, device):
    padded = np.full((len(tokens), width), pad, dtype=np.int64)
    attention = np.zeros_like(padded)
    for i, row in enumerate(tokens):
        padded[i, : len(row)] = row
        attention[i, : len(row)] = 1
    return {
        "input_ids": torch.from_numpy(padded).to(device),
        "attention_mask": torch.from_numpy(attention).to(device),
    }


def _encode(model, batch, allowed_ids):
    context = torch.autocast("cuda", dtype=torch.bfloat16) if model.amp else nullcontext()
    with context:
        states = model.model(**batch).last_hidden_state
    unit = F.normalize(states.float(), dim=-1).to(torch.float16)
    mask = allowed_ids[batch["input_ids"]] & batch["attention_mask"].bool()
    return unit, mask


@torch.inference_mode()
def score(catalog, queries, candidates, device):
    """MaxSim using the current local Contriever weights, without new encoder training."""
    retriever = Retriever(device, 96, True)
    retriever.model.eval()
    tokenizer = retriever.tokenizer
    device = retriever.device
    contents = []
    for term in tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size))):
        letters = term.removeprefix("##")
        contents.append(letters.isalnum() and term not in ENGLISH_STOP_WORDS)
    allowed = torch.tensor(contents, dtype=torch.bool, device=device)
    doc_ids = np.unique(candidates[candidates >= 0])
    mapping = np.searchsorted(doc_ids, candidates)
    doc_length = 96
    size = (len(doc_ids), doc_length, retriever.model.config.hidden_size)
    # If GPU memory is busy, use a host cache and move only the batch being scored.
    cache_device = device
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if 2 * np.prod(size) + 2_000_000_000 > free:
            cache_device = torch.device("cpu")
    print(f"MaxSim encoding {len(doc_ids):,} candidate products, cache {cache_device}", flush=True)
    doc_vectors = torch.empty(size, dtype=torch.float16, device=cache_device)
    doc_masks = torch.empty(size[:2], dtype=torch.bool, device=cache_device)
    token_counts = torch.zeros(tokenizer.vocab_size, dtype=torch.float32, device=device)
    for start in range(0, len(doc_ids), 96):
        docs = [catalog.dense_text[k] for k in doc_ids[start : start + 96]]
        batch = tokenizer(
            docs, padding="max_length", truncation=True, max_length=doc_length, return_tensors="pt"
        ).to(device)
        vectors, mask = _encode(retriever, batch, allowed)
        doc_vectors[start : start + len(docs)].copy_(vectors)
        doc_masks[start : start + len(docs)].copy_(mask)
        token_counts += torch.bincount(
            batch.input_ids[mask], minlength=tokenizer.vocab_size
        ).float()
        if start and start % 9216 == 0:
            print(f"MaxSim encoded {start + len(docs):,}/{len(doc_ids):,}", flush=True)
    idf = torch.log1p(token_counts.sum() / (1 + token_counts)).clamp(2, 12)
    review_tokens = ReviewWindows(catalog.titles).encode(tokenizer, queries, 28)
    review_tokens = [
        [tokenizer.cls_token_id, *row, tokenizer.sep_token_id] for row in review_tokens
    ]
    width = 152
    results = np.zeros(candidates.shape, dtype=np.float32)
    for start in range(0, len(queries), 8):
        stop = min(start + 8, len(queries))
        batch = _pad(review_tokens[start:stop], width, tokenizer.pad_token_id, device)
        vectors, mask = _encode(retriever, batch, allowed)
        weight = idf[batch["input_ids"]] * mask
        weights = weight / weight.sum(dim=1, keepdim=True).clamp_min(1)
        r, c = np.nonzero(candidates[start:stop] >= 0)
        products = torch.from_numpy(mapping[start:stop][r, c]).to(cache_device)
        rows = torch.from_numpy(r).to(device)
        docs = doc_vectors[products].to(device)
        doc_mask = doc_masks[products].to(device)
        scores = torch.bmm(vectors[rows], docs.transpose(1, 2))
        highest = scores.masked_fill_(~doc_mask[:, None, :], -1.0).amax(dim=-1).float()
        results[start + r, c] = (highest * weights[rows]).sum(1).cpu().numpy()
        if start and start % 512 == 0:
            print(f"MaxSim scored {stop:,}/{len(queries):,} queries", flush=True)
    return results


def logits(model, prepared, folder, tag, chunked):
    r, d, indices = prepared
    n = 4 * model.batch_size if chunked else len(r)
    parts = []
    for s in batches(len(r), n):
        path = folder / f"{tag}_{s.start:05}.npy"
        if not path.exists():
            np.save(path, model.score_prepared((r[s], d, indices[s])))
        parts.append(np.load(path))
        print(folder, tag, s.stop, flush=True)
    return np.vstack(parts)


def run(group):
    cat, train, fit, views = dataset(DATA)
    test = group == "train"
    folder = ROOT / group
    if not (folder / "cross-2.pt").exists():
        model = CrossReranker("cuda", True)
        model.fit(cat, train if test else fit, np.load(folder / "negatives.npy"), 2, folder)
        del model
    for k, queries in views.items():
        if (k == "test") != test:
            continue
        p = pool(k)
        parts = []
        for part, idx in enumerate((p[:, :-12], p[:, -12:])):
            target = ROOT / k / f"interaction{part}.npy"
            if not target.exists():
                path = ROOT / k / f"maxsim{part}.npy"
                if not path.exists():
                    np.save(path, score(cat, queries, idx, "cuda"))
                gc.collect()
                torch.cuda.empty_cache()
                model = CrossReranker("cuda", True)
                prepared = model.prepare(cat, queries, idx)
                frozen = logits(model, prepared, ROOT / k, f"base{part}", test or part == 1)
                model.load(folder / "cross-2.pt")
                tuned = logits(model, prepared, ROOT / k, f"tuned{part}", test or part == 1)
                del model, prepared
                np.save(target, np.stack([tuned / 5, np.load(path) * 10, frozen / 5], axis=2))
            parts.append(np.load(target))
        np.save(ROOT / k / "interaction.npy", np.concatenate(parts, 1))


if __name__ == "__main__":
    run(sys.argv[1])
