from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from dense import Retriever
from review_windows import ReviewWindows
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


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
