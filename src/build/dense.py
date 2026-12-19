import os
import random
from contextlib import nullcontext

import numpy as np
from retrieval import SEED, Ranking

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

MODEL = "facebook/contriever-msmarco"
REVISION = "abe8c1493371369031bcb1e02acb754cf4e162fa"
DOCUMENT_LENGTH = 176
REVIEW_LENGTH = 112


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class Retriever:
    def __init__(
        self,
        device,
        encode_batch_size,
        local_files_only,
        document_length=DOCUMENT_LENGTH,
        review_length=REVIEW_LENGTH,
    ):
        seed_everything()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = encode_batch_size
        self.document_length = document_length
        self.review_length = review_length
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        self.amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        snapshot = snapshot_download(
            repo_id=MODEL,
            revision=REVISION,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "pytorch_model.bin",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
            ],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            snapshot, use_safetensors=False, local_files_only=True
        ).to(self.device)

    def _encode(self, texts, max_length):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to(self.device)
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext()
        with context:
            hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, dim=-1)

    def _encode_review_groups(self, groups):
        texts = []
        owners = []
        for i, group in enumerate(groups):
            included = [text for text in group if text] or [""]
            texts.extend(included)
            owners.extend([i] * len(included))
        encoded = self._encode(texts, self.review_length)
        # A matrix product avoids nondeterministic GPU scatter/index-add operations.
        owner = torch.tensor(owners, device=self.device)
        membership = torch.arange(len(groups), device=self.device)[:, None] == owner
        summed = membership.to(encoded.dtype) @ encoded
        return F.normalize(summed, dim=-1)

    def _encode_documents(self, texts):
        # Similar-length items share a batch to reduce padding.
        ordered = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        encoded = []
        for start in range(0, len(ordered), self.batch_size):
            batch = ordered[start : start + self.batch_size]
            encoded.append(self._encode([texts[i] for i in batch], self.document_length))
        inverse = torch.from_numpy(np.argsort(ordered)).to(self.device)
        return torch.cat(encoded)[inverse]

    @torch.inference_mode()
    def rank_encoded(self, documents, queries, k):
        items, values = [], []
        group_batch = max(1, self.batch_size // 5)
        for start in range(0, len(queries), group_batch):
            groups = [q.reviews for q in queries[start : start + group_batch]]
            scores = self._encode_review_groups(groups) @ documents.T
            best = torch.topk(scores, k, dim=1)
            items.append(best.indices.cpu().numpy().astype(np.int32))
            values.append(best.values.cpu().numpy())
        return Ranking(np.concatenate(items), np.concatenate(values))

    def train(
        self,
        catalog,
        queries,
        lexical_ranks,
        epochs,
        batch_size,
        layers,
        lr,
        *,
        dense_negatives=None,
        epoch_callback=None,
        reviews_per_query=2,
        hard_negatives_per_query=1,
    ):
        if not 1 <= layers <= len(self.model.encoder.layer):
            raise ValueError("The requested number of trainable layers is out of range.")
        if len(queries) < 2:
            raise ValueError("Fine-tuning requires at least two labeled queries.")
        self.model.requires_grad_(False)
        for layer in self.model.encoder.layer[-layers:]:
            layer.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in self.model.parameters() if parameter.requires_grad),
            lr=lr,
            weight_decay=0.01,
        )
        generator = random.Random(SEED)
        for epoch in range(epochs):
            self.model.train()
            order = list(range(len(queries)))
            generator.shuffle(order)
            losses = []
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                if len(indices) == 1:
                    indices = [order[start - 1], *indices]
                groups, positives, negatives = [], [], []
                for i in indices:
                    q = queries[i]
                    groups.append(generator.sample(q.reviews, reviews_per_query))
                    positives.append(q.target)
                    source = lexical_ranks[i]
                    if dense_negatives is not None and (epoch + i) % 2:
                        source = dense_negatives[i]
                    hard = [int(item) for item in source if item != q.target][:12]
                    if hard and hard_negatives_per_query == 1:
                        negatives.append(generator.choice(hard))
                    elif hard:
                        negatives.extend(hard[:hard_negatives_per_query])
                # Each product occupies one column even when it is a positive for several rows.
                candidates = list(dict.fromkeys(positives + negatives))
                lookup = {item: column for column, item in enumerate(candidates)}
                labels = torch.tensor([lookup[item] for item in positives], device=self.device)
                query_vectors = self._encode_review_groups(groups)
                doc_vectors = self._encode(
                    [catalog.dense_text[item] for item in candidates], self.document_length
                )
                logits = (query_vectors @ doc_vectors.T) / 0.05
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.detach())
                if len(losses) % 100 == 0:
                    mean_loss = torch.stack(losses[-100:]).mean().item()
                    print(
                        f"  epoch {epoch + 1}, batch {len(losses)}: loss={mean_loss:.4f}",
                        flush=True,
                    )
            print(
                f"Epoch {epoch + 1}/{epochs}: loss={torch.stack(losses).mean().item():.4f}",
                flush=True,
            )
            if epoch_callback is not None:
                epoch_callback(epoch + 1, self)

    def save_checkpoint(self, path):
        temporary = path.with_suffix(".tmp")
        weights = {
            name: param.detach().cpu()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        torch.save(weights, temporary)
        temporary.replace(path)

    def load_checkpoint(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        info = self.model.load_state_dict(weights, strict=False)
        if not weights or info.unexpected_keys:
            raise ValueError(f"Incompatible fine-tuning checkpoint: {path}")
