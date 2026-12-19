from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dense import SEED, seed_everything
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossReranker:
    def __init__(self, device, local_files_only, batch_size=128):
        seed_everything()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = batch_size
        path = snapshot_download(
            MODEL,
            revision=REVISION,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer*.json",
                "special_tokens_map.json",
                "vocab.txt",
            ],
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def _text_tokens(self, texts, cap):
        return self.tokenizer(
            texts,
            add_special_tokens=False,
            truncation=True,
            max_length=cap,
            verbose=False,
        ).input_ids

    def _batch_logits(self, queries, docs):
        cls, sep, pad = (
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
        )
        length = (
            (max(len(a) + len(b) + 3 for a, b in zip(queries, docs, strict=True)) + 7) // 8
        ) * 8
        ids = np.full((len(queries), length), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        segments = np.zeros_like(ids)
        for i, (query, doc) in enumerate(zip(queries, docs, strict=True)):
            split = len(query) + 2
            combined = [cls, *query, sep, *doc, sep]
            end = len(combined)
            ids[i, :end] = combined
            mask[i, :end] = 1
            segments[i, split:end] = 1
        batch = {
            key: torch.from_numpy(value).to(self.device)
            for key, value in (
                ("input_ids", ids),
                ("attention_mask", mask),
                ("token_type_ids", segments),
            )
        }
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else nullcontext()
        )
        with context:
            return self.model(**batch).logits[:, 0].float()

    def prepare(self, catalog, queries, candidate_ids):
        sep = self.tokenizer.sep_token_id
        separated = []
        for start in range(0, len(queries), 512):
            review_tokens = self._text_tokens(
                [r for q in queries[start : start + 512] for r in q.reviews], 28
            )
            separated.extend(
                [token for review in review_tokens[i : i + 5] for token in [*review, sep]][:-1]
                for i in range(0, len(review_tokens), 5)
            )
        used_docs = np.unique(candidate_ids[candidate_ids >= 0])
        documents = []
        for start in range(0, len(used_docs), 512):
            documents.extend(
                self._text_tokens(
                    [catalog.dense_text[i] for i in used_docs[start : start + 512]], 144
                )
            )
        positions = np.where(candidate_ids >= 0, np.searchsorted(used_docs, candidate_ids), -1)
        return separated, documents, positions

    @torch.inference_mode()
    def score_prepared(self, prepared):
        self.model.eval()
        separated, documents, positions_by_row = prepared
        rows, cols = np.nonzero(positions_by_row >= 0)
        positions = positions_by_row[rows, cols]
        values = np.zeros(positions_by_row.shape, dtype=np.float32)
        # Minimize sequence padding and scatter to the original product columns.
        lengths = (
            np.fromiter(map(len, separated), dtype=int)[rows]
            + np.fromiter(map(len, documents), dtype=int)[positions]
        )
        order = np.argsort(lengths, kind="stable")
        for start in range(0, len(order), self.batch_size):
            ix = order[start : start + self.batch_size]
            values[rows[ix], cols[ix]] = (
                self._batch_logits(
                    [separated[i] for i in rows[ix]],
                    [documents[i] for i in positions[ix]],
                )
                .cpu()
                .numpy()
            )
        return values

    def fit(self, catalog, queries, negatives, epochs, out):
        targets = np.asarray([query.target for query in queries], dtype=np.int32)
        if negatives.shape != (len(targets), 2) or np.any(negatives == targets[:, None]):
            raise ValueError("Cross-encoder training needs two non-target products per row.")
        pairs = np.column_stack((targets, negatives))
        reviews, documents, positions = self.prepare(catalog, queries, pairs)
        self.model.requires_grad_(False)
        for layer in self.model.bert.encoder.layer[-2:]:
            layer.requires_grad_(True)
        self.model.bert.pooler.requires_grad_(True)
        self.model.classifier.requires_grad_(True)
        trainable = [param for param in self.model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=2e-5, weight_decay=0.01)
        generator = np.random.default_rng(SEED)
        group_size = 24
        for epoch in range(1, epochs + 1):
            self.model.train()
            order = generator.permutation(len(queries))
            losses = []
            for start in range(0, len(order), group_size):
                rows = order[start : start + group_size]
                logits = self._batch_logits(
                    [reviews[i] for i in rows for _ in range(3)],
                    [documents[i] for i in positions[rows].reshape(-1)],
                ).view(-1, 3)
                loss = F.softplus(logits[:, 1:] - logits[:, :1]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                losses.append(loss.detach())
                if len(losses) % 150 == 0:
                    average = torch.stack(losses[-150:]).mean().item()
                    print(
                        f"Cross-encoder epoch {epoch}, batch {len(losses)}: loss={average:.4f}",
                        flush=True,
                    )
            average = torch.stack(losses).mean().item()
            print(f"Cross-encoder epoch {epoch}/{epochs}: loss={average:.4f}", flush=True)
        self.save(out / f"cross-{epochs}.pt")

    def save(self, path: Path):
        weights = {
            name: param.detach().cpu()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        temporary = path.with_suffix(".tmp")
        torch.save(weights, temporary)
        temporary.replace(path)

    def load(self, path: Path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=False)
