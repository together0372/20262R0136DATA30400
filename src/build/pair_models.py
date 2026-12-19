"""Late token interactions and frozen and pairwise-tuned cross-encoder scores."""

import gc
import sys

import numpy as np
import torch
from common import DATA, ROOT, batches, pool
from late_match import score
from rerank import CrossReranker
from retrieval import dataset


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
