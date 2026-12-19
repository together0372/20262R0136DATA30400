"""Create the lexical retrieval runs and two types of training neighborhoods."""

from pathlib import Path

import numpy as np
from retrieval import BM25, dataset, save_ranking


def main():
    cat, train, fit, groups = dataset(Path("data"))
    for view in groups:
        Path("work", view).mkdir(parents=True, exist_ok=True)
    index = BM25(cat.lexical_text, 2.0, 1.0, 1.8)
    for view, q in dict(groups, train=train, fit=fit).items():
        print("Scoring BM25", view, flush=True)
        out = Path("work", view)
        out.mkdir(exist_ok=True)
        save_ranking(out / "bm.npz", index.rank_scored(q, 200))
    del index
    default = BM25(cat.lexical_text)
    for view, q in [("fit", fit), ("train", train)]:
        np.save(Path("work", view, "lexical.npy"), default.rank(q, 20))


if __name__ == "__main__":
    main()
