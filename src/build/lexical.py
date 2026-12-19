"""Create the lexical retrieval runs and two types of training neighborhoods."""

import sys
from pathlib import Path

import numpy as np
from common import DATA, ROOT, support_ranking

from retrieval import BM25, dataset, history_for, save_ranking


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


def index_fields():
    from adaptive import FieldSearch

    cat, train, fit, views = dataset(DATA)
    fields = FieldSearch(DATA, cat.ids)
    for k, q in views.items():
        print("Field and history search", k, flush=True)
        save_ranking(ROOT / k / "field.npz", fields.search(q))
        bank = history_for(k, train, fit, views)
        save_ranking(ROOT / k / "words.npz", support_ranking(q, bank))


if __name__ == "__main__":
    if sys.argv[1:] == ["fields"]:
        index_fields()
    else:
        main()
