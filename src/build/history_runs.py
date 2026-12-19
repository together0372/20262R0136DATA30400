"""Index labeled review groups with the same disjoint slots as the lexical index."""

from common import DATA, ROOT
from dense import Retriever
from front import review_bank
from retrieval import dataset, partition, save_ranking


def main():
    cat, train, fit, views = dataset(DATA)
    net = Retriever("cuda", 96, True)
    for k, q in views.items():
        bank = (
            train
            if k == "test"
            else fit
            if k == "replay"
            else partition(fit, views["replay"], int(k[-1]))[1]
        )
        save_ranking(ROOT / k / "meaning.npz", review_bank(net, q, bank))
        print("Encoded support", k, flush=True)


if __name__ == "__main__":
    main()
