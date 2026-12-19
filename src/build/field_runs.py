from adaptive import FieldSearch
from common import DATA, ROOT, support_ranking
from retrieval import dataset, partition, save_ranking


def main():
    cat, train, fit, views = dataset(DATA)
    fields = FieldSearch(DATA, cat.ids)
    for k, q in views.items():
        print("Field and history search", k, flush=True)
        save_ranking(ROOT / k / "field.npz", fields.search(q))
        bank = (
            train
            if k == "test"
            else fit
            if k == "replay"
            else partition(fit, views["replay"], int(k[-1]))[1]
        )
        save_ranking(ROOT / k / "words.npz", support_ranking(q, bank))


if __name__ == "__main__":
    main()
