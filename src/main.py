"""Rebuild the ranking model and export the ten highest scoring distinct products."""

import argparse
import csv
import hashlib
import json
import os
import random
from contextlib import closing
from pathlib import Path
from time import perf_counter

import data
import history
import metadata
import numpy as np
import ranking
import torch
from compact import restore
from retrieval import retrieve

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("full", "mix0", "mix1", "mix2")
EXPECTED = "a3efd467906b5e9f688ca92743a1ab50b782fa130ae9a43f9aafa26a244359cc"


def blocks(archive, view, ids, meta, measures, y, style_model, profiles, link_model):
    """Join frozen text comparisons to recomputed features in candidate order."""
    test = view == "test"
    p, local, exposure = retrieve(archive, view, ids[20000:] if test else ids[:2000])
    style, time = metadata.evaluate(view, p, meta, style_model, profiles)
    link = history.infer(link_model, view, p, measures, y)
    size = 320 if test else 500
    width = 163 if test else 159
    offset = 0 if test else 2000 * VIEWS.index(view)
    prefix = "predict" if test else "fit"
    n = p.shape[1]
    for start in range(0, len(p), size):
        key = f"{prefix}_{offset + start:05d}.npz"
        s = slice(start, start + size)
        items = np.pad(p[s], ((0, 0), (0, width - n)), constant_values=-1)
        if hashlib.sha256(items.tobytes()).hexdigest() != archive.alignment[key]:
            raise ValueError(f"Candidate order differs in {key}")
        features = archive.arrays(key)
        pair, dense, bank = restore(items, features)
        x = np.zeros((*items.shape, 222), np.float32)
        h = np.zeros((*items.shape, 70), np.float32)
        t = np.zeros(items.shape, np.float32)
        x[:, :n, :22] = local[s]
        x[:, :, 22:207] = pair
        x[:, :n, 207] = style[s]
        x[:, :n, 208:220] = exposure[s]
        x[:, :, 220] = dense
        h[:, :, :69] = bank
        h[:, :n, 69] = link[s]
        t[:, :n] = time[s]
        if np.any(h[items < 0]) or not all(np.isfinite(a).all() for a in (x, h, t)):
            raise ValueError(f"Invalid features in {key}")
        yield items, x, h, t


def train(build, y):
    shapes = [(8000, 159), (8000, 159, 222), (8000, 159, 70), (8000, 159)]
    arrays = [
        np.empty(shape, dtype=dtype)
        for shape, dtype in zip(shapes, ("i", "f", "f", "f"), strict=True)
    ]
    pos = 0
    for view in VIEWS:
        for batch in build(view):
            end = pos + len(batch[0])
            for dest, src in zip(arrays, batch, strict=True):
                dest[pos:end] = src
            pos = end
    assert pos == 8000
    return ranking.fit(*arrays, y)


def predict(build, wc, wh, params):
    predictions = []
    for p, x, h, t in build("test"):
        known = h[:, :, 4] > 0
        scores = x @ wc + t + h @ wh + ranking.adjustment(p, known, params) * known
        predictions.append(ranking.apply(p, scores))
    return np.vstack(predictions)


def export(out, ids, items, final, counts):
    assert final.shape == (19858, 10) and len(set(ids)) == 19858 and len(set(items)) == 50000
    assert final.min() >= 0 and final.max() < 50000 and (np.diff(np.sort(final), axis=1) > 0).all()
    out.mkdir(exist_ok=True)
    tmp = out / "prediction.tmp"
    student = os.environ.get("STUDENT_ID", "").strip()
    if student and not (student.isascii() and student.isdigit()):
        raise ValueError("STUDENT_ID must contain digits only.")
    path = out / (f"{student}_final.csv" if student else "submission.csv")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(ids, final, strict=True):
            writer.writerow([q, *items[row]])
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    print("CSV SHA-256", digest)
    metrics = {
        name: dict(hits=c, queries=n, recall_at_10=c / n)
        for name, c, n in zip(
            ("full", "mixed", "history_removed"), counts, (2000, 6000, 2000), strict=True
        )
    }
    metrics["sha256"] = digest
    # Leave the last verified CSV and its metrics together on a failed rerun.
    report = json.dumps(metrics, indent=2) + "\n"
    if digest != EXPECTED or counts != [1568, 4467, 1503]:
        (out / "failed_validation.json").write_text(report, encoding="utf8")
        reason = "CSV digest" if digest != EXPECTED else "Validation counts"
        raise ValueError(f"{reason} mismatch. Inspect {tmp}")
    if path.exists() and path.read_bytes() != tmp.read_bytes():
        raise FileExistsError(path)
    tmp.replace(path)
    pending = out / "validation.tmp"
    pending.write_text(report, encoding="utf8")
    pending.replace(out / "validation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA environment specified in README.md.")
    folder = Path("data")
    data.verify(ROOT, folder, args.cached)
    source = folder / "retrieval.zip" if args.cached else Path("work/retrieval.zip")
    if not args.cached:
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != Path("work/retrieval.sha256").read_text(encoding="ascii").strip():
            raise ValueError("Generated archive digest changed")
    print("Input hashes verified. Preparing review views.")
    cat, y, ids, labels, meta, measures = data.load(folder)
    items = np.asarray([r["item_id"] for r in cat])
    with closing(data.Archive(source)) as archive:
        link = history.train(measures, y, archive.arrays("negatives.npz"))
        style = metadata.fit_style(cat, labels, y, meta)
        profiles = metadata.profiles(cat, y, meta)

        def build(view):
            print(f"Building {view} after {perf_counter() - start:.1f} seconds")
            return blocks(archive, view, ids, meta, measures, y, style, profiles, link)

        wc, wh, params, counts = train(build, y)
        final = predict(build, wc, wh, params)
    export(Path("output" if args.cached else "output_raw"), ids[20000:], items, final, counts)
    print(f"Verification passed in {perf_counter() - start:.1f} seconds")


if __name__ == "__main__":
    main()
