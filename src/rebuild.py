"""Run the reproducible intermediate build, with one process per stage."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import data

SRC = Path(__file__).resolve().parent
BASE = SRC.parent
BUILD = SRC / "build"
WORK = Path("work")
RAW = Path("data")
STAGES = [
    ("lexical",),
    ("lexical", "fields"),
    ("contrastive", "data"),
    ("embeddings",),
    ("front", "history"),
    ("front", "fit"),
    ("search", "fit"),
    ("front", "train"),
    ("search", "train"),
    ("embeddings", "e5"),
    ("negatives",),
    ("boundary",),
    ("categories",),
    ("support",),
    ("review_attention",),
    ("token_matching", "joint"),
    ("token_matching", "fields"),
    ("pair_models", "fit"),
    ("pair_models", "train"),
    ("lexical_features",),
    ("text_pairs",),
    ("assemble",),
]
SOURCES = {
    "facebook/contriever-msmarco": (
        "abe8c1493371369031bcb1e02acb754cf4e162fa",
        "pytorch_model.bin",
    ),
    "cross-encoder/ms-marco-MiniLM-L-6-v2": (
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "model.safetensors",
    ),
    "intfloat/e5-large-v2": ("f169b11e22de13617baa190a028a32f3493550b6", "model.safetensors"),
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def missing_files(folder, files):
    return [
        name
        for name in files
        if not (folder / name).is_file() or not (folder / name).stat().st_size
    ]


def checkpoint(model, revision, files):
    """A cached snapshot can contain just the weight file and no tokenizer."""
    from huggingface_hub import snapshot_download

    args = dict(repo_id=model, revision=revision, allow_patterns=files)
    try:
        folder = Path(snapshot_download(**args, local_files_only=True))
    except (FileNotFoundError, OSError):
        folder = None
    if folder is None or missing_files(folder, files):
        folder = Path(snapshot_download(**args))
    missing = missing_files(folder, files)
    if missing:
        raise FileNotFoundError(
            f"Incomplete checkpoint for {model} at {revision}: {', '.join(missing)}"
        )
    return folder


def prepare_weights():
    for model, (revision, weight) in SOURCES.items():
        files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            weight,
        ]
        e5 = Path("models/e5-large-v2") if model.startswith("intfloat/") else None
        if not e5 or missing_files(e5, files):
            folder = checkpoint(model, revision, files)
            if e5:
                e5.mkdir(parents=True, exist_ok=True)
                for f in files:
                    shutil.copyfile(folder / f, e5 / f)
        if (
            e5
            and checksum(e5 / weight)
            != "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
        ):
            raise ValueError("Incorrect E5 weights")
        print("Pretrained model available", model, revision, flush=True)


def launch(program, *args):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    subprocess.run([sys.executable, "-u", str(program), *args], env=env, check=True)


def name(step):
    return "_".join(step)


def stamp(step):
    return WORK / "completed" / (name(step) + ".json")


def record(step, elapsed):
    path = stamp(step)
    path.parent.mkdir(exist_ok=True, parents=True)
    result = dict(
        stage=list(step),
        seconds=elapsed,
        finished=datetime.now().isoformat(),
        script=checksum(BUILD / (step[0] + ".py")),
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    tmp.replace(path)


def run_step(step):
    marker = stamp(step)
    if marker.exists():
        saved = json.loads(marker.read_bytes())
        if saved["stage"] != list(step) or saved["script"] != checksum(BUILD / (step[0] + ".py")):
            raise ValueError(f"Changed completed stage {name(step)}. Use a fresh work directory.")
        print("Reusing local stage", name(step), flush=True)
        return
    print(datetime.now().isoformat(), "Starting", name(step), flush=True)
    start = time.monotonic()
    launch(BUILD / (step[0] + ".py"), *step[1:])
    if step[0] == "assemble":
        (WORK / "retrieval.sha256").write_text(
            checksum(WORK / "retrieval.zip") + "\n", encoding="ascii"
        )
    record(step, round(time.monotonic() - start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cached", action="store_true", help="Use the separately distributed reference archive"
    )
    mode.add_argument(
        "--resume", action="store_true", help="Resume a trusted unfinished local build"
    )
    mode.add_argument(
        "--raw", action="store_true", help="Build everything from the three JSON files (default)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check installed packages, input data and model availability, then exit",
    )
    args = parser.parse_args()
    if sys.flags.optimize:
        raise RuntimeError("Assertions must be enabled.")
    data.verify(BASE, RAW, args.cached)
    import lightgbm
    import sklearn
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    print(
        "CUDA",
        torch.cuda.get_device_name(),
        "PyTorch",
        torch.__version__,
        "LightGBM",
        lightgbm.__version__,
        "scikit-learn",
        sklearn.__version__,
        flush=True,
    )
    if args.cached:
        if not args.check:
            launch(SRC / "main.py", "--cached")
        return
    if not args.check and WORK.exists() and any(WORK.iterdir()) and not args.resume:
        parser.error(
            "A work directory exists. Use --resume to continue your own run or start in a clean folder."
        )
    prepare_weights()
    if args.check:
        return
    WORK.mkdir(exist_ok=True)
    # Text-only stages have no dependency on the second-stage models.
    # Once both candidate pools exist, run them on the CPU during GPU training.
    pool_ready = STAGES.index(("search", "train")) + 1
    text_start = STAGES.index(("lexical_features",))
    for step in STAGES[:pool_ready]:
        run_step(step)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        pending = [cpu.submit(run_step, step) for step in STAGES[text_start:-1]]
        for step in STAGES[pool_ready:text_start]:
            for job in pending:
                if job.done():
                    job.result()
            run_step(step)
        for job in pending:
            job.result()
    run_step(STAGES[-1])
    launch(SRC / "main.py")


if __name__ == "__main__":
    main()
