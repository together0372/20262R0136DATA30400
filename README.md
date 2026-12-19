# DATA304 · Product retrieval from five reviews

The task is to return ten distinct products from a 50,000-item catalog for each of 19,858 queries. The original submission scored **0.86332** on the Kaggle public leaderboard. A rebuild from the original JSON files and a separate cached run both matched the submitted CSV byte for byte. Test labels are unavailable locally.

## Rebuild from the original data

The default command regenerates the search results, pairwise features and all fitted models. It requires **three original JSON files and three public pretrained checkpoints**. No saved predictions, previous experiments or manually edited paths are required. The checkpoints are downloaded by revision when missing. [Model sources and development notes](DEVELOPMENT.md) describe their roles.

Use Python 3.12, Bash and a CUDA-capable NVIDIA GPU. The reference machine runs Windows with Git Bash, Python 3.12.13, PyTorch 2.11.0 with CUDA 13.0 and a 16 GB RTX 5070 Ti. Allow several hours and run one GPU job at a time. The reference rebuild took about 3 hours 9 minutes, including concurrent experiments and a rerun of the context feature stage. Reserve space for models, checkpoints and feature arrays. Small numerical differences across GPU architectures or library versions may affect ranks near the cutoff.

1. At the repository root create the `data` directory with `mkdir -p data`.
2. Extract `catalog.json`, `train_gold.json` and `test_queries.json` from the course dataset provided on the LMS into `data/`. Do not rewrite or reorder them. The category paths are included in the training data.
3. Install the pinned packages and run the script in Bash.

```bash
python -m venv .venv
if [ -f .venv/Scripts/activate ]; then
    source .venv/Scripts/activate
else
    source .venv/bin/activate
fi
python -m pip install -r requirements.txt
bash run.sh --raw
```

| Command | Purpose |
| --- | --- |
| `bash run.sh --check` | Verify input hashes, CUDA availability and the public weights. Missing weights may be downloaded. |
| `bash run.sh` or `bash run.sh --raw` | Start in a clean directory with no `work/` artifacts. Output goes to `output_raw/`. |
| `bash run.sh --resume` | Continue an interrupted local build using the same data, code, environment and trusted local checkpoints. Completed stages are tracked in `work/completed/`. |
| `bash run.sh --cached` | Optional verification with a separately supplied `data/retrieval.zip` whose digest matches [checksums.json](checksums.json). Output goes to `output/`. This shortcut is unnecessary for a raw build. |

For the required Kaggle filename, run `STUDENT_ID=1234567890 bash run.sh --raw` with your own numeric student ID in place of the example number. With no ID the default filename is `submission.csv`. This option only affects the filename.

Set `PYTHON` to the interpreter path if needed. The raw build reads the three JSON digests from [checksums.json](checksums.json) and ignores the optional archive. The generated archive is written to `work/retrieval.zip` with its own digest. All computation after the pretrained weights are available is local. The launcher sets thread counts and CUDA workspace settings. Python, NumPy and PyTorch CPU and CUDA seeds are 42. The separate fixed permutation seeded with 2026 defines the audit split.

## Pipeline

[rebuild.py](src/rebuild.py) runs the stages in order. All intermediate data stays under `work/`. Keep this directory until verification succeeds. Models, datasets, feature arrays and output files are excluded from Git.

1. [Lexical retrieval and field search](src/build/lexical.py) produce candidate lists and hard negatives. The development pipeline holds out 2,000 unique products. The mixed inputs use disjoint review slots for the query and history.
2. [Contrastive learning](src/build/contrastive.py) updates the last six encoder layers with refreshed negatives. [Front-stage retrieval](src/build/front.py) trains the ranking, hard-negative and five-review encoders. [Search](src/build/search.py) combines these with field and adaptive representations, then scores the full candidate pool in context.
3. [Negative mining](src/build/negatives.py) uses E5 and Contriever on training data. [Boundary training](src/build/boundary.py) emphasizes difficult products outside the first 20. [Pair scoring](src/build/pair_models.py) computes cross-encoder and late-interaction scores. [Token matching](src/build/token_matching.py), [categories](src/build/categories.py), [review comparisons](src/build/support.py) and [review attention](src/build/review_attention.py) provide complementary signals.
4. [Assembly](src/build/assemble.py) combines these with [attribute and lexical evidence](src/build/lexical_features.py) and [text pairs](src/build/text_pairs.py). It omits padding and four all-zero columns from storage. [data.py](src/data.py) restores the original tensor layout before optimization.

### Final model

| Module | Computation |
| --- | --- |
| [data.py](src/data.py) | Check input files, sort product IDs, hold out 2,000 products and build the review views. Use the other 18,000 groups for auxiliary training. Preserve the original test order. |
| [retrieval.py](src/retrieval.py) | Normalize search scores, union two top-100 lists, then add up to 12 unseen candidates by weighted reciprocal rank fusion. Align score and rank pairs from all 11 runs. Subtract each query's own contribution when measuring product exposure in the other queries. |
| [metadata.py](src/metadata.py) | Fit ridge regressions on word and character TF-IDF to predict review-date profiles. Use five product folds to avoid fitting a product's own profile. Fit a LambdaRank model on review statistics and product formatting, with six same-category alternatives. |
| [history.py](src/history.py) | Train a binary LightGBM classifier on disjoint three-review and two-review groups with four hard negatives per positive. Average ten subset comparisons for five-review inputs. Unavailable history contributes zero. |
| [ranking.py](src/ranking.py) | Fit a regularized softmax loss within each candidate list for catalog evidence and then conditional history evidence. Use three inner folds to fit a two-coefficient logistic adjustment from the fraction of candidates with history. Keep all views of one product together. |
| [main.py](src/main.py) | Verify candidate-order hashes before associating frozen features. Fit five development folds and the development-to-audit model. Use the latter for inference. Sort scores stably, ignore padding and write the top ten. |

Exposure depends on the full set of supplied queries. Processing a subset or changing batch membership before retrieval can change the result. The model uses no test labels. See [development and model provenance](DEVELOPMENT.md) for upstream model revisions and the scope of development assistance.

### Intermediate archive

- `full.npz`, `mix0.npz`, `mix1.npz`, `mix2.npz` and `test.npz` each store 11 top-200 retrieval lists with zero-based catalog indices and scores. They include BM25, dense retrieval, fine-tuned and hard-negative models, review aggregation and field-based variants.
- `negatives.npz` keeps the first 18 eligible training neighbors in each of three mining rounds. The four sampling bands end at ranks 2, 6, 12 and 18.
- `fit_*.npz` and `predict_*.npz` store 181 catalog comparison features, one dense score and 69 history features per valid candidate. Training uses blocks of 500 queries and prediction uses up to 320.
- `alignment.json` contains SHA-256 hashes of the padded candidate index matrices. The final catalog tensor has 222 columns, with columns 103 and 221 disabled. The history tensor has 70 columns after adding the newly trained classifier. Padding uses product index -1. The archive contains no final top-ten predictions or final ranker weights.

The reference comparison found 40 differing floating-point entries across two MiniLM score columns in five local training blocks. The largest absolute difference was 0.0125. All test blocks, local hit counts and the final CSV matched. The raw run checks its own archive digest. Only cached mode requires the specific archived digest in checksums.json. The reference build started before the module consolidation. The updated storage code was checked on all 79 feature blocks.

## Which products train each model?

The first split uses seed 42 and holds out 2,000 products. Within those products the seed-2026 permutation selects 500 for the audit and 1,500 for development. Each development product receives an out-of-fold prediction. The full query and three mixed queries for the same product always share a fold.

| Stage | Local scores | Test prediction |
| --- | --- | --- |
| Single dense LTR | Fit on 18,000. Select the epoch maximizing hits at 10 plus half the hits at 100 on 1,500 development products. | Keep epoch five from the same fit. |
| Initial, hard-negative and five-review encoders | Fit on 18,000. | Refit on 20,000. |
| Catalog adapter and main MiniLM | Fit on 18,000. | Refit on 20,000. |
| Boundary MiniLM | Use 18,000 for both training objectives. | Keep the same checkpoint. |
| Listwise ranker | Five folds train on 1,200 and predict 300 each. One fit on all 1,500 predicts the 500 audit products. | Reuse the 1,500-product fit and calibration. |

The 500 audit products do not choose the LTR epoch or train the final listwise weights. Earlier system comparisons included the audit counts, so the local results are development diagnostics. Mixed queries expose the two remaining reviews for half the targets in each rotation. Full queries use all five reviews and have no direct target history.

## Checks and expected outputs

Run `python -m unittest discover -s tests -v` for the synthetic tests. They cover input alignment, incomplete model snapshots, valid output retention and the product partitions. They need the installed dependencies but use no course data or checkpoint downloads.

| Local evaluation | Hits | Recall@10 |
| --- | ---: | ---: |
| Full, five query reviews | 1,568 / 2,000 | 0.78400 |
| Mixed, three query reviews and partial two-review history, three rotations | 4,467 / 6,000 | 0.74450 |
| Five query reviews, direct history score and adjustment removed | 1,503 / 2,000 | 0.75150 |

The rotations reuse the same 2,000 products. The history ablation retains the catalog features and candidate pool. These diagnostic scores do not estimate the private leaderboard score.

- `output_raw/submission.csv` must have 19,858 data rows and 11 columns. Each row begins with the original query ID followed by ten distinct catalog IDs. The reference SHA-256 is `a3efd467906b5e9f688ca92743a1ab50b782fa130ae9a43f9aafa26a244359cc`.
- `output_raw/validation.json` records the verified local hit counts, recall and CSV digest. If the digest or hit counts differ, the run exits with an error. Inspect `prediction.tmp` and `failed_validation.json` in the output folder. A failed check preserves any previous verified CSV and validation report.

## Reproduce the three report baselines

Run each [comparison](src/build/compare.py) from the repository root after the raw build, in the same environment. The first two methods read the original JSON files. The dense method also needs the frozen Contriever checkpoint. The LTR method reuses the query and document vectors trained by the contrastive stage. None of these commands writes to the final prediction directory or uploads a submission.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
python src/build/compare.py bm25
python src/build/compare.py dense
python src/build/compare.py tuned
```

| Method | Five-review hits / 2,000 | Mixed hits / 6,000 | Kaggle public Recall@10 |
| --- | ---: | ---: | ---: |
| Word BM25 | 357 | 1,007 | 0.19055 |
| Frozen Contriever | 806 | 2,076 | 0.42793 |
| Fine-tuned dense LTR | 1,230 | 3,101 | 0.65213 |

Each comparison checks both local hit counts and the exact CSV digest before saving its own submission.csv under output/bm25, output/dense or output/tuned. The public scores are recorded observations from Kaggle. Local verification uses no hidden test labels.
