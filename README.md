# Business entity resolution: Amazon ML Challenge 2026

[![CI](https://github.com/SnehilK3372/amazon-ml-2026-entity-resolution/actions/workflows/ci.yml/badge.svg)](https://github.com/SnehilK3372/amazon-ml-2026-entity-resolution/actions/workflows/ci.yml)

My pipeline for the Amazon ML Challenge 2026. It finds which business records from three noisy sources describe the same real-world business, across 2.2 million reference entities, and is designed to run on a laptop with 8–16 GB of RAM.

| Result | Score |
|---|---:|
| Public leaderboard, final submission (macro F0.5) | **0.985** |
| Out-of-fold, full training set (US + India, 5 folds) | **0.988** |
| Unseen country (France), leave-one-country-out proxy | 0.953 → 0.971 with self-training |

## The problem

Source 1 is a deduplicated list of businesses. For each Source 1 entity, find every record in Sources 2 and 3 that refers to the same business. An entity can have zero, one or many matches. There are no shared IDs: only a name, an address and a country, all noisy (abbreviations, typos, transliterations, missing fields, landmark addresses such as "near SBI ATM").

Training data covers the US and India. The test set adds **France**, which never appears in training. Scoring is F0.5 per entity, averaged, so precision counts twice as much as recall, and a correct "no match" scores a full 1.0.

## Pipeline

| Stage | What it does | Result |
|---|---|---|
| 1. Retrieval | Four sparse TF-IDF channels search within each (country, state): name + address tokens, name character 4-grams both ways, address only | Keeps 99.0% of true pairs at about 61 candidates per entity |
| 2. Pruning | A cheap LightGBM model cuts the candidate list | About 7 candidates per entity |
| 3. Pair model | LightGBM on about 100 string, number and token features, including *sibling-aware* features | Separates true matches from near-copies of an entity |
| 4. Graph model | A second LightGBM looks at each entity's and each record's competing candidates | +0.002 F0.5 over stage 3 |
| 5. Decision | Each record keeps at most one owner; each entity takes the match set with the highest expected F0.5 | Final matches |

**Siblings.** The data contains deliberate near-copies of a business, such as the same name with a different legal form and a moved house number, which are *not* matches. Features that compare legal forms, house-number relations and word substitutions against an entity's siblings remove most of these false merges.

**France without labels.** Word statistics learned from US and Indian labels don't transfer. For France, the pipeline re-learns them from the model's own confident predictions (self-training). On the leave-one-country-out proxy this lifts the unseen country from 0.953 to 0.971, and on the leaderboard France rose from about 0.944 to about 0.968.

The full write-up, with the loss breakdown and error analysis, is in [`docs/methodology.md`](docs/methodology.md).

## Built to run on a laptop

- **Polars at scale:** tokens hashed to int64, processed in 0.5–1M-row chunks, joined with `scan_parquet(...).sink_parquet(...)`; never exploding tens of millions of strings in memory.
- **One process per stage:** `run-all` launches each stage in its own subprocess and hands over parquet files, so memory is freed between stages.
- **Out-of-fold everywhere:** every learned table or model used as a feature for a training pair comes from other folds, so cross-validation scores are honest. The test-set check agreed: US and India scored about 0.987 on the leaderboard, matching CV.
- **Deterministic:** fixed seeds and `PYTHONHASHSEED=0`; a clean rebuild reproduces both output files byte for byte.
- **Measured:** every command logs elapsed time, rows in and out, and peak memory.

## What didn't help

Recorded so the next attempt doesn't repeat them (details in [`reports/progress.md`](reports/progress.md)):

- A fine-tuned multilingual cross-encoder (`multilingual-e5-small`) was weaker than the feature model on the hard pairs (AUC 0.839 vs 0.910) and didn't transfer better across countries.
- More than two rounds of self-training on France made no further gain.
- The final model with CatBoost averaging scored lower on France than the earlier self-trained model, so the final submission combines them.

## Run it

Python 3.12.

```bash
pip install -r code/business_entity_resolution/requirements.txt
pip install -e code/business_entity_resolution
pytest code/business_entity_resolution/tests -q
python -m ber run-all --config code/business_entity_resolution/configs/dev.yaml
```

The challenge dataset is **not included**; it belongs to the organisers. Put it in `dataset/` (or set `data_dir` in a config). `configs/dev.yaml` runs on a small slice and `configs/default.yaml` on the full data. Without the dataset, 107 unit tests run and 8 that compare against a data slice are skipped. The organisers' submission validator isn't included either.

## Layout

| Path | Contents |
|---|---|
| `code/business_entity_resolution/` | The `ber` package: normalise, retrieve, prune, features, models, graph, decide, evaluate |
| `reference/` | Earlier prototype modules; tests check the package agrees with them |
| `docs/methodology.md` | Methodology write-up |
| `docs/PLAN.md` | The original spec: milestones, acceptance checks, appendices |
| `reports/progress.md` | Log of every milestone, M0–M16 |
| `reports/metrics/` | Metrics per stage and run; `experiments.jsonl` lists every experiment |
| `tools/` | Diagnostic scripts |

## How I built this

I built the pipeline with Claude Code as the implementer, working from a written spec (`docs/PLAN.md`) and fixed rules: one milestone at a time with an acceptance check, out-of-fold features only, no external data or network calls, and deterministic rebuilds. Every milestone is logged in `reports/progress.md` and every experiment in `reports/metrics/experiments.jsonl`. Which files to submit to the leaderboard was my call.
