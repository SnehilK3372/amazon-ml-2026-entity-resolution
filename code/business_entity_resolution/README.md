# Business entity resolution (Amazon ML Challenge 2026)

The pipeline has five stages:

1. **Retrieval:** four TF-IDF channels per (country, state) partition.
2. **Pruning:** a cheap LightGBM that writes `candidate_pairs.tsv`.
3. **Pair model:** a LightGBM on string, number and sibling-aware features.
4. **Graph model:** a second LightGBM over competing candidates.
5. **Decision:** one owner per record, then the expected-F0.5 set per entity, which writes `matching_results.tsv`.

France has no training labels. It gets its word statistics from the model's own confident predictions (the `selftrain` step). The methodology is in `Documentation_template.md` at the top of the submission, and the full spec is `PLAN.md` in the challenge folder.

## Setup

Python 3.12.4 (3.10+ works):

```
pip install -r code/business_entity_resolution/requirements.txt
pip install -e code/business_entity_resolution
```

## Reproduce both outputs

Run from the folder that contains `dataset/` (`train/` and `test/` with the challenge TSVs):

```
python -m ber run-all --config code/business_entity_resolution/configs/default.yaml [--data-dir <dataset>] [--force]
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

- **Outputs:** `output/candidate_pairs.tsv` (Stage 2 candidates) and `output/matching_results.tsv` (final matches), one row per test S1.
- **Runtime:** about 6–7 h on a 12-thread laptop with 23 GB RAM.
- **Memory:** the largest process peaks at about 16 GB (features, stage-3 training); pool workers add 2–5 GB during retrieval and pruning. Reduce the worker counts in `default.yaml` on smaller machines.
- **Determinism:** seed 42 throughout. The CLI re-launches itself with `PYTHONHASHSEED=0`, because retrieval hashes tokens with `hash()`. Outputs are sorted.

## Commands

```
python -m ber <command> --config <config> [--split train|test] [--force]
```

`run-all` runs these in order:

1. `ingest`, `audit`, `learn-maps`
2. `slice` (dev config only), `normalize`, `folds`
3. `retrieve`, `prune`, `features`
4. `train3`, `predict3`, `graph`, `train4`, `predict4`
5. `selftrain`, `predict3`, `graph --split test`, `predict4`, twice
6. `decide`, `evaluate`, `france`

How commands behave:

- Each command runs in its own process and hands over parquet files.
- A command skips itself when its outputs are newer than its inputs; `--force` redoes it.
- Every command logs its time, rows and peak RSS.
- `selftrain` counts its rounds (`models.selftrain.rounds`), and `features --split test` resets the count.

Diagnostics outside `run-all`:

- `ablate3`: feature-group ablation.
- `simulate` / `simloco`: the France simulator and its leave-one-country-out check.
- `variants`: France decision variants for leaderboard A/B tests.

## Configs

- **`configs/default.yaml`:** full data, 5 folds; outputs go to `output/`. Main knobs:
  - `maps.per_country` / `maps.vote`: the state map;
  - `retrieve.k_*`: channel depths;
  - `prune.m` / `tau` / `cap`: Stage 2 selection;
  - `models.train_fraction`;
  - `models.selftrain`: countries, pseudo-label thresholds, rounds;
  - worker counts per step.
- **`configs/dev.yaml`:** the dev slice (7 states plus one French region, 2 folds). Outputs go to `work/dev/output/`; the sliced test TSVs for the validator go to `work/dev/test/tsv/`.
- **`configs/dev_lite.yaml`:** the dev slice with fewer workers.

## Tests

```
pytest code/business_entity_resolution/tests -q
```

Normalization rules, feature helpers, decision functions, the scorer, the recall pack, and agreement between the ports and `reference/`.

## Submission zip

```
python -m ber.package.zipper --team <team_name>
```

This builds `<team_name>_submission.zip` with `output/`, this folder (without caches or data) and `Documentation_template.md`.

## Where things land

| Path | Contents |
|---|---|
| `work/shared/` | raw tables, ground truth, native dictionary, state maps, per-record states (shared by all configs) |
| `work/<config>/{train,test}/` | `records.parquet`, `cand_stage1/`, `cand_stage2.parquet`, `feats3/`, `lo3.parquet`, `p_stage3.parquet`, `feats4*.parquet`, `p_stage4.parquet`; `folds.parquet` (train) |
| `work/<config>/models/` | fold models of Stages 2–4, feature lists, log-odds tables, `selftrain.json` |
| `output/` | `candidate_pairs.tsv` and `matching_results.tsv` (default config) |
| `reports/` | `audit.md`, `progress.md`, `blockers.md`, `metrics/*.json`, `errors/*.md` |

## Models and data

- No pretrained weights are used; every model is a LightGBM trained from scratch.
- No external data or lookups.
- Libraries: polars, numpy, scipy, scikit-learn, LightGBM, rapidfuzz, indic-transliteration, PyYAML, tqdm, psutil (MIT, BSD or Apache-2.0).
