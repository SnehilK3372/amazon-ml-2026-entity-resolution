# reference/ — tested prototype modules

These modules come from the September 2026 data audit. They were run on the real challenge data, and the numbers in their docstrings and in `PLAN.md` were measured with them.

**How to use them:**

- Port them into `code/business_entity_resolution/src/ber/`. Keep their behaviour, and give them proper packaging, config, logging and chunking.
- Do not import `reference/` from the final package: the submission zip must be self-contained under `code/`.
- Do not edit these files. If a port needs a change, make it in the port, write down why in `reports/progress.md`, and keep a test that shows the old and new behaviour.

| Module | Port to | Notes |
|---|---|---|
| `normalize.py` | `ber/normalize/{text,names,addresses,native}.py` | Pure Python; run in chunks of about 150k records. `_translit` needs `indic-transliteration`, which is optional. |
| `states.py` | `ber/normalize/states.py` | Hash the address parts on the full data; string parts run out of memory at about 38M rows. |
| `blocking.py` | `ber/retrieve/` | Needs `PYTHONHASHSEED=0`. `retrieve_partition` runs channels A, B and C for one (country, state) partition. |
| `cheap_prune.py` | `ber/prune/cheap.py` | Train the cheap LightGBM out-of-fold; `select` and `grid` do the rest. |
| `features.py` | `ber/features/` | Imports `normalize` (for `numbers`, `LEGAL_CLASS`). Log-odds tables must be out-of-fold. |
| `sibling_vocab.py` | `ber/features/vocab.py` | Runs per country; on French data it uses unlabeled test records. |
| `graph.py` | `ber/graph/features.py` | Input must be stage-3 out-of-fold p (`p1`). |
| `decide.py` | `ber/decide/rules.py` | `expected_f05` works best with calibrated p. |
| `score.py` | `ber/evaluate/scorer.py` | Run `python score.py` to self-test. |
| `dev_slice.py` | `ber/dev/slice.py` | Needs states from `states.py`. |
| `test_examples.json` | `tests/` | Expected outputs generated from these modules. |

**Column names these modules expect:**

- Records: `rid`, `country`, `name_variants`, `domains`, `legal`, `atoks`, `hcodes`, `state`, `addr_raw`, `native`, `native_miss`, `source`.
- Pairs: `id1` (S1 rid), `id2` (record rid), `y` (train only).
- Feature code joins the S1 side with an `a_` prefix and the record side with a `b_` prefix; see the docstring of `features.py`.

## Runnable example

`example_dev_pipeline.py` wires all the modules together on the dev slice, from the raw TSVs to macro F0.5.

- **Command:** `PYTHONHASHSEED=0 python reference/example_dev_pipeline.py --data dataset --work work/ref_example`
- **Steps:** `prep` → `retrieve` → `prune` → `features` → `models`. Each step runs in its own process and hands over parquet files in the work folder, like the CLI commands of the package.
- **Reruns:** a finished step is skipped. `--force` redoes every step; `--step NAME` runs one step.
- **Cost:** about 23 min on 2 cores. Every step stays below 4.3 GB of RAM; the work folder takes 0.4 GB.
- **Output:** the log prints Stage 1 and Stage 2 pair completeness, the stage-3 and final macro F0.5, and the score per country. `result.json` in the work folder keeps the scores.
- **Use:** check your environment (PLAN.md M0), and read it as the wiring diagram for the package.
- **Limits:** it is 2-fold, train-only and has no France. Those parts live in the package (PLAN.md M6–M10).
