# Business Entity Resolution — Build Plan v2 (Amazon ML Challenge 2026)

This file is a build spec for Claude Code. It replaces the v1 plan and folds in the results of a data audit run on the real dataset in September 2026.

**How to use it:**

- Build the pipeline in `code/business_entity_resolution/`, one milestone at a time (M0 to M13, section 7). Do not start a milestone until the previous one passes its acceptance check.
- Numbers in square brackets, such as [0.982], were measured on this dataset during the audit. Use them as targets and as sanity checks.
- `reference/` holds tested prototype modules for the hard parts. Port their logic and keep their measured behaviour; do not reinvent them.
- `CLAUDE.md` holds the standing rules: commands, performance rules, and how to report progress.
- The paste-ready prompt is in Appendix F.

## 1. Task, metric and rules

The official `README.md` in this folder is the authority; this is a summary.

**Task:**

- For every Source 1 entity (S1), list the Source 2 and Source 3 records (S2/S3) that are the same business.
- S1 is deduplicated. An S1 entity can have 0, 1 or many matches.

**Metric:**

- F0.5 is computed per S1 entity, then averaged over all entities (macro).
- With G the set of true matches, P the set of predicted matches and TP the number of correct predictions:

$$F_{0.5} = \frac{1.25 \cdot \mathrm{TP}}{0.25 \cdot |G| + |P|}$$

- An entity with no true matches (a singleton) scores 1.0 with an empty prediction and 0 with any prediction.
- A matched entity with an empty prediction scores 0.
- The README example (predict 3, 2 correct, |G| = 2) scores 0.7142857.

**Outputs** (both tab-separated, one row per test S1 entity, ID lists comma-separated):

- `output/matching_results.tsv`, header `source1_entity_id	matched_entity_ids`
- `output/candidate_pairs.tsv`, header `source1_entity_id	candidate_entity_ids`
- `candidate_pairs.tsv` must be the exact set the final matching model runs on, and every match must also be a candidate.
- Check both files with `python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test`.

**Rules:**

- Models: MIT or Apache-2.0 licence, at most 8B parameters.
- No external lookups of any kind: no entity APIs, registries, geocoding or internet data.
- Hand-written normalization lists are allowed; list them in the methodology document.
- Blocking must scale to billions of records.
- Train covers US and India. Test adds France. Treat `country` as an open set of string labels.

**Deliverable:** `<team>_submission.zip` containing `output/` (both TSVs), `code/business_entity_resolution/` (`src/`, `README.md`, `requirements.txt`) and the filled `Documentation_template.md`.

## 2. Data facts that drive the design (audit, full data)

| Fact | Value | Consequence |
|---|---|---|
| Train size | 2,206,821 S1 (US 1,323,633; India 883,188); 5,034,616 S2; 5,285,603 S3 | Chunk every stage |
| Test size | 1,732,544 S1 (US 38.3%, India 46.8%, France 15.0%); 4,887,273 S2; 5,082,316 S3 | France decides whether 0.98 is reached |
| Matches per S1 | mean 3.46, max 11; 0/1/2/3/4/5/6/7+ = 5.6/5.4/17.0/24.1/21.9/14.6/7.5/4.0%; same in US and India | Candidate floor is 3.46 per S1 |
| One owner | every one of the 7,638,365 matched S2/S3 IDs is in exactly one list | Hard constraint; use it in pruning, features and the decision |
| Unmatched S2/S3 | 26.6% of S2, 25.4% of S3 | Many distractors |
| Country label | identical on 100% of matched pairs | Partition everything by country |
| Empty address | 3.3% of train S2/S3 (2.7% test); S1 never empty | Needs a name-only retrieval path |
| Native-script names | 23% of India S2 names, 12% of India S3; 13% / 7% Devanagari, rest Telugu, Kannada, Tamil, Gujarati, Bengali, Malayalam, Odia, Gurmukhi | Learned dictionary, not transliteration |
| Native vocabulary | only 1,347 distinct native-script tokens in train; a dictionary learned from train pairs covers 94.7% of test native tokens and 80.4% of test native names fully | Section 7, M1 |
| S2/S3 per S1 | 4.68 train, 5.5 to 5.8 test | The extra test records behave like unrelated distractors (the model predicts the same structure on test: 3.27 vs 3.35 matches/S1, 6.0% vs 5.7% empty) |
| France | 3 regions (Hauts-de-France, Nouvelle-Aquitaine, Pays de la Loire), about 15 cities (Bordeaux 43K S1, Nantes 37K, Lille 34K); many S1 share one address (276 at "27 RUE Jean Bart", 239+ at "Maison des Associations") | City-only keys are useless; names carry more weight |
| IDs and row order | no leakage (ID and row-order correlation between S1 and matches about 0) | Nothing to exploit; do not try |

### 2.1 How the generator makes true matches (noise, keep the match)

- **Names:**
  - case and accent changes (`PÁRTNERS`)
  - typos and scrambles (`PTRNDCRS`, `Dmaigesostcis`)
  - OCR-style digits (`5ervices`, `C1ear`, `R0yal`, `de1hi`)
  - doubled tokens (`Eternity Eternity`)
  - legal form swapped, dropped or moved to the front (`DMD Corp`, `[Limited]`, `LLC Moncada …`)
  - an added noise word (`The`, `Center`, `Services`, `Shri`, `Smt`, `Mr`, `Dr`, `M/s`, `& Fils`, `Cie`)
  - aliases: `X doing business as Y`, `X fka Y`, `Y DBA: X`, `X | www.x.com`, `X t/a Y`
  - a domain or handle instead of the name (`glmatthews.com`, `#vaibhavsolutions`, `sreebalajiventurescom`)
  - an acronym (`DI` for `Dynamic Infra Limited`)
  - a random alias alone (`Drexzeph`, `Veravio`); this is 3% of matches, uses a fresh alias every time, and can only be matched by address
  - native script (Indian names)
  - an ID or phone suffix (`- 6233957374`, `(ID: 87747)`, `#78491`)
- **Addresses:**
  - reordered parts, abbreviations (`ST`/`Saint` for Street, `R.` for rue)
  - `NULL`, `<NULL>`, `N/A`
  - the state as a code, a full name or native script
  - alternate locality (`Belen` → `Pueblitos`, `CITY OF OXNARD`)
  - a typo in the city (`Kaaty`)
  - a dropped house number
  - house-number noise: digit dropped (2363 → 363), zero-padded (81 → 081), masked (`##34`), suffixed (142C, 25-D) or extra codes prefixed (`H.NO 42 B1/25`)
  - a degraded Indian address (`No 3, Thane, महाराष्ट्र`)
  - an empty address

### 2.2 How the generator makes hard negatives ("siblings", NOT a match)

About 75% of S1 entities have at least one candidate record that copies the entity but is not a match; most have exactly one. These siblings decide the score. A sibling is the S1 name and address with one or more of these changes:

| Change | Share of true matches | Share of siblings |
|---|---|---|
| House number identical | 62.2% | 0.8% |
| Last digit changed, or number moved by 1–20 | 1.4% | 31.6% |
| Record has no house number | 6.9% | 28.9% |
| No extra word in the name | 77.5% | 37.4% |
| Legal form differs | 15.3% | 31.5% |

**Sibling (branch) words**, per country. The measured share appears in brackets, as in `sibling_vocab.py`:

- **US:** Group, Holdings, Partners, Westgate, Downtown, Summit, Valley, East, West, North, South, Uptown, Southside, Northside, Harbor, Riverside, Midtown, Metro, Central, Greater, Coastal, Eastgate, Highland, Lakeside [0.97–1.00]
- **India:** Industries, Enterprises, Overseas, Ventures, Exports, Infratech, Holdings, Group, Trading [0.69–0.86]
- **France** (found without labels on the test data): Holding, Distribution, Développement, Participations, International, France, Groupe [0.95–1.00]

"Partners" is a sibling word in the US [0.97] but a noise word in India [0.21], so keep the vocabularies per country.

**Other hard cases:**

- **Co-located businesses.** Some S1 entities share one address. An alias-only or empty-address record there is ambiguous.
- **French names.** They are a shared stem plus one generic word (Club, Amicale, Amis, École, Comité, Union, Jeunes, Sport, Culture). A different generic word usually means a different entity. Acronym records (`PP`, `SP`, `SA`) collide with the legal form `SA`.

## 3. What changed from v1, and why

| v1 | v2 | Evidence (dev slice, section 7 M0) |
|---|---|---|
| Keys purged above 100 records; single rare tokens | Compound tokens (name bigrams and skip-bigrams, name × street word, number × street word, house codes) in a hashed TF-IDF, per (country, state) partition, plus a character 4-gram name channel and a reverse record → S1 channel | Single rare tokens: 79.5% pair recall at 100/S1. v2 retrieval: [0.9926 at 54.6/S1] |
| Stage 2 target 2–3 candidates/S1, ownership limit m = 1–2 | Target ≥ 99.5% of Stage 1 true pairs kept; record-rank limit m = 8 | Floor is 3.46 matches/S1. The cheap pruner kept 99.73% at 6.7/S1 with m = 8 and 99.35% with m = 3. |
| Features: generic string similarities | Plus sibling-aware groups: out-of-fold log-odds of added/removed name words and of the legal-form pair, house-number relation class, name-frequency counts | 0.964 → 0.980 on the older K = 30 candidate set; ablations −0.0056 (legal pair), −0.0033 (words), −0.0020 (numbers) |
| Graph stage = two-hop support + components | Second GBDT on stage-3 out-of-fold p: owner margin, record rank, cluster house-number consensus, member similarity | 0.9801 → 0.9823 (older set); 0.9840 → 0.9859 (reference example) |
| Decision derived as "if the top candidate is wrong the entity is a singleton" | One owner per record, then the expected-F0.5-optimal set per entity (or tuned t1/t2) | 94.4% of entities have matches; expected-F 0.98585 vs (0.5, 0.73) rule 0.98578 (reference example) |
| Transliteration + phonetic keys | Dictionary learned from aligned train pairs; ITRANS fallback | 94.7% test token coverage |
| France: generic rules + synthetic pairs | Per-country sibling vocabulary without labels; a transfer model with language-agnostic features; a simulator that also makes siblings; label-free checks | The US/India model is uncertain 4× as often on French pairs (0.66 vs 0.15 uncertain pairs/S1) |
| Train size unspecified | Train on as much of the 2.2M S1 as memory allows | +0.001 per doubling [30K → 0.9785, 61K → 0.9799, 123K → 0.9807] |
| — | **End to end with the `reference/` modules** (v2 retrieval → prune at 6.7/S1 → stage 3 → stage 4 → expected-F) | Dev slice, 2 folds: stage 3 [0.9840], stage 4 [**0.9859**] (US 0.9866, India 0.9855); oracle ceiling of the pruned set [0.9966] |

**Projected score:**

- **Dev slice today:** 0.9859 end to end with the reference modules (2 folds, CPU LightGBM, about 123K training S1 per fold; 0.9854–0.9861 over three runs).
- **Full training data and 5 folds:** a further +0.002 to +0.003, so about 0.987–0.988 for US/India.
- **Overall = 0.85 × (US/India) + 0.15 × France.** With US/India at 0.987, the overall passes 0.98 only if France ≥ 0.94.
- **The risk is France.** Leave-one-country-out on the dev slice shows how much a model loses on a country it never saw. With word tables removed:
  - train US → score India: 0.9448, against 0.9790 in-country;
  - train India → score US: 0.9721, against 0.9840 in-country.
- **M9 is where the work goes** (section 7).

## 4. Architecture

```
dataset/*.tsv
  │
  ├─ M1 normalize ── name variants, domains, legal forms, native → English, address tokens,
  │                  house codes, state/region, flags            → work/{split}/records.parquet
  │
  ├─ M2 Stage 1 retrieve (per country × state partition + a no-state pass per country)
  │     A  compound-token TF-IDF, top-30 per S1 (top-5 in the no-state pass)
  │     B  name character 4-gram TF-IDF, top-10 per S1
  │     C  reverse name 4-gram, top-3 S1 per record              → work/{split}/cand_stage1.parquet
  │
  ├─ M3 Stage 2 prune: cheap GBDT on retrieval signals + set overlaps, record-rank ≤ m, score ≥ τ, per-S1 cap
  │                                                               → work/{split}/cand_stage2.parquet
  │                                                               → output/candidate_pairs.tsv (test)
  ├─ M4–M6 Stage 3 pair model: string, number, token, competition + sibling-aware features
  │     model F (full, US/India) and model T (transfer, France / unseen countries)
  │                                                               → work/{split}/p_stage3.parquet
  ├─ M7 Stage 4 graph model: owner margin, ranks, cluster consistency on stage-3 p
  │                                                               → work/{split}/p_stage4.parquet
  └─ M8 Stage 5 decide: one owner per record → expected-F0.5 set per S1 entity
                                                                  → output/matching_results.tsv
```

**Why this scales.**

- Every step is either per record (normalize), per partition (retrieve), or per candidate pair (features, models).
- Retrieval uses an absolute document-frequency cap (default 1,000 per partition) together with a relative one (0.3%). The cost per query therefore stays bounded, and the total cost is linear in the number of records. Partitions run in parallel.
- The same design maps onto Spark: emit tokens, group by partition, run a sparse top-k per partition.
- The methodology document must show the runtime at 25%, 50% and 100% of the data.

**Stage separation (what reviewers check).**

- `candidate_pairs.tsv` is written from Stage 2. Stages 3–5 only ever see those pairs.
- Stage 2 uses only retrieval signals and cheap set comparisons: no rapidfuzz, no transformer, no stage-3 model.

## 5. Repository, environment, commands

### 5.1 Layout

```
MLC/                                   ← working root (this folder)
├── CLAUDE.md  PLAN.md  README.md  Documentation_template.md  ml_challenge_2026.pdf
├── dataset/ (read-only)   utils/validate_submission.py (read-only)
├── reference/                         ← tested prototypes: port, don't edit
├── code/business_entity_resolution/
│   ├── README.md  requirements.txt  pyproject.toml
│   ├── configs/  default.yaml  dev.yaml  tiny.yaml
│   ├── src/ber/
│   │   ├── __main__.py  cli.py  config.py  io.py  log.py
│   │   ├── normalize/  text.py names.py addresses.py native.py states.py
│   │   ├── retrieve/   tokens.py tfidf.py partitions.py
│   │   ├── prune/      cheap.py
│   │   ├── features/   strings.py numbers.py sibling.py vocab.py competition.py assemble.py
│   │   ├── models/     gbdt.py calibrate.py
│   │   ├── graph/      features.py
│   │   ├── decide/     rules.py
│   │   ├── evaluate/   scorer.py metrics.py errors.py
│   │   ├── dev/        slice.py simulate.py
│   │   └── package/    outputs.py zipper.py
│   └── tests/  test_normalize.py test_numbers.py test_scorer.py test_decide.py test_vocab.py test_tiny_pipeline.py
├── work/     (intermediate parquet, git-ignored)
├── output/   matching_results.tsv  candidate_pairs.tsv
└── reports/  progress.md  audit.md  metrics/*.json  errors/*.md  blockers.md
```

`git init` at `MLC/`. Add `dataset/`, `work/`, `output/`, `_claude_transfer/`, `*.parquet` and `*.zip` to `.gitignore`. Commit after every milestone.

### 5.2 Environment

- **Python:** 3.10 or newer.
- **Pinned in `requirements.txt`** (all MIT, BSD or Apache-2.0): `polars`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `rapidfuzz`, `indic-transliteration`, `pyyaml`, `tqdm`, `psutil`, `pytest`.
- **Optional GPU extras (M11 only):** `torch`, `transformers`, `sentence-transformers`, `faiss-cpu` or `faiss-gpu`.
- **Install:** `pip install -e code/business_entity_resolution`. It exposes `python -m ber`.
- **Hash seed:** `cli.py` must make sure `PYTHONHASHSEED=0`. If it is not set, re-run itself through `subprocess` with it set; `os.execv` is unreliable on Windows. Retrieval hashes tokens with `hash()`.
- **Windows:** multiprocessing uses spawn. Worker functions must be top-level and importable, and entry points need `if __name__ == "__main__":`.
- **Memory:**
  - Every heavy step takes `--chunk-size`, and `configs/*.yaml` sets memory knobs.
  - The dev slice runs in 8 GB.
  - Full data needs 16 GB and more with `train_fraction` < 1 (M10).
  - Log peak RSS per step with `psutil`.

### 5.3 CLI

Run every command from `MLC/`: `python -m ber <command> --config code/business_entity_resolution/configs/<dev|default|tiny>.yaml [--split train|test]`.

| Command | Does | Writes |
|---|---|---|
| `ingest` | read TSVs, parse IDs, build `rid`, gt pairs | `work/{split}/raw.parquet`, `work/train/gt_pairs.parquet` |
| `audit` | recompute section 2 numbers | `reports/audit.md` |
| `learn-maps` | native dictionary, state maps, France region map, sibling vocabularies | `work/maps/*.json|parquet` |
| `normalize` | per-record normalization | `work/{split}/records.parquet` |
| `folds` | 5-fold GroupKFold by S1, stratified by country × singleton | `work/train/folds.parquet` |
| `slice` | build the dev slice (dev config only) | `work/{split}/records.parquet` (sliced) |
| `retrieve` | Stage 1 | `work/{split}/cand_stage1.parquet` |
| `prune` | Stage 2 (OOF on train) | `work/{split}/cand_stage2.parquet` (+ `output/candidate_pairs.tsv` on test) |
| `features` | Stage 3 features | `work/{split}/feats3/part-*.parquet` |
| `train3` / `predict3` | Stage 3 models F and T | `work/models/stage3_*`, `work/{split}/p_stage3.parquet` |
| `graph` | Stage 4 features | `work/{split}/feats4.parquet` |
| `train4` / `predict4` | Stage 4 models | `work/models/stage4_*`, `work/{split}/p_stage4.parquet` |
| `decide` | Stage 5 | `work/{split}/matches.parquet` (+ `output/matching_results.tsv` on test) |
| `evaluate` | scores, PC/RR, loss decomposition | `reports/metrics/*.json`, `reports/errors/*.md` |
| `run-all` | every command in order, each in its own subprocess so memory is returned between steps | all of the above |
| `package` | zip for submission | `<team>_submission.zip` |

Each command is idempotent. It skips work when its output is newer than its inputs, unless `--force` is given.

### 5.4 Configs

- `configs/tiny.yaml`: 2,000 S1 sampled from the dev slice with all their records plus a few thousand distractors. Used by `tests/test_tiny_pipeline.py`; must run end to end in under 3 minutes.
- `configs/dev.yaml`: the dev slice (M0) with 2-fold CV for speed. Switch to 5-fold once stable.
- `configs/default.yaml`: full data, 5-fold CV, `train_fraction` configurable.

**Key config fields:**

| Group | Fields |
|---|---|
| Paths | `data_dir` (`dataset`), `work_dir` (`work`), `output_dir` (`output`), `reports_dir` (`reports`); relative to the directory you run from (`MLC/`); `--data-dir` overrides |
| Run | `seed` (42), `n_workers` |
| Retrieval | `k_a` (30), `k_a_nostate` (5), `k_b` (10), `k_c` (3), `df_cap_abs` (1000), `df_cap_frac_a` (0.003), `df_cap_frac_b` (0.002) |
| Pruning | `m` (8), `tau` (0.002), `cap` (15) |
| Features | `chunk_size` (500000) |
| Models | `gbdt` params (M6), `train_fraction` (1.0 dev) |
| Decision | `rule` (expected_f or thresholds), `t1`, `t2` |
| Hardware | `device` (cpu) |

## 6. Data contracts (parquet, polars)

- **`rid`.** Each record's `rid` is an int64: `source × 1_000_000_000 + numeric part of entity_id` (S1-5 → 1_000_000_005). Keep `entity_id` for output. Numeric parts are below 1e9.
- **Candidate and feature tables.** Pair tables use `id1` (S1 rid) and `id2` (S2/S3 rid). On train they carry `y` (1 = true match). Everything is keyed on `(id1, id2)`.
- **Reading TSVs.** Use `pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)`, then `fill_null("")` on the text columns. Names contain quotes, so never let the reader parse quotes.

**`work/{split}/records.parquet`** (one row per record, all three sources):

| Column | Type | Notes |
|---|---|---|
| rid | i64 | see above |
| entity_id | str | original ID |
| source | i8 | 1, 2, 3 |
| country | str | open set |
| name_raw, addr_raw | str | untouched |
| name_variants | list[str] | core names after alias split, legal/honorific/junk removal, native translation; variant 0 = main |
| domains | list[str] | domain/handle strings, compact |
| legal | list[str] | legal-form tokens found (sorted) |
| native, native_miss | i8, i16 | name had non-Latin letters; tokens not in the native dictionary |
| junk_removed | i8 | ID/phone suffix stripped |
| atoks | list[str] | canonical address tokens |
| hcodes | list[str] | house codes with digits |
| first_num | str | first digit group ("" if none) |
| state | str / null | state or region; null → no-state pass |
| empty_addr | i8 | address empty |

**`cand_stage1.parquet`:** `id1, id2, cos_a, rk_a, cos_b, rk_b, cos_c, rk_c, n_channels, nostate` (null means the channel did not return the pair).

**`cand_stage2.parquet`:** `id1, id2, s2` (the cheap score), plus `y` on train.

**`feats3/part-*.parquet`:** `id1, id2, (y), <feature columns float32>`; the feature list is saved in `work/models/stage3_features.json`.

**`p_stage3.parquet` / `p_stage4.parquet`:** `id1, id2, (y), p, fold` (out-of-fold on train; the fold-model average on test).

**`matches.parquet`:** `id1, id2`.

## 7. Milestones

Each milestone lists what to build, how, and an acceptance check. The dev slice is the default for M0–M9; the full data comes in at M10. After each milestone, append a block to `reports/progress.md`:

```
## Mx — <name> — <date>
- commands run: ...
- metrics: ... (compare with the [audit] number)
- runtime / peak RAM: ...
- deviations from PLAN.md and why: ...
```

Then commit.

### M0 — Scaffold, ingest, scorer, audit, folds, dev slice

**Build:**

- The package layout (5.1), `pyproject.toml`, the CLI skeleton, config loading and logging (timestamps, step name, peak RSS).
- `ingest`: read the six TSVs (6), build `rid`, write `raw.parquet` per split, and write `gt_pairs.parquet` (`id1, id2`) by exploding `matched_entity_ids`. Empty lists produce no rows, but the S1 still counts as a singleton.
- `evaluate/scorer.py`: port `reference/score.py` exactly (`macro_f05`, `pair_completeness`, `reduction_ratio`, `oracle_f05`).
- `audit`: recompute section 2 into `reports/audit.md`: sizes, the match-count histogram, the one-owner check, unmatched share, country agreement, empty addresses, native-script share.
- `folds`: 5-fold GroupKFold over S1, stratified by country × (singleton or not), seed 42.
- `slice`: port `reference/dev_slice.py`. It needs a state for every record, so run it after M1's state map. Until then, M0 only builds the S1 side.
- **Environment check.** Run `PYTHONHASHSEED=0 python reference/example_dev_pipeline.py --data dataset --work work/ref_example` once.
  - It runs five steps (prep, retrieve, prune, features, models), each in its own process. A rerun resumes after the last finished step.
  - On 2 cores it takes about 23 min; each step peaks below 4.3 GB, and the work folder takes 0.4 GB.
  - It prints Stage 1 PC 0.9923 at 54.6/S1, Stage 2 PC 0.9895 at 6.7/S1, stage 3 0.9840 and a final macro F0.5 of 0.9859 (US 0.9866, India 0.9855).
  - The ported package must reproduce these on the dev slice (M8). If memory is short, skip the check and rely on the milestone checks.

**Acceptance:**

- [ ] `pytest tests/test_scorer.py` passes: the README example gives 0.7142857, and the singleton and empty cases give 1.0 and 0.
- [ ] `reports/audit.md` reproduces: mean matches/S1 3.46; singleton share 5.58%; one owner 100%; country agreement 100%; S2 unmatched 26.6%; S3 unmatched 25.4%.
- [ ] After M1, the dev slice holds 245,829 ± 1% S1 (US 89,122; India 156,707) and 1,193,728 ± 2% records, with 851,309 ± 1% true pairs.
- [ ] The reference example prints a final macro F0.5 within ±0.002 of 0.9859, or the environment check was skipped with a note in `progress.md`.

### M1 — Normalization and learned maps

**Build:**

- Port `reference/normalize.py` into `normalize/`:
  - `text.basic`
  - `names.parse_name`: alias split, domains and handles, dotted legal forms, legal/honorific/junk-ID stripping, consecutive-duplicate removal
  - `addresses.address_tokens`, `house_codes`, `numbers`, `first_number`
  - `native.learn_native_dict` / `translate_tokens`
- Learn the native dictionary on ALL train true pairs whose record name has non-Latin letters. Save it to `work/maps/native_dict.json`.
- Apply it to `name_variants`: translate native tokens and drop translated legal words.
- **State maps.** Port `reference/states.py`.
  - US/India: learn "address part → state" from train true pairs (record parts labelled with the owner S1's state; count ≥ 20, purity ≥ 0.97). Hash the parts if memory is tight: a string explode over 10M records is about 38M rows and ran out of memory in 7 GB.
  - Apply the same map to test US/India records.
  - France: `learn_france_maps` (S1 regions → parts → second pass over records).
- `normalize` writes `records.parquet` (6) for both splits in chunks of about 150k records.
- **Optional, unmeasured — keep only if M6 CV improves:**
  - OCR un-confusion inside alphabetic name tokens: 0→o, 1→l, 5→s, 8→b, only when the token has at least 2 letters.
  - A landmark field for Indian addresses (text after NEAR, OPP, BEHIND, C/O).

**Acceptance:**

- [ ] The unit tests in Appendix C pass (`tests/test_normalize.py`).
- [ ] The native dictionary has about 1,318 entries. Test native-token coverage ≥ 94% [94.7%]; test names fully covered ≥ 80% [80.4%].
- [ ] State assigned to ≥ 93% of dev-slice records [93.5%], with ≥ 99.9% accuracy on true pairs [99.99%].
- [ ] Normalization of the full train and test runs in chunks without exceeding the memory budget. Log the time.

### M2 — Stage 1 retrieval

**Build:** port `reference/blocking.py` (`compound_tokens`, `name_char_grams`, `hash_tokens`, `topk_tfidf`, `retrieve_partition`).

- **Partitions:** group S1 by (country, state). Index side = the records of that country and state.
- **No-state pass:** the records of a country with `state = null` go against ALL S1 of that country, using channel A with `k_a_nostate = 5` and channels B and C as usual.
- **`exclude` tokens:** words of address parts that map to a state with count ≥ 200 (state names and big-city names). They carry no signal inside a partition.
- **Channels:**
  - A: compound tokens, top `k_a = 30`.
  - B: name 4-grams, top `k_b = 10`.
  - C: reverse name 4-grams, top `k_c = 3` S1 per record.
- **Doc-frequency caps** (on the index side): `min(cap_abs = 1000, max(50, cap_frac × n))`.
- **Output:** the union of channels with their signals and `n_channels`.
- **Parallelism:** run partitions in parallel, each worker loading its own partition. Size `n_workers` so that biggest-partition RAM × workers fits in memory. Maharashtra (about 191K S1 and 0.9M records on train) is the largest.
- **Metrics per run:** PC, candidates per S1, RR, and the oracle F0.5 (the ceiling if the matcher were perfect), overall and per channel. Also the runtime at 25%, 50% and 100% of the dev slice, sampled by S1 and records together.

**Acceptance (dev slice, train):**

- [ ] PC ≥ 0.991 at ≤ 60 candidates/S1 [0.9926 at 54.6 in the audit; 0.9921–0.9923 in reference example runs]. For reference: A@30 alone [0.9879 at 56 with both passes at 30]; A@50 + B@10 + C@3 [0.9945 at 106].
- [ ] Oracle F0.5 of the candidate set ≥ 0.996.
- [ ] Runtime grows roughly linearly from 25% to 100% of the slice.

### M3 — Stage 2 prune → `candidate_pairs`

**Build:** port `reference/cheap_prune.py` (`cheap_pair_features`, `CHEAP_FEATURES`, `select`, `grid`).

- **Model:** a cheap LightGBM (63 leaves, 150 rounds), trained out-of-fold over the M0 folds.
- **Features:**
  - retrieval signals
  - competition features on `cos_a` (`features.competition_features`)
  - set overlaps computed with polars list ops only: house-code intersection, first S1 code among the record's codes, state equality, empty-address flag, name-token Jaccard, address-token Jaccard
- **Not allowed here:** rapidfuzz, transformers, or stage-3 features.
- **Selection:** keep a pair if the record ranks it in its top `m` S1 entities, its score ≥ `tau`, and it is within the S1 entity's top `cap`. Defaults: `m = 8`, `tau = 0.002`, `cap = 15`.
- **Operating point:**
  - Report the PC-vs-size grid (`grid`) in `reports/metrics/prune_grid.json`.
  - Confirm the choice by final F0.5: take the smallest size whose M8 score is within 0.0005 of the best.
- **Test split:** apply the fold-averaged cheap model, then write `output/candidate_pairs.tsv` with every test S1 row present, empty lists allowed.
- **Use the score in Stage 3.** Keep the out-of-fold cheap score `s2` as a Stage 3 feature; it was the top stage-3 feature [55% of gain]. Use the same fold assignment in every stage (standard stacking).

**Measured on the dev slice** (Stage 1 input PC 0.9926 at 54.6/S1):

| m | tau | cap | Stage 1 true pairs kept | PC overall | Candidates / S1 |
|---|---|---|---|---|---|
| 3 | 0.002 | 15 | 99.35% | 0.9861 | 5.9 |
| 6 | 0.002 | 15 | 99.63% | 0.9889 | 6.5 |
| **8** | **0.002** | **15** | **99.73%** | **0.9899** | **6.7** |
| 8 | 0.0005 | 15 | 99.76% | 0.9902 | 8.1 |

The reference example (Stage 1 PC 0.9923) keeps 99.71% at 6.7/S1, a Stage 2 PC of 0.9895. Without the two Jaccard features, m = 6 kept only 99.49% at 7.5/S1. Every 1% of true pairs lost costs about 0.003 of the reachable F0.5.

**Acceptance:**

- [ ] ≥ 99.5% of Stage 1 true pairs kept at ≤ 12 candidates/S1 [99.73% at 6.7].
- [ ] The validator accepts a `candidate_pairs.tsv` written for the dev test slice.

### M4 — Stage 3 base features

**Build:** port `reference/features.py` (`string_features`, `token_features`, `flag_features`, `competition_features`, `idf_table`). Process the Stage 2 pairs in chunks of about 0.5M:

1. Join the S1-side columns (`a_*`) and the record-side columns (`b_*`) onto the chunk.
2. Compute the features and cast them to float32.
3. Write `feats3/part-XXXX.parquet`.

**Feature groups:**

- **Name:** ratio, token-set, token-sort, partial and Jaro-Winkler for record variant 0 and variant 1, and their max; compact-name ratio; domain partial and ratio against the compact S1 name; acronym match; token Jaccard; IDF-weighted coverage; missing and extra token counts. Use `rapidfuzz.process.cpdist(workers=-1)`, not Python loops.
- **Address:** ratio, token-set, partial and token-sort on the token strings; token Jaccard; IDF-weighted coverage in both directions.
- **Numbers:** house-code exact overlap, both have codes, digit-group Jaccard, first S1 number present, conflicting numbers, Levenshtein between numbers.
- **Flags:** state equality, empty address, `#` masking, native script, untranslated-token count, has alias, has domain, source (2 or 3), name lengths, legal-class relation.
- **Retrieval and competition:** all `cand_stage1` signals and the out-of-fold cheap score `s2`. Recompute the competition features on the Stage 2 set using `s2` (`competition_features(pairs, "s2")`): `gap1` (best score of this S1 minus this score), `rrk` (this S1's rank among the record's S1 entities), `n_s1_for_rec`, `rec_best`, `gap2`, `ncand`.
- IDF tables per country come from the records of the split being processed (transductive IDF is fine; no labels involved).

**Acceptance:**

- [ ] Throughput ≥ 20k pairs/s on 2 cores [measured about 22k/s for these groups].
- [ ] Missing values only where they are defined (-1 sentinels).
- [ ] A quick LightGBM on these features reaches ≥ 0.962 on the dev slice [0.964 with the v1-style set].

### M5 — Sibling-aware features (the largest single gain, +0.016)

**Build:** in `features/sibling.py` and `features/vocab.py`:

1. **House-number relation class** `hn_rel`: `number_relation` from `reference/features.py`. Test in this order: exact, first-in, first-in+extra, zero-pad, digit dropped, last digit changed, one digit changed, small delta (≤ 20, same length), other, no record number, no S1 number, neither. Also `hn_mind` (|delta| to the S1's first number), `hn_nextra`, and `b_masked`.
2. **Added and removed name words.** `ext` (words in the record's name not in the S1 name) and `mis` (the reverse), as sorted `|`-joined strings.
3. **Out-of-fold log-odds tables.**
   - For each fold, learn `logodds_table(train_pairs_of_other_folds, "ext")`, the same for `mis`, and `legal_pair_table` (key = the S1 legal forms joined by `|`, then `>`, then the record legal forms, e.g. `limited|private>llp`), on pairs with name token-set ratio ≥ 70.
   - Apply them to the held-out fold to get `ext_lo_sum`, `ext_lo_min`, `mis_lo_sum`, `mis_lo_min` and `lgp_lo`. Never apply a table to the fold it was learned on.
   - For test, learn the tables on all train pairs.
4. **Name-frequency counts:** `s1_name_cnt`, `rec_name_cnt`, `rec_name_s1cnt` (`features.name_counts`).
5. **Language-agnostic vocabulary features** for model T and France:
   - Run `sibling_vocab.discover` per country: train US and India on the train records; France on the test records (unlabeled).
   - Split with `split_vocab(min_count=20, sib_share=0.6, noise_share=0.4)`.
   - Features: `vocab_counts` → `ext_sib_cnt`, `ext_noise_cnt`, `mis_sib_cnt`, plus `legal_cls_rel`.

**Acceptance (dev slice; stage-3 LightGBM with one owner and a 0.7–0.75 threshold):**

- [ ] Macro F0.5 ≥ 0.983 [0.9840–0.9846 end to end with the reference modules; 0.9801 on the older K = 30 candidate set].
- [ ] An ablation table in `reports/metrics/ablation_m5.json` shows that each group helps. The audit numbers below come from the older candidate set:

| Group removed | Audit score |
|---|---|
| none | [0.9801] |
| legal-pair log-odds | [0.9745] |
| word log-odds | [0.9768] |
| number relation | [0.9781] |

- [ ] The vocabularies reproduce section 2.2: US contains group, holdings, partners, westgate…; India contains industries, enterprises, overseas, ventures, exports, infratech, holdings, group; noise includes the, center, services and honorifics.

### M6 — Stage 3 models F and T

**Build:** `models/gbdt.py`.

- **LightGBM binary.** Audit parameters: `learning_rate 0.1, num_leaves 255, min_data_in_leaf 100, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0, max_bin 63`. Early stopping (40 rounds, max 600) on a 5% holdout of the training fold's S1 entities.
- **Out-of-fold over the 5 folds.** Save each fold model and the feature list. Test p = the average of the fold models.
- **Model F** (US, India): all M4 and M5 features.
- **Model T** (France and any unseen country):
  - drops `ext_lo_*`, `mis_lo_*` and `lgp_lo`;
  - keeps the vocabulary counts (siblings, noise, and substitutions from M9) and `legal_cls_rel`;
  - adds per-country percentile copies of continuous features;
  - trained on pooled US + India.
- **Memory:**
  - Load feature columns one at a time into a float32 numpy matrix, since a polars→numpy of the whole table doubles RAM.
  - Build `lgb.Dataset` once and use `.subset()` per fold.
  - If RAM is short, train each fold in its own process, or train on a random `train_fraction` of S1 entities, keeping all their pairs.
- **LOCO check** (leave one country out, the French proxy): train T on US only and score India, then the reverse. For F, learn its word tables from the source country only. Report the macro F0.5 and the uncertain-pair rate (share of pairs with 0.1 < p < 0.9 after one owner) next to the in-country numbers.

**Acceptance:**

- [ ] F: dev-slice macro F0.5 ≥ 0.983 [0.9840–0.9846].
- [ ] T: the in-country score [0.9808] and the LOCO scores [US → India 0.9448; India → US 0.9721] are reported. T's feature set must also include the unsupervised vocabulary counts.
- [ ] Record the LOCO gap in `reports/metrics/loco.json`. M9 works on closing it; do not hold M7 or M8 back for it.

### M7 — Stage 4 graph model

**Build:** port `reference/graph.py` (`graph_features`) on the stage-3 out-of-fold p.

- **Per S1:** rank, max, second best, count > 0.5, sum.
- **Per record:** rank, max, second best, count > 0.5, sum.
- **Owner margin** `g_cmargin`: p minus the record's best OTHER S1. This was the top feature.
- **Members** = the S1's candidates with p ≥ 0.5. For each of the S1's top-12 candidates, compute against the members: max and mean name token-set, max and mean address token-set, the number of members whose first house number equals or differs from the candidate's, and support = max over members of min(p_member, name_sim × address_sim).
- **Consensus house number** over the S1 plus its members; `g_cons_eq` says whether the candidate's number equals it. Ties go to the S1's own number, then to the smaller string, so reruns agree.
- **Model:** a second LightGBM on [stage-3 features + graph features + p1], with the same folds (out-of-fold). Train separate stage-4 heads for F and T, or one model with T's feature set for France.

**Acceptance:**

- [ ] Dev slice ≥ stage 3 + 0.0008 [0.9840 → 0.9859 in the reference example; on the older candidate set 0.9801 → 0.9823].
- [ ] The top features include `g_cmargin` and `p1` [49% and 44% of gain].

### M8 — Stage 5 decision, evaluation, error analysis

**Build:** port `reference/decide.py`.

1. Optionally fit isotonic calibration per fold on the stage-4 out-of-fold p. Keep it only if it helps.
2. `one_owner`: each record goes to its argmax S1.
3. `expected_f05`: for each S1, over its candidates with p > 0.005, keep the k (0…12) that maximises expected F0.5 under independent Bernoulli labels.
4. Compare on CV with `rule_thresholds(t1, t2)`, a grid around (0.5, 0.73), and with a single threshold. Pick the best.

**`evaluate` writes:**

- macro F0.5 overall, per country, and per true-match-count bucket (0, 1, 2, 3, 4+)
- the loss decomposition: missed matches and wrong matches, for singletons, single-match and multi-match entities; the share of loss on entities with a pair lost in blocking
- PC, RR and size after each stage
- the top false positives and false negatives by category (sibling look-alike, empty address, alias only, native script, record of another owner), 30 examples each, in `reports/errors/`

**Audit reference** (older K = 30 candidate set at 0.982; the reference example reaches 0.9859):

| Bucket | Score |
|---|---|
| G = 0 | 0.969 |
| G = 1 | 0.945 |
| G = 2 | 0.980 |
| G = 3 | 0.985 |
| G = 4+ | 0.987–0.988 |

Loss 0.0177, of which:

- missed matches on multi-match entities: 0.0096
- wrong matches on multi-match entities: 0.0026
- missed match on single-match entities: 0.0022
- wrong matches on singletons: 0.0017
- 36% on entities that lost a pair in blocking

**Acceptance:**

- [ ] Dev slice macro F0.5 ≥ 0.985 [0.98585 with expected-F; (0.5, 0.73) rule 0.98578; single threshold 0.7 0.98537].
- [ ] The report is written.

### M9 — France adaptation (15% of the test; where 0.98 is won or lost)

France has no labels. Two measurements set the size of the problem:

- **The US/India model is unsure on French pairs.** Scored on the French slice, it has 0.66 uncertain pairs per S1 (0.1 < p < 0.9), against 0.15 on US/India. French siblings ("Groupe", "Développement", "France", with the house number moved by 1 or 2) get p = 0.7–0.87, and French legal forms swap.
- **Leave-one-country-out (LOCO) on the dev slice** shows what a model loses on a country it never saw. This is model T with the unsupervised vocabulary counts and no label word tables, evaluated with one owner + expected-F:

| Trained on → scored on | LOCO | In-country | Gap |
|---|---|---|---|
| US → India | 0.9448 | 0.9790 | −0.034 |
| India → US | 0.9721 | 0.9840 | −0.012 |

**What drives the US → India gap:**

- False positives rise from 4.6K to 21.8K pairs. They concentrate on `hn_rel = first_in+extra` (12.6K vs 1.4K) and `no_s1_num` (3.7K vs 0.2K).
- Indian siblings keep the first house number and change a flat or unit code. US true matches keep the first number and add codes. So a US-trained model accepts Indian siblings.
- Native-script records add further errors.
- French addresses (`12 bis Rue X`) look like US addresses, so the India → US direction is probably the closer proxy for France. It is not proof.

**Tried on the dev slice, and the result:**

- **Self-training** (pseudo-labels p ≥ 0.9 argmax / p ≤ 0.05, 2-fold on the target): US → India went 0.9425 → 0.9406. Uncertainty halved but accuracy did not improve. Do not rely on pseudo-labels.
- **Per-country percentile copies of continuous features** (rank within country, unsupervised): US → India 0.9425 → 0.9460; India → US 0.9720 → 0.9725. Small but positive, so include them in T.

**Build:**

1. **Normalization.** Confirm that the French rules in `reference/normalize.py` fire:
   - legal forms: SARL, SAS, SASU, EURL, EI, SA, SNC, SCI, Ets / Établissements, including dotted `S.A.S.` and `E.U.R.L.`
   - street types: R./RUE, AV, BD, ALL, CHE, IMP, QU, FG, RTE, PL, PASS
   - `N°` / `Nº` dropped; `bis` / `ter` kept as tokens
   - Add French cases to the unit tests.
2. **Regions.** Use `states.learn_france_maps`: learn part → region from test S1, then departments (Nord, Pas-de-Calais, Gironde, Loire-Atlantique) from records. Retrieval partitions are the 3 regions plus the no-state pass. Never use the city alone as a key: Bordeaux has 43K S1.
3. **Unsupervised vocabulary.**
   - Run `sibling_vocab.discover` on the French test S1 and records. Audit result: siblings holding, distribution, developpement, participations, international, france, groupe [0.95–1.00]; noise fils, services, cie, associes [≤ 0.29].
   - Extend the discovery to **word substitutions**: record name = S1 name with ONE word replaced; count (removed, added) pairs by whether the house numbers are equal or differ. French names are a stem plus one generic word (Club, Amicale, Amis, École, Comité, Union, Jeunes, Sport, Culture). A swapped generic word at a different number is a different entity, not a typo.
   - Add `sub_diff_share` (the diff share of the substituted word pair) as a T feature.
4. **Model T:**
   - trained on pooled US + India;
   - features = model F's features minus the label word tables (`ext_lo_*`, `mis_lo_*`, `lgp_lo`), plus the vocabulary counts (siblings, noise, substitutions), `legal_cls_rel`, and per-country percentile copies of continuous features;
   - stage 3 and stage 4 heads both come in a T version.
   - Score France with T. Report LOCO both ways as the pessimistic bound.
5. **Simulator (M9b) — mandatory.** It is the only labelled signal for France.
   - `dev/simulate.py` turns French S1 records into labelled pairs:
     - positives: noise operations at the Appendix D rates, per source (S2 all caps, abbreviated; S3 title case with full region names and `<NULL>`);
     - hard negatives: sibling operations. Add a French sibling word (≈ 60%), change the legal form (≈ 30%), move the house number (last digit changed ≈ 16%, +1…+20 ≈ 16%), drop the house number or address (≈ 29%). Also substitute the generic word.
   - **Validate the simulator by simulated LOCO first.** Fit it on US only, generate synthetic India from India S1 records (using India's unsupervised vocabulary), train T on US + synthetic India, and score real India.
   - Keep the simulator only if it recovers ≥ 1/3 of the US → India gap (0.9448 → ≥ 0.956).
   - Then generate synthetic France and add it to T's training at ≤ 30% of rows.
6. **Label-free checks on French test predictions** (write them to `reports/metrics/france_checks.json`):
   - predicted matches per S1 within 3.2–3.6 [US/India test 3.27, train 3.35]
   - predicted-empty share within 4.5–7% [US/India test 6.0%]
   - uncertain pairs per S1 ≤ 0.3 [US/India model on France: 0.66; US/India in-country: 0.15–0.18]
   - the share of predicted matches whose record adds a sibling word or has a moved house number stays close to the US/India share
   - read 50 random French decisions. Look only for bugs; never use them as labels.

**Acceptance:**

- [ ] LOCO both ways reported for T.
- [ ] The simulated-LOCO result is reported.
- [ ] All the French label-free checks are reported.
- [ ] French uncertain pairs ≤ 0.3 per S1, or a diagnosis in `reports/blockers.md`.
- [ ] **Score budget:** with US/India at about 0.987, the overall passes 0.98 only if France ≥ 0.94. The LOCO results bracket France roughly between 0.945 (like US → India) and 0.975 (like India → US) before M9 work.

### M10 — Full-scale training and test inference

**Build:** `configs/default.yaml`, then run `python -m ber run-all --config code/business_entity_resolution/configs/default.yaml` from `MLC/`.

**Steps:**

1. Normalize the full train and test (M1).
2. Retrieve and prune the full train. Build features and the 5-fold stage 3 and stage 4 models (F on US + India; T on US + India with the T feature set).
   - **Stage 1 volume:** about 2.2M S1 × 55 ≈ 120M train pairs and about 95M test pairs. Never hold them with features in memory. Write Stage 1 per partition (`cand_stage1/part-*.parquet`).
   - **Competition features and the `select` ranks** need every candidate of an S1 or of a record. Compute them on the narrow table (`id1, id2, score`; 120M rows × 20 bytes ≈ 2.4 GB) with lazy polars, then join them back per partition file.
   - **Cheap pruner:** train each fold's model on a sample of the other folds' S1 (for example 300K S1), then score every pair partition by partition.
   - **Stage 3:** use `train_fraction` if RAM is short. Expect about 2.2M S1 × 6.7 pairs ≈ 15M pairs, which is about 5.7 GB of float32 at 95 features. The learning curve says 1M S1 is already close to the full gain.
3. On the full test:
   - retrieve and prune, then write `output/candidate_pairs.tsv`;
   - build features;
   - stage 3 (F for US/India, T for France; fold-model average), graph, stage 4;
   - decide, then write `output/matching_results.tsv`.
4. Run the validator. Also run it with `--check-ids` if RAM allows.

**Acceptance:**

- [ ] 5-fold full-train CV (US + India) ≥ 0.985 [projected 0.987–0.988].
- [ ] Validator PASS.
- [ ] Every test S1 is in both files, and matches ⊆ candidates.
- [ ] Per-country test structure: 3.2–3.6 matches per S1 and 4.5–7% empty for US, India and France.
- [ ] Runtime and peak RAM per stage are logged.

### M11 — Optional GPU components (only with a GPU; keep only if CV improves)

**Bi-encoder channel D.**

- Model: `intfloat/multilingual-e5-base` (check that the card says MIT, and record the parameter count).
- Input: `name: <variant 0> | address: <atoks joined>`.
- Training: fine-tune with in-batch negatives plus mined hard negatives. Include the M5 siblings: a candidate with a sibling word or a moved house number and y = 0.
- Search: FAISS per partition, top-10.
- Keep it only if Stage 1 PC improves at equal candidates per S1.

**Cross-encoder feature.**

- Model: `xlm-roberta-base` or `microsoft/mdeberta-v3-base` (check the MIT licence on the card).
- Input: pairs serialised as `[COL] name [VAL] … [COL] address [VAL] …`, with house codes and legal forms wrapped in marker tokens.
- Training: out-of-fold on the Stage 2 pairs of the dev slice, then full train. Average both input orders at inference.
- Use it as one extra stage-3 feature. Keep it only if dev CV gains ≥ 0.001.

**LLM select:** lowest priority. The remaining errors are mostly ambiguous by construction: an empty-address copy of the name, an alias at a shared address, or a sibling that only moves the house number by one.

### M12 — Iterate on errors (time-boxed)

- Use `reports/errors/` to pick the largest loss bucket.
- Change one thing at a time. Keep a change only if dev CV F0.5 rises by ≥ 0.0005, or if it cuts candidates at equal F0.5.
- Log every attempt in `reports/metrics/experiments.jsonl` (config diff, score, runtime).
- Stop when three attempts in a row fail, or at the deadline.

**Candidate ideas, in expected-value order:**

- Typo-tolerant name keys (deletion neighbourhoods) for empty-address records.
- Per-source models or per-source thresholds (S2 vs S3).
- OCR un-confusion.
- A calibration check per country.
- A second graph iteration (stage 4 → stage 4b on the stage-4 p).

### M13 — Package and document

**Build:**

- **`code/business_entity_resolution/README.md`:**
  - setup;
  - one command to regenerate both outputs from the challenge data (`python -m ber run-all --config code/business_entity_resolution/configs/default.yaml --data-dir <path to dataset>`);
  - the expected runtime and RAM;
  - where the outputs land.
- **`requirements.txt`:** pinned exact versions; record the Python version.
- **`Documentation_template.md`, filled from the reports:**
  - Executive summary.
  - Problem analysis: section 2 of this plan with the measured numbers.
  - Solution strategy and core innovation: sibling-aware features and one-owner graph reasoning.
  - Candidate generation: keys and channels; PC, RR and size after Stage 1 and after Stage 2; the PC-vs-size grid; runtime at 25/50/100%; the complexity argument.
  - Matching model: feature table, LightGBM settings, stage 4, the decision rule and thresholds.
  - Results and error analysis: CV by country and by bucket, the loss decomposition, typical false positives and false negatives.
  - France: normalization, unsupervised vocabulary, model T, LOCO, label-free checks.
  - Every hand-written list, in full, as an appendix.
  - Model licences and parameter counts.
- **`package/zipper.py`:** builds `<team>_submission.zip` with `output/`, `code/business_entity_resolution/` (no `work/` and no data) and `Documentation_template.md`.
- **Clean rebuild:** in a fresh virtual environment, `pip install -r requirements.txt` then `run-all` must reproduce both TSVs byte-for-byte (seeds, `PYTHONHASHSEED=0`, sorted outputs).

**Acceptance:**

- [ ] The zip builds.
- [ ] The validator passes on the zipped outputs.
- [ ] A clean rebuild matches.
- [ ] Every section of the documentation template is filled.

## 8. Targets at a glance

| Milestone | Metric (dev slice unless noted) | Target | Audit |
|---|---|---|---|
| M0 | audit numbers, scorer tests | exact | 3.46 matches/S1, 5.58% singletons, 100% one owner |
| M1 | native-token coverage (test); state assignment | ≥ 94%; ≥ 93% at ≥ 99.9% accuracy | 94.7%; 93.5% at 99.99% |
| M2 | Stage 1 PC, candidates/S1 | ≥ 0.991 at ≤ 60 | 0.9921–0.9926 at 54.6 |
| M3 | Stage 1 true pairs kept, candidates/S1 | ≥ 99.5% at ≤ 12 | 99.73% at 6.7 (m = 8) |
| M4 | quick LightGBM on base features | ≥ 0.962 | 0.964 |
| M5 | stage-3 model F with sibling features | ≥ 0.983 | 0.9840–0.9846 |
| M6 | model F; model T in-country and LOCO | ≥ 0.983; report | F 0.9840–0.9846; T 0.9808; LOCO 0.9448 (US → India), 0.9721 (India → US) |
| M7 | stage-4 gain | ≥ +0.0008 | +0.0018 (0.9859) |
| M8 | macro F0.5 after the decision rule | ≥ 0.985 | 0.98585 |
| M9 | French uncertain pairs/S1; simulated-LOCO gain | ≤ 0.3; ≥ 1/3 of the gap | 0.66 before M9; LOCO 0.9448 / 0.9721 |
| M10 | full-train 5-fold CV (US + India); validator | ≥ 0.985; PASS | projected 0.987–0.988 |

## 9. Engineering rules (learned the hard way during the audit)

**Memory:**

- Never explode tens of millions of string rows in polars. Exploding the address parts of 10M records took about 38M rows and ran out of memory in 7 GB.
- Hash tokens to int64, and process pairs in chunks of 0.5–1M.
- Write intermediate parquet, and use `pl.scan_parquet(...).join(...).sink_parquet(...)` for big joins.
- Never hold every record's token sets in Python at once. Stream them into `hash_tokens()`.
- Semi-join a big table to the keys you need before a wide join. A left join of 1.6M pairs against a 26M-row candidate table ran out of memory; the same join done per partition with a semi-join peaked at 1.1 GB.
- Iterate polars list columns through `.to_list()`. Iterating a List column yields Series objects, which are slow and raise on truthiness checks.
- Run each pipeline step in its own process and hand over parquet. The whole dev chain in one process ran out of memory at Stage 2 in 7 GB; as five separate steps, each peaks below 4.3 GB.

**Retrieval:**

- Use sparse top-k by chunks of 2,000 query rows: `lexsort`, then rank within the row.
- Cap document frequency by an absolute AND a relative limit.
- Put the partition key (country, state) first.

**Features:**

- `rapidfuzz.process.cpdist(workers=-1)` handles aligned lists. Python loops are fine for set logic, at about 50k pairs/s.

**LightGBM:**

- Load columns one at a time into a float32 matrix, then build `Dataset(..., params={'max_bin': 63}).construct()` once and `subset()` it per fold.
- Predict in chunks of 1M rows.
- If memory is tight, run folds in separate processes.

**Determinism:**

- `PYTHONHASHSEED=0`, seed 42 everywhere, and sorted outputs.
- Polars `rank("ordinal")` breaks ties by row order, so sort before ranking wherever the order could differ.

**Leakage:**

- Every learned table or model used as a feature for a train pair must come from other folds. That covers the log-odds tables, the stage-3 p used by stage 4, and the stage-2 pruner scores.
- Use one fold assignment (`work/train/folds.parquet`) for every stage.
- Test uses tables and models fit on all of train, plus unlabeled test statistics (IDF, vocabularies, region maps).

**Rules compliance:**

- No network calls anywhere in `src/`.
- Model weights (M11 only) are pinned by revision, and their licence and parameter count are recorded.

## 10. Risks and mitigations

| Risk | Early signal | Mitigation |
|---|---|---|
| France scores far below US/India | French uncertain pairs > 0.3/S1; LOCO gap [−0.034 / −0.012] | M9: region maps, unsupervised sibling and substitution vocabulary, model T on pooled US + India with percentile features, simulator validated by simulated LOCO. Self-training did not help. |
| True pairs lost before Stage 3 | PC after Stage 2 < 0.985 | Raise m and cap (each +1% PC ≈ +0.003 ceiling); add typo-tolerant name keys |
| Candidate file looks like gaming | Stage 2 uses heavy features | Keep Stage 2 cheap; document the stage split and the PC/RR/size grid |
| Siblings accepted as matches | Wrong matches on singletons > 0.002 of loss | Check that the M5 tables are out-of-fold and present; add sibling vocabulary counts to F too |
| Out of memory on full data | Peak RSS near RAM | `train_fraction`, chunk sizes, one process per fold |
| Thresholds overfit | Public LB diverges from CV | Tune on CV only; few uploads; the private LB decides |
| Leakage inflates CV | CV far above LB | Check every learned feature is out-of-fold (section 9) |
| Non-reproducible outputs | Clean rebuild differs | Seeds, `PYTHONHASHSEED=0`, sorted writes, pinned versions |
| Rules breach | Any network call or non-MIT/Apache model | grep for `requests`/`urllib` in `src/`; licence table in the docs |

## Appendix A — `reference/` modules (tested; port them, don't edit them)

| File | What it gives you | Validated on the audit data |
|---|---|---|
| `normalize.py` | `basic`, `parse_name`, `translate_tokens`, `learn_native_dict`, `address_tokens`, `house_codes`, `numbers`, `first_number`, legal forms and classes (US/India/France), honorifics, street canon (US + France) | 1,318-entry native dictionary; slice normalization in about 3 min on 2 cores |
| `states.py` | S1 state parsing (US codes, Indian states, French regions); learn and apply part → state maps; France two-pass region map | 93.5% of slice records assigned, 99.99% correct |
| `blocking.py` | compound tokens, name 4-grams, streaming token hashing, sparse top-k TF-IDF, `retrieve_partition` (channels A/B/C) | PC 0.9926 at 54.6/S1 (A@30 by state + A@5 no-state + B@10 + C@3) |
| `cheap_prune.py` | Stage 2 cheap features (`cheap_pair_features`), `select`, `grid` | 99.73% of Stage 1 true pairs kept at 6.7/S1 (m = 8) |
| `features.py` | string, token, number, flag and competition features; `number_relation`; `name_diff`; legal-pair keys; out-of-fold log-odds tables; `vocab_counts`; `name_counts`; `legal_class_relation` | stage 3 F 0.9840–0.9846 end to end (0.9801 on the older candidate set) |
| `sibling_vocab.py` | unsupervised sibling/noise word discovery per country, `split_vocab` | recovers the US/India sibling lists; French list from test |
| `graph.py` | stage-4 graph features | 0.9840 → 0.9859 end to end |
| `decide.py` | `one_owner`, `rule_thresholds`, `expected_f05`, `per_rank_thresholds` | 0.98585 (expected-F) / 0.98578 (rule) end to end |
| `score.py` | official macro F0.5, PC, RR, oracle F0.5 | README example 0.7142857 |
| `dev_slice.py` | dev slice builder | 245,829 S1 / 1,193,728 records (1,193,779–1,194,186 in reruns) |
| `test_examples.json` | expected outputs for names, addresses, number relations and thresholds, generated from these modules | use in `tests/test_normalize.py` and `tests/test_numbers.py` |
| `example_dev_pipeline.py` | ONE runnable script wiring every module on the dev slice, from the raw TSVs to macro F0.5 | see M0; `PYTHONHASHSEED=0 python reference/example_dev_pipeline.py --data dataset --work work/ref_example` |

## Appendix B — Vocabularies (hand-written lists; copy into the methodology document)

**Legal forms, US and India:**

```
inc incorporated llc ltd limited pvt private corp corporation co company lp llp lllp pllc pc plc pa pty public gmbh ag bv nv ltda
```

**Legal forms, France:**

```
sarl sas sasu eurl ei sa snc sci selarl scop gie scm earl gaec ets etablissements etablissement
```

**Legal classes.** These map forms to comparable classes so "legal form changed" carries over across countries:

- LLC: llc, pllc, sarl, eurl, selarl, gmbh, bv
- CORP: inc, incorporated, corp, corporation, sas, sasu, ag, nv
- LTD: ltd, limited, ltda
- PVT: pvt, private, pty
- PUBLIC: plc, public, sa
- PARTNERSHIP: lp, llp, lllp, snc
- PROF: pc, pa, scm
- CO: co, company
- SOLE: ei
- PROPERTY: sci
- COOP: scop
- GROUP: gie
- FARM: earl, gaec
- ESTAB: ets, etablissements

**Other token lists:**

| List | Tokens |
|---|---|
| Honorifics (removed from names) | shri sri smt mr mrs ms dr kumari messrs, plus the `M/s` prefix |
| Null tokens (removed from addresses) | null, n/a, na, none, nil, nan, unknown, plus `<NULL>` after punctuation removal |
| Street canon, US | street/str/saint/st → st; road → rd; avenue/av → ave; drive → dr; lane → ln; court → ct; boulevard/bd → blvd; place → pl; highway → hwy; parkway → pkwy; circle → cir; trail → trl; terrace → ter; square → sq; mount → mt; directions → n s e w ne nw se sw; route → rte; suite → ste; apartment → apt; building → bldg; floor/flr → fl; number/nos → no |
| Street canon, France | rue/r → rue; allee → all; chemin/chem → che; impasse → imp; quai → qu; faubourg → fg; residence → res; passage → pass; lotissement → lot; cours → crs; `N°` and `Nº` dropped |
| Ordinals | first…twelfth, premier, premiere → digits; 1st/2nd/3rd/4th/1er/2eme → digits |
| Generic address words (not retrieval tokens) | st rd ave dr ln ct blvd pl hwy pkwy cir trl ter sq mt n s e w ne nw se sw rte way pt ste apt bldg fl unit no h hno plot shop flat door house near opp road nagar colony floor sector village post dist tq taluk district tehsil city rue all che imp qu fg res pass lot crs de du des la le les bis |

**Sibling and noise words (measured; regenerate with `sibling_vocab.py`):**

| Country | Sibling words | Noise words |
|---|---|---|
| US | group holdings partners westgate downtown summit valley east west north south uptown southside northside harbor riverside midtown metro central greater coastal eastgate highland lakeside | the center services service com lnc trust association district society commission federation foundation authority council board |
| India | industries enterprises overseas ventures exports infratech holdings group (+ business-line words such as steel, foods, traders at 0.7–0.86) | dr mr shri smt sri center services service partners the |
| France | holding distribution developpement participations international france groupe | fils services cie associes, typo'd legal forms (5arl, 5as) |

## Appendix C — Unit tests

`reference/test_examples.json` holds 29 name cases, 13 address cases, 15 number-relation cases and the per-rank thresholds, each with its expected output. Load it in `tests/test_normalize.py` and `tests/test_numbers.py` and assert equality. Examples:

| Input | Expected |
|---|---|
| `Nextavo Co doing business as Continental Reliable Sciences, LLC` | variants `["nextavo", "continental reliable sciences"]`, legal `["co", "llc"]` |
| `Streich-LLC Services \| www.streichll.com` | variants `["streich services"]`, domains `["streichll"]` |
| `Sreebalajiventurescom` | domains `["sreebalajiventures"]` |
| `Liberty Nétwork Inc - 6233957374` | variants `["liberty network"]`, `junk_removed = 1` |
| `E.U.R.L. Lamorlaye Boutons Amis` | variants `["lamorlaye boutons amis"]`, legal `["eurl"]` |
| `Smt Ace Builedrs Private Limited` | variants `["ace builedrs"]` |
| address `N° 95 BOULEVARD DE L'EGALITE, CALAIS` | tokens `["95", "blvd", "de", "legalite", "calais"]` |
| address `0817 CHOCTAW ST, BROKEN BOW, OK` | codes `["0817"]`, numbers `["817"]` |
| numbers `["1507"]` vs `["756", "1508"]` | `one_digit_changed_last` |
| numbers `["3171"]` vs `["317"]` | `digit_dropped` |
| numbers `["e-81"]` vs `["e-081"]` | `zero_pad` |
| numbers `["4505"]` vs `["4512-b"]` | `small_delta` |
| per-rank thresholds | 0.7273, 0.7586, 0.7711, 0.7778, 0.782 |

Scorer: the README example gives 0.7142857. For three entities (a singleton predicted empty, a matched entity predicted empty, a singleton predicted non-empty), the mean is 1/3.

## Appendix D — Measured rates (for the simulator and the methodology document)

**Noise operations on true matches** (300k sampled train pairs):

| Operation | India S2 | India S3 | US S2 | US S3 |
|---|---|---|---|---|
| alias pattern (DBA / FKA / `\|` / t/a) | 0.3% | 3.0% | 0.4% | 4.7% |
| domain or handle instead of the name | 5.0% | 5.2% | 6.6% | 6.2% |
| ID or phone suffix in the name | 0.8% | 0.9% | 1.1% | 1.0% |
| native-script name | 23.3% | 13.0% | 0% | 0% |
| acronym name | 0.0% | 0.5% | 0.0% | 0.1% |
| name in all caps / all lowercase | 16.2% / 5.4% | 2.9% / 6.0% | 23.4% / 8.1% | 3.2% / 8.0% |
| OCR-digit token in the name (0/1/5/8) | 2.2% | 2.5% | 3.0% | 3.0% |
| duplicated consecutive token | 2.2% | 2.3% | 2.8% | 2.6% |
| accent added to a Latin letter | 5.0% | 6.0% | 7.4% | 7.5% |
| empty address | 4.0% | 4.0% | 4.9% | 4.6% |
| NULL / N/A placeholder in the address | 2.9% | 2.6% | 3.7% | 3.7% |
| masked digits (`#`) | 9.8% | 9.0% | 4.9% | 4.9% |
| address in all caps | 24.6% | 0% | 93.3% | 0% |

**House-number relation, true matches vs siblings** (look-alike pairs, name token-set ≥ 85, address token-set ≥ 70 or empty):

| Relation | Matches | Siblings |
|---|---|---|
| exact_all | 62.2% | 0.8% |
| first_in+extra | 13.5% | 20.9% |
| no_rec_num | 6.9% | 28.9% |
| other | 4.6% | 13.2% |
| first_in | 3.2% | 0.3% |
| digit_dropped | 2.8% | 1.3% |
| zero_pad | 2.6% | 0.4% |
| no_s1_num | 2.4% | 2.5% |
| one_digit_changed_last | 1.2% | 15.9% |
| one_digit_changed | 0.4% | 0.2% |
| small_delta | 0.3% | 15.8% |

**Name and legal-form changes:**

- No added name word: 77.5% of matches, 37.4% of siblings.
- Legal form differs: 15.3% of matches, 31.5% of siblings.
- Record has no legal form while the S1 has one: 23.1% of matches, 19.1% of siblings.

## Appendix E — Decision math

**Adding one more candidate.** Suppose the k chosen candidates are correct, and the next candidate is correct with probability q. If it is a match, adding it lifts F0.5 by $G_k$; if not, adding it costs $L_k$. Adding it raises expected F0.5 only when q exceeds the break-even value:

$$q^{*}_{k} = \frac{L_k}{G_k + L_k}, \qquad G_k = \frac{0.25}{1.25k + 0.25}, \qquad L_k = \frac{1}{1.25k + 1}$$

| k | Break-even q |
|---|---|
| 1 | 0.727 |
| 2 | 0.759 |
| 3 | 0.771 |
| 4 | 0.778 |
| 5 | 0.782 |

**The first match.** Leaving an entity empty scores only when the entity is a true singleton, and just 5.6% of entities are. So the break-even for the first match is well below 0.5 when other evidence says the entity has matches. `expected_f05` handles both cases exactly under the independence assumption.

**Expected-F0.5 set.** `expected_f05` sorts an entity's candidates by p and picks the k (0…12) with the highest expected score, treating labels as independent Bernoulli(p). T is the number of true matches among the top k and R the number among the other n − k; both are Poisson-binomial:

$$\mathbb{E}\left[F_{0.5}(k)\right] = \sum_{t=0}^{k} \sum_{r=0}^{n-k} \Pr(T = t)\,\Pr(R = r)\,\frac{1.25\,t}{0.25\,(t + r) + k}$$

For k = 0 the expected score is the probability that no candidate is a match.

## Appendix F — Prompts for Claude Code

Open Claude Code in this folder (`MLC/`), then paste one of these.

**Start (builds everything, milestone by milestone):**

```
Read CLAUDE.md and PLAN.md in this folder, then build the entity-resolution pipeline they describe
in code/business_entity_resolution/. Work milestone by milestone, starting at M0. Port the tested
modules in reference/ instead of rewriting them. After each milestone, run its acceptance check,
append the results to reports/progress.md next to the audit numbers, and commit. Use the dev slice
(configs/dev.yaml) until M10. If an acceptance check fails twice, stop and write the diagnosis to
reports/blockers.md.
```

**Resume after a break or a usage limit:**

```
Continue building the pipeline in PLAN.md. Read reports/progress.md and git log to find the last
completed milestone, re-run its acceptance check, then continue with the next milestone. Same rules
as before.
```

**One milestone only:**

```
Do milestone M5 from PLAN.md only (sibling-aware features), including its ablation table, then stop
and summarise the results.
```

**Final submission:**

```
Run M10 and M13 from PLAN.md: full-data training and test inference, the validator, the submission
zip and the filled Documentation_template.md. Report the CV scores per country and the France checks.
```
