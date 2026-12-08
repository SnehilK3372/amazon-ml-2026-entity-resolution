# Progress

Machine: Windows 11, 12 logical cores, 23.4 GB RAM (about 8 GB free while working), Python 3.12.4, polars 1.44.2, LightGBM 4.7.0.
Peak RSS is the Windows peak working set (`psutil` `peak_wset`).

## M0 — Scaffold, ingest, scorer, audit, folds, dev slice — 2026-09-26
- commands run:
  - `pip install -e code/business_entity_resolution`; `pytest code/business_entity_resolution/tests -q`
  - `python -m ber ingest|audit --config code/business_entity_resolution/configs/dev.yaml`
  - environment check: `PYTHONHASHSEED=0 python reference/example_dev_pipeline.py --data dataset --work work/ref_example`
- metrics:
  - scorer tests pass: README example 0.7142857; singleton/empty/non-empty-singleton mean 1/3 [exact].
  - `reports/audit.md` reproduces section 2: train 2,206,821 / 5,034,616 / 5,285,603; test 1,732,544 / 4,887,273 / 5,082,316; mean matches/S1 3.461 [3.46], max 11 [11]; histogram 5.6/5.4/17.0/24.1/21.9/14.6/7.5/4.0% [same]; singletons 5.58% [5.58%]; one owner 100% of 7,638,365 [100%]; S2 unmatched 26.64% [26.6%]; S3 unmatched 25.37% [25.4%]; country agreement 100% [100%]; empty address 3.34% train / 2.66% test [3.3% / 2.7%]; India native names S2 23.5% / S3 13.2% [23% / 12%, over all records].
  - dev slice sizes: see M1 (needs the state map).
  - reference example: Stage 1 PC 0.9923 at 54.6/S1 [0.9923 at 54.6]; Stage 2 PC 0.9895 at 6.71/S1 [0.9895 at 6.7]; oracle 0.99663 [0.9966]; stage 3 0.98387 [0.9840]; final 0.98537 (US 0.98655, India 0.9847) [0.9859 ± 0.002: pass].
- runtime / peak RAM: ingest 20 s, 4.7 GB (both splits); audit 5 s, 1.9 GB; reference example 21 min on 12 cores, steps peak 3.9–5.0 GB (documented below 4.3 GB on Linux `ru_maxrss`; the Windows working set is larger).
- deviations from PLAN.md and why:
  - `shared_dir` (`work/shared/`) holds everything that does not depend on the slice (raw tables, ground truth, maps, per-record states), so the dev and full configs share one ingest; the disk has 14 GB free.
  - The dev config writes its outputs to `work/dev/output/`, so dev runs never overwrite `output/`.
  - `folds` runs over the S1 of the config's `records.parquet` (the slice on dev), so it runs after `normalize`.
  - `configs/tiny.yaml` and `tests/test_tiny_pipeline.py` are not built yet: no M0–M3 acceptance check needs them.

## M1 — Normalization and learned maps — 2026-09-26
- commands run: `python -m ber learn-maps|slice|normalize|folds --config code/business_entity_resolution/configs/dev.yaml [--split train|test]`; full-data check: `python -m ber normalize --config code/business_entity_resolution/configs/default.yaml --split train|test`; `pytest code/business_entity_resolution/tests -q` (60 pass).
- metrics:
  - unit tests: every Appendix C name (29) and address (13) case, French legal forms and street types, the native dictionary and `s1_state`; the ports agree with `reference/` on 5,000 dev-slice records (names, addresses, states, tokens) and on a real 1,500-S1 partition (`retrieve_partition`, competition features, cheap features, `select`).
  - native dictionary 1,318 entries [about 1,318]; test native-token coverage 94.67% [94.7%]; test native names fully covered 80.41% [80.4%].
  - states: 95.18% of all train records [0.9518 in the reference example], 99.91% correct on all train true pairs; test records with a state: US 94.8%, India 97.2%, France 97.0% (France via the two-pass region map, 487 parts).
  - dev slice: 245,829 S1 (US 89,122; India 156,707) [245,829: exact]; 1,194,186 records [1,193,728 ± 2%; the reference example gives 1,194,186]; 851,309 true pairs [exact]; state on 93.30% of slice records [93.5%] with 99.95% accuracy on true pairs [≥ 99.9%; audit 99.99%].
  - test slice: 187,437 S1 [187,437], 1,098,359 records [1,097,576]. It has no France (the dev states are US and Indian).
  - folds: 2 folds on dev, stratified by country × singleton (e.g. India matched 73,951 / 73,950).
- runtime / peak RAM: learn-maps 89 s, 3.8 GB; slice 5 s, 2.4–3.2 GB; dev normalize 79 s (train, 1.44M rows) and 59 s (test), 2.5 GB; full normalize 373 s (train, 12.5M rows, 4.6 GB) and 345 s (test, 11.7M rows, 4.1 GB), 6 spawn workers of 150k-row chunks (the peaks are the main process; each worker adds a few hundred MB).
- deviations from PLAN.md and why:
  - `slice` runs before `normalize`: the slice needs only states, and normalization is per record, so the dev `records.parquet` is the same without normalizing the full data first. `learn-maps` therefore also writes the state of every record (`work/shared/{split}/states.parquet`).
  - Native-dictionary pairs are sorted by (id1, id2) before counting, so `Counter` ties never depend on join order (same 1,318 entries as the reference).
  - Non-Latin detection in polars uses the regex `[\p{L}&&[^\x{0}-\x{24F}]]`; a test checks it equals `is_nonlatin`.
  - `exclude.json` is keyed by country: `default` (US/India, learned from train exactly as in the reference) and `France` (words of region-map parts with count ≥ 200, 34 words).
  - Test US/India records use the train part map; countries not in train get `learn_france_maps` on their own test S1 and records.
  - The optional OCR un-confusion and Indian landmark field are not built (optional; M6 would have to show a gain).

## M2 — Stage 1 retrieval — 2026-09-26
- commands run: `python -m ber retrieve --config code/business_entity_resolution/configs/dev.yaml --split train|test`; scaling: the same with `--frac 0.25` and `--frac 0.5` (a hash sample of S1 with the records they own, plus the same fraction of the other records); a fixed-cap diagnostic on the Delhi partition (`reports/metrics/dev_retrieve_scaling_fixed_cap_delhi.json`).
- metrics (dev train; `reports/metrics/dev_stage1.json`):
  - PC 0.99232 at 54.6 candidates/S1 [0.9926 at 54.6 in the audit; 0.9923 in the reference example]: pass (≥ 0.991 at ≤ 60).
  - oracle F0.5 0.99748: pass (≥ 0.996). RR 0.99995.
  - by country: US PC 0.99381 at 53.8/S1, India 0.99146 at 55.0/S1.
  - by channel: A 0.98574 at 34.8/S1; B 0.70886 at 19.6/S1; C 0.75392 at 14.3/S1; the no-state pass holds 13.2/S1 (PC 0.040).
  - the port gives exactly the reference's `retrieve_partition` output on a real partition (test).
  - test slice: 10.6M pairs, 56.6/S1.
- runtime / peak RAM: train 303 s wall (9 partitions, 6 spawn workers), main process 4.6 GB, workers 0.6–1.7 GB each (Delhi is the largest). The reference runs the same partitions one by one in 394 s.
- **runtime scaling: not met as written** (rows: fraction of the slice → wall s / sum of partition s / sum without Delhi):
  - 25%: 34.2 / 65.7 / 34.5
  - 50%: 109.3 / 185.3 / 80.3
  - 100%: 287.0 / 466.4 / 184.1
  - Growth from 25% to 100% is 8.4× in wall time and 7.1× in summed CPU for 4× the data. Diagnosis: the df cap is `min(1000, max(50, frac × n))`, and on the slice the relative term binds (Delhi's channel A cap is 412, 826 and 1,000 at 25/50/100%), so per-query cost grows with partition size. With the cap held at 1,000 at every size, Delhi takes 104.5 / 252.3 / 483.5 s (4.6×; the last doubling 1.92×), i.e. cost is linear once the absolute cap binds, which is what the scaling argument claims. Most full-data partitions are above 333K records (A) and 500K (B), where it binds. The retrieval code (and so recall) is not changed.
  - Open risk for M10: the test Delhi partition took 1,151 s against 282 s for train Delhi, although per-query work is the same (A 2,350 vs 2,275 capped-df tokens per query, B 1,409 vs 1,433, C 348 vs 363). The data does not explain it. Suspect the environment: the project is in a OneDrive-synced folder and OneDrive is running while `work/` holds GBs of parquet. Re-time before M10.
- deviations from PLAN.md and why:
  - `retrieve_partition` exposes the two relative df caps as parameters (config `df_cap_frac_a`, `df_cap_frac_b`), with the reference's defaults.
  - S1 and records are sorted by rid inside each partition, so ties in top-k never depend on file order.
  - A running `retrieve` and a second heavy process on the same machine ran out of memory once (a worker `MemoryError`); a rerun alone succeeded. `n_workers = 6` fits the dev slice with about 8 GB free.

## M3 — Stage 2 prune → candidate_pairs — 2026-09-26
- commands run: `python -m ber prune --config code/business_entity_resolution/configs/dev.yaml --split train|test`; `python utils/validate_submission.py --matching <all-empty placeholder> --candidate work/dev/output/candidate_pairs.tsv --test-dir work/dev/test/tsv --check-ids`.
- metrics (dev train, 2-fold out-of-fold; `reports/metrics/dev_stage2.json`, `dev_prune_grid.json`):
  - m = 8, tau = 0.002, cap = 15: 99.717% of Stage 1 true pairs kept at 6.69 candidates/S1 [99.73% at 6.7]: pass (≥ 99.5% at ≤ 12). PC 0.9895 [0.9899 audit; 0.9895 reference example]; oracle F0.5 0.99661 [0.99663 reference]; RR 0.9999944.
  - grid (kept of Stage 1 true pairs, per S1): m=3 99.25% at 5.88 [99.35% at 5.9]; m=4 99.40% at 6.15 [99.47% at 6.1]; m=6 99.60% at 6.48 [99.63% at 6.5]; m=8 99.72% at 6.69 [99.73% at 6.7]; m=8, tau=0.0005 99.75% at 8.15 [99.76% at 8.1].
  - test slice: fold-averaged cheap model, 1,445,770 candidates, 7.71/S1 (test has 5.9 records per S1 against 4.9 on train); 187,437 rows, 16 empty.
  - validator: PASS on the dev test slice (all 187,437 S1 present, IDs checked with `--check-ids`).
  - The operating point is to be confirmed by the M8 final F0.5 (smallest size within 0.0005 of the best).
- runtime / peak RAM: train 177 s, 5.3 GB (2 folds × 150 rounds on 13.4M pairs); test 77 s, 3.6 GB.
- deviations from PLAN.md and why:
  - Following the CLAUDE.md LightGBM rules, the pruner builds one `Dataset(max_bin=63)` and trains each fold on `.subset()` (the reference built a default-bin Dataset per fold). Kept pairs match the reference (99.72% vs 99.71–99.73%).
  - LightGBM runs with `deterministic=True, force_row_wise=True` so reruns are byte-identical.
  - `cand_stage2.parquet` carries `y` and `fold` on train and the Stage 1 signals next to `s2`, so Stage 3 needs no join back to Stage 1. The Stage-2 competition features on `s2` are left to M4, where PLAN.md puts them.
  - Dev outputs go to `work/dev/output/`; the validator gets a sliced test dir (`work/dev/test/tsv/`) and an all-empty matching file, since there is no matcher yet.

## M4 — Stage 3 base features — 2026-09-26
- commands run: `python -m ber features --config code/business_entity_resolution/configs/dev.yaml --split train|test`; `python -m ber ablate3 --config ...dev.yaml` (row `m4_base`); `pytest code/business_entity_resolution/tests -q` (93 pass).
- metrics:
  - throughput: 34,638 pairs/s on train (1,643,552 pairs in 47 s) and 31,453 on test, with 6 worker processes. A single process runs 16.5k pairs/s on this CPU (Ryzen 5 4600H); `token_features`, a per-pair Python loop, takes 2/3 of that time. [target ≥ 20k/s on 2 cores; about 22k/s in the audit]. Not measured on exactly 2 cores.
  - missing values: nulls only in `cos_a/rk_a` (76,067), `cos_b/rk_b` (657,550) and `cos_c/rk_c` (699,910), where a retrieval channel did not return the pair; no NaN anywhere; every other gap uses its -1 sentinel.
  - M4 features only (every M5 group removed), 2-fold out-of-fold LightGBM + one owner: expected-F 0.97385, threshold 0.7 0.97365, 0.75 0.97334 [≥ 0.962; 0.964 with the v1-style set].
  - the ports agree exactly with `reference/features.py` (string, token and flag features, IDF tables, name counts) on a real partition.
- runtime / peak RAM: features train 164 s including 120 s of vocabulary discovery (M5), 4.4 GB; test 55 s, 3.0 GB.
- deviations from PLAN.md and why:
  - Feature chunks go to a spawn pool (the main process joins the two sides, workers compute and write their part; IDF tables and vocabularies are sent once per worker; at most 2 chunks per worker are in flight). rapidfuzz uses all cores in a single process (`W = -1`) and one thread inside pool workers. Outputs are unchanged.
  - `features.chunk_size` is 200,000 (PLAN: about 0.5M) so the pool gets enough chunks; the reference used 200k too.
  - `decide/rules.py` (M8's port) is ported now: stages 3 and 4 are scored with one owner + expected-F0.5, like the reference example.
  - `nostate` stays in `cand_stage2` but is not a feature (the reference did not use it).

## M5 — Sibling-aware features — 2026-09-26
- commands run: `python -m ber features ...dev.yaml --split train|test` (vocabularies, name counts, out-of-fold log-odds); `python -m ber train3 ...dev.yaml`; `python -m ber ablate3 ...dev.yaml`.
- metrics (dev, 2-fold out-of-fold model F, one owner):
  - threshold 0.7: 0.98384; threshold 0.75: 0.98363; expected-F 0.98383 [≥ 0.983; 0.9840–0.9846 end to end with the reference modules; the reference example on this machine 0.98387].
  - ablation (`reports/metrics/dev_ablation_m5.json`, expected-F; audit numbers are on the older K = 30 candidate set):

    | Group removed | Score | Δ | Audit |
    |---|---|---|---|
    | none | 0.98383 | — | [0.9801] |
    | legal-pair log-odds | 0.98142 | −0.0024 | [0.9745, −0.0056] |
    | word log-odds | 0.98191 | −0.0019 | [0.9768, −0.0033] |
    | number relation | 0.98215 | −0.0017 | [0.9781, −0.0020] |
    | vocabulary counts | 0.98316 | −0.0007 | — |
    | name counts | 0.98323 | −0.0006 | — |
    | all of the above (M4 base) | 0.97385 | −0.0100 | [0.964 → 0.980] |

    Every group helps; the order matches the audit.
  - vocabularies (unsupervised, dev train records): US siblings = exactly the 24 words of section 2.2 (partners 0.96, holdings 0.99, group 0.99, westgate/north/riverside/valley/downtown/uptown 0.99–1.00); US noise: the 0.21, center 0.26, services, association, society, trust, com, lnc… India siblings: industries 0.77, overseas 0.79, enterprises 0.77, ventures 0.76, holdings 0.76, infratech 0.76, exports 0.77, group 0.75 (+ business-line words such as steel, foods, traders, textiles; 34 in all); India noise: dr, mr, shri, smt, sri (0.26–0.28), center 0.21, partners, services, the [section 2.2].
- runtime / peak RAM: vocabulary discovery 120 s (both countries); ablate3 589 s (7 two-fold models), 2.5 GB.
- deviations from PLAN.md and why:
  - Vocabularies are discovered in the `features` step, not `learn-maps`: they are learned from the config's records (the dev slice here, like the reference). Train discovers US and India; test discovers only countries unseen in train (France) from the test records. Saved to `work/<config>/maps/vocab.json`.
  - The log-odds tables are fit in `features`: out-of-fold on train (`lo3.parquet`), and on all train pairs for test (`work/<config>/models/logodds_*.parquet`). The parts keep `ext`, `mis` and `lgp` as strings so LOCO can refit the tables on one country.
  - Two extra ablation rows (vocabulary counts, name counts).

## M6 — Stage 3 models F and T — 2026-09-26
- commands run: `python -m ber train3 --config code/business_entity_resolution/configs/dev.yaml`; `python -m ber predict3 --config ...dev.yaml`.
- metrics (dev, 2-fold out-of-fold; `reports/metrics/dev_stage3.json`, `dev_loco.json`; one owner + expected-F):
  - F (76 features): 0.98383 (US 0.9846, India 0.9834); threshold 0.7 0.98384; uncertain pairs 0.173/S1 [≥ 0.983; 0.9840–0.9846; uncertain 0.15–0.18]. Top gain: s2 55% [55%], gap1 12%, lgp_lo 7%, ext_lo_sum 6%.
  - T (93 features: no label word tables; vocabulary counts, `legal_cls_rel` and 22 per-country percentile copies): in-country 0.98044 (US 0.98279, India 0.9791) [0.9808; India 0.9790].
  - LOCO, T: US → India 0.94486 [0.9448]; India → US 0.97116 [0.9721]. Uncertain pairs 0.478 and 0.293 per S1 (in-country 0.22).
  - LOCO, F with word tables refit on the source country only: US → India 0.93220; India → US 0.95203. F transfers worse than T by 0.013–0.019, so the label word tables do not carry over across countries; France uses T.
  - test slice (US/India, F): 3.30 (India) / 3.29 (US) matches per S1, 5.8% / 5.9% empty, 0.16 / 0.14 uncertain pairs per S1 [test 3.27, 6.0%].
- runtime / peak RAM: train3 349 s (F and T out-of-fold + 4 LOCO models), 3.6 GB; predict3 61 s, 2.2 GB.
- deviations from PLAN.md and why:
  - Each training builds one `Dataset(max_bin=63)` and trains every fold on `.subset()` views, including the early-stopping holdout (5% of the training fold's S1 by `hash(seed=7)`, as in the reference). LightGBM runs with `deterministic=True, force_row_wise=True`.
  - Percentile copies: the rank within country of 22 continuous features (retrieval scores, s2, competition gaps, name/address similarities and coverages); listed in `pipeline/stage3.py`.
  - `sub_diff_share` and the simulator are M9.
  - `p_stage3.parquet` keeps `pF` and `pT` next to `p` (F for train countries, T otherwise).

## M7 — Stage 4 graph model — 2026-09-26
- commands run: `python -m ber graph --config code/business_entity_resolution/configs/dev.yaml --split train|test`; `python -m ber train4 --config ...dev.yaml`; `python -m ber predict4 --config ...dev.yaml`.
- metrics (dev, 2-fold out-of-fold; `reports/metrics/dev_stage4.json`; one owner + expected-F):
  - head F: 0.98539 (US 0.98563, India 0.98525); the (0.5, 0.73) rule 0.98537; threshold 0.7 0.98501. Gain over stage 3: +0.00156 [≥ +0.0008; 0.9840 → 0.9859 in the audit; the reference example on this machine 0.98387 → 0.98537].
  - top gain (fold 0): g_cmargin 71%, p1 22%, s2 2.2%, g_cmax 0.8% [g_cmargin 49%, p1 44%].
  - head T (graph table from T's p): 0.98314, +0.0027 over T's stage 3.
  - test slice: 3.31 (India) / 3.30 (US) matches per S1, 5.9% / 6.0% empty, 0.13 / 0.11 uncertain pairs per S1 [3.2–3.6; 4.5–7%].
- runtime / peak RAM: graph train 53 s (two tables), test 21 s, 2.8 GB; train4 139 s, 3.1 GB; predict4 39 s, 2.4 GB.
- deviations from PLAN.md and why:
  - Train builds two graph tables: `feats4` from F's out-of-fold p (head F) and `feats4_T` from T's (head T). Test builds one from the chosen p; no candidate crosses countries, so each head reads the part it scores.
  - The M7 graph code was committed here, but `tests/test_port_agreement.py` (committed in M4) already imports it, so that test only passes from this commit on.

## M8 — Stage 5 decision, evaluation, error analysis — 2026-09-26
- commands run: `python -m ber decide --config code/business_entity_resolution/configs/dev.yaml --split train|test`; `python -m ber evaluate --config ...dev.yaml`; `python utils/validate_submission.py --matching work/dev/output/matching_results.tsv --candidate work/dev/output/candidate_pairs.tsv --test-dir work/dev/test/tsv --check-ids` (PASS).
- metrics (dev, out-of-fold stage-4 p; `reports/metrics/dev_decide.json`, `dev_evaluate.json`):
  - head F, after one owner: expected-F 0.98539 [0.98585]; (0.5, 0.73) rule 0.98537 [0.98578]; single threshold 0.7 0.98501 [0.98537]; best grid point (0.45, 0.73) 0.98540. Isotonic calibration (out-of-fold) does not help (expected-F 0.98534), so it is off. Chosen: expected-F, uncalibrated. [≥ 0.985: pass]
  - head T: expected-F 0.98314 (rule 0.98303), chosen for France.
  - macro F0.5 0.98539: US 0.98563, India 0.98525. By number of true matches: 0 → 0.9734 [0.969], 1 → 0.9531 [0.945], 2 → 0.9842 [0.980], 3 → 0.9874 [0.985], 4+ → 0.9898 [0.987–0.988].
  - loss 0.01461 [0.0177 on the older candidate set]: multi-match missed 0.00791 [0.0096], multi-match wrong 0.00270 [0.0026], single-match missed 0.00194 [0.0022], single-match wrong 0.00057, singleton wrong 0.00150 [0.0017]; 26.7% of the loss is on entities that lost a pair before Stage 3 [36%].
  - size after each stage: Stage 1 54.6/S1, PC 0.99232; Stage 2 6.69/S1, PC 0.9895; matches 3.37/S1, PC 0.9695.
  - errors (`reports/errors/dev_fp.md`, `dev_fn.md`, 30 examples per category): false positives 4,045 (sibling look-alike 2,806, other 654, record of another owner 455, empty address 130); false negatives 25,936 (lost before Stage 3 8,936, empty address 8,903, other 3,982, alias only 2,020, native script 1,797, record given to another S1 298).
  - dev test slice: 3.30 matches per S1, 5.9% empty; validator PASS.
- runtime / peak RAM: decide train 163 s (2 heads × 62 rules), 0.9 GB; test 21 s; evaluate 7 s, 3.9 GB.
- deviations from PLAN.md and why:
  - Another rule replaces expected-F only if it beats it by ≥ 0.0002 of CV F0.5: the grid's best point beat it by 0.00001, which is noise, and tuned thresholds overfit (PLAN.md section 10).
  - Decisions are made per head: head F's rule for train countries, head T's for the others (France), each chosen on its own out-of-fold p.
  - Loss split: an entity's "wrong matches" loss is what removing its false positives would recover; the rest is "missed matches".

## M9 — France adaptation — 2026-09-26
- commands run: dev slice extended with the French region Pays de la Loire (test only; train is unchanged); `python -m ber features|train3|graph|train4|decide|evaluate` (train) and `slice|normalize|retrieve|prune|features|predict3|graph|predict4|decide` (test) with `--force`; `python -m ber france`; the simulator: `python -m ber simulate|retrieve|prune|features --split sim_India` then `python -m ber simloco` (twice, see below).
- metrics:
  - French normalization: tests cover SARL, SAS, SASU, EURL, EI, SA, SNC, SCI, Ets/Établissements, dotted S.A.S./E.U.R.L./S.A., street types R./RUE, AV, BD, ALL, CHE, IMP, QU, FG, RTE, PL, PASS, `N°`/`Nº` dropped, bis/ter kept; all pass.
  - regions: 97.0% of French test records get a region from the unsupervised two-pass map; retrieval partitions are the region(s) plus the no-state pass.
  - French unsupervised vocabulary (test records): siblings international, groupe, developpement, participations, holding, distribution, france [exactly the audit list]; noise 5arl, associes, cie, fils, services. Word substitutions: 1,893 French pairs (US 191, India 705), used as the T-only feature `sub_diff_share`.
  - model T with `sub_diff_share` (dev, 2-fold): in-country 0.98039 (US 0.98279, India 0.97895) [0.9808]; LOCO US → India 0.94534 [0.9448], India → US 0.97118 [0.9721]. Model F is unchanged (0.98383).
  - simulated LOCO (`reports/metrics/dev_simloco.json`): US only 0.94492; + synthetic India 0.94364 (all) / 0.94247 (30%) with Appendix D house-number rates; 0.93726 / 0.94239 with house-number relations learned without labels from India. Needed ≥ 0.9563 (1/3 of the gap): **not met twice, simulator not used** (diagnosis in `reports/blockers.md`).
  - French label-free checks (`reports/metrics/dev_france_checks.json`): matches per S1 3.336 [3.2–3.6: pass]; empty 5.25% [4.5–7%: pass]; uncertain pairs 0.431 per S1 [≤ 0.3: **not met**; F on France 0.588, audit 0.66]; matches adding a sibling word or moving the number 1.5% (India 1.7%, US 2.9%); 50 random French decisions read (`reports/errors/dev_france_sample.md`): no bug.
  - dev test with France: 3.31 matches per S1 overall; validator PASS.
  - score budget: France cannot be scored without labels; LOCO brackets it between 0.945 and 0.971.
- runtime / peak RAM: test retrieval with France 370 s (earlier 1,157 s without France was the environment: the machine was busy); simulate 93–178 s, 5.6 GB; simloco 140 s, 4.6 GB.
- deviations from PLAN.md and why:
  - Acceptance "French uncertain pairs ≤ 0.3 per S1, or a diagnosis in `reports/blockers.md`" is met by the diagnosis.
  - `sub_diff_share` (-1 = not a one-word substitution, -2 = unseen pair) is in model T only, so model F stays as validated in M5–M6.
  - The simulator code (`dev/simulate.py`, `simulate`, `simloco`) stays in the package for the record but is not part of `run-all`.
  - Bug found and fixed: `features` on a synthetic split re-discovered India's vocabulary from synthetic records and overwrote the real one in `vocab.json`; only `train` may now (re)compute a vocabulary, other splits only add unseen countries. The real train/test features were built before the overwrite; the vocabularies were restored and the synthetic features rebuilt.

## M10 — Full-scale training and test inference — 2026-09-26
- commands run: `python -m ber run-all --config code/business_entity_resolution/configs/default.yaml` (the first attempt stopped at `features`, see below; the rerun resumed from there); `python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test --check-ids` → **PASS**.
- metrics (full data; `reports/metrics/default_*.json`):
  - **full-train 5-fold CV (US + India, out-of-fold over all 2,206,821 S1): 0.98684** (US 0.98703, India 0.98655) [≥ 0.985: pass; projected 0.987–0.988]. Stage 3 F 0.98458 → stage 4 +0.00226. Decision: expected-F after one owner (the (0.5, 0.73) rule 0.98683; calibration no gain). Model T in-country 0.98433.
  - by number of true matches: 0 → 0.9838, 1 → 0.9562, 2 → 0.9852, 3 → 0.9886, 4+ → 0.9903. Loss 0.01316: multi-match missed 0.00877, multi-match wrong 0.00112, single-match missed 0.00204, singleton wrong 0.00090; **45.7% of the loss is on entities that lost a pair before Stage 3** (dev: 26.7%).
  - Stage 1: 119.7M train pairs, 54.2/S1, PC 0.98844, oracle 0.99616 (dev slice: 0.99232); test 96.4M pairs, 55.7/S1. Stage 2: 6.22/S1, PC 0.98283, 99.43% of Stage 1 true pairs kept (dev 99.73%); test 7.94/S1. Recall is lower than on the dev slice because full partitions are 4–8× larger (the absolute df cap and top-k bind harder). This is the largest loss bucket.
  - outputs: `output/candidate_pairs.tsv` 1,732,544 rows (114 empty), 13,748,152 pairs; `output/matching_results.tsv` 1,732,544 rows (98,216 empty), 5,851,605 matches; every test S1 in both files; matches ⊆ candidates (asserted in `decide`; validator PASS with `--check-ids`).
  - test structure after stage 4 [3.2–3.6 matches per S1, 4.5–7% empty]: US 3.374 / 5.81%; India 3.368 / 5.74%; France 3.417 / 5.08%. French uncertain pairs 0.43 per S1 (US 0.10, India 0.13); French matches adding a sibling word or moving the number 2.5% (US 2.9%, India 1.7%).
  - unsupervised vocabularies on full data: identical to the dev slice (US 24 sibling words, India 34, France the audit's 7).
- runtime / peak RAM (main process; 12 logical cores, 23 GB machine, 3 retrieval workers, 2 prune workers, 3 feature workers):

  | step | train | test |
  |---|---|---|
  | normalize (M1) | 373 s, 4.6 GB | 345 s, 4.1 GB |
  | retrieve | 2,040 s, 9.2 GB (metrics) | 1,374 s, 0.3 GB |
  | prune | 1,196 s, 11.9 GB | 953 s, 8.0 GB |
  | features | 783 s, 14.9 GB | 570 s, 16.6 GB |
  | stage 3 | 2,249 s, 8.4 GB | 1,677 s, 5.1 GB |
  | graph | 275 s, 13.3 GB | 138 s, 11.6 GB |
  | stage 4 | 1,254 s, 11.1 GB | 622 s, 5.2 GB |
  | decide | 1,421 s, 5.5 GB | 178 s, 4.5 GB |
  | evaluate / france | 35 s, 7.0 GB | 22 s, 7.2 GB |

  About 4 h end to end after normalization. Pool workers peaked at 3.4–5.3 GB (prune) on top of the main process. `work/full` holds 11 GB.
- deviations from PLAN.md and why:
  - Scale refactor (commit "Scale refactor for full data"): Stage 1 part files per partition; queries of big partitions in slices (identical output, tested); Stage 2 part by part with merged per-S1 stats, fold models on a 300K-S1 sample, a global per-S1 cap, record-complete pieces; stages 3–4 train on `train_fraction` = 0.4 of the S1 (~880K) and still give out-of-fold p for every pair; graph features per country.
  - The first run failed in `features`: vocabulary discovery joins an S1 sample with every record of a country on street words, and on 5.9M US records the join exceeded memory. Vocabularies are now learned on the records of the dev states and the dev French region (`features.vocab_states`, unsupervised, a subset of train/test); they equal the dev ones, which reproduce section 2.2.
  - Main-process peaks reached 14.9–16.6 GB in `features` and 13.3 GB in `graph`, above the planned 10 GB; they fit on this 23 GB machine. Reducing them (drop raw name/address columns after discovery, stream the side tables) is open work.
  - `predict3` took 28 min because each streamed part re-scanned the aligned tables; they are now read once (`predict4`: 10 min).
  - No LOCO on full data (`models.loco: false`); LOCO is a dev diagnostic (M6, M9).

## M11 — Optional GPU components — 2026-09-26 — skipped (decision)
- checked: GPU NVIDIA GeForce GTX 1650, 4 GB, driver 592.82; PyTorch 2.14.0+cu126 already installed and sees it; `transformers` and model weights not installed.
- decision (with the user): skip M11. No model weights were downloaded, so no model licence or parameter count applies to the submission.
- why:
  - cost: a dev-slice cross-encoder experiment (xlm-roberta-base, ~1.1 GB of weights) is about 2–3 h on this GPU; if it met the +0.001 bar, scoring the full data's 27.5M Stage 2 pairs would take about 10 h more. A bi-encoder channel D would need all 22M records encoded (about 8 h) before any search.
  - expected gain: the full-data loss is 0.01316, and 45.7% of it sits on entities that lost a true pair before Stage 3. A cross-encoder only re-ranks existing candidates, so it cannot recover those. Recall before Stage 3 (M12) is the better next target.

## M12 — Iterate on errors (in progress) — 2026-09-27
- context: public leaderboard 0.979432 (matching file only; candidate size judged separately). With US/India at their CV (0.9868) this implies France ≈ 0.938.
- diagnostics (full train/test; no labels used on test):
  - no leakage: record IDs and file order are random, also within clusters (same-cluster gaps equal random gaps).
  - US/India loss: 46% of empty-address true pairs are missed (60% of all misses). Clean copies of a name shared by 2 / 3–5 / 6+ S1 are true 0.60 / 0.39 / 0.09 of the time, matching p: largely irreducible (which same-named S1 owns a name-only record).
  - France: accepts 0.19 content-word swaps per S1 as matches (US 0.07, India 0.04; full test). On US/India labels a content-word swap is true 12% of the time, a typo/scramble 80%, a noise word 76%; at the same address and number 34%, elsewhere 2–5%.
- experiment m12-01 (dev; `reports/metrics/experiments.jsonl`): word-change features (`features/wordchange.py`: typo/scramble vs noise/sibling/unexplained content words, single-swap similarities).
  - stage 3 F 0.98430 → 0.98460; T 0.98074 → 0.98110; LOCO T US→India 0.9438 → 0.9460, India→US 0.97115 → 0.97184; final (stage 4 F) 0.98581 → 0.98608. Kept.
  - France (label-free): content swaps accepted 0.331 → 0.309 per S1 (US/India 0.09); 0.229/S1 of them at the same address + number, where US/India are true 34% of the time. Left to a leaderboard A/B test.
- engineering: `idf_chunked` replaces the full-table token explode in `features` (identical tables, tested); `matrix3` builds training matrices one column at a time from the row-aligned parquet sources (identical matrices, tested), so stages 3–4 can train on 100% of S1.
- experiment m12-02 (full data): word-change features + stages 3–4 trained on 100% of S1 (was 40%).
  - full-train 5-fold CV 0.98684 → **0.98743** (US 0.98751, India 0.98730); stage 3 F 0.98458 → 0.98524, T 0.98115 → 0.98197; model T in-country after stage 4 0.98514. Loss 0.01316 → 0.01257 (missed matches on multi-match entities still 0.0086; 47.5% of the loss on entities that lost a pair before Stage 3).
  - test: 5,839,846 matches, 3.37 per S1; France 3.370 per S1 (was 3.417), empty 5.31% (was 5.08%); France still accepts 0.29 content-swap matches per S1 (US/India 0.09). Validator PASS with `--check-ids`.
  - memory: training builds the matrix column by column and frees the raw matrix once LightGBM has binned it (stage 4 peak 6.7 GB); stage 3 ran with the older path at 16.1 GB, which left only 1.8 GB of commit headroom on this machine.
  - leaderboard A/B files (`python -m ber variants`, `work/full/variants/`): `t_empty` (France emptied: gives US/India's and France's test scores), `t_drop_swaps_diff_address` (−0.065 French matches per S1), `t_drop_swaps_all` (−0.29). Adopt the better one with `decision.t_head_drop_content_swaps` and rerun `decide --split test`.
- leaderboard A/B (m12-03): main 0.980602 (+0.0012 over M10's 0.979432); France content swaps dropped away from the address 0.980593, all dropped 0.980525; France emptied 0.84769. So US/India score ≈ 0.987 on test (= CV) and France ≈ 0.944 (0.938–0.948). French content-word swaps are mostly true: `decision.t_head_drop_content_swaps` stays `none`; the main file is kept.
- France diagnosis (label-free): its predicted cluster sizes (5.3/6.6/18.0/24.4/21.6/13.9/6.8/3.4%), matched share of records, retrieval coverage (0.3% of records without a candidate), name repetition (50% of S1 share a name; India 54%) and empty-address handling all match US/India. The loss is misattribution inside clusters: the model picks a sibling (sibling word or moved number with a legal change) or misses an alias/empty-address copy about as often as it gets the count right. Next lever: a text-level model that transfers across languages (cross-encoder), gated on the US→India transfer check.
- experiment m12-04 (M11 revisited; dev): cross-encoder `intfloat/multilingual-e5-small` (MIT, 117.7M parameters, revision 614241f6…, downloaded to `work/models_ext/`), fine-tuned on 250K random US pairs and scored on India's uncertain pairs, the France proxy. India F0.5: model T (US only) 0.9460, cross-encoder 0.9217, logit average 0.9437; AUC on the uncertain pairs 0.910 vs 0.839. **Dropped**: the text model is weaker than the feature model on the hard pairs and does not transfer better. Practical notes: fp16 is 4.5× slower than fp32 on this GTX 1650 (no tensor cores); scoring after training in the same process ran out of GPU memory (allocator thrashing), a fresh process scores at ~400 pairs/s.
- external input (another session's error-budget note, user-supplied): empty-address records are almost always owned (97.7%) but often ambiguous by name; recall at scale (1.7% of true pairs lost before the model on full data) is the largest recoverable lever; sibling false positives copy the S1 name, add a legal form and move the house number. Checked against this pipeline's full-train outputs below.
- diagnosis m12-05 (full train, `lost_pairs` probe): of 7,638,365 true pairs, 88,333 are lost in Stage 1 and 42,855 in Stage 2.
  - Stage 1: 42,358 same-state pairs with an address (mostly random-alias names or heavy typos next to a shared street), 39,469 records with no state (36,894 empty addresses), 6,494 records put in another state than their owner.
  - Stage 2: 91% are empty-address records whose name is shared by 4+ S1 (largely irreducible).
  - Once retrieved, address-bearing pairs are matched 96–99.9% of the time (alias names 92–98%), so their recall is worth recovering.
  - Wrong states come from the state vote: parts were pooled across countries ("tn" is Tennessee and Tamil Nadu, so it failed the 0.97 purity cut) and a 1–1 tie between a state code and a city went to the alphabetically first state ("CHARLOTTE, TN" → NC, "TOLEDO, OR" → OH).
- experiment m12-05 — recall pack (`maps.per_country`, `maps.vote: logtot`, `retrieve/address.py`, `retrieve.k_d`, `retrieve.k_c_nostate`):
  - record states from a per-country part map with log(count)-weighted votes; France's region vote uses the same weighting. Train true pairs with the owner's state 7,183,655 → 7,257,797, another state 6,494 → 2,887, no state 448,204 → 377,667; records with a state 95.2% → 96.1% (test US 94.8% → 96.4%).
  - channel D: address-only TF-IDF (the address half of channel A's compound tokens), top 20 records per S1 in the state partitions; `cos_d`/`rk_d` are Stage 2 and Stage 3 features.
  - no-state pass: reverse channel C keeps the top 10 S1 per record (was 3).
  - dev: Stage 1 PC 0.99232 → 0.99363 at 54.6 → 61.1/S1 (states +0.00046, no-state k_c +0.00022, channel D +0.00063, still rising at k_d = 20); Stage 2 PC 0.98961 → 0.99081 at 6.61 → 6.78/S1, oracle 0.99665 → 0.99725; **final 0.98608 → 0.98652** (US 0.98632 → 0.98800, India 0.98595 → 0.98568); FNs lost before Stage 3 8,843 → 7,825. Kept; full rerun started.
- experiment m12-06 — France self-training (`pipeline/selftrain.py`, `models.selftrain`):
  - idea: model F's strongest features are the label log-odds tables of added/removed name words and of the legal-form pair. France has no labels, so it was scored by model T. `selftrain` fits France's tables on the model's own confident predictions (stage-4 p ≥ 0.95 → match, ≤ 0.05 → non-match; out-of-fold over S1 hash folds) and France then goes through head F in `predict3`, `predict4` and `decide`. Each run is one round; run-all runs two. `features --split test` resets it.
  - France proxy, stage 3 only (model F trained on US with US tables, target tables from stage-3 T's pseudo-labels): US → India 0.9460 (T) → **0.9590**; India → US 0.9718 → **0.9762**. US tables on India give 0.9335; averaging with T is worse than F alone; thresholds 0.9/0.1 to 0.95/0.05 are equivalent.
  - France proxy end to end (stages 3 and 4 trained on US only, India scored as unlabelled): stage-4 model T (what France got) **0.9535**; one round (stage-4 F) **0.9697**; two rounds **0.9710**.
  - This uses the unlabelled test records the same way the region map and the French vocabulary already do: no external data and no labels.
- review of external suggestions (analysis only, nothing implemented; scripts in the session scratchpad):
  - uncertain band (full train, m12-02 stage-4 p): 0.005 < p < 0.995 holds 7.8% of pairs (0.49/S1), 90.9% of wrong matches and 99.4% of the misses among candidates.
  - cross-encoder (m12-04 scores, dev India band): alone AUC 0.839 vs T 0.910; stacked with T (fit on India labels, an upper bound) 0.933, India F0.5 0.946 → 0.955. After self-training: F with pseudo-labelled tables 0.952 AUC, + CE 0.958; India F0.5 0.9590 → 0.9621 at best. Not pursued.
  - word tables across countries (dev): India vs US true-label tables agree on shared frequent words (corr 0.869, 1.7% sign flips) but share only 117; India's pseudo-labelled tables cover 477 (corr 0.819 to the true ones). A French→English list would cover a handful; self-training covers the vocabulary.
  - France's predicted cluster shape (m12-02) already equals US/India's (0/1/2/…/7+: 5.3/6.6/18.0/…/3.4% vs US 5.8/6.1/17.9/…/3.5%); US/India test expected matches per S1 3.42–3.43 vs 3.40 on train (no prior shift); France has 3× the uncertain pairs (1.62/S1 vs 0.54).
  - native-script recall (full train) 98.06%; Malayalam 98.43%; all native misses 10,713 of 7.64M true pairs.
  - full-data stage-3 fold models stop at the 600-round cap (597–600 trees for F and T; dev stops near 200): more rounds is a lever that only full data can measure.
  - dev France, self-training vs model T (label-free): 13,629 of 240,799 French matches dropped (75% content-word swaps, all 123 sibling-word matches, 63% of moved-number matches), 1,526 added; 3.31 → 3.14 matches per S1. The m12-03 leaderboard test found French content swaps near break-even, so the leaderboard decides; `work/full/variants/recall_only/` is kept for that A/B.
- experiment m12-07 — full rerun with the recall pack (`work/full/recall_m12.sh`, 5.7 h end to end on this machine):
  - Stage 1: 134.2M train pairs (60.8/S1), PC 0.98844 → **0.99005** (US 0.98713 → 0.98926, India 0.99039 → 0.99124), oracle 0.99616 → 0.99684; channel D alone PC 0.819; test 108.3M pairs (62.5/S1).
  - Stage 2: 6.59/S1, PC 0.98283 → **0.98346**, oracle 0.99446 → 0.99485. The pruner keeps 99.33% of Stage 1 true pairs (was 99.43%): of about 12.3K more true pairs retrieved, about 4.9K reach the model; the loosest grid point (m = 8, tau = 0.0005, cap = 25) would add 4.3K more at 8.5/S1. Test candidates 8.97/S1 (15.5M pairs).
  - stage 3 F 0.98524 → 0.98562, T 0.98197 → 0.98236; stage 4 F **0.98743 → 0.98781** (US 0.98751 → 0.98808, India 0.98730 → 0.98741), T 0.98514 → 0.98560. Decision: expected-F. FNs lost before Stage 3 131,188 → 126,305.
  - stage-3 fold models: F 520–587 trees, T 599–600 (the 600-round cap binds for T).
  - runtime / peak RSS (main process): normalize 674 / 604 s; retrieve 2,523 s (2.7 GB) / 1,444 s; prune 1,139 s (13.2 GB) / 914 s (10.1 GB); features 746 s (14.0 GB) / 569 s (16.1 GB); train3 4,150 s (8.9 GB); predict3 1,753 s; graph 262 / 134 s (14.4 GB); train4 2,685 s (10.5 GB); predict4 777 s; decide 1,362 / 176 s.
  - test output before self-training (`work/full/variants/recall_only/`): 5,837,829 matches (3.37/S1); validator PASS with `--check-ids`. France (label-free, model T): 3.347 matches/S1, 5.47% empty, 0.44 uncertain pairs/S1.
  - self-training round 1 on the full test: 2,645,705 French pairs, 92.4% pseudo-labelled, 33.9% of them matches.
  - self-training round 2: 94.9% pseudo-labelled, 32.5% of them matches. Final test output (`output/`, copy in `work/full/variants/selftrain_r2/`): 5,807,242 matches (3.35/S1); validator PASS with `--check-ids`.
  - France, model T → self-trained model F (label-free): 3.347 → 3.229 matches/S1, empty 5.47% → 6.11%, uncertain pairs 0.444 → 0.247/S1 (the M9 target ≤ 0.3 is met for the first time), matches adding a sibling word or moving the number 1.28% → 0.60%. 38,996 French matches dropped and 8,409 added (16.2% of French entities changed); US and India are byte-identical to `recall_only`, so the two leaderboard scores separate the recall gain from the France gain.
- M13 in progress: `code/business_entity_resolution/README.md`, `package/zipper.py` and `Documentation_template.md` hold the final-run numbers; the leaderboard scores of the two files and the team name are still to fill in.
- leaderboard m12-08: recall only **0.981228** (+0.00063 over 0.980602); recall + France self-training **0.984561** (+0.00333 more). US/India are identical in the two files, so France gained about +0.022 F0.5 (≈ 0.946 → 0.968 at a 15% share); the India proxy had predicted +0.016 to +0.018. The proxy is a usable gate for France changes. More self-training rounds do not help on the proxy (round 2 0.9710, round 3 0.9707, round 4 0.9701). Remaining full-train losses before the model: 76K in Stage 1 (40K same-state with an address, 32K empty addresses, 2.9K other state) and 50K in Stage 2 (45K empty addresses, 37.7K of them names shared by 4+ S1).
- deep diagnostics m12-09 (analysis only; `experiments.jsonl`): value of fixing each US/India bucket perfectly (CV): missed empty-address records whose name is on 2+ S1 +0.0022, never-retrieved pairs with an address +0.0017, empty-address pairs lost in Stage 2 +0.0016, sibling false positives +0.0012, all FPs +0.0021, all missed candidates +0.0050, all lost pairs +0.0053. Checked and dead: ID/phone suffixes (random per record), identical raw names (56% right when unique), per-source match limits (none bind), a reverse address channel (recovers 6–12% of lost pairs at +4 to +24 candidates per S1), France self-training rows (proxy 0.9710 → 0.9713), more rounds (round 3 0.9707). French uncertain pairs show no normalization bug.
- CatBoost 1.2.10 (Apache-2.0; installed with `--no-deps`): on the dev slice, stage-3 model F features and folds, LightGBM 0.98507, CatBoost 0.98481 (GPU, about 70 s per fold), logit average 0.98544; end to end (average → graph → stage 4) 0.98652 → **0.98691**.

## M16 — Legal-form blind spot, label-free lift features, CatBoost average, France shape variant — 2026-09-27
- plan (from the owner, drawing on another session's finding): look-alike pairs whose legal form switches between two different forms (SARL↔EURL, SAS↔SASU; US Inc↔Corp) move the house number 99.6–99.9% of the time, but `LEGAL_CLASS` put those forms in one class.
- built:
  - `features/lift.py`: `legal_relation_fine`, which compares legal forms up to spelling synonyms only, and label-free per-country lift tables for legal switches and for single added / removed words (share of look-alike pairs whose number moved, relative to the same-form baseline, shrunk with 50 pseudo-pairs). Features `lgp_lift`, `ext_lift_max`, `ext_lift_sum`, `mis_lift_max`.
  - `pipeline/stage3cb.py` (`train3cb`): CatBoost GPU fold models on model F's features, logit-averaged with LightGBM; `predict3` does the same for test.
  - `variants` `t_shape`: France's logits shifted so its matches per S1 equal US/India's.
- dev gates (2 folds):
  - CV: baseline 0.98652; finer legal classes 0.98657; + lift features **0.98729**; CatBoost average (without the M16 features) 0.98691.
  - Model T, trained on one country and scored on the other (stage 3): US→India 0.94813 → 0.95421, India→US 0.97291 → 0.95650.
  - France proxy end to end, US→India: 0.97064 → 0.97120 (0.96915 without `lgp_lift`).
  - Reverse direction, India→US: 0.98008 → 0.96145 (0.97954 without `lgp_lift`; 0.96498 with only `lgp_lift`). `lgp_lift` does not transfer from India to the US, so M16's effect on France is uncertain; the safe variant keeps France as it was.
- full run (`work/full/m16.sh`, laptop, about 5.8 h):
  - lift baselines: US 0.140, India 0.223.
  - stage 3: F 0.98562 → 0.98580, T 0.98236 → 0.98485; CatBoost (2 folds, best iterations 2,536 / 2,898 of 3,000) 0.98553; average 0.98588.
  - stage 4: F **0.98781 → 0.98811** (US 0.98808 → 0.98826, India 0.98741 → 0.98789), T 0.98560 → 0.98728; CV (evaluate) 0.98811.
  - self-training: 94.1% then 95.2% of French pairs pseudo-labelled.
  - France (label-free): 3.226 matches/S1, 6.1% empty, 0.242 uncertain pairs/S1; matches adding a sibling word or moving the number 1.17% (0.60% in the 0.984561 file).
  - `t_shape` needed the search bound, a +2.0 logit shift, and reached 3.346 matches/S1 (target 3.374).
- files (all validated with `--check-ids`; `output/candidate_pairs.tsv` is byte-identical to the 0.984561 submission):
  - `work/full/variants/m16_usin_only/`: US/India from M16, France from 0.984561. Changes 0.7% of US and 1.1% of Indian entities.
  - `output/` (= `work/full/variants/m16_main/`): the same US/India plus M16's France, which changes 8.5% of French entities (−12,287 / +11,705 matches).
  - `work/full/variants/t_shape/`: France −9,362 / +39,821 matches (16.7% of French entities).
- runtime / peak RSS: features 766 / 556 s (17.3 GB); train3 4,235 s; train3cb 1,559 s (GPU); predict3 1,845 s; graph 258 / 131 s; train4 2,464 s; decide train 1,373 s; predict4 783 s; each self-training round about 50 min.
- leaderboard (m16): the safe file (M16 US/India, France from 0.984561) **0.985**, above the full M16 file (France from M16's model) at 0.984, as reported by the owner. So M16 improves US/India and hurts France, as the India→US proxy warned (`lgp_lift` does not transfer). **Final submission = the safe file:** copied to `output/matching_results.tsv` and validated with `--check-ids`. `output/candidate_pairs.tsv` is unchanged. One leaderboard submission is left. Another team is at 0.992 on the public leaderboard.
