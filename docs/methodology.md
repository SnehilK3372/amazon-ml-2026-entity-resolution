# Methodology: business entity resolution (Amazon ML Challenge 2026)

**Submission Date:** 2026-09-27

---

## 1. Executive Summary

The pipeline has five stages:

1. **Retrieval.** Four sparse TF-IDF channels search inside (country, state) partitions: compound name and address tokens, name character 4-grams in both directions, and address only. This keeps 99.0% of true pairs at about 61 candidates per Source 1 entity (S1).
2. **Pruning.** A cheap LightGBM model cuts the candidates to about 7 per S1 (9 on test). That set is `candidate_pairs.tsv`.
3. **Pair model.** A LightGBM pair model on about 100 string, number and token features, including *sibling-aware* features. Siblings are the generator's near-copies of an entity, which are not matches.
4. **Graph model.** A second LightGBM reasons over each entity's and each record's competing candidates.
5. **Decision.** Each record keeps at most one owner, then each entity gets the set of matches with the highest expected F0.5.

France has no training labels. It gets its word statistics from the model's own confident predictions (self-training). On a leave-one-country-out proxy this raises the unseen country from 0.953 to 0.971.

Results (see section 5):

- Out-of-fold macro F0.5 on the full training data (US + India, 5 folds, 2.2M S1): **0.98811** (US 0.98826, India 0.98789).
- Public leaderboard: **0.985** for the final submission. It takes US and India from the final model (M16: finer legal-form classes, label-free lift features, CatBoost averaged with LightGBM) and France from the self-trained model of M12. The full M16 model on France scored lower (0.984).

## 2. Methodology

### 2.1 Problem Analysis

We measured every fact below on the full data. The audit is in `reports/audit.md`, and the rates are in PLAN.md Appendix D.

**Size and structure:**

- Train: 2,206,821 S1 (US 1,323,633; India 883,188), 5.03M S2 and 5.29M S3 records.
- Test: 1,732,544 S1 (US 38.3%, India 46.8%, France 15.0%) and 9.97M S2/S3 records.
- France appears only in the test data.

**How matches are distributed:**

- 3.46 matches per S1 on average, at most 11.
- The share of entities with 0/1/2/3/4/5/6/7+ matches is 5.6/5.4/17.0/24.1/21.9/14.6/7.5/4.0%.
- **Every matched S2/S3 record belongs to exactly one S1** (7,638,365 of 7,638,365). We use this one-owner rule in pruning, in the features and in the decision.
- 26% of S2/S3 records match nothing. The country label is identical on 100% of matched pairs, so every stage works within one country.

**Noise the generator applies to true matches** (the record must still match):

- Case and accent changes, typos and letter scrambles, OCR digits (`5ervices`, `R0yal`) and doubled tokens.
- The legal form swapped, dropped or moved to the front.
- An added noise word (`The`, `Center`, `Services`, `Shri`, `Dr`, `& Fils`).
- Aliases (`X doing business as Y`, `X fka Y`, `X | www.x.com`).
- A domain or handle in place of the name (`sreebalajiventurescom`).
- A random alias name alone (`Kordelta` for `Kelley's Consulting`). This is about 3% of matches, and only the address can match it.
- Native-script names: 23% of India's S2 names and 13% of its S3 names.
- ID or phone suffixes, masked house numbers (`##34`), zero-padded numbers, dropped digits, reordered address parts and a changed locality.
- Empty addresses: 3.3% of train records.

**Hard negatives ("siblings").** About 75% of S1 entities have a candidate that copies them but is a different business. We measured how siblings differ from true matches:

| Signal | True matches | Siblings |
|---|---|---|
| House number identical | 62.2% | 0.8% |
| Last digit changed, or number moved by 1–20 | 1.4% | 31.6% |
| No house number in the record | 6.9% | 28.9% |
| No extra word in the name | 77.5% | 37.4% |
| Legal form differs | 15.3% | 31.5% |

- **Sibling (branch) words differ by country.** In the US: Group, Holdings, Partners, Downtown, Riverside … In India: Industries, Enterprises, Ventures, Exports … In France, found without labels: Holding, Distribution, Développement, Participations, International, France, Groupe.
- The same word can mean different things by country: "Partners" marks a sibling in the US (97%) but is noise in India (21%).

**Empty-address records.** 97.7% of empty-address train records belong to some S1. They are almost never decoys; the only question is which S1. The core name of the owner is shared with another S1 in the same country for 46% of them, and with 5+ S1 for 25%. That part of the error is largely irreducible.

**France.** Three regions and about 15 cities. Many S1 share one address (276 at "27 RUE Jean Bart"), so names carry more weight. French names are often a shared stem plus a generic word (Club, Amicale, Comité), and a different generic word usually means a different entity.

### 2.2 Solution Strategy

**Approach Type:** blocking and a classifier, followed by a graph stage (a second GBDT over each entity's and each record's candidate lists) and an F0.5-optimal set decision.

**Core Innovation:**

1. **Sibling-aware features.** These are out-of-fold log-odds tables of the name words a record adds or drops and of the legal-form pair. Each change is also classified: a typo or scramble, a noise word, a sibling word, or an unexplained content-word swap. There is also a house-number relation class. Together they tell a noisy copy from a sibling branch.
2. **One-owner graph reasoning.** The graph model sees each pair's margin over the best competing S1 for the same record, and each entity's cluster consistency. The decision then enforces one owner per record.
3. **Recall-first blocking at scale.** Compound tokens, a record-to-S1 reverse channel and an address-only channel run inside learned (country, state) partitions. Document-frequency caps keep the cost linear.
4. **France without labels.** France gets:
   - a transfer model with language-agnostic features;
   - a per-country sibling and noise vocabulary learned without labels;
   - **self-training**: France's word tables are refit on the model's own confident predictions, and France is then rescored by the full model.

## 3. Candidate Generation (Blocking)

**Normalization (M1):**

- **Names:**
  - variants: alias splits and the name without its legal form;
  - legal forms, domains and handles, junk suffixes and honorifics;
  - native script translated through a dictionary learned from aligned train pairs, which covers 94.7% of test native tokens (ITRANS fallback).
- **Addresses:** tokens with street-type canon, house codes (`142c`, `1-8-5`, `b1/25`) and their digit groups.
- **States (partitions):** a record's state comes from a learned map from address part to state.
  - US and India: the parts are labelled with the owner's state on train pairs. A part is kept when it occurs at least 20 times with purity ≥ 0.97.
  - France: unsupervised, two passes (S1 parts, then record parts).
  - A record's state is a vote over its mapped parts.
  - In M12 the map became per country. Pooled, "tn" is both Tennessee and Tamil Nadu and fails the purity cut.
  - Each vote is weighted by the log of the part's count, so an explicit state code beats a city on a tie. Before, "CHARLOTTE, TN" went to NC.
  - Effect on train true pairs: records in the wrong state 6,494 → 2,887; records with no state 448,204 → 377,667.

**Blocking keys and channels (Stage 1, M2).** One task per (country, state) partition, plus one "no-state" pass per country that matches records with no state against every S1 of the country:

- **A. Compound-token TF-IDF**, top 30 records per S1 (top 5 in the no-state pass). Its tokens:
  - name words and name bigrams, and the sorted full name;
  - name word pairs;
  - street words and bigrams;
  - house codes and digit groups;
  - name word × street word, name word × number, and number × street word.
- **B. Name character 4-grams**, top 10 records per S1.
- **C. Reverse name 4-grams**, record → S1: top 3 S1 per record (top 10 in the no-state pass). This catches records whose best S1 is not in that S1's own top list.
- **D. Address-only TF-IDF**, top 20 records per S1 (M12). Its tokens are the address half of channel A. It finds records whose name is a random alias.

All channels use binary TF × IDF vectors, hashed tokens and a sparse top-k matrix product. Document frequency is capped by both an absolute limit (1,000) and a relative limit (0.3% for A and D, 0.2% for B and C), so a query's cost stays bounded.

**Stage 2 pruning (M3).** A cheap LightGBM (150 rounds, 63 leaves) sees only the retrieval signals (cosines and ranks of A–D), competition statistics (gap to the S1's and to the record's best, record rank, candidate counts) and polars set overlaps (house codes, digit groups, name and address Jaccard, state equality). It uses no string-distance library and no stage-3 model. It is trained out-of-fold on a 300K-S1 sample. A pair is kept when all three hold:

- it is among the record's top 8 S1 by pruner score;
- its score is ≥ 0.002;
- it is among the S1's top 15.

**Candidate pairs generated** (full data, final run):

| Set | Pairs | Per S1 | Pair completeness | Reduction ratio | Oracle F0.5 |
|---|---|---|---|---|---|
| Stage 1, train | 134.2M | 60.8 | 0.99005 | 0.9999941 | 0.99684 |
| Stage 2, train | 14.54M | 6.59 | 0.98346 | 0.9999994 | 0.99485 |
| Stage 2, test (`candidate_pairs.tsv`) | 15.54M | 8.97 | — | — | — |

**PC-vs-size grid of the pruner** (share of Stage 1 true pairs kept at a given size per S1):

| m | tau | cap | kept | per S1 |
|---|---|---|---|---|
| 3 | 0.002 | 15 | 98.94% | 5.88 |
| 4 | 0.002 | 15 | 99.09% | 6.12 |
| 6 | 0.002 | 15 | 99.25% | 6.41 |
| **8** | **0.002** | **15** | **99.33%** | **6.59** |
| 8 | 0.0005 | 25 | 99.39% | 8.49 |

**How we ensured true matches were not lost:**

- Several complementary channels, and a reverse channel so each record also chooses its S1.
- A no-state pass for records whose address carries no state.
- The address channel for alias names.
- A recall-first target for the pruner (keep about 99.3–99.4% of Stage 1 true pairs rather than a small set).
- The loss was measured on every run. On full train before M12's recall work we lost 88K true pairs in Stage 1 and 43K in Stage 2:
  - Stage 1 (88K): 42K were same-state records with an alias or heavy typos, 39K records without a state, and 6.5K records in the wrong state.
  - Stage 2 (43K): 91% were empty-address records whose name is shared by 4+ S1.
  - The M12 recall pack targets the first group. On the full data it lifted Stage 1 PC from 0.98844 to 0.99005 and Stage 2 PC from 0.98283 to 0.98346. The final run loses 76K true pairs in Stage 1 and 50K in Stage 2: the cheap pruner scores many of the newly found alias pairs low.

**Runtime and complexity:**

- Every step is per record, per partition or per pair. Partitions run in a process pool, and the top-k product runs in chunks.
- Wall time at 25/50/100% of the dev slice was 34/109/268 s. There the relative df cap binds and grows with partition size.
- With the absolute cap binding, as on the full data where most partitions exceed 333K records, cost is linear: the Delhi partition took 105/252/484 s at 25/50/100%.
- Full data: Stage 1 took 42 min for train and 24 min for test on 3 worker processes; Stage 2 took 19 and 15 min.
- The same design maps onto Spark: emit hashed tokens, group by partition, and run a sparse top-k per partition.

## 4. Matching Model

**Features used** (Stage 3; about 85 in model F, 101 in model T):

- **Name features:**
  - rapidfuzz ratio, token-set, token-sort, partial ratio and Jaro-Winkler on both name variants and on the best variant pair;
  - a compact-name ratio;
  - domain vs name;
  - name Jaccard and IDF coverage;
  - missing and extra name tokens;
  - an acronym flag.
- **Address features:**
  - ratio, token-set, token-sort and partial ratio;
  - address Jaccard and IDF coverage in both directions;
  - state equality.
- **House numbers:**
  - exact and any code match;
  - digit-group Jaccard;
  - first-number equality;
  - digit edit distance;
  - the relation class (exact, zero-pad, digit dropped, last digit changed, small delta, first-in plus extra, and so on) and the minimum numeric distance.
- **Sibling-aware features:**
  - Out-of-fold log-odds of the added and removed name words (sum and min) and of the legal-form pair. These are fit on other folds only.
  - Legal-form relation (M16): forms are compared up to spelling synonyms only (limited = ltd, private = pvt, incorporated = inc, corporation = corp, company = co). Siblings switch between distinct forms such as SARL/EURL, SAS/SASU or Inc/Corp.
  - Label-free lift features (M16): `lgp_lift`, `ext_lift_max`, `ext_lift_sum`, `mis_lift_max`.
    - Tables are built per country from unlabelled look-alike pairs: an S1 and a record that share street words, both with a house number.
    - For a legal-form switch or a single added or removed name word, the lift measures how much more often the house number moved than for same-name, same-form pairs: lift = (diff share − baseline) / (1 − baseline), shrunk with 50 pseudo-pairs. Baselines: US 0.14, India 0.22.
    - Top US legal switches: llc→inc 0.89, inc→corp 0.83. Top in India: private limited→limited 0.64.
    - These features lifted dev CV from 0.98652 to 0.98729 and the transfer model's in-country score from 0.98160 to 0.98482.
    - `lgp_lift` does not transfer from India to the US on the leave-one-country-out proxy. On the leaderboard the M16 model scored France lower, so France keeps the M12 model.
  - Counts of sibling and noise words from the country's vocabulary.
  - The word-change classes (M12): typo/scramble, added noise word, added sibling word, added or removed content word, and the similarity of a single swapped word.
- **Record flags:** empty address, masked digits, native script and untranslated share, alias or domain present, source, and name and address lengths.
- **Retrieval and competition:**
  - the pruner score;
  - the cosines and ranks of A–D and the number of channels;
  - gaps to the S1's and the record's best candidate, and the record's rank;
  - candidate counts;
  - how many S1 and how many records share the core name.
- **Transfer model T only:** per-country percentile copies of 22 similarity and score columns, and an unsupervised substitution share (`sub_diff_share`). T has no label word tables.

**Model type:** LightGBM binary GBDTs, 5-fold cross-validated with folds grouped by S1 entity. Every train pair gets an out-of-fold p.

- Settings: learning rate 0.1, 255 leaves, min_data_in_leaf 100, feature and bagging fraction 0.8, lambda_l2 1, max_bin 63, deterministic.
- Early stopping after 40 rounds without gain on a 5% S1 holdout of the training folds, up to 600 rounds.
- **CatBoost average (M16).** CatBoost fold models on model F's features: GPU, depth 8, learning rate 0.1, early stopping, folds grouped by S1. Their logit is averaged with LightGBM's at stage 3.
  - Dev: 0.98507 → 0.98544 at stage 3, and 0.98652 → 0.98691 end to end.
  - Full data: 0.98580 → 0.98588 at stage 3, with 2 folds on a 4 GB GTX 1650.
- **Model F** (all features) scores US and India.
- **Model T** (transfer: no label word tables, percentile copies instead) scored France until self-training.

**Stage 4 graph model (M7).** A second LightGBM takes the stage-3 features, the stage-3 out-of-fold p, and graph features:

- the rank of the pair within its entity and within its record;
- the maximum, second and sum of p within each;
- the pair's margin over the best competing S1 for the same record (`g_cmargin`, 23% of the gain);
- how similar the entity's confident members are to each other in name and address;
- house-number consensus within the cluster.

Stage 4 adds +0.0022 (F) and +0.0032 (T) over stage 3 on full train. Final model: stage 3 0.98588 → stage 4 0.98811.

**France self-training (M12).** Model F's strongest features are the label word tables, and France has no labels. After a first pass with model T:

1. The stage-4 p of French pairs becomes a pseudo-label: ≥ 0.95 counts as a match, ≤ 0.05 as a non-match.
2. France's word tables are fit on these pseudo-labels, out-of-fold over S1 hash folds, so no pair sees its own label.
3. France is rescored by model F and the F graph head.
4. A second round repeats steps 1–3 from the new p.

Checked on a leave-one-country-out proxy (stages 3 and 4 trained on US only, India scored as if it had no labels): India 0.9535 with the old model-T path → 0.9697 after one round → **0.9710** after two. At stage 3 only, the reverse direction India → US improved from 0.9718 to 0.9762.

**Threshold selection method:**

- First, one owner per record: each record keeps only its most likely S1.
- Then each entity gets the set that maximizes expected F0.5, treating candidates as independent Bernoulli(p). Formula: PLAN.md Appendix E.
- On out-of-fold p this matched or beat every tuned global rule: single thresholds, the per-rank (t1, t2) grid and isotonic calibration. On full train (final model), expected-F scored 0.98811, the best (t1, t2) rule 0.98809, a single threshold of 0.7 scored 0.98797, and expected-F after isotonic calibration 0.98810.

## 5. Results & Error Analysis

- **F_0.5 Score (macro, out-of-fold, full train, 5 folds):** 0.98811. US 0.98826, India 0.98789.
  - By number of true matches: 0 → 0.9868, 1 → 0.9607, 2 → 0.9865, 3 → 0.9896, 4+ → 0.9912.
- **Public leaderboard:** 0.979432 (first full run) → 0.980602 (word-change features) → 0.981228 (recall pack) → 0.984561 (France self-training) → **0.985** (M16 on US/India, final).
  - An upload with France's predictions emptied (0.84769) showed US/India on test at about 0.987, the same as CV, and France at about 0.944. France self-training raised France to about 0.968.
  - The full M16 model on France scored lower (0.984) than keeping France's M12 self-trained model.
- **Loss decomposition** (1 − F0.5 = 0.01189):

  | Bucket | Loss |
  |---|---|
  | missed matches on multi-match entities | 0.00806 |
  | missed single matches | 0.00184 |
  | wrong matches on multi-match entities | 0.00097 |
  | a match predicted for a true singleton | 0.00074 |
  | wrong single match | 0.00029 |

  46.6% of the loss sits on entities that lost a true pair before Stage 3 (47.5% before M12's recall work).
- **Common false positives (wrong merges):** 13.6K on 7.4M predicted matches.
  - 7.3K are sibling look-alikes: the S1 name copied with an added legal form and a moved house number (`Mize & Brown` → `Mize & Brown Corp`, 4054 Lloyd Station Rd), or a native-script copy with a different legal form (`… Private Limited` vs `… एलएलपी`).
  - 3.9K are records that belong to another S1 with the same name.
- **Common false negatives (missed matches):** 238K.
  - 126K were lost before the model (see section 3).
  - 73K are empty-address records whose name is shared by several S1. They are mostly irreducible: a copy of a name shared by 6+ S1 is true only 9% of the time.
  - 14K are alias-only names (the only evidence is the address).
  - 7K are native-script names with an untranslated word.

## 6. Conclusion

A recall-first blocking stage, sibling-aware pair features, one-owner graph reasoning and an expected-F0.5 decision reach 0.987 macro F0.5 on the full training data.

- The largest remaining losses are pairs lost before the model and empty-address records with shared names.
- The unseen country was the largest leaderboard gap. Self-training its word tables on confident predictions recovers most of what a supervised model gains in-country.
- Lessons:
  - Measure where true pairs are lost at every stage before tuning the model.
  - A plain tie-break in a state vote cost thousands of pairs.
  - Label-free statistics transfer across languages better than a small text model: a fine-tuned multilingual cross-encoder transferred worse than the GBDT (0.922 vs 0.946 on the proxy) and was dropped.

---

## Appendix

### A. Code Artefacts

The package is `code/business_entity_resolution/`: source in `src/ber/`, plus `README.md`, `requirements.txt`, `configs/` and `tests/`.

- **Entry point.** Run from the folder that contains `dataset/`:

  ```
  pip install -r code/business_entity_resolution/requirements.txt
  pip install -e code/business_entity_resolution
  python -m ber run-all --config code/business_entity_resolution/configs/default.yaml
  ```

  This writes `output/candidate_pairs.tsv` (Stage 2) and `output/matching_results.tsv` (Stage 5).
- **How it runs.**
  - Each step runs in its own process and hands over parquet files.
  - Steps are idempotent (skipped when their outputs are up to date) and deterministic (seed 42, `PYTHONHASHSEED=0`, sorted outputs).
  - Runtime is about 6–7 h on a 12-thread, 23 GB laptop; peak RAM is about 16 GB.
- **Modules.**
  - `normalize/`: names, addresses, native script, states.
  - `retrieve/`: tokens, TF-IDF top-k, partitions, address channel.
  - `prune/`: the cheap pruner features.
  - `features/`: strings, numbers, sibling, vocabulary, word changes, log-odds, substitutions, competition.
  - `graph/`: graph features.
  - `decide/`: one owner and expected-F.
  - `evaluate/`: scorer and metrics.
  - `pipeline/`: one module per command.
  - `package/`: output writer and zipper.
- **Models.** No pretrained model weights are used; every model is a LightGBM trained from scratch on the challenge data. A multilingual cross-encoder (intfloat/multilingual-e5-small, MIT, 118M parameters) was evaluated and dropped, and is not part of the pipeline.
- **Libraries.** polars, numpy, scipy, scikit-learn, LightGBM, rapidfuzz, indic-transliteration, PyYAML (MIT, BSD or Apache-2.0).
- **External data.** No lookups of any kind.

### B. Additional Results

**Development history (out-of-fold macro F0.5):**

| Step | Score |
|---|---|
| Base features, quick LightGBM (dev slice) | 0.964 |
| + sibling-aware features (dev) | 0.9846 |
| + stage 4 graph model (dev) | 0.9859 |
| Full data, 5 folds, 40% of S1 for training (M10) | 0.98684 |
| + word-change features, 100% of S1 (m12-02) | 0.98743 (LB 0.980602) |
| + recall pack (M12, full data) | 0.98781 |
| + France self-training, 2 rounds | 0.98781 (LB 0.984561) |
| + M16 on US/India: finer legal classes, lift features, CatBoost average (final submission) | **0.98811** (LB 0.985; full M16 incl. France 0.984) |

**Hand-written lists** (the rules allow them):

- **Legal forms, US and India:** inc incorporated llc ltd limited pvt private corp corporation co company lp llp lllp pllc pc plc pa pty public gmbh ag bv nv ltda
- **Legal forms, France:** sarl sas sasu eurl ei sa snc sci selarl scop gie scm earl gaec ets etablissements etablissement
- **Legal classes:**
  - LLC: llc pllc sarl eurl selarl gmbh bv
  - CORP: inc incorporated corp corporation sas sasu ag nv
  - LTD: ltd limited ltda
  - PVT: pvt private pty
  - PUBLIC: plc public sa
  - PARTNERSHIP: lp llp lllp snc
  - PROF: pc pa scm
  - CO: co company
  - SOLE: ei
  - PROPERTY: sci
  - COOP: scop
  - GROUP: gie
  - FARM: earl gaec
  - ESTAB: ets etablissements etablissement
- **Honorifics** (removed from names): shri sri smt mr mrs ms dr kumari messrs, and the `M/s` prefix. Name stop word: the.
- **Null tokens** (removed from addresses): null n/a na none nil nan unknown, and `<NULL>`.
- **Street canon:**
  - US: street/str/saint/st → st; road → rd; avenue/av → ave; drive → dr; lane → ln; court → ct; boulevard/bd → blvd; place → pl; highway → hwy; parkway → pkwy; circle → cir; trail → trl; terrace → ter; square → sq; mount → mt; north/south/east/west (and combinations) → n s e w ne nw se sw; route → rte; point → pt; suite → ste; apartment → apt; building → bldg; floor/flr → fl; number/nos → no.
  - France: rue/r → rue; allee → all; chemin/chem → che; impasse → imp; quai → qu; faubourg → fg; residence → res; passage → pass; lotissement → lot; cours → crs; `N°`/`Nº` dropped.
- **Ordinals:** first … twelfth, premier, premiere → digits; 1st/2nd/3rd/4th/1er/2eme → digits.
- **Generic address words** (not retrieval tokens): st rd ave dr ln ct blvd pl hwy pkwy cir trl ter sq mt n s e w ne nw se sw rte way pt ste apt bldg fl unit no h hno plot shop flat door house near opp road nagar colony floor sector village post dist tq taluk district tehsil city rue all che imp qu fg res pass lot crs de du des la le les bis
- **Name stop words** (retrieval): and of the for in at by on de la le du des et a an
- **State lists:** the 50 US state codes plus DC and PR; the Indian state and union-territory names (including old names such as Orissa and Uttaranchal); the 13 French regions. These are used only to read an S1's own (clean) state.
- **Sibling and noise vocabularies:** learned without labels by `features/vocab.py` on each country's records (see section 2.1). They are not hand-written.
