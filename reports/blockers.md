# Blockers

## M9 — French uncertain pairs above 0.3 per S1; the simulator does not transfer (2026-09-26)

**What failed** (dev slice; France = the Pays de la Loire test region, 72,734 S1, no labels):

- French uncertain pairs (0.1 < p < 0.9 after one owner): **0.43 per S1** after stage 4 (0.44 after stage 3 T) against the target ≤ 0.3. Model F on the same French pairs: 0.59 [audit 0.66]. US/India: 0.11 / 0.13.
- Simulator, validated by simulated LOCO (T trained on real US + synthetic India, scored on real India; keep only if it recovers ≥ 1/3 of the gap):
  - baseline (US only) 0.94492; T in-country on India 0.97895; needed ≥ 0.95626.
  - attempt 1 (Appendix D rates, US house-number changes for siblings): all synthetic rows 0.94364, 30% of rows 0.94247 → −3.8% of the gap.
  - attempt 2 (house-number relations learned without labels from the target country: Indian siblings are 33% `first_in+extra`, 24% last digit changed, 22% small delta; Indian noise-word pairs 70% exact): all synthetic 0.93726, 30% 0.94239 → −7.4%.
  - Both reduce India's uncertain pairs a little (0.48 → 0.44–0.45 per S1) but lower F0.5. The simulator is therefore **not used** for France (PLAN.md M9 rule).

**What is fine** (`reports/metrics/dev_france_checks.json`): France predicts 3.34 matches per S1 [3.2–3.6] and 5.25% empty [4.5–7%]; 1.5% of French matches add a sibling word or move the house number (India 1.7%, US 2.9%), so model T does not over-accept French siblings; the French unsupervised vocabulary equals the audit's (holding, distribution, developpement, participations, international, france, groupe; noise fils, cie, associes, services); 50 random French decisions show no pipeline bug.

**Hypotheses:**

1. Synthetic pairs sit in a different candidate context. A synthetic set has no unrelated distractors and ~5.3 records per S1 generated from each S1 alone, so the retrieval and competition features (s2, gap1, rrk, n_s1_for_rec, and the per-country percentile copies), which carry most of T's gain (s2 46%, pct_s2 25%), follow a different distribution from real India. The model learns synthetic-specific shortcuts.
2. Noise operations are drawn independently at marginal rates. Real noise is correlated (source-specific formats, several operations together), so synthetic positives and siblings overlap in ways real data does not (e.g. a positive with a dropped digit and a swapped legal form looks like a sibling).
3. India-specific noise the US-fit simulator cannot know (native-script names, 23% of India S2) is missing from synthetic India. A simulator fit on US only cannot reproduce it, by construction.
4. Part of the French uncertainty may be structural rather than error. French names are a stem plus one generic word, many S1 share one address (e.g. "Maison des Associations"), and a generic-word swap at the same number is ambiguous by construction. The healthy structure checks above are consistent with this.

**Possible next steps (not done):** inject synthetic records into the real target pool so retrieval and competition features keep their real distribution (train only on the synthetic pairs); importance-weight US+India training rows toward the French feature distribution; France-specific calibration of T so predicted matches per S1 and empty share match US/India; revisit after M10's full-data T (3× the training data).
