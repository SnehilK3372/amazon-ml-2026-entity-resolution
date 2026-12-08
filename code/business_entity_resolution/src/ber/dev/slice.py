"""Build the development slice used throughout the audit (fast iteration, realistic density).

Train slice = every S1 entity whose state is in DEV_STATES, plus:
  * every S2/S3 record matched to one of those S1 entities,
  * every S2/S3 record whose assigned state is in DEV_STATES (distractors, other owners),
  * records with NO assignable state, sampled at the slice's share of S1 per country
    (so name-only / empty-address distractor density stays realistic).
Audit sizes: 245,829 S1 (US 89,122, India 156,707), 1,193,728 records, 851,309 true pairs.
The record count moves by about 100 with the learned state map (1,193,779 to 1,194,186 in reruns).
The same rule applied to test gives 187,437 S1 and 1,097,576 records (5.86 records per S1).
"""
from __future__ import annotations

import numpy as np
import polars as pl

DEV_STATES = ["OK", "UT", "KS", "NM", "WV", "Delhi", "Kerala"]


def build_slice(s1: pl.DataFrame, recs: pl.DataFrame, gt_pairs: pl.DataFrame | None = None,
                states=DEV_STATES, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """s1: rid, country, state (+ anything); recs: rid, country, state (null allowed);
    gt_pairs: id1, id2 (train only). Returns (s1_slice, recs_slice)."""
    s1_sl = s1.filter(pl.col("state").is_in(states))
    frac = {c: s1_sl.filter(pl.col("country") == c).height / max(s1.filter(pl.col("country") == c).height, 1)
            for c in s1_sl["country"].unique().to_list()}
    u = np.random.default_rng(seed).random(recs.height)
    r = recs.sort("rid").with_columns(pl.Series("_u", u))      # sorted: the draw must not depend on row order
    cond = pl.col("state").is_in(states)
    for c, f in frac.items():
        cond = cond | (pl.col("state").is_null() & (pl.col("country") == c) & (pl.col("_u") < f))
    if gt_pairs is not None:
        owners = gt_pairs.join(s1_sl.select(pl.col("rid").alias("id1")), on="id1").select(pl.col("id2").alias("rid"))
        cond = cond | pl.col("rid").is_in(owners["rid"].implode())
    return s1_sl, r.filter(cond).drop("_u")
