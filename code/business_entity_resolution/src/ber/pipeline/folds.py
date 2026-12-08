"""folds: k-fold assignment by S1 entity, stratified by country x singleton -> {work}/train/folds.parquet.

Every S1 is its own group, so this is GroupKFold by S1. One assignment is used by every stage.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ..io import load_gt, shared, skip, work, write_parquet
from ..log import log


def run(cfg: dict, split: str) -> dict:
    recs, out = work(cfg, "train", "records.parquet"), work(cfg, "train", "folds.parquet")
    if skip(cfg, [out], [recs, shared(cfg, "train", "gt_pairs.parquet")]):
        return {}
    s1 = (pl.scan_parquet(recs).filter(pl.col("source") == 1)
          .select(pl.col("rid").alias("id1"), "country").collect().sort("id1"))
    matched = load_gt(cfg)["id1"].unique().implode()
    u = np.random.default_rng(cfg["seed"]).random(s1.height)       # drawn on rid order: reproducible
    f = (s1.with_columns((~pl.col("id1").is_in(matched)).alias("singleton"), pl.Series("_u", u))
         .sort(["country", "singleton", "_u"])
         .with_columns((pl.int_range(pl.len()).over(["country", "singleton"]) % cfg["n_folds"]).cast(pl.Int8).alias("fold")))
    write_parquet(f.select("id1", "fold").sort("id1"), out)
    log("fold sizes", f.group_by("country", "singleton", "fold").len().sort("country", "singleton", "fold").rows())
    return {"rows_in": s1.height, "rows_out": f.height}
