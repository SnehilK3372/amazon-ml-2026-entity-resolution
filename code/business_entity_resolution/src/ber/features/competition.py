"""Competition features: how a pair's score compares with its S1's and its record's other pairs.

Ported verbatim from reference/features.py (lines 250-259); do not change behaviour here.
"""
from __future__ import annotations

import polars as pl


def competition_features(cands: pl.DataFrame, score: str = "cos_a") -> pl.DataFrame:
    """Per-pair competition signals from a retrieval score (null scores -> 0)."""
    c = cands.with_columns(pl.col(score).fill_null(0.0).alias("_s"))
    return c.with_columns(
        (pl.col("_s").max().over("id1") - pl.col("_s")).alias("gap1"),
        pl.col("_s").rank("ordinal", descending=True).over("id2").alias("rrk"),
        pl.len().over("id2").alias("n_s1_for_rec"),
        pl.col("_s").max().over("id2").alias("rec_best"),
        pl.len().over("id1").alias("ncand"),
    ).with_columns((pl.col("rec_best") - pl.col("_s")).alias("gap2")).drop("_s")
