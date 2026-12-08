"""Log-odds features of added/removed name words and of the legal-form pair [SIB].

The tables are learned from labels, so a pair only ever gets values from tables fit on other pairs:
other folds on train (out-of-fold), all train pairs for test, the source country for LOCO.
"""
from __future__ import annotations

import polars as pl

from .sibling import apply_logodds, legal_pair_table, logodds_table

LO = ["ext_lo_sum", "ext_lo_min", "mis_lo_sum", "mis_lo_min", "lgp_lo"]


def lo_tables(train: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """train: y, n_tsr_max, ext, mis, lgp."""
    return {"ext": logodds_table(train, "ext"), "mis": logodds_table(train, "mis"), "lgp": legal_pair_table(train)}


def apply_lo(pairs: pl.DataFrame, t: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """pairs: id1, id2, ext, mis, lgp -> id1, id2, LO (sorted by id1, id2)."""
    x = apply_logodds(pairs.select("id1", "id2", "ext", "mis", "lgp"), "ext", t["ext"], "ext_lo")
    x = apply_logodds(x, "mis", t["mis"], "mis_lo")
    x = x.join(t["lgp"], on="lgp", how="left").with_columns(pl.col("lgp_lo").fill_null(0))
    return x.select("id1", "id2", *[pl.col(c).cast(pl.Float32) for c in LO]).sort(["id1", "id2"])


def oof_lo(S: pl.DataFrame) -> pl.DataFrame:
    """Out-of-fold: each fold's pairs get tables fit on the other folds. S: id1, id2, y, fold, n_tsr_max, ext, mis, lgp."""
    folds = sorted(S["fold"].unique().to_list())
    return pl.concat([apply_lo(S.filter(pl.col("fold") == k), lo_tables(S.filter(pl.col("fold") != k))) for k in folds]).sort(["id1", "id2"])
