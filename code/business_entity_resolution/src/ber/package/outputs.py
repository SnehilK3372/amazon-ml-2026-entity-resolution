"""Submission TSVs: one row per S1 entity (empty list allowed), comma-joined S2/S3 IDs, sorted by rid."""
from __future__ import annotations

from pathlib import Path

import polars as pl


def write_id_lists(pairs: pl.DataFrame, records: Path, path: Path, col: str) -> None:
    ids = pl.read_parquet(records, columns=["rid", "entity_id", "source"])
    s1 = ids.filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), pl.col("entity_id").alias("source1_entity_id"))
    rec = ids.filter(pl.col("source") != 1).select(pl.col("rid").alias("id2"), pl.col("entity_id").alias("e2"))
    lists = (pairs.select("id1", "id2").unique().join(rec, on="id2").sort(["id1", "id2"])
             .group_by("id1", maintain_order=True).agg(pl.col("e2").str.join(",").alias(col)))
    out = (s1.join(lists, on="id1", how="left").sort("id1")
           .select("source1_entity_id", pl.col(col).fill_null("")))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path, separator="\t", quote_style="never")
