"""ingest: the six TSVs -> {shared}/{split}/raw.parquet, and the train ground truth -> gt_pairs.parquet."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from ..io import read_tsv, rid_expr, shared, skip, write_parquet
from ..log import log


def read_split(data_dir: Path, split: str) -> pl.DataFrame:
    parts = []
    for i in (1, 2, 3):
        df = read_tsv(data_dir / split / f"{split}_source{i}.tsv")
        assert (df["entity_id"].str.slice(0, 3) == f"S{i}-").all(), f"{split} source {i}: bad ID prefix"
        parts.append(df.with_columns(pl.lit(i, pl.Int8).alias("source")))
    df = (pl.concat(parts).rename({"business_name": "name_raw", "business_address": "addr_raw"})
          .with_columns(rid_expr().alias("rid"))
          .select("rid", "entity_id", "source", "country", "name_raw", "addr_raw").sort("rid"))
    assert df["rid"].n_unique() == df.height, "rid collision"
    assert (df["entity_id"].str.slice(3).cast(pl.Int64) < 1_000_000_000).all(), "numeric ID part >= 1e9"
    return df


def run(cfg: dict, split: str) -> dict:
    D = Path(cfg["data_dir"])
    rows_in = rows_out = 0
    for sp in ("train", "test"):
        out = shared(cfg, sp, "raw.parquet")
        if skip(cfg, [out], [D / sp / f"{sp}_source{i}.tsv" for i in (1, 2, 3)]):
            continue
        df = read_split(D, sp)
        write_parquet(df, out)
        log(sp, dict(df.group_by("source").len().sort("source").iter_rows()))
        rows_in += df.height
        rows_out += df.height
        del df                                   # free train before test is read

    gt_tsv, out = D / "train" / "train_ground_truth.tsv", shared(cfg, "train", "gt_pairs.parquet")
    if not skip(cfg, [out], [gt_tsv]):
        g = read_tsv(gt_tsv)
        gt = (g.select(rid_expr("source1_entity_id").alias("id1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
              .explode("m").filter(pl.col("m") != "")
              .select("id1", rid_expr("m").alias("id2")).sort(["id1", "id2"]))
        assert gt.unique().height == gt.height, "duplicate ground-truth pair"
        write_parquet(gt, out)
        log("gt: S1 rows", g.height, "true pairs", gt.height)
        rows_in += g.height
        rows_out += gt.height
    return {"rows_in": rows_in, "rows_out": rows_out}
