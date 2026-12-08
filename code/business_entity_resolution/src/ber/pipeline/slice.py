"""slice: the dev slice (configs with a `slice` block only) -> {work}/{split}/slice.parquet (rid).

Runs before normalize: the slice needs only states, and normalization is per record, so slicing
first gives the same records.parquet without normalizing the full data. On test it also writes the
sliced TSVs to {work}/test/tsv/ so the validator can check dev outputs.
"""
from __future__ import annotations

import polars as pl

from ..dev.slice import build_slice
from ..io import shared, skip, work, write_json, write_parquet, metrics_path
from ..log import log


def run(cfg: dict, split: str) -> dict:
    if not cfg.get("slice"):
        log("no slice in this config: nothing to do")
        return {}
    raw, st, gtp = shared(cfg, split, "raw.parquet"), shared(cfg, split, "states.parquet"), shared(cfg, "train", "gt_pairs.parquet")
    out = work(cfg, split, "slice.parquet")
    if skip(cfg, [out], [raw, st] + ([gtp] if split == "train" else [])):
        return {}
    narrow = pl.read_parquet(raw, columns=["rid", "source", "country"]).join(pl.read_parquet(st), on="rid", how="left")
    gt = pl.read_parquet(gtp) if split == "train" else None
    s1, recs = build_slice(narrow.filter(pl.col("source") == 1), narrow.filter(pl.col("source") != 1).drop("source"),
                           gt, states=cfg["slice"]["states"], seed=cfg["slice"]["seed"])
    keep = pl.concat([s1.select("rid"), recs.select("rid")]).sort("rid")
    write_parquet(keep, out)

    m = {"s1": s1.height, "s1_by_country": dict(s1.group_by("country").len().sort("country").iter_rows()),
         "records": recs.height, "records_with_state": float(recs["state"].is_not_null().mean())}
    if gt is not None:
        g = gt.join(s1.select(pl.col("rid").alias("id1"), "state"), on="id1").join(
            recs.select(pl.col("rid").alias("id2"), pl.col("state").alias("state_r")), on="id2")
        m |= {"true_pairs": g.height, "true_pairs_state_accuracy": float((g["state"] == g["state_r"]).drop_nulls().mean())}
    else:                                                    # sliced TSVs: a test dir for the validator
        rows = pl.read_parquet(raw).join(keep, on="rid", how="semi").sort("rid")
        d = work(cfg, "test", "tsv")
        d.mkdir(parents=True, exist_ok=True)
        for i in (1, 2, 3):
            (rows.filter(pl.col("source") == i)
             .select("entity_id", pl.col("name_raw").alias("business_name"), pl.col("addr_raw").alias("business_address"), "country")
             .write_csv(d / f"test_source{i}.tsv", separator="\t", quote_style="never"))
    write_json(m, metrics_path(cfg, f"slice_{split}"))
    log(m)
    return {"rows_in": narrow.height, "rows_out": keep.height}
