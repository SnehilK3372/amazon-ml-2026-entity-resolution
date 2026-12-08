# Where true train pairs are lost before the model (stage 1 / stage 2), by state relation, empty address and
# name sharing. usage: python tools/diag/lost_pairs.py [config.yaml]  -> work/full/probe/lost_pairs_v2.parquet
"""Where are true train pairs lost before the model (full data)? Decompose by stage, state relation, address, name sharing."""
import sys
import polars as pl
sys.stdout.reconfigure(encoding="utf-8")
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(200)
from ber import config
from ber.io import load_gt, work
from ber.pipeline.retrieve import stage1_parts

cfg = config.load(sys.argv[1] if len(sys.argv) > 1 else "code/business_entity_resolution/configs/default.yaml")
gt = load_gt(cfg)
R = (pl.scan_parquet(work(cfg, "train", "records.parquet"))
     .select("rid", "source", "country", "state", "empty_addr", "native", pl.col("name_variants").list.first().alias("nm"))
     .collect())
S1 = R.filter(pl.col("source") == 1)
share = S1.group_by("country", "nm").len("n_same")
S1 = S1.join(share, on=["country", "nm"], how="left")
C1 = pl.scan_parquet(stage1_parts(cfg, "train")).select("id1", "id2", "nostate")
f1 = gt.lazy().join(C1, on=["id1", "id2"], how="inner").collect()
S2 = pl.read_parquet(work(cfg, "train", "cand_stage2.parquet"), columns=["id1", "id2"]).with_columns(pl.lit(1).alias("in2"))
G = (gt.join(f1, on=["id1", "id2"], how="left")
     .join(S2, on=["id1", "id2"], how="left")
     .join(S1.select(pl.col("rid").alias("id1"), "country", pl.col("state").alias("st1"), pl.col("nm").alias("nm1"), "n_same"), on="id1")
     .join(R.select(pl.col("rid").alias("id2"), pl.col("state").alias("st2"), "empty_addr", "native", pl.col("nm").alias("nm2")), on="id2"))
G = G.with_columns(
    pl.when(pl.col("nostate").is_null()).then(pl.lit("lost1")).when(pl.col("in2").is_null()).then(pl.lit("lost2")).otherwise(pl.lit("kept")).alias("stage"),
    pl.when(pl.col("st1").is_null() & pl.col("st2").is_null()).then(pl.lit("both_null"))
      .when(pl.col("st1").is_null()).then(pl.lit("s1_null"))
      .when(pl.col("st2").is_null()).then(pl.lit("rec_null"))
      .when(pl.col("st1") == pl.col("st2")).then(pl.lit("same")).otherwise(pl.lit("diff")).alias("strel"),
    (pl.col("nm1") == pl.col("nm2")).alias("same_name"),
    pl.when(pl.col("n_same") == 1).then(pl.lit("1")).when(pl.col("n_same") <= 3).then(pl.lit("2-3")).otherwise(pl.lit("4+")).alias("share"))
print("true pairs", G.height)
print(G.group_by("stage").len().sort("stage"))
print(G.group_by("strel", "stage").len().pivot(on="stage", index="strel", values="len").fill_null(0).sort("strel"))
L = G.filter(pl.col("stage") != "kept")
print(L.group_by("stage", "strel", "empty_addr").len().sort("len", descending=True))
print(L.group_by("stage", "empty_addr", "share").len().sort(["stage", "empty_addr", "share"]))
print(L.group_by("stage", "same_name", "native").len().sort("len", descending=True))
print(L.group_by("stage", "country").len().sort(["stage", "country"]))
import os
os.makedirs("work/full/probe", exist_ok=True)
G.select("id1", "id2", "stage", "strel", "empty_addr", "native", "share", "same_name", "country").write_parquet("work/full/probe/lost_pairs_v2.parquet")
