# Value of fixing each error bucket perfectly (full train, out-of-fold): macro F0.5 if that bucket were right.
# Run tools/diag/lost_pairs.py first. usage: python tools/diag/bucket_value.py (from the repo root)
"""Value of fixing each error bucket perfectly (full train, out-of-fold, final m12-07 run): macro F0.5 if that bucket were right."""
import sys
import polars as pl
sys.stdout.reconfigure(encoding="utf-8")
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200)
W = "work/full"
gt = pl.read_parquet("work/shared/train/gt_pairs.parquet").with_columns(pl.lit(1, pl.Int8).alias("y"))
M = pl.read_parquet(f"{W}/train/matches.parquet", columns=["id1", "id2"]).with_columns(pl.lit(1, pl.Int8).alias("m"))
C2 = pl.read_parquet(f"{W}/train/cand_stage2.parquet", columns=["id1", "id2"]).with_columns(pl.lit(1, pl.Int8).alias("c"))
R = pl.read_parquet(f"{W}/train/records.parquet", columns=["rid", "source", "country"])
S1 = R.filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country")
FP = M.join(gt, on=["id1", "id2"], how="anti")
FN = gt.join(M, on=["id1", "id2"], how="anti").join(C2, on=["id1", "id2"], how="left")
FNc, FNl = FN.filter(pl.col("c") == 1), FN.filter(pl.col("c").is_null())
X = (pl.scan_parquet(f"{W}/train/feats3/*.parquet").select("id1", "id2", "n_tsr_max", "a_tsr", "b_empty_addr", "b_native", "hn_rel",
                                                        "wc_add_content", "wc_mis_content", "wc_add_sib", "legal_cls_rel", "rec_name_s1cnt")
     .join(pl.concat([FP.select("id1", "id2"), FNc.select("id1", "id2")]).lazy(), on=["id1", "id2"], how="semi").collect())
P4 = pl.read_parquet(f"{W}/train/p_stage4.parquet", columns=["id1", "id2", "p"])
owned = gt.select(pl.col("id2").unique()).with_columns(pl.lit(True).alias("owned"))
taken = M.select(pl.col("id2"), pl.col("id1").alias("taker"))
FP = FP.join(X, on=["id1", "id2"], how="left").join(owned, on="id2", how="left").with_columns(pl.col("owned").fill_null(False))
FNc = (FNc.join(X, on=["id1", "id2"], how="left").join(taken, on="id2", how="left").with_columns(pl.col("taker").is_not_null().alias("taken"))
       .join(P4, on=["id1", "id2"], how="left"))
fpcat = (pl.when(pl.col("owned")).then(pl.lit("FP: record of another owner"))
         .when((pl.col("n_tsr_max") >= 85) & ((pl.col("a_tsr") >= 70) | (pl.col("b_empty_addr") == 1))).then(pl.lit("FP: sibling look-alike"))
         .when(pl.col("b_empty_addr") == 1).then(pl.lit("FP: empty address")).otherwise(pl.lit("FP: other")))
FP = FP.with_columns(fpcat.alias("cat"))
fncat = (pl.when(pl.col("taken")).then(pl.lit("FN cand: record given to another S1"))
         .when(pl.col("n_tsr_max") < 50).then(pl.lit("FN cand: alias only"))
         .when((pl.col("b_empty_addr") == 1) & (pl.col("rec_name_s1cnt") >= 2)).then(pl.lit("FN cand: empty address, name on 2+ S1"))
         .when(pl.col("b_empty_addr") == 1).then(pl.lit("FN cand: empty address, name on 1 S1"))
         .when(pl.col("b_native") == 1).then(pl.lit("FN cand: native script"))
         .when(pl.col("wc_add_content") + pl.col("wc_mis_content") > 0).then(pl.lit("FN cand: content word changed"))
         .otherwise(pl.lit("FN cand: other")))
FNc = FNc.with_columns(fncat.alias("cat"))
L = pl.read_parquet(f"{W}/probe/lost_pairs_v2.parquet", columns=["id1", "id2", "stage", "strel", "empty_addr", "share"])
FNl = FNl.join(L, on=["id1", "id2"], how="left").with_columns(
    pl.when(pl.col("empty_addr") == 1).then(pl.concat_str([pl.lit("lost "), pl.col("stage"), pl.lit(": empty address, owner name on "), pl.col("share"), pl.lit(" S1")]))
    .otherwise(pl.concat_str([pl.lit("lost "), pl.col("stage"), pl.lit(": with address ("), pl.col("strel"), pl.lit(" state)")])).alias("cat"))
base = (S1.join(gt.group_by("id1").len("G"), on="id1", how="left").join(M.group_by("id1").len("P"), on="id1", how="left")
        .join(M.join(gt, on=["id1", "id2"]).group_by("id1").len("TP"), on="id1", how="left").fill_null(0))


def macro(dTP=None, dP=None):
    e = base
    if dTP is not None:
        e = e.join(dTP.rename({"n": "dtp"}), on="id1", how="left")
    if dP is not None:
        e = e.join(dP.rename({"n": "dp"}), on="id1", how="left")
    e = e.with_columns(pl.col("TP") + (pl.col("dtp").fill_null(0) if dTP is not None else 0), pl.col("P") + (pl.col("dp").fill_null(0) if dP is not None else 0))
    f = (pl.when((pl.col("G") == 0) & (pl.col("P") == 0)).then(1.0).when((pl.col("G") == 0) | (pl.col("P") == 0)).then(0.0)
         .otherwise(1.25 * pl.col("TP") / (0.25 * pl.col("G") + pl.col("P"))))
    return e.select(f.mean()).item()


f0 = macro()
rows = []
for cat, g in FP.group_by("cat"):
    rows.append((cat[0], g.height, macro(dP=g.group_by("id1").agg((-pl.len().cast(pl.Int64)).alias("n")))))
for src in (FNc, FNl):
    for cat, g in src.group_by("cat"):
        n = g.group_by("id1").agg(pl.len().cast(pl.Int64).alias("n"))
        rows.append((cat[0], g.height, macro(dTP=n, dP=n)))
T = pl.DataFrame(rows, schema=["bucket", "pairs", "f_if_fixed"], orient="row").with_columns((pl.col("f_if_fixed") - f0).round(5).alias("gain"), (pl.col("gain") * 0.85 if False else pl.lit(0)).alias("_"))
T = T.drop("_").with_columns((pl.col("gain") * 0.85).round(5).alias("lb_gain_at_85pct")).sort("gain", descending=True)
print(f"macro F0.5 now {f0:.5f} (US+India out-of-fold)")
print(T)
print("all FPs fixed:", round(macro(dP=FP.group_by("id1").agg((-pl.len().cast(pl.Int64)).alias("n"))) - f0, 5),
      " all candidate FNs fixed:", round(macro(dTP=FNc.group_by("id1").agg(pl.len().cast(pl.Int64).alias("n")), dP=FNc.group_by("id1").agg(pl.len().cast(pl.Int64).alias("n"))) - f0, 5),
      " all lost pairs fixed:", round(macro(dTP=FNl.group_by("id1").agg(pl.len().cast(pl.Int64).alias("n")), dP=FNl.group_by("id1").agg(pl.len().cast(pl.Int64).alias("n"))) - f0, 5))
print("\nmissed candidate pairs by stage-4 p:")
print(FNc.with_columns(pl.col("p").cut([0.05, 0.2, 0.4, 0.6], labels=["<0.05", "0.05-0.2", "0.2-0.4", "0.4-0.6", ">0.6"]).alias("pb")).group_by("pb").len().sort("pb"))
FP.write_parquet(f"{W}/probe/fp_v2.parquet"); FNc.write_parquet(f"{W}/probe/fnc_v2.parquet")
