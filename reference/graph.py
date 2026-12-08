"""Reference Stage 4 graph / competition features (tested on the challenge data).

Input: stage-3 OUT-OF-FOLD probabilities p1 for every candidate pair (id1 = S1, id2 = record).
Measured: stage-2 GBDT on [stage-3 features + these] lifted the dev-slice macro F0.5
from 0.9801 to 0.9823 (older candidate set) and from 0.9840 to 0.9859 in example_dev_pipeline.py
(consensus-number ties go to the S1's own number). Most useful: g_cmargin (p minus the record's best OTHER S1),
g_cmax, g_crank; then cluster consistency (g_fn_eq / g_fn_ne / g_cons_eq, g_ads_max).
Two-hop "support" helped little but is cheap.

records: DataFrame with rid, name_variants, atoks, hcodes, addr_raw
s1:      DataFrame with rid, hcodes
"""
from __future__ import annotations

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from normalize import first_number


def graph_features(O: pl.DataFrame, records: pl.DataFrame, s1: pl.DataFrame,
                   member_p: float = 0.5, top_n: int = 12, chunk: int = 2_000_000) -> pl.DataFrame:
    O = O.select("id1", "id2", pl.col("p1"))
    O = O.with_columns(
        pl.col("p1").rank("ordinal", descending=True).over("id1").alias("g_erank"),
        pl.col("p1").max().over("id1").alias("g_emax"),
        (pl.col("p1") > 0.5).sum().over("id1").alias("g_en05"),
        pl.col("p1").sum().over("id1").alias("g_esum"),
        pl.col("p1").rank("ordinal", descending=True).over("id2").alias("g_crank"),
        pl.col("p1").max().over("id2").alias("g_cmax"),
        (pl.col("p1") > 0.5).sum().over("id2").alias("g_cn05"),
        pl.col("p1").sum().over("id2").alias("g_csum"),
    )
    sec_e = O.filter(pl.col("g_erank") == 2).select("id1", pl.col("p1").alias("g_e2"))
    sec_c = O.filter(pl.col("g_crank") == 2).select("id2", pl.col("p1").alias("g_c2"))
    O = (O.join(sec_e, on="id1", how="left").join(sec_c, on="id2", how="left")
         .with_columns(pl.col("g_e2").fill_null(0), pl.col("g_c2").fill_null(0)))
    O = O.with_columns(pl.when(pl.col("g_crank") == 1).then(pl.col("p1") - pl.col("g_c2"))
                       .otherwise(pl.col("p1") - pl.col("g_cmax")).alias("g_cmargin"))
    R = pl.DataFrame({
        "rid": records["rid"],
        "nm": [v[0] if v else "" for v in records["name_variants"].to_list()],
        "ad": [" ".join(a) for a in records["atoks"].to_list()],
        "fn": [first_number(h) for h in records["hcodes"].to_list()],
    })
    # members M_e = confident candidates of e; targets = top_n candidates of e
    M = O.filter(pl.col("p1") >= member_p).select("id1", pl.col("id2").alias("m"), pl.col("p1").alias("pm"))
    T = O.filter(pl.col("g_erank") <= top_n).select("id1", "id2")
    PP = T.join(M, on="id1").filter(pl.col("id2") != pl.col("m"))
    parts = []
    for i in range(0, PP.height, chunk):
        ch = (PP.slice(i, chunk)
              .join(R.rename({"rid": "id2", "nm": "nm_c", "ad": "ad_c", "fn": "fn_c"}), on="id2")
              .join(R.rename({"rid": "m", "nm": "nm_m", "ad": "ad_m", "fn": "fn_m"}), on="m"))
        ns = process.cpdist(ch["nm_c"].to_list(), ch["nm_m"].to_list(), scorer=fuzz.token_set_ratio, workers=2)
        ads = process.cpdist(ch["ad_c"].to_list(), ch["ad_m"].to_list(), scorer=fuzz.token_set_ratio, workers=2)
        ch = ch.select("id1", "id2", "pm", "fn_c", "fn_m").with_columns(
            pl.Series("ns", ns.astype(np.float32)), pl.Series("ads", ads.astype(np.float32)))
        ch = ch.with_columns(((pl.col("fn_c") != "") & (pl.col("fn_c") == pl.col("fn_m"))).alias("fn_eq"),
                             ((pl.col("fn_c") != "") & (pl.col("fn_m") != "") & (pl.col("fn_c") != pl.col("fn_m"))).alias("fn_ne"))
        parts.append(ch.group_by(["id1", "id2"]).agg(
            pl.len().alias("g_nm"), pl.col("ns").max().alias("g_ns_max"), pl.col("ns").mean().alias("g_ns_mean"),
            pl.col("ads").max().alias("g_ads_max"), pl.col("ads").mean().alias("g_ads_mean"),
            pl.col("fn_eq").sum().alias("g_fn_eq"), pl.col("fn_ne").sum().alias("g_fn_ne"),
            pl.min_horizontal(pl.col("pm"), pl.col("ns") / 100 * pl.col("ads") / 100).max().alias("g_support")))
    G = (pl.concat(parts).group_by(["id1", "id2"]).agg(
        pl.col("g_nm").sum(), pl.col("g_ns_max").max(), pl.col("g_ns_mean").mean(), pl.col("g_ads_max").max(),
        pl.col("g_ads_mean").mean(), pl.col("g_fn_eq").sum(), pl.col("g_fn_ne").sum(), pl.col("g_support").max())
        if parts else None)
    # consensus house number of each S1 cluster = most common first number over S1 + members
    s1fn = pl.DataFrame({"id1": s1["rid"], "fn": [first_number(h) for h in s1["hcodes"].to_list()],
                         "is_s1": 1})
    MM = M.join(R.select(pl.col("rid").alias("m"), "fn"), on="m").select("id1", "fn", pl.lit(0).alias("is_s1"))
    MM = pl.concat([MM, s1fn], how="vertical_relaxed").filter(pl.col("fn") != "")
    cons = (MM.group_by(["id1", "fn"]).agg(pl.len(), pl.col("is_s1").max())
            .sort(["len", "is_s1", "fn"], descending=[True, True, False])     # ties: the S1's own number wins
            .unique("id1", keep="first").select("id1", "fn", "len")
            .rename({"fn": "cons_fn", "len": "cons_n"}))
    if G is not None:
        O = O.join(G, on=["id1", "id2"], how="left")
    O = (O.join(cons, on="id1", how="left")
         .join(R.select(pl.col("rid").alias("id2"), pl.col("fn").alias("fn_c")), on="id2", how="left"))
    O = O.with_columns(
        pl.when(pl.col("fn_c") == "").then(-1).when(pl.col("cons_fn").is_null()).then(-2)
        .otherwise((pl.col("fn_c") == pl.col("cons_fn")).cast(pl.Int32)).alias("g_cons_eq"),
        pl.col("cons_n").fill_null(0)).drop(["fn_c", "cons_fn"])
    return O.with_columns([pl.col(c).cast(pl.Float32) for c in O.columns if c not in ("id1", "id2")])
