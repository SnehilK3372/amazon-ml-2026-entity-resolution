"""Reference Stage 2 pruner: a cheap GBDT on retrieval signals and set overlaps -> candidate_pairs.

Keep Stage 2 visibly cheaper than Stage 3, because reviewers read candidate_pairs.tsv as the
blocking output: no rapidfuzz, no transformers, no stage-3 model here.

Measured on the dev slice. The Stage 1 input was channel A@30 by state + A@5 no-state + B@10 + C@3,
giving PC 0.9926 at 54.6 candidates per S1. Pruner = LightGBM, 63 leaves, 150 rounds, 2-fold
out-of-fold.

With CHEAP_FEATURES (retrieval, competition, house codes, state, token Jaccards):

    m   tau     cap   Stage 1 true pairs kept   PC overall   candidates / S1
    3   0.002   15    99.35%                    0.9861       5.9
    4   0.002   15    99.47%                    0.9873       6.1
    6   0.002   15    99.63%                    0.9889       6.5
    8   0.002   15    99.73%                    0.9899       6.7   <- default
    8   0.0005  15    99.76%                    0.9902       8.1

Without the two Jaccard features, m=6 kept only 99.49% at 7.5 per S1, so keep them.
Every 1% of true pairs lost costs about 0.003 of the reachable F0.5. Choose the final operating
point by the M8 F0.5, not by size.
"""
from __future__ import annotations

import polars as pl

CHEAP_FEATURES = ["cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "n_channels", "gap1", "rrk",
                  "n_s1_for_rec", "rec_best", "gap2", "ncand", "hc_exact", "hc_any", "dg_first",
                  "b_empty_addr", "st_eq", "n_jacc", "a_jacc"]


def cheap_pair_features(pairs: pl.DataFrame, s1: pl.DataFrame, recs: pl.DataFrame,
                        chunk: int = 2_000_000) -> pl.DataFrame:
    """Set-overlap features computed with polars list operations only.

    pairs: id1, id2 (+ retrieval and competition columns).
    s1 / recs: rid, hcodes, state, name_variants, atoks (+ addr_raw for records).
    """
    a = s1.select(pl.col("rid").alias("id1"), pl.col("hcodes").alias("a_hc"), pl.col("state").alias("a_st"),
                  pl.col("name_variants").alias("a_nv"), pl.col("atoks").alias("a_at"))
    b = recs.select(pl.col("rid").alias("id2"), pl.col("hcodes").alias("b_hc"), pl.col("state").alias("b_st"),
                    pl.col("name_variants").alias("b_nv"), pl.col("atoks").alias("b_at"),
                    (pl.col("addr_raw") == "").cast(pl.Float32).alias("b_empty_addr"))
    out = []
    for i in range(0, pairs.height, chunk):
        x = pairs.slice(i, chunk).join(a, on="id1", how="left").join(b, on="id2", how="left")
        x = x.with_columns(pl.col("a_nv").list.join(" ").str.split(" ").list.unique().alias("a_nt"),
                           pl.col("b_nv").list.join(" ").str.split(" ").list.unique().alias("b_nt"))
        x = x.with_columns(
            pl.col("a_hc").list.set_intersection(pl.col("b_hc")).list.len().cast(pl.Float32).alias("hc_exact"),
            ((pl.col("a_hc").list.len() > 0) & (pl.col("b_hc").list.len() > 0)).cast(pl.Float32).alias("hc_any"),
            pl.when((pl.col("a_hc").list.len() == 0) | (pl.col("b_hc").list.len() == 0)).then(-1)
              .otherwise(pl.col("b_hc").list.contains(pl.col("a_hc").list.first()).cast(pl.Int32))
              .cast(pl.Float32).alias("dg_first"),
            pl.when(pl.col("a_st").is_null() | pl.col("b_st").is_null()).then(-1)
              .otherwise((pl.col("a_st") == pl.col("b_st")).cast(pl.Int32)).cast(pl.Float32).alias("st_eq"),
            (pl.col("a_nt").list.set_intersection(pl.col("b_nt")).list.len()
             / pl.max_horizontal(pl.col("a_nt").list.set_union(pl.col("b_nt")).list.len(), 1)).cast(pl.Float32).alias("n_jacc"),
            (pl.col("a_at").list.set_intersection(pl.col("b_at")).list.len()
             / pl.max_horizontal(pl.col("a_at").list.set_union(pl.col("b_at")).list.len(), 1)).cast(pl.Float32).alias("a_jacc"),
        ).drop(["a_hc", "b_hc", "a_st", "b_st", "a_nv", "b_nv", "a_at", "b_at", "a_nt", "b_nt"])
        out.append(x)
    return pl.concat(out)


def select(scored: pl.DataFrame, m: int = 8, tau: float = 0.002, cap: int = 15, col: str = "s") -> pl.DataFrame:
    """Keep a pair if it is among the record's top-m S1 entities, scores >= tau, and is
    within the S1 entity's top `cap`."""
    s = scored.with_columns(
        pl.col(col).rank("ordinal", descending=True).over("id2").alias("_crank"),
        pl.col(col).rank("ordinal", descending=True).over("id1").alias("_erank"))
    return s.filter((pl.col("_crank") <= m) & (pl.col(col) >= tau) & (pl.col("_erank") <= cap)).drop("_crank", "_erank")


def grid(scored: pl.DataFrame, gt: pl.DataFrame, n_s1: int, ms=(3, 4, 6, 8), taus=(0.0005, 0.002),
         caps=(15, 25), col: str = "s") -> pl.DataFrame:
    """Candidate-completeness-vs-size table for the methodology document.

    Pick the smallest size whose final F0.5 is within 0.0005 of the best.
    """
    total = gt.join(scored.select("id1", "id2"), on=["id1", "id2"]).height
    rows = []
    for m in ms:
        for t in taus:
            for c in caps:
                k = select(scored, m, t, c, col)
                kept = gt.join(k.select("id1", "id2"), on=["id1", "id2"]).height
                rows.append({"m": m, "tau": t, "cap": c, "kept_of_stage1": kept / max(total, 1),
                             "pc_all": kept / max(gt.height, 1), "size_per_s1": k.height / n_s1})
    return pl.DataFrame(rows).sort("size_per_s1")
