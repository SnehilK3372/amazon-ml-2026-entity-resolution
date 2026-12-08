"""Channels A, B and C for one (country, state) partition.

Ported verbatim from reference/blocking.py (lines 155-178; relative df caps exposed as parameters); do not change behaviour here.
"""
from __future__ import annotations

import polars as pl

from .tfidf import topk_tfidf
from .tokens import compound_tokens, hash_tokens, name_char_grams


def retrieve_partition(s1: pl.DataFrame, recs: pl.DataFrame, exclude=frozenset(),
                       k_a: int = 50, k_b: int = 10, k_c: int = 3, cap_abs: int | None = 1000,
                       cap_frac_a: float = 0.003, cap_frac_b: float = 0.002) -> pl.DataFrame:
    """All three channels for one partition. Frames need rid, name_variants, domains,
    atoks, hcodes. Returns one row per (id1, id2) with channel signals (null = not hit)."""
    def gen_a(df):
        return (compound_tokens(v, d, a, h, exclude) for v, d, a, h in
                zip(df["name_variants"].to_list(), df["domains"].to_list(), df["atoks"].to_list(), df["hcodes"].to_list()))

    def gen_b(df):
        return (name_char_grams(v, d) for v, d in zip(df["name_variants"].to_list(), df["domains"].to_list()))

    ida, idb = s1["rid"].to_numpy(), recs["rid"].to_numpy()
    q, i, v, r = topk_tfidf(hash_tokens(gen_a(s1)), hash_tokens(gen_a(recs)), k_a, cap_frac=cap_frac_a, cap_abs=cap_abs)
    A = pl.DataFrame({"id1": ida[q], "id2": idb[i], "cos_a": v, "rk_a": r})
    hb_s1, hb_rec = hash_tokens(gen_b(s1)), hash_tokens(gen_b(recs))
    q, i, v, r = topk_tfidf(hb_s1, hb_rec, k_b, cap_frac=cap_frac_b, cap_abs=cap_abs)
    B = pl.DataFrame({"id1": ida[q], "id2": idb[i], "cos_b": v, "rk_b": r})
    q, i, v, r = topk_tfidf(hb_rec, hb_s1, k_c, cap_frac=cap_frac_b, cap_abs=cap_abs)   # reverse: record -> S1
    C = pl.DataFrame({"id1": ida[i], "id2": idb[q], "cos_c": v, "rk_c": r})
    out = (A.join(B, on=["id1", "id2"], how="full", coalesce=True)
            .join(C, on=["id1", "id2"], how="full", coalesce=True))
    return out.with_columns(
        (pl.col("rk_a").is_not_null().cast(pl.Int8) + pl.col("rk_b").is_not_null().cast(pl.Int8)
         + pl.col("rk_c").is_not_null().cast(pl.Int8)).alias("n_channels"))


def retrieve_partition_chunked(s1: pl.DataFrame, recs: pl.DataFrame, exclude=frozenset(), k_a: int = 50, k_b: int = 10,
                               k_c: int = 3, cap_abs: int | None = 1000, cap_frac_a: float = 0.003,
                               cap_frac_b: float = 0.002, max_queries: int = 200_000) -> pl.DataFrame:
    """retrieve_partition, with channels A and B run on slices of at most `max_queries` S1 (new code, not
    ported). The output is identical: a query's top-k depends only on the index side (records), which
    also sets the IDF and the df caps. Channel C (record -> S1) needs every S1 as its index; it runs once.
    Bounds the memory of the country-wide no-state pass (1.3M US S1 on the full data)."""
    if s1.height <= max_queries:
        return retrieve_partition(s1, recs, exclude, k_a, k_b, k_c, cap_abs, cap_frac_a, cap_frac_b)

    def gen_a(df):
        return (compound_tokens(v, d, a, h, exclude) for v, d, a, h in
                zip(df["name_variants"].to_list(), df["domains"].to_list(), df["atoks"].to_list(), df["hcodes"].to_list()))

    def gen_b(df):
        return (name_char_grams(v, d) for v, d in zip(df["name_variants"].to_list(), df["domains"].to_list()))

    ida, idb = s1["rid"].to_numpy(), recs["rid"].to_numpy()
    ia, ib = hash_tokens(gen_a(recs)), hash_tokens(gen_b(recs))
    A, B = [], []
    for off in range(0, s1.height, max_queries):
        S, ids = s1.slice(off, max_queries), ida[off:off + max_queries]
        q, i, v, r = topk_tfidf(hash_tokens(gen_a(S)), ia, k_a, cap_frac=cap_frac_a, cap_abs=cap_abs)
        A.append(pl.DataFrame({"id1": ids[q], "id2": idb[i], "cos_a": v, "rk_a": r}))
        q, i, v, r = topk_tfidf(hash_tokens(gen_b(S)), ib, k_b, cap_frac=cap_frac_b, cap_abs=cap_abs)
        B.append(pl.DataFrame({"id1": ids[q], "id2": idb[i], "cos_b": v, "rk_b": r}))
    q, i, v, r = topk_tfidf(ib, hash_tokens(gen_b(s1)), k_c, cap_frac=cap_frac_b, cap_abs=cap_abs)   # reverse: record -> S1
    C = pl.DataFrame({"id1": ida[i], "id2": idb[q], "cos_c": v, "rk_c": r})
    out = (pl.concat(A).join(pl.concat(B), on=["id1", "id2"], how="full", coalesce=True)
           .join(C, on=["id1", "id2"], how="full", coalesce=True))
    return out.with_columns(
        (pl.col("rk_a").is_not_null().cast(pl.Int8) + pl.col("rk_b").is_not_null().cast(pl.Int8)
         + pl.col("rk_c").is_not_null().cast(pl.Int8)).alias("n_channels"))
