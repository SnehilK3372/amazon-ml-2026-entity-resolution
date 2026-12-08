"""Sibling-aware helpers: name differences, legal pairs, log-odds tables, vocabulary and name counts [SIB].

Ported verbatim from reference/features.py (lines 97-158, 262-273); do not change behaviour here.
"""
from __future__ import annotations

import polars as pl

from ..normalize.names import LEGAL_CLASS


def name_diff(a_variants: list[str], b_variants: list[str]) -> tuple[str, str]:
    """Words added to the record name and words missing from it, '|'-joined, sorted."""
    a = set(" ".join(a_variants).split())
    b = set(" ".join(b_variants).split())
    return "|".join(sorted(b - a)), "|".join(sorted(a - b))


def legal_pair(a_legal: list[str], b_legal: list[str]) -> str:
    return "|".join(a_legal) + ">" + "|".join(b_legal)


def legal_class_relation(a_legal: list[str], b_legal: list[str]) -> int:
    """0 same class set, 1 changed, 2 record has none, 3 S1 has none, 4 both none."""
    ca = {LEGAL_CLASS.get(t, t) for t in a_legal}
    cb = {LEGAL_CLASS.get(t, t) for t in b_legal}
    if not ca and not cb:
        return 4
    if not cb:
        return 2
    if not ca:
        return 3
    return 0 if ca == cb else 1


def logodds_table(train: pl.DataFrame, col: str, min_name_sim: float = 70.0) -> pl.DataFrame:
    """Out-of-fold table token -> log-odds(match | token in `col`), learned on pairs whose
    name token-set ratio >= min_name_sim (these are the look-alikes that matter).
    `train` needs y, n_tsr_max and a '|'-joined column `col`. Apply to the held-out fold only.
    """
    tr = train.filter(pl.col("n_tsr_max") >= min_name_sim)
    npos = tr["y"].sum()
    nneg = tr.height - npos
    t = tr.select("y", pl.col(col).str.split("|").alias("t")).explode("t").filter(
        pl.col("t").is_not_null() & (pl.col("t") != ""))
    c = t.group_by("t").agg(pl.col("y").sum().alias("pos"), (1 - pl.col("y")).sum().alias("neg"))
    return c.with_columns((((pl.col("pos") + 1) / (npos + 2)).log()
                           - ((pl.col("neg") + 1) / (nneg + 2)).log()).alias("lo")).select("t", "lo")


def apply_logodds(pairs: pl.DataFrame, col: str, table: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Adds {prefix}_sum and {prefix}_min (0 when no tokens / unseen tokens)."""
    e = (pairs.select("id1", "id2", pl.col(col).str.split("|").alias("t")).explode("t")
         .join(table, on="t", how="left")
         .group_by(["id1", "id2"])
         .agg(pl.col("lo").fill_null(0).sum().alias(prefix + "_sum"),
              pl.col("lo").fill_null(0).min().alias(prefix + "_min")))
    return pairs.join(e, on=["id1", "id2"], how="left")


def legal_pair_table(train: pl.DataFrame, min_name_sim: float = 70.0) -> pl.DataFrame:
    tr = train.filter(pl.col("n_tsr_max") >= min_name_sim)
    return tr.group_by("lgp").agg(pl.col("y").sum().alias("pos"), pl.len().alias("n")).with_columns(
        (((pl.col("pos") + 1) / (pl.col("n") - pl.col("pos") + 1)).log()).alias("lgp_lo")).select("lgp", "lgp_lo")


def vocab_counts(ext: str, mis: str, sib: set[str], noise: set[str]) -> tuple[int, int, int]:
    """Language-agnostic replacement for the log-odds tables (transfer model / France):
    (#added words in the country's sibling vocab, #added words in its noise vocab,
     #missing words in its sibling vocab). Vocabularies come from sibling_vocab.py."""
    e = [t for t in ext.split("|") if t]
    m = [t for t in mis.split("|") if t]
    return sum(t in sib for t in e), sum(t in noise for t in e), sum(t in sib for t in m)


def name_counts(s1: pl.DataFrame, recs: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """How many S1 entities / records share the sorted core-name key.  [SIB]"""
    key = lambda v: " ".join(sorted(set(v[0].split()))) if len(v) else ""
    k1 = s1.select("rid", "country", pl.col("name_variants").map_elements(key, return_dtype=pl.Utf8).alias("k"))
    k2 = recs.select("rid", "country", pl.col("name_variants").map_elements(key, return_dtype=pl.Utf8).alias("k"))
    c1 = k1.group_by(["country", "k"]).len().rename({"len": "s1_name_cnt"})
    c2 = k2.group_by(["country", "k"]).len().rename({"len": "rec_name_cnt"})
    a = k1.join(c1, on=["country", "k"]).select(pl.col("rid").alias("id1"), pl.col("s1_name_cnt").cast(pl.Float32))
    b = (k2.join(c2, on=["country", "k"]).join(c1, on=["country", "k"], how="left")
         .select(pl.col("rid").alias("id2"), pl.col("rec_name_cnt").cast(pl.Float32),
                 pl.col("s1_name_cnt").fill_null(0).cast(pl.Float32).alias("rec_name_s1cnt")))
    return a, b
