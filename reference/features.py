"""Reference Stage 3 pair features (tested on the challenge data).

Measured effect on the dev slice (stage-1 LightGBM, one owner per record, threshold):
    string/number/competition features only ............... 0.964
    + sibling-aware groups (this file, marked [SIB]) ......... 0.980
Ablations from the 0.9801 model: legal-pair log-odds -0.0056, added/removed-word
log-odds -0.0033, house-number relation class -0.0020.

Iterate list columns via .to_list() (iterating a polars List column yields Series objects,
which are slow and break truthiness checks). Work in chunks of ~0.5-1M pairs: join the two sides' fields onto the chunk, compute,
keep only float32 feature columns, write parquet, move on.

Pair frame columns expected (a_ = S1 side, b_ = record side):
  a_country, a_variants, b_variants (list[str]), b_domains (list[str]),
  a_atoks, b_atoks (list[str]), a_hcodes, b_hcodes (list[str]), a_legal, b_legal (list[str]),
  a_state, b_state (str|null), b_addr_raw (str), b_native (int), b_native_miss (int), b_source (int)
"""
from __future__ import annotations

import re

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from normalize import LEGAL_CLASS, numbers

W = 2  # rapidfuzz workers; use -1 for all cores

# ----------------------------------------------------------------------------------
# Token IDF tables (computed on the record pool of the split being processed)
# ----------------------------------------------------------------------------------
def idf_table(recs: pl.DataFrame, list_col: str, split_words: bool = False) -> dict:
    col = pl.col(list_col).list.join(" ").str.split(" ") if split_words else pl.col(list_col)
    t = recs.select("country", col.alias("t")).explode("t").filter(pl.col("t").is_not_null() & (pl.col("t") != ""))
    n = recs.group_by("country").len().rename({"len": "N"})
    d = t.group_by(["country", "t"]).len().join(n, on="country").with_columns(
        (pl.col("N") / pl.col("len")).log().alias("idf"))
    return {(c, k): v for c, k, v in zip(d["country"], d["t"], d["idf"])}


# ----------------------------------------------------------------------------------
# House numbers  [SIB]
# ----------------------------------------------------------------------------------
REL = {"exact_all": 0, "first_in": 1, "first_in+extra": 2, "zero_pad": 3, "digit_dropped": 4,
       "one_digit_changed_last": 5, "one_digit_changed": 6, "small_delta": 7, "other": 8,
       "no_rec_num": 9, "no_s1_num": 10, "no_num": 11}


def raw_digit_groups(codes: list[str]) -> list[str]:
    """Digit groups with leading zeros KEPT (so '0081' vs '81' shows up as zero-padding)."""
    out = []
    for c in codes:
        out += [g for g in re.findall(r"\d+", c) if len(g) < 12]
    return out


def number_relation(a_codes: list[str], b_codes: list[str]) -> tuple[int, int, int]:
    """Relation between the S1 house codes and the record's house codes.

    Returns (REL code, min |delta| to the S1's first number, #record numbers not in S1).
    Order of tests matters and matches the audited prototype.
    True matches: exact 62%, digit dropped 2.8%, zero pad 2.6%, last digit changed 1.2%.
    Siblings: no number 29%, last digit changed 16%, small delta (<=20) 16%, exact 0.8%.
    """
    a, b = raw_digit_groups(a_codes), raw_digit_groups(b_codes)
    if not a and not b:
        return REL["no_num"], -1, -1
    if not a:
        return REL["no_s1_num"], -1, -1
    if not b:
        return REL["no_rec_num"], -1, -1
    A, B, x = set(a), set(b), a[0]
    mind = min(abs(int(y) - int(x)) for y in b)
    if A == B:
        return REL["exact_all"], 0, 0
    extra = len(B - A)
    if x in B:
        return (REL["first_in"] if not extra else REL["first_in+extra"]), 0, extra
    xs = str(int(x))
    if any(str(int(y)) == xs for y in b):
        return REL["zero_pad"], 0, extra
    if any(len(y) == len(x) - 1 and any(x[:i] + x[i + 1:] == y for i in range(len(x))) for y in b):
        return REL["digit_dropped"], mind, extra
    for y in b:
        if len(y) == len(x) and sum(c1 != c2 for c1, c2 in zip(x, y)) == 1:
            return (REL["one_digit_changed_last"] if x[:-1] == y[:-1] else REL["one_digit_changed"]), mind, extra
    if any(abs(int(y) - int(x)) <= 20 and len(y) == len(x) for y in b):
        return REL["small_delta"], mind, extra
    return REL["other"], mind, extra


# ----------------------------------------------------------------------------------
# Name differences, legal forms  [SIB]
# ----------------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------------
# String and token features
# ----------------------------------------------------------------------------------
def string_features(ch: pl.DataFrame) -> dict[str, np.ndarray]:
    av, bv, bdm = ch["a_variants"].to_list(), ch["b_variants"].to_list(), ch["b_domains"].to_list()
    a0 = [v[0] if v else "" for v in av]
    b0 = [v[0] if v else "" for v in bv]
    b1 = [v[1] if len(v) > 1 else "" for v in bv]
    bd = [d[0] if d else "" for d in bdm]
    f: dict[str, np.ndarray] = {}
    for nm, sc in [("ratio", fuzz.ratio), ("tsr", fuzz.token_set_ratio), ("tsort", fuzz.token_sort_ratio),
                   ("partial", fuzz.partial_ratio), ("jw", JaroWinkler.normalized_similarity)]:
        x0 = process.cpdist(a0, b0, scorer=sc, workers=W).astype(np.float32)
        x1 = process.cpdist(a0, b1, scorer=sc, workers=W).astype(np.float32)
        f[f"n_{nm}_v0"], f[f"n_{nm}_v1"], f[f"n_{nm}_max"] = x0, x1, np.maximum(x0, x1)
    a0c = [x.replace(" ", "") for x in a0]
    b0c = [x.replace(" ", "") for x in b0]
    has_dom = np.array([d != "" for d in bd])
    f["n_compact_ratio"] = process.cpdist(a0c, b0c, scorer=fuzz.ratio, workers=W).astype(np.float32)
    f["dom_partial"] = np.where(has_dom, process.cpdist(a0c, bd, scorer=fuzz.partial_ratio, workers=W), -1).astype(np.float32)
    f["dom_ratio"] = np.where(has_dom, process.cpdist(a0c, bd, scorer=fuzz.ratio, workers=W), -1).astype(np.float32)
    aa = [" ".join(a) for a in ch["a_atoks"].to_list()]
    ba = [" ".join(a) for a in ch["b_atoks"].to_list()]
    for nm, sc in [("ratio", fuzz.ratio), ("tsr", fuzz.token_set_ratio), ("partial", fuzz.partial_ratio),
                   ("tsort", fuzz.token_sort_ratio)]:
        f[f"a_{nm}"] = process.cpdist(aa, ba, scorer=sc, workers=W).astype(np.float32)
    return f


def token_features(ch: pl.DataFrame, idf_n: dict, idf_a: dict) -> dict[str, np.ndarray]:
    cols = {k: [] for k in ["n_jacc", "n_idf_cov", "n_missing", "n_extra", "acronym", "a_jacc", "a_idf_cov",
                            "a_idf_cov_b", "hc_exact", "hc_any", "dg_both", "dg_jacc", "dg_first", "dg_conf",
                            "dg_lev", "hn_rel", "hn_mind", "hn_nextra"]}
    cols_in = [ch[c].to_list() for c in ("a_country", "a_variants", "b_variants", "a_atoks", "b_atoks", "a_hcodes", "b_hcodes")]
    for c, av, bv, aa, ba, ah, bh in zip(*cols_in):
        sa = set(" ".join(av[:1]).split())
        sb = set(" ".join(bv).split())
        inter, uni = sa & sb, sa | sb
        cols["n_jacc"].append(len(inter) / len(uni) if uni else 0.0)
        wa = sum(idf_n.get((c, t), 12.0) for t in sa)
        cols["n_idf_cov"].append(sum(idf_n.get((c, t), 12.0) for t in inter) / wa if wa else 0.0)
        cols["n_missing"].append(len(sa - sb))
        cols["n_extra"].append(len(sb - sa))
        ini = "".join(t[0] for t in (av[0].split() if av else []))
        bc = (bv[0] if bv else "").replace(" ", "")
        cols["acronym"].append(1 if 2 <= len(bc) <= 6 and bc == ini else 0)
        ta, tb = set(aa), set(ba)
        ai, au = ta & tb, ta | tb
        cols["a_jacc"].append(len(ai) / len(au) if au else -1.0)
        wa2 = sum(idf_a.get((c, t), 12.0) for t in ta)
        wb2 = sum(idf_a.get((c, t), 12.0) for t in tb)
        si = sum(idf_a.get((c, t), 12.0) for t in ai)
        cols["a_idf_cov"].append(si / wa2 if wa2 else -1.0)
        cols["a_idf_cov_b"].append(si / wb2 if wb2 else -1.0)
        ha, hb = set(ah), set(bh)
        cols["hc_exact"].append(len(ha & hb))
        cols["hc_any"].append(1 if ha and hb else 0)
        da, db = set(numbers(list(ah))), set(numbers(list(bh)))
        cols["dg_both"].append(1 if da and db else 0)
        cols["dg_jacc"].append(len(da & db) / len(da | db) if da and db else -1.0)
        fa = numbers(list(ah))[:1]
        fa = fa[0] if fa else None
        cols["dg_first"].append(1 if fa is not None and fa in db else (0 if fa is not None and db else -1))
        cols["dg_conf"].append(len(db - da) if da and db else -1)
        cols["dg_lev"].append(min(Levenshtein.distance(fa, x) for x in db) if fa is not None and db else -1)
        rel, mind, nx = number_relation(list(ah), list(bh))
        cols["hn_rel"].append(rel)
        cols["hn_mind"].append(min(mind, 10**6))
        cols["hn_nextra"].append(nx)
    return {k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}


def flag_features(ch: pl.DataFrame) -> dict[str, np.ndarray]:
    f = {}
    f["st_eq"] = np.where(ch["a_state"].is_null().to_numpy() | ch["b_state"].is_null().to_numpy(), -1,
                          (ch["a_state"] == ch["b_state"]).fill_null(False).to_numpy().astype(int)).astype(np.float32)
    f["b_empty_addr"] = (ch["b_addr_raw"] == "").to_numpy().astype(np.float32)
    f["b_masked"] = ch["b_addr_raw"].str.contains("#", literal=True).to_numpy().astype(np.float32)
    f["b_native"] = ch["b_native"].to_numpy().astype(np.float32)
    f["b_native_miss"] = ch["b_native_miss"].to_numpy().astype(np.float32)
    f["b_has_alias"] = (ch["b_variants"].list.len() > 1).to_numpy().astype(np.float32)
    f["b_has_dom"] = (ch["b_domains"].list.len() > 0).to_numpy().astype(np.float32)
    f["b_src"] = ch["b_source"].to_numpy().astype(np.float32)
    f["a_len"] = np.array([len(v[0]) if v else 0 for v in ch["a_variants"].to_list()], np.float32)
    f["b_len"] = np.array([len(v[0]) if v else 0 for v in ch["b_variants"].to_list()], np.float32)
    f["legal_cls_rel"] = np.array([legal_class_relation(a, b) for a, b in zip(ch["a_legal"].to_list(), ch["b_legal"].to_list())], np.float32)
    return f


def competition_features(cands: pl.DataFrame, score: str = "cos_a") -> pl.DataFrame:
    """Per-pair competition signals from a retrieval score (null scores -> 0)."""
    c = cands.with_columns(pl.col(score).fill_null(0.0).alias("_s"))
    return c.with_columns(
        (pl.col("_s").max().over("id1") - pl.col("_s")).alias("gap1"),
        pl.col("_s").rank("ordinal", descending=True).over("id2").alias("rrk"),
        pl.len().over("id2").alias("n_s1_for_rec"),
        pl.col("_s").max().over("id2").alias("rec_best"),
        pl.len().over("id1").alias("ncand"),
    ).with_columns((pl.col("rec_best") - pl.col("_s")).alias("gap2")).drop("_s")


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
