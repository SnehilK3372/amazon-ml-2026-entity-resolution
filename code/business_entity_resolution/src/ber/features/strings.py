"""Stage 3 string, token, number and flag features, and token IDF tables.

Ported verbatim from reference/features.py (lines 34-40, 164-247; rapidfuzz uses all cores (W = -1)); do not change behaviour here.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from ..normalize.addresses import numbers
from .numbers import number_relation
from .sibling import legal_class_relation

LEGAL_REL = legal_class_relation      # M16: the pipeline may swap in lift.legal_relation_fine (finer classes)

W = -1  # rapidfuzz workers: all cores (the reference used 2)


def idf_table(recs: pl.DataFrame, list_col: str, split_words: bool = False) -> dict:
    col = pl.col(list_col).list.join(" ").str.split(" ") if split_words else pl.col(list_col)
    t = recs.select("country", col.alias("t")).explode("t").filter(pl.col("t").is_not_null() & (pl.col("t") != ""))
    n = recs.group_by("country").len().rename({"len": "N"})
    d = t.group_by(["country", "t"]).len().join(n, on="country").with_columns(
        (pl.col("N") / pl.col("len")).log().alias("idf"))
    return {(c, k): v for c, k, v in zip(d["country"], d["t"], d["idf"])}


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
    f["legal_cls_rel"] = np.array([LEGAL_REL(a, b) for a, b in zip(ch["a_legal"].to_list(), ch["b_legal"].to_list())], np.float32)
    return f
