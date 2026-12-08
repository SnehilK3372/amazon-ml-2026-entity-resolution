"""Channel D (new, not ported): address-only TF-IDF, S1 -> records inside a partition.

A record whose name is an unrelated alias ("Kordelta" for "Kelley's Consulting, 109 Shaker Road") shares
only its address with the S1. Channel A mixes name and address tokens, so in a big partition the alias's
own rare name tokens push it out of the S1's top k. On the full train data 51K true pairs with an address
were never retrieved, 20K of them aliases. The tokens are the address half of channel A's compound tokens.
"""
from __future__ import annotations

import re

import polars as pl

from .tfidf import topk_tfidf
from .tokens import GENERIC_ADDR, _norm_code, hash_tokens


def address_tokens(atoks, hcodes, exclude=frozenset()) -> set[str]:
    """Street words, word bigrams, house codes, their digit groups and number x street word."""
    at = [x for x in atoks if x not in GENERIC_ADDR and x not in exclude]
    s = {"a:" + x for x in at} | {"ab:" + at[i] + "_" + at[i + 1] for i in range(len(at) - 1)}
    aw = sorted({x for x in at if not x.isdigit() and len(x) >= 3})[:10]
    dg: list[str] = []
    for c in hcodes:
        s.add("h:" + _norm_code(c))
        for g in re.findall(r"\d+", c):
            if len(g) < 12:
                g = str(int(g))
                if g not in dg:
                    dg.append(g)
    s |= {"d:" + g for g in dg}
    s |= {"z:" + g + "_" + w for g in dg[:4] for w in aw}
    return s


def address_channel(s1: pl.DataFrame, recs: pl.DataFrame, exclude=frozenset(), k: int = 10, cap_abs: int | None = 1000,
                    cap_frac: float = 0.003, max_queries: int = 200_000) -> pl.DataFrame:
    """Top k records per S1 by address cosine -> (id1, id2, cos_d, rk_d). Frames need rid, atoks, hcodes."""
    def gen(df):
        return (address_tokens(a, h, exclude) for a, h in zip(df["atoks"].to_list(), df["hcodes"].to_list()))

    ida, idb = s1["rid"].to_numpy(), recs["rid"].to_numpy()
    index = hash_tokens(gen(recs))
    out = []
    for off in range(0, s1.height, max_queries):
        q, i, v, r = topk_tfidf(hash_tokens(gen(s1.slice(off, max_queries))), index, k, cap_frac=cap_frac, cap_abs=cap_abs)
        out.append(pl.DataFrame({"id1": ida[off:off + max_queries][q], "id2": idb[i], "cos_d": v, "rk_d": r}))
    return pl.concat(out)
