"""Unsupervised word substitutions (M9): record name = S1 name with ONE word replaced.

Same pairs as vocab.discover (S1 and records sharing street words), counted per (removed, added)
word pair by whether the house numbers are equal or differ. French names are a stem plus one generic
word (Club, Amicale, Amis, Ecole, ...): a swapped generic word at a different number is a different
entity, while typos keep the number. No labels are used.
"""
from __future__ import annotations

from collections import Counter

import polars as pl

from .vocab import _prep


def discover_substitutions(s1: pl.DataFrame, recs: pl.DataFrame, name_col: str = "name_raw", addr_col: str = "addr_raw",
                           id_col: str = "rid", max_s1: int = 60000, seed: int = 1, min_count: int = 5) -> pl.DataFrame:
    """Returns removed, added, n_same, n_diff, diff_share for pairs seen >= min_count times."""
    s1 = s1.sample(min(max_s1, s1.height), seed=seed)
    pa = _prep(s1[name_col].to_list(), s1[addr_col].to_list())
    pb = _prep(recs[name_col].to_list(), recs[addr_col].to_list())
    A = pl.DataFrame({"nt": [p[0] for p in pa], "k": [p[1] for p in pa], "num": [p[2] for p in pa]})
    B = pl.DataFrame({"nt_b": [p[0] for p in pb], "k": [p[1] for p in pb], "num_b": [p[2] for p in pb]})
    P = A.filter(pl.col("k") != "").join(B, on="k")
    same, diff = Counter(), Counter()
    for i in range(0, P.height, 200_000):
        for nt1, num1, nt2, num2 in zip(*[P[c].slice(i, 200_000).to_list() for c in ("nt", "num", "nt_b", "num_b")]):
            a, b = set(nt1), set(nt2)
            if len(a) < 2 or len(a) != len(b) or len(a - b) != 1:
                continue
            key = (next(iter(a - b)), next(iter(b - a)))
            if num1 and num2 and num1 != num2:
                diff[key] += 1
            elif num1 and num1 == num2:
                same[key] += 1
    keys = sorted(k for k in set(same) | set(diff) if same[k] + diff[k] >= min_count)
    return pl.DataFrame({"removed": [k[0] for k in keys], "added": [k[1] for k in keys],
                         "n_same": [same[k] for k in keys], "n_diff": [diff[k] for k in keys]},
                        schema={"removed": pl.Utf8, "added": pl.Utf8, "n_same": pl.Int64, "n_diff": pl.Int64}).with_columns(
        (pl.col("n_diff") / (pl.col("n_same") + pl.col("n_diff"))).alias("diff_share"))


def sub_share(ext: str, mis: str, table: dict) -> float:
    """-1: the names do not differ by exactly one replaced word; -2: an unseen substitution."""
    e, m = [t for t in ext.split("|") if t], [t for t in mis.split("|") if t]
    if len(e) != 1 or len(m) != 1:
        return -1.0
    return table.get((m[0], e[0]), -2.0)
