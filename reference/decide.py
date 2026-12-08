"""Reference Stage 5 decision rules (tested on the challenge data).

Dev-slice results on stage-4 out-of-fold probabilities (older K = 30 candidate set):
    one owner + expected-F0.5 per entity ........ 0.98234
    one owner + (t1=0.5, t2=0.73) rule .......... 0.98228
    one owner + single threshold 0.7 ............ 0.98198
    no one-owner, threshold 0.7 ................. 0.98197
With the v2 candidate set (example_dev_pipeline.py): expected-F 0.98585, rule 0.98578,
single threshold 0.7 0.98537. Pick the rule on CV; they are close once probabilities are good.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def one_owner(O: pl.DataFrame, col: str = "p") -> pl.DataFrame:
    """Keep each record only for the S1 entity where its probability is highest.
    (Every S2/S3 record belongs to at most one S1 entity: true for all 7.64M train pairs.)"""
    return (O.with_columns(pl.col(col).rank("ordinal", descending=True).over("id2").alias("_o"))
             .filter(pl.col("_o") == 1).drop("_o"))


def rule_thresholds(O: pl.DataFrame, t1: float = 0.5, t2: float = 0.73, col: str = "p") -> pl.DataFrame:
    O = O.with_columns(pl.col(col).rank("ordinal", descending=True).over("id1").alias("_r"))
    return O.filter(((pl.col("_r") == 1) & (pl.col(col) > t1)) | ((pl.col("_r") > 1) & (pl.col(col) > t2))).select("id1", "id2")


def expected_f05(O: pl.DataFrame, col: str = "p", pmin: float = 0.005, max_n: int = 12) -> pl.DataFrame:
    """Per S1 entity, choose the top-k candidates (k = 0..n) that maximise expected F0.5,
    treating candidate labels as independent Bernoulli(p). Exact via two Poisson-binomial
    distributions (selected TP count, unselected positives). Use calibrated p."""
    O = O.filter(pl.col(col) > pmin).sort(["id1", col], descending=[False, True])
    ids, ps, id2 = O["id1"].to_numpy(), O[col].to_numpy(), O["id2"].to_numpy()
    if len(ids) == 0:
        return pl.DataFrame({"id1": [], "id2": []}, schema={"id1": pl.Int64, "id2": pl.Int64})
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    keep = np.zeros(len(ids), bool)
    for a, b in zip(starts[:-1], starts[1:]):
        p = ps[a:b][:max_n]
        n = len(p)
        suf = [None] * (n + 1)
        suf[n] = np.array([1.0])
        for i in range(n - 1, -1, -1):
            suf[i] = np.convolve(suf[i + 1], [1 - p[i], p[i]])
        pre = np.array([1.0])
        best, bk = -1.0, 0
        for k in range(n + 1):
            if k > 0:
                pre = np.convolve(pre, [1 - p[k - 1], p[k - 1]])
            if k == 0:
                ef = suf[0][0]                                    # P(no true match at all)
            else:
                tp = np.arange(len(pre))[:, None]
                rr = np.arange(len(suf[k]))[None, :]
                ef = float((pre[:, None] * suf[k][None, :] * (1.25 * tp / (0.25 * (tp + rr) + k))).sum())
            if ef > best:
                best, bk = ef, k
        keep[a:a + bk] = True
    return pl.DataFrame({"id1": ids[keep], "id2": id2[keep]})


def per_rank_thresholds(max_rank: int = 6) -> list[float]:
    """Break-even probability for adding the (k+1)-th candidate when k are already correct
    and the entity has k or k+1 matches: 0.727, 0.759, 0.771, 0.778, 0.782 for k=1..5."""
    out = []
    for k in range(1, max_rank):
        gain = 1 - 1.25 * k / (0.25 * (k + 1) + k)        # adding a true one: F goes from this to 1
        loss = 1 - 1.25 * k / (0.25 * k + k + 1)          # adding a false one: F drops from 1 to this
        out.append(loss / (gain + loss))
    return out
