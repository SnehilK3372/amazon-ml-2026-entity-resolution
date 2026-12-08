"""Reference scorer: the official macro F0.5 (per S1 entity, singletons included).

F0.5 = 1.25 * TP / (0.25 * |G| + |P|); an entity with G = P = empty scores 1.0; an entity
with TP = 0 otherwise scores 0. Unit test: the README example (predict 3, 2 correct,
|G| = 2) must give 0.7142857.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def macro_f05(pred: pl.DataFrame, s1_ids, gt: pl.DataFrame) -> tuple[float, pl.DataFrame]:
    """pred, gt: DataFrames (id1, id2); s1_ids: every S1 id being scored."""
    G = gt.group_by("id1").len().rename({"len": "G"})
    P = pred.group_by("id1").len().rename({"len": "P"})
    TP = pred.join(gt, on=["id1", "id2"]).group_by("id1").len().rename({"len": "TP"})
    b = (pl.DataFrame({"id1": s1_ids}).join(G, on="id1", how="left").join(P, on="id1", how="left")
         .join(TP, on="id1", how="left").fill_null(0))
    g, p, tp = (b[c].to_numpy().astype(float) for c in ("G", "P", "TP"))
    f = np.where((g == 0) & (p == 0), 1.0, np.where(tp == 0, 0.0, 1.25 * tp / np.maximum(0.25 * g + p, 1e-9)))
    return float(f.mean()), b.with_columns(pl.Series("f", f))


def pair_completeness(cands: pl.DataFrame, gt: pl.DataFrame) -> float:
    return gt.join(cands.select("id1", "id2").unique(), on=["id1", "id2"]).height / max(gt.height, 1)


def reduction_ratio(n_pairs: int, n_s1: int, n_records: int) -> float:
    return 1.0 - n_pairs / (n_s1 * n_records)


def oracle_f05(cands: pl.DataFrame, s1_ids, gt: pl.DataFrame) -> float:
    """Best achievable macro F0.5 if the matcher were perfect on these candidates."""
    found = gt.join(cands.select("id1", "id2").unique(), on=["id1", "id2"])
    return macro_f05(found, s1_ids, gt)[0]


if __name__ == "__main__":
    pred = pl.DataFrame({"id1": [1, 1, 1], "id2": [47, 193, 812]})
    gt = pl.DataFrame({"id1": [1, 1], "id2": [47, 812]})
    assert abs(macro_f05(pred, [1], gt)[0] - 0.7142857) < 1e-6
    assert abs(macro_f05(pl.DataFrame({"id1": [4], "id2": [9]}), [2, 3, 4], pl.DataFrame({"id1": [3], "id2": [5]}))[0] - 1 / 3) < 1e-9
    print("scorer ok")
