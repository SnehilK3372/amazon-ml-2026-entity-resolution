"""simloco: validate the simulator by simulated leave-one-country-out (PLAN.md M9b).

Model T is trained on real US pairs alone, then on real US + synthetic India pairs (all of them, and a
30% share of rows), and scored on the real India pairs of the dev slice. The simulator is kept only if
it recovers at least 1/3 of the gap between US-only and T in-country on India.
-> reports/metrics/{config}_simloco.json
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ..evaluate.metrics import decision_scores
from ..io import load_gt, metrics_path, read_json, skip, work, write_json
from ..log import log
from ..models.gbdt import dataset, fit, predict, to_matrix
from .stage3 import load3, s1_frame


def run(cfg: dict, split: str, src: str = "US", tgt: str = "India") -> dict:
    sim, out = f"sim_{tgt}", metrics_path(cfg, "simloco")
    if skip(cfg, [out], [work(cfg, "train", "lo3.parquet"), work(cfg, sim, "lo3.parquet")]):
        return {}
    names = read_json(work(cfg, "models", "stage3_features.json"))["sets"]["T"]
    F, gt, s1 = load3(cfg, "train"), load_gt(cfg), s1_frame(cfg, "train")
    S = (load3(cfg, sim).join(pl.read_parquet(work(cfg, sim, "gt_pairs.parquet")).with_columns(pl.lit(1, pl.Int8).alias("y")),
                              on=["id1", "id2"], how="left", maintain_order="left").with_columns(pl.col("y").fill_null(0)))
    A, T = F.filter(pl.col("a_country") == src), F.filter(pl.col("a_country") == tgt)
    Xt = to_matrix(T, names)
    n30 = int(0.3 / 0.7 * A.height)                             # synthetic rows = 30% of the training rows
    keep30 = S["id1"].unique().sort().sample(fraction=min(1.0, n30 / S.height), seed=cfg["seed"]).implode()
    variants = {f"{src} only": A, f"{src} + synthetic {tgt} (all, {S.height} rows)": pl.concat([A.select(names + ["id1", "y"]), S.select(names + ["id1", "y"])], how="vertical_relaxed"),
                f"{src} + synthetic {tgt} (30% of rows)": pl.concat([A.select(names + ["id1", "y"]),
                                                                     S.filter(pl.col("id1").is_in(keep30)).select(names + ["id1", "y"])], how="vertical_relaxed")}
    res = {}
    for k, D in variants.items():
        X, y = to_matrix(D, names), D["y"].to_numpy()
        m = fit(dataset(X, y, names), np.arange(len(y)), D["id1"])
        res[k] = decision_scores(T.select("id1", "id2").with_columns(pl.Series("p", predict(m, Xt))), s1.filter(pl.col("country") == tgt), gt)
        log(k, res[k])
    base = res[f"{src} only"]["expected_f"]
    inc = read_json(metrics_path(cfg, "stage3"))["T"]["expected_f_by_country"][tgt]
    best = max(v["expected_f"] for k, v in res.items() if k != f"{src} only")
    res["summary"] = {"in_country_T": inc, "baseline": base, "best_with_synthetic": best,
                      "gap_recovered": round((best - base) / (inc - base), 3), "keep_simulator": bool(best - base >= (inc - base) / 3)}
    write_json(res, out)
    log(res["summary"])
    return {"rows_in": F.height + S.height, "rows_out": len(res)}
