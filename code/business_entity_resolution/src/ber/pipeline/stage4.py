"""train4 / predict4: Stage 4 models on [stage-3 features + graph features + p1]
-> {work}/{split}/p_stage4.parquet (id1, id2, (y, fold), p, pF, pT).

Two heads: F (model F's features and its graph table) and T (model T's features and the graph table
from T's p). Same folds and training fraction as stage 3; out-of-fold p for every train pair, streamed.
Test: the fold models' average, F head for train countries, T head for the rest.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from ..evaluate.metrics import decision_scores, label_free
from ..io import load_gt, metrics_path, read_json, skip, work, write_json, write_parquet
from ..log import log
from ..models.gbdt import dataset, fit, gain_share
from .stage3 import chunks3, head_countries, matrix3, s1_frame, stream_predict, train_where


def graph_file(cfg: dict, split: str, head: str):
    return work(cfg, split, "feats4_T.parquet" if split == "train" and head == "T" else "feats4.parquet")


def train(cfg: dict) -> dict:
    M = work(cfg, "models")
    sets3 = read_json(M / "stage3_features.json")["sets"]
    outs = [work(cfg, "train", "p_stage4.parquet")] + [M / f"stage4_{h}_fold{k}.txt" for h in "FT" for k in range(cfg["n_folds"])]
    if skip(cfg, outs, [graph_file(cfg, "train", h) for h in "FT"] + [work(cfg, "train", "p_stage3.parquet")]):
        return {}
    s1, gt = s1_frame(cfg, "train"), load_gt(cfg)
    P, res, sets = None, {}, {}
    for h in ("F", "T"):
        g = graph_file(cfg, "train", h)
        sets[h] = sets3[h] + [c for c in pl.read_parquet_schema(g) if c not in ("id1", "id2")]
        X, F = matrix3(cfg, "train", sets[h], train_where(cfg), extra=(g,))
        ds = dataset(X, F["y"].to_numpy(), sets[h])
        del X                                          # binned now: the raw matrix is 6-7 GB on the full data
        ms = [fit(ds, np.flatnonzero(F["fold"].to_numpy() != k), F["id1"]) for k in np.unique(F["fold"].to_numpy())]
        del ds, F
        for k, m in enumerate(ms):
            m.save_model(M / f"stage4_{h}_fold{k}.txt")
        Ph = stream_predict(chunks3(cfg, "train", extra=(g,)), {h: (ms, sets[h])}, oof=True)
        P = Ph.drop("a_country") if P is None else P.with_columns(Ph[f"p{h}"])
        res[h] = decision_scores(P.select("id1", "id2", pl.col(f"p{h}").alias("p")), s1, gt) | {"gain_fold0": gain_share(ms[0])}
        log(f"stage 4 {h}", res[h])
    write_json(sets, M / "stage4_features.json")
    s3 = read_json(metrics_path(cfg, "stage3"))
    res["gain_over_stage3"] = {h: {k: round(res[h][k] - s3[h][k], 5) for k in ("expected_f", "thr_0.7", "rule_0.5_0.73")} for h in "FT"}
    log("gain over stage 3", res["gain_over_stage3"])
    write_parquet(P.with_columns(pl.col("pF").alias("p")), outs[0])
    write_json(res, metrics_path(cfg, "stage4"))
    return {"rows_in": P.height, "rows_out": P.height}


def predict_test(cfg: dict) -> dict:
    M = work(cfg, "models")
    sets, countries = read_json(M / "stage4_features.json"), read_json(M / "stage3_features.json")["countries"]
    models = {h: [M / f"stage4_{h}_fold{k}.txt" for k in range(cfg["n_folds"])] for h in "FT"}
    out = work(cfg, "test", "p_stage4.parquet")
    if skip(cfg, [out], [work(cfg, "test", "feats4.parquet"), *models["F"], *models["T"]]):
        return {}
    heads = {h: ([lgb.Booster(model_file=str(p)) for p in models[h]], sets[h]) for h in "FT"}
    P = stream_predict(chunks3(cfg, "test", extra=(graph_file(cfg, "test", "F"),)), heads, oof=False)
    countries = head_countries(cfg, countries)
    P = P.with_columns(pl.when(pl.col("a_country").is_in(countries)).then(pl.col("pF")).otherwise(pl.col("pT")).alias("p")).drop("a_country")
    log("head F for", countries)
    write_parquet(P, out)
    m = label_free(P, s1_frame(cfg, "test"))
    write_json(m, metrics_path(cfg, "stage4_test"))
    log("test structure", m)
    return {"rows_in": P.height, "rows_out": P.height}


def run(cfg: dict, split: str) -> dict:
    return train(cfg) if split == "train" else predict_test(cfg)
