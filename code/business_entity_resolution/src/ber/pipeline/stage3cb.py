"""train3cb (M16): CatBoost on model F's features, averaged with LightGBM in p_stage3 (logit mean).

CatBoost alone is slightly weaker than LightGBM, but the two disagree usefully. Dev slice (same features and
folds): stage 3 LightGBM 0.98507, CatBoost 0.98481, average 0.98544; end to end (average -> graph -> stage 4)
0.98652 -> 0.98691.

Train: `models.catboost_folds` fold models (S1 folds grouped as fold % n), on the GPU when available; every
train pair gets an out-of-fold CatBoost p. p_stage3's LightGBM pF is kept as pF_lgb, and pF (= p) becomes the
average, so graph, stage 4 and decide use it unchanged. Test: predict3 adds the fold models' average as head
"Fcb" and averages it into pF the same way (also for self-trained countries).
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl

from ..evaluate.metrics import decision_scores
from ..io import load_gt, metrics_path, work, write_json, write_parquet
from ..log import log
from .stage3 import columns3, feature_sets, matrix3, s1_frame

PARAMS = dict(iterations=3000, learning_rate=0.1, depth=8, loss_function="Logloss", border_count=64, random_seed=42,
              od_type="Iter", od_wait=50, verbose=0)


def cb_paths(cfg: dict) -> list:
    return [work(cfg, "models", f"stage3cb_fold{k}.cbm") for k in range(cfg["models"].get("catboost_folds", 2))]


def enabled(cfg: dict) -> bool:
    return bool(cfg["models"].get("catboost")) and all(p.exists() for p in cb_paths(cfg))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(p_lgb: np.ndarray, p_cb: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-(0.5 * _logit(p_lgb) + 0.5 * _logit(p_cb))))).astype(np.float32)


class Booster:
    """A CatBoost model with LightGBM's predict(X) -> p interface (for gbdt.predict and stream_predict)."""

    def __init__(self, path):
        from catboost import CatBoostClassifier
        self.m = CatBoostClassifier()
        self.m.load_model(str(path))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(X, thread_count=os.cpu_count() or 2)[:, 1]


def fit(cfg: dict) -> np.ndarray:
    """Fold models and the out-of-fold CatBoost p of every train pair (row order of the feats3 parts)."""
    from catboost import CatBoostClassifier, Pool
    names = feature_sets(columns3(cfg, "train"))["F"]
    X, K = matrix3(cfg, "train", names)                    # every train pair, one column at a time
    y = K["y"].to_numpy()
    n = cfg["models"].get("catboost_folds", 2)
    fold = K["fold"].to_numpy() % n
    hold = ((K["id1"].hash(seed=7) % 20) == 0).to_numpy()
    task = cfg["models"].get("catboost_task", "GPU")
    p = np.zeros(len(y), np.float32)
    for k, path in enumerate(cb_paths(cfg)):
        tr, va, te = np.flatnonzero((fold != k) & ~hold), np.flatnonzero((fold != k) & hold), np.flatnonzero(fold == k)
        m = CatBoostClassifier(**PARAMS, task_type=task, thread_count=os.cpu_count() or 2)
        m.fit(Pool(X[tr], y[tr]), eval_set=Pool(X[va], y[va]), use_best_model=True)
        p[te] = m.predict_proba(X[te], thread_count=os.cpu_count() or 2)[:, 1]
        path.parent.mkdir(parents=True, exist_ok=True)
        m.save_model(str(path))
        log(f"catboost fold {k}: {len(tr)} rows, best iteration {m.get_best_iteration()}")
    return p


def run(cfg: dict, split: str) -> dict:
    if not cfg["models"].get("catboost"):
        return {}
    p3 = work(cfg, "train", "p_stage3.parquet")
    P = pl.read_parquet(p3)
    if "pF_lgb" in P.columns and enabled(cfg) and not cfg.get("force"):
        log("p_stage3 already holds the CatBoost average")
        return {}
    p_cb = fit(cfg)
    assert len(p_cb) == P.height, "p_stage3 and the feats3 parts must line up"
    lgb_p = (P["pF_lgb"] if "pF_lgb" in P.columns else P["pF"]).to_numpy()
    avg = blend(lgb_p, p_cb)
    P = P.with_columns(pl.Series("pF_lgb", lgb_p), pl.Series("pF_cb", p_cb), pl.Series("pF", avg), pl.Series("p", avg))
    write_parquet(P, p3)
    s1, gt = s1_frame(cfg, "train"), load_gt(cfg)
    res = {k: decision_scores(P.select("id1", "id2", pl.col(c).alias("p")), s1, gt) for k, c in
           (("lightgbm", "pF_lgb"), ("catboost", "pF_cb"), ("average", "pF"))}
    write_json(res, metrics_path(cfg, "stage3cb"))
    log("stage 3 (expected-F)", {k: v["expected_f"] for k, v in res.items()})
    return {"rows_in": P.height, "rows_out": P.height}
