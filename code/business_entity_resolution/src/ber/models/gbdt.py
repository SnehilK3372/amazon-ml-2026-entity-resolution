"""LightGBM helpers: float32 matrices built a column at a time, fold training, chunked prediction."""
from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import polars as pl

# Audit parameters (PLAN.md M6); deterministic so reruns give identical files.
PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=255, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=63, verbose=-1, seed=42,
              deterministic=True, force_row_wise=True, num_threads=os.cpu_count() or 2)


def to_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """A whole-frame to_numpy doubles the RAM; fill one float32 column at a time."""
    X = np.empty((df.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = df[c].cast(pl.Float32).to_numpy()
    return X


def predict(model, X: np.ndarray, rows: np.ndarray | None = None, chunk: int = 1_000_000) -> np.ndarray:
    rows = np.arange(len(X)) if rows is None else rows
    out = np.empty(len(rows), np.float32)
    for i in range(0, len(rows), chunk):
        out[i:i + chunk] = model.predict(X[rows[i:i + chunk]])
    return out


def dataset(X: np.ndarray, y: np.ndarray, names: list[str]) -> lgb.Dataset:
    """Built once (binned); folds train on .subset() views of it. The raw matrix is not kept."""
    return lgb.Dataset(X, y, feature_name=names, params={"max_bin": PARAMS["max_bin"]}, free_raw_data=True).construct()


def fit(ds: lgb.Dataset, rows: np.ndarray, id1: pl.Series, rounds: int = 600) -> lgb.Booster:
    """Train on `rows`, early stopping (40 rounds) on a 5% holdout of their S1 entities."""
    hold = ((id1.gather(rows).hash(seed=7) % 20) == 0).to_numpy()
    return lgb.train(PARAMS, ds.subset(rows[~hold]), num_boost_round=rounds, valid_sets=[ds.subset(rows[hold])],
                     callbacks=[lgb.early_stopping(40, verbose=False)])


def oof(X: np.ndarray, y: np.ndarray, fold: np.ndarray, id1: pl.Series, names: list[str],
        rows: np.ndarray | None = None) -> tuple[np.ndarray, list[lgb.Booster]]:
    """Out-of-fold p over `rows` (default all); NaN elsewhere. Returns (p, one model per fold)."""
    ds = dataset(X, y, names)
    mask = np.ones(len(y), bool) if rows is None else np.isin(np.arange(len(y)), rows)
    p, models = np.full(len(y), np.nan, np.float32), []
    for k in np.unique(fold):
        tr, te = np.flatnonzero(mask & (fold != k)), np.flatnonzero(mask & (fold == k))
        m = fit(ds, tr, id1)
        p[te] = predict(m, X, te)
        models.append(m)
    return p, models


def gain_share(model: lgb.Booster, top: int = 15) -> dict[str, float]:
    g = model.feature_importance("gain")
    order = np.argsort(-g)[:top]
    return {model.feature_name()[i]: round(float(g[i] / g.sum()), 4) for i in order}
