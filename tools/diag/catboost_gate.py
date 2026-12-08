# CatBoost vs LightGBM at stage 3 on a built slice (same features and folds), and their logit average.
# usage: python tools/diag/catboost_gate.py <GPU|CPU> [config.yaml]
"""CatBoost viability (dev slice, stage-3 model F features, the same 2 folds): accuracy vs LightGBM, blend, time."""
import json
import sys
import time

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from ber import config
from ber.evaluate.metrics import decision_scores
from ber.io import load_gt, read_json, work
from ber.models.gbdt import to_matrix
from ber.pipeline.stage3 import frame3, s1_frame

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
cfg = config.load(sys.argv[2] if len(sys.argv) > 2 else "code/business_entity_resolution/configs/dev_lite.yaml")
names = read_json(work(cfg, "models", "stage3_features.json"))["sets"]["F"]
F = frame3(cfg, "train")
X, y, fold = to_matrix(F, names), F["y"].to_numpy(), F["fold"].to_numpy()
s1, gt = s1_frame(cfg, "train"), load_gt(cfg)
P = pl.read_parquet(work(cfg, "train", "p_stage3.parquet"), columns=["id1", "id2", "pF"])
assert P["id1"].equals(F["id1"]) and P["id2"].equals(F["id2"])
p_lgb = P["pF"].to_numpy()
log(f"rows {len(y):,}, features {len(names)}")
task = sys.argv[1] if len(sys.argv) > 1 else "GPU"
p_cb, iters = np.zeros(len(y), np.float32), []
hold = ((F["id1"].hash(seed=7) % 20) == 0).to_numpy()
for k in np.unique(fold):
    tr, te = np.flatnonzero((fold != k) & ~hold), np.flatnonzero(fold == k)
    va = np.flatnonzero((fold != k) & hold)
    m = CatBoostClassifier(iterations=3000, learning_rate=0.1, depth=8, loss_function="Logloss", border_count=64,
                           task_type=task, random_seed=42, od_type="Iter", od_wait=50, verbose=500,
                           thread_count=12, **({"gpu_ram_part": 0.8} if task == "GPU" else {}))
    t = time.time()
    m.fit(Pool(X[tr], y[tr]), eval_set=Pool(X[va], y[va]), use_best_model=True)
    p_cb[te] = m.predict_proba(X[te])[:, 1]
    iters.append(m.get_best_iteration())
    log(f"fold {k}: {time.time() - t:.0f}s, best iteration {m.get_best_iteration()}")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
res = {"task": task, "iterations": iters, "seconds": round(time.time() - t0)}
for name, p in (("lightgbm", p_lgb), ("catboost", p_cb), ("blend", 1 / (1 + np.exp(-(0.5 * lg(p_lgb) + 0.5 * lg(p_cb)))))):
    res[name] = decision_scores(F.select("id1", "id2").with_columns(pl.Series("p", p)), s1, gt)
    log(name, {k: v for k, v in res[name].items() if k in ("expected_f", "thr_0.7", "uncertain_per_s1")})
pl.DataFrame({"id1": F["id1"], "id2": F["id2"], "p_cb": p_cb}).write_parquet(str(work(cfg, "cb_oof.parquet")))
json.dump(res, open(str(work(cfg, "cb_gate.json")), "w"), indent=2)
