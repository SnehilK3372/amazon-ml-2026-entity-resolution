# France proxy, end to end (see CONTEXT.md): stages 3 and 4 trained on one train country only, the other one
# scored as if unlabelled; model T path vs self-training rounds 1-2 (what France gets).
# usage: python tools/diag/france_proxy.py <config.yaml> <threads> <US|India source> [feat1,feat2 to drop]
# needs a built dev slice (feats3, lo3, pct3, stage3_features.json); about 5 min per run on the laptop.
"""End-to-end France proxy on the dev slice: stages 3 AND 4 trained on US only, India scored as if unlabelled.

current : stage-3 T -> graph -> stage-4 T head (what France gets today)
selftrain: pseudo-labels from the stage-4 T p -> India word tables (out-of-fold) -> stage-3 F -> graph ->
           stage-4 F head (what `selftrain` gives France)
"""
import json
import sys
import time

import numpy as np
import polars as pl

from ber import config
import ber.models.gbdt as G
from ber.evaluate.metrics import decision_scores
from ber.features.logodds import LO, apply_lo, lo_tables, oof_lo
from ber.graph.features import graph_features
from ber.io import load_gt, read_json, work
from ber.models.gbdt import dataset, fit, predict, to_matrix
from ber.pipeline.stage3 import frame3, s1_frame, strings3

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
cfg = config.load(sys.argv[1])
G.PARAMS["num_threads"] = int(sys.argv[2])
HI, LOW = 0.95, 0.05
F = frame3(cfg, "train")
sets = read_json(work(cfg, "models", "stage3_features.json"))["sets"]
DROP = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else set()
sets = {h: [c for c in v if c not in DROP] for h, v in sets.items()}
print("dropped", sorted(DROP), flush=True)
s1, gt = s1_frame(cfg, "train"), load_gt(cfg)
country, y, fold = F["a_country"].to_numpy(), F["y"].to_numpy(), F["fold"].to_numpy()
SRC = sys.argv[3] if len(sys.argv) > 3 else "US"
TGT = "India" if SRC == "US" else "US"
US, IN = np.flatnonzero(country == SRC), np.flatnonzero(country == TGT)
K = sorted(set(fold))
S = strings3(cfg).join(F.select("id1", "id2"), on=["id1", "id2"], how="semi")
assert S["id1"].equals(F["id1"]) and S["id2"].equals(F["id2"])
R = pl.read_parquet(work(cfg, "train", "records.parquet"), columns=["rid", "source", "country", "name_variants", "atoks", "hcodes", "addr_raw"])
KEEP = ("expected_f", "thr_0.75", "uncertain_per_s1", "pred_per_s1")
s1_in = s1.filter(pl.col("country") == TGT)
score = lambda p: {k: v for k, v in decision_scores(F[IN].select("id1", "id2").with_columns(pl.Series("p", p)), s1_in, gt).items() if k in KEEP}
res = {}


def fold_fit(X, names):
    """Fold models on US rows; returns (OOF p on US rows, models)."""
    ds = dataset(X, y, names)
    p, ms = np.zeros(len(US), np.float32), []
    for k in K:
        tr = US[fold[US] != k]
        m = fit(ds, tr, F["id1"])
        te = fold[US] == k
        p[te] = predict(m, X, US[te])
        ms.append(m)
    return p, ms


avg = lambda ms, X, rows: np.mean([predict(m, X, rows) for m in ms], axis=0).astype(np.float32)


def graph(rows, p, c):
    Rc = R.filter(pl.col("country") == c)
    Gf = graph_features(F[rows].select("id1", "id2").with_columns(pl.Series("p1", p)), Rc.filter(pl.col("source") != 1),
                        Rc.filter(pl.col("source") == 1).select("rid", "hcodes")).sort(["id1", "id2"])
    assert Gf["id1"].equals(F["id1"].gather(rows)) and Gf["id2"].equals(F["id2"].gather(rows))
    return Gf.drop("id1", "id2")


# ---- stage 3, US only
XT = to_matrix(F, sets["T"])
pT_us, mT = fold_fit(XT, sets["T"])
pT_in = avg(mT, XT, IN)
res["stage3_T"] = score(pT_in)
log("stage3 T", res["stage3_T"])
XF = to_matrix(F, sets["F"])
lo_us = oof_lo(S.filter(pl.col("a_country") == SRC))
for c in LO:
    XF[US, sets["F"].index(c)] = lo_us[c].to_numpy()
pF_us, mF = fold_fit(XF, sets["F"])

# ---- stage 4 heads on US (graph from US out-of-fold p)
def head4(X3, names3, p_us):
    Gu = graph(US, p_us, SRC)
    gcols = Gu.columns
    X = np.zeros((F.height, len(names3) + len(gcols)), np.float32)
    X[:, :len(names3)] = X3
    X[US, len(names3):] = to_matrix(Gu, gcols)
    names = names3 + gcols
    ds = dataset(X, y, names)
    ms = [fit(ds, US[fold[US] != k], F["id1"]) for k in K]
    return X, names, gcols, ms


X4T, n4T, gT, m4T = head4(XT, sets["T"], pT_us)
X4T[IN, len(sets["T"]):] = to_matrix(graph(IN, pT_in, TGT), gT)
pT4_in = avg(m4T, X4T, IN)
res["current_stage4_T"] = score(pT4_in)
log("current: stage4 T", res["current_stage4_T"])
del X4T

X4F, n4F, gF, m4F = head4(XF, sets["F"], pF_us)
St = S.filter(pl.col("a_country") == TGT)


def selftrain(p_src, tag):
    Sp = St.with_columns(pl.Series("p", p_src)).with_columns(
        pl.when(pl.col("p") >= HI).then(1).when(pl.col("p") <= LOW).then(0).otherwise(None).alias("y"))
    lab = Sp.filter(pl.col("y").is_not_null())
    lo = pl.concat([apply_lo(Sp.filter(pl.col("fold") == k), lo_tables(lab.filter(pl.col("fold") != k))) for k in K]).sort(["id1", "id2"])
    assert lo["id1"].equals(St["id1"])
    for c in LO:
        X4F[IN, n4F.index(c)] = lo[c].to_numpy()
    pF3 = avg(mF, X4F[:, :len(sets["F"])], IN)
    X4F[IN, len(sets["F"]):] = to_matrix(graph(IN, pF3, TGT), gF)
    pF4 = avg(m4F, X4F, IN)
    res[f"{tag}_stage3_F"], res[f"{tag}_stage4_F"] = score(pF3), score(pF4)
    log(tag, "stage3 F", res[f"{tag}_stage3_F"])
    log(tag, "stage4 F", res[f"{tag}_stage4_F"])
    return pF4


p1 = selftrain(pT4_in, "selftrain_from_T4")
p2 = selftrain(p1, "round2_from_F4")
json.dump(res, open(str(work(cfg, f"fr_e2e_{SRC}_{len(DROP)}.json")), "w"), indent=2)
