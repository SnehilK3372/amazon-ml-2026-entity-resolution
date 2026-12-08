"""decide: Stage 5 -> {work}/{split}/matches.parquet (+ output/matching_results.tsv on test).

Train: for each stage-4 head (F, T), compare on out-of-fold p, after one owner per record:
expected-F0.5 sets, a (t1, t2) grid around (0.5, 0.73) and single thresholds, each with and without
isotonic calibration (fit out-of-fold: fold k is calibrated by a map fit on the other folds).
The best rule per head (expected-F unless another beats it by MARGIN) goes to {work}/models/decision.json with its calibration map (fit on all
out-of-fold p). Test: head F's rule for train countries, head T's for the rest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from ..decide.rules import expected_f05, one_owner, rule_thresholds
from ..evaluate.scorer import macro_f05
from ..features.numbers import REL
from ..io import load_gt, metrics_path, read_json, skip, work, write_json, write_parquet
from ..log import log
from ..package.outputs import write_id_lists
from .stage3 import head_countries

SAME_NUMBER = [REL["exact_all"], REL["first_in"], REL["first_in+extra"], REL["zero_pad"]]


def content_swaps(cfg: dict, split: str, mode: str) -> pl.DataFrame:
    """(id1, id2) of pairs whose names differ by an unexplained content word (features.wordchange).
    mode "different_address": only those not at the same address and number (true 2-5% of the time on
    US/India labels); "all": every such pair (true 12%; 34% at the same address and number)."""
    from .stage3 import parts3
    F = (pl.scan_parquet(parts3(cfg, split)).filter((pl.col("wc_add_content") >= 1) & (pl.col("wc_mis_content") >= 1))
         .select("id1", "id2", "hn_rel", "a_tsr"))
    if mode == "different_address":
        F = F.filter(~(pl.col("hn_rel").is_in(SAME_NUMBER) & (pl.col("a_tsr") >= 90)))
    return F.select("id1", "id2").collect()


T1, T2 = (0.4, 0.45, 0.5, 0.55, 0.6), (0.66, 0.7, 0.73, 0.76, 0.8)
SINGLE = (0.6, 0.65, 0.7, 0.75, 0.8)
MARGIN = 0.0002         # another rule must beat uncalibrated expected-F by this much: grid picks overfit


def apply_rule(O: pl.DataFrame, rule: dict) -> pl.DataFrame:
    """O: id1, id2, p after one owner."""
    if rule["rule"] == "expected_f":
        return expected_f05(O)
    if rule["rule"] == "thresholds":
        return rule_thresholds(O, rule["t1"], rule["t2"])
    return O.filter(pl.col("p") > rule["t"]).select("id1", "id2")


def calibrate(p: np.ndarray, cal: dict | None) -> np.ndarray:
    return p if cal is None else np.interp(p, cal["x"], cal["y"]).astype(np.float32)


def fit_cal(p: np.ndarray, y: np.ndarray) -> dict:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def choose(P: pl.DataFrame, ids: pl.Series, gt: pl.DataFrame) -> tuple[dict, dict]:
    """P: id1, id2, y, fold, p (out-of-fold). Returns (best rule, every score)."""
    p, y, fold = P["p"].to_numpy(), P["y"].to_numpy(), P["fold"].to_numpy()
    pc = np.empty_like(p)
    for k in np.unique(fold):                                    # out-of-fold calibration
        pc[fold == k] = calibrate(p[fold == k], fit_cal(p[fold != k], y[fold != k]))
    rules = ([{"rule": "expected_f"}] + [{"rule": "thresholds", "t1": a, "t2": b} for a in T1 for b in T2]
             + [{"rule": "single", "t": t} for t in SINGLE])
    scores, best = {}, None
    for cal, pp in ((False, p), (True, pc)):
        O = one_owner(P.select("id1", "id2").with_columns(pl.Series("p", pp)))
        for r in rules:
            s = macro_f05(apply_rule(O, r), ids, gt)[0]
            key = ("cal " if cal else "") + " ".join(f"{k}={v}" for k, v in r.items())
            scores[key] = round(s, 5)
            if best is None or s > best[0] + 1e-9:
                best = (s, r | {"calibrate": cal})
    ef = scores["rule=expected_f"]
    if best[0] < ef + MARGIN:
        best = (ef, {"rule": "expected_f", "calibrate": False})
    return best[1] | {"cv_f05": round(best[0], 5)}, scores


def run(cfg: dict, split: str) -> dict:
    p4, M = work(cfg, split, "p_stage4.parquet"), work(cfg, "models")
    out, dec = work(cfg, split, "matches.parquet"), M / "decision.json"
    tsv = Path(cfg["output_dir"], "matching_results.tsv")
    if split == "train" and skip(cfg, [out, dec], [p4]):
        return {}
    if split == "test" and skip(cfg, [out, tsv], [p4, dec]):
        return {}
    P = pl.read_parquet(p4)
    rec = work(cfg, split, "records.parquet")
    s1 = (pl.scan_parquet(rec).filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country")
          .collect().sort("id1"))
    if split == "train":
        gt = load_gt(cfg)
        D, allscores = {"countries": read_json(M / "stage3_features.json")["countries"]}, {}
        for h in ("F", "T"):
            Ph = P.select("id1", "id2", "y", "fold", pl.col(f"p{h}").alias("p"))
            D[h], allscores[h] = choose(Ph, s1["id1"], gt)
            D[h]["cal"] = fit_cal(Ph["p"].to_numpy(), Ph["y"].to_numpy()) if D[h]["calibrate"] else None
            ref = {k: allscores[h][k] for k in ("rule=expected_f", "rule=thresholds t1=0.5 t2=0.73", "rule=single t=0.7",
                                                "cal rule=expected_f")}
            log(f"head {h}: best {({k: v for k, v in D[h].items() if k != 'cal'})}; reference rules {ref}")
        write_json(D, dec)
        write_json(allscores, metrics_path(cfg, "decide"))
        heads = {"F": pl.lit(True)}
    else:
        D = read_json(dec)
        fc = head_countries(cfg, D["countries"])                  # + self-trained countries (selftrain, M12)
        heads = {"F": pl.col("country").is_in(fc), "T": ~pl.col("country").is_in(fc)}
        log("head F for", fc)
    parts = []
    for h, sel in heads.items():
        Ph = P.join(s1.filter(sel).select("id1"), on="id1", how="semi")
        cal = D[h]["cal"] if D[h]["calibrate"] else None
        O = one_owner(Ph.select("id1", "id2").with_columns(pl.Series("p", calibrate(Ph[f"p{h}"].to_numpy(), cal))))
        Mh = apply_rule(O, D[h])
        mode = cfg.get("decision", {}).get("t_head_drop_content_swaps", "none")
        if h == "T" and mode != "none":                     # countries unseen in train (France); see `variants`
            n = Mh.height
            Mh = Mh.join(content_swaps(cfg, split, mode), on=["id1", "id2"], how="anti")
            log(f"head T: dropped {n - Mh.height} content-swap matches ({mode})")
        parts.append(Mh)
    Mt = pl.concat(parts).sort(["id1", "id2"])
    write_parquet(Mt, out)
    if split == "test":
        cands = pl.read_parquet(work(cfg, "test", "cand_stage2.parquet"), columns=["id1", "id2"])
        assert Mt.join(cands, on=["id1", "id2"], how="anti").height == 0, "every match must be a candidate"
        write_id_lists(Mt, rec, tsv, "matched_entity_ids")
        log(f"wrote {tsv}: {s1.height} S1, {Mt.height} matches ({Mt.height / s1.height:.2f} per S1)")
    else:
        log("train macro F0.5 (out-of-fold, chosen rules):", round(macro_f05(Mt, s1["id1"], load_gt(cfg))[0], 5))
    return {"rows_in": P.height, "rows_out": Mt.height}
