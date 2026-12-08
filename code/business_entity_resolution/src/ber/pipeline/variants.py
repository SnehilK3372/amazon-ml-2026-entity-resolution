"""variants (test): alternative matching files for leaderboard A/B tests -> {work}/variants/<name>/matching_results.tsv.

Nothing in output/ changes. Each variant starts from the final test matches:
- t_empty: every match of countries unseen in train (France) removed. Its score gives US/India's
  test score, and with the main submission's score, France's.
- t_drop_swaps_diff_address / t_drop_swaps_all: the `decide` option `decision.t_head_drop_content_swaps`
  (France matches whose names differ by an unexplained content word; see decide.content_swaps).
- t_shape (M16): the unseen countries' stage-4 logits shifted by one constant, found by bisection, so that their
  matches per S1 equal the train countries' on test; then the same one-owner and decision rule. Label-free;
  only the unseen countries' matches change.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ..io import read_json, work, write_json
from ..log import log
from ..package.outputs import write_id_lists
from ..decide.rules import one_owner
from .decide import apply_rule, calibrate, content_swaps
from .stage3 import head_countries


def run(cfg: dict, split: str) -> dict:
    rec, Mt = work(cfg, "test", "records.parquet"), pl.read_parquet(work(cfg, "test", "matches.parquet"))
    known = read_json(work(cfg, "models", "decision.json"))["countries"]
    s1 = pl.scan_parquet(rec).filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country").collect()
    unseen = s1.filter(~pl.col("country").is_in(known)).select("id1")
    T = Mt.join(unseen, on="id1", how="semi")
    V = {"t_empty": Mt.join(unseen, on="id1", how="anti")}
    for mode in ("different_address", "all"):
        drop = T.join(content_swaps(cfg, "test", mode), on=["id1", "id2"], how="semi")
        V[f"t_drop_swaps_{'diff_address' if mode == 'different_address' else 'all'}"] = Mt.join(drop, on=["id1", "id2"], how="anti")
    V["t_shape"], shape = shape_matched(cfg, Mt, s1, known)
    summary = {"main_matches": Mt.height, "unseen_country_s1": unseen.height, "t_shape_calibration": shape}
    for name, m in V.items():
        write_id_lists(m, rec, work(cfg, "variants", name, "matching_results.tsv"), "matched_entity_ids")
        summary[name] = {"matches": m.height, "removed": Mt.height - m.height,
                         "removed_per_unseen_s1": round((Mt.height - m.height) / max(unseen.height, 1), 4)}
    write_json(summary, work(cfg, "variants", "summary.json"))
    log(summary)
    return {"rows_in": Mt.height, "rows_out": len(V)}


def shape_matched(cfg: dict, Mt: pl.DataFrame, s1: pl.DataFrame, known: list[str]) -> tuple[pl.DataFrame, dict]:
    """Shift the unseen countries' logits so their matches per S1 equal the train countries' on test."""
    D = read_json(work(cfg, "models", "decision.json"))
    fc = head_countries(cfg, known)
    unseen = s1.filter(~pl.col("country").is_in(known))
    tr = s1.filter(pl.col("country").is_in(known))
    target_k = Mt.join(tr.select("id1"), on="id1", how="semi").height / tr.height
    target_e = 1 - Mt.join(tr.select("id1"), on="id1", how="semi")["id1"].n_unique() / tr.height
    P = pl.read_parquet(work(cfg, "test", "p_stage4.parquet")).join(unseen.select("id1", "country"), on="id1")
    P = P.with_columns(pl.when(pl.col("country").is_in(fc)).then(pl.col("pF")).otherwise(pl.col("pT")).alias("p0"))
    h = "F" if set(unseen["country"].unique().to_list()) <= set(fc) else "T"
    x = np.clip(P["p0"].to_numpy(), 1e-6, 1 - 1e-6)
    logit = np.log(x / (1 - x))

    def decide_at(delta: float) -> pl.DataFrame:
        p = (1 / (1 + np.exp(-(logit + delta)))).astype(np.float32)
        p = calibrate(p, D[h]["cal"] if D[h]["calibrate"] else None)
        return apply_rule(one_owner(P.select("id1", "id2").with_columns(pl.Series("p", p))), D[h])

    stats = lambda m: (m.height / unseen.height, 1 - m["id1"].n_unique() / unseen.height)
    lo, hi = -2.0, 2.0
    for _ in range(12):                                      # matches per S1 grow with the shift
        mid = (lo + hi) / 2
        k, _ = stats(decide_at(mid))
        lo, hi = (mid, hi) if k < target_k else (lo, mid)
    delta = round((lo + hi) / 2, 4)
    M = decide_at(delta)
    k, e = stats(M)
    k0, e0 = stats(Mt.join(unseen.select("id1"), on="id1", how="semi"))
    info = {"delta_logit": delta, "target_matches_per_s1": round(target_k, 4), "target_empty_share": round(target_e, 4),
            "before": {"matches_per_s1": round(k0, 4), "empty_share": round(e0, 4)},
            "after": {"matches_per_s1": round(k, 4), "empty_share": round(e, 4)}}
    log("t_shape", info)
    return pl.concat([Mt.join(unseen.select("id1"), on="id1", how="anti"), M.select("id1", "id2")]).sort(["id1", "id2"]), info
