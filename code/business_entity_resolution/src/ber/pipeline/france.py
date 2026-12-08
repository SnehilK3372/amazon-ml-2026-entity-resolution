"""france: label-free checks on test predictions (PLAN.md M9) -> reports/metrics/{config}_france_checks.json.

Per country: predicted matches per S1 and empty share (final decisions), uncertain pairs per S1
(0.1 < p < 0.9 after one owner) for the final p, stage-3 T and stage-3 F (F on France = "before M9"),
and the share of predicted matches whose record adds a sibling word or moves the house number.
Also 50 random decisions for France to read for bugs (never used as labels).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from ..decide.rules import one_owner
from ..features.numbers import REL
from ..io import metrics_path, skip, work, write_json
from ..log import log

TARGETS = {"matches_per_s1": (3.2, 3.6), "empty_share": (0.045, 0.07), "uncertain_per_s1": (0.0, 0.3)}
MOVED = [REL["one_digit_changed_last"], REL["one_digit_changed"], REL["small_delta"]]


def uncertain(P: pl.DataFrame, col: str, s1: pl.DataFrame) -> dict:
    O = one_owner(P.select("id1", "id2", pl.col(col).alias("p")))
    u = O.filter((pl.col("p") > 0.1) & (pl.col("p") < 0.9)).join(s1, on="id1").group_by("country").len()
    n = s1.group_by("country").len("n")
    return {c: round(v / nn, 4) for c, v, nn in n.join(u, on="country", how="left").fill_null(0).select("country", "len", "n").iter_rows()}


def run(cfg: dict, split: str) -> dict:
    W = lambda f: work(cfg, "test", f)
    out = metrics_path(cfg, "france_checks")
    if skip(cfg, [out], [W("matches.parquet"), W("p_stage4.parquet")]):
        return {}
    R = pl.read_parquet(W("records.parquet"), columns=["rid", "source", "country", "name_raw", "addr_raw"])
    s1 = R.filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country")
    Mt = pl.read_parquet(W("matches.parquet"))
    n = s1.join(Mt.group_by("id1").len("k"), on="id1", how="left").fill_null(0)
    P4, P3 = pl.read_parquet(W("p_stage4.parquet")), pl.read_parquet(W("p_stage3.parquet"))
    F3 = pl.scan_parquet(sorted(W("feats3").glob("part-*.parquet"))).select("id1", "id2", "ext_sib_cnt", "hn_rel").collect()
    sib = (Mt.join(F3, on=["id1", "id2"]).join(s1, on="id1").group_by("country")
           .agg(((pl.col("ext_sib_cnt") > 0) | pl.col("hn_rel").is_in(MOVED)).mean().alias("share")))
    unc = {"final": uncertain(P4, "p", s1), "stage3_T": uncertain(P3, "pT", s1), "stage3_F": uncertain(P3, "pF", s1)}
    m = {}
    for (c,), g in sorted(n.group_by(["country"])):
        m[c] = {"s1": g.height, "matches_per_s1": round(g["k"].mean(), 3), "empty_share": round((g["k"] == 0).mean(), 4),
                "uncertain_per_s1": unc["final"].get(c, 0.0), "uncertain_stage3_T": unc["stage3_T"].get(c, 0.0),
                "uncertain_stage3_F_before_M9": unc["stage3_F"].get(c, 0.0),
                "matches_with_sibling_word_or_moved_number": round(sib.filter(pl.col("country") == c)["share"].item(), 4)}
        m[c]["within_targets"] = {k: lo <= m[c][k] <= hi for k, (lo, hi) in TARGETS.items()}
    write_json(m, out)
    for c, v in m.items():
        log(c, v)

    fr = s1.filter(pl.col("country") == "France").sample(min(50, s1.filter(pl.col("country") == "France").height), seed=cfg["seed"])
    if fr.height:
        names = R.select(pl.col("rid").alias("id2"), pl.col("name_raw").alias("n2"), pl.col("addr_raw").alias("a2"))
        D = (fr.join(R.select(pl.col("rid").alias("id1"), "name_raw", "addr_raw"), on="id1")
             .join(P4.select("id1", "id2", "p"), on="id1", how="left").join(names, on="id2", how="left")
             .join(Mt.with_columns(pl.lit("MATCH").alias("decision")), on=["id1", "id2"], how="left").sort(["id1", "p"], descending=[False, True]))
        md = ["# 50 random French decisions (read for bugs only; never labels)", ""]
        for (i,), g in D.group_by(["id1"], maintain_order=True):
            md += [f"**{g['name_raw'][0]}** — {g['addr_raw'][0]}", ""]
            md += [f"- {r['decision'] or 'no'} p={r['p']:.3f}: {r['n2']} — {r['a2']}" for r in g.iter_rows(named=True) if r["p"] is not None]
            md.append("")
        Path(cfg["reports_dir"], "errors").mkdir(parents=True, exist_ok=True)
        Path(cfg["reports_dir"], "errors", f"{cfg['name']}_france_sample.md").write_text("\n".join(md), encoding="utf-8")
    return {"rows_in": Mt.height, "rows_out": len(m)}
