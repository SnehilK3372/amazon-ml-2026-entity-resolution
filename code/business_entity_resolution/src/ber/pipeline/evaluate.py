"""evaluate (train): scores, loss decomposition, size/PC/RR per stage, error examples.

Writes reports/metrics/{config}_evaluate.json and reports/errors/{config}_{fp,fn}.md.
Loss of an entity = 1 - F0.5. Its "wrong matches" part is what removing the false positives would
recover; the rest is "missed matches". Error categories are checked in the order listed.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from ..evaluate.metrics import stage_metrics, stage_metrics_lazy
from ..evaluate.scorer import macro_f05
from ..io import load_gt, metrics_path, skip, work, write_json
from ..log import log
from .retrieve import stage1_parts

FP_CATS = [("record of another owner", pl.col("owned")),
           ("sibling look-alike", (pl.col("n_tsr_max") >= 85) & ((pl.col("a_tsr") >= 70) | (pl.col("b_empty_addr") == 1))),
           ("empty address", pl.col("b_empty_addr") == 1), ("other", pl.lit(True))]
FN_CATS = [("lost before stage 3", pl.col("n_tsr_max").is_null()),
           ("record given to another S1", pl.col("taken")),
           ("alias only (name token-set < 50)", pl.col("n_tsr_max") < 50), ("empty address", pl.col("b_empty_addr") == 1),
           ("native script", pl.col("b_native") == 1), ("other", pl.lit(True))]


def categorize(df: pl.DataFrame, cats: list) -> pl.DataFrame:
    expr = pl.lit(None, pl.Utf8)
    for name, cond in reversed(cats):
        expr = pl.when(cond.fill_null(False)).then(pl.lit(name)).otherwise(expr)
    return df.with_columns(expr.alias("category"))


def examples_md(df: pl.DataFrame, title: str, n: int = 30) -> str:
    out = [f"# {title}", ""]
    for (cat,), g in sorted(df.group_by(["category"]), key=lambda x: -x[1].height):
        out += [f"## {cat}: {g.height} pairs", "", "| p | S1 name | S1 address | record name | record address |", "|---|---|---|---|---|"]
        for r in g.sample(min(n, g.height), seed=42).sort("p", descending=True).iter_rows(named=True):
            cell = lambda s: (s or "").replace("|", "/")
            p = "-" if r["p"] is None else f"{r['p']:.3f}"
            out.append(f"| {p} | {cell(r['n1'])} | {cell(r['a1'])} | {cell(r['n2'])} | {cell(r['a2'])} |")
        out.append("")
    return "\n".join(out)


def run(cfg: dict, split: str) -> dict:
    mp = work(cfg, "train", "matches.parquet")
    out = metrics_path(cfg, "evaluate")
    if skip(cfg, [out], [mp]):
        return {}
    gt, Mt = load_gt(cfg), pl.read_parquet(mp)
    R = pl.read_parquet(work(cfg, "train", "records.parquet"), columns=["rid", "source", "country", "name_raw", "addr_raw"])
    s1 = R.filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country").sort("id1")
    n_rec = R.filter(pl.col("source") != 1).height
    f, ent = macro_f05(Mt, s1["id1"], gt)
    ent = ent.join(s1, on="id1")
    m = {"macro_f05": round(f, 5),
         "by_country": {c: round(v, 5) for c, v in ent.group_by("country").agg(pl.col("f").mean()).sort("country").iter_rows()},
         "by_true_count": {str(b): round(v, 5) for b, v in ent.with_columns(pl.col("G").clip(upper_bound=4).cast(pl.Int32).alias("b"))
                           .group_by("b").agg(pl.col("f").mean()).sort("b").iter_rows()}}

    # loss decomposition
    C2 = pl.read_parquet(work(cfg, "train", "cand_stage2.parquet"), columns=["id1", "id2"])
    lost = gt.join(C2, on=["id1", "id2"], how="anti")["id1"].unique().implode()
    e = ent.with_columns(pl.when(pl.col("G") == 0).then(1.0).when(pl.col("TP") == 0).then(0.0)
                         .otherwise(1.25 * pl.col("TP") / (0.25 * pl.col("G") + pl.col("TP"))).alias("f_nofp"))
    e = e.with_columns((pl.col("f_nofp") - pl.col("f")).alias("wrong"), (1 - pl.col("f_nofp")).alias("missed"),
                       pl.when(pl.col("G") == 0).then(pl.lit("singleton")).when(pl.col("G") == 1).then(pl.lit("single-match"))
                       .otherwise(pl.lit("multi-match")).alias("kind"), pl.col("id1").is_in(lost).alias("lost"))
    N = e.height
    m["loss"] = round(1 - f, 5)
    m["loss_decomposition"] = {f"{kind}: {part}": round(float(g[part].sum()) / N, 5)
                               for (kind,), g in sorted(e.group_by(["kind"])) for part in ("missed", "wrong")}
    m["loss_share_on_entities_with_a_pair_lost_before_stage3"] = round(float(e.filter("lost").select(1 - pl.col("f")).sum().item())
                                                                     / max(float((1 - e["f"]).sum()), 1e-9), 4)
    m["stages"] = {"stage1": stage_metrics_lazy(pl.scan_parquet(stage1_parts(cfg, "train")), gt, s1, {"all": n_rec}),
                   "stage2": stage_metrics(C2, gt, s1["id1"], n_rec), "matches": stage_metrics(Mt, gt, s1["id1"], n_rec)}

    # error examples
    P4 = pl.read_parquet(work(cfg, "train", "p_stage4.parquet"), columns=["id1", "id2", "p"])
    F3 = pl.scan_parquet(sorted(work(cfg, "train", "feats3").glob("part-*.parquet"))).select(
        "id1", "id2", "n_tsr_max", "a_tsr", "b_empty_addr", "b_native").collect()
    info = lambda d: (d.join(P4, on=["id1", "id2"], how="left").join(F3, on=["id1", "id2"], how="left")
                      .join(R.select(pl.col("rid").alias("id1"), pl.col("name_raw").alias("n1"), pl.col("addr_raw").alias("a1")), on="id1")
                      .join(R.select(pl.col("rid").alias("id2"), pl.col("name_raw").alias("n2"), pl.col("addr_raw").alias("a2")), on="id2"))
    fp = info(Mt.join(gt, on=["id1", "id2"], how="anti")).with_columns(pl.col("id2").is_in(gt["id2"].implode()).alias("owned"))
    fn = info(gt.join(Mt, on=["id1", "id2"], how="anti")).with_columns(pl.col("id2").is_in(Mt["id2"].implode()).alias("taken"))
    fp, fn = categorize(fp, FP_CATS), categorize(fn, FN_CATS)
    m["false_positives"] = dict(fp.group_by("category").len().sort("len", descending=True).iter_rows())
    m["false_negatives"] = dict(fn.group_by("category").len().sort("len", descending=True).iter_rows())
    d = Path(cfg["reports_dir"], "errors")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{cfg['name']}_fp.md").write_text(examples_md(fp, f"False positives ({cfg['name']}, out-of-fold)"), encoding="utf-8")
    (d / f"{cfg['name']}_fn.md").write_text(examples_md(fn, f"False negatives ({cfg['name']}, out-of-fold)"), encoding="utf-8")
    write_json(m, out)
    for k, v in m.items():
        log(k, v)
    return {"rows_in": Mt.height, "rows_out": fp.height + fn.height}
