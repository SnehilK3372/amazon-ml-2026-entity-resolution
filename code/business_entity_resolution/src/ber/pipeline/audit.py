"""audit: recompute the PLAN.md section 2 data facts -> reports/audit.md (+ metrics json)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from ..io import shared, write_json
from ..log import log
from ..normalize.text import NONLATIN_RE


def run(cfg: dict, split: str) -> dict:
    tr, te = (pl.scan_parquet(shared(cfg, s, "raw.parquet")) for s in ("train", "test"))
    gt = pl.read_parquet(shared(cfg, "train", "gt_pairs.parquet"))
    rows: list[tuple[str, object, str]] = []          # (fact, measured, audit number)

    for name, lf in (("train", tr), ("test", te)):
        sz = lf.group_by("source", "country").len().collect()
        by = {(s, c): n for s, c, n in sz.iter_rows()}
        n1 = sum(n for (s, _), n in by.items() if s == 1)
        rows.append((f"{name} S1 / S2 / S3", " / ".join(f"{sum(n for (s, _), n in by.items() if s == k):,}" for k in (1, 2, 3)),
                     "2,206,821 / 5,034,616 / 5,285,603" if name == "train" else "1,732,544 / 4,887,273 / 5,082,316"))
        for c in sorted({c for _, c in by}):
            s1c = by.get((1, c), 0)
            rows.append((f"{name} {c}: S1 share, S2+S3 per S1", f"{s1c / n1:.1%}, {(by.get((2, c), 0) + by.get((3, c), 0)) / max(s1c, 1):.2f}",
                         "train 4.68/S1; test 5.5-5.8/S1"))
        e = lf.filter(pl.col("source") != 1).select((pl.col("addr_raw") == "").mean()).collect().item()
        e1 = lf.filter((pl.col("source") == 1) & (pl.col("addr_raw") == "")).select(pl.len()).collect().item()
        rows.append((f"{name} empty address S2/S3 (S1 count)", f"{e:.2%} ({e1})", "3.3% train, 2.7% test; S1 never"))

    s1 = tr.filter(pl.col("source") == 1).select("rid", "country").collect()
    recs = tr.filter(pl.col("source") != 1).select("rid", "source", "country").collect()
    k = (s1.join(gt.group_by("id1").len("g"), left_on="rid", right_on="id1", how="left")
         .with_columns(pl.col("g").fill_null(0)))
    rows.append(("matches per S1: mean, max", f"{k['g'].mean():.3f}, {k['g'].max()}", "3.46, 11"))
    for c in sorted(k["country"].unique().to_list()):
        rows.append((f"matches per S1, {c}", f"{k.filter(pl.col('country') == c)['g'].mean():.3f}", "same in US and India"))
    hist = k.with_columns(pl.col("g").clip(upper_bound=7)).group_by("g").len().sort("g")
    rows.append(("histogram 0/1/2/3/4/5/6/7+", " / ".join(f"{n / s1.height:.1%}" for n in hist["len"]),
                 "5.6/5.4/17.0/24.1/21.9/14.6/7.5/4.0%"))
    rows.append(("singleton share", f"{(k['g'] == 0).mean():.2%}", "5.58%"))
    own = gt.group_by("id2").len()
    rows.append(("matched S2/S3 IDs in exactly one list", f"{(own['len'] == 1).mean():.4%} of {own.height:,}", "100% of 7,638,365"))
    for s in (2, 3):
        r = recs.filter(pl.col("source") == s)
        rows.append((f"S{s} unmatched", f"{1 - r.join(own, left_on='rid', right_on='id2', how='semi').height / r.height:.2%}",
                     "26.6%" if s == 2 else "25.4%"))
    cc = (gt.join(s1.rename({"rid": "id1", "country": "c1"}), on="id1")
          .join(recs.select(pl.col("rid").alias("id2"), pl.col("country").alias("c2")), on="id2"))
    rows.append(("country identical on matched pairs", f"{(cc['c1'] == cc['c2']).mean():.4%}", "100%"))
    nat = (tr.filter((pl.col("country") == "India") & (pl.col("source") != 1))
           .group_by("source").agg(pl.col("name_raw").str.contains(NONLATIN_RE).mean()).sort("source").collect())
    rows.append(("India native-script names S2 / S3", " / ".join(f"{v:.1%}" for v in nat["name_raw"]), "23% / 12%"))

    md = ["# Data audit (recomputed by `python -m ber audit`)", "",
          "| Fact | Measured | Audit (PLAN.md section 2) |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out = Path(cfg["reports_dir"], "audit.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json({a: b for a, b, _ in rows}, Path(cfg["reports_dir"], "metrics", "audit.json"))
    for a, b, c in rows:
        log(f"{a}: {b}   [{c}]")
    return {"rows_in": s1.height + recs.height + gt.height, "rows_out": len(rows)}
