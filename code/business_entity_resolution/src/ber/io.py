"""Paths, TSV reading, rid encoding, freshness checks and atomic writes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl

from .log import log


def shared(cfg: dict, *p) -> Path:
    """Slice-independent artefacts (raw tables, ground truth, learned maps)."""
    return Path(cfg["shared_dir"], *p)


def work(cfg: dict, *p) -> Path:
    return Path(cfg["work_dir"], *p)


def metrics_path(cfg: dict, what: str) -> Path:
    return Path(cfg["reports_dir"], "metrics", f"{cfg['name']}_{what}.json")


def read_tsv(path: Path, cols: list[str] | None = None) -> pl.DataFrame:
    """Quotes are never parsed: names contain them."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=cols)
    return df.with_columns([pl.col(c).fill_null("") for c in df.columns])


def rid_expr(col: str = "entity_id") -> pl.Expr:
    """S1-5 -> 1_000_000_005: source x 1e9 + numeric part."""
    return pl.col(col).str.slice(1, 1).cast(pl.Int64) * 1_000_000_000 + pl.col(col).str.slice(3).cast(pl.Int64)


def skip(cfg: dict, outs: list[Path], ins: list[Path]) -> bool:
    """True (and log it) when every output exists and is newer than every input, unless --force."""
    if cfg.get("force") or not all(Path(o).exists() for o in outs):
        return False
    newest_in = max((Path(i).stat().st_mtime for i in ins if Path(i).exists()), default=0.0)
    if min(Path(o).stat().st_mtime for o in outs) >= newest_in:
        log("skip: outputs are newer than inputs (use --force to redo)")
        return True
    return False


def write_parquet(df: pl.DataFrame, path: Path, **kw) -> None:
    """Write to a temp file, then rename, so a crash never leaves a 'fresh' partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, **kw)
    os.replace(tmp, path)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def s1_ids(cfg: dict, split: str) -> pl.Series:
    return (pl.scan_parquet(work(cfg, split, "records.parquet")).filter(pl.col("source") == 1)
            .select(pl.col("rid").alias("id1")).collect().sort("id1")["id1"])


def load_gt(cfg: dict) -> pl.DataFrame:
    """Train true pairs (id1, id2) restricted to the S1 entities of this config's records."""
    gt = pl.read_parquet(shared(cfg, "train", "gt_pairs.parquet"))
    return gt.join(s1_ids(cfg, "train").to_frame(), on="id1", how="semi")
