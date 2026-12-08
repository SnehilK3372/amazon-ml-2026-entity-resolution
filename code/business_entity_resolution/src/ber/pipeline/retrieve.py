"""retrieve: Stage 1 -> {work}/{split}/cand_stage1/part-*.parquet (+ done.json listing the partitions).

One task per (country, state) partition of the S1 entities (channel A top k_a), plus one no-state
pass per country: records with no state against ALL S1 of that country (channel A top k_a_nostate,
channel C top k_c_nostate). Channels B and C run in every task; channel D (address only, top k_d, M12)
in the state partitions. Tasks run in a spawn pool, biggest first; each worker loads only
its own partition and writes its own part file (sorted by id1, id2), so no process holds all pairs.
Every record's pairs are in one part. `--frac f` times the retrieval on a fraction f of S1 (with
their records) and of the other records, for the runtime-scaling table, and keeps no candidates.
"""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from ..evaluate.metrics import stage_metrics_lazy
from ..io import load_gt, metrics_path, read_json, shared, skip, work, write_json, write_parquet
from ..log import log, peak_mb
from ..retrieve.address import address_channel
from ..retrieve.partition import retrieve_partition_chunked
from ..retrieve.tokens import require_fixed_hash_seed

COLS = ["rid", "name_variants", "domains", "atoks", "hcodes"]


def stage1_parts(cfg: dict, split: str) -> list[Path]:
    return sorted(work(cfg, split, "cand_stage1").glob("part-*.parquet"))


def partition_frames(path: str, country: str, state: str | None, cols: list[str], keep: str | None = None):
    """The S1 and records of one retrieval task (the same filters everywhere)."""
    lf = pl.scan_parquet(path).filter(pl.col("country") == country)
    if keep:
        lf = lf.join(pl.scan_parquet(keep), on="rid", how="semi")
    S, R = lf.filter(pl.col("source") == 1), lf.filter(pl.col("source") != 1)
    if state is None:
        R = R.filter(pl.col("state").is_null())
    else:
        S, R = S.filter(pl.col("state") == state), R.filter(pl.col("state") == state)
    return S.select(cols).collect().sort("rid"), R.select(cols).collect().sort("rid")


def _partition(args: tuple) -> dict:
    path, keep, country, state, k_a, rc, exclude, out = args
    require_fixed_hash_seed()
    t = time.time()
    S, R = partition_frames(path, country, state, COLS, keep)
    info = {"country": country, "state": state, "s1": S.height, "records": R.height, "file": None, "pairs": 0}
    if S.height and R.height:
        k_c = rc["k_c"] if state is not None else rc.get("k_c_nostate", rc["k_c"])
        C = retrieve_partition_chunked(S, R, exclude, k_a=k_a, k_b=rc["k_b"], k_c=k_c, cap_abs=rc["df_cap_abs"],
                                       cap_frac_a=rc["df_cap_frac_a"], cap_frac_b=rc["df_cap_frac_b"],
                                       max_queries=rc.get("max_queries", 200_000))
        k_d = rc.get("k_d", 0) if state is not None else rc.get("k_d_nostate", 0)
        if k_d:
            D = address_channel(S, R, exclude, k_d, rc["df_cap_abs"], rc["df_cap_frac_a"], rc.get("max_queries", 200_000))
            C = C.join(D, on=["id1", "id2"], how="full", coalesce=True)
        else:
            C = C.with_columns(pl.lit(None, pl.Float32).alias("cos_d"), pl.lit(None, pl.Int32).alias("rk_d"))
        C = C.with_columns((pl.col("n_channels").fill_null(0) + pl.col("rk_d").is_not_null().cast(pl.Int8)).alias("n_channels"),
                           pl.lit(int(state is None), pl.Int8).alias("nostate")).sort(["id1", "id2"])
        C.write_parquet(out)
        info |= {"file": Path(out).name, "pairs": C.height}
    return info | {"seconds": round(time.time() - t, 1), "peak_mb": round(peak_mb())}


def sample_keep(cfg: dict, split: str, frac: float) -> Path:
    """rids of a fraction of S1, the records they own, and the same fraction of the other records."""
    lf = pl.scan_parquet(work(cfg, split, "records.parquet")).select("rid", "source")
    h = (pl.col("rid").hash(seed=cfg["seed"]) % 1_000_000) < int(frac * 1_000_000)
    s1 = lf.filter((pl.col("source") == 1) & h).select("rid").collect()
    other = lf.filter((pl.col("source") != 1) & h).select("rid").collect()
    if split == "train":
        gt = load_gt(cfg)
        other = pl.concat([gt.join(s1, left_on="id1", right_on="rid", how="semi").select(pl.col("id2").alias("rid")),
                           other.join(gt, left_on="rid", right_on="id2", how="anti")])
    path = work(cfg, split, "scaling_keep.parquet")
    write_parquet(pl.concat([s1, other]).unique().sort("rid"), path)
    return path


def run(cfg: dict, split: str) -> dict:
    rec, exp = work(cfg, split, "records.parquet"), shared(cfg, "maps", "exclude.json")
    out, done = work(cfg, split, "cand_stage1"), work(cfg, split, "cand_stage1", "done.json")
    frac = cfg.get("frac", 1.0)
    if frac >= 1 and skip(cfg, [done], [rec, exp]):
        return {}
    rc, ex = cfg["retrieve"], read_json(exp)
    keep = str(sample_keep(cfg, split, frac)) if frac < 1 else None
    tmp = work(cfg, split, "cand_stage1.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    lf = pl.scan_parquet(rec)
    if keep:
        lf = lf.join(pl.scan_parquet(keep), on="rid", how="semi")
    groups = lf.filter(pl.col("source") == 1).group_by("country", "state").len().collect()
    tasks = [(c, st, rc["k_a"], n) for c, st, n in groups.rows() if st is not None]
    tasks += [(c, None, rc["k_a_nostate"], g["len"].sum()) for (c,), g in groups.group_by(["country"])]
    tasks.sort(key=lambda t: (-t[3], t[0], t[1] or ""))                  # biggest first
    jobs = [(str(rec), keep, c, st, k, rc, frozenset(ex.get(c, ex["default"])), str(tmp / f"part-{i:04d}.parquet"))
            for i, (c, st, k, _) in enumerate(tasks)]
    t = time.time()
    with ProcessPoolExecutor(rc.get("n_workers", cfg["n_workers"]), mp_context=get_context("spawn")) as pool:
        infos = list(pool.map(_partition, jobs))
    secs = round(time.time() - t, 1)
    n1, npairs = int(groups["len"].sum()), sum(i["pairs"] for i in infos)
    for i in infos:
        log("partition", i)
    log(f"{len(jobs)} partitions, {secs}s: {npairs} pairs, {npairs / n1:.1f} per S1")

    sp = metrics_path(cfg, f"retrieve_scaling_{split}")
    scaling = read_json(sp) if sp.exists() else {}
    scaling[str(frac)] = {"seconds": secs, "s1": n1, "pairs": npairs, "n_workers": rc.get("n_workers", cfg["n_workers"]),
                          "partitions": infos}
    write_json(scaling, sp)
    if keep:
        shutil.rmtree(tmp)
        Path(keep).unlink()
        return {"rows_in": n1, "rows_out": npairs}

    write_json(infos, tmp / "done.json")                                  # the completion marker
    shutil.rmtree(out, ignore_errors=True)
    tmp.replace(out)
    if split == "train":
        gt = load_gt(cfg)
        R = pl.scan_parquet(rec).select("rid", "source", "country")
        s1 = R.filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country").collect().sort("id1")
        n_rec = dict(R.filter(pl.col("source") != 1).group_by("country").len().collect().iter_rows())
        C = pl.scan_parquet(stage1_parts(cfg, split))
        m = {"seconds": secs, "overall": stage_metrics_lazy(C, gt, s1, n_rec),
             "by_channel": {ch: stage_metrics_lazy(C.filter(pl.col(f"rk_{ch}").is_not_null()), gt, s1, n_rec) for ch in "abcd"},
             "nostate_pass": stage_metrics_lazy(C.filter(pl.col("nostate") == 1), gt, s1, n_rec),
             "by_country": {c: stage_metrics_lazy(C.join(s1.filter(pl.col("country") == c).lazy(), on="id1", how="semi"),
                                                  gt, s1.filter(pl.col("country") == c), n_rec, c) for c in sorted(n_rec)}}
        write_json(m, metrics_path(cfg, "stage1"))
        log("stage 1", m["overall"])
        log("channels", {k: (v["pc"], v["per_s1"]) for k, v in m["by_channel"].items()})
    return {"rows_in": n1, "rows_out": npairs}
