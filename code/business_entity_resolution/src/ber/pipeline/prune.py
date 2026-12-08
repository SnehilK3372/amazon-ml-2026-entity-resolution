"""prune: Stage 2 -> {work}/{split}/cand_stage2.parquet (+ candidate_pairs.tsv on test).

A cheap LightGBM on retrieval signals, competition features and polars set overlaps only (no
rapidfuzz, no stage-3 model). It runs part by part over the Stage 1 files, so no process holds every
pair: competition features on cos_a use per-S1 maxima and counts merged across parts (every record's
pairs are in one part); the fold models train on the pairs of a sample of S1 (`prune.train_s1`, all
of them when unset) and score train out-of-fold, test by their average. Selection keeps a pair within
the record's top m S1, s2 >= tau, and within the S1's top cap ranked over all its pairs.
"""
from __future__ import annotations

import gc
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from ..evaluate.metrics import by_country, stage_metrics
from ..io import load_gt, metrics_path, read_json, skip, work, write_json, write_parquet
from ..log import log, peak_mb
from ..models.gbdt import predict, to_matrix
from ..package.outputs import write_id_lists
from ..prune.cheap import CHEAP_FEATURES, cheap_pair_features
from .retrieve import partition_frames, stage1_parts

KEEP = ["id1", "id2", "cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "cos_d", "rk_d", "n_channels", "nostate"]
FEATURES2 = CHEAP_FEATURES + ["cos_d", "rk_d"]      # + channel D (address only, M12)
M_MAX, TAU_MIN, CAP_MAX = 8, 0.0005, 25        # the grid's loosest point: every grid setting keeps a subset of these
REC_COLS = ["rid", "hcodes", "state", "name_variants", "atoks", "addr_raw"]


PART_PAIRS = 2_000_000        # a big part is scored in record-complete pieces of at most this many pairs


def pieces(part: Path, info: dict, rec: str):
    """A Stage 1 part in record-complete pieces (all pairs of a record together, rows kept sorted by id1, id2),
    with the partition's S1 and records."""
    C = pl.read_parquet(part)
    S, R = partition_frames(rec, info["country"], info["state"], REC_COLS)
    n = -(-C.height // PART_PAIRS)
    for k in range(n):
        yield (C if n == 1 else C.filter(pl.col("id2").hash(seed=3) % n == k)), S, R


def part_features(C: pl.DataFrame, S: pl.DataFrame, R: pl.DataFrame, s1stats: str, chunk: int) -> pl.DataFrame:
    """Stage 1 pairs (sorted by id1, id2; every record complete) with the cheap features."""
    S = S.join(C.select(pl.col("id1").unique().alias("rid")), on="rid", how="semi")
    R = R.join(C.select(pl.col("id2").unique().alias("rid")), on="rid", how="semi")
    C = (C.join(pl.read_parquet(s1stats), on="id1", how="left", maintain_order="left")
         .with_columns(pl.col("cos_a").fill_null(0.0).alias("_s")))
    C = C.with_columns((pl.col("_smax") - pl.col("_s")).alias("gap1"),
                       pl.col("_s").rank("ordinal", descending=True).over("id2").alias("rrk"),
                       pl.len().over("id2").alias("n_s1_for_rec"), pl.col("_s").max().over("id2").alias("rec_best"),
                       pl.col("_ncand").alias("ncand")).with_columns((pl.col("rec_best") - pl.col("_s")).alias("gap2"))
    C = C.drop("_s", "_smax", "_ncand")
    overlap = [c for c in CHEAP_FEATURES if c not in C.columns]
    x = cheap_pair_features(C.select("id1", "id2"), S, R, chunk=chunk).sort(["id1", "id2"])
    return C.hstack(x.select([pl.col(c).cast(pl.Float32) for c in overlap]))


def _train_rows(part: Path, info: dict, rec: str, s1stats: str, chunk: int, sample: str, labels: str) -> pl.DataFrame:
    """Training rows of one part: pairs of the sampled S1, with y and fold."""
    smp, lab, out = pl.read_parquet(sample), pl.read_parquet(labels), []
    for C, S, R in pieces(part, info, rec):
        C = part_features(C, S, R, s1stats, chunk).join(smp, on="id1", how="inner")
        out.append(C.join(lab, on=["id1", "id2"], how="left").with_columns(pl.col("y").fill_null(0))
                   .select("id1", "y", "fold", *FEATURES2))
    return pl.concat(out)


def _score(part: Path, info: dict, out: str, rec: str, s1stats: str, chunk: int, models: list[str], folds: str | None,
           labels: str | None) -> pl.DataFrame:
    """Score one part: write the survivors of the loosest setting, return each S1's top pairs (s2 >= TAU_MIN)."""
    ms = [lgb.Booster(model_file=m) for m in models]
    sv, tops, n = [], [], 0
    for C, S, R in pieces(part, info, rec):
        C = part_features(C, S, R, s1stats, chunk)
        X = to_matrix(C, FEATURES2)
        if folds:                                                  # train: out-of-fold
            C = C.join(pl.read_parquet(folds), on="id1", how="left", maintain_order="left")
            C = C.join(pl.read_parquet(labels), on=["id1", "id2"], how="left", maintain_order="left").with_columns(pl.col("y").fill_null(0))
            fo, s2 = C["fold"].to_numpy(), np.zeros(C.height, np.float32)
            for k, m in enumerate(ms):
                s2[fo == k] = predict(m, X, np.flatnonzero(fo == k))
        else:
            s2 = np.mean([predict(m, X) for m in ms], axis=0)
        del X
        C = C.with_columns(pl.Series("s2", s2)).with_columns(pl.col("s2").rank("ordinal", descending=True).over("id2").alias("crank"))
        keep = KEEP + (["y", "fold"] if folds else []) + ["s2", "crank"]
        sv.append(C.filter((pl.col("crank") <= M_MAX) & (pl.col("s2") >= TAU_MIN)).select(keep))
        tops.append(C.filter(pl.col("s2") >= TAU_MIN).select("id1", "id2", "s2").sort(["id1", "s2", "id2"], descending=[False, True, False])
                    .group_by("id1", maintain_order=True).head(CAP_MAX))
        n += C.height
    pl.concat(sv).sort(["id1", "id2"]).write_parquet(out)
    log(f"scored {Path(out).name}: {n} pairs ({info['country']}, {info['state']}), worker peak {peak_mb():.0f} MB")
    return pl.concat(tops)


def run(cfg: dict, split: str) -> dict:
    pc, K = cfg["prune"], cfg["n_folds"]
    rec, out = work(cfg, split, "records.parquet"), work(cfg, split, "cand_stage2.parquet")
    done = work(cfg, split, "cand_stage1", "done.json")
    models = [work(cfg, "models", f"prune_fold{k}.txt") for k in range(K)]
    tsv, folds = Path(cfg["output_dir"], "candidate_pairs.tsv"), work(cfg, "train", "folds.parquet")
    if split == "train" and skip(cfg, [out, *models], [done, rec, folds]):
        return {}
    if split != "train" and skip(cfg, [out] + ([tsv] if split == "test" else []), [done, rec, *models]):
        return {}
    infos = [i for i in read_json(done) if i["file"]]
    parts = [work(cfg, split, "cand_stage1", i["file"]) for i in infos]
    tmp = work(cfg, split, "prune_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    C1 = pl.scan_parquet(parts)
    s1stats = str(tmp / "s1stats.parquet")
    C1.group_by("id1").agg(pl.col("cos_a").fill_null(0.0).max().alias("_smax"), pl.len().alias("_ncand")).collect().write_parquet(s1stats)
    nw, chunk = pc.get("n_workers", cfg["n_workers"]), pc["chunk_size"]
    ctx = get_context("spawn")
    labels = None
    if split == "train":
        gt = load_gt(cfg)
        labels = str(tmp / "labels.parquet")
        gt.with_columns(pl.lit(1, pl.Int8).alias("y")).write_parquet(labels)
        s1 = pl.read_parquet(folds)
        n = pc.get("train_s1")
        if n and n < s1.height:                                    # train on the pairs of a sample of S1
            s1 = s1.sample(n, seed=cfg["seed"])
        sample = str(tmp / "sample.parquet")
        s1.write_parquet(sample)
        with ProcessPoolExecutor(nw, mp_context=ctx) as ex:
            T = pl.concat(ex.map(partial(_train_rows, rec=str(rec), s1stats=s1stats, chunk=chunk, sample=sample, labels=labels),
                                 parts, infos))
        X, y, fo = to_matrix(T, FEATURES2), T["y"].to_numpy(), T["fold"].to_numpy()
        params = dict(objective="binary", learning_rate=0.1, num_leaves=pc["num_leaves"], min_data_in_leaf=pc["min_data_in_leaf"],
                      max_bin=pc["max_bin"], verbose=-1, num_threads=os.cpu_count() or 2, seed=cfg["seed"],
                      deterministic=True, force_row_wise=True)
        full = lgb.Dataset(X, y, params={"max_bin": pc["max_bin"]}, free_raw_data=False).construct()
        for k in range(K):
            m = lgb.train(params, full.subset(np.flatnonzero(fo != k)), num_boost_round=pc["rounds"])
            models[k].parent.mkdir(parents=True, exist_ok=True)
            m.save_model(models[k])
            log(f"fold {k}: trained on {(fo != k).sum()} pairs of {s1.height} S1")
        del T, X, full
        gc.collect()
    outs = [str(tmp / f"sv-{i:04d}.parquet") for i in range(len(parts))]
    with ProcessPoolExecutor(nw, mp_context=ctx) as ex:
        tops = pl.concat(ex.map(partial(_score, rec=str(rec), s1stats=s1stats, chunk=chunk, models=[str(m) for m in models],
                                        folds=str(folds) if split == "train" else None, labels=labels), parts, infos, outs))
    er = (tops.sort(["id1", "s2", "id2"], descending=[False, True, False])
          .with_columns((pl.int_range(pl.len()).over("id1") + 1).alias("erank")).filter(pl.col("erank") <= CAP_MAX)
          .select("id1", "id2", "erank"))
    Sv = (pl.scan_parquet(outs).collect().join(er, on=["id1", "id2"], how="left")
          .with_columns(pl.col("erank").fill_null(CAP_MAX + 1)))
    del tops, er
    sel = lambda m, t, c: Sv.filter((pl.col("crank") <= m) & (pl.col("s2") >= t) & (pl.col("erank") <= c))
    S2 = sel(pc["m"], pc["tau"], pc["cap"]).drop("crank", "erank").sort(["id1", "id2"])
    write_parquet(S2, out)

    ids = (pl.scan_parquet(rec).filter(pl.col("source") == 1).select(pl.col("rid").alias("id1"), "country").collect().sort("id1"))
    if split == "train":
        n_rec = dict(pl.scan_parquet(rec).filter(pl.col("source") != 1).group_by("country").len().collect().iter_rows())
        s1_true = C1.select("id1", "id2").join(gt.lazy(), on=["id1", "id2"], how="semi").select(pl.len()).collect().item()
        kept = gt.join(S2.select("id1", "id2"), on=["id1", "id2"]).height
        m = {"kept_of_stage1_true": round(kept / s1_true, 5), "stage1_true_pairs": s1_true,
             "overall": stage_metrics(S2, gt, ids["id1"], sum(n_rec.values())), "by_country": by_country(S2, gt, ids, n_rec)}
        write_json(m, metrics_path(cfg, "stage2"))
        g = []
        for mm in (3, 4, 6, 8):
            for t in (0.0005, 0.002):
                for c in (15, 25):
                    k = sel(mm, t, c)
                    kt = gt.join(k.select("id1", "id2"), on=["id1", "id2"]).height
                    g.append({"m": mm, "tau": t, "cap": c, "kept_of_stage1": kt / s1_true, "pc_all": kt / gt.height,
                              "size_per_s1": k.height / ids.height})
        g = pl.DataFrame(g).sort("size_per_s1")
        write_json(g.to_dicts(), metrics_path(cfg, "prune_grid"))
        log("stage 2", m["overall"], "kept of stage-1 true pairs", m["kept_of_stage1_true"])
        log(g)
    elif split == "test":                              # synthetic splits (sim_*) never reach the outputs
        write_id_lists(S2, rec, tsv, "candidate_entity_ids")
        log(f"wrote {tsv}: {ids.height} S1, {S2.height} pairs, {S2.height / ids.height:.2f} per S1")
    shutil.rmtree(tmp)
    return {"rows_in": C1.select(pl.len()).collect().item(), "rows_out": S2.height}
