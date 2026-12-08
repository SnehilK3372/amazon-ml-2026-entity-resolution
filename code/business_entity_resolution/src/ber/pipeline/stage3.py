"""train3 / predict3: Stage 3 models -> {work}/{split}/p_stage3.parquet (id1, id2, (y, fold), p, pF, pT).

Model F (train countries): every Stage 3 feature. Model T (France and any country unseen in train):
no label word tables (LO), plus per-country percentile copies of continuous features (unsupervised)
and the substitution share; trained on pooled US + India. Train: fold models fit on the pairs of
`models.train_fraction` of the S1 entities, then out-of-fold p for EVERY train pair, streamed part by
part (so stage 4 sees complete competition); optional LOCO checks (`models.loco`). Test: the fold
models' average, p = F for train countries and T for the rest.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from ..evaluate.metrics import decision_scores, label_free
from ..features.logodds import LO, apply_lo, lo_tables, oof_lo
from ..io import load_gt, metrics_path, read_json, skip, work, write_json, write_parquet
from ..log import log
from ..models.gbdt import dataset, fit, gain_share, predict, to_matrix

EXCLUDE = {"id1", "id2", "y", "fold", "a_country", "ext", "mis", "lgp"}
PCT = ["s2", "cos_a", "cos_b", "cos_c", "cos_d", "gap1", "gap2", "rec_best", "n_ratio_max", "n_tsr_max", "n_tsort_max",
       "n_partial_max", "n_jw_max", "n_compact_ratio", "a_ratio", "a_tsr", "a_partial", "a_tsort", "n_jacc",
       "n_idf_cov", "a_jacc", "a_idf_cov", "a_idf_cov_b"]
T_ONLY = {"sub_diff_share"}                       # M9: unsupervised substitution share, for the transfer model


def parts3(cfg: dict, split: str) -> list[Path]:
    return sorted(work(cfg, split, "feats3").glob("part-*.parquet"))


def prepare3(cfg: dict, split: str) -> Path:
    """pct3.parquet: per-country percentile copies of PCT, row-aligned with the feats3 parts (one column at a time)."""
    out, parts = work(cfg, split, "pct3.parquet"), parts3(cfg, split)
    if out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in parts):
        return out
    lf = pl.scan_parquet(parts)
    base = lf.select("id1", "id2").collect()
    cols = [lf.select((pl.col(c).rank("average").over("a_country") / pl.len().over("a_country")).cast(pl.Float32)
                      .alias(f"pct_{c}")).collect().to_series() for c in PCT]
    write_parquet(base.hstack(cols), out)
    return out


def aligned(frames: list[pl.DataFrame]) -> pl.DataFrame:
    for f in frames[1:]:
        assert f["id1"].equals(frames[0]["id1"]) and f["id2"].equals(frames[0]["id2"]), "row-aligned tables disagree"
    return pl.concat([frames[0]] + [f.drop("id1", "id2") for f in frames[1:]], how="horizontal")


def frame3(cfg: dict, split: str, where: pl.Expr | None = None, extra: tuple = ()) -> pl.DataFrame:
    """Stage 3 parts + log-odds + percentile copies (+ extra row-aligned tables), optionally filtered, in memory."""
    lfs = [pl.scan_parquet(parts3(cfg, split)).drop("ext", "mis", "lgp"), pl.scan_parquet(work(cfg, split, "lo3.parquet")),
           pl.scan_parquet(prepare3(cfg, split))] + [pl.scan_parquet(e) for e in extra]
    return aligned([(lf if where is None else lf.filter(where)).collect() for lf in lfs])


load3 = frame3
KEYS = ("id1", "id2", "y", "fold", "a_country")


def columns3(cfg: dict, split: str, extra: tuple = ()) -> list[str]:
    """frame3's column names, in the same order, read from the parquet schemas only."""
    cols = [c for c in pl.read_parquet_schema(parts3(cfg, split)[0]) if c not in ("ext", "mis", "lgp")]
    for src in (work(cfg, split, "lo3.parquet"), prepare3(cfg, split), *extra):
        cols += [c for c in pl.read_parquet_schema(src) if c not in ("id1", "id2")]
    return cols


def matrix3(cfg: dict, split: str, names: list[str], where: pl.Expr | None = None,
            extra: tuple = ()) -> tuple[np.ndarray, pl.DataFrame]:
    """(float32 matrix of `names`, keys: id1, id2, (y, fold), a_country) for the rows of frame3 that pass
    `where`, filled one column at a time from the row-aligned parquet sources: the whole frame is never
    in memory (on the full data it would double the RAM of training)."""
    srcs = [(pl.scan_parquet(parts3(cfg, split)), set(pl.read_parquet_schema(parts3(cfg, split)[0])))]
    for src in (work(cfg, split, "lo3.parquet"), prepare3(cfg, split), *extra):
        srcs.append((pl.scan_parquet(src), set(pl.read_parquet_schema(src))))
    keys = srcs[0][0].select([c for c in KEYS if c in srcs[0][1]]).collect()
    mask = None if where is None else keys.select(where.alias("_m")).to_series().to_numpy()
    if mask is not None:
        keys = keys.filter(pl.Series(mask))
    X = np.empty((keys.height, len(names)), np.float32)
    for j, c in enumerate(names):
        lf = next(lf for lf, cols in srcs if c in cols)
        v = lf.select(pl.col(c).cast(pl.Float32)).collect().to_series().to_numpy()
        X[:, j] = v if mask is None else v[mask]
    return X, keys


def chunks3(cfg: dict, split: str, extra: tuple = ()):
    """The same table as frame3, one feats3 part at a time (bounded memory)."""
    others, off = [pl.read_parquet(o) for o in (work(cfg, split, "lo3.parquet"), prepare3(cfg, split), *extra)], 0
    for p in parts3(cfg, split):                         # the aligned tables are read once and sliced in memory
        F = pl.read_parquet(p).drop("ext", "mis", "lgp")
        yield aligned([F] + [o.slice(off, F.height) for o in others])
        off += F.height


def train_where(cfg: dict) -> pl.Expr | None:
    frac = cfg["models"].get("train_fraction", 1.0)
    return None if frac >= 1 else (pl.col("id1").hash(seed=11) % 10_000) < int(frac * 10_000)


def fold_models(X: np.ndarray, y: np.ndarray, fold: np.ndarray, id1: pl.Series, names: list[str]) -> list[lgb.Booster]:
    ds = dataset(X, y, names)
    return [fit(ds, np.flatnonzero(fold != k), id1) for k in np.unique(fold)]


def stream_predict(chunks, heads: dict, oof: bool) -> pl.DataFrame:
    """heads: name -> (fold models, feature names). oof: model k scores fold k; else the average."""
    out = []
    for ch in chunks:
        cols = [pl.Series(f"p{h}", np.zeros(ch.height, np.float32)) for h in heads]
        for j, (h, (ms, names)) in enumerate(heads.items()):
            X, p = to_matrix(ch, names), cols[j].to_numpy().copy()
            if oof:
                fo = ch["fold"].to_numpy()
                for k, m in enumerate(ms):
                    p[fo == k] = predict(m, X, np.flatnonzero(fo == k))
            else:
                p = np.mean([predict(m, X) for m in ms], axis=0).astype(np.float32)
            cols[j] = pl.Series(f"p{h}", p)
        out.append(ch.select([c for c in ("id1", "id2", "y", "fold", "a_country") if c in ch.columns]).with_columns(cols))
    return pl.concat(out)


def feature_sets(cols: list[str]) -> dict[str, list[str]]:
    f = [c for c in cols if c not in EXCLUDE and not c.startswith("pct_")]
    return {"F": [c for c in f if c not in T_ONLY], "T": [c for c in f if c not in LO] + [c for c in cols if c.startswith("pct_")]}


def strings3(cfg: dict) -> pl.DataFrame:
    return pl.scan_parquet(parts3(cfg, "train")).select(
        "id1", "id2", "a_country", "y", "fold", "n_tsr_max", "ext", "mis", "lgp").collect()


def s1_frame(cfg: dict, split: str) -> pl.DataFrame:
    return (pl.scan_parquet(work(cfg, split, "records.parquet")).filter(pl.col("source") == 1)
            .select(pl.col("rid").alias("id1"), "country").collect().sort("id1"))


def loco(F: pl.DataFrame, X: np.ndarray, names: list[str], s1: pl.DataFrame, gt: pl.DataFrame,
         strings: pl.DataFrame | None = None) -> dict:
    """Train on one train country, score another. With `strings` (model F), the label word tables are
    refit on the source country only: out-of-fold on the source rows, all source rows for the target."""
    country, y, out = F["a_country"].to_numpy(), F["y"].to_numpy(), {}
    if strings is not None:
        strings = strings.join(F.select("id1", "id2"), on=["id1", "id2"], how="semi")
    for src in sorted(set(country)):
        for tgt in sorted(set(country) - {src}):
            a, b = np.flatnonzero(country == src), np.flatnonzero(country == tgt)
            Xl = X
            if strings is not None:
                Xl, Ss = X.copy(), strings.filter(pl.col("a_country") == src)
                for rows, lo in ((a, oof_lo(Ss)), (b, apply_lo(strings.filter(pl.col("a_country") == tgt), lo_tables(Ss)))):
                    for c in LO:
                        Xl[rows, names.index(c)] = lo[c].to_numpy()
            m = fit(dataset(Xl, y, names), a, F["id1"])
            P = F[b].select("id1", "id2").with_columns(pl.Series("p", predict(m, Xl, b)))
            out[f"{src}->{tgt}"] = decision_scores(P, s1.filter(pl.col("country") == tgt), gt)
            log(f"LOCO {src}->{tgt}", out[f"{src}->{tgt}"])
    return out


def train(cfg: dict) -> dict:
    lo3, M = work(cfg, "train", "lo3.parquet"), work(cfg, "models")
    outs = [work(cfg, "train", "p_stage3.parquet")] + [M / f"stage3_{h}_fold{k}.txt" for h in "FT" for k in range(cfg["n_folds"])]
    if skip(cfg, outs, [lo3, work(cfg, "train", "folds.parquet")]):
        return {}
    sets = feature_sets(columns3(cfg, "train"))
    s1, gt = s1_frame(cfg, "train"), load_gt(cfg)
    heads, res = {}, {}
    for h in ("F", "T"):
        X, F = matrix3(cfg, "train", sets[h], train_where(cfg))
        y, fold = F["y"].to_numpy(), F["fold"].to_numpy()
        res["train_rows"] = F.height
        ds = dataset(X, y, sets[h])
        if not cfg["models"].get("loco", True):
            X = None                                   # binned now; LOCO (dev only) still needs the raw matrix
        ms = [fit(ds, np.flatnonzero(fold != k), F["id1"]) for k in np.unique(fold)]
        del ds
        for k, m in enumerate(ms):
            m.save_model(M / f"stage3_{h}_fold{k}.txt")
        heads[h] = (ms, sets[h])
        if cfg["models"].get("loco", True):
            res[f"loco_{h}"] = loco(F, X, sets[h], s1, gt, strings3(cfg) if h == "F" else None)
        del X
    write_json({"sets": sets, "countries": sorted(F["a_country"].unique().to_list())}, M / "stage3_features.json")
    del F
    P = stream_predict(chunks3(cfg, "train"), heads, oof=True)
    for h in ("F", "T"):
        res[h] = decision_scores(P.select("id1", "id2", pl.col(f"p{h}").alias("p")), s1, gt) | {
            "n_features": len(sets[h]), "gain_fold0": gain_share(heads[h][0][0])}
        log(f"stage 3 {h}", {k: v for k, v in res[h].items() if k != "gain_fold0"})
    write_parquet(P.drop("a_country").with_columns(pl.col("pF").alias("p")), outs[0])
    write_json(res, metrics_path(cfg, "stage3"))
    if cfg["models"].get("loco", True):
        write_json({h: {"in_country": res[h].get("expected_f_by_country"), "loco": res[f"loco_{h}"]} for h in "FT"},
                   metrics_path(cfg, "loco"))
    return {"rows_in": P.height, "rows_out": P.height}


def selftrain_marker(cfg: dict) -> Path:
    return work(cfg, "models", "selftrain.json")


def head_countries(cfg: dict, countries: list[str]) -> list[str]:
    """Countries scored by head F on test: the train countries, plus the self-trained ones once `selftrain` ran."""
    m = selftrain_marker(cfg)
    return sorted(set(countries) | set(read_json(m)["countries"])) if m.exists() else countries


def predict_test(cfg: dict) -> dict:
    M = work(cfg, "models")
    meta = read_json(M / "stage3_features.json")
    models = {h: [M / f"stage3_{h}_fold{k}.txt" for k in range(cfg["n_folds"])] for h in "FT"}
    out = work(cfg, "test", "p_stage3.parquet")
    from .stage3cb import cb_paths, enabled
    if skip(cfg, [out], [work(cfg, "test", "lo3.parquet"), *models["F"], *models["T"], *(cb_paths(cfg) if enabled(cfg) else [])]):
        return {}
    heads = {h: ([lgb.Booster(model_file=str(p)) for p in models[h]], meta["sets"][h]) for h in "FT"}
    from . import stage3cb                                 # M16: CatBoost fold models, averaged into pF
    if stage3cb.enabled(cfg):
        heads["Fcb"] = ([stage3cb.Booster(p) for p in stage3cb.cb_paths(cfg)], meta["sets"]["F"])
    P = stream_predict(chunks3(cfg, "test"), heads, oof=False)
    if "pFcb" in P.columns:
        P = P.with_columns(pl.col("pF").alias("pF_lgb"), pl.Series("pF", stage3cb.blend(P["pF"].to_numpy(), P["pFcb"].to_numpy())))
    countries = head_countries(cfg, meta["countries"])
    P = P.with_columns(pl.when(pl.col("a_country").is_in(countries)).then(pl.col("pF")).otherwise(pl.col("pT")).alias("p")).drop("a_country")
    write_parquet(P, out)
    log("head F for", countries)
    m = label_free(P, s1_frame(cfg, "test"))
    write_json(m, metrics_path(cfg, "stage3_test"))
    log("test structure", m)
    return {"rows_in": P.height, "rows_out": P.height}


def run(cfg: dict, split: str) -> dict:
    return train(cfg) if split == "train" else predict_test(cfg)
