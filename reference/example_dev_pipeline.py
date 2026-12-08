"""Runnable end-to-end example on the dev slice (train only, 2 folds).

    PYTHONHASHSEED=0 python reference/example_dev_pipeline.py --data dataset --work work/ref_example

It wires the reference modules together exactly as measured in the audit:

    prep      state map -> dev slice -> normalize                     -> s1/recs/gt.parquet
    retrieve  Stage 1, channels A/B/C per (country, state) partition  -> cand_stage1.parquet
    prune     Stage 2 cheap LightGBM, 2-fold out-of-fold, m = 8       -> cand_stage2.parquet
    features  Stage 3 features + out-of-fold log-odds tables          -> feats3.parquet
    models    LightGBM F (2-fold) -> graph -> Stage 4 -> one owner -> expected-F0.5 -> result.json

Each step runs in its own Python process and hands over parquet files, like the CLI commands of
the real package. This keeps the peak memory of each step low (the whole chain in one process ran
out of memory in 7 GB at Stage 2). A step is skipped when its output exists; use --force to redo
all, or --step NAME to run one.

Expected output (2 cores, about 23 min, every step below 4.3 GB of RAM, 0.4 GB of work files):
Stage 1 PC 0.9923 at 54.6/S1; Stage 2 PC 0.9895 at 6.7/S1; stage 3 0.9840; stage 4 + expected-F
0.9859 (US 0.9866, India 0.9855). Earlier runs on slightly different slices gave 0.9854-0.9861.

Use it to check your environment and as the wiring diagram for the real package. It is a script,
not the product: the product needs 5-fold CV, configs, chunked I/O, test inference, France and
packaging (PLAN.md).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blocking import require_fixed_hash_seed, retrieve_partition            # noqa: E402
from cheap_prune import CHEAP_FEATURES, cheap_pair_features, select          # noqa: E402
from decide import expected_f05, one_owner                                   # noqa: E402
from dev_slice import build_slice                                             # noqa: E402
from features import (apply_logodds, competition_features, flag_features,    # noqa: E402
                      idf_table, legal_pair, legal_pair_table, logodds_table, name_counts, name_diff,
                      string_features, token_features, vocab_counts)
from graph import graph_features                                             # noqa: E402
from normalize import (house_codes, is_nonlatin, learn_native_dict,          # noqa: E402
                       parse_name, translate_tokens, address_tokens)
from score import macro_f05, oracle_f05, pair_completeness                  # noqa: E402
from sibling_vocab import discover, split_vocab                              # noqa: E402
from states import s1_state                                                   # noqa: E402

warnings.filterwarnings("ignore", message=".*empty_as_null.*")   # polars 2.0 notice; nulls and "" are filtered anyway
T0 = time.time()
STEP = "driver"
STEPS = ["prep", "retrieve", "prune", "features", "models"]
OUTPUT = {"prep": "recs.parquet", "retrieve": "cand_stage1.parquet", "prune": "cand_stage2.parquet",
          "features": "feats3.parquet", "models": "result.json"}


def log(*a):
    print(f"[{STEP:>8} {time.time() - T0:7.1f}s]", *a, flush=True)


def peak_mb() -> float:
    """Peak resident memory of this process in MB (Linux, macOS, Windows with psutil)."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024
    except ImportError:
        try:
            import psutil
            mi = psutil.Process().memory_info()
            return getattr(mi, "peak_wset", mi.rss) / 2**20
        except ImportError:
            return float("nan")


def read_tsv(path: Path, cols=None) -> pl.DataFrame:
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=cols)
    return df.with_columns([pl.col(c).fill_null("") for c in df.columns])


def rid_expr(col: str = "entity_id") -> pl.Expr:
    return pl.col(col).str.slice(1, 1).cast(pl.Int64) * 1_000_000_000 + pl.col(col).str.slice(3).cast(pl.Int64)


def lgb_params():
    return dict(objective="binary", learning_rate=0.1, num_leaves=255, min_data_in_leaf=100, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=os.cpu_count() or 2,
                verbose=-1, max_bin=63, seed=42)


def to_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """float32 matrix built one column at a time (a whole-frame to_numpy doubles the RAM)."""
    X = np.empty((df.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = df[c].cast(pl.Float32).to_numpy()
    return X


def oof_predict(F: pl.DataFrame, feats: list[str], rounds: int = 600) -> np.ndarray:
    X = to_matrix(F, feats)
    y, g, fo = F["y"].to_numpy(), F["id1"], F["fold"].to_numpy()
    p = np.zeros(len(y), np.float32)
    for k in (0, 1):
        tr = fo != k
        hold = ((g.filter(pl.Series(tr)).hash(seed=7) % 20) == 0).to_numpy()
        Xtr, ytr = X[tr], y[tr]
        dtr = lgb.Dataset(Xtr[~hold], ytr[~hold], params={"max_bin": 63})
        dva = lgb.Dataset(Xtr[hold], ytr[hold], reference=dtr)
        m = lgb.train(lgb_params(), dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
        del Xtr, ytr, dtr, dva
        p[~tr] = m.predict(X[~tr], num_iteration=m.best_iteration)
    return p


# ------------------------------------------------------------------------------------------------
def step_prep(D: Path, W: Path) -> None:
    """Ingest train, learn the native dictionary and the state map, cut the dev slice, normalize."""
    s1 = read_tsv(D / "train/train_source1.tsv").with_columns(rid_expr().alias("rid"), pl.lit(1, pl.Int8).alias("source"))
    recs = pl.concat([read_tsv(D / "train/train_source2.tsv"), read_tsv(D / "train/train_source3.tsv")]).with_columns(
        rid_expr().alias("rid"), (rid_expr() // 1_000_000_000).cast(pl.Int8).alias("source"))
    gt_raw = read_tsv(D / "train/train_ground_truth.tsv")
    gt = (gt_raw.with_columns(pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
          .filter(pl.col("m") != "").select(rid_expr("source1_entity_id").alias("id1"), rid_expr("m").alias("id2")))
    del gt_raw
    s1 = s1.rename({"business_name": "name_raw", "business_address": "addr_raw"})
    recs = recs.rename({"business_name": "name_raw", "business_address": "addr_raw"})
    log("ingested", s1.height, recs.height, gt.height)

    # native dictionary from ALL train true pairs
    nat = (recs.filter(pl.col("country") == "India").select(pl.col("rid").alias("id2"), pl.col("name_raw").alias("n2"))
           .filter(pl.col("n2").map_elements(is_nonlatin, return_dtype=pl.Boolean))
           .join(gt, on="id2").join(s1.select(pl.col("rid").alias("id1"), pl.col("name_raw").alias("n1")), on="id1"))
    ND = learn_native_dict(zip(nat["n1"].to_list(), nat["n2"].to_list()))
    with open(W / "native_dict.json", "w", encoding="utf-8") as fh:
        json.dump(ND, fh, ensure_ascii=False)
    del nat
    log("native dict", len(ND))

    # states: S1 from its address; records via a part -> state map learned from the ground truth.
    # Two chunked passes over int64 part hashes: a string explode of all 10M records (~38M rows) runs out of memory.
    s1 = s1.with_columns(pl.struct(["addr_raw", "country"]).map_elements(
        lambda r: s1_state(r["addr_raw"], r["country"]), return_dtype=pl.Utf8).alias("state"))
    owner_state = (gt.join(s1.select(pl.col("rid").alias("id1"), "state"), on="id1")
                   .select(pl.col("id2").alias("rid"), "state"))

    def part_hashes(df: pl.DataFrame) -> pl.DataFrame:
        return (df.select("rid", pl.col("addr_raw").str.to_lowercase().str.split(",").alias("p")).explode("p")
                .with_columns(pl.col("p").str.strip_chars()).filter(pl.col("p").is_not_null() & (pl.col("p") != ""))
                .with_columns(pl.col("p").hash(seed=0).alias("h")))

    CH = 1_000_000
    cnt = []
    for i in range(0, recs.height, CH):                           # pass 1: count (part, owner's state)
        ph = part_hashes(recs.slice(i, CH)).select("rid", "h")
        cnt.append(ph.join(owner_state, on="rid").group_by(["h", "state"]).len())
    cnt = pl.concat(cnt).group_by(["h", "state"]).agg(pl.col("len").sum())
    tot = cnt.group_by("h").agg(pl.col("len").sum().alias("tot"))
    pm = (cnt.join(tot, on="h").with_columns((pl.col("len") / pl.col("tot")).alias("pur"))
          .sort(["len", "state"], descending=[True, False]).unique("h", keep="first")
          .filter((pl.col("tot") >= 20) & (pl.col("pur") >= 0.97)))
    hot = pm.filter(pl.col("tot") >= 200)["h"].implode()          # frequent state and big-city parts
    rs, exclude = [], set()
    for i in range(0, recs.height, CH):                           # pass 2: majority vote per record
        ph = part_hashes(recs.slice(i, CH))
        rs.append(ph.join(pm.select("h", "state"), on="h").group_by(["rid", "state"]).len()
                  .sort(["len", "state"], descending=[True, False]).unique("rid", keep="first").select("rid", "state"))
        for p in ph.filter(pl.col("h").is_in(hot))["p"].unique().to_list():
            if len(p.split()) <= 3:                               # exclude = words of those parts
                exclude |= set(p.split())
    del cnt, tot, owner_state, ph
    with open(W / "exclude.json", "w", encoding="utf-8") as fh:
        json.dump(sorted(exclude), fh, ensure_ascii=False)
    narrow = recs.select("rid", "country").join(pl.concat(rs), on="rid", how="left")
    del rs
    log("share of all train records with a state", round(narrow["state"].is_not_null().mean(), 4))

    # dev slice: choose the records on the narrow table, then keep only those rows of the full table
    s1, keep = build_slice(s1, narrow, gt)
    recs = recs.join(keep.select("rid", "state"), on="rid").sort("rid")
    del narrow, keep
    gc.collect()
    gt = gt.join(s1.select(pl.col("rid").alias("id1")), on="id1")
    log("slice", s1.height, recs.height, gt.height)

    # normalize
    def norm(df):
        V, DM, LG, NT, NM, AT, HC = [], [], [], [], [], [], []
        for n, ad in zip(df["name_raw"].to_list(), df["addr_raw"].to_list()):
            p = parse_name(n)
            vs, miss = [], 0
            for v in p.variants:
                toks, u = translate_tokens(v.split(), ND)
                miss += u
                if toks:
                    vs.append(" ".join(toks))
            V.append(vs); DM.append(p.domains); LG.append(p.legal); NT.append(p.native); NM.append(miss)
            AT.append(address_tokens(ad)); HC.append(house_codes(ad))
        return df.with_columns(
            pl.Series("name_variants", V, dtype=pl.List(pl.Utf8)), pl.Series("domains", DM, dtype=pl.List(pl.Utf8)),
            pl.Series("legal", LG, dtype=pl.List(pl.Utf8)), pl.Series("native", NT, dtype=pl.Int8),
            pl.Series("native_miss", NM, dtype=pl.Int16), pl.Series("atoks", AT, dtype=pl.List(pl.Utf8)),
            pl.Series("hcodes", HC, dtype=pl.List(pl.Utf8)))
    s1 = pl.concat([norm(s1.slice(i, 100_000)) for i in range(0, s1.height, 100_000)])
    recs = pl.concat([norm(recs.slice(i, 100_000)) for i in range(0, recs.height, 100_000)])
    s1.write_parquet(W / "s1.parquet")
    gt.write_parquet(W / "gt.parquet")
    recs.write_parquet(W / "recs.parquet")          # written last: it marks the step as done
    log("normalized")


def step_retrieve(D: Path, W: Path) -> None:
    """Stage 1: channels A/B/C per (country, state) partition, plus a no-state pass per country."""
    cols = ["rid", "country", "state", "name_variants", "domains", "atoks", "hcodes"]
    s1, recs = pl.read_parquet(W / "s1.parquet", columns=cols), pl.read_parquet(W / "recs.parquet", columns=cols)
    gt = pl.read_parquet(W / "gt.parquet")
    with open(W / "exclude.json", encoding="utf-8") as fh:
        exclude = frozenset(json.load(fh))
    outs = []
    for (c, st), S in s1.group_by(["country", "state"]):
        R = recs.filter((pl.col("country") == c) & (pl.col("state") == st))
        if R.height and st is not None:
            outs.append(retrieve_partition(S, R, exclude, k_a=30).with_columns(pl.lit(0, pl.Int8).alias("nostate")))
    for c in s1["country"].unique().to_list():
        S = s1.filter(pl.col("country") == c)
        R = recs.filter((pl.col("country") == c) & pl.col("state").is_null())
        if R.height:
            outs.append(retrieve_partition(S, R, exclude, k_a=5).with_columns(pl.lit(1, pl.Int8).alias("nostate")))
    C1 = pl.concat(outs, how="diagonal").sort(["id1", "id2"])     # sorted: rank ties must not depend on order
    C1.write_parquet(W / "cand_stage1.parquet")
    log("stage1 PC", round(pair_completeness(C1, gt), 4), "per S1", round(C1.height / s1.height, 1))


def step_prune(D: Path, W: Path) -> None:
    """Stage 2: cheap LightGBM on retrieval signals + set overlaps, 2-fold out-of-fold, select m = 8."""
    s1 = pl.read_parquet(W / "s1.parquet", columns=["rid", "hcodes", "state", "name_variants", "atoks"])
    recs = pl.read_parquet(W / "recs.parquet", columns=["rid", "hcodes", "state", "name_variants", "atoks", "addr_raw"])
    gt = pl.read_parquet(W / "gt.parquet")
    # sorted by (id1, id2) so that slices, ranks and the columns added below line up without joins
    C1 = competition_features(pl.read_parquet(W / "cand_stage1.parquet").sort(["id1", "id2"]), "cos_a")
    overlap = [c for c in CHEAP_FEATURES if c not in C1.columns]
    parts = []                                   # set overlaps in 1M-row slices
    for i in range(0, C1.height, 1_000_000):
        x = cheap_pair_features(C1.slice(i, 1_000_000).select("id1", "id2"), s1, recs, chunk=1_000_000)
        parts.append(x.sort(["id1", "id2"]).select([pl.col(c).cast(pl.Float32) for c in overlap]))  # slice order
    del s1, recs
    gc.collect()
    C1 = C1.hstack(pl.concat(parts))             # adds columns without copying the others
    del parts
    y = (C1.select("id1", "id2").join(gt.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["id1", "id2"],
                                      how="left", maintain_order="left")["y"].fill_null(0))
    C1 = C1.with_columns(y, (pl.col("id1").hash(seed=1) % 2).alias("fold"))
    X = to_matrix(C1, CHEAP_FEATURES)
    y, fo = C1["y"].to_numpy(), C1["fold"].to_numpy()
    keep = C1.select("id1", "id2", "y", "fold", "cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "n_channels")
    del C1
    gc.collect()
    s2 = np.zeros(len(y), np.float32)
    cheap = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, verbose=-1,
                 num_threads=os.cpu_count() or 2, seed=42)
    for k in (0, 1):
        m = lgb.train(cheap, lgb.Dataset(X[fo != k], y[fo != k]), num_boost_round=150)
        s2[fo == k] = m.predict(X[fo == k])
    del X
    P = select(keep.with_columns(pl.Series("s", s2)), m=8, tau=0.002, cap=15)
    P = competition_features(P, "s")
    P.write_parquet(W / "cand_stage2.parquet")
    log("stage2 PC", round(pair_completeness(P, gt), 4), "per S1", round(P.height / s1_count(W), 2))


def s1_count(W: Path) -> int:
    return pl.scan_parquet(W / "s1.parquet").select(pl.len()).collect().item()


def step_features(D: Path, W: Path) -> None:
    """Stage 3 features, vocabulary counts per country, name counts, out-of-fold log-odds tables."""
    s1, recs = pl.read_parquet(W / "s1.parquet"), pl.read_parquet(W / "recs.parquet")
    gt = pl.read_parquet(W / "gt.parquet")
    P = pl.read_parquet(W / "cand_stage2.parquet")
    idf_n = idf_table(recs, "name_variants", split_words=True)
    idf_a = idf_table(recs, "atoks")
    A = s1.select(pl.col("rid").alias("id1"), pl.col("country").alias("a_country"), pl.col("name_variants").alias("a_variants"),
                  pl.col("atoks").alias("a_atoks"), pl.col("hcodes").alias("a_hcodes"), pl.col("legal").alias("a_legal"),
                  pl.col("state").alias("a_state"))
    B = recs.select(pl.col("rid").alias("id2"), pl.col("name_variants").alias("b_variants"), pl.col("domains").alias("b_domains"),
                    pl.col("atoks").alias("b_atoks"), pl.col("hcodes").alias("b_hcodes"), pl.col("legal").alias("b_legal"),
                    pl.col("state").alias("b_state"), pl.col("addr_raw").alias("b_addr_raw"), pl.col("native").alias("b_native"),
                    pl.col("native_miss").alias("b_native_miss"), pl.col("source").alias("b_source"))
    vocab = {}
    for c in s1["country"].unique().to_list():
        vocab[c] = split_vocab(discover(s1.filter(pl.col("country") == c), recs.filter(pl.col("country") == c)))
        log("vocab", c, sorted(vocab[c][0])[:12])
    parts3 = []
    base_cols = ["id1", "id2", "y", "fold", "s", "cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "n_channels",
                 "gap1", "rrk", "n_s1_for_rec", "rec_best", "gap2", "ncand", "a_country"]
    for i in range(0, P.height, 200_000):
        ch = P.slice(i, 200_000).join(A, on="id1", how="left").join(B, on="id2", how="left")
        f = {}
        f.update(string_features(ch)); f.update(token_features(ch, idf_n, idf_a)); f.update(flag_features(ch))
        ext, mis, lgp, es, en, ms = [], [], [], [], [], []
        for c, av, bv, al, bl in zip(*[ch[x].to_list() for x in ("a_country", "a_variants", "b_variants", "a_legal", "b_legal")]):
            e, mm = name_diff(av, bv)
            ext.append(e); mis.append(mm); lgp.append(legal_pair(al, bl))
            v1, v2, v3 = vocab_counts(e, mm, *vocab[c])
            es.append(v1); en.append(v2); ms.append(v3)
        parts3.append(ch.select(base_cols).with_columns(
            [pl.Series(k, v) for k, v in f.items()]
            + [pl.Series("ext", ext), pl.Series("mis", mis), pl.Series("lgp", lgp),
               pl.Series("ext_sib_cnt", es, dtype=pl.Float32), pl.Series("ext_noise_cnt", en, dtype=pl.Float32),
               pl.Series("mis_sib_cnt", ms, dtype=pl.Float32)]))
    F = pl.concat(parts3)
    del parts3
    c1, c2 = name_counts(s1, recs)
    F = F.join(c1, on="id1", how="left").join(c2, on="id2", how="left")
    lo = []
    for k in (0, 1):                                              # out-of-fold log-odds tables
        tr = F.filter(pl.col("fold") != k).select("y", "n_tsr_max", "ext", "mis", "lgp")
        te = F.filter(pl.col("fold") == k).select("id1", "id2", "ext", "mis", "lgp")
        te = apply_logodds(te, "ext", logodds_table(tr, "ext"), "ext_lo")
        te = apply_logodds(te, "mis", logodds_table(tr, "mis"), "mis_lo")
        te = te.join(legal_pair_table(tr), on="lgp", how="left").with_columns(pl.col("lgp_lo").fill_null(0))
        lo.append(te.select("id1", "id2", "ext_lo_sum", "ext_lo_min", "mis_lo_sum", "mis_lo_min", "lgp_lo"))
    F = F.join(pl.concat(lo), on=["id1", "id2"], how="left").drop(["ext", "mis", "lgp"])
    feats = [c for c in F.columns if c not in ("id1", "id2", "y", "fold", "a_country")]
    F = F.with_columns([pl.col(c).cast(pl.Float32) for c in feats]).sort(["id1", "id2"])
    F.write_parquet(W / "feats3.parquet")
    log("stage3 features", F.shape, "oracle", round(oracle_f05(F, s1["rid"], gt), 5))


def step_models(D: Path, W: Path) -> None:
    """Stage 3 model F (2-fold OOF) -> graph features -> Stage 4 (2-fold OOF) -> one owner -> expected-F0.5."""
    s1 = pl.read_parquet(W / "s1.parquet", columns=["rid", "country", "hcodes"])
    recs = pl.read_parquet(W / "recs.parquet", columns=["rid", "name_variants", "atoks", "hcodes", "addr_raw"])
    gt = pl.read_parquet(W / "gt.parquet")
    F = pl.read_parquet(W / "feats3.parquet")
    feats = [c for c in F.columns if c not in ("id1", "id2", "y", "fold", "a_country")]
    p3 = oof_predict(F, feats)
    f3 = macro_f05(expected_f05(one_owner(F.select("id1", "id2").with_columns(pl.Series("p", p3)))), s1["rid"], gt)[0]
    log("stage3 F macro F0.5", round(f3, 5))
    F = F.with_columns(pl.Series("p3", p3))
    G = graph_features(F.select("id1", "id2", pl.col("p3").alias("p1")), recs, s1)
    F4 = F.join(G, on=["id1", "id2"], how="left").sort(["id1", "id2"])
    del F
    gc.collect()
    feats4 = feats + [c for c in G.columns if c not in ("id1", "id2")]
    p4 = oof_predict(F4, feats4)
    F4.select("id1", "id2", "y", "fold", "p3").with_columns(pl.Series("p4", p4)).write_parquet(W / "p_stage4.parquet")
    f4, ent = macro_f05(expected_f05(one_owner(F4.select("id1", "id2").with_columns(pl.Series("p", p4)))), s1["rid"], gt)
    log("stage4 + expected-F macro F0.5", round(f4, 5))
    by = (ent.join(s1.select(pl.col("rid").alias("id1"), "country"), on="id1").group_by("country")
          .agg(pl.col("f").mean()).sort("country"))
    res = {"stage3_f05": round(f3, 5), "stage4_expected_f05": round(f4, 5),
           "by_country": {r["country"]: round(r["f"], 5) for r in by.to_dicts()}}
    with open(W / "result.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    log("result", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--work", default="work/ref_example")
    ap.add_argument("--step", choices=STEPS, help="run one step in this process")
    ap.add_argument("--force", action="store_true", help="redo steps whose output exists")
    a = ap.parse_args()
    D, W = Path(a.data), Path(a.work)
    W.mkdir(parents=True, exist_ok=True)
    if a.step:
        require_fixed_hash_seed()
        globals()["STEP"] = a.step
        globals()["step_" + a.step](D, W)
        log(f"step {a.step} done, peak RSS {peak_mb():.0f} MB")
        return
    env = dict(os.environ, PYTHONHASHSEED="0")          # children hash tokens reproducibly
    for s in STEPS:
        if (W / OUTPUT[s]).exists() and not a.force:
            log(f"skip {s}: {W / OUTPUT[s]} exists (use --force to redo)")
            continue
        log(f"run {s}")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--data", str(D), "--work", str(W), "--step", s],
                       check=True, env=env)
    with open(W / "result.json", encoding="utf-8") as fh:
        log("final", json.load(fh))


if __name__ == "__main__":
    main()
