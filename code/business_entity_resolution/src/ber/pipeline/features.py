"""features: Stage 3 pair features -> {work}/{split}/feats3/part-*.parquet and lo3.parquet.

Per chunk of Stage 2 pairs: join the S1 side (a_*) and the record side (b_*), then compute the
string, token, number and flag features (M4), the added/removed name words and legal-form pair
(kept as strings `ext`, `mis`, `lgp`), vocabulary counts and name-frequency counts (M5).
Competition features are recomputed on the Stage 2 set from s2. IDF tables come from the split's
own records (no labels). The label-based log-odds tables are fit afterwards: out-of-fold on train,
on all train pairs for test -> lo3.parquet (same row order as the parts).
Vocabularies: US/India discovered on train records; other countries (France) on their test records.
"""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import polars as pl

from ..features.competition import competition_features
from ..features.lift import LIFT, legal_relation_fine, lift_features, lift_tables
from ..features.logodds import LO, apply_lo, lo_tables, oof_lo
from ..features.sibling import legal_pair, name_counts, name_diff, vocab_counts
from ..features import strings
from ..features.strings import flag_features, string_features, token_features
from ..features.substitute import discover_substitutions, sub_share
from ..features.vocab import discover, split_vocab
from ..features.wordchange import WC, word_changes
from ..io import metrics_path, read_json, skip, work, write_json, write_parquet
from ..log import log

BASE = ["s2", "cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "cos_d", "rk_d", "n_channels",
        "gap1", "rrk", "n_s1_for_rec", "rec_best", "gap2", "ncand", "s1_name_cnt", "rec_name_cnt", "rec_name_s1cnt"]
RETRIEVAL_NULLS = {"cos_a", "rk_a", "cos_b", "rk_b", "cos_c", "rk_c", "cos_d", "rk_d"}      # null = the channel did not return the pair


def side_tables(recs: pl.DataFrame, pairs: pl.DataFrame | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """S1 side (a_*) and record side (b_*); name counts over every record, rows only for those in `pairs`."""
    s1, R = recs.filter(pl.col("source") == 1), recs.filter(pl.col("source") != 1)
    c1, c2 = name_counts(s1, R)
    if pairs is not None:
        s1 = s1.join(pairs.select(pl.col("id1").unique().alias("rid")), on="rid", how="semi")
        R = R.join(pairs.select(pl.col("id2").unique().alias("rid")), on="rid", how="semi")
    A = s1.select(pl.col("rid").alias("id1"), pl.col("country").alias("a_country"), pl.col("name_variants").alias("a_variants"),
                  pl.col("atoks").alias("a_atoks"), pl.col("hcodes").alias("a_hcodes"), pl.col("legal").alias("a_legal"),
                  pl.col("state").alias("a_state")).join(c1, on="id1", how="left")
    B = R.select(pl.col("rid").alias("id2"), pl.col("name_variants").alias("b_variants"), pl.col("domains").alias("b_domains"),
                 pl.col("atoks").alias("b_atoks"), pl.col("hcodes").alias("b_hcodes"), pl.col("legal").alias("b_legal"),
                 pl.col("state").alias("b_state"), pl.col("addr_raw").alias("b_addr_raw"), pl.col("native").alias("b_native"),
                 pl.col("native_miss").alias("b_native_miss"), pl.col("source").alias("b_source")).join(c2, on="id2", how="left")
    return A, B


def vocabularies(cfg: dict, split: str, recs: pl.DataFrame) -> dict[str, tuple[set, set]]:
    """Sibling/noise words and substitutions per country. Train computes its countries; other splits add only unseen ones."""
    path = work(cfg, "maps", "vocab.json")
    V = read_json(path) if path.exists() else {}
    report, use_lift = {}, bool(cfg["features"].get("lift"))
    for c in sorted(recs["country"].unique().to_list()):
        need_vocab = split == "train" or c not in V          # test and synthetic splits never overwrite a vocabulary
        need_lift = use_lift and (need_vocab or ("lift" not in V[c] and V[c].get("from") == split))
        if use_lift and not need_vocab and not need_lift and "lift" not in V[c]:
            raise RuntimeError(f"no lift table for {c}: run features --split {V[c].get('from')} first")
        if not need_vocab and not need_lift:
            continue
        r = recs.filter(pl.col("country") == c)
        states = cfg["features"].get("vocab_states")               # bound the street-key join on full data
        if states and r.filter(pl.col("state").is_in(states) & (pl.col("source") == 1)).height:
            r = r.filter(pl.col("state").is_in(states))
        if not need_vocab:                                         # an unseen country's vocabulary, still without its lift table
            V[c]["lift"] = lift_tables(r.filter(pl.col("source") == 1), r.filter(pl.col("source") != 1))
            log(f"lift {c}: baseline {V[c]['lift']['baseline']}, pairs {V[c]['lift']['pairs']}")
            continue
        t = discover(r.filter(pl.col("source") == 1), r.filter(pl.col("source") != 1)).sort(
            [pl.col("n_same") + pl.col("n_diff"), "token"], descending=[True, False])
        sib, noise = split_vocab(t)
        sub = discover_substitutions(r.filter(pl.col("source") == 1), r.filter(pl.col("source") != 1))
        V[c] = {"sib": sorted(sib), "noise": sorted(noise), "from": split,
                "sub": [[a, b, round(x, 4)] for a, b, x in sub.select("removed", "added", "diff_share").iter_rows()]}
        if use_lift:
            V[c]["lift"] = L = lift_tables(r.filter(pl.col("source") == 1), r.filter(pl.col("source") != 1))
            top = sorted(((v, k) for k, v in L["lgp"].items()), reverse=True)[:8]
            log(f"lift {c}: baseline {L['baseline']} on {L['baseline_pairs']} pairs; pairs {L['pairs']}; top legal switches {top}")
        report[c] = {"words": t.filter((pl.col("n_same") + pl.col("n_diff")) >= 20).head(60).to_dicts(),
                     "substitutions": sub.sort(pl.col("n_same") + pl.col("n_diff"), descending=True).head(40).to_dicts()}
        log(f"vocab {c}: {len(sib)} sibling words, most frequent {t.filter(pl.col('token').is_in(sorted(sib)))['token'].head(15).to_list()}")
        log(f"vocab {c}: noise {sorted(noise)[:20]}")
    write_json(V, path)
    if report:
        write_json(report, metrics_path(cfg, f"vocab_{split}"))
    return {c: (set(v["sib"]), set(v["noise"]), {(a, b): x for a, b, x in v.get("sub", [])}, v.get("lift") if use_lift else None)
            for c, v in V.items()}


def pair_features(ch: pl.DataFrame, keep: list[str], idf_n: dict, idf_a: dict, vocab: dict) -> pl.DataFrame:
    f = {}
    f.update(string_features(ch))
    f.update(token_features(ch, idf_n, idf_a))
    f.update(flag_features(ch))
    ext, mis, lgp, es, en, ms, sd, wc, lf = [], [], [], [], [], [], [], [], []
    empty = (set(), set(), {}, None)
    use_lift = any(v[3] is not None for v in vocab.values())
    for c, av, bv, al, bl in zip(*[ch[x].to_list() for x in ("a_country", "a_variants", "b_variants", "a_legal", "b_legal")]):
        e, m = name_diff(av, bv)
        sib, noise, sub, lt = vocab.get(c, empty)
        ext.append(e); mis.append(m); lgp.append(legal_pair(al, bl))
        v1, v2, v3 = vocab_counts(e, m, sib, noise)
        es.append(v1); en.append(v2); ms.append(v3); sd.append(sub_share(e, m, sub))
        wc.append(word_changes(e, m, sib, noise))
        if use_lift:
            lf.append(lift_features(e, m, lgp[-1], lt))
    wc = list(zip(*wc)) if wc else [[] for _ in WC]
    lf = [pl.Series(k, v, dtype=pl.Float32) for k, v in zip(LIFT, zip(*lf))] if use_lift and lf else []
    return ch.select(keep).with_columns(
        [pl.col(c).cast(pl.Float32) for c in BASE]
        + [pl.Series(k, v, dtype=pl.Float32) for k, v in f.items()]
        + [pl.Series("ext_sib_cnt", es, dtype=pl.Float32), pl.Series("ext_noise_cnt", en, dtype=pl.Float32),
           pl.Series("mis_sib_cnt", ms, dtype=pl.Float32), pl.Series("sub_diff_share", sd, dtype=pl.Float32),
           *[pl.Series(k, v, dtype=pl.Float32) for k, v in zip(WC, wc)], *lf,
           pl.Series("ext", ext), pl.Series("mis", mis), pl.Series("lgp", lgp)])


def idf_chunked(recs: pl.DataFrame, list_col: str, split_words: bool = False, chunk: int = 1_000_000) -> dict:
    """strings.idf_table computed over record chunks, with the same result: exploding every record's tokens
    at once is tens of millions of string rows on the full data."""
    col = pl.col(list_col).list.join(" ").str.split(" ") if split_words else pl.col(list_col)
    parts = [recs.slice(i, chunk).select("country", col.alias("t")).explode("t")
             .filter(pl.col("t").is_not_null() & (pl.col("t") != "")).group_by(["country", "t"]).len()
             for i in range(0, recs.height, chunk)]
    n = recs.group_by("country").len().rename({"len": "N"})
    d = (pl.concat(parts).group_by(["country", "t"]).agg(pl.col("len").sum()).join(n, on="country")
         .with_columns((pl.col("N") / pl.col("len")).log().alias("idf")))
    return {(c, k): v for c, k, v in zip(d["country"], d["t"], d["idf"])}


_STATE: dict = {}


def _init(idf_n: dict, idf_a: dict, vocab: dict, legal_fine: bool = False) -> None:
    """Worker start-up: the lookup tables arrive once per process, not once per chunk."""
    strings.W = 1                                           # one rapidfuzz thread per worker process
    if legal_fine:                                          # M16: legal forms compared up to spelling synonyms only
        strings.LEGAL_REL = legal_relation_fine
    _STATE.update(idf_n=idf_n, idf_a=idf_a, vocab=vocab)


def _part(ch: pl.DataFrame, keep: list[str], path) -> int:
    pair_features(ch, keep, _STATE["idf_n"], _STATE["idf_a"], _STATE["vocab"]).write_parquet(path)
    return ch.height


def run(cfg: dict, split: str) -> dict:
    c2, rec, lo_out = work(cfg, split, "cand_stage2.parquet"), work(cfg, split, "records.parquet"), work(cfg, split, "lo3.parquet")
    tables = {k: work(cfg, "models", f"logodds_{k}.parquet") for k in ("ext", "mis", "lgp")}
    ins = [c2, rec] + ([] if split == "train" else [*tables.values(), work(cfg, "maps", "vocab.json")])
    if skip(cfg, [lo_out] + (list(tables.values()) if split == "train" else []), ins):
        return {}
    recs = pl.read_parquet(rec, columns=["rid", "source", "country", "name_raw", "addr_raw", "name_variants", "domains",
                                         "legal", "atoks", "hcodes", "state", "native", "native_miss"])
    vocab = vocabularies(cfg, split, recs)
    R = recs.filter(pl.col("source") != 1)
    idf_n, idf_a = idf_chunked(R, "name_variants", split_words=True), idf_chunked(R, "atoks")
    P = competition_features(pl.read_parquet(c2).sort(["id1", "id2"]), "s2")
    A, B = side_tables(recs, P)
    del recs, R
    keep = ["id1", "id2"] + (["y", "fold"] if split == "train" else []) + ["a_country"] + BASE

    out = work(cfg, split, "feats3")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    n, nw, t = cfg["features"]["chunk_size"], cfg["features"].get("n_workers", cfg["n_workers"]), time.time()
    with ProcessPoolExecutor(nw, mp_context=get_context("spawn"), initializer=_init, initargs=(idf_n, idf_a, vocab, cfg["features"].get("legal_classes") == "fine")) as ex:
        futs = []
        for i, off in enumerate(range(0, P.height, n)):        # the main process joins, workers compute
            ch = (P.slice(off, n).join(A, on="id1", how="left", maintain_order="left")
                  .join(B, on="id2", how="left", maintain_order="left"))
            futs.append(ex.submit(_part, ch, keep, out / f"part-{i:04d}.parquet"))
            if len(futs) >= 2 * nw:                              # bounded: at most 2 chunks per worker in flight
                futs.pop(0).result()
        for f in futs:
            f.result()
    secs = time.time() - t
    log(f"{P.height} pairs in {secs:.0f}s: {P.height / secs:,.0f} pairs/s")

    S = pl.scan_parquet(sorted(out.glob("part-*.parquet"))).select(
        "id1", "id2", "n_tsr_max", "ext", "mis", "lgp", *(["y", "fold"] if split == "train" else [])).collect()
    if split == "train":
        lo = oof_lo(S)
        for k, tb in lo_tables(S).items():                  # all train pairs: the tables for test
            write_parquet(tb, tables[k])
    else:
        lo = apply_lo(S, {k: pl.read_parquet(p) for k, p in tables.items()})
    assert lo["id1"].equals(S["id1"]) and lo["id2"].equals(S["id2"]), "lo3 must line up with the parts"
    write_parquet(lo, lo_out)
    if split == "test":                                   # a fresh lo3 from the train tables: selftrain (M12) starts over
        for f in (work(cfg, "models", "selftrain.json"), work(cfg, split, "lo3_train.parquet")):
            f.unlink(missing_ok=True)

    F = pl.scan_parquet(sorted(out.glob("part-*.parquet")))
    nulls = {c: v for c, v in F.select(pl.all().null_count()).collect().row(0, named=True).items() if v}
    nans = {c: v for c, v in F.select([pl.col(c).is_nan().sum() for c, d in F.collect_schema().items() if d == pl.Float32])
            .collect().row(0, named=True).items() if v}
    m = {"pairs": P.height, "seconds": round(secs, 1), "pairs_per_s": round(P.height / secs), "n_columns": len(F.collect_schema()),
         "nulls": nulls, "nans": nans, "unexpected_nulls": sorted(set(nulls) - RETRIEVAL_NULLS)}
    write_json(m, metrics_path(cfg, f"features_{split}"))
    log(m)
    return {"rows_in": P.height, "rows_out": P.height}
