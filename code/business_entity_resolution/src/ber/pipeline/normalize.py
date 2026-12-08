"""normalize: per-record normalization -> {work}/{split}/records.parquet (PLAN.md section 6 columns).

Chunks of `normalize.chunk_size` records go to a spawn process pool; each worker writes its own part
file, and the parts are streamed into one file sorted by rid.
"""
from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from ..io import read_json, shared, skip, work
from ..log import log
from ..normalize.addresses import address_tokens, first_number, house_codes
from ..normalize.names import parse_name
from ..normalize.native import translate_tokens

COLUMNS = ["rid", "entity_id", "source", "country", "name_raw", "addr_raw", "name_variants", "domains", "legal",
           "native", "native_miss", "junk_removed", "atoks", "hcodes", "first_num", "state", "empty_addr"]
LS = pl.List(pl.Utf8)


def normalize_frame(df: pl.DataFrame, nd: dict) -> pl.DataFrame:
    """Name variants (native tokens translated, translated legal words dropped), domains, legal forms,
    flags, address tokens, house codes and first number for every row of df."""
    V, DM, LG, NT, NM, JR, AT, HC, FN = ([] for _ in range(9))
    for n, ad in zip(df["name_raw"].to_list(), df["addr_raw"].to_list()):
        p = parse_name(n)
        vs, miss = [], 0
        for v in p.variants:
            toks, u = translate_tokens(v.split(), nd)
            miss += u
            if toks:
                vs.append(" ".join(toks))
        hc = house_codes(ad)
        V.append(vs); DM.append(p.domains); LG.append(p.legal); NT.append(p.native); NM.append(miss)
        JR.append(p.junk_removed); AT.append(address_tokens(ad)); HC.append(hc); FN.append(first_number(hc))
    return df.with_columns(
        pl.Series("name_variants", V, dtype=LS), pl.Series("domains", DM, dtype=LS), pl.Series("legal", LG, dtype=LS),
        pl.Series("native", NT, dtype=pl.Int8), pl.Series("native_miss", NM, dtype=pl.Int16),
        pl.Series("junk_removed", JR, dtype=pl.Int8), pl.Series("atoks", AT, dtype=LS), pl.Series("hcodes", HC, dtype=LS),
        pl.Series("first_num", FN, dtype=pl.Utf8), (pl.col("addr_raw") == "").cast(pl.Int8).alias("empty_addr"),
    ).select(COLUMNS)


def _worker(args: tuple) -> int:
    df, nd, path = args
    normalize_frame(df, nd).write_parquet(path)
    return df.height


def run(cfg: dict, split: str) -> dict:
    raw, st, ndp = shared(cfg, split, "raw.parquet"), shared(cfg, split, "states.parquet"), shared(cfg, "maps", "native_dict.json")
    sl = work(cfg, split, "slice.parquet") if cfg.get("slice") else None
    out = work(cfg, split, "records.parquet")
    if skip(cfg, [out], [raw, st, ndp] + ([sl] if sl else [])):
        return {}
    df = pl.read_parquet(raw)
    if sl:
        df = df.join(pl.read_parquet(sl), on="rid", how="semi")
    df = df.join(pl.read_parquet(st), on="rid", how="left").sort("rid")
    nd = read_json(ndp)
    tmp = work(cfg, split, "records_parts")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n = cfg["normalize"]["chunk_size"]
    jobs = [(df.slice(i, n), nd, tmp / f"part-{i // n:05d}.parquet") for i in range(0, df.height, n)]
    with ProcessPoolExecutor(cfg["n_workers"], mp_context=get_context("spawn")) as ex:
        done = sum(ex.map(_worker, jobs))
    rows_in = df.height
    del df, jobs
    part = out.with_name(out.name + ".tmp")
    pl.scan_parquet(sorted(tmp.glob("part-*.parquet"))).sink_parquet(part, row_group_size=100_000)
    Path(part).replace(out)
    shutil.rmtree(tmp)
    r = pl.scan_parquet(out).group_by("source").agg(
        pl.len(), pl.col("state").is_not_null().mean().alias("with_state"), pl.col("native").mean(),
        pl.col("native_miss").sum(), pl.col("empty_addr").mean()).sort("source").collect()
    log(r)
    return {"rows_in": rows_in, "rows_out": done}
