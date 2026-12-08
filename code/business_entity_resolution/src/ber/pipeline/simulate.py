"""simulate --split sim_<Country>: synthetic labelled records -> {work}/sim_<Country>/{records,gt_pairs}.parquet.

The S1 side is that country's S1 of the config's records (train for train countries, test otherwise),
so no label is used. Synthetic records are normalized like real ones (same native dictionary, same
state/region maps). Then: `retrieve`, `prune` and `features` with the same --split.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context

import polars as pl

from ..dev.simulate import Sim, learn_number_patterns
from ..io import read_json, shared, skip, work, write_json, write_parquet, metrics_path
from ..log import log
from ..normalize.states import assign_states, explode_parts
from .maps import assign_hashed
from .normalize import COLUMNS, normalize_frame


def run(cfg: dict, split: str) -> dict:
    assert split.startswith("sim_"), "use --split sim_<Country>"
    c = split[len("sim_"):]
    vocab, meta = work(cfg, "maps", "vocab.json"), work(cfg, "models", "stage3_features.json")
    src = "train" if c in read_json(meta)["countries"] else "test"
    rec_in, out, gtp = work(cfg, src, "records.parquet"), work(cfg, split, "records.parquet"), work(cfg, split, "gt_pairs.parquet")
    if skip(cfg, [out, gtp], [rec_in, vocab]):
        return {}
    R = pl.read_parquet(rec_in)
    S1 = R.filter((pl.col("source") == 1) & (pl.col("country") == c))
    V = read_json(vocab)[c]
    pat = learn_number_patterns(S1, R.filter((pl.col("source") != 1) & (pl.col("country") == c)), set(V["sib"]), set(V["noise"]))
    log("learned house-number relations (unsupervised)", pat)
    recs, gt = Sim(c, V, cfg["seed"], pat).records(S1)
    M = shared(cfg, "maps")
    if src == "train":
        st, _ = assign_hashed(recs.select("rid", "addr_raw"), pl.read_parquet(M / "state_map.parquet"))
    else:
        st = assign_states(explode_parts(recs), pl.read_parquet(M / f"region_map_{c}.parquet"))
    recs = recs.join(st, on="rid", how="left")
    n, nd = cfg["normalize"]["chunk_size"], read_json(M / "native_dict.json")
    with ProcessPoolExecutor(cfg["n_workers"], mp_context=get_context("spawn")) as ex:
        parts = list(ex.map(normalize_frame, [recs.slice(i, n) for i in range(0, recs.height, n)], repeat(nd)))
    allr = pl.concat([S1.select(COLUMNS), *parts]).sort("rid")
    write_parquet(gt, gtp)
    write_parquet(allr, out)
    m = {"country": c, "from_split": src, "number_patterns": pat, "s1": S1.height, "records": recs.height, "true_pairs": gt.height,
         "records_per_s1": round(recs.height / S1.height, 2), "records_with_state": round(float(recs["state"].is_not_null().mean()), 4)}
    write_json(m, metrics_path(cfg, f"simulate_{c}"))
    log(m)
    for row in recs.sample(12, seed=1).select("name_raw", "addr_raw").iter_rows():
        log("  example:", row)
    return {"rows_in": S1.height, "rows_out": recs.height}
