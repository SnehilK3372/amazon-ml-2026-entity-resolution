"""learn-maps: native dictionary, state/region maps, exclude words, and the state of every record.

Writes {shared}/maps/{native_dict.json, state_map.parquet, exclude.json, france_map.parquet}
and {shared}/{split}/states.parquet (rid, state; assigned rows only), for S1 and records of both splits.

US/India: "address part -> state" learned from train true pairs (record parts labelled with the
owner S1's state; count >= 20, purity >= 0.97). Parts are hashed to int64 and processed in 1M-record
chunks: a string explode of every record runs out of memory. Countries unseen in train (France) get
the unsupervised two-pass region map (states.learn_france_maps).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from ..io import shared, skip, write_json, write_parquet
from ..log import log
from ..normalize.native import learn_native_dict
from ..normalize.states import assign_states, explode_parts, learn_france_maps, s1_state
from ..normalize.text import NONLATIN_RE, basic, is_nonlatin

CH = 1_000_000


def part_hashes(df: pl.DataFrame, per_country: bool = False) -> pl.DataFrame:
    """(rid, p, h): lowercased, stripped comma parts and their int64 hashes (of "country|part" when
    per_country: "tn" is Tennessee in the US and Tamil Nadu in India, and failed the purity cut when pooled)."""
    p = (df.select("rid", *(["country"] if per_country else []), pl.col("addr_raw").str.to_lowercase().str.split(",").alias("p"))
         .explode("p").with_columns(pl.col("p").str.strip_chars()).filter(pl.col("p").is_not_null() & (pl.col("p") != "")))
    key = pl.concat_str([pl.col("country"), pl.col("p")], separator="|") if per_country else pl.col("p")
    return p.with_columns(key.hash(seed=0).alias("h")).select("rid", "p", "h")


def with_s1_state(s1: pl.DataFrame) -> pl.DataFrame:
    return s1.with_columns(pl.struct(["addr_raw", "country"]).map_elements(
        lambda r: s1_state(r["addr_raw"], r["country"]), return_dtype=pl.Utf8).alias("state"))


def learn_hashed_map(recs: pl.DataFrame, labels: pl.DataFrame, per_country: bool = False) -> pl.DataFrame:
    """Pass 1: count (part hash, owner state) -> (h, state, tot, pur) for count >= 20, purity >= 0.97."""
    cnt = []
    for i in range(0, recs.height, CH):
        ph = part_hashes(recs.slice(i, CH), per_country).select("rid", "h")
        cnt.append(ph.join(labels, on="rid").group_by(["h", "state"]).len())
    cnt = pl.concat(cnt).group_by(["h", "state"]).agg(pl.col("len").sum())
    tot = cnt.group_by("h").agg(pl.col("len").sum().alias("tot"))
    return (cnt.join(tot, on="h").with_columns((pl.col("len") / pl.col("tot")).alias("pur"))
            .sort(["len", "state"], descending=[True, False]).unique("h", keep="first")
            .filter((pl.col("tot") >= 20) & (pl.col("pur") >= 0.97)).select("h", "state", "tot", "pur").sort("h"))


def assign_hashed(recs: pl.DataFrame, pm: pl.DataFrame, per_country: bool = False,
                  vote: str = "count") -> tuple[pl.DataFrame, set[str]]:
    """Pass 2: vote per record; also the words of frequent parts (tot >= 200, <= 3 words).
    vote "count": one vote per mapped part, ties to the alphabetically first state; "logtot": each part
    votes log(tot), so an explicit state part ("tn", seen 100K times) beats a city ("charlotte" -> NC)
    on a tie. On the train true pairs logtot halves the records put in a state other than the owner's."""
    hot = pm.filter(pl.col("tot") >= 200)["h"].implode()
    w = pl.col("tot").log().sum() if vote == "logtot" else pl.len()
    rs, exclude = [], set()
    for i in range(0, recs.height, CH):
        ph = part_hashes(recs.slice(i, CH), per_country)
        rs.append(ph.join(pm.select("h", "state", "tot"), on="h").group_by(["rid", "state"]).agg(w.alias("w"))
                  .sort(["w", "state"], descending=[True, False]).unique("rid", keep="first").select("rid", "state"))
        for p in ph.filter(pl.col("h").is_in(hot))["p"].unique().to_list():
            if len(p.split()) <= 3:
                exclude |= set(p.split())
    return pl.concat(rs), exclude


def assign_voted(parts: pl.DataFrame, pm: pl.DataFrame, vote: str = "count") -> pl.DataFrame:
    """states.assign_states with the vote weighting of assign_hashed (identical for vote="count")."""
    w = pl.col("tot").log().sum() if vote == "logtot" else pl.len()
    return (parts.join(pm.select("part", "state", "tot"), on="part").group_by(["rid", "state"]).agg(w.alias("w"))
            .sort(["w", "state"], descending=[True, False]).unique("rid", keep="first").select("rid", "state"))


def native_coverage(names: list[str], nd: dict) -> tuple[float, float]:
    """Share of native-script tokens in the dictionary, and share of native names fully covered."""
    tok = hit = full = n = 0
    for s in names:
        t = [x for x in basic(s).split() if is_nonlatin(x)]
        if not t:
            continue
        h = sum(x in nd for x in t)
        tok, hit, full, n = tok + len(t), hit + h, full + (h == len(t)), n + 1
    return hit / max(tok, 1), full / max(n, 1)


def run(cfg: dict, split: str) -> dict:
    M = shared(cfg, "maps")
    ins = [shared(cfg, s, "raw.parquet") for s in ("train", "test")] + [shared(cfg, "train", "gt_pairs.parquet")]
    outs = [M / "native_dict.json", M / "state_map.parquet", M / "exclude.json",
            shared(cfg, "train", "states.parquet"), shared(cfg, "test", "states.parquet")]
    if skip(cfg, outs, ins):
        return {}
    cols = ["rid", "source", "country", "name_raw", "addr_raw"]
    tr = pl.read_parquet(ins[0], columns=cols)
    gt = pl.read_parquet(ins[2])
    s1, recs = tr.filter(pl.col("source") == 1), tr.filter(pl.col("source") != 1)
    del tr
    stats: dict = {}

    # native dictionary from ALL train true pairs whose record name has non-Latin letters
    nat = (recs.filter((pl.col("country") == "India") & pl.col("name_raw").str.contains(NONLATIN_RE))
           .select(pl.col("rid").alias("id2"), pl.col("name_raw").alias("n2")).join(gt, on="id2")
           .join(s1.select(pl.col("rid").alias("id1"), pl.col("name_raw").alias("n1")), on="id1")
           .sort(["id1", "id2"]))                                  # sorted: Counter ties must not depend on join order
    nd = learn_native_dict(zip(nat["n1"].to_list(), nat["n2"].to_list()))
    write_json(nd, M / "native_dict.json")
    stats["native_dict_size"] = len(nd)
    del nat

    # US/India states: S1 from its own address, records from the learned part map
    s1 = with_s1_state(s1.drop("name_raw"))
    owner = gt.join(s1.select(pl.col("rid").alias("id1"), "state"), on="id1").select(pl.col("id2").alias("rid"), "state")
    recs = recs.drop("name_raw")
    mc = cfg.get("maps") or {}
    pc, vote = bool(mc.get("per_country", False)), mc.get("vote", "count")
    pm = learn_hashed_map(recs, owner, pc)
    rs, exclude = assign_hashed(recs, pm, pc, vote)
    acc = owner.join(rs, on="rid", suffix="_r")
    stats |= {"per_country": pc, "vote": vote, "state_map_parts": pm.height, "train_records_with_state": rs.height / recs.height,
              "train_true_pairs_state_accuracy": float((acc["state"] == acc["state_r"]).mean()),
              "train_s1_with_state": float(s1["state"].is_not_null().mean())}
    write_parquet(pm, M / "state_map.parquet")
    write_parquet(pl.concat([s1.select("rid", "state").drop_nulls(), rs]).sort("rid"), outs[3])
    known = set(s1["country"].unique().to_list())
    del s1, recs, owner, acc, rs, gt

    te = pl.read_parquet(ins[1], columns=cols)
    stats["test_native_token_coverage"], stats["test_native_names_full"] = native_coverage(
        te.filter(pl.col("name_raw").str.contains(NONLATIN_RE))["name_raw"].to_list(), nd)
    s1, recs = with_s1_state(te.filter(pl.col("source") == 1).drop("name_raw")), te.filter(pl.col("source") != 1).drop("name_raw")
    del te
    parts, excl = [s1.select("rid", "state").drop_nulls()], {"default": sorted(exclude)}
    parts.append(assign_hashed(recs.filter(pl.col("country").is_in(list(known))), pm, pc, vote)[0])
    for c in sorted(set(recs["country"].unique().to_list()) - known):     # France and any other unseen country
        rc = recs.filter(pl.col("country") == c)
        fm = learn_france_maps(s1.filter(pl.col("country") == c), rc)
        write_parquet(fm, M / f"region_map_{c}.parquet")
        ex = explode_parts(rc)
        parts.append(assign_voted(ex, fm, vote))
        stats[f"region_changed_by_vote_{c}"] = int(assign_states(ex, fm).join(parts[-1], on="rid", suffix="_v")
                                                    .filter(pl.col("state") != pl.col("state_v")).height)
        excl[c] = sorted({w for p in fm.filter(pl.col("tot") >= 200)["part"].to_list() if len(p.split()) <= 3 for w in p.split()})
        stats[f"region_map_parts_{c}"] = fm.height
    st = pl.concat(parts).sort("rid")
    write_json(excl, M / "exclude.json")
    write_parquet(st, outs[4])
    rec_st = recs.join(st, on="rid", how="left")
    stats["test_records_with_state"] = {c: float(g["state"].is_not_null().mean())
                                        for (c,), g in rec_st.group_by(["country"], maintain_order=True)}
    stats["exclude_words"] = {k: len(v) for k, v in excl.items()}
    write_json(stats, Path(cfg["reports_dir"], "metrics", "maps.json"))
    for k, v in stats.items():
        log(k, v)
    return {"rows_in": s1.height + recs.height, "rows_out": st.height}

