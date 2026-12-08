"""selftrain (M12): label word tables for countries without labels (France) from confident predictions.

Model F's strongest features are the log-odds tables of added / removed name words and of the legal-form
pair, fit on labels. France has none, so its pairs are scored by model T (no word tables). Here France's
tables are fit on pseudo-labels instead: its pairs whose stage-4 p (model T, first pass) is >= hi count as
matches and <= lo as non-matches; out-of-fold over S1 hash folds, so no pair gets values from a table fit
on its own pseudo-label. lo3.parquet's rows of those countries get the new values (the train-table values
stay in lo3_train.parquet), and predict3, predict4 and decide then use head F for them.

Each run is one round: the first takes its pseudo-labels from model T's stage-4 p, the next ones from the
previous round's stage-4 p (model F); `models.selftrain.rounds` bounds them, and run-all runs the round
sequence twice. `features --split test` rewrites lo3 and removes the marker, so a rebuild starts from model T.

Dev check, the France proxy (US -> India, stages 3 and 4 trained on US only, India scored as unlabelled):
stage-4 model T 0.9535 (what France got before); one round 0.9697; two rounds 0.9710. Stage 3 alone, from
stage-3 T's p: India 0.9460 (T) -> 0.9590, and India -> US 0.9718 -> 0.9762.
"""
from __future__ import annotations

import shutil

import polars as pl

from ..features.logodds import LO, apply_lo, lo_tables
from ..io import read_json, work, write_json, write_parquet
from ..log import log
from .stage3 import parts3, selftrain_marker as marker


def run(cfg: dict, split: str) -> dict:
    st = cfg["models"].get("selftrain") or {}
    countries, hi, lo_t = st.get("countries") or [], st.get("hi", 0.95), st.get("lo", 0.05)
    if not countries:
        return {}
    lo3, base = work(cfg, "test", "lo3.parquet"), work(cfg, "test", "lo3_train.parquet")
    done = read_json(marker(cfg))["round"] if marker(cfg).exists() else 0
    if done >= st.get("rounds", 1):                   # not even with --force: features --split test starts over
        log(f"selftrain: {done} round(s) done")
        return {}
    if not base.exists():
        shutil.copyfile(lo3, base)
    L = pl.read_parquet(base)
    S = pl.scan_parquet(parts3(cfg, "test")).select("id1", "id2", "a_country", "n_tsr_max", "ext", "mis", "lgp").collect()
    assert S["id1"].equals(L["id1"]) and S["id2"].equals(L["id2"]), "lo3 must line up with the parts"
    P = pl.read_parquet(work(cfg, "test", "p_stage4.parquet"), columns=["id1", "id2", "p"])
    K, stats, new = cfg["n_folds"], {"countries": sorted(countries), "hi": hi, "lo": lo_t, "round": done + 1}, []
    for c in sorted(countries):
        Sc = (S.filter(pl.col("a_country") == c).join(P, on=["id1", "id2"], how="left", maintain_order="left")
              .with_columns(pl.when(pl.col("p") >= hi).then(1).when(pl.col("p") <= lo_t).then(0).otherwise(None).alias("y"),
                            (pl.col("id1").hash(seed=5) % K).alias("fold")))
        assert Sc["p"].null_count() == 0, "every pair needs a stage-4 p"
        lab = Sc.filter(pl.col("y").is_not_null())
        new.append(pl.concat([apply_lo(Sc.filter(pl.col("fold") == k), lo_tables(lab.filter(pl.col("fold") != k)))
                              for k in range(K)]))
        stats[c] = {"pairs": Sc.height, "labelled_share": round(lab.height / max(Sc.height, 1), 4),
                    "pseudo_positive_share": round(float(lab["y"].mean()), 4) if lab.height else None}
        log(f"selftrain {c}", stats[c])
    N = pl.concat(new).rename({c: f"_{c}" for c in LO})
    L = L.join(N, on=["id1", "id2"], how="left", maintain_order="left").with_columns(
        [pl.coalesce(f"_{c}", c).alias(c) for c in LO]).drop([f"_{c}" for c in LO])
    assert L["id1"].equals(S["id1"]) and L["id2"].equals(S["id2"])
    write_parquet(L, lo3)
    write_json(stats, marker(cfg))
    return {"rows_in": S.height, "rows_out": N.height}
