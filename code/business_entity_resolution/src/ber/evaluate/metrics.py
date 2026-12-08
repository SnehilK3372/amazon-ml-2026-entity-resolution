"""Candidate-set metrics: size, pair completeness, reduction ratio, oracle F0.5."""
from __future__ import annotations

import polars as pl

from ..decide.rules import expected_f05, one_owner, rule_thresholds
from .scorer import macro_f05, oracle_f05, pair_completeness, reduction_ratio


def stage_metrics(cands: pl.DataFrame, gt: pl.DataFrame, s1_ids: pl.Series, n_records: int) -> dict:
    return {"pairs": cands.height, "per_s1": round(cands.height / len(s1_ids), 3),
            "pc": round(pair_completeness(cands, gt), 5),
            "rr": round(reduction_ratio(cands.height, len(s1_ids), n_records), 7),
            "oracle_f05": round(oracle_f05(cands, s1_ids, gt), 5)}


def by_country(cands: pl.DataFrame, gt: pl.DataFrame, s1: pl.DataFrame, n_records: dict) -> dict:
    """s1: (id1, country); n_records: country -> S2/S3 count."""
    out = {}
    for c in sorted(s1["country"].unique().to_list()):
        ids = s1.filter(pl.col("country") == c)["id1"]
        keep = pl.DataFrame({"id1": ids})
        out[c] = stage_metrics(cands.join(keep, on="id1", how="semi"), gt.join(keep, on="id1", how="semi"),
                               ids, n_records[c])
    return out


def decision_scores(P: pl.DataFrame, s1: pl.DataFrame, gt: pl.DataFrame, col: str = "p") -> dict:
    """Macro F0.5 of p after one owner per record: expected-F0.5 sets, thresholds 0.7 / 0.75 and the
    (0.5, 0.73) rule; expected-F per country; uncertain pairs (0.1 < p < 0.9 after one owner).
    P: id1, id2, p (rows with null p are ignored); s1: id1, country of every S1 being scored."""
    O = one_owner(P.select("id1", "id2", pl.col(col).alias("p")).drop_nulls("p").drop_nans("p"))
    ids = s1["id1"]
    unc = O.filter((pl.col("p") > 0.1) & (pl.col("p") < 0.9)).height
    ef = expected_f05(O)
    out = {"expected_f": round(macro_f05(ef, ids, gt)[0], 5),
           "thr_0.7": round(macro_f05(O.filter(pl.col("p") > 0.7), ids, gt)[0], 5),
           "thr_0.75": round(macro_f05(O.filter(pl.col("p") > 0.75), ids, gt)[0], 5),
           "rule_0.5_0.73": round(macro_f05(rule_thresholds(O), ids, gt)[0], 5),
           "uncertain_per_s1": round(unc / len(ids), 4), "uncertain_share": round(unc / max(O.height, 1), 4),
           "pred_per_s1": round(ef.height / len(ids), 3)}
    if s1["country"].n_unique() > 1:
        _, ent = macro_f05(ef, ids, gt)
        by = ent.join(s1, on="id1").group_by("country").agg(pl.col("f").mean()).sort("country")
        out["expected_f_by_country"] = {c: round(f, 5) for c, f in by.iter_rows()}
    return out


def label_free(P: pl.DataFrame, s1: pl.DataFrame, col: str = "p") -> dict:
    """Structure of predictions without labels, per country: matches per S1 and empty share after one
    owner + expected-F0.5, and uncertain pairs (0.1 < p < 0.9 after one owner) per S1."""
    O = one_owner(P.select("id1", "id2", pl.col(col).alias("p")).drop_nulls("p").drop_nans("p"))
    n = expected_f05(O).group_by("id1").len("n")
    u = O.filter((pl.col("p") > 0.1) & (pl.col("p") < 0.9)).group_by("id1").len("u")
    t = s1.join(n, on="id1", how="left").join(u, on="id1", how="left").fill_null(0)
    return {c: {"s1": g.height, "matches_per_s1": round(g["n"].mean(), 3), "empty_share": round((g["n"] == 0).mean(), 4),
                "uncertain_per_s1": round(g["u"].mean(), 4)}
            for (c,), g in sorted(t.group_by(["country"]), key=lambda x: x[0])}


def stage_metrics_lazy(C: pl.LazyFrame, gt: pl.DataFrame, s1: pl.DataFrame, n_records: dict, country: str | None = None) -> dict:
    """stage_metrics on a lazy candidate table (e.g. a directory of part files): only the true pairs found
    are materialized. s1: (id1, country) of the S1 scored; n_records: country -> S2/S3 count."""
    ids = s1["id1"]
    gts = gt.join(s1.select("id1"), on="id1", how="semi")
    n = C.select(pl.len()).collect(engine="streaming").item()
    found = C.select("id1", "id2").join(gts.lazy(), on=["id1", "id2"], how="semi").collect(engine="streaming")
    nrec = n_records[country] if country else sum(n_records.values())
    return {"pairs": n, "per_s1": round(n / len(ids), 3), "pc": round(found.height / max(gts.height, 1), 5),
            "rr": round(1 - n / (len(ids) * nrec), 7), "oracle_f05": round(macro_f05(found, ids, gts)[0], 5)}
