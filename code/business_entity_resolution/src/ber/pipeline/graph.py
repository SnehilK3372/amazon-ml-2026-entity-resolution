"""graph: Stage 4 graph features from stage-3 out-of-fold p -> {work}/{split}/feats4[_T].parquet.

Train: one table from model F's p (feats4) and one from model T's p (feats4_T), one per stage-4 head.
Test: one table from the chosen p (F for train countries, T elsewhere); countries never share a
candidate, so each head reads the part it scores.
"""
from __future__ import annotations

import polars as pl

from ..graph.features import graph_features
from ..io import skip, work, write_parquet
from ..log import log


def run(cfg: dict, split: str) -> dict:
    p3, rec = work(cfg, split, "p_stage3.parquet"), work(cfg, split, "records.parquet")
    heads = {"feats4.parquet": "pF", "feats4_T.parquet": "pT"} if split == "train" else {"feats4.parquet": "p"}
    outs = [work(cfg, split, f) for f in heads]
    if skip(cfg, outs, [p3, rec]):
        return {}
    P = pl.read_parquet(p3)
    R = pl.read_parquet(rec, columns=["rid", "source", "country", "name_variants", "atoks", "hcodes", "addr_raw"])
    countries = sorted(R["country"].unique().to_list())
    for out, col in zip(outs, heads.values()):
        Gs = []
        for c in countries:                                    # candidates never cross countries: one at a time
            Rc = R.filter(pl.col("country") == c)
            s1 = Rc.filter(pl.col("source") == 1).select("rid", "hcodes")
            Pc = P.join(s1.select(pl.col("rid").alias("id1")), on="id1", how="semi")
            if Pc.height:
                Gs.append(graph_features(Pc.select("id1", "id2", pl.col(col).alias("p1")), Rc.filter(pl.col("source") != 1), s1))
        G = pl.concat(Gs, how="diagonal_relaxed").sort(["id1", "id2"])
        assert G["id1"].equals(P["id1"]) and G["id2"].equals(P["id2"]), "graph features must line up with p_stage3"
        write_parquet(G, out)
        log(f"{out.name} from {col}: {G.shape}")
    return {"rows_in": P.height, "rows_out": P.height}
