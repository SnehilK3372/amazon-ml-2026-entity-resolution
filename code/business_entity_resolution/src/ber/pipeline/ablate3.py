"""ablate3: out-of-fold model F with feature groups removed -> reports/metrics/{config}_ablation_m5.json.

"m4_base" drops every M5 group at once: it is the M4 acceptance model (base features only).
"""
from __future__ import annotations

from ..evaluate.metrics import decision_scores
from ..features.logodds import LO
from ..io import load_gt, metrics_path, skip, work, write_json
from ..log import log
from ..models.gbdt import oof, to_matrix
from .stage3 import feature_sets, load3, s1_frame

WORDS, LEGAL_PAIR = LO[:4], ["lgp_lo"]
NUMBERS = ["hn_rel", "hn_mind", "hn_nextra"]
VOCAB, NAME_COUNTS = ["ext_sib_cnt", "ext_noise_cnt", "mis_sib_cnt"], ["s1_name_cnt", "rec_name_cnt", "rec_name_s1cnt"]
GROUPS = {"none": [], "legal_pair_logodds": LEGAL_PAIR, "word_logodds": WORDS, "number_relation": NUMBERS,
          "vocab_counts": VOCAB, "name_counts": NAME_COUNTS,
          "m4_base": WORDS + LEGAL_PAIR + NUMBERS + VOCAB + NAME_COUNTS}


def run(cfg: dict, split: str) -> dict:
    out = metrics_path(cfg, "ablation_m5")
    if skip(cfg, [out], [work(cfg, "train", "lo3.parquet")]):
        return {}
    F = load3(cfg, "train")
    base = feature_sets(F.columns)["F"]
    s1, gt, y, fold = s1_frame(cfg, "train"), load_gt(cfg), F["y"].to_numpy(), F["fold"].to_numpy()
    res = {}
    for g, drop in GROUPS.items():
        names = [c for c in base if c not in drop]
        p, _ = oof(to_matrix(F, names), y, fold, F["id1"], names)
        res[g] = decision_scores(F.select("id1", "id2").with_columns(p=p), s1, gt) | {"n_features": len(names)}
        log(g, res[g])
    write_json(res, out)
    return {"rows_in": F.height, "rows_out": len(res)}
