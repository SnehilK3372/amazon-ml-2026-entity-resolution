"""M16: finer legal-form relation and label-free "lift" of name changes (new code, not ported).

Siblings are copies of an S1 that change the name (a legal-form switch, a branch word) AND move the house
number, while noisy true copies keep it (62% of matches keep the exact number, 0.8% of siblings do). So among
look-alike pairs (an S1 and a record with the same street words, both with a house number) the share whose
number differs, per kind of name change, estimates how sibling-like that change is, per country and without
labels. On such pairs a switch between two different legal forms moves the number 99.6-99.9% of the time in
France (SARL<->EURL, SAS<->SASU), while a dropped form moves it about 3%; LEGAL_CLASS put those switched forms
in one class, so the transfer model saw no legal change at all.

lift = (diff_share - baseline) / (1 - baseline), where baseline is the diff share of look-alike pairs with the
same core name and the same legal forms; diff_share is shrunk toward the baseline with `prior` pseudo-pairs.
Tables: US/India from the train records, France (and any unseen country) from its test records.
"""
from __future__ import annotations

from collections import Counter

import polars as pl

from ..normalize.addresses import address_tokens, first_number, house_codes
from ..normalize.names import LEGAL
from ..normalize.text import basic
from .vocab import ARTICLES

# Spelling synonyms only: every other legal form is its own class (LEGAL_CLASS merged SARL/EURL, SAS/SASU, Inc/Corp).
SYNONYM = {"limited": "ltd", "private": "pvt", "incorporated": "inc", "corporation": "corp", "company": "co",
           "etablissements": "ets", "etablissement": "ets"}
LIFT = ["lgp_lift", "ext_lift_max", "ext_lift_sum", "mis_lift_max"]


def legal_relation_fine(a_legal: list[str], b_legal: list[str]) -> int:
    """The codes of sibling.legal_class_relation (0 same, 1 changed, 2 record has none, 3 S1 has none, 4 both
    none), with forms compared up to spelling synonyms only."""
    ca, cb = {SYNONYM.get(t, t) for t in a_legal}, {SYNONYM.get(t, t) for t in b_legal}
    if not ca and not cb:
        return 4
    if not cb:
        return 2
    if not ca:
        return 3
    return 0 if ca == cb else 1


def _prep(names, addrs, legals):
    out = []
    for n, a, lg in zip(names, addrs, legals):
        nt = frozenset(t for t in basic(n).split() if t not in LEGAL and t not in ARTICLES)
        words = sorted({t for t in address_tokens(a) if not t.isdigit() and t not in ARTICLES and len(t) > 2})
        out.append((nt, " ".join(words[:6]), first_number(house_codes(a)), "|".join(lg)))
    return out


def lift_tables(s1: pl.DataFrame, recs: pl.DataFrame, max_s1: int = 60000, seed: int = 1, prior: float = 50.0) -> dict:
    """Per country. Frames need name_raw, addr_raw, legal (sorted list). Returns {"baseline", "baseline_pairs",
    "lgp": {"a|b>c": lift}, "add": {word: lift}, "rem": {word: lift}, "pairs": {kind: n}}."""
    s1 = s1.sample(min(max_s1, s1.height), seed=seed)
    pa = _prep(s1["name_raw"].to_list(), s1["addr_raw"].to_list(), s1["legal"].to_list())
    pb = _prep(recs["name_raw"].to_list(), recs["addr_raw"].to_list(), recs["legal"].to_list())
    A = pl.DataFrame({"i": list(range(len(pa))), "k": [p[1] for p in pa]}).filter(pl.col("k") != "")
    B = pl.DataFrame({"j": list(range(len(pb))), "k": [p[1] for p in pb]})
    P = A.join(B, on="k").select("i", "j")
    n = {k: Counter() for k in ("lgp", "add", "rem")}
    d = {k: Counter() for k in ("lgp", "add", "rem")}
    base_n = base_d = 0
    for off in range(0, P.height, 500_000):                  # bounded memory: the pair list in slices
        for i, j in zip(P["i"].slice(off, 500_000).to_list(), P["j"].slice(off, 500_000).to_list()):
            nt1, _, num1, l1 = pa[i]
            nt2, _, num2, l2 = pb[j]
            if not num1 or not num2 or not nt1:
                continue
            moved = num1 != num2
            if nt1 == nt2:
                if l1 == l2:
                    base_n += 1
                    base_d += moved
                    continue
                kind, key = "lgp", l1 + ">" + l2
            elif len(nt2) == len(nt1) + 1 and nt1 < nt2:
                kind, key = "add", next(iter(nt2 - nt1))
            elif len(nt1) == len(nt2) + 1 and nt2 < nt1:
                kind, key = "rem", next(iter(nt1 - nt2))
            else:
                continue
            n[kind][key] += 1
            d[kind][key] += moved
    b = base_d / max(base_n, 1)
    lift = lambda m, dd: ((dd + prior * b) / (m + prior) - b) / max(1 - b, 1e-6)
    out = {"baseline": round(b, 5), "baseline_pairs": base_n, "pairs": {k: sum(v.values()) for k, v in n.items()}}
    for kind in n:
        out[kind] = {t: round(lift(n[kind][t], d[kind][t]), 4) for t in n[kind]}
    return out


def lift_features(ext: str, mis: str, lgp: str, t: dict) -> tuple[float, float, float, float]:
    """(lgp_lift, ext_lift_max, ext_lift_sum, mis_lift_max) of one pair; unseen changes count 0."""
    if not t:
        return 0.0, 0.0, 0.0, 0.0
    a, b = lgp.split(">", 1)
    lg = 0.0 if a == b else t["lgp"].get(lgp, 0.0)
    e = [t["add"].get(w, 0.0) for w in ext.split("|") if w]
    m = [t["rem"].get(w, 0.0) for w in mis.split("|") if w]
    return lg, max(e, default=0.0), sum(e), max(m, default=0.0)
