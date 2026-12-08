"""Unsupervised discovery of each country's sibling words and noise words (no labels).

Idea: the generator makes a "sibling" hard negative by copying an S1 entity, adding a
branch word ("Group", "Holdings", "Westgate", French "Groupe", "Développement"...) and
moving the house number. True-match noise also adds words ("The", "Center", "Services",
"& Fils") but keeps the house number. So, over S1-record pairs that share the street
(address words) and whose record name = S1 name + exactly ONE extra word:

    extra word seen mostly when the house numbers DIFFER -> sibling word
    extra word seen mostly when the house numbers are EQUAL -> noise word

Validated on the train dev slice (labels agree):
    US    siblings: group 0.99, holdings 0.99, partners 0.97, westgate/downtown/valley/metro/... 0.98-1.00
          noise:    the 0.19, center 0.27, services 0.30, lnc 0.04, association 0.11
    India siblings: industries/enterprises/overseas/ventures/exports/infratech/holdings/group 0.72-0.76
          noise:    dr 0.26, mr 0.24, shri 0.28, smt 0.25, sri 0.27, center 0.22, partners 0.21
On French test data it finds: holding, distribution, developpement, participations,
international, france, groupe (diff share 0.95-1.00); noise: fils, services, cie, associes.

Use the output two ways:
  * features for the transfer model (counts of added words in sib / noise vocab), and
  * a hard-negative generator for synthetic French training pairs.
Check with the organizers that statistics from unlabeled test data may be used.
"""
from __future__ import annotations

from collections import Counter

import polars as pl

from normalize import LEGAL, address_tokens, basic, first_number, house_codes

ARTICLES = set("de du des la le les l d et en au aux".split())


def _prep(names, addrs):
    out = []
    for n, a in zip(names, addrs):
        nt = [t for t in basic(n).split() if t not in LEGAL and t not in ARTICLES]
        at = address_tokens(a)
        words = sorted({t for t in at if not t.isdigit() and t not in ARTICLES and len(t) > 2})
        out.append((nt, " ".join(words[:6]), first_number(house_codes(a))))
    return out


def discover(s1: pl.DataFrame, recs: pl.DataFrame, name_col: str = "name_raw",
             addr_col: str = "addr_raw", id_col: str = "rid", max_s1: int = 60000,
             seed: int = 1) -> pl.DataFrame:
    """Returns token, n_same (house number equal), n_diff (house number differs), diff_share.
    Run per country. Memory: joins S1 and records on the street-word key; sample S1."""
    s1 = s1.sample(min(max_s1, s1.height), seed=seed)
    pa = _prep(s1[name_col].to_list(), s1[addr_col].to_list())
    pb = _prep(recs[name_col].to_list(), recs[addr_col].to_list())
    A = pl.DataFrame({"e": s1[id_col], "nt": [p[0] for p in pa], "k": [p[1] for p in pa], "num": [p[2] for p in pa]})
    B = pl.DataFrame({"r": recs[id_col], "nt_b": [p[0] for p in pb], "k": [p[1] for p in pb], "num_b": [p[2] for p in pb]})
    P = A.filter(pl.col("k") != "").join(B, on="k")
    same, diff = Counter(), Counter()
    rows = ((nt1, num1, nt2, num2)                      # .to_list() in chunks: fast, bounded memory
            for i in range(0, P.height, 200_000)
            for nt1, num1, nt2, num2 in zip(*[P[c].slice(i, 200_000).to_list() for c in ("nt", "num", "nt_b", "num_b")]))
    for nt1, num1, nt2, num2 in rows:
        a, b = set(nt1), set(nt2)
        if not a or not a <= b or len(b - a) != 1:
            continue
        t = next(iter(b - a))
        if num1 and num2 and num1 != num2:
            diff[t] += 1
        elif num1 and num1 == num2:
            same[t] += 1
    toks = set(same) | set(diff)
    return pl.DataFrame({
        "token": list(toks),
        "n_same": [same[t] for t in toks],
        "n_diff": [diff[t] for t in toks],
    }).with_columns((pl.col("n_diff") / (pl.col("n_same") + pl.col("n_diff"))).alias("diff_share")).sort(
        pl.col("n_same") + pl.col("n_diff"), descending=True)


def split_vocab(table: pl.DataFrame, min_count: int = 20, sib_share: float = 0.6,
                noise_share: float = 0.4) -> tuple[set[str], set[str]]:
    """Thresholds fit all three countries: sibling words sit at 0.95-1.00 (US, France) and
    0.69-0.86 (India, where siblings often keep the first number and change a flat/unit
    number); noise words sit at 0.04-0.39. Note 'partners' is a sibling word in the US
    (0.97) but noise in India (0.21), so keep the vocabularies per country."""
    t = table.filter((pl.col("n_same") + pl.col("n_diff")) >= min_count)
    sib = set(t.filter(pl.col("diff_share") >= sib_share)["token"].to_list())
    noise = set(t.filter(pl.col("diff_share") <= noise_share)["token"].to_list())
    return sib, noise
