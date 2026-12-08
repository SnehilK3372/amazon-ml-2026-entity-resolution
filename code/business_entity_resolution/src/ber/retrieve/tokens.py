"""Channel A compound tokens, channel B/C name 4-grams, streaming token hashing.

Ported verbatim from reference/blocking.py (lines 32-105); do not change behaviour here.
"""
from __future__ import annotations

import array
import os
import re

import numpy as np

GENERIC_ADDR = set(
    "st rd ave dr ln ct blvd pl hwy pkwy cir trl ter sq mt n s e w ne nw se sw rte way pt ste apt bldg "
    "fl unit no h hno plot shop flat door house near opp road nagar colony floor sector village post "
    "dist tq taluk district tehsil city rue all che imp qu fg res pass lot crs de du des la le les bis".split()
)
STOP_NAME = set("and of the for in at by on de la le du des et a an".split())


def require_fixed_hash_seed() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0 before running retrieval (reproducible token hashes).")


def _norm_code(c: str) -> str:
    return re.sub(r"\d+", lambda m: str(int(m.group(0))), c.replace("#", ""))


def compound_tokens(variants, domains, atoks, hcodes, exclude=frozenset()) -> set[str]:
    """Tokens for channel A. `exclude` = state/region words and very common city words
    for the partition (they carry no information inside a partition)."""
    s: set[str] = set()
    ntk: set[str] = set()
    for var in variants:
        tk = [x for x in var.split() if x not in STOP_NAME]
        ntk |= {x for x in tk if len(x) >= 2}
        s |= {"nb:" + tk[i] + "_" + tk[i + 1] for i in range(len(tk) - 1)}
        if tk:
            s.add("nf:" + "_".join(sorted(tk)))
    ntk |= set(domains)
    s |= {"n:" + x for x in ntk}
    nl = sorted(ntk)[:8]
    s |= {"n2:" + nl[i] + "_" + nl[j] for i in range(len(nl)) for j in range(i + 1, len(nl))}
    at = [x for x in atoks if x not in GENERIC_ADDR and x not in exclude]
    s |= {"a:" + x for x in at}
    s |= {"ab:" + at[i] + "_" + at[i + 1] for i in range(len(at) - 1)}
    aw = sorted({x for x in at if not x.isdigit() and len(x) >= 3})[:10]
    dg: list[str] = []
    for c in hcodes:
        s.add("h:" + _norm_code(c))
        for g in re.findall(r"\d+", c):
            if len(g) < 12:
                g = str(int(g))
                if g not in dg:
                    dg.append(g)
    s |= {"d:" + g for g in dg}
    s |= {"x:" + n + "_" + w for n in nl for w in aw}              # name word x street word
    s |= {"y:" + n + "_" + g for n in nl for g in dg[:4]}          # name word x number
    s |= {"z:" + g + "_" + w for g in dg[:4] for w in aw}          # number x street word
    return s


def name_char_grams(variants, domains, n: int = 4) -> set[str]:
    """Channel B/C tokens: character n-grams of each compact name variant and domain."""
    s: set[str] = set()
    for x in list(variants) + list(domains):
        c = "#" + x.replace(" ", "") + "#"
        s |= {c[i:i + n] for i in range(len(c) - n + 1)}
    return s


def hash_tokens(token_sets) -> tuple[np.ndarray, np.ndarray, int]:
    """Consume an iterable of token sets ONCE -> (row ids, int64 token hashes, n rows).

    Pass a generator so the string sets are never all in memory at the same time.
    """
    rows, hs = array.array("i"), array.array("q")
    n = 0
    for i, toks in enumerate(token_sets):
        n = i + 1
        for t in toks:
            rows.append(i)
            hs.append(hash(t))
    return np.frombuffer(rows, dtype=np.int32).copy(), np.frombuffer(hs, dtype=np.int64).copy(), n
