"""Reference Stage 1 retrieval (tested on the challenge data).

Measured on the dev slice (245,829 S1, 1,193,728 records, true pairs 851,309):

    single rare tokens with a frequency cap .......... 79.5% pair recall at 100 / S1
    + name bigrams, sorted full name, house codes ..... 97.5% at 50 / S1
    + skip-bigrams and name x address cross keys ...... 96.6% @10, 97.8% @20, 98.2% @30, 98.6% @50
    + char 4-gram name channel (top 10 / S1) .......... 98.7% at 35 / S1, 99.0% at 55 / S1

Design
------
* Channel A  compound-token TF-IDF, top-K S1->record (K=50).
* Channel B  character 4-gram TF-IDF on the compact name, top-10 S1->record.
* Channel C  reverse: top-3 S1 per record (name 4-grams); rescues empty-address records.
* Run every channel per (country, state) partition; records with no state go to a
  country-level pass. Use an ABSOLUTE document-frequency cap (e.g. 1000) as well as a
  relative one, so cost per query stays bounded and total cost is linear in records.

Token hashing uses Python's hash(): set PYTHONHASHSEED=0 for reproducible runs
(the CLI should re-exec itself with it). Hashing keeps memory ~10x lower than strings.
"""
from __future__ import annotations

import array
import os
import re

import numpy as np
import polars as pl
import scipy.sparse as sp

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


def topk_tfidf(query, index, k: int, cap_frac: float = 0.003, cap_abs: int | None = 1000,
               min_cap: int = 50, chunk: int = 2000):
    """Top-k index rows per query row by cosine of binary-TF x IDF vectors.

    query / index: outputs of hash_tokens(). IDF and the document-frequency cap come from
    the index side. Returns numpy arrays (query_row, index_row, cosine, rank>=1).
    """
    rq, hq, n_query = query
    ri, hi, n_index = index
    cap = max(min_cap, int(cap_frac * n_index))
    if cap_abs:
        cap = min(cap, max(min_cap, cap_abs))
    uh, cnt = np.unique(hi, return_counts=True)
    keep = cnt <= cap
    uh, cnt = uh[keep], cnt[keep]
    idf = np.log(max(n_index, 1) / cnt).astype(np.float32)

    def mat(rows, hs, n):
        if len(uh) == 0:
            return sp.csr_matrix((n, 1), dtype=np.float32)
        j = np.searchsorted(uh, hs)
        j[j >= len(uh)] = 0
        ok = uh[j] == hs
        m = sp.csr_matrix((idf[j[ok]], (rows[ok], j[ok])), shape=(n, len(uh)), dtype=np.float32)
        nrm = np.sqrt(m.multiply(m).sum(1)).A1
        nrm[nrm == 0] = 1
        return sp.diags(1 / nrm).dot(m).tocsr()

    mq = mat(rq, hq, n_query)
    mi = mat(ri, hi, n_index).T.tocsr()
    out_q, out_i, out_v, out_r = [], [], [], []
    for s in range(0, mq.shape[0], chunk):
        p = (mq[s:s + chunk] @ mi).tocoo()
        if p.nnz == 0:
            continue
        o = np.lexsort((-p.data, p.row))
        row, col, val = p.row[o], p.col[o], p.data[o]
        start = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
        rank = np.arange(len(row)) - np.repeat(start, np.diff(np.r_[start, len(row)]))
        sel = rank < k
        out_q.append(s + row[sel]); out_i.append(col[sel]); out_v.append(val[sel]); out_r.append(rank[sel] + 1)
    if not out_q:
        e = np.zeros(0, dtype=np.int64)
        return e, e, np.zeros(0, np.float32), np.zeros(0, np.int32)
    return (np.concatenate(out_q), np.concatenate(out_i), np.concatenate(out_v),
            np.concatenate(out_r).astype(np.int32))


def retrieve_partition(s1: pl.DataFrame, recs: pl.DataFrame, exclude=frozenset(),
                       k_a: int = 50, k_b: int = 10, k_c: int = 3, cap_abs: int | None = 1000) -> pl.DataFrame:
    """All three channels for one partition. Frames need rid, name_variants, domains,
    atoks, hcodes. Returns one row per (id1, id2) with channel signals (null = not hit)."""
    def gen_a(df):
        return (compound_tokens(v, d, a, h, exclude) for v, d, a, h in
                zip(df["name_variants"].to_list(), df["domains"].to_list(), df["atoks"].to_list(), df["hcodes"].to_list()))

    def gen_b(df):
        return (name_char_grams(v, d) for v, d in zip(df["name_variants"].to_list(), df["domains"].to_list()))

    ida, idb = s1["rid"].to_numpy(), recs["rid"].to_numpy()
    q, i, v, r = topk_tfidf(hash_tokens(gen_a(s1)), hash_tokens(gen_a(recs)), k_a, cap_abs=cap_abs)
    A = pl.DataFrame({"id1": ida[q], "id2": idb[i], "cos_a": v, "rk_a": r})
    hb_s1, hb_rec = hash_tokens(gen_b(s1)), hash_tokens(gen_b(recs))
    q, i, v, r = topk_tfidf(hb_s1, hb_rec, k_b, cap_frac=0.002, cap_abs=cap_abs)
    B = pl.DataFrame({"id1": ida[q], "id2": idb[i], "cos_b": v, "rk_b": r})
    q, i, v, r = topk_tfidf(hb_rec, hb_s1, k_c, cap_frac=0.002, cap_abs=cap_abs)   # reverse: record -> S1
    C = pl.DataFrame({"id1": ida[i], "id2": idb[q], "cos_c": v, "rk_c": r})
    out = (A.join(B, on=["id1", "id2"], how="full", coalesce=True)
            .join(C, on=["id1", "id2"], how="full", coalesce=True))
    return out.with_columns(
        (pl.col("rk_a").is_not_null().cast(pl.Int8) + pl.col("rk_b").is_not_null().cast(pl.Int8)
         + pl.col("rk_c").is_not_null().cast(pl.Int8)).alias("n_channels"))
