"""Sparse top-k cosine of binary-TF x IDF vectors with absolute + relative df caps.

Ported verbatim from reference/blocking.py (lines 107-152); do not change behaviour here.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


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
