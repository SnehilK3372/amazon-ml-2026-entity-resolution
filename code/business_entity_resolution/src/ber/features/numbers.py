"""House-number relation between the S1 and the record [SIB].

Ported verbatim from reference/features.py (lines 46-91); do not change behaviour here.
"""
from __future__ import annotations

import re

REL = {"exact_all": 0, "first_in": 1, "first_in+extra": 2, "zero_pad": 3, "digit_dropped": 4,
       "one_digit_changed_last": 5, "one_digit_changed": 6, "small_delta": 7, "other": 8,
       "no_rec_num": 9, "no_s1_num": 10, "no_num": 11}


def raw_digit_groups(codes: list[str]) -> list[str]:
    """Digit groups with leading zeros KEPT (so '0081' vs '81' shows up as zero-padding)."""
    out = []
    for c in codes:
        out += [g for g in re.findall(r"\d+", c) if len(g) < 12]
    return out


def number_relation(a_codes: list[str], b_codes: list[str]) -> tuple[int, int, int]:
    """Relation between the S1 house codes and the record's house codes.

    Returns (REL code, min |delta| to the S1's first number, #record numbers not in S1).
    Order of tests matters and matches the audited prototype.
    True matches: exact 62%, digit dropped 2.8%, zero pad 2.6%, last digit changed 1.2%.
    Siblings: no number 29%, last digit changed 16%, small delta (<=20) 16%, exact 0.8%.
    """
    a, b = raw_digit_groups(a_codes), raw_digit_groups(b_codes)
    if not a and not b:
        return REL["no_num"], -1, -1
    if not a:
        return REL["no_s1_num"], -1, -1
    if not b:
        return REL["no_rec_num"], -1, -1
    A, B, x = set(a), set(b), a[0]
    mind = min(abs(int(y) - int(x)) for y in b)
    if A == B:
        return REL["exact_all"], 0, 0
    extra = len(B - A)
    if x in B:
        return (REL["first_in"] if not extra else REL["first_in+extra"]), 0, extra
    xs = str(int(x))
    if any(str(int(y)) == xs for y in b):
        return REL["zero_pad"], 0, extra
    if any(len(y) == len(x) - 1 and any(x[:i] + x[i + 1:] == y for i in range(len(x))) for y in b):
        return REL["digit_dropped"], mind, extra
    for y in b:
        if len(y) == len(x) and sum(c1 != c2 for c1, c2 in zip(x, y)) == 1:
            return (REL["one_digit_changed_last"] if x[:-1] == y[:-1] else REL["one_digit_changed"]), mind, extra
    if any(abs(int(y) - int(x)) <= 20 and len(y) == len(x) for y in b):
        return REL["small_delta"], mind, extra
    return REL["other"], mind, extra
