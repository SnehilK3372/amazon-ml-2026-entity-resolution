"""Native-script dictionary learned from train pairs, with an ITRANS fallback.

Ported verbatim from reference/normalize.py (lines 213-278); do not change behaviour here.
"""
from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict

from .names import LEGAL
from .text import basic, is_nonlatin


def learn_native_dict(pairs, min_count: int = 2, min_share: float = 0.6) -> dict[str, str]:
    """pairs: iterable of (s1_name_raw, record_name_raw) for TRUE matches where the record
    name contains non-Latin letters. Names are transliterated token by token by the
    generator, so aligning by position works for 99.998% of pairs with equal token counts.
    """
    cnt: dict[str, Counter] = defaultdict(Counter)
    for a, b in pairs:
        ta, tb = basic(a).split(), basic(b).split()
        if len(ta) != len(tb):
            continue
        for x, y in zip(tb, ta):
            if is_nonlatin(x):
                cnt[x][y] += 1
    out = {}
    for k, c in cnt.items():
        y, n = c.most_common(1)[0]
        if n >= min_count and n / sum(c.values()) >= min_share:
            out[k] = y
    return out


_SCRIPTS = None


def _translit(tok: str) -> str:
    """Fallback ITRANS transliteration for tokens missing from the dictionary."""
    global _SCRIPTS
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
    except ImportError:                                          # optional dependency
        return tok
    if _SCRIPTS is None:
        _SCRIPTS = {"DEVANAGARI": sanscript.DEVANAGARI, "TELUGU": sanscript.TELUGU,
                    "KANNADA": sanscript.KANNADA, "TAMIL": sanscript.TAMIL,
                    "GUJARATI": sanscript.GUJARATI, "BENGALI": sanscript.BENGALI,
                    "MALAYALAM": sanscript.MALAYALAM, "ORIYA": sanscript.ORIYA,
                    "GURMUKHI": sanscript.GURMUKHI}
    for c in tok:
        if c.isalpha() and ord(c) > 0x24F:
            try:
                sc = unicodedata.name(c).split(" ")[0]
            except ValueError:
                return tok
            if sc in _SCRIPTS:
                try:
                    return basic(transliterate(tok, _SCRIPTS[sc], sanscript.ITRANS)).replace(" ", "")
                except Exception:
                    return tok
            return tok
    return tok


def translate_tokens(toks: list[str], native_dict: dict[str, str]) -> tuple[list[str], int]:
    out, unknown = [], 0
    for t in toks:
        if is_nonlatin(t):
            if t in native_dict:
                t = native_dict[t]
            else:
                t = _translit(t)
                unknown += 1
            if t in LEGAL:              # translated legal words ("प्राइवेट" -> private) are dropped
                continue
        out.append(t)
    return out, unknown
