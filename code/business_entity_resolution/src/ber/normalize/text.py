"""Low-level text helpers: accents, punctuation, basic().

Ported verbatim from reference/normalize.py (lines 84-116); do not change behaviour here.
"""
from __future__ import annotations

import re
import unicodedata

# polars/Rust-regex equivalent of is_nonlatin(): a letter above U+024F.
NONLATIN_RE = r"[\p{L}&&[^\x{0}-\x{24F}]]"

_DOTTED = re.compile(r"(?<![a-z0-9])((?:[a-z]\.){2,})")          # s.a.s. l.l.c. e.u.r.l.
_APOS = re.compile(r"['’`]")


def strip_latin_accents(s: str) -> str:
    """Drop a combining mark only when it sits on an ASCII letter.

    A plain NFKD strip would delete Indic viramas/nuktas and corrupt native-script text.
    """
    out = []
    for ch in unicodedata.normalize("NFKD", s):
        if unicodedata.combining(ch) and out and out[-1].isascii():
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def is_nonlatin(s: str) -> bool:
    return any(ord(c) > 0x24F and c.isalpha() for c in s)


def _punct_to_space(s: str) -> str:
    # Unicode categories P* (punctuation) and S* (symbols) -> space; keeps letters, marks, digits.
    return "".join(" " if (unicodedata.category(c)[0] in "PS" or c == "_") else c for c in s)


def basic(s: str) -> str:
    s = strip_latin_accents(s.lower())
    s = _DOTTED.sub(lambda m: m.group(1).replace(".", "") + " ", s)
    s = s.replace("&", " and ").replace("+", " and ")
    s = _APOS.sub("", s)
    s = _punct_to_space(s)
    return " ".join(s.split())
