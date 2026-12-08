"""Address tokens, house codes and digit groups (US + French street canon).

Ported verbatim from reference/normalize.py (lines 52-79, 284-334); do not change behaviour here.
"""
from __future__ import annotations

import re

from .text import basic, strip_latin_accents

NULL_TOKENS = {"null", "n/a", "na", "none", "nil", "nan", "unknown"}

# Street-type and direction canon (US + France). "saint" -> "st" on purpose: the
# generator expands "St" to both "Street" and "Saint".
ABBR = {
    "street": "st", "str": "st", "saint": "st", "st": "st", "road": "rd", "rd": "rd",
    "avenue": "ave", "av": "ave", "ave": "ave", "drive": "dr", "dr": "dr", "lane": "ln",
    "ln": "ln", "court": "ct", "ct": "ct", "boulevard": "blvd", "blvd": "blvd", "bd": "blvd",
    "place": "pl", "pl": "pl", "highway": "hwy", "hwy": "hwy", "parkway": "pkwy",
    "pkwy": "pkwy", "circle": "cir", "cir": "cir", "trail": "trl", "trl": "trl",
    "terrace": "ter", "square": "sq", "sq": "sq", "mount": "mt", "mt": "mt",
    "north": "n", "n": "n", "south": "s", "s": "s", "east": "e", "e": "e", "west": "w",
    "w": "w", "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
    "route": "rte", "rte": "rte", "point": "pt", "pt": "pt", "suite": "ste", "ste": "ste",
    "apartment": "apt", "apt": "apt", "building": "bldg", "bldg": "bldg", "floor": "fl",
    "fl": "fl", "flr": "fl", "unit": "unit", "number": "no", "no": "no", "nos": "no",
    # France
    "rue": "rue", "r": "rue", "allee": "all", "all": "all", "chemin": "che", "che": "che",
    "chem": "che", "impasse": "imp", "imp": "imp", "quai": "qu", "qu": "qu",
    "faubourg": "fg", "fg": "fg", "residence": "res", "res": "res", "passage": "pass",
    "pass": "pass", "lotissement": "lot", "cours": "crs", "crs": "crs",
}
# NB: "ter" is a French house-number suffix as well as "terrace"; keep it as "ter".
ORDINAL_WORDS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6",
    "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11",
    "twelfth": "12", "premier": "1", "premiere": "1",
}

_NUM_SUFFIX = re.compile(r"^(\d+)(st|nd|rd|th|er|eme|e)$")


_NUMERO = re.compile(r"\bn\s*[°º]\s*", re.I)


def address_tokens(raw: str) -> list[str]:
    out = []
    for t in basic(_NUMERO.sub(" ", raw)).split():
        if t in NULL_TOKENS:
            continue
        m = _NUM_SUFFIX.match(t)
        if m:
            t = m.group(1)
        t = ORDINAL_WORDS.get(t, t)
        t = ABBR.get(t, t)
        out.append(t)
    return out


_CODE_RE = re.compile(r"[0-9#][0-9a-z#/\-]*|[a-z]{1,2}[\-/]?\d[0-9a-z/\-]*", re.I)


def house_codes(raw: str) -> list[str]:
    """Codes containing digits: '4150', '142c', '1-8-5', 'b1/25', '##34' -> '34'."""
    s = strip_latin_accents(raw.lower())
    out = []
    for m in _CODE_RE.finditer(s):
        c = m.group(0).strip("-/#")
        if c and any(ch.isdigit() for ch in c) and c not in out:
            out.append(c)
    return out


def numbers(codes: list[str]) -> list[str]:
    out = []
    for c in codes:
        for g in re.findall(r"\d+", c):
            if len(g) < 12:
                out.append(str(int(g)))
    return out


def first_number(codes: list[str]) -> str:
    n = numbers(codes)
    return n[0] if n else ""


def address_parts(raw: str) -> list[str]:
    """Comma-separated parts, lowercased and stripped (used for state/region lookup)."""
    return [p.strip().lower() for p in raw.split(",") if p.strip()]
