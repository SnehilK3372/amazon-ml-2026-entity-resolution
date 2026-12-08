"""Reference text normalization (tested on the challenge data, Sep 2026 audit).

Port into src/ber/normalize/. Everything here is pure Python and per-record; batch it
in chunks (e.g. 150k records) and store results as polars list columns.

Public API
----------
basic(s)                    -> lowercase, Latin-accent strip, dotted acronyms, punctuation -> space
parse_name(raw)             -> NameParts(variants, domains, legal, native, junk_removed)
address_tokens(raw)         -> list[str]  canonical address tokens (US + French street types)
house_codes(raw)            -> list[str]  codes that contain digits ("1-8-5", "b1/25", "142c")
numbers(codes)              -> list[str]  digit groups, leading zeros stripped, len < 12
first_number(codes)         -> str        first digit group ('' if none)
learn_native_dict(pairs)    -> dict[str, str]  native-script token -> English token
translate_tokens(toks, d)   -> (list[str], n_unknown)
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Vocabularies (hand-written lists are allowed by the rules; list them in the methodology)
# --------------------------------------------------------------------------------------
LEGAL_EN_IN = {
    "inc", "incorporated", "llc", "ltd", "limited", "pvt", "private", "corp", "corporation",
    "co", "company", "lp", "llp", "lllp", "pllc", "pc", "plc", "pa", "pty", "public",
    "gmbh", "ag", "bv", "nv", "ltda",
}
LEGAL_FR = {
    "sarl", "sas", "sasu", "eurl", "ei", "sa", "snc", "sci", "selarl", "scop", "gie", "scm",
    "earl", "gaec", "ets", "etablissements", "etablissement",
}
LEGAL = LEGAL_EN_IN | LEGAL_FR
# Legal-form classes make "legal form changed" comparable across countries (used by the
# transfer model). Unknown forms map to themselves.
LEGAL_CLASS = {
    "llc": "LLC", "pllc": "LLC", "sarl": "LLC", "eurl": "LLC", "selarl": "LLC",
    "inc": "CORP", "incorporated": "CORP", "corp": "CORP", "corporation": "CORP", "sas": "CORP",
    "sasu": "CORP", "gmbh": "LLC", "ag": "CORP", "bv": "LLC", "nv": "CORP",
    "ltd": "LTD", "limited": "LTD", "pvt": "PVT", "private": "PVT", "pty": "PVT",
    "plc": "PUBLIC", "public": "PUBLIC", "sa": "PUBLIC",
    "lp": "PARTNERSHIP", "llp": "PARTNERSHIP", "lllp": "PARTNERSHIP", "snc": "PARTNERSHIP",
    "pc": "PROF", "pa": "PROF", "co": "CO", "company": "CO", "ei": "SOLE", "sci": "PROPERTY",
    "scop": "COOP", "gie": "GROUP", "scm": "PROF", "earl": "FARM", "gaec": "FARM",
    "ets": "ESTAB", "etablissements": "ESTAB", "etablissement": "ESTAB", "ltda": "LTD",
}
HONORIFICS = {"shri", "sri", "smt", "mr", "mrs", "ms", "dr", "kumari", "messrs"}
NAME_STOP = {"the"}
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

# --------------------------------------------------------------------------------------
# Low-level text helpers
# --------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------
ALIAS_RE = re.compile(
    r"\b(?:d\s*/\s*b\s*/\s*a|dba|doing business as|f\s*/\s*k\s*/\s*a|fka|formerly known as|"
    r"formerly|a\s*/\s*k\s*/\s*a|aka|also known as|t\s*/\s*a|trading as)\b\s*:?",
    re.I,
)
DOMAIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?([a-z0-9À-ɏ\-]+)\.(?:com|net|org|co\.in|in|co|biz|info|c0m|us|fr|io)\b",
    re.I,
)
_MS_RE = re.compile(r"\bm\s*/\s*s\b\.?", re.I)                 # Indian "M/s"
_ID_RE = re.compile(r"\(?\bid\s*:?\s*\d{4,}\)?|[-#]\s*\d{5,}\b|\b\d{7,}\b", re.I)


@dataclass
class NameParts:
    variants: list[str] = field(default_factory=list)   # core name(s): legal/honorific stripped
    domains: list[str] = field(default_factory=list)    # "glmatthews", "vaibhavsolutions"
    legal: list[str] = field(default_factory=list)      # legal-form tokens found, sorted
    native: int = 0                                      # 1 if any non-Latin letter
    junk_removed: int = 0                                # 1 if an ID/phone-like suffix was stripped


def _dedupe_consecutive(toks: list[str]) -> list[str]:
    out = []
    for t in toks:
        if not out or out[-1] != t:
            out.append(t)
    return out


def parse_name(raw: str) -> NameParts:
    """Split aliases, pull out domains/handles, strip legal forms, honorifics and junk IDs.

    Native-script tokens are left as-is here; translate them afterwards with
    translate_tokens() so the dictionary can be learned from these same variants.
    """
    res = NameParts(native=int(is_nonlatin(raw)))
    s = raw.strip()
    s2 = _ID_RE.sub(" ", s)
    res.junk_removed = int(s2 != s)
    s = _MS_RE.sub(" ", s2)
    parts = [p for p in s.split("|") if p.strip()] if "|" in s else [s]
    legal = set()
    for part in parts:
        for q in ALIAS_RE.split(part):
            q = q.strip()
            if not q:
                continue
            low = q.lower()
            m = DOMAIN_RE.search(low)
            if m:
                res.domains.append(basic(m.group(1)).replace(" ", ""))
                q = DOMAIN_RE.sub(" ", low)
                if not q.strip():
                    continue
            # social-handle style names: "#vaibhavsolutions"
            if q.strip().startswith("#") and len(q.split()) == 1 and len(q.strip()) > 4:
                res.domains.append(basic(q).replace(" ", ""))
                continue
            toks = basic(q).split()
            if len(toks) == 1 and toks[0].endswith("com") and len(toks[0]) >= 9:
                res.domains.append(toks[0][:-3])                # "sreebalajiventurescom"
                continue
            core = []
            for t in toks:
                if t in LEGAL:
                    legal.add(t)
                elif t in HONORIFICS or t in NAME_STOP:
                    continue
                else:
                    core.append(t)
            core = _dedupe_consecutive(core)
            if core:
                res.variants.append(" ".join(core))
            elif toks:                                          # name was only legal words
                res.variants.append(" ".join(toks))
    res.legal = sorted(legal)
    return res


def legal_classes(legal: list[str]) -> list[str]:
    return sorted({LEGAL_CLASS.get(t, t) for t in legal})


def acronym(core: str) -> str:
    return "".join(t[0] for t in core.split() if t)


# --------------------------------------------------------------------------------------
# Native-script dictionary (learned from train pairs; covers 94.7% of test native tokens)
# --------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------
# Addresses
# --------------------------------------------------------------------------------------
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
