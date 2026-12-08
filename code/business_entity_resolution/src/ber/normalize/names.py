"""Name parsing: aliases, domains, legal forms, honorifics, junk IDs.

Ported verbatim from reference/normalize.py (lines 27-51, 122-207); do not change behaviour here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import basic, is_nonlatin

# Hand-written lists (allowed by the rules; listed in the methodology document).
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
