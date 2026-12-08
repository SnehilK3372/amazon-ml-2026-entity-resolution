"""Simulator (M9b): labelled synthetic records made from S1 records alone (no labels).

For each S1 entity: a number of true matches drawn from the train histogram, each a noisy copy at the
Appendix D rates of the US sources (S2: capitals, abbreviations, state codes; S3: title case, full
state names, <NULL>), and with probability 0.75 one sibling (a hard negative): the S1 with a sibling
word (60%), a changed legal form (30%), the last house-number digit changed (16%) or the number moved
by 1-20 (16%), the number or the address dropped (29%), or a generic word substituted. Sibling words,
noise words and substitutions come from the target country's unsupervised vocabulary. With `patterns`
(learn_number_patterns, also unsupervised), the house-number changes of siblings and true matches follow
the target country's own relations instead (Indian siblings keep the first number, change a unit code).
"""
from __future__ import annotations

import re

import numpy as np
import polars as pl

from ..features.numbers import REL, number_relation
from ..features.vocab import ARTICLES
from ..normalize.addresses import address_tokens, house_codes
from ..normalize.names import LEGAL
from ..normalize.text import basic

REL_NAME = {v: k for k, v in REL.items()}


def learn_number_patterns(s1: pl.DataFrame, recs: pl.DataFrame, sib: set, noise: set, max_s1: int = 60000,
                          seed: int = 1) -> dict:
    """Unsupervised: the house-number relation of (S1, record) pairs that share the street words and whose
    record name adds exactly one word, split by whether that word is a sibling word or a noise word.
    Returns {"sib": {relation: share}, "noise": {...}} (e.g. Indian siblings keep the first number)."""
    def prep(df):
        out = []
        for n, a in zip(df["name_raw"].to_list(), df["addr_raw"].to_list()):
            words = sorted({t for t in address_tokens(a) if not t.isdigit() and t not in ARTICLES and len(t) > 2})
            out.append(([t for t in basic(n).split() if t not in LEGAL and t not in ARTICLES], " ".join(words[:6]), house_codes(a)))
        return out
    s1 = s1.sample(min(max_s1, s1.height), seed=seed)
    ls = pl.List(pl.Utf8)
    A = pl.DataFrame(prep(s1), schema={"nt": ls, "k": pl.Utf8, "hc": ls}, orient="row")
    B = pl.DataFrame(prep(recs), schema={"nt_b": ls, "k": pl.Utf8, "hc_b": ls}, orient="row")
    P = A.filter(pl.col("k") != "").join(B, on="k")
    cnt = {"sib": {}, "noise": {}}
    for nt1, h1, nt2, h2 in zip(*[P[c].to_list() for c in ("nt", "hc", "nt_b", "hc_b")]):
        a, b = set(nt1), set(nt2)
        if not a or not a <= b or len(b - a) != 1:
            continue
        w = next(iter(b - a))
        kind = "sib" if w in sib else "noise" if w in noise else None
        if kind:
            r = REL_NAME[number_relation(h1, h2)[0]]
            cnt[kind][r] = cnt[kind].get(r, 0) + 1
    return {k: {r: round(n / max(sum(v.values()), 1), 4) for r, n in sorted(v.items())} for k, v in cnt.items()}

N_MATCH = [0.056, 0.054, 0.170, 0.241, 0.219, 0.146, 0.075, 0.040]      # 0..6, 7+ (train histogram)
RATES = {2: dict(alias=0.004, domain=0.066, junk=0.011, acronym=0.0, caps=0.234, lower=0.081, ocr=0.03, dup=0.028,
                 accent=0.074, empty=0.049, null=0.037, mask=0.049, addr_caps=0.933),
         3: dict(alias=0.047, domain=0.062, junk=0.010, acronym=0.001, caps=0.032, lower=0.080, ocr=0.03, dup=0.026,
                 accent=0.075, empty=0.046, null=0.037, mask=0.049, addr_caps=0.0)}
LEGAL_DROP, LEGAL_SWAP, NOISE_WORD, TYPO, RANDOM_ALIAS, REORDER = 0.231, 0.153, 0.225, 0.08, 0.03, 0.25
LEGAL_FORMS = {"US": ["Inc", "LLC", "Corp", "Co", "Ltd", "LP", "PLLC"],
               "India": ["Private Limited", "Pvt Ltd", "Limited", "Pvt. Ltd.", "LLP"],
               "France": ["SARL", "SAS", "SASU", "EURL", "SA", "SCI", "SNC"]}
ABBR = {"street": "ST", "avenue": "AVE", "road": "RD", "drive": "DR", "lane": "LN", "court": "CT", "boulevard": "BLVD",
        "place": "PL", "circle": "CIR", "trail": "TRL", "rue": "R.", "allée": "ALL", "chemin": "CHE", "impasse": "IMP",
        "quai": "QU", "route": "RTE", "passage": "PSG."}
US_STATES = dict(zip(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC "
    "SD TN TX UT VT VA WA WV WI WY DC".split(),
    ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida", "Georgia",
     "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland",
     "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
     "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
     "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
     "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming", "District of Columbia"]))
OCR = {"o": "0", "l": "1", "s": "5", "b": "8"}
ACCENT = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"}
EXTRA = ["Unit {}", "Apt {}", "Suite {}", "Floor {}"]


class Sim:
    def __init__(self, country: str, vocab: dict, seed: int, patterns: dict | None = None):
        self.c, self.rng = country, np.random.default_rng(seed)
        self.patterns = patterns                          # learned house-number relations (learn_number_patterns)
        self.sib, self.noise = sorted(vocab["sib"]), sorted(vocab["noise"])
        self.subs = [(a, b) for a, b, x in vocab.get("sub", []) if x >= 0.6]
        self.forms = LEGAL_FORMS.get(country, sum(LEGAL_FORMS.values(), []))
        self.src = 2                                      # source of the record being made

    def u(self) -> float:
        return float(self.rng.random())

    def pick(self, xs):
        return xs[int(self.rng.integers(len(xs)))]

    def word(self) -> str:                               # a made-up alias ("Drexzeph", "Veravio")
        s = "".join(self.pick("bcdfghjklmnprstvxz") + self.pick("aeiouy") for _ in range(int(self.rng.integers(3, 5))))
        return s.capitalize()

    # ----------------------------------------------------------------- names
    def split(self, name: str) -> tuple[list[str], list[str]]:
        w = name.split()
        return [x for x in w if basic(x) not in LEGAL], [x for x in w if basic(x) in LEGAL]

    def tweak(self, core: list[str], r: dict) -> list[str]:
        core = list(core)
        if not core:
            return core
        i = int(self.rng.integers(len(core)))
        if self.u() < r["dup"]:
            core.insert(i, core[i])
        t = core[i]
        if self.u() < TYPO and len(t) >= 4:
            j = int(self.rng.integers(1, len(t) - 1))
            core[i] = t[:j] + t[j + 1] + t[j] + t[j + 2:]
        if self.u() < r["ocr"] and any(ch in OCR for ch in t.lower()):
            core[i] = re.sub("[olsb]", lambda m: OCR[m.group(0)], core[i].lower(), count=1)
        if self.u() < r["accent"] and any(ch in ACCENT for ch in t):
            core[i] = re.sub("[aeiou]", lambda m: ACCENT[m.group(0)], core[i], count=1)
        return core

    def style_name(self, core: list[str], legal: list[str], r: dict) -> str:
        s = " ".join(legal + core if legal and self.u() < 0.05 else core + legal)
        compact = "".join(core).lower()
        x = self.u()
        if x < r["domain"] and compact:
            s = (compact + self.pick([".com", ".net", ".org"])) if self.u() < 0.7 else "#" + compact
        elif x < r["domain"] + r["alias"]:
            s = s + self.pick([" DBA ", " doing business as ", " | ", " t/a ", " fka "]) + self.word()
        elif x < r["domain"] + r["alias"] + r["acronym"] and len(core) >= 2:
            s = "".join(t[0] for t in core).upper()
        if self.u() < r["junk"]:
            s += " - " + "".join(str(int(d)) for d in self.rng.integers(0, 10, 10))
        x = self.u()
        return s.upper() if x < r["caps"] else s.lower() if x < r["caps"] + r["lower"] else s

    def match_name(self, name: str, r: dict) -> str:
        if self.u() < RANDOM_ALIAS:
            return self.word()
        core, legal = self.split(name)
        x = self.u()
        if legal and x < LEGAL_DROP:
            legal = []
        elif legal and x < LEGAL_DROP + LEGAL_SWAP:
            legal = self.pick(self.forms).split()
        if self.noise and self.u() < NOISE_WORD:
            w = self.pick(self.noise).capitalize()
            core = [w] + core if self.u() < 0.3 else core + [w]
        return self.style_name(self.tweak(core, r), legal, r)

    # ----------------------------------------------------------------- addresses
    def number(self, part: str, how: str) -> str:
        m = re.search(r"\d+", part)
        if not m:
            return part
        n = m.group(0)
        if how == "drop":
            new = ""
        elif how == "digit_dropped" and len(n) > 1:
            j = int(self.rng.integers(len(n)))
            new = n[:j] + n[j + 1:]
        elif how == "zero_pad":
            new = "0" + n
        elif how == "last_digit":
            new = n[:-1] + str((int(n[-1]) + int(self.rng.integers(1, 10))) % 10)
        elif how == "delta":
            new = str(int(n) + int(self.rng.integers(1, 21)) * (1 if self.u() < 0.7 or int(n) < 21 else -1))
        elif how == "mask":
            new = "#" * min(2, len(n) - 1) + n[min(2, len(n) - 1):] if len(n) > 1 else n
        else:
            new = n
        return (part[:m.start()] + new + part[m.end():]).strip()

    def relation(self, kind: str) -> str:
        rel = self.patterns[kind]
        return str(self.rng.choice(list(rel), p=np.array(list(rel.values())) / sum(rel.values())))

    def apply_relation(self, parts: list[str], rel: str) -> list[str]:
        """Make the record's numbers stand in `rel` to the S1's (number_relation classes)."""
        parts, i = list(parts), self.num_part(parts)
        first = {"digit_dropped": "digit_dropped", "zero_pad": "zero_pad", "one_digit_changed_last": "last_digit",
                 "one_digit_changed": "last_digit", "small_delta": "delta", "other": "delta", "no_rec_num": "drop"}
        if rel in first:
            parts[i] = self.number(parts[i], first[rel])
        elif rel in ("first_in", "first_in+extra"):             # keep the first number, change or add another code
            j = next((k for k, p in enumerate(parts) if k != i and any(ch.isdigit() for ch in p)), None)
            if j is not None and self.u() < 0.6:
                parts[j] = self.number(parts[j], self.pick(["last_digit", "delta"]))
            else:
                parts.insert(i + 1, self.pick(EXTRA).format(int(self.rng.integers(1, 40))))
        return parts

    @staticmethod
    def num_part(parts: list[str]) -> int:
        """Index of the first address part with a digit (the house number), else 0."""
        return next((i for i, p in enumerate(parts) if any(ch.isdigit() for ch in p)), 0)

    def style_addr(self, parts: list[str], src: int, r: dict) -> str:
        out = []
        for p in parts:
            words = p.split()
            if src == 2:
                words = [ABBR.get(w.lower(), w) for w in words]
            elif self.c == "US" and p in US_STATES:
                words = [US_STATES[p]]
            out.append(" ".join(words))
        if self.u() < r["null"]:
            out.insert(int(self.rng.integers(1, len(out) + 1)), self.pick(["NULL", "<NULL>", "N/A"]))
        if self.u() < REORDER and len(out) > 2:
            k = int(self.rng.integers(1, len(out)))
            out = out[k:] + out[:k]
        s = ", ".join(x for x in out if x)
        return s.upper() if self.u() < r["addr_caps"] else s

    def match_addr(self, addr: str, r: dict) -> str:
        if self.u() < r["empty"]:
            return ""
        parts = [p.strip() for p in addr.split(",") if p.strip()]
        i = self.num_part(parts)
        if self.patterns:
            parts = self.apply_relation(parts, self.relation("noise"))
        else:
            x = self.u()
            how = ("drop" if x < 0.069 else "digit_dropped" if x < 0.097 else "zero_pad" if x < 0.123
                   else "last_digit" if x < 0.135 else "keep")
            parts[i] = self.number(parts[i], how)
            if self.u() < 0.135:
                parts.insert(i + 1, self.pick(EXTRA).format(int(self.rng.integers(1, 40))))
        if self.u() < r["mask"]:
            parts[i] = self.number(parts[i], "mask")
        return self.style_addr(parts, self.src, r)

    # ----------------------------------------------------------------- records
    def sibling(self, name: str, addr: str, r: dict) -> tuple[str, str]:
        core, legal = self.split(name)
        parts = [p.strip() for p in addr.split(",") if p.strip()]
        done = False
        while not done:
            if self.sib and self.u() < 0.6:
                w = self.pick(self.sib).capitalize()
                core = core + ([f"[{w}]"] if self.u() < 0.1 else [w])
                done = True
            if self.u() < 0.3:
                legal = self.pick([f for f in self.forms if f.split() != legal]).split()
                done = True
            x = self.u()
            if self.patterns and parts:
                rel = self.relation("sib")
                if rel == "no_rec_num" and self.u() < 0.2:
                    parts = []
                else:
                    parts = self.apply_relation(parts, rel)
                done = done or rel not in ("exact_all", "no_s1_num", "no_num")
            elif x < 0.61 and parts:
                how = "last_digit" if x < 0.16 else "delta" if x < 0.32 else "drop"
                if how == "drop" and self.u() < 0.2:
                    parts = []
                else:
                    i = self.num_part(parts)
                    parts[i] = self.number(parts[i], how)
                done = True
            low = [basic(t) for t in core]
            opts = [(a, b) for a, b in self.subs if a in low]
            if opts and self.u() < 0.3:
                a, b = self.pick(opts)
                core[low.index(a)] = b.capitalize()
                done = True
        name = self.style_name(core, legal, {**r, "domain": 0.0, "alias": 0.0, "acronym": 0.0, "junk": 0.0})
        return name, (self.style_addr(parts, self.src, r) if parts else "")

    def records(self, s1: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        """s1: rid, name_raw, addr_raw. Returns (records: rid, entity_id, source, country, name_raw, addr_raw; gt: id1, id2)."""
        rows, gt = [], []
        for rid, name, addr in s1.select("rid", "name_raw", "addr_raw").iter_rows():
            k = int(self.rng.choice(len(N_MATCH), p=np.array(N_MATCH) / sum(N_MATCH)))
            k = int(self.rng.integers(7, 12)) if k == 7 else k
            for j in range(k + (1 if self.u() < 0.75 else 0)):
                self.src = 2 if self.u() < 0.49 else 3
                r = RATES[self.src]
                i = 7_000_000_000 + len(rows)                   # a rid range no real record uses
                if j < k:
                    rows.append((i, self.src, self.match_name(name, r), self.match_addr(addr, r)))
                    gt.append((rid, i))
                else:
                    rows.append((i, self.src, *self.sibling(name, addr, r)))
        R = pl.DataFrame(rows, schema={"rid": pl.Int64, "source": pl.Int8, "name_raw": pl.Utf8, "addr_raw": pl.Utf8}, orient="row")
        R = R.with_columns(pl.format("SIM-{}", pl.col("rid") - 7_000_000_000).alias("entity_id"), pl.lit(self.c).alias("country"))
        return R.select("rid", "entity_id", "source", "country", "name_raw", "addr_raw"), pl.DataFrame(
            gt, schema={"id1": pl.Int64, "id2": pl.Int64}, orient="row")
