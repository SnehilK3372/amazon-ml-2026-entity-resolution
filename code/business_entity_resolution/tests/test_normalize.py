"""Appendix C: expected outputs from reference/test_examples.json, plus French and state rules."""
import json
from pathlib import Path

import polars as pl
import pytest

from ber.normalize.addresses import address_tokens, first_number, house_codes, numbers
from ber.normalize.names import parse_name
from ber.normalize.native import learn_native_dict, translate_tokens
from ber.normalize.states import s1_state
from ber.normalize.text import NONLATIN_RE, basic, is_nonlatin

EX = json.loads((Path(__file__).resolve().parents[3] / "reference" / "test_examples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", EX["names"], ids=lambda c: c["raw"][:40])
def test_names(case):
    p = parse_name(case["raw"])
    assert (p.variants, p.domains, p.legal, p.junk_removed) == (
        case["variants"], case["domains"], case["legal"], case["junk_removed"])


@pytest.mark.parametrize("case", EX["addresses"], ids=lambda c: c["raw"][:40])
def test_addresses(case):
    hc = house_codes(case["raw"])
    assert address_tokens(case["raw"]) == case["atoks"]
    assert hc == case["hcodes"]
    assert numbers(hc) == case["numbers"]
    assert first_number(hc) == case["first_number"]


@pytest.mark.parametrize("raw,variants,legal", [
    ("E.U.R.L. Lamorlaye Boutons Amis", ["lamorlaye boutons amis"], ["eurl"]),
    ("S.A.S. Dupont Distribution", ["dupont distribution"], ["sas"]),
    ("Ets Martin & Fils SARL", ["martin and fils"], ["ets", "sarl"]),
    ("Smt Ace Builedrs Private Limited", ["ace builedrs"], ["limited", "private"]),
    ("SARL Boulangerie Martin", ["boulangerie martin"], ["sarl"]),
    ("SASU Lumière Conseil", ["lumiere conseil"], ["sasu"]),
    ("S.A. Dupont", ["dupont"], ["sa"]),
    ("EI Jean Petit", ["jean petit"], ["ei"]),
    ("SNC Les Amis", ["les amis"], ["snc"]),
    ("SCI du Parc", ["du parc"], ["sci"]),
    ("Établissements Durand", ["durand"], ["etablissements"]),
    ("Calais Jeunes SA", ["calais jeunes"], ["sa"]),
])
def test_french_and_indian_legal_forms(raw, variants, legal):
    p = parse_name(raw)
    assert (p.variants, p.legal) == (variants, legal)


def test_french_address_rules():
    assert address_tokens("N° 95 BOULEVARD DE L'EGALITE, CALAIS") == ["95", "blvd", "de", "legalite", "calais"]
    assert address_tokens("12 bis R. Jean Bart, Lille") == ["12", "bis", "rue", "jean", "bart", "lille"]
    assert address_tokens("3 AV. Foch, Nº 4") == ["3", "ave", "foch", "4"]
    assert address_tokens("3 ALL des Roses, 4 CHE Vert, 5 IMP Blanc, 6 QU Est, 7 FG Nord, 8 RTE de Paris, "
                          "9 PL Carnot, 10 PASS Doré, 1 ter BD Victor") == [
        "3", "all", "des", "roses", "4", "che", "vert", "5", "imp", "blanc", "6", "qu", "est", "7", "fg", "nord",
        "8", "rte", "de", "paris", "9", "pl", "carnot", "10", "pass", "dore", "1", "ter", "blvd", "victor"]
    assert house_codes("17 BIS PSG. LEROY, NANTES") == ["17"]


def test_basic_and_nonlatin():
    assert basic("PÁRTNERS & Co.") == "partners and co"
    names = ["राम मार्केटिंग", "Plain Name", "Crème Brûlée", "ಕರ್ನಾಟಕ", "Name ’quote’", ""]
    assert pl.Series(names).str.contains(NONLATIN_RE).to_list() == [is_nonlatin(n) for n in names]


def test_native_dictionary():
    pairs = [("Ram Marketing", "राम मार्केटिंग")] * 2 + [("Ram Traders", "राम ट्रेडर्स")]
    nd = learn_native_dict(pairs)
    assert nd == {"राम": "ram", "मार्केटिंग": "marketing"}          # "ट्रेडर्स" seen once: below min_count
    assert translate_tokens(["राम", "प्राइवेट", "x"], {"राम": "ram", "प्राइवेट": "private"}) == (["ram", "x"], 0)


def test_s1_state():
    assert s1_state("1795 Westchester Drive, High Point, NC", "US") == "NC"
    assert s1_state("797, Lake Town Block A, Kolkata, Howrah, West Bengal", "India") == "West Bengal"
    assert s1_state("27 RUE Jean Bart, Lille, Hauts-de-France", "France") == "Hauts-de-France"
    assert s1_state("Nowhere", "US") is None
