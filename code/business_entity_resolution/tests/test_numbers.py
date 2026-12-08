"""Appendix C: house-number relations and per-rank thresholds from reference/test_examples.json."""
import json
from pathlib import Path

import pytest

from ber.decide.rules import per_rank_thresholds
from ber.features.numbers import REL, number_relation

EX = json.loads((Path(__file__).resolve().parents[3] / "reference" / "test_examples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", EX["number_relation"], ids=lambda c: f"{c['s1_codes']}-{c['rec_codes']}")
def test_number_relation(case):
    assert number_relation(case["s1_codes"], case["rec_codes"]) == (REL[case["relation"]], case["min_delta"], case["n_extra"])


def test_number_relation_order():
    assert number_relation([], []) == (REL["no_num"], -1, -1)
    assert number_relation(["12"], ["12", "7"]) == (REL["first_in+extra"], 0, 1)
    assert number_relation(["4505"], ["4512-b"])[0] == REL["small_delta"]


def test_per_rank_thresholds():
    assert [round(t, 4) for t in per_rank_thresholds()] == EX["per_rank_thresholds"]
