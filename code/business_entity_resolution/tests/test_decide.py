import polars as pl
import pytest

from ber.decide.rules import expected_f05, one_owner, rule_thresholds


def frame(rows):
    return pl.DataFrame(rows, schema=["id1", "id2", "p"], orient="row")


def test_one_owner_keeps_each_record_at_its_best_s1():
    O = one_owner(frame([(1, 10, 0.9), (2, 10, 0.95), (1, 11, 0.4)]))
    assert sorted(O.select("id1", "id2").rows()) == [(1, 11), (2, 10)]


def test_rule_thresholds():
    O = frame([(1, 10, 0.6), (1, 11, 0.7), (2, 20, 0.45), (3, 30, 0.9), (3, 31, 0.8)])
    # rank 1 needs p > 0.5, later ranks p > 0.73: S1 1 keeps its top (11) only, S1 2 nothing
    assert sorted(rule_thresholds(O, 0.5, 0.73).rows()) == [(1, 11), (3, 30), (3, 31)]


@pytest.mark.parametrize("p,chosen", [(0.9, 1), (0.2, 0), (0.6, 1)])
def test_expected_f_single_candidate(p, chosen):
    # k=0 scores P(no match) = 1-p; k=1 scores p (F0.5 = 1 when right). Pick the larger.
    assert expected_f05(frame([(1, 10, p)])).height == chosen


def test_expected_f_adds_second_only_above_break_even():
    # with the first candidate certain, the second is added only if p > 0.727 (Appendix E)
    assert expected_f05(frame([(1, 10, 0.999), (1, 11, 0.70)])).height == 1
    assert expected_f05(frame([(1, 10, 0.999), (1, 11, 0.76)])).height == 2
