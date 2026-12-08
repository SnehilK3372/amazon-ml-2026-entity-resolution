import polars as pl
import pytest

from ber.evaluate.scorer import macro_f05, oracle_f05, pair_completeness, reduction_ratio


def df(pairs):
    return pl.DataFrame(pairs, schema=["id1", "id2"], orient="row")


def test_readme_example():
    f, _ = macro_f05(df([(1, 47), (1, 193), (1, 812)]), [1], df([(1, 47), (1, 812)]))
    assert f == pytest.approx(0.7142857, abs=1e-6)


def test_singleton_and_empty_cases():
    # entity 2: singleton predicted empty -> 1; entity 3: matched, predicted empty -> 0;
    # entity 4: singleton predicted non-empty -> 0
    f, ent = macro_f05(df([(4, 9)]), [2, 3, 4], df([(3, 5)]))
    assert f == pytest.approx(1 / 3)
    assert ent.sort("id1")["f"].to_list() == [1.0, 0.0, 0.0]


def test_completeness_and_oracle():
    gt = df([(1, 10), (1, 11), (2, 20)])
    cands = df([(1, 10), (1, 99), (2, 20)])
    assert pair_completeness(cands, gt) == pytest.approx(2 / 3)
    # entity 1 finds 1 of 2 -> 1.25 / (0.5 + 1); entity 2 perfect; entity 3 singleton -> 1
    assert oracle_f05(cands, [1, 2, 3], gt) == pytest.approx((1.25 / 1.5 + 1 + 1) / 3)
    assert reduction_ratio(10, 5, 4) == pytest.approx(0.5)
