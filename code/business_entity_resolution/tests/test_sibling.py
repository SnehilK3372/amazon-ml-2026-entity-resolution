import polars as pl
import pytest

from ber.features.logodds import LO, apply_lo, lo_tables, oof_lo
from ber.features.sibling import legal_class_relation, legal_pair, name_diff, vocab_counts


def test_name_diff_and_legal():
    assert name_diff(["acme steel"], ["acme steel group", "acme"]) == ("group", "")
    assert name_diff(["acme steel works"], ["acme"]) == ("", "steel|works")
    assert legal_pair(["limited", "private"], ["llp"]) == "limited|private>llp"


@pytest.mark.parametrize("a,b,rel", [(["llc"], ["sarl"], 0), (["inc"], ["llc"], 1), (["inc"], [], 2), ([], ["inc"], 3), ([], [], 4)])
def test_legal_class_relation(a, b, rel):
    assert legal_class_relation(a, b) == rel


def test_vocab_counts():
    assert vocab_counts("group|the", "west", {"group", "west"}, {"the"}) == (1, 1, 1)


def frame():
    # "group" appears only on negatives in fold 0 and only on fold-1 pairs otherwise
    rows = [(1, 10, 0, 0, "group"), (2, 20, 1, 0, "the"), (3, 30, 1, 0, ""), (4, 40, 0, 1, "group"), (5, 50, 1, 1, "zeta")]
    return pl.DataFrame(rows, schema=["id1", "id2", "y", "fold", "ext"], orient="row").with_columns(
        pl.lit(90.0).alias("n_tsr_max"), pl.lit("").alias("mis"), pl.lit(">").alias("lgp"))


def test_logodds_are_out_of_fold():
    S = frame()
    lo = oof_lo(S)
    assert lo.columns == ["id1", "id2", *LO]
    # fold 1's "zeta" never occurs in fold 0, so it gets 0; its "group" gets fold 0's (negative) evidence
    assert lo.filter(pl.col("id1") == 5)["ext_lo_sum"].item() == 0
    assert lo.filter(pl.col("id1") == 4)["ext_lo_sum"].item() < 0
    # a table fit on fold 1 only cannot know fold 0's "the"
    only1 = apply_lo(S.filter(pl.col("fold") == 0), lo_tables(S.filter(pl.col("fold") == 1)))
    assert only1.filter(pl.col("id1") == 2)["ext_lo_sum"].item() == 0


def test_substitutions_unsupervised():
    from ber.features.substitute import discover_substitutions, sub_share
    s1 = pl.DataFrame({"rid": [1, 2], "name_raw": ["Amicale Laique Nantes", "Boulangerie Martin"],
                       "addr_raw": ["12 Rue Jean Bart, Nantes", "3 Rue Verte, Lille"]})
    # 6 records swap "amicale" for "club" at another number (a different entity); 6 misspell "martin" at the same number
    recs = pl.DataFrame({"rid": list(range(10, 22)),
                         "name_raw": ["Club Laique Nantes"] * 6 + ["Boulangerie Martni"] * 6,
                         "addr_raw": ["14 Rue Jean Bart, Nantes"] * 6 + ["3 Rue Verte, Lille"] * 6})
    t = discover_substitutions(s1, recs)
    share = {(a, b): x for a, b, x in t.select("removed", "added", "diff_share").iter_rows()}
    assert share == {("amicale", "club"): 1.0, ("martin", "martni"): 0.0}
    assert sub_share("club", "amicale", share) == 1.0
    assert sub_share("group", "", share) == -1.0 and sub_share("zeta", "amicale", share) == -2.0


@pytest.mark.parametrize("ext,mis,expected", [
    ("ptrnrsa", "partners", (1, 0, 0, 0, 0)),          # letter scramble of the removed word: a typo
    ("buildres", "builders", (1, 0, 0, 0, 0)),         # typo
    ("services", "construction", (0, 1, 0, 0, 1)),     # S1 word replaced by a noise word
    ("primaire", "club", (0, 0, 0, 1, 1)),             # content word swapped (a different entity)
    ("group", "", (0, 0, 1, 0, 0)),                    # sibling word added
    ("", "", (0, 0, 0, 0, 0)),
    ("apex|services", "builders|doughty", (0, 1, 0, 1, 2)),
])
def test_word_changes(ext, mis, expected):
    from ber.features.wordchange import word_changes
    out = word_changes(ext, mis, {"group"}, {"services"})
    assert out[:5] == tuple(float(x) for x in expected)
    single = bool(ext) and bool(mis) and "|" not in ext and "|" not in mis
    assert (out[5] >= 0) == single and (out[6] >= 0) == single
