"""The ports agree with reference/ on a sample of the dev slice (skipped until the slice is built)."""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[3]
RECS = ROOT / "work" / "dev" / "train" / "records.parquet"
pytestmark = pytest.mark.skipif(not RECS.exists(), reason="dev slice not built (python -m ber normalize ...)")
sys.path.insert(0, str(ROOT / "reference"))

import blocking as ref_blocking          # noqa: E402
import cheap_prune as ref_prune          # noqa: E402
import decide as ref_decide              # noqa: E402
import features as ref_features          # noqa: E402
import graph as ref_graph                # noqa: E402
import sibling_vocab as ref_vocab        # noqa: E402
import normalize as ref_norm             # noqa: E402
import states as ref_states              # noqa: E402

from ber.decide.rules import expected_f05, one_owner                     # noqa: E402
from ber.features.competition import competition_features               # noqa: E402
from ber.features.sibling import name_counts                            # noqa: E402
from ber.features.strings import flag_features, idf_table, string_features, token_features  # noqa: E402
from ber.features.vocab import discover                                 # noqa: E402
from ber.graph.features import graph_features                           # noqa: E402
from ber.pipeline.features import side_tables                           # noqa: E402
from ber.normalize.addresses import address_tokens, house_codes         # noqa: E402
from ber.normalize.names import parse_name                              # noqa: E402
from ber.normalize.states import s1_state                               # noqa: E402
from ber.prune.cheap import cheap_pair_features, select                 # noqa: E402
from ber.retrieve.partition import retrieve_partition                   # noqa: E402
from ber.retrieve.tokens import compound_tokens, name_char_grams        # noqa: E402


@pytest.fixture(scope="module")
def sample():
    return pl.read_parquet(RECS).sample(5000, seed=42)


def test_normalize_agrees(sample):
    for n, a in zip(sample["name_raw"].to_list(), sample["addr_raw"].to_list()):
        assert vars(parse_name(n)) == vars(ref_norm.parse_name(n))     # different dataclass types
        assert address_tokens(a) == ref_norm.address_tokens(a)
        assert house_codes(a) == ref_norm.house_codes(a)


def test_states_agree(sample):
    for a, c in zip(sample["addr_raw"].to_list(), sample["country"].to_list()):
        assert s1_state(a, c) == ref_states.s1_state(a, c)


def test_tokens_agree(sample):
    for v, d, a, h in zip(*(sample[c].to_list() for c in ("name_variants", "domains", "atoks", "hcodes"))):
        assert compound_tokens(v, d, a, h, frozenset({"ut"})) == ref_blocking.compound_tokens(v, d, a, h, frozenset({"ut"}))
        assert name_char_grams(v, d) == ref_blocking.name_char_grams(v, d)


@pytest.fixture(scope="module")
def partition():
    """A small real partition: 1,500 Utah S1 and every Utah record."""
    r = pl.read_parquet(RECS).filter(pl.col("state") == "UT")
    return r.filter(pl.col("source") == 1).sample(1500, seed=1).sort("rid"), r.filter(pl.col("source") != 1)


def test_retrieve_partition_agrees(partition):
    s1, recs = partition
    ours = retrieve_partition(s1, recs, frozenset({"ut", "utah"}), k_a=30).sort(["id1", "id2"])
    ref = ref_blocking.retrieve_partition(s1, recs, frozenset({"ut", "utah"}), k_a=30).sort(["id1", "id2"])
    assert ours.height > 1000
    assert_frame_equal(ours, ref)


def test_prune_and_competition_agree(partition):
    s1, recs = partition
    c = retrieve_partition(s1, recs, k_a=30).sort(["id1", "id2"])
    assert_frame_equal(competition_features(c, "cos_a"), ref_features.competition_features(c, "cos_a"))
    assert_frame_equal(cheap_pair_features(c, s1, recs).sort(["id1", "id2"]),
                       ref_prune.cheap_pair_features(c, s1, recs).sort(["id1", "id2"]))
    scored = c.with_columns(pl.Series("s", np.random.default_rng(0).random(c.height)))
    assert_frame_equal(select(scored, 3, 0.1, 5), ref_prune.select(scored, 3, 0.1, 5))


def test_features_agree(partition):
    s1, recs = partition
    both = pl.concat([s1, recs])
    c = retrieve_partition(s1, recs, k_a=30).sort(["id1", "id2"]).head(4000)
    A, B = side_tables(both)
    ch = c.join(A, on="id1", how="left", maintain_order="left").join(B, on="id2", how="left", maintain_order="left")
    idf_n, idf_a = idf_table(recs, "name_variants", split_words=True), idf_table(recs, "atoks")
    assert idf_n == ref_features.idf_table(recs, "name_variants", split_words=True)
    for ours, ref in ((string_features(ch), ref_features.string_features(ch)),
                      (token_features(ch, idf_n, idf_a), ref_features.token_features(ch, idf_n, idf_a)),
                      (flag_features(ch), ref_features.flag_features(ch))):
        assert ours.keys() == ref.keys()
        for k in ours:
            np.testing.assert_array_equal(ours[k], ref[k], err_msg=k)
    for a, b in zip(name_counts(s1, recs), ref_features.name_counts(s1, recs)):
        assert_frame_equal(a.sort(a.columns[0]), b.sort(b.columns[0]))


def test_vocab_graph_decide_agree(partition):
    s1, recs = partition
    assert_frame_equal(discover(s1, recs), ref_vocab.discover(s1, recs))
    c = retrieve_partition(s1, recs, k_a=30).select("id1", "id2")
    O = c.with_columns(pl.Series("p1", np.random.default_rng(3).random(c.height).astype(np.float32)))
    assert_frame_equal(graph_features(O, recs, s1).sort(["id1", "id2"]), ref_graph.graph_features(O, recs, s1).sort(["id1", "id2"]))
    P = O.rename({"p1": "p"})
    assert_frame_equal(one_owner(P).sort(["id1", "id2"]), ref_decide.one_owner(P).sort(["id1", "id2"]))
    assert_frame_equal(expected_f05(one_owner(P)).sort(["id1", "id2"]), ref_decide.expected_f05(ref_decide.one_owner(P)).sort(["id1", "id2"]))


def test_chunked_retrieval_is_identical(partition):
    from ber.retrieve.partition import retrieve_partition_chunked
    s1, recs = partition
    full = retrieve_partition(s1, recs, frozenset({"ut"}), k_a=5).sort(["id1", "id2"])
    assert_frame_equal(retrieve_partition_chunked(s1, recs, frozenset({"ut"}), k_a=5, max_queries=400).sort(["id1", "id2"]), full)
