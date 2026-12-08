import polars as pl

from ber.package.outputs import write_id_lists
from ber.prune.cheap import select


def test_id_lists_every_s1_sorted_and_empty_allowed(tmp_path):
    recs = pl.DataFrame({"rid": [1_000_000_002, 1_000_000_001, 2_000_000_007, 3_000_000_005, 2_000_000_003],
                         "entity_id": ["S1-2", "S1-1", "S2-7", "S3-5", "S2-3"], "source": [1, 1, 2, 3, 2]})
    recs.write_parquet(tmp_path / "r.parquet")
    pairs = pl.DataFrame({"id1": [1_000_000_001] * 3 + [1_000_000_001], "id2": [3_000_000_005, 2_000_000_007, 2_000_000_003, 2_000_000_003]})
    write_id_lists(pairs, tmp_path / "r.parquet", tmp_path / "c.tsv", "candidate_entity_ids")
    assert (tmp_path / "c.tsv").read_text().splitlines() == [
        "source1_entity_id\tcandidate_entity_ids", "S1-1\tS2-3,S2-7,S3-5", "S1-2\t"]


def test_select_record_rank_threshold_and_cap():
    s = pl.DataFrame({"id1": [1, 2, 3, 1, 1], "id2": [10, 10, 10, 11, 12], "s": [0.9, 0.5, 0.1, 0.001, 0.8]})
    # m=2: record 10 keeps its best two S1 (1, 2); tau drops (1, 11); cap=1 keeps S1 1's best only
    assert sorted(select(s, m=2, tau=0.002, cap=1).select("id1", "id2").rows()) == [(1, 10), (2, 10)]
