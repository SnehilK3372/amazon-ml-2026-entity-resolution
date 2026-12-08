"""M12 recall pack: per-country state map with log-count votes, channel D (address only)."""
import os

import polars as pl
import pytest

from ber.pipeline.maps import assign_hashed, learn_hashed_map
from ber.retrieve.address import address_channel, address_tokens


def _maps(per_country: bool, vote: str):
    """'tn' is Tennessee for US owners and Tamil Nadu for Indian ones; 'charlotte' is always NC."""
    rows, labels, rid = [], [], 0
    for country, addr, state, n in [("US", "1 main st, nashville, tn", "TN", 60), ("India", "2 anna salai, chennai, tn", "Tamil Nadu", 30),
                                    ("US", "5 trade st, charlotte, nc", "NC", 30)]:
        for _ in range(n):
            rows.append((rid, country, addr))
            labels.append((rid, state))
            rid += 1
    recs = pl.DataFrame(rows, schema=["rid", "country", "addr_raw"], orient="row")
    pm = learn_hashed_map(recs, pl.DataFrame(labels, schema=["rid", "state"], orient="row"), per_country)
    new = pl.DataFrame([(1000, "US", "9 elm st, charlotte, tn"), (1001, "US", "4 oak st, springfield, tn")],
                       schema=["rid", "country", "addr_raw"], orient="row")
    st, _ = assign_hashed(new, pm, per_country, vote)
    return dict(st.iter_rows())


def test_pooled_map_loses_ambiguous_state_codes():
    st = _maps(per_country=False, vote="count")
    assert 1001 not in st                  # "tn" is 50/50 Tennessee / Tamil Nadu when pooled: no state
    assert st[1000] == "NC"                # only "charlotte" is mapped


def test_per_country_map_and_logtot_vote():
    st = _maps(per_country=True, vote="logtot")
    assert st[1001] == "TN"
    st_count = _maps(per_country=True, vote="count")
    assert st_count[1000] == "NC"          # a 1-1 tie goes to the alphabetically first state
    # logtot: "tn" (60 US records) outvotes "charlotte" (30) on a tie of one part each
    assert st[1000] == "TN"


def test_address_tokens():
    t = address_tokens(["164", "hartwell", "street", "fall", "river"], ["164"], exclude=frozenset({"fall"}))
    assert {"a:hartwell", "a:river", "h:164", "d:164", "z:164_hartwell", "ab:hartwell_street"} <= t
    assert not any("fall" in x for x in t)
    assert address_tokens([], []) == set()


@pytest.mark.skipif(os.environ.get("PYTHONHASHSEED") != "0", reason="token hashing needs PYTHONHASHSEED=0")
def test_address_channel_finds_alias_by_address():
    s1 = pl.DataFrame({"rid": [1, 2], "atoks": [["164", "hartwell", "street"], ["12", "oak", "road"]], "hcodes": [["164"], ["12"]]})
    recs = pl.DataFrame({"rid": [10, 11, 12], "atoks": [["166", "hartwell", "street"], ["12", "oak", "road"], []],
                         "hcodes": [["166"], ["12"], []]})
    D = address_channel(s1, recs, k=1, cap_abs=None, cap_frac=1.0)
    assert dict(zip(D["id1"].to_list(), D["id2"].to_list())) == {1: 10, 2: 11}
    assert D["rk_d"].to_list() == [1, 1]


def test_head_countries_follow_the_selftrain_marker(tmp_path):
    from ber.io import write_json
    from ber.pipeline.stage3 import head_countries, selftrain_marker
    cfg = {"work_dir": str(tmp_path)}
    assert head_countries(cfg, ["India", "US"]) == ["India", "US"]
    m = selftrain_marker(cfg)
    m.parent.mkdir(parents=True, exist_ok=True)
    write_json({"countries": ["France"]}, m)
    assert head_countries(cfg, ["India", "US"]) == ["France", "India", "US"]
