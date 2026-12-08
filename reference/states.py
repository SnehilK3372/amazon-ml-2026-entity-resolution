"""Reference state / region assignment (tested on the challenge data).

Why: retrieval runs per (country, state) partition. S1 addresses are clean and always
carry a state (US 2-letter code, Indian state name, French region). S2/S3 records use
codes, full names, native script ("महाराष्ट्र"), old names ("Orissa"), districts, cities, or
nothing. We learn "address part -> state" from data:

* US/India (train): label each matched record with its S1 owner's state (ground truth),
  keep parts seen >= 20 times with purity >= 0.97. On the audit data this assigns a
  state to 94% of matched records with 99.9% accuracy.
* France (test, no labels): label S1 records by their own region, learn part -> region
  from S1 parts, label S2/S3 records with that map, then learn a second map from the
  records' parts (catches departments such as "Nord", "Gironde", "Loire-Atlantique").

Records with no assignable state go to the country-level "no-state" retrieval pass.
"""
from __future__ import annotations

import polars as pl

US_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY", "DC", "PR",
}
INDIA_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Chattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Orissa", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "Uttaranchal", "West Bengal", "Delhi", "Chandigarh",
    "Jammu and Kashmir", "Jammu & Kashmir", "Puducherry", "Pondicherry", "Ladakh",
    "Dadra and Nagar Haveli", "Daman and Diu", "Lakshadweep", "Andaman and Nicobar Islands",
]
FRANCE_REGIONS = [
    "Hauts-de-France", "Nouvelle-Aquitaine", "Pays de la Loire", "Île-de-France",
    "Ile-de-France", "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté", "Bretagne",
    "Centre-Val de Loire", "Corse", "Grand Est", "Normandie", "Occitanie",
    "Provence-Alpes-Côte d'Azur",
]


def s1_state(address: str, country: str) -> str | None:
    """State/region of a (clean) S1 address; None if not found."""
    parts = [p.strip() for p in address.split(",")]
    if country == "US":
        for p in parts:
            if p in US_CODES:
                return p
    elif country == "India":
        found = [p for p in parts if p in INDIA_STATES]
        return found[-1] if found else None
    else:  # France and any unseen country: look for a known region name
        for p in parts:
            if p in FRANCE_REGIONS:
                return p
    return None


def explode_parts(df: pl.DataFrame, id_col: str = "rid", addr_col: str = "addr_raw") -> pl.DataFrame:
    """(id, part) rows; parts are lowercased and stripped. Hash them if memory is tight."""
    return (
        df.select(id_col, pl.col(addr_col).str.to_lowercase().str.split(",").alias("part"))
        .explode("part")
        .with_columns(pl.col("part").str.strip_chars())
        .filter(pl.col("part").is_not_null() & (pl.col("part") != ""))
    )


def learn_part_map(parts: pl.DataFrame, labels: pl.DataFrame, id_col: str = "rid",
                   min_count: int = 20, min_purity: float = 0.97) -> pl.DataFrame:
    """parts: (id, part); labels: (id, state). Returns (part, state, tot, purity)."""
    lab = parts.join(labels, on=id_col)
    cnt = lab.group_by(["part", "state"]).len()
    tot = cnt.group_by("part").agg(pl.col("len").sum().alias("tot"))
    best = (
        cnt.join(tot, on="part")
        .with_columns((pl.col("len") / pl.col("tot")).alias("purity"))
        .sort(["len", "state"], descending=[True, False])      # deterministic tie-break
        .unique("part", keep="first")
    )
    return best.filter((pl.col("tot") >= min_count) & (pl.col("purity") >= min_purity)).select(
        "part", "state", "tot", "purity"
    )


def assign_states(parts: pl.DataFrame, part_map: pl.DataFrame, id_col: str = "rid") -> pl.DataFrame:
    """Majority vote over a record's mapped parts -> (id, state)."""
    return (
        parts.join(part_map.select("part", "state"), on="part")
        .group_by([id_col, "state"])
        .len()
        .sort(["len", "state"], descending=[True, False])      # deterministic tie-break
        .unique(id_col, keep="first")
        .select(id_col, "state")
    )


def learn_france_maps(s1: pl.DataFrame, recs: pl.DataFrame, id_col: str = "rid",
                      addr_col: str = "addr_raw") -> pl.DataFrame:
    """Unsupervised two-pass region map for a country without labels (France)."""
    s1_lab = s1.select(id_col, pl.col(addr_col).map_elements(
        lambda a: s1_state(a, "France"), return_dtype=pl.Utf8).alias("state")).drop_nulls()
    p1 = explode_parts(s1, id_col, addr_col)
    m1 = learn_part_map(p1, s1_lab, id_col)
    pr = explode_parts(recs, id_col, addr_col)
    r_lab = assign_states(pr, m1, id_col)
    m2 = learn_part_map(pr, r_lab, id_col)
    return pl.concat([m1, m2]).sort(["tot", "state"], descending=[True, False]).unique("part", keep="first")
