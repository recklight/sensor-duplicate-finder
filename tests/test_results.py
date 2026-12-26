"""The numbers in the two READMEs against the tables in results/."""

import re
from pathlib import Path

import pandas as pd
import pytest

from sensor_duplicate_finder.datasets import COMPARISONS

ROOT = Path(__file__).resolve().parents[1]
FRONT = (ROOT / "README.md").read_text(encoding="utf-8")
DETAILS = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
SCAN = pd.read_csv(ROOT / "results" / "public_scan.csv").set_index("search")
COPIES = pd.read_csv(ROOT / "results" / "public_copies.csv")

ROWS = {
    "WISDM, phone": ["wisdm_phone"],
    "WISDM, watch": ["wisdm_watch"],
    "UMAFall, phone": ["umafall_phone"],
    "UMAFall, SensorTags": ["umafall_sensortag"],
    "HAPT": ["hapt"],
    "MHEALTH, 3 places": ["mhealth"],
    "WEDA-FALL": ["weda_fall"],
    "PAMAP2, hand": ["pamap2_hand"],
    "PAMAP2, chest": ["pamap2_chest"],
    "PAMAP2, ankle": ["pamap2_ankle"],
    "HHAR, Galaxy S3": ["hhar_s3"],
    "HHAR, Galaxy S3 mini": ["hhar_s3mini"],
    "HHAR, Galaxy S+": ["hhar_splus"],
    "HHAR, Nexus 4": ["hhar_nexus4_abcdef", "hhar_nexus4_abcghi", "hhar_nexus4_defghi"],
    "HHAR, Galaxy Gear": ["hhar_gear"],
    "HHAR, LG watch": ["hhar_lgwatch"],
}


def unusable_share(names):
    part, whole = SCAN.loc[names, ["starts_unusable", "starts"]].sum()
    if part == 0:
        return "0"
    return "<0.1%" if part / whole < 0.0005 else f"{part / whole:.1%}"


def order_share(names):
    ordered = SCAN.loc[names, "rows_in_time_order"]
    if ordered.isna().all():
        return "no stamps"
    share = ordered.sum() / SCAN.loc[names, "rows"].sum()
    if share == 1:
        return "100%"
    return ">99.9%" if share >= 0.9995 else f"{share:.1%}"


def test_every_search_is_in_the_table():
    assert sorted(n for names in ROWS.values() for n in names) == sorted(COMPARISONS)
    assert SCAN.index.tolist() == list(COMPARISONS)
    assert SCAN["min_rows"].tolist() == [c.min_rows for c in COMPARISONS.values()]
    assert f"in {len(SCAN)} searches" in FRONT


@pytest.mark.parametrize("name", ROWS)
def test_table_row(name):
    (line,) = re.findall(rf"^\| {re.escape(name)} \|(.*)\|$", DETAILS, re.M)
    recordings, people, rows, unusable, ordered, found = (c.strip() for c in line.split("|"))
    part = SCAN.loc[ROWS[name]]
    # each Nexus 4 recording is in two of the three searches, and each user in two
    times = 2 if len(part) == 3 else 1
    assert int(recordings.replace(",", "")) * times == part["recordings"].sum()
    assert int(people) * times == part["people"].sum()
    assert {int(rows)} == set(part["min_rows"])
    assert unusable == unusable_share(ROWS[name])
    assert ordered == order_share(ROWS[name])
    assert int(found) == part["found"].sum()


def test_all_planted_copies_were_found():
    assert (SCAN["planted"] == 10).all() and (SCAN["planted_found"] == 10).all()
    assert f"{SCAN['planted_found'].sum()} of {SCAN['planted'].sum()} planted copies" in DETAILS


def test_only_two_people_of_wisdm_have_a_moment_stored_twice():
    assert set(COPIES["verdict"]) == {"same moment"}
    assert (COPIES["person_a"] == COPIES["person_b"]).all()
    assert (SCAN[["found", "unclear", "still"]] == 0).all(axis=None)
    rows = COPIES.groupby(["search", "person_a"])["rows"].sum().to_dict()
    assert set(rows) == {("wisdm_phone", 1629), ("wisdm_watch", 1629), ("wisdm_watch", 1649)}
    for n in rows.values():
        assert f"{n:,} rows" in DETAILS
    assert SCAN["same_moment_rows"].sum() == sum(rows.values())
    last = COPIES[COPIES["person_a"] == 1649].iloc[0]
    assert (last["label_a"], last["label_b"]) == ("M", "O")  # kicking and catching


def test_only_the_lg_watch_has_recordings_too_short_to_compare():
    short = SCAN["recordings"] - SCAN["recordings_long_enough"]
    assert short[short > 0].to_dict() == {"hhar_lgwatch": 3}
    assert "Three of the 18 LG watch recordings hold a single row, so only 15 were" in DETAILS


def test_the_weak_zeros_are_named_on_both_pages():
    fraction = {}
    for name, names in ROWS.items():
        if order_share(names) != "no stamps":
            fraction[name] = (
                SCAN.loc[names, "rows_in_time_order"].sum() / SCAN.loc[names, "rows"].sum()
            )
    weak = {name for name, part in fraction.items() if part < 0.98}
    assert weak == {"HHAR, Nexus 4", "HHAR, LG watch", "HHAR, Galaxy Gear"}
    sentence = "only {:.0%} of the Nexus 4 rows, {:.0%} of the LG watch rows and {:.0%} of the "
    sentence += "Galaxy Gear rows are in "
    sentence = sentence.format(
        *(fraction[f"HHAR, {m}"] for m in ("Nexus 4", "LG watch", "Galaxy Gear"))
    )
    assert sentence in FRONT and sentence in DETAILS


def test_largest_share_that_cannot_start_a_copy():
    largest = (SCAN["starts_unusable"] / SCAN["starts"]).max()
    assert f"in the public data up to {largest:.1%}" in FRONT
    example = re.search(r"start a copy: .* places \((.*?)\)", FRONT)[1]
    assert f"In the example that is {example} of the places" in FRONT
