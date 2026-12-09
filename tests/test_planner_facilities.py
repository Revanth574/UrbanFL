"""Hospital cleaning rule: former facilities dropped, same-name duplicates merged, beds tag or default."""

import numpy as np

from src.planner.facilities import available_beds, clean_osm


def test_cleaning_rule():
    names = ["RSUD Undata", "Ex. RSU. Undata", "Rumah Sakit Bhayangkara", "Rumah Sakit  Bhayangkara", None,
             "Puskesmas X", "Fire Station", "RS Y"]
    xy = np.array([[0, 0], [10, 0], [1000, 0], [1200, 0], [5000, 0], [9000, 0], [100, 100], [7000, 0]], float)
    beds = [None, None, "120", None, None, "abc", None, "abc"]
    is_h = np.array([True, True, True, True, True, True, False, True])
    h = clean_osm(names, xy, beds, is_h, beds_default=50)
    # rule of 2026-12-09: "Puskesmas X" is primary care and dropped (it was kept before)
    assert {k: v for k, v in h.cleaning.items() if not isinstance(v, list)} == {
        "features": 8, "not_hospital": 1, "former": 1, "primary_care": 1, "merged_duplicates": 1, "kept": 4,
        "unnamed_kept": 1}
    assert h.name == ["RSUD Undata", "Rumah Sakit Bhayangkara", None, "RS Y"]
    np.testing.assert_array_equal(h.beds, [50, 120, 50, 50])
    assert h.beds_source[1] == "osm beds tag" and h.beds_source[0].startswith("assumption")
    np.testing.assert_array_equal(available_beds(h, 0.1), [5, 12, 5, 5])
    np.testing.assert_array_equal(available_beds(h, 0.001), [1, 1, 1, 1])     # at least one bed


def test_same_name_far_apart_is_not_merged():
    h = clean_osm(["RS A", "RS A"], np.array([[0, 0], [5000, 0]], float), [None, None], np.array([True, True]), 50)
    assert h.cleaning["merged_duplicates"] == 0 and len(h.name) == 2


def test_primary_care_names_are_dropped_and_unnamed_features_flagged():
    """Data fix of 2026-12-09: names starting with Puskesmas or Klinik are primary care, not hospitals."""
    names = ["Puskesmas Birobuli", "klinik Sehat", "RS Klinik Utama", None, "RSUD Undata"]
    xy = np.array([[0, 0], [1000, 0], [2000, 0], [3000, 0], [4000, 0]], float)
    h = clean_osm(names, xy, [None] * 5, np.ones(5, bool), 50,
                  ids=["node/1", "node/2", "way/3", "way/1031524797", "way/5"])
    assert h.name == ["RS Klinik Utama", None, "RSUD Undata"]          # only a name STARTING with the word drops
    assert h.cleaning["primary_care"] == 2
    assert [d["osm"] for d in h.cleaning["primary_care_dropped"]] == ["node/1", "node/2"]
    assert h.cleaning["flagged_unnamed_kept"][0]["osm"] == "way/1031524797"
