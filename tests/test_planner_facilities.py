"""Hospital cleaning rule: former facilities dropped, same-name duplicates merged, beds tag or default."""

import numpy as np

from src.planner.facilities import available_beds, clean_osm


def test_cleaning_rule():
    names = ["RSUD Undata", "Ex. RSU. Undata", "Rumah Sakit Bhayangkara", "Rumah Sakit  Bhayangkara", None,
             "Puskesmas X", "Fire Station"]
    xy = np.array([[0, 0], [10, 0], [1000, 0], [1200, 0], [5000, 0], [9000, 0], [100, 100]], float)
    beds = [None, None, "120", None, None, "abc", None]
    is_h = np.array([True, True, True, True, True, True, False])
    h = clean_osm(names, xy, beds, is_h, beds_default=50)
    assert h.cleaning == {"features": 7, "not_hospital": 1, "former": 1, "merged_duplicates": 1, "kept": 4,
                          "unnamed_kept": 1}
    assert h.name == ["RSUD Undata", "Rumah Sakit Bhayangkara", None, "Puskesmas X"]
    np.testing.assert_array_equal(h.beds, [50, 120, 50, 50])
    assert h.beds_source[1] == "osm beds tag" and h.beds_source[0].startswith("assumption")
    np.testing.assert_array_equal(available_beds(h, 0.1), [5, 12, 5, 5])
    np.testing.assert_array_equal(available_beds(h, 0.001), [1, 1, 1, 1])     # at least one bed


def test_same_name_far_apart_is_not_merged():
    h = clean_osm(["RS A", "RS A"], np.array([[0, 0], [5000, 0]], float), [None, None], np.array([True, True]), 50)
    assert h.cleaning["merged_duplicates"] == 0 and len(h.name) == 2
