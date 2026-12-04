"""Hazard prior: fragility coefficients against the papers' stated values, depth rules, IDW, state probabilities."""

import numpy as np
import pytest

from src.planner import hazard as Z


def test_lahcene_coefficients_match_the_paper():
    # Table E2 (2018 Sulawesi-Palu), recorded values
    assert Z.LAHCENE_PALU_SIM["theta0"] == (2.37, -0.79, -2.20) and Z.LAHCENE_PALU_SIM["theta1"] == 0.91
    assert Z.LAHCENE_PALU_OBS["theta0"] == (2.33, -0.71, -2.09) and Z.LAHCENE_PALU_OBS["theta1"] == 0.57
    # Sect. 5.2: at 1.5 m, P(>= ds1), P(>= ds2), P(>= ds3) are "around 90 %, 40 % and 15 %" (observed and simulated)
    for coef in (Z.LAHCENE_PALU_SIM, Z.LAHCENE_PALU_OBS):
        p = Z.lahcene_exceedance(np.array([1.5]), coef)[0]
        assert p == pytest.approx([0.90, 0.40, 0.15], abs=0.05)
    # the paper states values at 1.5 m only; at 0.5 and 3 m check ordering and growth with depth
    p = Z.lahcene_exceedance(np.array([0.5, 1.5, 3.0]))
    assert (p[:, 0] >= p[:, 1]).all() and (p[:, 1] >= p[:, 2]).all() and (np.diff(p, axis=0) > 0).all()


def test_mas_field_survey_curve_matches_the_paper():
    assert (Z.MAS_FS["mean"], Z.MAS_FS["sd"], Z.MAS_FS["form"]) == (0.318, 0.748, "lognormal")
    # p. 15: "at 2-m inundation depth ... a 0.69 rate of damage can be expected ... in Palu City"
    assert Z.mas_damaged(np.array([2.0]))[0] == pytest.approx(0.69, abs=0.005)
    assert Z.mas_damaged(np.array([0.0]))[0] == 0.0


def test_state_probabilities_sum_to_one_and_zero_depth_is_undamaged():
    d = np.array([0.0, 0.3, 1.5, 4.0])
    for curve in ("lahcene", "mas"):
        p = Z.state_probs(d, curve)
        np.testing.assert_allclose(p.sum(1), 1.0)
        assert (p >= 0).all() and p[0, 0] == 1.0
    assert (Z.state_probs(d, "mas")[:, 1] == 0).all()


def test_depth_rules():
    H, L, d = np.array([4.0, 4.0, 4.0, np.nan]), np.array([400.0] * 4), np.array([0.0, 200.0, 500.0, 0.0])
    np.testing.assert_allclose(Z.flow_depth(H, L, d, "A"), [4.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(Z.flow_depth(H, L, d, "B"), [4.0, 4.0, 0.0, 0.0])
    np.testing.assert_allclose(Z.flow_depth(H, L, d, "A", factor=2.0), [4.0, 3.0, 1.5, 0.0])


def test_idw_nearest_within_radius():
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [10_000.0, 0.0]])
    vals = np.array([2.0, 4.0, 100.0])
    q = np.array([[50.0, 0.0], [20_000.0, 0.0]])
    out = Z.idw(pts, vals, q, k=3, radius=5000)
    assert out[0] == pytest.approx(3.0) and np.isnan(out[1])
    assert np.isnan(Z.idw(pts, np.full(3, np.nan), q)[0])


def test_auc():
    assert Z.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])) == 1.0
