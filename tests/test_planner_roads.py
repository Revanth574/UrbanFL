"""Road network arrays: speeds (tag vs class), fastest parallel edge, damage flags, closures, travel matrix."""

import numpy as np
import pytest

from src.planner import roads as R


def _net():
    # nodes on a line every 1 km: 0 - 1 - 2, plus a slow direct edge 0 - 2 (residential, 30 km/h)
    xy = np.array([[0, 0], [1000, 0], [2000, 0]], float)
    u = [0, 1, 1, 2, 0, 2, 0]
    v = [1, 0, 2, 1, 2, 0, 1]
    length = [1000, 1000, 1000, 1000, 2000, 2000, 1000]
    hw = ["primary", "primary", "primary", "primary", "residential", "residential", "residential"]
    ms = [None, None, "60", None, None, None, None]             # one tagged edge; a slower parallel 0->1
    return R.from_edges(xy, u, v, length, hw, ms, "ID")


def test_speeds_from_tags_or_class_and_fastest_parallel_edge():
    net = _net()
    assert len(net.u) == 6                                      # the slower parallel 0->1 edge is dropped
    s = {(a, b): sp for a, b, sp in zip(net.u, net.v, net.speed_kph)}
    assert s[(0, 1)] == 50 and s[(1, 2)] == 60 and s[(0, 2)] == 30
    assert R.parse_maxspeed("30 mph") == pytest.approx(48.28032) and R.parse_maxspeed(["50", "40"]) == 40
    assert R.parse_maxspeed("signals") is None and R.class_of("['living_street', 'residential']") == "living_street"


def test_travel_matrix_and_closures():
    net = _net()
    m = R.edge_minutes(net, speed_factor=1.0, impair_factor=1.0)
    tt = R.travel_matrix(net, m, [0, 2, 0])
    assert tt[0, 1] == pytest.approx(1.2 + 1.0)                 # 1 km at 50 + 1 km at 60 < 2 km at 30 (4 min)
    np.testing.assert_allclose(tt[0], tt[2])                    # places sharing a node
    half = R.travel_matrix(net, R.edge_minutes(net, 0.5, 1.0), [0, 2])
    assert half[0, 1] == pytest.approx(2 * tt[0, 1])
    closed = np.isin(np.arange(len(net.u)), [i for i, (a, b) in enumerate(zip(net.u, net.v)) if 2 in (a, b)])
    cut = R.travel_matrix(net, R.edge_minutes(net, 1.0, 1.0, closed=closed), [0, 2])
    assert cut[0, 1] == np.inf and cut[1, 1] == 0


def test_damage_flags_impair_and_close_by_distance():
    net = _net()
    b_xy = np.array([[1500, 10], [500, 300]], float)            # near edge 1-2 midpoint; 300 m from edge 0-1
    p_md, p_de = np.array([0.9, 0.9]), np.array([0.2, 0.9])
    imp, clo = R.damage_flags(net, b_xy, p_md, p_de, impair_radius_m=50, closure_radius_m=20)
    pairs = list(zip(net.u, net.v))
    assert imp[pairs.index((1, 2))] and not clo[pairs.index((1, 2))]
    assert not imp[pairs.index((0, 1))] and not clo.any()
    imp2, clo2 = R.damage_flags(net, b_xy, p_md, p_de, impair_radius_m=50, closure_radius_m=400)
    assert clo2[pairs.index((0, 1))] and not imp2[pairs.index((0, 1))]    # closed wins over impaired
    node, dist = R.nearest_nodes(net, np.array([[900, 5]]))
    assert node[0] == 1 and dist[0] == pytest.approx(np.hypot(100, 5))
