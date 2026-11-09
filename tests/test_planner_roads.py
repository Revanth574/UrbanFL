"""Road travel times on a small synthetic graph: minutes, parallel edges, impairment, closures, shared nodes."""

import networkx as nx
import numpy as np
import pytest

from src.planner.roads import edge_minutes, travel_time_matrix


def _graph():
    G = nx.MultiDiGraph()
    for u, v, length, speed in [(1, 2, 1000, 60), (2, 3, 2000, 60), (1, 3, 6000, 60)]:
        G.add_edge(u, v, length=length, speed_kph=speed)
        G.add_edge(v, u, length=length, speed_kph=speed)
    G.add_edge(1, 2, length=1000, speed_kph=30)        # slower parallel edge: ignored
    return G


def test_minutes_and_shortest_paths():
    tt = travel_time_matrix(edge_minutes(_graph()), [1, 2, 3])
    np.testing.assert_allclose(tt, [[0, 1, 3], [1, 0, 2], [3, 2, 0]])
    tt2 = travel_time_matrix(edge_minutes(_graph(), speed_factor=0.5), [1, 3])
    np.testing.assert_allclose(tt2, [[0, 6], [6, 0]])


def test_impairment_reroutes_and_closure_disconnects():
    G = _graph()
    k = next(iter(G[2][3]))
    tt = travel_time_matrix(edge_minutes(G, impair_factor=3.0, impaired={(2, 3, k)}), [1, 3])
    assert tt[0, 1] == pytest.approx(6)                # 1 + 2*3 = 7 > direct 6
    closed = {(u, v, kk) for u, v, kk in G.edges(keys=True) if 3 in (u, v)}
    tt = travel_time_matrix(edge_minutes(G, closed=closed), [1, 3])
    assert tt[0, 1] == np.inf and tt[1, 1] == 0


def test_places_sharing_a_node_get_identical_rows_and_columns():
    tt = travel_time_matrix(edge_minutes(_graph()), [1, 3, 1])
    np.testing.assert_allclose(tt[:, 0], tt[:, 2])
    np.testing.assert_allclose(tt[0], tt[2])
    assert tt[0, 1] == pytest.approx(3)
