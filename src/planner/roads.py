"""
Road travel times for the planner: a directed road graph (osmnx-style networkx MultiDiGraph with edge "length" in
metres and "speed_kph") -> the dense minutes matrix tt over places (zones, then hospitals, then bases) that
src/planner/dispatch.py consumes.

  minutes(edge) = length / (speed_kph * speed_factor) * 60 * (impair_factor if the edge is impaired else 1)
  closed edges are removed (their places may become unreachable: tt = inf, which zone_priority and execute handle)

speed_kph is data (OSM maxspeed, imputed per highway type by osmnx); speed_factor and impair_factor are labelled
assumptions (src/planner/assumptions.py). Which edges are impaired or closed comes from the hazard / damage layer of
the plan being evaluated (e.g. near damaged buildings, or inside the Harvey inundation polygons where mapped).
"""

from __future__ import annotations

import networkx as nx
import numpy as np


def edge_minutes(G: nx.MultiDiGraph, speed_factor: float = 1.0, impair_factor: float = 1.0,
                 impaired: set | None = None, closed: set | None = None) -> nx.DiGraph:
    """Simple DiGraph with the fastest parallel edge's 'minutes'. Edge keys in impaired / closed are (u, v, k)."""
    impaired, closed = impaired or set(), closed or set()
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes)
    for u, v, k, d in G.edges(keys=True, data=True):
        if (u, v, k) in closed:
            continue
        speed = float(d["speed_kph"]) * speed_factor
        if not speed > 0:
            raise ValueError(f"edge {(u, v, k)} has non-positive speed {d['speed_kph']}")
        m = float(d["length"]) / 1000.0 / speed * 60.0 * (impair_factor if (u, v, k) in impaired else 1.0)
        if not H.has_edge(u, v) or m < H[u][v]["minutes"]:
            H.add_edge(u, v, minutes=m)
    return H


def travel_time_matrix(H: nx.DiGraph, place_nodes: list) -> np.ndarray:
    """(P, P) minutes between places (each a graph node); inf where no path exists. One Dijkstra per place."""
    cols: dict = {}                                  # several places may share a node (e.g. a zone and a hospital)
    for j, n in enumerate(place_nodes):
        cols.setdefault(n, []).append(j)
    tt = np.full((len(place_nodes), len(place_nodes)), np.inf)
    for src, rows in cols.items():
        dist = nx.single_source_dijkstra_path_length(H, src, weight="minutes")
        for node, d in dist.items():
            for j in cols.get(node, ()):
                tt[rows, j] = d
    return tt
