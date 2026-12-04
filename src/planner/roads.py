"""
Road network for the planner, as arrays (fast enough for the sensitivity grid: scipy's compiled Dijkstra).

Graph: the drivable OSM network saved by the feasibility study (C:/data/external/osm/<event>_drive.graphml, in the
manifest), projected to the event's UTM zone. A pair of nodes keeps its fastest edge.

Edge speed (km/h): the OSM `maxspeed` tag where it parses to a number; otherwise the speed of the edge's road class
from a per-country table (CLASS_SPEEDS; status and source in CLASS_SPEED_SOURCES), times Assumptions.speed_factor.

Damage on the roads (from the damage the plan BELIEVES for planning, from the TRUE damage for execution):
  - impaired: an edge with a building within impair_radius_m of the edge's midpoint or either end whose
    P(major) + P(destroyed) >= 0.5 is slower by Assumptions.impair_factor;
  - closed: an edge with a building within closure_radius_m whose P(destroyed) >= 0.5 is removed (debris).
Places with no remaining path get inf travel time, which the planner and the simulator handle.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Free-flow speed by OSM highway class, km/h. Indonesia: the legal maxima of Permenhub PM 111/2015 by area type
# (residential 30, urban 50, inter-city 80, expressway 60-100), status "reported" (news reports of the regulation;
# the official text was not read). Used as free-flow speeds; Assumptions.speed_factor scales them.
CLASS_SPEEDS = {
    "ID": {"motorway": 80, "motorway_link": 80, "trunk": 50, "trunk_link": 50, "primary": 50, "primary_link": 50,
           "secondary": 50, "secondary_link": 50, "tertiary": 50, "tertiary_link": 50, "unclassified": 30,
           "residential": 30, "living_street": 30, "service": 30, "road": 30},
}
CLASS_SPEED_SOURCES = {
    "ID": {"status": "reported",
           "source": "Peraturan Menteri Perhubungan PM 111/2015 (speed limits by area type), as reported by Indonesian "
                     "news outlets (detik.com, viva.co.id, hukumonline.com); the official text was not read.",
           "mapping": "trunk/primary/secondary/tertiary = urban area (50); residential/living/unclassified/service = "
                      "residential area (30); motorway = inter-city (80). Within Palu city the trunk roads are urban."},
}
_NUM = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph)?\s*$")


def parse_maxspeed(value) -> float | None:
    """km/h from an OSM maxspeed value (number, 'NN mph', or a list of them: the lowest); None if unusable."""
    if value is None:
        return None
    vals = value if isinstance(value, (list, tuple)) else [value]
    out = []
    for v in vals:
        m = _NUM.match(str(v))
        if m:
            out.append(float(m.group(1)) * (1.609344 if m.group(2) else 1.0))
    return min(out) if out else None


def class_of(highway) -> str:
    """First listed class of an OSM highway tag (osmnx may store a list for merged edges)."""
    if isinstance(highway, (list, tuple)):
        return str(highway[0])
    s = str(highway)
    if s.startswith("["):                               # list serialised to text by graphml
        s = s.strip("[]").split(",")[0].strip().strip("'\"")
    return s


@dataclass
class Network:
    node_xy: np.ndarray       # (V, 2) metres
    u: np.ndarray             # (E,) edge tail
    v: np.ndarray             # (E,) edge head
    length_m: np.ndarray      # (E,)
    speed_kph: np.ndarray     # (E,) before speed_factor
    speed_from_tag: np.ndarray  # (E,) bool: OSM maxspeed used
    probe_xy: np.ndarray      # (E, 3, 2) midpoint and both ends of each edge, for the damage checks

    @property
    def n_nodes(self) -> int:
        return len(self.node_xy)


def from_edges(node_xy, u, v, length_m, highway, maxspeed, country: str) -> Network:
    """Build a Network from edge lists; per (u, v) keep the fastest edge."""
    table = CLASS_SPEEDS[country]
    speeds, tagged = [], []
    for hw, ms in zip(highway, maxspeed):
        s = parse_maxspeed(ms)
        tagged.append(s is not None)
        speeds.append(s if s is not None else table.get(class_of(hw), table["road"]))
    u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
    length_m, speeds, tagged = np.asarray(length_m, float), np.asarray(speeds, float), np.asarray(tagged)
    minutes = length_m / speeds
    best = {}
    for i in np.argsort(minutes, kind="stable"):
        best.setdefault((u[i], v[i]), i)
    keep = np.array(sorted(best.values()), dtype=np.int64)
    node_xy = np.asarray(node_xy, float)
    a, b = node_xy[u[keep]], node_xy[v[keep]]
    return Network(node_xy=node_xy, u=u[keep], v=v[keep], length_m=length_m[keep], speed_kph=speeds[keep],
                   speed_from_tag=tagged[keep], probe_xy=np.stack([(a + b) / 2, a, b], axis=1))


def load_graphml(path, crs: str, country: str) -> Network:
    import osmnx as ox
    G = ox.project_graph(ox.load_graphml(path), to_crs=crs)
    nodes = list(G.nodes)
    index = {n: i for i, n in enumerate(nodes)}
    xy = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]] for n in nodes])
    u, v, length, hw, ms = [], [], [], [], []
    for a, b, d in G.edges(data=True):
        u.append(index[a]), v.append(index[b]), length.append(float(d["length"]))
        hw.append(d.get("highway", "road")), ms.append(d.get("maxspeed"))
    return from_edges(xy, u, v, length, hw, ms, country)


def damage_flags(net: Network, building_xy: np.ndarray, p_major_destroyed: np.ndarray, p_destroyed: np.ndarray,
                 impair_radius_m: float, closure_radius_m: float, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(impaired, closed) per edge from the buildings near its midpoint or ends (see the module docstring)."""
    from scipy.spatial import cKDTree
    E = len(net.u)
    impaired, closed = np.zeros(E, bool), np.zeros(E, bool)
    md, de = building_xy[p_major_destroyed >= threshold], building_xy[p_destroyed >= threshold]
    probes = net.probe_xy.reshape(-1, 2)
    for pts, radius, out in ((md, impair_radius_m, impaired), (de, closure_radius_m, closed)):
        if len(pts) == 0 or radius <= 0:
            continue
        d, _ = cKDTree(pts).query(probes, k=1, distance_upper_bound=radius)
        out |= np.isfinite(d).reshape(E, 3).any(axis=1)
    return impaired & ~closed, closed


def edge_minutes(net: Network, speed_factor: float, impair_factor: float, impaired=None, closed=None) -> np.ndarray:
    """Minutes per edge; closed edges get inf."""
    m = net.length_m / 1000.0 / (net.speed_kph * speed_factor) * 60.0
    if impaired is not None:
        m = np.where(impaired, m * impair_factor, m)
    if closed is not None:
        m = np.where(closed, np.inf, m)
    return m


def travel_matrix(net: Network, minutes: np.ndarray, place_nodes) -> np.ndarray:
    """(P, P) shortest travel minutes between places (graph node indices); inf where no path exists."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    ok = np.isfinite(minutes)
    # strictly positive weights: a zero-length edge would vanish from the sparse matrix
    w = np.maximum(minutes[ok], 1e-9)
    G = csr_matrix((w, (net.u[ok], net.v[ok])), shape=(net.n_nodes, net.n_nodes))
    place_nodes = np.asarray(place_nodes, np.int64)
    uniq, inv = np.unique(place_nodes, return_inverse=True)
    d = dijkstra(G, directed=True, indices=uniq)              # (U, V)
    return d[inv][:, place_nodes]


def nearest_nodes(net: Network, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(node index, distance in metres) of the nearest graph node for each point."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(net.node_xy).query(np.asarray(xy, float), k=1)
    return i.astype(np.int64), d
