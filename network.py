"""Distances between bike-share stations on the street network of OpenStreetMap.

The network comes from the roads layer of Geofabrik's free shapefiles (gis_osm_roads_free_1), one zip per state or
region, in the folder OSM (config.py). Each system's network is the part of its extracts that falls inside a box
around the system's stations. Every class of road and path enters except motorways and their links and bridleways.
Footways, pedestrian areas and steps are kept: the free shapefiles do not say whether bicycles may use them, and some
bridges are reached only by them, such as the footbridge to Randall's Island from Manhattan and the path of the
Robert F. Kennedy Bridge from Queens. Two road segments join where they
share a vertex, which in OpenStreetMap means a shared node, so a bridge does not join the street below it.

The distance between two stations is the length of the shortest path between the network nodes nearest to them, with
the direction of travel ignored. The free shapefiles record one-way streets for cars but not the contraflow lanes and
exceptions for bicycles, and footways, which include many mapped sidewalks, carry no one-way tag. Setting the
environment variable FINDINGS_ONEWAY=1 rides each one-way road in its legal direction only, as a check.

Each station is snapped to the nearest node of the largest strongly connected part of the network that lies at street
level, on a segment that is neither a bridge nor a tunnel; a station beside a ramp or a viaduct would otherwise join the
network far from where riders enter it. The distance of
the snap at each end is added to the path, as a straight line. A station more than MAX_SNAP_M from that part, such as
one on Governors Island, which no bridge reaches, gets no distance, and neither does a pair with no path within 30 km.
Its trips then fall outside every distance band. The shortest paths are cached per system in WORK, so a
later run computes only the pairs it has not seen.

    network.km(system, la0, lo0, la1, lo1)   distances in km for arrays of start and end coordinates
"""
import hashlib
import io
import os
import pickle
import time
import zipfile

import numpy as np
import shapefile
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from config import FAST_KMH, OSM, WORK, STORES

ONEWAY = os.environ.get("FINDINGS_ONEWAY", "0") == "1"
# FINDINGS_DISTANCE=straight replaces the street distance by the straight-line distance, as in the first version of the
# paper, for comparison
STRAIGHT = os.environ.get("FINDINGS_DISTANCE", "street") == "straight"

# The extracts and the box (south, north, west, east) of each system. The boxes hold every station of the trip records.
SYSTEMS = {
    "New York": (["new-york", "new-jersey"], (40.50, 40.95, -74.30, -73.65)),
    "Jersey City": (["new-jersey", "new-york"], (40.50, 40.95, -74.30, -73.65)),
    "Washington": (["district-of-columbia", "maryland", "virginia"], (38.70, 39.20, -77.45, -76.80)),
    "Boston": (["massachusetts"], (42.15, 42.60, -71.30, -70.80)),   # east to Salem
    "San Francisco": (["norcal"], (37.15, 38.00, -122.60, -121.70)),
}
EXCLUDED = {"motorway", "motorway_link", "bridleway"}
MAX_SNAP_M = 250.0    # a station farther than this from the connected network gets no distance
LIMIT_M = 30000.0     # no path is sought beyond this length
# a short statement of the rules of the network; change it whenever a rule in this file changes, so that the tag
# below changes too and no store built under the old rules is reused
RULES = "nearest node at street level"


def _tag():
    """A tag of every setting that changes the distances: the one-way rule, the classes left out, the systems and their
    boxes, RULES, the snap limit, the path limit, and the name, size and time of each extract. The programs that
    keep stores of routes put it in their file names, so a change of any of these never reuses a stale store. A
    missing extract stops the program, since no distance can be computed without it."""
    if STRAIGHT:
        return "straight"
    files = sorted({r for regions, _ in SYSTEMS.values() for r in regions})
    paths = {f: OSM / f"{f}-latest-free.shp.zip" for f in files}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("OpenStreetMap extracts not found (see README.md, FINDINGS_OSM): " + ", ".join(missing))
    stamp = [(f, p.stat().st_size, int(p.stat().st_mtime)) for f, p in paths.items()]
    key = repr((ONEWAY, sorted(EXCLUDED), sorted(SYSTEMS.items()), MAX_SNAP_M, LIMIT_M, RULES, stamp))
    return f"{'oneway' if ONEWAY else 'twoway'}-{hashlib.sha1(key.encode()).hexdigest()[:10]}"


TAG = _tag()


def store(name):
    """The file of a store of routes, named for the settings of the network, the reading of trips and the speed of a
    fast trip."""
    return WORK / f"{name}-{TAG}-{STORES}-fast{FAST_KMH:g}.pkl"
EARTH_M = 6371008.8


def _metres(la0, lo0, la1, lo1):
    p = np.pi / 180
    a = (np.sin((la1 - la0) * p / 2) ** 2
         + np.cos(la0 * p) * np.cos(la1 * p) * np.sin((lo1 - lo0) * p / 2) ** 2)
    return 2 * EARTH_M * np.arcsin(np.sqrt(a))


def _roads(region, box):
    """The road segments of one extract inside the box: lists of (lat, lon) vertices, their one-way codes and whether
    they lie at street level (neither a bridge nor a tunnel)."""
    s, n, w, e = box
    z = zipfile.ZipFile(OSM / f"{region}-latest-free.shp.zip")
    part = {x: io.BytesIO(z.read(f"gis_osm_roads_free_1.{x}")) for x in ("shp", "shx", "dbf")}
    r = shapefile.Reader(**part)
    names = [f[0] for f in r.fields[1:]]
    i_class, i_oneway = names.index("fclass"), names.index("oneway")
    i_bridge, i_tunnel = names.index("bridge"), names.index("tunnel")
    for sr in r.iterShapeRecords():
        x0, y0, x1, y1 = sr.shape.bbox
        if x1 < w or x0 > e or y1 < s or y0 > n:
            continue
        fclass = sr.record[i_class]
        if fclass in EXCLUDED:
            continue
        ground = sr.record[i_bridge] != "T" and sr.record[i_tunnel] != "T"
        yield [(y, x) for x, y in sr.shape.points], sr.record[i_oneway], ground


class Network:
    """The street network of one system, its largest strongly connected part and a cache of shortest paths."""

    def __init__(self, system):
        regions, box = SYSTEMS[system]
        index, rows, cols, lens, ground = {}, [], [], [], set()

        def node(v):
            k = (round(v[0], 7), round(v[1], 7))
            if k not in index:
                index[k] = len(index)
            return index[k]

        for region in regions:
            for pts, oneway, level in _roads(region, box):
                ids = [node(v) for v in pts]
                if level:
                    ground.update(ids)
                la = np.array([v[0] for v in pts])
                lo = np.array([v[1] for v in pts])
                m = _metres(la[:-1], lo[:-1], la[1:], lo[1:])
                a, b = np.array(ids[:-1]), np.array(ids[1:])
                forward = (not ONEWAY) or oneway in ("B", "F", "")
                backward = (not ONEWAY) or oneway in ("B", "T", "")
                if forward:
                    rows += list(a); cols += list(b); lens += list(m)
                if backward:
                    rows += list(b); cols += list(a); lens += list(m)
        coords = np.array(list(index.keys()))
        g = _min_duplicates(np.array(rows), np.array(cols), np.array(lens), len(index))
        n, label = connected_components(g, directed=True, connection="strong")
        big = np.bincount(label).argmax()
        keep = np.flatnonzero(label == big)
        self.share_kept = len(keep) / len(index)
        self.graph = g[keep][:, keep].tocsr()
        self.coords = coords[keep]
        lat0 = np.deg2rad(self.coords[:, 0].mean())
        self._scale = np.array([1.0, np.cos(lat0)])
        # stations snap only to nodes at street level; self._snap maps a point of the tree to its node in the graph
        at_ground = np.isin(keep, np.fromiter(ground, dtype=np.int64))
        self._snap = np.flatnonzero(at_ground)
        self.tree = cKDTree(self.coords[self._snap] * self._scale)
        self.system = system
        self.cache_path = WORK / f"network-{system.replace(' ', '-').lower()}-{'oneway' if ONEWAY else 'twoway'}.pkl"
        # the cache holds node indices, so it is valid only for the same graph; a fingerprint of the graph guards it
        self.fingerprint = (self.graph.shape[0], self.graph.nnz, round(float(self.graph.data.sum()), 3))
        self.cache = {}
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "rb") as f:
                    saved = pickle.load(f)
                if isinstance(saved, dict) and saved.get("fingerprint") == self.fingerprint:
                    self.cache = saved["paths"]
            except (EOFError, pickle.UnpicklingError):
                pass   # a damaged cache is rebuilt; the distances do not depend on it

    def snap(self, la, lo):
        """The nearest node of each point and the distance to it in metres."""
        _, j = self.tree.query(np.c_[la, lo] * self._scale)
        i = self._snap[j]
        return i, _metres(la, lo, self.coords[i, 0], self.coords[i, 1])

    def path_m(self, src, dst):
        """Shortest-path lengths in metres between arrays of node indices, from the cache or computed."""
        pairs = list(zip(src.tolist(), dst.tolist()))
        missing = [(s, d) for s, d in pairs if (s, d) not in self.cache]
        need = sorted({s for s, _ in missing})
        if need:
            targets = np.array(sorted({d for _, d in missing}))
            for k in range(0, len(need), 64):
                batch = need[k:k + 64]
                dist = dijkstra(self.graph, directed=True, indices=batch, limit=LIMIT_M)[:, targets]
                for row, s in enumerate(batch):
                    for t, d in zip(targets.tolist(), dist[row].tolist()):
                        self.cache[(s, t)] = d
            # write to a temporary file and rename it, so that a reader never sees a half-written cache
            # the cache only saves time, so a failure to save it (on Windows another process may hold the file for a
            # moment) is retried and then ignored
            tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"fingerprint": self.fingerprint, "paths": self.cache}, f)
            for attempt in range(5):
                try:
                    os.replace(tmp, self.cache_path)
                    break
                except PermissionError:
                    time.sleep(1 + attempt)
            else:
                tmp.unlink(missing_ok=True)
        return np.array([self.cache[p] for p in pairs])


def _min_duplicates(r, c, d, n):
    """The graph as a sparse matrix, keeping the shorter of two parallel edges between the same pair of nodes. A road
    that appears in two overlapping extracts gives two such edges. The matrix must be built from unique pairs, because
    building it from repeated pairs would add their lengths. Loops from a node to itself are dropped."""
    keep = r != c
    r, c, d = r[keep], c[keep], d[keep]
    order = np.lexsort((d, c, r))
    r, c, d = r[order], c[order], d[order]
    first = np.r_[True, (r[1:] != r[:-1]) | (c[1:] != c[:-1])]
    return csr_matrix((d[first], (r[first], c[first])), shape=(n, n))


_networks = {}


def get(system):
    if system not in _networks:
        _networks[system] = Network(system)
    return _networks[system]


def km(system, la0, lo0, la1, lo1):
    """Street distances in km between start and end coordinates; NaN where a coordinate is missing."""
    la0, lo0, la1, lo1 = (np.asarray(x, dtype=float) for x in (la0, lo0, la1, lo1))
    out = np.full(len(la0), np.nan)
    ok = np.isfinite(la0) & np.isfinite(lo0) & np.isfinite(la1) & np.isfinite(lo1)
    if not ok.any():
        return out
    if STRAIGHT:
        out[ok] = _metres(la0[ok], lo0[ok], la1[ok], lo1[ok]) / 1000
        return out
    net = get(system)
    s, ds = net.snap(la0[ok], lo0[ok])
    t, dt = net.snap(la1[ok], lo1[ok])
    key = s.astype(np.int64) * net.graph.shape[0] + t
    uniq, back = np.unique(key, return_inverse=True)
    m = net.path_m(uniq // net.graph.shape[0], uniq % net.graph.shape[0])
    d = (m[back] + ds + dt) / 1000
    # no path within the limit, or a station that lies far from the connected network (such as on Governors Island,
    # which has no bridge): no distance
    d[~np.isfinite(d) | (ds > MAX_SNAP_M) | (dt > MAX_SNAP_M)] = np.nan
    out[ok] = d
    return out
