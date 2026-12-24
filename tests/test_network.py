"""The street distance on a small made-up map."""
import io
import zipfile

import numpy as np
import pytest
import shapefile

import network
from config import OSM

LAT, LNG, STEP = 42.30, -71.10, 0.01


def point(x, y):
    return (LNG + x * STEP, LAT + y * STEP)


def test_shortest_path_on_a_small_map():
    """The streets run from A one step north, two steps east and one step south to B. A motorway joins A to B
    directly, but bicycles may not use it. The long way round must be the answer, both ways although one street is one
    way. A bridge passes nearer to A than any street, and no station may join the network there."""
    roads = [([point(0, 0), point(0, 1)], "residential", "F", "F"),
             ([point(0, 1), point(1, 1), point(2, 1)], "cycleway", "B", "F"),
             ([point(2, 1), point(2, 0)], "steps", "B", "F"),
             ([point(0, 0), point(2, 0)], "motorway", "B", "F"),
             ([point(0, 1), point(0.05, 0.02), point(1, 1)], "primary", "B", "T")]
    parts = {x: io.BytesIO() for x in ("shp", "shx", "dbf")}
    w = shapefile.Writer(**parts, shapeType=shapefile.POLYLINE)
    for name in ("fclass", "oneway", "bridge", "tunnel"):
        w.field(name, "C")
    for points, fclass, oneway, bridge in roads:
        w.line([points])
        w.record(fclass, oneway, bridge, "F")
    w.close()
    with zipfile.ZipFile(OSM / "massachusetts-latest-free.shp.zip", "w") as z:
        for x, b in parts.items():
            z.writestr(f"gis_osm_roads_free_1.{x}", b.getvalue())
    net = network.Network("Boston")
    # station A stands 0.04 of a step east of the corner, nearer to the bridge than to the corner
    ax, ay = point(0.04, 0.0)
    bx, by = point(2, 0)
    s, ds = net.snap(np.array([ay, by]), np.array([ax, bx]))
    a, b = net.coords[s]
    assert a == pytest.approx((LAT, LNG)) and b == pytest.approx((LAT, LNG + 2 * STEP))
    north = np.deg2rad(STEP) * network.EARTH_M
    east = north * np.cos(np.deg2rad(LAT + STEP))
    assert ds[0] == pytest.approx(0.04 * north * np.cos(np.deg2rad(LAT)), rel=1e-4)
    there, back = net.path_m(np.array([s[0], s[1]]), np.array([s[1], s[0]]))
    assert there == pytest.approx(2 * north + 2 * east, rel=1e-4)
    assert back == pytest.approx(there)
