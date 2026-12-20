"""Compute the coordinates of the Citi Bike stations in New York from the trip records.

    python stations.py

Reads every month in WORK/trips-all (extract_all.py), which should hold November 2023 to September 2026.
Writes OUT/stations.csv with the columns station (name), lat, lon and classic_trips.

The position of a station is the median start position of the classic bicycle trips from it, because a classic bicycle
is docked at the station. The median is taken within each month and then over the months. A station whose position
lies outside a box around New York City is dropped; the records hold a few test stations elsewhere.
"""
import pandas as pd

import repeats
from config import OUT, WORK

SRC = WORK / "trips-all"
LAT, LON = (40.47, 40.93), (-74.27, -73.68)   # a box around New York City


def main():
    parts = []
    for f in sorted(SRC.glob("*.pkl")):
        d = repeats.drop_extract(pd.read_pickle(f), f)
        c = d[~d.ebike]
        g = c.groupby(c.s0.astype(str), observed=True)[["la0", "lo0"]].median()
        g["n"] = c.groupby(c.s0.astype(str), observed=True).size()
        parts.append(g)
        print(f"  {f.stem}: {len(g)} stations", flush=True)
    a = pd.concat(parts)
    g = a.groupby(level=0)
    xy = pd.DataFrame({"lat": g.la0.median(), "lon": g.lo0.median(), "classic_trips": g.n.sum()})
    xy.index.name = "station"
    inside = xy.lat.between(*LAT) & xy.lon.between(*LON)
    print(f"{len(xy):,} stations; dropped outside New York City: {', '.join(xy.index[~inside]) or 'none'}")
    xy[inside].to_csv(OUT / "stations.csv")


if __name__ == "__main__":
    main()
