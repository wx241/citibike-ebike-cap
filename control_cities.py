"""Measure the change at 20 June in the gap between electric and classic trip times, in New York and in four control
systems, in 2024, 2025 and 2026, and the share of fast electric trips before and after.

    python control_cities.py > outputs/control-cities-results.txt

Reads the monthly trip files of April to September of each year from RAW (see README.md): Citi Bike in New York and in
Jersey City, Capital Bikeshare in Washington, Bluebikes in Boston and Bay Wheels in San Francisco.
Writes WORK/control-cities-routes-*.pkl, a store that holds for each system and year the routes with their change in the
gap, the shares of fast trips before and after and the count of trips behind them. A later run reuses the store and
reads no raw file again. Writes OUT/control-cities.csv and prints the results.

The program keeps members' trips on electric and classic bicycles that run between two different stations and last 1
to 90 minutes.

The design is the same for each system and each year of 2024, 2025 and 2026. It is centred on the Friday nearest 20 June
(21 June 2024, 20 June 2025, 19 June 2026), and week k counts whole weeks from that day. The period before is weeks -10
to -1, the period after is weeks 1 to 10, and week 0 is left out. A route is a pair of start and end stations with at
least MIN_TRIPS electric and MIN_TRIPS classic trips in each period. For each route, the change in the gap is (mean log
time of electric trips - mean log time of classic trips) after, minus the same before. The change for a distance band is
the mean over its routes, weighted by the harmonic mean of the four trip counts, and reported as 100 * (exp(change) - 1)
percent. The coordinates of a station are the mean start position of the classic trips from it (a classic bicycle is
docked at the station); the distance of a route is its street distance between its stations (network.py). The change of 2025
less the change of 2024 is the change net of the year before the cap. 95 percent intervals come from B bootstrap samples
of routes, drawn independently by system and year. Stations are identified by their identifiers.

The program also reports the share of electric trips of 2 km or more faster than FAST_KMH (config.py) along the streets,
before and after.
"""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import repeats
from config import FAST_KMH, OUT, RAW, WORK
import network

SYSTEMS = {  # name: (folder, file pattern for month YYYYMM)
    "New York": (RAW / "citibike", "{ym}-citibike-tripdata*"),
    "Jersey City": (RAW / "citibike", "JC-{ym}-*"),
    "Washington": (RAW / "capital-bikeshare-washington" / "raw", "{ym}-*"),
    "Boston": (RAW / "bluebikes-boston" / "raw", "{ym}-*"),
    "San Francisco": (RAW / "baywheels-san-francisco" / "raw", "{ym}-*"),
}
DAYS = {2024: "2024-06-21", 2025: "2025-06-20", 2026: "2026-06-19"}
MONTHS = ["04", "05", "06", "07", "08", "09"]
COLS = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_id", "end_station_id", "start_station_name",
        "end_station_name", "start_lat", "start_lng", "member_casual"]
BANDS = [(0.5, 1.5, "0.5 to 1.5 km"), (1.5, 3, "1.5 to 3 km"), (3, 8, "3 to 8 km")]
MIN_TRIPS = 3
B = 500
STORE = network.store("control-cities-routes")


def csv_parts(path):
    """Yield open CSV streams in a monthly file, which is a CSV, or a zip of one or more CSVs."""
    if path.suffix == ".csv":
        yield open(path, "rb")
        return
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".csv") and "__MACOSX" not in n:
                yield z.open(n)


def read(part):
    return pd.read_csv(part, usecols=COLS, dtype={"start_station_id": str, "end_station_id": str},
                       parse_dates=["started_at", "ended_at"])


def month(system, ym):
    """Yield the trips of one system and month, in one or more parts, less those that the file of the month before
    also holds (repeats.py)."""
    seen = repeats.held(system, ym, _month)
    nxt = repeats.start(ym) + pd.offsets.MonthBegin(1)
    ids = set()
    for d in _month(system, ym):
        ids |= set(d.ride_id[d.ended_at >= nxt])
        yield d[~d.ride_id.isin(seen)] if seen else d
    repeats.record(system, ym, ids)


def _month(system, ym):
    """Yield the trips of one system and month, in one or more parts, as they are in the files. Citi Bike publishes New York's months before 2024
    only as monthly zips inside a yearly archive; such a monthly zip is copied to a temporary folder and read there."""
    folder, pat = SYSTEMS[system]
    files = sorted(folder.glob(pat.format(ym=ym)))
    if files:
        for part in csv_parts(files[0]):
            yield read(part)
        return
    if system != "New York":
        raise FileNotFoundError(f"{system} {ym}")
    archive = folder / f"{ym[:4]}-citibike-tripdata.zip"
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=WORK))
    try:
        with zipfile.ZipFile(archive) as z:
            name = next(n for n in z.namelist() if n.endswith(f"{ym}-citibike-tripdata.zip") and "__MACOSX" not in n)
            inner = tmp / Path(name).name
            with z.open(name) as src, open(inner, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
        for part in csv_parts(inner):
            yield read(part)
            part.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def aggregate(system, year, day):
    """Trips by route, period and type of bicycle, station coordinates, and the trips of both types for the fast shares
    and the checks of the network, for one system and year around the given day."""
    day = pd.Timestamp(day)
    routes, coords, fast = [], [], []
    for m in MONTHS:
        for d in month(system, f"{year}{m}"):
            d = d[(d.member_casual == "member") & d.rideable_type.isin(["electric_bike", "classic_bike"])]
            d = d.dropna(subset=["start_station_id", "end_station_id"])
            d = d[d.start_station_id != d.end_station_id]
            mins = (d.ended_at - d.started_at).dt.total_seconds() / 60
            d = d.assign(mins=mins)[mins.between(1, 90)]
            c = d[d.rideable_type == "classic_bike"]
            coords.append(c.groupby("start_station_id").agg(lat=("start_lat", "sum"), lng=("start_lng", "sum"),
                                                            n=("start_lat", "count")))
            k = (d.started_at - day).dt.days // 7
            d = d.assign(k=k)[(k >= -10) & (k <= 10) & (k != 0)]
            d = d.assign(post=d.k > 0, ebike=d.rideable_type == "electric_bike", lt=np.log(d.mins))
            routes.append(d.groupby(["start_station_id", "end_station_id", "post", "ebike"]).agg(
                n=("lt", "size"), sum_lt=("lt", "sum")))
            fast.append(d[["start_station_id", "end_station_id", "post", "ebike", "mins"]])
    r = pd.concat(routes).groupby(level=[0, 1, 2, 3]).sum()
    xy = pd.concat(coords).groupby(level=0).sum()
    xy = pd.DataFrame({"lat": xy.lat / xy.n, "lng": xy.lng / xy.n})
    return r, xy, pd.concat(fast)


def km_between(system, xy, s0, s1):
    """Distances in km on the street network (network.py) between stations given by identifier."""
    la0, lo0 = xy.lat.reindex(s0).to_numpy(), xy.lng.reindex(s0).to_numpy()
    la1, lo1 = xy.lat.reindex(s1).to_numpy(), xy.lng.reindex(s1).to_numpy()
    return network.km(system, la0, lo0, la1, lo1)


def route_changes(system, r, xy):
    """Per route: the change in the gap of mean log trip times, its weight and its distance."""
    w = r.unstack(["post", "ebike"])
    n, s = w["n"], w["sum_lt"]
    ok = (n.fillna(0) >= MIN_TRIPS).all(axis=1) & (n.shape[1] == 4)
    n, s = n[ok], s[ok]
    mean = s / n
    change = (mean[(True, True)] - mean[(True, False)]) - (mean[(False, True)] - mean[(False, False)])
    weight = 4 / (1 / n).sum(axis=1)
    out = pd.DataFrame({"change": change, "weight": weight}).reset_index()
    out["km"] = km_between(system, xy, out.start_station_id, out.end_station_id)
    return out.dropna()


def fast_share(system, f, xy):
    """The percentage of electric trips of 2 km or more faster than FAST_KMH along the streets, before and after, and
    the number of such electric trips. Two checks of the street network ride along in the same dict: the percentage of
    classic trips of 2 km or more faster than FAST_KMH, which should be near zero, since a classic bicycle can rarely
    average that speed, and the quantiles over trips of the ratio of street to straight-line distance."""
    f = f.assign(km=km_between(system, xy, f.start_station_id, f.end_station_id))
    la0, lo0 = xy.lat.reindex(f.start_station_id).to_numpy(), xy.lng.reindex(f.start_station_id).to_numpy()
    la1, lo1 = xy.lat.reindex(f.end_station_id).to_numpy(), xy.lng.reindex(f.end_station_id).to_numpy()
    ratio = (f.km / (network._metres(la0, lo0, la1, lo1) / 1000))[f.km >= 0.5]
    f = f[f.km >= 2]
    kmh = f.km / (f.mins / 60)
    e = f.ebike.to_numpy()
    share = {p: 100 * (kmh[e & (f.post == p).to_numpy()] > FAST_KMH).mean() for p in (False, True)}
    share["classic"] = 100 * (kmh[~e] > FAST_KMH).mean()
    share["ratio"] = ratio.quantile([0.5, 0.9, 0.99]).to_numpy()
    share["ratio_over_2"] = 100 * (ratio > 2).mean()
    return share, int(e.sum())


def build(store, systems, days):
    """Fill the store with each system and year that it lacks, saving it after each one, and return it."""
    keep = pd.read_pickle(store) if store.exists() else {}
    for system in systems:
        for year, day in days.items():
            if (system, year) not in keep:
                r, xy, f = aggregate(system, year, day)
                share, nfast = fast_share(system, f, xy)
                keep[(system, year)] = (route_changes(system, r, xy), share, nfast)
                store.parent.mkdir(parents=True, exist_ok=True)
                pd.to_pickle(keep, store)
            print(f"  {system} {year}: {len(keep[(system, year)][0]):,} routes", flush=True)
    return keep


def main():
    keep = build(STORE, list(SYSTEMS), DAYS)
    rng = np.random.default_rng(7353)
    rows, draws = [], {}
    for system in SYSTEMS:
        for year in DAYS:
            rc, share, nfast = keep[(system, year)]
            for lo, hi, lab in BANDS:
                b = rc[(rc.km >= lo) & (rc.km < hi)]
                ch, wt = b.change.to_numpy(), b.weight.to_numpy()
                est = np.average(ch, weights=wt) if len(b) else np.nan
                bs = np.array([np.average(ch[i], weights=wt[i]) for i in
                               (rng.integers(0, len(b), len(b)) for _ in range(B))]) if len(b) > 1 else np.full(B, np.nan)
                draws[(system, year, lab)] = bs
                rows.append({"system": system, "year": year, "band": lab, "routes": len(b),
                             "gap_change_pct": 100 * np.expm1(est),
                             "lo": 100 * np.expm1(np.nanpercentile(bs, 2.5)),
                             "hi": 100 * np.expm1(np.nanpercentile(bs, 97.5)),
                             "fast_before_pct": share[False], "fast_after_pct": share[True], "electric_trips_2km": nfast})
    R = pd.DataFrame(rows)
    R.round(3).to_csv(OUT / "control-cities.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\nchange at 20 June in the gap between electric and classic trip times on the same routes, members, weeks -10..-1"
          " against 1..10, percent of the electric trip time (95 percent interval from bootstrap samples of routes), and "
          f"the percentage of electric trips of 2 km or more faster than {FAST_KMH:g} km/h before and after:")
    print(R.round(2).to_string(index=False))
    print("\ncheck of the street network, members' trips of weeks -10..-1 and 1..10: the ratio of street to straight-line distance "
          "over trips of 0.5 km or more (median, 90th and 99th percentiles, percent over 2), and the percentage of "
          f"classic trips of 2 km or more faster than {FAST_KMH:g} km/h, which should be near zero")
    for system in SYSTEMS:
        for year in DAYS:
            share = keep[(system, year)][1]
            q = share["ratio"]
            print(f"  {system} {year}: ratio {q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f}, over 2 {share['ratio_over_2']:.2f}%; "
                  f"classic fast {share['classic']:.2f}%")

    est = R.set_index(["system", "year", "band"]).gap_change_pct
    out = []
    for system in SYSTEMS:
        for _, _, lab in BANDS:
            a, b = (system, 2025, lab), (system, 2024, lab)
            d = 100 * np.expm1(draws[a]) - 100 * np.expm1(draws[b])
            out.append({"system": system, "band": lab, "change_2025_less_2024_pct_points": est[a] - est[b],
                        "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5)})
    print("\nthe change of 2025 less the change of 2024, in each system (percentage points, 95 percent interval from "
          "bootstrap samples of routes):")
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
