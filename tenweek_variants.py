"""Estimate variants of the ten-week design. They are the window before the cap moved off the weeks after the directive,
electric and classic trip times on their own, and casual riders.

    python tenweek_variants.py > outputs/tenweek-variants-results.txt

Reads the monthly trip files of March to September of 2024, 2025 and 2026 from RAW (see README.md) for New York and the
four control systems, with the reading functions of control_cities.py.
Writes WORK/tenweek-variants-routes-*.pkl, a store of the routes of each variant, system and year; a later run reuses it.
Prints the estimates.

The filters are those of control_cities.py. The program keeps trips on electric and classic bicycles between two
different stations that last 1 to 90 minutes, and takes station coordinates from the mean start position of members'
classic trips. One pass over each system's months builds, for each route and period, the trip count and the sum of log
trip times by type of bicycle, for these cells:
  members, standard windows: weeks -10..-1 against 1..10 (week 0 left out), as in tenweek_design.py;
  members, shifted windows: weeks -12..-3 against 1..10, so that the window before ends on Thursday 5 June 2025,
    the day of the directive (and on the same weekday in 2024 and 2026);
  casual riders, standard windows.
Week k counts whole weeks from the Friday nearest 20 June (21 June 2024, 20 June 2025, 19 June 2026); k = -1 is the
week before that Friday.

For each route with at least MIN_TRIPS trips of each type in each period, the program computes the change in the gap
(as in tenweek_design.py) and the change in the mean log time of electric trips and of classic trips on their own. The
estimates are the weighted means over routes in each band, in 2025 less 2024. The controls are weighted by the inverse
of their bootstrap variance, as in the effect of tenweek_design.py. The 95 percent intervals come from bootstrap samples
of routes, which leave out shocks common to a system and year.
"""
import numpy as np
import pandas as pd

import control_cities as cc
from config import WORK
import network

SYSTEMS = ["New York", "Jersey City", "Washington", "Boston", "San Francisco"]
CONTROLS = SYSTEMS[1:]
MONTHS = ["03", "04", "05", "06", "07", "08", "09"]
CELLS = {"members, standard": ("member", -10, -1), "members, shifted": ("member", -12, -3),
         "casual, standard": ("casual", -10, -1)}
B = 1000
STORE = network.store("tenweek-variants-routes")


def pct(x):
    return 100 * np.expm1(x)


def aggregate(system, year):
    day = pd.Timestamp(cc.DAYS[year])
    parts = {c: [] for c in CELLS}
    coords = []
    for m in MONTHS:
        for d in cc.month(system, f"{year}{m}"):
            d = d[d.rideable_type.isin(["electric_bike", "classic_bike"])]
            d = d.dropna(subset=["start_station_id", "end_station_id"])
            d = d[d.start_station_id != d.end_station_id]
            mins = (d.ended_at - d.started_at).dt.total_seconds() / 60
            d = d.assign(mins=mins)[mins.between(1, 90)]
            c = d[(d.rideable_type == "classic_bike") & (d.member_casual == "member")]
            coords.append(c.groupby("start_station_id").agg(lat=("start_lat", "sum"), lng=("start_lng", "sum"),
                                                            n=("start_lat", "count")))
            k = (d.started_at - day).dt.days // 7
            d = d.assign(k=k, ebike=d.rideable_type == "electric_bike", lt=np.log(d.mins))
            for cell, (who, a, b) in CELLS.items():
                e = d[(d.member_casual == who) & (((d.k >= a) & (d.k <= b)) | ((d.k >= 1) & (d.k <= 10)))]
                e = e.assign(post=e.k > 0)
                parts[cell].append(e.groupby(["start_station_id", "end_station_id", "post", "ebike"]).agg(
                    n=("lt", "size"), sum_lt=("lt", "sum")))
    xy = pd.concat(coords).groupby(level=0).sum()
    xy = pd.DataFrame({"lat": xy.lat / xy.n, "lng": xy.lng / xy.n})
    out = {}
    for cell in CELLS:
        r = pd.concat(parts[cell]).groupby(level=[0, 1, 2, 3]).sum()
        w = r.unstack(["post", "ebike"])
        n, s = w["n"], w["sum_lt"]
        ok = (n.fillna(0) >= cc.MIN_TRIPS).all(axis=1) & (n.shape[1] == 4)
        n, s = n[ok], s[ok]
        mean = s / n
        rc = pd.DataFrame({
            "gap": (mean[(True, True)] - mean[(True, False)]) - (mean[(False, True)] - mean[(False, False)]),
            "electric": mean[(True, True)] - mean[(False, True)],
            "classic": mean[(True, False)] - mean[(False, False)],
            "weight": 4 / (1 / n).sum(axis=1)}).reset_index()
        rc["km"] = cc.km_between(system, xy, rc.start_station_id, rc.end_station_id)
        out[cell] = rc.dropna(subset=["gap", "km"])
    return out


def main():
    routes = pd.read_pickle(STORE) if STORE.exists() else {}
    for system in SYSTEMS:
        for year in cc.DAYS:
            if any((cell, system, year) not in routes for cell in CELLS):
                for cell, rc in aggregate(system, year).items():
                    routes[(cell, system, year)] = rc
                STORE.parent.mkdir(parents=True, exist_ok=True)
                pd.to_pickle(routes, STORE)
            print(f"  {system} {year}", flush=True)
    rng = np.random.default_rng(5062025)

    def est(rc, col, lo, hi):
        b = rc[(rc.km >= lo) & (rc.km < hi)]
        x, w = b[col].to_numpy(), b.weight.to_numpy()
        idx = rng.integers(0, len(b), (B, len(b)))
        return np.average(x, weights=w), (x[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1), len(b)

    rows = []
    for cell in CELLS:
        for col in (["gap", "electric", "classic"] if cell == "members, standard" else ["gap"]):
            for lo, hi, lab in cc.BANDS:
                ch = {}
                for s in SYSTEMS:
                    e5, d5, n5 = est(routes[(cell, s, 2025)], col, lo, hi)
                    e4, d4, _ = est(routes[(cell, s, 2024)], col, lo, hi)
                    ch[s] = (e5 - e4, d5 - d4, n5)
                w = np.array([1 / ch[s][1].var() for s in CONTROLS])
                w = w / w.sum()
                c, c_d = sum(wi * ch[s][0] for wi, s in zip(w, CONTROLS)), sum(wi * ch[s][1] for wi, s in zip(w, CONTROLS))
                ny, ny_d, nn = ch["New York"]
                for name, e, d in (("New York net of 2024", ny, ny_d), ("controls, weighted by precision", c, c_d),
                                   ("New York net of 2024 and of the controls", ny - c, ny_d - c_d)):
                    rows.append({"cell": cell, "measure": col, "band": lab, "estimate": name, "pct": pct(e),
                                 "lo": pct(np.percentile(d, 2.5)), "hi": pct(np.percentile(d, 97.5)),
                                 "ny_routes": nn})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print("\nvariants of the ten-week design, percent (95 percent interval from bootstrap samples of routes):")
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
