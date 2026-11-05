"""Compute the monthly share of fast trips and the 90th percentile of straight-line speed in New York, by type of rider
and of bicycle, November 2023 to September 2026.

    python speeds.py > outputs/speeds-results.txt

Reads every month of WORK/trips-all (extract_all.py) and OUT/stations.csv (stations.py).
Writes OUT/speeds-monthly.csv and prints the members' series.

The straight-line speed of a trip is the great-circle distance between its stations divided by its time, in km/h, a
lower bound on its riding speed. The program uses trips of 2 km or more in a straight line, on all days. Months are
those in which trips start; a month's trips are pooled across the monthly files (which are split by the end of the trip)
before any quantile is taken, using histograms of speed in bins of 0.05 km/h. For members and casual riders and each
type of bicycle, it gives the share of trips faster than 20 km/h in a straight line and the 90th percentile of
straight-line speed."""
import numpy as np
import pandas as pd

from config import OUT, WORK

SRC = WORK / "trips-all"
START = pd.Timestamp("2023-11-01")
BINS = np.arange(0, 80.0001, 0.05)


def trips(xy):
    p = np.pi / 180
    for f in sorted(SRC.glob("*.pkl")):
        d = pd.read_pickle(f)
        s0, s1 = d.s0.astype(str), d.s1.astype(str)
        ok = (s0.isin(xy.index) & s1.isin(xy.index)).to_numpy()
        d, s0, s1 = d[ok], s0[ok].to_numpy(), s1[ok].to_numpy()
        la0, lo0, la1, lo1 = (xy.lat.reindex(s0).to_numpy(), xy.lon.reindex(s0).to_numpy(),
                              xy.lat.reindex(s1).to_numpy(), xy.lon.reindex(s1).to_numpy())
        a = np.sin((la1 - la0) * p / 2) ** 2 + np.cos(la0 * p) * np.cos(la1 * p) * np.sin((lo1 - lo0) * p / 2) ** 2
        km = 2 * 6371 * np.arcsin(np.sqrt(a))
        d = d.assign(km=km, v=km / (d.dur.to_numpy() / 3600))
        yield f.stem, d[(d.km >= 2) & (d.t0 >= START)]


def p90(hist):
    c = np.cumsum(hist)
    return BINS[np.searchsorted(c, 0.9 * c[-1])] + 0.025          # midpoint of the bin that holds the 90th percentile


def main():
    xy = pd.read_csv(OUT / "stations.csv").set_index("station")
    hist = {}
    for ym, d in trips(xy):
        d = d.assign(month=d.t0.dt.to_period("M").dt.to_timestamp())
        for (month, member, ebike), g in d.groupby(["month", "member", "ebike"]):
            h = np.histogram(np.clip(g.v.to_numpy(), 0, 79.99), BINS)[0]
            k = (month, member, ebike)
            hist[k] = hist.get(k, 0) + h
        print(f"  {ym}", flush=True)
    rows = []
    for (month, member, ebike), h in hist.items():
        n = h.sum()
        rows.append({"month": month, "member": member, "ebike": ebike, "n": int(n),
                     "share_fast20": h[BINS[:-1] >= 20].sum() / n, "p90": p90(h)})
    M = pd.DataFrame(rows).sort_values(["member", "ebike", "month"])
    M.to_csv(OUT / "speeds-monthly.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    em = M[M.member & M.ebike].set_index("month")
    cm = M[M.member & ~M.ebike].set_index("month")
    print("\nmembers, trips of 2 km or more: share faster than 20 km/h in a straight line (%) and 90th percentile speed")
    print(pd.DataFrame({"electric_fast20_pct": 100 * em.share_fast20, "electric_p90_kmh": em.p90,
                        "classic_fast20_pct": 100 * cm.share_fast20, "classic_p90_kmh": cm.p90}).round(2).to_string())


if __name__ == "__main__":
    main()
