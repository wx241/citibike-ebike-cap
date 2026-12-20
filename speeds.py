"""Compute the monthly share of fast trips and the 90th percentile of street speed in New York, by type of rider
and of bicycle, November 2023 to September 2026.

    python speeds.py > outputs/speeds-results.txt

Reads every month of WORK/trips-all (extract_all.py) and OUT/stations.csv (stations.py).
Writes OUT/speeds-monthly.csv and prints the members' series.

The speed of a trip is the street distance between its stations (network.py) divided by its time, in km/h, a
lower bound on its riding speed. The program uses trips of 2 km or more along the streets, on all days. Months are
those in which trips start; a month's trips are pooled across the monthly files (a trip that two of them hold is counted once; repeats.py)
before any quantile is taken, using histograms of speed in bins of 0.05 km/h. For members and casual riders and each
type of bicycle, it gives the share of trips faster than FAST_KMH along the streets and the 90th percentile of
street speed."""
import numpy as np
import pandas as pd

import repeats
from config import FAST_KMH, OUT, WORK
import network

SRC = WORK / "trips-all"
START = pd.Timestamp("2023-11-01")
BINS = np.arange(0, 80.0001, 0.05)
OTHER_KMH = (20, 22, 25)   # other thresholds, printed as a check


def trips(xy):
    p = np.pi / 180
    for f in sorted(SRC.glob("*.pkl")):
        d = pd.read_pickle(f)
        d = repeats.drop_extract(d, f)
        s0, s1 = d.s0.astype(str), d.s1.astype(str)
        ok = (s0.isin(xy.index) & s1.isin(xy.index)).to_numpy()
        d, s0, s1 = d[ok], s0[ok].to_numpy(), s1[ok].to_numpy()
        la0, lo0, la1, lo1 = (xy.lat.reindex(s0).to_numpy(), xy.lon.reindex(s0).to_numpy(),
                              xy.lat.reindex(s1).to_numpy(), xy.lon.reindex(s1).to_numpy())
        km = network.km("New York", la0, lo0, la1, lo1)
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
                     "share_fast": h[BINS[:-1] >= FAST_KMH].sum() / n, "p90": p90(h),
                     **{f"share_{t}": h[BINS[:-1] >= t].sum() / n for t in OTHER_KMH}})
    M = pd.DataFrame(rows).sort_values(["member", "ebike", "month"])
    M.to_csv(OUT / "speeds-monthly.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    em = M[M.member & M.ebike].set_index("month")
    cm = M[M.member & ~M.ebike].set_index("month")
    print(f"\nmembers, trips of 2 km or more: share faster than {FAST_KMH:g} km/h along the streets (%) and 90th percentile speed")
    print(pd.DataFrame({"electric_fast_pct": 100 * em.share_fast, "electric_p90_kmh": em.p90,
                        "classic_fast_pct": 100 * cm.share_fast, "classic_p90_kmh": cm.p90}).round(2).to_string())
    # the fall with other thresholds: May against August, the months on each side of the cap, in 2024 and 2025
    print("\nmembers, electric trips of 2 km or more, the share faster than each speed along the streets (%), May and August:")
    cols = {f"{t:g} km/h": f"share_{t}" for t in OTHER_KMH} | {f"{FAST_KMH:g} km/h": "share_fast"}
    for y in (2024, 2025):
        a, b = em.loc[pd.Timestamp(f"{y}-05-01")], em.loc[pd.Timestamp(f"{y}-08-01")]
        print(f"  {y}: " + "; ".join(f"{k} {100 * a[c]:.2f} to {100 * b[c]:.2f} (log change {np.log(b[c] / a[c]):+.2f})"
                                    for k, c in sorted(cols.items(), key=lambda kv: float(kv[0].split()[0]))))
    print("classic trips of members, the share faster than each speed, all months: " +
          "; ".join(f"{k} {100 * (cm[c] * cm.n).sum() / cm.n.sum():.2f}" for k, c in cols.items()))


if __name__ == "__main__":
    main()
