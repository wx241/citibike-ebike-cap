"""Draw Figure 1, the daily share of fast electric trips and the 90th percentile of straight-line speed of members'
weekday trips in New York, March to September of 2024 and 2025, and the slowing of the fastest and the median electric
trips on busy routes.

    python feasibility.py > outputs/feasibility-results.txt

Reads WORK/trips/YYYYMM.pkl (extract.py), March to September of 2024 and 2025.
Writes OUT/feasibility.pdf and OUT/feasibility.png (Figure 1) and prints the shares and speeds before and after.

The straight-line speed of a trip is the great-circle distance between its stations divided by its time, a lower bound
on its riding speed. A station's position is the median start position of the classic bicycle trips from it (a classic
bicycle is docked at the station). For trips of 2 km or more, each day gives the share of electric trips faster than
20 km/h in a straight line (about 25 km/h, 15.5 mph, along streets at a route factor of 1.25) and the 90th percentile
of straight-line speed of electric and classic trips. The cap took effect on Friday 20 June 2025; 2024 has no cap and is
aligned on Friday 21 June 2024, so that each week holds the same weekdays.

A within-route event study takes, for each route of 2 km or more with at least 400 trips, the weekly 10th and 50th
percentiles of log trip time by type of bicycle (in cells of at least 8 trips), less that route's and type's mean. It
then takes electric less classic, averaged over routes, with the weeks before the cap set to average zero. The mean over
weeks 1 to 10 after the cap shows whether the fastest trips (the 10th percentile of time) slowed more than the median
trip."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUT, WORK

CAP = {2025: pd.Timestamp("2025-06-20"), 2024: pd.Timestamp("2024-06-21")}
MIN_KM, FAST_KMH, MIN_ROUTE_TRIPS, MIN_CELL = 2.0, 20.0, 400, 8


def load(year):
    d = pd.concat([pd.read_pickle(WORK / "trips" / f"{year}{m:02d}.pkl") for m in range(3, 10)], ignore_index=True)
    for c in ("s0", "s1"):
        d[c] = d[c].astype(str)
    # station coordinates: median start point of classic-bike trips (docked, so the station itself)
    c = d[~d.ebike]
    xy = c.groupby("s0")[["la0", "lo0"]].median()
    d = d[d.s0.isin(xy.index) & d.s1.isin(xy.index)]
    la0, lo0 = xy.la0.reindex(d.s0).to_numpy(), xy.lo0.reindex(d.s0).to_numpy()
    la1, lo1 = xy.la0.reindex(d.s1).to_numpy(), xy.lo0.reindex(d.s1).to_numpy()
    p = np.pi / 180
    a = np.sin((la1 - la0) * p / 2) ** 2 + np.cos(la0 * p) * np.cos(la1 * p) * np.sin((lo1 - lo0) * p / 2) ** 2
    d = d.assign(km=2 * 6371 * np.arcsin(np.sqrt(a)))
    d["kmh"] = d.km / (d.dur / 3600)
    d["day"] = d.t0.dt.normalize()
    d["week"] = (d.day - CAP[year]).dt.days // 7          # week 0 starts on the cap date
    return d[["day", "week", "ebike", "s0", "s1", "km", "dur", "kmh"]]


def study(year):
    d = load(year)
    long = d[d.km >= MIN_KM]
    e = long[long.ebike]
    share = e.assign(fast=e.kmh > FAST_KMH).groupby("day").fast.mean()
    sp = long.groupby(["day", "ebike"]).kmh.quantile(0.9).unstack()
    # within-route event study
    long = long.assign(od=long.s0 + "|" + long.s1, lt=np.log(long.dur))
    top = long.od.value_counts()
    long = long[long.od.isin(top.index[top >= MIN_ROUTE_TRIPS])]
    cell = long.groupby(["od", "ebike", "week"]).lt
    q = pd.DataFrame({"n": cell.size(), "p10": cell.quantile(0.1), "p50": cell.quantile(0.5)}).reset_index()
    q = q[q.n >= MIN_CELL]
    for k in ("p10", "p50"):
        q[k] = q[k] - q.groupby(["od", "ebike"])[k].transform("mean")
    w = q.groupby(["week", "ebike"])[["p10", "p50"]].mean().unstack()
    ev = pd.DataFrame({k: w[(k, True)] - w[(k, False)] for k in ("p10", "p50")})
    ev = ev - ev.loc[ev.index < 0].mean()                  # weeks before the cap average to zero
    pre, post = d.day < CAP[year], d.day >= CAP[year]
    print(f"\n{year} (cap date {CAP[year].date()}): {len(d):,} trips, {top.ge(MIN_ROUTE_TRIPS).sum()} routes >= "
          f"{MIN_KM} km with {MIN_ROUTE_TRIPS}+ trips, {long.od.nunique()} used")
    print(f"  electric trips >= {MIN_KM} km faster than {FAST_KMH:g} km/h straight-line: "
          f"before {share[share.index < CAP[year]].mean():.1%}, after {share[share.index >= CAP[year]].mean():.1%}")
    nd = {k: d.day[sel].nunique() for k, sel in (("before", pre), ("after", post))}
    for t, lab in ((True, "electric"), (False, "classic")):
        s = d[(d.km >= MIN_KM) & (d.ebike == t)]
        print(f"  {lab:8s} trips >= {MIN_KM} km per weekday: before {(s.day < CAP[year]).sum() / nd['before']:,.0f}, "
              f"after {(s.day >= CAP[year]).sum() / nd['after']:,.0f}")
        print(f"  {lab:8s} 90th pct straight-line speed: before {s[s.day < CAP[year]].kmh.quantile(.9):.1f}, "
              f"after {s[s.day >= CAP[year]].kmh.quantile(.9):.1f} km/h")
    after = ev.loc[(ev.index >= 1) & (ev.index <= 10)].mean()
    print(f"  within-route electric minus classic log time, weeks 1-10 after vs before: fast riders (p10) "
          f"{after.p10:+.3f} ({np.expm1(after.p10):+.1%}), median (p50) {after.p50:+.3f} ({np.expm1(after.p50):+.1%})")
    return share, sp


def main():
    R = {y: study(y) for y in (2025, 2024)}
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    col = {2025: "#2c6fbb", 2024: "#e08a1e"}
    for y, (share, sp) in R.items():
        lab = f"{y}" + (" (no cap; same weeks)" if y == 2024 else " (cap from 20 June)")
        ax[0].plot((share.index - CAP[y]).days, 100 * share.to_numpy(), ".-", ms=3, lw=0.8, color=col[y], label=lab)
        ax[1].plot((sp.index - CAP[y]).days, sp[True].to_numpy(), ".-", ms=3, lw=0.8, color=col[y], label=f"{y} electric")
        ax[1].plot((sp.index - CAP[y]).days, sp[False].to_numpy(), ".-", ms=3, lw=0.8, color=col[y], alpha=0.4,
                   label=f"{y} classic")
    ax[0].set_ylabel(f"electric bicycle trips of {MIN_KM:g} km or more\nfaster than {FAST_KMH:g} km/h in a straight line (%)")
    ax[1].set_ylabel(f"90th percentile straight-line speed,\ntrips of {MIN_KM:g} km or more (km/h)")
    for a in ax:
        a.set_xlabel("days from the date of the restriction (2024: from Friday 21 June)")
        a.axvline(0, color="k", lw=1, ls=":")
        a.legend(fontsize=8, loc="center left")
        a.grid(alpha=0.3)
    fig.savefig(OUT / "feasibility.pdf")
    fig.savefig(OUT / "feasibility.png", dpi=130)
    print("\nwrote feasibility.pdf and feasibility.png")


if __name__ == "__main__":
    main()
