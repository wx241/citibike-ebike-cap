"""Week by week around the cap: the gap between electric and classic trip times, and the share of fast electric trips,
in New York and the four control systems, for the figures of the paper.

    python weekly.py > outputs/weekly-results.txt

Reads the raw trip files of the five systems (control_cities.py reads them the same way).
Writes WORK/weekly-routes-*.pkl (a store, reused by a later run), OUT/weekly.csv, OUT/weekly-gap.pdf and .jpg, and
OUT/weekly-fast.pdf and .jpg.

The trips are those of control_cities.py: members, electric or classic bicycles, between two different stations, 1 to
90 minutes, in the weeks k = -10 to 10 around the Friday nearest 20 June of 2024 and 2025. Week k runs from day 7k to
day 7k + 6 after that Friday, so week 0 holds the cap's first week in 2025.

The gap of route r in week k is the mean log time of its electric trips less that of its classic trips, if the route
has at least one trip of each type that week. Its reference is the route's gap over weeks -10 to -1, if it has at
least three trips of each type there. The weekly value of a distance band is the mean of (weekly gap less reference)
over its routes, each weighted by the harmonic mean of its electric and classic trips that week. The figure shows, for
each week, the value of 2025 less that of 2024, in percent: for New York, and for the simple mean of the four controls.
A positive value means that electric trips became slower against classic trips than in the same week of 2024.

The share of fast trips is the percentage of electric trips of 2 km or more, by street distance (network.py), that are
faster than FAST_KMH (config.py) along the streets, by week.
"""
import numpy as np
import pandas as pd

import control_cities as cc
import network
from config import FAST_KMH, OUT, WORK

YEARS = {2024: "2024-06-21", 2025: "2025-06-20"}
BANDS = cc.BANDS
STORE = network.store("weekly-routes")
CONTROLS = ["Jersey City", "Washington", "Boston", "San Francisco"]


def aggregate(system, year):
    """Trips by route, week and type of bicycle (count and sum of log minutes), station coordinates, and the electric
    trips by route and week with their minutes, for the fast shares."""
    day = pd.Timestamp(YEARS[year])
    parts, coords, fast = [], [], []
    for m in cc.MONTHS:
        for d in cc.month(system, f"{year}{m}"):
            d = d[(d.member_casual == "member") & d.rideable_type.isin(["electric_bike", "classic_bike"])]
            d = d.dropna(subset=["start_station_id", "end_station_id"])
            d = d[d.start_station_id != d.end_station_id]
            mins = (d.ended_at - d.started_at).dt.total_seconds() / 60
            d = d.assign(mins=mins)[mins.between(1, 90)]
            c = d[d.rideable_type == "classic_bike"]
            coords.append(c.groupby("start_station_id").agg(lat=("start_lat", "sum"), lng=("start_lng", "sum"),
                                                            n=("start_lat", "count")))
            k = (d.started_at - day).dt.days // 7
            d = d.assign(k=k)[(k >= -10) & (k <= 10)]
            d = d.assign(ebike=d.rideable_type == "electric_bike", lt=np.log(d.mins))
            parts.append(d.groupby(["start_station_id", "end_station_id", "k", "ebike"]).agg(
                n=("lt", "size"), sum_lt=("lt", "sum")))
            fast.append(d[d.ebike][["start_station_id", "end_station_id", "k", "mins"]])
    r = pd.concat(parts).groupby(level=[0, 1, 2, 3]).sum()
    xy = pd.concat(coords).groupby(level=0).sum()
    xy = pd.DataFrame({"lat": xy.lat / xy.n, "lng": xy.lng / xy.n})
    return r, xy, pd.concat(fast)


def weekly(system, r, xy, f):
    """The weekly value of each band and the weekly share of fast trips."""
    w = r.unstack("ebike")
    n, s = w["n"].fillna(0), w["sum_lt"]
    pre = w[w.index.get_level_values("k") < 0]
    pn = pre["n"].fillna(0).groupby(level=[0, 1]).sum()
    ps = pre["sum_lt"].groupby(level=[0, 1]).sum()
    ok = (pn[True] >= cc.MIN_TRIPS) & (pn[False] >= cc.MIN_TRIPS)
    ref = (ps[True] / pn[True] - ps[False] / pn[False])[ok]
    both = (n[True] >= 1) & (n[False] >= 1)
    g = (s[True] / n[True] - s[False] / n[False])[both]
    wt = (2 / (1 / n[True] + 1 / n[False]))[both]
    G = pd.DataFrame({"g": g, "w": wt}).reset_index()
    G = G.merge(ref.rename("ref").reset_index(), on=["start_station_id", "end_station_id"])
    routes = G[["start_station_id", "end_station_id"]].drop_duplicates()
    routes["km"] = cc.km_between(system, xy, routes.start_station_id, routes.end_station_id)
    G = G.merge(routes, on=["start_station_id", "end_station_id"])
    G["dev"] = G.g - G.ref
    out = []
    for lo, hi, lab in BANDS:
        b = G[(G.km >= lo) & (G.km < hi)]
        v = b.groupby("k").apply(lambda x: np.average(x.dev, weights=x.w), include_groups=False)
        out += [{"band": lab, "k": k, "value": val} for k, val in v.items()]
    f = f.assign(km=cc.km_between(system, xy, f.start_station_id, f.end_station_id))
    f = f[f.km >= 2]
    share = (f.km / (f.mins / 60) > FAST_KMH).groupby(f.k).mean() * 100
    out += [{"band": "fast share", "k": k, "value": val} for k, val in share.items()]
    return pd.DataFrame(out)


def main():
    keep = pd.read_pickle(STORE) if STORE.exists() else {}
    for system in ["New York"] + CONTROLS:
        for year in YEARS:
            if (system, year) not in keep:
                keep[(system, year)] = weekly(system, *aggregate(system, year))
                pd.to_pickle(keep, STORE)
            print(f"  {system} {year} done", flush=True)
    W = pd.concat([v.assign(system=s, year=y) for (s, y), v in keep.items()])
    W.to_csv(OUT / "weekly.csv", index=False)
    P = W.pivot_table(index=["system", "band", "k"], columns="year", values="value")
    diff = (100 * np.expm1(P[2025] - P[2024])).rename("diff").reset_index()
    pd.set_option("display.width", 200)
    print("\nweekly gap, 2025 less 2024, percent, by band and week:")
    print(diff[diff.band != "fast share"].pivot_table(index="k", columns=["band", "system"], values="diff").round(1)
          .to_string())
    print("\nweekly share of fast electric trips, percent:")
    print(P.xs("fast share", level="band").round(2).unstack("system").to_string())
    figures(diff, P)


def figures(diff, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey, ink, ink2 = "#257de0", "#8c8c8c", "#191919", "#666666"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.labelcolor": ink, "font.family": "sans-serif"})

    def style(ax):
        ax.axvline(-0.5, color=ink2, lw=0.8, ls=(0, (3, 2)))
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # the gap, 2025 less 2024, one panel per band
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for ax, (_, _, lab) in zip(axes, BANDS):
        d = diff[diff.band == lab].pivot_table(index="k", columns="system", values="diff")
        ax.axhline(0, color=ink2, lw=0.6)
        ctrl = [s for s in CONTROLS if s in d]
        for s in ctrl:
            ax.plot(d.index, d[s], color=grey, lw=0.8, alpha=0.6)
        ax.plot(d.index, d[ctrl].mean(axis=1), color=grey, lw=2, label="Simple mean of the controls")
        ax.plot(d.index, d["New York"], color=blue, lw=2, label="New York")
        style(ax)
        ax.set_title(f"Routes of {lab}", fontsize=8.5, color=ink, loc="left")
    axes[1].set_xlabel("Week from the cap (20 June 2025; 21 June 2024)")
    axes[0].set_ylabel("Change in the gap, 2025 less 2024 (%)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "weekly-gap.pdf")
    fig.savefig(OUT / "weekly-gap.jpg", dpi=600, pil_kwargs={"quality": 95})
    plt.close(fig)

    # the share of fast trips, 2024 and 2025, one panel per system
    F = P.xs("fast share", level="band")
    systems = ["New York"] + CONTROLS
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.2), sharey=True)
    for ax, s in zip(axes, systems):
        d = F.loc[s]
        ax.plot(d.index, d[2024], color=grey, lw=1.5, label="2024")
        ax.plot(d.index, d[2025], color=blue, lw=2, label="2025")
        style(ax)
        ax.set_title(s, fontsize=8.5, color=ink, loc="left")
    # one scale for all five panels, high enough for Jersey City, whose share is the highest
    top = 1.1 * max(F.loc[s][[2024, 2025]].max().max() for s in systems)
    for ax in axes:
        ax.set_ylim(0, top)
    axes[0].set_ylabel("Fast electric trips (%)")
    axes[2].set_xlabel("Week from the cap (20 June 2025; 21 June 2024)")
    axes[1].legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "weekly-fast.pdf")
    fig.savefig(OUT / "weekly-fast.jpg", dpi=600, pil_kwargs={"quality": 95})
    plt.close(fig)


if __name__ == "__main__":
    main()
