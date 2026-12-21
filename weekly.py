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

    # each point is a whole week, so it is drawn at the middle of its week: week 0, from Friday 20 June 2025, at 0.5.
    # The line is broken at 20 June, so that no segment joins a week before it to a week after it, and a change
    # at 20 June shows as a step at the dashed line, not as a slope that starts the week before
    MID = 0.5

    def brk(k, v):
        x = np.asarray(k, dtype=float) + MID
        y = np.asarray(v, dtype=float)
        cut = np.searchsorted(x, 0.0)
        return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)

    def mark_date(ax):
        # name the dashed line at the top of the frame, just right of it
        ax.text(0.2, 0.98, "Friday 20 June 2025", transform=ax.get_xaxis_transform(), fontsize=7.5, color=ink2,
                va="top", ha="left", bbox=dict(fc="white", ec="none", pad=0.5))

    def style(ax):
        ax.axvline(0, color=ink2, lw=0.8, ls=(0, (3, 2)))
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # the gap, 2025 less 2024, one panel per band
    # one tall frame: the bands are sections of the vertical axis, on one scale and one shared week axis
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True, sharey=True, gridspec_kw={"hspace": 0})
    for ax, (_, _, lab) in zip(axes, BANDS):
        d = diff[diff.band == lab].pivot_table(index="k", columns="system", values="diff")
        ax.axhline(0, color=ink2, lw=0.6)
        ctrl = [s for s in CONTROLS if s in d]
        for i, s in enumerate(ctrl):
            ax.plot(*brk(d.index, d[s]), color=grey, lw=0.8, alpha=0.6, label="Each control" if i == 0 else None)
        ax.plot(*brk(d.index, d[ctrl].mean(axis=1)), color=grey, lw=2, label="Simple mean of the controls")
        ax.plot(*brk(d.index, d["New York"]), color=blue, lw=2, label="New York")
        style(ax)
        ax.spines["top"].set_visible(True)
        ax.spines["top"].set_color("#bdbdbd")
        ax.text(1.01, 0.5, f"Routes of\n{lab}", transform=ax.transAxes, fontsize=8.5, color=ink, va="center",
                ha="left")
    axes[0].spines["top"].set_visible(False)
    # one scale for the three bands, narrow enough to show the weekly movement; the one value beyond it, Jersey City's
    # spike on routes of 3 to 8 km, is marked with its peak
    lo_, hi_ = -7, 7
    axes[0].set_ylim(lo_, hi_)
    mark_date(axes[0])
    for ax in axes:
        ax.set_yticks([-5, 0, 5])
    d3 = diff[diff.band == BANDS[-1][2]].pivot_table(index="k", columns="system", values="diff")
    peak_k = d3["Jersey City"].idxmax()
    axes[-1].text(peak_k + MID + 0.3, hi_ - 0.6, f"Jersey City, up to {d3['Jersey City'].max():.1f}", fontsize=7.5,
                  color=ink2, va="top")
    axes[-1].set_xlabel("Week from 20 June 2025", color=ink)
    fig.supylabel("Change in the gap, 2025 less 2024 (%)", fontsize=8.5, color=ink)
    h_, l_ = axes[0].get_legend_handles_labels()
    order = [2, 1, 0]
    fig.legend([h_[i] for i in order], [l_[i] for i in order], loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(hspace=0)
    fig.savefig(OUT / "weekly-gap.pdf")
    fig.savefig(OUT / "weekly-gap.jpg", dpi=600, pil_kwargs={"quality": 95})
    plt.close(fig)

    # the share of fast trips in one panel: each system's weekly share as a percent of its own mean in the ten weeks
    # before 20 June of the same year, so that 100 means "as before" for every system whatever its level
    F = P.xs("fast share", level="band")

    def index(s, y):
        v = F.loc[s][y]
        return brk(v.index, 100 * v / v[v.index < 0].mean())

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for i, s in enumerate(CONTROLS):
        ax.plot(*index(s, 2025), color=grey, lw=0.9, alpha=0.8, label="Each control, 2025" if i == 0 else None)
    ax.plot(*index("New York", 2024), color=blue, lw=1.4, ls=(0, (4, 2)), alpha=0.6, label="New York, 2024")
    ax.plot(*index("New York", 2025), color=blue, lw=2.2, label="New York, 2025")
    ax.axhline(100, color=ink2, lw=0.6)
    style(ax)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 25, 50, 75, 100, 125, 150])
    mark_date(ax)
    ax.set_xlabel("Week from 20 June 2025", color=ink)
    ax.set_ylabel("Share of fast electric trips,\npercent of its mean before 20 June", color=ink)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "weekly-fast.pdf")
    fig.savefig(OUT / "weekly-fast.jpg", dpi=600, pil_kwargs={"quality": 95})
    plt.close(fig)


if __name__ == "__main__":
    main()
