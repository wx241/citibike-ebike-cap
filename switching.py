"""Estimate how many members' trips moved from electric to classic bicycles at the cap, and how much classic use grew.

    python switching.py > outputs/switching-results.txt

Reads every month of WORK/trips-all (extract_all.py) and OUT/stations.csv (stations.py).
Writes OUT/switching.csv (six weeks, all days) and OUT/switching-tenweek.csv (ten weeks, weekdays) and prints the
results.

The members' trips are counted by date, type of bicycle and band of straight-line distance between the stations (0.5
km bands to 8 km, then 8 km or more), and the bands are then grouped into five: under 1 km, 1 to 2 km, 2 to 3 km, 3 to
5 km and 5 km or more. The change in the electric share is stated in three equivalent ways, all from one estimate: the
change in the electric share, in percentage points; the number of members' trips a year that moved from electric to
classic bicycles; and the growth of classic and of electric trips beyond that of the comparison year.

Weeks k count from 20 June 2025; week 0 is left out. There are two windows. The first, on all days, compares weeks -6 to
-1 with weeks 1 to 6. The second, on weekdays only, compares weeks -10 to -1 with weeks 1 to 10, the window and the days
of usage.py. There are two comparison years, each over the same calendar window: 2026 (from Friday 19 June 2026), when
nothing changed, and 2024 (from Friday 21 June 2024), before the cap. For each distance band, the effect on the log-odds
of the electric share is the change in 2025 less the change in the comparison year. The share without the cap is the
observed share after the cap with that effect removed; the change in share is the difference. The trips moved in a year
are minus the change in share times the members' trips in the band from 1 July 2025 to 30 June 2026, on the same days as
the window. This assumes that the summer effect holds all year. Growth is the change in log trips per week of each type
from before to after, in 2025 less the comparison year, expressed as percent. The 95 percent intervals come from B
bootstrap samples of weeks, drawn within each period and year. Each window starts its own random generator from the same
seed, so the first window's results do not depend on the second."""
import numpy as np
import pandas as pd

from config import OUT, WORK

SRC = WORK / "trips-all"
EDGES = list(np.arange(0, 8.01, 0.5)) + [99]
BANDS = [(0, 1, "under 1 km"), (1, 2, "1 to 2 km"), (2, 3, "2 to 3 km"), (3, 5, "3 to 5 km"), (5, 99, "5 km or more")]
CAP = "2025-06-20"
COMPARE = {"2026": "2026-06-19", "2024": "2024-06-21"}
WINDOWS = {"six weeks, all days": (list(range(-6, 0)), list(range(1, 7)), False),
           "ten weeks, weekdays": (list(range(-10, 0)), list(range(1, 11)), True)}
YEAR = (pd.Timestamp("2025-07-01"), pd.Timestamp("2026-07-01"))
B = 1000


def load():
    """Members' trips by date, type of bicycle and distance band."""
    # the distances are computed in single precision, the precision of the coordinates in the trip records; the
    # precision decides the band of the few trips whose distance lies at the edge of a band
    xy = pd.read_csv(OUT / "stations.csv").set_index("station")[["lat", "lon"]].astype("float32")
    p = np.pi / 180
    parts = []
    for f in sorted(SRC.glob("*.pkl")):
        d = pd.read_pickle(f)
        s0, s1 = d.s0.astype(str), d.s1.astype(str)
        ok = s0.isin(xy.index) & s1.isin(xy.index)
        d, s0, s1 = d[ok], s0[ok], s1[ok]
        la0, lo0 = xy.lat.reindex(s0).to_numpy(), xy.lon.reindex(s0).to_numpy()
        la1, lo1 = xy.lat.reindex(s1).to_numpy(), xy.lon.reindex(s1).to_numpy()
        a = np.sin((la1 - la0) * p / 2) ** 2 + np.cos(la0 * p) * np.cos(la1 * p) * np.sin((lo1 - lo0) * p / 2) ** 2
        km = 2 * 6371 * np.arcsin(np.sqrt(a))
        d = d.assign(date=d.t0.dt.normalize(),
                     band=pd.cut(km, EDGES, right=False, labels=[f"{e:g}" for e in EDGES[:-1]]))
        d = d[d.member]
        parts.append(d.groupby(["date", "ebike", "band"], observed=True).size().rename("n"))
    d = pd.concat(parts).reset_index()
    lo = d.band.astype(str).astype(float)
    d["bandlab"] = ""
    for a, b, lab in BANDS:
        d.loc[(lo >= a) & (lo < b), "bandlab"] = lab
    return d.groupby(["date", "ebike", "bandlab"]).n.sum().reset_index()


def weekly(d, day0, pre, post):
    """Electric and classic trips per week k from day0, by band."""
    k = (d.date - pd.Timestamp(day0)).dt.days // 7
    s = d[(k >= pre[0]) & (k <= post[-1])].assign(k=k)
    return s.groupby(["bandlab", "k", "ebike"]).n.sum().unstack(fill_value=0)


def parts(w, pre, post):
    """Log change, after over before, of electric trips, classic trips and the log-odds of the electric share."""
    a, b = w.loc[w.index.isin(post)].sum(), w.loc[w.index.isin(pre)].sum()
    de, dc = np.log(a[True] / b[True]), np.log(a[False] / b[False])
    return de, dc, de - dc


def effects(t, c, pre, post):
    """Effect on the log-odds, on log electric and on log classic trips, and the change in share in points."""
    te, tc, tl = parts(t, pre, post)
    ce, cc, cl = parts(c, pre, post)
    did = tl - cl
    after = t.loc[t.index.isin(post)].sum()
    s = after[True] / after.sum()
    s0 = 1 / (1 + np.exp(-(np.log(s / (1 - s)) - did)))
    return did, te - ce, tc - cc, 100 * (s - s0)


def window(d, pre, post):
    """The rows of results for one window, against each comparison year."""
    rng = np.random.default_rng(7353)
    yr = d[(d.date >= YEAR[0]) & (d.date < YEAR[1])].groupby("bandlab").n.sum()
    T = weekly(d, CAP, pre, post)
    rows = []
    for cname, cday in COMPARE.items():
        C = weekly(d, cday, pre, post)
        draws = np.zeros(B)
        for _, _, lab in BANDS:
            t, c = T.loc[lab], C.loc[lab]
            est = effects(t, c, pre, post)
            bs = []
            for _ in range(B):
                pick = np.concatenate([rng.choice(pre, len(pre)), rng.choice(post, len(post))])
                pick_c = np.concatenate([rng.choice(pre, len(pre)), rng.choice(post, len(post))])
                bs.append(effects(t.loc[pick], c.loc[pick_c], pre, post))
            bs = np.array(bs)
            ci = np.percentile(bs, [2.5, 97.5], axis=0)
            n = yr[lab]
            draws += -bs[:, 3] / 100 * n
            rows.append({"compare": cname, "band": lab, "member_trips_year": n,
                         "share_pts": est[3], "share_lo": ci[0, 3], "share_hi": ci[1, 3],
                         "trips_moved_year": -est[3] / 100 * n,
                         "moved_lo": -ci[1, 3] / 100 * n, "moved_hi": -ci[0, 3] / 100 * n,
                         "classic_growth_pct": 100 * np.expm1(est[2]),
                         "classic_lo": 100 * np.expm1(ci[0, 2]), "classic_hi": 100 * np.expm1(ci[1, 2]),
                         "electric_growth_pct": 100 * np.expm1(est[1]),
                         "electric_lo": 100 * np.expm1(ci[0, 1]), "electric_hi": 100 * np.expm1(ci[1, 1])})
        tot = [r for r in rows if r["compare"] == cname]
        # total over bands: the interval comes from the sum of the bands' bootstrap draws
        rows.append({"compare": cname, "band": "all bands", "member_trips_year": sum(r["member_trips_year"] for r in tot),
                     "trips_moved_year": sum(r["trips_moved_year"] for r in tot),
                     "moved_lo": np.percentile(draws, 2.5), "moved_hi": np.percentile(draws, 97.5)})
    return pd.DataFrame(rows)


def main():
    d = load()
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    for i, (_, (pre, post, weekdays)) in enumerate(WINDOWS.items()):
        dw = d[d.date.dt.dayofweek < 5] if weekdays else d
        r = window(dw, pre, post)
        r.round(3).to_csv(OUT / ("switching.csv" if i == 0 else "switching-tenweek.csv"), index=False)
        if i == 0:
            print(f"members, cap of {CAP}, weeks -6..-1 against 1..6; trips a year from {YEAR[0].date()} to "
                  f"{(YEAR[1] - pd.Timedelta(days=1)).date()}; 95 percent intervals from {B} bootstrap samples of weeks")
            print("share_pts: change in the electric share (percentage points); trips_moved_year: trips a year moved "
                  "from electric to classic; growth: percent beyond the comparison year")
            print("the interval of the total over bands comes from the sum of the bands' bootstrap draws\n")
        else:
            print(f"the same on weekdays only, weeks {pre[0]}..{pre[-1]} against {post[0]}..{post[-1]}, the window of "
                  f"the usage counts; trips a year are weekday trips\n")
        for cname in COMPARE:
            print(f"comparison year {cname}:")
            print(r[r["compare"] == cname].drop(columns="compare").round(1).to_string(index=False))
            tot = r[(r["compare"] == cname) & (r["band"] == "all bands")].iloc[0]
            print(f"all bands, percent of members' trips in the year: {100 * tot.trips_moved_year / tot.member_trips_year:.2f} "
                  f"({100 * tot.moved_lo / tot.member_trips_year:.2f} to {100 * tot.moved_hi / tot.member_trips_year:.2f})")
            print()


if __name__ == "__main__":
    main()
