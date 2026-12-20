"""Set the riders' added time against the deaths and injuries that the cap would need to prevent, and draw the figure.

    python safety.py > outputs/safety-results.txt

Reads OUT/hours-by-band.csv, OUT/hours-totals.csv (hours.py), OUT/hours-interval.csv (shock_interval.py) and
OUT/exposure-monthly.csv (exposure.py).
Writes OUT/safety.csv, OUT/safety.pdf and OUT/safety.jpg (600 dots per inch) and prints the results.

Values are in 2024 dollars, from the guidance of the US Department of Transportation of December 2025: a death
$13,700,000, an injury of unknown severity $238,500, and time spent walking or cycling $40.20 an hour. The lower value
of time, $20.10 an hour, is the guidance's value for personal travel in general.

The cost is the added rider-hours of a year (hours.py) times the value of time. The break-even is the number of deaths
a year, or else of injuries a year, whose value equals that cost. The range of the break-even comes from the interval of
the hours (shock_interval.py). That interval may include zero, and its lower end may be negative, a saving of time;
it is reported and drawn as it is.

The harm before the cap comes from the city's directive of 5 June 2025, as Gothamist reported it: 9 deaths and 1,170
injuries on Citi Bike electric bicycles since 2021. The count is taken to cover 1 January 2021 to 5 June 2025, 1,617
days or 4.43 years, which gives about 2.0 deaths and 264 injuries a year. The reports give no end date, so the period is an
assumption. The interval of the deaths a year is the exact Poisson interval of a count of 9. Electric riding grew over
those years, so a second baseline scales the yearly average to the electric trips of July 2025 to June 2026, at the same
harm per electric trip (exposure.py).

The deaths and injuries that the cap may prevent are predicted, not measured. The prediction uses the power model of
speed and harm of Nilsson: harm changes by the ratio of mean speeds raised to an exponent. The exponents are Elvik's
(2009) estimates, as reprinted in Table 1 of Elvik (2013), for fatalities and for all injured road users: those of
urban and residential roads (3.0 and 1.4) and of all roads (4.3 and 2.0). The model was
estimated on motor traffic and has not been tested on bicycles. The fall in mean speed is the added hours divided by the
observed electric hours of all riders in the year, since a trip's distance does not change. Trip time includes
stops, so the fall in trip speed understates the fall in riding speed. The cap cut mostly the fastest trips, whereas
the model uses the mean speed, so the prediction may err in either direction.
"""
import numpy as np
import pandas as pd

from config import OUT

VK, VU = 13.7e6, 238_500
VOT = {"$40.20 an hour": 40.20, "$20.10 an hour": 20.10}
YEARS = 1617 / 365.25   # 1 January 2021 to 5 June 2025, both days counted
DEATHS, INJURIES = 9, 1170
EXPONENTS = {"urban roads": (3.0, 1.4), "all roads": (4.3, 2.0)}


def poisson_interval(k, level=0.95):
    """Exact (Garwood) interval of a Poisson mean from a count k, by bisection."""
    def cdf(x, lam):
        term = total = np.exp(-lam)
        for i in range(1, x + 1):
            term *= lam / i
            total += term
        return total

    def solve(f, lo, hi):
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2
    a = (1 - level) / 2
    return (solve(lambda lam: a - (1 - cdf(k - 1, lam)), 1e-9, 10 * k + 10),
            solve(lambda lam: cdf(k, lam) - a, 1e-9, 10 * k + 10))


def main():
    hours = pd.read_csv(OUT / "hours-by-band.csv").hours.sum()
    hi_row = pd.read_csv(OUT / "hours-interval.csv").set_index("model").loc["reported"]
    h_lo, h_hi = hi_row.lo, hi_row.hi
    tot = pd.read_csv(OUT / "hours-totals.csv").set_index("riders")
    drop = hours / tot.electric_hours.sum()
    E = pd.read_csv(OUT / "exposure-monthly.csv", dtype={"month": str}).set_index("month")
    period = E.loc["202101":"202505", "electric_trips"].sum() + E.loc["202506", "to_5_june"]
    year = E.loc["202507":"202606", "electric_trips"].sum()
    scale = year / (period / YEARS)
    d_rate, i_rate = DEATHS / YEARS, INJURIES / YEARS
    d_lo, d_hi = (x / YEARS for x in poisson_interval(DEATHS))

    print(f"added rider-hours a year {hours:,.0f}, interval {h_lo:,.0f} to {h_hi:,.0f}"
          + ("; the interval includes zero" if h_lo <= 0 <= h_hi else ""))
    pre = tot.added_hours_before_law_at_full_effect_of_the_group
    h_pre = pre["members"] + pre["casual"] / 2
    print(f"of these, before the citywide rule of 24 October 2025: {h_pre:,.0f} hours, ${h_pre * 40.20 / 1e6:.2f} million "
          f"at $40.20 an hour, the value of {h_pre * 40.20 / VK:.2f} deaths or {h_pre * 40.20 / VU:.0f} injuries; after "
          f"that date riders could have saved the rest only by breaking the rule")
    print(f"fall in the mean speed of electric trips, all riders: {100 * drop:.2f} percent")
    print(f"harm before the cap, yearly average of the city's count: {d_rate:.2f} deaths a year (exact Poisson 95 "
          f"percent interval {d_lo:.2f} to {d_hi:.2f}) and {i_rate:.0f} injuries a year")
    print(f"the same at the electric trips of July 2025 to June 2026, at constant harm per trip (factor {scale:.3f}): "
          f"{d_rate * scale:.2f} deaths and {i_rate * scale:.0f} injuries a year\n")

    rows = []
    for vk, v in VOT.items():
        c, c_lo, c_hi = hours * v, h_lo * v, h_hi * v
        rows.append({"row": f"needed, {vk}", "deaths": c / VK, "deaths_lo": c_lo / VK, "deaths_hi": c_hi / VK,
                     "injuries": c / VU, "injuries_lo": c_lo / VU, "injuries_hi": c_hi / VU, "cost_usd": c})
        print(f"cost at {vk}: ${c / 1e6:.2f} million a year (${c_lo / 1e6:.2f} to ${c_hi / 1e6:.2f} million); "
              f"break-even {c / VK:.2f} deaths a year, one every {VK / c:.1f} years ({c_lo / VK:.2f} to {c_hi / VK:.2f}), "
              f"or {c / VU:.0f} injuries a year ({c_lo / VU:.0f} to {c_hi / VU:.0f})")
    print()
    for bk, sc in (("yearly average", 1.0), ("constant harm per trip", scale)):
        pred = {ek: ((1 - (1 - drop) ** ed) * d_rate * sc, (1 - (1 - drop) ** ei) * i_rate * sc)
                for ek, (ed, ei) in EXPONENTS.items()}
        (du, iu), (da, ia) = pred["urban roads"], pred["all roads"]
        rows.append({"row": f"predicted, {bk}", "deaths": du, "deaths_lo": du, "deaths_hi": da,
                     "injuries": iu, "injuries_lo": iu, "injuries_hi": ia,
                     "benefit_usd": du * VK + iu * VU, "benefit_usd_all_roads": da * VK + ia * VU})
        print(f"predicted prevention, {bk} baseline: urban roads {du:.2f} deaths and {iu:.1f} injuries a year "
              f"(${(du * VK + iu * VU) / 1e6:.2f} million); all roads {da:.2f} deaths and {ia:.1f} injuries "
              f"(${(da * VK + ia * VU) / 1e6:.2f} million)")
    rows.append({"row": "before the cap", "deaths": d_rate, "deaths_lo": d_lo, "deaths_hi": d_hi,
                 "injuries": i_rate, "injuries_lo": np.nan, "injuries_hi": np.nan,
                 "deaths_scaled": d_rate * scale, "injuries_scaled": i_rate * scale})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "safety.csv", index=False)
    c = hours * VOT["$40.20 an hour"]
    for bk in ("yearly average", "constant harm per trip"):
        r = R.set_index("row").loc[f"predicted, {bk}"]
        print(f"ratio of cost at $40.20 an hour to predicted benefit, {bk}: urban roads {c / r.benefit_usd:.2f}, "
              f"all roads {c / r.benefit_usd_all_roads:.2f}")
    figure(R)


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey, ink, ink2 = "#257de0", "#f47230", "#666666", "#191919", "#666666"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink, "font.family": "sans-serif"})
    R = R.set_index("row")
    spec = [  # row, label, colour, marker
        ("needed, $40.20 an hour", "Needed to equal the cost in time,\nat $40.20 an hour", blue, "o"),
        ("needed, $20.10 an hour", "Needed to equal the cost in time,\nat $20.10 an hour", blue, "s"),
        ("predicted, yearly average", "Predicted to be prevented,\nharm at the yearly average,\nurban roads to all roads", orange, "o"),
        ("predicted, constant harm per trip", "Predicted to be prevented,\nharm per trip held constant,\nurban roads to all roads", orange, "s"),
        ("before the cap", "On Citi Bike electric bicycles before the cap;\nhollow: scaled to the trips of 2025-26", grey, "D"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for ax, what, title in ((axes[0], "deaths", "Deaths a year"), (axes[1], "injuries", "Injuries a year")):
        for y, (row, _, col, mk) in enumerate(spec):
            r = R.loc[row]
            if row.startswith("predicted"):
                # two predictions, for urban roads (lower) and all roads (higher), drawn as one thick bar between
                # them; it is the range between two assumptions, not a confidence interval
                ax.plot([r[f"{what}_lo"], r[f"{what}_hi"]], [y, y], color=col, lw=6, solid_capstyle="butt")
                continue
            elif np.isfinite(r[f"{what}_lo"]):
                ax.plot([r[f"{what}_lo"], r[f"{what}_hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(r[what], y, mk, color=col, ms=6, mec="white", mew=1.5, zorder=3)
            if row == "before the cap":
                ax.plot(r[f"{what}_scaled"], y, mk, color="white", mec=col, mew=1.5, ms=6, zorder=3)
        ax.set_title(title, fontsize=9, color=ink, loc="left")
        low = min(0.0, np.nanmin(R[f"{what}_lo"].to_numpy(dtype=float)))
        ax.set_xlim(left=1.1 * low if low < 0 else 0)
        if low < 0:
            ax.axvline(0, color=ink2, lw=0.6)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(spec)), [s[1] for s in spec])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "safety.pdf")
    fig.savefig(OUT / "safety.jpg", dpi=600, pil_kwargs={"quality": 95})


if __name__ == "__main__":
    main()
