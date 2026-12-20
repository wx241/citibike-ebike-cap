"""Measure the use of electric bicycles by members in New York, as electric trips per weekday and as the electric
share, in the ten weeks before and after the cap, against the same weeks of 2024.

    python usage.py > outputs/usage-results.txt

Reads WORK/trips/YYYYMM.pkl (extract.py) through feasibility.load, March to September of 2024 and 2025.
Prints the results.

The program uses members' weekday trips in weeks -10..10 around the date of each year (Friday 20 June 2025, Friday 21
June 2024), with week 0 left out of both periods. For all trips and for each band of street distance (network.py), it gives
the electric share of trips and the trips per weekday by type of bicycle, ten weeks before and ten weeks after, and the
change in 2025 less the change in 2024.
"""
import pandas as pd

from feasibility import load

BANDS = [(0, 1.5, "under 1.5 km"), (1.5, 3, "1.5 to 3 km"), (3, 99, "3 km or more")]


def main():
    out = {}
    for y in (2025, 2024):
        d = load(y)
        d = d[d.week.between(-10, 10) & (d.week != 0)]
        d["after"] = d.week > 0
        days = d.groupby("after").day.nunique()
        for lo, hi, lab in [(0, 99, "all trips")] + BANDS:
            s = d[(d.km >= lo) & (d.km < hi)]
            n = s.groupby(["after", "ebike"]).size().unstack()
            share = n[True] / (n[True] + n[False])
            per_day = n.div(days, axis=0)
            out[(y, lab)] = dict(share_before=share[False], share_after=share[True],
                                 e_before=per_day.loc[False, True], e_after=per_day.loc[True, True],
                                 c_before=per_day.loc[False, False], c_after=per_day.loc[True, False])
    for lab in ["all trips"] + [b[2] for b in BANDS]:
        a, b = out[(2025, lab)], out[(2024, lab)]

        def ch(r):
            return 100 * (r["share_after"] - r["share_before"])

        def g(r, k):
            return 100 * (r[f"{k}_after"] / r[f"{k}_before"] - 1)

        print(f"{lab}:")
        for y, r in ((2025, a), (2024, b)):
            print(f"  {y}: electric share {100 * r['share_before']:.1f}% -> {100 * r['share_after']:.1f}% ; "
                  f"electric trips per weekday {r['e_before']:,.0f} -> {r['e_after']:,.0f} ({g(r, 'e'):+.1f}%), "
                  f"classic {r['c_before']:,.0f} -> {r['c_after']:,.0f} ({g(r, 'c'):+.1f}%)")
        print(f"  change in electric share, 2025 minus 2024: {ch(a) - ch(b):+.1f} percentage points; "
              f"growth of electric trips, 2025 minus 2024: {g(a, 'e') - g(b, 'e'):+.1f} points")


if __name__ == "__main__":
    main()
