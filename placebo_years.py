"""Measure the change at the Friday nearest 20 June in the gap between electric and classic trip times in 2021, 2022 and
2023, years without a new cap, to measure the shocks common to a system and year.

    python placebo_years.py > outputs/placebo-years-results.txt

Reads the monthly trip files of April to September of 2021 to 2023 from RAW (see README.md) for New York, Jersey City,
Washington and San Francisco. New York's months of these years come from the yearly archives of Citi Bike. Boston is
left out for these years, because its files of 2021 and 2022 carry no type of bicycle and in 2023 every trip is a
docked bicycle.
Writes WORK/placebo-years-routes-*.pkl, a store in the format of control_cities.py: for each system and year, the routes
with their change in the gap, the shares of fast trips before and after and their count. A later run reuses the store.
Writes OUT/placebo-years.csv and prints the change by distance band.

The method is that of control_cities.py, whose functions this program uses. The Friday nearest 20 June is 18 June 2021,
17 June 2022 and 23 June 2023. Jersey City had almost no electric bicycles in 2021 (7 routes), so that year is kept but
too thin to use; shock_interval.py leaves it out.
"""
import numpy as np
import pandas as pd

import control_cities as cc
import network
from config import OUT, WORK

YEARS = {2021: "2021-06-18", 2022: "2022-06-17", 2023: "2023-06-23"}
SYSTEMS = ["New York", "Jersey City", "Washington", "San Francisco"]
STORE = network.store("placebo-years-routes")


def main():
    keep = cc.build(STORE, SYSTEMS, YEARS)
    rows = []
    for system in SYSTEMS:
        for year in YEARS:
            rc, share, nfast = keep[(system, year)]
            for lo, hi, lab in cc.BANDS:
                b = rc[(rc.km >= lo) & (rc.km < hi)]
                est = (b.change * b.weight).sum() / b.weight.sum() if len(b) else float("nan")
                rows.append({"system": system, "year": year, "band": lab, "routes": len(b),
                             "gap_change_pct": 100 * np.expm1(est),
                             "fast_before_pct": share[False], "fast_after_pct": share[True], "electric_trips_2km": nfast})
    R = pd.DataFrame(rows)
    R.round(3).to_csv(OUT / "placebo-years.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nchange at the Friday nearest 20 June in the gap between electric and classic trip times on the same routes, "
          "members, weeks -10..-1 against 1..10, percent:")
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
