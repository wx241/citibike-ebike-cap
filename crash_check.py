"""A check against the police crash records: did injuries to e-bike riders in New York City change at the cap or at
the citywide rule, relative to injuries to riders of pedal bicycles?

    python crash_check.py > OUT/crash-check-results.txt

Context: Citi Bike is owned and operated by Lyft; the City of New York directed Lyft to cap the pedal assist of the
electric bicycles at 15 mph from 20 June 2025, and a citywide rule limited all electric bicycles to 15 mph from 24
October 2025.

Data: CRASH/monthly.csv (NYPD Motor Vehicle Collisions, built by crash_build.py; CRASH is set in config.py). The counts cover every e-bike in the city, not only Citi Bike's, and crashes that police did not report
are missing. Citi Bike's bicycles cannot be identified. The period is January 2023 to May 2026; June 2026 is incomplete.

Model: for month m, y_m = ln(e-bike riders injured) - ln(bicycle riders injured) is regressed by ordinary least squares
on month-of-year effects, a linear trend, a step from July 2025 (the first full month of the cap) and a step from
November 2025 (the first full month of the citywide rule), with Newey-West errors over 3 months. The steps are
reported as 100 (exp - 1) percent. A second model uses e-bike crashes in Manhattan less those outside Manhattan,
since Citi Bike's riding is concentrated in Manhattan. The program also prints the injuries to e-bike riders in the year
before the cap.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import CRASH

SRC = CRASH / "monthly.csv"
CAP, RULE = pd.Period("2025-07", "M"), pd.Period("2025-11", "M")


def ols_nw(y, X, lags=3):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    Xi = np.linalg.pinv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    return b, np.sqrt(np.diag(Xi @ S @ Xi))


def fit(y, idx, label):
    mo = np.column_stack([(idx.month == k).astype(float) for k in range(1, 13)])
    trend = np.arange(len(idx), dtype=float)
    A = (idx >= CAP).astype(float)
    L = (idx >= RULE).astype(float)
    b, se = ols_nw(y, np.column_stack([mo, trend, A, L]))
    lo = lambda k: 100 * np.expm1(b[k] - 1.96 * se[k])
    hi = lambda k: 100 * np.expm1(b[k] + 1.96 * se[k])
    print(f"{label}: step at the cap {100 * np.expm1(b[-2]):+.1f}% [{lo(-2):+.1f}, {hi(-2):+.1f}]; "
          f"further step at the rule {100 * np.expm1(b[-1]):+.1f}% [{lo(-1):+.1f}, {hi(-1):+.1f}] "
          f"({len(y)} months)")
    return b


def main():
    d = pd.read_csv(SRC)
    d["m"] = pd.PeriodIndex(d.month, freq="M")
    d = d[d.m <= pd.Period("2026-05", "M")].set_index("m")
    idx = d.index
    b_ratio = fit(np.log(d.ebike_injured_rider / d.bicycle_injured_rider).to_numpy(), idx,
        "e-bike riders injured against bicycle riders injured, citywide")
    fit(np.log(d.ebike_crashes_manhattan / d.ebike_crashes_outside_manhattan).to_numpy(), idx,
        "e-bike crashes in Manhattan against e-bike crashes outside Manhattan")
    year = d[(d.index >= pd.Period("2024-06", "M")) & (d.index <= pd.Period("2025-05", "M"))]
    print(f"e-bike riders injured, June 2024 to May 2025: {int(year.ebike_injured_rider.sum()):,}; "
          f"killed: {int(year.ebike_killed_rider.sum())}")
    print(f"bicycle riders injured, the same months: {int(year.bicycle_injured_rider.sum()):,}")
    print(f"e-bike crashes, the same months: Manhattan {int(year.ebike_crashes_manhattan.sum()):,}, outside "
          f"Manhattan {int(year.ebike_crashes_outside_manhattan.sum()):,}")
    print(f"the step at the rule in injured e-bike riders a year, at the riders injured in the year before the cap: "
          f"{year.ebike_injured_rider.sum() * np.expm1(b_ratio[-1]):,.0f}")
    print(f"e-bike riders injured a month, {len(d)} months: {int(d.ebike_injured_rider.min())} to "
          f"{int(d.ebike_injured_rider.max())}")


if __name__ == "__main__":
    main()
