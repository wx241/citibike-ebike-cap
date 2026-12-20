"""Estimate the effect of the lower speed with the ten-week design. The effect is the change at 20 June 2025 in the gap
between electric and classic trip times, net of the same weeks of 2024, in New York and net of the four control systems,
with the checks of the effect.

    python tenweek_design.py > outputs/tenweek-results.txt

Reads WORK/control-cities-routes-*.pkl (control_cities.py): for each system and year, each route with at least three
electric and three classic trips by members in the ten weeks before and the ten weeks after the Friday nearest 20 June,
with its change in the gap of mean log trip times (after minus before), its weight (the harmonic mean of the four
counts) and its distance.
Writes OUT/tenweek-effects.csv (the effect by band, read by hours.py), OUT/tenweek-weights.csv (the precision weights of
the controls, read by shock_interval.py), OUT/tenweek-checks.csv, and prints the results.

The estimates are in logarithms of the ratio of times, for each distance band. c(s, y) is the weighted mean change of
system s in year y. New York net of 2024 is c(NY, 2025) - c(NY, 2024). The effect of the cap is that less the mean over
the four controls (Jersey City, Washington, Boston, San Francisco) of c(s, 2025) - c(s, 2024), each control weighted by
the inverse of the bootstrap variance of its change, the same estimator in every band. Precision weights give Jersey
City little weight on routes of 3 to 8 km, where its few routes make it noisy. The program also reports the effect with
the controls weighted equally. All estimates are reported as 100 * (exp(.) - 1) percent, with 95 percent intervals from
B bootstrap samples of routes drawn independently by system and year.

The checks take the mean of 2024 and 2026 as the base year, measure New York's change in 2026 less its change in 2024,
two years without a new cap, and leave each control out in turn.
"""
import numpy as np
import pandas as pd

from config import OUT
import network

BANDS = [(0.5, 1.5, "0.5 to 1.5 km"), (1.5, 3.0, "1.5 to 3 km"), (3.0, 8.0, "3 to 8 km")]
CONTROLS = ["Jersey City", "Washington", "Boston", "San Francisco"]
B = 1000


def pct(x):
    return 100 * np.expm1(x)


def main():
    rng = np.random.default_rng(20250620)
    routes = pd.read_pickle(network.store("control-cities-routes"))
    est, draws = {}, {}
    for (system, year), (rc, _, _) in routes.items():
        for lo, hi, lab in BANDS:
            b = rc[(rc.km >= lo) & (rc.km < hi)]
            ch, wt = b.change.to_numpy(), b.weight.to_numpy()
            est[(system, year, lab)] = np.average(ch, weights=wt)
            idx = rng.integers(0, len(b), (B, len(b)))
            draws[(system, year, lab)] = (ch[idx] * wt[idx]).sum(axis=1) / wt[idx].sum(axis=1)
    rows, effects, plac, weights = [], [], [], []
    for _, _, lab in BANDS:
        ny = est[("New York", 2025, lab)] - est[("New York", 2024, lab)]
        ny_d = draws[("New York", 2025, lab)] - draws[("New York", 2024, lab)]
        c = np.mean([est[(s, 2025, lab)] - est[(s, 2024, lab)] for s in CONTROLS])
        c_d = np.mean([draws[(s, 2025, lab)] - draws[(s, 2024, lab)] for s in CONTROLS], axis=0)
        trip, trip_d = ny - c, ny_d - c_d
        for name, e, d in (("New York net of 2024", ny, ny_d), ("mean of the four controls net of 2024", c, c_d),
                           ("New York net of 2024, net of the controls weighted equally", trip, trip_d)):
            rows.append({"band": lab, "estimate": name, "pct": pct(e), "lo": pct(np.percentile(d, 2.5)),
                         "hi": pct(np.percentile(d, 97.5))})
        for s in CONTROLS + ["New York"]:
            plac.append({"band": lab, "system": s, "change_pct": pct(est[(s, 2025, lab)] - est[(s, 2024, lab)])})
        # the effect: New York net of 2024 and of the controls weighted by the inverse of their bootstrap variance
        wv = np.array([1 / (draws[(s, 2025, lab)] - draws[(s, 2024, lab)]).var() for s in CONTROLS])
        wv = wv / wv.sum()
        cw = sum(wi * (est[(s, 2025, lab)] - est[(s, 2024, lab)]) for wi, s in zip(wv, CONTROLS))
        cw_d = sum(wi * (draws[(s, 2025, lab)] - draws[(s, 2024, lab)]) for wi, s in zip(wv, CONTROLS))
        lo, hi = pct(np.percentile(ny_d - cw_d, 2.5)), pct(np.percentile(ny_d - cw_d, 97.5))
        rows.append({"band": lab, "estimate": "New York net of 2024, net of the controls weighted by precision (the "
                     "effect)", "pct": pct(ny - cw), "lo": lo, "hi": hi})
        effects.append({"band": lab, "log_effect": ny - cw, "effect_pct": pct(ny - cw), "lo": lo, "hi": hi})
        weights.extend({"band": lab, "system": s, "weight": wi} for s, wi in zip(CONTROLS, wv))
    R = pd.DataFrame(rows)
    pd.DataFrame(effects).to_csv(OUT / "tenweek-effects.csv", index=False)
    pd.DataFrame(weights).round(4).to_csv(OUT / "tenweek-weights.csv", index=False)
    pd.set_option("display.width", 200)
    print("the change at 20 June in the gap between members' electric and classic trip times, ten weeks before against "
          "ten after, net of the same weeks of 2024, percent (95 percent interval from bootstrap samples of routes):")
    print(R.round(2).to_string(index=False))
    print("\nthe effect (New York net of 2024 and of the controls weighted by precision): "
          + ", ".join(f"{e['band']} {e['effect_pct']:.2f}%" for e in effects))
    P = pd.DataFrame(plac)
    print("\neach system's own change net of 2024, percent:")
    print(P.pivot(index="system", columns="band", values="change_pct").round(2).to_string())
    print("\nthe same with 95 percent intervals from bootstrap samples of routes, percent:")
    for s in ["New York"] + CONTROLS:
        cells = []
        for _, _, lab in BANDS:
            d = draws[(s, 2025, lab)] - draws[(s, 2024, lab)]
            e = est[(s, 2025, lab)] - est[(s, 2024, lab)]
            cells.append(f"{lab} {pct(e):.2f} [{pct(np.quantile(d, 0.025)):.2f}, {pct(np.quantile(d, 0.975)):.2f}]")
        print(f"  {s}: " + "; ".join(cells))

    def change(s, lab, base):
        """System s's change in 2025 less its change in the base year(s), estimate and bootstrap draws."""
        bases = (2024, 2026) if base == "mean of 2024 and 2026" else (base,)
        e = est[(s, 2025, lab)] - np.mean([est[(s, y, lab)] for y in bases])
        d = draws[(s, 2025, lab)] - np.mean([draws[(s, y, lab)] for y in bases], axis=0)
        return e, d

    print("\nchecks, percent (95 percent interval from bootstrap samples of routes, which leave out shocks common to a "
          "system and year):")
    out = []
    for _, _, lab in BANDS:
        # the controls weighted by the inverse of their bootstrap variance, against 2024, with the weights
        ch = {s: change(s, lab, 2024) for s in CONTROLS}
        w = np.array([1 / ch[s][1].var() for s in CONTROLS])
        w = w / w.sum()
        cw = sum(wi * ch[s][0] for wi, s in zip(w, CONTROLS))
        cw_d = sum(wi * ch[s][1] for wi, s in zip(w, CONTROLS))
        ny, ny_d = change("New York", lab, 2024)
        out.append({"band": lab, "check": "net of the controls weighted by precision", "pct": pct(ny - cw),
                    "lo": pct(np.percentile(ny_d - cw_d, 2.5)), "hi": pct(np.percentile(ny_d - cw_d, 97.5)),
                    "note": "weights " + ", ".join(f"{s} {wi:.2f}" for s, wi in zip(CONTROLS, w))})
        # the mean of 2024 and 2026 as the base year, New York alone and net of the controls weighted equally
        base = "mean of 2024 and 2026"
        ny_b, ny_bd = change("New York", lab, base)
        cb = np.mean([change(s, lab, base)[0] for s in CONTROLS])
        cb_d = np.mean([change(s, lab, base)[1] for s in CONTROLS], axis=0)
        out.append({"band": lab, "check": f"New York against {base}", "pct": pct(ny_b),
                    "lo": pct(np.percentile(ny_bd, 2.5)), "hi": pct(np.percentile(ny_bd, 97.5)), "note": ""})
        out.append({"band": lab, "check": f"New York against {base}, net of the controls", "pct": pct(ny_b - cb),
                    "lo": pct(np.percentile(ny_bd - cb_d, 2.5)), "hi": pct(np.percentile(ny_bd - cb_d, 97.5)),
                    "note": ""})
        # a placebo in time: New York's change in 2026 less its change in 2024, two years without a new cap
        e = est[("New York", 2026, lab)] - est[("New York", 2024, lab)]
        d = draws[("New York", 2026, lab)] - draws[("New York", 2024, lab)]
        out.append({"band": lab, "check": "placebo in time: New York 2026 less 2024", "pct": pct(e),
                    "lo": pct(np.percentile(d, 2.5)), "hi": pct(np.percentile(d, 97.5)), "note": ""})
        # each control left out in turn, the others weighted equally
        for s in CONTROLS:
            rest = [c for c in CONTROLS if c != s]
            cr = np.mean([change(c, lab, 2024)[0] for c in rest])
            cr_d = np.mean([change(c, lab, 2024)[1] for c in rest], axis=0)
            out.append({"band": lab, "check": f"net of the controls without {s}", "pct": pct(ny - cr),
                        "lo": pct(np.percentile(ny_d - cr_d, 2.5)), "hi": pct(np.percentile(ny_d - cr_d, 97.5)),
                        "note": ""})
    Q = pd.DataFrame(out)
    Q.round(2).to_csv(OUT / "tenweek-checks.csv", index=False)
    pd.set_option("display.max_colwidth", 80)
    print(Q.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
