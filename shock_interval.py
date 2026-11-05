"""Compute the interval of the effect and of the hours for shocks common to a system and year, measured from placebo
years, and the two rank tests.

    python shock_interval.py > outputs/shock-interval-results.txt

Reads WORK/control-cities-routes.pkl (control_cities.py, 2024 to 2026) and WORK/placebo-years-routes.pkl
(placebo_years.py, 2021 to 2023), the shares of fast trips in OUT/control-cities.csv and OUT/placebo-years.csv, the
precision weights of the controls in OUT/tenweek-weights.csv (tenweek_design.py) and the hours by band in
OUT/hours-by-band.csv (hours.py).
Writes OUT/shock-interval.csv and prints the placebos, the intervals and the rank tests.

For each system s and year y, c(s, y) is the weighted mean change of the routes in a band, as in
tenweek_design.py. A placebo is a change from one year to the next, D = c(s, y) - c(s, y - 1), in which neither year had
a new cap: New York 2021 to 2024, and each control for every pair of years it has. Boston has only 2024 to 2026 (its
earlier files carry no type of bicycle), and Jersey City starts in 2022 (it had almost no electric bicycles in 2021). A
band of a system and year with fewer than MIN_ROUTES routes is left out. Each placebo's variance is a shock part,
tau^2, the same for every system and year, plus its sampling variance from B bootstrap samples of routes. tau^2 is
estimated by restricted maximum likelihood, so that each placebo counts by its own sampling variance and a noisy one,
such as Jersey City's few long routes, counts little. The effect is a sum of year-on-year differences of five systems,
so its variance is tau^2 (1 + sum of w^2) plus its own bootstrap variance, where w are the precision weights of the
controls. The interval uses Student's t with the number of placebos less one degrees of freedom, and also with 4
degrees of freedom, one for each control system.

For the hours, H = sum over bands of k_b x_b, with k_b the band's hours divided by its effect. The shock standard
deviations are those of each band. Their correlation across bands cannot be corrected for sampling noise, because on
routes of 3 to 8 km the sampling variance exceeds the placebos' variance, so the hours are reported with shocks that
move all bands together, the widest case that the band variances allow, and also with independent shocks. The degrees
of freedom of the hours are those of the band with the fewest placebos.

A check measures the shocks directly on the scale of hours. Each of the placebos with all three bands gives h_p = sum
over bands of k_b d_pb, with sampling variance sum over bands of k_b^2 v_pb, and restricted maximum likelihood gives the
shock variance of that one series, tau_h^2, for New York's term. The controls' term keeps its exact form, the sum over
controls of ((k * w_s) . sd)^2 with the band shock standard deviations of the same placebos, since the weights differ
by band.

Two rank tests need no assumption about the shape of the shocks. The first compares New York's fall in the share of fast
trips in 2025 with every other system-year (Jersey City 2021 left out, as in the placebos). The second compares New
York's change from 2024 to 2025 in hours (each band's change times its hours per point of effect, summed) with every
placebo with all three bands.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from config import OUT, WORK

BANDS = [(0.5, 1.5, "0.5 to 1.5 km"), (1.5, 3.0, "1.5 to 3 km"), (3.0, 8.0, "3 to 8 km")]
LABS = [b[2] for b in BANDS]
CONTROLS = ["Jersey City", "Washington", "Boston", "San Francisco"]
MIN_ROUTES = 20
B = 1000


def pct(x):
    return 100 * np.expm1(x)


def reml_tau2(d, v, hi=100.0):
    """The shock variance by restricted maximum likelihood, d_p ~ N(mu, tau^2 + v_p), with mu profiled out; hi is the
    upper bound of the search, in the squared units of d."""
    def nll(t2):
        w = 1 / (t2 + v)
        mu = (w * d).sum() / w.sum()
        return 0.5 * (np.log(t2 + v).sum() + np.log(w.sum()) + (w * (d - mu) ** 2).sum())
    r = optimize.minimize_scalar(nll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-10 * hi})
    return r.x if nll(r.x) < nll(0.0) else 0.0


def interval(D, W, k, boot, df=None):
    """For each band: placebos, shock standard deviation, standard error of the effect and degrees of freedom; and the
    half-width of the 95 percent interval of the hours with independent shocks ("0") and shocks that move together
    ("1")."""
    out, sd = {}, []
    for lab, vb in zip(LABS, boot):
        d = D[D.band == lab]
        t2 = reml_tau2(d.d_pct.to_numpy(), d.samp_var.to_numpy())
        w = W[lab].reindex(CONTROLS).to_numpy()
        se = np.sqrt(t2 * (1 + (w ** 2).sum()) + vb)
        out[lab] = (len(d), np.sqrt(t2), se, df if df is not None else len(d) - 1)
        sd.append(np.sqrt(t2))
    sd = np.array(sd)
    dfh = df if df is not None else min(o[0] for o in out.values()) - 1
    tq = stats.t.ppf(0.975, dfh)
    half = {}
    for name, R in (("0", np.eye(3)), ("1", np.ones((3, 3)))):
        C = np.outer(sd, sd) * R
        var = k @ C @ k + sum((k * W.loc[s, LABS].to_numpy()) @ C @ (k * W.loc[s, LABS].to_numpy())
                              for s in CONTROLS) + (k ** 2 * boot).sum()
        half[name] = tq * np.sqrt(var)
    return out, half, dfh


def main():
    rng = np.random.default_rng(20211)
    routes = {key: v[0] for key, v in pd.read_pickle(WORK / "control-cities-routes.pkl").items()}
    for key, v in pd.read_pickle(WORK / "placebo-years-routes.pkl").items():
        routes[key] = v[0]
    est, draws = {}, {}
    for (system, year), rc in routes.items():
        if system == "Jersey City" and year == 2021:
            continue
        for lo, hi, lab in BANDS:
            b = rc[(rc.km >= lo) & (rc.km < hi)]
            if len(b) < MIN_ROUTES:
                continue
            ch, wt = b.change.to_numpy(), b.weight.to_numpy()
            est[(system, year, lab)] = np.average(ch, weights=wt)
            idx = rng.integers(0, len(b), (B, len(b)))
            draws[(system, year, lab)] = (ch[idx] * wt[idx]).sum(axis=1) / wt[idx].sum(axis=1)

    # the share of fast trips in every system-year, for the rank test
    fs = pd.concat([pd.read_csv(OUT / "control-cities.csv"), pd.read_csv(OUT / "placebo-years.csv")])
    fs = fs.drop_duplicates(["system", "year"]).set_index(["system", "year"])
    fs["log_ratio"] = np.log(fs.fast_after_pct / fs.fast_before_pct)

    # the placebos: consecutive years of one system, neither with a new cap
    rows = []
    for system in ["New York"] + CONTROLS:
        years = sorted({y for (s, y, _) in est if s == system})
        for y in years:
            if y - 1 not in years or (system == "New York" and 2025 in (y, y - 1)):
                continue
            for lab in LABS:
                a, b = (system, y, lab), (system, y - 1, lab)
                if a in est and b in est:
                    rows.append({"system": system, "y0": y - 1, "y1": y, "band": lab, "d_pct": pct(est[a] - est[b]),
                                 "samp_var": pct(draws[a] - draws[b]).var()})
    D = pd.DataFrame(rows)
    D["years"] = D.y0.astype(str) + " to " + D.y1.astype(str)

    # the effect, rebuilt from the same estimates as tenweek_design.py, and the hours per point of effect; the hours and
    # the effects are taken at the precision that hours.py prints them, whole hours and hundredths of a percent
    W = pd.read_csv(OUT / "tenweek-weights.csv").pivot(index="system", columns="band", values="weight")
    H = pd.read_csv(OUT / "hours-by-band.csv").set_index("band")
    steps, boot, k, hours = [], [], [], 0.0
    for lab in LABS:
        w = W[lab].reindex(CONTROLS).to_numpy()
        step = (est[("New York", 2025, lab)] - est[("New York", 2024, lab)]) - sum(
            wi * (est[(s, 2025, lab)] - est[(s, 2024, lab)]) for wi, s in zip(w, CONTROLS))
        step_d = (draws[("New York", 2025, lab)] - draws[("New York", 2024, lab)]) - sum(
            wi * (draws[(s, 2025, lab)] - draws[(s, 2024, lab)]) for wi, s in zip(w, CONTROLS))
        steps.append(pct(step))
        boot.append(pct(step_d).var())
        h = float(f"{H.loc[lab, 'hours']:.0f}")
        dl = float(f"{H.loc[lab, 'effect_pct']:.2f}")
        k.append(h / dl)
        hours += h
    k, boot = np.array(k), np.array(boot)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 80)
    print("placebos, the change from one year to the next in a system without a new cap, percent:")
    print(D.pivot_table(index=["system", "years"], columns="band", values="d_pct")[LABS].round(2).to_string())

    # the main interval
    res, half, dfh = interval(D, W, k, boot)
    O = pd.DataFrame([{"band": lab, "placebos": res[lab][0], "shock_sd_pct": res[lab][1], "effect_pct": st,
                       "bootstrap_se_pct": np.sqrt(vb), "se_pct": res[lab][2], "df": res[lab][3],
                       "lo": st - stats.t.ppf(0.975, res[lab][3]) * res[lab][2],
                       "hi": st + stats.t.ppf(0.975, res[lab][3]) * res[lab][2]}
                      for lab, st, vb in zip(LABS, steps, boot)])
    O.round(4).to_csv(OUT / "shock-interval.csv", index=False)
    print("\nthe effect with a 95 percent interval for shocks common to a system and year, measured from all "
          "placebos (shock variance by restricted maximum likelihood, Student's t):")
    print(O.round(2).to_string(index=False))
    r4, _, _ = interval(D, W, k, boot, 4)
    print("the same interval with 4 degrees of freedom: " + ", ".join(
        f"{lab} {st - stats.t.ppf(0.975, 4) * r4[lab][2]:.1f} to {st + stats.t.ppf(0.975, 4) * r4[lab][2]:.1f}"
        for lab, st in zip(LABS, steps)))
    print(f"\nhours {hours:,.0f}; 95 percent interval with shocks that move all bands together "
          f"{hours - half['1']:,.0f} to {hours + half['1']:,.0f}; with independent shocks across bands "
          f"{hours - half['0']:,.0f} to {hours + half['0']:,.0f}; {dfh} degrees of freedom")
    full = D.pivot_table(index=["system", "years"], columns="band", values="d_pct")[LABS].dropna()

    # the check: shocks measured directly on the scale of hours, from the placebos with all three bands
    Vfull = D.pivot_table(index=["system", "years"], columns="band", values="samp_var")[LABS].loc[full.index]
    h_p = full.to_numpy() @ k
    v_p = (Vfull.to_numpy() * k ** 2).sum(axis=1)
    tau_h2 = reml_tau2(h_p, v_p, hi=1e12)
    D17 = D.set_index(["system", "years"]).loc[full.index].reset_index()
    r17, h17, _ = interval(D17, W, k, boot)
    sd17 = np.array([r17[lab][1] for lab in LABS])
    ctrl = sum(((k * W.loc[s, LABS].to_numpy()) @ sd17) ** 2 for s in CONTROLS)
    var_h = tau_h2 + ctrl + (k ** 2 * boot).sum()
    df = len(full) - 1
    q = stats.t.ppf(0.975, df)
    print(f"\ncheck, shocks measured on the scale of hours from the {len(full)} placebos with all three bands: shock "
          f"standard deviation {np.sqrt(tau_h2):,.0f} hours; 95 percent interval at {df} degrees of freedom "
          f"{hours - q * np.sqrt(var_h):,.0f} to {hours + q * np.sqrt(var_h):,.0f}")

    # rank tests of existence
    lr = fs.drop(index=("Jersey City", 2021), errors="ignore").log_ratio.sort_values()
    rank = list(lr.index).index(("New York", 2025)) + 1
    print(f"\nrank test, the share of electric trips of 2 km or more faster than 20 km/h: New York's change in 2025 is "
          f"{lr[('New York', 2025)]:.2f} in logs ({fs.loc[('New York', 2025), 'fast_before_pct']:.2f} to "
          f"{fs.loc[('New York', 2025), 'fast_after_pct']:.2f} percent); rank {rank} of {len(lr)} system-years from the "
          f"largest fall, one-sided p = {rank / len(lr):.3f}; the next largest falls: "
          + ", ".join(f"{s} {y} {v:.2f}" for (s, y), v in lr.iloc[1:4].items()))
    ph = full.to_numpy() @ k
    ny = np.array([pct(est[("New York", 2025, lab)] - est[("New York", 2024, lab)]) for lab in LABS]) @ k
    n_ge = int((np.abs(ph) >= abs(ny)).sum())
    j = int(np.abs(ph).argmax())
    print(f"rank test, hours: New York's change from 2024 to 2025 gives {ny:,.0f} hours; placebos with at least that in "
          f"absolute value: {n_ge} of {len(ph)}; two-sided p = {(n_ge + 1) / (len(ph) + 1):.3f}; the largest placebo in "
          f"absolute value is {full.index[j][0]} {full.index[j][1]}, {ph[j]:,.0f} hours")


if __name__ == "__main__":
    main()
