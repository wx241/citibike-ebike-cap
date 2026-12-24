"""The variance of the system-wide shocks and the interval of the effect, against formulas worked by hand."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import shock_interval as si


def test_shock_variance_with_equal_noise():
    """When every placebo has the same sampling variance v, the estimate is the sample variance less v."""
    d = np.array([1.0, -2.0, 3.0, 0.5, -1.5])
    assert si.reml_tau2(d, np.full(5, 0.7)) == pytest.approx(d.var(ddof=1) - 0.7, abs=1e-4)
    assert si.reml_tau2(d, np.full(5, 50.0)) == 0   # noise explains all of it


def test_shock_variance_of_levels_with_equal_noise():
    """The same with one mean for each system: the variance within systems less v, and its degrees of freedom."""
    c, g = np.array([1.0, 3.0, 2.0, 7.0, 10.0]), ["a", "a", "a", "b", "b"]
    within = (2.0 + 4.5) / 3
    s2, df = si.reml_levels(c, np.full(5, 0.4), g)
    assert (s2, df) == (pytest.approx(within - 0.4, abs=1e-4), 3)


def test_interval_of_the_effect():
    """The variance of the effect is tau^2 (1 + sum of squared weights) + its bootstrap variance."""
    d = np.array([1.0, -2.0, 3.0, 0.5, -1.5])
    D = pd.concat([pd.DataFrame({"band": lab, "d_pct": d, "samp_var": 0.7}) for lab in si.LABS])
    W = pd.DataFrame({lab: [0.1, 0.2, 0.3, 0.4] for lab in si.LABS}, index=si.CONTROLS)
    k, boot = np.array([10.0, 20.0, 30.0]), np.array([0.2, 0.3, 0.4])
    bands, half, df = si.interval(D, W, k, boot)
    tau2 = d.var(ddof=1) - 0.7
    n, sd, se, dfb = bands[si.LABS[0]]
    assert (n, dfb, df) == (5, 4, 4)
    assert se == pytest.approx(np.sqrt(tau2 * (1 + 0.01 + 0.04 + 0.09 + 0.16) + 0.2), abs=1e-4)
    # shocks that move the bands together add up before they are squared: (10 + 20 + 30)^2 against 10^2 + 20^2 + 30^2
    noise = 100 * 0.2 + 400 * 0.3 + 900 * 0.4
    q = stats.t.ppf(0.975, 4)
    assert half["1"] == pytest.approx(q * np.sqrt(tau2 * 3600 * 1.3 + noise), rel=1e-4)
    assert half["0"] == pytest.approx(q * np.sqrt(tau2 * 1400 * 1.3 + noise), rel=1e-4)
