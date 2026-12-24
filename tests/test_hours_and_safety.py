"""The added rider-hours, the break-even and the weekday counts, against sums worked by hand."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import feasibility
import usage
from made_up import LNG0, lat, run, trip, write_month

EFFECT = {"0.5 to 1.5 km": 0.02, "1.5 to 3 km": 0.03, "3 to 8 km": 0.05}


def test_added_hours_by_hand(tmp_path):
    """A trip that takes 63 minutes after a slowdown of 5 percent took 60 before, so it carries 3 added minutes. In the
    same way 51.5 minutes at 3 percent carry 1.5, and 20.4 at 2 percent carry 0.4."""
    out, src = tmp_path / "out", tmp_path / "work" / "trips-all"
    out.mkdir(parents=True), src.mkdir(parents=True)
    pd.DataFrame([{"band": b, "log_effect": np.log1p(s)} for b, s in EFFECT.items()]).to_csv(
        out / "tenweek-effects.csv", index=False)
    stations = (0, 0.3, 1.0, 2.0, 4.0, 9.0)
    pd.DataFrame({"station": [f"at {k}" for k in stations], "lat": [lat(k) for k in stations], "lon": LNG0}).to_csv(
        out / "stations.csv", index=False)
    before_rule, after_rule = pd.Timestamp("2025-10-23 23:00"), pd.Timestamp("2025-10-24 00:00")
    trips = [  # start, minutes, station, member, electric
        (before_rule, 63.0, 4.0, True, True),       # 3 minutes
        (after_rule, 63.0, 9.0, True, True),        # 3 minutes: 8 km or more takes the effect of 3 to 8 km
        (after_rule, 51.5, 2.0, True, True),        # 1.5 minutes
        (before_rule, 20.4, 1.0, True, True),       # 0.4 minutes
        (before_rule, 63.0, 4.0, False, True),      # casual: half of 3 minutes
        (before_rule, 30.0, 0.3, True, True),       # under 0.5 km: none
        (before_rule, 63.0, 4.0, True, False),      # classic: none
        (before_rule, 63.0, "unknown", True, True)]  # no position: dropped
    d = pd.DataFrame(trips, columns=["t0", "minutes", "to", "member", "ebike"])
    d = d.assign(dur=(60 * d.minutes).astype("float32"), s0="at 0", s1=[f"at {k}" for k in d.to])
    d[["t0", "dur", "ebike", "member", "s0", "s1"]].to_pickle(src / "202510.pkl")
    outside = d.assign(t0=pd.Timestamp("2025-06-30 12:00"))   # before the year starts
    outside[["t0", "dur", "ebike", "member", "s0", "s1"]].to_pickle(src / "202507.pkl")

    text = run("hours.py", tmp_path)
    h = pd.read_csv(out / "hours-by-band.csv").set_index("band")
    assert 60 * h.members_hours["3 to 8 km"] == pytest.approx(6.0, abs=1e-4)
    assert 60 * h.members_hours["1.5 to 3 km"] == pytest.approx(1.5, abs=1e-4)
    assert 60 * h.members_hours["0.5 to 1.5 km"] == pytest.approx(0.4, abs=1e-4)
    assert 60 * h.hours.sum() == pytest.approx(6.0 + 1.5 + 0.4 + 1.5, abs=1e-4)
    pre = pd.read_csv(out / "hours-totals.csv").set_index("riders").added_hours_before_law_at_full_effect_of_the_group
    assert 60 * pre["members"] == pytest.approx(3.4, abs=1e-4)
    assert "94.8 seconds per electric trip by a member" in text   # 7.9 minutes over 5 trips


def test_break_even_by_hand(tmp_path):
    """At 40.20 dollars an hour, 100,000 hours cost 4.02 million dollars, the value of 4.02 / 13.7 deaths or of
    4,020,000 / 238,500 injuries. The hours are 2 percent of 5 million electric hours, so on urban roads the model
    prevents 1 - 0.98 ** 3 of the deaths."""
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame({"band": ["a", "b"], "hours": [40_000, 60_000]}).to_csv(out / "hours-by-band.csv", index=False)
    pd.DataFrame({"model": ["reported"], "hours": [100_000], "lo": [-20_000], "hi": [220_000]}).to_csv(
        out / "hours-interval.csv", index=False)
    pd.DataFrame({"riders": ["members", "casual"], "electric_hours": [4e6, 1e6],
                  "added_hours_before_law_at_full_effect_of_the_group": [30_000, 20_000]}).to_csv(
        out / "hours-totals.csv", index=False)
    months = [f"{y}{m:02d}" for y in range(2021, 2027) for m in range(1, 13)]
    pd.DataFrame({"month": months, "electric_trips": 1000, "to_5_june": 0}).to_csv(
        out / "exposure-monthly.csv", index=False)
    run("safety.py", tmp_path)
    r = pd.read_csv(out / "safety.csv").set_index("row")
    need = r.loc["needed, $40.20 an hour"]
    assert need.deaths == pytest.approx(4.02 / 13.7)
    assert need.injuries == pytest.approx(4_020_000 / 238_500)
    assert (need.deaths_lo, need.deaths_hi) == pytest.approx((-0.2 * need.deaths, 2.2 * need.deaths))
    deaths_a_year = 9 / (1617 / 365.25)
    assert r.loc["predicted, yearly average"].deaths == pytest.approx((1 - 0.98 ** 3) * deaths_a_year)
    # deaths and injuries before the change are exactly the count over the years of the count
    assert r.loc["before the cap"].injuries == pytest.approx(1170 / (1617 / 365.25))


def test_weekday_counts_by_hand(tmp_path):
    """Each weekday of 2025 has 4 electric trips by members before and 6 after, and 2 classic trips throughout. In 2024
    the electric trips go from 4 to 5. Weekend trips, casual riders and the first week after the date do not count."""
    fridays = {2024: ("2024-06-21", 5), 2025: ("2025-06-20", 6)}
    for year, (friday, after) in fridays.items():
        friday = pd.Timestamp(friday)
        rows = {f"{year}{m:02d}": [trip(pd.Timestamp(f"{year}-{m:02d}-01 09:00"), 10, 0, 2, rider="casual")]
                for m in range(3, 10)}
        for day in range(-70, 77):
            t = friday + pd.Timedelta(days=day, hours=9)
            n = 4 if day < 0 else 50 if day < 7 else after
            if t.weekday() >= 5:
                n = 50
            new = [trip(t, 10, 0, 2)] * n + [trip(t, 12, 0, 2, "classic_bike"), trip(t, 12, 2, 0, "classic_bike")]
            rows[f"{t:%Y%m}"] += new + [trip(t, 10, 0, 2, rider="casual")] * 3
        for ym, r in rows.items():
            if ym[4:] == "03":   # a month needs one trip by a member
                r = r + [trip(pd.Timestamp(f"{year}-03-05 09:00"), 12, 0, 2, "classic_bike")]
            write_month(tmp_path / "raw", "New York", ym, r)
    months = [f"{y}{m:02d}" for y in fridays for m in range(3, 10)]
    run("extract.py", tmp_path, *months)
    # the bands of distance need trips in each of them, so only the first table is computed here
    old, bands = feasibility.WORK, usage.BANDS
    feasibility.WORK, usage.BANDS = tmp_path / "work", []
    try:
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            usage.main()
    finally:
        feasibility.WORK, usage.BANDS = old, bands
    text = text.getvalue()
    assert "2025: electric share 66.7% -> 75.0% ; electric trips per weekday 4 -> 6 (+50.0%), classic 2 -> 2 (+0.0%)" in text
    assert "2024: electric share 66.7% -> 71.4% ; electric trips per weekday 4 -> 5 (+25.0%), classic 2 -> 2 (+0.0%)" in text
