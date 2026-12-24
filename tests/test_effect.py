"""The effect on trip time: a known slowdown, planted in made-up raw files, must come back from the programs."""
import numpy as np
import pandas as pd
import pytest

import control_cities as cc
from config import RAW
from made_up import FILES, FRIDAY, lat, run, trip, write_month, write_trips

# stations at these distances (km) from the first station; the routes from and to it fill the three bands
STATIONS = {"0.5 to 1.5 km": (0.8, 1.2), "1.5 to 3 km": (2.0, 2.6), "3 to 8 km": (4.0, 6.0)}
PLANTED = {"0.5 to 1.5 km": 1.02, "1.5 to 3 km": 1.03, "3 to 8 km": 1.05}   # electric trip times in New York, 2025
USUAL = 1.010      # the usual change of electric trip times from spring to summer, every system and year
SHARED = 1.015     # a change of electric trip times in 2025 in every system
CLASSIC = 1.040    # a change of classic trip times in 2025, on top, that electric trips share
MONTHS = [f"{y}{m:02d}" for y in FRIDAY for m in range(4, 10)]


def made_up_trips(system, planted):
    """Trips on the first, one middle and the last day of each period, with noise that sums to zero over the routes of a band, and
    trips that the programs must leave out, whose times would spoil the estimate."""
    rows = []
    for year, friday in FRIDAY.items():
        days = {False: (-70, -36, -1), True: (7, 55, 76)}
        for band, stations in STATIONS.items():
            routes = [(0, k) for k in stations] + [(k, 0) for k in stations]
            for (a, b), noise in zip(routes, (0.004, -0.004, 0.009, -0.009)):
                for post in (False, True):
                    for day in days[post]:
                        t = friday + pd.Timedelta(days=day, hours=9)
                        km = max(a, b)
                        electric, classic = 4.0 * km + 1, 5.0 * km + 1
                        if post:
                            electric *= USUAL * np.exp(noise)
                            if year == 2025:
                                electric *= SHARED * CLASSIC * (planted[band] if planted else 1)
                                classic *= CLASSIC
                        rows += [trip(t, electric, a, b), trip(t, classic, a, b, "classic_bike")]
                # left out: the week from the Friday, the weeks outside the periods, casual riders, an unknown station
                for day in (-71, 0, 6, 77):
                    rows.append(trip(friday + pd.Timedelta(days=day, hours=9), 80, a, b))
                t = friday + pd.Timedelta(days=20, hours=9)
                rows += [trip(t, 80, a, b, rider="casual"), trip(t, 0.5, a, b), trip(t, 91, a, b),
                         trip(t, 80, a, b, end_station_id=None), trip(t, 80, a, b, "docked_bike")]
        # left out of every band: a round trip, a route under 0.5 km and a route of 8 km or more
        for post, minutes in ((False, 5), (True, 50)):
            for day in days[post]:
                t = friday + pd.Timedelta(days=day, hours=9)
                rows.append(trip(t, minutes, 0, 0))
                for km in (0.3, 9.0):
                    rows += [trip(t, minutes, 0, km), trip(t, 10, 0, km, "classic_bike"),
                             trip(t, 10, km, 0, "classic_bike")]
    return rows


@pytest.mark.parametrize("planted", [PLANTED, None], ids=["planted slowdown", "no slowdown"])
def test_planted_slowdown_is_recovered(tmp_path, planted):
    for system in FILES:
        write_trips(tmp_path / "raw", system, made_up_trips(system, planted if system == "New York" else None), MONTHS)
    run("control_cities.py", tmp_path)
    run("tenweek_design.py", tmp_path)
    table = pd.read_csv(tmp_path / "out" / "tenweek-effects.csv").set_index("band")
    effect = table.effect_pct
    # hours.py reads the effect in logarithms, so both columns must be right
    assert (100 * np.expm1(table.log_effect)).to_numpy() == pytest.approx(effect.to_numpy())
    for band in PLANTED:
        expected = 100 * (planted[band] - 1) if planted else 0
        assert effect[band] == pytest.approx(expected, abs=1e-4)
    table = pd.read_csv(tmp_path / "out" / "control-cities.csv").set_index(["system", "year", "band"])
    assert (table.routes == 4).all()
    # the change of each system and year on its own, before anything is subtracted
    assert table.gap_change_pct["Boston", 2024, "3 to 8 km"] == pytest.approx(100 * (USUAL - 1), abs=1e-3)
    assert table.gap_change_pct["Boston", 2025, "3 to 8 km"] == pytest.approx(100 * (USUAL * SHARED - 1), abs=1e-3)


def test_change_and_weight_of_a_route_by_hand():
    """Two routes worked by hand. The first has 3, 4, 6 and 12 trips, so its weight is 4 / (1/3 + 1/4 + 1/6 + 1/12)
    = 4.8. Its electric trips go from 10 to 11 minutes and its classic trips from 12 to 12.6. The second has only two
    classic trips after, so it does not enter."""
    cells = [("A", "B", False, True, 3, 10.0), ("A", "B", False, False, 4, 12.0), ("A", "B", True, True, 6, 11.0),
             ("A", "B", True, False, 12, 12.6), ("B", "A", False, True, 9, 10.0), ("B", "A", False, False, 9, 12.0),
             ("B", "A", True, True, 9, 11.0), ("B", "A", True, False, 2, 12.6)]
    r = pd.DataFrame(cells, columns=["start_station_id", "end_station_id", "post", "ebike", "n", "minutes"])
    r["sum_lt"] = r.n * np.log(r.minutes)
    r = r.set_index(["start_station_id", "end_station_id", "post", "ebike"])[["n", "sum_lt"]]
    xy = pd.DataFrame({"lat": [40.60, 40.62], "lng": [-74.0, -74.0]}, index=["A", "B"])
    out = cc.route_changes("New York", r, xy)
    assert len(out) == 1
    assert out.weight[0] == pytest.approx(4.8)
    assert np.exp(out.change[0]) == pytest.approx((11.0 / 12.6) / (10.0 / 12.0))
    assert out.km[0] == pytest.approx(2.2239, abs=1e-4)


def test_fast_share_by_hand():
    """On a route of 4 km, 24 km/h is 10 minutes. Two of four electric trips before and one of four after take less.
    Classic trips do not count, and neither does a fast trip on a route of 1 km."""
    xy = pd.DataFrame({"lat": [lat(0), lat(4), lat(1)], "lng": [-74.0] * 3}, index=["A", "B", "C"])
    rows = [("A", "B", False, True, m) for m in (9.0, 9.9, 10.1, 15.0)]
    rows += [("A", "B", True, True, m) for m in (9.9, 10.1, 12.0, 15.0)]
    rows += [("A", "B", False, False, 9.0), ("A", "C", False, True, 1.5)]
    f = pd.DataFrame(rows, columns=["start_station_id", "end_station_id", "post", "ebike", "mins"])
    share, n = cc.fast_share("New York", f, xy)
    assert (share[False], share[True], n) == (50.0, 25.0, 8)


def test_a_trip_in_two_monthly_files_counts_once():
    t = pd.Timestamp("2030-05-31 23:55")
    write_month(RAW, "Boston", "203005", [trip(t, 10, 0, 2, ride_id="both"), trip(t, 2, 0, 2, ride_id="may")])
    write_month(RAW, "Boston", "203006", [trip(t, 10, 0, 2, ride_id="both"),
                                          trip(t + pd.Timedelta(days=1), 10, 0, 2, ride_id="june")])
    ids = [i for ym in ("203005", "203006") for d in cc.month("Boston", ym) for i in d.ride_id]
    assert sorted(ids) == ["both", "june", "may"]
