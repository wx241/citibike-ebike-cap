"""Compute the rider-hours that the effect of the ten-week design adds to electric trips in New York from July 2025 to
June 2026.

    python hours.py > outputs/hours-results.txt

Reads OUT/tenweek-effects.csv (tenweek_design.py), OUT/stations.csv (stations.py) and the months July 2025 to July 2026
of WORK/trips-all (extract_all.py).
Writes OUT/hours-by-band.csv (read by shock_interval.py and safety.py) and OUT/hours-totals.csv (read by safety.py),
and prints the hours. The totals give the observed electric hours of members and casual riders, from which safety.py
finds the fall in mean speed, and the added hours before the citywide rule of 24 October 2025, which the paper
reports.

The trips are every electric trip, by members and casual riders, that started from 1 July 2025 to 30 June 2026 and ran
between two different stations for 1 to 90 minutes. A trip that two adjacent extracts both hold is counted once
(repeats.py). A trip at a station without coordinates is dropped and counted.

The distance of a trip is the distance between its stations on the street network (network.py). A trip in a distance band (0.5 to 1.5 km, 1.5
to 3 km, 3 km or more) takes the band's effect s, as a proportion; trips of 8 km or more take the effect of routes of
3 to 8 km, and trips under 0.5 km take no effect. The time that the effect adds to a trip of observed time T is
T * s / (1 + s), the time beyond T / (1 + s). Members take the effect; casual riders take half the hours that the full effect would add to their trips; the totals with
casual riders at no effect and at the full effect are also given.
"""
import numpy as np
import pandas as pd

import repeats
from config import OUT, WORK
import network

SRC = WORK / "trips-all"
YEAR = (pd.Timestamp("2025-07-01"), pd.Timestamp("2026-07-01"))
BANDS = ["0.5 to 1.5 km", "1.5 to 3 km", "3 to 8 km"]
EDGES = [0.5, 1.5, 3.0]
LAW = pd.Timestamp("2025-10-24")   # the citywide rule against riding an electric bicycle faster than 15 mph


def trips():
    for f in sorted(SRC.glob("*.pkl")):
        if not "202506" < f.stem <= "202607":
            continue
        d = pd.read_pickle(f)
        d = d[d.ebike & (d.t0 >= YEAR[0]) & (d.t0 < YEAR[1])]
        d = repeats.drop_extract(d, f)
        yield f.stem, d


def main():
    eff = pd.read_csv(OUT / "tenweek-effects.csv", float_precision="round_trip").set_index("band")
    step = {lab: float(np.expm1(eff.loc[lab, "log_effect"])) for lab in BANDS}
    print("effect: " + ", ".join(f"{lab} {100 * step[lab]:.2f}%" for lab in BANDS))
    xy = pd.read_csv(OUT / "stations.csv").set_index("station")
    h = {(lab, who): 0.0 for lab in BANDS for who in ("members", "casual")}
    tot, prelaw = {"members": 0.0, "casual": 0.0}, {"members": 0.0, "casual": 0.0}
    cnt = {k: {"members": 0, "casual": 0} for k in ("trips", "under 0.5 km", "8 km or more", "no distance", "dropped")}
    for ym, d in trips():
        s0, s1 = d.s0.astype(str), d.s1.astype(str)
        ok = (s0.isin(xy.index) & s1.isin(xy.index)).to_numpy()
        for who, m in (("members", d.member.to_numpy()), ("casual", ~d.member.to_numpy())):
            cnt["dropped"][who] += int((m & ~ok).sum())
        d, s0, s1 = d[ok], s0[ok].to_numpy(), s1[ok].to_numpy()
        la0, lo0, la1, lo1 = (xy.lat.reindex(s0).to_numpy(), xy.lon.reindex(s0).to_numpy(),
                              xy.lat.reindex(s1).to_numpy(), xy.lon.reindex(s1).to_numpy())
        km = network.km("New York", la0, lo0, la1, lo1)
        band = np.searchsorted(EDGES, km, side="right") - 1             # -1 under 0.5 km; 2 for 3 km or more
        band[np.isnan(km)] = -1                                         # no street distance: no band, no effect
        T = d.dur.to_numpy() / 60
        mem = d.member.to_numpy()
        pre = (d.t0 < LAW).to_numpy()
        for who, sel in (("members", mem), ("casual", ~mem)):
            tot[who] += T[sel].sum() / 60
        for k, lab in enumerate(BANDS):
            s = step[lab]
            add = np.where(band == k, T * s / (1 + s), 0.0)
            h[(lab, "members")] += add[mem].sum() / 60
            h[(lab, "casual")] += add[~mem].sum() / 60
            prelaw["members"] += add[mem & pre].sum() / 60
            prelaw["casual"] += add[~mem & pre].sum() / 60
        for who, sel in (("members", mem), ("casual", ~mem)):
            cnt["trips"][who] += int(sel.sum())
            cnt["under 0.5 km"][who] += int((sel & (band < 0) & ~np.isnan(km)).sum())
            cnt["no distance"][who] += int((sel & np.isnan(km)).sum())
            cnt["8 km or more"][who] += int((sel & (km >= 8)).sum())
        print(f"  {ym}: {len(T):,} electric trips", flush=True)

    print(f"\nelectric trips started from {YEAR[0].date()} to {(YEAR[1] - pd.Timedelta(days=1)).date()}")
    for who in ("members", "casual"):
        print(f"{who}: {cnt['trips'][who]:,} trips; {cnt['under 0.5 km'][who]:,} under 0.5 km (no effect); "
              f"{cnt['no distance'][who]:,} without a street distance (no effect); "
              f"{cnt['8 km or more'][who]:,} of 8 km or more (effect of 3 to 8 km); {cnt['dropped'][who]:,} at "
              f"stations without coordinates (dropped)")
    rows = [{"band": lab, "effect_pct": 100 * step[lab], "members_hours": h[(lab, "members")],
             "casual_hours_at_full_effect": h[(lab, "casual")],
             "hours": h[(lab, "members")] + h[(lab, "casual")] / 2} for lab in BANDS]
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "hours-by-band.csv", index=False)
    mb, cs = H.members_hours.sum(), H.casual_hours_at_full_effect.sum()
    print("\nadded rider-hours a year by band (members at the effect, casual riders at half of it):")
    for r in rows:
        print(f"  {r['band']}: {r['hours']:,.0f} hours (members {r['members_hours']:,.0f}, casual riders at the full "
              f"effect {r['casual_hours_at_full_effect']:,.0f})")
    print(f"members {mb:,.0f} hours, {3600 * mb / cnt['trips']['members']:.1f} seconds per electric trip by a member; "
          f"casual riders at the full effect {cs:,.0f} hours")
    print(f"total, casual riders at half the effect: {mb + cs / 2:,.0f} hours; at no effect {mb:,.0f}; at the full "
          f"effect {mb + cs:,.0f}")
    pd.DataFrame([{"riders": who, "electric_hours": tot[who], "added_hours_before_law_at_full_effect_of_the_group": prelaw[who]}
                  for who in tot]).to_csv(OUT / "hours-totals.csv", index=False)
    print(f"observed electric hours: members {tot['members']:,.0f}, casual riders {tot['casual']:,.0f}; added hours "
          f"before 24 October 2025: {prelaw['members'] + prelaw['casual'] / 2:,.0f} (casual riders at half the effect)")


if __name__ == "__main__":
    main()
