"""Electric bicycle trips in New York by month, 2021 to June 2026, to put the city's counts of harm on the exposure of
the year in which the cap's cost is measured.

    python exposure.py > outputs/exposure-results.txt

Writes OUT/exposure-monthly.csv (read by safety.py) and prints the counts.

The city's directive cited 9 deaths and 1,170 injuries on Citi Bike
electric bicycles "since 2021" (Gothamist, 5 June 2025). safety.py divides them by the 4.43 years from 1 January
2021 to the directive. Electric riding grew over those years, so the yearly average understates the harm to expect at
the volume of July 2025 to June 2026, when the cost of the cap is measured. This program counts the electric trips of
each month in the public trip records of New York (RAW/citibike; files of Jersey City left out), all riders, every
trip with rideable_type electric_bike, without other filters. The trips of 1 to 5 June 2025 are counted by day. A trip that two adjacent files both hold is counted once (repeats.py).

Every month from January 2021 carries the type of bicycle. A month without it would be given the count of February 2021,
and the output lists any such month; in the files read on 2026-10-07 there is none. The count here has no filter on
stations or duration, so it differs from the counts of hours.py, which keep trips between stations of 1 to 90 minutes.

Output: the electric trips from 1 January 2021 to 5 June 2025 (the period of the city's counts, as assumed), those of
July 2025 to June 2026, and the ratio of the second to the first divided by the years of the first. That ratio scales
the city's yearly average of harm to the volume of the year measured, if the harm per electric trip did not change.
"""
import io
import zipfile

import pandas as pd

from config import OUT, RAW

SRC = RAW / "citibike"
COUNT_END = pd.Timestamp("2025-06-06")   # counts assumed to run to the directive of 5 June 2025
YEARS = (COUNT_END - pd.Timestamp("2021-01-01")).days / 365.25   # 1 January 2021 to 5 June 2025, 1,617 days


def csv_streams(ym):
    """Yield the CSV streams of one month of New York trips."""
    y = int(ym[:4])
    if y <= 2023:
        outer = zipfile.ZipFile(SRC / f"{y}-citibike-tripdata.zip")
        inner = [n for n in outer.namelist() if n.endswith(f"{ym}-citibike-tripdata.zip") and "__MACOSX" not in n]
        if not inner:
            raise FileNotFoundError(ym)
        z = zipfile.ZipFile(io.BytesIO(outer.read(inner[0])))
    else:
        z = zipfile.ZipFile(SRC / f"{ym}-citibike-tripdata.zip")
    for n in z.namelist():
        if n.endswith(".csv") and "__MACOSX" not in n:
            yield z.open(n)


def count(ym, seen):
    """The electric trips of a month, and those to 5 June 2025, less the trips whose ride_id is in seen (held by the
    file of the month before); also the ride_ids of the trips that end after the month."""
    total, before_end, out = 0, 0, set()
    nxt = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01") + pd.offsets.MonthBegin(1)
    for f in csv_streams(ym):
        head = pd.read_csv(f, nrows=0).columns
        if "rideable_type" not in head:
            return None, None, set()
    for f in csv_streams(ym):
        d = pd.read_csv(f, usecols=["ride_id", "rideable_type", "started_at", "ended_at"])
        for c in ("started_at", "ended_at"):
            d[c] = pd.to_datetime(d[c], format="mixed")
        out |= set(d.ride_id[d.ended_at >= nxt])
        d = d[~d.ride_id.isin(seen)]
        e = d.rideable_type == "electric_bike"
        total += int(e.sum())
        if ym == "202506":
            before_end += int((e & (d.started_at < COUNT_END)).sum())
    return total, before_end, out


def main():
    months = [f"{y}{m:02d}" for y in range(2021, 2027) for m in range(1, 13) if f"{y}{m:02d}" <= "202606"]
    rows, seen = [], set()
    for ym in months:
        n, early, seen = count(ym, seen)
        rows.append({"month": ym, "electric_trips": n, "to_5_june": early})
        print(f"  {ym}: {n if n is not None else 'no type of bicycle'}", flush=True)
    m = pd.DataFrame(rows).set_index("month")
    assumed = m.electric_trips.isna()
    m.loc[assumed, "electric_trips"] = m.loc["202102", "electric_trips"]
    m.to_csv(OUT / "exposure-monthly.csv")
    period = m.loc[(m.index >= "202101") & (m.index <= "202505"), "electric_trips"].sum() + m.loc["202506", "to_5_june"]
    year = m.loc[(m.index >= "202507") & (m.index <= "202606"), "electric_trips"].sum()
    print(f"\nmonths without a type of bicycle, given the count of February 2021: {', '.join(m.index[assumed])}")
    print(f"electric trips, 1 January 2021 to 5 June 2025: {period:,.0f} ({period / YEARS:,.0f} a year over {YEARS} years)")
    print(f"electric trips, July 2025 to June 2026: {year:,.0f}")
    scale = year / (period / YEARS)
    print(f"scaling of the yearly harm to the volume of the year measured: {scale:.3f}")
    print(f"at constant harm per electric trip: {9 / YEARS * scale:.2f} deaths and {1170 / YEARS * scale:.0f} injuries a "
          f"year, against {9 / YEARS:.2f} and {1170 / YEARS:.0f} at the yearly average")


if __name__ == "__main__":
    main()
