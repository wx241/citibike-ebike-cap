"""Extract the weekday trips of Citi Bike members in New York from the monthly trip files into compact pickles.

    python extract.py 202403 202404 ... 202409 202503 ... 202509

Reads RAW/citibike/YYYYMM-citibike-tripdata.zip for each month given.
Keeps members' trips on weekdays (Monday to Friday) that start and end at two different known stations and last 1 to
90 minutes.
Writes WORK/trips/YYYYMM.pkl with the columns t0 (start time), dur (seconds, float32), ebike (True for an electric
bicycle), s0 and s1 (start and end station names, categorical) and la0, lo0, la1, lo1 (start and end coordinates,
float32). A month whose pickle exists is skipped.
"""
import sys
import zipfile

import pandas as pd

from config import RAW, WORK

SRC = RAW / "citibike"
OUT = WORK / "trips"
COLS = ["rideable_type", "started_at", "ended_at", "start_station_name", "end_station_name",
        "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]


def month(ym):
    out = OUT / f"{ym}.pkl"
    if out.exists():
        return print(f"{ym}: exists")
    parts = []
    with zipfile.ZipFile(SRC / f"{ym}-citibike-tripdata.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n):
            c = pd.read_csv(z.open(name), usecols=COLS, dtype={"start_station_name": str, "end_station_name": str})
            c = c[(c.member_casual == "member")].dropna(subset=["start_station_name", "end_station_name"])
            c = c[c.start_station_name != c.end_station_name]
            t0, t1 = pd.to_datetime(c.started_at, format="mixed"), pd.to_datetime(c.ended_at, format="mixed")
            dur = (t1 - t0).dt.total_seconds()
            keep = (t0.dt.weekday < 5) & dur.between(60, 90 * 60)
            parts.append(pd.DataFrame({
                "t0": t0[keep], "dur": dur[keep].astype("float32"), "ebike": (c.rideable_type[keep] == "electric_bike"),
                "s0": c.start_station_name[keep], "s1": c.end_station_name[keep],
                "la0": c.start_lat[keep].astype("float32"), "lo0": c.start_lng[keep].astype("float32"),
                "la1": c.end_lat[keep].astype("float32"), "lo1": c.end_lng[keep].astype("float32")}))
    d = pd.concat(parts, ignore_index=True)
    d["s0"], d["s1"] = d.s0.astype("category"), d.s1.astype("category")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_pickle(out)
    print(f"{ym}: {len(d):,} trips, electric share {d.ebike.mean():.2f}", flush=True)


if __name__ == "__main__":
    for ym in sys.argv[1:]:
        month(ym)
