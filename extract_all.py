"""Extract all Citi Bike trips of a month in New York, by members and casual riders, into compact pickles.

    python extract_all.py 202311 202312 202401 ... 202609

Reads RAW/citibike/YYYYMM-citibike-tripdata.zip for each month given. A month before 2024 is read from the monthly zip
that sits inside the yearly archive RAW/citibike/YYYY-citibike-tripdata.zip.
Keeps trips on every day of the week that start and end at two different known stations and last 1 to 90 minutes.
Writes WORK/trips-all/YYYYMM.pkl with the columns t0 (start time), dur (seconds, float32), ebike (True for an electric
bicycle), member (True for a member), s0 and s1 (start and end station names, categorical) and la0, lo0, la1, lo1
(start and end coordinates, float32). A month whose pickle exists is skipped.
"""
import io
import sys
import zipfile

import pandas as pd

from config import RAW, WORK

SRC = RAW / "citibike"
OUT = WORK / "trips-all"
COLS = ["rideable_type", "started_at", "ended_at", "start_station_name", "end_station_name",
        "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]


def month(ym):
    out = OUT / f"{ym}.pkl"
    if out.exists():
        return print(f"{ym}: exists")
    parts = []
    monthly = SRC / f"{ym}-citibike-tripdata.zip"
    if monthly.exists():
        z = zipfile.ZipFile(monthly)
    else:  # before 2024 the months sit as inner zips inside the yearly zip
        y = zipfile.ZipFile(SRC / f"{ym[:4]}-citibike-tripdata.zip")
        inner = [n for n in y.namelist() if n.endswith(f"{ym}-citibike-tripdata.zip") and "__MACOSX" not in n]
        z = zipfile.ZipFile(io.BytesIO(y.read(inner[0])))
    with z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n):
            c = pd.read_csv(z.open(name), usecols=COLS, dtype={"start_station_name": str, "end_station_name": str})
            c = c.dropna(subset=["start_station_name", "end_station_name"])
            c = c[c.start_station_name != c.end_station_name]
            t0, t1 = pd.to_datetime(c.started_at, format="mixed"), pd.to_datetime(c.ended_at, format="mixed")
            dur = (t1 - t0).dt.total_seconds()
            keep = dur.between(60, 90 * 60)
            parts.append(pd.DataFrame({
                "t0": t0[keep], "dur": dur[keep].astype("float32"), "ebike": (c.rideable_type[keep] == "electric_bike"),
                "member": (c.member_casual[keep] == "member"),
                "s0": c.start_station_name[keep], "s1": c.end_station_name[keep],
                "la0": c.start_lat[keep].astype("float32"), "lo0": c.start_lng[keep].astype("float32"),
                "la1": c.end_lat[keep].astype("float32"), "lo1": c.end_lng[keep].astype("float32")}))
    d = pd.concat(parts, ignore_index=True)
    d["s0"], d["s1"] = d.s0.astype("category"), d.s1.astype("category")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_pickle(out)
    print(f"{ym}: {len(d):,} trips, electric share {d.ebike.mean():.3f}, member share {d.member.mean():.3f}", flush=True)


if __name__ == "__main__":
    for ym in sys.argv[1:]:
        month(ym)
