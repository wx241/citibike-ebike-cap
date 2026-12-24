"""Made-up trips for the tests, and a runner for the programs of the repository."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRIDAY = {2024: pd.Timestamp("2024-06-21"), 2025: pd.Timestamp("2025-06-20"), 2026: pd.Timestamp("2026-06-19")}
KM_PER_DEGREE = 6371.0088 * 3.141592653589793 / 180   # along a meridian
LAT0, LNG0 = 40.60, -74.00
FILES = {"New York": "citibike/{ym}-citibike-tripdata.zip", "Jersey City": "citibike/JC-{ym}-citibike-tripdata.csv",
         "Washington": "capital-bikeshare-washington/raw/{ym}-capitalbikeshare-tripdata.csv",
         "Boston": "bluebikes-boston/raw/{ym}-bluebikes-tripdata.csv",
         "San Francisco": "baywheels-san-francisco/raw/{ym}-baywheels-tripdata.csv"}


def lat(km):
    """The latitude of a station km north of the first station, so that distances are known exactly."""
    return LAT0 + km / KM_PER_DEGREE


def trip(start, minutes, km0, km1, kind="electric_bike", rider="member", **change):
    """One record of a trip file. A station is named for its distance from the first station."""
    r = {"rideable_type": kind, "started_at": start, "ended_at": start + pd.Timedelta(milliseconds=round(60_000 * minutes)),
         "start_station_id": f"id{km0}", "end_station_id": f"id{km1}", "start_station_name": f"at {km0}",
         "end_station_name": f"at {km1}", "start_lat": lat(km0), "start_lng": LNG0, "end_lat": lat(km1),
         "end_lng": LNG0, "member_casual": rider}
    return {**r, **change}


def write_month(raw, system, ym, rows):
    d = pd.DataFrame(rows)
    if "ride_id" not in d:
        d.insert(0, "ride_id", [f"{system}-{ym}-{i}" for i in range(len(d))])
    path = Path(raw) / FILES[system].format(ym=ym)
    path.parent.mkdir(parents=True, exist_ok=True)
    # milliseconds, as in the operators' files
    d = d.assign(**{c: pd.to_datetime(d[c]).dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
                    for c in ("started_at", "ended_at")})
    text = d.to_csv(index=False)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(f"{ym}-citibike-tripdata.csv", text)
    else:
        path.write_text(text)


def write_trips(raw, system, rows, months):
    """Write the trips of one system into one file for each month in which they start."""
    d = pd.DataFrame(rows)
    ym = d.started_at.dt.strftime("%Y%m")
    assert set(ym) <= set(months)
    for m in months:
        write_month(raw, system, m, d[ym == m])


def run(program, folder, *args):
    """Run a program of the repository on the folders raw, work and out of a test, and return what it prints."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("RAW", "WORK", "OUT"):
        (folder / name.lower()).mkdir(parents=True, exist_ok=True)
        env[f"FINDINGS_{name}"] = str(folder / name.lower())
    p = subprocess.run([sys.executable, program, *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout
