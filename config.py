"""Set the locations of the data, which every program shares.

RAW holds the public trip files as downloaded (see README.md for the layout). WORK holds the working data that the
programs build from them: the extracted trips and the stores of trips by route. OUT receives every result. Each location
can be set by an environment variable; otherwise it is a folder of this repository:

    FINDINGS_RAW    the raw trip files              (default: data/raw)
    FINDINGS_WORK   the working data                (default: data/work)
    FINDINGS_OUT    the results                     (default: outputs)
    FINDINGS_OSM    the OpenStreetMap extracts      (default: data/osm)
    FINDINGS_CRASH  the police crash records        (default: data/crash), for the check of crash_build.py
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("FINDINGS_RAW", ROOT / "data" / "raw"))
WORK = Path(os.environ.get("FINDINGS_WORK", ROOT / "data" / "work"))
OSM = Path(os.environ.get("FINDINGS_OSM", ROOT / "data" / "osm"))
CRASH = Path(os.environ.get("FINDINGS_CRASH", ROOT / "data" / "crash"))   # the police crash records (crash_build.py)
OUT = Path(os.environ.get("FINDINGS_OUT", ROOT / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)

# A fast trip is an electric trip of 2 km or more whose average speed along the streets (network.py), stops included,
# exceeds FAST_KMH. It is set at the assist speed of 24 km/h (15 mph) that the cap set, so a fast trip is one that ran
# faster on average than the motor now helps. speeds.py also prints the shares at 20, 22 and 25 km/h.
FAST_KMH = 24.0


# A trip that two adjacent monthly files both hold is counted once (repeats.py). STORES is part of the names of the
# stores of routes; change it whenever the reading of trips changes, so that no store built under the old reading is
# reused.
STORES = "dedup"
