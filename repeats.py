"""Trips that two adjacent monthly files both hold, so that each trip is counted once.

The operators do not cut their monthly files in one way. Some files hold the trips that start in their month, and
others the trips that end in it. Where a file of the first kind is followed by one of the second, a trip that crosses
midnight at the boundary sits in both files; where a file of the second kind is followed by one of the first, it sits
in neither. The programs keep every trip of a file except those that the file before also holds. A trip lost in the
second case cannot be recovered.

Two functions serve the two kinds of input. held() and record() serve the raw files read through control_cities.month,
which match a trip by its ride_id. drop_extract() serves the extracts of extract.py and extract_all.py, which carry
no ride_id and match a trip by its start, duration and stations.
"""
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from config import STORES, WORK

FILE = WORK / f"boundaries-{STORES}.pkl"


def start(ym):
    return pd.Timestamp(f"{ym[:4]}-{ym[4:6]}-01")


def prev(ym):
    y, m = int(ym[:4]), int(ym[4:6])
    return f"{y - (m == 1)}{(m - 2) % 12 + 1:02d}"


def _load():
    return pickle.loads(FILE.read_bytes()) if FILE.exists() else {}


def record(system, ym, ids):
    """Keep the ride_ids of the trips in the file of ym that end after its month."""
    c = _load()
    c[(system, ym)] = set(ids)
    WORK.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(pickle.dumps(c))


def held(system, ym, reader):
    """The ride_ids that the file of the month before ym holds and that end in ym or later. reader(system, ym) yields
    the parts of a raw file; it is called only when the month before has not been read yet. A missing file holds
    none."""
    p = prev(ym)
    c = _load()
    if (system, p) not in c:
        ids = set()
        try:
            for d in reader(system, p):
                ids |= set(d.ride_id[d.ended_at >= start(ym)])
        except (FileNotFoundError, RuntimeError):   # RuntimeError: a yearly archive without the month
            pass
        record(system, p, ids)
        c = _load()
    return c[(system, p)]


KEY = ["t0", "dur", "s0", "s1"]


@lru_cache(maxsize=4)
def _crossing(path):
    """The trips of an extract that end after its month, as keys."""
    if not path.exists():
        return frozenset()
    d = pd.read_pickle(path)
    nxt = start(path.stem) + pd.offsets.MonthBegin(1)
    # the end in numpy, in float64: pandas' to_timedelta can crash on the float32 durations of the extracts
    end = d.t0.to_numpy() + (d.dur.to_numpy(dtype=np.float64) * 1e6).astype("timedelta64[us]")
    d = d[end >= np.datetime64(nxt)]
    return frozenset(zip(d.t0, d.dur, d.s0.astype(str), d.s1.astype(str)))


def drop_extract(d, path):
    """The trips of the extract d, read from path, less those that the extract of the month before also holds."""
    seen = _crossing(path.parent / f"{prev(path.stem)}.pkl")
    if not seen:
        return d
    early = d[d.t0 < start(path.stem)]
    if early.empty:
        return d
    keys = zip(early.t0, early.dur, early.s0.astype(str), early.s1.astype(str))
    drop = [i for i, k in zip(early.index, keys) if k in seen]
    return d.drop(index=drop)
