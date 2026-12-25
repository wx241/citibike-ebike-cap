"""Recompute the main estimates of the paper from the raw files, with none of the paper's own analysis code.

    python replication/replicate.py [trips|network|diag|results|all]     # all by default

Section S14 of the supplement describes how this program was written. It shares only the folder settings of config.py
with the other programs. It reads the raw trip files in RAW and the map extracts in OSM, keeps its working data in
WORK/replication (about 9 GB) and writes OUT/replication-results.txt. The folder replication/results holds the results
that the paper reports.

Part A gives the effect of the lower cut-off speed, Part B the share of fast electric trips, Part C the weekday trips and
Part D the added rider-hours.

CHOICES FIXED BEFORE THE FIRST FULL RUN
 1. Periods, by started_at in local time, R = reference Friday: before = [R-70d, R), after = [R+7d, R+77d).
 2. Duration = ended_at - started_at; 1 and 90 minutes are both allowed.
 3. A station is "known" when its id (Parts A, B) or name (Parts C, D) is present. Ids are read as text and trimmed.
 4. Part A station positions: the trips that pass the Part A filters (member, known and different stations,
    1-90 min), classic only, files April-September of the year. Missing or zero coordinates are ignored.
 5. Each system is defined by its own files. New York files are not merged with Jersey City files.
 6. Distance: great-circle length of each segment (R = 6371008.8 m); nodes = every vertex, joined on coordinates
    rounded to 1e-7 degree; parallel edges keep the shorter one. A way is kept, whole, when its bounding box meets the box
    around the stations plus 0.03 degree. New York and Jersey City share one network.
 7. Snap target: nodes of the largest component on at least one non-bridge, non-tunnel way.
    The snap distance is straight. More than 250 m: no distance.
    The components are found on the clipped network with bridges and tunnels included.
 8. Bootstrap: the routes of a band are resampled within the band; seed 20241224; numpy default_rng.
    Variance of d = var of (c2025* - c2024*), ddof 1.
 9. Part B uses all Part A trips with a distance (no minimum trips per route). Speed = street distance / duration.
10. Part C divides by all Monday-Friday dates in the period, holidays included.
11. Part D positions: median of start positions of all classic trips (members and casual) in the same twelve months;
    trips with no distance add nothing but stay in the counts. Average per member trip divides by all members' trips.
12. Duplicate ride_ids: the first copy in file order is kept, over the whole window of files read.
13. New York ids that lost a trailing zero ("5980.1" for "5980.10", same station name, both forms in the same months)
    get the zero back. "NYlit" repeats New York with the ids exactly as written, as a check only.
    Other odd ids ("6569.09_", "SYS016", "Shop Morgan") stay as they are.
    (Choice 13 was added after a look at the raw ids and before any result.)
14. Bridges and tunnels are barred as snap targets only; routes may use them.
15. Part C needs no position or distance; the weekday is that of started_at. No daylight-saving correction anywhere.
16. Part D uses the Part A effects at full precision.
"""
import sys, os, glob, zipfile, time, pickle, struct
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

CACHE = os.path.join(config.WORK, "replication")
D, OSM = str(config.RAW), str(config.OSM)
SYS = {"NY": os.path.join(D, "citibike", "{}-citibike-tripdata*"), "JC": os.path.join(D, "citibike", "JC-{}-*"),
       "DC": os.path.join(D, "capital-bikeshare-washington", "raw", "{}-*"),
       "BOS": os.path.join(D, "bluebikes-boston", "raw", "{}-*"),
       "SF": os.path.join(D, "baywheels-san-francisco", "raw", "{}-*")}
NAME = {"NY": "New York", "JC": "Jersey City", "DC": "Washington", "BOS": "Boston", "SF": "San Francisco", "NYlit": "NY literal ids"}
CONTROLS = ["JC", "DC", "BOS", "SF"]
NET = {"NYJC": ["new-york", "new-jersey"], "DC": ["district-of-columbia", "maryland", "virginia"],
       "BOS": ["massachusetts"], "SF": ["norcal"]}
NETOF = {"NY": "NYJC", "JC": "NYJC", "DC": "DC", "BOS": "BOS", "SF": "SF", "NYlit": "NYJC"}
REF = {2024: pd.Timestamp("2024-06-21"), 2025: pd.Timestamp("2025-06-20")}
DAY = pd.Timedelta(days=1)
BANDS = [(500, 1500), (1500, 3000), (3000, 8000)]
MONTHS_A = {y: [f"{y}{m:02d}" for m in range(4, 10)] for y in (2024, 2025)}
MONTHS_D = [f"2025{m:02d}" for m in range(6, 13)] + [f"2026{m:02d}" for m in range(1, 8)]
SEED, NBOOT, MARGIN, SNAPMAX = 20241224, 1000, 0.03, 250.0
OUT = []


def save(obj, p):
    with open(p + ".tmp", "wb") as f: pickle.dump(obj, f)
    os.replace(p + ".tmp", p)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


# ---------------------------------------------------------------- trips
def extract(job):
    """One csv -> compact pickle holding every raw row."""
    f, member, out = job
    if os.path.exists(out): return out
    parts = []
    z = zipfile.ZipFile(f) if f.endswith(".zip") else None
    h = z.open(member) if z else open(f, "rb")
    cols = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_name", "start_station_id",
            "end_station_name", "end_station_id", "start_lat", "start_lng", "member_casual"]
    for c in pd.read_csv(h, dtype=str, usecols=cols, chunksize=500000, keep_default_na=False):
        r = pd.DataFrame(index=c.index)
        r["ride"] = c.ride_id.str.strip()
        s = pd.to_datetime(c.started_at, format="ISO8601", errors="coerce").astype("datetime64[ms]")
        e = pd.to_datetime(c.ended_at, format="ISO8601", errors="coerce").astype("datetime64[ms]")
        r["t"] = s; r["min"] = (e - s).dt.total_seconds() / 60
        r["lat"] = pd.to_numeric(c.start_lat, errors="coerce"); r["lng"] = pd.to_numeric(c.start_lng, errors="coerce")
        r["type"] = c.rideable_type.str.strip(); r["who"] = c.member_casual.str.strip()
        for a, b in (("sid", "start_station_id"), ("eid", "end_station_id"), ("sn", "start_station_name"), ("en", "end_station_name")):
            r[a] = c[b].str.strip()
        parts.append(r)
    r = pd.concat(parts, ignore_index=True)
    hexok = r.ride.str.fullmatch("[0-9A-Fa-f]{16}")
    ids = np.zeros(len(r), np.uint64)
    ids[hexok.to_numpy(bool)] = [int(x, 16) for x in r.ride[hexok]]
    if (~hexok).any():  # any other form: 64-bit hash
        ids[~hexok.to_numpy(bool)] = pd.util.hash_array(r.ride[~hexok].to_numpy(object))
    r["ride"] = ids; r.attrs["nonhex"] = int((~hexok).sum())
    for a in ("type", "who", "sid", "eid", "sn", "en"): r[a] = r[a].astype("category")
    r.to_pickle(out + ".tmp"); os.replace(out + ".tmp", out)
    return out


def jobs_for(sysname, months):
    js = []
    for ym in months:
        fs = sorted(glob.glob(SYS[sysname].format(ym)))
        assert len(fs) == 1, (sysname, ym, fs)
        f = fs[0]
        ms = sorted(n for n in zipfile.ZipFile(f).namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n) \
            if f.endswith(".zip") else [""]
        for i, m in enumerate(ms): js.append((f, m, os.path.join(CACHE, f"trips_{sysname}_{ym}_{i}.pkl")))
    return js


def stage_trips():
    js = [j for s in SYS for y in MONTHS_A for j in jobs_for(s, MONTHS_A[y])] + jobs_for("NY", MONTHS_D)
    js = list({j[2]: j for j in js}.values()); t = time.time()
    with ProcessPoolExecutor(8) as ex:
        for i, o in enumerate(ex.map(extract, js)):
            print(i + 1, "/", len(js), os.path.basename(o), round(time.time() - t), "s", flush=True)


def load(sysname, months, keep=None):
    """All cached rows of a system over some months, each ride_id once. keep(df) -> mask is applied after the
    duplicates are marked, so the filter never decides which copy of a trip is the first."""
    fs = [j[2] for j in jobs_for(sysname, months)]
    raw = [pd.read_pickle(f) for f in fs]
    dup = pd.Series(np.concatenate([r.ride.to_numpy() for r in raw])).duplicated().to_numpy()
    out, k = [], 0
    for i in range(len(raw)):
        r = raw[i]; m = ~dup[k:k + len(r)]; k += len(r)
        if keep is not None: m = m & keep(r).to_numpy(bool)
        out.append(r[m]); raw[i] = None
    for c in ("type", "who", "sid", "eid", "sn", "en"):
        u = pd.api.types.union_categoricals([o[c] for o in out])
        cut = np.cumsum([len(o) for o in out])[:-1]
        for o, codes in zip(out, np.split(u.codes, cut)):
            o[c] = pd.Categorical.from_codes(codes, categories=u.categories)
    df = pd.concat(out, ignore_index=True)
    return df, len(dup), int(dup.sum())


def base(r):  # members, electric or classic, 1-90 min
    return (r.who == "member") & r.type.isin(["electric_bike", "classic_bike"]) & (r["min"] >= 1) & (r["min"] <= 90)


def pad_ids(col):
    """5980.1 -> 5980.10 on a categorical column."""
    old = col.cat.categories; new = old.to_series().str.replace(r"^(\d+\.\d)$", r"\g<1>0", regex=True)
    codes, u = pd.factorize(new.to_numpy(object)); return pd.Categorical.from_codes(np.append(codes, -1)[col.cat.codes.to_numpy()], categories=u)


def tripsA(s, y):
    p = os.path.join(CACHE, f"A_{s}_{y}.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    df, n, nd = load("NY" if s == "NYlit" else s, MONTHS_A[y], lambda r: base(r) & (r.sid != "") & (r.eid != ""))
    if s == "NY": df["sid"] = pad_ids(df.sid); df["eid"] = pad_ids(df.eid)
    df = df[df.sid.astype(object).to_numpy() != df.eid.astype(object).to_numpy()].copy()
    df["sid"] = df.sid.cat.remove_unused_categories(); df["eid"] = df.eid.cat.remove_unused_categories()
    st = pd.Index(sorted(set(df.sid.cat.categories) | set(df.eid.cat.categories)))
    c = df[(df.type == "classic_bike") & (df.lat.abs() > 1) & (df.lng.abs() > 1)]
    pos = c.groupby("sid", observed=True)[["lat", "lng"]].mean()
    res = {"i": st.get_indexer(df.sid.cat.categories)[df.sid.cat.codes].astype(np.int32),
           "j": st.get_indexer(df.eid.cat.categories)[df.eid.cat.codes].astype(np.int32),
           "e": (df.type == "electric_bike").to_numpy(), "t": df.t.to_numpy(), "min": df["min"].to_numpy(),
           "st": st, "pos": pos.reindex(st), "raw": n, "dup": nd}
    save(res, p); return res


def tripsD():
    p = os.path.join(CACHE, "D.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    a, b = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-07-01")
    df, n, nd = load("NY", MONTHS_D, lambda r: (r.t >= a) & (r.t < b) & (r.sn != ""))
    c = df[(df.type == "classic_bike") & (df.lat.abs() > 1) & (df.lng.abs() > 1)]
    pos = c.groupby("sn", observed=True)[["lat", "lng"]].median()
    df = df[(df.type == "electric_bike") & (df.en != "") & (df.sn.astype(str) != df.en.astype(str)) & (df["min"] >= 1) & (df["min"] <= 90)]
    df["sn"] = df.sn.cat.remove_unused_categories(); df["en"] = df.en.cat.remove_unused_categories()
    st = pd.Index(sorted(set(df.sn.cat.categories) | set(df.en.cat.categories)))
    res = {"i": st.get_indexer(df.sn.cat.categories)[df.sn.cat.codes].astype(np.int32),
           "j": st.get_indexer(df.en.cat.categories)[df.en.cat.codes].astype(np.int32),
           "m": (df.who == "member").to_numpy(), "t": df.t.to_numpy(), "min": df["min"].to_numpy(),
           "st": st, "pos": pos.reindex(st), "raw": n, "dup": nd}
    save(res, p); return res


# ---------------------------------------------------------------- network
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.minimum(h, 1)))


def read_roads(region, box):
    """Vertices and way attributes of the ways that meet box = (w, s, e, n)."""
    z = zipfile.ZipFile(os.path.join(OSM, region + "-latest-free.shp.zip")); L = "gis_osm_roads_free_1"
    buf = z.read(L + ".dbf"); nrec, hl, rl = struct.unpack("<IHH", buf[4:12])
    off, k = {}, 1
    for p in range(32, hl - 1, 32):
        off[buf[p:p + 11].split(b"\0")[0].decode()] = (k, buf[p + 16]); k += buf[p + 16]
    rec = np.frombuffer(buf, np.uint8, nrec * rl, hl).reshape(nrec, rl)
    fld = lambda n: np.char.strip(rec[:, off[n][0]:sum(off[n])].copy().view(f"S{off[n][1]}").ravel())
    fclass, bridge, tunnel = fld("fclass"), fld("bridge"), fld("tunnel")
    shp = z.read(L + ".shp"); shx = np.frombuffer(z.read(L + ".shx"), ">i4", offset=100).reshape(-1, 2)
    assert len(shx) == nrec
    start = shx[:, 0].astype(np.int64) * 2 + 8
    a = np.frombuffer(shp, np.uint8)
    head = a[start[:, None] + np.arange(4, 44)].copy()
    bb = head[:, :32].copy().view("<f8"); npart = head[:, 32:36].copy().view("<i4").ravel(); npt = head[:, 36:40].copy().view("<i4").ravel()
    ok = (bb[:, 0] <= box[2]) & (bb[:, 2] >= box[0]) & (bb[:, 1] <= box[3]) & (bb[:, 3] >= box[1])
    ok &= ~np.isin(fclass, [b"motorway", b"motorway_link", b"bridleway"])
    xy, way, bt = [], [], []; w = 0
    for r in np.flatnonzero(ok):
        s0 = start[r] + 44; parts = list(np.frombuffer(shp, "<i4", npart[r], s0)) + [npt[r]]
        pts = np.frombuffer(shp, "<f8", 2 * npt[r], s0 + 4 * npart[r]).reshape(-1, 2)
        for q in range(npart[r]):
            xy.append(pts[parts[q]:parts[q + 1]]); way.append(np.full(parts[q + 1] - parts[q], w)); w += 1
            bt.append(bridge[r] == b"T" or tunnel[r] == b"T")
    vals = {k: dict(zip(*[x.tolist() for x in np.unique(v[ok], return_counts=True)])) for k, v in (("fclass", fclass), ("bridge", bridge), ("tunnel", tunnel))}
    return np.vstack(xy), np.concatenate(way), np.array(bt), vals


def build_net(net, box):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = os.path.join(CACHE, f"net_{net}.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    XY, W, BT, o = [], [], [], 0
    for reg in NET[net]:
        xy, way, bt, vals = read_roads(reg, box); print(net, reg, vals, flush=True)
        XY.append(xy); W.append(way + o); BT.append(bt); o += len(bt)
    xy, way, bt = np.vstack(XY), np.concatenate(W), np.concatenate(BT)
    q = np.round(xy * 1e7).astype(np.int64); key = q[:, 0] * 4_000_000_000 + q[:, 1]
    _, first, node = np.unique(key, return_index=True, return_inverse=True)
    lon, lat = xy[first, 0], xy[first, 1]; n = len(first)
    same = way[1:] == way[:-1]; u, v = node[:-1][same], node[1:][same]; sbt = bt[way[1:][same]]
    good = np.zeros(n, bool); good[u[~sbt]] = True; good[v[~sbt]] = True
    m = u != v; u, v = np.minimum(u, v)[m], np.maximum(u, v)[m]
    _, fi = np.unique(u * n + v, return_index=True); u, v = u[fi], v[fi]  # same end vertices = same straight segment
    g = coo_matrix((np.r_[(w := np.maximum(hav(lat[u], lon[u], lat[v], lon[v]), 1e-6)), w], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    nc, lab = connected_components(g, directed=False); size = np.bincount(lab); big = lab == size.argmax()
    print(net, "nodes", n, "edges", len(u), "components", nc, "largest", int(big.sum()), "second", int(np.sort(size)[-2]), flush=True)
    keep = np.flatnonzero(big); g = g[keep][:, keep]
    res = (g, lat[keep], lon[keep], good[keep]); save(res, p); return res


_G = None
def _init(p):
    global _G; _G = pickle.load(open(p, "rb"))[0]
def _dij(a):
    from scipy.sparse.csgraph import dijkstra
    src, tgt = a; return dijkstra(_G, directed=True, indices=src)[:, tgt].astype(np.float32)


def street(net, possets):
    """possets: {key: DataFrame lat/lng}. Returns {key: metres matrix (nan = none), snap metres}."""
    p = os.path.join(CACHE, f"dist_{net}.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    from scipy.spatial import cKDTree
    al = pd.concat(possets.values()).dropna()
    box = (al.lng.min() - MARGIN, al.lat.min() - MARGIN, al.lng.max() + MARGIN, al.lat.max() + MARGIN); print(net, "box", box, flush=True)
    g, lat, lon, good = build_net(net, box); gi = np.flatnonzero(good)
    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo); return 6371008.8 * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    tree = cKDTree(xyz(lat[gi], lon[gi])); snap = {}
    for k, ps in possets.items():
        nd, ds = np.full(len(ps), -1), np.full(len(ps), np.nan); h = ps.lat.notna().to_numpy()
        _, ix = tree.query(xyz(ps.lat.to_numpy()[h], ps.lng.to_numpy()[h])); nd[h] = gi[ix]
        ds[h] = hav(ps.lat.to_numpy()[h], ps.lng.to_numpy()[h], lat[nd[h]], lon[nd[h]]); snap[k] = (nd, ds)
    un = np.unique(np.concatenate([nd[ds <= SNAPMAX] for nd, ds in snap.values()])); t = time.time()
    with ProcessPoolExecutor(12, initializer=_init, initargs=(os.path.join(CACHE, f"net_{net}.pkl"),)) as ex:
        DM = np.vstack(list(ex.map(_dij, [(c, un) for c in np.array_split(un, max(1, len(un) // 10))])))
    print(net, len(un), "sources", round(time.time() - t), "s", flush=True); res = {}
    for k, (nd, ds) in snap.items():
        ok = ds <= SNAPMAX; ix = np.searchsorted(un, np.where(ok, nd, un[0]))
        M = DM[ix][:, ix].astype(float) + np.nan_to_num(ds)[:, None] + np.nan_to_num(ds)[None, :]; M[~ok] = np.nan; M[:, ~ok] = np.nan
        res[k] = (M, ds)
    save(res, p); return res


def distances(net):
    ps = {(s, y): tripsA(s, y)["pos"] for s in [*SYS, "NYlit"] if NETOF[s] == net for y in REF}
    if net == "NYJC": ps["D"] = tripsD()["pos"]
    return street(net, ps)


# ---------------------------------------------------------------- results
def period(t, y):
    t = pd.DatetimeIndex(t); R = REF[y]
    return np.where((t >= R - 70 * DAY) & (t < R), 0, np.where((t >= R + 7 * DAY) & (t < R + 77 * DAY), 1, -1))


def routes(s, y):
    a = tripsA(s, y); per = period(a["t"], y); m = per >= 0; n = len(a["st"])
    d = pd.DataFrame({"r": a["i"][m].astype(np.int64) * n + a["j"][m], "k": per[m] * 2 + a["e"][m], "l": np.log(a["min"][m])})
    g = d.groupby(["r", "k"]).l.agg(["size", "mean"]).unstack()
    c = g["size"].reindex(columns=range(4)).fillna(0); mu = g["mean"].reindex(columns=range(4))
    ok = (c >= 3).all(axis=1); c, mu = c[ok], mu[ok]
    r = pd.DataFrame({"chg": (mu[3] - mu[2]) - (mu[1] - mu[0]), "w": 4 / (1 / c).sum(axis=1)})
    r["km"] = distances(NETOF[s])[(s, y)][0][r.index // n, r.index % n]; return r


def pct(x): return 100 * (np.exp(x) - 1)


def stage_results():
    eff = {}; rng = np.random.default_rng(SEED)
    for s in [*SYS, "NYlit"]:
        for y in REF:
            a = tripsA(s, y); ds = distances(NETOF[s])[(s, y)][1]
            say(f"[data] {NAME[s]} {y}: raw rows {a['raw']}, duplicate ride_ids {a['dup']}, Part A trips Apr-Sep {len(a['t'])}, "
                f"stations {len(ds)}, no position {int(np.isnan(ds).sum())}, over 250 m {int((ds > SNAPMAX).sum())}, median snap {np.nanmedian(ds):.1f} m")
    say("\n=== PART A ===")
    R = {(s, y): routes(s, y) for s in [*SYS, "NYlit"] for y in REF}
    for (s, y), r in R.items():
        say(f"{NAME[s]} {y}: routes meeting the 3-trip rule {len(r)}, no distance {int(r.km.isna().sum())}, under 0.5 km {int((r.km < 500).sum())}, 8 km or more {int((r.km >= 8000).sum())}")
    for b, (lo, hi) in enumerate(BANDS):
        say(f"\nBand [{lo/1000:g}, {hi/1000:g}) km"); d, bs, N = {}, {}, {}
        for s in [*SYS, "NYlit"]:
            c, B = {}, {}
            for y in REF:
                r = R[s, y]; r = r[(r.km >= lo) & (r.km < hi)]; x, w = r.chg.to_numpy(), r.w.to_numpy(); N[s, y] = len(r)
                if len(r) == 0: c[y] = np.nan; B[y] = np.full(NBOOT, np.nan); continue
                c[y] = np.average(x, weights=w); B[y] = np.empty(NBOOT)
                for q in range(NBOOT): i = rng.integers(0, len(x), len(x)); B[y][q] = np.average(x[i], weights=w[i])
            d[s] = c[2025] - c[2024]; bs[s] = B[2025] - B[2024]
            say(f"  {NAME[s]:14s} routes {N[s,2024]:6d} / {N[s,2025]:6d}  c2024 {pct(c[2024]):8.4f}%  c2025 {pct(c[2025]):8.4f}%  d {pct(d[s]):8.4f}%  boot se of d (log pts) {100*np.std(bs[s], ddof=1):.4f}")
        cs = [s for s in CONTROLS if np.isfinite(d[s]) and np.var(bs[s], ddof=1) > 0]
        iv = np.array([1 / np.var(bs[s], ddof=1) for s in cs]); iv /= iv.sum()
        ctl = sum(v * d[s] for v, s in zip(iv, cs)); eff[b] = d["NY"] - ctl
        E = bs["NY"] - sum(v * bs[s] for v, s in zip(iv, cs)); q = np.percentile(E, [2.5, 97.5])
        say("  control weights " + ", ".join(f"{NAME[s]} {v:.4f}" for v, s in zip(iv, cs)) + f"; weighted control d {pct(ctl):.4f}%")
        say(f"  EFFECT New York {pct(eff[b]):.4f}%  (bootstrap 95% interval {pct(q[0]):.3f} to {pct(q[1]):.3f})")
        say(f"  check, New York ids as written: effect {pct(d['NYlit'] - ctl):.4f}%")

    say("\n=== PART B ===")
    for y in REF:
        a = tripsA("NY", y); M = distances("NYJC")[("NY", y)][0]; km = M[a["i"], a["j"]] / 1000; per = period(a["t"], y); f = a["e"] & (km >= 2)
        for p in (0, 1):
            k = f & (per == p); v = km[k] / (a["min"][k] / 60)
            say(f"{y} {'before' if p == 0 else 'after '}: above 24 km/h {100*np.mean(v > 24):.4f}%  of {k.sum()} trips; median speed {np.median(v):.3f} km/h")

    say("\n=== PART C ===")
    for y in REF:
        c = weekday(y); nd = [len(pd.bdate_range(*x)) for x in ((REF[y] - 70 * DAY, REF[y] - DAY), (REF[y] + 7 * DAY, REF[y] + 76 * DAY))]
        e = [c[p, 1] / nd[p] for p in (0, 1)]
        say(f"{y}: weekday dates {nd}; electric per weekday before {e[0]:.2f}, after {e[1]:.2f}, growth {100*(e[1]/e[0]-1):.4f}%; "
            f"electric share before {100*c[0,1]/c[0].sum():.4f}%, after {100*c[1,1]/c[1].sum():.4f}%; classic per weekday {c[0,0]/nd[0]:.2f}, {c[1,0]/nd[1]:.2f}")

    say("\n=== PART D ===")
    a = tripsD(); M, ds = distances("NYJC")["D"]; km = M[a["i"], a["j"]] / 1000
    band = np.select([km >= 3, km >= 1.5, km >= .5, km < .5], [2, 1, 0, 3], 4)
    s = np.array([np.exp(eff[0]) - 1, np.exp(eff[1]) - 1, np.exp(eff[2]) - 1, 0, 0])[band]
    h = a["min"] * s / (1 + s) / 60 * np.where(a["m"], 1, .5); m = a["m"]
    say(f"raw rows read {a['raw']}, duplicate ride_ids {a['dup']}; stations {len(ds)}, no position {int(np.isnan(ds).sum())}, over 250 m {int((ds > SNAPMAX).sum())}")
    say(f"trips {len(h)}, with no distance {int((band == 4).sum())}, 8 km or more {int((km >= 8).sum())}")
    say(f"TOTAL hours {h.sum():.2f}")
    for b, nme in enumerate(["0.5-1.5 km", "1.5-3 km", "3 km and more", "under 0.5 km", "no distance"]):
        say(f"  {nme}: {h[band == b].sum():.2f} hours, {int((band == b).sum())} trips, of them members {int(((band == b) & m).sum())}")
    say(f"  of 3 km and more, trips of 8 km or more: {h[km >= 8].sum():.2f} hours")
    say(f"members' hours {h[m].sum():.2f}; members' trips {int(m.sum())}; seconds per member trip {3600*h[m].sum()/m.sum():.4f}")
    k = m & (band < 3); say(f"  over members' trips of 0.5 km or more only ({int(k.sum())}): {3600*h[k].sum()/k.sum():.4f} s")
    say(f"casual hours (halved) {h[~m].sum():.2f}; casual trips {int((~m).sum())}")
    say(f"hours before 24 October 2025: {h[a['t'] < np.datetime64('2025-10-24')].sum():.2f}")
    mo = pd.DatetimeIndex(a["t"]).to_period("M"); say("trips by month: " + ", ".join(f"{p} {n}" for p, n in pd.Series(mo).value_counts().sort_index().items()))
    open(os.path.join(config.OUT, "replication-results.txt"), "w", encoding="utf8").write("\n".join(OUT) + "\n")


def weekday(y):
    p = os.path.join(CACHE, f"C_{y}.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    df, _, _ = load("NY", MONTHS_A[y], lambda r: base(r) & (r.sn != "") & (r.en != "") & (r.sn.astype(str) != r.en.astype(str)) & (r.t.dt.dayofweek < 5))
    per = period(df.t, y); e = (df.type == "electric_bike").to_numpy()
    c = np.array([[((per == p) & (e == k)).sum() for k in (False, True)] for p in (0, 1)]); save(c, p); return c


def stage_diag():
    """Raw data checks; prints only, changes nothing."""
    ny = {}
    for s in SYS:
        for y in REF:
            fs = jobs_for(s, MONTHS_A[y]); T = []; ids = {}; nonhex = 0
            for _, _, f in fs:
                r = pd.read_pickle(f); nonhex += r.attrs.get("nonhex", 0)
                T.append((os.path.basename(f)[6:-4], str(r.t.min())[:16], str(r.t.max())[:16], len(r), int(r.t.isna().sum())))
                for (n, i) in r[["sn", "sid"]].drop_duplicates().astype(str).itertuples(index=False): ids.setdefault(n, set()).add(i)
            df, n, nd = load(s, MONTHS_A[y])
            print("\n##", s, y, "rows", n, "dups", nd, "nonhex", nonhex)
            for t in T: print("  ", *t)
            print("  types", df.type.value_counts().to_dict(), "who", df.who.value_counts().to_dict())
            print("  blank sid %.4f eid %.4f sn %.4f en %.4f; zero/na coord %d; neg dur %d" % ((df.sid == "").mean(), (df.eid == "").mean(), (df.sn == "").mean(), (df.en == "").mean(), int((~(df.lat.abs() > 1)).sum()), int((df["min"] < 0).sum())))
            print("  blank sid by type", (df.sid == "").groupby(df.type, observed=True).mean().round(4).to_dict())
            mult = {k: sorted(v) for k, v in ids.items() if len(v) > 1 and k}
            byid = {}; [byid.setdefault(i, set()).add(n) for n, v in ids.items() for i in v if i]
            print("  names", len(ids), "ids", len(byid), "; names with several ids", len(mult), list(mult.items())[:8]); mm = {k: sorted(v) for k, v in byid.items() if len(v) > 1}
            print("  ids with several names", len(mm), list(mm.items())[:6])
            if s == "NY": ny[y] = np.unique(df.ride)
            if s == "JC": print("  ride_ids also in the New York files", np.isin(df.ride, ny[y]).sum())
    for _, _, f in jobs_for("NY", MONTHS_D):
        r = pd.read_pickle(f); print(os.path.basename(f), len(r), r.t.min(), r.t.max(), r.type.value_counts().to_dict(), "blank sn", int((r.sn == "").sum()), "nonhex", r.attrs.get("nonhex"), "nat", int(r.t.isna().sum() + r["min"].isna().sum()), "sid", r.sid.iloc[0])


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True); go = sys.argv[1] if len(sys.argv) > 1 else "all"
    if go in ("trips", "all"): stage_trips()
    if go == "diag": stage_diag()
    if go in ("network", "all") or go in NET:
        for net in (["DC", "BOS", "SF", "NYJC"] if go not in NET else [go]): distances(net)
    if go in ("results", "all"): stage_results()
