"""Rerun the main estimates with a minimum of 1, 2, 3, 5 and 10 trips of each type in each period on a route.

    python replication/min_trips_check.py > outputs/min-trips-results.txt

Reads the trips and the street distances that replicate.py leaves in WORK/replication, so run that program first. The
paper uses a minimum of 3. The intervals allow only for the sampling of routes. The result is in Section S4 of the
supplement.
"""
import sys, pickle, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

C = os.path.join(config.WORK, "replication")
S = ["NY", "JC", "DC", "BOS", "SF"]; NET = dict(NY="NYJC", JC="NYJC", DC="DC", BOS="BOS", SF="SF")
REF = {2024: pd.Timestamp("2024-06-21"), 2025: pd.Timestamp("2025-06-20")}; D = pd.Timedelta(days=1)
BANDS = [(500, 1500), (1500, 3000), (3000, 8000)]; MINS = [1, 2, 3, 5, 10]; B = 500
pct = lambda x: 100 * np.expm1(x)

def job(a):
    C, s, y = a
    d = pickle.load(open(f"{C}/A_{s}_{y}.pkl", "rb")); t = pd.DatetimeIndex(d["t"]); R = REF[y]; n = len(d["st"])
    per = np.where((t >= R - 70*D) & (t < R), 0, np.where((t >= R + 7*D) & (t < R + 77*D), 1, -1)); m = per >= 0
    r = d["i"][m].astype(np.int64) * n + d["j"][m]; k = per[m] * 2 + d["e"][m]; l = np.log(d["min"][m])
    u, inv = np.unique(r, return_inverse=True); cell = inv * 4 + k
    c = np.bincount(cell, minlength=4*len(u)).reshape(-1, 4); sm = np.bincount(cell, l, 4*len(u)).reshape(-1, 4)
    ok = c.min(1) >= 1; u, c, sm = u[ok], c[ok], sm[ok]; mu = sm / c
    chg = (mu[:, 3] - mu[:, 2]) - (mu[:, 1] - mu[:, 0]); w = 4 / (1 / c).sum(1)
    km = pickle.load(open(f"{C}/dist_{NET[s]}.pkl", "rb"))[(s, y)][0][u // n, u % n]
    rng = np.random.default_rng([20250620, S.index(s), y]); out = {}
    for lo, hi in BANDS:
        for q in MINS:
            f = (km >= lo) & (km < hi) & (c.min(1) >= q); x, v = chg[f], w[f]; N = len(x)
            bs = np.array([np.average(x[i], weights=v[i]) for i in (rng.integers(0, N, N) for _ in range(B))])
            out[lo, q] = (N, np.average(x, weights=v), bs, c[f].sum())
    return (s, y), out

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: R = dict(ex.map(job, [(C, s, y) for y in REF for s in S]))
    for lo, hi in BANDS:
        print(f"\n{lo/1000:g} to {hi/1000:g} km\nmin  NY routes 24/25   NY trips 2025  control routes 2025 (JC,DC,BOS,SF)   NY net 2024   effect  (95% routes only)")
        for q in MINS:
            g = lambda s, y: R[s, y][lo, q]
            d = {s: g(s, 2025)[1] - g(s, 2024)[1] for s in S}; b = {s: g(s, 2025)[2] - g(s, 2024)[2] for s in S}
            iv = np.array([1 / b[s].var() for s in S[1:]]); iv /= iv.sum()
            e = d["NY"] - sum(v * d[s] for v, s in zip(iv, S[1:])); eb = b["NY"] - sum(v * b[s] for v, s in zip(iv, S[1:]))
            lo_, hi_ = np.percentile(eb, [2.5, 97.5])
            print(f"{q:3d}  {g('NY',2024)[0]:6d}/{g('NY',2025)[0]:6d}  {g('NY',2025)[3]:10d}  {str([g(s,2025)[0] for s in S[1:]]):28s} {pct(d['NY']):6.2f}  {pct(e):6.2f}  ({pct(lo_):.2f} to {pct(hi_):.2f})")
