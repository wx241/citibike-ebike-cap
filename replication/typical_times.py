"""Print typical times of members' electric and classic trips in New York, by distance band, spring and summer.

    python replication/typical_times.py > outputs/typical-times-results.txt

Reads the trips and the street distances that replicate.py leaves in WORK/replication, so run that program first. Times
are geometric means in minutes over the routes with at least 3 trips of each type in each period, weighted by the
harmonic mean of the four counts, as in the estimate. The result is in Section S4 of the supplement.
"""
import os
import sys,pickle,numpy as np,pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

C=os.path.join(config.WORK,"replication")
D=pd.Timedelta(days=1); dist=pickle.load(open(f"{C}/dist_NYJC.pkl","rb"))
for y,R in ((2025,pd.Timestamp("2025-06-20")),(2024,pd.Timestamp("2024-06-21"))):
    d=pickle.load(open(f"{C}/A_NY_{y}.pkl","rb")); t=pd.DatetimeIndex(d["t"]); n=len(d["st"]); m=(t>=R-70*D)&(t<R+77*D)&~((t>=R)&(t<R+7*D))
    p=(t[m]>=R).astype(int); i,j,e,mi=d["i"][m].astype(np.int64),d["j"][m],d["e"][m],d["min"][m]
    u,inv=np.unique(i*n+j,return_inverse=True); cell=inv*4+p*2+e
    c=np.bincount(cell,minlength=4*len(u)).reshape(-1,4); s=np.bincount(cell,np.log(mi),4*len(u)).reshape(-1,4)
    ok=c.min(1)>=3; km=dist[("NY",y)][0][u//n,u%n]
    for lo,hi in ((500,1500),(1500,3000),(3000,8000)):
        f=ok&(km>=lo)&(km<hi); mu=s[f]/c[f]; w=4/(1/c[f]).sum(1); g=np.exp(np.average(mu,axis=0,weights=w))
        print(y,lo,hi,"spring classic %.2f electric %.2f ratio %.3f | summer classic %.2f electric %.2f ratio %.3f"%(g[0],g[1],g[1]/g[0],g[2],g[3],g[3]/g[2]),"mean km %.2f"%(np.average(km[f],weights=w)/1000))
