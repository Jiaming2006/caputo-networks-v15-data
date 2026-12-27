"""Optional fresh calculations for the short-time scans and continuous far fields.
Supply a built copy of Caputo_L1_audit as the argument. Default is one worker.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
import csv, math, sys
from pathlib import Path
import numpy as np
audit=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(audit),str(audit/'disc')]
from reference import Curve
from short import run
with (audit/'data/unique_cases.csv').open() as f:
    runs=[r for r in csv.DictReader(f) if r['group'] in ('main','extended','window') or
          (r['group']=='peak' and float(r['z'])==0) or
          (r['group']=='tiny' and float(r['z'])==0 and r['law']=='C')]

def compute(r):
    l,k,z,c=r['law'],int(r['k']),float(r['z']),float(r['c'])
    a=.7 if l=='D' else .5
    n=int(r['N'])
    t=float(r['T'])
    loss=z*c**(-a/2)*2**(-a*k)
    Z=t**(a/2)*Curve(l,loss,t,m=8,d=6,depth=110).end[0]
    x=Curve(l,loss,n,-k*math.log(2),m=8,d=6,depth=110)
    y,f=run(l,k,z,c,n,spacing=.22)
    M=f[1]/f[0]-(2-2**(1-a))
    E=-1.
    for j in range(0,n,65536):
        e=y[j:j+65536]-x.dense(j+1,min(65536,n-j))
        err=np.abs(np.c_[e,-e[:,:2]-e[:,2:4]]).max(axis=1)/.4
        if j==0: first=err[:4]
        if err.max()>E: E=err.max(); idx=j+err.argmax()+1
    assert idx==int(r['nstar'])
    out=dict(tag=r['tag'],Z=Z,M=M,Enorm=E,peak=idx,
             Z_diff=abs(Z-float(r['Z'])),M_diff=abs(M-float(r['M'])),
             E_diff=abs(E-float(r['Enorm'])),
             first4_diff=max(abs(e-float(r['E'+str(i+1)])) for i,e in enumerate(first)))
    assert max(list(out.values())[5:])<5e-9
    return out
# The collocation sampler sets ctypes signatures on a cached function.
# Keep that state private to each worker. REPLAY_THREADS is the existing
# environment setting and now specifies the number of worker processes.
if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=int(os.getenv('REPLAY_THREADS','1'))) as pool:
        out=list(pool.map(compute,runs))
    outpath=Path(__file__).resolve().parent/'short_check.csv'
    with outpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print(len(out),{name:max(x[name] for x in out) for name in list(out[0])[5:]})
