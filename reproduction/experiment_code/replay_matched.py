"""Optional fresh run of all 156 matched L1 paths on the finer history rule.

Supply a relative or absolute path to a compiled copy of Caputo_L1_audit.
2-3 workers can use several GB. Default is one worker.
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
from long import residual
from short import run

def load(p):
    with (audit/p).open() as f:
        return list(csv.DictReader(f))
def key(r):
    return (r['law'],int(r['k']),float(r['z']),float(r.get('c',1)))
obs={key(r):float(r['Z_finer']) for r in load('disc/long.csv')+load('data/matched_long.csv')}
rows=load('data/same_step.csv')
assert len(obs)==len(rows)==156
def compute(row):
    l,k,z,c=key(row)
    a=float(row['alpha'])
    n=int(row['Nlong'])
    ns=2**k
    u,stats=run(l,k,z,c,n,spacing=.22)
    x2,s2=run(l,k,z,c,ns,spacing=.22)
    assert np.array_equal(u[:ns],x2) and np.array_equal(stats[:2],s2[:2])
    Z=(.5*stats[6]+stats[7])*float(row['T'])**(a/2)
    M=stats[1]/stats[0]-2+2**(1-a)
    X=Curve(l,z*float(row['T'])**(-a/2),ns,-k*math.log(2),m=8,d=6,depth=110)
    e=x2-X.dense(1,ns)
    en=np.abs(np.c_[e,-e[:,:2]-e[:,2:4]]).max(axis=1)/.4
    nmax=en.argmax()+1
    assert nmax==int(row['nstar'])
    rr=[residual(u[:i],k,l,z,c) for i in (ns,n//2,n)]
    result=dict(tag=row['tag'],Z_fine=Z,M=M,Enorm=en.max(),peak=nmax,
                Z_difference=abs(Z-obs[key(row)]),M_difference=abs(M-float(row['M'])),
                E_difference=abs(en.max()-float(row['Enorm'])),
                at_one=rr[0],at_half=rr[1],at_T=rr[2])
    assert max(list(result.values())[5:])<5e-10
    return result
# The collocation sampler sets ctypes signatures on a cached function.
# Keep that state private to each worker. REPLAY_THREADS is the existing
# environment setting and now specifies the number of worker processes.
if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=int(os.getenv('REPLAY_THREADS','1'))) as pool:
        out=list(pool.map(compute,rows))
    outpath=Path(__file__).resolve().parent/'matched_check.csv'
    with outpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print({name:max(x[name] for x in out) for name in list(out[0])[5:]})
