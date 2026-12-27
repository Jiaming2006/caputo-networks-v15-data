"""Finite-step sensitivity to the stopping width of trial-law solves.
Run from the package root with python3 -B validation_checks/bisection.py.
The two exponents m are sufficiently large that the input at I differs
from its initial mean by much less than the binary64 spacing. We integrate
the scalar rescaled feedback recurrence including its decay term.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np, csv, itertools, math
from functools import lru_cache
from math import gamma, log, sin, exp
from pathlib import Path
dyadic=[]
mags=[(640,1024),(704,8192)]
for m,M in mags:
    L=m*log(2); x=2.**(-m/2); y0=.23*gamma(1.5)/(1+x*gamma(1.5))
    r1=L/2-log(y0)
    @lru_cache(maxsize=None)
    def true(r):return -.1+.16/r+.04*sin(r)/(r*r)
    target=L/r1*true(r1)
    ks=range(2,math.floor(log(L))+1)
    idx={k:int(M**((k-1)/k)) for k in ks}
    for k,i in idx.items():assert i**k<=M**(k-1)<(i+1)**k
    obs=sorted([*idx.values(),M])
    lags=np.arange(M,0,-1,dtype=float)
    logm=np.log(lags)
    def path(n,a):
        dy=np.zeros(n);y=np.zeros(n)
        y[0]=dy[0]=y0
        for t in range(1,n):
            r=L/2-log(y[t-1])
            q=.5+(true(r) if a is None else a)/r
            assert .2<q<.8
            w=np.diff(np.exp((1-q)*logm[-t-1:]))
            d=gamma(2-q)*exp(-(q-.5)*L)
            y[t]=(y[t-1]+w@dy[:t]+d*.23)/(1+x*d)
            dy[t]=y[t]-y[t-1]
        return y
    baseline=path(M,None)
    eps=32*M**.375/L**2
    signs=(-1,1)
    obsval={(j,b):baseline[j-1]+b*eps for j in obs for b in signs}
    lo={t:-1. for t in obsval}; hi={t:1. for t in obsval}
    high,low=path(M,-1),path(M,1)
    assert all(low[j-1]<v<high[j-1] for (j,b),v in obsval.items())
    U=math.ceil(log(2*L**2,2))
    levels=(U,U+8,U+18)
    results={}
    for it in range(1,levels[-1]+1):
        queries={}
        for t in obsval:
            mid=(lo[t]+hi[t])*.5
            queries.setdefault(mid,[]).append(t)
        for mid,targets in queries.items():
            y=path(max(t[0] for t in targets),mid)
            for t in targets:
                if y[t[0]-1]>obsval[t]:lo[t]=mid
                else:hi[t]=mid
        if it in levels:
            fit={t:.5*(lo[t]+hi[t]) for t in obsval}
            if it==U: assert 2**(1-U)<=L**-2 < 2**(2-U)
            dyadic.extend((m,M,it,j,b,lo[j,b],hi[j,b],fit[j,b]) for j,b in sorted(fit))
            vals=[]
            for pat in itertools.product(signs,repeat=len(obs)):
                vec={j:fit[j,b] for j,b in zip(obs,pat)}
                xi=lambda t:2/(L-log(t))
                s={k:L/r1*(vec[j]+(vec[M]-vec[j])*(1/r1-xi(j))/(xi(M)-xi(j))) for k,j in idx.items()}
                sel=next(k for k in ks if all(L*L*abs(s[k]-s[n])<=n**4 for n in ks if n>=k))
                if it==U:results[pat]=s,sel
                vals.append([L**2*abs(s[k]-target) for k in (2,4,sel)])
            maxima=np.max(vals,0)
            print(m,M,'iterations',it,'width',2.**(1-it),'maxima',*('%.8f'%v for v in maxima),flush=True)
    tight = {640: (788.10,782.50,972.70),704: (895.77,680.56,721.94)}
    assert tuple(round(float(v),2) for v in maxima)==tight[m]
    reference = Path(__file__).resolve().parents[1]/"blind"/"trials.csv"
    if not reference.is_file():
        raise FileNotFoundError(reference)
    else:
        with reference.open() as f:
            rows=[r for r in csv.DictReader(f) if int(r['p'])==m and int(r['M'])==M and float(r['A'])==32]
        assert len(rows)==len(results)==64
        emax=0.
        for row in rows:
            assert list(map(int,row['rows'].split()))==obs
            cand,sel=results[tuple(map(int,row['signs'].split()))]
            assert int(row['K'])==sel
            emax=max(emax,max(abs(cand[k]-float(row['s'+str(k)])) for k in ks))
        assert emax<1e-10
        print('All 64 indices agree. Largest discrepancy across 320 candidate values',emax,flush=True)

# Retain the brackets to check the second, independent numerical solver.
out=Path(__file__).with_name('dyadic.csv')
if out.exists():
    with out.open(newline='') as f:
        archived=list(csv.reader(f))[1:]
    assert len(archived)==len(dyadic)
    for left,right in zip(archived,dyadic):
        assert tuple(map(float,left))==right
else:
    with out.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['m','M','halvings','row','sign','lo','hi','midpoint'])
        w.writerows(dyadic)
