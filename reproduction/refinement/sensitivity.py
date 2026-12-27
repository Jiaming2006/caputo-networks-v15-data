"""Deterministic sign perturbations, branch tests, a conditional inverse test, and profiling."""
import csv, sys, platform,timeit
from itertools import product
from scipy.optimize import brentq
from statistics import median
from estimators import *
from compare import save,here
def observed():
    return list(csv.DictReader((here/'measurements.csv').open()))
def stress():
    tests=[]; hist=[]
    for row in observed():
        if row['group'] not in ('main','extended') or row['law']=='D': continue
        a=.5; L=int(row['k'])*L2; x=exp(-a*L)
        b1,b2,j1,M,mi=[float(row[k]) for k in ['b1','b2','j1','M','Minv']]
        z=float(row['z']);lam=1-z*x
        for p,mode in product((.75,.5),('known','estimated')):
            eps=.01*exp(-p*L)
            for e,f in product((-1,1),repeat=2):
                b=b1+eps*e; c=b2+eps*f
                aa=a if mode=='known' else brentq(lambda u: .23/(1+exp(u*L)/gamma(2-u))-b,.2,.9)
                jj=first(aa,L,lam)
                rr=ratio(aa,b,c)
                # Bound j_1 and the calibrated order from the observed uncertainty box.
                r0=lam*.2/1.04
                assert .87*r0 < .23 and b-eps>0 and b+eps<.23
                def jf(y):
                    u=y/(.23-y)
                    return (.23+1.1*u*r0)/(1+u+u*r0*(1+u/(1+u)))
                rho=0 if mode=='known' else max(abs(jf(y)-jj) for y in (b-eps,b+eps))
                assert abs(j1-jj)<rho+1e-11
                def cal(y):return brentq(lambda u:.23/(1+exp(u*L)/gamma(2-u))-y,.2,.9)
                abar=0 if mode=='known' else max(abs(cal(y)-aa) for y in (b-eps,b+eps))
                da=abs(aa-a)
                assert da<abar+1e-12
                D=lambda u: gamma(2-u)*exp(-u*L)
                W=jj-c
                R=lambda u: k1(u)*b+D(u)*W-c
                for width in (.6,.7):
                    lo=aa-width/L;hi=aa+width/L
                    d=W*D(hi)*(L+digamma(2-hi))-b*L2*2**(1-lo)
                    er=(1+k1(hi)+D(lo))*eps+D(lo)*rho
                    ok=(min(R(lo),-R(hi))>er and d>0 and W>eps+rho and b>eps)
                    if ok:break
                assert ok
                mm,s,n=solve(aa,L,b,c,jj,radius=width)
                q=aa+s/L
                bd=L*(abar+er/d)
                assert abs(log(mm/mi))<bd+1e-12
                tests.append(dict(tag=row['tag'],k=row['k'],p=p,order=mode,e=e,f=f,eps=eps,
                    da=da,width=width,abar=abar,rho=rho,dq=abs(q-float(row['q2'])),dM=abs(rr-M),dInv=abs(mm-mi),noise=eps/x,
                    dlog=abs(log(mm/mi)),bound=bd,certified=int(ok)))
    save('noise',tests)
    print('Wider brackets',sum(r['width']>.6 for r in tests))
    for mode,p in product(('known','estimated'),(.75,.5)):
        S=[r for r in tests if r['p']==p and r['order']==mode]
        print(mode,p,'certificates',sum(r['certified'] for r in S),len(S),'max scaled dq',max(r['dq']*int(r['k'])*L2/r['noise'] for r in S))
        for k in (6,12,24):
            print(k,*[max(r[t] for r in S if int(r['k'])==k) for t in ['dM','dInv']])
    assert len(tests)==1440
def branch():
    out=[]
    for k in [24,48,96,192]:
        a=.5;L=k*L2;h=2.**-k
        D=lambda q:gamma(2-q)*h**q
        j1=first(a,L,1)
        b1=.23*D(a)/(1+D(a))
        q=a-a*log(.2)/max(2.,log(1/b1))
        b2=(k1(q)*b1+D(q)*j1)/(1+D(q))
        R=lambda t:(k1(t)*b1+D(t)*(j1-b2)-b2)/b1
        mid=.63
        assert R(.5)>0>R(mid) and R(.95)>0
        left=brentq(R,.5,mid);right=brentq(R,mid,.95)
        assert abs(left-q)<1e-12
        out.append(dict(k=k,b1=b1,b2=b2,true=q,left=left,right=right,left_res=R(left),right_res=R(right)))
    print(out[0])
    save('branches',out)
def inverse():
    # Bound only propagation of a stated Z perturbation. No bound on model bias is assumed.
    out=[]
    for row in observed():
        if row['group']!='matched':continue
        z,Z=map(float,(row['z'],row['Z']))
        delta=Z*.01
        a=(.7 if row['law']=='D' else .5)
        c0=.3/gamma(1-a)
        inv=lambda t:sqrt(t*(1.875*t+z)/c0)
        ok=(1.875*(Z-delta)+z>0)
        if ok:
            lo,mid,hi=map(inv,(Z-delta,Z,Z+delta))
            e=max(hi-mid,mid-lo)/mid
        out.append(dict(tag=row['tag'],z=z,Z=Z,Ztol=delta,admissible=int(ok),mlo=lo if ok else '',
                    mhi=hi if ok else '',rel=e if ok else ''))
    print('Z tolerance',sum(r['admissible'] for r in out),max((r['rel'],r['tag']) for r in out if r['admissible']))
    save('domain',out)
def profile():
    r=next(t for t in observed() if t['tag']=='main_A_16_0_1_0')
    b1,b2,j=map(float,(r['b1'],r['b2'],r['j1']))
    L=16*L2;a=.5
    m,s,n=solve(a,L,b1,b2,j)
    fn={'ratio':lambda:ratio(a,b1,b2),'inverse':lambda:solve(a,L,b1,b2,j),
        'reconstruct_and_invert':lambda:solve(a,L,b1,b2,first(a,L,1)),
        'primary_profiles':lambda:(amp(0,m,.3/gamma(.5)),err(a,m)),
        'second_profiles':lambda:expansion(a,L,0,m,s,.3/gamma(.5))}
    print(sys.version,platform.machine(),platform.system())
    for name,method in fn.items():
        method()
        N=5000 if name!='second_profiles' else 300
        samples=timeit.repeat(method,number=N,repeat=7)
        print(name, N, 'median microseconds',1.e6*median(samples)/N,'raw seconds',samples)
if __name__=='__main__':
    branch();stress();inverse()
    if '--time' in sys.argv:profile()
