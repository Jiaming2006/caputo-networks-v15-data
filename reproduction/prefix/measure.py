"""Independent direct prefix and quadrature of the scaled limits."""
import csv
from math import log, exp, gamma,sqrt,pi, log1p
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.integrate import quad
from reference import Curve
from disc.short import run
a=.5; J=76
base=8*log(2); K=1.875; C=.3/sqrt(pi)
m=exp(-.04)
def H(r):
    u=(r-2.35)/.65
    return .02*max(1-u*u,0)**8
A=2*C*m*m/(1+sqrt(1+4*K*C*m*m))
loc=-log(.75*A); start=-log(m*.23/gamma(1+a))
clim=-C*m*m*H(loc)/(.25*(2*K*A+1))
# Integrate on each component of the support, in the variable v=-log y.
def f(v): return exp(-v)*H(start+a*v)/(1-exp(-v))**.5
v0=(1.70-start)/a
assert v0>0
elim=-m/(a*gamma(a))*quad(f,v0,v0+1.3/a,epsabs=1e-15,epsrel=1e-13)[0]
print('log positions, limits',loc,start,clim,elim,flush=True)

def solve_direct(k,law):
    x=2.**(-k/2); L=k*log(2)
    I0=np.array([.4,.1]);S0=1-I0
    U=np.zeros((J+1,8))
    margin=1e10
    for j in range(1,J+1):
        _,I,_,B=U[j-1].reshape((4,2)); I=I0+x*I
        WI=I[::-1]*np.array([2.,.5]); rate=(1-x)*WI/((1+.2*WI)*(1+.3*x*B))
        q=a
        if j>=2:
            b=x*B.mean(); r=-log(b); den=r+log1p(2*b)
            center=min((base*2**i for i in range(10)),key=lambda t:abs(r-2.35-t))
            offset=abs(r-2.35-center)-.65
            margin=min(margin,offset)
            q+=.02/den+(H(r-center)/den**3 if law=='B' else 0.)
        w=-np.diff(np.arange(j+1,dtype=float)**(1-q),2)
        hist=w@U[j-1:0:-1]
        d=gamma(2-q)*exp((a-q)*L)
        for i,l in enumerate(rate):
            mat=np.array([[l,0,-1],[-l,1,0],[0,-1,1]])
            force=np.array([-l*S0[i],l*S0[i]-I0[i],I0[i]])
            U[j,i:6:2]=np.linalg.solve(np.eye(3)+x*d*mat,hist[i:6:2]+d*force)
        U[j,6:]=(hist[6:]+d*(.6*I+.4*WI))/(1+x*d)
    return U[1:,2:],margin

def trial(cfg):
    k,panels=cfg
    d,spacing={8:(6,.22),12:(7,.18),16:(7,.14)}[panels]
    T=2.**(2*k); R=a*k*log(2); x=2.**(-k/2)
    obsN=k*k
    n=2**k if k==16 else obsN
    out={'k':k,'panels':panels,'degree':d,'spacing':spacing,'n':n,'observed':obsN}
    states=[]; checks=[]
    for law in 'AB':
        Z=exp(R)*Curve(law,x,T,m=panels,d=d,depth=118).end[0]
        Y,_=run(law,k,1.,1.,n,spacing=spacing)
        X=Curve(law,x,n,-k*log(2),m=panels,d=d,depth=118)
        U,margin=solve_direct(k,law)
        states.append(Y[:obsN].copy());checks.append(U)
        rq=-np.log(x*.5*(Y[:obsN-1,4]+Y[:obsN-1,5]))
        clearance=min(np.min(abs(rq-2.35-base*2**i))-.65 for i in range(10))
        assert clearance>0
        out[law+'clearance']=clearance
        e=Y-X.dense(1,n)
        vals=abs(np.c_[e,-e[:,:2]-e[:,2:4]]).max(axis=1)/.4
        out.update({law+'Z':Z,law+'E':vals.max(),law+'peak':int(1+vals.argmax()),law+'margin':vals[0]-vals[1:].max(),law+'direct':np.max(abs(U-Y[:J])),law+'offset':margin})
    out['obs']=np.max(abs(states[0]-states[1]));out['obsDirect']=np.max(abs(checks[0]-checks[1]))
    out['gapZ']=R**2*(out['BZ']-out['AZ']);out['gapE']=R**2*(out['BE']-out['AE'])
    out['limitZ']=clim;out['limitE']=elim
    print(k,panels,out['gapZ'],out['gapE'],out['obs'],out['Aoffset'],out['Apeak'],out['Bpeak'],flush=True)
    assert out['obs']==out['obsDirect']==0 and margin>0
    assert max(out['Adirect'],out['Bdirect'])<5e-12
    return out
levels=[16,32,64,128,256]
with ThreadPoolExecutor(max_workers=3) as pool:
    rows=list(pool.map(trial,[(k,p) for k in levels for p in [8,12,16]]))
with open('prefix.csv','w',newline='') as file:
    w=csv.DictWriter(file,list(rows[0])); w.writeheader();w.writerows(rows)
for key in ('gapZ','gapE'):
    print('largest spread',key,max(np.ptp([r[key] for r in rows if r['k']==k]) for k in levels))
