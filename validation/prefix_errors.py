"""Compare predictions of the scanned maxima at the common radius; unknown c1."""
import pandas as pd
import numpy as np
from math import sqrt,gamma,log,sin,exp
from scipy.optimize import brentq
from scipy.special import digamma
from itertools import product
mset=pd.read_csv('crossing.csv',float_precision='round_trip')
refs=pd.read_csv('prefix.csv',float_precision='round_trip')
out=[]
P=gamma(1.5)**2
G=gamma(1.5)
n=np.arange(1,77)
K=-np.diff(np.sqrt(np.arange(77)),n=2)
D=np.diff(np.sqrt(np.arange(77))*np.log(np.maximum(1,np.arange(77))),n=2)
def profile(s,L):
    m=exp(-s)
    c=np.zeros(76)
    c[0]=G
    t=np.zeros(76)
    for i in range(1,76):
        c[i]=G*m+K[:i]@c[:i][::-1]
        t[i]=K[:i]@t[:i][::-1]+D[:i]@c[:i][::-1]-G*m*(digamma(1.5)+2*log(c[i-1]/G))
    E=abs(c-m*np.sqrt(n)/G+s/L*(t-m*np.sqrt(n)/G*(np.euler_gamma-2*log(m/P))))
    assert E.argmax()==0
    return max(E)
for r in mset.itertuples():
    if r.known_c1 or r.j==6: continue
    ref=refs[(refs.j==r.j)&(refs.panels==r.panels)].iloc[0]
    assert ref.gap>0
    L=2*r.j*log(2)
    h=r.M**-2
    lam=1-sqrt(h)
    delta=G*sqrt(h)
    def infected(I0):
        force=lam*.2/1.04
        return (1+delta)*(I0+delta*force)/((1+delta)**2+delta*force*(1+2*delta))
    j1=.4*infected(.4)+.7*infected(.1)
    eps=.01*sqrt(r.k*h)/L**2
    r1=-log(r.b1)
    s=L/r1*(-.10+.16/r1+.04*sin(r1)/r1**2)
    def mean(u):
        q=.5+u/L
        d=gamma(2-q)*h**q
        return ((2-2**(1-q))*r.b1+d*j1)/(1+d)
    b2=mean(s)
    estimates=dict(ratio=[],update=[],inversion=[],explicit=[])
    for sign in [-1,1]:
        y=b2+sign*eps
        fit=brentq(lambda u:mean(u)-y,-.3,.3,xtol=1.e-15)
        ratio=y/r.b1-(2-sqrt(2))
        q0=.5-log(ratio)/L
        v=(y-(2-2**(1-q0))*r.b1)/(sqrt(h)*(j1-y)*gamma(2-q0))
        estimates['ratio'].append(-log(ratio))
        estimates['update'].append(-log(v))
        estimates['inversion'].append(fit)
    def point(v,t):
        y=-log(v)
        return 1/y,-y/(-log(t)-np.euler_gamma)*log(G*v/(.23*sqrt(t)))
    for si,sm in product([-1,1],repeat=2):
        x1,y1=point(r.bk+si*eps,r.k*h)
        x2,y2=point(r.bM+sm*eps,r.M*h)
        estimates['explicit'].append(L/r1*(y2+(y1-y2)*(1/r1-x2)/(x1-x2)))
    for name,values in estimates.items():
        absE=max(abs(profile(u,L)-ref['first']) for u in values)
        out.append(dict(j=r.j,panels=r.panels,method=name,eps=eps,reference=ref['first'],maxAbsPrefixE=absE,percentage=100*absE/ref['first']))
pd.DataFrame(out).to_csv('prefix_errors.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))
