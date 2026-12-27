"""Pair H.3 with second-mean inversion and one update at the common noise budget."""
import pandas as pd
from math import sqrt,gamma,log,sin,exp
from scipy.optimize import brentq
data=pd.read_csv('crossing.csv',float_precision='round_trip')
records=[]
for r in data.itertuples():
    if r.known_c1: continue
    L=2*r.j*log(2)
    h=2.**(-2*r.j)
    D=gamma(1.5)*sqrt(h)
    lam=1-sqrt(h)
    def infected(I0,WI):
        force=lam*WI/(1+.2*WI)
        return (1+D)*(I0+D*force)/((1+D)**2+D*force*(1+2*D))
    j1=.4*infected(.4,.2)+.7*infected(.1,.2)
    eps=.01*sqrt(r.k*h)/L**2
    r1=-log(r.b1)
    s=L/r1*(-.10+.16/r1+.04*sin(r1)/r1**2)
    def mean(u):
        q=.5+u/L
        d=gamma(2-q)*h**q
        return ((2-2**(1-q))*r.b1+d*j1)/(1+d)
    b2=mean(s)
    assert abs(b2-r.b2)<1.e-14
    errors=[]
    for sign in [-1,1]:
        y=b2+sign*eps
        fit=brentq(lambda u:mean(u)-y,-.3,.3,xtol=1.e-15)
        ratio=y/r.b1-(2-sqrt(2))
        q0=.5-log(ratio)/L
        v=(y-(2-2**(1-q0))*r.b1)/(sqrt(h)*(j1-y)*gamma(2-q0))
        errors.append([L**2*abs(x-s) for x in [-log(ratio),-log(v),fit]])
    ratio,update,inversion=map(max,zip(*errors))
    records.append(dict(j=r.j,panels=r.panels,order=r.order,eps=eps,s=s,ratio=ratio,update=update,inversion=inversion,explicit=r.corner_L2s))
frame=pd.DataFrame(records)
print(frame.to_string(index=False))
frame.to_csv('paired.csv',index=False)
