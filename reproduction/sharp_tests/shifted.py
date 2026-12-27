"""Separate phase-shift tests for the two equal-data laws."""
from math import log,sqrt,pi,cos
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import csv
from reference import Curve
from disc.short import run

K,C0,p = 1.875,.3/sqrt(pi),.25
beta,bv = .23*sqrt(pi)/2,.75
period = log(2)


def test(config):
    (z,c), k, m = config
    d, dx = {8:(6,.22),12:(7,.18)}[m]
    R = .5*k*log(2)
    T = c*2.**(2*k)
    L = k*log(2)
    n = 2**k if k == 16 else 76
    loss = z*T**(-p)
    Az = (sqrt(z*z+4*K*C0)-z)/(2*K)
    phase = p*log(c)+log(beta/(bv*Az))
    limit = -C0*(1-cos(2*pi*phase/period))/(p*(2*K*Az+z))

    def measure(law):
        Z = T**p*Curve(law,loss,T,m=m,d=d,depth=116).end[0]
        Y,F = run(law,k,z,c,n,spacing=dx)
        obs = np.r_[Y[:2].ravel(),F[:2]]
        X = Curve(law,loss,n,-L,m=m,d=d,depth=116)
        Y -= X.dense(1,n)
        e = np.maximum(abs(Y).max(axis=1),abs(Y[:,:2]+Y[:,2:4]).max(axis=1))/.4
        assert e[0] > e[1:].max()
        return Z,e.max(),obs
    Z0,E0,O0 = measure('A')
    Z1,E1,O1 = measure('B')
    obs = max(abs(O1-O0))
    assert obs==0
    row = dict(k=k,n=n,d=d,panels=m,z=z,c=c,obs_gap=obs,
               Z_base=Z0,Z_star=Z1,E_base=E0,E_star=E1,phase=phase,
               R2_delta_Z=R*R*(Z1-Z0),R2_delta_E=R*R*(E1-E0),pred_limit_Z=limit)
    print(z,c,k,m,row['R2_delta_Z'],row['R2_delta_E'],limit,flush=True)
    return row


# For half order, changing c from 1/4 to 4 shifts the phase by exactly log(2).
# At the last setting the leading gap in the amplitude vanishes.
settings = list(product([-1,1],[.25,4.])) + [(0,(bv*sqrt(C0/K)/beta)**4)]
with ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(test,product(settings,[16,96,384],[8,12])))
with open('shifted.csv','w',newline='') as stream:
    writer = csv.DictWriter(stream,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for key in ('R2_delta_Z','R2_delta_E'):
    spread = max(abs(u[key]-v[key]) for u,v in zip(rows[::2],rows[1::2]))
    assert spread<1e-8
    print(key,'maximum two-resolution difference',spread)
