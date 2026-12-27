"""Additional two-node tests at other orders and matching offsets."""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import log,exp,sqrt,gamma,pi
from statistics import median
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma
from reference import Curve
from disc.short import run


def evaluate(case):
    law,k,z,c = case
    a = .7 if law == 'D' else .5
    G, H = gamma(2-a),gamma(1+a)
    P = G*H
    C0,K = .3/gamma(1-a),1.875
    L = k*log(2)
    x = exp(-a*L)
    T = c*2.**(2*k)
    loss = z*T**(-a/2)
    J = 76 if a == .5 else 3171
    n = 2**k if k <= 20 else J

    def measure(m,d,dx):
        Z = T**(a/2)*Curve(law,loss,T,m=m,d=d,depth=114).end[0]
        X = Curve(law,loss,n,-L,m=m,d=d,depth=114)
        Y,F = run(law,k,z,c,n,spacing=dx)
        Y -= X.dense(1,n)
        e = np.maximum(abs(Y).max(axis=1),abs(Y[:,:2]+Y[:,2:4]).max(axis=1))/.4
        return Z,e,F[:2]

    Z,e,(b,b2) = measure(10,7,.18)
    Z0,e0,pair = measure(8,6,.22)
    assert abs(b/pair[0]-1)+abs(b2/pair[1]-1) < 1e-12
    assert e0.argmax() == e.argmax()
    D = G*x
    p = (1-loss)*.2/1.04
    j1 = (.23+1.1*D*p)/(1+D+p*D*(1+D/(1+D)))

    def weight(q):
        return 2-2**(1-q)

    def residual(q):
        return weight(q)*b+(j1-b2)*gamma(2-q)*exp(-q*L)-b2

    assert residual(0)>0>residual(1)
    q = brentq(residual,0,1,xtol=1e-15)
    rt = log((4 if a==.7 else 2)/b)
    true = a+(-.09 if law=='A' else -a*log(P))/rt+(.05/rt**2 if a==.7 else 0)
    assert abs(q-true)<1e-14
    M = b2/b-weight(a)
    q0 = a-log(M)/L
    assert 0<q0<1
    one = (b2-weight(q0)*b)/(x*(j1-b2)*gamma(2-q0))
    zero = (b2-weight(q0)*b)/(x*(b*(1+1/D)-b2)*gamma(2-q0))
    inv = exp(-L*(q-a))
    assert min(one,zero,inv,M)>0

    # Independently construct all second differences, including the order derivative.
    r = np.arange(J+1,dtype=float)
    W = -np.diff(r**(1-a),2)
    V = np.diff(r**(1-a)*np.log(np.maximum(1,r)),2)
    def predict(m):
        u = -log(m)/L
        A = (sqrt(z*z+4*K*C0*m*m)-z)/(2*K)
        A2 = A+u*C0*m*m*(digamma(1-a)-2/a*log(.75*A/(G*.23)))/(2*K*A+z)
        U = np.zeros(J)
        U[0] = G
        d = np.zeros(J)
        for i in range(1,J):
            U[i] = G*m+W[:i]@U[i-1::-1]
            d[i] = W[:i]@d[i-1::-1]+V[:i]@U[i-1::-1]-G*m*(digamma(2-a)+log(U[i-1]/G)/a)
        v = m*r[1:]**a/H
        base = abs(U-v)
        corr = abs(U-v+u*(d-v*(np.euler_gamma-log(m/P)/a)))
        return dict(Z=100*abs(A/Z-1), E=100*abs(base.max()/e.max()-1),
                    Z2=100*abs(A2/Z-1), E2=100*abs(corr.max()/e.max()-1),
                    peak=base.argmax()+1, peak2=corr.argmax()+1)

    row = dict(law=law,k=k,z=z,c=c,n=n,peak=e.argmax()+1,
               Z=Z,E=e.max(),b1=b,b2=b2,j1=j1,M=M,Minv=inv,Mone=one,Mzero=zero,
               deltaZ=abs(Z-Z0),deltaE=max(abs(e0-e)))
    for tag,est in [('M',M),('inv',inv),('one',one),('zero',zero)]:
        for var,val in predict(est).items():
            row[tag+var] = val
    print(case,'peak',row['peak'],row['invpeak2'],row['onepeak2'],flush=True)
    return row


def study(mode):
    if mode=='alt':
        ks = [12,16,20,24,48,96,192]
        cases = product(['D'],ks,[-1,0,1],[1.])
        name = 'altobs.csv'
    elif mode=='window':
        ks = [16,24,48,96,192]
        cases = product('AB',ks,[-1,1],[.25,4.])
        name = 'newobs.csv'
    else:
        raise ValueError(mode)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(evaluate,cases))
    with open(name,'w',newline='') as stream:
        writer = csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Maximum refinement changes',max(r['deltaZ'] for r in rows),max(r['deltaE'] for r in rows))
    for k in ks:
        group = [r for r in rows if r['k']==k]
        for meth in ('M','inv','one','zero'):
            print(k,meth,[round(median(r[meth+v] for r in group),7) for v in ('Z','E','Z2','E2')])
