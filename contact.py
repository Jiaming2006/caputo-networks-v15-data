"""Auxiliary contact tests. Current-state order and geometric physical times.
This diagnostic does not implement the paper's uniform-grid NSFD method."""
from math import exp, log, sqrt, gamma, log1p
import numpy as np, csv
from scipy.optimize import brentq
def solve(step,nonconstant):
    n0=round(40/step); n=round(640/step)+n0
    alpha=.5; x0=.2
    b=np.empty(n+1); I=b.copy(); db=b.copy(); di=b.copy()
    b[0]=I[0]=x0
    # I=spreader state, b=B=R; t_1=exp(-40+step)
    s=np.exp(-step*np.arange(n+1))
    dlast=log1p(-s[1])
    ld=np.log1p(-s[1:]); ratio=(s[1:-1]-s[2:])/(1-s[2:])
    logr=np.log1p(-ratio)
    ans=[]; C=sqrt(x0/gamma(.5)/2)
    for k in range(1,n+1):
        T=(k-n0)*step
        def state(q):
            fac=exp(-q*T)/gamma(2-q)
            d=fac*exp(-q*dlast)
            ib=d*I[k-1]; rb=d*b[k-1]
            if k>=2:
                # first cell starts at physical zero
                w1=fac*((-np.expm1((1-q)*ld[k-2]))/s[k-1])
                ib-=w1*di[1]; rb-=w1*db[1]
            if k>=3:
                w=fac*np.exp(-q*ld[1:k-1])*((-np.expm1((1-q)*logr[:k-2]))/ratio[:k-2])
                ib-=np.dot(w,di[k-1:1:-1]); rb-=np.dot(w,db[k-1:1:-1])
            a=1+1/(1+d); bb=d+rb/(1+d)
            i=2*ib/(bb+sqrt(bb*bb+4*a*ib))
            return i,(i+rb)/(1+d)
        q=alpha
        if nonconstant:
            def eq(q):return q-alpha+1/sqrt(max(9,-log(state(q)[1])))
            q=brentq(eq,.16,.50,xtol=5e-15)
            assert abs(eq(q))<5e-13
        I[k], b[k]=state(q)
        di[k]=I[k]-I[k-1]; db[k]=b[k]-b[k-1]
        assert 0<I[k]<1 and 0<b[k]<1 and I[k]+b[k]<1
        if T in (64,160,320,640):
            R=T/4; logratio=log(I[k]/C)+R-(sqrt(R)/alpha if nonconstant else 0.)
            ans.append((step,int(nonconstant),T,q,logratio,2*(log(I[k]/C)+R)-(alpha-q)*T+log(gamma(1-q)/gamma(.5))))
    return ans
if __name__=='__main__':
    with open("contact.csv","w",newline="") as f:
        w=csv.writer(f);w.writerow(["logstep","unbounded","log_t","q","log_amplitude_ratio","log_balance_residual"])
        for step in (.25,.125):
            for mode in (False,True):
                rows=solve(step, mode);w.writerows(rows);print(rows[-1],flush=True)
    with open("pulse.csv","w",newline="") as f:
        w=csv.writer(f);w.writerow(["n","max_width","min_separation","max_separation","min_gap"])
        for n in range(7,20):
            # Crossing obstruction with x_1=.8 C and x_2=.9 C, bounded timing ratio exp(20),
            # illustrative upper bound .02 for each offset error
            lo=log(.9/.8)-.04;hi=log(.9/.8)+5+.04
            assert 2**(1-n)<lo and hi<2**n-1
            w.writerow([n,2**(1-n),lo,hi,2**n-1])
