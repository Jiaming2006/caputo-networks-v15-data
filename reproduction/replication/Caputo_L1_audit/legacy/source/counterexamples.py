"""Finite illustration of the hidden-pulse counterexample and the initial coefficient.
For a prescribed grid we choose finitely many smooth pulses in logarithmic gaps.
The construction for the infinite trajectory is proved separately in section 11.
"""
from math import log,exp,gamma,isclose
from pathlib import Path
import csv
import numpy as np
import window

original=window.setup

def run_custom(phi,h,n,zeroB=False):
    def custom(ell):
        a=list(original(0.))
        a[11]=phi
        if zeroB:
            a[10]=np.zeros(3)
        return tuple(a)
    window.setup=custom
    try:
        return window.run(0.,n,h,0.,return_path=True)
    finally:
        window.setup=original

def pulses():
    base=run_custom(lambda b:.8,4.,4096)
    r=-np.log(base[:-1,9:].mean(axis=1))
    a=np.unique(r)
    dist=np.diff(a)
    # Equally spread ranks, selecting only gaps strictly inside the sampled range.
    sel=[int(j) for j in np.linspace(0,len(dist)-1,12)]
    centers=(a[sel]+a[np.array(sel)+1])/2
    widths=dist[sel]/4
    assert np.min(widths)>1e-12
    def law(b):
        if b<=0: return .8
        x=-log(b)
        q=(x-centers)/widths
        m=np.abs(q)<1.
        if not np.any(m): return .8
        return .8+.16*exp(1.-1./(1.-q[m][0]**2))/x
    with Path(__file__).with_name("pulses.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(['log_center','half_width','nearest_log_query','order_at_peak'])
        for c,w in zip(centers,widths):
            d=np.min(abs(c-r))
            assert d>w
            wr.writerow([c,w,d,law(exp(-c))])
    new=run_custom(law,4.,4096)
    assert np.array_equal(base,new)
    print('4096 updates, 12 hidden bumps, maximum state difference',np.max(abs(new-base)))

def first_step():
    out=Path(__file__).with_name('startup.csv')
    with out.open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['alpha','ell','h','scaled_first_step','exact_discrete','limit_discrete','limit_continuous'])
        W,Q,g,xi,sat,kappa,eta,mu,delta,I0,*_=original(0.)
        j0=np.mean(eta*I0+mu*W@I0)
        for alpha in [.5,.8]:
            for ell in [-.1,0.,.1]:
                def order(b):
                    if b<=0.: return alpha
                    return alpha+ell/(1.+log(1.+1./b))
                for h in [1.e-2,1.e-4,1.e-6,1.e-8]:
                    x=run_custom(order,h,1,True)
                    value=np.mean(x[1,9:])/(h**alpha*j0)
                    k=gamma(2.-alpha)
                    exact=k/(1+delta*k*h**alpha)
                    assert isclose(value,exact,rel_tol=1e-12)
                    wr.writerow([alpha,ell,h,value,exact,k,exp(-ell/alpha)/gamma(1+alpha)])
    print('24 first-step checks passed')

if __name__=='__main__':
    first_step()
    pulses()
