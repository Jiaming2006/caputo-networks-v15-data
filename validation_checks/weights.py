"""Appendix B.3, empirical checks. Run from the archive root with Python 3."""
import csv,sys
import numpy as np
from math import log1p,expm1,isclose
from scipy.integrate import quad
from scipy.special import beta

def gap_ratio(q,r,n):
    # Differences of increments, computed without differencing three large powers.
    j=np.arange(1,n,dtype=float)
    k=np.zeros_like(j)
    z=1/j[1:]
    k[0]=-2*expm1(-q*np.log(2))
    k[1:]=-j[1:]**(1-q)*(np.expm1((1-q)*np.log1p(z))+np.expm1((1-q)*np.log1p(-z)))
    assert (k>0).all()
    a=-n**(1-q)*expm1((1-q)*log1p(-1/n))
    return 1-np.sum(k*np.expm1(-r*np.log1p(-j/n)))/a

def integral(q,r):
    def f(y):
        if y==0: return q*r
        if y==1: return q
        return -q*expm1(r*log1p(-y))/y
    return quad(f,0,1,weight="alg",wvar=(-q,-r),limit=600,epsabs=1e-11,epsrel=1e-11)

if __name__=="__main__":
    out=csv.writer(sys.stdout)
    out.writerow(['q','r','quadrature_gap','beta_gap','gap_256','gap_4096','gap_65536','gap_1048576'])
    for q in (.3,.5,.7,.94):
        for d in (-.05,0,.05):
            r=(1-q)+d
            limit=(1-q-r)*beta(1-q,1-r)
            v,err=integral(q,r)
            assert isclose(1-v,limit,abs_tol=2e-9,rel_tol=2e-9)
            finite=[gap_ratio(q,r,2**i) for i in (8,12,16,20)]
            assert abs(finite[-1]-limit) < abs(finite[0]-limit)
            out.writerow([q,r,1-v,limit,*finite])
