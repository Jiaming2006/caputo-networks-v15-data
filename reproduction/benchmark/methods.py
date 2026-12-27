"""Independent factor estimators and finite-coefficient predictions (g=delta=1)."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from math import exp,gamma,log,pi,sqrt,ceil
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.fft import next_fast_len
from scipy.special import digamma

ln2=log(2.)
def weight(q):
    return 2-2**(1-q)

def ratio(a,L,b,c):
    return c/b-weight(a)

def update(a,L,b,c,j):
    M=ratio(a,L,b,c)
    if b<=0 or M<=0 or j<=c: raise ValueError('inadmissible means')
    q0=a-log(M)/L
    if not 0<q0<1: raise ValueError('order outside (0,1)')
    v=(c-weight(q0)*b)/(exp(-a*L)*gamma(2-q0)*(j-c))
    if v<=0: raise ValueError('nonpositive factor')
    return v

def zero(a,L,b,c):
    return update(a,L,b,c,b*(1+exp(a*L)/gamma(2-a)))

def debias(a,L,b,c):
    M=ratio(a,L,b,c)
    return M+log(M)/L*(ln2*2**(1-a)-M*digamma(2-a))

def bounds(a,L,b,c,j,rad=.30):
    lo,hi=max(-a*L,-rad),min((1-a)*L,rad)
    W=j-c
    def residual(s):
        q=a+s/L
        return weight(q)*b+W*gamma(2-q)*exp(-q*L)-c
    if not (b>0 and W>0 and L>ln2+np.euler_gamma and residual(lo)>0>residual(hi)):
        raise ValueError('failed sign test')
    return lo,hi,residual

def root(a,L,b,c,j,rad=.30,tol=1.e-13,bisect=False):
    lo,hi,residual=bounds(a,L,b,c,j,rad)
    if bisect:
        while hi-lo>2*tol:
            s=(lo+hi)/2
            if s in (lo,hi): raise ArithmeticError('roundoff')
            if residual(s)>0: lo=s
            else: hi=s
        s=(lo+hi)/2
    else:
        # xtol + rtol*|s| <= tol for |s| <= 1 at tol=1e-13
        s=brentq(residual,lo,hi,xtol=.5*tol)
    return exp(-s)

def certify(a,L,b,c,j,m,v,rad=.3):
    # Bound the derivative in the variable m on an interval containing
    # the ratio and the root, using the bracket and the observations.
    lo,hi,_=bounds(a,L,b,c,j,rad)
    u=-log(ratio(a,L,b,c))
    l=a+min(lo,u)/L
    r=a+max(hi,u)/L
    assert 0<=l<r<=1 and l<=a-log(m)/L<=r
    P=max(abs(digamma(2-l)),abs(digamma(2-r)))
    B=max(abs(c-b*weight(l)),abs(c-b*weight(r)))
    D=1.13*(b*ln2*2**(1-l)+P*B)/(exp(-a*L)*(j-c))
    eta=D*exp(max(hi,u))/L
    assert abs(v-m)<=eta*abs(ratio(a,L,b,c)-m)+2e-12
    bd=eta*abs(v-ratio(a,L,b,c))/(1-eta) if eta<1 else ''
    if eta<1: assert abs(v-m)<=bd+2e-12
    return eta,bd

def factors(a,L,b,c,j,rad=.3):
    m=root(a,L,b,c,j,rad)
    v=update(a,L,b,c,j)
    res=dict(ratio=ratio(a,L,b,c),inv=m,one=v,zero=zero(a,L,b,c),deb=debias(a,L,b,c))
    assert min(res.values())>0 and all(0<a-log(w)/L<1 for w in res.values())
    eta,bd=certify(a,L,b,c,j,m,v,rad)
    return res,eta,bd

def first2(a,L,lam):
    u=gamma(2-a)*exp(-a*L)
    r=lam*.2/1.04
    return (.23+1.1*u*r)/(1+u+u*r*(1+u/(1+u)))

def J(a):
    P=gamma(2-a)*gamma(1+a)
    D=2**a-P
    chi=(D-weight(a))/(1+D)
    H=1/(1+a)-.5+a*(2-a)/12
    return ceil(max(2,2**(2+a)*a*H/chi,(4*a/chi)**(1/(2-2*a))))

class Profile:
    """Common arrays for the leading and corrected maxima, precomputed once per order."""
    def __init__(self,a,n):
        self.a=a
        self.G=G=gamma(2-a)
        self.P=G*gamma(1+a)
        self.n=n
        t=np.arange(n+1,dtype=float)
        p=t**(1-a)
        self.w=-np.diff(p,n=2)
        self.dw=np.diff(p*np.log(np.maximum(1.,t)),n=2)
        self.U=t[1:]**a/gamma(1+a)
        self.psi=float(digamma(2-a))
        self.psi1=float(digamma(1-a))
        A=np.ones(n)
        for k in range(1,n):
            A[k]=self.w[:k]@A[k-1::-1]
        self.A=A
        self.B=np.r_[0.,A[:-1].cumsum()]
        self.nn=next_fast_len(2*n-1,real=True)
        self.Af=np.fft.rfft(A,self.nn)
        # dw * A * c requires two truncated products. Circular padding of
        # 2n-1 alone would alias the triple product. Truncate dw*A first.
        tmp=np.fft.rfft(self.conv(self.Af,np.r_[0.,self.dw]),self.nn)
        self.C=self.conv(tmp,G*A)
        self.D=self.conv(tmp,G*self.B)-G*self.psi*self.B
        self.E=G*A
        self.F=G*self.B-self.U
    def conv(self,tr,y):
        return np.fft.irfft(tr*np.fft.rfft(y,self.nn),self.nn)[:self.n]
    def signed(self,m,sL,method='fft'):
        # Compute all coefficients including index 1 of the corrected profile.
        y=self.A+m*self.B
        v=np.empty_like(y)
        v[0]=0
        np.log(y[:-1],out=v[1:])
        if method=='fft':
            t=self.C+m*self.D-self.G*m/self.a*self.conv(self.Af,v)
        else:
            t=np.zeros_like(y)
            c=self.G*y
            for k in range(1,self.n):
                t[k]=(self.w[:k]@t[k-1::-1]+self.dw[:k]@c[k-1::-1]
                      -self.G*m*(self.psi+v[k]/self.a))
        return self.E+m*self.F+sL*(t-m*self.U*(np.euler_gamma-log(m/self.P)/self.a))
    def predict(self,L,z,K,C,bv,j0,m,method='leading'):
        d=sqrt(z*z+4*K*C*m*m)
        Z=(d-z)/(2*K) if z<=0 else 2*C*m*m/(d+z)
        if method=='leading':
            vals=abs(self.E+m*self.F)
        else:
            sL=-log(m)/L
            vals=abs(self.signed(m,sL,method))
            Z+=sL*C*m*m/d*(self.psi1-2/self.a*log(bv*Z/(self.G*j0)))
        k=vals.argmax()
        return Z,vals[k],k+1

profile=lru_cache(maxsize=192)(Profile)
