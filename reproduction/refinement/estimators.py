"""Two feedback observations. Observation and first-step model are kept separate."""
from math import gamma,exp,log,sqrt,pi,ceil
from functools import lru_cache
import numpy as np
from scipy.special import digamma
L2=log(2.)
def k1(a): return 2.-2.**(1.-a)
def P(a): return gamma(1+a)*gamma(2-a)
def ratio(a,b1,b2): return b2/b1-k1(a)
def solve(a,L,b1,b2,j1,delta=1.,radius=.30,tol=1.e-13):
    # No evaluations of the order law. Solve for s = L(q-a).
    if not (0<a<1 and L>L2+np.euler_gamma and radius>0 and tol>0):
        raise ValueError('invalid order, mesh or tolerance')
    lo,hi=max(-a*L,-radius),min((1-a)*L,radius)
    X=exp(-a*L)
    W=j1-delta*b2
    def residual(s):
        q=a+s/L
        return k1(q)*b1+W*gamma(2-q)*X*exp(-s)-b2
    if W<=0 or b1<=0 or L<=L2+np.euler_gamma or not residual(lo)>0>residual(hi):
        raise ValueError('falling branch not bracketed')
    count=0
    while (hi-lo)>2*tol:
        mid=(lo+hi)/2
        if mid in (lo,hi):raise ArithmeticError('tolerance below floating resolution')
        if residual(mid)>0:lo=mid
        else:hi=mid
        count+=1
    s=(lo+hi)*.5
    return exp(-s),s,count
def solve_adaptive(a,L,b1,b2,j1,delta=1.,tol=1.e-13):
    """Locate the minimum and then the falling zero. Interior, simple roots only.
    Returns (M,s,root bisections). A further <=64 derivative tests find the minimum.
    Use the theorem's noise margins for data with uncertainty.
    """
    W=j1-delta*b2
    if not (0<a<1 and L>L2+np.euler_gamma and b1>0 and W>0 and tol>0):
        raise ValueError('invalid order, mesh, input or tolerance')
    # Log derivative ratio avoids underflow at large q L.
    def decreasing(q):
        return (log(W)+log(gamma(2-q))-L*q+log(L+digamma(2-q))
                -log(L2)-(1-q)*L2 > log(b1))
    if not decreasing(0.):
        raise ValueError('no decreasing branch')
    u=1.
    if not decreasing(u):
        l=0.
        for _ in range(64):
            v=(l+u)*.5
            if v==l or v==u: break
            if decreasing(v):l=v
            else:u=v
    def R(q):
        return k1(q)*b1+W*gamma(2-q)*exp(-L*q)-b2
    l=0.
    if not R(l)>0>R(u):
        raise ValueError('no certified interior sign change')
    n=0
    while L*(u-l)>2*tol:
        v=(l+u)*.5
        if v==l or v==u:raise ArithmeticError('tolerance below floating resolution')
        if R(v)>0:l=v
        else:u=v
        n+=1
    s=L*((l+u)*.5-a)
    return exp(-s),s,n

def first(a,L,lam):
    # Two uncoupled 3 by 3 NSFD systems after assembly of WI^0.
    z=gamma(2-a)*exp(-a*L)
    rate=lam*.2/1.04
    M=np.array([[1+z*rate,0.,-z],[-z*rate,1+z,0.],[0.,-z,1+z]])
    I=np.linalg.solve(M,np.array([[.6,.9],[.4,.1],[0.,0.]]))[1]
    return .4*I[0]+.7*I[1]
def amp(z,m,c0,K=1.875):
    return 2*c0*m*m/(z+sqrt(z*z+4*K*c0*m*m))
@lru_cache(None)
def coeff(a):
    # Unit impulse and unit step responses computed independently.
    J={.5:76,.7:3171}[a]
    G=gamma(2-a)
    j=np.arange(1,J+1,dtype=float)
    w=2*j**(1-a)-(j+1)**(1-a)-(j-1)**(1-a)
    rhs=np.zeros((J,2))
    rhs[0,0]=G
    rhs[1:,1]=G
    for i in range(1,J):
        rhs[i]+=w[:i]@rhs[i-1::-1]
    return rhs[:,0],rhs[:,1],j**a/gamma(1+a)
def err(a,m):
    c,d,u=coeff(a)
    vals=np.abs(c+m*(d-u))
    return vals.max(),vals.argmax()+1
def expansion(a,L,z,m,s,c0,K=1.875,bv=.75,j0=.23):
    # Logarithmic second term. Used for laws A,B; for C see scope in text.
    Z=amp(z,m,c0,K)
    G=gamma(2-a)
    Z2=Z+c0*m*m*s*(digamma(1-a)-2/a*log(bv*Z/(G*j0)))/(L*(2*K*Z+z))
    c,d,u=coeff(a)
    y=c+m*d
    r=np.arange(len(c)+1,dtype=float)
    a0=r**(1-a)
    w=-np.diff(a0,2)
    dw=np.diff(a0*np.log(np.maximum(1,r)),2)
    t=np.zeros_like(y)
    for i in range(1,len(y)):
        t[i]=w[:i]@t[i-1::-1]+dw[:i]@y[i-1::-1]-G*m*(digamma(2-a)+log(y[i-1]/G)/a)
    vals=abs(y-m*u+(s/L)*(t-m*u*(np.euler_gamma-log(m/P(a))/a)))
    return Z2,vals.max(),vals.argmax()+1
