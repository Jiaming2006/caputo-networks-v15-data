"""Test the implicit phase formula on a second, non-symmetric network.
Reuses the exact same full history time stepping as window.py, supplies new model coefficients.
"""
from math import sin,log,gamma,sqrt,exp
from pathlib import Path
import csv
import numpy as np
import window
alpha=.8
p=.4
ampl=.2
def phi(b):
    if b<=0: return alpha
    r=max(3.,-log(b))
    return alpha+ampl*sin(r)/r
W=np.array([[0.,1.5,.2],[.5,0.,.3],[.7,.15,0.]])
Q=np.array([.8,1.1,1.25])
M=Q[:,None]*W
eig,V=np.linalg.eig(M)
j=np.argmax(eig.real)
rho=eig[j].real
v=V[:,j].real/V[-1,j].real
w=np.linalg.inv(V)[j].real*V[-1,j].real
assert np.all(v>0) and np.all(w>0) and np.allclose(w@M,rho*w) and np.allclose(w@v,1)
g,xi,a,k,eta,mu,delta=1.,1.,.3,.2,.3,.2,.8
I0=np.array([0.,.3,0.])
B0=np.full(3,.035)
H=(eta*v+mu*W@v)/delta
bv=H.mean()
K=g*(w*v)@((1+g/xi)*v+a*(W@v)+k*H)
C0=(w@I0)/gamma(1-alpha)
u0=sqrt(C0/K)
def newsetup(case):
    return W,Q,g,xi,a,k,eta,mu,delta,I0,B0,phi,v,w,rho,H,K
def get_implicit(T):
    l,u=u0*exp(-ampl/alpha),u0*exp(ampl/alpha)
    def rhs(x):
        r=p*log(T)-log(bv*x)
        return u0*exp(-ampl*sin(r)/alpha)
    for _ in range(70):
        x=.5*(l+u)
        if x>rhs(x): u=x
        else: l=x
    assert abs(x-rhs(x))<1e-14
    return x
def generate():
    print('rho, v, w, K, C0, bv',rho,v,w,K,C0,bv,flush=True)
    default=window.setup
    try:
        window.setup=newsetup
        with Path(__file__).with_name('phase.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['h','n','T','scaled','implicit','phase_ignored','implicit_error_pct','phase_ignored_error_pct','direction_error_pct'])
            for h in (.5,4.):
                X=window.run(0.,16384,h,0.,return_path=True)
                assert X.min()>=-1e-12 and np.max(abs(X[:,:3]+X[:,3:6]+X[:,6:9]-1))<1e-10
                for m in range(8,15):
                    n=2**m
                    T=h*n
                    I=X[n,3:6]; Y=w@I
                    amp=T**p*Y
                    req=get_implicit(T)
                    arg=p*log(T)
                    raw=u0*exp(-arg*(phi(exp(-arg))-alpha)/alpha)
                    assert arg-log(bv*req)>3.
                    line=[h,n,T,amp,req,raw,100*abs(amp/req-1),100*abs(amp/raw-1),100*np.max(abs(I/Y-v))/np.max(v)]
                    writer.writerow(line)
                    print(' '.join('%.7g'%z for z in line),flush=True)
    finally:
        window.setup=default
if __name__=='__main__':
    generate()
