"""Reproduce the full-history L1-NSFD experiment with Python 3 and NumPy.
The auxiliary variable B starts at 0.035 on every node.
Each simulation restarts at time zero. The chosen Rc remains fixed until T.
A is a conjectured limiting amplitude. This is a finite-time comparison.
"""
from math import gamma, exp, log1p
from pathlib import Path
import csv
import numpy as np

def setup(case):
    W=np.array([[0.,2.,0.],[0.,0.,.5],[.5,0.,0.]])
    Q=np.array([1.,2.,1.])
    g,xi,sat,kappa,eta,mu,delta=1.,1.,.3,.2,.3,.2,.8
    I0=np.array([0.,.3,0.])
    B0=np.full(3,.035)
    ell=case
    phi=lambda b: .8+ell/(1.+log1p(1./b)) if b>0. else .8
    M=Q[:,None]*W
    lam,V=np.linalg.eig(M)
    j=np.argmax(lam.real)
    v=V[:,j].real
    v=v/v[-1]
    w=np.linalg.inv(V)[j,:].real*V[-1,j].real
    rho=lam[j].real
    assert np.allclose(w@M,rho*w) and np.allclose(w@v,1.)
    H=(eta*v+mu*(W@v))/delta
    K=g*((w*v)@((1+g/xi)*v+sat*(W@v)+kappa*H))
    return W,Q,g,xi,sat,kappa,eta,mu,delta,I0,B0,phi,v,w,rho,H,K

def run(case,N,h,z,return_path=False):
    W,Q,g,xi,sat,kappa,eta,mu,delta,I0,B0,phi,v,w,rho,H,K=setup(case)
    T=N*h
    alpha=phi(0.)
    p=.5*alpha
    rc=1-z*T**(-p)
    beta=g*rc/rho
    C0=(w@I0)/gamma(1-alpha)
    A=((g*g*z*z+4*K*C0*exp(-case/p))**.5-g*z)/(2*K)
    X=np.empty((N+1,12))
    X[0]=np.r_[1-I0,I0,np.zeros(3),B0]
    # Difference form: history = x[n-1] - sum_{j=1}^{n-1} a_j dx[n-j].
    # Using a first difference of powers avoids cancellation of second differences.
    dx=np.empty((N,12))
    logj=np.log(np.arange(1,N+1,dtype=float))
    powers=np.empty(N+1)
    powers[0]=0.
    for n in range(1,N+1):
        S,I,R,B=X[n-1].reshape(4,3)
        q=phi(float(B.mean()))
        d=gamma(2-q)*h**q
        powers[1:n+1]=np.exp((1-q)*logj[:n])
        history=X[n-1]-(powers[n:1:-1]-powers[n-1:0:-1])@dx[:n-1]
        hs,hi,hr,hb=history.reshape(4,3)
        P=W@I
        L=beta*Q*P/((1+sat*P)*(1+kappa*B))
        mg,mx=1+d*g,1+d*xi
        S1=(hs+d*xi*hr/mx+d*d*xi*g*hi/(mg*mx))/(1+d*L*(1+d*g+d*xi)/(mg*mx))
        I1=(hi+d*L*S1)/mg
        R1=(hr+d*g*I1)/mx
        B1=(hb+d*(eta*I+mu*P))/(1+d*delta)
        X[n,:3],X[n,3:6],X[n,6:9],X[n,9:]=S1,I1,R1,B1
        dx[n-1]=X[n]-X[n-1]
    mass=float(np.max(abs(X[:,:3]+X[:,3:6]+X[:,6:9]-1.)))
    assert mass<1e-9 and X.min()>-1e-11
    if return_path:
        return X
    y=w@I1
    tail=T**p*y
    baseline=((g*g*z*z+4*K*C0)**.5-g*z)/(2*K)
    return dict(Auncorrected=baseline,err_uncorrected_pct=100*abs(tail/baseline-1),ell=case,N=N,h=h,T=T,z=z,Rc=rc,alpha=alpha,K=K,C0=C0,A=A,scaled=tail,
                rel_pct=100*abs(tail/A-1),direction_pct=100*max(abs(I1/y-v))/max(v),
                full_pct=100*max(abs(T**p*X[-1,3:]-A*np.r_[v,(g/xi)*v,H]))/max(A*np.r_[v,(g/xi)*v,H]),
                mass_error=mass,min_state=float(X.min()),peak_feedback=float(X[:,9:].mean(axis=1).max()),last_feedback=float(B1.mean()),last_order=q)
if __name__=='__main__':
    jobs=[(ell,n,4.,z) for n in (512,2048,8192,16384) for ell in (-.1,0.,.1) for z in (-.25,0.,.25)]
    with Path(__file__).with_name('window.csv').open('w',newline='') as file:
        for j,job in enumerate(jobs):
            row=run(*job)
            if j==0:
                writer=csv.DictWriter(file,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(*job, *(round(row[k],7) for k in ('A','scaled','rel_pct','err_uncorrected_pct')),flush=True)
