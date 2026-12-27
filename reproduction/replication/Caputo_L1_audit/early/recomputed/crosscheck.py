"""Independent test using convex weights and 3 x 3 linear solves per node."""
from critical import setup,run
from math import gamma
import numpy as np
def alternate(case,n,h,z):
    W,Q,g,xi,sat,kappa,eta,mu,delta,I0,B0,phi,v,w,rho,H,K=setup(case)
    T=h*n
    p=phi(0)/2
    b=g*(1-z*T**(-p))/rho
    X=np.zeros((n+1,4,3))
    X[0]=[1-I0,I0,0*I0,B0]
    for k in range(1,n+1):
        S,I,R,B=X[k-1]
        P=W@I
        L=b*Q*P/((1+sat*P)*(1+kappa*B))
        q=phi(B.mean())
        d=gamma(2-q)*h**q
        a=np.diff(np.arange(k+1,dtype=float)**(1-q))
        weights=np.r_[a[-1],-np.diff(a)[::-1]]
        assert weights.min()>=0 and abs(weights.sum()-1)<1e-12
        Hk=np.einsum('i,ijk->jk',weights,X[:k])
        for i,ell in enumerate(L):
            mat=np.eye(3)+d*np.array([[ell,0,-xi],[-ell,g,0],[0,-g,xi]])
            X[k,:3,i]=np.linalg.solve(mat,Hk[:3,i])
        X[k,3]=(Hk[3]+d*(eta*I+mu*P))/(1+delta*d)
    return T**p*(w@X[-1,1])
if __name__=='__main__':
    tests=[(case,512,h,z) for case in ('cycle','turn','slow') for h in (1.,4.) for z in (-.25,0.,.25)]
    err=[abs(alternate(*t)-run(*t)['scaled']) for t in tests]
    print(len(tests),'cross-checks, maximum absolute difference in scaled amplitude',max(err))
    assert max(err)<1e-10
