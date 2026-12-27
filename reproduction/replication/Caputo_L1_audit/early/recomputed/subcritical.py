"""Check a fixed subcritical threshold separately from the window scaling."""
from critical import setup,run
import csv
from pathlib import Path
from math import gamma
import numpy as np
rows=[]
for case in ('cycle','slow'):
    W,Q,g,xi,sat,kappa,eta,mu,delta,I0,B0,phi,v,w,rho,H,K=setup(case)
    rc=.8
    F=(g*rc/rho)*(Q[:,None]*W)
    G=eta*np.eye(3)+mu*W
    alpha=phi(0.)
    C=1/gamma(1-alpha)
    CI=np.linalg.solve(g*np.eye(3)-F,C*I0)
    CR=g*CI/xi
    CB=(C*B0+G@CI)/delta
    for n in [512,2048,8192]:
        h=4.
        T=n*h
        z=(1-rc)*T**(alpha/2)
        path=run(case,n,h,z,return_path=True)
        I,R,B=T**alpha*path[-1,3:].reshape(3,3)
        err=lambda v,c:100*max(abs(v-c))/max(c)
        rows.append(dict(case=case,Rc=rc,N=n,T=T,h=h,alpha=alpha,I_pct=err(I,CI),R_pct=err(R,CR),B_pct=err(B,CB)))
with Path(__file__).with_name('subcritical.csv').open('w',newline='') as file:
    wr=csv.DictWriter(file,fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
