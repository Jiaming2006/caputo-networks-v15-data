"""Direct all-history, full eight-equation L1 vs six-component implementation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from itertools import product
from math import log, pi, sqrt, exp, sin, gamma
import csv
from pathlib import Path
import numpy as np
from short import simulate

def all_history(law,k,z,c,N):
    a=.5 if law!='D' else .7
    H=2**(-k*a)
    lam=1-z*H*c**(-a*.5)
    X0=np.array([.6,.9,.4,.1,0,0,0,0])
    U=np.zeros((N+1,8))
    d=np.zeros_like(U)
    W=np.array([[0.,2.],[.5,0.]])
    G=.6*np.eye(2)+.4*W
    j=np.arange(1,N+1,dtype=float)
    logj=np.log(j); step=np.log1p(1/j)
    for n in range(1,N+1):
        x=X0+H*U[n-1]
        b=np.mean(x[6:])
        if not b: q=a
        elif law=='D': q=.7+.4*b/(1+2*b)
        else:
            r=log(2/b)
            q=.5+dict(A=-.09,B=-.5*log(pi/4),C=-.065+.05*sin(2*log(r)))[law]/r
        wi=W@x[2:4]
        L=lam*wi/(1+.2*wi)/(1+.3*x[6:])
        J=np.zeros((8,8))
        for i in range(2):
            J[i,i]=-L[i]; J[i,i+4]=1; J[i+2,i]=L[i]
            J[i+2,i+2]=-1; J[i+4,i+2]=1; J[i+4,i+4]=-1; J[i+6,i+6]=-1
        source=J@X0
        source[6:]=G@x[2:4]
        ratio=gamma(2-q)*2.**(-k*(q-a))
        coeff=np.exp((1-q)*logj[:n-1])*np.expm1((1-q)*step[:n-1])
        rhs=U[n-1]+ratio*source-coeff[::-1]@d[1:n]
        U[n]=np.linalg.solve(np.eye(8)-H*ratio*J,rhs)
        d[n]=U[n]-U[n-1]
    return U[1:]

if __name__=='__main__':
    rows=[]
    for law,k,z in product('ABCD',(4,10,20,64,200),(-1,0,1)):
        c=4.**z
        N=4096 if k==4 else 1024
        direct=all_history(law,k,z,c,N)
        base=simulate(law,k,z,c,N)
        finer=simulate(law,k,z,c,N,spacing=.22)
        err=np.max(np.abs(base-direct[:,2:]))
        err2=np.max(np.abs(finer-direct[:,2:]))
        cons=np.max(np.abs(direct[:,:2]+direct[:,2:4]+direct[:,4:6]))
        assert max(err,err2,cons)<1e-9
        row=dict(law=law,k=k,z=z,c=c,N=N,max_scaled_diff_coarse=err,
                 max_scaled_diff_finer=err2,max_scaled_mass_defect_direct=cons)
        rows.append(row)
    with open(Path(__file__).resolve().with_name('direct.csv'),'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0])); out.writeheader(); out.writerows(rows)
    for key in list(rows[0])[-3:]:
        print(key, max(r[key] for r in rows))
