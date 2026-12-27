"""Independent positive-weight L1 and batched direct linear solves versus archived difference-form solver.
Rebuild 36 + 16 + 2 complete paths. No truncation, no kernel compression.
"""
import csv
from math import sqrt,gamma,log,sin,log1p
from pathlib import Path
import sys
import numpy as np
if not __debug__: raise RuntimeError('Use enabled assertions.')
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'source'))
import window,phase

def solve(kind,ell,N,h,z,x0):
    phase_run=(kind=='phase')
    if phase_run:
        W=np.array([[0,1.5,.2],[.5,0,.3],[.7,.15,0.]])
        M=np.diag([.8,1.1,1.25])@W
        r0=max(np.linalg.eigvals(M).real)
    else:
        W=np.array([[0,2.,0],[0,0,.5],[.5,0,0]])
        M=np.diag([1.,2.,1.])@W
        r0=1.
    F=M*((1-z*(N*h)**(-.4))/r0)
    Y=np.empty((N+1,12))
    Y[0]=np.r_[1-x0,x0,[0.,0.,0.],[.035]*3]
    j=np.arange(1,N,dtype=float)
    lj,ld=np.log(j),np.log1p(1/j)
    w=np.empty(N);a=np.empty(N);a[0]=1.
    mat=np.zeros((3,3,3))
    massW=0.
    qlow=1.; qhigh=0.
    for n in range(1,N+1):
        _,i,_,b=Y[n-1].reshape(4,3)
        beta=b.mean()
        if phase_run:
            r=max(-log(beta),3.)
            q=.8+.2*sin(r)/r
        else:
            q=.8+ell/(1.+log1p(1./beta))
        qlow=min(qlow,q);qhigh=max(qhigh,q)
        delta=gamma(2-q)*h**q
        if n>1:
            s=1.-q
            if q!=.8: a[1:n]=np.exp(s*lj[:n-1])*np.expm1(s*ld[:n-1])
            else: a[n-1]=np.exp(s*lj[n-2])*np.expm1(s*ld[n-2])
            w[1:n]=a[n-2::-1]-a[n-1:0:-1]
        w[0]=a[n-1]
        assert w[:n].min()>0
        massW=max(massW,abs(w[:n].sum()-1))
        rhs=(w[:n] @ Y[:n]).reshape(4,3)
        inc=(F@i)/((1+.3*(W@i))*(1+.2*b))
        mat[:,0,0]=1+delta*inc
        mat[:,0,2]=-delta
        mat[:,1,0]=-delta*inc
        mat[:,1,1]=1+delta
        mat[:,2,1]=-delta
        mat[:,2,2]=1+delta
        Y[n,:9]=np.linalg.solve(mat,rhs[:3].T[:,:,None])[:,:,0].T.ravel()
        Y[n,9:]=(rhs[3]+delta*(.3*i+.2*(W@i)))/(1+.8*delta)
    drift=np.max(np.abs(Y[:,:9].reshape(-1,3,3).sum(axis=1)-1))
    assert np.isfinite(Y).all() and Y.min()>-1e-13 and drift<1e-10 and massW<1e-12
    assert Y[:,9:].max()<=np.max(.3+.2*W.sum(axis=1))/.8+1e-12
    return Y,[qlow,qhigh,drift,massW,Y.min()]

def job(kind,ell,N,h,z,x0):
    setup=window.setup
    try:
        if kind=='phase': window.setup=phase.newsetup
        else:
            def use_x(e):
                data=list(setup(e)); data[9]=x0
                return tuple(data)
            window.setup=use_x
        X=window.run(ell,N,h,z,return_path=True)
    finally:
        window.setup=setup
    Y,extra=solve(kind,ell,N,h,z,x0)
    err=np.max(abs(X-Y))
    assert err<1e-10
    return [kind,ell,N,h,z,*x0,*extra,err]
jobs=[('window',e,n,4.,z,np.array([0.,.3,0.])) for n in [512,2048,8192,16384] for e in [-.1,0,.1] for z in [-.25,0,.25]]
jobs+=[('projection',0,n,4.,0,np.eye(3)[node-1]*v) for n in [512,2048,8192,16384] for node,v in [(2,.05),(2,.2),(1,.1),(3,.05)]]
jobs+=[('phase',0,16384,h,0,np.array([0.,.3,0.])) for h in [.5,4.]]
with (base/'positive_vs_difference.csv').open('w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['series','ell_for_window','n','h','z','i01','i02','i03','q_min','q_max','max_sir_drift','max_weight_drift','min_state','max_abs_state_diff'])
    dif=[]
    for args in jobs:
        row=job(*args)
        w.writerow(row); stream.flush()
        dif.append(row[-1])
    print(len(dif),'full positive-weight vs difference-form paths, maximum component discrepancy',max(dif))
