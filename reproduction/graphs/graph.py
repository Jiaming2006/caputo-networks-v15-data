"""Independent graph panel. Run from any directory using python3 graph.py."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import csv, math, ctypes as ct, tempfile, time, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
here=Path(__file__).resolve().parent
def write(name,rows):
    with (here/(name+'.csv')).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
@lru_cache(None)
def graph(d):
    i=np.arange(d);j=i[None,:]
    # One directed pattern, adapted to each size. Positive away from the diagonal.
    raw=(4+(13*i[:,None]+7*j+3*i[:,None]*j)%23)*(7+(5*i[:,None]+1)%7)
    np.fill_diagonal(raw,0)
    W=raw/raw.sum(1).mean()
    Q=.65+.07*((7*i+2)%11)
    I0=.06+.012*((3*i+4)%13)
    A=Q[:,None]*W
    def eig(a):
        val,vec=np.linalg.eig(a);k=val.real.argmax()
        return val[k].real,vec[:,k].real
    rho,v=eig(A);rr,w=eig(A.T)
    v/=v.max() if v.sum()>0 else v.min()
    w/=w@v
    Hv=.6*v+.4*(W@v)
    beta=max(.6+.4*W.sum(1))
    assert rho>0 and abs(rho-rr)<1e-13 and min(v)>0 and min(w)>0
    eiggap=max(abs(A@v-rho*v).max(),abs(w@A-rho*w).max())
    assert eiggap<1e-13 and beta<1.6
    assert np.all(W[~np.eye(d,dtype=bool)]>0) and abs(W.sum(1).mean()-1)<1e-13
    assert np.ptp(w)>1e-5 and np.ptp(Hv/v)>1e-3 and np.ptp(I0/v)>1e-3
    K=(w*v)@(2*v+.2*(W@v)+.3*Hv)
    return W,Q,Q/rho,v,w,Hv,rho,K,I0,beta,eiggap

def phi(b,law):
    if law=='R':return .70+.24*.12/(.12+b)
    return .5 if b==0 else .5-.09/math.log(2/b)
def past(q,n):
    a=np.arange(n,dtype=float)
    if n>1:a[1:]=a[1:]**(1-q)*np.expm1((1-q)*np.log1p(1/a[1:]))
    a[0]=1.
    return a
def direct(start,W,u,law,lam,tau,N):
    # Uncompressed L1 in convex history form. Solve each local 3 by 3 system.
    d=len(W); p=np.empty((N+1,4,d));p[0]=start
    for n in range(1,N+1):
        S,I,R,B=p[n-1]
        q=phi(B.mean(),law);delta=math.gamma(2-q)*tau**q
        a=past(q,n);weights=np.r_[a[-1],-np.diff(a)[::-1]]
        hist=(weights@p[:n].reshape(n,-1)).reshape(4,d)
        wi=W@I; l=lam*u*wi/((1+.2*wi)*(1+.3*B))
        mat=np.zeros((d,3,3))
        mat[:,0,0]=1+delta*l;mat[:,1,0]=-delta*l;mat[:,0,2]=-delta
        mat[:,1,1]=mat[:,2,2]=1+delta;mat[:,2,1]=-delta
        p[n,:3]=np.linalg.solve(mat,hist[:3].T[:,:,None])[:,:,0].T
        p[n,3]=(hist[3]+delta*(.6*I+.4*wi))/(1+delta)
    return p
def residual(path,W,u,law,lam,tau,n):
    _,I0,_,B0=path[n-1];S,I,R,B=path[n]
    q=phi(B0.mean(),law)
    wi=W@I0; f=S*lam*u*wi/((1+.2*wi)*(1+.3*B0))
    rhs=np.array([-f+R,f-I,I-R,.6*I0+.4*wi-B])
    a=past(q,n)[::-1];s=np.zeros(rhs.shape)
    for k in range(0,n,2048):
        j=min(n,k+2048)
        s+=(a[k:j]@(path[k+1:j+1]-path[k:j]).reshape(j-k,-1)).reshape(s.shape)
    return np.max(abs(s/(math.gamma(2-q)*tau**q)-rhs))

def run(tup):
    d,law,k,tau,z=tup
    W,Q,u,v,w,Hv,rho,K,I0,beta,gap=graph(d)
    T=2**k;N=T//tau;h=T**(-.5)
    a=phi(0,law);p=a/2;lam=1-z*T**(-p)
    c0=(w@I0)/math.gamma(1-a)
    path=np.empty((N+1,4,d));path[0]=[1-I0,I0,np.zeros(d),np.zeros(d)]
    info=np.empty(6)
    assert solver(d,N,tau,.22,law=='R',lam,W,u,path,info)==0
    err=max(residual(path,W,u,law,lam,tau,n) for n in (N//2,N))
    L=N if k<=10 else min(N,512)
    # Independently refine the history quadrature without changing the time step.
    alt=np.empty_like(path);alt[0]=path[0];more=np.empty(6)
    assert solver(d,N,tau,.18,law=='R',lam,W,u,alt,more)==0
    delta=max(np.abs(path[j:j+2048]-alt[j:j+2048]).max() for j in range(0,N+1,2048))
    assert delta<1e-10 and more[1]<beta and more[2]<1e-10
    del alt
    prefix=direct(path[0],W,u,law,lam,tau,L)
    check=np.max(abs(prefix-path[:L+1]))
    assert err<1e-10 and check<1e-10 and info[1]<beta and info[2]<1e-10
    startup=direct(path[0],W,u,law,lam,h,2)
    b1,b2=startup[1:,3].mean(axis=1)
    M=b2/b1-(2-2**(1-a))
    Z=T**p*(w@path[-1,1])
    def pred(m):return (math.sqrt(z*z+4*K*c0*m*m)-z)/(2*K)
    F=math.exp(.18) if law=='A' else 1.
    direction=T**p*path[-1,1:]/Z
    dI,dR,dB=abs(direction-np.array([v,v,Hv])).max(axis=1)
    row=dict(d=d,law=law,k=k,T=T,tau=tau,N=N,z=z,lam=lam,alpha=a,h=h,b1=b1,b2=b2,
          M_h=M,M_limit=F,C0=c0,K=K,Z=Z,Z_unit=pred(1),Z_limit=pred(F),Z_proxy=pred(M),
          unit_pct=100*abs(pred(1)/Z-1),limit_pct=100*abs(pred(F)/Z-1),
          proxy_pct=100*abs(pred(M)/Z-1),direction=max(dI,dR,dB),dirI=dI,dirR=dR,dirB=dB,
          min_state=info[0],max_B=info[1],mass_defect=info[2],qmin=info[3],qmax=info[4],
          direct_steps=L,prefix_diff=check,eq_residual=err,
          history_delta=delta,max_aWI=info[5],max_kappaB=.3*info[1])
    return row

def main():
    global solver
    start=time.monotonic()
    profiles=[];constants=[]
    for d in (16,120):
        W,Q,u,v,w,Hv,rho,K,I0,beta,gap=graph(d)
        np.savetxt(here/f'W{d}.csv',W,delimiter=',',fmt='%.17g')
        constants.append(dict(d=d,rho=rho,K=K,Bstar=beta,Wminrow=W.sum(1).min(),Wmaxrow=W.sum(1).max(),
             b_v=Hv.mean(),initial_projection=w@I0,range_Hv_v=np.ptp(Hv/v),eig_residual=gap))
        for i in range(d):
            profiles.append(dict(d=d,i=i,Q=Q[i],I0=I0[i],v=v[i],w=w[i],Hv=Hv[i]))
    print(constants,flush=True)
    write('nodes',profiles);write('constants',constants)
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'network.so'
        subprocess.run(['g++','-O3','-march=native','-fopenmp-simd','-std=c++17','-shared','-fPIC',
            str(here/'network.cpp'),'-o',str(lib)],check=True)
        solver=ct.CDLL(str(lib)).march
        arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        solver.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_double,arr,arr,arr,arr]
        solver.restype=ct.c_int
        params=[(d,l,k,t,z) for d in (16,120) for l in 'AR' for k in (8,10,12,14,16) for t in (1,2) for z in (-1,0,1)]
        with ThreadPoolExecutor(max_workers=int(os.getenv('GRAPH_THREADS','2'))) as pool:
            rows=[]
            for row in pool.map(run,params):
                rows.append(row)
                if len(rows)%6==0:
                    print(len(rows),row['d'],row['law'],row['k'],round(time.monotonic()-start,2),flush=True)
    write('graph_results',rows)
    print({k:max(x[k] for x in rows) for k in ('mass_defect','prefix_diff','eq_residual','max_B','history_delta','max_aWI','max_kappaB')})
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    main()
