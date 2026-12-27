"""Matched h=tau diagonal N=2^(3k), two positive-history quadratures, direct endpoint residuals."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, math
import numpy as np
from short import run
ROOT=Path(__file__).resolve().parent

def qfun(law,b):
    if law=='D': return .7+.4*b/(1.+2*b)
    if not b: return .5
    r=math.log(2/b)
    return .5+dict(A=-.09,B=-.5*math.log(math.pi/4),C=-.065+.05*math.sin(2*math.log(r)))[law]/r

def rhs(u,v,a,lam,law):
    i=np.array([.4,.1])+a*u[:2]; prev=np.array([.4,.1])+a*v[:2]
    s=1-i-a*u[2:4]
    wi=np.array([2*prev[1],.5*prev[0]])
    f=s*lam*wi/((1+.2*wi)*(1+.3*a*v[4:]))
    return np.r_[f-i,i-a*u[2:4], .6*prev+.4*wi-a*u[4:]], qfun(law,a*(v[4]+v[5])*.5)

def residual(path,k,law,z,c=1.):
    # Direct L1 by differences of the six recorded scaled states.
    alpha=.7 if law=='D' else .5
    a=2**(-k*alpha); lam=1-z*a*c**(-alpha/2)
    f,q=rhs(path[-1],path[-2],a,lam,law)
    base=path[::-1]; acc=np.array(base[-1],copy=True)
    n=len(base); r=1-q
    acc*=((n-1)**r*math.expm1(r*math.log1p(1/(n-1))))
    for start in range(0,n-1,65536):
        end=min(start+65536,n-1)
        j=np.arange(start,end,dtype=float); w=np.ones_like(j)
        jv=j[1:] if start==0 else j
        wv=w[1:] if start==0 else w
        wv[:]=jv**r*np.expm1(r*np.log1p(1/jv))
        acc+=np.dot(w,base[start:end]-base[start+1:end+1])
    return float(np.max(np.abs(acc/(math.gamma(2-q)*2**(-k*(q-alpha)))-f)))

def run_case(case):
    law,k,z=case; h=2.**-k; a=np.sqrt(h); n=2**(3*k)
    w=np.array([.5,1]); C0=.3/np.sqrt(np.pi); K=1.875
    # Full path held for direct convolution audit. Deliver selected checkpoints.
    x,f=run(law,k,z,1,n,.28)
    rs=[residual(x[:i],k,law,z) for i in (2**k,n//2,n)]
    xp,g=run(law,k,z,1,n,.22,save=2**k)
    maxprefix=np.max(np.abs(x[:2**k]-xp))
    zf=w@f[6:8]/a; zg=w@g[6:8]/a
    scale=1/a
    M=f[1]/f[0]-(2-np.sqrt(2))
    pred=(np.sqrt(z*z+4*K*C0*M*M)-z)/(2*K)
    direction=np.max(abs(f[6:]*scale/zf-[1,.5,1,.5,1,.5]))
    rad=(K*zf*zf+z*zf)/C0
    mZ=np.sqrt(rad) if rad>0 else ''
    assert max(rs)<1e-10 and abs(zf-zg)<1e-9 and maxprefix<1e-10
    out=dict(law=law,k=k,z=z,Nlong=n,h=h,T=h**-2,lam=1.-z*a,b1=f[0],b2=f[1],M=M,Z=zf,Z_finer=zg,Zpred=pred,MZ=mZ,radicand=rad,inverse_valid=int(rad>0),
        pred_rel=abs(zf-pred)/zf,dir_max=direction,qmin=f[2],qmax=f[3],min_state=f[4],max_B=f[5],
        Z_refine_delta=abs(zf-zg),scaled_prefix_delta=maxprefix,max_direct_residual=max(rs),
        direct_Tf=rs[0],direct_half=rs[1],direct_T=rs[2])
    for i,v in enumerate(('I1','I2','R1','R2','B1','B2')): out[v]=f[6+i]
    checkpoints=[]
    for i in [*range(1,2**k+1),*(2**j for j in range(k+1,3*k+1))]:
        checkpoints.append([law,k,z,i,*x[i-1]])
    print(law,k,z,n,'Z = %.10g'%zf,'residual %.2g'%max(rs),'delta %.2g'%abs(zg-zf),flush=True)
    return out,checkpoints
if __name__=='__main__':
    cases=[(law,k,z) for law in 'AB' for k in range(4,9) for z in (-1,0,1)]
    with ThreadPoolExecutor(max_workers=min(3,int(os.environ.get('DISC_THREADS','3')))) as pool:
        values=list(pool.map(run_case,cases))
    with open(ROOT/'long.csv','w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(values[0][0])); out.writeheader()
        for v,h in values: out.writerow(v)
    with open(ROOT/'checkpoints.csv','w',newline='') as f:
        out=csv.writer(f); out.writerow(['law','k','z','n','U_I1','U_I2','U_R1','U_R2','U_B1','U_B2'])
        for _,h in values: out.writerows(h)
