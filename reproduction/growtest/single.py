"""One trial trajectory per observation time in the growing record experiment."""
import argparse, csv, math, sys, tempfile
from pathlib import Path
from run import build, direct, output, J0, HERE, C1
import numpy as np
from scipy.signal import fftconvolve
sys.path.insert(0,str(HERE.parent/'benchmark'))
from methods import profile

def read(name):
    with (HERE/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def impulse(N):
    """At alpha=1/2, invert 1-sum_j k_j z^j modulo z^N by precision doubling."""
    t=np.sqrt(np.arange(N+1,dtype=float))
    weights=2/((t[2:]+t[:-2])*(t[2:]+t[1:-1])*(t[1:-1]+t[:-2]))
    C=np.r_[1.,-weights]
    A=np.array([1.])
    while len(A)<N:
        n=min(N,2*len(A))
        diff=-fftconvolve(C[:n],A)[:n]
        diff[0]+=2
        A=fftconvolve(A,diff)[:n]
    resid=fftconvolve(A,C)[:N];resid[0]-=1
    limit=min(N,512);B=np.ones(limit)
    for n in range(1,limit):B[n]=weights[:n]@B[n-1::-1]
    assert (A>0).all() and (np.diff(A)<0).all()
    assert max(abs(resid))<1.e-12 and max(abs(B-A[:limit]))<1.e-11
    return A,np.r_[0.,np.cumsum(A[:-1])],float(max(abs(resid))),float(max(abs(B-A[:limit])))

def generate(kernel):
    checks=read('checks')
    targets={int(r['j']):r for r in read('targets') if int(r['panels'])==16}
    true_s={int(r['j']):float(r['s']) for r in read('results')}
    A,S,resid,prefix=impulse(max(int(r['M']) for r in checks))
    P=profile(.5,76)
    fits=[];preds=[]
    for row in checks:
        j=int(row['j']);k=int(row['k']);M=int(row['M']);h=M**(-2);L=2*math.log(M)
        r1=float(row['r1']);wk=float(row['weight_k'])
        def fit(n,d,sig,scale,obs):
            b=float(row[obs])+sig*float(row[scale])
            base=J0*math.gamma(1.5)*math.sqrt(h)
            slope=base*S[n-1]
            v0=(b-base*A[n-1])/slope
            assert v0>0.
            a0=-.5*math.log(v0)
            def solve(spacing,save):
                xy=np.empty((n+1,4,2)) if save else None
                y=np.zeros(9)
                code=kernel(n,k,h,1-1/M,a0,d,0.,spacing,y.ctypes.data,None if xy is None else xy.ctypes.data)
                assert code==0,(j,n,a0,d,code)
                return y[4],xy
            val,path=solve(.30,n<=256)
            fine,_=solve(.22,False)
            directgap=0.
            if path is not None:
                ref=direct(n,h,1-1/M,a0,d,0.)
                directgap=np.max(np.abs(ref-path))
            assert directgap<1.e-11 and abs(val-fine)<1.e-12
            v1=v0+(b-val)/slope
            assert v1>0.
            a1=-.5*math.log(v1)
            fits.append(dict(j=j,n=n,d=d,sign=sig,bobs=b,v0=v0,v1=v1,a0=a0,a1=a1,
                             direct=int(path is not None),directgap=directgap,
                             refinedgap=abs(fine-val),inv_residual=resid,inv_prefix_gap=prefix))
            return a0,a1
        def record(method,sk,sM,a):
            pred=[]
            for u in a:
                s=L/r1*u
                args=(L,1.,1.875,.3/math.sqrt(math.pi),.75,.23,math.exp(-s))
                Z,E,I=P.predict(*args,'direct')
                Zf,Ef,J=P.predict(*args,'fft')
                assert abs(Z-Zf)+abs(E-Ef)<5.e-13 and I==J
                pred.append((s,L**2*abs(s-true_s[j]),abs(Z-float(targets[j]['Z'])),abs(E-float(targets[j]['E']))))
            (s0,l0,z0,e0),(s1,l1,z1,e1)=pred
            preds.append(dict(j=j,method=method,sign_k=sk,sign_M=sM,s0=s0,L2_error0=l0,
                              Z_error0=z0,E_error0=e0,s_hat=s1,L2_error=l1,Z_error=z1,E_error=e1))
        K={};U={}
        for sig in (-1,0,1):
            known=fit(M,C1,sig,'epsM','bM')
            record('known_c1',0,sig,[x+C1/r1 for x in known])
            K[sig]=fit(k,0.,sig,'epsk','bk')
            U[sig]=fit(M,0.,sig,'epsk','bM')
        for sk,sM in [(-1,-1),(-1,1),(1,-1),(1,1),(0,0)]:
            record('extrapolate',sk,sM,[wk*x+(1-wk)*y for x,y in zip(K[sk],U[sM])])
        for met in ('known_c1','extrapolate'):
            test=[u for u in preds if u['j']==j and u['method']==met and (u['sign_k'] or u['sign_M'])]
            print(j,met,*[f"{max(t[c] for t in test):.8g}" for c in ('L2_error0','L2_error','Z_error','E_error')],flush=True)
    assert len(fits)==63 and len(preds)==56
    print('direct count',sum(t['direct'] for t in fits))
    print('max direct, spacing, impulse residual, prefix',*[max(t[c] for t in fits) for c in ('directgap','refinedgap','inv_residual','inv_prefix_gap')])
    return fits,preds

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true',help='Regenerate both CSV files')
    opt=p.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        fits,predictions=generate(build(tmp))
    for name,rows in [('single_fits',fits),('single_predictions',predictions)]:
        output(HERE/(name+'.csv'),rows,not opt.write)
    print('Wrote' if opt.write else 'Verified',len(fits),len(predictions))
