"""A genuine state-dependent-order manufactured solution, with unchanged dynamics.
One node, positive initial feedback. Independent of both network asymptotics and Theorem 4.
No source term is added. See README.md. Python, NumPy, mpmath. Run with assertions.
"""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from math import sqrt,log,log1p,lgamma,gamma,pi,log2
import csv
from pathlib import Path
import numpy as np
import mpmath as mp
if not __debug__: raise RuntimeError('Assertions disabled.')
outdir=Path(__file__).resolve().parent
Tf=1/16; b0=1/8; I=1/4; e0=I-b0
A=sqrt(pi)/2; alpha=.7; nu=.5
def phi(b):
    if b<=0:return alpha
    if b<=b0:return alpha-(alpha-nu)/(1+log(b0/b))
    s=min(A*(b-b0)/e0,sqrt(Tf))
    lt=2*log(s); rhs=log1p(-s/A)
    def val(r):return r*lt-lgamma(1+r)-rhs
    lo,hi=0.,.25
    assert val(lo)>0>val(hi)
    for _ in range(54):
        m=(lo+hi)*.5
        if val(m)>0:lo=m
        else:hi=m
    return nu-(lo+hi)*.5

def sample_check():
    rows=[]
    with mp.workdps(80):
        for j in (4,5,6,8,12,16,18,20,24,32,40,60,80):
            t=mp.mpf(2)**(-j)
            B=mp.mpf(1)/8+mp.sqrt(t)/(4*mp.sqrt(mp.pi))
            # Different solver and no rounded coefficient from the binary64 stepping routine.
            def residual(q):
                return t**(mp.mpf('.5')-q)/(8*mp.gamma(mp.mpf('1.5')-q))-(mp.mpf('.25')-B)
            q=mp.findroot(residual,(mp.mpf('.25'),mp.mpf('.5')),solver='anderson',verify=True)
            # Independent beta-integral evaluation for the Caputo derivative by a sine-power map.
            # s=t v^2 then v=1-u^4 removes both end singularities.
            lhs=mp.quad(lambda u: 4*u**(3-4*q)*(2-u**4)**(-q),[0,.5,1])
            lhs*=t**(mp.mpf('.5')-q)/(4*mp.sqrt(mp.pi)*mp.gamma(1-q))
            err=abs(lhs-(mp.mpf('.25')-B))
            assert err<mp.mpf('1e-65') and abs(phi(float(B))-q)<mp.mpf('3e-15')
            rows.append([j,mp.nstr(B,45),mp.nstr(q,45),mp.nstr(lhs,45),mp.nstr(err,8)])
    with (outdir/'manufactured_integral.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['minus_log2_t','B','q','caputo_quadrature','abs_equation_residual']);w.writerows(rows)
    print('Independent high-precision integral checks:',len(rows),'max residual',max(float(row[-1]) for row in rows))

def one(N,writer):
    h=Tf/N
    t=np.arange(N+1,dtype=float)*h
    target=b0+e0/A*np.sqrt(t)
    X=np.empty((N+1,4));X[0]=[.5,.25,.25,b0]
    b=np.empty(N+1);b[0]=b0
    db=np.zeros(N+1)
    j=np.arange(1,N,dtype=float)
    lj=np.log(j); dl=np.log1p(1/j)
    a=np.empty(N);a[0]=1.
    w=np.empty(N)
    qmin=1.;qmax=0.;max_res=0.;qseq=np.zeros(N+1)
    for n in range(1,N+1):
        q=phi(X[n-1,3]);qmin=min(qmin,q);qmax=max(qmax,q);qseq[n]=q
        d=gamma(2-q)*h**q
        if n>1:
            a[1:n]=np.exp((1-q)*lj[:n-1])*np.expm1((1-q)*dl[:n-1])
            w[1:n]=a[n-2::-1]-a[n-1:0:-1]
        w[0]=a[n-1]
        assert min(w[:n].min(),X[n-1].min())>=0
        hold=w[:n]@X[:n]
        L=2*X[n-1,1]
        X[n,:3]=np.linalg.solve([[1+d*L,0,-d],[-d*L,1+d,0],[0,-d,1+d]],hold[:3])
        X[n,3]=(hold[3]+d*X[n-1,1])/(1+d)
        # Independent scalar, increment-history implementation.
        q2=phi(b[n-1]); delta=gamma(2-q2)*h**q2
        v=(np.exp((1-q2)*lj[:n-1])*np.expm1((1-q2)*dl[:n-1]))
        hist=v[::-1]@db[1:n]
        db[n]=(delta*(I-b[n-1])-hist)/(1+delta)
        b[n]=b[n-1]+db[n]
        # Closed-form Caputo derivative at exact state, evaluated at every node.
        qe=phi(target[n]);lhs=e0*t[n]**(nu-qe)/gamma(1+nu-qe)
        max_res=max(max_res,abs(lhs-(I-target[n])))
    sir=np.max(abs(X[:,:3]-X[0,:3])); gap=np.max(abs(X[:,3]-b))
    assert 0.25<qmin<qmax==nu and max(sir,gap,max_res)<2e-11
    err=np.maximum(abs(X[:,3]-target),np.max(abs(X[:,:3]-X[0,:3]),axis=1))
    for n in range(1,N+1):writer.writerow([N,n,t[n],qseq[n],*X[n],b[n],target[n],err[n]])
    peak=int(np.argmax(err))
    assert peak==1
    norm=err[peak]/(h**nu*e0)
    return [N,h,qmin,qmax,peak,err[peak],norm,err[peak]/(h**alpha*e0),max_res,sir,gap]

def main():
    sample_check()
    rows=[]
    with (outdir/"manufactured_nodes.csv").open("w",newline="") as nodefile:
        nd=csv.writer(nodefile)
        nd.writerow(["N","n","t","q_used","S","I","R","B","B_increment_crosscheck","B_exact","abs_state_error"])
        for j in (5,6,7,8,9,10,11,12,13,14):
            r=one(2**j,nd)
            measured=log2(rows[-1][5]/r[5]) if rows else ''
            r.extend([measured,1/A-A])
            rows.append(r)
    assert abs(rows[-1][-2]-nu)<.01 and abs(rows[-1][6]-rows[-1][-1])<.003
    assert rows[-1][7]>rows[0][7]*2.5
    with (outdir/'manufactured.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['N','h','q_min','q_max','peak','max_error','scaled_by_nu_f0','scaled_by_alpha_f0',
                    'max_exact_equation_residual','max_sir_drift','max_B_discrepancy','observed_order','limit_nu_f0'])
        w.writerows(rows)
    print('Manufactured state law, final row:',rows[-1])
if __name__=='__main__':main()
