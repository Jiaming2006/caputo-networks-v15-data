"""Noisy means at growing L1 indices. Build and run without external data."""
import argparse, csv, ctypes as ct, math, os, subprocess, tempfile
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma

HERE=Path(__file__).resolve().parent
C,C1,AMP=-.10,.16,.04
W=np.array([[0.,2.],[.5,0.]])
G=.6*np.eye(2)+.4*W
X0=np.array([[.6,.9],[.4,.1],[0.,0.],[0.,0.]])
J0=float((G@X0[1]).mean())

def direct(n,h,lam,c,c1,amp):
    """Direct convex histories and independent per-node matrix solve."""
    path=np.empty((n+1,4,2))
    path[0]=X0
    for i in range(1,n+1):
        _,I,_,B=path[i-1]
        q=.5
        if i>1:
            r=max(2.,-math.log(B.mean()))
            q+=(c+c1/r+amp*math.sin(r)/r**2)/r
        D=math.gamma(2-q)*h**q
        a=np.diff(np.arange(i+1,dtype=float)**(1-q))
        H=(np.r_[a[-1],-np.diff(a)[::-1]] @ path[:i].reshape(i,8)).reshape(4,2)
        wi=W@I
        rates=lam*wi/((1+.2*wi)*(1+.3*B))
        for p,rate in enumerate(rates):
            A=[[1+D*rate,0,-D],[-D*rate,1+D,0],[0,-D,1+D]]
            path[i,:3,p]=np.linalg.solve(A,H[:3,p])
        path[i,3]=(H[3]+D*(G@I))/(1+D)
    return path

def build(tmp):
    lib=Path(tmp)/'history.so'
    subprocess.run([os.getenv('CXX','g++'),'-O3','-std=c++17','-fPIC','-shared',
                    '-ffp-contract=off','-fno-math-errno',str(HERE/'history.cpp'),'-o',str(lib)],check=True)
    fn=ct.CDLL(str(lib)).solve
    fn.argtypes=[ct.c_int]*2+[ct.c_double]*6+[ct.c_void_p]*2
    fn.restype=ct.c_int
    return fn

def level(fn,j):
    M=2**j; k=math.isqrt(M); h=M**(-2); lam=1.-1./M; L=-math.log(h)
    epsM=.01*math.sqrt(M*h)/L**2
    epsk=.01*math.sqrt(k*h)/L**2
    Rk=-.5*math.log(k*h); RM=-.5*math.log(M*h)
    check=dict(j=j,M=M,k=k,h=h,L=L,epsM=epsM,epsk=epsk,solves=0,direct_paths=0,
               refined_paths=0,max_mass_gap=0.,max_direct_gap=0.,max_b_refined_gap=0.,
               max_fit_residual=0.,max_fit_over_eps=0.,qmin=1.,qmax=0.,maxB=0.)
    def forward(n,c,c1,amp,validate=False):
        def solve(mesh,save):
            y=np.empty((n+1,4,2)) if save else None
            out=np.zeros(9)
            code=fn(n,k,h,lam,c,c1,amp,mesh,out.ctypes.data,None if y is None else y.ctypes.data)
            assert code==0,(j,n,c,c1,code)
            check['solves']+=1
            check['max_mass_gap']=max(check['max_mass_gap'],out[5])
            check['qmin']=min(check['qmin'],out[6])
            check['qmax']=max(check['qmax'],out[7])
            check['maxB']=max(check['maxB'],out[8])
            return out,y
        save=validate and n<=256
        out,y=solve(.30,save)
        if validate:
            fine,_=solve(.22,False)
            check['refined_paths']+=1
            check['max_b_refined_gap']=max(check['max_b_refined_gap'],max(abs(out[:5]-fine[:5])))
            if save:
                check['direct_paths']+=1
                ref=direct(n,h,lam,c,c1,amp)
                check['max_direct_gap']=max(check['max_direct_gap'],np.max(abs(y-ref)))
        return out
    b1,j1,b2,bk,bM=forward(M,C,C1,AMP,True)[:5]
    x1=direct(1,h,lam,0.,0.,0.)[1]
    d1=math.gamma(1.5)*h**.5
    assert abs(b1-d1*J0/(1+d1))<1e-15 and abs(j1-(G@x1[1]).mean())<1e-15
    b1=d1*J0/(1+d1); j1=float((G@x1[1]).mean())
    r1=-math.log(b1)
    exact=L/r1*(C+C1/r1+AMP*math.sin(r1)/r1**2)
    a=(1/r1-1/RM)/(1/Rk-1/RM)
    check.update(b1=b1,b2=b2,bk=bk,bM=bM,r1=r1,j1=j1,weight_k=a)
    def fit(n,b,c1,sign,eps):
        obs=b+sign*eps
        assert obs>0
        def gap(c,validate=False):
            return forward(n,c,c1,0.,validate)[4]-obs
        assert gap(-.12)>0 and gap(.12)<0
        c=brentq(gap,-.12,.12,xtol=3e-13)
        res=abs(gap(c,True))
        check['max_fit_residual']=max(check['max_fit_residual'],res)
        check['max_fit_over_eps']=max(check['max_fit_over_eps'],res/eps)
        return c
    rows=[]
    def record(method,eps,signk,signM,sign2,ck,cm,pred):
        err=abs(pred-exact)
        rows.append(dict(j=j,M=M,k=k,method=method,epsilon=eps,sign_k=signk,
                         sign_M=signM,sign_2=sign2,cfit_k=ck,cfit_M=cm,
                         s=exact,s_hat=pred,abs_error=err,L2_error=L**2*err))
    # Sufficient strict decrease of b2(q) over [0.4,0.6].
    def D(q): return math.gamma(2-q)*h**q
    def bsecond(q):return ((2-2**(1-q))*b1+D(q)*j1)/(1+D(q))
    margin=D(.6)*(L+digamma(1.4))*(j1-b1)-2**.6*math.log(2)*b1*(1+D(.4))
    assert margin>0 and abs(bsecond(.5+exact/L)-b2)<1e-15
    check['slope_margin_over_b1']=margin/b1
    fits_k={};fits_M={}
    for sign in (-1,0,1):
        cm=fit(M,bM,C1,sign,epsM)
        record('known_c1',epsM,0,sign,0,'',cm,L/r1*(cm+C1/r1))
        fits_k[sign]=fit(k,bk,0.,sign,epsk)
        fits_M[sign]=fit(M,bM,0.,sign,epsk)
        record('last_only',epsk,0,sign,0,'',fits_M[sign],L/r1*fits_M[sign])
        obs=b2+sign*epsk
        v=obs/b1-(2-math.sqrt(2))
        assert v>0 and bsecond(.6)<obs<bsecond(.4)
        qfit=brentq(lambda q:bsecond(q)-obs,.4,.6,xtol=1.e-15)
        record('second_invert',epsk,0,0,sign,'','',L*(qfit-.5))
        record('second_ratio',epsk,0,0,sign,'','',-math.log(v))
    for i,m in [(-1,-1),(-1,1),(1,-1),(1,1),(0,0)]:
        pred=L/r1*(a*fits_k[i]+(1-a)*fits_M[m])
        record('extrapolate',epsk,i,m,0,fits_k[i],fits_M[m],pred)
    assert check['max_direct_gap']<1.e-11 and check['max_b_refined_gap']<1.e-12
    assert check['max_fit_over_eps']<1.e-6
    summary=[]
    for method in ('known_c1','extrapolate','last_only','second_invert','second_ratio'):
        worst=max((r for r in rows if r['method']==method and
                   any(r[t] for t in ('sign_k','sign_M','sign_2'))),key=lambda r:r['abs_error'])
        summary.append(worst)
    print('j =',j,'max corner L^2 errors',*(f"{r['L2_error']:.6g}" for r in summary),flush=True)
    return rows,summary,[check]

def output(path,rows,check):
    if not check:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    else:
        with path.open(newline='') as f:ref=list(csv.DictReader(f))
        assert len(rows)==len(ref)
        for a,b in zip(rows,ref):
            assert a.keys()==b.keys()
            for key,val in a.items():
                if key=='solves':continue # solver evaluation counts can differ by platform
                if isinstance(val,str):assert val==b[key]
                elif isinstance(val,int):assert val==int(b[key])
                else:
                    tol={'L2_error':2.e-7,'max_fit_over_eps':1.e-6,
                         'epsM':1.e-16,'epsk':1.e-16,'h':1.e-18}.get(key,1.e-10)
                    assert math.isclose(val,float(b[key]),rel_tol=1.e-9,abs_tol=tol),(path,key,val,b[key])

if __name__=='__main__':
    if not __debug__: raise SystemExit('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='Compare to saved CSV files')
    opt=p.parse_args()
    groups=[[],[],[]]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        fn=build(tmp)
        for j in range(6,19,2):
            for dst,src in zip(groups,level(fn,j)):dst.extend(src)
    for name,rows in zip(('results','summary','checks'),groups):
        output(HERE/(name+'.csv'),rows,opt.check)
    print('Verified' if opt.check else 'Wrote',*(len(x) for x in groups))
