"""Directed period-three test. Python 3, NumPy, SciPy.
The continuous solver adapts reproduction/joint/reference.py to a different
order, network and physical horizon. It never calls the prediction formulas.
The discrete solver retains every increment. Use --write to regenerate.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np, math, csv, argparse
from pathlib import Path
d,D=3,12
alpha=.7
W=np.array([[0.,2.,0.],[0.,0.,1.],[.5,0.,0.]])
u=np.ones(d)
G=.6*np.eye(d)+.4*W
I0=np.array([.32,.11,.18])
init=np.array([1-I0,I0,np.zeros(d),np.zeros(d)])
Bstar=(G@np.ones(d)).max()
def phi_deriv(b):
    r=math.log(4/b)
    return alpha-.09/r+.03/r**2,(-.09+.06/r)/(b*r**2)

from scipy.special import digamma
from functools import lru_cache

eye=np.eye(D)
ix=np.arange(d)
def field_jac(x,lam):
    """Continuous drift and exact state Jacobian, with no time lag."""
    S,I,R,B=x.reshape(4,d)
    wi=W@I
    c=1+.2*wi
    b=1+.3*B
    rate=lam*u*wi/(c*b)
    inc=S*rate
    out=np.array([-inc+R,inc-I,I-R,G@I-B]).ravel()
    J=np.zeros((D,D),dtype=x.dtype)
    J[ix,ix]=-rate
    J[ix,2*d+ix]=1.
    J[ix,3*d+ix]=.3*inc/b
    J[:d,d:2*d]=-((lam*u*S)/(c*c*b))[:,None]*W
    J[d:2*d]=-J[:d]
    J[d+ix,2*d+ix]=0.
    J[d+ix,d+ix]-=1.
    J[2*d+ix,d+ix]=1.
    J[2*d+ix,2*d+ix]=-1.
    J[3*d:,d:2*d]=G
    J[3*d+ix,3*d+ix]=-1.
    return out,J

@lru_cache(None)
def kernels(M,p,L,nq):
    # t_1=2^(-L), then M equal logarithmic panels per time doubling.
    count=1+L*M
    frac=-math.expm1(-math.log(2)/M)
    t=np.exp2((np.arange(count)+1-count)/M)
    ratios=t[::-1]
    nodes=(1-ratios[:p+1])/frac
    powers=np.arange(1,p+1)
    Dmat=np.diff(nodes[:,None]**powers,axis=0)/powers
    inv=np.linalg.inv(Dmat)
    y,weight=np.polynomial.legendre.leggauss(nq)
    y=(y+1)*.5
    gauss=.5*weight[:,None]*y[:,None]**np.arange(p)
    # At lag l, s/t_n = 2^(-l/M) (1-frac*y).
    logk=-np.log1p(-ratios[1:,None]*(1-frac*y))
    return count,frac,t,ratios,inv,gauss,logk

def solve(k,T,lam,M,p,L,nq):
    """Continuous reference on the full short grid and at the matched horizon."""
    h=2.**(-k)
    L+=round(math.log2(T))
    count,frac,t,ratios,inv,gauss,logk=kernels(M,p,L,nq)
    t=t*T
    powers=np.arange(1,p+1)
    path=np.zeros((count+1,D))
    increments=np.zeros_like(path)
    polys=np.zeros((count+1,p,D))
    initial=init.ravel()
    first=field_jac(initial,lam)[0]
    res_max=0.
    maxiter=0
    mass=0.
    # The first p panels are linear, including the panel starting at the origin.
    for n in range(1,count+1):
        tn=t[n-1]
        lt=math.log(tn)
        linear=n<=p
        if linear:
            left=np.zeros((p,D))
            col=np.zeros(p); col[0]=1.
        else:
            left=inv[:,1:]@increments[n-1:n-p:-1]
            col=inv[:,0]
        delta=1. if n==1 else frac
        old=polys[2:n]
        length=len(old)
        geom=logk[:length]
        tail=ratios[n-1]
        val=tn**alpha*first if n==1 else increments[n-1].copy()
        for it in range(11):
            x=initial+(path[n-1]+val)
            b=x[-d:].mean()
            assert b>0
            q,dq=phi_deriv(b)
            f,J=field_jac(x,lam)
            # Moment and q derivative on the panel containing the singularity.
            wgt=delta**(-q)/(powers-q)
            dw=wgt*(1/(powers-q)-math.log(delta))
            pol=left+col[:,None]*val
            mem=wgt@pol
            dqmem=dw@pol
            if n>1:
                # The first panel extends all the way to time zero.
                l=math.log1p(-tail)
                a=-math.expm1((1-q)*l)/((1-q)*tail)
                da=a/(1-q)+l*math.exp((1-q)*l)/((1-q)*tail)
                mem+=a*increments[1]
                dqmem+=da*increments[1]
            if length:
                s=np.exp(q*geom)
                mat=s@gauss
                dmat=(s*geom)@gauss
                mem+=mat[::-1].reshape(-1)@old.reshape(-1,D)
                dqmem+=dmat[::-1].reshape(-1)@old.reshape(-1,D)
            fac=math.gamma(1-q)*math.exp(q*lt)
            rr=mem-fac*f
            err=np.max(np.abs(rr))/fac
            if err<2e-14:
                res_max=max(res_max,err)
                maxiter=max(maxiter,it+1)
                break
            A=(wgt@col)*eye-fac*J
            A[:,-d:]+=(dq/d)*(dqmem-fac*(lt-digamma(1-q))*f)[:,None]
            val-=np.linalg.solve(A,rr)
        else:raise RuntimeError((k,T,lam,n,tn,err))
        increments[n]=val
        polys[n]=pol
        path[n]=path[n-1]+val
        S,I,R,B=x.reshape(4,d)
        mass=max(mass,abs(S+I+R-1).max())
        assert x.min()>-1e-13 and B.max()<Bstar
    assert mass<1e-10
    # Integrate the local derivative polynomial back from the right endpoint.
    grid=np.arange(1,2**k+1)*h
    j=np.searchsorted(t,grid)
    assert min(j)>p
    y=(t[j]-grid)/(frac*t[j])
    assert np.min(y)>=0 and np.max(y)<=1+1e-12
    weights=(y[:,None]**powers)/powers
    values=(initial+path[j+1]-np.einsum('ij,ijk->ik',weights,polys[j+1])).reshape(-1,4,d)
    mass=max(mass,abs(values[:,:3].sum(axis=1)-1).max())
    assert mass<1e-10 and values.min()>-1e-12 and values[:,3].max()<Bstar
    return values,x.reshape(4,d),res_max,mass,maxiter


def march(k,lam):
    h=2.**(-k)
    n=2**k
    track=np.zeros((n+1,4,d))
    track[0]=init
    deltas=np.zeros((n,D))
    maxdef=0.
    powers=np.arange(n,0,-1,dtype=float)
    for j in range(1,n+1):
        S,I,R,B=track[j-1]
        q=alpha if j==1 else phi_deriv(B.mean())[0]
        assert .6<q<.8
        fac=math.gamma(2-q)*h**q
        mem=track[j-1]+(np.diff(powers[-j:]**(1-q))@deltas[:j-1]).reshape(4,d)
        rate=lam*(W@I)/((1+.2*(W@I))*(1+.3*B))
        for i,r in enumerate(rate):
            mat=[[1+r*fac,0,-fac],[-r*fac,1+fac,0],[0,-fac,1+fac]]
            track[j,:3,i]=np.linalg.solve(mat,mem[:3,i])
        track[j,3]=(mem[3]+fac*(G@I))/(1+fac)
        deltas[j-1]=(track[j]-track[j-1]).ravel()
        # Independent convex representation of the history on check rows.
        if j<=5 or j&(j-1)==0 or j==n-1:
            a=np.diff(np.arange(j+1,dtype=float)**(1-q))
            convex=a[-1]*init-(np.diff(a)@track[j-1:0:-1].reshape(j-1,D)).reshape(4,d)
            maxdef=max(maxdef,abs(convex-mem).max())
    assert maxdef<1e-11 and abs(track[:,:3].sum(1)-1).max()<1e-10 and track.min()>=0
    return track[1:],maxdef

def predict(short,k,z):
    # No continuous or long-time state is used here.
    v=np.array([1.,.5,.5]); w=np.array([1.,2.,2.])/3
    assert np.allclose(W@v,v) and np.allclose(w@W,w) and abs(w@v-1)<1e-15
    j0=(G@I0).mean()
    j1=(G@short[0,1]).mean()
    b1,b2=short[:2,3].mean(axis=1)
    h=2.**(-k); L=k*math.log(2)
    k1=lambda q: 2-2**(1-q)
    ratio=b2/b1-k1(alpha)
    q0=alpha-math.log(ratio)/L
    m=(b2-k1(q0)*b1)/(h**alpha*(j1-b2)*math.gamma(2-q0))
    assert 0<q0<1 and m>0
    s=-math.log(m)
    GG=math.gamma(2-alpha); AA=math.gamma(1+alpha)
    K=(v*w)@(2*v+.2*(W@v)+.3*(G@v))
    C=(w@I0)/math.gamma(1-alpha)
    A=(math.sqrt(z*z+4*K*C*m*m)-z)/(2*K)
    Z=A+s/L*C*m*m/(2*K*A+z)*(digamma(1-alpha)-2/alpha*math.log((G@v).mean()*A/(j0*GG)))
    # Table C.1 gives the uniform bound J=.7 -> 64. Also test a 4x prefix.
    J=256
    i=np.arange(J+1,dtype=float)
    a=i**(1-alpha)
    da=-a*np.log(np.maximum(1,i))
    wt,dwt=-np.diff(a,2),-np.diff(da,2)
    c=np.zeros(J); t=np.zeros(J); c[0]=GG
    for j in range(1,J):
        c[j]=GG*m+wt[:j]@c[:j][::-1]
        t[j]=wt[:j]@t[:j][::-1]+dwt[:j]@c[:j][::-1]-GG*m*(digamma(2-alpha)+math.log(c[j-1]/GG)/alpha)
    b=m*i[1:]**alpha/AA
    lead=c-b
    corr=lead+s/L*(t-b*(np.euler_gamma-math.log(m/(GG*AA))/alpha))
    assert np.argmax(abs(corr))<64 and np.argmax(abs(lead))<64
    return dict(b1=b1,b2=b2,ratio=ratio,update=m,initial_s=L*(phi_deriv(b1)[0]-alpha),
                leading_Z=A,corrected_Z=Z,leading_E=max(abs(lead)),corrected_E=max(abs(corr)))

def experiment(case):
    k,z,theta=case
    T=theta*4**k
    lam=1-z*T**(-alpha/2)
    # Check the drift Jacobian independently by complex steps.
    X=(.4*init+.04).ravel()
    _,jac=field_jac(X,lam)
    for j in range(D):
        assert abs(field_jac(X+1e-24j*eye[j],lam)[0].imag/1e-24-jac[:,j]).max()<5e-14
    track,defect=march(k,lam)
    fmax=abs(field_jac(init.ravel(),1)[0]).max()
    scale=fmax*2.**(-k*alpha)
    row=dict(k=k,z=z,theta=theta,T=T,lam=lam,memory_gap=defect,**predict(track,k,z))
    older=None
    for tag,args in [('coarse',(12,4,60,10)),('low',(24,5,76,14)),('high',(36,6,82,16))]:
        X,end,res,mass,nit=solve(k,T,lam,*args)
        y=T**(alpha/2)*(np.array([1.,2.,2.])/3)@end[1]
        err=np.abs(track-X).max(axis=(1,2))/scale
        row.update({tag+'_Z':y,tag+'_E':err.max(),tag+'_peak':1+err.argmax(),
                    tag+'_residual':res,tag+'_mass':mass})
        if tag=='high':
            row.update(gap_Z=abs(row['low_Z']-y),gap_E=abs(row['low_E']-err.max()),
                    max_profile_gap=abs(X-older).max()/scale)
        older=X
    for quantity in 'ZE':
        for ver in ('leading','corrected'):
            row[ver+'_'+quantity+'_pct']=100*abs(row[ver+'_'+quantity]/row['high_'+quantity]-1)
    if z==0:
        # Interpolate only the orders queried on rows 2 of grids 1/i.
        from scipy.optimize import brentq
        indices=np.arange(2,2**k+1)
        v=np.array([1.,.5,.5]); w=np.array([1.,2.,2.])/3
        C0=w@I0/math.gamma(1-alpha)
        K=(w*v)@(2*v+.2*(W@v)+.3*(G@v))
        bv=(G@v).mean()
        beta=math.gamma(2-alpha)*(G@I0).mean()
        assert theta**(alpha/2)*beta < bv*math.sqrt(C0/K)
        loc=np.log(indices**alpha+math.gamma(2-alpha))-math.log(beta)
        obs=np.array([phi_deriv(math.exp(-x))[0]-alpha for x in loc])
        assert abs(obs[-1]*k*math.log(2)-row['initial_s'])<1e-12
        p=alpha/2
        def residual(x):
            r=p*math.log(T)-math.log(bv*x)
            assert loc[0]-1e-12<=r<=loc[-1]+1e-12
            u=np.interp(r,loc,obs)
            return K*x*x-(w@I0)*T**(-u)/math.gamma(1-alpha-u)
        halfwidth=1/(k*math.log(2))
        lo=max(row['corrected_Z']-halfwidth,T**p*math.exp(-loc[-1])/bv)
        hi=min(row['corrected_Z']+halfwidth,T**p*math.exp(-loc[0])/bv)
        assert lo<hi and residual(lo)*residual(hi)<0
        row['pooled']=brentq(residual,lo,hi,xtol=2e-15)
        row['pooled_pct']=100*abs(row['pooled']/y-1)
    return row
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    cases=[(k,z,t) for k in (6,9,12) for z in (-1,1) for t in (.25,4.)]
    cases.extend((k,0,.25) for k in (6,9,12))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for r in pool.map(experiment,cases):
            rows.append(r)
            print(*(r[t] for t in ['k','z','theta','high_Z','high_E','high_peak','gap_Z','gap_E','max_profile_gap']),flush=True)
    for r in rows:
        for col in ['pooled','pooled_pct']: r.setdefault(col,'')
    path=Path(__file__).with_name('cycle.csv')
    if args.write:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open() as f:
            for old,r in zip(csv.DictReader(f),rows,strict=True):
                for key in r:
                    if r[key]=='':
                        assert old[key]==''
                        continue
                    assert math.isclose(float(old[key]),r[key],abs_tol=1e-9,rel_tol=1e-8),(key,r[key],old[key])
    print('All fifteen trajectory pairs completed.')

