"""Nonlinear backward interpolation on an independent, graded mesh.

All history panels are retained individually. On the jth panel write
s=t_j-Delta_j*y. The polynomial -dX/dy integrates over successive
interpolation intervals to the corresponding state increments. History
kernels at the evaluation time t_n are scaled by t_n**q. The singular
panel has analytic moments. On all older geometric panels the scaled
kernel is smooth, and Gauss-Legendre integrates its polynomial moments.
"""
from shared import np,math,d,D,W,G,u,init,Bstar,phi_deriv,rhs,inputs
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
    J=np.zeros((D,D))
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

def solve(law,k,z,M=12,p=4,L=88,nq=12):
    """Output the continuous reference at every n*h in [0,1] by local interpolation."""
    h,T,lam=inputs(k,z)
    count,frac,t,ratios,inv,gauss,logk=kernels(M,p,L,nq)
    powers=np.arange(1,p+1)
    path=np.zeros((count+1,D))
    increments=np.zeros_like(path)
    polys=np.zeros((count+1,p,D))
    initial=init.ravel()
    first=rhs(init,init,lam).ravel()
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
        val=math.sqrt(tn)*first if n==1 else increments[n-1].copy()
        for it in range(11):
            x=initial+(path[n-1]+val)
            b=x[-d:].mean()
            assert b>0
            q,dq=phi_deriv(b,law)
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
        else:raise RuntimeError((law,k,z,n,tn,err))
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
    return values,res_max,mass,maxiter

