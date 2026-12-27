"""Reintegrate a polynomial curve at noncollocation points by two independent quadrature orders."""
from experiment import *
from scipy.special import roots_legendre,roots_jacobi
from reference import setup
@lru_cache(None)
def gauss(d):
    x,w=roots_legendre(d)
    return (x+1)*.5,w*.5
def derivative(d,x):
    # Polynomial derivative via orthogonal (shifted Legendre) basis.
    u=np.r_[0.,setup(d)[0]]
    mat=np.linalg.inv(np.polynomial.legendre.legvander(2*u-1,d))
    return np.polynomial.legendre.legvander(2*x-1,d-1)@(2*np.polynomial.legendre.legder(mat,axis=0)[:,1:])
def residual(cur,i,point,g,law,loss,lnh):
    a=.7 if law=='D' else .5
    dt=np.diff(cur.mesh);t=cur.mesh[i]+point*dt[i]
    U=cur.eval(np.array(t))
    outer=exp(a*lnh) if lnh is not None else 1.
    X=outer*U+(x0 if lnh is not None else 0)
    q=a+phi(law,-log(.5*sum(X[4:])))
    wi=np.array([2.*X[1],.5*X[0]])
    inc=(1-loss)*wi*(1-X[:2]-X[2:4])/((1+.2*wi)*(1+.3*X[4:]))
    rhs=np.r_[inc-X[:2],X[:2]-X[2:4],.6*X[:2]+.4*wi-X[4:]]
    # No history moments from the collocation solver are used.
    x,w=gauss(g)
    kernel=(t-cur.mesh[:i,None]-dt[:i,None]*x)**(-q)
    wt=(kernel*w)@derivative(cur.d,x)
    full=np.einsum('ij,ijk->k',wt,cur.p[:i,1:])
    y,w=roots_jacobi(g,-q,0)
    dy=derivative(cur.d,(1+y)*point*.5)
    partial=point*(point*dt[i])**(-q)*2**(q-1)*((w@dy)@cur.p[i,1:])
    lhs=trans(full+partial)*exp((a-q)*(lnh or 0))/gamma(1-q)
    e=all8(lhs-rhs)
    return max(abs(e)),max(abs(all8(lhs))),max(abs(all8(rhs))),q,t
def checks():
    for law in 'ABCD':
        for z in (-1,0,1):
            loss=z*2**(-20*(.7 if law=='D' else .5))
            for m,depth in [(4,92),(8,110),(12,128)]:
                for label,lnh,end in [('short',-20*log(2),2**20),('long',None,2.**40)]:
                    cur=Curve(law,loss,end,lnh,m=m,depth=depth)
                    for i in (len(cur.p)-1,len(cur.p)-m-1,len(cur.p)-1-int(m*log(end,2)),len(cur.p)-1-int(m*log(end,2)/2)):
                        for point in (.29,.63):
                            e0,*_=residual(cur,i,point,24,law,loss,lnh)
                            e,l,r,q,t=residual(cur,i,point,48,law,loss,lnh)
                            yield dict(law=law,k=20,z=z,mode=label,panels_per_octave=m,depth=depth,panel=i,fraction=point,
                                time=t*(exp(lnh) if lnh is not None else 1.),order=q,lhs_norm=l,rhs_norm=r,
                                abs_defect_24=e0,abs_defect_48=e,defect_gap=abs(e-e0))
if __name__=='__main__':
    vals=list(checks())
    write_dic('offgrid',vals)
    for m in [4,8,12]:
        group=[v for v in vals if v['panels_per_octave']==m]
        print(m, max(g['abs_defect_48'] for g in group),max(g['defect_gap'] for g in group))
