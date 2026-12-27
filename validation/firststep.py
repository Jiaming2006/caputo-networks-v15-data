"""Independent continuous comparison at time h and j=6 full-interval error scan.
At j=18 and 22 this script checks only the first error.
"""
import numpy as np
from scipy.special import betainc,beta,gamma
from numpy.polynomial.chebyshev import chebvander,chebder
from numpy.polynomial.legendre import leggauss
import pandas as pd
AL=.5
G=gamma(1.5)
I0=np.array([.4,.1])
W=np.array([[0.,2.],[.5,0.]])
H=.6*np.eye(2)+.4*W
def step1(h,lam):
    D=G*h**AL
    WI=W@I0
    L=lam*WI/(1+.2*WI)
    # Compute increments directly to avoid loss in the subtraction I1-I0.
    u=D*(L*(1.-I0)-I0)
    v=D*I0
    di=((1.+D)*u-D*L*v)/((1.+D)**2+D*L*(1.+2*D))
    dr=(v+D*di)/(1+D)
    db=D*(H@I0)/(1+D)
    return np.r_[-di-dr,di,dr,db]/h**AL
def field(Y,ts):
    S,I,R,B=np.split(Y*ts[:,None],4,axis=1)
    S=S+(1-I0)
    I=I+I0
    WI=I@W.T
    L=lam*WI/((1+.2*WI)*(1+.3*B))
    return np.hstack([R-L*S,L*S-I,I-R,I@H.T-B])
def cont(h,P,width,num,ng,allnodes=False):
    # s=log(h/t). X=X0+t^alpha Y(s). Solve slabs in descending s.
    # Future values s>=S are approximated by the limiting constant.
    Yinf=np.exp(.2)/G*field(np.zeros((1,8)),np.ones(1))[0]
    knots=.5*(1.-np.cos(np.pi*np.arange(P+1)/P))*width
    coef=np.linalg.inv(chebvander(2*knots/width-1.,P))
    dcoef=2/width*chebder(coef,axis=0)
    def dy(x):
        V=chebvander(2*x/width-1.,P)
        return AL*(V@coef)-V[:,:P]@dcoef
    gp,gw=leggauss(ng)
    u=(gp+1.)*.5
    wt=gw*.5
    std=dy(width*u)
    current=[]
    for r in knots[:-1]:
        # Integrate the singular piece after v=(width-r)*u^8.
        v=(width-r)*u**8
        current.append((v,wt*8*(width-r)*u**7*np.exp(-AL*v),dy(r+v)))
    right=Yinf.copy()
    prev=np.empty((0,8))
    eps=0.
    poly=[]
    for block in range(num-1,-1,-1):
        sn=block*width+knots[:-1]
        ell=-np.log(h)+sn
        ts=np.exp(-AL*ell)
        gap=num*width-sn
        vnext=((np.arange(num-block-1)[:,None]+1.+u)*width).ravel()
        dv=vnext[None,:]-knots[:-1,None]
        wprev=np.exp(-AL*dv)*np.tile(width*wt,num-block-1)[None,:]
        Y=np.tile(right,(P+1,1))
        for count in range(40):
            r=np.maximum(2.,AL*ell-np.log(Y[:-1,6:].mean(axis=1)))
            q=AL+(-.10+.16/r+.04*np.sin(r)/r**2)/r
            rhs=field(Y[:-1],ts)*(np.exp((AL-q)*ell)*gamma(1-q))[:,None]
            rhs-=AL*(beta(AL,1-q)*betainc(AL,1-q,np.exp(-gap)))[:,None]*Yinf
            if len(prev):
                rhs-=(wprev*(-np.expm1(-dv))**(-q[:,None]))@prev
            mat=np.array([(wt0*(-np.expm1(-v0))**(-qi))@D for qi,(v0,wt0,D) in zip(q,current)])
            ynew=np.linalg.solve(mat[:,:P],rhs-mat[:,P,None]*right)
            delta=np.max(np.abs(ynew-Y[:P]))
            Y[:P]=ynew
            if delta<1e-13: break
        assert delta<1e-12
        eps=max(eps,delta)
        prev=np.vstack((std@Y,prev))
        right=Y[0].copy()
        poly.append(coef@Y)
    if allnodes:
        return np.array(poly[::-1]),eps
    return right,eps
# Independent direct L1 path and full-interval scan for j=6.
def increments(N,h):
    x=np.zeros((N+1,6))
    x[0,:2]=I0
    dx=np.zeros((N,6))
    for i in range(1,N+1):
        I,R,B=np.split(x[i-1],3)
        WI=W@I
        force=lam*WI/((1+.2*WI)*(1+.3*B))
        q=AL
        if i>1:
            r=max(2.,-np.log(B.mean()))
            q+=(-.10+.16/r+.04*np.sin(r)/r**2)/r
        D=gamma(2-q)*h**q
        a=-np.diff(np.arange(i,0,-1,dtype=float)**(1-q))
        ui,ur,ub=np.split(a@dx[:i-1],3)
        u=D*(force*(1-I-R)-I)-ui
        v=D*(I-R)-ur
        di=((1.+D)*u-D*force*v)/((1.+D)**2+D*force*(1.+2*D))
        dr=(v+D*di)/(1+D)
        db=(D*(H@I-B)-ub)/(1+D)
        dx[i-1]=np.r_[di,dr,db]
        x[i]=x[i-1]+dx[i-1]
    d=np.cumsum(dx,axis=0)
    return np.hstack([-d[:,:2]-d[:,2:4],d])

if __name__=="__main__":
    rows=[]
    for j in [6,18,22]:
        M=2**j
        h=M**-2
        lam=1-1/M
        discrete=step1(h,lam)
        for P,width,num,ng in [(6,2.,36,32),(8,1.5,56,42),(10,1.,92,52)]:
            continuous,err=cont(h,P,width,num,ng)
            diff=abs(discrete-continuous)/.4
            row=dict(j=j,P=P,width=width,blocks=num,Gauss=ng,first_error=max(diff),component=1+np.argmax(diff),iteration_change=err)
            print(row,flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv('firststep.csv',index=False)

    j=6
    N=2**(2*j)
    h=1/N
    lam=1-2**(-j)
    disc=increments(N,h)
    time=np.arange(1,N+1)/N
    s=-np.log(time)
    scans=[]
    for P,width,num,ng in [(7,.5,144,36),(9,.375,224,44),(10,.25,368,52)]:
        coeffs,err=cont(1.,P,width,num,ng,True)
        blocks=(s/width).astype(int)
        vv=chebvander(2*(s/width-blocks)-1,P)
        inc=(time[:,None]**AL)*np.einsum('ij,ijk->ik',vv,coeffs[blocks])
        errors=np.max(abs(inc-disc),axis=1)/(.4*h**AL)
        row=dict(j=j,P=P,width=width,blocks=num,Gauss=ng,N=N,peak=np.argmax(errors)+1,first=errors[0],largest_other=errors[1:].max(),gap=errors[0]-errors[1:].max(),iteration_change=err)
        print(row,flush=True)
        scans.append(row)
    pd.DataFrame(scans).to_csv('fullscan.csv',index=False)
