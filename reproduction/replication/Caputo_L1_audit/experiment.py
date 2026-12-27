"""End-to-end paired experiments. No data from earlier reported tables enter the solvers."""
import os,sys,csv
from concurrent.futures import ProcessPoolExecutor
import math as math
from math import gamma, log, exp, sqrt, pi, sin,ceil
import numpy as np
from reference import Curve,trans,root
from disc.short import run as l1
from functools import lru_cache
data=root/'data'
names=['I1','I2','R1','R2','B1','B2','S1','S2']
x0=np.array([.4,.1,0.,0.,0.,0.])
v=np.array([1.,.5,1.,.5,1.,.5])
K=1.875
@lru_cache(None)
def coeff(a):
    G=gamma(2-a); P=G*gamma(1+a)
    D=2**a-P
    chi=(D-(2-2**(1-a)))/(1+D)
    H=1/(1+a)-.5+a*(2-a)/12
    J=ceil(max(2,2**(2+a)*a*H/chi,(4*a/chi)**(1/(2-2*a))))
    j=np.arange(1,J+1,dtype=float)
    w=-np.diff(np.arange(J+2,dtype=float)**(1-a),2)
    A=np.ones(J)
    for k in range(1,J):A[k]=w[:k]@A[k-1::-1]
    B=j**a/P-np.r_[0.,np.cumsum(A)[:-1]]
    assert (B>0).all() and (A>0).all()
    return G*A,G*B
def F(a,m):
    if m is None:return None,None
    A,B=coeff(a);d=np.abs(A-B*m);i=d.argmax()
    return d[i],i+1
def error(p,x):return abs(p-x)/abs(x) if p is not None else None
def phi(law,r):
    # Phi(exp(-r))-alpha
    if law=='D':return .4*exp(-r)/(1+2*exp(-r))
    t=r+log(2)
    return {'A':-.09,'B':-.5*log(pi/4),'C':-.065+.05*sin(2*log(t))}[law]/t
def inverse(a,z,Z):
    rad=(K*Z*Z+z*Z)/(.3/gamma(1-a))
    m=sqrt(rad) if rad>0 else None
    return rad,m,*F(a,m)
def wnorm(x):
    return max(abs(x).max(),abs(x[:,:2]+x[:,2:4]).max())
def all8(x):
    return np.concatenate([x,-x[...,:2]-x[...,2:4]],axis=-1)
def config():
    for law in 'ABCD':
        for k in (range(6,21,2) if law!='D' else (8,12,16,20)):
            for z in (-1,0,1):yield 'main',law,k,z,1,0
    for law in 'ABC':
        for c in (.25,1,4):
            for i in range(-4,5):yield 'window',law,16,i/4,c,0
    for law in 'AB':
        for k in range(4,9):
            for z in (-1,0,1):yield 'diagonal',law,k,z,1,0
    for law in 'ABC':
        for tf in (36,84,180):
            for k in (tf+12,tf+20):
                for z in (-1,0,1):yield 'tiny',law,k,z,1,tf
    for k in range(58,73,2):
        for z in (-1,0,1):yield 'peak', 'B',k,z,1,52
def one(case):
    group,law,k,z,c,tf=case
    tag=f'{group}_{law}_{k}_{float(z):g}_{c}_{tf}'
    a=.7 if law=='D' else .5
    T=c*2.**(2*k);h=2.**-k;scale=2.**(-a*k)
    loss=z*(c**(-a/2))*scale; N=2**(k-tf); C0=.3/gamma(1-a)
    logh=-k*log(2);r=-a*logh
    def amp(m):return (sqrt(z*z+4*K*C0*m*m)-z)/(2*K)
    # Long-time reference is solved separately, from t=0.
    left=Curve(law,loss,T,m=4,d=6,depth=92)
    right=Curve(law,loss,T,m=8,d=6,depth=110)
    zp=T**(a/2);Z=zp*right.end[0]; Zc=zp*left.end[0]
    XT=trans(right.end)
    # Continuous reference trajectory, independent of the previous-state scheme.
    ref=Curve(law,loss,N,logh,m=8,d=6,depth=110)
    coarse=Curve(law,loss,N,logh,m=4,d=6,depth=92)
    a1,f=l1(law,k,z,c,N,.28)
    a2,g=l1(law,k,z,c,N,.22)
    mh=exp(-r*phi(law,r)/a);M=g[1]/g[0]-(2-2**(1-a));Zh=amp(M)
    mT=exp(-log(T)*phi(law,a*log(T)/2)/2)
    ep,jp=F(a,M);et,jt=F(a,mh)
    rad,mz,ez,jz=inverse(a,z,Z)
    assert min(M,Z,ep,et)>0
    qmin=g[2];qmax=g[3]
    bd=[];me=np.zeros(N);me0=np.zeros(N);mn=np.inf;mb=0.;gap=0.;dgap=0.
    raw=None
    if os.environ.get('KEEP_ALL')=='1':
        (root/'raw').mkdir(exist_ok=True)
        raw=np.lib.format.open_memmap(root/'raw'/(tag+'.npy'),dtype='float64',mode='w+',shape=(N,12))
    for i in range(0,N,65536):
        last=min(i+65536,N);sl=slice(i,last)
        y=ref.dense(i+1,last-i); yc=coarse.dense(i+1,last-i)
        if raw is not None:raw[sl,:6]=a2[sl];raw[sl,6:]=y
        gap=max(gap,wnorm(y-yc));dgap=max(dgap,wnorm(a1[sl]-a2[sl]))
        err=abs(all8(a2[sl]-y))/.4
        me[sl]=np.max(err,axis=1)
        me0[sl]=np.max(abs(all8(a1[sl]-yc)),axis=1)/.4
        st=y*scale+x0
        mn=min(mn,st.min(),(1.-st[:,:2]-st[:,2:4]).min());mb=max(mb,st[:,4:].max())
        b,j=np.unravel_index(err.argmax(),err.shape)
        bd.append([tag,i+1,last,b+i+1,names[j],me[i+b],me[sl].min(),me[last-1]])
    i=int(me.argmax()); top=me[i]; j=int(me0.argmax())
    assert np.isfinite(me).all() and mn>=-1e-13 and mb<=1.4 and g[4]>=0 and qmin<qmax
    runner=np.partition(me,-2)[-2]
    idx=np.unique([*range(1,min(8,N)+1),*(2**s for s in range(k-tf+1)),i+1,N])
    YY=ref.eval(idx)
    nodes=[]
    for nn,y in zip(idx,YY):
        nd=a2[nn-1];es=all8(nd-y)/.4
        nodes.append([tag,int(nn),*nd,*y,*es,names[abs(es).argmax()],me[nn-1]])
    gap2=max(abs(YY[-1]-trans(ref.end)))
    seam=0. if tf>0 else np.max(abs(right.eval(np.array(1.))-(scale*trans(ref.end)+x0)))
    vals=dict(tag=tag,group=group,law=law,k=k,z=z,c=c,h=h,alpha=a,N=N,Tf=2.**-tf,T=T,
      one_minus_lambda=loss,lambda_double=1.-loss,rounded=int(loss!=0 and 1-loss==1),
      b1=g[0],b2=g[1],M=M,mh=mh,mT=mT,M_gap=abs(M-mh),qmin=qmin,qmax=qmax,
      Z=Z,Zcoarse=Zc,Zgap=abs(Z-Zc),direction=np.max(abs(zp*XT/Z-v)),Zhat=Zh,Zhat_rel=error(Zh,Z),
      Ztheory=amp(mT),Ztheory_rel=error(amp(mT),Z),Zlinear_rel=error(amp(sqrt(M)),Z),Zplain_rel=error(amp(1.),Z),
      E=top*scale*.4,Enorm=top,nstar=i+1,nstar_coarse=j+1,runner=runner,margin=top-runner,
      E1=me[0],E2=me[1],E3=me[2],E4=me[3],Ehat=ep,jhat=jp,Ehat_rel=error(ep,top),
      Etheory=et,jtheory=jt,Etheory_rel=error(et,top),J=len(coeff(a)[0]),
      radicand=rad,inverse_valid=int(rad>0),MZ=mz,EfromZ=ez,jZ=jz,EfromZ_rel=error(ez,top),
      Enorm_coarse=me0[j],gap_est_scaled=(gap+dgap)/.4,ref_max_delta=gap*scale,disc_max_delta=dgap*scale,
      refine_peak_delta=abs(top-me0[j]),agree_peak=int(i==j),gap_separation= (top-runner)/max((gap+dgap)/.4,1e-30),
      endpoint_interp=gap2,shared_t1_gap=seam,disc_min=g[4],disc_maxB=g[5],ref_min=mn,ref_maxB=mb,
      max_Newton=max(ref.it,right.it,coarse.it,left.it))
    for name,value in zip(names[:6],XT):vals['atT_'+name]=value
    if not (i==j and abs(Z-Zc)<5e-8 and seam<5e-8 and gap*scale<1e-7 and dgap*scale<1e-8):raise ValueError(str(vals))
    return vals,nodes,bd
def write_dic(fn,rows):
    with open(data/(fn+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def write_rows(fn,cols,rows):
    with open(data/(fn+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
if __name__=='__main__':
    data.mkdir(exist_ok=True);cases=list(config())
    results=[];nodes=[];blocks=[]
    with ProcessPoolExecutor(max_workers=int(os.getenv("NPROC","4"))) as pool:
        for item,u,b in pool.map(one,cases):
            results.append(item);nodes.extend(u);blocks.extend(b)
            print(item['tag'],item['Enorm'],item['Z'],item['nstar'],item['refine_peak_delta'],flush=True)
    write_dic('paired',results)
    write_rows('nodes',['tag','n',*['disc_'+i for i in names[:6]],*['ref_'+i for i in names[:6]],*['signed_e_'+i for i in names],'component','Enorm'],nodes)
    write_rows('blocks',['tag','first','last','nstar','component','max','min','at_last'],blocks)
    for alpha in (.5,.7):
        a,b=coeff(alpha)
        write_rows('coeff'+str(round(10*alpha)),['n','intercept','negative_slope'],zip(range(1,len(a)+1),a,b))
