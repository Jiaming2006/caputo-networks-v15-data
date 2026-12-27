"""Primitives for the 16-node joint tests. No writes on import."""
import os
for key in ['OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import math, csv
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
def coef(r,law):
    if law=='A': return -.09,0.
    if law=='B': return -.5*math.log(math.pi/4),0.
    assert law=='C'
    return -.065+.05*math.sin(2*math.log(r)),.1*math.cos(2*math.log(r))
def phi(b,law):
    if b==0: return .5
    r=math.log(2/b)
    return .5+coef(r,law)[0]/r
def phi_deriv(b,law):
    r=math.log(2/b)
    c,rdc=coef(r,law)
    return .5+c/r,(c-rdc)/(b*r*r)
ks=(4,6,8,10)
cases=[(law,k,z) for law in 'ABC' for k in ks for z in (-1,0,1)]
d=16
D=4*d
i=np.arange(d)
j=i[None,:]
raw=(7+(5*i[:,None]+1)%7)*(4+(13*i[:,None]+7*j+3*i[:,None]*j)%23)
np.fill_diagonal(raw,0)
W=np.ascontiguousarray(d*raw/raw.sum())
assert np.max(np.abs(W-np.loadtxt(here.parent/'graphs'/'W16.csv',delimiter=',')))<1e-14
Q=.65+.07*((7*i+2)%11)
I0=.06+.012*((3*i+4)%13)
F=Q[:,None]*W
def perron(a):
    vals,V=np.linalg.eig(a)
    j=vals.real.argmax()
    return vals[j].real,np.abs(V[:,j].real)
rho,v=perron(F)
rho2,w=perron(F.T)
v/=v.max()
w/=w@v
u=Q/rho
G=.6*np.eye(d)+.4*W
Hv=G@v
K=(w*v)@(2*v+.2*(W@v)+.3*Hv)
C0=(w@I0)/math.sqrt(math.pi)
init=np.array([1-I0,I0,np.zeros(d),np.zeros(d)])
direction=np.array([v,v,Hv])
Bstar=G.sum(1).max()
j0=(G@I0).mean()
assert min(v)>0 and min(w)>0 and 0<Bstar<1.15 and abs(rho2-rho)<1e-13
assert max(abs(w@F-rho*w))<1e-13 and max(abs(F@v-rho*v))<1e-13
def inputs(k,z):
    h=2.**(-k)
    T=2**(2*k)
    return h,T,1-z*T**(-.25)
def wt(q,n):
    # a_j(q) for j=0,...,n-1, avoiding the subtraction of close powers.
    a=np.arange(n,dtype=float)
    a[0]=1.
    a[1:]=a[1:]**(1-q)*np.expm1((1-q)*np.log1p(1/a[1:]))
    return a
def rhs(prev,cur,lam):
    S,I,R,B=cur
    wi=W@prev[1]
    inc=lam*u*wi*S/((1+.2*wi)*(1+.3*prev[3]))
    return np.array([-inc+R,inc-I,I-R,G@prev[1]-B])
norm1=np.abs(rhs(init,init,1.)).max()
def direct(law,h,N,lam):
    # Full, direct convex history sums and per-node 3x3 systems.
    y=np.empty((N+1,4,d))
    y[0]=init
    for n in range(1,N+1):
        S,I,R,B=y[n-1]
        q=phi(B.mean(),law)
        dt=math.gamma(2-q)*h**q
        a=wt(q,n)
        hist=np.r_[a[-1],-np.diff(a)[::-1]]@y[:n].reshape(n,D)
        wi=W@I
        rate=lam*u*wi/((1+.2*wi)*(1+.3*B))
        mat=np.zeros((d,3,3))
        mat[:,0,0]=1+dt*rate; mat[:,0,2]=-dt
        mat[:,1,0]=-dt*rate; mat[:,1,1]=mat[:,2,2]=1+dt; mat[:,2,1]=-dt
        y[n,:3]=np.linalg.solve(mat,hist[:3*d].reshape(3,d).T[:,:,None])[:,:,0].T
        y[n,3]=(hist[3*d:]+dt*(G@I))/(1+dt)
    return y
def residual(y,n,law,h,lam):
    # Direct sum of all increments in the equation at n.
    q=phi(y[n-1,3].mean(),law)
    a=wt(q,n)[::-1]
    total=np.zeros(D)
    for j in range(0,n,2048):
        end=min(j+2048,n)
        total+=a[j:end]@(y[j+1:end+1]-y[j:end]).reshape(-1,D)
    return np.abs(total.reshape(4,d)/(math.gamma(2-q)*h**q)-rhs(y[n-1],y[n],lam)).max()
