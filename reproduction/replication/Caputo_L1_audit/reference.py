from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from scipy.special import roots_jacobi
from math import log,exp
root=Path(__file__).resolve().parent
@lru_cache(None)
def setup(d):
    theta=np.r_[(roots_jacobi(d-1,1,0)[0]+1)/2,1.]
    u=np.r_[0.,theta].astype(np.longdouble)
    lag=np.array([(np.poly(np.delete(u,j))/np.prod(u[j]-np.delete(u,j)))[-2::-1] for j in range(1,d+1)],dtype=float)
    lib=ct.CDLL(str(root/f'colloc{d}.so'));fn=lib.solve;fn.sampling=lib.sample
    a=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_int,ct.c_double,ct.c_double,ct.c_int,a,a,ct.c_int,a];fn.restype=ct.c_int
    return theta,lag,fn
def trans(x):
    return np.stack([v for i in (0,2,4) for v in (x[...,i]+x[...,i+1],.5*(x[...,i]-x[...,i+1]))],-1)
class Curve:
    # short time mode: u=t/h, output scaled state increments in I,R,B; long mode t, full I,R,B.
    def __init__(self,law,loss,stop,logh=None,m=6,d=6,depth=100):
        theta,lag,fn=setup(d)
        b=np.log2(stop)
        self.mesh=np.r_[0.,np.exp2(b-np.arange(int(np.ceil((b+depth)*m)),-1,-1)/m)]
        self.mesh[-1]=stop
        p=np.empty((len(self.mesh)-1,d+1,6))
        it=fn(ord(law),logh or 0.,loss,int(logh is not None),theta,self.mesh,len(p),p)
        if it<0:raise ArithmeticError((law,loss,stop,logh,m,d))
        self.it=it
        self.p=p
        self.end=p[-1,0]+p[-1,-1]
        self.coef=np.concatenate((p[:,0:1],lag.T@p[:,1:]),axis=1)
        self.d=d
    def eval(self,t):
        i=np.searchsorted(self.mesh,t,side='left')-1
        v=((t-self.mesh[i])/(self.mesh[i+1]-self.mesh[i]))[...,None]
        w=np.zeros_like(v)
        for j in range(self.d,0,-1):w=(w+self.coef[i,j])*v
        return trans(w+self.coef[i,0])
    def dense(self,start,count):
        a=np.empty((count,6))
        panel=int(np.searchsorted(self.mesh,start,side='left')-1)
        sp=setup(self.d)[2].sampling
        ar=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
        sp.argtypes=[ar,ar,ct.c_int,ct.c_int,ct.c_int,ar];sp.restype=None
        sp(self.mesh,self.coef,start,count,panel,a)
        return a
