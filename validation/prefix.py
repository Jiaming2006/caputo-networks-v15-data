"""Optional independent scan through M steps at j=18 and 22."""
from pathlib import Path
import ctypes as ct, subprocess, tempfile
import numpy as np
import pandas as pd
import firststep as fs
out=[]
with tempfile.TemporaryDirectory() as temp:
    so=Path(temp)/'quad.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(Path(__file__).resolve().with_name('quadrature.cpp')),'-o',str(so)],check=True)
    solve=ct.CDLL(str(so)).runstore
    solve.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
    solve.restype=ct.c_int
    for j in [18,22]:
        M=2**j
        T=1./M
        h=M**(-2)
        fs.lam=1-T
        raw=np.zeros((M,6))
        for panels,order,P,width,num,ng in [(32,12,7,1.5,48,34),(40,14,9,1.,84,48)]:
            ab,w=np.polynomial.legendre.leggauss(order)
            b=np.zeros(4)
            code=solve(M,2**(j//2),order,panels,ab.ctypes.data,w.ctypes.data,b.ctypes.data,raw.ctypes.data)
            assert code==0
            raw[:,:2]-=fs.I0
            coeffs,err=fs.cont(T,P,width,num,ng,True)
            first=0.
            other=0.
            for n in range(0,M,16384):
                y=raw[n:n+16384]
                disc=np.hstack([-y[:,:2]-y[:,2:4],y])
                t=np.arange(n+1,n+1+len(y))*h
                s=np.log(T/t)
                blocks=(s/width).astype(int)
                vv=fs.chebvander(2*(s/width-blocks)-1,P)
                inc=(t[:,None]**fs.AL)*np.einsum('ij,ijk->ik',vv,coeffs[blocks])
                errors=np.max(abs(inc-disc),axis=1)/(.4*h**fs.AL)
                if n==0:first=errors[0]
                other=max(other,max(errors[1 if n==0 else 0:]))
            row=dict(j=j,M=M,last_time=T,P=P,width=width,blocks=num,Gauss=ng,panels=panels,order=order,first=first,largest_other=other,gap=first-other,iteration_change=err)
            print(row,flush=True)
            out.append(row)
            pd.DataFrame(out).to_csv('prefix.csv',index=False)
