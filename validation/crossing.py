"""Optional larger case beyond the sufficient two-row cutoff. Run python crossing.py."""
from math import log, sqrt, gamma, sin, ceil, isqrt
import ctypes as ct, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product
out=[]
with tempfile.TemporaryDirectory() as temp:
    so=Path(temp)/'quad.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(Path(__file__).resolve().with_name('quadrature.cpp')),'-o',str(so)],check=True)
    simulate=ct.CDLL(str(so)).runpath
    simulate.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
    simulate.restype=ct.c_int
    for j in [6,18,22]:
        M=2**j
        h=M**-2
        k=isqrt(M)
        L=-log(h)
        for panels,order in [(32,12),(40,14)]:
            ab,w=np.polynomial.legendre.leggauss(order)
            b=np.zeros(4)
            code=simulate(M,k,order,panels,ab.ctypes.data,w.ctypes.data,b.ctypes.data)
            assert code==0
            b1,b2,bk,bM=b
            r1=-log(b1)
            s=L/r1*(-.10+.16/r1+.04*sin(r1)/r1**2)
            def U(y,t):
                r=-log(y)
                return 1/r,-r/(-log(t)-np.euler_gamma)*log(gamma(1.5)*y/(.23*sqrt(t)))
            for known in [False,True]:
                eps=.01*sqrt((M if known else k)*h)/L**2
                errors=[]
                for si,sm in [(0,0)]+list(product([-1,1],repeat=2)):
                    x1,u1=U(bk+si*eps,k*h)
                    x2,u2=U(bM+sm*eps,M*h)
                    theta=(1/r1-x2)/(x1-x2)
                    shat=L/r1*(u2+.16*(1/r1-x2) if known else u2+theta*(u1-u2))
                    errors.append(abs(shat-s)*L**2)
                row=dict(j=j,M=M,k=k,K=ceil(L**(2/.9)),known_c1=known,panels=panels,order=order,b1=b1,b2=b2,bk=bk,bM=bM,clean_L2s=errors[0],corner_L2s=max(errors[1:]))
                print(row,flush=True)
                out.append(row)
pd.DataFrame(out).to_csv('crossing.csv',index=False)
