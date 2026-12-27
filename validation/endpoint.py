"""Short-time scalar test of the endpoint counterexample in the report.
The feedback-order equation is solved by bracketed scalar inversion.
No data or scripts from the manuscript are needed.
"""
import csv
from math import log, gamma, exp, lgamma, log1p
import numpy as np
from scipy.optimize import brentq
alpha=.5
m=.5
j=.25
beta=j*m/gamma(1+alpha)
def order(b):
    if b==0: return alpha
    r=log(beta/b)/alpha
    assert r>=5 and b<j
    return alpha+brentq(lambda x:r*x-lgamma(1-x)+log(m)-log1p(-b/j),0.,.3,xtol=1e-15)
def trial(N,t,increment):
    h=t/N
    a=np.arange(1,N+1,dtype=float)
    ll=np.log(a); lp=np.log1p(1/a)
    b=np.zeros(N+1); db=np.zeros(N+1)
    for n in range(1,N+1):
        q=order(b[n-1]); D=gamma(2-q)*h**q
        if n>1:
            w=np.exp((1-q)*ll[:n-1])*np.expm1((1-q)*lp[:n-1])
            if increment: hist=b[n-1]-w@db[n-1:0:-1]
            else: hist=(np.r_[1.,w[:-1]]-w)@b[n-1:0:-1]
        else: hist=0.
        b[n]=(hist+j*D)/(1+D)
        db[n]=b[n]-b[n-1]
    return (b[N]-beta*t**alpha)/(beta*t**alpha/N)
with open('endpoint.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow(['alpha','m','t','N','log_ratio','scaled_increment','scaled_weights','difference'])
    for t in [1e-5,1e-8]:
        for N in [32,128,512,2048,8192,16384]:
            y=trial(N,t,True);z=trial(N,t,False)
            out.writerow([alpha,m,t,N,log(log(N/t)/log(1/t)),y,z,abs(y-z)])
            print(t,N,y,z,flush=True)
