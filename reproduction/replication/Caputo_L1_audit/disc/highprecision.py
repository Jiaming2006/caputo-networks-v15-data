"""Full unscaled S,I,R,B states and k_j weights in 100 decimal digits."""
from itertools import product
from pathlib import Path
import csv
import mpmath as mp
from short import simulate

mp.mp.dps=100
def original(law,k,z,N,mdigits=42):
    W=mp.matrix([[0,2],[mp.mpf('0.5'),0]])
    G=(mp.eye(2)*3+2*W)/5
    a=mp.mpf('.7') if law=='D' else mp.mpf('.5')
    h=mp.power(2,-k); H=h**a; lam=1-z*H
    X=[mp.matrix([mp.mpf(s) for s in '.6 .9 .4 .1 0 0 0 0'.split()])]
    b1=b2=0
    for n in range(1,N+1):
        prev=X[-1]
        b=(prev[6]+prev[7])/2
        if not b: q=a
        elif law=='D': q=a+2*b/(5+10*b)
        else:
            t=mp.log(2/b)
            q=a+{'A':mp.mpf('-.09'),'B':-mp.log(mp.pi/4)/2,'C':mp.mpf('-.065')+mp.sin(2*mp.log(t))/20}[law]/t
        L=lam*(W*prev[2:4])
        Y=W*prev[2:4]; J=G*prev[2:4]
        for i in [0,1]: L[i]/=(1+Y[i]/5)*(1+prev[i+6]*3/10)
        Hx=mp.matrix(8,1)
        aa=[mp.power(i+1,1-q)-mp.power(i,1-q) for i in range(n)]
        weights=[aa[-1]]+[aa[n-1-i]-aa[n-i] for i in range(1,n)]
        for j in range(8): Hx[j]=mp.fdot(weights,[x[j] for x in X])
        D=mp.gamma(2-q)*h**q
        A=mp.eye(8)
        for i in [0,1]:
            A[i,i]+=D*L[i]; A[i,i+4]-=D
            A[i+2,i]-=D*L[i]; A[i+2,i+2]+=D
            A[i+4,i+2]-=D; A[i+4,i+4]+=D
            A[i+6,i+6]+=D
            Hx[i+6]+=D*J[i]
        X.append(mp.lu_solve(A,Hx))
    b1=(X[1][6]+X[1][7])/2
    b2=(X[2][6]+X[2][7])/2
    M=b2/b1-2+mp.power(2,1-a)
    fast=simulate(law,k,z,1,N)
    fs=(fast[1,4]+fast[1,5])/(fast[0,4]+fast[0,5])-2+2**(1-float(a))
    Fdiff=abs(M-fs)
    Udiff=max(abs((X[n][i+2]-X[0][i+2])/H-fast[n-1,i]) for i in range(6) for n in range(1,N+1))
    mass=max(abs(X[n][i]+X[n][i+2]+X[n][i+4]-1) for i in range(2) for n in range(N+1))
    assert Udiff < mp.mpf('1e-10') and Fdiff < mp.mpf('1e-12') and mass < mp.mpf('1e-90')
    return dict(law=law,k=k,z=z,N=N,mp_dps=mp.mp.dps,b1=mp.nstr(b1,42),b2=mp.nstr(b2,42),M=mp.nstr(M,mdigits),M_delta=float(Fdiff),scaled_max_diff=float(Udiff),mp_mass_defect=float(mass))

if __name__=='__main__':
    rows=[original(law,k,z,64) for law,k,z in product('ABCD',[8,20,200],[-1,0,1])]
    with open(Path(__file__).resolve().with_name('highprecision.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for key in list(rows[0])[-3:]: print(key,max(x[key] for x in rows))
