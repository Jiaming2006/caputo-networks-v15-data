"""Full-history single-node F1/F2 example, positive-weight recurrence in 115 decimal digits.
Additionally solve the original unscaled equations with 100+guard digits of headroom.
In all outputs h=10**(-j). Retain b (physical B) as text or arbitrary precision.
"""
from pathlib import Path
import csv, mpmath as mp
base=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Assertions disabled.')
jobs=[4,5,6,7,8,32,128,512,2048]
def phi(b):
    if not b:return mp.mpf('.5')
    return mp.mpf('.5')-mp.log(mp.pi/4)/(2*max(3,-mp.log(b)))
def start(j,scaled):
    h=mp.mpf(10)**(-j)
    H=mp.sqrt(h)
    x0=mp.matrix([0,1,0,0])
    U=[mp.matrix(4,1) if scaled else x0.copy()]
    data=[]
    for n in range(1,9):
        prev=x0+H*U[-1] if scaled else U[-1]
        q=phi(prev[3])
        delta=mp.gamma(2-q)*h**q
        i=prev[1]
        J=mp.matrix([[-i,0,1,0],[i,-1,0,0],[0,1,-1,0],[0,0,0,-1]])
        f=mp.matrix([0,0,0,i])
        a=[(r+1)**(1-q)-r**(1-q) for r in range(n)]
        if scaled:
            rhs=delta/H*(J*x0+f)
            for r in range(1,n):
                rhs+=(a[r-1]-a[r])*U[n-r]
        else:
            rhs=prev+delta*f
            for r in range(1,n):
                rhs-=a[r]*(U[n-r]-U[n-r-1])
        v=mp.lu_solve(mp.eye(4)-delta*J,rhs)
        U.append(v)
        D=v if scaled else (v-x0)/H
        assert abs(D[0]+D[1]+D[2])<mp.mpf('1e-85')
        assert D[0]>0 and D[1]<0 and D[2]>0 and D[3]>0
        data.append([*D,D[3]*H,q])
    return data
def generate():
    alljobs={}
    with (base/'single8.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['j','n','S','I','R','B','b','q'])
        for j in jobs:
            with mp.workdps(115):
                data=start(j,True)
                alljobs[j]=data
                for n,row in enumerate(data,1):
                    w.writerow([j,n,*[mp.nstr(z,50) for z in row]])
                out.flush()
    with (base/'single8_diagnostics.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['j','unscaled_decimal_digits','max_abs_scaled_discrepancy','D1_exact_formula','D1_sign'])
        for j in jobs:
            with mp.workdps(115+j//2):
                data=start(j,False)
                err=max(abs(a-b) for r,s in zip(data,alljobs[j]) for a,b in zip(r,s))
                assert err<mp.mpf('1e-85')
                G=mp.sqrt(mp.pi)/2
                y=mp.power(10,mp.mpf(-j)/2)
                d=-G*G*y/(1+G*y)
                assert d<0 and abs((data[0][3]-G)/d-1)<mp.mpf('1e-85')
                w.writerow([j,mp.mp.dps,mp.nstr(err,8),mp.nstr(d,48),'-'])
                print('single, j',j,'unscaled dps',mp.mp.dps,'scaled mismatch',mp.nstr(err,4),'D1',mp.nstr(d,20),flush=True)
if __name__=='__main__':
    generate()
