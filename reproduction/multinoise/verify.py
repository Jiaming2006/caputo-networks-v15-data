"""Coordinate noise on finite L1 prefixes. Standalone, no solver data."""
import argparse
import csv
import io
from pathlib import Path
import mpmath as mp

ROWS = (2, 4, 8, 16)
LEVELS = (12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576)
M = mp.mpf
out = Path(__file__).resolve().with_name('results.csv')

def scalar_limits():
    # beta_j = derivative of the leading discrete coefficient c_j w.r.t. v
    beta = [M(0), M(0)]
    for j in range(2, max(ROWS)+1):
        beta.append(mp.gamma(M('1.5')) + sum(
            (2*mp.sqrt(i)-mp.sqrt(i-1)-mp.sqrt(i+1))*beta[j-i]
            for i in range(1, j)))
    return {n: M('.4')*max(beta[:n+1]) for n in ROWS}

def path(L, z, v, matrix):
    # Solve in increments U_n=(X_n-X_0)/x so that h^alpha is never
    # subtracted from an order-one number when computing the observed gap.
    x = mp.exp(-L/2)
    U = [[M(0)]*8]
    start = [M('.6'), M('.9'), M('.4'), M('.1')] + [M(0)]*4
    for j in range(1, max(ROWS)+1):
        prev = U[-1]
        if j == 1:
            q = M('.5')
        else:
            bscaled = (prev[6]+prev[7])/2
            assert bscaled > 0
            r = L/2 - mp.log(bscaled)
            q = M('.5') - mp.log(v)/(2*max(2, r))
        assert M('.4')<=q<=M('.6')
        d = mp.gamma(2-q)*mp.exp(-L*(q-M('.5')))
        D = d*x
        # High precision uses differences of past states. The other
        # computation uses the L1 history weights after summation by parts.
        seq = [mp.power(i,1-q) for i in range(j+1)]
        if matrix:
            H = [prev[t] - sum((seq[i+1]-seq[i])*(U[j-i][t]-U[j-i-1][t])
                                for i in range(1,j)) for t in range(8)]
        else:
            w = [2*seq[i]-seq[i-1]-seq[i+1] for i in range(1,j)]
            H = [sum(w[i-1]*U[j-i][t] for i in range(1,j)) for t in range(8)]
        row = [None]*8
        for i in range(2):
            I = start[2+i] + x*prev[2+i]
            WI = (2 if i==0 else M('.5'))*(start[3-i]+x*prev[3-i])
            B = x*prev[6+i]
            rate = (1-z*x)*WI/((1+M('.2')*WI)*(1+M('.3')*B))
            row[6+i] = (H[6+i]+d*(M('.6')*I+M('.4')*WI))/(1+D)
            rhsS = H[i]-d*rate*start[i]
            rhsI = H[2+i]+d*(rate*start[i]-start[2+i])
            rhsR = H[4+i]+d*start[2+i]
            if matrix:
                A=mp.matrix([[1+D*rate,0,-D],[-D*rate,1+D,0],[0,-D,1+D]])
                s,u,r = mp.lu_solve(A,mp.matrix([rhsS,rhsI,rhsR]))
            else:
                # Substitute s=-u-r and r=(rhsR+D*u)/(1+D)
                u=(rhsI-D*rate*rhsR/(1+D))/(1+D+D*rate*(1+D/(1+D)))
                r=(rhsR+D*u)/(1+D)
                s=-u-r
            assert abs(s+u+r)<mp.eps*10000
            row[i],row[2+i],row[4+i]=s,u,r
        U.append(row)
    return U

def evaluate(dps, matrix):
    mp.mp.dps=dps
    beta=scalar_limits()
    records=[]
    paths=[]
    for k in LEVELS:
        L=k*mp.log(2)
        dv=1/L
        for z in (-1,0,1):
            a=path(L,z,1-dv,matrix)
            b=path(L,z,M(1),matrix)
            assert a[1]==b[1]
            paths.extend(a+b)
            for n in ROWS:
                diff,idx,t=max((abs(a[j][t]-b[j][t]),j,t) for j in range(1,n+1) for t in range(8))
                gain=diff/dv
                assert 0<gain<3
                records.append([k,z,n,idx,t+1,dv,gain,beta[n],abs(gain/beta[n]-1),
                                diff*L**2/2])
    return records, paths

def main(check):
    a,s=evaluate(50,False)
    b,t=evaluate(80,True)
    gap=max(abs(x-y) for R,T in zip(s,t) for x,y in zip(R,T))
    assert gap<M('1e-45')
    assert len(a)==len(b)==len(ROWS)*len(LEVELS)*3
    for r,q in zip(a,b):
        assert r[:5]==q[:5] and max(abs(x-y) for x,y in zip(r[5:],q[5:]))<M('1e-39')
    print('Max difference in scaled states across the two implementations', mp.nstr(gap,6))
    for n in ROWS:
        R=[r for r in b if r[2]==n]
        assert max(r[8] for r in R[-3:])<M('2.43e-4')
        for z in (-1,0,1):
            trials=[r for r in R if r[1]==z]
            assert all(a0[8]>a1[8] and a0[9]<a1[9] for a0,a1 in zip(trials,trials[1:]))
        print('K, min/max ratio, limit, max relative difference on last level, final midpoint radius in x/L^2 units',n,
              *(mp.nstr(x,11) for x in (min(r[6] for r in R),max(r[6] for r in R),
                R[0][7],max(r[8] for r in R[-3:]), R[-1][9])))
    s=io.StringIO()
    w=csv.writer(s,lineterminator='\n')
    w.writerow('k z K peak coordinate delta_v gain limit relative_gap midpoint_radii'.split())
    for r in b:w.writerow(r[:5]+[mp.nstr(x,18) for x in r[5:]])
    if check:
        assert out.read_text()==s.getvalue()
        print('Verified',len(b),'rows')
    else:
        out.write_text(s.getvalue())

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)
