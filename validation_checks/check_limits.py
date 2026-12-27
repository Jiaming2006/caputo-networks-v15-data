"""Independent algebra and index checks for J.1 and H.4. Standard library only."""
from decimal import Decimal as D, localcontext
from math import isqrt, log, floor
import csv
from pathlib import Path
from collections import Counter

def root(a,n):
    """Floor of a positive integer nth root, certified by integer powers."""
    b=1<<((a.bit_length()+n-1)//n)
    while True:
        c=((n-1)*b+a//b**(n-1))//n
        if c>=b:
            assert b**n<=a<(b+1)**n
            return b
        b=c

def grid_cases():
    seen=Counter()
    patterns=0
    with (Path(__file__).resolve().parents[1]/'blind/summary.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['A']=='0']
    assert len(rows)==15
    for r in rows:
        m,M=int(r['p']),int(r['M'])
        N=floor(log(m*log(2)))
        assert N==int(r['N'])
        indices=set()
        for k in range(2,N+1):
            if M==2:
                indices.add(2)
                seen['single']+=1
                continue
            i=max(2,root(M**(k-1),k))
            j=min(M,root(2**((2*k-1)*m),2*k))
            assert 2<=i<j==M and j**(2*k)>=i**(2*k)*M
            seen['pair']+=1
            indices.update([i,j])
        patterns+=2**len(indices)
    assert seen=={'single':5,'pair':48} and patterns==352
    print('15 designs, 2 single-row designs, 13 two-row designs.')
    print('Candidate counts:',dict(seen),'sign patterns per positive multiplier:',patterns)

def cutoff_cases(precision):
    # Here h=exp(-L). The floors of exponentially large numbers require
    # enough *absolute* accuracy. Repeat the entire calculation at higher precision.
    rows=[]
    with localcontext() as ctx:
        ctx.prec=precision
        for L in map(D,(50,100,500,2000)):
            M=int(L.exp()/L.ln())
            for k in range(2,int(L.ln())+1):
                i=max(2,root(M**(k-1),k))
                j=min(M,int((L*(2*k-1)/(2*k)).exp()))
                assert 2<=i<j<M and (D(j)/i).ln()>=L/(4*k)
                rows.append((M,k,i,j))
    return rows

def shift():
    # Leading surrogate r=rho-sqrt(rho)/alpha, with no O(1) offset.
    # Rationalization removes subtraction of two large terms.
    with localcontext() as ctx:
        ctx.prec=65
        print('alpha, shift at rho=10^6, shift at rho=10^12, limiting constant')
        for a in map(D,('0.3','0.5','0.7')):
            def value(rho):
                w=(1-1/(a*rho.sqrt())).sqrt()
                return 2/(a*a*w*(1+w))
            b,c,d=value(D(10)**6),value(D(10)**12),1/(a*a)
            assert b>c>d and c-d<(b-d)/900
            print(f'{a}, {b:.9f}, {c:.9f}, {d:.9f}')

if __name__=='__main__':
    grid_cases()
    a=cutoff_cases(1000)
    assert len(a)==16 and a==cutoff_cases(1120)
    print('16 edge candidates with j<M, all floors agree at 1000 and 1120 digits.')
    shift()

