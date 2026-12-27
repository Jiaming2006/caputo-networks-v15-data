"""Check the ideal history quadrature against exact L1 weights at 100 digits."""
import math,csv,mpmath as mp
from pathlib import Path
mp.mp.dps=100

def case(q,d):
    lo=math.floor(-39/float(d))
    J=((math.ceil(4/float(d))-lo+8)//8)*8
    x=[(lo+i)*d for i in range(J)]
    nodes=[mp.exp(v) for v in x]
    c=d*(1-q)/mp.gamma(q)
    w=[c*mp.exp(q*v)*(-mp.expm1(-r))/r for v,r in zip(x,nodes)]
    tail=c*mp.exp(lo*q*d)/mp.expm1(q*d)
    t=mp.mpf('1.53')
    trap=2*mp.cos(t)**(-q)/mp.expm1(2*mp.pi*t/d)
    for j in [1,2,3,8,63,512,4095,2**16,2**20,2**24-1]:
        true=(j+1)**(1-q)-j**(1-q)
        computed=tail+mp.fdot(w,[mp.exp(-r*j) for r in nodes])
        e=abs(computed/true-1)
        left=((j+1)*mp.exp(x[0]))**(1+q)
        bound=trap+left+2*mp.exp(-mp.exp(4))
        assert e < bound
        yield dict(q=float(q),spacing=float(d),lag=j,count=J,rel_diff=float(e),analytic_rel_bound=float(bound))

if __name__=='__main__':
    rows=[r for q in ('.17','.45','.46','.5','.55','.7','.75','.85') for d in ('.28','.22') for r in case(mp.mpf(q),mp.mpf(d))]
    with open(Path(__file__).resolve().with_name('kernel.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for d in (.28,.22):
        print(d,max(r['rel_diff'] for r in rows if r['spacing']==d and .46<=r['q']<=.55))
