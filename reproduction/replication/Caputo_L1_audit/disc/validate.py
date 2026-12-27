"""Read-only consistency audit of the discrete trajectory records."""
from pathlib import Path
from itertools import product
from math import isfinite,sqrt,pi,isclose
import csv
root=Path(__file__).resolve().parent
def load(name,keys):
    with (root/name).open() as f:
        rows=list(csv.DictReader(f))
    data={}
    for r in rows:
        i=tuple(r[k] if k=='law' else float(r[k]) for k in keys.split())
        assert i not in data
        assert all(isfinite(float(v)) for k,v in r.items() if k!='law' and not(k=='MZ' and v==''))
        data[i]=r
    return data

def eq(x,y):
    assert isclose(float(x),float(y),abs_tol=1e-12,rel_tol=5e-12),(x,y)

R=load('long.csv','law k z')
P=load('checkpoints.csv','law k z n')
assert set(R)==set(product('AB',range(4,9),(-1,0,1))) and len(P)==3336
assert sum(int(r['Nlong']) for r in R.values())==115040256
def get(r,key): return float(r[key])
for i,r in R.items():
    law,k,z=i
    k=int(k)
    h=2**-k
    p=sqrt(h)
    eq(r['h'],h); eq(r['lam'],1-z*p); eq(r['T'],h**-2);eq(r['Nlong'],h**-3)
    for n in [*range(1,2**k+1),*(2**j for j in range(k+1,3*k+1))]:
        x=P[i+(n,)]
        I,J,U,V,B,C=[get(x,'U_'+v)*p for v in ('I1','I2','R1','R2','B1','B2')]
        I+=.4; J+=.1
        assert min(I,J,U,V,B,C,1-I-U,1-J-V)>=-1e-13
        if n<=2: eq(r['b'+str(n)],(B+C)/2)
    for v,y in zip(('I1','I2','R1','R2','B1','B2'),(I,J,U,V,B,C)): eq(r[v],y)
    M=float(r['b2'])/float(r['b1'])-2+sqrt(2); eq(M,r['M'])
    Z=(I/2+J)/p; eq(Z,r['Z'])
    K=1.875; C0=.3/sqrt(pi); pr=(sqrt(z*z+4*K*C0*M*M)-z)/(2*K)
    eq(r['Zpred'],pr); eq(r['pred_rel'],abs(Z-pr)/Z)
    a=(K*Z*Z+z*Z)/C0; eq(a,r['radicand'])
    assert (a<=0)==(i==('B',4,-1))
    assert (int(r['inverse_valid'])==1)==(a>0)
    if a>0: eq(r['MZ'],sqrt(a))
    else: assert r['MZ']==''
    assert .46<=float(r['qmin'])<float(r['qmax'])<=.55
    assert float(r['min_state'])>=0 and float(r['max_B'])<=1.4
    assert float(r['Z_refine_delta'])<1e-9 and float(r['max_direct_residual'])<1e-10
C=load('direct.csv','law k z')
assert set(C)==set(product('ABCD',(4,10,20,64,200),(-1,0,1)))
assert max(float(r[k]) for r in C.values() for k in list(r)[-3:])<1e-9
H=load('highprecision.csv','law k z')
assert set(H)==set(product('ABCD',(8,20,200),(-1,0,1)))
assert max(float(r['M_delta']) for r in H.values())<1e-12
assert max(float(r['scaled_max_diff']) for r in H.values())<1e-10
A=load('kernel.csv','q spacing lag')
assert len(A)==160 and all(float(r['rel_diff'])<=float(r['analytic_rel_bound']) for r in A.values())
print('30 trajectories, 3336 checkpoints, 60 direct, 36 high-precision comparisons, 160 weights OK.')
