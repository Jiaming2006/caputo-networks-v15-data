"""Evaluate Theorem 4's vector cancellation identity before taking norms."""
from pathlib import Path
import math,csv
R=Path(__file__).resolve().parent
D=R/'data'
def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
nodes={(r['tag'],int(r['n'])):r for n in ('nodes','extended_nodes','matched_nodes') for r in read(n) if int(r['n'])<=2}
components='I1 I2 R1 R2 B1 B2 S1 S2'.split()
def vector(tag,n):
    return [.4*float(nodes[tag,n]['signed_e_'+s]) for s in components]
rows=[]
for r in read('unique_cases'):
    tag=r['tag'];a=float(r['alpha']);l=float(r['lambda_double'])
    g=math.gamma(2-a);p=g*math.gamma(1+a);k=2-2**(1-a);d=2**a-p
    fi=[l*.2*s/1.04-i for s,i in ((.6,.4),(.9,.1))]
    f=fi+[.4,.1,.32,.14]+[-fi[0]-.4,-fi[1]-.1]
    assert abs(max(map(abs,f))-.4)<1e-13
    c1=g-float(r['mh'])/math.gamma(1+a)
    c2=k*g-d*float(r['mh'])/math.gamma(1+a)
    e1,e2=vector(tag,1),vector(tag,2)
    linf=lambda x:max(map(abs,x))
    res=linf([y-d*x+g*(d-k)*u for x,y,u in zip(e1,e2,f)])/.4
    b=g*(d-k)/(1+d)
    rows.append(dict(tag=tag,group=r['group'],k=r['k'],law=r['law'],z=r['z'],
        first_coeff=c1,second_coeff=c2,delta1=linf([x-c1*u for x,u in zip(e1,f)])/.4,
        delta2=linf([y-c2*u for y,u in zip(e2,f)])/.4,
        elimination_defect=res,elimination_constant=g*(d-k),
        two_step_lower_asymptotic=b,observed_two_step=max(linf(e1),linf(e2))/.4,
        nstar=r['nstar'],branch_mh=r['jtheory'],branch_M=r['jhat']))
with (D/'elimination.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
