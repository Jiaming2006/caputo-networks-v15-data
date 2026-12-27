"""Read-only independent checks using scalar Brent inversion and direct convolutions."""
import csv,math
from pathlib import Path
from statistics import median
from scipy.special import digamma
from scipy.optimize import brentq
from math import exp,gamma,log,sqrt
import numpy as np
path=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((path/(name+'.csv')).open()))
obs=rows('measurements')
pref=rows('prefix')
def equal(x,y,t=2e-10):assert abs(float(x)-float(y))<t,(x,y)
def delta(i):
    if i==0:return (1.,0.)
    r=math.sqrt
    f=lambda j:r(j)*log(j) if j else 0.
    return (2*r(i)-r(i-1)-r(i+1),f(i-1)+f(i+1)-2*f(i))
k,d=zip(*(delta(i) for i in range(77)))
def independent(row):
    a=.5 if row['law']!='D' else .7
    L=int(row['k'])*log(2); z=float(row['z']);T=float(row['c'])*exp(2*L)
    y1,y2=map(float,(row['b1'],row['b2']))
    J=gamma(2-a)*exp(-a*L); p=(1.-z*T**(-a/2))*.2/1.04
    j=(.23+1.1*J*p)/(1+J+p*J*(1+J/(1+J)))
    equal(row['j1'],j)
    R=lambda q:(2-2**(1-q))+gamma(2-q)*exp(-L*q)*(j-y2)/y1-y2/y1
    q=brentq(R,max(0,a-.30/L),min(1,a+.30/L),xtol=1e-15)
    equal(q,row['q2'])
    s=(q-a)*L
    m=exp(-s)
    equal(row['Minv'],m)
    C=.3/gamma(1-a); K=1.875
    A=(sqrt(z*z+4*K*C*m*m)-z)/(2*K)
    equal(A,row['invZ'])
    if a==.7:return
    g=gamma(1.5)
    # Direct recursion at the recovered m, independent of the stored affine arrays.
    u=[0.,g];v=[0.,0.]
    for i in range(2,77):
        u.append(g*m+math.fsum(k[i-r]*u[r] for r in range(1,i)))
        v.append(-g*m*(digamma(1.5)+2*log(u[i-1]/g))+math.fsum(k[i-r]*v[r]+d[i-r]*u[r] for r in range(1,i)))
    equal(max(abs(u[i]-m*sqrt(i)/g) for i in range(1,77)),row['invE'])
    if row['law']=='C':return
    e=[abs(u[i]+v[i]*(q-a)-(1+(q-a)*(np.euler_gamma-2*log(m/(g*g))))*m*sqrt(i)/g) for i in range(1,77)]
    equal(max(e),row['corE'])
    equal(A+(q-a)*C*m*m*(digamma(.5)-4*log(.75*A/(.23*g)))/(2*K*A+z),row['corZ'])
    assert e.index(max(e))+1==int(row['corarg'])
for row in obs+pref:independent(row)
assert len(obs)==350 and len(pref)==14
assert max(float(r['qdiff']) for r in obs)<2.3e-14
assert max(float(r['Z_check']) for r in pref)<2e-15
assert max(float(r['prefix_check']) for r in pref)<1.8e-12
main=[r for r in obs if r['group'] in ('main','extended')]
ma=[r for r in obs if r['group']=='matched']
dense=[r for r in obs if r['group']!='matched' and int(r['k'])==16 and r['law']!='D']
assert (len(main),len(dense),len(ma))==(108,81,156)
for row in rows('summary'):
    R=[r for r in dict(Primary=main,Dense=dense,Matched=ma)[row['grid']] if r['law'] in row['laws']]
    assert len(R)==int(row['n'])
    for t in ('Z','E'):
        for key in ('unit','ratio','inv','law','cor'):
            if row[key+t]:
                v=median(100*abs((float(r[key+t])-float(r[t]))/float(r[t])) for r in R)
                equal(v,row[key+t])
    assert sum(all(float(r['inv'+t+'pct'])<float(r['ratio'+t+'pct']) for t in 'ZE') for r in R)==int(row['both'])
from estimators import solve_adaptive
for r in obs+pref:
    a=.7 if r['law']=='D' else .5
    L=int(r['k'])*log(2)
    v,s,_=solve_adaptive(a,L,float(r['b1']),float(r['b2']),float(r['j1']))
    equal(v,r['Minv'])
    equal(a+s/L,r['q2'])
for r in rows('branches'):
    L=int(r['k'])*log(2)
    J=gamma(1.5)*exp(-.5*L)
    p=.2/1.04
    j=(.23+1.1*J*p)/(1+J+p*J*(1+J/(1+J)))
    _,s,_=solve_adaptive(.5,L,float(r['b1']),float(r['b2']),j)
    equal(.5+s/L,r['left'])
    assert float(r['left'])<float(r['right'])
    equal(r['left'],r['true'])
    assert max(abs(float(r[t])) for t in ['left_res','right_res'])<1e-10
b=rows('noise')
assert len(b)==1440 and sum(float(r['width'])>.6 for r in b)==3
assert all(int(r['certified']) and float(r['dlog'])<=float(r['bound'])+2e-13 for r in b)
a=rows('domain');assert sum(int(r['admissible']) for r in a)==155
equal(max(float(r['rel']) for r in a if r['rel']),.3996617061279)
g=rows('networks')
assert len(g)==120 and all((float(r['inv'])<float(r['ratio']))==(float(r['z'])>=0) for r in g)
j=rows('../joint/joint')
assert len(j)==36 and sum(all(float(r[t+'_pct_Minv'])<float(r[t+'_pct_M']) for t in 'ZE') for r in j)==6
print('PASS: 350 two-node cases, 14 prefix tests, 1440 perturbations, branches, domain test, graph comparisons.')
