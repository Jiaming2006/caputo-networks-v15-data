"""Verify early three-node tables. This script reads the original and recomputed data only."""
import csv,math,sys
from pathlib import Path
import numpy as np
from functools import lru_cache
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'recomputed'))
from critical import setup
def read(f):
    with f.open() as t:return list(csv.DictReader(t))
def write(f,rows):
    with (d/f).open('w',newline='') as t:
        w=csv.DictWriter(t,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def eq(x,y,atol=2e-11):assert math.isclose(float(x),float(y),abs_tol=atol,rel_tol=1e-11),(x,y)
@lru_cache(None)
def aux(c):
    W,Q,g,xi,sat,kappa,eta,mu,delta,I0,B0,phi,*_=setup(c)
    M=Q[:,None]*W
    def positive_power(A):
        x=np.ones(3)
        for i in range(250):
            x=x+A@x; x/=x[-1]
        return x
    v=positive_power(M); w=positive_power(M.T); w/=w@v
    r=w@M@v
    assert np.all(v>0) and np.all(w>0) and np.linalg.norm(M@v-r*v)<2e-14 and np.linalg.norm(M.T@w-r*w)<2e-14
    H=(eta*v+mu*W@v)/delta
    K=sum(g*w*v*((1+g/xi)*v+sat*W@v+kappa*H))
    C0=w@I0/math.gamma(1-phi(0.))
    return g,K,C0,phi(0.),phi(np.mean(B0))
A=[]; B=[]; Q=[]
def verify(name,n,keys):
    aa=read(d/'archived'/name);bb=read(d/'recomputed'/name)
    assert n==len(aa)==len(bb) and list(aa[0])==list(bb[0])
    key=lambda r:tuple(r[k] for k in keys.split())
    assert len({key(r) for r in aa})==n
    assert [key(r) for r in aa]==[key(r) for r in bb]
    diffs=[]
    for i,(t,v) in enumerate(zip(aa,bb),1):
        r={k:(float(y) if k!='case' else y) for k,y in t.items()}
        diff={k:abs(r[k]-float(v[k])) for k in t if k!='case'}
        assert all(math.isfinite(x) for x in diff.values())
        for k,e in diff.items():
            tol=0 if k in ['N','T','z','h','peak_time'] else (1e-8 if k.endswith('_pct') else 1e-10)
            assert e<=tol,(name,i,k,e)
        kk=max(diff,key=diff.get)
        A.append(dict(file=name,record=i,parameters='|'.join(key(t)),largest_field=kk,largest_absdelta=diff[kk],passed=1))
        diffs.append(diff)
        if 'h' in r: eq(r['T'],r['N']*r['h'])
        if name=='checks.csv':
            g,K,C0,alpha,init=aux(t['case'])
            eq(K,r['K']);eq(C0,r['C0']);eq(alpha,r['alpha'])
            eq((1-r['Rc'])*r['T']**(alpha/2),r['z'])
            eq(K*r['A']**2+g*r['z']*r['A'],C0)
            eq(100*abs(r['scaled']-r['A'])/r['A'],r['rel_pct'])
            assert r['mass_error']<1e-9 and r['min_state']>=-1e-11 and r['A']>0 and r['peak_feedback']>=r['last_feedback']
        elif name=='refinement.csv':
            assert r['N'] in [64,128,256,512,1024,2048,4096] and 0<r['peak_time']<=r['T']
            eq(r['peak_time']/r['h'],round(r['peak_time']/r['h']))
            assert 0<=r['end_ref_difference']<=r['ref_difference']
            if r['N']==4096:eq(r['step_difference'],r['ref_difference'])
        elif name=='paired.csv':
            u=next(x for x in read(d/'archived'/'checks.csv') if x['case']=='slow' and x['N']==t['N'] and float(x['z'])==0)
            eq(r['T'],4*r['N']); eq(u['A'],r['A']);eq(u['scaled'],r['rational'])
            for v0 in ('rational','exponential'):
                eq(100*abs(r[v0]/r['A']-1),r[v0+'_err_pct'])
            eq(100*abs(r['rational']-r['exponential'])/r['A'],r['gap_over_limit_pct'])
        else:
            eq(r['Rc'],.8);eq(r['alpha'],aux(t['case'])[3])
            assert min(r[k] for k in ('I_pct','R_pct','B_pct'))>0
    for k in diffs[0]:
        B.append(dict(file=name,field=k,records=n,max_absdelta=max(row[k] for row in diffs)))
    return aa
checks=verify('checks.csv',57,'case N h z')
ref=verify('refinement.csv',21,'case N')
pair=verify('paired.csv',4,'N')
sub=verify('subcritical.csv',6,'case N')
for c in ['cycle','turn','slow']:
    v=[float(t['step_difference']) for t in ref if t['case']==c]
    assert len(v)==7 and np.all(np.diff(v)<0)
    g,K,C0,alpha,nu=aux(c)
    Q.append(dict(case=c,alpha=alpha,nu=nu,observed_last_dyadic_order=math.log2(v[-2]/v[-1]),K=K,C0=C0,
                 max_rel_pct=max(float(t['rel_pct']) for t in checks if t['case']==c)))
for label in ['archived','recomputed']:
    record=(d/label/'validation.txt').read_text().split()
    assert int(record[0])==18 and float(record[-1])<1e-10
extra=read(d/'convex.csv')
assert len(extra)==4 and max(float(t['delta']) for t in extra)<1e-9
write('records.csv',A);write('fields.csv',B);write('summary.csv',Q)
print('Verified 88 rows and',sum(t['records'] for t in B),'numeric entries; 18+4 convex-weight checks passed.')
