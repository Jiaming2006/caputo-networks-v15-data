"""Check printed data against archived records. Run with Python assertions enabled."""
import csv, re, math
if not __debug__:
    raise SystemExit('Run without -O. These checks use assertions.')
import pandas as pd
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def data(name):return pd.read_csv(root/name)
def cells(name):
    with (root/'reference_cells'/(name+'.csv')).open(newline='') as f:
        rows=csv.reader(f)
        next(rows)
        return list(rows)
q=data('validation/groups.csv')
def cell(v):return [float(x) for x in v.strip().replace(' ','').split('/')]
table=cells('cases')
designs=[('ratio','AB','all'),('inv','AB','all'),('one','AB','all'),('one','AB','k<=10'),('one','AB','k>=12'),('one','A','all'),('one','B','all')]
for row,(method,laws,group) in zip(table,designs,strict=True):
    r,=q[(q.design=='primary')&(q.laws==laws)&(q.method==method)&(q.mesh==group)].itertuples()
    assert r.N==int(row[1])
    vals=cell(row[2])+cell(row[3])+cell(row[4])+cell(row[5].strip('\\'))
    ref=[r.Zpct,r.Epct,r.Zcorrpct,r.Ecorrpct,r.max_Zcorrpct,r.max_Ecorrpct,r.winsZ,r.winsE,r.winsZE]
    assert np.allclose(vals,ref,rtol=0,atol=.000500000001),(row,ref)
r1=data('validation/paired.csv')
r2=data('validation/prefix_errors.csv')
cut=data('validation/cutoffs.csv')
rows2=cells('prefix')
assert [int(row[0]) for row in rows2]==[18,22]
for row in rows2:
    j=int(row[0])
    c,=cut[cut.j==j].itertuples()
    assert int(row[1])==c.k==2**(j//2)
    assert int(row[2])==c.K
    assert int(row[2])==math.ceil((2*j*math.log(2))**(2/.9))
    for name,v in zip(['ratio','update','inversion','explicit'],row[3:],strict=True):
        v1,v2=cell(v.strip('\\'))
        for panels in [32,40]:
            val=r1.loc[(r1.j==j)&(r1.panels==panels),name].item()
            err=r2.loc[(r2.j==j)&(r2.panels==panels)&(r2.method==name),'maxAbsPrefixE'].item()
            assert abs(val-v1)<.0005 and abs(err-v2)<.0000005
# Recompute paired summaries from all raw primary predictors and both targets.
ref=data("reproduction/experiment_code/continuous.csv").set_index("tag")
tab=data("reproduction/benchmark/results.csv")
x=tab[(tab.group=="primary") & tab.law.isin(["A","B"])]
for line,(method,laws,group) in zip(table,designs,strict=True):
    y=x[(x.method==method) & x.law.isin(list(laws))].set_index("tag")
    if group=="k<=10": y=y[y.k<=10]
    if group=="k>=12": y=y[y.k>=12]
    assert len(y)==y.index.nunique()==int(line[1])
    for key,target in [("Z","Z"),("E","Enorm")]:
        value=ref.loc[y.index,target]
        for suffix in ("","corr"):
            dev=100*(y[key+suffix]-value).abs()/value.abs()
            assert np.allclose(dev,y[key+suffix+"pct"],rtol=0,atol=5e-10)
    med=[y[c].median() for c in ["Zpct","Epct","Zcorrpct","Ecorrpct"]]
    peak=[y[c].max() for c in ["Zcorrpct","Ecorrpct"]]
    zwin=y.Zcorrpct<y.Zpct
    ewin=y.Ecorrpct<y.Epct
    assert np.allclose(med+peak,cell(line[2])+cell(line[3])+cell(line[4]),rtol=0,atol=.000500000001)
    assert [zwin.sum(),ewin.sum(),(zwin & ewin).sum()]==cell(line[5].rstrip(chr(92)))
b=data('blind/trials.csv')
assert len(b)==1423
s=data('blind/summary.csv')
for A,ks in [(1,[352,0,0,0,0]),(8,[105,86,158,3,0]),(32,[35,71,80,126,40]),(64,[22,64,68,102,96])]:
    assert list(s.loc[s.A==A,['k2','k3','k4','k5','k6']].sum())==ks
assert len(data('blind/extra.csv'))==31
t=data('blind/targets.csv')
u=t[t.K==3]
assert len(t)==100 and len(u)==22 and sum(t.invalid_rows>0)==7
assert sum(u.first_Zerr>u.selected_Zerr)==16
assert sum(u.first_Eerr>u.selected_Eerr)==14
assert sum((u.first_Eerr>u.selected_Eerr)&(u.first_Zerr>u.selected_Zerr))==14
assert sum(abs(t.capped-t.selected_s)>1e-10)==4
assert (abs(t.capped-t.s)<=abs(t.selected_s-t.s)+1e-12).all()
assert len(data('fixed/unknown.csv'))==56 and len(data('endpoint/laplace.csv'))==11
assert data('endpoint/laplace.csv').absolute_gap.max()<8e-11
# The plots are generated independently from the numeric data.
from fractions import Fraction
cert=data('reproduction/tail/certificates.csv')
lookup={(Fraction(r.nu),r.m):(r.cutoff,r.peak_or_witness) for r in cert.itertuples()}
assert len(lookup)==len(cert)==25
witnesses=set()
for nu,J,*entries in cells('tail'):
    q0=Fraction(nu.strip())
    assert q0 not in witnesses
    witnesses.add(q0)
    assert int(J)==lookup[q0,'all'][0]
    for idx,m in enumerate(['0.8','P','1','1.2']):
        a,p=map(int,entries[2*idx:2*idx+2])
        assert (a,p)==lookup[q0,m],(nu,m,a,p)
assert len(witnesses)==5
# Reapply the adaptive rule in Supplement H.4 to every trial.
for row in b.itertuples():
    L=row.p*math.log(2)
    assert row.N==math.floor(math.log(L))
    values={k:getattr(row,'s'+str(k)) for k in range(2,row.N+1)}
    chosen=next(k for k in values if all(L**2*abs(values[k]-values[j])<=j**4
                                          for j in values if j>=k))
    assert chosen==row.K
    assert abs(row.selected_s-values[chosen])<1e-13
    assert abs(row.selected_error-L**2*abs(values[chosen]-row.true_s))<1e-9
for row in s.itertuples():
    g=b[(b.p==row.p)&(b.M==row.M)&(b.A==row.A)]
    assert len(g)==row.count
    for k in range(2,7):
        assert getattr(row,'k'+str(k))==(g.K==k).sum()
counts=cells('selector')
assert len(counts)==4
for line,A in zip(counts,[1,8,32,64],strict=True):
    printed=list(map(int,line))
    assert printed==[A]+[len(b[(b.A==A)&(b.K==k)]) for k in range(2,7)]
    assert sum(printed[1:])==352
# A=kappa_0=32 and alpha=1/2. At these two meshes i coincides with
# the k=4 candidate, and the supplied-radius bisections stop within the cap.
comparison=[r[:2]+r[3:] for r in cells('precision') if r[2]=='19']
assert len(comparison)==2
for r,mesh in zip(comparison,[(640,1024),(704,8192)],strict=True):
    p,M=map(int,r[:2])
    assert (p,M)==mesh
    i=math.isqrt(math.isqrt(M**3))
    assert i**4<=M**3<(i+1)**4 and M*M<=i*2**p
    block=b[(b.A==32)&(b.p==p)&(b.M==M)]
    assert len(block)==len(set(block.signs))==64
    assert all({i,M}.issubset(map(int,line.split())) for line in block.rows)
    assert all(block.s4!=0)
    actual=[(p*math.log(2))**2*(block[k]-block.true_s).abs().max()
            for k in ('s2','s4','selected_s')]
    assert [f'{x:.2f}' for x in actual]==list(r[2:])
# Full check against actual row brackets, all signs and both precisions.
import subprocess,sys
subprocess.run([sys.executable,"-B",str(root/"validation_checks"/"precision.py")], check=True)
print('PASS: Tables 1, 2 and C.1, H.4 counts and three-estimator comparisons,')
print('      all 1423 row selections, projection counts, endpoint records.')
t=data('cycle/cycle.csv')
assert len(t)==15
assert sorted(zip(t.k,t.z,t.theta))==sorted((k,z,theta) for k in (6,9,12) for z,theta in [(-1,.25),(-1,4),(1,.25),(1,4),(0,.25)])
assert (t['T']==t.theta*4.**t.k).all()
for tag in ['coarse','low','high']:
    assert (t[tag+'_peak']==1).all()
    assert t[tag+'_mass'].max()<1.e-11 and t[tag+'_residual'].max()<1.e-10
for y,tol in zip('ZE',[2.e-9,8.e-9]):
    assert abs(t['low_'+y]-t['high_'+y]).max()<tol
    for kind in ['leading','corrected']:
        pred=kind+'_'+y
        assert np.allclose(t[pred+'_pct'],100*abs(t[pred]/t['high_'+y]-1),rtol=0,atol=1.e-10)
rows=cells('cycle')
a=t[t.z!=0]
assert len(rows)==3 and len(a)==12
for row,k in zip(rows,(6,9,12),strict=True):
    group=a[a.k==k]
    assert int(row[0])==k and len(group)==4
    assert list(row[1:])==[f'{group[kind+"_"+y+"_pct"].median():.3f}' for y in 'ZE' for kind in ('leading','corrected')]
assert sum(a.corrected_Z_pct<a.leading_Z_pct)==7 and sum(a.corrected_E_pct<a.leading_E_pct)==0
q=t[t.z==0].sort_values('k')
assert np.allclose(q.pooled_pct,100*abs(q.pooled/q.high_Z-1),rtol=0,atol=1.e-10)
for series,cellrow in zip((q.pooled_pct,q.corrected_Z_pct),cells('controls'),strict=True):
    assert [f'{value:.3f}' for value in series]==cellrow[1:]
print('PASS: Table J.1, three retained-grid estimates and 15 three-resolution comparisons.')
