"""Build publication inputs, using the observed value as denominator. See README.md."""
from math import log2
from pathlib import Path
from collections import defaultdict
import csv
D=Path(__file__).resolve().parent/'data'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p=read(D/'paired.csv')+read(D/'extended.csv')+read(D/'matched_short.csv')
r=defaultdict(list);keys={};unique={};order=[];flags=[]
for v in p:
    k,z,c,f,a=int(v['k']),float(v['z']),float(v['c']),float(v['Tf']),v['law']
    key=(a,k,z,c,f)
    if key in unique:
        assert all(v[x]==unique[key][x] or (x=='z' and float(v[x])==float(unique[key][x])) for x in v if x not in ['tag','group'])
    else:unique[key]=v
    if v['group'] in ('main','extended'):
        r[a,k].append(v);keys[a,k,z]=v
    if v['inverse_valid']=='0' or v['rounded']=='1' or float(v['direction'])<1e-14:
        flags.append(dict(tag=v['tag'],inverse_undefined=int(v['inverse_valid']=='0'),short_lambda_rounded=int(v['rounded']),
                 direction_at_roundoff=int(float(v['direction'])<1e-14),one_minus_lambda=v['one_minus_lambda'],radicand=v['radicand']))
for a,k,z in sorted(keys):
    v=keys[a,k,z];last=[j for l,j,z1 in keys if a==l and z1==z and j<k]
    vals={t:v[t] for t in ['tag','law','k','z','alpha','N','E','Enorm','nstar','M','mh','Z','Zhat','Ehat','EfromZ','Zhat_rel','Ehat_rel','EfromZ_rel']}
    vals['order']=log2(float(keys[a,max(last),z]['E'])/float(v['E']))/(k-max(last)) if last else ''
    order.append(vals)
def stats(a,k):
    grp=r[a,k]
    assert len(grp)==3
    row=dict(law=a,k=k,Tf=1,N=2**k,T=2**(2*k),nstar_min=min(int(x['nstar']) for x in grp),nstar_max=max(int(x['nstar']) for x in grp))
    for key in ('Ztheory','Zhat','Etheory','Ehat','EfromZ'):
        w=max(grp,key=lambda x:float(x[key+'_rel']))
        row['max_'+key+'_pct']=100*float(w[key+'_rel']);row['at_z_'+key]=w['z']
    row['max_direction']=max(float(x['direction']) for x in grp)
    return row
save('fixed_summary',[stats(a,k) for a,k in sorted(r)])
save('orders',order);save('flags',flags)
save('unique_cases',list(unique.values()))
print(len(p),'records',len(unique),'distinct parameter settings',sum(int(x['N']) for x in unique.values()),'short nodes')
