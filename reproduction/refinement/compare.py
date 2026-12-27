"""Paired input study. Run from the source root, see README."""
from pathlib import Path
import csv
from statistics import median
from math import log,gamma,exp,pi,sin
import numpy as np
from scipy.special import digamma
from estimators import L2,ratio,solve,first,err,amp,expansion,k1
from collections import Counter
here=Path(__file__).resolve().parent
data=here.parent/'experiment_code'
def rows(f):return list(csv.DictReader((data/(f+'.csv')).open()))
def save(name,rows):
    with (here/(name+'.csv')).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return (r['law'],int(float(r['k'])),float(r['z']),float(r.get('c',1)))
def law(l,b):
    r=log(2/b)
    return {'A':.5-.09/r,'B':.5-log(pi/4)/(2*r),'C':.5+(-.065+.05*sin(2*log(r)))/r,'D':.7+.4*b/(1+2*b)}[l]
def cases():
    def read(x):
        with (here.parent/'replication'/'Caputo_L1_audit'/(x+'.csv')).open(newline='') as stream:
            return list(csv.DictReader(stream))
    md={key(r):r for r in read('disc/long')+read('data/matched_long')}
    mc=rows('matched_metrics')
    for r in mc:
        t=md[key(r)]
        r.update(b1=t['b1'],b2=t['b2'],group='matched')
        assert abs(float(r['Z'])-float(t['Z_finer']))<1e-13
    return rows('continuous')+mc
def compare(row):
    l,k,z,c=key(row)
    a=.7 if l=='D' else .5
    L=k*L2; T=c*2.**(2*k); h=2.**(-k)
    b1,b2,Z,E=[float(row[t]) for t in ['b1','b2','Z','Enorm']]
    c0=.3/gamma(1-a)
    M=ratio(a,b1,b2)
    lam=1-z*T**(-a/2); j1=first(a,L,lam)
    mi,s,n=solve(a,L,b1,b2,j1)
    # Validation only. None of the estimators know the generating law.
    true=law(l,b1)
    assert abs(a+s/L-true)<1.e-12 and abs(M-float(row['M']))<1e-12
    d=dict(tag=row['tag'],group=row['group'],law=l,k=k,z=z,c=c,b1=b1,b2=b2,j1=j1,
           q2=true,qdiff=abs(a+s/L-true),steps=n,M=M,Minv=mi,mh=h**(law(l,h**a)-a),Z=Z,E=E)
    for t,m in [('unit',1.),('ratio',M),('inv',mi),('law',d['mh'])]:
        zh=amp(z,m,c0); eh,arg=err(a,m)
        d.update({t+'Z':zh,t+'E':eh,t+'Zpct':100*abs(zh/Z-1),t+'Epct':100*abs(eh/E-1),t+'arg':arg})
    if l in 'AB':
        zh,eh,arg=expansion(a,L,z,mi,s,c0)
        d.update({'corZ':zh,'corE':eh,'corZpct':100*abs(zh/Z-1),'corEpct':100*abs(eh/E-1),'corarg':arg})
    else:d.update(dict.fromkeys(['corZ','corE','corZpct','corEpct','corarg'],''))
    return d
def summarize(tags,methods):
    return {u+t:median(r[u+t+'pct'] for r in tags) for t in ['Z','E'] for u in methods}
def main():
    R=[compare(r) for r in cases()]
    assert len(R)==350
    print('qdiff max',max(x['qdiff'] for x in R),'steps',Counter(x['steps'] for x in R))
    save('measurements',R)
    p=[r for r in R if r['group'] in ('main','extended')]
    d=[r for r in R if r['group']!='matched' and r['k']==16 and r['law']!='D']
    ma=[r for r in R if r['group']=='matched']
    summary=[]
    for group,S in [('Primary',p),('Dense',d),('Matched',ma)]:
        for l in ['ABC','AB','A','B','C','D']:
            A=[r for r in S if r['law'] in l]
            if not A:continue
            med=summarize(A,['unit','ratio','inv','law']+(['cor'] if l in ['A','B','AB'] else []))
            wins=sum(all(r['inv'+t+'pct']<r['ratio'+t+'pct'] for t in 'ZE') for r in A)
            summary.append(dict(grid=group,laws=l,n=len(A),both=wins,corZ='',corE='',**{t:v for t,v in med.items() if not t.startswith('cor')}))
            summary[-1].update(med)
            print(group,l,len(A),wins,' '.join(k+':%.5g'%v for k,v in med.items()))
    save('summary',summary)
    K=[]
    for name,S in [('Primary',p),('Matched',ma)]:
        for k in sorted(set(r['k'] for r in S)):
            A=[r for r in S if r['law'] in 'ABC' and r['k']==k]
            B=[r for r in A if r['law'] in 'AB']
            v=summarize(A,['unit','ratio','inv'])
            K.append(dict(grid=name,k=k,n=len(A),**v,**{'AB'+t:z for t,z in summarize(B,['inv','cor']).items()}))
            print(name,k,' '.join('%.4g'%x for x in list(K[-1].values())[3:]))
    save('levels',K)
if __name__=='__main__':main()
