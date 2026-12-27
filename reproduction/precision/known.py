"""Replace the first noisy mean by its exact value from the known initial model.
Uses only the independent second-mean record. Compare with two noisy means."""
import csv,sys,io,math
from pathlib import Path
from statistics import median
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'benchmark'))
from methods import first2,ratio,update,root,profile
def read(path):
    with open(here.parent/path, newline='') as f:return list(csv.DictReader(f))
raw=read('refinement/measurements.csv')
trials=read('benchmark/perturbations.csv')
rows=[]
for r in raw:
    if r['group'] not in ('main','extended') or r['law'] not in 'ABC':continue
    a=.5
    k=int(r['k']);L=k*math.log(2);z=float(r['z'])
    x=math.exp(-L*a)
    b1=.23*math.gamma(1.5)*x/(1+math.gamma(1.5)*x)
    assert abs(b1/float(r['b1'])-1)<2e-14
    j=first2(a,L,1-z*x)
    def estimates(b2):
        return {'ratio':ratio(a,L,b1,b2),'one':update(a,L,b1,b2,j),'inv':root(a,L,b1,b2,j,rad=.7)}
    def targets(m):
        return profile(a,76).predict(L,z,1.875,.3/math.sqrt(math.pi),.75,.23,m,'fft')[:2]
    b2=float(r['b2'])
    exact=estimates(b2)
    for scale,eps in [('log2',.01*x/L**2),('0.75',.01*x**1.5),('0.5',.01*x)]:
        for sign in [-1,1]:
            for name,w in estimates(b2+eps*sign).items():
                obs={'tag':r['tag'],'law':r['law'],'k':k,'method':name,'scale':scale,'sign':sign,'dm':abs(w-exact[name]),'dZcorr':'','dEcorr':''}
                if r['law'] in 'AB':
                    obs['dZcorr'],obs['dEcorr']=[abs(u-v) for u,v in zip(targets(w),targets(exact[name]))]
                rows.append(obs)
assert len(rows)==1620
s=io.StringIO()
write=csv.DictWriter(s,list(rows[0].keys()),lineterminator='\n')
write.writeheader()
write.writerows(rows)
if '--check' in sys.argv:
    for r0,r in zip(read('precision/known.csv'),rows,strict=True):
        for k,v in r.items():
            if str(v)!=r0[k]:assert abs(float(v)-float(r0[k]))<1e-11
else:(here/'known.csv').write_text(s.getvalue())
for method in ('ratio','one','inv'):
    for field in ('dm','dZcorr','dEcorr'):
        def vmax(rs):
            return max(float(t[field]) for t in rs if int(t['k'])==24 and t['scale']=='log2' and t.get('order','known')=='known' and t['method']==method and t[field]!='')
        print(method,field,vmax(trials),vmax(rows))
