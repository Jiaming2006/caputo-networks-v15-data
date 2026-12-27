"""Sensitivity to an independent error in the first model input, with exact means."""
import csv,sys,io,math
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'benchmark'))
from methods import update,root,profile
data=[]
with (here.parent/'refinement/measurements.csv').open() as f:
    for r in csv.DictReader(f):
        if r['group'] not in ('main','extended') or r['law'] not in 'ABC':continue
        a=.5
        k=int(r['k']); L=k*math.log(2); z=float(r['z'])
        b1,b2,j=[float(r[key]) for key in ('b1','b2','j1')]
        for sg in (-1,1):
            dj=sg*.01*j/L**2
            for method in ('one','inv'):
                fn=(lambda y:update(a,L,b1,b2,y)) if method=='one' else (lambda y:root(a,L,b1,b2,y,rad=.7))
                m=fn(j); pert=fn(j+dj)
                def targets(m):
                    return profile(a,76).predict(L,z,1.875,.3/math.sqrt(math.pi),.75,.23,m,'fft')[:2]
                if method=='one':assert abs((pert-m)+m*dj/(j+dj-b2))<1e-14
                q={'tag':r['tag'],'k':k,'method':method,'sign':sg,'dj':dj,'dm':abs(pert-m),'dZcorr':'','dEcorr':''}
                if r['law'] in 'AB':
                    q['dZcorr'],q['dEcorr']=[abs(u-v) for u,v in zip(targets(m),targets(pert))]
                data.append(q)
assert len(data)==360
s=io.StringIO()
write=csv.DictWriter(s,list(data[0].keys()),lineterminator='\n')
write.writeheader()
write.writerows(data)
csvfile=here/'input_error.csv'
if '--check' in sys.argv:
    with csvfile.open() as f:
        for r0,r in zip(csv.DictReader(f),data,strict=True):
            for k,v in r.items():
                if str(v)!=r0[k]:assert abs(float(v)-float(r0[k]))<1e-11
else:csvfile.write_text(s.getvalue())
for method in ('one','inv'):
    for k in (6,24):
        print(method,k,*(max(t[f] for t in data if t['method']==method and t[f]!='' and t['k']==k) for f in ('dm','dZcorr','dEcorr')))
