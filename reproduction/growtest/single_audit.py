"""Verify numerical comparisons for the affine correction, using the stored runs."""
import csv,math
from pathlib import Path
if not __debug__: raise SystemExit('Assertions required')
def read(n):
    with (Path(__file__).resolve().parent/(n+'.csv')).open() as f:return list(csv.DictReader(f))
f=read('single_fits');p=read('single_predictions');orig=read('results');tr=read('transfer')
assert len(f)==63 and len(p)==56 and sum(int(t['direct']) for t in f)==30
for k,m in [('directgap',1.45e-15),('refinedgap',1.36e-16),('inv_residual',7e-17),('inv_prefix_gap',2.43e-16)]:
    assert max(float(t[k]) for t in f)<m
def kind(t):
    return 'known_c1' if float(t['d']) else ('last_only' if int(t['n'])==2**int(t['j']) else 'extrapolate')
gains=[];ratios=[]
for j in range(6,19,2):
    row=[]
    for name in ('extrapolate','last_only','known_c1'):
        q={int(t['sign']):t for t in f if int(t['j'])==j and kind(t)==name}
        assert set(q)=={-1,0,1}
        k='k' if name=='extrapolate' else 'M'
        x={int(t['sign_'+k]):math.exp(-2*float(t['cfit_'+k])) for t in orig if int(t['j'])==j and t['method']==name}
        assert set(x)==set(q)
        gain=(float(q[1]['v1'])-float(q[-1]['v1']))/(float(q[1]['v0'])-float(q[-1]['v0']))
        gains.append(gain)
        rs=[abs((float(q[t]['v1'])-x[t])/(float(q[t]['v0'])-x[t])) for t in q]
        ratios.extend(rs)
        row.append((gain,max(rs)))
    print('j, (secant gain, maximum root-distance ratio) for k, M and M with known coefficient',j,row)
assert min(gains)>1.146 and max(gains)<1.618 and max(ratios)<.640
assert all(1.146<g<1.247 for g in gains[-3:])
for name,a,b in [('known_c1',(.005043,.021878),(.000578,.000788)),('extrapolate',(.000278,.003240),(.000558,.004556))]:
    for data,ex in [(p,a),(tr,b)]:
        r=[t for t in data if t['method']==name and int(t['j'])==18 and (int(t['sign_k']) or int(t['sign_M']))]
        assert len(r)==(2 if name=='known_c1' else 4)
        assert tuple(round(max(float(t[m+'_error']) for t in r),6) for m in 'ZE')==ex
# run.py makes one reference and nine trial fits per level. It reruns each
# fit and the reference at finer spacing, and computes all terminal residuals.
# Exclude these and the two endpoint checks per fit repeated by Brent's method.
calls=sum(int(t['solves'])-(1+10+9+2*9) for t in read('checks'))
print('Trial trajectory counts, stored run: one update',len(f),'Brent',calls)
assert calls==493
