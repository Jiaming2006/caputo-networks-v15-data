"""Audit the recorded 60 primary cases, covering all time nodes and block maxima.
Run from the package root with python3 -B validation_checks/coverage.py. Requires only Python 3.8+.
This script checks archival coverage. It does not recalculate trajectories.
"""
from pathlib import Path
from itertools import product
import csv, collections
root = Path(__file__).resolve().parents[1]/'reproduction'
with (root/'experiment_code'/'continuous.csv').open() as f:
    cases = {r['tag']:r for r in csv.DictReader(f) if r['group'] in ('main','extended') and r['law'] in 'AB'}
with (root/'experiment_code'/'short_check.csv').open() as f:
    recomputed = {r['tag']:r for r in csv.DictReader(f)}
assert len(cases)==60
assert set((c['law'], int(c['k']),float(c['z'])) for c in cases.values())==set(product('AB',range(6,25,2),[-1,0,1]))
blocks = collections.defaultdict(list)
for prefix in ('','extended_'):
    with (root/'replication'/'Caputo_L1_audit'/'data'/(prefix+'blocks.csv')).open(newline='') as f:
        for r in csv.DictReader(f):
            if r['tag'] in cases: blocks[r['tag']].append(r)
assert cases.keys()==blocks.keys()
dif,dif2,counts,peaks=[],[],[],collections.Counter()
for tag,c in cases.items():
    N=int(c['N'])
    assert N==2**int(c['k'])
    last=0
    for b in sorted(blocks[tag],key=lambda b:int(b['first'])):
        first=int(b['first'])
        assert first==last+1
        last=int(b['last'])
        assert first<=int(b['nstar'])<=last
        assert 0<=float(b['min'])<=float(b['at_last'])<=float(b['max'])
        counts.append(last-first+1)
    assert last==N
    best=max(blocks[tag],key=lambda b:float(b['max']))
    assert int(best['nstar'])==int(c['nstar'])==int(recomputed[tag]['peak'])
    peaks[int(best['nstar'])]+=1
    dif.append(abs(float(best['max'])-float(c['Enorm'])))
    dif2.append(abs(float(recomputed[tag]['Enorm'])-float(c['Enorm'])))
print('Cases',len(cases),', blocks',len(counts),', positive times',sum(counts),', largest N',max(int(c['N']) for c in cases.values()))
print('No gaps or overlaps. Peak histogram',dict(sorted(peaks.items())))
print('Max. normalized discrepancy between case and block-reduced maxima',max(dif))
print('Max. normalized discrepancy between case and archived short_check.csv',max(dif2))
assert max(dif)<1e-12 and max(dif2)<1e-6
