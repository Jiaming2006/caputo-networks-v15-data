"""Recount the paper's paired comparisons and check which horizons were scanned."""
from pathlib import Path
from statistics import median
from itertools import groupby
import csv
if not __debug__: raise SystemExit('Enable assertions')
base=Path(__file__).resolve().parents[1]
def get(path):
    with (base/path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))
rows=get('benchmark/results.csv')
obs=get('refinement/measurements.csv')
observed={r['tag']:r for r in obs if r['group'] in ('main','extended') and r['law'] in 'ABC'}
assert len(observed)==90
byid={}
for r in rows:
    if r['group']!='primary' or r['law'] not in 'ABC':continue
    ref=observed[r['tag']]
    k=r['method']; assert k not in byid.setdefault(r['tag'],{})
    byid[r['tag']][k]=r
    for code,target in [('Z','Z'),('E','E')]:
        y=float(ref[target])
        for suffix in ('','corr'):
            f=code+suffix
            if not r[f]:
                assert suffix and r['law']=='C'
                continue
            val=100*abs(float(r[f])-y)/abs(y)
            assert abs(val-float(r[f+'pct']))<1e-10
assert len(byid)==90 and all(len(d)==5 for d in byid.values())
def count(method,baseline,laws,window=None,adjust=True,adjref=True):
    stats=[0,0,0,0]
    for t,d in byid.items():
        if observed[t]['law'] not in laws or (window!=None and float(observed[t]['z'])!=window):continue
        w=[float(d[method][c+('corr' if adjust else '')+'pct'])<float(d[baseline][c+('corr' if adjref else '')+'pct']) for c in 'ZE']
        for i,flag in enumerate([*w,all(w),True]):stats[i]+=int(flag)
    return stats
assert count('one','inv','AB')==[28,54,28,60]
assert count('inv','inv','AB',adjref=False)==[39,33,25,60]
assert [count('one','inv','AB',z) for z in (-1,0,1)]==[[14,18,14,20],[12,18,12,20],[2,18,2,20]]
for method,both in [('one',76),('inv',69)]:
    assert count(method,'ratio','ABC',adjust=False,adjref=False)[2:]==[both,90]
for m,expected in [('ratio',[2.149,10.917,1.655,9.939,19.902,34.177]),('one',[1.235,3.597,.536,1.002,10.875,16.510]),('inv',[1.053,2.666,.605,1.770,12.611,30.649])]:
    R=[d[m] for d in byid.values() if d[m]['law'] in 'AB']
    got=[round(fn(float(r[c+s+'pct']) for r in R),3) for fn,s in ((median,''),(median,'corr'),(max,'corr')) for c in 'ZE']
    assert got==expected,(m,got)
D=get('benchmark/diagnostics.csv')
assert len(D)==529 and all(float(r['R0'])>0>float(r['R1']) and float(r['eta'])<.718 and float(r['actual'])<=float(r['bound'])+2e-12 for r in D)
B=get('benchmark/boxes.csv')
assert len(B)==2160 and all(float(r['R0'])>0>float(r['R1']) and float(r['eta'])<.748 and float(r['largerJgap'])<9e-16 for r in B)
assert (min(int(r['J']) for r in B),max(int(r['J']) for r in B))==(65,90)
F=get('benchmark/fft_check.csv')
assert sum(int(r['checks']) for r in F)==1475
assert all(float(r['maximumMax'])<3.02e-14 and int(r['differentIndex'])==0 for r in F)
for dataset,size,limit,prefix in [('converse',27,20,76),('shifted',30,16,76),('newobs',40,16,76),('altobs',21,20,3171)]:
    data=get('sharp_tests/data/'+dataset+'.csv')
    assert len(data)==size
    for r in data:
        k=int(r['k'])
        assert int(r['n'])==(2**k if k<=limit else prefix)
        if dataset in ('converse','shifted'):
            assert float(r['obs_gap'])<2e-13
        else:
            assert float(r['deltaZ'])<3.82e-14 and float(r['deltaE'])<2.08e-9
    if dataset=='converse':
        for r in data:
            assert all(int(r['peak_'+s])==1 and float(r['margin_'+s])>.0443 and float(r['disc_gap_'+s])<1.65e-14 for s in ('base','star'))
            assert abs(float(r['pred_limit_E'])-float(r['quad_limit_E']))<5e-15
            if int(r['k'])==504:
                assert [round(float(r[name]),5) for name in ('R2_delta_Z','R2_delta_E','pred_limit_Z','pred_limit_E')]==[-.22643,-2.11752,-.23173,-2.17819]
        for k,g in groupby(sorted(data,key=lambda r:int(r['k'])),key=lambda r:int(r['k'])):
            R=list(g);assert len(R)==3
            for which in ('R2_delta_Z','R2_delta_E'):
                v=[float(r[which]) for r in R];assert max(v)-min(v)<1.06e-10
    if dataset=='altobs':
        for z in (-1,0,1):
            R=sorted([r for r in data if float(r['z'])==z],key=lambda r:int(r['k']))
            assert [int(r['peak']) for r in R]==[3,4,4,4,5,6,7]
            for code in ('invpeak2','onepeak2'):
                assert [int(r[code]) for r in R]==[3,3,4,4,5,6,7]
print('PASS: paired outcomes, Table 2, endpoint and noise checks, FFT, four scan ranges, separation and peak shifts.')
import math
runs=get('prefix/prefix.csv')
assert len(runs)==15
for k in [16,32,64,128,256]:
    grid=[r for r in runs if int(r['k'])==k]
    assert [int(r['panels']) for r in grid]==[8,12,16]
    for r in grid:
        assert int(r['observed'])==k*k and int(r['n'])==(65536 if k==16 else k*k)
        assert float(r['obs'])==float(r['obsDirect'])==0
        for law in 'AB':
            assert int(r[law+'peak'])==1 and float(r[law+'margin'])>.0357
            assert float(r[law+'direct'])<9.8e-15 and float(r[law+'clearance'])>.106
        for q,truth in zip('ZE',[-.0084746653811162,-.00283313872532150]):
            signed=(.5*k*math.log(2))**2*(float(r['B'+q])-float(r['A'+q]))
            assert abs(float(r['gap'+q])-signed)<1e-14 and abs(float(r['limit'+q])-truth)<1e-15
            if k==256: assert .93<signed/truth<.935
    for col,tol in zip(('gapZ','gapE'),(1.7e-11,4.6e-11)):
        V=[float(r[col]) for r in grid];assert max(V)-min(V)<tol
assert len(get('multinoise/results.csv'))==144
print('PASS: growing record, scan ranges, two gaps, peak margins, numerical spreads and sensitivity case count.')

checks=get('growtest/checks.csv')
fits=get('growtest/results.csv')
targets=get('growtest/targets.csv')
trans=get('growtest/transfer.csv')
assert (len(checks),len(fits),len(targets),len(trans))==(7,119,21,140)
assert sum(int(r['direct_paths']) for r in checks)==32
assert sum(int(r['refined_paths']) for r in checks)==70
for name,limit in [('max_direct_gap',1.56e-15),('max_b_refined_gap',1.43e-16),('max_fit_over_eps',1.26e-8)]:
    assert max(float(r[name]) for r in checks)<limit
methods=['second_ratio','second_update','second_invert','last_only','extrapolate','known_c1']
for j in range(6,19,2):
    def at(data):return [r for r in data if int(r['j'])==j]
    r,=at(checks)
    M=2**j;k=math.isqrt(M);L=2*math.log(M)
    assert (int(r['M']),int(r['k']))==(M,k) and float(r['maxB'])<math.exp(-2)
    assert abs(float(r['epsM'])/float(r['epsk'])-math.sqrt(M/k))<1.e-13
    for row in at(fits):
        eps=float(r['epsM' if row['method']=='known_c1' else 'epsk'])
        assert math.isclose(eps,float(row['epsilon']),rel_tol=1.e-12)
        assert abs(L*L*abs(float(row['s_hat'])-float(row['s']))-float(row['L2_error']))<1.e-11
    ref=at(targets)
    assert [int(q['panels']) for q in ref]==[8,12,16]
    assert all(int(q['n'])==(M*M if j<=10 else M) and int(q['peak'])==1 and float(q['margin'])>0 for q in ref)
    for q,tol in [('Z',2.5e-14),('E',4.8e-14)]:
        values=[float(row[q]) for row in ref]
        assert max(values)-min(values)<tol
        for u in at(trans):
            assert abs(abs(float(u[q+'_pred'])-values[-1])-float(u[q+'_error']))<2e-15
    for m in methods:
        samples=[x for x in at(trans) if x['method']==m]
        signs={tuple(int(u[t]) for t in ('sign_k','sign_M','sign_2')) for u in samples}
        expect={(0,0,0)}
        if m=='extrapolate':expect.update((s,t,0) for s in [-1,1] for t in [-1,1])
        elif m.startswith('second'):expect.update((0,0,s) for s in [-1,1])
        else:expect.update((0,s,0) for s in [-1,1])
        assert signs==expect and len(samples)==len(signs)
        if j==18:
            corner=[r for r in samples if any(int(r[t]) for t in ('sign_k','sign_M','sign_2'))]
            E=tuple(round(max(float(t[col+'_error']) for t in corner),5) for col in 'ZE')
            assert E==[(.00223,.00855),(.00084,.00220),(.00080,.00242),(.00521,.02269),(.00056,.00456),(.00058,.00079)][methods.index(m)],(m,E)
print('PASS: noise radii, signs, 119 estimates, 21 reference runs, scan ranges and 140 paired target predictions.')

# Figures 3-4 and Table 4. Reuse controls but count each paired prediction once.
one=get('growtest/single_predictions.csv')
late=get('growtest/explicit.csv')
assert len(one)==len(late)==56 and len(one)+len(late)+len(trans)==252
assert len(get('growtest/single_fits.csv'))==63
for dataset,key,expected in [(one,'extrapolate',(.000278,.003240)),
                             (one,'known_c1',(.005043,.021878)),
                             (late,'explicit_extrapolate',(.000521,.004378)),
                             (late,'explicit_known',(.000577,.000781)),
                             (trans,'extrapolate',(.000558,.004556)),
                             (trans,'known_c1',(.000578,.000788))]:
    for j in range(6,19,2):
        selected=[r for r in dataset if int(r['j'])==j and r['method']==key]
        signs={(int(t['sign_k']),int(t['sign_M'])) for t in selected}
        pairs={(s,t) for s in ([-1,1] if 'extrapolate' in key else [0]) for t in [-1,1]}
        assert len(selected)==len(signs) and signs==pairs|{(0,0)}
        nonzero=[r for r in selected if (int(r['sign_k']),int(r['sign_M'])) in pairs]
        if j==18:
            reported=tuple(round(max(float(t[c+'_error']) for t in nonzero),6) for c in 'ZE')
            assert reported==expected,(key,reported)
aligned=get('growtest/alignment.csv')
assert len(aligned)==6
for k in (36,72,144):
    lim,exact=[[r for r in aligned if int(r['k'])==k and r['design']==name][0]
        for name in ('limit','aligned')]
    assert abs(float(exact['gap']))<1.e-55 and float(lim['gap'])>0
    for r in (lim,exact):
        views=[float(r['Z'+str(j)]) for j in (20,28,36)]
        gap=max(views)-min(views)
        assert gap==float(r['spread']) and gap<2.5e-15
        assert abs((k*math.log(2))**2*abs(float(r['prediction'])-views[-1])-float(r['L2dev']))<1.e-11
        assert float(r['L2noisy'])>=float(r['L2dev'])
    assert float(lim['b1'])==float(exact['b1']) and float(lim['rho_hat'])==float(exact['rho_hat'])
    assert [round(float(t['L2noisy']),6) for t in (lim,exact)]=={
        36:[.031875,.006284],72:[.032313,.001303],144:[.038335,.000444]}[k]
print('PASS: 252 paired predictions on shared data, 63 single-trial fits and 18 continuous evaluations for six time designs.')
