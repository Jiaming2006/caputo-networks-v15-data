"""Read-only checks for the entire result package. Python standard library only."""
import math,csv,hashlib,sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
if not __debug__:raise RuntimeError('Do not disable checks.')
R=Path(__file__).resolve().parent
def read(path):
    with (R/(path+'.csv')).open(newline='') as f:
        x=list(csv.DictReader(f))
    assert x and all(None not in q and None not in q.values() for q in x),path
    return x
def eq(x,y,atol=2e-12):
    assert math.isclose(float(x),float(y),rel_tol=2e-11,abs_tol=atol),(x,y)
def group(data,key='tag'):
    d=defaultdict(list)
    for r in data:d[r[key]].append(r)
    return d
def finite(x):
    return all(math.isfinite(float(s)) for s in x)
def cov():
    b=list(product('ABC',range(6,21,2)))+list(product('D',(8,12,16,20)))
    for l,k in b:
        for z in (-1,0,1):yield 'main',l,k,z,1,1
    for l,k,z in product('ABCD',[22,24],(-1,0,1)):yield 'extended',l,k,z,1,1
    for l,c,i in product('ABC',[.25,1,4],range(-4,5)):yield 'window',l,16,i/4,c,1
    for l,k,z in product('AB',range(4,9),(-1,0,1)):yield 'diagonal',l,k,z,1,1
    for l,t,n,z in product('ABC',[36,84,180],[12,20],(-1,0,1)):yield 'tiny',l,t+n,z,1,2.**(-t)
    for k,z in product(range(58,73,2),(-1,0,1)):yield 'peak','B',k,z,1,2.**(-52)
    for l,k,z in product('CD',range(4,9),(-1,0,1)):yield 'match',l,k,z,1,1
    for l,c,j in product('ABCD',(.25,1,4),range(-4,5)):
        if c==1 and abs(j) in (0,4):continue
        yield 'scan',l,6,j/4,c,1
def key(r):return (r['group'],r['law'],int(r['k']),float(r['z']),float(r['c']),float(r['Tf']))
data=read('data/paired')+read('data/extended')+read('data/matched_short')
allnodes=group(read('data/nodes')+read('data/extended_nodes')+read('data/matched_nodes'))
allblocks=group(read('data/blocks')+read('data/extended_blocks')+read('data/matched_blocks'))
assert Counter(map(key,data))==Counter(cov()) and len(data)==len({x['tag'] for x in data})==423
assert set(allnodes)==set(allblocks)=={x['tag'] for x in data}
unique=read('data/unique_cases');assert len(unique)==393
assert set(key(x)[1:] for x in unique)==set(key(x)[1:] for x in data)
assert sum(int(x['N']) for x in unique)==304939776
assert len(read('data/orders'))==108 and len(read('data/fixed_summary'))==36
assert len(read("data/elimination"))==393
assert sum(int(x['rounded']) for x in data)==12
assert sum(1 for x in data if x['inverse_valid']=='0')==1
for r in data:
    g,l,k,z,c,tf=key(r);tag=r['tag']
    h=2.**-k;N=int(tf/h);a=.7 if l=='D' else .5
    for t in r:
        if t in ['group','law','tag']:continue
        if r[t]=='':
            assert r['inverse_valid']=='0' and t in ['MZ','EfromZ','jZ','EfromZ_rel']
        else:assert math.isfinite(float(r[t]))
    val=lambda s:float(r[s])
    C=.3/math.gamma(1-a);K=1.875
    assert N==int(r['N']) and val('T')==c/h**2 and h==val('h') and a==val('alpha')
    eq(val('one_minus_lambda'),z*(c/h**2)**(-a/2),0)
    eq(val('Z'),(c/h**2)**(a/2)*(.5*val('atT_I1')+val('atT_I2')))
    eq(val('M'),val('b2')/val('b1')-2+2**(1-a))
    eq(K*val('Zhat')**2+z*val('Zhat'),C*val('M')**2)
    eq(val('radicand'),(K*val('Z')**2+z*val('Z'))/C)
    assert int(r['inverse_valid'])==(val('radicand')>0)
    if int(r['inverse_valid']):eq(val('MZ')**2,val('radicand'))
    else:assert tag=='diagonal_B_4_-1_1_0'
    E=val('Enorm');eq(val('E'),E*.4*h**a,0)
    for x in ['Zhat','Ehat','Ztheory','Etheory','EfromZ']:
        if r[x]:eq(val(x+'_rel'),abs(1-val(x)/(E if x[0]=='E' else val('Z'))))
    assert 0<val('qmin')<val('qmax')<1 and val('b1')>0 and val('M')>0
    assert min(val('disc_min'),val('ref_min'))>=-1e-12 and max(val('disc_maxB'),val('ref_maxB'))<=1.4
    assert 1<=val('nstar')==val('nstar_coarse')<=N and val('gap_separation')>100
    assert val('Zgap')<1e-8 and val('ref_max_delta')<1e-8 and val('disc_max_delta')<1e-9 and val('refine_peak_delta')<1e-8
    nodes=allnodes[tag];blocks=allblocks[tag]
    n0=1
    for s in blocks:
        assert int(s['first'])==n0<=int(s['nstar'])<=int(s['last'])<=N
        n0=int(s['last'])+1
        assert 0<=float(s['min'])<=float(s['at_last'])<=float(s['max'])
    assert n0==N+1 and len(blocks)==math.ceil(N/65536)
    mx=max(blocks,key=lambda v:float(v['max']))
    eq(mx['max'],E);eq(mx['nstar'],r['nstar'])
    ids=[int(q['n']) for q in nodes]
    assert ids==sorted(set([*range(1,9),*(2**j for j in range(int(math.log2(N))+1)),int(r['nstar'])]))
    for v in nodes:
        n=int(v['n']);components=('I1','I2','R1','R2','B1','B2')
        e=[(float(v['disc_'+t])-float(v['ref_'+t]))/.4 for t in components]
        e+=[-e[0]-e[2],-e[1]-e[3]]
        for t,y in zip(components+('S1','S2'),e):eq(v['signed_e_'+t],y,2e-9)
        eq(max(map(abs,e)),v['Enorm'],2e-9)
        if n<=4:eq(r['E'+str(n)],v['Enorm'])
        if n<=2:eq(r['b'+str(n)],h**a*.5*(float(v['disc_B1'])+float(v['disc_B2'])),0)
    if g=='peak':assert int(r['nstar'])==(2 if k<64 else 3)
print("Paired designs, domains, checkpoints, block coverage and normalized errors passed.")
rr=read('disc/rounding')
assert len(rr)==12 and all(0<abs(float(x['M_minus_central']))<1e-56 for x in rr)
assert sum(int(r['N_F']) for r in read('disc/coefficient_check'))==1268
assert len(read('disc/diagonal_check'))==30
assert len(read('data/extremes'))==90 and max(float(r['abs_delta']) for r in read('data/extremes'))<1e-9
off=read('data/offgrid');assert len(off)==576
assert max(float(v['abs_defect_48']) for v in off if v['panels_per_octave']=='8')<1e-9
for k,n in [(20,504),(24,144)]:
    z=read('alternative/compare'+('24' if k==24 else ''));assert len(z)==n
    z=[r for r in z if int(r['level'])==96];assert len(z)==72
    assert max(float(r['Z_abs_delta']) for r in z if r['Z_abs_delta'])<1e-9
    assert max(float(r['E_abs_delta']) for r in z if r['E_abs_delta'])<1e-7
    assert max(float(r['max_abs_delta']) for r in z if int(r['j'])==2**k)<1e-8
sm=read('alternative/small_compare')
assert len(sm)==234 and all(r['peak_Radau']==r['peak_alt'] and float(r['max_diff_err'])<1e-7 for r in sm if r['level']=='64')
assert len(read('alternative/scaled_mono'))==504
sn=group(read('data/single_nodes'),'j')
assert len(read('data/single'))==9 and len(sn)==9
for row in read('data/single'):
    nodes=sn[str(float(row['j']))];assert len(nodes)==int(row['N'])
    mx=max(nodes,key=lambda v:float(v['Enorm']))
    eq(mx['Enorm'],row['Enorm']);eq(mx['n'],row['nstar'])
    assert int(row['nstar'])==(2 if int(row['j'])<6 else 3)
assert len(read('early/records'))==88
assert len(read('legacy/comparison'))==13 and sum(int(q['rows']) for q in read('legacy/comparison'))==1412
assert len(read('legacy/manufactured_nodes'))==32736
ma=read('legacy/manufactured')
assert len(ma)==10 and abs(float(ma[-1]['observed_order'])-.5)<.01
can=read('legacy/cancellation_reliable')
assert len(can)==21 and all(float(i['D1_high_precision'])<0 for i in can)
prev=read('data/reported_comparison')
assert len(prev)==359
assert {r['case'] for r in prev if r['agrees']=='0'}=={'tiny_C_56_0_1_36','tiny_C_192_0_1_180'}
print("Continuous references, auxiliary grids, cross-implementation checks and identified corrections passed.")
from join_matched import run as verify_matched
verify_matched()
cond=read("data/conditioning")
assert len(cond)==549 and sum(r["MZ"]=="" for r in cond)==2
assert len(read("data/stress_nodes"))==112
stress=read("data/stress");assert len(stress)==3
assert all(max(float(r[k]) for k in ("Z_disc_delta","Z_cont_delta","U_diff_max","scaled_mass_defect","E_delta"))<1e-8 for r in stress)
assert float(stress[0]["radicand"])<0 and 3.46<float(stress[-1]["relative_deviation"])<3.47
if '--hash' in sys.argv:
    records=(R/'SHA256SUMS').read_text().splitlines()
    for line in records:
        expected,filename=line.split('  ',1)
        assert hashlib.sha256((R/filename).read_bytes()).hexdigest()==expected,filename
    print(len(records),"archived file hashes verified.")
