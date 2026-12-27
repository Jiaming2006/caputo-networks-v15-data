"""Compare the numerical replays with each original tagged case. Python 3."""
import csv,sys
from pathlib import Path
from decimal import Decimal as D
folder=Path(__file__).resolve().parent
archive=folder.parent/'reproduction'/'experiment_code'
def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def keyed(p):
    data=read(p)
    d={r['tag']:r for r in data}
    assert len(data)==len(d)
    return d
for category,count,amp in (('short',194,'Z'),('matched',156,'Z_fine')):
    orig=keyed(archive/(category+'_check.csv'))
    fresh=keyed((Path(sys.argv[1])/(category+'_check.csv')) if len(sys.argv)>1 else folder/('rerun_'+category+'.csv'))
    assert len(fresh)==count and orig.keys()==fresh.keys()
    assert all(int(orig[t]['peak'])==int(fresh[t]['peak']) for t in orig)
    for key in [amp,'M','Enorm']:
        largest=max(abs(float(orig[t][key])-float(fresh[t][key])) for t in orig)
        print(category,count,key,largest);assert largest<5e-9
    if category=='matched':
        res=max(float(r[k]) for r in fresh.values() for k in ('at_one','at_half','at_T'))
        print('Maximum recomputed residual at the three checkpoints',res);assert res<5e-10

meas=keyed(archive/'continuous_metrics.csv')
tab1=[r for r in read(archive/'continuous.csv') if r['group'] in ('main','extended') and r['law'] in ('A','B') and float(r['c'])==1]
assert len(tab1)==60 and sum(int(x['N']) for x in tab1)==134217600
assert sum(int(x['nstar'])==1 for x in tab1)==42 and sum(int(x['nstar'])==2 for x in tab1)==18
err=max(abs(float(meas[x['tag']]['M_direct'])-float(x['M'])) for x in tab1)
print('Table 1 maximum change of the ratio',err);assert err<3e-15

alt=read(folder/'rerun_quartic.csv')
assert len(alt)==60 and {(a['law'],int(a['k']),int(a['z']),int(a['j'])) for a in alt}=={
 (l,k,z,j) for l in 'AB' for k in (20,24) for z in (-1,0,1) for j in (1,2,3,4,2**(3*k))}
for r in alt:
    assert abs(abs(float(r['Radau'])-float(r['quartic']))-float(r['abs_delta']))<1e-19
for is_error,tol in ((False,4.30e-13),(True,2.02e-10)):
    gap=max(float(r['abs_delta']) for r in alt if (int(r['j'])<=4)==is_error)
    print('Appendix I.1','error' if is_error else 'Z',gap);assert gap<tol

all_lags=read(folder/'c2independent.csv')
source={int(x['N']):x for x in read(folder.parent/'endpoint'/'laplace.csv')}
assert len(all_lags)==7 and {int(r['N']) for r in all_lags}=={32,128,256,512,2048,8192,16384}
gaps=[]
for a in all_lags:
    for k in ('d1_5','d1_6'):
        delta=abs(D(source[int(a['N'])]['scaled_'+k])-D(a['direct_all_lags']))
        assert delta==D(a['abs_gap_'+k]);gaps.append(delta)
print('Direct histories vs exponential quadratures',max(gaps))
assert max(gaps)<D('3.1e-14')
print('PASS')
