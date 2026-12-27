"""Cross-check the two numerical row solvers for Appendix H.4.
Run with Python 3, assertions enabled, after verifying SHA256SUMS.
Compare all candidate scores, signed errors, selection inequalities and maxima.
The cell bounds assume a root in each recorded bracket. They do not include
floating-point roundoff. Use the separate C++ replay to test the brackets.
"""
from pathlib import Path
from itertools import product,combinations
from math import log, gamma, sin, floor
from collections import Counter,defaultdict
import csv
here=Path(__file__).resolve().parent
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
dyadic=read(here/'dyadic.csv')
secant=read(here/'row_precision.csv')
archive=read(here.parent/'blind'/'trials.csv')
assert len(dyadic)==72
for m,M in ((640,1024),(704,8192)):
    L=m*log(2)
    r1=L/2-log(.23*gamma(1.5)/(1+gamma(1.5)*2**(-m/2)))
    truth=L/r1*(-.1+.16/r1+.04*sin(r1)/r1**2)
    ks=list(range(2,floor(log(L))+1))
    ids={k:int(M**(1-1/k)) for k in ks}
    assert len(ks)==5 and all(i**k<=M**(k-1)<(i+1)**k for k,i in ids.items())
    rows=[*ids.values(),M]
    assert len(set(rows))==6
    keys=list(product(rows,(-1,1)))
    R=lambda i:.5*(L-log(i))
    w={k:(1/r1-1/R(i))/(1/R(M)-1/R(i)) for k,i in ids.items()}
    amps={k:L**3/r1*(abs(1-t)+abs(t)) for k,t in w.items()}
    observed={tuple(map(int,r['signs'].split())):r for r in archive
        if int(r['p'])==m and int(r['M'])==M and float(r['A'])==32}
    assert len(observed)==64
    it=defaultdict(list)
    for r in secant:
        if int(r['m'])!=m:continue
        key=int(r['row']),int(r['sign'])
        it[key].append(r)
        assert int(r['iteration'])==len(it[key])
        assert abs(float(r['target'])-float(r['y'])-key[-1]*32*M**.375/L**2)<1.e-13
    assert set(it)==set(keys)
    root={uv:float(it[uv][-1]['a']) for uv in keys}
    assert all(abs(float(it[t][-1]['residual']))<1e-14 for t in keys)
    sets={'secant':root}
    for n in (19,27,37):
        fit={}
        for rec in dyadic:
            if int(rec['m'])!=m or int(rec['halvings'])!=n:continue
            t=int(rec['row']),int(rec['sign'])
            lo,hi,mid=[float(rec[k]) for k in ['lo','hi','midpoint']]
            assert hi-lo==2**(1-n) and mid==(lo+hi)/2
            assert lo<root[t]<hi
            fit[t]=mid
        assert set(fit)==set(keys)
        sets[n]=fit
    cells=read(here.parent/'reference_cells'/'precision.csv')
    assert [(int(row['m']),int(row['M']),int(row['halvings'])) for row in cells]==[(640,1024,19),(640,1024,37),(704,8192,19),(704,8192,37)]
    printed=[(row['fixed'],row['supplied'],row['adaptive']) for row in cells]
    assert len(printed)==4
    print('m, M, rows',m,M,rows)
    all_es={}; all_sel={}
    for rule,fit in sets.items():
        outcomes={}; sel={}; margins=[]
        for signs in product((-1,1),repeat=6):
            a={j:fit[j,b] for j,b in zip(rows,signs)}
            s={k:L/r1*(a[i]+w[k]*(a[M]-a[i])) for k,i in ids.items()}
            E={k:L**2*(s[k]-truth) for k in ks}
            idx=min(k for k in ks if all(abs(E[k]-E[j])<=j**4 for j in ks if j>k))
            if rule==19:
                ref=observed[signs]
                assert tuple(map(int,ref['rows'].split()))==tuple(rows)
                assert max(abs(s[k]-float(ref['s'+str(k)])) for k in ks)<1e-12
                assert int(ref['K'])==idx
            for k,j in combinations(ks,2):
                margins.append(abs(abs(E[k]-E[j])-j**4))
            if rule!='secant':
                for k in ks:
                    assert abs(E[k]-all_es['secant'][signs][k])<=amps[k]*2**(-rule)+1e-8
            E[0]=E[idx]
            outcomes[signs]=E
            sel[signs]=idx
        all_es[rule]=outcomes;all_sel[rule]=sel
        assert sel==all_sel['secant']
        nums=[]
        for k in (2,4,0):
            peak=max(outcomes,key=lambda pat:abs(outcomes[pat][k]))
            nums.append(abs(outcomes[peak][k]))
            if k:
                assert (peak[k-2],peak[-1])==(1,-1) and outcomes[peak][k]<0
                assert sorted(Counter(e[k] for e in outcomes.values()).values())==[16]*4
        if rule in (19,37,'secant'):
            pos=2*int(m==704)+int(rule!=19)
            assert tuple(format(x,'.2f') for x in nums)==printed[pos]
        pair_bound=max(amps[k]+amps[j] for k,j in combinations(ks,2))*2**(-37)
        if rule==37:
            assert min(margins)>pair_bound
            print('37-step smallest decision margin and largest pair bound',min(margins),pair_bound)
        print(rule,'maxima',' '.join('%.9f'%x for x in nums),'selection',sorted(Counter(sel.values()).items()))
    # Isolate the effect of stopping at the sixth secant step on the final
    # response. All four corners per pair, with the signed error propagated
    # before taking absolute values and maxima. At M=1024 retain the root.
    for k in (2,4):
        gain=L**3/r1*w[k]; i=ids[k]
        vals=[]
        for si,b in product((-1,1),repeat=2):
            ai=root[i,si]; aj=root[M,b]
            early=float(it[M,b][5]['a']) if M>2000 else aj
            e=lambda x:L**2*((ai+w[k]*(x-ai))*L/r1-truth)
            assert abs(e(early)-e(aj)-gain*(early-aj))<1e-8
            vals.append((abs(e(early)),(si,b),abs(e(aj))))
        cap,pair,ref=max(vals)
        assert pair==(1,-1)
        assert round(cap,2)=={(640,2):788.10,(640,4):782.50,(704,2):896.48,(704,4):682.41}[m,k]
        assert round(ref,2)=={(640,2):788.10,(640,4):782.50,(704,2):895.77,(704,4):680.56}[m,k]
        print('k, gain, capped, change in maximum, 19-step bound',k,gain,cap,cap-ref,amps[k]*2**-19)
print('PASS')
