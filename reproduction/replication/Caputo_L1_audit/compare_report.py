"""Checks against values displayed in the prior chat, after the new simulation has run.
No reference to these rounded targets occurs in either solver.
"""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent/'data'
def load(s):
    with open(s,newline='') as f:return list(csv.DictReader(f))
P=load(D/'paired.csv');S=load(D/'single.csv')
ll=load(D.parent/'disc'/'long.csv')
report=[]
def test(tag,key,v,old):
    d=len(old.partition('.')[2]); tol=.5*10**-d
    report.append([tag,key,old,v,v-float(old),tol,int(abs(v-float(old))<=tol+2e-13)])
def row(g,l,k,z=0,c=1):
    vv=[r for r in P if r['group']==g and r['law']==l and int(r['k'])==k and float(r['z'])==z and float(r['c'])==c]
    assert len(vv)==1
    return vv[0]
def vals(r,keys,old):
    assert len(keys.split())==len(old.split())
    for key,v in zip(keys.split(),old.split()):
        test(r.get('tag',r.get('j')),key,float(r[key])*(100 if key.endswith('_rel') else 1),v)
def max3(g,l,k,keys,s):
    for key,v in zip(keys.split(),s.split(),strict=True):
        test(f'{g}_{l}_{k}_max',key,100*max(float(row(g,l,k,z)[key]) for z in [-1,0,1]),v)
for line in '''6 0.967359 1.144537 0.264578 0.205321 22.40
8 1.031279 1.154884 0.314691 0.277446 11.84
10 1.070646 1.161834 0.348015 0.321868 7.51
12 1.095018 1.166824 0.369656 0.349369 5.49
14 1.110671 1.170581 0.383975 0.367031 4.41
16 1.121297 1.173511 0.393873 0.379021 3.77
18 1.128970 1.175860 0.401094 0.387679 3.34
20 1.134842 1.177786 0.406646 0.394305 3.03'''.splitlines():
    k,v=line.split(' ',1);vals(row('main','A',int(k)),'M mh Enorm Ehat Ehat_rel',v)
for line in '''6 0.947243 0.241111 0.182622 24.26
8 1.014405 0.293404 0.258406 11.93
12 1.098508 0.372351 0.353307 5.11
16 1.145827 0.422762 0.406700 3.80
20 1.173069 0.452681 0.437440 3.37'''.splitlines():
    k,v=line.split(' ',1);vals(row('main','C',int(k)),'M Enorm Ehat Ehat_rel',v)
for line in '''6 0.624155 0.323288 0.158449 20.67
8 0.662673 0.332867 0.160962 12.06
10 0.684156 0.338566 0.162990 7.35
12 0.695757 0.342149 0.164679 4.79
16 0.705418 0.346263 0.167318 2.71
20 0.708524 0.348586 0.169260 2.19'''.splitlines():
    k,*v=line.split()
    for z,x in zip((-1,0,1),v):vals(row('main','A',int(k),z),'Z',x)
    max3('main','A',int(k),'Zhat_rel',v[-1])
for line in '''A -1 0.708524 0.699526 1.27 0.406646 0.436940 7.45
A 0 0.348586 0.340964 2.19 0.406646 0.422933 4.01
A 1 0.169260 0.166193 1.81 0.406646 0.408897 0.55
B -1 0.626563 0.635029 1.35 0.070616 0.052148 26.15
B 0 0.247709 0.254125 2.59 0.070616 0.065849 6.75
B 1 0.100259 0.101695 1.43 0.070616 0.076073 7.73
C -1 0.718455 0.708630 1.37 0.452681 0.483429 6.79
C 0 0.361912 0.352449 2.61 0.452681 0.472981 4.48
C 1 0.179918 0.175296 2.57 0.452681 0.459143 1.43'''.splitlines():
    l,z,v=line.split(' ',2);vals(row('main',l,20,int(z)),'Z Zhat Zhat_rel Enorm EfromZ EfromZ_rel',v)
for l,s in zip('ABC',['2.19 11.42 20.21','2.59 17.04 34.71','2.61 14.38 24.93']):
    max3('main',l,20,'Zhat_rel Zlinear_rel Zplain_rel',s)
for line in '''A -1 1.033843 0.662673 0.676050 0.315322 0.280340
A 0 1.031279 0.332867 0.309848 0.314691 0.277446
A 1 1.028711 0.160962 0.141548 0.314072 0.274549
B -1 0.866247 0.598056 0.639290 0.109050 0.095499
B 0 0.864185 0.254401 0.259645 0.109009 0.094036
B 1 0.862121 0.108589 0.105092 0.108975 0.092572'''.splitlines():
    l,z,v=line.split(' ',2);r=row('diagonal',l,8,int(z)).copy()
    r['Z']=next(b['Z'] for b in ll if b['law']==l and b['k']=='8' and b['z']==z)
    vals(r,'M Z Zhat Enorm Ehat',v)
for line in '''20 2.187 2.590 2.615 3.03 14.71 3.37 7.45 26.15 6.79
48 1.071 1.253 1.233 1.44 9.76 1.60 3.78 12.00 6.21
56 0.938 1.090 0.933 1.26 8.83 1.21 3.28 10.01 5.44
96 0.579 0.659 0.249 0.77 5.77 0.26 1.98 6.08 2.20
104 0.537 0.611 0.194 0.71 5.40 0.20 1.84 5.69 1.74
192 0.301 0.338 0.204 0.40 3.17 0.14 1.02 3.35 0.36
200 0.290 0.325 0.216 0.38 3.06 0.14 0.98 3.23 0.38'''.splitlines():
    k,*v=line.split()
    for i,l in enumerate('ABC'):max3('main' if k=='20' else 'tiny',l,int(k),'Zhat_rel Ehat_rel EfromZ_rel',' '.join(v[i::3]))
for r,s in zip(S,['0.020733 0.040781 0.039105 2','0.015192 0.039121 0.038664 2','0.012233 0.038585 0.038860 3','0.010386 0.038402 0.039162 3','0.00908590 0.03944017','0.00234761 0.04111758','0.00059273 0.04155481','0.00014856 0.04166471','0.00003716 0.04169222'],strict=True):
    vals(r,'E1 E2 E3 nstar' if int(r['j'])<=7 else 'E1 E3',s)
for k,s in zip(range(58,73,2),['0.024397 0.051260 0.050939 2','0.023669 0.050864 0.050657 2','0.022983 0.050490 0.050391 2','0.022336 0.050138 0.050140 3','0.021725 0.049805 0.049903 3','0.021146 0.049491 0.049680 3','0.020597 0.049193 0.049468 3','0.020076 0.048910 0.049268 3'],strict=True):
    vals(row('peak','B',k),'E1 E2 E3 nstar',s)
for line in '''12 1.098508 0.341853 0.330047 0.372351 0.353307
20 1.173069 0.361912 0.352449 0.452681 0.437440
48 1.156227 0.351724 0.347389 0.425220 0.418436
56 1.133296 0.343707 0.340499 0.397376 0.392560
96 1.051391 0.316584 0.315891 0.300931 0.300140
104 1.043025 0.313899 0.313377 0.291284 0.290701
192 1.047160 0.314783 0.314620 0.295777 0.295367
200 1.052056 0.316260 0.316090 0.301318 0.300891'''.splitlines():
    k,v=line.split(' ',1);vals(row('main' if int(k)<=20 else 'tiny','C',int(k)),'M Z Zhat Enorm Ehat',v)
for k,v in zip((8,12,16,20),['4.843 9.442 41.425','0.794 1.596 7.442','0.126 0.237 1.179','0.0198 0.0355 0.180']):max3('main','D',k,'Zhat_rel Ehat_rel EfromZ_rel',v)
for l,v in zip('ABC',['2.62 2.89 3.15','2.72 2.95 3.20','2.78 3.66 4.44']):
    for c,est in zip((.25,1,4),v.split()):test(f'window_{l}_{c}','Zhat_rel',max(float(row('window',l,16,i/4,c)['Zhat_rel']) for i in range(-4,5))*100,est)
with (D/'reported_comparison.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['case','metric','previous_display','recalculated','difference','half_last_digit','agrees']);writer.writerows(report)
print('Number of display checks:',len(report))
for r in report:
    if not r[-1]:print('DIFF',r)
