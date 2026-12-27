"""Post-run comparison with ../data. Requires experiment.py outputs."""
from pathlib import Path
import csv
import numpy as np
from mpmath import mp
mp.dps=70
D=Path(__file__).absolute().parent
L=np.longdouble

def get(path):
    with path.open() as f: return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def rebuild(p):
    """d_j(m) via a_j * forward differences, using the two unit forcing sequences."""
    alpha=mp.mpf(p)/10; G=mp.gamma(2-alpha); A=mp.gamma(1+alpha)
    P=G*A; d=2**alpha-P; k=2-2**(1-alpha); chi=(d-k)/(1+d)
    H=1/(1+alpha)-mp.mpf('.5')+alpha*(2-alpha)/12
    J=int(mp.ceil(max(2,2**(2+alpha)*alpha*H/chi,(4*alpha/chi)**(1/(2-2*alpha)))))
    a=L(p)/10; g=L(str(G)); aa=L(str(A))
    idx=np.arange(1,J+1,dtype=L)
    weights=idx**(1-a)*np.expm1((1-a)*np.log1p(1/idx))
    diff=np.zeros((J,2),dtype=L)
    diff[0,0]=g
    for j in range(1,J):
        diff[j]=[0,g]-weights[:j]@diff[j-1::-1]
    x,y=diff.cumsum(axis=0).T
    c=idx**a/aa-y
    tab=get(D.parent/'data'/f'coeff{p}.csv')
    assert len(tab)==J and all(int(r['n'])==i+1 for i,r in enumerate(tab))
    e0=max(abs(np.array([r['intercept'] for r in tab],dtype=L)-x))
    e1=max(abs(np.array([r['negative_slope'] for r in tab],dtype=L)-c))
    assert min(c)>0 and min(x)>0 and max(e0,e1)<1e-9
    return x,c,dict(alpha=float(alpha),J=J,max_intercept_absdiff=float(e0),max_slope_absdiff=float(e1))

if __name__=='__main__':
    rows=get(D.parent/'data'/'paired.csv')+get(D.parent/'data'/'extended.csv')+get(D.parent/'data'/'matched_short.csv')
    corrections={p:rebuild(p) for p in [5,7]}
    stats=[]
    for p,(x,c,rec) in corrections.items():
        checks=[];invalid=0
        for r in rows:
            if round(float(r['alpha'])*10)!=p:continue
            for m,j,f in [('M','jhat','Ehat'),('mh','jtheory','Etheory'),('MZ','jZ','EfromZ')]:
                if not r[m]:
                    assert m=='MZ' and r['inverse_valid']=='0' and not r[j] and not r[f]
                    invalid+=1;continue
                comp=abs(x-L(r[m])*c); i=int(np.argmax(comp))
                assert int(r[j])==i+1
                checks.append(float(abs(L(r[f])-comp[i])))
        assert max(checks)<1e-10
        stats.append(dict(**rec,N_F=len(checks),max_F_absdiff=max(checks),inverse_undefined=invalid))
    write(D/'coefficient_check.csv',stats)
    ll={(r['law'],int(r['k']),int(r['z'])):r for r in get(D/'long.csv')}
    diag=[]
    for r in rows:
        if r['group']!='diagonal':continue
        q=ll.pop((r['law'],int(r['k']),int(r['z'])))
        gap=abs(float(r['M'])-float(q['M']))
        assert gap<2e-13 and r['inverse_valid']==q['inverse_valid']
        z1=float(q['Z']); z2=float(r['Z'])
        a,c,_=corrections[5]; U=float(r['Enorm'])
        field=''
        if q['MZ']:
            direct=max(abs(a-L(q['MZ'])*c))
            field=float(direct)
        diag.append(dict(tag=r['tag'],M_absdiff=gap,Z_discrete=z1,Z_continuous=z2,
                         Z_absdiff=abs(z1-z2),Z_rel_cont=abs(z1-z2)/z2,Enorm=U,
                         Ehat=r['Ehat'],EfromZ_cont=r['EfromZ'],EfromZ_disc=field,
                         EfromZ_disc_rel=abs(U-field)/U if field!='' else '',inverse_valid=q['inverse_valid']))
    assert len(diag)==30 and not ll
    write(D/'diagonal_check.csv',diag)
    print(stats)
