"""Compare the independent endpoint product integrators against the nominal Radau solution."""
from pathlib import Path
from functools import lru_cache
import csv
import math
import sys
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from reference import Curve
from disc.short import simulate

@lru_cache(None)
def curve(law,k,z):
    args=dict(m=8,d=6,depth=110)
    if law=='U':
        stop=10**(k-3) if k<=7 else 8
        return Curve('S',0,stop,-k*math.log(10),**args),None,None
    a=.7 if law=='D' else .5
    loss=z*2**(-k*a)
    return (Curve(law,loss,2**k,-k*math.log(2),**args),
            Curve(law,loss,2.**(2*k),**args),simulate(law,k,z,1,4,.22))

@lru_cache(None)
def mono8():
    with (folder.parent/'legacy'/'single8.csv').open() as f:
        return {(int(row['j']),int(row['n'])):np.array([float(row[a]) for a in 'SIRB']) for row in csv.DictReader(f)}

def ref(law,k,z,j):
    short,long,discrete=curve(law,k,z)
    if law=='U':
        i,r,b=short.eval(np.array(float(j)))[[0,2,4]]
        return np.array([-i-r,i,r,b]), mono8()[k,j]
    a=.7 if law=='D' else .5
    u0=np.array([.4,.1,0,0,0,0])
    d=None
    if j<=2**k:
        x=u0+2.**(-a*k)*short.eval(np.array(float(j)))
        if j<=4:
            y=u0+2.**(-a*k)*discrete[j-1]
            d=np.r_[1-y[:2]-y[2:4],y]
    else:
        x=long.eval(np.array(2.**(2*k)))
    return np.r_[1-x[:2]-x[2:4],x],d

def read(fname,mono):
    paths=[(2,fname+'.csv'),(4,fname+'4.csv')]
    if fname=='network24': paths=[(4,fname+'.csv')]
    data={}
    for deg,path in paths:
        with (folder/path).open() as fh:
            for row in csv.DictReader(fh):
                key=(row['law'],int(row['k']),int(row.get('z',0)),int(row['j']),deg)
                names=['dS','dI','dR','dB'] if mono else ['S1','S2','I1','I2','R1','R2','B1','B2']
                v=np.array([float(row[n]) for n in names])
                if not np.all(np.isfinite(v)): raise ValueError(key)
                if not mono and float(row['t'])!=math.ldexp(key[3],-key[1]): raise ValueError(key)
                bucket=data.setdefault(key,{})
                m=int(row['level'])
                if m in bucket: raise ValueError((key,m))
                bucket[m]=v
    expected=set()
    for degree,_ in paths:
        if mono:
            expected.update(('U',k,0,j,degree) for k in (4,5,6,7,8,32,128,512,2048) for j in range(1,9))
        else:
            k=24 if fname=='network24' else 20
            expected.update((law,k,z,j,degree) for law in 'ABCD' for z in (-1,0,1) for j in (1,2,3,4,2**k,2**(3*k)))
    if set(data)!=expected: raise RuntimeError((fname,set(data)^expected))
    return data

def compare(fname,output,mono):
    rows=read(fname,mono)
    fields=['law','k','z','j','degree','level','max_abs_delta','paired_mesh_delta','Z_alt','Z_Radau','Z_abs_delta',
            'E_alt','E_Radau','E_abs_delta']
    summary={}
    with (folder/output).open('w',newline='') as fh:
        writer=csv.writer(fh);writer.writerow(fields)
        for (law,k,z,j,deg),levels in sorted(rows.items()):
            required=[32,64,128] if deg==2 else ([48,96] if fname=='network24' else [12,24,48,96])
            if sorted(levels)!=required: raise RuntimeError('unexpected levels')
            r,d=ref(law,k,z,j)
            for m,u in sorted(levels.items()):
                change=max(abs(u-levels[m//2])) if m//2 in levels else ''
                diff=max(abs(u-r))
                row=[law,k,z,j,deg,m,diff,change]
                record=summary.setdefault((deg,m),[0.]*4)
                if mono or j<=4:
                    record[0]=max(record[0],diff)
                if not mono and j==2**k:
                    record[1]=max(record[1],diff)
                if not mono and j==2**(3*k):
                    a=.7 if law=='D' else .5
                    za=2**(a*k)*(.5*u[2]+u[3])
                    zr=2**(a*k)*(.5*r[2]+r[3])
                    row+=[za,zr,abs(za-zr)]
                    record[2]=max(record[2],abs(za-zr))
                else:
                    row+=['']*3
                if d is not None:
                    efactor=1 if mono else 2**(k*(.7 if law=='D' else .5))/.4
                    ea,er=(max(abs(d-v))*efactor for v in [u,r])
                    row+=[ea,er,abs(ea-er)]
                    record[3]=max(record[3],abs(ea-er))
                else:
                    row+=['']*3
                writer.writerow(row)
    print('law group',fname,'max startup, t=1, Z, normalized node error discrepancies')
    for key in sorted(summary):
        print(key,[float(x) for x in summary[key]])
    # Regression checks.  Neither tolerance is a certified error bound.
    for deg in sorted({key[0] for key in summary}):
        a=np.array([summary[k] for k in sorted(summary) if k[0]==deg])
        if not np.all(a[1:]<=a[:-1]+5e-12): raise ArithmeticError((fname,deg,a))
        tol=np.array([2e-6,0,0,2e-6]) if mono else np.array([1e-9,3e-7,5e-10,5e-6])
        if deg==4:
            tol=np.array([2e-9,0,0,2e-9]) if mono else np.array([2e-12,2e-10,2e-11,5e-9])
        if not (a[-1]<=tol).all(): raise ArithmeticError((fname,deg,a[-1],tol))

if __name__=='__main__':
    compare('network','compare.csv',False)
    compare('mono','scaled_mono.csv',True)
    compare('network24','compare24.csv',False)
