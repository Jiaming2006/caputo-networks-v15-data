"""Cross-check long endpoints via convex weights and 3x3 solves for four order laws."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'recomputed'))
from crosscheck import alternate
def read(f):
    with (d/'archived'/f).open() as t: return list(csv.DictReader(t))
R=read('checks.csv')
P=read('paired.csv')
rows=[]
for law,n in [('cycle',8192),('turn',8192),('slow',16384),('exponential',16384)]:
    if law=='exponential': p=float(P[-1]['exponential'])
    else: p=next(float(r['scaled']) for r in R if r['case']==law and int(r['N'])==n and float(r['h'])==4 and float(r['z'])==0)
    y=alternate(law,n,4.,0.)
    print(law,n,p,y,abs(y-p),flush=True)
    rows.append(dict(case=law,N=n,h=4,z=0,archive_scaled=p,convex_scaled=y,delta=abs(p-y)))
    assert abs(y-p)<1e-9
with (d/'convex.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
