"""High-precision check of the location expansion for unspecified c_1.
Use python3 -B unknown.py. Pass --write to regenerate unknown.csv.
"""
from pathlib import Path
import csv
import argparse
import math
import mpmath as mp

def checks():
    mp.mp.dps=80
    a,p,c,bv,K,j0=map(mp.mpf,('.5','.25','-.10','.75','1.875','.23'))
    C0=mp.mpf('.3')/mp.sqrt(mp.pi)
    m=mp.exp(-c/a)
    eta=m/(m+2-mp.sqrt(2))
    zs=-2*mp.sqrt(K*C0)*m*(1-eta)/mp.sqrt(eta*(2-eta))
    rows=[]
    for k in (32,64,128,256,512,1024,2048):
        h=mp.mpf(2)**-k
        R=a*k*mp.log(2)
        D=mp.gamma(2-a)*h**a
        b1=D*j0/(1+D)
        r1=-mp.log(b1)
        rate=mp.mpf(5)/26
        den=1+D+D*rate*(1+D/(1+D))
        j1=(j0+mp.mpf('1.1')*D*rate)/den
        def r2(d):
            q=a+(c+d/r1)/r1
            dn=mp.gamma(2-q)*h**q
            return -mp.log(((2-2**(1-q))*b1+dn*j1)/(1+dn))
        r0=r2(0)
        for design,z in [('cancel',zs),('inverse',zs+1/R),('sqrt',zs+1/mp.sqrt(R)),('positive',mp.mpf(1))]:
            rad=mp.sqrt(z*z+4*K*C0*m*m)
            A=(rad-z)/(2*K)
            B2=(1+z/rad-eta)/a
            def root(x,logT,d,r):
                u=(c+d/r)/r
                return K*x*x+z*x-C0*mp.gamma(1-a)*mp.exp(-u*logT)/mp.gamma(1-a-u)
            def logtime(x):
                return (r0+mp.log(bv*x))/p
            x=mp.findroot(lambda y:root(y,logtime(y),0,r0),A)
            logT=logtime(x)
            for d in map(mp.mpf, ('-.16','.16')):
                location=lambda y:p*logT-mp.log(bv*y)
                y=mp.findroot(lambda y:root(y,logT,d,location(y)),x)
                gap=location(y)-r2(d)
                resid=R*R*(gap-d*B2/R)
                assert abs(root(y,logT,d,location(y)))<mp.mpf('1e-64')
                assert abs(location(x)-r0)<mp.mpf('1e-64')
                trigger=R*abs(B2)
                rows.append(dict(k=k,design=design,z=float(z),d=float(d),R=float(R),
                                 Th2=float(mp.exp(logT+2*mp.log(h))),
                                 trigger=float(trigger),R2_gap=float(gap*R*R),
                                 R2_residual=float(resid)))
    print('Max scaled location residual',max(abs(r['R2_residual']) for r in rows))
    assert max(abs(r['R2_residual']) for r in rows)<.488
    return rows
def verify():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    path=Path(__file__).with_suffix('.csv')
    rows=checks()
    if args.write:
        with path.open('w',newline='') as out:
            wr=csv.DictWriter(out,fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    with path.open(newline='') as f:
        ref=list(csv.DictReader(f))
    assert len(ref)==len(rows)
    for x,y in zip(ref,rows):
        for key,v in y.items():
            if isinstance(v,str): assert v==x[key]
            else: assert math.isclose(float(x[key]),float(v),rel_tol=5e-12,abs_tol=2e-13)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    verify()
