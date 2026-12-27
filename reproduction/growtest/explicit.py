"""Test explicit late-mean recovery at the same rows and radii as forward fits.
Run with --write to regenerate explicit.csv and explicit_summary.csv.
A path supplied by --data identifies a growtest directory for an independent check.
The comparison evaluates the explicit formula directly, without a crossover rule.
"""
from pathlib import Path
from math import log,exp,sqrt,pi,gamma,floor
import argparse, csv, sys
from itertools import product
import mpmath as mp
if not __debug__:
    raise SystemExit("Run without -O.")
arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument('--write',action='store_true')
arg.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
opts=arg.parse_args()
here=Path(__file__).resolve().parent
data=opts.data.resolve()
sys.path.insert(0,str(data.parent/'benchmark'))
from methods import profile
def read(f):
    with (data/(f+'.csv')).open(newline='') as handle:
        return list(csv.DictReader(handle))
def save(stem,rows):
    path=here/(stem+'.csv')
    if opts.write:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open(newline='') as f:
            ref=list(csv.DictReader(f))
        assert len(ref)==len(rows)
        for p,q in zip(ref,rows):
            assert p.keys()==q.keys()
            for k,v in q.items():
                if isinstance(v,(int,str)):assert str(v)==p[k],(k,v,p[k])
                else:assert abs(float(p[k])-v)<5e-11,(k,v,p[k])
    print('Wrote' if opts.write else 'Matched',path.name,len(rows))

mp.mp.dps=60
N=76
a=.5
A=gamma(1+a)
j0=.23
c1=.16
Euler=float(mp.euler)
P=profile(a,N)
# Independent 60-digit calculation, starting from the stored decimal means.
g=mp.sqrt(mp.pi)/2
t=[mp.sqrt(j) for j in range(N+1)]
u=[x*mp.log(j) if j>0 else mp.mpf(0) for j,x in enumerate(t)]
w=[0]+[2*t[j]-t[j-1]-t[j+1] for j in range(1,N)]
dw=[0]+[u[j-1]+u[j+1]-2*u[j] for j in range(1,N)]
def high(r,known,sk,sM):
    L=-mp.log(mp.mpf(r['h']))
    B0=mp.mpf('.23')
    r1=-mp.log(B0*g*mp.exp(-L/2)/(1+g*mp.exp(-L/2)))
    eps=mp.mpf('.01')*mp.sqrt(mp.mpf(r['M' if known else 'k'])*mp.mpf(r['h']))/L**2
    def late(label,sign):
        ell=L-mp.log(int(r[label]))
        z=-mp.log(mp.mpf(r['b'+label])+sign*eps)
        return z,(z-mp.log(g/B0)-ell/2)*z/(ell-mp.euler)
    y,v=late('M',sM)
    if known:
        val=v+mp.mpf('.16')*(1/r1-1/y)
    else:
        x,b=late('k',sk)
        val=v+(b-v)*x*(y-r1)/(r1*(y-x))
    s=L*val/r1
    m=mp.exp(-s)
    K=mp.mpf('1.875')
    C=mp.mpf('.3')/mp.sqrt(mp.pi)
    D=mp.sqrt(1+4*K*C*m*m)
    Amp=(D-1)/(2*K)
    Z=Amp+s/L*C*m*m/D*(mp.digamma(.5)-4*mp.log(mp.mpf('.75')*Amp/(g*B0)))
    c=[0,g]
    v=[0,mp.mpf(0)]
    for j in range(2,N+1):
        c.append(g*m+mp.fsum(w[l]*c[j-l] for l in range(1,j)))
        v.append(mp.fsum(w[l]*v[j-l]+dw[l]*c[j-l] for l in range(1,j))
                 -g*m*(mp.digamma(1.5)+2*mp.log(c[j-1]/g)))
    err=[abs(c[j]-m*t[j]/g+s/L*(v[j]-m*t[j]/g*(mp.euler-2*mp.log(m/g**2)))) for j in range(1,N+1)]
    return float(s),float(Z),float(max(err)),1+err.index(max(err))

ref={int(r['j']):r for r in read('targets') if int(r['panels'])==16}
exact={int(r['j']):float(r['s']) for r in read('results')}
rows=[];summary=[]
gaps=[];rad=[];distance=[];weights=[];logmins=[]
for r in read('checks'):
    j=int(r['j']); M=int(r['M']); k=int(r['k']); h=float(r['h']); L=-log(h)
    assert k*k==M==2**j and h==1/M**2
    Z=float(ref[j]['Z']); E=float(ref[j]['E'])
    assert int(ref[j]['n'])==(M*M if j<=10 else M)
    r1=-log(float(r['b1']))
    s=L*(-.1+c1/r1+.04*mp.sin(r1)/r1**2)/r1
    assert abs(float(s)-exact[j])<1e-13
    for known in [True,False]:
        name='explicit_known' if known else 'explicit_extrapolate'
        eps=float(r['epsM' if known else 'epsk'])
        first=min(M,max(2,floor((eps*L**2/.01)**2/h+.5)))
        assert first==(M if known else k)
        if not known:assert min(M,floor(sqrt(first/h)))==M
        signs=[(0,0)]+([(0,-1),(0,1)] if known else list(product((-1,1),repeat=2)))
        group=[]
        for sk,sM in signs:
            def late(label,sign):
                b=float(r['b'+label])+sign*eps
                t=int(r[label])*h
                assert 0<b<1
                loc=-log(b); delta=-log(t)-Euler
                assert delta>0 and loc>0
                logmins.append(loc);rad.append(delta)
                return loc,-loc*log(A*b/(j0*t**a))/delta
            y,v=late('M',sM)
            if known:
                x=b=W=''
                yhat=v+c1*(1/r1-1/y)
            else:
                x,b=late('k',sk)
                assert r1>x>y
                distance.append(x-y)
                W=(1/r1-1/y)/(1/x-1/y)
                weights.append(W)
                yhat=v+W*(b-v)
            shat=L*yhat/r1
            args=(L,1.,1.875,.3/sqrt(pi),.75,j0,exp(-shat))
            zp,ep,index=P.predict(*args,'direct')
            zf,ef,idx2=P.predict(*args,'fft')
            qs,qz,qe,idx3=high(r,known,sk,sM)
            assert index==idx2==idx3
            gap=max(abs(zp-zf),abs(ep-ef),abs(shat-qs),abs(zp-qz),abs(ep-qe))
            assert gap<5e-13
            gaps.append(gap)
            row=dict(j=j,method=name,sign_k=sk,sign_M=sM,epsilon=eps,r_k=x,r_M=y,U_k=b,U_M=v,
                     weight_k=W,s_hat=shat,L2_error=L**2*abs(shat-exact[j]),
                     Z_pred=zp,E_pred=ep,index=index,Z_error=abs(zp-Z),E_error=abs(ep-E))
            rows.append(row)
            if sk or sM:group.append(row)
        assert len(group)==(2 if known else 4)
        summary.append(dict(j=j,method=name,**{f:max(u[f] for u in group) for f in ('L2_error','Z_error','E_error')}))
assert len(rows)==56 and len(summary)==14
print('min ell-Euler, min location, min location gap, max weight, max cross-check gap:')
print(min(rad),min(logmins),min(distance),max(weights),max(gaps))
save('explicit',rows)
save('explicit_summary',summary)
