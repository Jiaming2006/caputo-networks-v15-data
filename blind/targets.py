"""Window z=1. Direct independent L1 inputs and archived high resolution references.
The two targets are computed from a selected s without using the noise radius."""
import math, tempfile, itertools, csv, functools
import numpy as np
import pandas as pd
import run
from pathlib import Path
from scipy.special import digamma
root=Path(__file__).resolve().parent
G=math.gamma(1.5)
J=76
n=np.arange(1,J+1)
K=-np.diff(np.sqrt(np.arange(J+1)),n=2)
D=np.diff(np.sqrt(np.arange(J+1))*np.log(np.maximum(1,np.arange(J+1))),n=2)
def profile(s,L):
    m=math.exp(-s)
    c=np.zeros(J); t=np.zeros(J); c[0]=G
    for i in range(1,J):
        c[i]=G*m+K[:i]@c[:i][::-1]
        t[i]=K[:i]@t[:i][::-1]+D[:i]@c[:i][::-1]-G*m*(digamma(1.5)+2*math.log(c[i-1]/G))
    E=abs(c-m*np.sqrt(n)/G+s/L*(t-m*np.sqrt(n)/G*(np.euler_gamma-2*math.log(m/G**2))))
    C=.3/math.sqrt(math.pi)
    A=(math.sqrt(1+4*1.875*C*m*m)-1)/3.75
    Z=A+s/L*C*m*m/(3.75*A+1)*(digamma(.5)-4*math.log(.75*A/(G*.23)))
    return Z,max(E),1+int(E.argmax())
refs=pd.read_csv(root.parent/"reproduction/growtest/targets.csv")
rows=[]
with tempfile.TemporaryDirectory() as tmp:
    # Only the incidence term changes under lambda=1-sqrt(h).
    src=(root/'history.cpp').read_text()
    assert src.count('double rate=Wy')==1
    (Path(tmp)/'history.cpp').write_text(src.replace('double rate=Wy','double rate=(1-x)*Wy'))
    run.HERE=Path(tmp)
    traj=run.build_kernel(tmp)
    for j in (6,10,16,18):
        p=2*j; L=p*math.log(2); M=min(1024,2**j)
        ref=refs[refs.j==j].iloc[-1]
        ks=range(2,math.floor(math.log(L))+1)
        ids=sorted(set(i for k in ks for i in run.indices(p,M,k)))
        @functools.lru_cache(None)
        def solve(u,a):return traj(p,u,a)[-1]
        y=traj(p,M);r1=.5*L-math.log(y[0])
        s=L*(-.1+.16/r1+.04*math.sin(r1)/r1**2)/r1
        @functools.lru_cache(None)
        def fitter(u,v):
            f=run.fit(solve,u,v,L)
            if f is None: print("missing bracket",j,u,v)
            return f
        for B in (0,.01,1,8,32):
            rad=B*M**.375/L**2
            for signs in itertools.product((-1,1) if B else [0],repeat=len(ids)):
                obs={u:y[u-1]+a*rad for u,a in zip(ids,signs)}
                bad=[u for u in ids if fitter(u,obs[u]) is None]
                if bad:
                    c={}
                    for kk in ks:
                        a,b=run.indices(p,M,kk)
                        if a in bad or b in bad:c[kk]=0.
                        else:
                            Ri=.5*(L-math.log(a))
                            Rj=.5*(L-math.log(b))
                            w=Ri*(r1-Rj)/(r1*(Ri-Rj))
                            c[kk]=L/r1*(w*fitter(a,obs[a])+(1-w)*fitter(b,obs[b]))
                    k=run.select(c,L)
                else:k,c=run.blind(p,M,obs,fitter)
                row=dict(invalid_rows=len(bad),j=j,M=M,scan='full' if j<=10 else 'prefix',num=int(ref.n),A=B,epsilon=rad*2**-j,signs=str(signs),inputs=str(ids),K=k,s=s,Z=ref.Z,E=ref.E)
                for v,b in [('first',c[2]),('selected',c[k])]:
                    Z,E,peak=profile(b,L)
                    row.update({v+'_s':b,v+'_Zerr':abs(Z-ref.Z),v+'_Eerr':abs(E-ref.E),v+'_peak':peak})
                clipped=float(np.clip(c[k],-.1*L,.1*L))
                Z,E,peak=profile(clipped,L)
                row.update(capped=clipped,cap_Zerr=abs(Z-ref.Z),cap_Eerr=abs(E-ref.E))
                assert abs(clipped-s)<=abs(c[k]-s)+1e-13
                rows.append(row)
df=pd.DataFrame(rows)
df.to_csv(root/'targets.csv',index=False)
print(df.groupby(['j','A'])[['K','first_Zerr','selected_Zerr','first_Eerr','selected_Eerr']].max().to_string())
print(len(df),sum(df.K==3),max(df.selected_peak))
assert df.notna().all().all()
