"""Recover orders from the 120 heterogeneous long-time records with known first input."""
import csv
from compare import here,save
from estimators import solve,amp,log, gamma,np
from statistics import median
root=here.parent/'graphs'
def read(name):return list(csv.DictReader((root/(name+'.csv')).open()))
stats=[]
for param in read('constants'):
    d=int(param['d'])
    W=np.loadtxt(root/f'W{d}.csv',delimiter=',')
    nodes=[r for r in read('nodes') if int(r['d'])==d]
    Q=np.array([float(r['Q']) for r in nodes])
    I0=np.array([float(r['I0']) for r in nodes])
    G=.6*np.eye(d)+.4*W
    Wi=W@I0
    l=Q*Wi/float(param['rho'])/(1+.2*Wi)
    for r in read('graph_results'):
        if int(r['d'])!=d:continue
        a,h,lam,z,b1,b2,K,C,Z=[float(r[k]) for k in ('alpha','h','lam','z','b1','b2','K','C0','Z')]
        L=-log(h)
        D=gamma(2-a)*h**a
        I=(I0+D*l*lam)/(1+D+D*l*lam*(1+D/(1+D)))
        j=(G@I).mean()
        mi,s,n=solve(a,L,b1,b2,j)
        q=.5-.09/log(2/b1) if r['law']=='A' else .7+.24*.12/(.12+b1)
        assert abs(a+s/L-q)<1e-12
        stats.append(dict(d=d,law=r['law'],T=r['T'],tau=r['tau'],z=z,j1=j,Minv=mi,errq=abs(a+s/L-q),
              unit=float(r['unit_pct']),ratio=float(r['proxy_pct']),inv=100*abs(amp(z,mi,C,K)/Z-1)))
assert len(stats)==120
save('networks',stats)
for law in ('A','R'):
    for side in (None,-1.,0.,1.):
        group=[r for r in stats if r['law']==law and (side is None or side==r['z'])]
        print(law,side,len(group),[median(r[t] for r in group) for t in ['unit','ratio','inv']],sum(r['inv']<r['ratio'] for r in group))
