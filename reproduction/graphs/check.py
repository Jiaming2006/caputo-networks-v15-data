"""Check the portable graph inputs and recompute the reported summary from raw rows."""
import csv, math, itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def load(name):
    with (root/(name+'.csv')).open() as stream:
        return [{k:(x if k=='law' else float(x)) for k,x in r.items()} for r in csv.DictReader(stream)]
def close(a,b): assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)
rows=load('graph_results')
keys={(r['d'],r['law'],r['k'],r['tau'],r['z']) for r in rows}
assert keys==set(itertools.product((16,120),'AR',range(8,17,2),(1,2),(-1,0,1))) and len(rows)==120
for d in (16,120):
    W=np.loadtxt(root/f'W{d}.csv',delimiter=',')
    c=next(r for r in load('constants') if r['d']==d)
    ns=[r for r in load('nodes') if r['d']==d]
    Q,I,v,w,Hv=(np.array([r[f] for r in ns]) for f in ('Q','I0','v','w','Hv'))
    raw=np.array([[0 if i==j else (7+(5*i+1)%7)*(4+(13*i+7*j+3*i*j)%23)
                   for j in range(d)] for i in range(d)])
    assert np.max(abs(W-raw/raw.sum(1).mean()))<1e-13
    assert not np.allclose(W,W.T) and W.min()==0 and np.all(W.diagonal()==0)
    assert np.ptp(Q)>0 and np.ptp(I/v)>0 and np.ptp(Hv/v)>.3 and min(w)>0
    close(W.sum(1).mean(),1);close(w@v,1);close(max(v),1)
    assert max(abs(Q*(W@v)-c['rho']*v))<1e-12
    assert max(abs((w*Q)@W-c['rho']*w))<1e-12
    assert max(abs(Hv-.6*v-.4*(W@v)))<1e-12
    close(c['K'],(v*w)@(2*v+.2*W@v+.3*Hv))
    for r in rows:
        if r['d']!=d:continue
        a=.5 if r['law']=='A' else .94
        T=2**r['k'];h=1/math.sqrt(T)
        close(r['alpha'],a);close(r['T'],T);close(r['N']*r['tau'],T)
        close(r['h'],h);close(r['lam'],1-r['z']*T**(-a/2))
        close(r['C0'],(w@I)/math.gamma(1-a));close(r['K'],c['K'])
        # Verify the independent two-step readout by eliminating S and R explicitly.
        D=math.gamma(2-a)*h**a
        L=r['lam']*Q*(W@I)/(c['rho']*(1+.2*(W@I)))
        I1=(I+D*L)/(1+D+D*L*(1+D/(1+D)))
        b1=D/(1+D)*np.mean(.6*I+.4*(W@I))
        q=.5-.09/math.log(2/b1) if r['law']=='A' else .70+.24*.12/(.12+b1)
        E=math.gamma(2-q)*h**q
        b2=((2-2**(1-q))*b1+E*np.mean(.6*I1+.4*(W@I1)))/(1+E)
        close(r['b1'],b1);close(r['b2'],b2)
        close(r['M_h'],b2/b1-2+2**(1-a))
        close(r['M_limit'],math.exp(.18) if r['law']=='A' else 1.)
        for key,m in [('limit',r['M_limit']),('unit',1.),('proxy',r['M_h'])]:
            p=r['Z_'+key]
            close(r['K']*p**2+r['z']*p,r['C0']*m**2)
            close(r[key+'_pct'],100*abs(p-r['Z'])/r['Z'])
        close(r['direction'],max(r[k] for k in ('dirI','dirR','dirB')))
        assert r['min_state']>=0 and r['max_B']<=c['Bstar'] and 0<r['qmin']<=r['qmax']<1
        assert max(r[k] for k in ['mass_defect','prefix_diff','eq_residual','history_delta'])<1e-10
for law in 'AR':
    rr=[r for r in rows if r['law']==law]
    print(law, 'order range',min(r['qmin'] for r in rr),max(r['qmax'] for r in rr))
    for k in range(8,17,2):
        group=[r for r in rr if r['k']==k]
        print(k,{f:max(r[f] for r in group) for f in ['direction','limit_pct','unit_pct','proxy_pct']})
print('Minimum state',min(r['min_state'] for r in rows))
print('Overall maxima',{k:max(r[k] for r in rows) for k in ['max_B','mass_defect','prefix_diff','eq_residual','history_delta','max_aWI','max_kappaB']})
print('Full direct checks',sum(r['N']==r['direct_steps'] for r in rows))
