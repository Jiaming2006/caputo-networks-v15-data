"""Check model-scale predictions and cross-check short runs with another L1 implementation."""
from math import gamma, exp, sqrt, log1p, isclose
import csv
from pathlib import Path
import numpy as np
import window

def read(name):
    with Path(__file__).with_name(name).open(newline='') as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]

def close(x,y):
    if not isclose(x,y,rel_tol=3e-10,abs_tol=3e-11):
        raise ValueError((x,y))

def crosscheck(ell,z,N=64,h=4.):
    M=np.array([[0,2.,0],[0.,0,1.],[.5,0.,0]])
    W=np.diag([1.,.5,1.])@M
    F=(1-z*(N*h)**(-.4))*M
    x=np.zeros((N+1,4,3))
    x[0,1,1]=.3
    x[0,0]=1-x[0,1]
    x[0,3]=.035
    for n in range(1,N+1):
        _,i,_,b=x[n-1]
        q=.8+ell/(1+log1p(1/b.mean()))
        d=gamma(2-q)*h**q
        a=np.diff(np.arange(n+1,dtype=float)**(1-q))
        weights=np.r_[a[-1],np.diff(a[::-1])]
        close(weights.sum(),1.)
        assert weights.min()>0
        rhs=np.einsum('t,tij->ij',weights,x[:n])
        incidence=(F@i)/((1+.3*(W@i))*(1+.2*b))
        for j,l in enumerate(incidence):
            mat=np.array([[1+d*l,0,-d],[-d*l,1+d,0],[0,-d,1+d]])
            x[n,:3,j]=np.linalg.solve(mat,rhs[:3,j])
        x[n,3]=(rhs[3]+d*(.3*i+.2*(W@i)))/(1+.8*d)
    orig=window.run(ell,N,h,z,return_path=True).reshape(x.shape)
    np.testing.assert_allclose(orig,x,rtol=2e-10,atol=2e-12)
    return np.max(abs(orig-x))

if __name__=='__main__':
    rows=read('window.csv')
    assert len(rows)==len(set((r['ell'],r['N'],r['z']) for r in rows))==36
    K=3.175
    c=.1/gamma(.2)
    for r in rows:
        close(r['Rc'],1-r['z']*r['T']**(-.4))
        close(K*r['A']**2+r['z']*r['A'],c*exp(-2.5*r['ell']))
        close(K*r['Auncorrected']**2+r['z']*r['Auncorrected'],c)
        close(r['rel_pct'],100*abs(r['scaled']/r['A']-1))
        close(r['err_uncorrected_pct'],100*abs(r['scaled']/r['Auncorrected']-1))
        assert r['min_state']>-1e-10 and r['mass_error']<1e-10
    for T in (2048,8192,32768,65536):
        group=[r for r in rows if r['T']==T and r['ell']!=0]
        assert len(group)==6
        print('T, corrected %, uncorrected %',T,*(np.mean([r[k] for r in group]) for k in ('rel_pct','err_uncorrected_pct')))
    tests=read('projection.csv')
    assert len(tests)==len(set((r['N'],r['initial_node'],r['initial_amount']) for r in tests))==16
    for r in tests:
        proj=r['initial_amount']*[1/6,1/3,1/3][int(r['initial_node'])-1]
        close(r['predicted'],sqrt(proj/(K*gamma(.2))))
        close(r['predicted_ratio'],sqrt(proj/(.05/3)))
        baseline=next(x for x in tests if x['T']==r['T'] and x['initial_node']==2 and x['initial_amount']==.05)
        close(r['ratio_to_baseline'],r['scaled']/baseline['scaled'])
    print('Maximum difference in 9 short runs',max(crosscheck(e,z) for e in (-.1,0.,.1) for z in (-.25,0.,.25)))

