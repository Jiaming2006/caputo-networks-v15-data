"""Separate sensitivity of the finite-grid inversion from observed prediction error."""
from join_matched import read, save
from math import gamma,sqrt
coeff={v:read('coeff'+str(v)) for v in (5,7)}
def add(r,Z,tag,mode):
    z=float(r['z']);K=1.875;a=float(r['alpha']);C=.3/gamma(1-a)
    delta=Z-max(0.,-z/K); rad=Z*(K*Z+z)/C
    pred=m=branch=kappa1=kappa2=kappa=None
    E=float(r['Enorm'])
    if rad>0:
        m=sqrt(rad)
        t=coeff[round(10*a)]
        values=[abs(float(x['intercept'])-float(x['negative_slope'])*m) for x in t]
        pred=max(values)
        branch=values.index(pred)+1
        assert sorted(values)[-2]<pred
        # Absolute value of the logarithmic derivative in the unique active branch.
        kappa1=(2*K*Z+z)/(2*(K*Z+z))
        kappa2=m*float(t[branch-1]['negative_slope'])/pred
        kappa=kappa1*kappa2
        target=float(r['EfromZ_disc'] if mode=='discrete' else r['EfromZ'])
        assert abs(pred-target)<1e-10
    return dict(tag=tag,mode=mode,law=r['law'],k=r['k'],z=z,c=r['c'],Z=Z,inverse_margin=delta,
        MZ=m,measured_M=float(r['M']),dlogM_dlogZ=kappa1,abs_dlogF_dlogM=kappa2,abs_dlogF_dlogZ=kappa,
        EfromZ=pred,Enorm=E,jZ=branch,nstar=r['nstar'],relative_deviation=abs(pred/E-1) if pred else None)
rows=[add(r,float(r['Z']),r['tag'],'continuous') for r in read('unique_cases')]
rows.extend(add(r,float(r['Z_disc']),r['tag'],'discrete') for r in read('same_step'))
assert len(rows)==549
save('conditioning',rows)
