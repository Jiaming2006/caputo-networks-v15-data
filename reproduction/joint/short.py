"""Direct short-grid solutions, weighted maxima and continuous reference refinements."""
from shared import (np,os,math,write,here,cases,d,inputs,init,Bstar,
                    direction,direct,residual,norm1,rhs,G)
from reference import solve,field_jac
from concurrent.futures import ProcessPoolExecutor

def run(case):
    law,k,z=case
    h,T,lam=inputs(k,z)
    N=2**k
    y=direct(law,h,N,lam)
    normlam=abs(rhs(init,init,lam)).max()
    assert y.min()>=0 and y[:,3].max()<=Bstar
    mass=abs(y[:,:3].sum(axis=1)-1).max()
    # Reevaluate all short-grid equations as sums of increments.
    eqerr=max(residual(y,n,law,h,lam) for n in range(1,N+1))
    assert eqerr<1e-11 and mass<1e-11
    row=dict(law=law,k=k,z=z,h=h,N=N,lam=lam,norm1=norm1,normlam=normlam,
             b1=y[1,3].mean(),b2=y[2,3].mean(),j1=(G@y[1,1]).mean(),mass=mass,eqerr=eqerr)
    # Different polynomial orders, density, starting time and moment quadrature.
    R=[]
    for suffix,M,p,L,nq in [('coarse',16,4,80,10),('fine',24,5,88,14),('finest',32,5,96,16)]:
        ref,res,defect,nit=solve(law,k,z,M,p,L,nq)
        E=abs(y[1:]-ref)/(norm1*math.sqrt(h))
        ind=np.unravel_index(E.argmax(),E.shape)
        e=E.max(axis=(1,2))
        row.update({'E_'+suffix:e.max(),'peak_'+suffix:ind[0]+1,
                    'refres_'+suffix:res,'mass_'+suffix:defect,'its_'+suffix:nit})
        if R:
            gap=np.max(np.abs(ref-R[-1]))
            row.update({'gap_'+suffix:gap,'scaled_gap_'+suffix:gap/(norm1*math.sqrt(h))})
        R.append(ref)
    row.update(dict(block='SIRB'[ind[1]],node=ind[2],second_largest=np.partition(e,-2)[-2],
               E1=e[0],E2=e[1],E3=e[2],E4=e[3],E_tail=e[4:].max(),E_end=e[-1]))
    assert row['gap_finest']<3e-8 and row['gap_fine']<5e-7
    return row

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    # Check the independent implementation of the continuous drift and its Jacobian.
    lam=.82
    a=(.4*init+.03).ravel()
    g,jac=field_jac(a,lam)
    x=a.reshape(4,d)
    assert np.max(abs(g-rhs(x,x,lam).ravel()))<1e-14
    for r in range(len(g)):
        y=a.astype(complex)
        y[r]+=1j*1e-20
        f=rhs(y.reshape(4,d),y.reshape(4,d),lam)
        assert np.max(abs(jac[:,r]-f.ravel().imag/1e-20))<1e-13
    with ProcessPoolExecutor(max_workers=int(os.environ.get('JOINT_THREADS',3))) as pool:
        rows=[]
        for row in pool.map(run,cases):
            rows.append(row)
            print(row['law'],row['k'],row['z'],'peak',row['peak_finest'],'E',row['E_finest'],
                  'gap',row['gap_finest'],flush=True)
    write(here/'short.csv',rows)
