"""A closed-form control and checks of the independent continuous solver."""
import reference as reference
from shared import np,math,here,write,I0,cases,phi_deriv,read
from scipy.special import erfcx
from scipy.integrate import quad

def kernel_test():
    # Check polynomial moment formulas against separate adaptive quadrature.
    worst=0.
    for M,p,L,nq in [(16,4,80,10),(24,5,88,14),(32,5,96,16)]:
        n,frac,t,ratios,inv,gauss,logk=reference.kernels(M,p,L,nq)
        for q in [.44,.5,.56]:
            for lag in [1,2,9,M,8*M]:
                ratio=2.**(-lag/M)
                w=np.exp(q*logk[lag-1])@gauss
                for e in range(p):
                    f=lambda y:y**e/(1-ratio*(1-frac*y))**q
                    exact=quad(f,0,1,epsabs=1e-13,epsrel=1e-13)[0]
                    worst=max(worst,abs(w[e]-exact))
    assert worst<5e-12
    return worst

def solve_constant():
    # lambda = 1-32*(2^20)^(-1/4) = 0. The I block solves scalar
    # half-order relaxation independently at all sixteen vertices.
    k,z=10,32
    ref=erfcx(np.sqrt(np.arange(1,2**k+1)/2**k))[:,None]*I0[None,:]
    old=reference.phi_deriv
    records=[]
    try:
        reference.phi_deriv=lambda b,law:(.5,0.)
        for M,p,L,nq in [(16,4,80,10),(24,5,88,14),(32,5,96,16)]:
            y,res,mass,nit=reference.solve('fixed',k,z,M,p,L,nq)
            diff=abs(y[:,1]-ref).max()
            records.append(dict(p=p,M=M,L=L,Gauss=nq,max_reference_error=diff,
                                nonlinear_residual=res,mass_error=mass))
    finally:
        reference.phi_deriv=old
    assert 0<records[2]['max_reference_error']<records[1]['max_reference_error']<records[0]['max_reference_error']<1e-7
    return records

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    print('Max moment discrepancy',kernel_test())
    rows=solve_constant()
    for r in rows:print(r)
    write(here/'control.csv',rows)
