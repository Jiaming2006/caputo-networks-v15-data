"""Independent high-precision two-row calculation. No trajectory files or array solvers."""
from pathlib import Path
import csv, sys, io
import mpmath as mp
here=Path(__file__).resolve().parent
def series(dps):
    mp.mp.dps=dps
    a=mp.mpf('0.5'); j0=mp.mpf('0.23'); G=mp.gamma(2-a); beta=G*j0
    p=mp.mpf('0.2')/mp.mpf('1.04')
    k=lambda q:2-mp.power(2,1-q)
    def trial(law,t):
        L=t*mp.log(2); x=mp.exp(-a*L); u=G*x
        # Solve I^1 by eliminating S^1, R^1 from the three equations.
        j1=(j0+mp.mpf('1.1')*u*p)/(1+u+p*u*(1+u/(1+u)))
        b1=beta*x/(1+u); r=mp.log(2/b1)
        c=-mp.mpf('0.09') if law=='A' else -mp.log(mp.pi/4)/2
        q=a+c/r; s=L*(q-a); m=mp.exp(-s)
        D=x*m*mp.gamma(2-q)
        b2=(k(q)*b1+D*j1)/(1+D)
        def eval_pair(y,z):
            M=z/y-k(a)
            F=lambda w:(z-k(a-mp.log(w)/L)*y)/(x*(j1-z)*mp.gamma(2-a+mp.log(w)/L))
            one=F(M)
            # Newton applied to factor fixed point, independently of the order bisection.
            root=mp.findroot(lambda w:w-F(w),(M,one),tol=mp.eps*1024)
            qhat=a-mp.log(root)/L
            assert 0<qhat<1 and (j1-z)*x*root*mp.gamma(2-qhat)*(L+mp.digamma(2-qhat))>y*mp.log(2)*2**(1-qhat)
            return M,one,root
        M,N,I=eval_pair(b1,b2)
        assert abs(I-m)<mp.mpf(10)**(8-dps)
        m0=mp.exp(-c/a); s0=c/a
        B=mp.log(2)*2**(1-a)-m0*mp.digamma(2-a)
        for power in (1,2,3):
            scale=mp.mpf('0.01')/L**power
            pert=eval_pair(b1-x*scale,b2+x*scale)
            yield [law,t,power,L*(M-m),s0*B,L**2*(N-m),s0*B**2/m0,
                   (pert[0]-M)/scale,(1+k(a)+m0)/beta,
                   (pert[1]-N)/scale,(pert[2]-I)/scale,(1+k(a))/beta,
                   L**2*(pert[2]-I)]
    for law in ('A','B'):
        for t in (8,16,24,48,96,192,384,768,1536,3072,6144,12288,24576):
            yield from trial(law,t)
def run():
    rows=list(series(60)); rows2=list(series(90))
    f=io.StringIO(); w=csv.writer(f,lineterminator='\n')
    w.writerow('law k power L_ratio limit_ratio L2_one limit_one gain_ratio limit_gain_ratio gain_one gain_inverse limit_gain_updated L2_noise_inv'.split())
    assert len(rows)==len(rows2)==78
    for r,r2 in zip(rows,rows2):
        assert r[:3]==r2[:3] and max(abs(y-z) for y,z in zip(r[3:],r2[3:]))<mp.mpf('1e-44')
        if r[1]==24576:
            assert max(abs(r[i]-r[j]) for i,j in ((3,4),(5,6),(7,8),(9,11),(10,11)))<mp.mpf('0.001')
        w.writerow(r[:3]+[mp.nstr(y,17) for y in r2[3:]])
    file=here/'signals.csv'
    if '--check' in sys.argv: assert file.read_text()==f.getvalue()
    else: file.write_text(f.getvalue())
    print('78 high-precision checks passed')
if __name__=='__main__':run()
