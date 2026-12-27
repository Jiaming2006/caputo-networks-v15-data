"""Additional checks, separate from the analytical proofs in D5c--D5g.
Run from any directory with NumPy and mpmath, without -O.
"""
from pathlib import Path
import csv
from math import log, sqrt, pi, isclose
import mpmath as mp
root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions must be enabled")
def load(name):
    with (root / name).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))
for name, f in [('exact_solution.csv',1),('positive_solution.csv',.25)]:
    rows = load(name)
    assert [int(r['N']) for r in rows] == [2**p for p in range(5,14)]
    for i,r in enumerate(rows):
        n=int(r['N'])
        assert int(r['max_index'])==1
        assert 0<float(r['scaled_endpoint_error'])<float(r['scaled_max_error'])
        if i:
            assert isclose(float(r['observed_order']),log(float(rows[i-1]['max_error'])/float(r['max_error']),2),abs_tol=1e-10)
        if f==.25:
            assert max(float(r['max_SIR_drift']),float(r['max_B_discrepancy']))<1e-12
    assert abs(float(rows[-1]['scaled_max_error'])/f-(2/sqrt(pi)-sqrt(pi)/2))<.003
print('Two independent closed-form comparisons checked.')
assert len(load('half_order_certificate.csv'))==29
assert len(load('high_precision.csv'))==105
# Independent power residual from slopes, never from the leading error recursion.
with mp.workdps(70), (root/'kernel_bounds.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f)
    writer.writerow(['nu','n','S_over_a','bound_S_over_a','P_R_over_a','bound_P_R_over_a'])
    for t in ['0.000001','0.01','0.1','0.25','0.45','0.5','0.6','0.75','0.9','0.99','0.999999']:
        v=mp.mpf(t)
        P=mp.gamma(1+v)*mp.gamma(2-v)
        H=1/(1+v)-mp.mpf('.5')+v*(2-v)/12
        # Fixed-order choice q_+=nu makes this r as large as allowed.
        r=(1-v)/40
        a=[(mp.mpf(i)+1)**(1-v)-mp.mpf(i)**(1-v) for i in range(512)]
        w=[(mp.mpf(i)+1)**v-mp.mpf(i)**v for i in range(512)]
        for n in [2,3,4,5,9,16,29,30,60,127,256,512]:
            R=(mp.fsum(a[n-1-i]*w[i] for i in range(n))-P)/a[n-1]
            upper=v*(2**(1+v)*H/n+2*mp.mpf(n)**(2*v-2))
            assert 0<R<=upper
            S=mp.fsum((a[j-1]-a[j])*((mp.mpf(n)/(n-j))**r-1) for j in range(1,n))/a[n-1]
            B=19*r*mp.mpf(n)**(-v)/a[n-1]
            assert 0<S<=B<=mp.mpf('0.5')
            writer.writerow([t,n,*[mp.nstr(x,22) for x in (S,B,R,upper)]])
print('132 history-weight and power-residual comparisons passed (floating point only).')

