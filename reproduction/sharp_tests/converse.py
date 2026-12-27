"""Equal data for two fixed laws. Test both targets and the peak locations."""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import cos, exp, expm1, log, pi, sqrt
import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, gamma
from reference import Curve
from disc.short import run

a = 0.5
G = gamma(1.5)
P = G**2
beta = 0.23 * G
A = sqrt(0.3 / gamma(0.5) / 1.875)
om = 2*pi/log(2)
D = log(beta / (0.75*A))
ZC = -A/a * (1-cos(om*D))
EC = -(1 / gamma(1+a) - (np.exp(1j*om*log(P)) * gamma(1-1j*a*om) / gamma(1+a-1j*a*om)).real) / a


# y=exp(-u^2) removes both the integrable singularity and the oscillatory endpoint.
def integrand(u):
    weight = 2 if u == 0 else 2*u / sqrt(-expm1(-u*u))
    return -weight*exp(-u*u)*(1-cos(om*(log(P)+a*u*u)))/(a*gamma(a))


integral, estimator = quad(integrand, 0, 10, epsabs=1e-13, epsrel=1e-13, limit=250)
assert abs(EC-integral) < 5e-13
print('Predicted Z, E gaps, independent integral, estimated quadrature uncertainty',
      ZC, EC, integral, estimator, flush=True)


def order(law, b):
    if law == 'A' or not b or -log(b) <= 4:
        return a
    r = -log(b)
    return a + betainc(6, 6, min(r-4, 1))*(1-cos(om*log(beta/b-G)))/r**3


def direct(law, k, n=76):
    """Power differences for every lag and a direct solve of both 3 by 3 systems."""
    x = 2.0**(-k/2)
    I0 = np.array([0.4, 0.1])
    U = np.zeros((n+1, 8))
    for j in range(1, n+1):
        S, I, V, B = U[j-1].reshape(4, 2)
        q = order(law, x*B.mean())
        W = np.diff(np.arange(j+1, dtype=float)**(1-q))
        hist = -np.diff(W) @ U[j-1:0:-1]
        inc = gamma(2-q)*exp((a-q)*k*log(2))
        I = I0+x*I
        WI = np.array([2*I[1], 0.5*I[0]])
        L = WI/((1+0.2*WI)*(1+0.3*x*B))
        for i, p in enumerate(L):
            rhs = np.array([-p*(1-I0[i]), p*(1-I0[i])-I0[i], I0[i]])
            M = np.array([[p, 0, -1], [-p, 1, 0], [0, -1, 1]])
            U[j,i:6:2] = np.linalg.solve(np.eye(3)+x*inc*M, hist[i:6:2]+inc*rhs)
        U[j,6:] = (hist[6:]+inc*(0.6*I+0.4*WI))/(1+x*inc)
    return U[1:,2:]


def trial(pair):
    k, m = pair
    d, dx = {8: (6, .22), 12: (7, .18), 16: (7, .14)}[m]
    n = 2**k if k <= 20 else 76
    L = k*log(2)
    R = a*L
    out = dict(k=k, panels=m, d=d, spacing=dx, n=n, R=R)
    obs = {}
    for law, tag in [('A','base'), ('B','star')]:
        Z = exp(R)*Curve(law, 0., 2.**(2*k), m=m, d=d, depth=116).end[0]
        X = Curve(law, 0., n, -L, m=m, d=d, depth=116)
        Y, F = run(law, k, 0., 1., n, spacing=dx)
        gap = abs(Y[:76]-direct(law,k)).max()
        assert gap < 2e-11
        obs[law] = np.r_[Y[:2].ravel(), F[:2]]
        Y -= X.dense(1, n)
        e = np.maximum(abs(Y).max(axis=1), abs(Y[:,:2]+Y[:,2:4]).max(axis=1))/.4
        assert np.isfinite(e).all() and e[0] - max(e[1:]) > 0.0443
        for name, val in [('Z',Z), ('e1', e[0]), ('peak', 1+e.argmax()),
                          ('E', e.max()), ('margin', e[0]-max(e[1:])), ('disc_gap', gap)]:
            out[name+'_'+tag] = val
    mismatch = abs(obs['A']-obs['B']).max()
    b1,b2 = obs['B'][-2:]
    assert mismatch == 0 and abs(b1*(2**(a*k)+G)-beta) < 5e-15
    assert order('B',b1) == a
    out.update(b1=b1,b2=b2,obs_gap=mismatch,phase_residual=abs(log(beta/b1-G)-R),
               R2_delta_Z=R**2*(out['Z_star']-out['Z_base']),
               R2_delta_e1=R**2*(out['e1_star']-out['e1_base']),
               R2_delta_E=R**2*(out['E_star']-out['E_base']),
               pred_limit_Z=ZC,pred_limit_E=EC,quad_limit_E=integral)
    print(k,m,out['R2_delta_Z'],out['R2_delta_E'],out['peak_base'],out['peak_star'],flush=True)
    return out


levels = [12,16,20,24,48,96,192,384,504]
with ThreadPoolExecutor(max_workers=3) as pool:
    rows = list(pool.map(trial, product(levels,[8,12,16])))
with open('converse.csv', 'w', newline='') as stream:
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for col in ['R2_delta_Z','R2_delta_E']:
    spread = max(np.ptp([r[col] for r in rows if r['k']==k]) for k in levels)
    assert spread < 1e-8
    print(col, 'max spread among resolutions', spread)
