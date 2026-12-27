"""Theorem 4: closed-form solution check and 80-decimal arithmetic tests.

Dependencies: Python 3, NumPy, mpmath.  The first experiment compares every
node against a known continuous solution.  The second checks the algebra
of the limiting coefficients, not a finite-step estimate of the true error.
All output files are written alongside this script.
"""
import csv
from math import erfc, exp, log2, pi, sqrt
from pathlib import Path

import mpmath as mp
import numpy as np


ROOT = Path(__file__).resolve().parent


def trajectory(N):
    # One node, T_f=1, nu=1/2, I0=1, S0=R0=B0=0.
    # lambda=0, W=Q=g=xi=eta=delta=1, a=kappa=mu=0.
    h = 1.0/N
    t = np.arange(N+1)*h
    a = np.diff(np.sqrt(np.arange(N+1, dtype=float)))
    k = a[:-1] - a[1:]
    delta = sqrt(pi*h)/2
    assert np.all(k > 0)
    X = np.zeros((N+1, 4))
    X[0, 1] = 1.
    for n in range(1, N+1):
        H = a[n-1]*X[0] + k[:n-1] @ X[n-1:0:-1]
        i = H[1]/(1+delta)
        r = (H[2]+delta*i)/(1+delta)
        s = H[0]+delta*r
        b = (H[3]+delta*X[n-1, 1])/(1+delta)
        X[n] = [s, i, r, b]
    assert np.min(X) > -1e-11
    assert np.max(abs(X[:, :3].sum(axis=1)-1)) < 5e-11
    # I_c=E_{1/2}(-c sqrt(t)), R=B=-dI_c/dc at c=1, S=1-I-R.
    I = np.array([exp(v)*erfc(sqrt(v)) for v in t])
    R = 2*np.sqrt(t/pi) - 2*t*I
    exact = np.array([1-I-R, I, R, R]).T
    errors = np.abs(X-exact).max(axis=1)
    j = int(np.argmax(errors))
    return j, errors[j], errors[j]/sqrt(h), errors[-1]/sqrt(h)


def exact_test():
    with (ROOT/'exact_solution.csv').open('w', newline='', encoding='utf-8') as stream:
        rows = csv.writer(stream)
        rows.writerow(['N', 'max_index', 'max_error', 'scaled_max_error',
                       'scaled_endpoint_error', 'observed_order'])
        prev = None
        for j in range(5, 14):
            N = 2**j
            n, e, s, t = trajectory(N)
            row = [N, n, e, s, t, log2(prev/e) if prev else '']
            rows.writerow(row)
            print(*row)
            prev = e


def direct(a, m):
    # Independent evaluation in increment form: convolve the increments
    # of p_n with a_j, rather than the k_j recurrence used in the proof.
    A, G = mp.gamma(1+a), mp.gamma(2-a)
    inc, vals = [], []
    for n in (1, 2, 3):
        past = mp.fsum(((i+1)**(1-a)-i**(1-a))*inc[-i] for i in range(1,n))
        inc.append(G*(1 if n == 1 else m)-past)
        vals.append(mp.fsum(inc)-m*n**a/A)
    return vals


def high_precision():
    with mp.workdps(80), (ROOT/'high_precision.csv').open(
        'w', newline='', encoding='utf-8'
    ) as stream:
        rows = csv.writer(stream)
        rows.writerow(['a', 'first_gap', 'second_gap', 'minimax_m_two_steps',
                       'best_possible_2step_max', 'achieved', 'm_cancel',
                       'd1_cancel', 'd2_cancel', 'd3_cancel'])
        end = [mp.mpf(10)**(-j) for j in (12, 8, 4)]
        orders = end + [mp.mpf(i)/100 for i in range(1, 100)] + [1-v for v in end[::-1]]
        assert len(orders) == len(set(orders)) == 105
        for a in orders:
            A, G = mp.gamma(1+a), mp.gamma(2-a)
            P = G*A
            k = 2-2**(1-a)
            D = 2**a-P
            assert 1-P > 0 and D-k > 0
            bound = G*(D-k)/(1+D)
            # The first two affine errors are opposite here. This is a
            # minimizer for the two-step maximum only, not all time nodes.
            m = P*(1+k)/(1+D)
            e = direct(a, m)
            observed = max(abs(z) for z in e[:2])
            c = direct(a, P)
            assert abs(observed-bound) < mp.mpf('1e-70')
            assert abs(e[0]+e[1]) < mp.mpf('1e-70')
            assert abs(c[0]) < mp.mpf('1e-70') and c[1] < 0
            assert abs(c[1]+G*(D-k)) < mp.mpf('1e-70')
            for m0 in [mp.mpf('0.0001'), 1, mp.mpf('2.35'), mp.mpf('10000')]:
                v = direct(a, m0)
                assert max(abs(z) for z in v[:2]) >= bound-mp.mpf('1e-69')
                assert abs(v[1]-D*v[0]+G*(D-k)) < mp.mpf('1e-68')
            rows.writerow([mp.nstr(z, 50) for z in
                           [a, 1-P, D-k, m, bound, observed, P, *c]])
            if a == mp.mpf('0.5'):
                print('Half order P, d1, d2, d3:', *(mp.nstr(z, 18) for z in [P, *c]))
        print('105 orders checked at 80 decimal digits.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O or -OO to enable verification.')
    exact_test()
    high_precision()
