"""Closed-form positive-transmission test for Theorem 4 (Python with NumPy).

One node W=Q=1. Let lambda=2 and g=xi=eta=delta=1, a=kappa=mu=0.
The order is 1/2. At S=1/2, I=R=1/4, L=2I=1/2, the first three
right-hand sides vanish independently of B. With B0=0 one still has
f0=(0,0,0,1/4). Hence those three states stay fixed and D^(1/2) B=1/4-B.
The solution B(t)=(1-exp(t)*erfc(sqrt(t)))/4 follows by the well-known
power series for E_{1/2}(-sqrt(t)), or by substituting into the equation.

A regular full-state 3-by-3 solve at each step checks the constant-state
reduction independently. The reported error is computed with the equivalent
scalar B recurrence. All continuous reference data are closed form.
"""
import csv
from math import erf, exp, expm1, log2, pi, sqrt
from pathlib import Path

import numpy as np


def reference(t):
    # 1 - exp(t)*erfc(sqrt(t)), without subtracting nearby values at small t.
    return (exp(t)*erf(sqrt(t)) - expm1(t))/4


def run(N):
    h = 1/N
    delta = sqrt(pi*h)/2
    a = np.diff(np.sqrt(np.arange(N+1, dtype=float)))
    k = a[:-1]-a[1:]
    assert np.all(k > 0)
    sim = np.zeros((N+1, 4))
    sim[0, :3] = [0.5, 0.25, 0.25]
    B = np.zeros(N+1)
    for n in range(1, N+1):
        # Scalar reduction with B^0=0.
        B[n] = (k[:n-1] @ B[n-1:0:-1] + delta/4)/(1+delta)
        # Full system, using the lagged calculated incidence.
        old = a[n-1]*sim[0]+k[:n-1] @ sim[n-1:0:-1]
        incidence = 2*sim[n-1, 1]
        matrix = np.array([[1+delta*incidence, 0, -delta],
                           [-delta*incidence, 1+delta, 0],
                           [0, -delta, 1+delta]])
        sim[n, :3] = np.linalg.solve(matrix, old[:3])
        sim[n, 3] = (old[3]+delta*sim[n-1, 1])/(1+delta)
    drift = np.abs(sim[:, :3]-sim[0, :3]).max()
    discrepancy = np.abs(B-sim[:, 3]).max()
    assert max(drift, discrepancy) < 1e-11
    assert abs(B[1] - delta/(4*(1+delta))) < 1e-14
    ans = np.array([reference(n*h) for n in range(N+1)])
    error = np.abs(B-ans)
    pos = int(np.argmax(error))
    return pos, error[pos], error[pos]/sqrt(h), error[-1]/sqrt(h), drift, discrepancy


def main():
    with Path(__file__).with_name('positive_solution.csv').open(
        'w', encoding='utf-8', newline=''
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'max_index', 'max_error', 'scaled_max_error',
                         'scaled_endpoint_error', 'observed_order',
                         'max_SIR_drift', 'max_B_discrepancy'])
        previous = None
        for i in range(5, 14):
            N = 2**i
            pos, e, s, t, drift, disc = run(N)
            row = [N, pos, e, s, t, log2(previous/e) if previous else '', drift, disc]
            writer.writerow(row)
            print(*row)
            previous = e


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O or -OO to enable verification.')
    main()
