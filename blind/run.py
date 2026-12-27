#!/usr/bin/env python3
"""Independent direct L1 replay of the budget-blind rule. See README.md."""
import argparse
import csv
import ctypes as ct
import itertools
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
DESIGN = [(32,2), (48,3), (64,64), (80,256), (96,2), (128,1024),
          (160,3), (224,512), (256,4), (320,2048), (384,128), (512,3),
          (640,1024), (704,8192), (768,256)]
AMPLITUDES = (0, 1, 8, 32, 64)


def floor_root(y, k):
    """Avoid rounding exact powers down, e.g. 64**(2/3) in binary64."""
    lo, hi = 1, 1 << ((y.bit_length()+k-1)//k)
    while hi-lo > 1:
        mid = (hi+lo)//2
        if mid**k <= y:
            lo = mid
        else:
            hi = mid
    assert lo**k <= y < (lo+1)**k
    return lo


def indices(p, M, k):
    if M == 2:
        return 2, None
    i = max(2, floor_root(M**(k-1), k))
    j = min(M, floor_root(2**(p*(2*k-1)), 2*k))
    if not 2 <= i < j <= M:
        raise ValueError('invalid pair')
    return i, j


def build_kernel(tmp):
    lib = Path(tmp) / 'history.so'
    subprocess.run([os.environ.get('CXX', 'g++'), '-O3', '-std=c++17',
                    '-fPIC', '-shared', str(HERE / 'history.cpp'), '-o', str(lib)], check=True)
    cpp = ct.CDLL(str(lib)).simulate
    cpp.argtypes = (ct.c_int, ct.c_int, ct.c_int, ct.c_double,
                    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'))
    cpp.restype = ct.c_int

    def trajectory(p, n, a=None):
        b = np.empty(n)
        status = cpp(p, n, int(a is None), 0.0 if a is None else a, b)
        if status:
            raise ArithmeticError(f'simulate failed: code {status}')
        return b
    return trajectory


def independent(p, M, a=None):
    """Full convex L1 weights and a separate 3x3 solve, including S."""
    L, x = p * math.log(2), 2.0**(-p/2)
    W = np.array([[0, 2], [0.5, 0]])
    I0 = np.array([0.4, 0.1])
    X = np.zeros((M+1,4,2))
    lag = np.arange(M+1, dtype=float)
    for n in range(1, M+1):
        q = .5
        if n > 1:
            r = -math.log(x*X[n-1,3].mean())
            if a is None:
                q += -.10/r + .16/r**2 + .04*math.sin(r)/r**3
            else:
                q = min(.8, max(.2, q+a/r))
        k = -np.diff(lag[:n+1]**(1-q), n=2)
        H = k @ X[n-1:0:-1].reshape(n-1,8)
        H = H.reshape(4,2)
        I=I0+x*X[n-1,1]
        WI=W@I
        rates=WI/(1+.2*WI)/(1+.3*x*X[n-1,3])
        d = math.gamma(2-q)*2**(-p*(q-.5))
        D = x*d
        for m, v in enumerate(rates):
            A = np.array([[1+D*v, 0, -D], [-D*v, 1+D, 0], [0, -D, 1+D]])
            fs = -v*(1-I0[m])
            f = np.array([fs, -fs-I0[m], I0[m]])
            X[n,:3,m] = np.linalg.solve(A, H[:3,m] + d*f)
        X[n,3] = (H[3] + d*(.6*I+.4*WI))/(1+D)
    return X[1:,3].mean(axis=1)


def fit(solve, u, observed, L):
    """Endpoint or midpoint fit. The solver receives no error radius."""
    def f(a):
        return solve(u, a)-observed
    for m in range(1,math.ceil(math.log(L))+1):
        lo, hi = -m, m
        f0, f1 = f(lo), f(hi)
        if f0 == 0: return lo
        if f1 == 0: return hi
        if f0*f1 < 0:
            while hi-lo > L**-2:
                mid = (lo+hi)*.5
                fm = f(mid)
                if fm == 0: return mid
                if fm*f0 > 0: lo = mid
                else: hi = mid
            return .5*(lo+hi)
    return None


def select(candidates, L):
    return next(k for k in candidates if all(
        abs(candidates[k]-candidates[ell]) <= ell**4/L**2
        for ell in candidates if ell>=k))


def blind(p, M, observations, fit_observation):
    """Only the design, the noisy observations and the trial fit are supplied."""
    L = p*math.log(2)
    x = 2.0**(-p/2)
    b1scaled = .23*math.gamma(1.5)/(1+math.gamma(1.5)*x)
    r1 = .5*L-math.log(b1scaled)
    def R(u): return .5*(L-math.log(u))
    def value(u): return fit_observation(u, observations[u])
    candidates = {}
    for k in range(2, math.floor(math.log(L))+1):
        i, j = indices(p, M, k)
        a = value(i)
        if j is None:
            psi = a
        else:
            w = R(i)*(r1-R(j))/(r1*(R(i)-R(j)))
            psi = w*a+(1-w)*value(j)
        candidates[k] = L/r1*psi
    return select(candidates, L), candidates


def experiment(trajectory):
    trials, checks, summaries = [], [], []
    for p,M in DESIGN:
        L, x = p*math.log(2), 2.0**(-p/2)
        N = math.floor(math.log(L))
        pairs = [indices(p,M,k) for k in range(2, N+1)]
        rows = sorted({u for pair in pairs for u in pair if u is not None})
        b = trajectory(p,M)
        # Exact truth for evaluation only.
        r1 = .5*L - math.log(.23*math.gamma(1.5)/(1+math.gamma(1.5)*x))
        target = L*(-.10+.16/r1+.04*math.sin(r1)/r1**2)/r1
        for a in [None, -.125, .125]:
            y = b if a is None else trajectory(p,M,a)
            yy = independent(p,M,a)
            delta = max(abs(y-yy))
            assert delta < 1e-10
            checks.append(dict(p=p,M=M,law='true' if a is None else str(a),
                               max_scaled_mean_gap=delta))
        @lru_cache(maxsize=None)
        def solve(u, a):
            return trajectory(p,u,a)[-1]
        @lru_cache(maxsize=None)
        def fit_observation(u, obs):
            result = fit(solve,u,obs,L)
            if result is None:
                raise ArithmeticError('No bracket found in the test')
            return result
        for A in AMPLITUDES:
            radius = A*M**(3/8)/L**2   # scaled by x
            patterns = itertools.product((-1,1) if A else (0,), repeat=len(rows))
            batch = []
            for signs in patterns:
                y = {u:b[u-1]+sign*radius for u,sign in zip(rows,signs)}
                K, cand = blind(p, M, y, fit_observation)
                dev = {k:L**2*abs(t-target) for k,t in cand.items()}
                result = dict(p=p,M=M,N=N,A=A,epsilon=x*radius,rows=' '.join(map(str,rows)),
                              signs=' '.join(map(str,signs)),K=K,true_s=target,
                              selected_s=cand[K],selected_error=dev[K],
                              first_error=dev[2],last_error=dev[N],
                              max_relative_noise=radius/min(b[u-1] for u in rows))
                for k in range(2,7):
                    result[f's{k}'] = cand.get(k,'')
                trials.append(result)
                batch.append(result)
            counts=Counter(t['K'] for t in batch)
            summary=dict(p=p,M=M,N=N,A=A,count=len(batch),
                         **{f'k{k}':counts[k] for k in range(2,7)},
                         **{field:max(t[field] for t in batch)
                            for field in ('first_error','selected_error','last_error','max_relative_noise')})
            summaries.append(summary)
    return trials, checks, summaries


def archive(name, data, write):
    path = HERE / (name+'.csv')
    fields = list(data[0])
    if write:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    else:
        with path.open() as f:
            reader=csv.DictReader(f)
            assert reader.fieldnames == fields
            old=list(reader)
        assert len(old)==len(data)
        for n,(ref, val) in enumerate(zip(old,data)):
            for field in fields:
                if isinstance(val[field],(str,int)):
                    valid = ref[field]==str(val[field])
                else:
                    valid = math.isclose(float(ref[field]),val[field],rel_tol=1e-9,
                                         abs_tol=0 if field=='epsilon' else 1e-10)
                assert valid, (name, n, field, ref[field], val[field])


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    switch=parser.add_mutually_exclusive_group()
    switch.add_argument('--check',action='store_true',help='verify the archived CSVs (default)')
    switch.add_argument('--write',action='store_true',help='regenerate the archived CSVs')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run = build_kernel(tmp)
        trials, checks, summaries = experiment(run)
        print('Cross-checks:', len(checks), 'max gap',max(r['max_scaled_mean_gap'] for r in checks))
        for A in AMPLITUDES:
            rows=[t for t in trials if t['A']==A]
            print(A,len(rows),Counter(t['K'] for t in rows),
                  *(max(t[field] for t in rows)
                    for field in ('first_error','selected_error','last_error','max_relative_noise')))
        archive('trials',trials,args.write)
        archive('checks',checks,args.write)
        archive('summary',summaries,args.write)


if __name__ == '__main__':
    main()
