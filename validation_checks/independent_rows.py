#!/usr/bin/env python3
"""Reproduce two finite-grid comparisons in Appendix H.4.

Run with Python 3 and NumPy. The only outputs are printed to the terminal.
The state solver and row fits are self-contained. The archived CSV, when
available, is used after prediction to cross-check every sign vector.
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from math import ceil, exp, floor, gamma, isqrt, log, sin
from pathlib import Path

import numpy as np


def integer_root(value, degree):
    """Exact floor, including perfect powers."""
    lower, upper = 0, 1 << ((value.bit_length() + degree - 1) // degree)
    while upper - lower > 1:
        mid = (lower + upper) // 2
        if mid ** degree <= value:
            lower = mid
        else:
            upper = mid
    assert lower ** degree <= value < upper ** degree
    return lower


def path(m, stop, a=None):
    """Scaled L1 solution at all rows 1,...,stop for the truth or one trial.

    Keep (X-X0)/sqrt(h) to preserve increments below the spacing at X0.
    Each row solves the nine equations for S,I,R,B at the two vertices
    and a separate mean feedback. Check the redundant equation directly.
    """
    L, x = m * log(2), 2.0 ** (-m / 2)
    initial = np.array([0.4, 0.1])
    susceptible = 1.0 - initial
    W = np.array([[0.0, 2.0], [0.5, 0.0]])
    changes = np.empty((stop, 9))
    previous = np.zeros(9)
    means = np.zeros(stop + 1)
    lag = np.arange(stop, 0, -1, dtype=float)
    eye = np.eye(9)
    force = np.empty(9)
    for n in range(1, stop + 1):
        q = 0.5
        if n > 1:
            r = L / 2 - log(previous[8])
            assert r > 2
            if a is None:
                q += -0.10 / r + 0.16 / r**2 + 0.04 * sin(r) / r**3
                assert 0.4 <= q <= 0.6
            else:
                q = min(0.8, max(0.2, q + a / r))
        # Descending lags give negative first differences, so add this sum.
        history = previous + np.diff(lag[-n:] ** (1 - q)) @ changes[:n - 1]
        d = gamma(2 - q) * exp(-L * (q - 0.5))
        D = x * d
        I = initial + x * previous[2:4]
        WI = W @ I
        rate = WI / ((1 + 0.2 * WI) * (1 + 0.3 * x * previous[6:8]))
        force[:2] = -rate * susceptible
        force[2:4] = -force[:2] - initial
        force[4:6] = initial
        force[6:8] = 0.6 * I + 0.4 * WI
        force[8] = (force[6] + force[7]) / 2
        mat = eye.copy()
        for j in (0, 1):
            mat[j, j] += D * rate[j]
            mat[j, j + 4] = -D
            mat[j + 2, j] = -D * rate[j]
            mat[j + 2, j + 2] += D
            mat[j + 4, j + 2] = -D
            mat[j + 4, j + 4] += D
            mat[j + 6, j + 6] += D
        mat[8, 8] += D
        current = np.linalg.solve(mat, history + d * force)
        assert abs(current[8] - (current[6] + current[7]) / 2) < 1e-10
        means[n] = current[8]
        changes[n - 1] = current - previous
        previous = current
    return means


def fit_all(m, rows, observations):
    """Bisect all observed values, sharing path prefixes for identical trials."""
    L = m * log(2)
    # The first bracket [-1,1] suffices here. Verify this for every fit.
    ends = {a: path(m, max(rows), a) for a in (-1, 1)}
    brackets = {}
    for key, target in observations.items():
        u, sign = key
        assert ends[1][u] < target < ends[-1][u]
        brackets[key] = (-1.0, 1.0)
    count = 2
    while True:
        queries = defaultdict(list)
        for key, (left, right) in brackets.items():
            if right - left > L ** -2:
                queries[(left + right) / 2].append(key)
        if not queries:
            break
        for mid, keys in queries.items():
            trial = path(m, max(u for u, sign in keys), mid)
            count += 1
            for key in keys:
                u, sign = key
                left, right = brackets[key]
                if trial[u] > observations[key]:
                    brackets[key] = (mid, right)
                elif trial[u] < observations[key]:
                    brackets[key] = (left, mid)
                else:
                    brackets[key] = (mid, mid)
    return {key: sum(pair) / 2 for key, pair in brackets.items()}, count


def experiment(m, M):
    A = 32
    kappa0 = 32
    L = m * log(2)
    radius = A * M ** (3 / 8) / L**2  # epsilon_h / sqrt(h)
    candidates = range(2, floor(log(L)) + 1)
    blind = {k: (max(2, integer_root(M ** (k - 1), k)),
                 min(M, integer_root(2 ** (m * (2 * k - 1)), 2 * k)))
             for k in candidates}
    # With alpha=1/2, N_epsilon = (radius * L^2 / kappa0)^2.
    i = min(M, max(2, floor((radius * L**2 / kappa0)**2 + 0.5)))
    supplied = (i, min(M, isqrt(i * 2**m)))
    assert supplied == blind[4]
    rows = sorted({u for pair in blind.values() for u in pair})
    assert len(rows) == 6 and all(2 <= i < j <= M for i, j in blind.values())
    exact = path(m, M)
    r1 = L / 2 - log(exact[1])
    truth = L / r1 * (-0.10 + 0.16 / r1 + 0.04 * sin(r1) / r1**2)
    obs = {(u, sign): exact[u] + sign * radius for u in rows for sign in (-1, 1)}
    fits, count = fit_all(m, rows, obs)
    results = {}
    for signs in product((-1, 1), repeat=len(rows)):
        fitted = {u: fits[u, sign] for u, sign in zip(rows, signs)}

        def predict(pair):
            i, j = pair
            xi, xj = 2 / (L - log(i)), 2 / (L - log(j))
            w = (1 / r1 - xj) / (xi - xj)
            return L / r1 * (w * fitted[i] + (1 - w) * fitted[j])

        s = {k: predict(blind[k]) for k in candidates}
        k_hat = min(k for k in candidates if all(
            L**2 * abs(s[k] - s[l]) <= l**4 for l in candidates if l >= k))
        values = (s[k_hat], predict(supplied), predict(blind[2]))
        errors = [L**2 * abs(t - truth) for t in values]
        results[signs] = (k_hat, s, errors)
    maxima = np.max([v[2] for v in results.values()], axis=0)
    histogram = Counter(v[0] for v in results.values())
    assert len(results) == 64
    print(f"m={m} M={M} A={A} kappa0={kappa0} patterns={len(results)} "
          f"trial paths={count}")
    print("Blind pairs", blind)
    print("Blind selections", {k: histogram[k] for k in candidates})
    print("Supplied pair", supplied, "x 64, fixed k=2 pair", blind[2], "x 64")
    for method, maximum in zip(("blind", "supplied", "fixed k=2"), maxima):
        print(f"  {method:<12} max L^2 |s_hat-s| = {maximum:.10f}", flush=True)
    return rows, results


def verify(archive, m, M, rows, results):
    """Cross-check all stored predictors and selections, not just maxima."""
    matched = set()
    max_diff = 0.0
    with archive.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (int(row["p"]), int(row["M"]), int(row["A"])) != (m, M, 32):
                continue
            assert list(map(int, row["rows"].split())) == rows
            signs = tuple(map(int, row["signs"].split()))
            assert signs not in matched
            matched.add(signs)
            k_hat, preds, errors = results[signs]
            assert k_hat == int(row["K"])
            max_diff = max(max_diff, *(abs(val - float(row[f"s{k}"]))
                                       for k, val in preds.items()))
            assert abs(errors[0] - float(row["selected_error"])) < 1e-7
            assert abs(errors[2] - float(row["first_error"])) < 1e-7
            supplied = (m * log(2))**2 * abs(float(row["s4"]) - float(row["true_s"]))
            assert abs(errors[1] - supplied) < 1e-7
    assert matched == set(results) and max_diff < 1e-12
    print(f"  Verified all {len(matched)} records, maximum |delta s_k| = {max_diff:.3g}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, help="optional path to blind/trials.csv")
    args = parser.parse_args()
    archive = args.trials or Path(__file__).resolve().parents[1] / "blind" / "trials.csv"
    if args.trials and not archive.is_file():
        parser.error("Cannot find the requested CSV")
    for m, M in ((640, 1024), (704, 8192)):
        rows, results = experiment(m, M)
        if archive.is_file():
            verify(archive, m, M, rows, results)
        else:
            print("No archived CSV found. Standalone calculation complete.", flush=True)
