"""Direct high-precision L1 check for Proposition C.2.

Run with Python 3 and mpmath (tested with 1.3.0). The calculation uses
all past increments, with O(N**2) work and O(N) storage per mesh.
An optional comparison reads the two Laplace runs in endpoint/laplace.csv.
"""

import csv
from pathlib import Path

from mpmath import mp


GRIDS = (32, 64, 128, 256, 512)


def solve_mesh(N):
    """Return f_N, v_N / beta and the largest computed b / b_cut."""
    alpha = mp.mpf("0.5")
    j = mp.mpf("0.25")
    m = mp.mpf("0.5")
    ell = -mp.log(m)
    beta = m * j / mp.gamma(1 + alpha)
    t_final = mp.mpf("1e-5")
    t_cut = mp.mpf("4e-4")
    b_cut = beta * t_cut**alpha
    h = t_final / N

    def order(y):
        if y == 0:
            return alpha
        # Freeze the law for y >= b_cut. On the active branch, eliminate
        # time using y = beta * t**alpha before solving for x = q - alpha.
        u = min(y, b_cut)
        r = mp.log(beta / u) / alpha
        rhs = ell + mp.log1p(-u / j)

        def residual(x):
            return r * x - mp.loggamma(1 - x) - rhs

        upper = mp.mpf(1) / 8
        assert residual(0) < 0 < residual(upper)
        x = mp.findroot(residual, (0, upper), solver="anderson")
        assert 0 < x < upper and abs(residual(x)) < mp.mpf("1e-35")
        return alpha + x

    b = [mp.mpf(0)]
    increments = []
    assert 0 == b[0] < b_cut
    for n in range(1, N + 1):
        q = order(b[-1])
        delta = mp.gamma(2 - q) * h**q
        powers = [mp.power(k, 1 - q) for k in range(1, n + 1)]
        # a_0 = 1. Move the current increment and the implicit -b_n
        # to the left. Recompute every past weight with the current q.
        past = mp.fsum(
            (powers[k] - powers[k - 1]) * increments[-k]
            for k in range(1, n)
        )
        new = (b[-1] + delta * j - past) / (1 + delta)
        assert 0 < new < b_cut, (N, n, new, b_cut)
        increments.append(new - b[-1])
        b.append(new)

    exact = beta * t_final**alpha
    scaled = (b[-1] - exact) / (beta * h * t_final ** (alpha - 1))
    f = mp.log(mp.log(1 / h) / mp.log(1 / t_final))
    return f, scaled, max(b) / b_cut


def compare_laplace(path, values):
    """Compare both quadrature runs wherever the two mesh lists overlap."""
    if not path.is_file():
        print("Optional Laplace comparison skipped (CSV absent).")
        return
    compared = set()
    gaps = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            N = int(row["N"])
            if N not in values:
                continue
            for key in ("scaled_d1_5", "scaled_d1_6"):
                gap = abs(values[N] - mp.mpf(row[key]))
                assert gap < mp.mpf("1e-14"), (N, key, gap)
                gaps.append(gap)
            compared.add(N)
    # The archived table omits N = 64.
    assert {32, 128, 256, 512} <= compared, compared
    print("Laplace comparison at N =", sorted(compared))
    print("Largest absolute discrepancy =", mp.nstr(max(gaps), 10))


def main():
    with mp.workdps(42):
        values = {}
        previous = None
        print("N,f_N,v_N_over_beta,adjacent_secant,max_b_over_b_cut")
        for N in GRIDS:
            f, scaled, peak = solve_mesh(N)
            slope = ""
            if previous is not None:
                f0, scaled0 = previous
                slope = mp.nstr((scaled - scaled0) / (f - f0), 20)
            print(N, mp.nstr(f, 20), mp.nstr(scaled, 20), slope,
                  mp.nstr(peak, 12), sep=",")
            previous = f, scaled
            values[N] = scaled
        # A bounded remainder in the expansion does not imply convergence
        # of adjacent secants as their denominators tend to zero.
        print("Leading coefficient =", mp.nstr(mp.log(2) / 2, 20))
        compare_laplace(Path(__file__).resolve().parents[1] / "endpoint/laplace.csv",
                        values)


if __name__ == "__main__":
    main()
