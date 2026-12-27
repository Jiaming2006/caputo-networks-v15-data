"""Recompute the endpoint experiments or check shipped data.

Usage:
  python3 -B check.py             # redo both SOE runs and direct checks
  python3 -B check.py --quick     # direct checks and moments only
  python3 -B check.py --write     # regenerate all three CSV files
Requires Python >=3.9, mpmath, C++17 with >=64 significand bits in long double.
"""
import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import tempfile

from mpmath import mp

mp.dps = 60
root = Path(__file__).resolve().parent
alpha = mp.mpf('0.5')
m = mp.mpf('0.5')
j = mp.mpf('0.25')
beta = m*j/mp.gamma(1+alpha)
ell = -mp.log(m)
time = mp.mpf('1e-5')
sigma = mp.mpf('0.125')


def direct(n_steps):
    """High precision L1 in state form, with no kernel compression."""
    h = time/n_steps
    b = [mp.mpf(0)]
    for n in range(1, n_steps+1):
        if n == 1:
            q = alpha
        else:
            r = mp.log(beta/b[-1])/alpha
            rhs = ell+mp.log1p(-b[-1]/j)
            x = mp.findroot(lambda v: r*v-mp.loggamma(1-v)-rhs,
                            (mp.mpf(0), sigma))
            assert 0 < x < sigma
            q = alpha+x
        D = mp.gamma(2-q)*h**q
        power = [mp.mpf(i)**(1-q) for i in range(n+1)]
        history = mp.fsum((2*power[l]-power[l-1]-power[l+1])*b[n-l]
                          for l in range(1, n))
        b.append((history+D*j)/(1+D))
    return (b[-1]-beta*time**alpha)*n_steps/(beta*time**alpha)


def moments(n, q):
    """Compare each discrete power and logarithmic moment with its beta limit."""
    a = [mp.mpf(i)**(1-q) for i in range(n+1)]
    power0, power1, log1, log2, poly = [mp.mpf(0)]*5
    for i in range(1, n):
        lag = n-i
        k = 2*a[lag]-a[lag-1]-a[lag+1]
        z = mp.mpf(i)/n
        d = -mp.log(z)
        w = k/mp.sqrt(z)
        power0 += w
        power1 += w*z**(-sigma)
        log1 += w*d
        log2 += w*d*d
        poly += w*z
    scale = mp.mpf(n)**q/mp.gamma(2-q)

    def phi(p):
        return mp.gamma(p+1)*mp.rgamma(p+1-q)
    p = alpha-1
    rem = n*beta*(scale*(1-poly)-phi(alpha))
    assert rem > 0
    return [scale*(1-power0)-phi(p), scale*(1-power1)-phi(p-sigma),
            scale*log1-mp.diff(phi, p), scale*log2+mp.diff(phi, p, 2), rem]


def long_runs():
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(directory)/'laplace'
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3',
                        str(root/'laplace.cpp'), '-o', str(exe)], check=True)
        return subprocess.check_output([str(exe)], text=True)


def save_or_compare(name, table, write, atol):
    path = root/name
    if write:
        with path.open('w', newline='') as stream:
            csv.writer(stream, lineterminator='\n').writerows(table)
        return
    with path.open(newline='') as stream:
        ref = list(csv.reader(stream))
    assert table[0] == ref[0] and len(table) == len(ref)
    for new, old in zip(table[1:], ref[1:]):
        assert len(new) == len(old)
        for x, y in zip(new, old):
            if not x or not y:
                assert x == y
            else:
                assert abs(mp.mpf(x)-mp.mpf(y)) <= atol, (name, x, y)


def verify(quick=False, write=False):
    data = (root/'laplace.csv').read_text() if quick else long_runs()
    table = list(csv.reader(io.StringIO(data)))
    save_or_compare('laplace.csv', table, write, mp.mpf('1e-7'))
    rows = {int(row[0]): [mp.mpf(x) for x in row[1:6]] for row in table[1:]}
    assert list(rows) == [2**k for k in (5, 7, 8, 9, 11, 13, 14, 16, 18, 20, 22)]
    for n, (f, a, b, gap, centered) in rows.items():
        assert abs(f-mp.log(mp.log(n/time)/mp.log(1/time))) < mp.mpf('1e-15')
        assert abs(abs(a-b)-gap) < mp.mpf('1e-15')
        assert abs(b-alpha*ell*f-centered) < mp.mpf('1e-15')
        assert gap < mp.mpf('1e-8')
    print('max gap for two Laplace spacings:', mp.nstr(max(v[3] for v in rows.values()), 10))
    print('scaled endpoint at N=2^22:', mp.nstr(rows[2**22][2], 13))
    print('alpha * ell:', mp.nstr(alpha*ell, 12))
    records = [['N', 'direct_scaled_60dps', 'abs_gap_d1_5', 'abs_gap_d1_6']]
    for n in (32, 128, 256, 512):
        val = direct(n)
        gaps = [abs(k-val) for k in rows[n][1:3]]
        assert max(gaps) < mp.mpf('1e-12')
        records.append([str(n), mp.nstr(val, 45), *[mp.nstr(k, 12) for k in gaps]])
        print('direct check at N =', n, 'max gap', mp.nstr(max(gaps), 10))
    save_or_compare('direct.csv', records, write, mp.mpf('1e-12'))
    kernel = [['n', 'q', 'N1_error', 'Npower_normalized_error',
               'moment1_error', 'moment2_error', 'scaled_interpolation_residual']]
    for q in (alpha, mp.mpf(9)/16, mp.mpf(5)/8):
        for n in (64, 256, 1024, 4096, 16384):
            delta = moments(n, q)
            assert max(map(abs, delta)) < 10*mp.mpf(n)**(-mp.mpf('0.25'))
            kernel.append([str(n), str(q), *[mp.nstr(k, 25) for k in delta]])
        print('kernel at n = 16384, q =', q, 'max gap', mp.nstr(max(map(abs, delta)), 10))
    save_or_compare('kernel.csv', kernel, write, mp.mpf('1e-23'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--quick', action='store_true')
    group.add_argument('--write', action='store_true')
    options = p.parse_args()
    verify(quick=options.quick, write=options.write)
