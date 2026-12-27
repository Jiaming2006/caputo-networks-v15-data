"""Integer interval certificate for the half-order cancellation example.

Run with Python 3.8+ (standard library only).  At nu=1/2, m=P=pi/4,
write y_j=p_j(P)/Gamma(3/2) and u_j=d_j(P)/Gamma(3/2)=y_j-sqrt(j).
The certificate encloses u_1,...,u_29 and verifies the constants needed in
the analytic tail induction.  No mesh trajectory or floating point is used.
"""
from csv import writer
from fractions import Fraction as F
from math import isqrt
from pathlib import Path


# A pair (lo, hi) represents the closed interval [lo/B, hi/B].
B = 10**35


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def sub(x, y):
    return x[0] - y[1], x[1] - y[0]


def mul(x, y):
    products = [a * b for a in x for b in y]
    # Rounded down and up, respectively, even for negative arguments.
    return min(products) // B, -((-max(products)) // B)


def root(j):
    r = isqrt(j * B**2)
    return r, r + int(r**2 < j * B**2)


def atan_1_over(n):
    # Alternating expansion at 1/n (n=5 or 239).
    lo = sum(F((-1)**j, (2*j + 1)*n**(2*j + 1)) for j in range(40))
    return lo, lo + F(1, 81*n**81)


def machin():
    # pi/4 = 4 atan(1/5) - atan(1/239).
    a, b = atan_1_over(5)
    c, d = atan_1_over(239)
    lower, upper = 4*a - d, 4*b - c
    return (B*lower) // 1, -((-B*upper) // 1)


def in_open(x, lo, hi):
    # lo and hi in units of 10^{-6}.
    assert lo*B < 10**6*x[0] <= 10**6*x[1] < hi*B


def certify():
    P = machin()
    in_open(P, 785398, 785399)
    roots = [root(j) for j in range(30)]
    k = [None]
    for j in range(1, 29):
        kj = sub(sub(add(roots[j], roots[j]), roots[j-1]), roots[j+1])
        assert kj[0] > 0
        k.append(kj)
    y = [(0, 0), (B, B)]
    for n in range(2, 30):
        yn = P
        for i in range(1, n):
            yn = add(yn, mul(k[i], y[n-i]))
        y.append(yn)
    u = [sub(yj, sj) for yj, sj in zip(y, roots)]
    assert u[1] == (0, 0)
    in_open(u[2], -43030, -43028)
    in_open(u[3], -47056, -47054)
    for n in range(4, 30):
        in_open(u[n], -45600, 0)
    assert all(max(abs(u[n][0]), abs(u[n][1])) < -u[3][1]
               for n in range(1, 30) if n != 3)

    # Tail proof, for n >= 30. Put g(s)=sqrt(s)-linear_interpolant(s).
    # P R_n = (1/4) integral_0^n g(s) (n-s)^(-3/2) ds.
    # The integral of g up to n/2 is <= 1/6 + sum_{i>=1} i^(-3/2)/48,
    # hence <= 11/48 by the integral test. On the remaining half, i=floor(s)
    # satisfies i>=n/4. The linear interpolation error is at most
    # (s-i)(i+1-s)/(8 i^(3/2)) <= n^(-3/2) min(n-s, 1/4).
    # Integral_0^infty min(y, 1/4) y^(-3/2) dy = 2.
    # Also a_{n-1}=sqrt(n)-sqrt(n-1) >= 1/(2 sqrt(n)).
    assert F(1, 6) + F(3, 48) == F(11, 48)
    assert F(283, 100)**2 > 8
    tail_constant = (F(283, 100)*F(11, 48) + 2)/2
    assert tail_constant == F(12713, 9600) < F(133, 100)
    # Independent tightening. For s>=n/2 and n>=30, floor(s)>=29n/60.
    # Thus the interpolation constant 1/(8 i^(3/2)) is at most
    # (3/8)n^(-3/2) because (60/29)^3 < 9. The second half integral
    # above then contributes <= (3/4)n^(-3/2) instead of 2n^(-3/2).
    assert F(60, 29)**3 < 9
    sharper = (F(283, 100)*F(11, 48) + F(3, 4))/2
    assert sharper == F(6713, 9600) < F(7, 10) < tail_constant
    # Therefore P R_n / a_{n-1} < 1.33/n < |u_3|. As
    # u_n=sum_{i=1}^{n-1} k_i u_{n-i} - P R_n and sum k_i=1-a_{n-1},
    # induction gives |u_n| < |u_3| at every subsequent index.
    assert F(133, 3000) < F(-u[3][1], B)

    with Path(__file__).with_name('half_order_certificate.csv').open(
        'w', encoding='utf-8', newline=''
    ) as stream:
        csvout = writer(stream)
        csvout.writerow(['n', 'lo_numerator', 'hi_numerator', 'denominator'])
        csvout.writerows((j, *u[j], B) for j in range(1, 30))
    print('Certified finite part 1,...,29 by integer intervals.')
    print('u3 enclosure numerators:', u[3], 'denominator:', B)
    print('n>=30 uses analytic induction. Checked tail constant:', tail_constant)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O or -OO to enable verification.')
    certify()
