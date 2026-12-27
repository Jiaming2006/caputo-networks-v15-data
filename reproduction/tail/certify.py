#!/usr/bin/env python3
"""Certified finite maxima of the scalar L1 coefficients. Python 3.10+, stdlib.

Run "python certify.py" in this directory to regenerate certificates.csv.
All inequalities use integer bounds, including all polynomial convolutions.
Multiplication of packed nonnegative coefficients uses the C decimal backend.
All quantities in the CSV other than indices are decimal lower/upper bounds.
"""
from decimal import Decimal, localcontext, MAX_EMAX, MIN_EMIN, Inexact, Rounded
from fractions import Fraction as F
from pathlib import Path
import csv
import math

DIGITS = 36
S = 10 ** DIGITS
# All prefix lengths below are <= 2**18. Products have coefficients <= N*S*S.
WIDTH = 2 * DIGITS + 7
BASE_BLOCK = 32
ORDERS = [(F(1, 2), 16), (F(7, 10), 32), (F(4, 5), 64),
          (F(9, 10), 2048), (F(47, 50), 262144)]
FACTORS = [('0.8', F(4, 5)), ('P', None), ('1', F(1)), ('1.2', F(6, 5))]


def ceildiv(a, b):
    return -((-a) // b)


def floor_root(value, q, seed=None):
    """Integer q-th root. A float seed affects runtime only."""
    if q == 1:
        return value
    if q == 2:
        return math.isqrt(value)
    if seed is None or seed ** q < value:
        seed = 1 << ceildiv(value.bit_length(), q)
    while True:
        z = ((q - 1) * seed + value // (seed ** (q - 1))) // q
        if z >= seed:
            if not (seed ** q <= value < (seed + 1) ** q):
                raise ArithmeticError("root certificate failed")
            return seed
        seed = z


def power_upper(x, exponent):
    """Upper bound on a positive rational raised to a rational power."""
    x, exponent = F(x), F(exponent)
    if exponent < 0:
        return power_upper(1 / x, -exponent)
    p, q = exponent.numerator, exponent.denominator
    v = x ** p
    root = floor_root((S ** q * v.numerator) // v.denominator, q)
    return F(root + 1, S)


def W_upper(a, n):
    """Upper bound on the decreasing tail majorant W_a(n), n >= 3."""
    H = 1/(1+a) - F(1, 2) + a*(2-a)/12
    last = power_upper(F(n-1, n), a-2)/(2-a)
    mid = (1-a)*(1+1/a)*power_upper(F(n-2, 2*n), a-2)/6
    return (a * power_upper(2, 1+a) * H/n
            + a*a/2 * power_upper(n, 2*(a-1)) * (last + mid))


def atan_bounds(d):
    """Alternating series at 1/d. 50 terms end in a negative term."""
    lo = sum(F((-1)**j, (2*j+1)*d**(2*j+1)) for j in range(50))
    return lo, lo+F(1, 101*d**101)


def sinc_bounds(x):
    """Alternating Taylor series for sinc(x) on [0,2]."""
    y = x*x
    term = F(1)
    total = term
    for j in range(1, 30):
        term *= -y / ((2*j)*(2*j+1))
        total += term
    return total, total - term*y/(60*61)


def P_floor(a):
    """Gamma(2-a)Gamma(1+a)=a/sinc(pi*(1-a)) by reflection."""
    l5, u5 = atan_bounds(5)
    l239, u239 = atan_bounds(239)
    pilo, pihi = 16*l5-4*u239, 16*u5-4*l239
    # Keep the rational Taylor arguments small in bit length.
    scale = 10**52
    pilo, pihi = F(math.floor(scale*pilo), scale), F(math.ceil(scale*pihi), scale)
    if not (0 < (1-a)*pilo < (1-a)*pihi < 2):
        raise ValueError("argument outside certified range")
    # sinc decreases on [0,2] since x*cos(x)-sin(x) has derivative -x*sin(x).
    lo = a / sinc_bounds((1-a)*pilo)[1]
    hi = a / sinc_bounds((1-a)*pihi)[0]
    p = math.floor(S * lo)
    if math.floor(S * hi) != p:
        raise ArithmeticError("P enclosure too wide")
    return p


def power_samples(a, N):
    """Exact floors of S*j**(1-a) for j=0,...,N."""
    p, q = (1-a).numerator, (1-a).denominator
    scale = S ** q
    return [0]+[floor_root(scale*j**p, q, int(S*j**(p/q)*(1+1e-12)))
                for j in range(1, N+1)]


def impulse(samples):
    """Compute lower integer impulse bounds by block triangular convolution.

    The recurrence is a[1]=S, a[n]=floor(sum(k[i]*a[n-i])/S).
    All products for a given row are accumulated BEFORE division by S.
    A packed base 10**WIDTH product is exact. The bounds 0 <= k[i],a[i] <= S
    imply no carry into neighboring coefficient slots. Each pair (j,n), j<n,
    occurs at its unique left/right split, or directly in a single base block.
    """
    N = len(samples)-1
    if not (N*S*S < 10**WIDTH):
        raise ValueError("packing width too small")
    k = [0]+[max(0, 2*samples[j]-samples[j-1]-samples[j+1]-2)
             for j in range(1, N)]
    if sum(k) > S:
        raise ArithmeticError("weights exceed unity")
    acc = [0]*(N+1)
    acc[1] = S*S
    # High-to-low powers, exactly WIDTH digits per coefficient.
    def pack(v):
        return Decimal(''.join(str(i).zfill(WIDTH) for i in reversed(v)))

    weights = {}
    def solve(start, length):
        stop = start+length
        if length <= BASE_BLOCK:
            for row in range(start, stop):
                value = acc[row]//S
                acc[row] = value
                for i in range(1, stop-row):
                    acc[row+i] += value*k[i]
            return
        half = length//2
        mid = start+half
        solve(start, half)
        if length not in weights:
            weights[length] = pack(k[:length])
        prod = pack(acc[start:mid])*weights[length]
        digits = format(prod, 'f')[-length*WIDTH:].zfill(length*WIDTH)
        for j in range(half):
            i = j*WIDTH
            acc[stop-1-j] += int(digits[i:i+WIDTH])
        solve(mid, length-half)

    with localcontext() as ctx:
        ctx.prec = (2*N+2)*WIDTH
        ctx.Emax, ctx.Emin = MAX_EMAX, MIN_EMIN
        ctx.traps[Inexact] = True
        ctx.traps[Rounded] = True
        solve(1, N)
    if not (min(acc)>=0 and max(acc)<=S):
        raise ArithmeticError("impulse range")
    # Independent direct summation on a selection of full rows.
    for n in sorted({2, min(31,N), N//2, N-1, N}):
        if n>=2 and acc[n] != sum(k[i]*acc[n-i] for i in range(1,n))//S:
            raise ArithmeticError("block convolution check failed")
    return acc


def fixed(i):
    sign = '-' if i < 0 else ''
    hi, lo = divmod(abs(i), S)
    return f'{sign}{hi}.{lo:0{DIGITS}d}'


def run(a, N):
    """Obtain certified witnesses and a dyadic cutoff for each factor."""
    samples = power_samples(a,N)
    A = impulse(samples)
    p = P_floor(a)
    # t=1/x=P/m. Each interval [tl,th] encloses S*t.
    inv = []
    for name, m in FACTORS:
        if m is None:
            inv.append((name,S,S))
        else:
            inv.append((name,p*m.denominator//m.numerator,
                        ceildiv((p+1)*m.denominator,m.numerator)))
    # For each fixed factor store the largest lower bound, its index,
    # its upper bound and bounds on the maximum at all other indices.
    data = {name: (-1,0,0,-1,-1) for name,_,_ in inv}
    prefix = 0
    witness = (0,0)
    out = {}
    for j in range(1,N+1):
        # S*A_j is in [al,ah], and 2*sum_{i<j}i^2 bounds the prefix error.
        al = A[j]
        ah = min(S, al+2*j*j)
        perr = (j-1)*j*(2*j-1)//3
        # j^a = j/j^(1-a). Form outward bounds for S*B_j.
        bl = j*S*S//(samples[j]+1)-ceildiv((p+1)*(prefix+perr),S)
        bh = ceildiv(j*S*S,samples[j])-p*prefix//S
        prefix += al
        # S*(B_j-A_j)/(1+A_j) >= this lower bound, since B_j>0.
        witness = max(witness, ((bl-ah)*S//(S+ah),j))
        for name,tl,th in inv:
            if name in out:
                continue
            yl = tl*al//S-bh
            yh = ceildiv(th*ah,S)-bl
            lo,hi = max(0,yl,-yh), max(yh,-yl)  # bounds on S*|u_j|/x
            best,index,upper,runner_lo,runner_hi = data[name]
            if lo>best:
                data[name] = (lo,j,hi,max(runner_lo,best),max(runner_hi,upper))
            else:
                data[name] = (best,index,upper,max(runner_lo,lo),max(runner_hi,hi))
        if j<2 or j & (j-1):
            continue
        W = math.ceil(S*W_upper(a,j+1))
        for name,tl,th in inv:
            if name in out:
                continue
            best,index,upper,runner_lo,runner_hi = data[name]
            if W<best and runner_hi<best:
                out[name] = (str(a),name,j,index,fixed(W),fixed(best),
                             fixed(runner_lo),fixed(runner_hi),
                             fixed(best*S//th),fixed(ceildiv(upper*S,tl)))
    if len(out) != len(inv):
        raise ArithmeticError(f'unresolved factor(s): {a}, {out.keys()}')
    # The universal test only needs one witness j<=N. No claim of a least J.
    cut=N
    while (W:=math.ceil(S*W_upper(a,cut+1))) >= witness[0]:
        cut *= 2
    for name,_,_ in inv:
        yield out[name]
    yield (str(a),'all',cut,witness[1],fixed(W),fixed(witness[0]),'','','','')


def main():
    rows=[]
    for a,N in ORDERS:
        print("Order",a,"computed prefix",N,flush=True)
        for row in run(a,N):
            print(row[:4],row[-2][:15],flush=True)
            rows.append(row)
    with Path(__file__).with_name('certificates.csv').open('w', newline='',encoding='ascii') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['nu','m','cutoff','peak_or_witness','W_upper','K_over_x_lower',
                    'other_prefix_lower','other_prefix_upper','F_over_G_lower','F_over_G_upper'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
