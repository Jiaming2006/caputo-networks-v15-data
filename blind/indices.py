"""Stress the floor, separation and time bounds with integers only."""
from collections import Counter
from math import ceil, floor, log, sqrt

from run import floor_root, indices


def verify():
    counts = Counter()
    for p in (96,192,384,768,1536):
        H = 1 << p
        N = floor(log(p*log(2)))
        # Include bounded records, power records and M so large that j<M.
        for M in (2, 3, 4, 17, 1 << (p//2), 1 << (p-ceil(sqrt(p)))):
            for k in range(2,N+1):
                # Known c1, eta0=1/4.
                u = min(M, max(2, floor_root(H**(k-1), k)))
                counts['known_capped' if u<M else 'known_full'] += 1
                assert 2<=u<=M and u**k <= H**(k-1)
                if k>=4:
                    assert (2*u)**4 >= min(M**4, H**3)
                # Unknown c1, gamma0=3/4.
                i, j = indices(p,M,k)
                if M==2:
                    assert i==2 and j is None
                    counts['fallback'] += 1
                else:
                    assert 2<=i<j<=M and j**(2*k) <= H**(2*k-1)
                    if j==M:
                        assert M**(2*k-1) >= i**(2*k)
                        counts['unknown_full'] += 1
                    else:
                        assert j**(4*k) >= H*i**(4*k)
                        counts['unknown_capped'] += 1
                if k>=4:
                    assert (2*i)**4 >= M**3
    return counts


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    print(verify())
