"""Direct two-node L1 record checks. Run python3 -B replay.py [--write].

The default checks both packaged CSVs.  --write regenerates the tables.
The finite simulations concern the observation records, not the two target
solutions. A separate comparison estimate in README.md certifies avoidance
of the current and future perturbations in real arithmetic.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ALPHA, C = .5, .02
SCALES = (-1, 0, 1)  # base 2 exponents
SHRINKING = (18, 36, 72, 144)
FIXED = (12, 16, 20)
PAST = (2, 1)  # values committed after the first two fixed-horizon levels
HALF_WIDTH, CENTER = .25, 2.35


def record(k, shift, count, levels, amplitudes, first_hidden):
    """All four state blocks in scaled increments and the orders used."""
    log_step = (shift - k)*math.log(2)
    scale = 2.**((shift-k)/2)
    base_scale = 2.**(-k/2)
    I0 = np.array([.4,.1])
    S0 = 1-I0
    U = np.zeros((count+1, 8))
    q = np.full(count, ALPHA)
    grid = np.arange(count+1, dtype=float)
    centers = [ell*math.log(2)/2 + CENTER for ell in levels]
    gap = math.inf
    old_hits = 0
    for n in range(1, count+1):
        old = U[n-1]
        incI = old[2:4]
        B = scale*old[6:]
        if n>1:
            mean = .5*(B[0]+B[1])
            r = -math.log(mean)
            distances = [abs(r-a)-HALF_WIDTH for a in centers]
            gap = min(gap,min(distances[first_hidden:]))
            old_hits += any(v<0 for v in distances[:first_hidden])
            bump = sum(amp*.001*max(0.,1.-((r-a)/HALF_WIDTH)**2)**8
                       for a,amp in zip(centers,amplitudes))
            radius = max(1.,r)
            q[n-1] += C/radius + bump/radius**3
        order = q[n-1]
        # All lags in this row use the same order. The initial increment is zero.
        weights = -np.diff(grid[:n+1]**(1-order),n=2)
        history = np.einsum('i,ij->j',weights,U[n-1:0:-1])
        d = math.gamma(2-order)*math.exp((order-ALPHA)*log_step)
        delta = scale*d
        # The base-grid window parameter is shared. WI^0=(.2,.2).
        I = I0 + scale*incI
        WI = .2 + scale*incI[::-1]*np.array([2.,.5])
        rate = (WI-base_scale*WI)/((1+.2*WI)*(1+.3*B))
        # Eliminate R, then S, from the implicit S, I, R system.
        D = 1 + delta
        hS = history[:2]-d*rate*S0
        hI = history[2:4]+d*(rate*S0-I0)
        hR = history[4:6]+d*I0
        v = delta*rate/(1+delta*rate)
        newI = (hI+v*(hS+(delta/D)*hR))/(D-v*delta**2/D)
        newR = (hR+delta*newI)/D
        newS = (hS+delta*newR)/(1+delta*rate)
        U[n,:2], U[n,2:4], U[n,4:6] = newS,newI,newR
        U[n,6:] = (history[6:]+d*(.6*I+.4*WI))/D
    assert np.max(np.abs(U[:,:2]+U[:,2:4]+U[:,4:6]))<1.e-10
    return U[1:],q,gap,old_hits


def diagnostics(fixed):
    levels = FIXED if fixed else SHRINKING
    rows = []
    for n,k in enumerate(levels):
        for shift in SCALES:
            count = 2**(k-10-shift) if fixed else k
            # For the shrinking records the three laws use u at all centers.
            # For the fixed horizon, past choices are frozen. Both the current
            # and all subsequent multipliers are simultaneously varied.
            i = n if fixed else 0
            outs = [record(k,shift,count,levels,PAST[:i]+(u,)*(len(levels)-i),i)
                    for u in range(3)]
            U,q,clearance,hits = outs[0]
            diffU = max(np.max(abs(t[0]-U)) for t in outs[1:])
            diffq = max(np.max(abs(t[1]-q)) for t in outs[1:])
            assert diffU == diffq == 0 and clearance>.14
            # Test a genuinely different prefix as a control.
            control = record(k,shift,count,levels,(0,)*len(levels),i)
            past_q = np.max(abs(q-control[1]))
            past_state = np.max(abs(U-control[0]))*2.**((shift-k)/2)
            assert bool(past_q) == bool(past_state) == bool(hits) == bool(i)
            rows.append(dict(k=k,ratio=2.**shift,rows=count,
                             clearance=clearance,old_hits=hits,
                             maximum_scaled_state_difference=diffU,
                             maximum_order_difference=diffq,
                             previous_vs_zero_state=past_state,
                             previous_vs_zero_order=past_q))
    return rows


def run(name, fixed, write):
    path = ROOT / name
    rows = diagnostics(fixed)
    if write:
        with path.open('w',newline='') as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    with path.open(newline='') as f:
        ref = list(csv.DictReader(f))
    assert len(ref)==len(rows)
    for a,b in zip(rows,ref):
        assert a.keys()==b.keys()
        for key in a:
            assert math.isclose(float(a[key]),float(b[key]),rel_tol=3.e-10,abs_tol=2.e-13), (key,a,b)
    print(name, len(rows),'triples. Minimum log clearance',min(r['clearance'] for r in rows),
          'profiles visiting old supports',sum(r['old_hits']>0 for r in rows))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    run('shrinking.csv',False,args.write)
    run('sequential.csv',True,args.write)
