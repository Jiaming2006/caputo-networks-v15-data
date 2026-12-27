# Joint predictions on the 16-node network

This directory reproduces the joint comparisons and the tabular rows in
`rows.tex`. Run the commands below from this directory. The scripts also
resolve their data paths when called from the parent directory.
Keep `../graphs/W16.csv` and `../graphs/graph_results.csv` in place.

## Quick check

With Python, NumPy and SciPy, run

```sh
python3 -B compare.py --check
```

The check reads the saved data, repeats the first two short-grid updates,
recomputes both predictions, checks the quoted statistics,
and compares the digest of the generated rows with the reference digest for `rows.tex`. It leaves
the data unchanged. Keep Python assertions enabled.

## Recompute all data

The full calculation additionally needs a C++17 compiler accessible as
`g++` on Linux. The recorded runs used Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0 and GCC 14.2. These commands replace the CSVs and table
rows. The long runs use about 1.1 GB per active worker at the largest
horizon. Set `JOINT_THREADS=1` for sequential runs. The default worker
counts for `short.py` and `far.py` are three and two, respectively.

```sh
python3 -B control.py
python3 -B short.py
python3 -B far.py
python3 -B compare.py
python3 -B compare.py --check
```

The files retain the measurements and diagnostics for each trajectory.
The scripts regenerate the underlying states in memory. Machine rounding
can affect the last digits.

## Matched experiments

`shared.py` constructs the graph, checks its entries, computes Perron
vectors and defines the three order laws. The 36 cases are the product
of laws A, B, C, mesh exponents k = 4, 6, 8, 10 and window positions
z = −1, 0, 1. Both trajectories use λ = 1 − z T^(−1/4) with h = 2^(−k)
and T = h^(−2). The graph test data in the adjacent directory index
horizons by log₂ T, equal to 2k here.

### Independent continuous reference

`reference.py` solves the nonlinear current-order equation on [0, 1].
The first panel ends at 2^(−L), followed by M geometric panels per
doubling. The method stores increments and retains every history panel.
On panel j put y = (s_j − s)/Δ_j with Δ_j = s_j − s_(j−1). The first
p panels are linear. On subsequent panels the polynomial for −dX/dy
has degree p−1. Its integrals over the last p intervals match their
state increments, giving backward interpolation of degree p.

At time s_n the moment for monomial y^a is the integral over [0, 1] of
y^a [1 − (s_j − Δ_j y)/s_n]^(−q). The singular panel gives
(Δ_n/s_n)^(−q)/(a+1−q). The method integrates the initial linear panel
analytically and applies Gauss–Legendre quadrature on the other older
panels. Newton iteration equates the sum of the polynomial moments to
Γ(1−q) s_n^q f_λ(X_n), using the current mean to evaluate q and an
analytic Jacobian that includes the order derivative. It stops when
the maximum equation residual divided by Γ(1−q) s_n^q is below 2e−14.
The local polynomial supplies the state at every positive short-grid
node. The calculation uses no L1 trajectory or prediction coefficients.

| Level | p | M | L | Gauss points |
| --- | ---: | ---: | ---: | ---: |
| coarse | 4 | 16 | 80 | 10 |
| fine | 5 | 24 | 88 | 14 |
| finest | 5 | 32 | 96 | 16 |

`control.py` checks selected lag moments against adaptive integration.
It also sets λ = 0 and the order to 1/2, so the exact spreader profile
is I_i(0) exp(t) erfc(√t). The maximum difference at all 1024 sample
times and all 16 nodes, the nonlinear residual and the mass discrepancy
are in `control.csv`. The refinement gaps are empirical accuracy checks.

### Short and long L1 trajectories

`short.py` verifies the continuous drift Jacobian by complex-step
differentiation. It computes the L1 solution by direct convex history
sums and solves a 3 by 3 system for each node followed by the feedback
equation. It checks every short step by summing weighted increments.
In `short.csv`, E is the maximum over all 64 components and all positive
time nodes divided by 0.204 √h. Here 0.204 is the critical initial drift
norm. Each level records E, peak time index, maximum equation residual,
mass discrepancy and maximum iteration count. The two gap columns
compare consecutive reference levels over all components and sample
times. Their scaled versions divide by 0.204 √h. Block and zero-based
node identify the finest peak. The second largest value is taken over
distinct time indices. E1 to E4 are the normalized maxima at steps 1
through 4, E_tail covers all later steps and E_end is the endpoint value.

`far.py` builds `march.cpp` in a temporary subdirectory. With time step 1,
the code updates all four blocks and reweights the exponential histories
at each current L1 order. It repeats the march with log-quadrature spacings
0.22 and 0.18. In `far.csv`, Z and Z_fine are the endpoint amplitudes and
grid_delta is the largest state difference over the entire grid.
The direction defect is the maximum absolute component of
T^(1/4) (I,R,B)/Z − (v,v,Gv). The three cosines compare the corresponding
blocks. The file also reports state and order ranges, mass discrepancy,
agreement with a separate direct prefix through min(T,1024), and direct
full-history increment residuals at T/2 and T. For law A at k ≤ 8 the code
checks the overlapping values in the adjacent graph results.

### Two-step predictions

`compare.py` takes the first two feedback means, h and known model
parameters. It recovers j₁ by eliminating the first-step S and R and
compares this value with the computed trajectory. The scalar residual
is (2−2^(1−q)) b₁ + Γ(2−q) h^q (j₁−b₂) − b₂. Bisection requires a
sign-changing bracket with endpoints 1/2 ± 0.3/log(1/h) and a positive
lower bound on minus the derivative across the bracket. The order law
label is used only for the independent order check and the benchmark
factor m_h.

`joint.csv` contains the measured quantities, bracket diagnostics and
predictions from M, Minv and the benchmark. The amplitude is the positive
quadratic root and the error coefficient uses 76 scalar indices.
Percentage deviations are 100 times the absolute prediction error divided
by the observed value. E_at_lambda and the associated auxiliary percentages
use the actual drift norm at λ. The table uses the critical drift norm
throughout. `summary.csv` groups the cases by k, law, z and overall.
The medians and counts in the generated `rows.tex` use all cases in each reported group.
