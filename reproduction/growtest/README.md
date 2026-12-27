# Noisy feedback means on a growing L1 record

The first program, `run.py`, measures recovery of the scalar
\(s=L(q_2-\alpha)\), where \(L=\log(1/h)\). The second program, `targets.py`, solves the independent continuous and discrete reference problems. The finite grid comparisons test
the estimators. They give no asymptotic or minimax certificate.

## Reproduction

Run in this directory, with Python 3, NumPy, SciPy and a C++17 compiler
on Linux. The program compiles the kernel in a temporary subdirectory
and removes it on exit. Set the CXX environment variable to select the
compiler. The original run used g++ 14.2, NumPy 2.3.5 and SciPy 1.17.0.

- Run `python run.py --check` to recompute and compare all three CSV files
  without replacing them. Allow about half a minute on one core.
- Run `python run.py` to regenerate the CSV files.
- The checker tests exact labels and indices and compares floating point
  quantities within the tolerances in the output routine. The number of
  function evaluations may change with the platform.

## Network and data

Use the two-node network of the finite-record experiment. Set
\(W_{12}=2,\ W_{21}=1/2,\ W_{11}=W_{22}=0,\ Q=\mathrm{Id}\), so
\(\rho(QW)=1\). Take \(g=\xi=\delta=1,\ \eta=0.6,\ \mu=0.4,\ a=0.2,\
\kappa=0.3\). The starting spreader fractions are \(0.4,0.1\), the
susceptible fractions \(0.6,0.9\), and both other blocks vanish. Thus
\(j_0=0.23\). For \(b>0\) set \(r=\max(2,\log(1/b))\) and

\[
 \Phi(b)=\alpha+\frac{c+c_1/r+0.04\sin(r)/r^2}{r},
 \qquad \Phi(0)=\alpha=1/2,\quad c=-0.10,\quad c_1=0.16.
\]

The order interval is \([0.4,0.6]\). The code checks that the extension
at \(r=2\) is inactive at every positive queried feedback. For each
\(j=6,8,\ldots,18\), use \(M=2^j,\ h=M^{-2},\ k=\lfloor\sqrt M\rfloor\),
\(z=1,\ T=h^{-2},\ \lambda=1-M^{-1}\). Put \(t_n=nh,\ R_n=\alpha\log(1/t_n)\)
and \(\epsilon_n=0.01t_n^\alpha/L^2\). The errors are applied to the
observed means after solving the clean discrete path. A perturbation
of a mean by either sign of the radius is realized by adding the same
signed error to both observed feedback coordinates. We also report
unperturbed estimates. All fits use the exact model value
\(b_1=j_0D(\alpha)/(1+D(\alpha))\), where \(D(q)=\Gamma(2-q)h^q\).
The target is evaluated directly from \(\Phi(b_1)\).

## Estimators

Each scalar fit solves the trial forward equation
\(b_n(\widehat c)=\widetilde b_n\) by Brent's method in
\([-0.12,0.12]\), verifying a sign change and the final residual.
The trial law uses \(\psi(r)=\widehat c+d/r\) at all queried positive
means. The bracket is a numerical choice for this experiment. Lemma H.2 permits a bounded fit with a sufficiently small residual. Its expanding brackets and bisection give an alternative with a theoretical cost bound. Write \(r_1=\log(1/b_1)\).

| CSV method | Observations | Radius | Estimate of \(s\) |
|---|---|---|---|
| known_c1 | \(b_M\), fitted with \(d=c_1\) | \(\epsilon_M\) | \(L(\widehat c_M+c_1/r_1)/r_1\) |
| extrapolate | \(b_k,b_M\), each fitted with \(d=0\) | \(\epsilon_k\) | \(L[A\widehat c_k+(1-A)\widehat c_M]/r_1\) |
| last_only | \(b_M\), fitted with \(d=0\) | \(\epsilon_k\) | \(L\widehat c_M/r_1\) |
| second_invert | \(b_2\) | \(\epsilon_k\) | \(L(\widehat q_2-\alpha)\) |
| second_ratio | \(b_2\) | \(\epsilon_k\) | \(-\log(\widetilde b_2/b_1-k_1(\alpha))\) |

Here \(A=(1/r_1-1/R_M)/(1/R_k-1/R_M)\). The known-coefficient
case uses the larger radius \(\epsilon_M\). The other four estimates
use the same smaller radius \(\epsilon_k\).

For the two-step controls we check positivity inside the logarithm and
invert \(B(q)=[k_1(q)b_1+D(q)j_1]/[1+D(q)]\), with \(j_1\) recomputed
from the known first state. We check that the observed value lies
strictly between the endpoint values over \([0.4,0.6]\). A positive
lower bound for \(-(1+D)^2 B'(q)\) is verified at every level via

\[
 D(0.6)[L+\Psi_0(1.4)](j_1-b_1)
 - 2^{0.6}\log(2)b_1[1+D(0.4)] ,
\]

where \(\Psi_0\) is the digamma function. This uses
\(D'(q)=-D(q)[L+\Psi_0(2-q)]<0\) and \(0<k_1(q)<1\). The CSV reports
the lower bound divided by \(b_1\).

## History and checks

The C++ increment update uses the same full-history quadrature as
the joint graph tests. Each lag \(l\ge1\) has coefficient

\[
 a_l(q)=\frac{1-q}{\Gamma(q)}
 \int_{\mathbb R} e^{qy}e^{-l e^y}
      \frac{1-e^{-e^y}}{e^y}\,dy .
\]

We use a trapezoidal sum on \(y=i\Delta y\) from
\(\lfloor-42/\Delta y\rfloor\) to \(\lceil4/\Delta y\rceil\).
Each exponential accumulates all past increments recursively. For
points below the lower cutoff, the last two factors in the integral
are replaced by one and their contribution summed geometrically.
Terms above the upper cutoff are dropped. The current weight is one.

- `results.csv` contains 119 records including zero noise. A zero sign
  denotes no perturbation at that index. Empty fit columns indicate an
  unused fit. Absolute and scaled errors compare each estimate to the
  exact \(s\).
- `summary.csv` selects the largest absolute error among the tested
  sign corners for each grid and method. There are four corners for
  extrapolation and two for each other method. The comparison does
  not optimize over interior perturbations.
- `checks.csv` reports 70 comparisons of the true and final fitted
  paths at quadrature spacings 0.30 and 0.22. The largest difference
  in the recorded means or \(j_1\) was below \(1.43\cdot10^{-16}\).
  At most 256 steps, an independent direct calculation uses convex
  L1 history sums and a matrix solve at each node. The maximum
  discrepancy in any state at any row over 32 such paths was below
  \(1.56\cdot10^{-15}\). A zero direct count means no direct comparison
  on that level. The largest terminal fit residual divided by the
  applicable noise radius was below \(1.26\cdot10^{-8}\). These are
  numerical cross-checks in double precision.

## From order estimates to the two predicted targets

After `run.py --check`, run `python3 -B targets.py` in this directory to compare the two reference files. To regenerate these two files in a separate copy, run `python3 -B targets.py --write`. The program uses the included archive in ../replication, the profile evaluations in ../benchmark, Bash, a C++17 compiler, NumPy, SciPy and mpmath. It inserts the test law and its derivative into the reference codes in a temporary directory. The trial forward solver in history.cpp is separate from both reference codes.

- `targets.csv` records the independent right-Radau and L1 reference calculations at 8, 12 and 16 panels per doubling, with history spacings 0.25, 0.19 and 0.15. There are 21 rows. The maximum covers all four state blocks. At j = 6, 8, 10 the scan includes every row through time one. At j = 12, 14, 16, 18 it covers the first M rows. The continuous amplitude always uses T = h^(-2).
- `transfer.csv` includes the 119 scalar estimates and the additional 21 one-update cases (method second_update) at the same second-mean perturbations as second_invert. The last two columns are absolute deviations from the 16-panel results. For each target we check the corrected prediction using both a direct evaluation and a convolution. The search uses 76 scalar indices at order one half.
- Figure 3 shows the maximum over sign corners at each level for four methods using the common radius. Table S9 shows the errors in the scalar argument for all six methods, separating the larger radius used when the second coefficient is supplied. All zero-noise controls are retained in the files.


## Single-trajectory correction at each fitted time

Run `python3 -B single.py` in this directory to verify 63 affine corrections
and 56 paired predictions. Run `python3 -B single.py --write` to replace
single_fits.csv and single_predictions.csv in a disposable extraction.
The inputs are checks.csv, results.csv and targets.csv. The corrected
profile is evaluated directly and by convolution. The reference values,
observation times, signs, noise levels and scan horizons match the
corresponding full fits. The scalar slope uses a power series reciprocal
with FFT products and coefficient doubling. The first 512 terms are
cross-checked by direct recurrence.

Run `python3 -B single_audit.py` for the printed comparisons using
the archived files. It counts the trial network calls by subtracting
one reference, ten finer spacing checks, nine repeated terminal checks
and eighteen initial endpoint tests at each level from the total calls
reported by run.py. This counts the endpoint evaluations within Brent's
method. Solver counts depend on the machine and library versions. The
observed secant ratios measure finite differences at the two signs,
without controlling all intervening derivatives.


## Explicit recovery with observed logarithmic locations

Run `python3 -B explicit.py` from this directory after the fit and reference calculations. Use `python3 -B explicit.py --write` only to regenerate the two CSV files in a separate copy. The program uses the supplied means in `checks.csv`, reference values in `targets.csv` and exact argument values in `results.csv`. It requires NumPy, SciPy and mpmath. No forward solve is repeated by this script.

The same seven levels and sign cases give 56 further prediction pairs, including zero perturbations. For the noise-based rule take the prefactor to be 0.01. The rounded row is M for the known second coefficient, and k for the unknown coefficient, with the later row equal to M. These comparisons evaluate the explicit late-mean formula directly at the two designs on every finite grid, without an asymptotic cutoff. All observed means and logarithm denominators are tested for positivity. Two-point extrapolation uses the two *perturbed* logarithmic locations. The known-coefficient method uses the larger radius. The reference scan lengths are unchanged.

The code cross-checks both corrected targets in binary64 against a separate 60-digit calculation of the scalar estimator and all 76 signed coefficients from their recurrences, starting with decimal means and reconstructing the noise radii and first mean. The higher precision calculation checks arithmetic on the supplied inputs. It does not increase the precision of the numerical trajectories.
- `explicit.csv` contains all 56 rows. Empty columns indicate that no early mean was required. The last two columns show absolute deviations from the same reference values as in `transfer.csv`.
- `explicit_summary.csv` gives the 14 level and method combinations. Each error column takes its own maximum over nonzero sign corners. The largest errors need not be attained at the same corner.


## Matching a prescribed pair of tail coefficients

Run python3 -B alignment.py for the examples in Appendix H.10. The scalar
design equation is solved at 50 and 80 digits and checked by bisection
in the original implicit balance. The two estimates of the ratios agree
to within 1e-45. These are numerical checks of the nominal design.

Run python3 -B alignment_test.py for the six continuous-trajectory tests
or add --write to regenerate alignment.csv on a separate copy. Dependencies
include mpmath, SciPy, NumPy and g++ with C++17. The program reuses the
independent right-Radau implementation in the archive in ../replication
and inserts the oscillatory law and its derivative in a temporary copy.
It uses degree seven, depth 118 and 20, 28 and 36 panels per doubling.
The law is the one used in the long-record test except that sin(r) is
replaced by sin(r^2/4). The nominal order uses the same two known
coefficients and omits the oscillatory remainder.

Here h = 2^(-k) for k = 36, 72, 144. At each h use two critical L1 means
computed at 65-digit precision. The first is exact from the model.
The design limit uses the limiting ratio theta_infty. The design aligned
uses the ratio giving zero logarithmic distance to row one. Both have
z = 1. Reuse the explicit residual for both. The columns Z20, Z28, Z36
give the continuous amplitude at that design's own target time, and
spread is their largest pairwise difference. L2dev and L2noisy multiply
the absolute deviations from Z36 by L squared. L2dev is clean. L2noisy
uses the larger deviation for perturbations plus and minus 0.01 sqrt(h)
divided by L cubed in the second mean. Numerical agreement across the
three resolutions is not a rigorous error enclosure.
