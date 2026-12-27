# Two-step inversion and finite-mesh comparisons

Run from the parent directory in a working copy. These scripts overwrite results there. Keep the sibling experiment_code, replication, graphs, joint and figures directories. Use Python with NumPy, SciPy and Matplotlib and single-threaded BLAS. Display requires pdfLaTeX and PGF. The prefix solver also needs Bash and GNU C++17.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B refinement/compare.py
python3 -B refinement/other_graphs.py
python3 -B refinement/sensitivity.py --time
python3 -B refinement/fine.py
python3 -B refinement/verify.py
python3 -B refinement/display.py
```

## Choice of inputs

- `estimators.py` uses a, L, b1, b2 and j1 for inversion, with L = log(1/h). The two-node helper reconstructs j1 from the first model step. No order-law evaluation enters either root solver. The measured data are synthetic L1 means. Continuous samples have different asymptotics.
- `solve` uses the prescribed bracket in s and returns the factor, s and the bisection count. `solve_adaptive` finds the minimum from the monotone derivative ratio and brackets the decreasing zero, including the four double-root tests. A sign failure raises an exception. The selected zero is the true order asymptotically for a fixed admissible law. At a given mesh a physical order interval or other information may be needed. Use the endpoint margins of Section 7.4 and Appendix H.4 with noisy data. The floating-point routines assume representable input magnitudes and a resolved sign change.
- `compare.py` reads the two-node tables and the matched means from the embedded numerical archive. The 350 rows in measurements.csv include 194 continuous-reference and 156 single-trajectory settings. Some are controls. The primary and dense groups in summary.csv overlap in nine cases. The matched group includes 81 A–C tests at k=6 so its pooled median weights that mesh heavily. The per-mesh values are in levels.csv.
- Prefixes unit, ratio, inv, law and cor mean the unit factor, observed ratio, decreasing-root estimate, factor evaluated from the prescribed law and logarithmic correction. The last is tabulated for A and B. Percentages use the measured observable in the denominator. E in prefix.csv refers to the first 76 normalized errors. For all statements about full maxima use the corresponding fixed-interval scans.
- `sensitivity.py` generates branches.csv, noise.csv and domain.csv and optionally prints elapsed times in batches. The supplied benchmarks.txt records one run. The noise test uses all four corners of the measurement box at two scales. The bounds are analytic, while endpoint tests here use floating point. The domain test concerns inversion of the long amplitude, a different calculation.
- `fine.py` extracts and compiles the inner solver in a temporary directory. It compares two reference and history resolutions and records the first 76 nodal errors through their maxima, maximizing indices and refinement gaps. The new joint experiment in ../joint uses a different continuous solver.
- `verify.py` reconstructs the order with scalar Brent iteration and the first input by elimination, checks the two-node half-order coefficients by direct convolution, checks all reported medians and validates auxiliary data. `display.py` builds the two figures and comparison rows. See ../check_all.py for checks in a temporary copy.
