# Two-step prediction of near-critical amplitudes and L1 errors in Caputo networks

**Research data and computational code · v15-data.1**

These deterministic experiments test whether the first two feedback means predict a near-critical amplitude and the maximum nodal error. The files contain synthetic networks, numerical trajectories, reference calculations, deterministic sign perturbations, plotting programs and validation routines. No observed human data or external datasets enter the experiments.

## Start here

1. Extract into a new directory. Run `python3 -B verify_files.py` to validate all packaged files with the Python standard library.
2. Install the Python dependencies listed in `requirements.txt` if needed. Run `python3 -B check_tables.py`, `python3 -B validation_checks/coverage.py` and `python3 -B validation_checks/trajectories.py` to check saved outputs. These checks do not rerun the long trajectories.
3. To recalculate observations, follow the solver instructions below. Build plots and regenerate data in a separate working copy. Some scripts replace existing records.

| Area | Main inputs and outputs |
| --- | --- |
| Two-step predictions | `reproduction/benchmark/results.csv` and `summary.csv` contain per-case estimates and aggregates. `reproduction/experiment_code/continuous.csv` contains continuous reference values. |
| Accuracy on the full interval | `validation_checks/` contains interval coverage, maxima, replay records and independent endpoint tests. |
| Noise and partial records | `blind/`, `fixed/` and `validation/` contain row selections, deterministic sign patterns, prefix errors and precision checks. |
| Other network and endpoint checks | `cycle/` contains three-node tests. `endpoint/` contains Laplace quadrature data and reference calculations. |
| Printed precision | `reference_cells/` contains comparison values rounded for display. Use the original measurements for statistical analysis. |
| Solvers | `reproduction/replication/Caputo_L1_audit/` contains the baseline C++ and Python solvers in unpacked form. Read the local methods notes for conventions. |

The archive preserves all 186 original CSV files and one TSV byte for byte. The packaging update adds seven rounded comparison CSVs and adapts file access, validation and plot output paths. Neither a paper nor a manuscript source tree is needed. The ensemble labeled *primary* uses two order laws, three signed window positions and ten grid exponents. A prefix maximum covers the observed time steps and must be distinguished from an all-node maximum on the full interval.

## Environment and integrity

Use Python 3.12 on 64-bit Linux with NumPy, SciPy, pandas, mpmath and Matplotlib. The solver checks require Bash and g++ with C++17 support. The full fixed-time check needs at least 64 significand bits in long double. Plot generation requires pdfLaTeX, PGF, Latin Modern and AMS packages. Keep assertions enabled. Run from the root of a fresh extraction.

This distribution contains the numerical data, code and supporting instructions. Original numeric records are retained. Seven CSV files hold the rounded table values used by the verification scripts. Plotting scripts generate vector graphics locally. The previously nested solver archive is distributed as an unpacked directory. All checks run without access to a manuscript. References to table and appendix numbers identify the experiments. The full solver sources use their original local numbering. Run "sha256sum -c SHA256SUMS" from the archive root before running any script that writes output.

## Check the reported numbers

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B check_tables.py
python3 -B validation_checks/coverage.py
python3 -B validation_checks/check_limits.py
python3 -B validation_checks/independent_rows.py
python3 -B validation_checks/bisection.py
python3 -B validation_checks/precision.py
```

- The seven CSV files in `reference_cells/` hold the numeric values for comparison. See `reference_cells/README.md` for the schema. The checks use the supplied records for Tables 1, 2, C.1 and J.1, the 1,423 selection records in `blind/trials.csv`, and the signed tests and projection flags in `blind/targets.csv`.
- Table 1 covers 60 cases. The block check verifies that the 2,076 stored intervals cover all 134,217,600 positive time nodes exactly once within their respective cases. It reduces block maxima and compares both values and indices with two CSVs. The peak occurs at step one in 42 cases and step two in 18. The trajectory code in `reproduction/experiment_code/replay_short.py` scans all eight components. Checking the archive does not regenerate the trajectories.
- Table 2 reports maxima over the observed prefixes. See `validation/README.md` for the two independent quadrature resolutions, the four estimators and all tested sign combinations.
- For the two large records at noise multiplier 32, `independent_rows.py` solves the full network. The separate scalar check uses the binary64 initial forcing because the changes in its input at those meshes are smaller than the spacing of the initial state. Both enumerate the same 64 patterns per mesh. The reported fits take the midpoint after 19 halvings of the interval [−1,1]. The scalar check also tests 27 and 37 halvings. The table below gives the largest scaled absolute errors in the order fixed index 2, supplied radius, adaptive selection.

| (m, M) | 19 halvings | 37 halvings |
|---|---|---|
| (640, 1024) | 789.03 / 781.42 / 970.32 | 788.10 / 782.50 / 972.70 |
| (704, 8192) | 893.61 / 679.84 / 715.00 | 895.77 / 680.56 / 721.94 |

### Precision of the two-row extrapolation in Appendix H.4

The signed error is evaluated before taking absolute values or maxima. At each record length the fixed pairs involving k=2 and k=4 use four sign combinations, repeated 16 times each. The selector uses the shared measurements at all six distinct rows. The file validation_checks/dyadic.csv records the actual endpoints and midpoints after 19, 27 and 37 halvings. Running bisection.py compares every bracket to the stored values. To regenerate the file, run it in a fresh copy with dyadic.csv moved aside.

The second calculation uses a separate C++17 all-lag implementation with at least 64 significand bits in long double. For these two meshes the increment in the forcing is below machine resolution. The reduction to a scalar equation is checked against the full network by independent_rows.py at the prescribed precision. The C++ recurrence uses compensated sums and scaled increments. For each nonconstant row exponent, it evaluates the exponential correction to the half-order power by a degree-11 polynomial at an argument below 0.06 in magnitude. It checks the signs at the two endpoints of each final dyadic cell. To rerun on a working copy:

    g++ -std=c++17 -O3 validation_checks/row_precision.cpp -o row_precision
    ./row_precision > validation_checks/row_precision.csv
    python3 -B validation_checks/precision.py

The secant CSV contains each step, residual and the observed and unperturbed means in units of sqrt(h). Initial trial coefficients are −0.6 and 0.4. A fit stops at a zero numerical residual or at an absolute step below 1e−13 and absolute residual below 1e−14. A 16-step guard raises an error on failure. The audit compares the roots to all 72 bisection brackets and propagates a deliberate six-update truncation on the last row of the longer record. It tests 128 sign vectors and all 1,280 pairwise selector comparisons at each precision, and checks the table cells. The bounds on the stopping error refer to a root in a specified bracket. Floating-point agreement is separate from a rigorous rounding enclosure.

## Recalculate the experiments

Run these on a working copy. Some commands rewrite their local CSVs or plots. The first command verifies the baseline file digests, recomputes the integer certificates including order 0.94, tests the recorded predictions and rebuilds the growing-record examples. For the separate, larger task of regenerating the underlying trajectories, follow `reproduction/README.md`. This directory retains the numbering used by the baseline scripts.

```sh
python3 -B reproduction/check_all.py --tail --records
python3 -B cycle/cycle.py --jobs 3
python3 -B blind/indices.py
python3 -B blind/run.py
python3 -B blind/extra.py
python3 -B blind/targets.py
python3 -B fixed/replay.py
python3 -B fixed/unknown.py
python3 -B endpoint/check.py
python3 -B validation_checks/direct_endpoint.py
python3 -B contact.py
python3 -B diagnostics.py
python3 -B check_tables.py
```

The three-node calculation covers 12 noncritical cases and three critical controls at three resolutions. Figure 1 uses the paired data processed by `reproduction/display/plots.py`. Figure 2 uses `endpoint/laplace.csv` and `blind/summary.csv`. Plot bytes can depend on the TeX installation. Run the following on a working copy to regenerate both graphics from CSV inputs and compare the PDF hashes. The plot commands use Python, Matplotlib, PGF and pdfLaTeX. No external observations are required.

```sh
python3 -B reproduction/display/plots.py
python3 -B diagnostics.py
python3 -B check_plots.py
```

The two output files are `reproduction/figures/paired.pdf` and `reproduction/figures/diagnostics.pdf`. Older experimental drivers generate their own temporary numerical rows and plots. The display scripts write local output files. Compare these to the stored digests in `reproduction/generated_hashes.json`. A mismatch in a PDF digest alone does not imply a different numerical result.

## Additional verification for Appendices B, C and I

Run the following from the archive root. The first command compares the 194 short and 156 matched records with the independent replays of the same solvers in validation_checks/rerun_*.csv, including every peak index. It also checks the table's two-step discrepancies, Appendix I.1 and the all-lag results in Appendix I.2. The remaining commands regenerate the weighted sums and the endpoint calculation. The latter is quadratic in N.

```sh
python3 -B validation_checks/trajectories.py
python3 -B validation_checks/weights.py
g++ -O3 -std=c++17 validation_checks/c2independent.cpp -o fixed_direct
./fixed_direct
```

weights.csv records the signed gap 1−S_n/a_(n−1) and the corresponding limits by quadrature and beta integration. c2independent.csv stores N, the direct scaled endpoint value and absolute differences against the two printed quadratures in endpoint/laplace.csv. These comparisons measure numerical agreement. They are separate from the integer certificates.

To regenerate the short and matched series, copy reproduction/replication/Caputo_L1_audit into a fresh working folder, build the solvers and run the copies of the drivers there. For example, from the archive root use

```sh
work=$(mktemp -d)
cp -R reproduction/replication/Caputo_L1_audit "$work/"
cp reproduction/experiment_code/replay_{short,matched}.py "$work"
bash "$work/Caputo_L1_audit/build.sh"
python3 -B "$work/replay_short.py" "$work/Caputo_L1_audit"
python3 -B "$work/replay_matched.py" "$work/Caputo_L1_audit"
python3 -B validation_checks/trajectories.py "$work"
```

For the independent quartic reference, run bash "$work/Caputo_L1_audit/alternative/run.sh" after building the solvers. In alternative/compare.csv and compare24.csv select degree 4, level 96, laws A and B. The file rerun_quartic.csv stores the paired normalized nodal errors for j=1,...,4 and the paired normalized long-time amplitudes for j=2^(3k), k=20,24. All quoted comparison tolerances refer to the archived runs. Last digits may depend on the compiler and the platform.
