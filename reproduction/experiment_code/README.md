# Original two-node experiments

The baseline labels refer to Figs. S1, S3, S4 and S6, Tables S2, S4, S5 and S8, and data for Table S3. See the parent README for other experiments.

Run commands from the `reproduction` directory. The `figures` output directory is created by the plotting script. The `experiment_code`, `figures`, `graphs` and `replication` directories are siblings. The included `replication/Caputo_L1_audit/` contains the original solver code, inputs, controls and tables for the original two-node and positive-feedback experiments. No separate project files or network access are needed once the software dependencies are installed.

## Verify the package without rerunning the equation solves

```sh
python3 experiment_code/replay.py --check
```

This checks the file hashes in a temporary copy, validates the archived tables and reconstructs five core table fragments and four vector figures using supplied fine-grid and graph records. All temporary files are discarded. It requires Python, NumPy, Matplotlib and a working pdfLaTeX installation with PGF, Latin Modern and the AMS packages. The quick mode checks the supplied graph and slope records. Leave Python assertions enabled.

## Repeat the full computation

```sh
python3 experiment_code/replay.py
```

The full calculation uses x86-64 Linux, Bash, GNU g++ with C++17 support, and Python 3.12 with NumPy 2.3.5, SciPy 1.17.0, mpmath 1.3.0 and Matplotlib 3.10.8. A sufficiently wide `long double` is necessary for the very small auxiliary cases in the original audit. Use a Python environment with these packages. To set one up, for example, run the following before the full command.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy==2.3.5 scipy==1.17.0 mpmath==1.3.0 matplotlib==3.10.8
```

Allow 8 GB RAM and roughly 15 to 60 minutes on a recent workstation as a planning estimate. Runtime depends on the processor. The main solver defaults to one worker per stage. The graph solver defaults to two, adjustable via GRAPH_THREADS. The script creates and prints a fresh `replication/rerun-*` directory. The original numerical inputs are not changed. Inside each run the working copy of the `Caputo_L1_audit` directory contains the compiled solvers, full data, controls and logs. The new `experiment_code` directory contains the extracted tables and recalculated metrics, and `figures` contains four vector PDFs. A difference in the reported table rows stops the script for review.

The script first runs the separate graph experiment in a copy of graphs/, then validates the original archive before running its `run_all.sh` in the extracted copy. This stage includes the independent endpoint, direct summation and exact-solution controls. Then `replay_short.py` recomputes the 194 short-time L1 scans, Radau references and continuous far amplitudes. Next `replay_matched.py` recomputes the 156 paths, their prefixes, short references and residuals, and checks the amplitudes against the `Z_finer` columns. Both stages use history spacing 0.22. The coarser long runs in the original archive are excluded from the matched results. After extraction, `slopes.py` recomputes the smooth-law calibrations and `reproduce.py` generates the numerical rows and figures. Last digits can depend on compiler and numerical libraries. These checks measure numerical consistency and provide no interval bounds for the nonlinear trajectories.

## Rebuild the tables and figures

To regenerate only the tables, metrics and figures in place from the supplied CSV files, run the following command. This replaces the generated files in the source tree.

```sh
python3 experiment_code/reproduce.py
```

This reads the supplied CSV files, checks the data, recomputes the scalar sequences and predictions, and writes the following paths relative to `experiment_code/`.

* pair_rows.tex, comparison_rows.tex, continuous_rows.tex, matched_rows.tex and noise_rows.tex contain the rows for Table S2, part of the comparison in Table S3, and Tables S4, S5 and S8. Table S2 selects the two critical cases A and B at k = 24 and c = 1. Its limits use the analytic factors, independently of the sampled trajectories. The additional check in check_print.py reconstructs the coefficient by the step recurrence through j = 76.
* continuous_metrics.csv and matched_metrics.csv contain case-by-case estimates and percentage discrepancies with the observed quantity as denominator. A nonpositive radicand leaves the inverse prediction blank.
* comparison.csv records each pair of percentage deviations behind Table S3. Each prediction uses either the unit factor or the factor calculated from the feedback observations. The reference is the same variable-order solution in both columns. The observed error is the maximum over the full short grid. The two predictions change the leading formula, not the discrete evolution.
* Table S3 separates 90 primary A–C cases and 18 smooth controls. Its source data use the 108 primary combinations and the 81 combinations of the dense window. Nine combinations occur in both grids. Each median is computed from the individual entries of the stated group, with both central values averaged for even group sizes. Counts describe deterministic settings and carry no statistical independence assumption. Read this table separately from Table S5, which uses coarser steps and long-time L1 amplitudes.
* The last check in check_print.py computes the factors from both raw means, uses the rationalized amplitude formula, and evaluates the error sequence by direct scalar convolution through index 76 or 3171. It checks all cells and the pairwise comparisons before rounding. The cross-check at k = 8 joins matched and continuous amplitudes by law, k, z and c.
* Fig. S3(b) plots k = 6, 12, 18, 24, 48, 56, 96, 104, 192 and 200 on a linear axis. The auxiliary records use the critical amplitude and the first two means only. No fixed-interval maximum is pooled across different short horizons.
* The vector files in ../figures/ are inverse.pdf, window.pdf, cancellation.pdf and graphs.pdf. Small PDF byte differences may result from a different TeX installation.
* perturbations.csv gives 40 deterministic pairs with both error signs, on the primary critical law A trajectory for each k. Perturbations affect only the observed means.
* Run python3 experiment_code/slopes.py from the source root to regenerate slopes.csv with mpmath at 55 and 85 decimal digits. These ten pairs use the two smooth benchmark laws and analytic L1 weights. The first three states per node are solved by linear algebra and the feedback equation is solved separately. The values of simple and adjusted are the uncorrected and corrected slope estimates in Proposition 7.3.
* The graph inputs, solver and diagnostics reside in ../graphs/. The quick mode reads those tables. The full mode regenerates them.

The columns `b1_direct`, `b2_direct` and `M_direct` come from a separate elimination of the first two linear updates with the analytic L1 weights. The `diff_direct` column records the absolute difference between this estimate and the measured two-step factor.

The two families use different far fields. In both, `M` uses the first two L1 feedback values at the window parameter and `Enorm` is the maximum over all nodes and all eight components, divided by 0.4 times the initial power of the step. The scalar certificate determines only the cutoff in the predicted coefficient.

* `continuous.csv` and `short_check.csv` cover 194 cases with a continuous far field. The 108 primary runs have fixed short endpoint 1 and time factor 1. Additional window samples, eight cases with fixed short endpoint 2^(-52), and six auxiliary critical phase samples have separate roles. The additional phase points use the two feedback values and continuous far field. Fig. S3(b) shows k = 48, 56, 96 and 192 from this set. The text also discusses 104 and 200.
* `identifiers.csv` identifies 156 matched trajectories. `matched_check.csv` gives the far amplitude and prefix errors obtained with history spacing 0.22 throughout each run. Each prefix is compared to a separately computed short trajectory. The three equation residuals come from direct history sums at 1, T/2 and T.
* `crosscheck.csv` and `peak_check.csv` compare the Radau reference against a separate endpoint solver. `direct.csv` records uncompressed L1 sums and a refined continuous reference for the three sensitive inverse calculations. `positive.csv` contains the exact-solution test.

## Audit the printed observations

Run `python3 experiment_code/check_print.py` to check the rounded numerical claims against the shipped records and to check the half-order displays against integer enclosures. The script also checks that the 12 noncritical auxiliary cases in the original archive where double precision lost the parameter offset are absent from the paper's two sets.

A full replay of the historical archive will print two `DIFF` lines from `compare_report.py`. This check is against a preliminary six-decimal report. The independent recalculation gives 0.3437064601608057 at k = 56 and 0.3147824954293447 at k = 192 for law C at criticality. The displayed values in that older report rounded incorrectly. The records used to generate Fig. S3(b) keep the recalculated values at full precision. The two messages are expected in the original historical comparison. The manuscript checks use the corrected records.

### Worker isolation for trajectory replays

The two replay drivers use separate processes for the compiled Radau sampler. The existing REPLAY_THREADS setting counts worker processes. One worker is the default. Use two or more only if memory permits. This isolates the per-call ctypes signature setup of the original reference implementation and leaves all quadrature, solver and output parameters unchanged.
