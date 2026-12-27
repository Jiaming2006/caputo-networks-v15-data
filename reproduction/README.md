# Computational baseline

This folder contains the baseline datasets and regeneration scripts. Table, figure and equation numbers in these subdirectories refer to the original numerical studies. For the present tables use the checks in the root README.

Run checks before rebuilding any packaged files. Keep Python assertions enabled. The version used for the computations was Python 3.12 with NumPy, SciPy, mpmath and Matplotlib. Rebuilding vector graphics needs pdfLaTeX, PGF, Latin Modern and the AMS packages. Solver regeneration needs Bash and a C++17 compiler. No network connection is needed after dependencies are installed.

```sh
python3 -B check_all.py
# Additionally rederive all 25 scalar certificates, including order 0.94
python3 -B check_all.py --tail
# Also rerun the full record-length experiments, including the independent references
python3 -B check_all.py --tail --records
```

The driver checks SHA-256 digests, trajectories and scalar predictions, the 16-node comparisons, perturbation tests, high-precision checks and typeset numerical rows. It regenerates the eleven graphics in temporary directories. Their PDF bytes can depend on the TeX installation. The optional tail check rederives the integer certificates. The default checks use supplied trajectories. The --records option runs the growing-record, one-trial and time-alignment comparisons, including C++ builds in temporary directories.

## Regenerating numerical data

Use a disposable copy of the extraction. See each subdirectory README for dependencies and settings. Run from the source root, with single-threaded BLAS when comparing timings.

1. Run `python3 -B experiment_code/replay.py` for the core two-node solves, controls, matched trajectories and the 120 heterogeneous long runs. It copies the included `replication/Caputo_L1_audit/` to a fresh directory. For the separate half-order certificates use `python3 legacy/source/half_order_certificate.py` and `python3 legacy/minimax.py` inside a temporary copy of Caputo_L1_audit. The historical archive includes a preliminary rounding comparison documented in experiment_code/README.md.
2. Follow joint/README.md for the 36 separate 16-node full-grid comparisons and refinement checks. See graphs/README.md for the other networks.
3. Use refinement/README.md to regenerate the inversion comparisons, the 14 fine-prefix tests and supplementary figures. See tail/README.md for the rational certificates.
4. Run `python3 -B sharp_tests/replay.py` to solve the two-law example, phase offsets, two-sided tests and order-0.7 cancellation example. The script compares four CSV files and retests the Newton stopping criterion. See sharp_tests/README.md for the exact full-grid and prefix ranges.
5. Run `python3 -B benchmark/run.py` for the five estimators and noise boxes. Use `python3 -B benchmark/timings.py` to time each stage. See precision/README.md for separate 60- and 90-digit checks and model-input perturbations. Runtime measurements vary across machines.
6. Regenerate the growing-record tests with `python3 -B prefix/replay.py`. Run `python3 -B multinoise/verify.py --check` for the high-precision state sensitivity tests. See the two subdirectory README files.
7. Run `python3 -B growtest/run.py --check` and `python3 -B growtest/targets.py` for the seven noisy record lengths. The second program adds the explicit update, solves for both independent target values, and compares six methods. Run the additional scripts single.py, single_audit.py, explicit.py, alignment.py and alignment_test.py from growtest/ for the cost and alignment tests. See growtest/README.md.
