# Further checks of the predictions

Run from this directory on a working copy. The scripts write CSV files. NumPy, SciPy and pandas are required, together with g++ for the long records. Keep Python assertions on.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B verify.py ../reproduction
python3 -B firststep.py
python3 -B crossing.py
python3 -B paired.py
python3 -B prefix.py
python3 -B prefix_errors.py
python3 -B endpoint.py
```

The first command reconstructs the first two numerical observations from the network definition and recomputes the predictors against the supplied reference values. The main inputs in Table 1 correspond to the primary A+B subset of groups.csv. The controls include extra designs. Overlap between designs is retained in each group. The three win counts refer to strictly smaller absolute deviations in Z, E and both at once. The ratio with profile corrections is a diagnostic.

For Table 2, paired.csv reports the parameter errors and prefix_errors.csv reports deviations from the maximum normalized nodal error over the observed prefix. Both resolutions cover all eight components of the first M steps, with no inference about the remaining nodes. The two-step methods use two noise signs at the second mean. The direct formula uses all four sign pairs. These are corner tests. In earlier file labels H.2 and H.3 denote the one-trial and direct estimators.
