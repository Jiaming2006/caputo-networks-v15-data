# Independent two-step and measurement checks

Run in the source root with Python, mpmath, SciPy and NumPy. With the option shown, these commands regenerate values in memory and compare them with the supplied CSV files. Without the option they replace the corresponding CSV files in a working copy.

```sh
python3 -B precision/signals.py --check
python3 -B precision/known.py --check
python3 -B precision/input_error.py --check
```

- signals.py uses closed elimination for the first spreader state, the second mean equation, and a high-precision scalar solve in the factor variable. It uses no trajectory data. The 78 records cover two laws, 13 meshes and three noise powers. The two precisions are 60 and 90 decimal digits. Inputs of opposite signs test the largest linear gain. No maximum over a time grid is computed in this check.
- known.py reconstructs the exact first mean from the model at known order. Only the second mean is perturbed. The 540 trials each compare the ratio, update and complete inversion. The 1620 records contain absolute factor changes and, for the two logarithmic laws, absolute changes in both corrected predictions. The raw ratio in the corrected formula is a diagnostic.
- input_error.py holds both means fixed and perturbs the model input by plus or minus 0.01 times its exact value divided by the square of log(1/h). Its 360 records cover the update and full inversion. The script checks the exact perturbation identity in H.6.
