# Record selection without a noise budget

From the source root run the commands below with Python assertions enabled.

```sh
python3 -B blind/indices.py
OPENBLAS_NUM_THREADS=1 python3 -B blind/run.py
```

The first test uses exact integer row calculations. The second solves all trajectories again and compares the three archived CSVs. It requires Python 3, NumPy and a C++17 compiler on Linux. The generating environment used Python 3.12.16, NumPy 2.3.5 and g++ 14.2.0. The compiler defaults to g++ and can be changed with CXX. It builds in a temporary directory. Use `--write` in a disposable extraction to regenerate the CSVs. The full replay took about one minute on one CPU in the original environment.

## Mesh and data

The fifteen pairs (p,M) are in DESIGN in run.py. The mesh index p here is m in the paper’s experiment. The step is h = 2^(-p), x = sqrt(h), L = p log 2. The record length M need not grow with p. The critical experiment has z = 0, propagation number 1, and matching ratio T h² = 1. The test solves the first M discrete steps. It does not solve to T or evaluate a fixed-interval maximum error.

Use the two-node graph with W₁₂ = 2 and W₂₁ = 1/2, zero diagonal, Q the identity and G = 0.6 Id + 0.4 W. All three rates g, ξ and δ are 1. The incidence parameters a and κ are 0.2 and 0.3. Initially I = (0.4,0.1), S = 1 − I and R = B = 0. Then j₀ = 0.23. The law at zero is α = 1/2. For positive feedback and r = max(2,log(1/b)) set

    Φ(b) = 1/2 + [−0.10 + 0.16/r + 0.04 sin(r)/r²]/r.

The simulation checks that the true orders are in [0.4,0.6] and all positive inputs queried in true and trial solves have logarithm greater than two. Trial orders use 1/2 + a/r clipped to [0.2,0.8], with trial tail parameter a and d = 0. The true tail coefficients and the radius never enter the selection function. The true scalar used for evaluating errors is s = L [Φ(b₁) − 1/2] with b₁ = 0.23 Γ(3/2) x / (1+Γ(3/2) x). The first mean comes from the exact model.

## Design and selector

For each nonzero A in {1,8,32,64} the radius is A x M^(3/8)/L². At each distinct queried row add the same signed radius to both feedback coordinates. All other state coordinates are unperturbed. A sign pattern is shared by the candidates. Enumerate all such patterns and include one zero-noise control per design. Only the queried means are needed. This design uses γ₀ = 3/4 in the admissible budget. The largest tested perturbation reaches about 47.45 percent of one queried mean.

For k = 2,…,floor(log L), form the two rows specified in the paper, using integer powers and integer root extraction for floors. If M = 2 use the single fit at row 2. Otherwise extrapolate the two trial fits linearly in 1/Rᵤ, Rᵤ = (L − log u)/2, to 1/r₁. Multiply by L/r₁. Each fit uses the integer brackets starting at [−1,1] and bisection to width L^(−2). Repeated forward solves at the same row and trial coefficient are cached. No bracket failed in the reported runs. The rule chooses the smallest k whose estimate differs from each subsequent estimate at index l by at most l⁴/L². All choices use only the noisy means and the known model and design. The entry for a zero perturbation is a separate test, never a selection input for a noisy record.

## Numerical checks and files

The C++ solver stores the scaled increments of I, R and B relative to their initial values. It eliminates S by conservation. It evaluates the full L1 history with increment weights, choosing the order from the preceding feedback mean at every step. The separate NumPy solver uses direct convex weights and solves the three-by-three S,I,R systems. Both use binary64 arithmetic on the scaled variables, so terms of size x in order-one quantities can be lost at fine levels. Agreement between implementations is a numerical check. It does not certify roundoff, recover terms below machine precision or bound the error on the full noise box.

- trials.csv gives the 15 exact-input controls and 1,408 noisy results. Each row lists the mesh p, M, largest candidate N, multiplier A, unscaled radius epsilon, distinct queried rows and their signs in the same order, chosen index K, true and estimated s, scaled absolute errors L²|Δs| for the selected, first and last candidates, the largest relative perturbation at a queried row and all candidate values. A blank candidate column lies outside the tested range.
- summary.csv gives counts and maxima within each (p,M,A) group. Each error column is maximized separately over its own sign patterns.
- checks.csv gives the largest difference in b/x over all steps of each trajectory between the two independent histories. The comparisons use the true law and the two trial coefficients ±1/8 for all 15 designs. The largest difference was below 1e−12. The replay uses combined relative and absolute tolerances of 1e−9 and 1e−10 on numeric fields and zero absolute tolerance for epsilon. Labels, signs and indices are compared exactly.

In these 15 designs the later row is M whenever two rows are used. The supplemental test in indices.py covers both active and inactive upper cutoffs, including records with M = 2^(p−ceil(sqrt(p))). It checks 120 triples (p,M,k) in each information class, with known-coefficient exponent η₀ = 1/4 or unknown-coefficient exponent γ₀ = 3/4. All checks of powers, row order, time bounds and logarithmic gaps use integers. These checks involve no synthetic trajectory.
