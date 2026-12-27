# Independent two-update comparison

Run the commands below from the unpacked source root with Python 3, NumPy and SciPy. No separate archive or network download is needed. Leave Python assertions enabled.

```sh
python3 -B benchmark/run.py
python3 -B benchmark/timings.py
```

The first command recomputes eight CSV files in memory and checks them against the supplied records. In a working copy, use `python3 -B benchmark/run.py --write` to regenerate the eight CSV files. The second command prints timings and includes a separate synthetic test of the corrected coefficients. The supplied `timings.txt` records one run. Elapsed times vary with the host and load.

## Input and scope

The experiment recomputes the estimators, inverse solves, first model input, error coefficients and summaries. It uses existing trajectories so that every estimator sees the same two measured means and the same independent reference values. See the parent README for continuous and L1 trajectory regeneration. This folder does not generate new continuous solutions.

* `../refinement/measurements.csv` contains 350 two-node experiments, including controls. Primary has 90 A–C and 18 D cases. Dense has 81 A–C cases, nine of them also in primary. Matched has 117 A–C and 39 D single-trajectory cases. The other groups are peak and tiny, with individually chosen short horizons. The 81 matched A–C cases at k=6 carry their individual weight in the pooled matched median.
* `../refinement/prefix.csv` has 14 A/B tests of the first 76 steps. Prefix errors are separate from full-interval errors.
* `../joint/joint.csv` supplies both observables for 36 matched 16-node tests. The denominator of E uses the critical vector field. The graph-only inputs are the 120 long-time measurements in `../graphs/graph_results.csv` on 16 and 120 nodes. These groups can share long trajectories. The graph-only E fields are empty. In this folder k always means minus log base two of h. For the graph-only input the source k is the exponent of T, twice our k.
* All tests have g and delta equal to one. The first model input j1 is reconstructed by independent 3 by 3 solves per node, using Q, W, the initial state and the known propagation parameter. Graph constants come from the packaged graph tables. For noisy two-node calibration the equivalent scalar elimination is used.

## Estimators and comparison files

Each row of `results.csv` is identified by group, tag and method. The methods are `ratio` (two means), `inv` (full decreasing-root solve by Brent iteration), `one` (one explicit update using j1), `zero` (one explicit update using j0 reconstructed from the first mean in place of j1) and `deb` (the explicit first-order bias subtraction using the two means). The initial order is known in the clean comparison. For root recovery we bracket s in [-0.30,0.30], clipped to orders in [0,1]. The generating law is used after prediction to check the order and factor. dM and dq are absolute differences from exp[-L(q2−alpha)] and q2, respectively. These compare recovery with the actual second-step factor, distinct from the asymptotic factor defined at h^alpha.

Z and E are the two leading predictions. Their percentage deviations use 100 times the absolute prediction difference divided by the absolute observed value. Columns marked corr insert the indicated estimate m and s = −log m into the two logarithmic corrections. For `ratio` this is a diagnostic of correction without factor refinement. Law C lacks the required logarithmic expansion and its corrected fields are empty. The smooth controls D and R admit the expansion with both coefficients zero. Fields j and jcorr give the first maximizing index of the corresponding prediction over the prescribed prefix. These indices are predictions of the scalar profiles.

`summary.csv` contains pooled medians and maxima by grid, law set and subset. k and z subsets use the displayed mesh exponent and window position. Empty cells indicate an inapplicable metric. `wins.csv` counts strict reductions of percentage deviation for paired cases, separately and simultaneously. Predictions and corrections are compared within each experiment. The medians need not rank methods by their number of paired reductions.

`diagnostics.csv` records the normalized endpoint residuals R(0)/b1 and R(1)/b1 and the one-step factor bound. For an order interval [l,u] spanning the clipped bracket and q0, use

    P = max of |digamma(2−q)| at the two endpoints
    B = max of |b2−k1(q)b1| at the two endpoints
    D = 1.13 [b1 k1'(l) + P B] / [h^alpha (j1−b2)]
    eta = D exp[L(u−alpha)] / L
    bound = eta |m1−M| / (1−eta).

The constant 1.13 majorizes the reciprocal gamma function on [1,2]. Indeed trigamma(y) exceeds 1/y by integral comparison. The quadratic lower bound for log gamma at 3/2 then gives exp(digamma(3/2)^2)/gamma(3/2) below 1.13. The checks require opposite residual endpoint signs, validity of the s bracket, and compare the bound with the actual difference from the recovered root factor when eta is below one. They are floating-point evaluations of analytic bounds.

## Deterministic errors

`perturbations.csv` contains five estimates for each of 2,160 perturbations. Start from each primary A–C observation and take both independent signs at each of three noise scales, with alpha known or determined from the first mean on [0.2,0.9]. Labels 0.75 and 0.5 denote 0.01 times h to that power. Label log2 denotes 0.01 times h^alpha divided by L squared, where L is the natural logarithm of 1/h. The original 1,440 cases are checked against `../refinement/noise.csv`. Quantities dm, dq, dZ and dE measure changes from the same estimator on exact input. Fields ending in pct compare with the observed trajectory. `noise_summary.csv` gives maxima and medians over 36 sign cases per level and method for leading quantities and 24 A/B sign cases for corrected quantities.

For calibrated order a, use the known lambda and T to set z to the original z times exp[(a−alpha)L]. Recompute the gamma factors, scalar coefficients and first input. Both normalized predictions are multiplied by exp[−(a−alpha)L] to put them in the original units, since T=h^(-2). Use a common prefix of 76 terms and repeat with the larger cutoff whenever J(a)>76. The difference is in `boxes.csv`, together with J(a), the interval diagnostics and the contraction estimate around each noisy observation using a half-width of 0.70 in s.

For the uncertainty box of radius epsilon around the noisy pair B,C, let lo and hi denote interval endpoints. Invert the monotone first-mean map at both bounds of B, or use the fixed known order. Evaluate j1 at both endpoint orders, using monotonicity in the tested parameter range. Then R0 is (loJ−2 hiC)/B and R1 is (hiB+h(hiJ−loC)−loC)/B. Form interval enclosures of M and q0 by positive division and monotonicity of k1 and log. For q0 in [qlo,qhi], bound gamma(2−q0) about the observed value by multiplying it by exp(±r), with r the larger endpoint distance times the largest endpoint absolute digamma. Positive interval division in the explicit update gives [vlo,vhi]. The larger distance from the observed update to either endpoint is vbound. The tests check the enclosure of the clean update separately from the error of approximating the exact root.

## Coefficient evaluation and timings

The scalar recursion for A is evaluated directly once per order. Write B here for the cumulative sum of A excluding the current index. Store c/G = A + m B. The linear response to the derivative of the weights is affine in m. Cache its two arrays, absorbing the constant digamma forcing in the slope. This leaves one convolution of A with the shifted log of c/G per evaluation. Each real FFT product is zero-padded to at least 2J−1 and truncated before the next product. `fft_check.csv` compares every entry against the direct triangular correction, and checks the maxima and peak locations for all applicable clean predictions, including overlapping groups. The comparison uses floating point. The exact scalar certificates in the sibling tail folder address the leading profile.

In `timings.py`, all entries are medians of seven timeit batches, with the batch size on each line. Factors use A at k=16, z=0, c=1. Both full solvers include bracket checks, with target s tolerance 1e−13. One and both full solvers receive j1. The separate first-step times use either the two-node scalar formula or batched node solves with initial contact rates and the network feedback matrix already assembled. The latter include building the three-by-three systems, solving them and multiplying the feedback matrix by the new I. Each profile call returns both predictions and the index of the predicted maximum, with order-dependent arrays precomputed. For a common workload, both orders use the same recovered factor from the half-order timing case. The J=3171 call measures cost at order 0.7 with that input. Preparation timings include the direct recursion and all FFT cache construction. No trajectory generation, file I/O, uncertainty tests or reference comparisons enter the timeit calls. Signed arrays are also compared on 19 synthetic factors from 0.60 to 1.50 at L=16 log 2.
