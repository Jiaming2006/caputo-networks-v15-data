# Several meshes and a fixed observation horizon

Run `python3 -B fixed/replay.py` from the replication root with NumPy installed.
The default run recomputes and compares both CSVs. Adding `--write`
regenerates them. The two checks concern observations only. They measure
neither the long-time amplitude nor the maximum nodal error.

## Design and columns

The two-node graph and all parameters follow the subsection on several
meshes. Set z = δ = Th² = 1, h = 2^(−k), λ = 1 − √h. Use the same λ
at the three spacings Δt = h/2, h, 2h. The code sums all L1 lags in
each row and eliminates R and S from the local linear systems. It stores
the full eight-component increment from the initial state divided by
√Δt. Positive means at rows 1 through M−1 determine orders for rows
2 through M. The initial order is 1/2. The direct calculation uses
binary64 arithmetic. At k = 144, λ rounds to one. The analytic check
below applies to both exact and rounded values.

* `shrinking.csv` takes k = 18, 36, 72, 144 and M = k. Three laws
  have constant multipliers 0, 1 or 2 at all four centers.
* `sequential.csv` takes k = 12, 16, 20 and M = 2^(k−10)/ratio.
  At each level three continuations use multipliers 0, 1 or 2 at the
  current and all remaining centers. Past multipliers are frozen at
  2 for k = 12 and 1 for k = 16. These illustrative choices test
  independence from unrevealed coefficients. They do not implement
  the predictor-dependent selection in the proof.
* `ratio` is Δt/h. `rows` is M. `clearance` is the least distance of
  a logarithmic input to any varied support. `old_hits` counts tested
  inputs inside previously fixed supports. The next two columns give
  the maximum differences in scaled states and orders relative to the
  first continuation. The final two columns compare the first
  continuation against a separate control with every multiplier zero,
  in unscaled state and order units. The replay also checks conservation
  of the three population fractions at every node and time.

## Analytic bound for all tested inputs

The supports are disjoint intervals [R_k + 2.10, R_k + 2.60] with
R_k = k log(2)/2. If H(x) = 0.001 [1−16(x−2.35)²]_+^8, then
sup |H′| = 0.064 (14/15)^7 / √15 < 0.0102. On the supports,
0.02 r > 2 sup |H′|. Thus the order is nondecreasing in b, including
the constant extension for r ≤ 1. All coefficients between zero and
two give 1/2 ≤ q ≤ 0.522. All rows have t = n Δt ≤ 2^(−10) and
Δt ≤ 2^(−11).

The L1 derivative of √t is at least
t^(1/2−q)/Γ(1−q) ≥ 1−q ≥ 0.478 by the minimum kernel weight and
Γ(2−q) ≤ 1 (log convexity). The mean input j is at most 1.1 from
feasibility and the column sums of G. Comparison therefore gives
b(t) ≤ 3√t. For n ≥ 2 the preceding mean is at most 3√t, so
r ≥ log(1/t)/2 − log 3 ≥ 2.367. Hence

    (q−1/2) log(1/t)
      ≤ (0.02 + 0.002/2.367²) / (1/2 − log(3)/(10 log 2)) < 0.06.

We show that the first positive mean b₁ is minimal. At any running
minimum of a spreader coordinate its equation and initial weight imply
I_i ≥ I_i⁰/(1+Γ(1−q)t^q) ≥ I_i⁰/(1+1/(32·0.478)).
Consequently j ≥ j₀/(1+1/(32·0.478)), j₀ = 0.23. If a later running
minimum among positive means were below
b₁ = Γ(3/2)√Δt j₀/(1+Γ(3/2)√Δt), its mean equation would give
D^q b = j_previous − b > 0.91 j₀. Yet the positive history weights
give D^q b ≤ a_(n−1)(q) b₁/(Γ(2−q) Δt^q). Since
a_(n−1)(q) ≤ (n−1)^(−q)/2, the latter quantity divided by j₀ is at most

    Γ(3/2) exp(0.06) · 2^0.022 / (2 (1−1/e)) < 0.76.

Indeed √Δt · ((n−1)Δt)^(−q)
= (n−1)^(−1/2) · t^(1/2−q) · (n/(n−1))^(q−1/2),
and Γ(2−q) ≥ ∫₀^∞ min(x,1) exp(−x) dx = 1−1/e. This contradiction
shows b ≥ b₁ at every positive row.

It follows that every logarithmic input satisfies

    log(1/b) − R_k
      ≤ −log(j₀ Γ(3/2)) + log(2)/2 + log(1+Γ(3/2)√(2^(−11)))
      < 1.957.

The current and all future supports are therefore more than 0.14 away.
For the shrinking records, earlier supports must also be excluded. At
k ≥ 36 the upper bound b ≤ 3√t with t ≤ 2 k h gives

    log(1/b) − R_(k/2) ≥ k log(2)/4 − log(2k)/2 − log 3 > 3.00,

since the right side increases from k = 36. All earlier supports are
therefore more than 0.40 away. Row induction proves exact equality
within every tested triple without relying on a floating-point zero.

## Location check with unspecified second coefficient

The independent command `python3 -B fixed/unknown.py` requires mpmath.
Add `--write` to regenerate `unknown.csv`. It tests the reference input
locations for Appendix G, without time integration. Use the same graph
with δ=1, critical observations and M=3. Set c=−0.10 and d=c₁=±0.16.
At h=2^(−k), k=32,64,…,2048 doubling at each step, solve for T so that
D₂(0)=0. Then recompute the reference root and second L1 input for
each d at that same T. The four designs use z=z* (cancel), z*+1/R
(inverse), z*+1/√R (sqrt) and 1 (positive), where z* is the exact
cancellation value −0.47152357728647… and R=k log(2)/2. The columns
`trigger`, `R2_gap`, and `R2_residual` are R|B₂|, R²D₂(d), and
R²D₂(d)−d R B₂, respectively. All 56 absolute scaled residuals are
under 0.488. The scalar root equations are solved with 80 decimal
digits and checked to absolute residual below 10^(−64). These
finite checks complement the uniform expansion in the proof.
