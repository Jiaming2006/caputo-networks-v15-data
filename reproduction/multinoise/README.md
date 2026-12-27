# Deterministic coordinate noise on finite prefixes

From the source root run

```sh
python3 -B multinoise/verify.py --check
```

The program uses Python and mpmath (tested with 1.3.0). It solves all histories from scratch, uses no trajectory files and compares the output with the 144 archived rows. Running without `--check` writes the CSV. Leave assertions enabled.

## Model and data

The graph is the paper's two-node example with W₁₂ = 2, W₂₁ = 1/2, zero diagonal, Q = Id and G = 0.6 Id + 0.4 W. The removal, return and feedback decay rates are all 1. The incidence parameters are 0.2 and 0.3. Initial spreader fractions are (0.4, 0.1), initial R and B are zero, and S = 1 − I. Use α = 1/2, h = 2^(-k), L = log(1/h), x = h^α, T = h^(-2) and λ = 1 − zx with z = −1, 0, 1. For b > 0 let

    Φ_v(b) = α − α log(v) / max(2, log(1/b)).

Set Φ_v(0) = α. On each of twelve levels k = 12·2^ℓ, ℓ = 0,…,11, compare v = 1 − 1/L with v = 1. The program solves only the first 16 steps. It scans the entire observed prefix of length K = 2, 4, 8 or 16 and all eight state coordinates. K here denotes an observation count, irrespective of the quadratic coefficient in the amplitude equation.

- `delta_v` is the distance 1/L between the two parameter values.
- `gain` is the maximum absolute entry of the difference of the two prefixes divided by x times delta_v. The columns `peak` and `coordinate` give its one-based step and component in the order S₁, S₂, I₁, I₂, R₁, R₂, B₁, B₂.
- `limit` is the analytic limit below and `relative_gap` is the absolute relative difference from this limit.
- `midpoint_radii` is the smallest equal coordinate radius allowing both prefixes to give the same data, in units of x/L². It equals gain times L/2 because the common observation may be their midpoint. The first step is identical for both parameters.

These are sensitivity calculations on changing pairs of laws. The nested intervals in the proof yield a fixed law. No true long-time amplitude or full-interval error is computed here.

## Limit and precision

For each fixed positive index i let r_i = log(1/b_h^i). Over a small closed v interval ending at 1, the finite-step estimates give r_i = αL + O(1) and ∂_v r_i = O(1). For j ≥ 2 the selected order thus satisfies

    ∂_v q_j = −α/(v r_{j−1}) + O(L^(-2)).
    Δ_j / x → Γ(2−α) v,       ∂_v(Δ_j / x) → Γ(2−α).

The latter follows by differentiating log(Δ_j/x). Each fixed history weight has derivative O(1/L) in v, and the split field derivative is O(x). Differentiating the scaled step recurrence and inducting from the v-independent first step gives ∂_v[(X_h^j − X⁰)/x] → β_j f₁(X⁰) uniformly, where

    β₁ = 0,
    β_j = Γ(2−α) + sum_{i=1}^{j−1} k_i(α) β_{j−i}.

Consequently each shrinking secant has the same limit. The limiting prefix gain is 0.4 times the maximum of β_j over j ≤ K. At k = 24576 the largest relative difference across all four lengths and three positions is below 2.43e−4.

The 50-digit computation uses the convex history weights and eliminates two state variables by conservation and the R equation. The 80-digit calculation uses the original L1 increment differences and direct 3 by 3 LU solves. Both work with initial increments divided by x and recompute the order on every step. Their largest discrepancy over all scaled states is below 3.63e−48. At large k the corrections of order x in λ and in order-one state values can fall below arithmetic precision. The calculations retain x as a separate scale and do not resolve side-to-side differences below that precision. Agreement between the runs measures numerical sensitivity.
