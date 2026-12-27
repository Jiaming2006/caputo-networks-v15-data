# Extra branch tests

From the source root run `python3 -B blind/extra.py`. The program uses the dependencies in README.md and the supplied growtest/history.cpp. It builds a temporary copy with the paper’s true and projected trial order domains, leaving the archived solver unchanged. The C++ kernel reweights the full increment history with exponential sums. The optional `--write` flag regenerates extra.csv. The 31 independent input cases include three clean controls. Each noisy case uses one of the four sign pairs on the two distinct measured rows.

The graph, critical propagation number, order law, mesh notation, scalar target and selection rule are those in README.md. At each queried row the calculation solves the L1 network up to and including that row. No measured order enters a fit.

| Supplied information | p | M | Measured rows | A |
|---|---:|---:|---|---|
| Unknown c₁ | 12 | 640 | 25, 512 | 0, 0.01, 1 |
| Unknown c₁ | 14 | 1792 | 42, 1448 | 0, 0.01, 1 |
| Known c₁ = 0.16 | 30 | 65536 | 32768, 65536 | 0, 1, 16, 32 |

With unknown c₁, the radius is A sqrt(h M^(3/4))/L². Both designs give just one candidate k = 2. They exercise the j < M cutoff. At A = 1 the largest tested scaled errors are 22.2921 and 21.0290. At A = 0.01 the bisection midpoints coincide with those of the clean controls.

With known c₁, the radius is A min(sqrt(h M), h^(1/8))/L², equal to A sqrt(h M)/L² here. Each of k = 2 and k = 3 uses one measured row. Both sign pairs with opposite signs switch to k = 3 at A = 16 and 32. Every other case selects k = 2. At A = 32 and signs (−,+), the scaled absolute error falls from 231.1431 to 108.7345. At signs (+,−) it rises from 140.9643 to 153.4986.

The columns row1 and row2 give the sampled rows. The columns b1 and b2 contain their clean physical means, e1 and e2 the perturbation signs, and epsilon the physical radius. K is the selected candidate index. The last two error measures first_error and selected_error are absolute deviations from true_s times L². The field mesh_gap compares clean means at history spacings 0.30 and 0.22. The largest difference was below 1.5e−16. Both spacings gave identical fitted candidate values and selections. The field direct_gap compares the finer spacing against independent direct convex L1 sums and matrix solves through each full unknown-coefficient record. It is empty for the long known-coefficient record. Numerical agreement does not certify a bound over the noise box. Only scalar recovery is tested.
