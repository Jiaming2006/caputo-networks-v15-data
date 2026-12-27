# Loss of first-order accuracy at fixed positive time

The proof in the fixed-time error example uses the actual L1 history, with the order selected from the preceding numerical state. The experiment independently checks the normalization, the growth of the scaled error and the signs in the kernel estimates. The numerical comparisons do not certify a divergence rate.

Run the following commands from this directory. Keep Python assertions enabled. The direct checks require Python 3.9 or later and mpmath. Full replay needs a C++17 compiler whose `long double` has at least 64 significand bits. Set `CXX` to the compiler path if needed.

```sh
python3 -B check.py --quick
python3 -B check.py
```

The first command reads the saved long runs and recomputes the direct sums and kernel moments. The second also builds the C++ solver in a temporary directory and repeats the accelerated solves. To replace the three CSV files in a disposable copy, use `python3 -B check.py --write`. No output files are overwritten by the two checks above.

## Experiment

Throughout, alpha and m both equal 1/2, j equals 1/4 and the final time T is 1e-5. Set beta = m j / Gamma(1+alpha), ell = -log(m) and h = T/N. For the positive feedback values visited in this test, the defining root always has r = log(beta/b)/alpha > 10. The C++ calculation enforces this branch and checks the residual of the exact log-gamma equation on every row. The reported scaled error is

```text
v_N / beta = N (b_h^N / (beta T^alpha) - 1).
```

For each lag l >= 1, the L1 increment weight has the integral representation

```text
a_l(q) = (1-q)/Gamma(q) integral exp(q y - l exp(y)) (1-exp(-exp(y))) exp(-y) dy
```

over the real line. This follows by integrating the Laplace representation of (l+s)^(-q) over 0 <= s <= 1. The lag-zero weight is exactly one. In `laplace.cpp` the two quadrature grids use steps 1/5 and 1/6 on [-100,4], with full endpoint weights for the truncated infinite trapezoidal sum. At each quadrature point y an accumulator carries every previous state increment with lag factor exp(-l exp(y)). The weights multiplying those accumulators use the current q on every row. The physical state is stored in units of beta h^alpha. The two grids test sensitivity to quadrature spacing at fixed truncation. Their difference is an empirical diagnostic, with shared errors possible.

The Python reference uses 60 decimal digits, scalar root finding and direct summation of second differences of powers times previous states. It shares no history approximations or solver code with the C++ runs.

## Data

* `laplace.csv` contains eleven independent grids. The columns give N, f_N = log(log(N/T)/log(1/T)), the two scaled errors, their absolute difference, the finer value minus alpha ell f_N and the secant slope of the finer values against f_N between successive rows.
* `direct.csv` gives the high-precision direct values at N = 32, 128, 256 and 512 and the absolute gaps from the two stored accelerated values. These gaps include CSV rounding.
* `kernel.csv` gives signed errors at q = 1/2, 9/16 and 5/8 for five row indices. With p = alpha - 1, sigma = 1/8 and M(p) = Gamma(1+p)/Gamma(1+p-q), the columns after n and q are N_q[1] - M(p), n^sigma N_q[i^(-sigma)] - M(p-sigma), sum W_i d_i - M'(p), sum W_i d_i^2 + M''(p), and the normalized interpolation residual R_n. The primes differentiate p. Every listed residual in the last column is positive.

The replay uses tolerances to allow for different floating-point libraries.
