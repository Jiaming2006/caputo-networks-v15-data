# Heterogeneous directed-network panel

The results supply Fig. S6. See ../refinement/other_graphs.py for the inverse prediction and ../joint for the full 16-node short-grid test.

Run these commands in the directory containing this file. Python 3.12, NumPy 2.3.5 and GNU g++ with C++17 support were used on x86-64 Linux. No input archive or downloaded graph is needed.

```sh
python3 graph.py
python3 check.py
```

The first script compiles `network.cpp` into a temporary shared library and regenerates all five CSV files here. The default is two concurrent trajectories. Set `GRAPH_THREADS=1` for less memory use or `GRAPH_THREADS=4` for faster runs when several GB of RAM are available. The four-worker run took about 34 seconds on the test machine. The second script reads the supplied or regenerated tables and checks the graphs, eigenvectors, design, coefficients and diagnostics using NumPy alone. Keep assertions enabled.

## Inputs and units

The paper subsection gives the modular graph and initial-state formulas. Each graph has zero diagonal and positive directed weights for all distinct nodes. The mean row sum of W is one. Indices start at zero. All times, states and parameters use the dimensionless convention of the manuscript. In particular, incidence uses the factors 1+0.2 WI and 1+0.3 B, componentwise. The unscaled W enters the first denominator. Only the numerator uses the transmission matrix lambda QW / rho(QW). The feedback input is 0.6 I + 0.4 WI. The recovery, loss and feedback decay constants equal one.

* `W16.csv` and `W120.csv` are the weight matrices without headers.
* `nodes.csv` gives Q, the initial spreader vector, left and right Perron vectors and the feedback profile. The right vector has maximum entry one, and w transposed times v is one.
* `constants.csv` lists graph diagnostics. The spread of Hv/v is the maximum minus the minimum component of the ratio.
* `graph_results.csv` lists 120 trajectories. Columns d, law, k, tau and z identify each run. Here k is log2(T), N is the long-path step count and h is the independent short step. The value of lambda is held constant on both paths. A is the logarithmic law and R is the decreasing rational law of the earlier benchmark. Both are evaluated at the preceding feedback mean.

## Numerical checks

The C++ march retains increments of all four compartments. For each lag starting at one, it approximates the L1 weight using the exponential integral in the manuscript with spacing 0.22. It updates a separate convolution for every quadrature node and weights these convolutions afresh using the current order. The omitted left portion of the infinite trapezoidal sum uses the analytic geometric series. There is no truncation in physical lag. An additional pass at spacing 0.18 gives `history_delta`, the largest component change over the entire trajectory. 

The Python control uses the original convex L1 weights, direct history sums and a separate three by three solve at each node. The largest discrepancy in all components over `direct_steps` is `prefix_diff`. This covers all steps in 48 runs, and 512 steps in the remaining runs. A separate calculation with the original increment weights at T/2 and T gives `eq_residual`, the largest absolute residual of any of the four equations. The main run records the minimum state at positive nodes, maximum feedback, maximum absolute mass defect, and the range of all orders actually queried. The final columns record the maxima of 0.2 WI on the incidence inputs and 0.3 B over the full trajectory. These checks assess numerical consistency. They do not certify a rigorous forward error bound.

The short calculation takes only two direct steps and yields b1, b2 and M_h. Z is the observed long-path amplitude. The unit, limit and proxy predictions use correction factors 1, M_limit and M_h. The three percentage deviations are absolute relative discrepancies with measured Z as denominator. Direction is the maximum discrepancy of the scaled three-block profile from (v,v,Hv) after division by Z. The individual block discrepancies are dirI, dirR and dirB. No continuous-time reference solution or short-time error claim is involved in this panel.
