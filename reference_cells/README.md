# Numerical reference cells

These CSVs preserve the reported rounding for comparisons with the raw data. A slash separates multiple values in one field. They are reference outputs, never solver inputs. Run `python3 -B check_tables.py` from the distribution root. It recomputes benchmark statistics and checks these values.

- cases.csv gives all-mesh ratio, inversion and one-update results for A+B (rows 1–3), one update on the coarse and fine A+B grids (rows 4 and 5), then one update for A and B separately. A percentage pair gives amplitude and peak error. Three counts give separate and simultaneous improvements.
- prefix.csv reports the sign-pattern maxima for each of four estimators. A pair gives scaled absolute coefficient deviation and absolute deviation of the normalized error over the observed prefix.
- tail.csv gives the uniform cutoff and four cutoff/peak pairs for the specified orders. P marks the first-coefficient cancellation value.
- selector.csv gives selected index counts for the main 352 patterns at each noise multiplier. The 15 additional records are checked separately.
- precision.csv gives scaled error maxima by mesh and bisection depth for the fixed index, the supplied-radius estimator and adaptive selection.
- cycle.csv contains three-node relative deviations in percent, grouped by mesh, excluding the critical controls.
- controls.csv gives the three critical-control amplitude deviations in percent for the pooled and corrected predictions.
