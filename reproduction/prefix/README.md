# Identical initial records of increasing length

Run from the source root with the same C++17, Python, NumPy and SciPy installation as the main trajectories.

```sh
python3 -B prefix/replay.py
```

This builds a temporary copy of the included two-node code, substitutes the two increasing laws in Appendix I.10 in the full-history L1 and right-Radau solvers, regenerates 15 numerical records and checks them against prefix.csv. The --write flag replaces the CSV for development. The two labels A and B in this directory refer to Φ₀ and Φ₁ in I.10. Do not combine these data with the A and B laws in Section 8.1.

- Each k = 16, 32, 64, 128, 256 uses h = 2^(-k), T = h^(-2), z = 1, and three pairs of collocation and history resolutions. The continuous solver uses depth 118. As in the phase tests, the relative iteration threshold adds twice the binary64 epsilon times the absolute log time to 7e−14.
- The observed record length is k². The error search length n is 65536 at k = 16 and k² at all larger k. The former is a full scan, the latter a search among initial nodes. The column peak records the maximizing step, and margin is the difference from the next largest normalized error. E uses all eight coordinates and the scale 0.4 h^(1/2).
- Columns clearance and offset give the minimum distance in r from a positive feedback input to the nearest support, over the observed record and over the direct 76-step computation respectively. The perturbations have centers (8 log 2) 2^i + 2.35 for i ≥ 0. The independent Python scan uses ten centers, well beyond the largest queried log in this design.
- The stored independent coordinates are I, R and B, with S recovered by conservation. obs and obsDirect compare the two laws in normalized increments, using the accelerated prefix and the independent direct code. direct measures the discrepancy between the two L1 implementations on 76 steps. The Python direct check recomputes weights, equations and the implicit solve.
- Z comes from continuous collocation at T. gapZ and gapE use law one minus law zero, multiplied by (k log 2 / 2)². limitZ and limitE are the two analytic coefficients evaluated independently of the simulation. The integral for limitE is evaluated after the substitution v = −log y. Figure 2 displays absolute gaps multiplied by 1000, using the 16-panel records.
- In the short solve the propagation number rounds to 1 for k ≥ 128. The long solve retains the small loss separately. Resolution differences measure numerical agreement. The proof of localization is asymptotic and supplies no numerical refinement threshold for a given trajectory.
