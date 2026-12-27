# Three-node calculation for Table J.1 and Corollary G.3

The new inputs and all three resolutions are fixed in cycle.py. Run from the archive root with Python 3, NumPy and SciPy.

    python3 -B cycle/cycle.py --jobs 3
    python3 -B check_tables.py

The first command solves every case again and checks the stored columns in cycle.csv. Use --jobs 1 for serial execution. The optional --write flag replaces the CSV, so use it on a working copy. The second command reconstructs the printed medians, counts and differences from the CSV. Execution with assertions enabled is required.

## Design

A directed cycle has three nonzero weights W12=2, W23=1, W31=1/2. Put G=0.6 Id+0.4 W, Q=Id and I(0)=(0.32,0.11,0.18), S(0)=1-I(0), R(0)=B(0)=0. The state order is S,I,R,B, each with three entries. The order is 0.7-0.09/r+0.03/r^2 for r=log(4/b) and 0.7 at b=0. The feedback argument is the arithmetic mean of B. The other parameters are those of the main two-node experiment.

At h=2^(-k), k=6,9,12, set T=theta/h^2 and lambda=1-z T^(-0.35). The twelve noncritical rows cover both signs z=-1,1 and theta=0.25,4. The three critical rows use theta=0.25. The fixed short horizon is 1.

## Methods

The short discrete solve sums all old increments at every node using the order evaluated at the previous state. Selected rows are checked against the convex combination of prior values. A complex-step test checks the continuous drift Jacobian. The reference solver adapts the backward polynomial method of reproduction/joint/reference.py. It solves the coupled current-order equations without predicting any coefficient from the two-step expansion. The three settings (degree, panels per doubling, first endpoint, quadrature order) are (4,12,2^-60,10), (5,24,2^-76,14), (6,36,2^-82,16). They use one method with distinct resolutions. Their differences are consistency diagnostics.

## Columns of cycle.csv

- k,z,theta,T,lam give the design. memory_gap is the largest checked discrepancy between the two L1 history representations.
- b1,b2 are the feedback means. ratio and update are the raw and once-updated factors. initial_s is L times the true second order minus the initial order, with the difference taken before multiplication.
- leading_Z,corrected_Z,leading_E,corrected_E use the same update. The code extends the candidate list from 64 to 256 and checks the maximizing indices are in the first 64 for both profiles.
- The coarse, low and high columns give the terminal rescaled amplitude Z, the maximum E of the normalized absolute error over all components and all 2^k positive short times, the first peak index, the maximum nonlinear residual and the mass discrepancy. The normalization for E is h^0.7 times the maximum norm of the critical vector field at the initial state.
- gap_Z and gap_E are differences between the two finest resolutions of the respective scalar functionals. max_profile_gap compares the two normalized short reference paths in the full maximum norm. These three quantities have different meanings.
- Each suffix pct represents 100 times the absolute relative deviation from the high resolution reference. Only the twelve noncritical rows enter the medians in Table J.1.
- pooled and pooled_pct apply only to the three critical rows. The empty fields elsewhere are intentional. The retained input table uses exact model orders at the second row for each mesh 1/i with i=2,...,2^k. The solver intersects the local bracket around the corrected one-update estimate with the interpolation domain. It uses no extrapolation.
