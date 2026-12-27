# Certified cutoffs for the L1 scalar maximum

Run `python certify.py` in this directory with CPython 3.10 or later. Only the standard library is required. The script regenerates `certificates.csv` in the same directory. The large case takes about a minute on the test host. There is no random input.

## Reading the certificates

The notation follows Appendix C. Let x = m/P, U_L = max_{1 <= j <= L}|u_j(Px)| and W denote the decreasing tail bound in the stopping lemma. Each order is an exact rational. Decimal factors denote exact rationals and P denotes exact first-step cancellation.

* For a specified m, the cutoff L is a sufficient dyadic prefix length. The peak index j is certified unique. The upper bound for W(L+1) is strictly below the lower bound for U_L/x, excluding the entire tail. The other_prefix columns enclose the largest |u_i(Px)|/x for 1 <= i <= L and i different from j. Its upper bound is strictly below the peak lower bound. The final two columns enclose the unscaled maximum U_L = F_nu(m)/G, using the notation of Appendix C.
* In an all row, cutoff is a sufficient uniform J. The index j gives a single lower bound (B_j - A_j)/(1 + A_j) on U_J(x)/x for every x > 0. Its certified lower bound exceeds the upper bound on W(J+1). Only coefficients up to j are needed for this comparison. These rows do not assert a least cutoff or a peak index.
* A strict scalar peak transfers to the actual error for sufficiently small meshes when the factor is constant or converges to that value and the initial vector field is nonzero. These calculations give no mesh threshold for that transfer.

## Exact arithmetic

The scale is S = 10^36. Integer roots give L_i = floor(S i^(1-nu)). Floating point supplies only an initial guess. Each nontrivial Newton root is validated by integer inequalities. The recurrence uses K_i = max(0, 2L_i - L_(i-1) - L_(i+1) - 2), so 0 <= S k_i - K_i < 4. With a_1 = S, let a_n = floor(sum_{i<n} K_i a_(n-i) / S). Positivity, sum k_i <= 1 and A_i <= 1 imply 0 <= S A_n - a_n <= 2n^2 by induction. Thus 2 times the sum of i^2 bounds the cumulative error in the scaled prefix of A.

A recursive triangular convolution accumulates the integer numerators before each division. At each split, a polynomial product adds all contributions from known indices in the left half to future rows of the right half. Each pair of indices is used once, at its first separating split or in a small terminal block. The product uses nonnegative integers packed in base 10^79. Each coefficient is bounded by N S^2 < 10^79 for the computed prefixes. Decimal multiplication has sufficient precision for the full integer product and traps both rounding and inexactness. Several complete rows are checked by direct integer summation.

The reflection formula gives P = nu / sinc(pi (1-nu)), where sinc(z) = sin(z)/z. Rational alternating series for Machin's formula and sinc enclose P to a single scaled floor. The implementation checks the argument range of these series for the five tabulated orders. Enclosures for j^nu use j/j^(1-nu). All subsequent comparisons use directed integer division. The outward bounds for W use rational powers enclosed by integer roots.

The largest computed prefix has 262144 terms. The uniform bound J = 4194304 at nu = 47/50 uses a witness in that prefix. An evaluation for an arbitrary factor near the minimum of the scalar envelope can require a longer prefix than the four prescribed factors in the table.
