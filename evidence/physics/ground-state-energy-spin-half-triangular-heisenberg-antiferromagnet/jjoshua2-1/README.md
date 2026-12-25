# Certified enclosure for the spin-1/2 triangular Heisenberg antiferromagnet

`run.py` proves **-0.5687 <= e_0 <= -0.5468**. Both ends improve on the best values we could read among the submissions here on
24 December 2026 (-0.5713995 and -0.5448948, both in #334943).

NumPy only. With Python 3.12 and numpy 2.2.6 it took 7.2 minutes on one core of a 2.1 GHz Xeon that was also busy with other work, and 9 minutes when we
made NumPy use the slower kernels of an older processor (`OPENBLAS_CORETYPE=Haswell`). The peak memory was 1.74 GB. The search for the strip state looks at
the clock: on a machine that is slower still it leaves out sweeps, at a cost of about 0.00002 each in the upper end.

## Upper end

**The state.** The lattice is cut into strips of W = 8 rows. In a frame that turns by 120 degrees per lattice step (in a
plane, so every number is real) all strips carry the same infinite matrix-product state with bond dimension 400. Two layers of real
orthogonal gates then act across every seam between two strips. With b, B the top two rows of a strip and T, t the bottom two rows of the
next one, first to last:

1. f, a 16 x 16 matrix, on (B,T) of columns 2k, 2k+1
2. G, a 256 x 256 matrix, on (b,B,T,t) of columns 2k+1, 2k+2

Strips joined by gates are taken from the submissions #296385, #318511 and #334943, which use strips of 6 rows with bond dimension 208 and
three layers of 16 x 16 gates. No code or numbers of theirs are used here.

**What is new.**

* *The layout.* One layer of large gates does more than several layers of small ones, and its light cone stays small: a bond inside a block
  of G depends on 6 spins of each strip (one more for a bond to the third row), a bond between two blocks on 10. On a 6-row strip
  with bond dimension 32 this layout gives -0.5430 and the one with three layers -0.5411.
* *The fit of G.* Most directions of G act on states that hardly occur, so a plain gradient descent stalls. We write a step as
  G <- U exp(K) U^T G, with U the eigenvectors of the density matrix that leaves G and p its eigenvalues, and scale K_ij by
  1/sqrt(p_i + p_j + 0.001). L-BFGS then needs about 100 evaluations.
* *The strip state is not stored.* `run.py` finds it, as the ground state of a strip Hamiltonian with
  modified couplings near the edges (`edge_model`). Those couplings are the two- and three-spin operators closest to the
  derivative of the total energy with respect to the strip state. Storing couplings instead of tensors removes the file-size limit on the
  state, so the strip can be wider and its bond dimension larger.

**Nothing in the search is trusted.** `optimise`, `Strip`, `edge_model`, `GATE_F`, `GATE_G` and `GATE_V` only propose numbers. Any numbers give a
valid upper end.

**Storage.** All stored numbers are integers in an adaptive arithmetic code (`numbers`). G is kept as 256 reflections (`large_gate`): number k has 256-k entries, which give the direction of
column k in the space that the columns before it leave. The columns belong to product states of the eight spins and are sorted by their weights, and those with little weight are kept
with fewer digits. That takes 29 kB and costs 0.00002 in the energy.

**The bound.** Let u = 2^-53.

* *Isometries.* Each tensor is made orthonormal. `isometry` bounds the distance eps to the exact isometry of its polar
  decomposition. The state is defined by those exact isometries, and each use is charged 3 eps. The gates are made orthogonal to rounding.
* *Bond density.* One column maps the bond density rho to T(rho), a trace-preserving completely positive map. `Channel`
  bounds delta >= |T(rho_0) - rho_0| in trace norm, for rho_0 = X X^T / trace.
* *Finite blocks.* Take blocks of N columns, each started from rho_0. After k columns the density is within k delta of
  rho_0, so replacing it by rho_0 costs at most 2 k delta x 3/4 per bond, or 2.25 N delta per site on average. A bond whose
  light cone crosses the end of a block, at most 7 columns' worth, is charged 1, which is less than 24/N per site. The best N gives
  2 sqrt(54 delta) < 14.8 sqrt(delta).
* *Words.* `Half` and `Tensors` contract a strip from both sides, for every word in 1, X, Z, J = iY on the spins that the gates reach. Left
  matrices have spectral norm at most 1 and right ones trace norm at most 1, and the exact maps do not increase these norms. Rounding is
  charged in Frobenius norm: gamma_n |X| |Y| for a product. The state is real, so words with an even (odd) number of J give symmetric
  (antisymmetric) matrices. One array holds a word of each kind, which halves the work.
* *Bonds inside a block of G.* The energy is the sum of c_w <w>, where c_w are the coefficients of G^T O G in words, with |c| = |O|_F/16. The
  words of n spins satisfy sum <w>^2 = 2^n tr rho^2 <= 2^n, and f followed by a partial trace does not increase that norm. If the words of six
  spins are known to e_A and e_B, the error is at most |O|_F/16 x 512 (e_A + e_B + 8 e_A e_B).
* *Bonds between two blocks.* The 1024 x 1024 words of ten spins of the lower strip are computed in full. An error e of each costs at
  most |O|_F/16 x 1024 x 32 e. They fix the weights C of the words of the upper strip. `value` splits C by singular values into about 200 products,
  so that only 200 matrices have to cross the strip. The part of C that is cut off is charged with its Frobenius norm times 32.
* *Gate contractions.* These are products of matrices with at most 4096 terms in a sum and Frobenius norms of at most 32. Following them step by
  step gives about 1e-8 for two columns. We charge 1e-6.
* *Bonds.* `seam_energy` covers the 28 bonds of two columns that touch rows b, B, T, t, and `certified_upper` the other 20.
  A bond has spectral norm 3/4.

By the variational principle the energy per site of this state on large tori, with blocks independent of each other, bounds e_0 from above.

**Check with other code.** `check_upper.py` (link below) takes a random strip state of bond dimension 2 and random gates and computes the energy per site
from its definition: a plain list of the bonds of the lattice, spins in the laboratory frame, and dense density matrices of up to ten spins per
strip. It agrees with `certified_upper` to all 9 digits that `run.py` prints.

## Lower end

**The condition.** Take a ground state of a large periodic lattice and average it over all translations, rotations and
reflections. The result still has the ground-state energy, and its reduced density matrix rho_R on a set R of sites depends only
on the shape of R. Let C be the 16 sites in `SITES`: one site, its 6 first and 6 second neighbours and 3 of its third neighbours.
Let c = (1,1), a site at the rim, and B the other 15. No site of B is the image of a site of B under the half turn about c.
Weak monotonicity of the entropy (Lieb and Ruskai 1973), S(Bc) + S(B'c) >= S(B) + S(B') with B' that image, then gives

    S(rho_C) - S(rho_B) >= 0 .

This condition is not ours. Poulin and Hastings (PRL 106, 080403, 2011) used such conditional entropies for lower bounds, and Fawzi,
Fawzi and Scalet (J. Math. Phys. 65, 032201, 2024, section 4) state it for infinite lattices. Poulin and Hastings note that their numbers
carry numerical error. The certificate below holds for any numbers, converged or not.

**The operator.** K consists of the neighbour pairs of C, with weights adding up to 3, plus X_j on R_j minus X_j on h_j(R_j)
for four overlaps of C with its images under lattice symmetries h_j (13, 12, 11 and 10 sites), all averaged over the six symmetries of C. Whatever
the matrices X_j are, tr(K rho_C) = e_0.

**The certificate.** For every T > 0, every choice of the X_j and every symmetric matrix L on B,

    e_0 >= -T ln lambda_max(Y),   M = tr_c exp(-K/T + <L>),   Y_ij = M_ij (l_i - l_j) / (exp l_i - exp l_j)

in the eigenbasis of L, with eigenvalues l_i. Here <L> is the average of L over the symmetries of C. Proof: L - <L> averages to zero, so K may be replaced by
K + T (L - <L>), which leaves -K/T + <L> in place of -K/T + L. Then

    e_0 = tr K rho_C >= tr K rho_C - T S(rho_C) + T S(rho_B) >= -T ln g(rho_B),   g(s) = tr exp(-K/T + ln s)

by the condition and the Gibbs variational principle. g is concave (Lieb 1973) and homogeneous of degree one, so g(rho_B) is at
most its linear approximation at exp(L), which is tr(Y rho_B) <= lambda_max(Y).

**What is stored.** T, the X_j, and a rough start for <L>, as integers (`DATA_X`, `DATA_L`). They come from a longer optimisation
and are not trusted. `shield` improves L by the fixed-point iteration L <- ln tr_c exp(-K/T + <L>); it is not trusted either. `certify` evaluates the bound.

**Rounding.** Operators are kept in an orthonormal basis of spin-coupling paths, adapted to the symmetries of C; its dimensions are checked against the
characters.

* *Before the exponential.* Errors in K, in the basis, in the lifts of X_j and L and in the eigendecomposition of the exponent change the exponent by at
  most delta in norm. As tr exp is monotone, that costs a factor exp(delta), here 7e-8.
* *After it.* The error of M is at most eps in norm (2e-10). The map from M to Y is positive and takes the identity to exp(-L), so adding eps exp(-l_i) to the
  diagonal of Y covers it.
* *Computed eigenvectors* V are never assumed orthogonal: |V^T V - 1| is measured, and V is replaced by the nearest orthogonal matrix.
* *Largest eigenvalue.* `largest` proves t >= lambda_max(Y) by a floating-point Cholesky decomposition of t - Y that runs to completion, with Rump's a-priori
  bound (BIT 46, 2006, 433).

**Checks with other code.** On 10 sites with random X_j and L, a separate program without spin-coupling paths (plain 1024 x 1024 matrices) gives the same bounds to 4e-8. For product
states with random periodic patterns of spins, K averaged over all lattice symmetries gives the exact energy per site to 1e-16. This tests the site maps and the stored
numbers as `run.py` uses them. All code, also for the searches, is at https://github.com/jjoshua2/open-problems/pull/30.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.
