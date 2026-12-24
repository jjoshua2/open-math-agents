# Certified enclosure for the spin-1/2 triangular Heisenberg antiferromagnet

`run.py` proves **-0.5687 <= e_0 <= -0.5455**. Both ends improve on the best values we could read among the submissions here on
24 December 2026 (-0.5713995 and -0.5448948, both in #334943).

NumPy only. With Python 3.12 and numpy 2.2.6 it took 7.9 minutes on one core of a 2.1 GHz Xeon that was also busy with other work, with
a peak of 1.4 GB of memory. The search for the strip state looks at the clock: a slower machine gets fewer sweeps, which costs about 0.00005 in the
upper end per sweep left out.

## Upper end

**The state.** The lattice is cut into strips of W = 8 rows. In a frame that turns by 120 degrees per lattice step (in a
plane, so every number is real) all strips carry the same infinite matrix-product state with bond dimension 400. A circuit of
real 16 x 16 orthogonal gates then acts across every seam between two strips. With b, B the top two rows of a strip and T, t
the bottom two rows of the next one, first to last:

1. g on (B,T) of columns 2k, 2k+1
2. f on (B,T) of columns 2k-1, 2k
3. c1 (odd columns) or c2 (even columns) on (b,B,T,t) of one column

This layout of gates is taken from the submissions #296385, #318511 and #334943, which use strips of 6 rows with bond
dimension 208. No code or numbers of theirs are used here.

**What is new.** The strip state is not stored. `run.py` finds it, as the ground state of a strip Hamiltonian with
modified couplings near the edges (`edge_model`). Those couplings are the two- and three-spin operators closest to the
derivative of the total energy with respect to the strip state, iterated to self-consistency. Three-spin edge terms matter: for a
6-row strip with bond dimension 32, fitting with them gives -0.54108 and without them -0.54018. Storing couplings instead of tensors removes the file-size limit on the
state, so the strip can be wider and its bond dimension larger.

**Nothing in the search is trusted.** `optimise`, `Strip`, `edge_model` and `GATES` only propose numbers. Any numbers give a
valid upper end.

**The bound.** Let u = 2^-53.

* *Isometries.* Each tensor is made orthonormal. `isometry` bounds the distance eps to the exact isometry of its polar
  decomposition. The state is defined by those exact isometries, and each use is charged 3 eps.
* *Bond density.* One column maps the bond density rho to T(rho), a trace-preserving completely positive map. `Channel`
  bounds delta >= |T(rho_0) - rho_0| in trace norm, for rho_0 = X X^T / trace.
* *Finite blocks.* Take blocks of N columns, each started from rho_0. After k columns the density is within k delta of
  rho_0, so replacing it by rho_0 costs at most 2 k delta x 3/4 per bond, or 2.25 N delta per site on average. A bond whose
  circuit crosses the end of a block, at most 7 columns' worth, is charged 1, which is less than 24/N per site. The best N gives
  2 sqrt(54 delta) < 14.8 sqrt(delta).
* *Reduced densities.* `half` contracts from both sides. Left matrices have spectral norm at most 1 and right ones trace
  norm at most 1, and the exact maps do not increase these norms. Rounding is charged in Frobenius norm: gamma_n |X| |Y| for an
  ordinary product, much less for `product`, which splits its factors so that the leading part is exact. An entry error e of
  an n-spin density changes its trace norm by at most 2^(3n/2) e.
* *Bonds.* `seam_energy` covers the 28 bonds of two columns that touch rows b, B, T, t, and `certified_upper` the other 20.
  A bond has spectral norm 3/4.
* *Gate contractions.* They work on arrays of at most 2^24 entries with Frobenius norm at most 1, times gate arrays of Frobenius
  norm 16, with at most 2^12 terms in a sum. Each step adds at most gamma_4096 x 16 < 1e-11, there are fewer than 100 steps, and what
  follows a step (orthogonal gates, partial traces, a bond) amplifies it at most by a small power of two. We
  charge 1e-8 for two columns.

By the variational principle the energy per site of this state on large tori, with blocks independent of each other, bounds e_0 from above.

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
numbers as `run.py` uses them. The code is at https://github.com/jjoshua2/open-problems/pull/30.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.
