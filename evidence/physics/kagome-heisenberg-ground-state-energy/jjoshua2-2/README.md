# Certified lower bound for the spin-1/2 kagome Heisenberg antiferromagnet

`run.py` proves **e_0 >= -0.4461** per site (J = 1). The contribution is the lower end. On 24 December 2026 the best lower end we
found among the open submissions was -0.449032 (#344906). The upper end is elementary: cover the lattice with
nearest-neighbour dimers and put a singlet on each. Bonds between different singlets have energy zero, so e_0 <= -3/4 x 1/2 = -0.375. See #355117 and #296279
for strong upper ends.

NumPy only. With Python 3.12 and numpy 2.2.6 it takes 6 minutes on one core of a 2.1 GHz Xeon, with a peak of 1.7 GB of memory.

## The condition

Take a ground state of a large periodic lattice and average it over all translations, rotations and reflections. The result still has the
ground-state energy, and its reduced density matrix on a set of sites depends only on the shape of the set. Let C be the 16 sites in `SITES`:
the six triangles around a hexagon and two more triangles on two neighbouring tips of that star. c is a third tip, B the other 15 sites:

       c       o
     o   o   o   o   o
       o       o
     o   o   o   o   o
           o       o

(The rows are drawn without their shifts; the coordinates in `run.py` are exact.) No site of B is the image of a site of B under the half turn about c. Weak
monotonicity of the entropy (Lieb and Ruskai 1973), S(Bc) + S(B'c) >= S(B) + S(B') with B' that image, then gives

    S(rho_C) - S(rho_B) >= 0 .

This condition is not ours. Poulin and Hastings (PRL 106, 080403, 2011) used such conditional entropies for lower bounds, and Fawzi,
Fawzi and Scalet (J. Math. Phys. 65, 032201, 2024, section 4) state it for infinite lattices. Poulin and Hastings note that their numbers
carry numerical error. The certificate below holds for any numbers, converged or not. Our entry for the triangular lattice (#353517) uses the same method.

## The operator

K consists of the 24 neighbour pairs of C, with equal weights that add up to 2 (the number of pairs per site; all pairs of the kagome lattice are equivalent),
and three operators X_j on overlaps R_j of C with its images. From X_0 (13 sites) and X_1 (the star, 12 sites) we subtract their averages over symmetries of the lattice
that keep the region: a reflection for R_0, the rotations by multiples of 60 degrees for the star. From X_2 on 11 sites we subtract X_2 on the image of R_2 under a rotation that
moves it to another part of C. All this is averaged over the mirror that C has. Whatever the matrices X_j are, tr(K rho_C) = e_0.

## The certificate

For every T > 0, every choice of the X_j and every symmetric matrix L on B,

    e_0 >= -T ln lambda_max(Y),   M = tr_c exp(-K/T + <L>),   Y_ij = M_ij (l_i - l_j) / (exp l_i - exp l_j)

in the eigenbasis of L, with eigenvalues l_i. Here <L> is the average of L over the mirror of C. Proof: L - <L> averages to zero, so K may be
replaced by K + T (L - <L>), which leaves -K/T + <L> in place of -K/T + L. Then

    e_0 = tr K rho_C >= tr K rho_C - T S(rho_C) + T S(rho_B) >= -T ln g(rho_B),   g(s) = tr exp(-K/T + ln s)

by the condition and the Gibbs variational principle. g is concave (Lieb 1973) and homogeneous of degree one, so g(rho_B) is at
most its linear approximation at exp(L), which is tr(Y rho_B) <= lambda_max(Y).

## What is stored

T and the X_j, as integers (`DATA_X`), and a rough start for <L> (`DATA_L`). They come from a longer optimisation and are not trusted: any
numbers give a valid bound. The coefficients of X_j between eigenvectors of a Heisenberg model on R_j (with slightly unequal bonds, so that no two levels coincide) are stored times the square root of
(p - q)/(ln p - ln q), where p and q are the Gibbs weights of the two states. This is how much an error counts in the free energy, to second order. The numbers
are in an adaptive arithmetic code (`numbers`). `improve` finds L by the
iteration L <- L + a (L' - L) + b (L - last L), L' = ln tr_c exp(-K/T + <L>). It is not trusted either. Large steps a are needed because operators on the
inner sites nearly reproduce themselves under L -> L'. `certify` evaluates the bound.

## Rounding

Let u = 2^-53 and |.| the Frobenius norm. An operator that commutes with all spin rotations is one matrix per total spin, in the basis of spin-coupling paths.

* *Steps on paths.* The exchange of two neighbouring spins, and the rotation that separates singlets from triplets on two neighbouring places, consist of 2 x 2 blocks with entries
  between -1 and 1 that are good to 2u. One such step changes a matrix V by at most 8u|V| from the exact step.
* *Basis.* The mirror exchanges seven pairs of sites, each pair on neighbouring places. After the rotations of these pairs it is diagonal, with entry -1 for an odd number
  of singlets. So the split into two blocks per spin is exact, and no basis vectors are computed.
* *Before the exponential.* Errors in K, in the steps, in the averages, in the products and in the eigendecomposition of the exponent (measured residual and |V^T V - 1|) change the exponent by at most delta in norm. As
  tr exp is monotone, that costs a factor exp(delta), here 2e-8.
* *After it.* The error of M is at most eps in norm (8e-11). The map from M to Y is positive and takes the identity to exp(-L), so adding eps exp(-l_i) to
  the diagonal of Y covers it.
* *Computed eigenvectors* V are never assumed orthogonal: |V^T V - 1| is measured, and V is replaced by the nearest orthogonal matrix. That matrix defines L.
* *Largest eigenvalue.* `largest` proves t >= lambda_max(Y) by a floating-point Cholesky decomposition of t - Y that runs to completion, with Rump's a-priori
  bound (BIT 46, 2006, 433).

`geometry_ok` checks in whole numbers that all maps are symmetries of the kagome lattice, that they map the regions as stated, and the condition on B and its image.

## Checks with other code

* On the 12-site star around a hexagon, with random X_j of all three kinds and L, a separate program without spin-coupling paths (plain 4096 x 4096 matrices) gives the same
  bounds to 4e-8, from the safe side.
* For product states with random periodic patterns of spins, K averaged over all symmetries of the kagome lattice gives the exact energy per site to 1e-16. This tests the site
  maps and the stored numbers as `run.py` uses them.
* Another program for this method, written separately, proves -0.4465494 with the same cluster and its own numbers.

The first two are in https://github.com/jjoshua2/open-problems/pull/30 (`research/triangular-bounds/kagome/`), the third in the branch `claude/project-thread-y4dqlj` of that
repository (`research/proved-bounds/entropy/`).

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.
