# Certified enclosure for the spin-1/2 triangular Heisenberg antiferromagnet

`run.py` proves **-0.5788 <= e_0 <= -0.5455**. The upper end is the contribution. It is below the best value among the
submissions we could read on 24 December 2026 (-0.5448948, #334943). The lower end is our own but weaker than the best one
waiting (-0.5713995, same pull request).

NumPy only. With Python 3.12 and numpy 2.2.6 it took 4.2 minutes on one core of a 2.1 GHz Xeon, with a peak of 1.32 GB of memory.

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

C is an 18-site cluster (a triangle of side 6 without its corners). H_C is a sum of S_i.S_j over pairs of C and of
(S_i.S_j)(S_k.S_l) over disjoint pairs, with integer weights over 10^6. For each pattern of spins, counted up to translations and
the 12 lattice rotations and reflections, the weights add up to 3 for neighbours (3 bonds a site) and to 0 otherwise. `covers` checks this in integers.
Averaging H_C over all its images therefore gives the Hamiltonian per site, and e_0 >= lambda_min(H_C).

`certify` bounds lambda_min. The S^z = 0 sector (48620 states) contains every total spin. A mirror and the spin flip split
it into four blocks, whose dimensions are checked to add up. After scaling by the orbit sizes, each block minus the bound is
an integer matrix M, stored exactly. If floating-point Cholesky of M - 1 completes, M is positive semidefinite, because the a-priori bound
of Rump (BIT 46, 2006, 433) on the rounding, gamma/(1-gamma) x trace, is below 1. The routine uses only sums of products, one square root and
one division per entry.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.
