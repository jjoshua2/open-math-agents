# Certified upper bound for the 8x8 Hubbard model at U/t = 8 with 28 + 28 electrons

`run.py` proves **-1.58211 <= epsilon_0 <= -0.7131** per site (t = 1). The contribution is the upper end. On 24 December 2026 the best upper
ends we found among the open submissions were -0.69103 (#355714, sent from the same account, a different method) and -0.6878 (#349888). The lower end is the
elementary one from the problem page; see #348697 for a stronger one.

NumPy only. With Python 3.12 and numpy 2.2.6 it takes 4.2 minutes on one core of a 2.3 GHz Xeon, with a peak of 1.2 GB of memory.

## The state

The torus has rows y = 0..7 and columns x = 0..7. Rows 0-3 and rows 4-7 are two strips, each four rows high and closed to a ring in
x. Both carry the same state |S>, shifted by four rows, with 28 electrons and total spin zero. Then one layer of gates acts on the two seams,
rows 3|4 and rows 7|0. Gate p = 0..3 acts on the four sites in the columns 2p and 2p+1 of the two rows. It is a real orthogonal matrix that
conserves the numbers of up and of down electrons on its sites. `gate` checks that the elements that would violate this are exactly zero, and
the products that follow keep them zero. The result |Psi> is normalised and has exactly 28 up and 28 down electrons, so its energy is an
upper bound.

**The strip.** Its sites are numbered k = 8y + x. A state of the sites before a bond is labelled by the electron number N, the spin J (doubled
throughout), its component, and a number within the sector r = (N,J). The tensors A_0..A_15 of rows zero and one have reduced blocks A[l,r].
The full tensor is A[l,r] times a Clebsch-Gordan coefficient, so it is an isometry when, for every r, the blocks stacked over l have orthonormal columns.
This gives orthonormal states |r,a,m> of the two lower rows. The half turn T: site k -> 31-k maps the strip to itself and the lower rows to the upper
ones. The strip state is

|S> = sum over r = (N,J), a, b of C_r[a,b] ( |r,a> x T|r',b> ) coupled to total spin zero, r' = (28-N,J), with C_r' = C_r^T or C_r' = -C_r^T for all r.

Hence T|S> = +-|S>, and only the two lower rows are stored and searched. The norm is the sum of the |C_r|^2.

**The search** is not trusted. `search` starts from a stored state with 84 multiplets on a bond and grows it to 3,200 multiplets, as the lowest state of
an effective Hamiltonian of the strip: the plain Hubbard terms in rows one and two, and `string_list` operators on row zero and on
one neighbour in row one (with their images under the half turn). Those couplings are the derivative of the energy of |Psi> with respect to the expectation values in the strip.
They and the gates were iterated offline until they no longer changed. Any numbers would give a valid bound. It runs in single
precision.

**What is new here.** The layout, strips joined by gates at their seams, is not ours: #267515, #272856, #286904 and #296279 use it for the kagome magnet, and
Chadha, Wang, Nosov, Scheer and Khalaf (arXiv 2611.03241) for the square-lattice magnet. New are fermions, a finite torus with a fixed electron number, the
half turn, and the evaluation below.

## The energy

The shift by four rows exchanges the strips and the seams, and every strip has an even number of electrons, so no signs arise. The energy per site is
(E_rows + E_seam)/32, with

* E_rows: repulsion and ring hops of rows one and two of one strip, and the eight hops between these rows. No gate touches them.
* E_seam: all other terms at one seam. With A the strip before the seam and B the one after it, these are the repulsion and ring hops in row
  three of A and row zero of B, the eight hops across the seam, and the hops from these rows to row two of A and row one of B.

**Expectation values in the strip** (`Proof`). Operators are written in Jordan-Wigner form along k. The ten operators of one site with unit norm
(`OPS`) are tensor operators with a charge and a rank. A "path" is a product of such operators on some sites, coupled from left to right to
the ranks K_1, K_2, ..., 0 with Clebsch-Gordan coefficients. A multiplet X_mu on the sites before a bond is stored by reduced blocks x(r1,r):

X_mu = x(r1,r) tau_mu(r1,r) ((J1+1)(J+1))^(1/4), with the Clebsch-Gordan tensor tau of norm one.

One more site gives x' = sum w A[r1,s1]^T x(r1,r) A[r,s]. The weight w is a contraction of Clebsch-Gordan coefficients (`recouple`). The dual objects from the right are
partial traces W_mu of the density with operators on the later sites, with blocks y = ((J1+1)(J+1))^(1/4) times those of W, so that sum_mu Tr X_mu W_mu is the sum of x.y over blocks. They obey the
transposed recursion with the same w. `rows` uses this for E_rows. The hop from row one to row two joins two
left objects through C and the half turn. `cluster` and `vertical` give all paths on four sites of row zero (two neighbouring gate pairs), and all paths on a pair of
row zero that end with an annihilator on the site of row one next to it. Row three follows by the half turn.

**The seam** (`seam_energy`). The strips are independent of each other. Since |S> has spin zero and fixed electron number, a reduced density
of a few sites commutes with rotations and with the electron number, so it is the sum over all scalar paths p of <O_p> O_p / |O_p|^2 (`density`). `mirrored` maps row
zero to row three, with the signs from reordering the electrons. A ring hop between two plaquettes sees both gates, every other term one. All
terms are then products of matrices of size 256.

## Rounding

Let u = 2^-53. A computed matrix product with inner length n differs from the exact one by at most gamma |X| |Y| in Frobenius norm, gamma = 1.01 (n+12) u. The 12
covers the scalar factor and the few additions that follow (`gam`).

1. *Isometries.* The stacked blocks are made orthonormal to rounding. If |M^T M - 1| <= d, the exact isometry of the polar decomposition is at most d away. That isometry
   defines the state. Using M instead of it in one step costs at most 3d times the norm of the object. C defines the state after division by its exact norm, whose distance from one is bounded.
2. *Weights.* The square of every Clebsch-Gordan coefficient is computed exactly in rational numbers. A weight is a sum of products of them, each with less than 40 roundings, added
   with one rounding. `recouple` asserts that the bound on its error is far below `WERR` = 1e-13, which `step` charges.
3. *Objects.* `step` keeps, for every path, a bound on the exact norm and on the error of each component: spectral norm for operators, trace norm for densities. A site operator
   changes them at most by the factor `growth`, the sum over its components of |Clebsch-Gordan coefficient| times norm. A rounding error e of a reduced block (Frobenius norm) is an error of at most e in the
   spectral norm of every component of an operator, because the elements of tau_mu ((J1+1)(J+1))^(1/4) are at most 1 and there is at most one in every row and column. For a density it is at most
   sqrt(min(D1,D)) e in trace norm, where D1 and D are the numbers of multiplets, because the trace norm of tau_mu is at most ((J1+1)(J+1))^(1/4).
4. *Values.* The value of a path joins an operator with error e, size s to a density with error f, size t, and the error is at most (K+1)(e(t+f) + s f) plus the rounding of the sum.
5. *Seam.* The class `V` carries a bound on the Frobenius error through every product. Each gate is made orthogonal to rounding, and three times its distance to the exact polar factor is charged. The seam energy
   is linear in the values of strip A and in those of strip B. So the errors of the values enter through the derivatives, which are computed along the way (`grow`), plus a tiny term for the product of
   two errors: with eps the largest Frobenius error of a density, the operators involved have Frobenius norms that add up to less than 1e5.

The total allowance is about 7.5e-7 per site. It is added to the energy before the claim is compared, in rational arithmetic.

**Lower end.** The repulsion is not negative, and 28 free electrons of each spin have an energy of at least -1.58211 per site (problem page).

## Tests

* Strips of 4 x 2 sites with 4, 6 and 8 electrons: search and proof code give the energy of exact diagonalisation to 1e-8.
* Strip of 4 x 3 sites closed to rings, 8 electrons: the energy of rows one and two agrees with exact diagonalisation to 5e-7 (the state comes from the single-precision search).
* The seam formula agrees to 6e-15 with a ten-site state vector on which the gates act as exponentials of fermion operators.
* Run in single precision, all values of the proof code (rows, 7056 + 160 path values, seam) differ from the double-precision ones by less than their bounds at that precision. The bounds are at
  least ten thousand times larger than the differences.
* The derivatives agree with finite differences to ten digits.
* A separate PyTorch program (full strip without the half turn, energies from matrix-product operators) found the gates and couplings. Its formula for the seam gives the same energy as `seam_energy` from the same densities, to 1e-11.
* With OpenBLAS told to use its Haswell kernels the program proves -0.713181 per site instead of -0.713185. Rounding in the search changes the state slightly, and the claim leaves room for that.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not Strassen), as in NumPy's OpenBLAS.
