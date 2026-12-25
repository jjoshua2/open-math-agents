# Certified upper bound for the spin-1/2 Heisenberg antiferromagnet on the square lattice

`run.py` proves **-3/4 <= e_0 <= -0.66848** per site (J = 1). The contribution is the upper end; the lower end is Anderson's star bound.
On 25 December 2026 the progress threshold of the problem was -0.668047 (arXiv 2611.03241) and the best upper end we found among the open submissions
was -0.66682 (#285614).

NumPy and mpmath only. With Python 3.12 and numpy 2.2.6 it takes about 4.5 minutes on one core of a 2.3 GHz Xeon, with a peak of 0.95 GB of memory.
The numbers in `DATA` are the state; they were found by a separate search and are not trusted. Any numbers there give a valid upper bound.
The strip tensors are stored as whole numbers times powers of two, with coarser steps for bond states of small weight.

## The state

**Frame.** Turn the spins of one sublattice by pi about y. Then H is the sum of h = (-XX' + YY' - ZZ')/4 over the bonds, the same on every bond.

**Strips.** Cut the lattice into infinite strips of six rows. Every strip carries the same state S, an infinite matrix-product state with one column a
period and 192 states on a bond, near the Neel state along z (here: all spins up). S does not change when all spins of the strip turn about z by the angles
(-1)^(x+y) phi: the tensors conserve that charge exactly (`Strip` checks the rule block by block). Every second strip is turned upside down, so a
seam joins two top edges or two bottom edges. A site near a seam is (x,a): column x, a rows away from the edge row a = 0. Of the two strips at a seam
call one the X strip and the other one the Y strip, in turn, so that a strip has the same role at both of its seams.

**Long-range layer.** Across every seam act the operators exp(-i theta_ij X_i Y_j), i on the X strip and j on the Y strip, for columns up to six
apart and all six rows of both strips. They all commute, also those of different seams. theta_ij depends on the distance dx of the columns and on a, b, with
theta(-dx,a,b) = theta(dx,a,b) and theta(dx,b,a) = (-1)^(dx+a+b) theta(dx,a,b).

**Small gates.** Then act real orthogonal 16 x 16 matrices on the 2 x 2 sites of the two edge rows, first on columns (0,1), (2,3), ..., then on (1,2), (3,4), ...

Matrix-product strips joined by a layer or two of small gates are the layout of arXiv 2611.03241 and of #267515, #272856, #286904 and #296279 here.
**The long-range layer is new**, as far as we know. It carries the spin waves across the seam that no short gate reaches, and it costs almost nothing to evaluate,
because its range only enters through one-site rotations (below). With the same small gates and no such layer we did not get below -0.66700.

## The bound

**From the state to e_0.** On the periodic L x L lattice, L a multiple of 12, cut every strip at one place, start it there in the bond density rho (below), and leave
out the gates and couplings across the cut. All but O(L) bonds have the energy computed here, so e_0 is at most this energy per site.

**Flips become rotations.** Let C be sites of the X strip and C' sites of the Y strip, and work in the basis of X on C and of Y on C'. After the long-range layer
the density matrix of C and C' is

    M[(a,b),(a',b')] = exp(i (a' theta b' - a theta b)) F[(b-b')/2; a,a'] F'[(a-a')/2; b,b'] G[(a-a')/2] G'[(b-b')/2],

a, b = +-1. Here F'[d; b,b'] is the expectation value, in the Y strip, of |b'><b| on C' times the rotations exp(-2i sum_k d_k theta_kj Y_j) on all other
sites j, and F the same in the X strip with X instead of Y. The sites of C are also coupled to the strip beyond the other edge of the X strip. That is again
a Y strip, and G[d] is the expectation value of the same rotations there, now on all of its sites j; G' is the same for C' and the strip beyond the Y strip. (Commute the
layer through |a'b'><ab|. A strip has only X or only Y in both of its layers, so all factors without a site of C or C' cancel, and the strips are not entangled before the layer.)

**One table for both strips.** Turn the X strip about z by the angles (-1)^(x+a) pi/2. S stays the same and X_j becomes (-1)^(x+a) Y_j. By the rule for theta(dx,b,a)
the numbers J_ij = (-1)^(x_i+a_i) theta_ij are symmetric, so F and F' are the same function for the same sites, and so are G and G'. All rotations are now real: exp(i alpha Y) = cos alpha + sin alpha
[[0,1],[-1,0]]. `Edge.strings` computes F, `density` puts M together and returns to the frame of the lattice, where it is real. The opposite pattern -d gives the
transposed F and the same G, so half of the patterns suffice, and the opposite sign of (-1)^(x+a) seen from the other edge does not matter for G.
S is also real and unchanged by the product of all Z, which reverses every rotation. So the environment matrix with the open spins (ket s, bra t) is, up to signs, the transposed one with (t, s), and
`Edge.full` fills in one of the two: 36 instead of 64 matrices for three open spins.

**Which bonds.** `seam` adds the ten bonds per two columns that the gates of one seam touch: two across, four along the edge rows, four into the next rows. The bond between columns 2 and 3 lies
between two gates of the second layer, so its cone is columns 0..5 of both edge rows: C and C' have six sites and there are 3^6 patterns. The others need
columns 0..3, and one site more for the bonds into the next row. `inside` adds the seven bonds per column that touch no edge row. In those YY' is untouched, and XX' + ZZ'
flips the two spins in opposite directions, which multiplies it by the string of the two flips on the strip beyond either edge. Per site the energy is
(inside + (top seam + bottom seam)/4)/6.

**Exactly stationary** (idea of #272856, also used in #286904 and #296279). `Strip` makes the tensors isometries to rounding and bounds the distance eta to the exact isometries of their polar decompositions;
those define S. Spins are emitted from right to left; one column maps the bond density by a trace-preserving completely positive map T. With p = RESET
let Y = rho - (1-p) T(rho). `Strip.stationary` finds rho such that Y is p/D times the identity up to an error whose norm is smaller than p/D. So Y is positive, and the channel that applies the column with
probability 1-p and otherwise emits a column of random spins and prepares Y/Tr Y leaves rho exactly invariant. This channel defines the strip. It also conserves the charge. A
bond sees at most 2R+6 columns of four strips (R = 6 columns is the range of the layer; 2R+2 columns of three strips for `inside`). If no reset happens there, its energy is the one computed with T; otherwise it is at most 1/4, which is at
most 1 more. So the resets cost at most 4 (2R+6) p per bond.

## Rounding

u = 2^-53, D is the number of bond states, ||.||_F the Frobenius norm.

* **One site.** An environment E goes to sum O[t,s] B_t E B_s^T: two matrix products and a rotation in between. A computed product differs from the exact one by at most n u ||A||_F ||B||_F
  (n: inner dimension; second order is covered by the factors 1.01). Environments that come from the left have spectral norm at most one and ||E||_F <= D^(1/2), and the isometry has Frobenius norm at most D^(1/2). So the two products cost (2D+1) D u, and the rotations, whose
  cosines and sines are products of at most six numbers rounded from 40 digits, less than 69 D u. For environments from the right the trace norm is
  at most one, a product costs D^(3/2) u in Frobenius norm and D^(1/2) times this in trace norm, which is the same. Replacing the computed isometry by the exact one costs 2 eta. The sum is `Strip.local`; every step is a contraction, so these errors add up.
* **F.** With n open sites on the left half and m on the right half, the matrix F[d] has an error of at most 2^n (left error) + 2^m (right error) + 2^n D^(5/2) u in Frobenius norm. (A left environment with error E' changes F, as a matrix in the right open spins, by a matrix of trace norm at most ||E'||, and there are 4^n of them; likewise on the right; the last term is the scalar product of
  the two halves. The matrices that `Edge.full` fills in are signed copies, so their errors are the same.)
* **M.** |F[d; a,a']| <= (P(a) P(a'))^(1/2) with P the distribution of the open spins, and |G| <= 1. So errors e, e', g, g' of every F, F', G, G' change M by at most 1.01 (e + e' + 2^(n+1) e e' + g + g') in Frobenius norm. The changes of basis are unitary; with the phases they cost less than 1e-11.
* **Gates and energy.** `orthogonal` bounds the distance of each gate to its exact polar factor, which defines the state. A bond energy is a linear functional of the density matrix of N spins with
  Frobenius norm (3/4)^(1/2) 2^(N/2-1), which multiplies the error of M in `Sum.bond`.

The total, resets included, is 7.2e-7 per site and is added before the claim is compared, in rational arithmetic.

## Tests

The program's functions were compared with state vectors: the strings F with brute force for random strips of two and four rows (largest difference 4e-16), the whole seam sum with two strips of 8 to 10 spins, all layers applied one after the other
(difference 1e-15), also with a further strip beyond either (22 spins, difference 8e-17), the bonds inside with three strips (3e-16). With 24-bit arithmetic in place of 53 bits the strings moved by at
most 2.4e-6, far inside the bound for 24 bits. With a smaller state (64 bond states) the whole program gave the same energy, -0.668165166, with OpenBLAS kernels for three processor types.

A separate program, written from this text alone and sharing only the numbers of the strip tensors, couplings and gates, computes all 48 bonds of a cell of two strips and two columns one by one, X strip and Y strip separately,
in complex arithmetic. With the couplings and gates of the entry and random strips of four bond states it agrees with `run.py` to 13 digits: -0.082245954997 per site for the first random strip, -0.308949847503 for the second.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not Strassen), as in NumPy's OpenBLAS. mpmath's cosines and sines at 40 digits are right to 20.
