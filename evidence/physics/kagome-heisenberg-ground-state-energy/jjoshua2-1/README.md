# Certified upper bound for the spin-1/2 kagome Heisenberg antiferromagnet

`run.py` proves **-1/2 <= e_0 <= -0.43394** per site (J = 1). The contribution is the upper end. On 24 December 2026 the best
upper end we found among the open submissions was -0.433871 (#296279). The lower end is the elementary one from the problem
page: see #344906 and #252723 for stronger ones.

NumPy and mpmath only. With Python 3.12 and numpy 2.2.6 it takes about 7 minutes on one core of a 2.3 GHz Xeon, with a peak of 0.9 GB of memory.

## The state

Cells (x,y) hold A, B, C, and the triangles are A(x,y), B(x-d,y), C(x,y-d) for d = 0, 1. The lattice is cut into identical strips
four rows of cells wide. The C sites between two strips belong to the upper strip (larger y) for even x and to the lower one for odd x.
Every strip carries the same infinite matrix-product state with period 24 sites and full spin-rotation symmetry. Two layers of
gates then act across every seam, each gate a real orthogonal 32 x 32 matrix that commutes with spin rotations. With H-1 and H the
rows of cells on both sides of the seam, for all x (two different gates, for x even and odd):

1. on C(x,H-1), B(x,H-1), A(x+1,H-1), A(x,H), B(x,H)
2. on C(x,H-1), A(x,H-1), B(x,H-1), A(x,H), B(x-1,H): the two triangles that meet in C

Cutting the lattice into four-row strips and joining them with the gate of layer 2 is the layout of #267515, #272856, #286904 and #296279.
The exactly stationary channel (below) is the idea of #272856, also used in #286904 and #296279, here with one reset per period. #296279
already used spin-reduced tensors in its search. No code or numbers of theirs are used here.

**What is new.**

* The strip state is not stored. `search` finds it as the ground state of a strip Hamiltonian: S_i.S_j on the bonds no gate
  touches, plus the 45 terms of `EDGE` (products of one or two S_i.S_j near the two edges). These terms are the
  derivative of the total energy with respect to the strip state, iterated offline to self-consistency. So the file size does not
  limit the bond dimension.
* The first gate layer.
* The evaluation works with total spin throughout (below), so the proof takes little of the running time.

`Mpo`, `Strip`, `ground`, `search`, `EDGE` and `GATES` are not trusted. Any numbers they produce give a valid upper bound.

## The bound

Let u = 2^-53. An operator multiplet X = (X_m), m = -r..r, has size |X| = (sum_m |X_m|^2)^(1/2), with the spectral norm for observables
and the trace norm for densities.

**Isometries.** Site y has blocks A[j,k], from bond spin k (doubled) to bond spin j and one spin 1/2. The full tensor is A[j,k] times
Clebsch-Gordan coefficients, so it is an isometry when, for every k, the blocks stacked over j have orthonormal columns.
`isometry` makes them orthonormal to rounding and bounds the distance eps to the exact isometry of the polar decomposition. That
exact isometry V defines the state. Each use of a site is charged 3 eps.

**Exact stationarity** (idea of #272856). Spins are emitted from right to left. One period maps the bond density by T, a trace-preserving
completely positive map. The bond density is rho = sum over k of rho_k x 1/(k+1), and in these blocks T acts as
rho_j -> sum_k A[j,k] rho_k A[j,k]^T for each site. Let p = 1e-8 and Y = rho - (1-p) T(rho), with T for the exact V. `Channel` checks Y > 0: the
computed Y is within a small bounded distance of p times the maximally mixed state, whose smallest eigenvalue is
p/D (D the number of bond states). Then rho = sum_n (1-p)^n T^n(Y) is positive. The strip is defined by the
channel that applies the period with probability 1-p, and otherwise emits 24 maximally mixed spins and prepares Y/Tr Y. It leaves rho
exactly invariant, since Tr Y = p Tr rho. Hence every reduced density of the strip follows from rho at the
end of the period of its last spin, for any length of strip. Replacing the channel by T costs 2p in trace norm per period. Dividing by Tr rho
is charged in `start`.

**Variational principle.** On periodic L x L cells with L a large multiple of 4, cut every strip at one place, start it in rho there, and
omit the gates across that cut. This is a mixed state of the finite system. All but O(L) bonds have the energy computed here, so e_0 is at most
this energy per site.

**Which bonds.** `networks` lists the 48 bonds of one period. It checks that all 24 sites have four bonds, that gates of
one layer do not overlap, and that no bond reaches two seams. 24 bonds touch no gate at all. For the other 24 it builds the light cone: the bond operator, the gates in its
past, and one reduced density of each of the two strips (they are independent), of up to 8 spins.

**Reduced densities.** The operators on n spins that commute with rotations have an orthogonal basis of "paths": at every spin take the
identity or the vector S, and couple to total rank h_1, h_2, ..., h_n = 0 with Clebsch-Gordan coefficients. The number of paths is
the Catalan number, the dimension of that space, and a path with s vectors has squared Hilbert-Schmidt norm 2^(n-2s). So the
density is the sum over paths P of <P> P / |P|^2. `half` contracts all paths from both sides and `density` joins the halves.

A multiplet of rank r on a bond is stored by its reduced blocks X(a,b), in the normalisation
X_m = sum X(a,b) x tau_m(a,b) ((a+1)(b+1))^(1/4), where the Clebsch-Gordan tensor tau(a,b) has norm one (doubled spins). One site
then acts as X'(c,d) = sum w A[a,c]^T X(a,b) A[b,d], where w is a contraction of Clebsch-Gordan coefficients. `weight` evaluates it
with 40 digits and rounds once. For densities the blocks are scaled by ((a+1)(b+1))^(1/2), which gives the same rule in the opposite direction with the same w.

**Rounding.** `product` splits both factors so that their leading parts multiply exactly, and returns a bound on the Frobenius
norm of the error. `step` adds these up over blocks. It turns reduced blocks into full operators with the factor sqrt(k+1) <= sqrt(10) (observables)
or sqrt(D) (densities, where the scaling only helps), since the bond spins are at most 9/2. The bound is for the whole stack of paths at once: the root of the sum of squares. In exact arithmetic
a step without a vector does not increase |X|, and a step with one multiplies it at most by the size of S,
(1/4 + 1/2 + 1/2)^(1/2) = `KAPPA`, summed over the ranks it can lead to, because the coupling r x 1 -> h is unitary. So the exact stack over
n spins has size at most `SIZE`^n with `SIZE` = (1 + `KAPPA`^2)^(1/2) = 3/2, which multiplies the isometry errors and the errors of the other half. If the errors of the
<P> have root sum square d, then the density has trace-norm error at most
2^(n/2) (sum d_P^2/|P|^2)^(1/2) <= 2^n d.

**Gates.** `orthogonal` makes each gate orthogonal to rounding, and the distance to the exact polar factor is charged. `contract` carries a
bound on the Frobenius norm of the rounding error through every pairwise contraction. A density error costs at most
3/4 of its trace norm per bond, the spectral norm of S_i.S_j.

The total error allowance is about 3e-7 per site and is added to the energy before the claim is compared, in rational arithmetic.

**Lower end.** The spins of a triangle have total spin at least 1/2, so its three bonds add up to at least -3/4, and there are two triangles for
three sites.

## Tests

The reduced densities and the energy agree to 4e-10 with a separate program that uses only conservation of S^z and has different
contraction code. The search reproduces the exact energy 1/4 - ln 2 of the Heisenberg chain to 1e-5 with 34 multiplets.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.
