# Certified upper bound for the end of the dimer phase of the Shastry-Sutherland model

`run.py` proves **1/2 <= g_d <= 0.6793**. The contribution is the upper end; the lower end is the theorem of Shastry and Sutherland. On 25 December 2026
the progress threshold for the upper end was 0.7050 and the best one we found among the open submissions was 0.6799099 (#324850).

NumPy and mpmath only. With Python 3.12 and numpy 2.2.6 it takes about 6.5 minutes on one core of a 2.3 GHz Xeon, with a peak of 1.5 GB of memory.

At g = 0.6793 the program constructs a state of the infinite lattice whose energy per site is below -3/8: it finds -0.375035, with an error of
at most 4.8e-6. So e_0(0.6793) < -3/8. Since e_0 is concave, at most -3/8 everywhere and equal to -3/8 on [0, g_d], this gives g_d <= 0.6793.

## The state

Sites (x,y); the dimers are (x,y)-(x+1,y+1) for x even, y odd, and (x+1,y)-(x,y+1) for x odd, y even. The other plaquettes have no diagonal. We call the empty
ones with corner (2X,2R) plaquettes and their sites a = (0,0), b = (1,0), c = (0,1), d = (1,1). This is the layout of the plaquette phase next to the dimer phase.

The lattice is cut into identical horizontal strips of 8 rows. Every strip carries the same infinite matrix-product state, period two columns = 16 sites, with full
spin-rotation symmetry and 400 multiplets on a bond. Then two layers of gates act across every seam, each gate a real orthogonal 256 x 256 matrix that commutes with rotations:

1. **Q**, one gate for every x, on b, d of the top plaquette x of the lower strip, b', d' of the bottom plaquette x above it, and a, c, a', c' of the plaquettes x+1;
2. **G**, one gate for every x, on a, b, c, d of the top plaquette x and a', b', c', d' of the bottom plaquette x above it.

Matrix-product strips joined by layers of small gates are the layout of #301450 and #324850 for this model (three layers there) and of #267515, #272856, #286904 and #296279 for other lattices. The exactly
stationary channel (below) is the idea of #272856. No code or numbers of theirs are used here. **What is new here:**

* Both layers consist of eight-spin gates, 680 parameters each. In a test on a ring of 24 spins the first of them alone (G) recovered 76% of the energy that a cut between strips costs, both together 85%.
* The strip state is not stored. `search` finds it as the ground state of a strip in the field of its two seams. The field is the derivative of the energy of the seams with
  respect to the densities of the strip's edge rows: an operator on up to twelve spins, turned into a matrix-product operator with total-spin labels and compressed to
  about 17 channels by weighting its left and right parts with the state (`FIELD`). It was iterated offline with the gates until steady.
* The evaluation needs the joint density of twelve spins, the two edge rows of six columns. It works with total spin throughout.

`Strip`, `Stored`, `search`, `FIELD`, `SEED`, `GATES` and everything that builds the gates from `GATES` are not trusted. Any numbers they produce give a valid bound.

## The bound

Let u = 2^-53. An operator multiplet X = (X_m), m = -r..r, has size |X| = (sum_m |X_m|^2)^(1/2), with the spectral norm for observables and the trace norm for densities.

**Isometries.** Site y has blocks A[j,k], from bond spin k (doubled) to bond spin j and one spin 1/2. The full tensor is A[j,k] times Clebsch-Gordan coefficients, so it is an
isometry when, for every k, the blocks stacked over j have orthonormal columns. `isometry` makes them orthonormal to rounding and bounds the distance eps to the exact isometry of the
polar decomposition. That exact isometry defines the state. Each use of a site is charged 3 eps.

**Exact stationarity** (idea of #272856). Spins are emitted from right to left. One period maps the bond density by T, a trace-preserving completely positive map. The bond density is
rho = sum over k of rho_k x 1/(k+1), and in these blocks T acts as rho_j -> sum_k A[j,k] rho_k A[j,k]^T for each site. Let p = 1e-8 and Y = rho - (1-p) T(rho). `Channel` checks Y > 0: the
computed Y is within a small bounded distance of p times the maximally mixed state, whose smallest eigenvalue is p/D (D the number of bond states). The strip is defined by the channel that applies the period
with probability 1-p, and otherwise emits 16 maximally mixed spins and prepares Y/Tr Y. It leaves rho exactly invariant, since Tr Y = p Tr rho. Hence every reduced density of the strip follows from rho at the
end of the period of its last spin, for any length of strip. Replacing the channel by T costs 2p in trace norm per period. Dividing by Tr rho is charged in `start`.

**Variational principle.** On periodic L x L lattices with L a large multiple of 2 x 8, cut every strip at one place, start it in rho there, and omit the gates across that cut. This is a mixed state of the finite
system. All but O(L) bonds have the energy computed here, so e_0 is at most this energy per site.

**Which bonds.** `all_terms` lists the bonds of one period of a strip (16 sites, 32 square bonds, 8 dimers) by the way their energy is computed, and checks that every bond of the lattice occurs exactly once with its strength: inside a strip
away from the gates, inside a block (a top plaquette and the bottom plaquette above it), from a block to the next plaquettes of the two strips, and between neighbouring blocks. The
gates of different seams never meet, and no bond reaches two seams.

**Reduced densities.** The operators on n spins that commute with rotations have an orthogonal basis of "paths": at every spin take the identity or the vector 2S, and couple to total
rank h_1, h_2, ..., h_n = 0 with Clebsch-Gordan coefficients. All paths have the squared Hilbert-Schmidt norm 2^n, up to the powers of two that `density` divides out. The density is the sum over paths P of <P> P / |P|^2.
`half` and `pieces` contract all paths from both sides (924 for six spins) and `density` joins the halves.

A multiplet of rank r on a bond is stored by its reduced blocks X(a,b), in the normalisation X_m = sum X(a,b) x tau_m(a,b) ((a+1)(b+1))^(1/4), where the Clebsch-Gordan tensor tau(a,b) has norm one (doubled spins). One site
then acts as X'(c,d) = sum w A[a,c]^T X(a,b) A[b,d], where w is a contraction of Clebsch-Gordan coefficients. `weight` evaluates it with 40 digits and rounds once. For densities the blocks are
scaled by ((a+1)(b+1))^(1/2), which gives the same rule in the opposite direction with the same w.

*Only blocks with a <= b.* Exchanging the two bond spins changes w by a sign: w(r,h; b,a,d,c) = s (-1)^((a-b+c-d)/2) w(r,h; a,b,c,d) with s = 1 for the identity and s = (-1)^((r+2-h)/2) for a vector (`signed_weight` checks it for every
weight used; it says that spins at different sites commute and that S_m^T = (-1)^m S_-m). So, by induction, X(b,a) = s_P (-1)^((a-b)/2) X(a,b)^T for the stack of every path P, with s_P the product of the signs along the path; it holds at the start, where X is the identity or the symmetric rho.
In the product of the two halves, paths of opposite sign give zero and the others count blocks with a < b twice.

**Rounding.** `product` splits both factors so that their leading parts multiply exactly, and returns a bound on the Frobenius norm of the error. `step` adds these up for every block, and over blocks in quadrature, since blocks are
orthogonal. It turns reduced blocks into full operators with the factor sqrt(k+1) <= sqrt(10) (observables), times sqrt(D) for densities (where the scaling only helps), since the bond spins are at most 9/2. The bound is for the whole stack of paths at once: the root
of the sum of squares. In exact arithmetic a step without a vector does not increase |X|, and a step with one multiplies it at most by the size of 2S, 5^(1/2) = `KAPPA`, summed over the ranks it can lead to, because the coupling r x 1 -> h is unitary. So
the exact stack over n spins has size at most `SIZE`^n with `SIZE` = 6^(1/2), which multiplies the isometry errors and the errors of the other half. If the errors of the <P> have root sum square d, the density has trace-norm error at most 2^(n/2) (sum d_P^2/|P|^2)^(1/2) = d.

**Gates.** `gate_error` bounds the distance from the numerical gate to a gate that is exactly orthogonal and exactly invariant, whatever the origin of the numbers: the average of R G R^-1 over all rotations is
invariant. Every rotation of an even number of spins 1/2 has an angle of at most pi, so the average is at most pi |[G,S]| away. Its polar factor is orthogonal, still invariant, and no further away than |G^T G - 1|. These exact gates define the state.

**Seams.** All gates commute with rotations, so <S_i.S_j> = 3 <S^z_i S^z_j> everywhere. A gate behind which all but some spins are traced out acts on the densities of the two strips as a fixed linear map (`through`). For two neighbouring blocks, with
the gates Q on both sides absorbed in this way and the bond operator dressed by G on both blocks, one gate Q (and its transpose) remains in the middle, with six spins of either strip inside and outside. `side` contracts it as

    3 sum over s,t of tr( W_st^T K U_st K^T ),

where K is Q read as a matrix from (outputs in block x, inputs from the lower strip) to (outputs in block x+1, inputs from the upper strip), W contains the density of the lower strip and U that of the upper one, and s, t run over the 256 x 256 operators on the outer columns. Conservation of S^z splits the sum
into sectors, and turning over all spins shows that opposite sectors are equal, so half of them are computed; the densities and the gates are made exactly symmetric under this first. No approximation is made. Rounding is bounded with Frobenius norms of the factors.

A density error costs at most 3/4 of its trace norm per unit of bond strength, the spectral norm of S_i.S_j. The total error allowance is added to the energy before it is compared with -3/8, in rational arithmetic.

**Lower end.** For g <= 1/2 the dimer state is a ground state: H is a sum over the two triangles of every dimer, each with half of the dimer bond and two square bonds, and such a triangle has the levels -3/8, 1/8 - g and 1/8 + g/2.

## Tests

* `Seams` against explicit state vectors of 24 spins (two random singlets of twelve spins, all five gates applied one after the other, every bond measured directly), for the fitted gates and for random ones: agreement to
  12 digits for the bonds inside a block and between blocks; the same with 18 spins for the bonds to the next plaquettes.
* The reduced densities of up to ten spins agree to 1e-14 with an older version that computes all blocks and keeps vectors as S, which in turn agreed with a separate program that only uses conservation of S^z (to the 1e-7 of its single precision).
* The energy of both layers agrees with a separate program (automatic differentiation, compressed densities) that was used for the fits.
* A separate program, written from this text alone and sharing only the numbers of the strip tensors and the gates, works in ordinary spin states with its own geometry. It agrees on the reduced densities
  of a random strip (all pairs used, nine and twelve spins) to 1e-15, on the bonds at a seam for edge densities with total spin 1, 2 and 3 instead of singlets (state vectors of 24 spins) to 1e-15, and on the whole energy per
  site, bond by bond from the definition of the lattice, for strips made of independent random singlets of 16 spins to 14 digits, with the fitted gates and with random ones.
* The error allowances of `product`, `isometry` and `gate_error` were 3.7 to 1000 times the true errors, found with 80-bit arithmetic and an exact projection of the gates.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not Strassen), as in NumPy's OpenBLAS.
