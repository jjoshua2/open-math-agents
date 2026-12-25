# Corrected enclosure for the spin-1/2 triangular Heisenberg antiferromagnet

The verifier certifies the enclosure [-0.568454, -0.5468] per site (J=1). This revises our own #353517 lower claim -0.5687, preserving its upper claim -0.5468. The upper strip optimizer and certification code and proof are retained; the lower uses the same-source finer overlap coefficients from jjoshua2/open-problems commit 309e4a4be4c5d113e2bc0c498e56fa310512209d (research/triangular-bounds/lower/entropy/c16_J2_0.npz), with original public compressed initial L and explicitly corrected numerical proof. Credit the original Claude collaboration, not new ansatz invention. The original PR body quotes older values, while its actual claim.json was -0.5687,-0.5468.

NumPy and Python standard library only, self-contained run.py. Python -I run.py, one core, final line exact rational interval.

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

**What is stored.** The X_j coefficients are the archived finer weights in embedded NPZ bytes (same T=77294/2^20, beta=1, same overlap classes; full coefficient counts 30954,25886,29624,8524). Initial L remains the original stored integer DATA_L proposal. Any finite symmetric X and L are admissible; all search convergence is untrusted.

**Corrected numerical certificate.**
Exact D3 symmetry relations, representation multiplicity dimensions from characters of spin weight spaces and orthogonal projector rank verified. Numerical basis Y projected by exact P has Z=PY. Bound d1=||Y-Z||_F from projector residual and conservative path arithmetic. Orthogonality gives Y^TY-Z^TZ=(Y-Z)^T(Y-Z), hence eta=||Z^TZ-I||_F bounded by checked Gram residual plus d1². Exact nearest projected isometry U satisfies ||Z-U||_F<=eta (|sigma-1|<=|sigma²-1|); eta<.001. E partner is (R+I/2)2/sqrt(3) (isometric within E+, global norm sqrt3<=1.8), so its error is bounded by 1.8d1+eta plus path arithmetic. Different exact irrep blocks/partners orthogonal. Corrected lift averages g exact Schur partners, accounts for basis deviation and product/accumulation error explicitly. Separate additive exponent error terms summed, max only across orthogonal spin blocks. Add 1e-5 exponent safety reserve, and verify eigvectors by actual polar and spectral residuals. A delta perturbation of the exponent bounds *scalar* trace-exp ratios by exp(delta) for each s via spectral monotonicity under shifts, never matrix-exponential operator monotonicity.

For the shifted exponent, exact orthogonal rep-stack factors have norm<=1+2e-10 after computed bounded weights; sum Frobenius differences in quadrature, then bound product deviation by 2.01r+r². Omitted eigenvalues m<top−36 bounded by 1e-15. Exact spin multiplicity ratio partial trace opnorm2, separate weighted block product and addition errors. Exact exponential elementary-function envelope: |a|<=128, reduce a/512, degree16 Taylor at |z|<=1/4 and nine squarings; tail<2.11e-25, relative arithmetic error<6.2e-12 plus argument rounding, reserve 5e-11. True retained exp eigenweights <=(1+2e-10) computed squared weights; this common Loewner factor stays outside positive partial trace and log Fréchet derivative, and +2e-10 on final log >=log(1+2e-10). No artificially enlarged additive exp error. Log derivative positive via integral of (exp L+tI)^−1 M (exp L+tI)^−1; additive eps M error induces diagonal correction eps exp(−L). Compute Hadamard kernel with sinhc(d) positive recurrence through k=128, d<=64, tail<1e-45 and relative reserve1e-12. Further explicit Frobenius safety margin.
Largest eigenvalue via direct residual tI−Y−FF^T: F is arbitrary finite numerical factor, FF^T PSD, so lambda_max(Y)<=t+||residual||. Product gamma dot bound and diagonal/subtraction rounding included; no assumed reliable Cholesky result. Final scalar log by correctly-rounded Decimal precision80 and exact rational outward floor. Frobenius guards 1+1e-7 and absolute subnormal allowance 1e-140, ordinary IEEE nearest arithmetic/sqrt and sums/products only. Proposal stages untrusted. Independent skeptical reviewer checked corrected D3 basis and lower proof arithmetic. The source upper proof above is left intact.

**Checks with other code.** On 10 sites with random X_j and L, a separate program without spin-coupling paths (plain 1024 x 1024 matrices) gives the same bounds to 4e-8. For product
states with random periodic patterns of spins, K averaged over all lattice symmetries gives the exact energy per site to 1e-16. This tests the site maps and the stored
numbers as `run.py` uses them. All code, also for the searches, is at https://github.com/jjoshua2/open-problems/pull/30.

## Assumptions

IEEE double precision, rounding to nearest, and matrix products formed from ordinary sums of products in any order (not
Strassen), as in NumPy's OpenBLAS.

## Cold replay and exact comparison
Python -I run.py, one assigned CPU, strict 2GiB virtual-memory cap and 590-second wall timeout, finished in 463.8s, peak reported RSS 1.58GB. Printed exact interval [-1421133/2500000,-1093719/2000000] = [-0.5684532,-0.5468595]. The declared interval is conservatively outward with the prior upper −0.5468 retained. The upper optimizer reached D400 with five sweeps; the original upper contraction/finite-block proof gave arithmetic allowance 5.9e−6 and finite-block allowance 8.3e−6 per site. This is a cold independent rerun of the same self-contained three files; if a different machine has slower CPU, its adaptive upper proposal may have fewer sweeps and must itself pass exact claim comparison.


## Size-compliant replay (December 25, 2026)

The original stronger full-size proof at commit 06b2227a55713b9a546f9fc5ad68cc8cd9bf3b85 is retained in history; it exceeded the arena's 200,000-byte run.py cap. The replacement is a standalone 191,087-byte checker, retaining the original declared interval and proof. It encodes the lower sources more compactly, rounds the selected numerical *proposal* and re-certifies the lower rather than trusting the proposed values, and preserves the original upper gate and finite-block argument. Propagation and gathering of the independent word combinations are processed in blocks; the original per-output arithmetic term count and gamma error allowances are retained. The gather BLAS kernel can change rounding, so we do not assert bit-identical contractions; the bound includes floating error. The full fresh, strict one-core / 2 GiB virtual memory / 590 s cold replay completed in 521.34 s, maximum RSS 1,567,076 KiB, exit 0, exact printed interval [-355281/625000,-1093719/2000000] = [-0.5684496,-0.5468595]. This is wholly inside the unchanged declared [-0.568454,-0.5468]. Both lower and upper comparisons were checked; no claim of a more accurate physical true ground energy. SHA256 run.py: 681b22590031052082f912415da4ecdc34efbd65c8f6e340816d886962677106.
