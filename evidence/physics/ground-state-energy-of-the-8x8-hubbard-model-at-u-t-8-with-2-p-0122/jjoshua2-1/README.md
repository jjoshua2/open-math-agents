# Improved two-sided certified interval for 8×8 Hubbard

**−2300621/2400000 ≤ E0/64 ≤ −160913/250000**, i.e. [−0.9585920833333333,−0.643652]. Width 0.3149400833333333, smaller than our prior −0.9669329167 lower with identical upper by 0.0083408333/site. The target width 0.001 remains open. Both standalone proofs embedded below use Python and NumPy only, no files or network.

## Lower bound: gauge-enriched 3×3 open-cluster certificate

Use 64 translates of an open 3×3 square. Define K=Σ_b w_b T_b+Σ_i U_i n_i↑n_i↓−Σ_i μ_i(n_i↑+n_i↓)+G, where T_b=−Σσ(c†_iσc_jσ+h.c.) and G comprises zero-sum pair operator gauges below. Fixed rational numerators (q=100000):
- w center-to-edge=172406 (4 bonds), perimeter=63797 (8 bonds).
- U corner=248041, edge=568986, center=1531892.
- μ corner=−10623, edge=176267, center=405418.
- c=−1509650/q.

Additional pair gauges use three D4-symmetric classes with signed coefficients g: (0,1) displacement class +2 center-to-edge, −1 perimeter; (1,1) +1 center-to-corner, −1 edge-to-edge diagonal; (0,2) −2 opposite-edge centers, +1 length-2 corner-to-corner. For each class multiply g by the following operator coefficients (units 1/q):

|Operator / class| (0,1) | (1,1) | (0,2) |
|---|---:|---:|---:|
| n_i n_j | 6865 | -4979 | -25284 |
| 4 S_i·S_j | 2350 | -5100 | -2758 |
| hopping | 0 | 5105 | -1553 |
| pair transfer | 25750 | 35913 | 11076 |

Each `4 S_i·S_j` spin-exchange operator has diagonal `(n_i↑−n_i↓)(n_j↑−n_j↓)` and off-diagonal −2 times the product of two same-spin Fock hopping signs for opposite-direction spin swaps. Pair transfer `P_i† P_j+h.c.` with `P_i=c_i↓ c_i↑` has off-diagonal +1 times that product for simultaneous hops in the same direction. These are spin scalars; all terms preserve total spin and each spin's particle number. Hopping signs count occupied same-spin orbitals strictly between endpoints.

The checker counts the contribution of each physical torus pair for each gauge class exactly and finds zero, so all G terms cancel as operators (not a mean-field or state-dependent cancellation). The weighted nearest bonds sum to 6 on each global bond; weight of onsite U sums to 48=6×8 at each site. Chemical-potential sum m=4μ_corner+4μ_edge+μ_center is uniform. Thus 6H−mN=Σ_R K_R. After rigorously verifying K_R≥cI below, the fixed N=56 sector gives E0/64 ≥ (c+(7/8)m)/6=−2300621/2400000.

### Exact positivity checks

The integer matrix M=q(K−cI) is assembled in a spin-separated Fock basis using NumPy integer COO arrays; no SciPy is used. Exact sorted-index lookups check matrix symmetry, uniqueness of entries, and signed-permutation conjugation. Each same-spin hopping sign counts fermions strictly between source and target in the chosen orbital ordering. For each total local electron count 0 through 18 the minimal nonnegative magnetization sector suffices: spin SU(2) symmetry ensures every spin multiplet has a representative with S_z=0 for even particle number or +1/2 for odd. No smaller total-spin restriction is made.

To avoid giant dense matrices, exploit exact spatial D4 symmetry. Let X and Y denote orthogonal reflection generators, D the diagonal spatial exchange. Each is an exact signed permutation of the Fock states, attaching the fermionic sorting parity in each spin. The checker tests they are involutions and commute with M; X and Y commute, and DXD=Y, DYD=X. For equal X/Y eigenvalues use both diagonal reflection parities D=±1. For unequal eigenvalues the two mixed sectors are mapped unitarily onto one another by D, so certify one and count both. For even electron counts additionally split under spin exchange, an exact involution commuting with all spatial generators and M. Thus every joint sector is covered, not merely a chosen one.

Project each orbit's representative basis vector with the signed group sum formed from (I+s_j R_j), s_j=±1; diagonal reflection preserves the equal-parity X/Y subspaces, and the eigenvector equations below check this directly. Divide each nonempty integer orbit projection by its common nonzero magnitude to form a column. Code checks every generator's eigenvector equation, checks positive diagonal and no off-diagonal entries of the integer column Gram, and sums sector dimensions (double-counting the certified mixed sector only to account for its D-conjugate) to the full Fock basis dimension. Therefore the projected columns span the full sector. The projection has disjoint column supports, represented by one column index and signed coefficient per original basis state. An exact integer scatter-add forms each projected matrix M0=V^T M V from the COO entries, using a checked conservative bound `len(val)*max(abs(val))<2^63` to prevent overflow in any partial sum. All nonempty projected matrices are tested.

For each M0, numerical Cholesky of M0−500I generates a candidate factor, rounded to an integer matrix R at dyadic scale S≤2^14. The checker verifies exact row-norm bounds by chunked integer products, ensuring every partial sum and multiplication fits int64, and final maximum squared row norm <2^53. The computation R R^T uses a double-precision matrix multiply solely because these dot products are exactly integer-representable: each product and every partial sum has magnitude bounded by the maximum squared row norm (Cauchy–Schwarz), hence <2^53, so all additions and multiplications are exact binary64 operations. The result's integrality and range are checked.

The program forms exact residual J=S²M0−RR^T with checked int64 bounds and verifies its symmetry and strictly positive diagonal-dominance margins on every row. By Gershgorin J is positive definite. RR^T is positive semidefinite, so M0 is positive definite. This proves K≥cI, irrespective of the numerical quality of the proposed Cholesky. Failed algebraic tests abort the checker. The default path uses fixed rational coefficients only; it does not run the exploratory optimization. All 125 nonempty sectors are checked.

# Certified improved variational upper bound for 8×8 Hubbard

Hamiltonian is the stated square torus (128 distinct undirected nearest-neighbor bonds), U=8, t=1, N_up=N_down=28. All energies are divided by 64. The previous bound was −0.603639/site. This package certifies **E0/64 ≤ −643652/1000000**. The combined run.py also computes the weighted 3×3 lower certificate described above.

## Trial state and contractions

For each spin, take the wedge of the 28 columns of the embedded real 64×28 integer matrix A. Exact Fraction Gauss–Jordan inversion of G=A^T A certifies rank 28. The normalized Slater one-particle projector is P=A G^{-1} A^T. Define E_(p,q)=c_p^† c_q and E_None=I. Let Phi be the product of the normalized up/down Slaters. The trial is Psi=Σ_j w_j E_(a_j)^up E_(b_j)^down Phi, with all w_j integers and 1,985 explicitly embedded pairs. Each E preserves particle number, so Psi lies in the required sector. The opposite-spin even operators commute. The terms include identity, densities, nearest-neighbor opposite-spin density correlations, exchange-like opposite directed bilinears, pair hopping, and density-assisted hopping products. Real coefficients used; no symmetry assertion or assumption about the actual ground state.

For a Slater with real symmetric P, the expectation of an ordered product E_(a1,b1)…E_(ak,bk) is a determinant of the k×k matrix M_ij=P[a_i,b_j] for i≤j and M_ij=P[a_i,b_j]−δ_(a_i,b_j) for i>j. This follows directly from fermionic Wick's theorem: move each creation operator into the row order and pair it with the annihilator in its column; the contraction of reversed operators is −⟨c_b c_a^†⟩=P[a,b]−δ. Identity factors are omitted. Bra E_pq^† = E_qp. Each norm matrix entry requires no more than k=2; each one-body insertion requires k≤3. Inserting all 256 directed nearest-neighbor hopping terms in each spin (with coefficient −1) gives Kσ; inserting n_i gives Zσ,i; let Nσ be overlap. For each anchor pair the full spin-product norm is N_up N_down; Hamiltonian term is K_up N_down + N_up K_down +8 Σ_i Z_up,i Z_down,i. This exactly represents all 512 kinetic terms and all 64 interaction terms. Sum over both anchor indices weighted by w_j w_k to get H=⟨Psi|H|Psi⟩ and S=⟨Psi|Psi⟩, with Phi normalized. If S>0 the Rayleigh quotient H/(64 S) bounds E0/64 from above.

## Rigorous fixed-point implementation

Every A, G, inverse-derived rational P entry, and witness coefficient is computed or stored exactly. Fixed denominator B=2^50; the program floors each exact P entry times B using Python integers. Since P is an orthogonal projection, its entries lie in [−1,1] and diagonal in [0,1]. The rounded P and reversed contractions also lie in [−1,1] after dividing by B, and differ from their true values by <1/B.

`mul(x,y)` is exactly floor(xy/B), via signed Euclidean quotient/remainder with R=2^25 and B=R²: x=x_h R+x_l and y=y_h R+y_l, 0≤x_l,y_l<R. Then with c=x_h y_l+y_h x_l,

floor(xy/B)=x_h y_h + floor(c/R) + floor(((c mod R) R+x_l y_l)/B).

This identity holds for signed inputs, no use of floating-point arithmetic. Operands in all calls are bounded by 256(B+32) and B+32 respectively (where the larger bound applies to summed kinetic moments); the quotient and remainder products and cross terms are bounded by 258 B, the last numerator <2B. Thus every intermediate fits signed 64-bit. In triple products, both floor operations introduce errors <1/B in normalized units; propagated error is ≤2/B for factors of magnitude ≤1. Rounding the three original contractions contributes ≤3/B by telescoping, so each determinant term has absolute error ≤5/B. Six terms give ≤30/B; use the conservative uniform bound 32/B for all determinants of size ≤3, including one- and two-factor identity cases. Each *true* Slater moment of products of one-body bilinears has absolute value ≤1 by operator norms, and rounded values are ≤1+32/B. The program checks the corresponding bounds on its integer tables.

For multiplying two independently approximated spin moments, the absolute error is at most 64/B+1024/B²+1/B <66/B, including the final floor. Multiplying the aggregate kinetic matrix (sum of 256 moments of one spin) by the opposite norm has error at most 256(64/B+1024/B²)+1/B <256·66/B. Thus every norm matrix element has error ≤66/B, and every full Hamiltonian matrix element error ≤(512+8·64)*66/B=67584/B. Raw intermediate determinant additions are bounded by 6B, kinetic sums by 1536B even before tighter validated bounds, and full matrix element intermediate additions by less than 2048B. These are well below signed 64-bit limit. Matrix-element arithmetic uses NumPy int64 with only integer operations and exact floor division. The weighted quadratic forms then use Python unbounded integers. No weighted product is performed in int64.

Let N_hat,H_hat denote the final Python integer sums (scaled by B). W=(Σ_j |w_j|)^2. True norm and energy numerator multiplied by B lie in [N_hat−66W,N_hat+66W] and [H_hat−67584W,H_hat+67584W]. The program proves N_hat−66W>0 and H_hat+67584W<0. The upper end of the trial energy interval therefore is (H_hat+67584W)/(64(N_hat+66W)), computed as an exact Fraction (negative numerator: larger positive denominator gives larger quotient). The lower end of the *trial* energy interval similarly uses H_hat−67584W and N_hat−66W; it is NOT a lower bound for the ground state. Finally, rounding the rational upper endpoint upward to six decimals preserves the ground-state upper bound.

## Measurements and controls

The exact on-site-only earlier result −0.6036393788833 is reproduced. The generalized density-only nearest-neighbor ansatz gives exactly −0.6406590012539297/site, upper −640659/1000000 using pure Python integer arithmetic (`run_density.py`, ~67 seconds). Distance-2 density trial screened −0.640736; no exact check attempted. The bilinear Ritz screen incrementally improves to −0.641777323 (exchange), −0.642191320 (pair hopping), then −0.643652304 (assisted); such floating screens are used only to choose witnesses. The final fixed-point certificate independently gives trial interval [−0.6436523494878418, −0.6436522588968404], upper ceiling −643652/1000000 (35.05 sec). Exact rational endpoints and intermediate integer sums appear in `certified_assisted.json`. The prior direct-density exact witness has independently validated arbitrary mixed-spin anchor products on a nontrivial 4-site model, and `validate_bilinear.py` independently checked all 289 direct Fock bilinear overlap entries, kinetic sums, local densities, and 20,000 signed fixed-point multiplications. These are separate tests of implementation, not substitutes for the proof above.

To reproduce standalone: `python run_bilinear.py` (Python 3 and NumPy, no SciPy dependency, no external inputs or network). NumPy is used only for integer arrays; every output claim is rational. `run_density.py` is a standard-library-only alternative with a slightly weaker upper bound. Complete selection scripts: `general_density.py`, `bilinear.py`, `certify_bilinear.py`, `pack_density.py`, `pack_bilinear.py`; original orbitals in `orbitals.json`; all logs and integer witness rows included. For new standalone `run.py` containing the stronger separate lower certificate, call `upper_bound()` and combine the exact Fraction result with independently computed lower endpoint.


**Combined replay:** `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py`; the prior 2×3/2×4 lower and density-only upper scripts are historical controls, not inputs to this combined verifier.


Combined replay: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py`. The upper witness is unchanged from v3; the new lower proof adds rigorously canceling operator gauges and a joint rational weight retune.
