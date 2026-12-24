# Certified two-sided interval for the 8×8 Hubbard model

We certify -16039/14000 ≤ E₀/64 ≤ -603639/1000000, improving both endpoints of the starter interval [-1.58211,-0.05085]. Its width is 0.542004 rather than 1.53126 (about 64.6% narrower). The target width 0.001 is not yet reached. The standalone run.py computes both bounds, and the last JSON line contains exact rational endpoints.

# Rigorous Hubbard lower bound from rectangular clusters

**Problem.** A periodic 8×8 nearest-neighbor lattice has 64 sites and 128 undirected bonds. In the fixed sector with 28 spin-up and 28 spin-down particles, the Hamiltonian is (H=-\sum_{\langle ij\rangle,\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})+8\sum_i n_{i\uparrow}n_{i\downarrow}).

**Operator decomposition.** Take all 64 translations of a 2×3 open rectangle and all 64 translations of its 90° rotation. Each horizontal bond occurs 4+3=7 times; each vertical bond occurs 3+4=7 times; each site occurs 6+6=12 times. Let (K_R) consist of the seven internal nearest-neighbor bonds, with hopping 1 and on-site coefficient (14/3). Then exactly (H=(1/7)\sum_R K_R), since (12(14/3)/7=8). The proof does not assume factorization of the global state or absence of entanglement.

Let (N_R=\sum_{i\in R,\sigma}n_{i\sigma}), and (\mu=197/200). The code proves the local operator inequality (K_R-\mu N_R\succeq-9181/1000\,I). It checks every local up/down-particle sector (spin exchange symmetry permits restricting to (u\le d)). Because (\sum_R N_R=12N), with (N=56), the energy per site obeys
$$
\frac{E_0}{64}\ge \frac{2}{7}\left(-\frac{9181}{1000}+\frac{197}{200}\frac{21}{4}\right)=-\frac{16039}{14000}.
$$
There is no boundary or thermodynamic approximation.

**Exact positivity test.** In a local Fock basis, the matrix (A=K_R-\mu N_R+(9181/1000)I) has integer numerator over 3000. Fermion hopping signs are obtained by counting occupied same-spin orbitals strictly between source and destination in the chosen ordering. The two species have a fixed block ordering; the signs involving the other species cancel in a number-preserving hop. The code generates a candidate lower triangular factor by numerical Cholesky of (A-0.0005I), rounds it to an integer matrix (B) in units (S=2^{22}), then computes the product (BB^T) using signed 64-bit integer arithmetic. It first checks the exact bound (n\max|B_{ij}|^2<2^{63}), which prevents overflow in all dot products. All residual arithmetic uses Python integers. It checks every row of
$$
3000 S^2(A-BB^T/S^2)=S^2(3000A)-3000BB^T
$$
for nonnegative diagonal at least as large as the sum of absolute off-diagonal entries. This real symmetric matrix is positive semidefinite by the Gershgorin theorem. (BB^T) is positive semidefinite, so their sum (A) is positive semidefinite. Floating-point Cholesky is only used to propose (B); no floating-point eigenvalue or rounding error is relied on for the proof. A failed certificate raises an exception.


## Variational upper bound (periodic 8×8, 28↑+28↓, t=1, U=8)

The fixed real integer matrices A↑ and A↓ in the program each have dimensions 64×28. Their respective column wedges define a product of Slater determinants Φ in the correct particle-number sector. Both Gram matrices Gσ=AσᵀAσ are invertible, proved constructively by exact rational Gauss–Jordan elimination. An orbitally orthonormal Slater representative has the same normalized expectations, whose real one-particle density matrices are Pσ=AσGσ⁻¹Aσᵀ. The program computes Gσ⁻¹ exactly using Fraction, extracts a common positive denominator dσ, and stores Pσ as an integer matrix divided by dσ.

Define D_a=n_{a↑}n_{a↓} for each site a, and D_None=1. Our trial is Ψ=∑_a w_a D_a Φ, for integer coefficients w in the program. In particular, particle numbers are unchanged. This is not a stochastic estimate: all overlaps and Hamiltonian entries are Wick contractions of the exact projectors. For one spin, expectations of products of occupations at distinct sites S equal det P[S,S], with repeated occupation factors removed since n_i²=n_i. For a hopping between distinct sites i,j and left/right anchor occupations a,b, the spin factor ⟨n_a c_i† c_j n_b⟩ vanishes for a=j or b=i. A factor a=i or b=j can be removed using the canonical anticommutation relations. All remaining distinct occupation sites S commute with the hopping; Wick's theorem gives det P[(i,S),(j,S)]. A missing anchor denotes identity. These determinants involve at most three rows. The implementation scales every one-spin moment by dσ³ to represent it as an integer exactly. Both spin systems are independent in Φ, so the expectation of each hopping is the product of the corresponding spin hopping moment and the other spin's occupation moment. Each interaction is 8 times a product of occupation moments, adding the interaction site to the union of anchors in both spins.

There are exactly 128 undirected nearest-neighbor torus bonds (64 horizontal,64 vertical). For each bond the two directed hops have coefficient −1, in each spin sector. The diagonal interaction contributes +8 n↑ n↓ on all 64 sites. The Hermitian real overlap and Hamiltonian matrices in the trial basis are contracted as ∑_{a,b}w_aw_b⟨Φ|D_a X D_b|Φ⟩, doubling off-diagonal terms with a≠b. The common positive denominator d↑³d↓³ cancels; the exact norm numerator is checked positive. Dividing the Hamiltonian numerator by 64 times the norm numerator gives the exact per-site variational energy. By Rayleigh–Ritz this is an upper bound on ε₀. Rounding upward to the nearest 10⁻⁶ preserves the bound. The resulting value is −603639/1000000. A floating-point Hartree–Fock scan and generalized Ritz eigensolver were used only to select fixed integer orbitals and coefficients. No floating-point inference or rounding protects the final result: the checker uses only exact Python integers and fractions. Independent exact Fock-basis validation on a nontrivial 4-site Slater verified the one-spin formulas for 300 directed-hop/anchor cases and 125 density-anchor cases.

The upper-bound portion runs in about 22 CPU seconds and uses only the Python standard library and embedded integer data. The lower-bound portion uses NumPy for proposing and verifying the Gram certificate, with the exact integer checks described above. The combined verifier is a single self-contained run.py.
