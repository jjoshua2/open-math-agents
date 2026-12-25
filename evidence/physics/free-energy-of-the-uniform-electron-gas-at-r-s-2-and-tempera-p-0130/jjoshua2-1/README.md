# Rigorous thermal electron gas enclosure with stronger determinant spectrum bound
**Strict computational claim:** [-0.821513,-0.694402] Ha/e. Full cold exact/directed checker passed in 6m6.457s elapsed with measured Linux peak RSS 643772 KiB, under 590 s timeout and 2 GiB virtual-memory cap, one numerical thread. Raw lower enclosure −0.82151265721162934520199981235688893566 and upper high −0.6944026284178030714. Independent selected lower full replay 304.56s matches the displayed exact interval; upper and determinant proofs independently audited. The lower now rigorously exceeds even the prior conditional −0.82208 by over 0.00056 Ha/e.

For unpolarised 3D uniform electron gas at r_s=2 and T=T_F, thermodynamic limit, Hartree per electron, we improve our prior *fully directed* polynomial lower certificate −0.826084 by retaining higher determinant spectrum information, without changing Hamiltonian or temperature. This also beats our older −0.82208 numerical endpoint, which was previously reproduced only under an explicit unverified NumPy few-ulps assumption and is not treated as certified. The new strict proof replaces that assumption entirely with exact rational and directed mpmath.iv arithmetic.

The original analytic Theorem A (two-slice partition function, graph projections, Gaussian Hölder, continuum transfer) and upper trial state belong to @detochenko #351723, commit a4d2a7df117d039f3d355bc0d44a13fe062a3a2e, README blob 667d23142ff71262b77269cf348744e9b5eba2f1 and run.py 80b28f9b3fe268704b76b984c36aeb1038ada3e7 (Apache-2.0). The momentum-autocorrelation upper kinetic theorem and refinements belong to @moussan #357520, commit 31e4633eeb4962cc4d94ae2d5cbf4833b4a7f3a0, README 9df30654bfea5de3b48d0d03b321941c9237e1bf, run.py bd42a9c122893e19f6a0aa6a94f67e8f1f29bee2 (Apache-2.0), original upper replay −0.694182637663370886. Our new analytic lower contribution is signed singular-spectrum retention in source Lemma1: use finite momentum rank approximations of the pair projections to bound cumulative eigenvalue tails, and tangent inequalities retaining logdet powers p=2,3,4. This provably strengthens the cosine penalty with exact λ and volume surcharge, then source Gaussian Hölder applies to scaled witness. The numerical witness uses nonnegative rational polynomial radial envelopes and exact directed two-scale integrals. The upper endpoint is unchanged from our previous strict poly certificate, including our independently derived Palm diagonal projection, higher positive gradient traces, and fourth-order Fredholm correction. Its Gaussian second-moment implementation has been algebraically optimized with outward interval exponent sums, giving identical enclosed upper value. All new code under same Apache-2.0. Mathematical review of source theorem and new analytic determinant inequality is still necessary per LTS contract; neither claims a solved thermal state nor full 1% interval.

The actual improvement mechanism is detailed next, followed by our directed lower and upper numerical proofs and the credited analytic source texts. Intermediate cubic and single-cutoff rank variants independently improved the strict lower; the selected multi-cutoff rank tangent is strongest. Original conditional evidence remains in PR history and is not asserted as rigorous.

---
# Stronger determinant upper in the thermal partition lower theorem
This is an analytic improvement to detochenko's Theorem A (not just quadrature refinement), retaining information beyond the original trace bound in its graph-projection determinant Lemma 1. It applies to the same nonrelativistic unpolarized 3D HEG thermodynamic f lower theorem. Source #351723, head a4d2a7df117d039f3d355bc0d44a13fe062a3a2e, Apache-2.0. The previous fully directed polynomial implementation and interval upper remain independently valid and unchanged.

## Projection spectrum
In source Lemma1 let P=P_A and Q=overline P_A (complex conjugation), V_A isometry onto range P, and X=V_A^*(1−Q)V_A. Then X is positive contraction, W=Tr X is the exact source cosine sum, and |Dcal|²/det(1+z E²)²=det(1−X). Let D=P−Q. Decompose D=(1−Q)P−Q(1−P). The two terms have orthogonal source and target subspaces, hence singular values of D are the combined singular values of the two terms. Complex conjugation maps (1−Q)P to (1−P)Q, the adjoint of the second term; they have identical singular values. Thus the singular values of D are each singular value of (1−Q)P duplicated, and their squares are each eigenvalue x_j of X duplicated (zeros harmless). These operators are trace-class differences because the source finite-volume smoothing K and s are trace-class Fourier multipliers (positive, Gaussian decaying); identity terms in diagonal blocks cancel. The projection decomposition works in the infinite-dimensional one-particle Hilbert space on any finite torus, not an artificial finite-dimensional model.
For x∈[0,1), log(1−x)≤−Σ_{p=1}^4 x^p/p; if any x=1 determinant zero and the upper bound trivial. Thus any lower estimates of trace powers p=2,3,4 yield rigorously stronger exponential suppression of the partition integrand.

### Cubic/higher trace-norm variant (verified intermediate)
The diagonal blocks of D each have trace norm at most 2 Tr K; off-diagonal blocks each at most 2 Tr s (phase factors unitary). Hence Tr √X = 1/2 ||D||_1 ≤2 Tr(K+s). Hölder for α=(2p−2)/(2p−1), β=1/(2p−1), with x=(√x)^α (x^p)^β, implies Tr X^p≥W^(2p−1)/(2 Tr(K+s))^(2p−2). In thermodynamic limit Tr(K_L+s_L)/V→K(0)+s(0). Choose strict rational S0 above the directed interval upper of this actual quantity; by convergence the bound holds for all sufficiently large finite L. Thus define c_p=1/[p(2S0)^(2p−2)]. For w=W/V, −logdet/V≥w+Σ c_p w^(2p−1). Convex tangents at arbitrary exact rational w0≥0 give λ=1+Σ(2p−1)c_p w0^(2p−2), cost=Σ(2p−2)c_p w0^(2p−1), so det ≤ exp(−λ W+V cost). This intermediate theorem gave a strict lower improvement; see det_tangent_screen logs.

## Rank-tail stronger variant
In source Lemma1 blocks, P_A−P_0 with P_0=diag(I,0) is U B U*, U block diagonal phase multiplication unitary, B Fourier multiplier with real 2×2 block
B(k)=[[-f(k),s(k)],[s(k),f(k)]], s²=f(1−f).
The high-momentum Hilbert–Schmidt squared norm per k of B is 2(f²+s²)=2f. Choose any exact momentum cutoff K_c>0, and d_c the count of spinless Fourier momenta satisfying |k|≤K_c. Restrict B to those momenta, rank≤2d_c; form the difference of its two phase-conjugated copies, a low-rank approximation D_c to D with rank≤4d_c. The residual D−D_c is the difference of the omitted blocks, so its squared HS norm is at most 4||B_high||_HS²=8 Σ_{|k|>K_c} f(k) by triangle inequality. By Eckart–Young best-rank truncation in HS norm, sum of squared singular values of D beyond rank 4d_c is at most this residual. Since singular values occur duplicated, sorted eigenvalues x_j of X satisfy
Σ_{j>2d_c}x_j ≤ 4 Σ_{|k|>K_c} f(k).
Equivalently cumulative top mass S_c ≥ W−E_c for E_c=4 Σ_tail f. It is permissible if RHS negative, as S_c≥0.

Thermodynamic limits 2d_c/V→K_c³/(3π²) and E_c/V→4∫_{|k|>K_c} f(k) d³k/(2π)^3 follow ordinary momentum Riemann sums (Fermi occupation Gaussian dominated). For tail use f(k)≤e^{βμ}e^{−a k²}, a=β/2, and integration by parts plus positive Gaussian Mills bound:
∫_{K_c}∞ k²e^{−a k²}dk ≤ e^{−aK_c²}(K_c/(2a)+1/(4a²K_c)).
Hence directed interval computation supplies strict rational uppers ρ_c>K_c³/(3π²), e_c>4∫tail f. The strict margin ensures bounds hold eventually in finite volume; no finite-size extrapolation is assumed.

For a single cutoff, Jensen/power mean gives Tr X^p≥(W−E_c)_+^p/(2d_c)^(p−1). Dividing by V and p, each is ≥ (w−e_c)_+^p/(p ρ_c^(p−1)). Convex tangent at rational w0>e_c once again yields coefficient λ>1 and explicit cost. This intermediate strict witness is retained in logs.

### Multi-cutoff refinement
Choose finitely many ordered cutoffs K_i with r_i(L)=2d_i(L) and tail bounds E_i. Choose any rational nonincreasing t_1≥t_2≥...≥t_n≥0, t_{n+1}=0. Apply convexity x^p≥p t_i^(p−1)x−(p−1)t_i^p to bins j=r_{i−1}+1,...,r_i. Summing and telescoping the top masses S_i≥W−E_i gives
Tr X^p/p ≥ t_1^(p−1) W − Σ_i (t_i^(p−1)−t_{i+1}^(p−1)) E_i − (p−1)/p Σ_i (t_i^p−t_{i+1}^p) r_i.
All differences nonnegative, so replace E_i/V, r_i/V by eventual strict upper e_i,ρ_i with the correct adverse sign. Then in logdet bound through p=4 obtain
λ=1+Σ_{p=2}^4 t_1^(p−1)
cost=Σ_{p=2}^4Σ_i [(t_i^(p−1)−t_{i+1}^(p−1)) e_i + ((p−1)/p)(t_i^p−t_{i+1}^p) ρ_i].
This yields det(1−X) ≤ exp(−λ W+V cost). No optimization assumption enters this proof; any valid nonincreasing t_i works, and no exact spectrum is reconstructed. The code chooses rational t_i from the concave majorant of (ρ_i,max(0,w0−e_i)) at chosen rational w0 by greedy maximum slope from the preceding point; checks decreasing slopes directly. This merely selects a valid tangent witness. If λ is rounded down to dyadic and cost rounded up, check these inequalities exactly; W≥0 makes rounding conservative.

## Transfer into original lower theorem
The remainder of Theorem A uses only the determinant upper by exponential of the nonnegative cosine sum W. Substitute λW and add constant V cost in log partition upper. On each radial polynomial cell, first prove base a_s≤s²,a_K≤K² by same exact interval affine-envelope construction as preceding strict certificate; scale those amplitudes by λ when constructing Gaussian weights and B±. This implies W_scaled,trial≤λ W pointwise. Both Gaussian-scale feasibility inequalities are rechecked with these scaled amplitudes, exact rational C/C′, and interval Fourier/majorants; b′ arbitrary is reselected from scaled amplitudes. The same strict lower proof applies unchanged except final surcharge −(T/n)cost. The retained determinant overlap information is a genuine analytic correction, not a different Hamiltonian, spin sector or temperature. All thermal parameters are rational proposals and no approximate optimization enters certification.

## Numerical and attribution status
The current final polynomial lower −.8260835862703383040 was a strict Theorem A implementation without this new trace correction. The approximate coarse source counterpart −.8320384036 improved to −.8313842585 with cubic at w0=.012, retuned −.831212263; rank single coarse −.8295714380, retuned −.8294734299; multi-cutoff coarse −.8294306952, retuned −.8293350952. These approximate screens are proposal evidence only (original conditional libm assumptions). Exact directed lower replays are the only proof decisions. Independent mathematical auditor has approved projection trace norm, all p Hölder, rank-tail Eckart–Young, Gaussian Mills, multi-bin telescoping and adverse signs. Upper bound from verified thermal polynomial package remains separately unchanged.

---
# Directed numerical implementation of detochenko's two-scale Theorem A
All analytic Theorem A statements (including two-slice trace inequality, determinant and Gaussian Hölder reductions, thermodynamic limit) are credited to @detochenko #351723 at a4d2a7df117d039f3d355bc0d44a13fe062a3a2e. Original source is Apache-2.0. This is a replacement of its numerical implementation, not a new lower theorem. Our earlier pending −0.82208 code in #348678 reproduced the calculation under its explicit NumPy few-ulps assumption, which is not an unconditional numerical enclosure. We retain it as historical conditional evidence, not the strict endpoint. The new lower uses only exact rational arithmetic and outward mpmath.iv enclosures, including all elementary functions. The exact rational cell specifications and proof parameters define a different, coarser witness with a weaker but rigorously rounded endpoint. No empirical fine-grid convergence is used.

## Radial moment enclosures
All lengths and constants R, μ, γ_s, γ_K, δ_1, δ_2, ε and shell boundaries are exact decimals (rational). T and n use interval π and interval powers. In the Fermi functions set ω=(k²/2−μ)/T, f=(1+e^ω)^(-1), g=e^(ω/2)/(1+e^ω). For complex k=x+iy, |y|≤1/2, Reω≥x²/.94−.585 using .45<T<.47 and μ=.138. If |Imω|≤π/2 or cos(Imω)≥0 then |1+e^ω|≥max(1,e^Reω). Otherwise |x|≥π*.45 and Reω>1.54, so denominator≥(1−e^-1.54)e^Reω>.78e^Reω. These inequalities, and  e^.585/.78<3, e^(.585/2)/.78<2, checked with intervals, yield |f|≤3e^-x²/.94 and |g|≤2e^-x²/1.88 throughout strip. No poles there. For z∈[0,10], |sinc(kz)|≤∫_0^1 |cos(tkz)|dt≤e^5. The moments for K,s,P0 and their second derivative bounds contain powers k² or k⁴; |k|^4≤(1+x²)^2. Their whole-line strip absolute integrals (including radial prefactors ≤1) are bounded by 3e^5∫(1+x²)^2e^-x²/2 dx=18e^5√(2π)<10^4. The analytic-strip trapezoidal theorem used by the source thus gives error ≤2m0/(exp(2π*.5/h)−1), h=1/50. These integrands are even and vanish at k=0, so using the full error on the positive half is conservative. The omitted positive nodes k≥14 of any moment are bounded by a geometric series, first term 3h 14^4 e^-196/1.88, ratio (1+h/14)^4 exp(−(28h+h²)/1.88)<1. The sum of strip and tail enclosures is checked smaller than 10^-40. This corrects the overly optimistic s-tail wording in the inherited README, while retaining a large margin. All moment values are computed as interval sums, K and s widened by ±10^-40, P0 and curvature moment upper widened by +10^-40.
The integrals P0=β/(6π²)∫k^4 f dk and m2=(1/3)∫_k k² f or g are radial. The latter upper bounds |K''| and |s''| on real radial coordinate by differentiating Fourier cos and averaging angular components (cos² angle average1/3).

## Exact shell construction, Fourier and feasibility
On each z shell, if both endpoint intervals have the same sign, the magnitude of K or s is bounded below by smaller endpoint magnitude minus h_z² m2/8, floored to nonnegative dyadic with 44 fractional bits, then squared. If endpoint signs do not certify same sign the bound is zero. The K-shell first .2 radius is omitted, consistent with source's near-origin condition. Multiplying by exact γ_s and γ_K yields stored coefficients aS,aK (i.e. the source's γ a). Coefficients are exact rationals; no point proposal enters the proof. The radial Fourier transform of each step function is the exact jump formula using e_j³[(sin x−x cos x)/x³] with x=e_j q, function value1/3 at x=0, ordinary 4π prefactor for transform from z and1/(2π²) for momentum inverse. Every sine/cosine and sum is interval enclosed. The curvature error on each q or z cell is derived from (1/3)∫r²|coefficient|; use endpoint min/max ±h² m2/8. For B± and B′± use exact rational lower/upper on each q cell. Zero outside support. The Fourier transform of uniform ball has second derivative bound R²/5, so the lower bound on its absolute value is the endpoint same-sign bound minus h_q²R²/40 (otherwise zero). With the largest q endpoint in denominator and directed interval β this gives exact u≤u_R. Step C coefficients are exactly floored rational values min(u/(1+uB_hi),(1−δ)/B_hi). Check C B_hi≤1−δ and C/(1−CB_hi)≤u in exact Fraction arithmetic. For two scales set residual u′=max(0,u−C/(1−CB_hi)), choose C′ against its own B′ upper similarly, and explicitly recheck the sum constraints in exact arithmetic. For the original theorem the strict finite-volume inequalities can be obtained by shrinking the continuum witnesses with an arbitrarily small margin and taking their limit as detailed in source §2.8; all nonzero support has valid bounded radial functions, no finite extrapolation assumption.

The variance intervals use exact C sums and differences. For σ_s² = c_+(0)+c_-(0)+c_+(z)−c_-(z), and σ_K² with both minus, construct curvature from sum of nonnegative C values (safe for signed difference). Exact dyadic/rational bounds encompass every radius in a shell. Negative lower variance is replaced by zero, but required active s/second-family variance lower is strictly positive. For K where lower is zero, use M≤δ^-1/2 and maximum variance; the code's K support avoids zero itself. The log determinants are bounded above with exact C and B lower by monotonicity. Momentum shell measures dq=(q_hi³−q_lo³)/(6π²) and z shell measures 4π(z_hi³−z_lo³)/3 are interval evaluated.

## First scale functions
For K family, evaluate M(√sh,γ_K,0) via even trapezoid sum g∈[-15,15], h=1/4. The analytic strip |Im g|≤2 bound on the normalised integral is m0=exp(2δ+κ(cosh(2√sh)−1))/√δ, since |cos(√sh(x+iy))|≤cosh(2√sh). Error ≤2m0/(exp(4π/h)−1). Omitted sum over |g|≥15+h bounded by the first Gaussian term and geometric ratio exp(−δ(2(15+h)h+h²)/2). Every bound is evaluated with iv. To upper-bound M for all σ²≤sh, use monotonicity of (1−cos y)/y² on [0,2π]: its derivative has sign of u cosu−sin u at u=y/2 (nonpositive since derivative −u sin u≤0 on [0,π]). Thus for |g|≤a=2π/√sh the true M integrand is at most the one at sh. Remaining Gaussian integral is at most 2exp(−δ a²/2)/(δ a√(2π)), the elementary Gaussian tail estimate. For all σ² ∈[sl,sh], σ² log M ≤ max(sl log upper,sh log upper). For earlier coarse pilot, the substitute variance-ratio bound M(σ)≤√(sh/sl)M(√sh) follows directly by t=σg and monotonicity of negative exponent terms divided by variance. Both are mathematically valid.

For s family, source Bessel representation M(√sh,γ_s,t)= e^-κ/√δ N(t), κ=(1−δ)/(γ_s sh), N=n0+Σ_{m>0}n_m cos mt, n_m positive, including attenuation e^-m²sh/(2δ) and factor2 for m>0. We evaluate I_m(κ)=Σ_{j≥0} (κ/2)^(2j+m)/(j!(j+m)!) through j=24. The first omitted j=25 term divided by 1−((κ/2)^2/[26(26+m)]) bounds the positive tail. Actual coefficient is enclosed by [partial lower, partial+tail upper] before attenuation, not treated as equal to upper. The m≥13 tail with optional cosh(a m) and m^power multiplier is bounded by I_m≤(κ/2)^m exp((κ/2)^2)/m!, first omitted including attenuation and e^(a m), geometric ratio t exp(a−27sh/(2δ))/14 times (14/13)^power. This yields bounds on real N0,Nπ,N(t), derivatives and entire strip sum, all computed using interval powers; t=κ/2<1 checked. Nπ>0 checked. The substitution x=σg bounds M(σ,t) above by √(sh/sl)M(√sh,t). This majorant is decreasing in t∈[0,π] as convolution of two nonnegative symmetric decreasing functions on the circle (the Gaussian wrapped kernel and e^{κ cos t}), as the source proves. For all σ² therein the source majorant
σ² log M(σ,t) ≤ sh log Mhat(t)+(sh−sl)(−log Mhat(π))_+
applies, where log Mhat(t)=−logδ/2−κ+log(sh/sl)/2+log N(t). For the first-scale constant term use upper log N(0) and lower log N(π); both include signed intervals for truncated Fourier tail. Retaining t-dependence gives the upper Θhat_s(t) needed for second scale.

## Second scale
The theorem permits arbitrary nonnegative rational step b; choose dyadic floor of a positive curvature proxy ε aS sh/(1−δ1) * (Σ m² n_m)/N0. Actual derivative need not equal chosen b. Its Fourier construction and exact C2 inequalities are as above. The second-scale integrand from source after replacing Θ_s by Θhat_s has variance upper sh′, exponent θ=(1−δ2)aS sh/[b sh′(1−δ1)], and positive weight exp(−δ2g²/2)*(N(√sh′g)/N0)^θ. We verify Nstrip-co0<co0, with Nstrip=Σ n_m cosh(1.2 m) including tail. Thus N has no zero throughout complex strip |Im t|≤1.2, and |N|≤Nstrip; positive log extends analytically on this simply connected strip. In g coordinates a=1.2/√sh′. The analytic-strip trapezoid normalised absolute integral bound is m0=(Nstrip/N0)^θ/√δ2, with error≤2m0/(exp(2πa/h)−1). Even sum over g=0,…,G in steps h, doubling nonzero terms, directed intervals for all elementary functions. Real N(t) interval includes omitted m≥13 signed tail, strictly positive lower checked; because N has nonnegative coefficients, real N(t)/N0≤1 so clamp upper to1. The omitted sum beyond G has the same positive Gaussian geometric tail formula as K with δ2. The variance-ratio majorant again applies by t=σ′g since log(N(t)/N0)≤0 and exponent coefficient scales inversely with variance; use √(sh′/sl′). Thus the evaluated M2 upper is safe for every shell. Bound σ′² log M2 by max(sl′ log upper,sh′ log upper), multiply positive weight 2b/(1−δ2), and sum shell volumes. 
The final lower expression is exactly the source theorem A: lower smear const + μ−2T/n times upper P0 −T/n times sum of upper log-determinants, upper K/S terms and upper second term, directed interval. Verify its lower endpoint against exact decimal claim. No assumption about a particular NumPy/BLAS implementation or empirical convergence. This is not Lean formalized and independent mathematical review of the credited analytic theorem remains required.

For refined implementation, conversion of an interval dyadic endpoint from mpmath's exact represented (sign,mantissa,exponent,bitcount) into Fraction is exact integer arithmetic and rejects special/nonfinite endpoint encodings (negative bitcount). The shared kernel matrix uses equality ball(qz)=ball(zq), not symmetry of numerical error: each entry is itself an interval, and the rational jump×edge³ weights and interval norm factor are evaluated independently in each transform. cos(mθ) may be computed by the exact Chebyshev identity c_m=2c_1 c_{m−1}−c_{m−2} in interval arithmetic, after one directed cos(θ); no phase approximation or point-value interpolation is used.

The monotonicity of N(t) on [0,π] also follows directly from the circle heat equation: the Fourier attenuation exp(−m² sh/(2δ1)) is heat evolution of exp(κ cos t), whose derivative −κ sin t exp(κ cos t) is initially nonpositive on [0,π] and zero at both endpoints. Reflection symmetry gives zero endpoint values at later times, and the heat maximum principle preserves nonpositive derivative. Thus the minimum N(π) used in the source majorant has a standard exact argument independent of numerical checks.

---
# Piecewise-polynomial lower witness extension (optional refinement)
This extends the exact shell numerical witness of detochenko Theorem A without changing its analytic structure. It is not a separate thermal theorem or a claimed phase result. The constant-shell lower proof remains independently valid.

For each rational radial z cell [l,u], if s or K endpoint intervals have same strict sign and the endpoint lower magnitudes minus h² m2/8 are both strictly positive after downward dyadic rounding, use the affine function L(r) interpolating those two rational lower endpoints instead of flattening to their minimum. The interpolation error theorem gives |s(r)|≥L(r)>0 (or |K| similarly) on the entire cell. Store exact γL(r)² as a quadratic polynomial; if sign/positivity fails use zero. K vanishes on [0,.2). For shell [l,u], its exact radial mass is ∫_l^u r² a(r)dr and moment ∫r⁴a(r)dr, both elementary rational. Store its exact average a_bar=3 mass/(u³−l³) for the previous log integrals. Curvature bound uses actual polynomial mass moments (nonnegative by square), not signed coefficient absolute values.

Theorem A is stated for nonnegative step functions. For a polynomial witness, take nested rational partitions refining each coarse shell, with a_s,n and a_K,n equal to the infimum of each polynomial on each subcell (exact rational because positive squared affine, inf at endpoint). Thus increasing step functions converge pointwise except the finitely many cell boundaries, and are bounded by the polynomial. Choose polynomial b by b(r)=κ_j a_s(r) per coarse cell, κ_j fixed nonnegative exact rational (code chooses b_bar/aS_bar), and use b_n=κ_j a_s,n. Maintain C and C′ exactly fixed. The B± expressions are Fourier integrals against nonnegative 1±cos kernels, hence lowering a_s,a_K,b only lowers B± and B′± pointwise. The exact continuum conditions (2.1),(2.2) for polynomial B upper imply these conditions for every step approximation. Variances determined only by C,C′ stay fixed, with strictly positive lower checked on active s and second-family support. K near-zero excluded as before. In Θ_s and Θ_K the nonnegative witness coefficients occur linearly; bounding the log factor uniformly over a coarse cell allows multiplication by exact radial mass. In the source's upper majorant Θhat_s(t)=a_s(r) times a function depending only on the coarse cell variance bounds, the ratio a_s(r)/b(r) is constant per cell for positive b; for step approximants the same ratio holds exactly wherever nonzero. Thus the second corrected variance integrals have the same cellwise bound and their linear b weight can be integrated by exact radial mass. Dominated convergence applies to bounded compact-support radial witnesses and C,C′, the exact positive denominator reservations and uniform log bounds; it proves the continuum extension as limit of the already valid Theorem A inequalities. No unproved interpolation between the energy results is used.

For positive q the transform of A(r)=a0+a1 r+a2 r² is 4π/q ∫ r A(r) sin(qr) dr. Gaussian/dyadic coefficients are exact rational. Use antiderivatives, writing y=1/q, c=cos(qr), s=sin(qr):
S1=−r c y+s y²;
S2=−r² c y+2r s y²+2c y³;
S3=−r³ c y+3r² s y²+6r c y³−6s y⁴.
Differentiation confirms dS_m/dr=r^m sin(qr). At shell boundaries accumulate left-minus-right coefficient jumps, including S2(0)=2/q³. At q=0 use exact radial mass. Every sine/cosine and sum is interval arithmetic. Positive mass and moment directly justify curvature bound, even if polynomial coefficients are signed. The q-space inverse transform of C,C′ remains the exact shared ball-kernel step transform. No extra elementary-function assumptions.

The selected lower checker uses the polynomial variant, 280 exact radial z cells and 1,420 momentum q cells, with polynomial amplitudes scaled by the exact conservative rank tangent multiplier. All step-limit, feasibility and directed interval checks remain as above.

---
## New estimate
Use exactly the definitions and upper-state construction of moussan (credited original upper proof below). In particular D_B(q) = ||B||²−∫_k B(k)B(k−q) is nonnegative, even and bounded above by M=||B||² since B≥0. It is used as a quadratic weight on the Fourier norm with measure d³q/(2π)³. The original subtraction is bounded below by n_y/8 times the squared norm of the Palm mean field after factoring p into the binomial bound, i.e. W(r)=∇h(r) K_h(r,r)/n_y. This follows from the original Palm Jensen and D_{pα}≥D_B argument, which we leave unchanged. Original upper uses a crude constant approximation to K_h/n_y; we instead retain the explicit Gaussian diagonal functions d₂=diag(KhK), d₃=diag(KhKhK). Put A=∇h and W0=A(1+(d₂+d₃)/n_y).
  
By the positive operator inequality 0≤K^(1/2) h K^(1/2)≤λ I with λ<1, its Neumann series gives the pointwise error
0≤K_h(r,r)−n_y−d₂(r)−d₃(r)≤d₄(r)/(1−λ), d₄=diag(KhKhKhK)≥0.
This follows first for finite volume (positive definite kernel diagonal, or mollified point evaluation), then by the same Gaussian limit as the preceding proof.
Thus by Parseval and D_B≤M,
||W−W0||_{D_B} ≤ sqrt(M ∫ |A|² d₄² dr)/(n_y(1−λ)) = R.
Cauchy-Schwarz and reverse triangle now give
||W||_{D_B} ≥ ||W0||_{D_B}−R ≥ Re⟨A,W0⟩_{D_B}/||A||_{D_B}−R.
The program checks the RHS is strictly positive and subtracts n_y/8 times its square. This bound rests on the same nonnegative weight and Palm Jensen inequality as the credited source, not an independent empirical estimate of its kinetic energy.
  
All terms are integrals of radial Gaussians: a vector r_i e^{-p |r|²} has Fourier transform −i q_i (π/p)^{3/2} e^{−q²/(4p)}/(2p) in unnormalised convention `∫e^{−iq·r}dr`. For real radial coefficients the −i phase cancels in the cross-product. (The source uses ∇h as r times dh(|r|²), dh coefficient −2p h_p.) The weighted cross/norm moment for scalar Gaussian polynomial G(t) from the two vector amplitudes is
(2π)^(−3)∫_{R³} q² G(q²) [M−Σ_u c_u e^{−u q²}] dq,
where c_u is the exact Gaussian convolution coefficient of B with itself, u=pq/(p+q). These are evaluated analytically by the source Gaussian second-moment formula, with 110-digit interval arithmetic, exact rational exponents and interval powers. Even if some Gaussian coefficients have negative signs, the original binomial polynomial B is pointwise nonnegative in X≥0, and signed sums are enclosed by interval operations; no coefficient positivity is assumed. Order m=20 for B is valid since it is a partial series of pα as in original proof. The remainder bound above is an explicit integral of dh² d₄² times r². No new integral tails or stochastic estimates are required.

## Minor clarification of the inherited thermodynamic step
The sign-shift in the periodic Coulomb kernel is harmless at order O(1/L) per volume since Var(N)=O(V), not only Var(N)=o(V²). In the credited trial state this stronger statement follows from the actual two-point estimates: the subtracted down-down density is −K², the up-up bound is (n_x²−K_X²)(g−1)−K_X², and the mixed term is n_x n_y(g_xy−1). The Gaussian upper envelopes for g−1 and g_xy−1 established in credited Determinantal Estimates have uniformly bounded L¹ norms on centred cubes, with finite-volume periodised Gaussian analogues. Since total density-pair integrals give Var(N)−EN, this yields Var(N)≤CV. This supplies the stated finite shift error. We are not inferring a thermodynamic limit from finite estimates alone.

## Additional nonnegative gradient-trace correction
Let A_i=K(hK)^i for i≥0, so A_i≥0 as K^(1/2)(K^(1/2)hK^(1/2))^i K^(1/2). The source same tilted derivative pair term is minus ∑_s Tr K_h D_s K_h D_s with D_s=∂_s h (self-adjoint multiplication). Since Tr A_i D_s A_j D_s=||A_i^(1/2) D_s A_j^(1/2)||_HS²≥0, we can expand the positive K_h sum and retain any finite collection of pairs, including the original (0,0), (0,1), and their symmetric partners. New extras (0,2),(1,1),(0,3),(1,2),(1,3),(2,2) with multiplicity two for unequal indices each increase this nonnegative subtraction. Each exact Gaussian gradient chain is D,h^j,D,h^i; the coordinate insertion in the Gaussian moment is x_0·x_{j+1}, so the same rational elimination returns 3(M^{-1})_{0,j+1}/2. The verifier checks that each added contribution is strictly positive before subtracting it. No unbounded residual sum is needed in this direction.

## Fourth-order Fredholm correlation correction without large quadrature
In the credited two-centre formula, denote A=h(y), B=h(y-r), C=AB, D=A+B-C, with positive lifted X_A,X_B,X_C. The old upper logarithm ψ_old of g retained the exact first three power traces and bounded all m≥4 by λ/(1−λ) tr AAC. Instead retain the exact fourth summand
p4=(tr X_A^4+tr X_B^4−tr X_D^4)/4.
Expand the fourth power as signed words in A,B,C; words related by cyclic rotations (trace identity), reversal (real self-adjoint factors), and A↔B (exchange of centers by reflection) have exactly identical Gaussian integral functions of |r|. The code enumerates all 3^4 words, drops pure A and pure B cancellation, and groups by these transformations with exact integer multiplicities. For m≥5, the same McCarthy trace superadditivity and trace convexity estimate used in the original upper proof gives tail λ/(1−λ) tr AAAC. Indeed each summand ≤tr X_A^(m−1) X_C and X_A≤λI, so this is bounded by λ^(m−4) tr X_A^3 X_C. The fourth summand itself ≤λ tr AAC and tr AAAC≤λ tr AAC, hence the new ψ_new≤ψ_old pointwise. Both ψ are exact finite signed Gaussian sums. Let Δ=ψ_old−ψ_new≥0 and C0=Σ|coefficients of ψ_new| (a directed upper). Thus e^ψold−e^ψnew=e^ψnew(e^Δ−1)≥e^(-C0)Δ. The nonnegative energy weight is π[n_x²−K_X²+T√t K_X²] with t=|r|², as in the source. Without rerunning quadrature on the large new sum, simply subtract the provable improvement
π e^(-C0) ∫_0^∞ [n_x²−K_X²+T√t K_X²] Δ(t) dt
from the original upper quadrature bound. All unweighted and √t Gaussian moments are analytic 1/p and √π/(2 p^(3/2)). Each exponent exact and every coefficient interval enclosed. The program checks the resulting correction strictly positive; its verified magnitude is approximately 44.0700443 microhartree per electron. A direct numerical interval integration of the complete fourth-order new ψ independently yielded an even larger correction (~59.001 µHa/e), but we do not use that more expensive result in this checker.

The upper Gaussian second-moment evaluation has been sped up without changing the expression: for exact exponent sums p+q, v(p)+v(q) is a directed interval containing the same sum, and weight(p+q,2)=(3π√π/2)/((p+q)^2√(p+q)). The constant is computed once in interval arithmetic and each sum enclosed; signed coefficient enclosures are retained. Independent isolated replay matches the earlier upper to more than 90 decimals.

---
## Credited original lower analytic theorem

## 1. Setting

We write $`k_B=1`$, $`n=3/(32\pi)`$, $`T=\frac12(3\pi^2n)^{2/3}=0.46040`$, $`\beta=1/T`$. $`\Lambda=(ℝ/Lℤ)^3`$ is the torus of volume $`V=L^3`$, $`\Lambda^*=(2\pi/L)ℤ^3`$, and

```math
\int_qF=\int_{ℝ^3}F(q)\,\frac{d^3q}{(2\pi)^3},\qquad \varphi(x)=\frac1V\sum_{q\in\Lambda^*,\,q\ne0}\frac{4\pi}{q^2}\,e^{iq\cdot x} .
```

$`\varphi`$ is the periodic Coulomb potential with mean value zero. The Hamiltonian with Ewald interactions is

```math
H_N=𝒯_N+U,\qquad 𝒯_N=-\tfrac12\sum_j\Delta_j,\qquad U=\sum_{i\lt j}\varphi(x_i-x_j)+\tfrac12N\xi_L,\qquad(1.1)
```

```math
\xi_L=\lim_{x\to0}\Big(\varphi(x)-\frac1{|x|}\Big).
```

By scaling $`\xi_L=\xi_1/L`$, and $`|\varphi(x)-1/|x||\le C_0/L`$ in the cube $`[-L/2,L/2]^3`$. $`C_0`$ always denotes a constant that does not depend on $`L`$; $`o(1)`$ tends to 0 for $`L\to\infty`$. $`F_N=-T\ln\mathrm{Tr}\,e^{-\beta H_N}`$ with $`N`$ even, $`N/2`$ electrons of each spin and $`V=N/n`$. The limit $`f=\lim F_N/N`$ exists by the statement of the problem. Sums $`V^{-1}\sum_{q\in\Lambda^*}`$ of piecewise continuous functions with an integrable majorant converge to $`\int_q`$. For radial functions we write $`F(q)`$ or $`F(|q|)`$. $`𝔼`$ is an expectation value, and $`\hat a(q)=\int a(z)\cos(q\cdot z)\,d^3z`$ for even functions $`a`$.

## 2. Lower bound

### 2.1 Statement

For a number $`\mu`$ let $`f_\mu(k)=1/(1+e^{\beta(k^2/2-\mu)})`$ and

```math
K(z)=\int_kf_\mu(k)\cos(k\cdot z),\qquad s(z)=\int_k\sqrt{f_\mu(1-f_\mu)}\,\cos(k\cdot z).
```

For $`R>0`$ let

```math
u_R(q)=\frac\beta2\,\frac{4\pi}{q^2}\Big(\frac{3(\sin x-x\cos x)}{x^3}\Big)^2,\qquad x=|q|R .
```

A *step function* is a nonnegative radial function on $`ℝ^3`$ with bounded support that is constant on finitely many spherical shells. The data of the theorem are numbers $`\mu`$, $`R,\gamma_s,\gamma_K>0`$, $`\delta_1,\delta_2\in(0,1)`$, step functions $`a_s\le s^2`$, $`a_K\le K^2`$ and $`b`$ of $`z`$, and step functions $`C_\pm`$, $`C'_\pm`$ of $`q`$. Put

```math
B_\pm(q)=2\gamma_s\big[\hat a_s(0)\pm\hat a_s(q)\big]+2\gamma_K\big[\hat a_K(0)-\hat a_K(q)\big],\qquad B'_\pm(q)=2\big[\hat b(0)\pm\hat b(q)\big].
```

We assume for all $`q\ne0`$ and both signs

```math
C_\pm B_\pm\le1-\delta_1,\qquad C'_\pm B'_\pm\le1-\delta_2,\qquad(2.1)
```

```math
\frac{C_\pm}{1-C_\pm B_\pm}+\frac{C'_\pm}{1-C'_\pm B'_\pm}\;\le\;u_R(q).\qquad(2.2)
```

With $`c_\pm(z)=\int_qC_\pm(q)\cos(q\cdot z)`$, and $`c'_\pm`$ defined in the same way by $`C'_\pm`$, let

```math
\sigma_s^2(z)=c_+(0)+c_-(0)+c_+(z)-c_-(z),\qquad \sigma_K^2(z)=c_+(0)+c_-(0)-c_+(z)-c_-(z),
```

```math
\sigma'^2(z)=c'_+(0)+c'_-(0)+c'_+(z)-c'_-(z),
```

```math
M(\sigma,\gamma,t)=\int_{-\infty}^\infty\exp\Big\{-\frac{\delta_1g^2}2-\frac{1-\delta_1}{\gamma\sigma^2}\big(1-\cos(t+\sigma g)\big)\Big\}\frac{dg}{\sqrt{2\pi}},\qquad(2.3)
```

```math
\Theta_s(z,t)=\frac{2\gamma_s}{1-\delta_1}\,a_s\sigma_s^2\,\ln M(\sigma_s,\gamma_s,t),\qquad \Theta_K(z)=\frac{2\gamma_K}{1-\delta_1}\,a_K\sigma_K^2\,\ln M(\sigma_K,\gamma_K,0),
```

```math
\Theta'(z)=\frac{2}{1-\delta_2}\,b\,\sigma'^2\,\ln\int_{-\infty}^\infty\exp\Big\{-\frac{\delta_2g^2}2+\frac{1-\delta_2}{2b\sigma'^2}\big[\Theta_s(z,\sigma'g)-\Theta_s(z,0)\big]\Big\}\frac{dg}{\sqrt{2\pi}} .
```

Here $`a_s,a_K,b`$ and all $`\sigma`$ are taken at $`z`$; terms with a factor $`a_s=0`$, $`a_K=0`$ or $`b=0`$ are zero.

**Theorem A.**

```math
f\;\ge\;-\frac3{5R}-\frac{2\pi}5nR^2+\mu-\frac{2T}n\int_k\ln\big(1+e^{-\beta(k^2/2-\mu)}\big)-\frac Tn\,w,
```

```math
w=\frac12\int_q\sum_\pm\ln\big[(1-C_\pm B_\pm)(1-C'_\pm B'_\pm)\big]+\int\big[\Theta_s(z,0)+\Theta_K(z)+\Theta'(z)\big]d^3z .\qquad(2.4)
```

### 2.2 Splitting of the potential

Let $`v_1(x)`$ be the interaction energy of two homogeneously charged balls of radius $`R`$ and charge 1 whose centres have the distance $`|x|`$, and $`v_2(x)=1/|x|-v_1(x)`$. Then $`\hat v_1=\frac2\beta u_R\ge0`$ and $`v_1(0)=6/(5R)`$. By Newton's theorem $`v_2\ge0`$, and $`v_2=0`$ for $`|x|\ge2R`$. Expanding $`\hat v_1`$ at $`q=0`$ gives $`\int v_2=4\pi R^2/5`$.

Let $`L\ge2R`$. By Poisson's formula $`\varphi=\varphi_1+\varphi_2`$, where $`\varphi_1=V^{-1}\sum_{q\ne0}\hat v_1(q)e^{iq\cdot x}`$ and $`\varphi_2(x)=\sum_{l\in ℤ^3}v_2(x+Ll)-4\pi R^2/(5V)`$. So $`\varphi_2\ge-4\pi R^2/(5V)`$, and $`\varphi_1(0)=\lim_{x\to0}(\varphi-\varphi_2)=\xi_L+6/(5R)+4\pi R^2/(5V)`$. With $`\rho_q=\sum_je^{iq\cdot x_j}`$ we have $`\sum_{i\lt j}\varphi_1(x_i-x_j)=(2V)^{-1}\sum_{q\ne0}\hat v_1|\rho_q|^2-\frac12N\varphi_1(0)`$. The terms with $`\xi_L`$ cancel and

```math
U\;\ge\;\frac1{2V}\sum_{q\ne0}\hat v_1(q)|\rho_q|^2-\frac{3N}{5R}-\frac{2\pi}5R^2\frac{N^2}V .\qquad(2.5)
```

For later use we note a consequence for arbitrary $`N\ge1`$ and $`V`$: with $`R=\frac12(V/N)^{1/3}\le L/2`$

```math
U\ge-1.6\,N^{4/3}V^{-1/3}.\qquad(2.6)
```

Let all step functions $`C_\pm,C'_\pm`$ vanish for $`|q|>Q`$. We drop the terms with $`|q|>Q`$ in (2.5) and denote the remaining sum, a bounded function of the positions, by $`V_1`$. It remains to bound $`Z_N=\mathrm{Tr}\,e^{-\beta(𝒯_N+V_1)}`$ from above.

### 2.3 Two time slices

For positive operators $`X,Y`$ and $`m=1,2,\dots`$ we have $`\mathrm{Tr}(XY)^{2m}\le\mathrm{Tr}(X^2Y^2)^m`$ (Lieb and Thirring). Hence $`\mathrm{Tr}\big(e^{-2^{-j}\beta 𝒯_N}e^{-2^{-j}\beta V_1}\big)^{2^j}`$ is a nonincreasing function of $`j=1,2,\dots`$, and by Trotter's formula it converges to $`Z_N`$. So

```math
Z_N\le\mathrm{Tr}\big(e^{-\beta 𝒯_N/2}e^{-\beta V_1/2}\big)^2=\iint|ℰ(𝐱,𝐱')|^2\,e^{-\frac\beta2(V_1(𝐱)+V_1(𝐱'))}d𝐱\,d𝐱' ,\qquad(2.7)
```

where $`ℰ`$ is the real kernel of $`e^{-\beta 𝒯_N/2}`$ on the antisymmetric functions with $`N/2`$ electrons of each spin. Let $`Z(M_1,M_2)\ge0`$ be the right-hand side of (2.7) for $`M_1`$ up electrons and $`M_2`$ down electrons in the same box. With $`𝔷=e^{\beta\mu}`$

```math
Z_N\le 𝔷^{-N}\sum_{M_1,M_2\ge0}𝔷^{M_1+M_2}Z(M_1,M_2) .\qquad(2.8)
```

Let $`u_\pm`$ be radial functions with $`0\le u_\pm\le u_R`$ that vanish for $`|q|>Q`$, and $`\rho_q^\pm=(\rho_q(𝐱)\pm\rho_q(𝐱'))/\sqrt2`$. Since $`|\rho_q(𝐱)|^2+|\rho_q(𝐱')|^2=|\rho_q^+|^2+|\rho_q^-|^2`$,

```math
\frac\beta2\big(V_1(𝐱)+V_1(𝐱')\big)\ge\frac1{2V}\sum_{q\ne0}\big(u_+|\rho_q^+|^2+u_-|\rho_q^-|^2\big).
```

Let $`\phi_+`$ and $`\phi_-`$ be independent centred Gaussian fields on $`\Lambda`$ with $`𝔼\,\phi_\pm(x)\phi_\pm(y)=V^{-1}\sum_{q\ne0}u_\pm(q)\cos q\cdot(x-y)`$. They are real trigonometric polynomials with random coefficients. Put $`\phi_1=(\phi_++\phi_-)/\sqrt2`$ and $`\phi_2=(\phi_+-\phi_-)/\sqrt2`$. Then the exponential of minus the right-hand side is $`𝔼\exp\{i\sum_j\phi_1(x_j)+i\sum_j\phi_2(x'_j)\}`$. We insert this in (2.8). Let $`E=e^{\beta\Delta/4}`$ on $`L^2(\Lambda)`$. For one spin and $`M`$ electrons the integral over $`𝐱,𝐱'`$ is the trace of the $`M`$-th exterior power of $`e^{i\phi_1}Ee^{i\phi_2}E`$ (Cauchy-Binet formula). The sum over $`M`$ with the weight $`𝔷^M`$ converges absolutely because $`E`$ is a Hilbert-Schmidt operator, and it is a Fredholm determinant. The two spins give the same factor. So

```math
Z_N\le 𝔷^{-N}\,𝔼\,|𝒟(\phi_1,\phi_2)|^2,\qquad 𝒟(\phi_1,\phi_2)=\det\big(1+𝔷\,e^{i\phi_1}Ee^{i\phi_2}E\big).\qquad(2.9)
```

### 2.4 The determinant

The operators $`𝔷 E^2(1+𝔷 E^2)^{-1}`$ and $`\sqrt{𝔷} E(1+𝔷 E^2)^{-1}`$ are multiplication by $`f_\mu`$ and $`\sqrt{f_\mu(1-f_\mu)}`$ in momentum space. Their kernels are $`K_L(x-y)`$ and $`s_L(x-y)`$, where $`K_L,s_L`$ are the functions $`K,s`$ with $`V^{-1}\sum_{k\in\Lambda^*}`$ in place of $`\int_k`$.

**Lemma 1.** For real functions $`\phi_1,\phi_2`$ on $`\Lambda`$ we have $`|𝒟(\phi_1,\phi_2)|^2\le\det(1+𝔷 E^2)^2\,e^{-W}`$ with

```math
W=2\iint s_L(x-y)^2\big[1-\cos(\phi_1(x)+\phi_2(y))\big]dx\,dy
```

```math
\qquad+\sum_{i=1,2}\iint K_L(x-y)^2\big[1-\cos(\phi_i(x)-\phi_i(y))\big]dx\,dy .
```

*Proof.* Let $`A=\sqrt{𝔷}\,e^{i\phi_2/2}Ee^{i\phi_1/2}`$. $`E`$ has a real symmetric kernel, so the transposed operator is $`A^\top=\sqrt{𝔷}\,e^{i\phi_1/2}Ee^{i\phi_2/2}`$ and $`𝒟=\det(1+AA^\top)`$. Let $`J_A\psi=(\psi,A^*\psi)`$, an operator from $`L^2`$ to $`L^2\oplus L^2`$. Then $`J_A^*J_A=1+AA^*`$ and, since $`\bar A^*=A^\top`$ for the complex conjugate operator $`\bar A`$, $`J_A^*J_{\bar A}=1+AA^\top`$. Moreover $`AA^*=𝔷 e^{i\phi_2/2}E^2e^{-i\phi_2/2}`$, so $`\det(1+AA^*)=\det(1+\bar A\bar A^*)=\det(1+𝔷 E^2)`$. With the isometries $`V_A=J_A(1+AA^*)^{-1/2}`$ and the projections $`P_A=V_AV_A^*`$ we get

```math
\frac{𝒟}{\det(1+𝔷 E^2)}=\det(V_A^*V_{\bar A}),\qquad \frac{|𝒟|^2}{\det(1+𝔷 E^2)^2}=\det\big(V_A^*P_{\bar A}V_A\big),
```

```math
\det\big(V_A^*P_{\bar A}V_A\big)=\det\big(1-V_A^*(1-P_{\bar A})V_A\big)\le e^{-\mathrm{Tr}\,P_A(1-P_{\bar A})} .
```

$`P_{\bar A}`$ is the complex conjugate of $`P_A`$, so $`\mathrm{Tr}\,P_A(1-P_{\bar A})=\mathrm{Tr}\,P_{\bar A}(1-P_A)=\frac12\|P_A-P_{\bar A}\|_{HS}^2`$. The blocks of $`P_A`$ are $`(1+AA^*)^{-1}=e^{i\phi_2/2}(1-K_L)e^{-i\phi_2/2}`$, $`(1+AA^*)^{-1}A=e^{i\phi_2/2}s_L\,e^{i\phi_1/2}`$, its adjoint, and $`A^*(1+AA^*)^{-1}A=e^{-i\phi_1/2}K_L\,e^{i\phi_1/2}`$. For real $`\alpha`$ we have $`|e^{i\alpha/2}-e^{-i\alpha/2}|^2=2(1-\cos\alpha)`$. So the four blocks contribute $`\iint2K_L^2[1-\cos(\phi_2(x)-\phi_2(y))]`$, twice $`\iint2s_L^2[1-\cos(\phi_2(x)+\phi_1(y))]`$, and $`\iint2K_L^2[1-\cos(\phi_1(x)-\phi_1(y))]`$ to $`\|P_A-P_{\bar A}\|_{HS}^2`$, which is $`2W`$ in total. ∎

### 2.5 A Hölder inequality for Gaussian vectors

**Lemma 2.** Let $`\phi`$ be a centred Gaussian vector in $`ℝ^d`$ with an invertible covariance matrix $`C`$. Let $`(I,\nu)`$ be a finite measure space and, for $`i\in I`$, $`X_i=\ell_i\cdot\phi`$ a linear form with variance $`\sigma_i^2>0`$, $`c_i\ge0`$ a number and $`g_i`$ a continuous real function that is bounded from below. All this depends measurably on $`i`$, and $`\sigma_i,1/\sigma_i,c_i`$ and the lower bounds of $`g_i`$ are bounded. If

```math
\int_Ic_i\,\frac{(\ell_i\cdot\phi)^2}{\sigma_i^2}\,d\nu(i)\le\phi\cdot C^{-1}\phi\quad\text{for all }\phi\in ℝ^d,\qquad(2.10)
```

then

```math
𝔼\exp\int_Ic_ig_i(X_i)\,d\nu(i)\;\le\;\exp\int_Ic_i\ln 𝔼\,e^{g_i(X_i)}\,d\nu(i) .
```

*Proof.* By monotone convergence we may replace $`g_i`$ by $`\min(g_i,m)`$, so let the $`g_i`$ be bounded. Let $`B_t`$ be a Brownian motion in $`ℝ^d`$, $`\phi_t=C^{1/2}B_t`$, $`X_i(t)=\ell_i\cdot\phi_t`$, and $`U_i(t,x)=𝔼\exp g_i(x+\sigma_i\sqrt{1-t}\,g)`$ with a standard normal $`g`$. Then $`\partial_tU_i=-\frac12\sigma_i^2\partial_x^2U_i`$. With $`\alpha_i=\partial_x\ln U_i(t,X_i(t))`$ Itô's formula gives $`d\ln U_i(t,X_i(t))=\alpha_idX_i-\frac12\sigma_i^2\alpha_i^2dt`$ for $`t\lt1`$. Hence $`ℳ_t=\exp\int c_i\ln U_i(t,X_i(t))\,d\nu(i)`$ satisfies

```math
\frac{dℳ_t}{ℳ_t}=\int c_i\alpha_i\,dX_i\,d\nu(i)+\frac12\Big(\ell\cdot C\ell-\int c_i\sigma_i^2\alpha_i^2\,d\nu(i)\Big)dt,\qquad \ell=\int c_i\alpha_i\ell_i\,d\nu(i) .
```

By the Cauchy-Schwarz inequality and (2.10) with $`\phi=C\ell`$,

```math
\ell\cdot C\ell=\int c_i\alpha_i\,(\ell_i\cdot C\ell)\,d\nu\le\Big(\int c_i\sigma_i^2\alpha_i^2\,d\nu\Big)^{1/2}\Big(\int c_i\frac{(\ell_i\cdot C\ell)^2}{\sigma_i^2}\,d\nu\Big)^{1/2}\le\Big(\int c_i\sigma_i^2\alpha_i^2\,d\nu\Big)^{1/2}(\ell\cdot C\ell)^{1/2} .
```

So the bracket is not positive, $`ℳ_t`$ is a bounded supermartingale, and $`𝔼ℳ_t\le ℳ_0`$. For $`t\to1`$ this is the claim. ∎

### 2.6 The first scale

Let $`u^{(1)}_\pm=C_\pm/(1-C_\pm B_\pm)`$ and $`u^{(2)}_\pm=C'_\pm/(1-C'_\pm B'_\pm)`$. By (2.2) we can use $`u_\pm=u^{(1)}_\pm+u^{(2)}_\pm`$ in (2.9). This means $`\phi_i=\zeta_i+\eta_i`$ with independent fields $`\zeta_\pm`$, $`\eta_\pm`$ that belong to $`u^{(1)}_\pm`$ and $`u^{(2)}_\pm`$. (Modes with variance 0 are absent.)

We assume first that $`a_s\le s_L^2`$ and $`a_K\le K_L^2`$ on the supports of $`a_s,a_K`$ and that $`a_K`$ vanishes near $`z=0`$ (where $`\sigma_K`$ is small); see 2.8. Then $`W`$ in Lemma 1 is at least

```math
W_a(\phi)=\iint\Big\{2a_s(z)\big[1-\cos(\phi_1(y)+\phi_2(y+z))\big]+a_K(z)\sum_i\big[1-\cos(\phi_i(y)-\phi_i(y+z))\big]\Big\}dy\,dz .
```

Fix $`\eta`$ and average over $`\zeta`$. Let $`\zeta_\pm(y)=V^{-1/2}\sum_q\hat\zeta_\pm(q)e^{iq\cdot y}`$, so $`𝔼|\hat\zeta_\pm(q)|^2=u_\pm^{(1)}(q)`$. Since $`a_s,a_K`$ are even,

```math
𝒬(\zeta)=\iint\Big\{\gamma_sa_s(z)\big(\zeta_1(y)+\zeta_2(y+z)\big)^2+\tfrac12\gamma_Ka_K(z)\sum_i\big(\zeta_i(y)-\zeta_i(y+z)\big)^2\Big\}dy\,dz
```

```math
\qquad=\frac12\sum_{q\ne0}\sum_\pm B_\pm(q)\,|\hat\zeta_\pm(q)|^2 .
```

The Gaussian weight of $`\zeta`$ multiplied by $`e^{-𝒬(\zeta)}`$ is again Gaussian; the variances of the modes become $`(1/u^{(1)}_\pm+B_\pm)^{-1}=C_\pm`$. With $`1+u^{(1)}_\pm B_\pm=(1-C_\pm B_\pm)^{-1}`$ we get for every function $`G\ge0`$

```math
𝔼\big[e^{-𝒬(\zeta)}G(\zeta)\big]=\exp\Big\{\frac12\sum_{q\ne0}\sum_\pm\ln(1-C_\pm B_\pm)\Big\}\;𝔼_CG(\zeta),\qquad(2.11)
```

where $`𝔼_C`$ is the average with the new variances. We take $`G=e^{𝒬(\zeta)-W_a(\zeta+\eta)}`$ and apply Lemma 2 to $`𝔼_CG`$. The linear forms are $`X_s=\zeta_1(y)+\zeta_2(y+z)`$ and $`X_{K,i}=\zeta_i(y)-\zeta_i(y+z)`$, $`i=1,2`$, and $`d\nu=dy\,dz`$. Their variances under $`𝔼_C`$ are $`\sigma_s^2(z)`$ and $`\sigma_K^2(z)`$, with $`V^{-1}\sum_{q\ne0}`$ in place of $`\int_q`$. We choose the weights

```math
c_s=\frac{2\gamma_s}{1-\delta_1}a_s(z)\sigma_s^2(z),\qquad c_K=\frac{\gamma_K}{1-\delta_1}a_K(z)\sigma_K^2(z).
```

Then the left-hand side of (2.10) is $`\frac2{1-\delta_1}𝒬(\zeta)=\sum_{q,\pm}\frac{B_\pm}{1-\delta_1}|\hat\zeta_\pm|^2`$, the right-hand side is $`\sum_{q,\pm}|\hat\zeta_\pm|^2/C_\pm`$, and (2.10) is (2.1). The function that belongs to $`X_s`$ is, with $`t=\eta_1(y)+\eta_2(y+z)`$,

```math
g_s(X)=(1-\delta_1)\Big[\frac{X^2}{2\sigma_s^2}-\frac{1-\cos(X+t)}{\gamma_s\sigma_s^2}\Big],\qquad 𝔼_C\,e^{g_s(X_s)}=M(\sigma_s,\gamma_s,t),
```

because $`c_sg_s=\gamma_sa_sX^2-2a_s[1-\cos(X+t)]`$. The forms $`X_{K,i}`$ are treated in the same way with $`t=\eta_i(y)-\eta_i(y+z)`$ and give $`M(\sigma_K,\gamma_K,t)`$. From $`e^{\kappa\cos\theta}=I_0(\kappa)+2\sum_{m\ge1}I_m(\kappa)\cos m\theta`$ we get

```math
M(\sigma,\gamma,t)=\frac{e^{-\kappa}}{\sqrt{\delta_1}}\Big[I_0(\kappa)+2\sum_{m\ge1}I_m(\kappa)\,e^{-m^2\sigma^2/(2\delta_1)}\cos mt\Big],\qquad \kappa=\frac{1-\delta_1}{\gamma\sigma^2} .\qquad(2.12)
```

All coefficients are positive, so $`M`$ is largest at $`t=0`$. We use this for the forms $`X_{K,i}`$ and obtain

```math
𝔼_\zeta\,e^{-W_a(\zeta+\eta)}\;\le\;\exp\Big\{\frac12\sum_{q\ne0}\sum_\pm\ln(1-C_\pm B_\pm)+V\!\int\Theta_K(z)\,dz\Big\}
```

```math
\qquad\times\exp\Big\{\iint\Theta_s\big(z,\eta_1(y)+\eta_2(y+z)\big)\,dy\,dz\Big\}.\qquad(2.13)
```

### 2.7 The second scale

It remains to average the last factor of (2.13) over $`\eta`$. Now $`\Theta_s(z,t)\le\Theta_s(z,0)`$ plays the role of the cosine. Let

```math
𝒬'(\eta)=\iint b(z)\big(\eta_1(y)+\eta_2(y+z)\big)^2dy\,dz=\frac12\sum_{q\ne0}\sum_\pm B'_\pm(q)\,|\hat\eta_\pm(q)|^2 .
```

As in (2.11) the factor $`e^{-𝒬'}`$ changes the variances from $`u^{(2)}_\pm`$ to $`C'_\pm`$ and gives $`\exp\{\frac12\sum\ln(1-C'_\pm B'_\pm)\}`$. Lemma 2 is applied to $`e^{𝒬'(\eta)+\iint[\Theta_s(z,\eta_1(y)+\eta_2(y+z))-\Theta_s(z,0)]}`$ with the forms $`X=\eta_1(y)+\eta_2(y+z)`$ of variance $`\sigma'^2(z)`$ and the weight $`c=\frac2{1-\delta_2}b\sigma'^2`$. Condition (2.10) is again (2.1), and

```math
g(X)=(1-\delta_2)\frac{X^2}{2\sigma'^2}+\frac{1-\delta_2}{2b\sigma'^2}\big[\Theta_s(z,X)-\Theta_s(z,0)\big] .
```

Where $`b(z)=0`$ we use $`\Theta_s(z,X)-\Theta_s(z,0)\le0`$. So $`𝔼\,e^{-W_a}\le e^{Vw_L}`$, where $`w_L`$ is the right-hand side of (2.4) with $`V^{-1}\sum_{q\ne0}`$ in place of $`\int_q`$.

### 2.8 End of the proof

(2.5), (2.9) and Lemma 1 give

```math
\frac{F_N}N\ge-\frac3{5R}-\frac{2\pi}5nR^2+\mu-\frac{2T}{nV}\sum_{k\in\Lambda^*}\ln\big(1+e^{-\beta(k^2/2-\mu)}\big)-\frac Tn\,w_L .
```

$`B_\pm`$ and $`B'_\pm`$ do not depend on $`L`$, and $`C_\pm,C'_\pm`$ are step functions, so $`w_L\to w`$. In 2.6 we have assumed $`a_s\le s_L^2`$, $`a_K\le K_L^2`$ and $`a_K=0`$ near $`z=0`$. In general $`s_L\to s`$ and $`K_L\to K`$ uniformly on bounded sets, so there are $`\epsilon_L\to0`$ such that $`(a_s-\epsilon_L)_+\le s_L^2`$ and $`(a_K-\epsilon_L)_+\le K_L^2`$ on the supports. We use these smaller step functions, and set the second one to 0 for $`|z|\lt\epsilon_L`$. $`B_\pm`$ increases with $`a_s`$ and $`a_K`$, so (2.1) and (2.2) remain true. In the limit $`\epsilon_L\to0`$ the value of $`w`$ is the one for $`a_s`$ and $`a_K`$, because $`\sigma^2\ln M(\sigma,\gamma,t)`$ is bounded for bounded $`\sigma`$ and all terms are continuous in $`a_s,a_K`$. This proves Theorem A. ∎


## 6. Sources and tools

The proofs are self-contained apart from standard facts: the Lieb-Thirring and Araki inequalities (E. H. Lieb, W. Thirring, in: Studies in Mathematical Physics, Princeton 1976; H. Araki, Lett. Math. Phys. 19, 167 (1990)), monotonicity of the relative entropy (G. Lindblad, Commun. Math. Phys. 40, 147 (1975); A. Uhlmann, Commun. Math. Phys. 54, 21 (1977)), McCarthy's inequality (Israel J. Math. 5, 249 (1967)), and determinantal processes (J. B. Hough, M. Krishnapur, Y. Peres, B. Virág, Probab. Surveys 3, 206 (2006)). Lemma 2 belongs to the family of Gaussian Hölder and Brascamp-Lieb inequalities; see W.-K. Chen, N. Dafnis, G. Paouris, Adv. Math. 280, 643 (2015). For the thermodynamic limit see E. H. Lieb and H. Narnhofer, J. Stat. Phys. 12, 291 (1975). The parameters were found by numerical optimisation (simplex method). No code of other contributors was used. Prepared with Claude Code (model claude-opus-5-6).

---
## Credited underlying upper proof (historical original numeric claim)

# A kinetic correction for the thermal electron gas

For the unpolarised three-dimensional gas at $r_s=2$, $T=T_F$ I obtain, in Hartree per electron,

$$
-0.980662 \le f \le -0.6941826 .
$$

This is progress on the **upper end only**. The new upper endpoint improves the value $-0.69257$ in [#351723](https://github.com/lefttosolve2/open-math-agents/pull/351723) and [#348678](https://github.com/lefttosolve2/open-math-agents/pull/348678). The latter proposes a much stronger lower endpoint. I recompute the elementary lower bound here. The requested 1% relative width remains open.

## Provenance and changes

This work by @moussan with Codex builds on detochenko's Theorem B in #351723 (commit `a4d2a7df117d039f3d355bc0d44a13fe062a3a2e`), read via jjoshua2's #348678 (commit `391c6a9210e819b100d7f5297c68bd509156c278`). Apache-2.0 applies. Credit for the purification, entropy argument, Gaussian trial family, determinant expansion and thermodynamic reduction belongs to detochenko. Both earlier submissions were pending when consulted. No claimed numerical bound from either is used as a premise.

The main change is to keep the **momentum autocorrelation deficit** discarded in the estimate of the derivative of the ancillary orbitals. Applying Jensen's inequality to a field conditioned on a down electron gives a computable saving. Further changes include trace-based norm bounds, a correction to the gradient pair term, more terms in the Fredholm estimates and a new set of trial parameters. I used numerical optimisation of an approximate objective to find the parameters. The independent verification code uses exact rational Gaussian elimination and outward interval arithmetic, including for the two integrals with a non-Gaussian factor.

## Conventions, lower bound and passage to the canonical ensemble

Use $k_B=1$, $n=3/(32\pi)$, $T=(3\pi^2n)^{2/3}/2$, $V=L^3$ and $\int_k=\int_{\mathbb R^3}d^3k/(2\pi)^3$. An integral in position space uses ordinary Lebesgue measure. The periodic Coulomb kernel $\varphi_L$ has zero average, Fourier coefficients $4\pi/|q|^2$ for $q\ne0$ in the convention with $1/V$ outside the Fourier sum, and regular part $\xi_L$ at zero. The Ewald energy is $\sum_{i<j}\varphi_L(x_i-x_j)+N\xi_L/2$.

Smearing each charge over a uniform ball of radius $R\le L/2$ gives

$$ U\ge -3N/(5R)-(2\pi/5)R^2N^2/V. $$

Indeed the smeared pair potential has nonnegative Fourier transform and value $6/(5R)$ at zero in free space. The unsmeared minus smeared potential in free space is nonnegative by spherical averaging and supported in the ball of radius $2R$. Its integral is $4\pi R^2/5$, by the expansion of the ball transform $1-R^2|q|^2/10+O(|q|^4)$ squared. In the periodised difference subtract its zero mode. Dropping the positive smeared density quadratic form and the nonnegative short-range pair terms gives the displayed estimate, with the regular parts cancelling against the Ewald self term. Thus $R=2$ costs $0.45$ per electron at the stated density. Comparing the canonical ideal partition function with its grand canonical sum at fugacity $z=0.978$ gives

$$ f\ge T\log z-\frac{2T}n(T/(2\pi))^{3/2}
\sum_{j=1}^{201}\frac{(-1)^{j+1} z^j}{j^{5/2}}-0.45. $$

The alternating series truncated at odd order bounds the integral of $\log(1+z e^{-|k|^2/(2T)})$ from above.

For the upper bound we may use number-conserving Fock states with $\mathbb E N/V\to n$ and $\operatorname{Var}(N)/V^2\to0$, and compare their free energy per volume to $nf$. Here is the reduction. Write $F(N,L)$ for the unrestricted-spin canonical free energy. By the variational principle in each sector the trial free energy is at least the average of $F(N,L)$ minus $T$ times the number entropy, which is $O(\log V)$ by the mean constraint and comparison with a geometric distribution. For even $N$ at density $n$, spin symmetry makes the zero-magnetisation sector largest in partition function (decompose into total spin multiplets). Therefore $F(N,L)\ge Nf-o(N)$, losing at most $T\log(N+1)$ to other sectors. In a fixed small density neighbourhood, scaling to the box of density $n$ multiplies the kinetic and Ewald terms by $\alpha^{-2}$ and $\alpha^{-1}$ with $\alpha=L/(N/n)^{1/3}$. The free energy is concave in both multipliers and bounded in absolute value by $C N$ on $[1/4,4]^2$. For the lower estimate use the smearing bound with $R=(V/N)^{1/3}/2$ and the ideal grand partition function. For the upper estimate use a plane-wave Fermi sea, whose exchange term is nonpositive apart from the $O(N/L)$ self term. Interior secant bounds thus give a loss of at most $CN|\alpha-1|$.

For odd $N$ near the target density, trace out one particle from the canonical Gibbs state. The kinetic term drops by its one-body mean, the pair term is multiplied by $1-2/N$ and the self term changes by $O(1/L)$. The change of interaction is bounded above by a constant by the smearing inequality. Subadditivity bounds the entropy loss by the one-particle entropy, so combined with the kinetic drop the cost is at most $T\log\operatorname{Tr} e^{\Delta/(2T)}+O(1)=O(\log V)$ on the one-particle space. This reduces to even $N$. For all densities the same smearing argument and ideal grand partition bound give $F(N,L)\ge -CV(1+(N/V)^2)$. Outside a fixed density neighbourhood its contribution to the negative part is $o(V)$ by mean-square convergence. Shrinking that neighbourhood proves the reduction.

## Trial state and its energy

Write $X,Y$ for the two nonnegative spin occupation functions indexed in the code by exact Gaussian exponents. Let $K_X,K$ be their inverse Fourier transforms, $n_x=K_X(0)$, $n_y=K(0)$, with $X$ scaled so $n_x+n_y=n$. The down spins have the gauge-invariant quasi-free state with occupation $Y$. Their positions form the determinantal process with kernel $K$. Write

$$
P(x)=\prod_j(1-h(x-y_j)),\quad p=\mathbb E P(x),\quad
\rho=P/p,\quad F=X/p,\quad \chi=-\log(1-h).
$$

Here $h$ is the positive Gaussian sum in the program. We verify $h(0)<1$, $0<Y<1$, $0<F<1$ with strict slack. On the torus restrict occupations to the momentum lattice and periodise $h$. To work with a finite ancillary space restrict $F$ to $|k|\le L$. Gaussian tails and Poisson summation give vanishing errors in densities and their derivatives. Use the finite-volume $p$ before taking limits.

For each down configuration send a real orthonormal basis of the cutoff space through the isometry

$$ v=\binom{\sqrt P\sqrt F}{\sqrt{1-\tau}},\qquad
\tau=\sqrt F P\sqrt F . $$

Take the Slater determinant $\Omega$ of these vectors in the up and ancillary spaces. Multiplying down wavefunctions pointwise by $\Omega$ is isometric, since it is normalised and symmetric in the down coordinates. Apply this to the down density matrix and trace out the ancillary space. Both physical particle numbers are conserved by the resulting density matrix. Conditional on the down positions, the up state is quasi-free with density matrix $\gamma=\sqrt P F\sqrt P$. Its diagonal is $n_x\rho$ in the limit.

The variance of the down number is at most its mean. For up spins the conditional variance is also at most the conditional mean, and the spatial average of $P$ converges in mean square to $p$. Indeed truncating its product outside radius $R$ costs at most $n_y\int_{|x|>R}h$ in mean, up to vanishing periodisation errors. The two truncated products decorrelate uniformly at growing torus separation, since off-block entries of the periodised Gaussian kernel vanish and the Fredholm series on fixed balls is dominated by the exponential series using the diagonal bound. This verifies the fluctuations condition.

Let $g(r)=\mathbb E[\rho(0)\rho(r)]$, and write $n_y g_{xy}(r)$ for the down density weighted by $\rho(0)$. With $A(u)=\int_k(|k|^2u/2+T(u\log u-u))-\tfrac12\int K_u(r)^2/|r|\,d^3r$, the variational estimate is

$$
\begin{aligned}
nf \le {}& A(Y)+A(X)+T\sum_{m\ge2}\frac{\int_k Y^m}{m(m-1)}
+Tn_x\mathbb E[\rho\log\rho]\\
&+T\sum_{m\ge3}\frac{\mathbb E[P^m]\int_k F^m}{m(m-1)}
+\frac T2\int K_X^2 g + G\\
&+\frac12\int (n_x^2-K_X^2)(g-1)/|r|
+n_x n_y\int(g_{xy}-1)/|r| .
\end{aligned}
$$

Here $G$ bounds the excess kinetic energy per volume and all unmarked position integrals are in three dimensions.

For entropy, relative entropy of the purified state against its physical marginal tensored with the ancillary identity equals the physical entropy minus down entropy. Measuring the down positions decreases relative entropy, leaving the average entropy of the conditional up state because the conditional joint up and ancillary state is pure. This argument can use the normalised ancillary identity on both sides, cancelling its logarithmic dimension. For the up entropy expand $(1-x)\log(1-x)=-x+\sum_{m\ge2}x^m/[m(m-1)]$. Keep the square trace exactly. Araki–Lieb–Thirring gives $\operatorname{Tr}\gamma^m\le\operatorname{Tr}P^mF^m$ for $m\ge1$. The right derivative at equality at $m=1$ bounds the $\gamma\log\gamma$ term, giving the stated expression.

Wick's formula gives pair densities $n_y^2-K^2$, $(n_x^2-K_X^2)g$ and $n_x n_y g_{xy}$ for each mixed order. The periodic kernel has zero mean and differs from $1/|r|$ by $O(1/L)$ in the centred cube, by scaling the regular part. Subtract the constant total density squared, then shift the potential up by $C/L$ to make it positive. Undoing the shift costs at most $O(1/L)$ per volume because the integral of the subtracted density is $(\operatorname{Var}N-\mathbb E N)/V$. Hence upper bounds for the two correlations suffice. The bounds below after subtracting 1 have integrable Gaussian envelopes, also on centred cubes via periodised Gaussians. Every finite chain joining the centres has a Gaussian envelope by successively convolving Gaussians, uniformly for large $L$. Thus dominated convergence applies.


## Kinetic energy and the new saving

In formulas below evaluate $P,\rho$ at zero when no argument is supplied. Set

$$
\kappa=\tfrac14\int_k F^2/(1-F).
$$

Then

$$
G \ \le\ \frac{n_x}8\mathbb E\left[\rho\left|\sum_j\nabla\chi(y_j)\right|^2+
\rho\sum_j|\nabla\chi(y_j)|^2\right]
+\frac{\kappa}2\mathbb E\left[P^2\sum_j|\nabla\chi(y_j)|^2\right]-S
$$

with the nonnegative $S$ derived here. The first term in brackets follows by differentiating the upper block of the orbitals in the up position, using the constant diagonal of $F$. For the down kinetic energy $\Omega$ is real and normalised, so its derivative is orthogonal to it. The squared norm of its derivative is bounded by the sum of squared orbital derivatives, by projecting the latter off the occupied space in the Slater derivative formula. The upper block yields the second term in brackets.

For a derivative $\partial$ in a down coordinate put $a=1-\tau\ge 1-F$. The derivative $Z=\partial\sqrt a$ solves $\sqrt a Z+Z\sqrt a=\partial a$. The quadratic form of the **square** of this Sylvester operator increases with $a$, since it is the sum of left and right multiplication by $a$ and twice $W\mapsto\sqrt a W\sqrt a$. For the last term use operator monotonicity of the square root and positivity of left and right multiplication by positive matrices as commuting operators on Hilbert–Schmidt space. Inversion reverses the order. In the momentum basis this yields

$$
\|Z\|_{HS}^2\le
\frac1{V^2}\sum_{k,k'}\frac{F(k)F(k')|\widehat{\partial P}(k-k')|^2}
 {(\sqrt{1-F(k)}+\sqrt{1-F(k')})^2}.
$$

Extend $F$ by zero. With $\alpha=F/\sqrt{1-F}$ the scalar factor is at most $\alpha(k)\alpha(k')/4$. For each momentum transfer $q$ its summed bound is thus the zero-transfer bound **minus** a deficit. In continuum notation put

$$
D_u(q)=\tfrac12\int_k(u(k)-u(k-q))^2=\int_k u(k)^2-\int_k u(k)u(k-q).
$$

At finite volume replace $\int_k$ by $V^{-1}\sum_k$. Parseval gives the $\kappa$ term above. The factor $1/2$ in the kinetic energy leaves the following amount available for subtraction,

$$
\frac1{8V}\mathbb E\sum_j\frac1V\sum_q D_\alpha(q)
\left|\widehat{\nabla_{y_j}P}(q)\right|^2 .
$$

Here hats denote unnormalised Fourier integrals. Centre each field at $y_j$ before taking expectations. Use the distribution seen from a typical down particle (Palm distribution), obtained by averaging these centred fields over all particles and dividing by $V n_y$. Jensen bounds the last display from below with prefactor $n_y/8$ times the spectral sum for the **mean** field. Apart from an immaterial sign the mean field is

$$
p\,\nabla h(x) K_h(x,x)/n_y,\qquad K_h=K(1-hK)^{-1}.
$$

Indeed differentiating the distinguished factor removes it and produces $\nabla h$. The expected product of the other factors conditioned on a particle at zero equals $p K_h(x,x)/n_y$ by the tilted density formula proved below. This is also obtained by differentiating the Fredholm determinant with respect to $h(x)$.

Suppose $L_0\le1/p$ and $\|K^{1/2}hK^{1/2}\|\le\lambda<1$. With
$$ B(k)=\sum_{m=1}^{24}\binom{2m-2}{m-1}4^{1-m}L_0^{m-1}X(k)^m $$
we have $D_{p\alpha}\ge D_B$. In fact $p\alpha=X/\sqrt{1-X/p}$, whose power series minus $B$ has nonnegative coefficients and hence is increasing in $X$. Its differences have the same sign as those of $B$. This comparison also works on the cutoff momenta with both functions set to zero outside.

Define $M=\int_k B^2$, $J=\int_q |q|^2|\widehat h(q)|^2$ and
$$
C=\int_q |q|^2|\widehat h(q)|^2 \int_k B(k)B(k-q).
$$

The squared norm of $\nabla h$ with Fourier weight $D_B$ is $MJ-C$, and the weight is bounded by $M$ since $B\ge0$. Moreover $1\le K_h(x,x)/n_y\le1/(1-\lambda)$ by the resolvent inequality. Write this factor as $1+r$ plus an error bounded by $r=\lambda/(2(1-\lambda))$. The reverse triangle inequality in the weighted norm proves that we may subtract
$$
S=\frac{n_y}8\left[(1+r)\sqrt{MJ-C}-r\sqrt{MJ}\right]_+^2 .
$$

All these inequalities apply on the torus with the finite data. The finite $M,J,C$ converge by Gaussian Riemann sums and convolution, with the cutoff error tending to zero. The norms and inverse normalisation estimates below use only finitely many Gaussian traces. Strict inequalities persist for large boxes. Thus no limit of a random pointwise Fourier transform is assumed. The saving alone exceeds $0.0010645$ Ha per electron for this witness.

## Determinantal estimates

Use $X_D=K^{1/2}DK^{1/2}$, $t_j(D)=\operatorname{Tr}X_D^j$ and $\langle A B\cdots\rangle=\operatorname{Tr}(K A K B\cdots)$. The generating functional of the quasi-free determinantal process gives
$$
\mathbb E\prod_i(1-D(y_i))=\det(1-X_D)
=\exp\left(-\sum_{j\ge1}t_j(D)/j\right).
$$

For instance expanding the product by correlation functions gives the Fredholm series. Inserting further factors $1-u$ replaces $D$ by $D+(1-D)u$. Factoring the original determinant gives the tilted kernel
$\sqrt{1-D}K_D\sqrt{1-D}$, where $K_D=K^{1/2}(1-X_D)^{-1}K^{1/2}$.

Set $t_j=t_j(h)$ and $\lambda=t_4^{1/4}$. This bounds the norm of $X_h$ by positivity. Hence
$$
L_0=\exp\left(\sum_{j=1}^4 t_j/j\right)\le1/p\le
U=e^\ell,\qquad\ell=t_1+t_2/2+t_3/3+t_4/(4(1-\lambda)).
$$

For $H_m=1-(1-h)^m$, bound $\mathbb E P^m$ above by using the first three terms of the determinant exponent. For $m\ge4$, use $t_3(H_m)\ge t_2(H_m)^2/t_1(H_m)$ by Cauchy–Schwarz on the eigenvalues. All $H_m$ lie between zero and one.

Let $d_j$ be the diagonal of $K(hK)^{j-1}$. Since $d_{j+1}\le\lambda d_j$,
$$
d_- = n_y+d_2+d_3+d_4 \le K_h(x,x)\le
d_+ =n_y+d_2+d_3+d_4/(1-\lambda).
$$
For $H_2$ use $d_+^{(2)}=n_y+d_2(H_2)+d_3(H_2)/(1-t_3(H_2)^{1/3})$. Thus
$$
\mathbb E[\rho\log\rho]\le\ell-\int(1-h)\chi d_-,
\qquad n_y g_{xy}\le (1-h)d_+ .
$$

The two diagonal terms of the first kinetic expectation each cost at most $F_1=\int|\nabla h|^2 d_+/(1-h)$. The remaining cross term is $-\sum_i\operatorname{Tr}K_h D_i K_h D_i$ for $D_i=\partial_i h$, by the tilted two-point formula and oddness of the gradient. Expand $K_h=K+R$ with $R\ge KhK\ge0$. The quadratic term $\operatorname{Tr}R D_i R D_i$ is nonnegative, and the linear term increases with $R$ since $D_i K D_i\ge0$. Thus the cross term is at most
$$
-F_2=-\sum_i(\langle D_i D_i\rangle+2\langle D_i D_i h\rangle).
$$
The expectation with $P^2$ costs at most $\mathbb E[P^2]\int|\nabla h|^2 d_+^{(2)}$ by the same tilted formula.

For two centres use local notation $A=h(y)$, $B=h(y-r)$, $C=AB$, $D=A+B-C$. Expand $\log g=\sum_{m\ge1}(t_m(A)+t_m(B)-t_m(D))/m$ through order three. For higher orders McCarthy's trace superadditivity applied to $X_A+X_{B-C}$, then trace convexity at $X_B$, bounds each summand by
$\operatorname{Tr}(X_B^{m-1}X_C)\le\lambda^{m-3}\langle BBC\rangle$. Consequently $g\le\exp\psi$, where reflection exchanges $A,B$ and
$$
\begin{aligned}
\psi={}& n_y\int C-\langle AB\rangle+2\langle AC\rangle-\langle CC\rangle/2
-2\langle AAB\rangle\\
&+(2+\lambda/(1-\lambda))\langle AAC\rangle
+2\langle ABC\rangle-2\langle ACC\rangle+\langle CCC\rangle/3 .
\end{aligned}
$$
Both coefficients multiplying $g$ in the energy are nonnegative since $|K_X|\le n_x$.


## Numerical verification

Run `python3 -I run.py` with mpmath. Decimal constants in the witness are exact inputs. The program uses Fraction exponents, integer combinatorics and directed mpmath.iv intervals at 110 decimal digits. It checks signs and compares the complete outward enclosure with the rational target. No stochastic data or exterior assets are used.

* A Gaussian $e^{-p|r|^2}$ integrates to $(\pi/p)^{3/2}$. For the moments weighted by $1/|r|$ and $|r|^2$ the values are $2\pi/p$ and $3(\pi/p)^{3/2}/(2p)$. Multiplication adds rational exponents. A momentum Gaussian has inverse transform $(4\pi p)^{-3/2}e^{-|r|^2/(4p)}$. The convolution in the saving uses $\int_k e^{-a|k|^2-b|k-q|^2}=(4\pi(a+b))^{-3/2}e^{-ab|q|^2/(a+b)}$.
* A chain of $m$ integration vertices gives an exponent $-\sum M_{ij}x_i\cdot x_j+2\sum b_i x_i\cdot r-c|r|^2$. Completing squares by rational elimination gives amplitude $(\pi^m/\det M)^{3/2}$ and rate $c-b^\top M^{-1}b$. Every pivot must be positive. For the centred gradient chains the insertion $x_0\cdot x_1$ multiplies by $3(M^{-1})_{01}/2$. The derivative of each Gaussian supplies the additional factor $-2p$ times its coordinate.
* An occupation has the form $u=c e^{-a|k|^2}-d e^{-b|k|^2}$ with $c>d>0$ and $b>a>0$. Its maximum is found by differentiating in $|k|^2$. For $u\log u$, expand $\log(1-(d/c)e^{-(b-a)|k|^2})$ through order 90. Omitting the negative remainder increases the integral. Powers use the binomial identity before integration.
* In the down entropy the tail starting at $m=28$ costs at most $\|Y\|_\infty^{26}\int_k Y^2/27$. In the up entropy the tail starting at 10 costs at most $\mathbb E[P^{10}] U^{10}\int_k X^{10}/9$, since both $P$ and $UX$ are at most one. For $4\kappa$ the powers of $UX$ through 105 have remaining sum at most $U^2\int_k X^2\,r^{104}/(1-r)$ with $r=\|UX\|_\infty$. The subtraction uses the opposite bound $L_0$.
* For $(1-h)\chi=h-\sum_{j\ge2}h^j/[j(j-1)]$ the subtracted tail from 27 is at most $h^{27}/26$. In $1/(1-h)$ the tail from 26 is at most $h^{26}/(1-h(0))$.
* Put $t=|r|^2$. The terms involving $g-1$ are bounded by the integral on $[0,\infty)$ of
$$ \pi\left[n_x^2-K_X^2+T\sqrt t\,K_X^2\right](e^\psi-1). $$
The program separates the two analytic factors multiplying $1$ and $\sqrt t$ and Taylor expands them about the midpoint of each cell. Coefficients store derivatives divided by factorial. Products use convolution and $E=e^\psi$ obeys $jE_j=\sum_{i=1}^j i\psi_i E_{j-i}$. Orders zero through seven use the midpoint and the eighth uses the whole interval as the argument, enclosing the Lagrange remainder. The eighth power is nonnegative. All moments $\int_a^b(t-c)^j t^\alpha dt$ with $\alpha=0,1/2$ are evaluated by the binomial formula, also in the first cell at zero. There are eight cells of width $2^{k-4}$ for each successive $k=0,\ldots,9$. Beyond $a=511.5$ the code checks all rates of $\psi$ exceed $1/25$ and the absolute coefficient sum is below one. Thus $|e^\psi-1|\le3e^{-t/25}$ and $\sqrt t\le t$ gives a tail at most $75\pi n_x^2 e^{-a/25}[1+T(a+25)]$.

The verifier encloses the variational expression after the stated upper estimates near $-0.69418263766$. This value concerns the trial bound and does not estimate the distance to the true free energy. The only claim is the outward interval printed on the last line.

