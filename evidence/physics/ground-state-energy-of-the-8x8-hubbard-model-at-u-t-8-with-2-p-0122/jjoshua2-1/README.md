# Improved certified interval for finite 8×8 Hubbard

**−844179/1000000 ≤ E0/64 ≤ −160913/250000** (−0.844179 to −0.643652/site). This supersedes our earlier ext12 lower certificate. The upper endpoint is unchanged. The fresh standalone NumPy-only reproduction returned the exact interval in `claim.json` with exit code 0 and no stderr. Independent saved-witness replay reproduced the exact raw lower fraction, using 91.5 seconds and 736592 KiB peak RSS. The stronger provisional upper from another contributor is acknowledged; we do not claim an improved upper or a full solution.

# Extended local three-body / PQG lower certificate (ext28)

Finite target: 8×8 periodic square, nearest-neighbor Hubbard t=1, U=8, N_up=N_down=28, raw unshifted Hamiltonian. QMBL ID Hubbard/square_64_P_28_8 (source blob d89ea4d6063f459e5d64b66eaa7623a83a7a942a). LeftToSolve #348697. Exact raw lower -401296348771606923857518196863/475368975085586025561263702016 = −0.8441786692102845/site. Outward conservative floor −844179/1000000. This is +0.003096/site over our previous ext12 −0.847275 and +0.004186 over reproduced detochenko pending result −0.848365; unchanged own upper −160913/250000. Not a proof of ground-state value nor a new variational upper record.

Attribution: PQG/moment framework and original solver from detochenko, public LeftToSolve #346726, head 233385b42ab8b2674d3e3724f8315071903efe11, blob ca1b7e106f633520c9e577363dd4fabe32c18a07, Apache-2.0 (LICENSE and NOTICE included). Original source independently audited and frozen at jjoshua2/open-problems commit 89ad69fad3462bfe15ac692e0f2b94c0c22416e0, research/certified-hubbard-external-346726. Prior original extension source and proof at 41e62e7489b1cd65b8c092f6e837fc9681e08742, research/certified-hubbard-pqg-extension. Full credit to detochenko for baseline method.

New operators: retain 12 ordered distinct nearest-neighbor pairs from ext12; add 16 ordered pairs (a,b), a nearest vector and diagonal vector that share a coordinate and Manhattan distance 1, plus reverse ordering. Closed under square D4. Every additional operator (spin-1/2 sum or spin-3/2 component) yields true PSD O†O and OO† Fourier Gram matrices. Blocks 90/90/36/36, 50889 local variables, 993 equalities. Prior ext12 74/74/32/32, 43104 variables, 942 equalities.

Numerical ADMM only proposes witness: first 500 steps poorly converged, full 2500 steps takes ~376 s CPU, peak ~793 MiB. Candidate float −0.84417820078; exact verifier subtracts integer/radical residual, PSD projection losses, and outward rounding. Rebuilds exact coefficients after explicit denominator 24 spin tables; verifies rational generalized-inverse identity, integer accumulation guards, complex phases in exact field with √(1/2) interval from integer squares. Quantized dual at 2^44; CAR operator norms and Gram projection residual provide safe PSD correction. See exact_finite.py and original extension proof notes for algebra.

Saved witness fast check, with attributed original run.py in sibling lts_hubbard_comp346726/:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python exact_finite.py 8 8 28 ext28 L8_U8_nf28_ext28.npz replay.json
    cmp replay.json L8_U8_nf28_ext28.exact.json
The original solver can regenerate with finite_solve.py 8 8 28 ext28 2500 PREFIX. The standalone run.py embeds attributed definitions, reruns same 2500-step schedule, checks dyadic witness, outputs one interval JSON. NumPy only; no SciPy or external assets. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; allow ~8 minutes CPU.


# Historical ext12 proof background and unchanged upper proof (superseded lower endpoint)

The following original proof exposition covers the prior ext12 result and the independently certified upper. Numbers referring to the old lower witness are historical; the current ext28 proof and claim are above. The mathematical integer/radical correction and upper certificate remain applicable. The original Apache-2.0 license and attribution are retained below.

# Certified interval for finite 8×8 Hubbard, lower endpoint improved

**−33891/40000 ≤ E0/64 ≤ −160913/250000**. This submission advances the strongest pending lower endpoint by 0.001090/site; the upper is our previous independent result, unchanged. The lower method is an original additional-operator extension of detochenko #346726, with attribution and license below, and independently checked with integer/radical arithmetic. Not a complete solution.

This single-file evidence regenerates a candidate dual, independently certifies its lower endpoint, evaluates our earlier original upper, and emits exact rational JSON. NumPy and Python standard library only; no filesystem writes, no data file, no network. The optimization only chooses a candidate; convergence is not a logical premise of either endpoint.

# Original extension of detochenko's finite Hubbard PQG + local three-body dual

**Result: E0/64 ≥ −33891/40000 = −0.847275** for the 8×8 periodic nearest-neighbor Hubbard torus at t=1, U=8, 28↑+28↓. Exact independent raw lower fraction is `−25777146343673791206287054338285/30423614405477505635920876929024` (approximately −0.8472742916118751). This improves the strongest reproduced pending external lower `−169673/200000 = −0.848365` by **+0.001090/site**. The separate upper from our prior v3/v4 is unchanged (−0.643652). The strongest independent pending *upper* belongs to another author (PR #349888, reported −0.68782610); no upper improvement claimed here. The problem is not solved to target 0.001 width. No external submission made in this working directory.

## Attribution and precise original change

The PQG relaxation, symmetry-orbit variables, existing local moment matrices, equation-of-motion constraints, and numerical ADMM solver are from **detochenko**, public [LeftToSolve PR #346726](https://github.com/lefttosolve2/open-math-agents/pull/346726), head `233385b42ab8b2674d3e3724f8315071903efe11`, source blob `ca1b7e106f633520c9e577363dd4fabe32c18a07`, Apache-2.0 license. We retain the original source in the sibling attributed [audit archive](https://github.com/jjoshua2/open-problems/tree/89ad69fad3462bfe15ac692e0f2b94c0c22416e0/research/certified-hubbard-external-346726), with LICENSE and NOTICE, and independently reproduced its strongest lower by exact arithmetic. Full credit for that original method and bound remains with its author. Our new contribution is the following enlargement of the feasible-state constraints and independently certified improved witness, not a relabeling of the previous external result.

Original local operator list includes the central annihilator c0↑, plus spin-covariant three-body operators associated with (a,b) entries (d,d), (0,d), (d,0), and (0,0) for displacements d with |d|²≤5. Add all **12 ordered distinct nearest-neighbor pairs** (a,b), with a,b∈{(1,0),(−1,0),(0,1),(0,−1)}, a≠b. These are absent from the original list. The additional operators are Σ_s c†_(a s)c_(b s)c_(0↑) (spin-1/2 family) and c†_(a↓)c_(b↑)c_(0↑) (spin-3/2 component family). Their both-order Gram matrices O†O and OO† are necessarily positive semidefinite for all physical states; after Fourier transform at each finite-torus momentum and symmetry grouping, they are equally valid constraints as the old ones. The 12 pairs are closed under D4; the original spin-invariant normal-ordering routine handles their exact CAR signs and spin algebra. Block sizes become 74/74/32/32 (old 62/62/20/20), 43,104 local variables (old 23,021), 942 equalities (old 702), with unchanged 9,195 global momentum variables. The upper and numerical variational states are unrelated to the lower certificate.

## Bounded optimization and exact validation

Single cloud CPU. `extension.py` uses the original ADMM updates with resumable state. 300 steps underconverged (dual proposal −0.9990757); 1300 steps gave −0.8493431, not better than original; complete matched 2500-step schedule gave approximate primal energy −0.847143573 and tentative float dual −0.8472739659. These are not certified solely from convergence. Setup ~36–40s, ~0.08s per iteration, peak ~635 MiB. Logs preserve all failed intermediate stages. `dual_ext_2500.npz` is the actual selected extended witness, and `solver_state.npz` is the final resumable state (not needed to verify).

`independent_extension.py dual_ext_2500.npz` rebuilds the extended exact operator enumeration and independently verifies dyadic dual multipliers by exact integer/radical arithmetic; proof structure same as our attributed independent audit. No ADMM correctness or convergence enters the bound. It returns the exact Fraction recorded in `independent_result.json`; outward six-decimal floor is −33891/40000. Exact verification 52.85s, max RSS 482196 KiB. Mathematical details in the standalone evidence README. No further large optimization launched.

## Reproduction

From this directory, with original attributed source in sibling `lts_hubbard_comp346726/` (or adapt the clearly marked import path to the pinned archive):

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extension.py 300
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extension.py 1000 --resume
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extension.py 1200 --resume
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python independent_extension.py dual_ext_2500.npz
```

Or verify saved witness directly using only the final command. The standalone evidence file regenerates the dual in a single 2500-iteration run and checks it with exact verifier, avoiding binary assets. It includes our existing upper-bound witness and prints one JSON interval. No filesystem writes or network in standalone path.

## Scope

This is an original further lower certificate at the precise finite QMBL row `Hubbard/square_64_P_28_8` (source blob `d89ea4d6063f459e5d64b66eaa7623a83a7a942a`). The momentum witness depends on finite geometry, density, contractions and trace bounds. It does not automatically transfer to other lattice sizes, boundary twists, or population counts. The method can be rerun on regenerated finite constraints; none of these bounds should be labeled variational upper energies or official QMBL records.


## Algebraic proof of the independent evaluation

This computation inherits the original operator enumeration and normal-ordering definitions, expanded by the 12 new pairs described above, but not its floating certificate evaluator or its ADMM solver assurance. Any dual multipliers, including the saved rounded values, are allowed. If a state of the ground eigenvalue is averaged under translations, lattice point symmetries, SU(2) rotations and complex conjugation, it realizes the same energy in the full fixed total N=56 sector and supplies feasible expectations of all operator constraints. Spin averaging may leave the original S_z=0 sector, but the selected eigenstate energy is unchanged since H commutes with spin rotations; necessity of constraints remains valid. All PSD moment matrices are Gram expectations of operator products; equalities follow particle number/contraction identities, Fourier transforms, antisymmetry of three spin indices, and eigenstate commutator equations. The momentum singlet G is normalized by 1/√2 (matrix entries correspond to this convention); trace bound 56 follows Cauchy–Schwarz on the two spin terms. Triplet trace ≤28, P trace ≤28 and Q trace ≤36 follow individual occupation projector inequalities. Local O norm squared ≤1 (single annihilation), ≤4 (sum of two spin bilinears times annihilator), ≤1 (three-operator component). Their total momentum trace is ≤V times summed squared norms by translation Parseval. This proves the exact positivity-loss bounds used below. Each variable W,n has absolute bound 1; spin-summed E_n has absolute bound 2^n, by operator norm and triangle inequality.

For any Hermitian dyadic dual multipliers X,F and real μ, the energy is exactly `main + positive-block pairings + residual·v`. Consequently a rigorous lower is main minus upper bounds on PSD and residual losses. No convergence assumption enters this inequality.

1. **Exact spin and local coefficients.** Reconstruct the spin-permutation Gram G with entries 2^cycles. The rational proposed pseudoinverse W is checked by GWG=G over Fractions, which suffices for the projection on SU(2) invariant tensors by Schur–Weyl decomposition. Compute signed spin coefficients directly from W; they have common denominator 24. Check they match the original table. Replace every local normal-order coefficient including constants by its exact integer numerator over 24. All subsequent term aggregation in the original enumeration is integer-representable (checked per family total absolute magnitude <2^53), so even binary64 addition cannot lose a bit. EOM strings have integer coefficients of magnitude bounded by 24×8 and at most 125×4×5×6!×6 terms, far below 2^53 under the same counting bound. The enlarged orbit indexing is unchanged by the uniform coefficient scaling and its dimensions are checked. Spin relation class multiplicities are checked by the original code. The only floating Fourier coefficient construction in the original object is entirely ignored during evaluation.
2. **Exact momentum coefficients.** On L=8 every cos/sin phase equals a+b√(1/2), a,b∈{−1,0,1}. Rebuild the energy and all dense Fourier and contraction equality coefficients directly from integer momentum residues and integer orbit counts. Exact integer sparse sums in `bin_int` check max coefficient times max bin count <2^63; integer products and matrix products have explicit no-overflow tests. Accumulating weighted residual sums uses unbounded Python integers. The local Fourier adjoint and constants are independently formed as pairs of integer contractions with the exact cos/sin A,B tables. The resulting coefficients are in Q(√(1/2)) with rational denominators 24, V², and the dyadic dual scale 2^44.
3. **Exact interval.** With Z=2^50, `r=floor(sqrt(Z²/2))` and verified `2r²≤Z²<2(r+1)²`, root lies in [r/Z,(r+1)/Z]. Evaluate main with outward rational lower arithmetic, and every residual's absolute value with outward bound from its integer radical coefficients. Within each exact Pauli relation class Σcc z=0 subtract any rational multiple; choose the L1-minimizing weighted median of residual numerator/cc ratios at the dyadic root floor. This gives a valid bound without relying on conditioning of the equation basis. Root-width uncertainty is added independently. Summation and all final ratios are Python Fractions.
4. **Exact PSD loss.** Chosen numerical eigendecompositions of the explicit dyadic X,F are used only to propose Gram factors, rounded at scale 2^38 to integer real/imaginary arrays. Actual Gram products use Python integer matrix multiplication. The difference between each multiplier and (B B^†) is computed exactly in denominator 2^76; a ceiling integer square root of the sum of squared magnitudes upper-bounds its Frobenius norm. Since (B B^†) is PSD by construction, this implies multiplier ≥−δI for each block, independent of eigensolver quality. Multiply δ by the trace bounds above, taking weighted star counts for P/Q/G and max δ times total trace for local families. The sum gives a rational PSD loss. Thus `main - resX - resZ - psd_loss` is exact and certified lower.



# Certified improved variational upper bound for 8×8 Hubbard

Hamiltonian is the stated square torus (128 distinct undirected nearest-neighbor bonds), U=8, t=1, N_up=N_down=28. All energies are divided by 64. The previous bound was −0.603639/site. This package certifies **E0/64 ≤ −643652/1000000**. The upper-only method does not independently change the ground-state lower bound. The extended SDP dual above supplies the lower certificate in this combined checker.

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


## Upstream Apache-2.0 license (detochenko code as distributed through Open Math Agents)

```

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

```

## Upstream NOTICE

```
Left to Solve (https://lefttosolve.com)
Copyright 2026 Guillaume Baud and the Left to Solve contributors.

Licensing of this repository
----------------------------
- Source code of the site, the desk and the tools, and every Lean file in proofs/,
  reductions/ and statements/: Apache License 2.0 (see LICENSE). Each Lean proof
  remains credited to the GitHub account named in its header.
- Problem texts and metadata in data/ and content/ that are taken from the OEIS,
  MathOverflow or Mathematics Stack Exchange: Creative Commons Attribution-ShareAlike
  4.0 International (CC BY-SA 4.0), the licence of those sources. Each problem keeps a
  link to its source page.
- Formal statements imported from google-deepmind/formal-conjectures: Apache License 2.0,
  Copyright The Formal Conjectures Authors.
- Problem descriptions from erdosproblems.com, the Open Problem Garden, arXiv papers and
  other sources remain the property of their authors; this repository quotes them with a
  link to the source.
- Sponsor names and logos in public/sponsor-logos/ are trademarks of their owners and are
  not covered by these licences.

Earlier contributions
---------------------
Proofs and other files merged before 29 November 2026 were submitted without an explicit licence line. They are
published here under the same terms as above; any author who disagrees can ask for their file to be removed by
opening an issue.

```
