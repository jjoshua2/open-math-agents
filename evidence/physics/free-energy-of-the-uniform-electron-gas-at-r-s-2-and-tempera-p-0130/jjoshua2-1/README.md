# A certified narrower enclosure for the finite-temperature uniform electron gas

Problem: [p-0130](https://lefttosolve.com/physics/p/free-energy-of-the-uniform-electron-gas-at-r-s-2-and-tempera-p-0130). Electrons have equal spin populations, neutralizing uniform background, periodic cubic box, atomic units, r_s=2, and T=T_F. We prove the thermodynamic-limit enclosure

    -0.9806620 <= f <= -0.6175871  Ha/electron.

This strictly improves both endpoints of the given [-0.9807,-0.5306] enclosure. Width 0.3630749 rather than 0.4501 (~19.33% reduction); the 1% goal is not reached.

## 1. Ideal gas and exchange reference bounds

Write n=3/(4 pi r_s^3), k_F=(3 pi^2 n)^(1/3)=(9 pi/32)^(1/3), T_F=k_F^2/2. Energies are in Hartree; absorb k_B in T. Let f0 be the ideal-gas free energy per particle in the thermodynamic limit, and z the positive fugacity. In dimensionless momentum x=k/k_F define

    p_z(x)=z exp(-|x|^2)/(1+z exp(-|x|^2)).
    M_j(z)=int_0^infinity x^j p_z(x) dx.

Since both spin species have momentum measure d^3 k/(2 pi)^3, the density equation is M_2(z)=1/3. This has a unique solution because M_2 is continuous and strictly increasing from zero to infinity. The thermodynamic free energy satisfies f0/T_F=log z - 2 M_4(z). Indeed the ideal grand pressure satisfies P/(n T_F)=3 int x^2 log(1+z exp(-x^2)) dx=2 M_4(z), integrating by parts (boundary terms vanish). Then f0=mu-P/n.

The Gibbs variational (Gibbs-Bogoliubov) inequality gives f<=f0+f_x. Use as trial density matrix the ideal canonical ensemble in the fixed-spin sector. The direct Hartree term is canceled by the uniform background, and the exchange expectation in the thermodynamic limit is

    f_x= -1/[n(2 pi)^6] int_R3 int_R3
             (4 pi/|k-q|^2) p_z(k/k_F) p_z(q/k_F) d^3 k d^3 q.

The factor 2 from spin populations cancels the usual factor 1/2. This is the ideal-gas exchange expression in the challenge's stated Gibbs-Bogoliubov bound, not an approximation to the interacting exchange-correlation free energy.

For completeness, the canonical-to-grand-canonical limit can be justified as follows. In side L, choose ideal-gas fugacity z_L giving mean N/2 particles of each spin. For either spin the grand-canonical momentum occupations are independent Bernoulli variables with success probabilities p_{z_L}(k/k_F); conditioning their sum to N/2 is precisely the canonical ensemble. The density sums converge to M_2 by Gaussian-decaying Riemann sums, so z_L tends to z by strict monotonicity. For this array the variance of the sum is asymptotic to a finite positive constant times L^3, again by the convergent momentum integral of p(1-p). The local Gaussian estimate for the occupation count follows by Fourier inversion: for each centered Bernoulli variable, the logarithm of the characteristic function near t=0 has quadratic coefficient -p(1-p)/2 and remainder bounded by a universal constant times p(1-p)|t|^3. On [-pi,pi], the modulus of the product is bounded by exp(-2 sin^2(t/2) sum p(1-p)). Rescaling t by the inverse standard deviation and applying dominated convergence gives probability (1+o(1))/sqrt(2 pi Var) for any integer within bounded distance of the mean. The same holds uniformly after removing at most two Bernoulli variables (the variance changes by O(1), and only bounded mean shifts occur). Thus conditioning multiplies a distinct pair's joint occupation probability by 1+o(1), uniformly in momenta, and a fixed particle-number constraint costs only O(log L) in the log partition function. This establishes the f0 Legendre formula for the fixed-spin sector.

For the ideal ensemble the density-operator expectation at every nonzero reciprocal vector q has <rho_q rho_-q>-N=-sum_{k,s}<n_{k,s} n_{k+q,s}>; the zero Fourier mode is excluded by neutrality. Periodic Ewald self convention contributes only a term O(1/L) per particle. The pair-probability limit above establishes the exchange expression as a Riemann integral. There is no nonintegrable diagonal singularity: in three dimensions the lattice sum over nonzero |k-q|<=delta of (1/L^3)|k-q|^-2 is bounded by C delta uniformly as L grows, by counting integer lattice points in unit-width shells. The momentum occupations have uniform Gaussian tails as z_L stays bounded. Thus split off the small diagonal region and large-momentum tails before taking the bounded regular Riemann sums to the integral.

## 2. A rigorous lower bound on the potential

The standard electrostatic -0.9/r_s bound is stated in the problem. Here is one justification in the periodic convention, for side L>2a. Let G_L be the periodic Coulomb Green function with zero average, with nonzero Fourier coefficients 4 pi/k^2; near zero G_L(r)=1/|r|+gamma_L+o(1). In the Ewald convention the potential energy is the sum over distinct pairs of G_L plus N gamma_L/2 (rigid background is encoded by omitting the zero mode).

Let sigma_a denote the normalized uniform distribution of a unit charge over the sphere (solid ball) of radius a. Smear each point by sigma_a. The resulting neutral charge energy E_sm=(1/2) sum_{i,j}(G_L*sigma_a*sigma_a)(r_i-r_j) is nonnegative because all nonzero Fourier coefficients of G_L are positive and the zero Fourier mode is absent. The nonperiodic difference D=1/r-(1/r)*sigma_a*sigma_a is nonnegative and supported within radius 2a: Newton's theorem for a spherically symmetric distributed charge shows its potential at radius r is at most 1/r. The integral of D over R^3 is C=4 pi a^2/5. To see the constant, use the Fourier transform and sigma_a(k)=1-a^2 |k|^2/10+O(|k|^4), which follows from its second moment 3 a^2/5; thus D-hat(0)=lim_{k->0} (4 pi/|k|^2)(1-|sigma_a(k)|^2)=4 pi a^2/5. Periodicizing D and subtracting C/L^3 gives G_L-G_L*sigma_a*sigma_a. Consequently distinct pair differences are at least -C/L^3. For self differences, subtract the 1/r singularity before taking r->0: gamma_L-(G_L*sigma_a*sigma_a)(0)=-6/(5a)-C/L^3, the sphere Coulomb self energy being 3/(5a) (half the double integral). Summing yields

    U >= E_sm - (N/2)*(6/(5a)) - N^2 C/(2 L^3)
      >= -N*(3/(5a) + 2 pi n a^2/5).

Set a=r_s; the right side is -N*0.9/r_s=-N*0.45. Thus as an operator H >= H0 -0.45 N and by Gibbs variational principle f >= f0-0.45. If the Ewald normalization omits a self correction of order O(1/L), the thermodynamic bound is unchanged.

## 3. Finite algebraic certificate for ideal-gas integrals

Use y=e^(-x^2), A=z/(1+z). Since 0<=y<=1 and 0<A<1,

    p_z(x) = A y / (1-A(1-y)).
    L_z(y) = sum_{j=0}^{36} A^(j+1) y(1-y)^j
    0 <= p_z(x)-L_z(y) <= [A^38/(1-A)] y.

This is the exact positive geometric-series remainder. The polynomial L_z(y)=sum_{m=1}^{37} c_m y^m has rational coefficients for rational z, explicitly computed by the binomial theorem. Its integral moments are finite exact combinations of

    int_0^infinity x^2 e^(-m x^2) dx = sqrt(pi)/(4 m sqrt(m)).
    int_0^infinity x^4 e^(-m x^2) dx = 3 sqrt(pi)/(8 m^2 sqrt(m)).

The remainder is bounded by the same m=1 moment times the rational coefficient above. In run.py the resulting exact rational interval tests establish

    M_2(0.9787678) < 1/3 < M_2(0.9787680).

By monotonicity z is trapped between these rationals. Monotonicity also bounds M_4 and log z at those endpoints, so their combination gives a rigorous interval for f0. The program uses Machin's identity pi=16 atan(1/5)-4 atan(1/239) with finite alternating-series bounds, integer-floor square root enclosures with denominator 10^38, and checks the rational k_F bracket by cubing against the pi interval. The logarithm uses the finite log z = 2 atanh((z-1)/(z+1)) series with explicit geometric remainder.

## 4. Finite algebraic lower bound for exchange magnitude

At the density-fixed z, p_z(x) >= p_{ZL}(x) >= L_{ZL}(exp(-x^2)) >= 0, where ZL=0.9787678. Thus the product kernel in the nonnegative exchange magnitude -f_x is bounded below by the product of these polynomials. For positive integers m,n, the elementary Gaussian exchange integral is

    int d^3x d^3y 4 pi exp(-m |x|^2 - n |y|^2)/|x-y|^2
       = 8 pi^4 / ((m+n) sqrt(m n)).

Derivation: set u=x-y and v=y+m u/(m+n). The exponent becomes -(m+n)|v|^2 - m n |u|^2/(m+n), the Jacobian is one, and both resulting Gaussian integrals are standard. Restoring k_F units (the measure contributes k_F^6 and denominator contributes k_F^-2), with n_density=k_F^3/(3 pi^2), gives

    -f_x >= (3 k_F/8) sum_{m=1}^{37} sum_{n=1}^{37}
                      c_m c_n / ((m+n) sqrt(m n)).

Polynomial expansion can have negative coefficients; all sums are accumulated with sign-aware exact rational interval arithmetic (not termwise positivity assumptions). The pointwise polynomial itself is nonnegative by its original positive geometric-series representation. No quadrature, unbounded omitted tail, or stochastic sampling is used.

## 5. Reproduction and rounding

Run `python run.py` in this directory (Python standard library only). All interval operations use fractions exactly. Square-root lower endpoint is floor(sqrt(q)*10^38)/10^38 by exact integer division and isqrt, and upper endpoint is the same floor evaluated at the upper rational plus 10^-38. These enclose the respective exact irrational endpoints. The code obtains the lower bound from the lower endpoint of f0 minus 9/20, the upper bound from the upper endpoint of f0 minus the certified lower exchange magnitude, and rounds outward to multiples of 10^-7. Assertions independently check strict fugacity bracketing, positive exchange magnitude, and improvement over the given interval. Last printed line:

    {"interval": ["-490331/500000", "-6175871/10000000"]}

The claimed exact interval is in claim.json. Threshold 1% remains open; the contribution is a narrower proved interval.
