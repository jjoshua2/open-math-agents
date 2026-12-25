# Strict directed-interval thermal homogeneous electron gas certificate.
# Derived from detochenko #351723 and moussan #357520 under Apache-2.0.
# New determinant spectral rank-tail lower and directed numerical proof.
import json
def lower_cert():
    """Directed-interval two-scale Theorem A, exact rational cell data; no NumPy."""
    from fractions import Fraction as Q
    from math import factorial
    import json,time
    from mpmath import iv
    iv.dps=55
    I=iv.mpf; pi=iv.pi; sqrt=iv.sqrt; exp=iv.exp; log=iv.ln
    def cosh(x):return (exp(x)+exp(-x))/2
    def v(q):return I(q.numerator)/q.denominator
    def exact(x,upper=False):
     s,m,e,bc=x._mpi_[int(upper)];assert s in (0,1) and m>=0 and bc>=0 and (m==0 or m.bit_length()==bc)
     return Q((-1 if s else 1)*m*(1<<max(e,0)),1<<max(-e,0))
    def low(x):return exact(x)
    def high(x):return exact(x,True)
    def floorq(x,bits=44):return Q(x.numerator*(1<<bits)//x.denominator,1<<bits)
    def upper(x):return v(high(x))
    def lower(x):return v(low(x))
    def need(x):assert x
    def sabs(a,b):
     if a>0 and b>0:return min(low(a),low(b))
     if a<0 and b<0:return min(-high(a),-high(b))
     return Q(0)
    def ball(x):
     if x==0:return I(1)/3
     return (iv.sin(x)-x*iv.cos(x))/(x**3)
    def grid(spec):
     a=Q(0);out=[a]
     for h,e in spec:
      h,e=Q(h),Q(e);m=(e-a)/h;assert m.denominator==1
      out.extend(a+j*h for j in range(1,int(m)+1));a=e
     return out
    n=3/(32*pi);T=(3*pi*pi*n)**(I(2)/3)/2;beta=1/T
    need(T>I('.45') and T<I('.47'))
    MU=Q('.134418');mu=v(MU);need(MU<=Q('.138'));R=Q('1.424519');gs=Q('.571757');gK=Q('.745501');d1=Q('.689079');d2=Q('.090382');eps2=Q('.903354');w0=Q('.012095')
    # rigorous trapezoid and tail error bound for these moments (see README)
    step=Q(1,50);ks=[step*j for j in range(1,700)]
    f=[1/(1+exp(beta*(v(k)**2/2-mu)))for k in ks]
    g=[sqrt(q*(1-q))for q in f]
    wk=[v(step)*v(k)**2/(2*pi*pi)for k in ks]
    wg=[a*b for a,b in zip(wk,g)];wf=[a*b for a,b in zip(wk,f)]
    eps=I('1e-40')
    # Explicit outward checks for the analytic strip/tail bounds in the proof.
    need((pi*I('.45'))**2/I('.94')-I('.585') > I('1.54'))
    need(1-exp(-I('1.54'))>I('.78'))
    need(exp(I('.585'))/I('.78') < 3 and exp(I('.585')/2)/I('.78') < 2)
    m0=3*exp(5)*6*sqrt(2*pi)
    need(m0<I(10000))
    trap=2*m0/(exp(2*pi*I('.5')/v(step))-1)
    ratio=(1+v(step)/14)**4*exp(-(28*v(step)+v(step)**2)/I('1.88'))
    need(ratio<1)
    tail=3*v(step)*14**4*exp(-I(196)/I('1.88'))/(1-ratio)
    need(trap+tail<eps)
    
    m2=[sum(v(k)**2*x for k,x in zip(ks,ww))/3+eps for ww in (wg,wf)]
    P0=beta/(6*pi*pi)*v(step)*sum(v(k)**4*x for k,x in zip(ks,f))+eps
    z=grid([('.025','4'),('.05','10')]);q=grid([('.0025','1.5'),('.00625','3'),('.025','12'),('.15','45')])
    t0=time.time()
    zs=[z[i+1]-z[i]for i in range(len(z)-1)];qs=[q[i+1]-q[i]for i in range(len(q)-1)]
    sz=[[],[]]
    for zz in z:
     t=v(zz);J=[I(1) if zz==0 else iv.sin(v(k)*t)/(v(k)*t) for k in ks]
     for i,ww in enumerate([wg,wf]):sz[i].append(sum(x*y for x,y in zip(J,ww))+I([-eps.b,eps.b]))
    print('s,K edges',len(z),'elapsed',time.time()-t0,flush=True)
    # Strict eventual thermodynamic upper rank densities and discarded trace mass.
    aa=beta/2;kscut=[Q(j,10)for j in range(16,36)];rho=[];e=[]
    for Kcut in kscut:
     rhov=v(Kcut**3)/(3*pi*pi)
     ev=4*exp(beta*mu)/(2*pi*pi)*exp(-aa*v(Kcut*Kcut))*(v(Kcut)/(2*aa)+1/(4*aa*aa*v(Kcut)))
     r=floorq(high(rhov))+Q(1,1<<44);a=floorq(high(ev))+Q(1,1<<44)
     need(r>high(rhov) and a>high(ev) and r>0 and a>0)
     rho.append(r);e.append(a)
    need(all(a<b for a,b in zip(rho,rho[1:])))
    mass=[max(Q(0),w0-a)for a in e]
    # Pick nonincreasing tangent slopes from the rational majorant hull at w0.
    inds=[];ts=[];r=Q(0);m=Q(0);j0=0
    while j0<len(rho):
     t,j=max(((mass[j]-m)/(rho[j]-r),j)for j in range(j0,len(rho)))
     if t<=0:break
     if ts:need(t<=ts[-1])
     need(t<1)
     inds.append(j);ts.append(t);r=rho[j];m=mass[j];j0=j+1
    need(ts and all(t>0 for t in ts))
    print('rank cutoffs and slopes',[(str(kscut[j]),float(t))for j,t in zip(inds,ts)],flush=True)
    ts.append(Q(0));lam=Q(1);cost=Q(0)
    for p in range(2,5):
     lam+=ts[0]**(p-1)
     cost+=sum((ts[i]**(p-1)-ts[i+1]**(p-1))*e[j]+Q(p-1,p)*(ts[i]**p-ts[i+1]**p)*rho[j] for i,j in enumerate(inds))
    need(lam>1 and cost>0)
    # round tangent multiplier down and volume surcharge up, preserving every bound
    le,ce=lam,cost;lam=floorq(le);cost=floorq(ce)+Q(1,1<<44);need(lam<=le and cost>=ce and lam>1)
    print('multi rank tangent',str(lam),str(cost),flush=True)
    apoly=[]
    def z_integral(A,l,u,p):
     return sum(a*(u**(p+i)-l**(p+i))/(p+i) for i,a in enumerate(A))
    def average(A,j):
     return 3*z_integral(A,z[j],z[j+1],3)/(z[j+1]**3-z[j]**3)
    for i,weight in enumerate([lam*gs,lam*gK]):
     arr=[]
     for j,h in enumerate(zs):
      x,y=sz[i][j],sz[i][j+1]
      if x>0 and y>0:l,r=low(x),low(y)
      elif x<0 and y<0:l,r=-high(x),-high(y)
      else:l=r=Q(0)
      err=high(v(h*h)*m2[i]/8)
      p0,p1=floorq(l-err),floorq(r-err)
      if min(p0,p1)<=0 or (i==1 and z[j]<Q('.2')):
       arr.append((Q(0),Q(0),Q(0)));continue
      slope=(p1-p0)/h;intercept=p0-slope*z[j]
      arr.append(tuple(weight*x for x in [intercept**2,2*intercept*slope,slope*slope]))
     apoly.append(arr)
    aS_poly,aK_poly=apoly
    aS=[average(p,j) for j,p in enumerate(aS_poly)];aK=[average(p,j) for j,p in enumerate(aK_poly)]
    # Precompute exact interval radial Fourier matrix. Reused both scales, no libm.
    def shellmatrix(edge,at):
     return [[ball(v(e*x)) for e in edge]for x in at]
    def transform(coef,mat,edge,norm):
     d=[-coef[0]]+[coef[j-1]-coef[j]for j in range(1,len(coef))]+[coef[-1]]
     wd=[(i,v(dj*edge[i]**3))for i,dj in enumerate(d)if dj and edge[i]]
     return [norm*sum(a*row[i]for i,a in wd)for row in mat]
    def shellmass(coef,edge,norm,p):
     return norm*sum(v(a*(edge[j+1]**p-edge[j]**p))/p for j,a in enumerate(coef))
    # shared directed sine/cosine entries for polynomial transform, and ball for inverse.
    Fz=[];SC=[]
    for x in q:
     row=[];sr=[]
     for e in z:
      if not x or not e:row.append(I(1)/3);sr.append((I(0),I(1)));continue
      a=v(e*x);si,co=iv.sin(a),iv.cos(a);row.append((si-a*co)/a**3);sr.append((si,co))
     Fz.append(row);SC.append(sr)
    Fq=list(zip(*Fz))
    def poly_mass(poly,edge,p):
     return sum(z_integral(A,edge[j],edge[j+1],p) for j,A in enumerate(poly))
    def poly_transform(poly):
     ds=[tuple(-x for x in poly[0])]+[tuple(x-y for x,y in zip(poly[j-1],poly[j]))for j in range(1,len(poly))]+[poly[-1]]
     d=[(i,tuple(v(a)for a in A)) for i,A in enumerate(ds) if any(A)]
     out=[]
     for x,srow in zip(q,SC):
      if not x:out.append(4*pi*v(poly_mass(poly,z,3)));continue
      y=1/v(x);y2=y*y;y3=y2*y;y4=y3*y
      val=I(0)
      for j,A in d:
       r=v(z[j]);si,co=srow[j]
       S1=-r*co*y+si*y2
       S2=-r*r*co*y+2*r*si*y2+2*co*y3
       S3=-r**3*co*y+3*r*r*si*y2+6*r*co*y3-6*si*y4
       val+=A[0]*S1+A[1]*S2+A[2]*S3
      out.append(4*pi*y*val)
     return out
    def poly_ranges(poly):
     F=poly_transform(poly);a0=4*pi*v(poly_mass(poly,z,3));curv=4*pi/3*v(poly_mass(poly,z,5))
     return a0,[(min(low(F[j]),low(F[j+1]))-high(v(h*h)*curv/8),max(high(F[j]),high(F[j+1]))+high(v(h*h)*curv/8))for j,h in enumerate(qs)]
    s0,S=poly_ranges(aS_poly);k0,K=poly_ranges(aK_poly)
    def bound_B(s0,S,k0,K):
     B=[[],[]]
     for j in range(len(qs)):
      l,u=S[j];kl,ku=K[j]
      for k,sg in enumerate([1,-1]):
       a=max(Q(0),2*(low(s0)+(l if sg==1 else -u)+low(k0)-ku))
       b=max(a,2*(high(s0)+(u if sg==1 else -l)+high(k0)-kl))
       B[k].append((a,b))
     return B
    B=bound_B(s0,S,k0,K)
    u=[]
    for j,h in enumerate(qs):
     left=3*ball(v(R*q[j]));right=3*ball(v(R*q[j+1]))
     br=max(Q(0),sabs(left,right)-R*R*h*h/40)
     u.append(max(Q(0),low(beta*2*pi*v(br*br)/v(q[j+1]**2))))
    def choose(B,u,delta):
     C=[[],[]]
     for k in range(2):
      for j,(_,b) in enumerate(B[k]):
       t=u[k][j];c=t/(1+t*b)
       if b:c=min(c,(1-delta)/b)
       c=floorq(c);need(c*b<=1-delta and c/(1-c*b)<=t)
       C[k].append(c)
     return C
    C=choose(B,[u,u],d1)
    dq=[v(q[j+1]**3-q[j]**3)/(6*pi*pi)for j in range(len(qs))]
    vol=[4*pi/3*v(z[j+1]**3-z[j]**3)for j in range(len(zs))]
    def determinant(B,C):
     return sum(dq[j]*log(1-v(C[k][j]*B[k][j][0]))/2 for k in range(2)for j in range(len(qs)))
    def variances(C):
     Csum=[a+b for a,b in zip(*C)];Cdiff=[a-b for a,b in zip(*C)]
     c0=shellmass(Csum,q,1/(2*pi*pi),3)
     c2=shellmass(Csum,q,1/(2*pi*pi),5)/3
     Fs=transform(Cdiff,Fq,q,1/(2*pi*pi));Fk=transform(Csum,Fq,q,1/(2*pi*pi))
     def make(F,sign):
      if sign==-1:F=[-x for x in F]
      return [(max(Q(0),low(c0)+min(low(F[j]),low(F[j+1]))-high(v(h*h)*c2/8)),high(c0)+max(high(F[j]),high(F[j+1]))+high(v(h*h)*c2/8))for j,h in enumerate(zs)]
     return make(Fs,1),make(Fk,-1)
    sigS,sigK=variances(C)
    print('first variance ready',len(qs),'elapsed',time.time()-t0,flush=True)
    det=determinant(B,C)
    # positive Bessel coefficients including explicit j tail, m>12 tail function.
    def bessel(va,ga):
     kap=v(1-d1)/(v(ga*va));t=kap/2
     need(t<I(1)) # S family with actual variance, not needed for K
     coeff=[]
     for m in range(13):
      p=t**m/factorial(m);s=p
      for j in range(1,25):
       p=p*t*t/(j*(j+m));s+=p
      tail=p*t*t/(25*(25+m))/(1-t*t/(26*(26+m)))
      # exact infinite coefficient lies in [partial sum lower, partial+tail upper]
      si=I([s.a,(s+tail).b])
      coeff.append(si*(1 if m==0 else 2*exp(-m*m*v(va)/(2*v(d1)))))
     def mtail(strip=Q(0),power=0):
      # m>=13, cosh(am)<=e^(am); I_m bound with e^(t^2).
      r=t*exp(v(strip)-27*v(va)/(2*v(d1)))/14
      if power:r*=v(Q(14,13)**power)
      need(r<I(1))
      return upper(2*exp(t*t)*t**13/factorial(13)*exp(-169*v(va)/(2*v(d1))+13*v(strip))*13**power/(1-r))
     return kap,coeff,mtail
    # rigorous trapezoid bound for M_K at variance upper.
    def mk(va):
     h=Q(1,4);G=Q(15);sd=sqrt(v(va));kap=v(1-d1)/(v(gK*va))
     val=sum(exp(-v(d1)*v(h*j)**2/2-kap*(1-iv.cos(sd*v(h*j))))for j in range(-60,61))*v(h)/sqrt(2*pi)
     # strip Im g<=2 bound, absolute normalised integral m0
     m0=exp(2*v(d1)+kap*(cosh(2*sd)-1))/sqrt(v(d1))
     terr=2*m0/(exp(4*pi/v(h))-1)
     a=G+h;tail=2*v(h)*exp(-v(d1*a*a)/2)/(1-exp(-v(d1*(2*a*h+h*h))/2))/sqrt(2*pi)
     return val+terr+tail
    termK=I(0);termS=I(0);b2=[];b2poly=[];sdat=[]
    for j in range(len(zs)):
     sl,sh=sigK[j]
     if aK[j] and sl>0:
      aa=2*pi/sqrt(v(sh));tailmono=2*exp(-v(d1)*aa*aa/2)/(v(d1)*aa*sqrt(2*pi))
      M=mk(sh)+tailmono;lm=log(M);w=max(high(v(sl)*lm),high(v(sh)*lm))
     elif aK[j]:
      # dropping nonpositive cosine gives M<=delta^-1/2 for all sigma.
      w=high(v(sh)*log(1/sqrt(v(d1))))
     else:w=Q(0)
     termK+=vol[j]*2*v(aK[j])/(v(1-d1))*v(w)
     sl,sh=sigS[j]
     if not aS[j]:b2.append(Q(0));b2poly.append((Q(0),Q(0),Q(0)));sdat.append(None);continue
     need(sl>0)
     kap,co,mtail=bessel(sh,gs);tail=mtail()
     N0=sum(co)+I([0,tail.b]);Npi=sum((-1)**m*c for m,c in enumerate(co))+I([-tail.b,tail.b])
     need(Npi>0)
     base=-log(v(d1))/2-kap+log(v(sh/sl))/2
     L0=base+log(N0); Lm=max(Q(0),-low(base+log(Npi)))
     termS+=vol[j]*2*v(aS[j])/(v(1-d1))*(v(sh)*upper(L0)+v(sh-sl)*v(Lm))
     # b arbitrary nonnegative; take dyadic floor of approximate curvature proxy
     curv=(sum(m*m*c for m,c in enumerate(co))+I([0,mtail(power=2).b]))/N0
     b=max(Q(0),floorq(low(v(eps2*aS[j]*sh/(1-d1))*curv)))
     b2.append(b);b2poly.append(tuple(p*b/aS[j] for p in aS_poly[j]));sdat.append((co,tail,N0,mtail(Q('1.2')),sh))
    print('first scale lower',-3/(5*v(R))-2*pi/5*n*v(R*R)+mu-2*T/n*P0-T/n*(det+termK+termS),'elapsed',time.time()-t0,flush=True)
    # second scale
    b0,Bs=poly_ranges(b2poly)
    zero=[(Q(0),Q(0))]*len(qs);B2=bound_B(b0,Bs,I(0),zero)
    rest=[[max(Q(0),u[j]-C[k][j]/(1-C[k][j]*B[k][j][1]))for j in range(len(qs))]for k in range(2)]
    C2=choose(B2,rest,d2)
    for k in range(2):
     for j in range(len(qs)):
      need(C[k][j]/(1-C[k][j]*B[k][j][1])+C2[k][j]/(1-C2[k][j]*B2[k][j][1])<=u[j])
    sig2,_=variances(C2);det2=determinant(B2,C2);term2=I(0)
    for j,b in enumerate(b2):
     if not b:continue
     sl,sh=sig2[j];need(sl>0)
     co,tail,N0,tstrip,sh1=sdat[j]
     # coefficient tail is simultaneous bound for full complex strip.
     s=I('1.2');Nstrip=sum(c*cosh(s*m) for m,c in enumerate(co))+tstrip
     need(Nstrip-co[0] < co[0]) # zeros excluded in strip
     power=v((1-d2)*aS[j]*sh1/(b*sh*(1-d1)))
     h=Q(1,5);G=Q(24);sd=sqrt(v(sh));tot=I(0)
     # even integrand
     for g0 in range(121):
      theta=sd*v(h*g0);cc=[I(1),iv.cos(theta)]
      for m in range(2,len(co)):cc.append(2*cc[1]*cc[-1]-cc[-2])
      Nt=sum(c*x for c,x in zip(co,cc))+I([-tail.b,tail.b]);need(Nt>0)
      rr=Nt/N0; rr=I([rr.a,min(rr.b,I(1))])
      tot+=exp(-v(d2)*v(h*g0)**2/2+power*log(rr))*(1 if g0==0 else 2)
     val=tot*v(h)/sqrt(2*pi)
     # analytic trapezoidal strip a=s/sqrt(sh), m0 from complex N upper.
     aa=s/sd;m0=(Nstrip/N0)**power/sqrt(v(d2));terr=2*m0/(exp(2*pi*aa/v(h))-1)
     a=G+h;tailg=2*v(h)*exp(-v(d2*a*a)/2)/(1-exp(-v(d2*(2*a*h+h*h))/2))/sqrt(2*pi)
     M=(val+terr+tailg)*sqrt(v(sh/sl));lm=log(M);w=max(high(v(sl)*lm),high(v(sh)*lm))
     term2+=vol[j]*2*v(b)/(v(1-d2))*v(w)
     print('second',j,'elapsed',time.time()-t0,flush=True)
    const=-3/(5*v(R))-2*pi/5*n*v(R*R);ideal=mu-2*T/n*P0
    res=const+ideal-T/n*(det+termK+termS+det2+term2+v(cost))
    print('strict directed lower interval',res,'elapsed',time.time()-t0,flush=True)
    need(res>I('-0.821513'))
    return None

def upper_cert():
    """Thermal homogeneous electron gas, rs=2. See README for the variational argument.
    Builds on detochenko's Theorem B, #351723, Apache-2.0. New interval implementation
    with a Fourier deficit and sharper trace estimates, by @moussan with Codex.
    """
    from fractions import Fraction as Q
    from itertools import product
    from math import comb
    import json
    
    from mpmath import iv
    
    iv.dps = 110
    I = iv.mpf
    pi, sqrt, exp, log = iv.pi, iv.sqrt, iv.exp, iv.ln
    n = 3/(32*pi)
    T = (3*pi**2*n)**(I(2)/3)/2
    
    
    def check(condition):
        if not condition:
            raise ArithmeticError("certificate inequality failed")
    
    
    def v(q):
        return I(q.numerator)/q.denominator
    
    
    def p32(x):
        return x*sqrt(x)
    
    
    # Gaussian sums are dictionaries indexed by the EXACT rational exponent
    # of exp(-p |x|^2). Coefficients are intervals.
    def add(*fs):
        d = {}
        for f2 in fs:
            for p, a in f2.items():
                d[p] = d.get(p, 0)+a
        return d
    
    
    def mul(f1, f2):
        d = {}
        for p, a in f1.items():
            for q, b in f2.items():
                d[p+q] = d.get(p+q, 0)+a*b
        return d
    
    
    def scale(a, f2):
        return {p: a*b for p, b in f2.items()}
    
    
    def weight(p, m):
        x = pi/v(p)
        if m == -1:
            return 2*x
        if m == 0:
            return p32(x)
        check(m == 2)
        return p32(x)*3/(2*v(p))
    
    
    def integrate(f2, m=0):
        return sum(a*weight(p, m) for p, a in f2.items())
    
    
    # positive minus negative in momentum space, k^2 exponents
    def kernel(f2):
        return {1/(4*p): a/p32(4*pi*v(p)) for p, a in f2.items()}
    
    
    def density(f2):
        return sum(kernel(f2).values())
    
    
    def maximum(f2):
        a, b = sorted(f2)
        c, d = f2[a], -f2[b]
        check(a > 0 and c > d and d > 0)
        x = c*v(a)/(d*v(b))
        if x > 1:
            return c-d
        check(x < 1)
        return c*v(1-a/b)*x**v(a/(b-a))
    
    
    def moments(f2, last):
        a, b = sorted(f2)
        powers = [None]
        for m in range(1, last+1):
            powers.append(sum(comb(m, i)*f2[a]**(m-i)*f2[b]**i/
                              p32(4*pi*v((m-i)*a+i*b)) for i in range(m+1)))
        return powers
    
    
    def ideal(f2):
        a, b = sorted(f2)
        K = kernel(f2)
        kinetic = sum(3*c/(4*v(p)) for p,c in zip(f2,K.values()))
        y = -f2[b]/f2[a]
        flnf = log(f2[a])*sum(K.values()) - 2*v(a)*kinetic
        for j in range(1, 91):
            z = sum(c/p32(4*pi*v(p+j*(b-a))) for p,c in f2.items())
            check(z > 0)
            flnf -= z*y**j/j
        return kinetic + T*(flnf-sum(K.values())) - integrate(mul(K,K),-1)/2
    
    
    def shift(f2):
        return {(p,Q(0)): c for p,c in f2.items()}
    
    
    def chain(*factors, ends=False, gradient=False):
        """Cycle trace or diagonal kernel. Exponents (u,v) mean u|x|²+v|x-r|².
        gradient=True inserts x_0 dot x_1 into a centred trace."""
        m = len(factors)
        out = {}
        for links in product(KY, repeat=m+int(ends)):
            base = I(1)
            for p in links:
                base *= KY[p]
            for fields in product(*factors):
                M = [[Q(0)]*m for _ in range(m)]
                rhs = [Q(0)]*m
                a, c = base, Q(0)
                for i, (u,w) in enumerate(fields):
                    a *= factors[i][u,w]
                    M[i][i] += u+w
                    rhs[i] += w
                    c += w
                for i,p in enumerate(links):
                    j = (i+1) % m
                    if ends and i >= m-1:
                        k = (m-1 if i == m-1 else 0)
                        M[k][k] += p
                        rhs[k] += p
                        c += p
                    else:
                        M[i][i] += p
                        M[j][j] += p
                        M[i][j] -= p
                        M[j][i] -= p
                if gradient:
                    check(c == 0 and m >= 2)
                    rhs[int(gradient)] = Q(1)
                det = Q(1)
                for k in range(m):
                    pivot = M[k][k]
                    check(pivot > 0)
                    det *= pivot
                    for i in range(k+1, m):
                        z = M[i][k]/pivot
                        for j in range(k+1, m):
                            M[i][j] -= z*M[k][j]
                        rhs[i] -= z*rhs[k]
                    if not gradient:
                        c -= rhs[k]**2/pivot
                if gradient:
                    for k in reversed(range(m)):
                        rhs[k] = (rhs[k]-sum(M[k][j]*rhs[j] for j in range(k+1, m)))/M[k][k]
                    a *= 3*v(rhs[0])/2
                check(c >= 0)
                out[c] = out.get(c,0) + a*p32(pi**m/v(det))
        return out
    
    
    def trace(*fs, gradient=False):
        return chain(*(shift(z) for z in fs), gradient=gradient)[Q(0)]
    
    
    def tilted(f2):
        A = shift(f2)
        return chain(A,ends=True), chain(A,A,ends=True)
    
    
    # Subtract a certified kinetic saving, using a partial binomial series.
    def saving(L, lam):
        B = {}
        a, b = sorted(X)
        for m in range(1, 25):
            d = L**(m-1)*comb(2*m-2,m-1)/4**(m-1)
            for j in range(m+1):
                p = j*a+(m-j)*b
                B[p] = B.get(p,0)+d*comb(m,j)*X[a]**j*X[b]**(m-j)
        hhat = {1/(4*p): c*p32(pi/v(p)) for p,c in h.items()}
        HH = mul(hhat,hhat)
        norm = integrate(HH,2)/(2*pi)**3
        mass = corr = I(0)
        for p,a in B.items():
            for q,b in B.items():
                if q > p:
                    continue
                coeff = a*b*(1 if q == p else 2)/p32(4*pi*v(p+q))
                mass += coeff
                u = p*q/(p+q)
                corr += coeff*sum(c*weight(r+u,2) for r,c in HH.items())/(2*pi)**3
        check(mass*norm > corr and corr > 0)
        r = lam/(2*(1-lam))
        D = (1+r)*sqrt(mass*norm-corr)-r*sqrt(mass*norm)
        check(D > 0)
        return ny*D**2/8
    
    
    def improved_saving(L,lam,order=20):
        B={}
        a,b=sorted(X)
        for m in range(1,order+1):
            d=L**(m-1)*comb(2*m-2,m-1)/4**(m-1)
            for j in range(m+1):
                p=j*a+(m-j)*b
                B[p]=B.get(p,0)+d*comb(m,j)*X[a]**j*X[b]**(m-j)
        # Exact Gaussian Fourier autocorrelation of B. Positivity of B as
        # function of X and D_B>=0 follow from source binomial argument.
        m0=I(0);corr={}
        for p,a in B.items():
            for q,b in B.items():
                if q>p:continue
                cc=a*b*(1 if q==p else 2)/p32(4*pi*v(p+q))
                m0+=cc;u=p*q/(p+q)
                corr[u]=corr.get(u,0)+cc
        check(m0>0)
        # Fourier transform of x_i dh(|x|^2) is -iq_i times this Gaussian sum.
        def vector_hat(d):
            return {1/(4*p):a*p32(pi/v(p))/(2*v(p)) for p,a in d.items()}
        base=vector_hat(dh)
        # The exact Palm field divided by p is grad h times K_h(x,x)/ny.
        # Expand through d3, use operator remainder d4/(1-lam).
        part=vector_hat(mul(dh,add({Q(0):I(1)},scale(1/ny,add(d2,d3)))))
        norms=mul(base,base);cross=mul(base,part)
        d=integrate(mul(dh2,mul(d4,d4)),2)/(ny*(1-lam))**2
        check(d>0)
        # Common reusable moment H(u)=integral q² exp(-u q²)D_B(q)dq/(2π)^3.
        # Evaluate moment after factoring exact exponents; 110 decimal precision.
        # Formula m0 * W(0) - sum_c autocorr(c) W(c).
        # Group all terms to avoid repeated exponent construction and sqrt.
        # A larger B order is optional; order 16 already beats original.
        vc=[(v(q),c)for q,c in corr.items()]
        const=3*pi*sqrt(pi)/2
        def moment(f):
            norm=integrate(f,2)*m0
            cc=I(0)
            for p,a in f.items():
                vp=v(p)
                sumw=I(0)
                for vq,c in vc:
                    u=vp+vq
                    sumw+=c/(u*u*sqrt(u))
                cc+=a*sumw
            return (norm-const*cc)/(2*pi)**3
        N=moment(norms);C=moment(cross)
        check(N>0 and C>0)
        S=C/sqrt(N)-sqrt(m0*d)
        check(S>0)
        return ny*S*S/8
    
    
    def fourth_psi(A,B,C):
        # exact order4 cross difference. Terms A^4 and B^4 cancel.
        fields=[A,B,C]
        group={}
        for inds in product(range(3),repeat=4):
            if len(set(inds))==1 and inds[0] in [0,1]:continue
            # cyclic reorder + reflection and exchange A/B (same radial function).
            rev=inds[::-1]
            cycs=[tuple(v[(i+j)%4]for i in range(4))for v in (inds,rev)for j in range(4)]
            cycs += [tuple(1-i if i in [0,1] else i for i in row)for row in cycs[:]]
            key=min(cycs)
            group[key]=group.get(key,0)-(-1)**inds.count(2)
        s={}
        for inds,c in sorted(group.items()):
            if c:
                print('order4 chain',inds,c,flush=True)
                s=add(s,scale(I(c)/4,chain(*(fields[i]for i in inds))))
        return s
    
    
    def pair_integral(psi):
        """Evaluate both g-1 terms together using Taylor enclosures in t=r^2."""
        J = 8
        check(min(psi) > Q(1,25))
        check(sum(abs(z) for z in psi.values()) < 1)
        # jets store derivatives divided by factorial
        def jet(f2, t):
            z = [I(0)]*(J+1)
            for p,c in f2.items():
                u = -v(p)
                a = c*exp(u*t)
                z[0] += a
                for i in range(1,J+1):
                    a = a*u/i
                    z[i] += a
            return z
    
        def both(t):
            z = jet(psi,t)
            e = [exp(z[0])]
            for j in range(1,J+1):
                e.append(sum(i*z[i]*e[j-i] for i in range(1,j+1))/j)
            e[0] -= 1
            k = jet(KX2,t)
            d = [sum(k[i]*e[j-i] for i in range(j+1)) for j in range(J+1)]
            return [nx**2*e[j]-d[j] for j in range(J+1)], d
    
        def power_int(a,b,c,j,root):
            val = I(0)
            for i in range(j+1):
                def anti(t):
                    if root:
                        return 2*t**(i+1)*sqrt(t)/(2*i+3)
                    return t**(i+1)/(i+1)
                val += comb(j,i)*(-c)**(j-i)*(anti(b)-anti(a))
            return val
    
        val = I(0)
        a = I(0)
        for k in range(10):
            width = I(2)**(k-4)
            for _ in range(8):
                b = a+width
                c = (a+b)/2
                center, box = both(c), both(I([a.a,b.b]))
                for i, factor in enumerate([pi, pi*T]):
                    for j in range(J+1):
                        f2 = (box if j==J else center)[i][j]
                        val += factor*f2*power_int(a,b,c,j,i)
                a = b
        # t >= 511.5, |exp(psi)-1| <= 3 exp(-t/25), KX² <= nx².
        tail = 3*pi*nx**2*25*exp(-a/25)*(1+T*(a+25))
        return val+tail
    
    
    Y = {Q('2.2022')/2:I('.9801'), Q('4.0922')/2:I('-.4563')}
    X = {Q('2.3077')/2:I('1.0492'), Q('4.3520')/2:I('-.6916')}
    h = {Q('.10865'):I('.32216'), Q('.65188'):I('.28681')}
    ny = density(Y)
    nx = n-ny
    check(nx > 0)
    X = scale(nx/density(X), X)
    KY, KX = kernel(Y), kernel(X)
    KX2 = mul(KX,KX)
    h0 = sum(h.values())
    check(h0 < 1 and all(d > 0 and p > 0 for p,d in h.items()))
    fy = maximum(Y)
    check(fy < 1)
    hp = [{Q(0):I(1)}]
    for j in range(27):
        hp.append(mul(hp[-1],h))
    
    
    def H(m):
        return add(*(scale((-1)**(j+1)*comb(m,j),hp[j]) for j in range(1,m+1)))
    
    
    t1 = ny*integrate(h)
    t2, t3, t4 = (trace(*([h]*j)) for j in (2,3,4))
    lam = sqrt(sqrt(t4))
    check(0 < lam < 1)
    ell = t1+t2/2+t3/3+t4/(4*(1-lam))
    U = exp(ell)
    L = exp(t1+t2/2+t3/3+t4/4)
    r = U*maximum(X)
    check(r < I('.95'))
    A = shift(h)
    d2,d3 = tilted(h)
    d4 = chain(A,A,A,ends=True)
    low = add({Q(0):ny},d2,d3,d4)
    surplus = add(d2,d3,scale(1/(1-lam),d4))
    high = add({Q(0):ny},surplus)
    ep = {}
    for m in range(2,11):
        f = H(m)
        q1, q2 = ny*integrate(f), trace(f,f)
        check(q1 > 0 and q2 > 0)
        z = q1+q2/2
        if m <= 3:
            q3 = trace(f,f,f)
            if m == 2:
                lam2 = q3**(I(1)/3)
                check(0 < lam2 < 1)
            z += q3/3
        else:
            z += q2**2/(3*q1)
        ep[m] = exp(-z)
    print("inverse normalization",U,flush=True)
    
    V = ideal(Y)+ideal(X)
    my, mx = moments(Y,27), moments(X,105)
    V += T*(sum(my[m]/(m*(m-1)) for m in range(2,28))+my[2]*fy**26/27)
    V += T*(sum(mx[m]*U**m*ep[m]/(m*(m-1)) for m in range(3,10))+mx[10]*U**10*ep[10]/9)
    V += T*integrate(KX2)/2
    ent = ell-integrate(mul(h,low))
    ent += sum(integrate(mul(hp[j],low))/(j*(j-1)) for j in range(2,27))+integrate(mul(hp[27],low))/26
    V += T*nx*ent
    V += nx*(integrate(mul(add(hp[0],scale(-1,h)),surplus),-1)-ny*integrate(h,-1))
    
    dh = {p:-2*v(p)*a for p,a in h.items()}
    dh2 = mul(dh,dh)
    F1 = sum(integrate(mul(mul(dh2,hp[j]),high),2) for j in range(26))
    F1 += integrate(mul(mul(dh2,hp[26]),high),2)/(1-h0)
    F2 = trace(dh,dh,gradient=True)+2*trace(dh,dh,h,gradient=True)
    # Higher positive resolvent products in the tilted pair gradient subtraction.
    for i,j in [(0,2),(1,1),(0,3),(1,2),(1,3),(2,2)]:
        val=trace(*([dh]+[h]*j+[dh]+[h]*i),gradient=j+1)
        check(val>0)
        F2+=val*(2 if i!=j else 1)
    V += nx*(2*F1-F2)/8
    e2,e3 = tilted(H(2))
    upper2 = add({Q(0):ny},e2,scale(1/(1-lam2),e3))
    kappa = (sum(mx[m]*U**m for m in range(2,106))+mx[2]*U**2*r**104/(1-r))/4
    V += kappa*ep[2]*integrate(mul(dh2,upper2),2)/2
    gain = improved_saving(L,lam)
    print("kinetic saving per particle",gain/n,flush=True)
    V -= gain
    B = {(w,u):z for (u,w),z in A.items()}
    C = {(u,w):a*b for u,a in h.items() for w,b in h.items()}
    ov = {}
    for (u,w),z in C.items():
        p = u*w/(u+w)
        ov[p] = ov.get(p,0)+ny*z*p32(pi/v(u+w))
    psi = add(ov, scale(-1,chain(A,B)),scale(2,chain(A,C)),scale(-I(1)/2,chain(C,C)),
              scale(-2,chain(A,A,B)),scale(2+lam/(1-lam),chain(A,A,C)),
              scale(2,chain(A,B,C)),scale(-2,chain(A,C,C)),scale(I(1)/3,chain(C,C,C)))
    V += pair_integral(psi)
    diff=add(scale(lam/(1-lam),chain(A,A,C)),scale(-1,fourth_psi(A,B,C)),scale(-lam/(1-lam),chain(A,A,A,C)))
    newpsi=add(psi,scale(-1,diff))
    # newpsi>=negative absolute coefficient sum.
    neg=sum(abs(c) for c in newpsi.values())
    # integral of delta against nonnegative energy weight.
    # use r²=t and integrals dt: int exp(-p t)dt = 1/p,
    # int sqrt(t)exp(-p t)dt = sqrt(pi)/(2*p^1.5)
    I0=sum(a/v(p) for p,a in diff.items())*nx**2
    I1=mul(KX2,diff)
    cost=pi*exp(-neg)*(I0-sum(a/v(p) for p,a in I1.items())+T*sqrt(pi)/2*sum(a/p32(v(p)) for p,a in I1.items()))
    check(cost>0)
    print("order4 correction per electron",cost/n,"coeff abs sum",neg,flush=True)
    V-=cost
    print("bound per particle",V/n)
    z = I('0.978')
    series = sum((-1)**(j+1)*z**j/(j**2*sqrt(j)) for j in range(1,202))
    lo = T*log(z) - 2*T/n*p32(T/(2*pi))*series - I('0.45')
    check(lo > I('-0.980662'))
    claim = '-0.694402'
    check(V/n < I(claim))
    return None

if __name__ == '__main__':
    lower_cert()
    upper_cert()
    try:
        import resource
        print("peak RSS KiB (Linux)",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except ImportError:
        pass
    print(json.dumps({"interval":["-0.821513","-0.694402"]}))
