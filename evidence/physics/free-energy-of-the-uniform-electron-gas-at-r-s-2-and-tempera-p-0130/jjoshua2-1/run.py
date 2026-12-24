"""Rational certificate for r_s=2, theta=1 spin-unpolarized UEG free energy.
No floating-point calculations in the certificate, only integer/Fraction.
"""
import json
from fractions import Fraction as Q
from math import isqrt, comb

class I:
    def __init__(self, l, h=None):
        self.l, self.h = Q(l), Q(l if h is None else h)
        assert self.l <= self.h
    def __add__(self, b):
        b = cast(b)
        return I(self.l+b.l, self.h+b.h)
    __radd__ = __add__
    def __neg__(self):
        return I(-self.h,-self.l)
    def __sub__(self, b): return self + (-cast(b))
    def __rsub__(self,b): return cast(b)+(-self)
    def __mul__(self,b):
        b=cast(b)
        opts=(self.l*b.l,self.l*b.h,self.h*b.l,self.h*b.h)
        return I(min(opts),max(opts))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=cast(b)
        assert b.l*b.h>0
        return self*I(1/b.h,1/b.l)
    def __rtruediv__(self,b): return cast(b)/self

def cast(a): return a if isinstance(a,I) else I(a)
def sqrt(a):
    a=cast(a)
    assert a.l >= 0
    D=10**38
    def lower(q):
        return Q(isqrt(q.numerator*D*D//q.denominator),D)
    return I(lower(a.l),lower(a.h)+Q(1,D))

def atan_inv(n,terms):
    # alternating series, next sign sets bound
    s=sum(((-1)**i*Q(1,(2*i+1)*n**(2*i+1)) for i in range(terms)), Q())
    t=s+(-1)**terms*Q(1,(2*terms+1)*n**(2*terms+1))
    return I(min(s,t),max(s,t))

PI=16*atan_inv(5,32)-4*atan_inv(239,12)
SQPI=sqrt(PI)
KF=I(Q("0.9595791463387565033124101631233477"),Q("0.9595791463387565033124101631233478"))
assert 32*KF.l**3 <= 9*PI.l and 32*KF.h**3 >= 9*PI.h
TF=KF*KF/2

def log_pos(z,terms=12):
    # log z=2*atanh((z-1)/(z+1)); bound omitted geometric series
    t=(z-1)/(z+1); u=abs(t)
    s=2*sum((t**(2*i+1)/Q(2*i+1) for i in range(terms)), Q())
    err=2*u**(2*terms+1)/(Q(2*terms+1)*(1-u*u))
    return I(s-err,s+err)

N=36
def coeffs(z):
    a=z/(1+z)
    # polynomial L_z(y)=sum_{j=0}^{N} a^(j+1)y(1-y)^j
    coeff=[Q() for _ in range(N+2)]
    for j in range(N+1):
        for k in range(j+1):
            coeff[k+1]+=a**(j+1)*(-1)**k*comb(j,k)
    return coeff, a**(N+2)/(1-a)

def moment(z,p):
    c,tail=coeffs(z)
    def g(m):
        if p==2: return SQPI/(4*m*sqrt(m))
        assert p==4
        return 3*SQPI/(8*m*m*sqrt(m))
    s=I(0)
    for m in range(1,len(c)):
        s+=c[m]*g(m)
    return I(s.l,(s+tail*g(1)).h)

# Density fixes int x^2 occupation(x) dx=1/3. Monotonic in z.
ZL=Q("0.9787678")
ZH=Q("0.9787680")
ml=moment(ZL,2)
mh=moment(ZH,2)
assert ml.h < Q(1,3) < mh.l
# Ideal gas free energy per electron/T_F=log(z)-2 int x^4 occupancy dx.
ideal=TF*I((log_pos(ZL)-2*moment(ZH,4)).l,(log_pos(ZH)-2*moment(ZL,4)).h)

# For the actual density-fixed z, occupation >= L_ZL(exp(-x^2)).
# Gaussian pair kernel integral yields exchange magnitude in Ha:
# 3 k_F/8 sum_{m,n} c_m c_n / ((m+n) sqrt(mn)).
c,_=coeffs(ZL)
s=I(0)
for m in range(1,len(c)):
    for n in range(1,len(c)):
        s+=c[m]*c[n]/((m+n)*sqrt(m*n))
assert s.l>0
xm=3*KF*s/8
upper=(ideal-xm).h
# Coulomb energy lower bound of -0.9/r_s per electron is given in the
# challenge, and is independent of temperature; combine it with f0.
lower=ideal.l-Q(9,20)

# Round outward to modest rational endpoints.
D=10**7
lo=Q((lower*D).__floor__(),D)
hi=Q((upper*D).__ceil__(),D)
assert lo >= Q("-0.9807")
assert hi < Q("-0.5306")
print(json.dumps({"interval":[str(lo),str(hi)]}))
