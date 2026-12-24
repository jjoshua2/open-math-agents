"""Hubbard model on the periodic 8x8 lattice, t = 1, U = 8, 28 + 28 electrons: rigorous upper bound on the ground-state energy per site.

The trial state is two copies of one state of a four-row strip (8x4 sites, a ring in x, 28 electrons, total spin zero), joined at
both seams by one layer of two-by-two gates. The strip state is a matrix-product state with full spin symmetry and a mirror
symmetry. It is not stored: `search` grows it from a small stored state, as the ground state of an effective strip Hamiltonian.
Nothing in the search is trusted. `Proof` and `seam_energy` evaluate the energy of whatever state the search returns, with a bound on
every rounding error. README.md has the argument."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np, math, time, sys, json, base64, zlib
from functools import lru_cache
from fractions import Fraction
START=time.time()
def say(*a): print(f'[{time.time()-START:6.1f} s]',*a,file=sys.stderr,flush=True)
UPPER='-0.7131'          # the claim
PLAN=((200,60,3),(400,120,3),(800,200,2),(1500,500,1),(2400,800,1),(2900,300,1),(3000,200,2))      # sizes of the search: multiplets kept on a bond, multiplets added before each cut, sweeps
W=8; ELECTRONS=28          # ring length; electrons of a strip of four rows

# ============================================ SPINS AND OPERATORS (trusted) ============================================
# Spins are doubled throughout. The sites of a strip are ordered k = W*row + x. A bond between k-1 and k carries sectors r = (N,J), the number of electrons and
# the spin of the sites before it, and D[r] multiplets of J+1 states in each. A site is empty, has one electron, or two: s = 0, 1, 2, with spin
JS=(0,1,0)
ms=lambda j: range(-j,j+1,2)
@lru_cache(None)
def cg(a,ma,b,mb,c,mc):
    """Clebsch-Gordan coefficient <a ma, b mb | c mc>: its square is computed exactly, then rounded twice"""
    if ma+mb!=mc or not abs(a-b)<=c<=a+b or (a+b+c)%2 or abs(ma)>a or abs(mb)>b or abs(mc)>c: return 0.
    f=lambda x: math.factorial(x//2); s=Fraction(0)
    for k in range(0,a+b-c+1,2):
        d=[k,a+b-c-k,a-ma-k,b+mb-k,c-b+ma+k,c-a-mb+k]
        if min(d)>=0: s+=Fraction((-1)**(k//2),math.prod(map(f,d)))
    p=Fraction((c+1)*f(a+b-c)*f(a-b+c)*f(-a+b+c)*f(a+ma)*f(a-ma)*f(b+mb)*f(b-mb)*f(c+mc)*f(c-mc),f(a+b+c+2)); return math.copysign(math.sqrt(p*s*s),s)
def nu(a,b): return math.sqrt(math.sqrt((a+1)*(b+1)))
def tau(k,mu,a,ma,b,mb):
    """<a ma| T_mu |b mb> for the tensor operator T of rank k with sum of all squares one"""
    return cg(b,mb,k,mu,a,ma)/math.sqrt(a+1)
OPS=[(0,0,0),(1,1,0),(2,2,0),(1,1,2),(1,0,1),(2,1,1),(0,1,1),(1,2,1),(2,0,0),(0,2,0)]      # all operators of a site: (s of the bra, s of the ket, rank), elements tau
WERR=1e-13          # allowance for the error of every recoupling weight
@lru_cache(None)
def recouple(k1,s1,s2,k2,K,a1,a2,b1,b2):
    """An operator X of rank k1 has the reduced block x between bond spins a1, a2: X_mu = x nu(a1,a2) tau. This is the weight w in the reduced block
    w A[a1,b1]^T x A[a2,b2] of the product of X with the site operator (s1,s2,k2), coupled to rank K, between the next bond spins b1, b2"""
    if not (abs(k1-k2)<=K<=k1+k2 and (k1+k2+K)%2==0 and abs(a1-a2)<=k1<=a1+a2 and abs(b1-b2)<=K<=b1+b2): return 0.
    t=[]
    for M in ms(K):
        for mb2 in ms(b2):
            mb1=mb2+M; x0=tau(K,M,b1,mb1,b2,mb2)
            if x0==0: continue
            for mu1 in ms(k1):
                c0=cg(k1,mu1,k2,M-mu1,K,M)
                if c0==0: continue
                for m2 in ms(JS[s2]):
                    ma2=mb2-m2; ma1=ma2+mu1; m1=mb1-ma1
                    if abs(ma2)>a2 or abs(ma1)>a1 or abs(m1)>JS[s1]: continue
                    t.append(x0*c0*tau(k1,mu1,a1,ma1,a2,ma2)*nu(a1,a2)*tau(k2,M-mu1,JS[s1],m1,JS[s2],m2)*cg(a1,ma1,JS[s1],m1,b1,mb1)*cg(a2,ma2,JS[s2],m2,b2,mb2))
    assert math.fsum(map(abs,t))/nu(b1,b2)*40*2.0**-53<WERR/8; return math.fsum(t)/nu(b1,b2)      # each term has less than 40 roundings
def weight(t0,a,t1,s1,s2,j):
    """the same between channels t = (charge, rank); a: number in OPS, or -1 for the identity with the Jordan-Wigner sign; j = spins (a1,a2,b1,b2)"""
    if a<0: return recouple(t0[1],s1,s2,0,t0[1],*j)*math.sqrt(JS[s1]+1)*(-1)**(t0[0]*s1) if s1==s2 and t0==t1 else 0.
    o=OPS[a]; return recouple(t0[1],s1,s2,o[2],t1[1],*j) if o[0]==s1 and o[1]==s2 else 0.
# Site basis: empty, up, down, c+_up c+_down |empty>. C: creation of an electron with the Jordan-Wigner sign, D: annihilation, scaled so that
# the scalar product (C D)^0 = - sum over spin of c+_i c_j for i before j. Hopping is this plus its conjugate.
IDX={0:[(0,0)],1:[(1,1),(2,-1)],2:[(3,0)]}; PAR=np.array([0,1,1,0]); CT=(1,1)
def matrices(a):
    """components of a site operator, [component, bra, ket]"""
    s1,s2,k=OPS[a]; T=np.zeros((k+1,4,4))
    for i,m in IDX[s1]:
        for j,n in IDX[s2]:
            for z,mu in enumerate(ms(k)): T[z,i,j]=tau(k,mu,JS[s1],m,JS[s2],n)
    return T
AN=[np.array([[0,1,0,0],[0,0,0,0],[0,0,0,1],[0,0,0,0]],float),np.array([[0,0,1,0],[0,0,0,-1],[0,0,0,0],[0,0,0,0]],float)]; PJ=np.diag([1.,-1,-1,1])
C4=C5=math.sqrt(2); D6=D7=-2.
COMP={a:matrices(a) for a in range(10)}; COMP['C']=C4*COMP[4]+C5*COMP[5]; COMP['D']=D6*COMP[6]+D7*COMP[7]
def grp(A,i):
    g={}
    for q in A: g.setdefault(q[i],[]).append(q[1-i])
    return g

# ============================================ SEARCH (not trusted, single precision) ============================================
# The Hamiltonian of a strip is h + h^T. h holds the strings of site operators whose first charge is positive (and half of the neutral ones), written as a
# matrix-product operator with channels t = (charge, rank). Only the two lower rows are stored; the upper two are their mirror image k -> 31-k.
F=np.float32; O0=(0,0)
nxt=lambda l: [(l[0],l[1]),(l[0]+1,l[1]+1),(l[0]+1,l[1]-1),(l[0]+2,l[1])] if l[1]>0 else [(l[0],0),(l[0]+1,1),(l[0]+2,0)]
prv=lambda r: [(r[0],r[1]),(r[0]-1,r[1]+1),(r[0]-1,r[1]-1),(r[0]-2,r[1])] if r[1]>0 else [(r[0],0),(r[0]-1,1),(r[0]-2,0)]
class Site:
    """op[t0][t1] = [(a,matrix)], or (-1,None) where channels p0 of t0 go on as channels p1 of t1; st[t1] = [(a,row)]: strings that start here; en[t0] = [(a,column)]:
    strings that end here; e: energies of the three multiplets"""
    def __init__(S): S.op={}; S.st={}; S.en={}; S.e=[0.,0.,0.]; S.p0=S.p1=slice(None); S.cut=False; S.memo={}
    def _get(S,key,items,t0,t1,s1,s2,j):
        if key not in S.memo:
            x=None
            for a,M in items:
                f=weight(t0,a,t1,s1,s2,j)
                if abs(f)>1e-12: x=(f if M is None else f*M)+(0 if x is None else x)
            S.memo[key]=x if x is None else np.asarray(x,F)
        return S.memo[key]
    def w(S,t0,t1,s1,s2,j): return S._get((t0,t1,s1,s2,j),S.op[t0][t1],t0,t1,s1,s2,j)
    def wst(S,t1,s1,s2,j): return S._get((None,t1,s1,s2,j),S.st[t1],O0,t1,s1,s2,j)
    def wen(S,t0,s1,s2,j): return S._get((t0,None,s1,s2,j),S.en[t0],t0,O0,s1,s2,j)
class Env:
    """X[t][(b1,b)]: blocks of h, left (m1,channels,m), right (channels,m,m1); Y the same for h^T when bra and ket differ; H[b] the scalar part"""
    def __init__(S): S.X={}; S.H={}; S.Y=S.X
def add(d,k,x):
    if k in d: d[k]+=x
    else: d[k]=x
def left_x(S,X,A,Ab):
    ga,gb=grp(A,1),grp(Ab,0); by={}; N={}; Z={}
    for t0,E in X.items():
        if t0 in S.op or t0 in S.en:
            for l1,l in E:
                if l1 in gb: by.setdefault(l,[]).append((t0,l1))
    for r,ls in ga.items():
        acc={}; end={}
        for l in ls:
            a=A[l,r]; s2=r[0]-l[0]
            for t0,l1 in by.get(l,()):
                m=X[t0][l1,l]; Y=None
                for r1 in gb[l1]:
                    s1=r1[0]-l1[0]; j=(l1[1],l[1],r1[1],r[1]); todo=[(t1,w) for t1 in S.op.get(t0,()) if r1[0]-r[0]==t1[0] for w in (S.w(t0,t1,s1,s2,j),) if w is not None]; e=S.wen(t0,s1,s2,j) if t0 in S.en and r1==r else None
                    if not todo and e is None: continue
                    if Y is None: Y=(m.reshape(-1,m.shape[2])@a).reshape(m.shape[0],m.shape[1],-1)
                    for t1,w in todo: add(acc,(t1,l1,r1),Y[:,S.p0]*w if w.ndim==0 else np.matmul(w.T,Y))
                    if e is not None: add(end,l1,np.tensordot(e,Y,([0],[1])))
        for (t1,l1,r1),z in acc.items():
            b=Ab[l1,r1]; y=(b.T@z.reshape(len(z),-1)).reshape(b.shape[1],z.shape[1],-1); d=N.setdefault(t1,{})
            if S.cut:      # room for the new channel at the end
                if (r1,r) not in d: d[r1,r]=np.zeros((y.shape[0],y.shape[1]+1,y.shape[2]),F)
                d[r1,r][:,:-1]+=y
            else: add(d,(r1,r),y)
        for l1,z in end.items(): add(Z,r,Ab[l1,r].T@z)
    for t1 in S.st:
        for (l,r),a in A.items():
            for r1 in gb.get(l,()):
                if r1[0]-r[0]!=t1[0]: continue
                w=S.wst(t1,r1[0]-l[0],r[0]-l[0],(l[1],l[1],r1[1],r[1]))
                if w is None: continue
                y=Ab[l,r1].T@a; d=N.setdefault(t1,{})
                if (r1,r) not in d: d[r1,r]=np.zeros((y.shape[0],len(w),y.shape[1]),F)
                for c in np.nonzero(w)[0]: d[r1,r][:,c]+=w[c]*y
    return N,Z
def right_x(S,X,B,Bb):
    ga,gb=grp(B,0),grp(Bb,1); by={}; N={}; Z={}; src={}
    for t0 in S.op:
        for t1 in S.op[t0]: src.setdefault(t1,[]).append(t0)
    for t1,E in X.items():
        if t1 in src or t1 in S.st:
            for r1,r in E:
                if r1 in gb: by.setdefault(r,[]).append((t1,r1))
    for l,rs in ga.items():
        for r in rs:
            acc={}; s2=r[0]-l[0]
            for t1,r1 in by.get(r,()):
                m=X[t1][r1,r]
                for l1 in gb[r1]:
                    s1=r1[0]-l1[0]; j=(l1[1],l[1],r1[1],r[1]); b=Bb[l1,r1]; todo=[(t0,w) for t0 in src.get(t1,()) if l1[0]-l[0]==t0[0] for w in (S.w(t0,t1,s1,s2,j),) if w is not None]; e=S.wst(t1,s1,s2,j) if t1 in S.st and l1==l else None
                    if not todo and e is None: continue
                    Y=(m.reshape(-1,m.shape[2])@b.T).reshape(m.shape[0],m.shape[1],-1)
                    for t0,w in todo: add(acc,(t0,l1),Y[S.p1]*w if w.ndim==0 else np.tensordot(w,Y,([1],[0])))
                    if e is not None: add(Z,l,B[l,r]@np.tensordot(e,Y,([0],[0])))
            for (t0,l1),z in acc.items():
                y=np.matmul(B[l,r],z); d=N.setdefault(t0,{})
                if S.cut:      # room for the channel that ends here
                    if (l1,l) not in d: d[l1,l]=np.zeros((y.shape[0]+1,)+y.shape[1:],F)
                    d[l1,l][S.p0]+=y
                else: add(d,(l1,l),y)
    for t0 in S.en:
        for (l,r),a in B.items():
            for l1 in gb.get(r,()):
                if l1[0]-l[0]!=t0[0]: continue
                w=S.wen(t0,r[0]-l1[0],r[0]-l[0],(l1[1],l[1],r[1],r[1]))
                if w is None: continue
                y=a@Bb[l1,r].T; d=N.setdefault(t0,{})
                if (l1,l) not in d: d[l1,l]=np.zeros((len(w),)+y.shape,F)
                for c in np.nonzero(w)[0]: d[l1,l][c]+=w[c]*y
    return N,Z
def left_env(S,L,A,Ab=None):
    N=Env()
    if Ab is None:
        N.X,Z=left_x(S,L.X,A,A); N.Y=N.X; N.H={r:z+z.T for r,z in Z.items()}
        for (l,r),a in A.items():
            x=L.H[l]@a if l in L.H else 0.; e=S.e[r[0]-l[0]]
            if e: x=x+F(e)*a
            if not np.isscalar(x): add(N.H,r,a.T@x)
        return N
    N.X,Z1=left_x(S,L.X,A,Ab); N.Y,Z2=left_x(S,L.X,Ab,A)
    for r,z in Z1.items(): add(N.H,r,z)
    for r,z in Z2.items(): add(N.H,r,z.T.copy())
    for (l,r),a in A.items():
        if (l,r) in Ab and l in L.H: add(N.H,r,Ab[l,r].T@(L.H[l]@a))
    return N
def right_env(S,R,B,Bb=None):
    N=Env()          # scalar part as (ket, bra)
    if Bb is None:
        N.X,Z=right_x(S,R.X,B,B); N.Y=N.X; N.H={l:z+z.T for l,z in Z.items()}
        for (l,r),b in B.items():
            x=b@R.H[r] if r in R.H else 0.; e=S.e[r[0]-l[0]]
            if e: x=x+F(e)*b
            if not np.isscalar(x): add(N.H,l,x@b.T)
        return N
    N.X,Z1=right_x(S,R.X,B,Bb); N.Y,Z2=right_x(S,R.X,Bb,B)
    for l,z in Z1.items(): add(N.H,l,z)
    for l,z in Z2.items(): add(N.H,l,z.T.copy())
    for (l,r),b in B.items():
        if (l,r) in Bb and r in R.H: add(N.H,l,b@R.H[r]@Bb[l,r].T)
    return N
class Heff:
    """effective Hamiltonian of one site between L and R, on the ket blocks kk. kb: bra blocks, if they differ; side: the end where the bra bond differs"""
    def __init__(S,Q,L,R,kk,kb=None,side=None):
        S.L,S.R,S.side,S.e=L,R,side,Q.e; kk=list(kk); S.kb=kb=set(kk if kb is None else kb); S.fw=S.plan(Q,L.X,R.X,kk,kb,False); S.bw=S.plan(Q,L.Y,R.Y,kb,kk,True,None if side or kb!=set(kk) else S.fw)
    def plan(S,Q,LX,RX,low,high,back,same=None):
        """h leads from block (l,r) of low to (l1,r1) of high. For every (l1,r): X_left(l1,l) T(l,r), weights, X_right(r1,r); h^T is the transpose"""
        if same is None:
            jobs={}; ends=[]; starts=[]; lo,hi=grp(low,0),grp(high,0); P0={}; P1={}
            for t0,E in LX.items():
                for l1,l in E:
                    if l not in lo or l1 not in hi: continue
                    for r in lo[l]:
                        for r1 in hi[l1]:
                            j=(l1[1],l[1],r1[1],r[1]); s1,s2=r1[0]-l1[0],r[0]-l[0]
                            for t1 in Q.op.get(t0,()):
                                if r1[0]-r[0]!=t1[0] or (r1,r) not in RX.get(t1,()): continue
                                w=Q.w(t0,t1,s1,s2,j)
                                if w is None: continue
                                a,b=(t0,l1,l),(t1,r1,r); jobs.setdefault((l1,r),[]).append((a,b,w))
                                if a not in P0: P0[a]=np.ascontiguousarray(E[l1,l][:,Q.p0])
                                if b not in P1: P1[b]=np.ascontiguousarray(RX[t1][r1,r][Q.p1])
                            if t0 in Q.en and r1==r and S.side!='R':
                                w=Q.wen(t0,s1,s2,j)
                                if w is not None: ends.append((l1,l,r,np.tensordot(E[l1,l],w,([1],[0]))))
            if S.side!='L':
                for t1 in Q.st:
                    for l,r in low:
                        for r1 in hi.get(l,()):
                            if (r1,r) not in RX.get(t1,()): continue
                            w=Q.wst(t1,r1[0]-l[0],r[0]-l[0],(l[1],l[1],r1[1],r[1]))
                            if w is not None: starts.append((l,r1,r,np.tensordot(w,RX[t1][r1,r],([0],[0]))))
        else: jobs,ends,starts,P0,P1=same; jobs={k:[x for g in v for x in g[1]] for k,v in jobs.items()}
        out={}      # grouped by the matrix that multiplies last
        for k,v in jobs.items(): g={}; [g.setdefault(x[0 if back else 1],[]).append(x) for x in v]; out[k]=list(g.items())
        return out,ends,starts,P0,P1
    def apply(S,T,n=200):
        O={}; jobs,ends,starts,P0,P1=S.fw
        def slot(q,shape):
            if q not in O: O[q]=np.zeros(shape,F)
            return O[q]
        for (l1,r),groups in jobs.items():
            use=sorted({x[0] for _,g in groups for x in g}); m1=P0[use[0]].shape[0]; tgt=[(slot((l1,b[1]),(m1,P1[b].shape[2])),P1[b].reshape(-1,P1[b].shape[2]),g) for b,g in groups]; src=[(a,P0[a],T[a[2],r]) for a in use]; mr=src[0][2].shape[1]
            for i in range(0,m1,n):          # in slices, to keep the intermediate results in the cache
                Y={a:X[i:i+n].reshape(-1,X.shape[2])@t for a,X,t in src}; k=min(n,m1-i)
                for o,X,g in tgt:
                    Z=None
                    for a,_,w in g:
                        y=Y[a]*w if w.ndim==0 else np.matmul(w.T,Y[a].reshape(k,-1,mr))
                        if Z is None: Z=y
                        else: Z+=y
                    o[i:i+n]+=Z.reshape(k,-1)@X
        for l1,l,r,m in ends: add(O,(l1,r),m@T[l,r])
        for l,r1,r,m in starts: add(O,(l,r1),T[l,r]@m)
        jobs,ends,starts,P0,P1=S.bw
        for (l1,r),groups in jobs.items():
            use=sorted({x[1] for _,g in groups for x in g}); src=[(b,P1[b].reshape(-1,P1[b].shape[2]).T,T[l1,b[1]]) for b in use]; m1=len(src[0][2]); mr=P1[use[0]].shape[1]; tgt=[(slot((a[2],r),(P0[a].shape[2],mr)),P0[a],g) for a,g in groups]
            for i in range(0,m1,n):
                Y={b:t[i:i+n]@X for b,X,t in src}; k=min(n,m1-i)
                for o,X,g in tgt:
                    Z=None
                    for _,b,w in g:
                        y=Y[b]*w if w.ndim==0 else np.matmul(w,Y[b].reshape(k,-1,mr))
                        if Z is None: Z=y
                        else: Z+=y
                    o+=X[i:i+n].reshape(-1,X.shape[2]).T@Z.reshape(-1,mr)
        for l1,l,r,m in ends: add(O,(l,r),m.T@T[l1,r])
        for l,r1,r,m in starts: add(O,(l,r),T[l,r1]@m.T)
        for (l,r),t in T.items():
            if (l,r) not in S.kb: continue
            if S.side!='R' and l in S.L.H: add(O,(l,r),S.L.H[l]@t)
            if S.side!='L' and r in S.R.H: add(O,(l,r),t@S.R.H[r])
            e=S.e[r[0]-l[0]]
            if e and S.side is None: add(O,(l,r),F(e)*t)
        return O
def vdot(a,b): return float(sum(np.vdot(a[k],b[k]).astype(float) for k in a if k in b))
def lanczos(f,x,k,gaps=None,key=None):
    """Lowest vector of f in the space of x, f x, ... with k vectors. For k = 1: a step along the residual that saves the second product, for the level spacing found
    earlier on this site, times a factor `mu` that is corrected from site to site with the energy the last step has reached"""
    n=math.sqrt(vdot(x,x)); V=[{q:m/F(n) for q,m in x.items()}]; T=np.zeros((k,k))
    for i in range(k):
        w=f(V[i])
        for q in V[i]:
            if q not in w: w[q]=np.zeros_like(V[i][q])
        T[i,i]=vdot(V[i],w)
        if i==0 and gaps is not None and 'last' in gaps: e0,b,g0,g=gaps.pop('last'); gaps['mu']=min(max((2*g+(T[0,0]-e0)*(g/b)**2)/g0,1.),1.5)
        if i==k-1 and k>1: break
        for _ in (0,1):
            for v in V:
                c=F(vdot(v,w))
                for q in w: w[q]-=c*v[q] if q in v else 0
        b=math.sqrt(vdot(w,w))
        if b<1e-6: k=i+1; break
        V.append({q:m/F(b) for q,m in w.items()})
        if k==1: g=gaps[key]*gaps.get('mu',1.); gaps['last']=(T[0,0],b,gaps[key],g); T=np.array([[T[0,0],b],[b,T[0,0]+g]]); k=2; break
        T[i,i+1]=T[i+1,i]=b
    else: k=len(V)
    if gaps is not None and k>1 and 'last' not in gaps: gaps[key]=T[1,1]-T[0,0]
    e,c=np.linalg.eigh(T[:k,:k]); c=c[:,0]; return float(e[0]),{q:sum(F(x)*v[q] for x,v in zip(c,V)) for q in V[0]}
def strip_hamiltonian(strings,cut):
    """sites 0..2W-1 of h: `strings` {((site,a,rank),...): coefficient} is everything that touches row zero; a string that reaches row one ends there with an
    annihilator. Singular values below `cut` are dropped. Rows one and two have the plain hopping and repulsion."""
    Q=[Site() for _ in range(2*W)]; first=[{} for _ in range(W)]
    for key,c in strings.items():
        if len(key)==1: s,a,_=key[0]; Q[s].e[a]+=c/math.sqrt(JS[a]+1); continue
        q=0
        for s,a,_ in key:
            q+=OPS[a][0]-OPS[a][1]
            if q: break
        if key[-1][0]>=W: q=OPS[key[-1][1]][1]-OPS[key[-1][1]][0]
        if q>=0: first[key[0][0]][key]=c if q>0 else c/2
    V={}
    for k in range(W):
        op={}; st={}; en={}; rows={}
        for t0,(R,v) in V.items():
            for r,i in R.items():
                if r[0][0]==k:
                    _,a,K2=r[0]
                    if len(r)==1: en.setdefault(t0,{}).setdefault(a,0); en[t0][a]=en[t0][a]+v[:,i]
                    else: rows.setdefault((t0[0]+OPS[a][0]-OPS[a][1],K2),{}).setdefault(('op',t0,a),{})[r[1:]]=v[:,i]
                else: rows.setdefault(t0,{}).setdefault(('pass',t0,-1),{})[r]=v[:,i]
        for key,c in first[k].items(): _,a,K=key[0]; rows.setdefault((OPS[a][0]-OPS[a][1],K),{}).setdefault(('start',None,a),{})[key[1:]]=np.array([c])
        V={}
        for t1,bl in rows.items():
            cols={r:i for i,r in enumerate(sorted({r for d in bl.values() for r in d}))}; off={}; m=0
            for b,d in bl.items(): x=len(next(iter(d.values()))); off[b]=(m,m+x); m+=x
            M=np.zeros((m,len(cols)))
            for b,d in bl.items():
                for r,x in d.items(): M[off[b][0]:off[b][1],cols[r]]=x
            if k==W-1: u=np.stack([M[:,cols[((W+x,6,0),)]]/D6 for x in range(W)],1)      # one channel for every site of row one
            else:
                u,s,v=np.linalg.svd(M,full_matrices=False); nk=int(np.sum(s>max(cut,1e-12*s[0])))
                if nk==0: continue
                V[t1]=(cols,s[:nk,None]*v[:nk]); u=u[:,:nk]
            for (kind,t0,a),(x,y) in off.items():
                if kind=='start': st.setdefault(t1,[]).append((a,u[x]))
                else: op.setdefault(t0,{}).setdefault(t1,[]).append((a,u[x:y]))
        Q[k].op=op; Q[k].st=st; Q[k].en={t0:list(d.items()) for t0,d in en.items()}
    unit=lambda i: np.eye(W)[i]
    for x in range(W):          # channel i: a creator on the i-th of the last W sites
        S=Q[W+x]; S.cut=True; S.p0=slice(1,None); S.p1=slice(0,W-1); S.op={CT:{CT:[(-1,None)]}}; S.e=[0.,0.,8.]; c=unit(0)+(unit(W-1) if x else 0)+(unit(1) if x==W-1 and W>2 else 0)
        S.en={CT:[(6,D6*c),(7,D7*c)]}; S.st={CT:[(4,C4*unit(W-1)),(5,C5*unit(W-1))]}
    return Q
@lru_cache(None)
def mirror_sign(J1,J):
    """factor between the reduced blocks of the annihilator on the mirror image and those of the creator, without (-1)^N"""
    eta=lambda j,m: (-1)**((j-m)//2)/math.sqrt(j+1)
    return nu(J1,J)**2*sum(eta(J1,M+s)*eta(J,M)*tau(1,s,J1,M+s,J,M)*tau(1,s,J,-M,J1,-M-s) for s in (1,-1) for M in ms(J) if abs(M+s)<=J1)
def polish(x):
    """nearly orthonormal columns made orthonormal"""
    for _ in (0,1,2): g=x.T@x; x=x@(1.5*np.eye(len(g),dtype=F)-.5*g)
    return x
class Half:
    """A: left-orthonormal tensors of the sites 0..2W-1; C: matrices on the middle bond, C[r] joins sector r with the mirror image of sector bar(r)"""
    def __init__(S,Q,N): S.Q=Q; S.n=2*W; S.N=N; S.rng=np.random.default_rng(5); S.gaps={}
    bar=lambda S,r: (S.N-r[0],r[1])
    def start(S,A,C):
        S.A=[{q:np.ascontiguousarray(v,F) for q,v in a.items()} for a in A]; S.C={r:np.ascontiguousarray(c,F) for r,c in C.items()}; S.L=[Env()]
        for k in range(S.n): S.L.append(left_env(S.Q[k],S.L[k],S.A[k]))
    def mirror(S,L):
        """right environment of the middle bond"""
        def m(E): return {(S.bar(r),S.bar(r1)): np.ascontiguousarray(x[:,::-1].transpose(1,0,2))*F((-1)**S.bar(r1)[0]*mirror_sign(r[1],r1[1])) for (r1,r),x in E.items()}
        R=Env(); R.X={CT:m(L.Y.get(CT,{}))}; R.Y=R.X if L.Y is L.X else {CT:m(L.X.get(CT,{}))}; R.H={S.bar(r):h.T for r,h in L.H.items()}; return R
    def middle(S,kry):
        """lowest matrices C for the present bases"""
        L=S.L[S.n]; R=S.mirror(L); X,Y=L.X[CT],R.X[CT]
        def f(C):
            O={}
            for (r1,r),x in X.items():
                if r in C and (r1,r) in Y:
                    y=Y[r1,r]; add(O,r1,(x.reshape(-1,x.shape[2])@C[r]).reshape(len(x),-1)@y.reshape(-1,y.shape[2]))
                    if r1 in C: add(O,r,x.reshape(-1,x.shape[2]).T@(C[r1]@y.reshape(-1,y.shape[2]).T).reshape(len(x)*x.shape[1],-1))
            for r,c in C.items():
                if r in L.H: add(O,r,L.H[r]@c)
                if r in R.H: add(O,r,c@R.H[r])
            return O
        d=S.dims(S.n)
        for r in d:
            if S.bar(r) in d and r not in S.C: S.C[r]=np.zeros((d[r],d[S.bar(r)]),F)
        e,C=lanczos(f,S.C,kry); s=1. if sum(float(np.vdot(C[r],C[S.bar(r)].T)) for r in C)>0 else -1.
        C={r:(c+F(s)*C[S.bar(r)].T)/2 for r,c in C.items()}; x=F(1/math.sqrt(vdot(C,C))); S.C={r:c*x for r,c in C.items()}; return e
    def dims(S,k): return {r:v.shape[1] for (l,r),v in S.A[k-1].items()} if k else {(0,0):1}
    def size(S,k): d=S.dims(k); return sum(d.values()),sum(v*(j+1) for (_,j),v in d.items())
    def split(S,T,right,D,P=None,p=0):
        """T = orthonormal tensor times matrix. Keeps the D largest singular directions and adds the p strongest ones of P"""
        i=1 if right else 0; key=(lambda o,q: (o,q)) if right else (lambda o,q: (q,o)); get=(lambda X,o,q: X[o,q]) if right else (lambda X,o,q: X[q,o].T); US={}; new={}; C={}; ex={}; A={}
        for q,oth in grp(T,i).items():
            oth.sort(); M=np.concatenate([get(T,o,q) for o in oth])
            if M.shape[0]>=M.shape[1]: w,v=np.linalg.eigh(M.T.astype(float)@M.astype(float)); w=np.sqrt(np.maximum(w[::-1],0)); v=v[:,::-1]
            else: _,w,v=np.linalg.svd(M,full_matrices=False); v=v.T; w=w.astype(float)
            US[q]=(oth,M,w,v)
        a=np.sort(np.concatenate([w for _,M,w,v in US.values()]))[::-1]; cut=max(a[D] if len(a)>D else -1.,1e-6*a[0]); kept=0.
        for q,(oth,M,w,v) in US.items():
            m=int(np.sum(w>cut)); kept+=float(np.sum(w[:m]**2))
            if m: x=polish(M@(v[:,:m]/w[:m]).astype(F)); new[q]=(oth,x); C[q]=x.T@M
        S.lost=1-kept/float(np.sum(a**2)); US.clear(); dim=lambda o,q: (get(T,o,q) if key(o,q) in T else get(P,o,q)).shape[0]
        if P:
            cand={}
            for q,oth in grp(P,i).items():
                oth.sort(); o0=new[q][0] if q in new else []; al=sorted(set(oth)|set(o0)); nc=get(P,oth[0],q).shape[1]; M=np.concatenate([get(P,o,q) if o in oth else np.zeros((dim(o,q),nc),F) for o in al]); u0=None
                if q in new:
                    u0=np.zeros((len(M),new[q][1].shape[1]),F); pos={}; x=0
                    for o in al: pos[o]=x; x+=dim(o,q)
                    x=0
                    for o in o0: d=dim(o,q); u0[pos[o]:pos[o]+d]=new[q][1][x:x+d]; x+=d
                    for _ in (0,1): M=M-u0@(u0.T@M)
                w,v=np.linalg.eigh(M.T.astype(float)@M.astype(float)); cand[q]=(al,u0,M,np.sqrt(np.maximum(w[::-1],0)),v[:,::-1])
            a=np.sort(np.concatenate([c[3] for c in cand.values()]))[::-1]; cu=max(a[p] if len(a)>p else -1.,1e-3*a[0],1e-9)
            for q,(al,u0,M,w,v) in cand.items():
                m=min(int(np.sum(w>cu)),len(M)-(0 if u0 is None else u0.shape[1]))
                if m>0:
                    x=M@(v[:,:m]/w[:m]).astype(F)
                    if u0 is None: new[q]=(al,polish(x)); ex[q]=m
                    else: x=x-u0@(u0.T@x); x=polish(x); x=x-u0@(u0.T@x); new[q]=(al,np.concatenate([u0,x],1)); C[q]=np.concatenate([C[q],np.zeros((m,C[q].shape[1]),F)])
                elif u0 is not None: new[q]=(al,u0)
        for q,(oth,x) in new.items():
            a=0
            for o in oth:
                d=dim(o,q); y=x[a:a+d]; a+=d
                if y.any(): A[key(o,q)]=np.ascontiguousarray(y if right else y.T)
        return A,C,ex
    def fill(S,N,A,side,ex):
        """zero blocks where new sectors allow more"""
        dl={}; dr={}
        for X in (A,N):
            for (l,r),v in X.items(): dl[l],dr[r]=v.shape
        (dr if side else dl).update(ex); have={q[side] for q in N}|set(ex)
        for l in dl:
            for r in nxt(l):
                if r in dr and (l,r) not in N and (r if side else l) in have: N[l,r]=np.zeros((dl[l],dr[r]),F)
    def complement(S,B,right,reach,p):
        """random orthonormal states of a neighbouring site outside the present bond space"""
        O={}; dl={}; dr={}
        for (l,r),v in B.items(): dl[l],dr[r]=v.shape
        have,oth=(dl,dr) if right else (dr,dl); tot=sum(have.values())
        for q in sorted({q for o in oth for q in (prv(o) if right else nxt(o))}):
            if q[1]<0 or q not in reach: continue
            os_=[o for o in (nxt(q) if right else prv(q)) if o in oth]; full=sum(oth[o] for o in os_); h=have.get(q,0); m=min(full-h,max(2,math.ceil(1.3*p*h/tot)))
            if m<=0: continue
            x=S.rng.normal(size=(full,m)).astype(F)
            if h:
                b=np.concatenate([(B[q,o].T if right else B[o,q]) if ((q,o) if right else (o,q)) in B else np.zeros((oth[o],h),F) for o in os_])
                for _ in (0,1): x=x-b@(b.T@x)
            x=polish(np.linalg.qr(x)[0]); a=0
            for o in os_: O[(q,o) if right else (o,q)]=np.ascontiguousarray(x[a:a+oth[o]].T if right else x[a:a+oth[o]]); a+=oth[o]
        return O
    def cycle(S,D,p,kry,lo=3):
        """one sweep from the middle down to site lo and back; environments are dropped as soon as they are not needed"""
        n=S.n; lo=min(lo,n-3); L=S.L; Q=S.Q; S.gaps.pop('last',None); S.gaps['mu']=1.2; R=[None]*(n+1); R[n]=S.mirror(L[n]); L[n]=None; B=[None]*n; E=[]; unit=lambda T: {q:v*F(1/math.sqrt(vdot(T,T))) for q,v in T.items()}; S.maxlost=0.
        T=unit({(l,r):a@S.C[r] for (l,r),a in S.A[n-1].items() if r in S.C})
        for k in range(n-1,lo,-1):
            e,T=lanczos(Heff(Q[k],L[k],R[k+1],T).apply,T,kry,S.gaps,(k,0)); E.append(e); P=None; ls={l for r in {r for _,r in T} for l in prv(r)}; O=S.complement(S.A[k-1],False,ls,p) if p else {}
            if O: new={q[1] for q in O}; P=Heff(Q[k],left_env(Q[k-1],L[k-1],S.A[k-1],O),R[k+1],T,{(l,r) for r in {r for _,r in T} for l in prv(r) if l in new},'L').apply(T)
            B[k],C,ex=S.split(T,False,D,P,p); S.maxlost=max(S.maxlost,S.lost); R[k]=right_env(Q[k],R[k+1],B[k]); T={(l,r):v@C[r].T for (l,r),v in S.A[k-1].items() if r in C}; S.fill(T,S.A[k-1],1,ex); T=unit(T)
            if k<n-1: L[k]=None
        old=None; V={r:np.eye(m,dtype=F) for r,m in S.dims(lo).items()}      # V: overlap of the new and the old bond states
        for k in range(lo,n):
            e,T=lanczos(Heff(Q[k],L[k],R[k+1],T).apply,T,kry,S.gaps,(k,1)); E.append(e); P=None; rs={r for l in {l for l,_ in T} for r in nxt(l)}; O={}
            if p and k<n-1:
                O=S.complement(B[k+1],True,rs,p)
                if O: X=right_env(Q[k+1],R[k+2],B[k+1],O)
            elif p:          # the neighbour is the mirror image of this site; the middle bond grows to its full size at once
                p=max(p,D-sum(S.dims(n).values())); O=S.complement(S.A[k],False,{S.bar(r) for r in rs},p)
                if O: X=S.mirror(left_env(Q[k],old,S.A[k],O)); O={(S.bar(r),S.bar(l)):0 for l,r in O}
            if O: new={q[0] for q in O}; P=Heff(Q[k],L[k],X,T,{(l,r) for l in {l for l,_ in T} for r in nxt(l) if r in new},'R').apply(T); X=None
            A,C,ex=S.split(T,True,D,P,p); S.maxlost=max(S.maxlost,S.lost); N={}
            for (l,r),a in A.items():
                if (l,r) in S.A[k] and l in V: add(N,r,a.T@(V[l]@S.A[k][l,r]))
            V=N; S.A[k]=A
            if k==n-2: old=L[n-1]
            L[k+1]=left_env(Q[k],L[k],A); R[k+1]=None
            if k<n-1: T={(l,r):C[l]@v for (l,r),v in B[k+1].items() if l in C}; S.fill(T,B[k+1],0,ex); T=unit(T); B[k+1]=None
        d=S.dims(n); S.C={r:c@V[S.bar(r)].T for r,c in C.items() if S.bar(r) in V}          # C joined the new states with the mirror images of the old ones
        for r in list(S.C):
            if S.bar(r) in d: S.C.setdefault(S.bar(r),np.zeros((d[S.bar(r)],d[r]),F))
        S.C={r:c for r,c in S.C.items() if r in d and S.bar(r) in d}; return min(E),S.middle(8)

# ============================================ PROOF, PART ONE: EXPECTATION VALUES OF THE STRIP (trusted) ============================================
DT=np.float64; EPS=2.0**-53
def gam(n): return 1.01*(n+12)*EPS          # rounding of a matrix product with inner length n; 12 covers a scalar factor and up to eight additions
def nf(x): return float(np.linalg.norm(x))*(1+1e6*EPS)
def norms(m): return np.sqrt(np.einsum('acb,acb->c',m,m))*(1+1e6*EPS)          # Frobenius norm of every channel of (m1,channels,m)
# site operators: rank, charge, {(bra, ket): (number in OPS or -1, coefficient)}; -1 is the identity with the Jordan-Wigner sign
SOP={a:(k,s1-s2,{(s1,s2):(a,1.)}) for a,(s1,s2,k) in enumerate(OPS)}; SOP[-1]=(0,0,{(s,s):(-1,1.) for s in (0,1,2)}); ALL=range(10)
SOP['C']=(1,1,{(1,0):(4,C4),(2,1):(5,C5)}); SOP['D']=(1,-1,{(0,1):(6,D6),(1,2):(7,D7)})
@lru_cache(None)
def growth(a,K,K1,right):
    """components of a multiplet of rank K have norm at most one; bound for the components of rank K1 after a site with operator a.
    Every component of a site operator has at most one element in a row or column, so its norm is its largest element"""
    if a==-1: return 1.
    k=SOP[a][0]; t=[np.abs(m).max() for m in COMP[a]]; return (1+1e-12)*max(sum((abs(cg(K1,mu,k,n,K,mu+n)) if right else abs(cg(K,mu-n,k,n,K1,mu)))*t[z] for z,n in enumerate(ms(k))) for mu in ms(K1))
class Proof:
    """Expectation values in the strip state, with error bounds. An operator that leads from bond states b to b1 is stored by reduced blocks x(b1,b):
    X_mu = x nu tau_mu. Left objects are operators on the sites before a bond, right objects the dual ones: W_mu = (y / nu) tau_mu is the partial trace
    of the density with operators on the sites after the bond. Then sum over mu of Tr X_mu W_mu = sum over blocks of x.y.
    Layout {(charge,rank): (labels, {(b1,b): [m1,channel,m]}, errors, sizes)}. For every channel: a bound on the error of each component mu and one on its exact size, in
    spectral norm (left) or trace norm (right). Labels are paths ((operator, rank after it), ...), read from left to right."""
    def __init__(S,A,C,N,log=say):
        S.n=n=2*W; S.N=N; S.A=[]; S.iso=[]; S.memo={}
        for a in A:
            out={}; d=0.
            for r,ls in grp(a,1).items():
                ls.sort(); M=np.concatenate([a[l,r] for l in ls]).astype(DT)
                for _ in (0,1): M=M@(DT(1.5)*np.eye(M.shape[1],dtype=DT)-DT(.5)*(M.T@M))
                d=max(d,nf(M.T@M-np.eye(M.shape[1],dtype=DT))+gam(len(M))*nf(M)**2); x=0
                for l in ls: m=len(a[l,r]); out[l,r]=M[x:x+m].copy(); x+=m
            S.A.append(out); S.iso.append(d)          # distance to the exact isometry (polar factor), which defines the state
        assert max(S.iso)<1e8*EPS
        S.gl=[grp(a,0) for a in S.A]; S.gr=[grp(a,1) for a in S.A]; S.nA=[{q:nf(v) for q,v in a.items()} for a in S.A]; S.dim=[{O0:1}]+[{r:v.shape[1] for (l,r),v in a.items()} for a in S.A]
        for k,a in enumerate(S.A): assert all(r in nxt(l) and v.shape==(S.dim[k][l],S.dim[k+1][r]) for (l,r),v in a.items())
        bar=lambda r: (N-r[0],r[1]); C={r:c.astype(DT) for r,c in C.items() if r in S.dim[n] and bar(r) in S.dim[n]}; sg=1. if sum(float(np.vdot(C[r],C[bar(r)].T)) for r in C)>0 else -1.
        C={r:(c+DT(sg)*C[bar(r)].T)/2 for r,c in C.items()}; x=DT(1/math.sqrt(math.fsum(float(np.vdot(c,c)) for c in C.values()))); S.C={r:c*x for r,c in C.items()}          # exactly (anti)symmetric
        t=[float(np.vdot(c,c)) for c in S.C.values()]; off=abs(math.fsum(t)-1)+sum(gam(c.size)*v for c,v in zip(S.C.values(),t))+4*EPS; S.off=off          # norm squared minus one
        S.R=[None]*(n+1); S.R[n]={O0:([()],{(r,r):(c@c.T)[:,None,:] for r,c in S.C.items()},np.array([sum(gam(c.shape[1])*nf(c)**2*math.sqrt(len(c)) for c in S.C.values())+2*off]),np.ones(1))}
        for k in range(n-1,-1,-1): S.R[k]=S.step(True,k,S.R[k+1],[-1])
        log('state: multiplets',[sum(d.values()) for d in S.dim],'distance to isometries %.1e'%max(S.iso),'trace minus one %.1e'%(S.R[0][O0][1][O0,O0][0,0,0]-1),'error of densities %.1e'%S.R[0][O0][2][0])
    def step(S,right,k,X,ops,keep=None):
        """One site further: every channel meets every operator of ops. keep(charge,rank): channels wanted"""
        A=S.A[k]; nA=S.nA[k]; nb,inv=(S.gr[k],S.gl[k]) if right else (S.gl[k],S.gr[k]); D=S.dim[k if right else k+1]; d=3*S.iso[k]; out={}; use={}; by={}; sg=1 if right else -1
        for t0,(lab,E,er,sz) in X.items():
            for b1,b in E:
                if b1 in nb: by.setdefault(b,[]).append((t0,b1))
            for a in ops:
                k2,q2,tab=SOP[a]; ket={s2:s1 for s1,s2 in tab}
                for K1 in range(abs(t0[1]-k2),t0[1]+k2+1,2):
                    t=(t0[0]-q2,K1) if right else (t0[0]+q2,K1)
                    if keep is None or keep(*t):
                        L,_,e,s=out.setdefault(t,([],{},[],[])); g=growth(a,t0[1],K1,right); use.setdefault(t0,[]).append((t,len(L),tab,ket)); L+=[x if a==-1 else ((a,t0[1]),)+x if right else x+((a,K1),) for x in lab]; e.append(g*(er*(1+d)+d*sz)*(1+1e-9)); s.append(g*sz)
        out={t:(L,N,np.concatenate(e),np.concatenate(s)) for t,(L,N,e,s) in out.items()}
        for c,bs in inv.items():
            acc={}; ae={}
            for b in bs:
                a2=A[(c,b) if right else (b,c)]; na=nA[(c,b) if right else (b,c)]; s2=sg*(b[0]-c[0])
                for t0,b1 in by.get(b,()):
                    m=X[t0][1][b1,b]; y=None
                    for t,o,tab,ket in use.get(t0,()):
                        if s2 not in ket: continue
                        s1=ket[s2]; e,co=tab[s1,s2]
                        for c1 in nb[b1]:
                            if sg*(b1[0]-c1[0])!=s1 or not abs(c1[1]-c[1])<=t[1]<=c1[1]+c[1]: continue
                            w=co*(weight(t,e,t0,s1,s2,(c1[1],c[1],b1[1],b[1])) if right else weight(t0,e,t,s1,s2,(b1[1],b[1],c1[1],c[1])))
                            if w==0: continue          # only by a selection rule
                            if y is None: y=(m.reshape(-1,m.shape[2])@(a2.T if right else a2)).reshape(m.shape[0],m.shape[1],-1); ny=norms(y); ey=gam(m.shape[2])*na*norms(m)
                            q=(t,o,b1,c1); z=DT(w)*y; ez=abs(w)*ey+WERR*ny
                            if q in acc: acc[q]+=z; ae[q]+=ez
                            else: acc[q]=z; ae[q]=ez
            for (t,o,b1,c1),z in acc.items():
                a1=A[(c1,b1) if right else (b1,c1)]; na=nA[(c1,b1) if right else (b1,c1)]; y=((a1 if right else a1.T)@z.reshape(len(z),-1)).reshape(-1,z.shape[1],z.shape[2]); L,N,err,_=out[t]
                if (c1,c) not in N: N[c1,c]=np.zeros((D[c1],len(L),D[c]),DT)
                N[c1,c][:,o:o+z.shape[1]]+=y; err[o:o+z.shape[1]]+=(gam(len(z))*na*norms(z)+na*ae[t,o,b1,c1])*(math.sqrt(min(D[c1],D[c])) if right else 1.)*(1+1e-9)
        return out
    def join(S,X,Y):
        """{path: (value, error)} from left and right objects on the same bond"""
        out={}
        for t in X:
            if t not in Y: continue
            (la,E,eX,sX),(lb,G,eY,sY)=X[t],Y[t]; v=np.zeros((len(la),len(lb)),DT); e=(t[1]+1)*(1+1e-9)*(np.outer(eX,sY+eY)+np.outer(sX,eY)); qs=[q for q in E if q in G]
            for q in qs: x,y=E[q].transpose(1,0,2).reshape(len(la),-1),G[q].transpose(1,0,2).reshape(len(lb),-1).T; v+=x@y; e+=gam(x.shape[1]+len(qs))*np.outer(norms(E[q]),norms(G[q]))
            for i,p in enumerate(la):
                for j,r in enumerate(lb): out[p+r]=(float(v[i,j]),float(e[i,j]))
        return out
    def ident(S,k): return {O0:([()],{(l,l):np.eye(m,dtype=DT)[:,None,:] for l,m in S.dim[k].items()},np.zeros(1),np.ones(1))}
    def stack(S,X,Z):
        """channels of X, then those of Z (both of one type)"""
        (t,(la,E,e,s)),(t2,(lb,G,g,h))=*X.items(),*Z.items(); assert t==t2; N={}
        for q in {*E,*G}: x=(E[q] if q in E else G[q]).shape; N[q]=np.concatenate([E[q] if q in E else np.zeros((x[0],len(la),x[2]),DT),G[q] if q in G else np.zeros((x[0],len(lb),x[2]),DT)],1)
        return {t:(la+lb,N,np.concatenate([e,g]),np.concatenate([s,h]))}
    def pick(S,X,i): t,(la,E,e,s)=next(iter(X.items())); return {t:(la[i],{q:np.ascontiguousarray(m[:,i]) for q,m in E.items()},e[i],s[i])}
    def rows(S):
        """energy (value, error) of rows one and two: repulsion, ring hops, and the hops between them"""
        n=S.n; tot=[]; err=0.; X=None
        def put(f,v): tot.append(f*v[0]); return abs(f)*v[1]
        for k in range(W,n):
            x=k-W; R=S.R[k+1]; err+=put(16.,S.join(S.ident(k),S.step(True,k,R,[2]))[(2,0),])          # U = 8, and two rows
            for i in ([x-1] if x else [])+([0] if x==W-1 and W>2 else []): err+=put(4.,S.join(S.step(False,k,S.pick(X,slice(i,i+1)),['D'],keep=lambda q,K: K==0),R)[('C',1),('D',0)])          # hop, its conjugate, two rows
            Z=S.step(False,k,S.ident(k),['C']); X=Z if X is None else S.stack(S.step(False,k,X,[-1]),Z)
        _,E,eX,_=X[CT]; bar=lambda r: (S.N-r[0],r[1])
        for (r1,r),m in E.items():          # c+ on site x of row one, c on its neighbour in row two, the mirror image of site W-1-x of row one
            q=(bar(r),bar(r1))
            if q not in E or r not in S.C or r1 not in S.C: continue
            y=(m.reshape(-1,m.shape[2])@S.C[r]).reshape(m.shape[0],-1); z=np.ascontiguousarray(E[q][:,::-1].transpose(1,0,2)); z=z.reshape(-1,z.shape[2]); g=y@z
            tot.append(2*(-1)**r[0]*mirror_sign(r1[1],r[1])*float(np.vdot(S.C[r1],g))); err+=2*(gam(m.shape[2])+gam(len(z))+gam(g.size)+WERR)*(1+1e-9)*nf(m)*nf(S.C[r])*nf(z)*nf(S.C[r1])          # |mirror_sign| <= 1
        return math.fsum(tot),(err+4*float(np.sum(eX+eX[::-1]+eX*eX[::-1]))+8*W*S.off)*(1+1e-9)+1e3*EPS
    def vertical(S):
        """{(c0,c0+1,W+x): values of (operators on c0, c0+1) x (annihilator on W+x)} for x = c0 and c0+1, c0 even"""
        out={}; Y=None
        for k in range(S.n-1,W-1,-1): Z=S.step(True,k,S.R[k+1],['D']); Y=Z if Y is None else S.stack(S.step(True,k,Y,[-1]),Z)          # channel i belongs to x = W-1-i
        for c0 in range(W-2,-1,-2):
            for i in (0,1): out[c0,c0+1,W+c0+1-i]=S.join(S.ident(c0),S.step(True,c0,S.step(True,c0+1,S.pick(Y,slice(i,i+1)),ALL),ALL,keep=lambda q,K: (q,K)==O0))
            if c0:
                Y=S.pick(Y,slice(2,None))
                for k in (c0+1,c0): Y=S.step(True,k,Y,[-1])
        return out
    def cluster(S,c):
        """values of all scalar operators on four sites of row zero"""
        key=c[:3]
        if key not in S.memo:
            X=S.step(False,c[0],S.ident(c[0]),ALL)
            for k in range(c[0]+1,c[1]): X=S.step(False,k,X,[-1])
            X=S.step(False,c[1],X,ALL)
            for k in range(c[1]+1,c[2]): X=S.step(False,k,X,[-1])
            S.memo[key]=X
        X=S.memo[key]; key=(None,*c[2:])
        if key not in S.memo:
            Y=S.step(True,c[3],S.R[c[3]+1],ALL)
            for k in range(c[3]-1,c[2],-1): Y=S.step(True,k,Y,[-1])
            S.memo[key]=S.step(True,c[2],Y,ALL)
        return S.join(X,S.memo[key])

# ============================================ PROOF, PART TWO: THE SEAM (trusted) ============================================
# A seam joins row three of a strip A with row zero of the next strip B, which is an independent copy of the same state. Gate p acts on the sites
# (a1,a2,b1,b2) in this order: a in row three of A, b in row zero of B, columns 2p and 2p+1.
I4=np.eye(4)
def kron(*x):
    o=x[0]
    for y in x[1:]: o=np.kron(o,y)
    return o
def on(n,i,m,before=I4,after=I4): return kron(*[before if j<i else after if j>i else m for j in range(n)])
class V:
    """matrix with a bound on the Frobenius norm of its error"""
    def __init__(S,a,e=0.): S.a=np.asarray(a,DT); S.e=e; S.n=nf(S.a)
    def __matmul__(S,o): return V(S.a@o.a,(S.n*o.e+S.e*o.n+S.e*o.e+gam(S.a.shape[1])*S.n*o.n)*(1+1e-9))
    def re(S,shape,perm=None): x=S.a.reshape(shape); return V(np.ascontiguousarray(x if perm is None else x.transpose(perm)),S.e)
    def mat(S,r): return V(S.a.reshape(r,-1),S.e)
    def signs(S,s): return V(S.a*s,S.e)
    T=property(lambda S: V(S.a.T,S.e))
def dot(x,y): return float(np.vdot(x.a,y.a)),(x.n*y.e+x.e*y.n+x.e*y.e+gam(x.a.size)*x.n*y.n)*(1+1e-9)
P2=np.array([(-1.)**(PAR[i]+PAR[j]) for i in range(4) for j in range(4)]); ODD=(1-P2)/2
SG=1-2*np.array([[(ODD[i]*ODD[k]+ODD[j]*ODD[l])%2 for k in range(16) for l in range(16)] for i in range(16) for j in range(16)])          # [(b b'),(a a')]: sign for moving the pair a past the pair b, in bra and ket
@lru_cache(None)
def cgt(k1,k2,K): return np.array([[[cg(k1,m1,k2,m2,K,M) for M in ms(K)] for m2 in ms(k2)] for m1 in ms(k1)])
size2=lambda a,k: 1./(k+1) if a!='D' else 8./(k+1)          # the squares of the elements of every component of a site operator add up to this
def density(vals,n):
    """The scalar operators on n sites have the orthogonal basis O_p of all paths p. R = sum over p of <O_p> O_p / |O_p|^2, so that <O> = sum of O*R; also a bound on the Frobenius norm of the error"""
    cur={}; e2=0.
    for p,(v,e) in vals.items():
        w=1.; K=0
        for a,K2 in p: k=SOP[a][0]; w*=(K2+1)/(K+1)*size2(a,k); K=K2
        cur[p]=np.array([[v/w]]); e2+=e**2/w
    for i in range(n):
        new={}
        for p,x in cur.items():
            a,K2=p[-1]; q=p[:-1]; K=q[-1][1] if q else 0; k=SOP[a][0]; y=np.einsum('mzM,Mr,zx->mxr',cgt(K,k,K2),x,COMP[a].reshape(k+1,16)).reshape(K+1,-1)
            if q in new: new[q]+=y
            else: new[q]=y
        cur=new
    return cur[()].reshape([4]*(2*n)).transpose([2*i for i in range(n)]+[2*i+1 for i in range(n)]).reshape(4**n,4**n),math.sqrt(e2)
def coefficients(O,n,last=None):
    """numbers g_p with (scalar part of O) = sum of g_p O_p; last: the operator on the last site, if only those paths are wanted"""
    X=O.reshape([4]*(2*n)).transpose([z for i in range(n) for z in (i,n+i)]).reshape([16]*n); cur={((),0,0,1.):X.reshape(1,-1)}
    for i in range(n):
        new={}
        for (p,q,K,w),x in cur.items():
            x=x.reshape(K+1,16,-1)
            for a in (range(10) if last is None or i<n-1 else [last]):
                k,q2=SOP[a][:2]; y=np.einsum('mxr,zx->mzr',x,COMP[a].reshape(k+1,16))
                if y.any():
                    for K2 in range(abs(K-k),K+k+1,2): new[p+((a,K2),),q+q2,K2,w*(K2+1)/(K+1)*size2(a,k)]=np.einsum('mzr,mzM->Mr',y,cgt(K,k,K2))
        cur=new
    return {p:float(x[0,0])/w for (p,q,K,w),x in cur.items() if K==0 and q==0 and x.size==1}
def mirrored(R,n):
    """density of the mirror image: the sites in reversed order, with the signs of the reordered electrons"""
    p=np.zeros((4,)*n,int); s=np.zeros((4,)*n,int)
    for i in range(n): b=PAR.reshape([4 if j==i else 1 for j in range(n)]); s=s+p*b; p=p+b
    s=(-1.)**s.reshape(-1); return (s[:,None]*R*s[None,:]).reshape([4]*(2*n)).transpose([*range(n-1,-1,-1),*range(2*n-1,n-1,-1)]).reshape(4**n,4**n)
def orthogonal(g):
    """the gate made orthogonal to rounding, and its distance to the exact orthogonal polar factor, which defines the state"""
    g=np.asarray(g,DT); one=np.eye(256,dtype=DT)
    for _ in range(3): g=g@(DT(1.5)*one-DT(.5)*(g.T@g))
    d=nf(g.T@g-one)+gam(256)*nf(g)**2; assert d<1e7*EPS; return V(g),d
def seam_energy(G,P):
    """Energy (value, error) of all terms that touch row three of A or row zero of B; also {cluster: {path: derivative with respect to its value, averaged over the mirror}}"""
    n=W//2; tot=[]; err=0.; cl=[(0,1,2,3)] if W==4 else [(2*p,2*p+1,2*p+2,2*p+3) for p in range(n-1)]+[(0,1,W-2,W-1)]; vals={c:P.cluster(c) for c in cl}; P.memo.clear(); vals.update(P.vertical()); R={}; OA={}; OB={}; eps=0.; slack=[0.]
    rev=lambda c: tuple(sorted(4*W-1-x for x in c)); tiny=1e4*EPS          # tiny: rounding in `density` and in partial traces
    for c,v in vals.items():
        x,e=density(v,len(c)); eps=max(eps,2*e); x=(x+x.T)/2 if len(c)==4 else x+x.T; R[c]=V(x,tiny); R[rev(c)]=V(mirrored(x,len(c)),tiny); OA[rev(c)]=0.; OB[c]=0.          # symmetric like the true density; three sites: with the conjugate operators
    pair={}
    for p in range(n):
        for D_,c0,lst in ((OB,(2*p,2*p+1),cl),(OA,(3*W+2*p,3*W+2*p+1),[rev(c) for c in cl])):
            c=next(c for c in lst if c0 in (c[:2],c[2:])); pair[c0]=(D_,c,c0==c[:2]); R[c0]=V(np.einsum('abcb->ac' if c0==c[:2] else 'abac->bc',R[c].a.reshape(16,16,16,16)),4*tiny)
    def grow(c,O):          # derivative with respect to a density: collected in the larger clusters
        slack[0]+=O.e*8; O=O.a.reshape(int(math.isqrt(O.a.size)),-1)
        if c in pair: D_,c,first=pair[c]; O=np.kron(O,np.eye(16)) if first else np.kron(np.eye(16),O)
        else: D_=OB if c in OB else OA
        D_[c]=D_[c]+O
    def plus(c,O,s): grow(c,V(s*(O.a+O.a.T),2*O.e))
    gv=[orthogonal(g) for g in G]
    def dress(g,o): return g[0].T@V(o)@g[0]
    def put(f,v,g,size): nonlocal err; tot.append(f*v[0]); err+=abs(f)*(v[1]+3*sum(x[1] for x in g)*size)          # size: bound on the norm of the operator
    f4=[[on(4,i,AN[z],before=PJ) for z in (0,1)] for i in range(4)]; num=[AN[z].T@AN[z] for z in (0,1)]
    H=sum(-(f4[i][z].T@f4[j][z]+f4[j][z].T@f4[i][z]) for i,j in ((0,1),(2,3),(0,2),(1,3)) for z in (0,1))+8*sum(on(4,i,num[0]@num[1]) for i in range(4))          # norm at most 8 + 32
    for p in range(n):
        c=(2*p,2*p+1); a=tuple(3*W+x for x in c); g=gv[p]; ra,rb=R[a],R[c]; h=dress(g,H).re((16,)*4,(0,2,1,3)).mat(256); X=h@rb.re((256,1)); put(1.,dot(X.re((16,16)),ra),[g],40.); grow(a,X.re((16,16))); grow(c,(h.T@ra.re((256,1))).re((16,16)))
        for k in (0,1):
            for z in (0,1):
                # c+ on row two of A, first in the order, with its Jordan-Wigner string, times the annihilator inside the plaquette
                h=dress(g,f4[k][z]).re((16,)*4,(0,2,1,3)).mat(256); X=(h@rb.re((256,1))).re((16,16)); c3=(2*W+c[k],*a); m=AN[z].T@PJ; Y=R[c3].re((4,16,4,16),(1,3,0,2)).mat(256)@V(m.reshape(16,1)); put(-2.,dot(X,Y.re((16,16))),[g],1.)
                plus(c3,V(np.kron(m,X.a),2*X.e),-1.); plus(c,(h.T@Y).re((16,16)),-1.)
                # c+ in row zero of B inside the plaquette, with its string to the right, times the annihilator on row one, last in the order
                h=dress(g,on(4,2+k,AN[z].T@PJ,after=PJ)).re((16,)*4,(1,3,0,2)).mat(256); X=(h@ra.re((256,1))).re((16,16)); c3=(*c,W+c[k]); m=AN[z]; Y=R[c3].re((16,4,16,4),(0,2,1,3)).mat(256)@V(m.reshape(16,1)); put(-2.,dot(X,Y.re((16,16))),[g],1.)
                plus(c3,V(np.kron(X.a,m),2*X.e),-1.); plus(a,(h.T@Y).re((16,16)),-1.)
        if n>1:          # ring hops between this plaquette and the next one, in row three of A and in row zero of B
            q=(p+1)%n; lo,hi=min(p,q),max(p,q); i,j=(1,0) if p<q else (0,1); cb=(2*lo,2*lo+1,2*hi,2*hi+1); ca=tuple(3*W+x for x in cb); A,B=(R[x].re((16,)*4,(0,2,1,3)).mat(256) for x in (ca,cb))          # [(first first'),(second second')]
            for row in (0,2):
                for z in (0,1):
                    X=dress(gv[lo],on(4,row+i,AN[z].T@PJ,after=PJ)).re((16,)*4,(0,2,1,3)).mat(256); Y=dress(gv[hi],on(4,row+j,AN[z],before=PJ)).re((16,)*4,(0,2,1,3)).mat(256)          # [(a a'),(b b')]
                    T1=(X.T@A).signs(SG); T2=B@Y.T; put(-2.,dot(T1,T2),[gv[lo],gv[hi]],1.); back=lambda O: O.re((16,)*4,(0,2,1,3)).mat(256); plus(cb,back(T1@Y),-1.); plus(ca,back(X@T2.signs(SG)),-1.)
    grad={}; dg=9*slack[0]          # error of a derivative: every |O_p| is at least 1/9
    for c,v in vals.items():
        last='D' if len(c)==3 else None; f=1. if last is None else 2.; a=coefficients(OB[c],len(c),last); b=coefficients(mirrored(OA[rev(c)],len(c)),len(c),last)
        grad[c]={p:(a.get(p,0.)+b.get(p,0.))/2 for p in v}; err+=sum(f*(abs(a.get(p,0.))+abs(b.get(p,0.))+dg)*e for p,(_,e) in v.items())*1.001
    return math.fsum(tot),(err+1e5*eps**2)*(1+1e-9)+1e3*EPS,grad          # the energy is linear in the values of A and in those of B: the last term bounds the product of both errors

# ============================================ GATES, DATA, MAIN ============================================
@lru_cache(None)
def sectors():
    """{(N,J): [state of four sites, copy, component]}: orthonormal basis of the states of four sites with N electrons and spin J"""
    cur={O0:np.ones((1,1,1))}
    for _ in range(4):
        new={}
        for (n,j),v in cur.items():
            for s in (0,1,2):
                for j2 in range(abs(j-JS[s]),j+JS[s]+1,2):
                    w=np.zeros((len(v),4,v.shape[1],j2+1))
                    for z,m1 in IDX[s]:
                        for a,m in enumerate(ms(j)):
                            for b,m2 in enumerate(ms(j2)): w[:,z,:,b]+=cg(j,m,JS[s],m1,j2,m2)*v[:,:,a]
                    new.setdefault((n+s,j2),[]).append(w.reshape(4*len(v),-1,j2+1))
        cur={q:np.concatenate(x,1) for q,x in new.items()}
    return cur
def gate(th):
    """matrix on four sites that conserves the electron number and the spin: in every sector the exponential of an antisymmetric matrix with elements th"""
    out=np.zeros((256,256)); a=0
    for v in sectors().values():
        m=v.shape[1]; k=np.zeros((m,m)); z=m*(m-1)//2; k[np.triu_indices(m,1)]=th[a:a+z]; a+=z; k=(k-k.T)/256; x=t=np.eye(m)
        for i in range(1,12): t=t@k/i; x=x+t
        for _ in range(8): x=x@x
        out+=np.einsum('xam,ab,ybm->xy',v,x,v)
    up,dn=(np.array([sum(c[(i>>2*k)&3] for k in range(4)) for i in range(256)]) for c in ((0,1,0,1),(0,0,1,1))); assert a==len(th) and not out[(up[:,None]!=up)|(dn[:,None]!=dn)].any()          # both electron numbers exactly
    return out
def paths(n,last):
    """labels of all scalar operators on n sites whose last operator is in `last`"""
    cur=[((),0,0)]
    for i in range(n): cur=[(p+((a,K2),),q+OPS[a][0]-OPS[a][1],K2) for p,q,K in cur for a in (range(10) if i<n-1 else last) for K2 in range(abs(K-OPS[a][2]),K+OPS[a][2]+1,2)]
    return [p for p,q,K in cur if q==0 and K==0]
def string_list():
    """the strings of the effective Hamiltonian, in the order of the stored numbers"""
    pairs=[(2*p,2*p+1) for p in range(W//2)]; c=[(q,paths(2,range(10))) for q in pairs]+[(pairs[p]+pairs[p+1],paths(4,range(10))) for p in range(W//2-1)]+[(pairs[0]+pairs[-1],paths(4,range(10)))]+[(q+(W+x,),paths(3,(6,7))) for q in pairs for x in q]
    return [tuple((s,a,K) for s,(a,K) in zip(q,p)) for q,l in c for p in l]
DATA="""
c-ripcYIVu+xO>e8cFEANeAg9*%U$-0YQp1K?MYqqF_TrP!UiND~M7QMX3U!G!X;^kuJSTuM#?hl0w>^dB4M%lbqcIZtv&$=f0np{V>d)*{Rp{yUMhaUNwYxt3v<Yul21^uWop3%?b}ysMn28Sk15=HLd@{Ylibx
r`&n)N{O)ZsHA^YE<&YPKR8poYI0}gai&DvHBUrlTUO+D)NGZ?o)Y=*^xEyy>j*2wtJl#!y^gR_9KCjX=ZVOy=gxO~9B!X+MAWS7GY+?%5|K5sJ1OqFl!|n;Zsmz|^f1y%k7#Gj?o4V}DUpsI+Vy0O!b*v9(8sDd
%0WXbB{~P%Yf4A@P}*&!+>_GoY?O}9MrpTmWX==^rTH(~ht$!TNfExe9K^2cRWQ=(LAcw8+;w$QWcFMRg6jd_`EIiy(uW0ZpUNY$D!0mMM%nG%rC^lqd$<p;qBD~s>?F5NipnbJ_9_@{4ac38DcWMqos?)N+r9c3
nF%o~CCV{kyZtPxSSiugP`ujGDR%(nfJS6C)e)Udbwt`~Arl(WPBnFhR*`zJ-p~m5frg#rfJS(<S4o@eVLsRhx6_=$=+<ctbVO%EM`Sj1c=y7BLRMNPJR-fgY-MwM6^*h75bG<<?##4^Y-tXNgok^Tjn<=z@c{|h
Vti1dGdWNaSyT5m^6t2atQqBl8(NFXDyG2|WwoDkv1m<*7$0=mowUkDTNKpYc7W1REJl+cGHYxx4wYsV%S^e0TrVZ>_Cc4Insw{S-PyE!U0-Nv<KRSAn70LStIET(0n1nON8|vk@P7uZ@Em|eTBI+q!ZOn$vgLCE
E7q%Qv>uctE>2{{>NE$mVlt)A0e~1^+=San4&21};3mph%mzuguUb-laQh%9N+&s>6XR7fMvt<t4|Zbgln9@cn5<%v&Qf))AxC88scY%Qh^*m7JEY0(WaOPrW~Ibf19m%GcdMEmDRr%Jc(vu!uMS5j+=+MXdPMjD
*KPMPEX#sM_~6f7GrQGuX9u6J(X(y11A28cle~}@?TfrfucFb~uxA5aWOm?X0@TaWMQ2A|v=7c=oSCA%<jIM%$jmgi161KYI1BeS<uUf4qI{61dK=|~HB~ms2W@q|iq_Qwjq<@;T`Q$-R;CE28oq-!jhtvFCL??h
7*jLK2Z6SRw~EC$G<-}}F}Jf=T}_5)ADq^;Q`~ln&Qmw5ScJ1wtTldj*2rQVdfF<LnQ{m34!lLwjLzm`WdmDuO<$}<_%J@qVcdPN7M{(A3ikn4bj|Q=UR8Ge6`fswMQ7JvKB_Oq_8p>gz*V#_u53Yb;3_=ItE>&I
SRY`KE!GEFI>mvS=<KKo&xV?aY^aIKjv9NA4%mc8Wu|2U$4+t}C)%rItR7;F4|XzBGO-hFrNm|x(@uufT&&g62xlpGrUz@KK(>fXW?L0mNtt@sfw}0KzW9oEdN8)b7U_eMXm4?j$dp2F)f44|kemP#o&!MKIRGR&
2Y`fY73)NZ?OHn^5}T>9-C0T_I=g0x&W4ES?0O_SBBK8hB7BO*+JlPl!9;9kQYI)=(Fh+{#CVkq53|M@<;C-`Obu#xEz8b(;VIGwPvP2Wjm^pw;ml;=$!4$<V=;D;J2Od3n)P58^(q-|4Jg8yEpxfZf!Jurf{g>8
ku|efxNM$OWHwJKDw`(-H+)^G$m|*@I-3Tv^^^llUPO*@C|?JbqW&3_qW?LReASCmzA-sq$yddMM|hRBki-8mzGxz2jAl|+#we$Px&tvi);r&=|HHF^F4}2qW1RwM6^nI9sRM?Q&SIG`w8YzqLp7u@UnJUInimwK
yi12`f<!yV8Eye4IvYUkv~WjZpRy4ajl!Mz^opT_O61NWQ)ZvDCc-)?+@gVxq-5CyJ1s(w%)3!*QfEn&Qw2MHc<tpy_^MiO|0yiffAUhZ*?p`SA2f$MEnZ#c<lD>1$_C}we~9Fm9FQFAi;plXV^}sQ$7I?Qw+{sW
U7SYej8k_uoW^7(x}CP$on2*yc^412#~Ypvsg6X4F139`FR(`Yl#j5;5Sb0F+AXjibQEsegnJ@bYXj>c$86yi#oXCY&4b%n)=JcA;f}%)-i0GH!Q9#KAMIV(xh!uz*oD2zx*fifO#-)LYs4;_nRZ9U9MTd|Gr~t&
qO;AMGZlhkb{*~`8WB$Gqdmr0AHj&RQoO|?)>kT`ow+iFA~u^$*w)P<0oqi1!9AM;8uPzHyZbI^&#sp<rx@OFw|z)2xMzBsUU;{M=mmHlVzVJW(k9yf0N&Br;qA^$bizA28@%1#g(EbD>Slwtz53^cZ#$zC-#&%i
&c#bFfJbJgWdU4!ht@+T=p&s&iExl1t22?A(^5Ol?U<@&wc(X^r!SEXN6&6I(%}x;W$k?r?|cysp}gnRU5mX#bYh(oehW2vv&|_vdg;zfaCDlN3Gk7*2$d@~yTcrtlRU)wibHHp(h&P^2t#yE!eCoVZ(*=!RbJ8%
>+NG{P5i&Wd34S=56`a0Gd*Q5q-Q2Np<dUgyxZyPdtp7+TTt|7U)^k2kMu4ZY0<)+4V!v9%6iDet2+ldiO41=_NG+C-SfE}n%7Hq>Ux*e+lmpof9`B)PT8sJJC2B~ap<zng;(prJI!m^&r9mGMX4F#D?jc`_cbe9
U7u`O>%U%-5nD5xop9&m6xGeiDT>X>CkoHeDXRO=<sx(G*GmdwGrcM&;3KmE-rnrUhWE&v@E)1nb#ePt;Pw`FFZU%ZE7jq^WU31%>g)PcVDBwOXT!ao8hGK}?Je$i#dt)H7>~||@l2iK1bIYeXWZG+oFKPXF1%1)
H#02@<@VY|q?dK^DjVfk7Pdzm<=E1*%X+2hPDffJ4)<=?k*4d5_S#1Al9Gs;*`XfcjVkBK3SVz1G8@h#{;4mN=`}e)?qlA=9b1cDAb0x+UWC^^hZo50jSg>+NBUG?dob4YFB`~XvV%O*PIdc;NlZ>C*8=V3dSnW}
6X?-ddLj$yk(pkK6Y1GKA-y%}jr6QUC(>iGAwAl=aHLJAu<XuIbXIB>*d4>ksvydzyuDKqlMU}#X<2yJYeUvUrVPYn!?vvnbiQb(O^9~n3-{I-ca@*$O!>*m7w(-e%4t0_`|Mas(Pg8YmQv@7b}p}E_BkR48FikY
^OC*Dn%PZExbKA3;X`=)UD+L?$eP*BLwL;`tV4Ls?8d>~5cKheG7}@bBrGbs)WrBypk1Qyi0ndRFI;<jMPYVoxR-wtm0cRL5+k!^bV@^vcj3%~36a^QAtoy|OBym0y*!*Sp9-S9hwqe!%q>+fiO5QI%7kwP_O4!J
HmR`JW}H$HQ8O|dvh93MWM@|B4Q;!TtiloAg`@S*qq5;WCNs^QnP%I}XlG&XvN6sDe?5{I%W_3H%VsW5B2*O~zH?GF-0NhiK40K~d8E@itM(jpRg1z7FF49MN~I_r)Xpjy?UX|20U}!qSfzCL5&ySGr%Ac-rj)N$
6yp7wLaa!XGHr*H0o$ak80He=f0A;Z5aRSQDH{d|v6Sz5c1t-zO8IPML*$-s%3o>=acYeze?BclO1Kao`wJ0VLx_sog?Q?Ql#daA9wx-YyFGGPyea1<NLk<sAtt3td9*ThwHLzG!4SQB2r+!QlvS&`#Ct9wiXN2m
676-~ZOYb93bC)3A)-16Q7A=9Gg8W)hdpv}VIiuXl(PR7DLb8$GPmIpVIih$RauBgKOrjrAmtyo=xdUc>*q>&-4LP&>8sK_GMaH0$mbIMI|=bbst~iQ2vLQ0E4?qJ_*u#-tE6<Dkh0)uDYsnl$oVaV_<E<5gWN(G
1%=pCL<r9XDIe#140WA>CM1ay<%RemL&~merR>1?F9izm(^e@vACj`#_fjs7lX6jn5bq>Qxs?7~?;~Y8{T1}<qmDv!Y9&Mm^3?lN%EOHJv1f!BzfcJGR8zX4-8IV9C;P({4Ao89yAW;C@4OEP(WJT%%YKt`OgwE>
5Mmhps_b$JPe~yjy(;BL1)%#YLcIF4l(+K>(SUx;*eS%oQ&R3C)L0|sKzPN^5^{(a|CVwBee36TiDK|9=(HhX>F4g%rfk+oh(u_cPM_=0P8sM_D_zR-8>DQ&n1{53*3@;Xohge{f>u>bd62S4!P=&YQjP*g6E1q>
tMjBZ!VFR7BK@PE^}*AkcclzoDdj#>$}2Cz%e_+e09V5w6=K_M_(@xl<SpAs%4hNlQ4YFvUSY~{<f&^KVluQ2fOn_C^u!<`9swr}pk<Md4G}=ywW*_dKPkhW6QTrVCXENX)EB-_%10N#(`G`9r2QSor5q0*8rO1(
7T}~sZg{`d5L>CQANcTthV>Xz-4gJqICKLe&A{S=>uGz3DHl=qglisom~xwuja2x5uCWmPVPH6Qw5IGKWbn}sOgRMp?Hn!T!_fWmH>P}ht`LJyoASYOLOc(S<}s#FWOE>8o~KVcuOmB;2yq<#bcKeGPnWVhGSdZ6
G`|K;LQVPISB#M{Z=4|IUT9gZx0J^i`>B@<ab}E^9qGrq0xl5)zvm!7qdii7Thb+_!ng9!tr4=;7hbli3nsx`GHr*0?E+xsD0y#yyN;wIUa~rUPJs>`tGUGR2a$Q`u%WaNQ{Fb^KIl5@N5;@i2&FrIgg3i>p^t#9
B=x<~M~KO^wS_iI*Mf$O;ZRHD9=ctjPS<+$%9Ex{25VuTNjYG$ltJ`m9${QnA-;#tv#57bDIp5eujXL$S#()@Fm@XrbOx8dfd4U<q}*K%K0u#oyTB~{Uj|*KQKrfPXh`0A$mAE`dMdvkq2J|58?gjEg8q9dR)~WW
3^8DoluM9(NGK;#$C!3fzJq*Jpq=`pO^X)dJpBF+I>r1U<+`ruFXX!34&#n)TMO2T)8-_2-R3akp^e8~hUhRzh)dl}nRlZQzt2PmK)*!#lc$j>SM()6a#WIX@iS-xy7eGla}-RCG3810M0e;F{J0Q1pxM+Am-q#Y
6+|%&g|1@=(F(6HU^SR|`j|)d*n>W!uYG7^;$?I`GSZfDKTP@OsO#&>8FE!IA)c9Ih_^{Aid?+MbI<vP7#Rw$sPl-DePs8|?}d01Aj~7&f-lR_10Fw9b|{0~Z30*Qg-8bfVf?lWKBNp6VgP*p7Ayx&kum~|8DPX8
yYSQ%m{Jt|#n@hjo;!aNVryAs30cV%V2BR^Un6LC61o3kjUkp{ZyHi>J7}E>-L8IOh%xZu7-Ja)FK0pX_ufKR{OyrJ^tU*A{C)IxH*{nqI&%+taU1w6&`*fbiw%)}9=?O0_?@QwdN6jOfe_Qa1%uT26!xYxxatZf
UWczG7_aLqXiJxOK$|x6;YT$?T&3=0Y{duP!6)e3bfqZ^gE62d7bENEkb#a%=^M}2(1{fp&)c-w>ma-)EjM|OfVm%`nb-(V09G_Insxv?fSxfgo3cLj><2?B-=R0rYcXI#wciHZ=0cZTjYeOiAD>2scXdW4u_G(N
*Uz*)oc_Mt5SqUu<@40h=~qL<VZa8*AXD)5hk-)81vd6zi^`!h=DY!~9yG)_u=^Nx;p`Dprhh4fgcci+<$1qKIh(eo8_L$xheu8M`NvW=DPxF!Awnd8^H2YhG9SN}c|yvc_e<%9Uq6mPN1)4InZ;P~J8ClaMlgL0
`5Lz~M2r4X9>^y|T#O-ZD!hZ!wo2ztFl7Vi|NQr+3`I^3g4Y*wp<5?gyt|l32!D7Fn`B35SqypHg06~+#4dq{wxo9=U;fYOEB$LidI8EesUt)>vi$5MY#hIz1Lt+Y5iW>0i4U>^+Pp$rg{Z$dw7^Wr6X?-zVOnXJ
`5FD*jjnzf{jdO8-3^XAJkR)O!wvtQgvQTM?@V;$Eq=#s5@+aFXL$0^5sw^>{XX5%5MT5BDZifw^DF9@@`H)!f@A1z__83yl!3_mf+!(sQ77b<&4x*N5<cfgPD>(Ro6(C4ut{|nOZme`^aWWzLVht$%5C*ci73dc
<WB>?(?68*iN=O#!talDxAaIMe?y$aRy~4_-bb+tk)~`3KmFfEUcp2tx}?NxWC>aM9KAc6aU1aCCceiWbZt1cb1CU>z^_2$W(QcV4?YkTaeX^jhSp!ApAKWU=0cM{se1vqzBq?E8FL}%eggdvk1c8qE>8Smh(Cr>
KeP&aPl!Np`zbQK9DT76+J<8Lih`+P=(oe@+3xh`wVEz*2nKBlF+}tB#vOn5F=#j*ES`dXH)!W(FMK2Fk>GGEHmf3I{}bM=$7efR)RY|=)8ROeEXr@e$k=*h>^5Vrk4&CN7d`(Fy1SxFB%mV(VUJ%Pjc!Mu{4y9B
T#f&QEgEsl@|pL3Ks)OUaUNY@e1sg(m#a}=1AMxv{}jGXGw3p(y8Pntcky!;Gq&&1P1TU~7-aU+07G<xp13daDR@u|I=4nA-R8G7U?v4U^2?|AQ{?}IcqzU^UU)ndUc5+qwZKO+%DxMZi$7<G2e47VNq)+ITgRKS
3v_Ko*#PPtj_&S4`@7)b>bLPTJ~ibmz7K{sE6@SCsE>a#tsZ0f%#=&%*SCzL7~iX4t1f`Cj{JTTox6nev$XlzoA8q7@srSzgG|{8*`0+vfA|eDLA}56y$x7_ed15_`_k^%kY~Wl6hjP#FGCrR@|(io!zTFGhrB>S
jtCawSLl=rc}swYHE4Sl_0>Rji&k<8r3jR5e+&Q4jXuHDi752Z59opthw-`AnsPjHJa?WcUq#QAz^2S3|2BN&u^#3b)MuW>=7EbE*v`e_V3a--#IE<IKPzgZ$MF%LdcqJ75jO<8J8HW`31}Ng9}3gQ?@Gf@bj!&{
(6#uoZ5c~)oGHKB<B_|_gUc*VLCaMLbctJrsK8w2FZ2X1oal#KDf`!jF_pmgWT-NOu?A&$<RN7A2Ki0;Qe_=F2|4ab-XR~rE9^lMIwcBzT>&R1O6MkRKaM_l1NlD57`B4f0r2M$cu|!;HL%o#Tti=D!0sYsXdt|6
!&us3J1ZhTXQ}rK^!8wE$awPn3LV1-!dHBY1JJ4=m8?e|qUrZF?EhD7@P`JV$FZX|XPA;{ix^GYli=IXiiRjo`RerJJZ<!1%$@NApH{v&<(Dz1%8$&g2z7}C<f#r0`lB=A@Egna!hc4uyaHBF#3MJ1@g*=l1AXj4
ceJG)#9Mp{?o;X8)L@r*zBPQ^ZHPnAB#B8z3Oaulvi3fpxPopTjvjdhTizC4(?uDHUYbDr0-I(MKgL|<E&BZoZ8pRo4aJ9X9fS|)+Ea}T@j3l#fxJySBIP)AVK91UAaWVQ+$%SjL!HPq7?h6~+Z*()EBrlx5BWB_
Y!$qlinIPDe0b%AAsVA=_hL_`LX$Xnx*og36j_`G6rX$v1_A$H`1MtL3h@H8i<-$CmOkf!zd`VAD?aNp@P8QXn(*tepG)+93f)WI1a#3z>JEffb?N6w>iq@`)FWSPOXfT1jf>#;l?{v+IXl3dy8`2m!B!Uf9eV}6
`Z8gu(-gVF7VgKMOhERV!Q22a`UmA-{mPW5=0J->_)_pO2%J@-FE_xEADEhhZcjRk?*(>?q6fzzyVDuh&)BsJ%%RJGgZc>3qu8jO;|<Z4x#J%C@M9h1fpTxWVTcCstRwTr{iR%@IkY_h1|CNjwJYorhrvK?`t>^k
Q=0e^^i55+{LphS*AIRwUtp%1izQq9UW-gVgKYJKR^7qDa{62iOci^_lx@MuGx%g*z`vu=<S+c|3}kmQ{oF?3o?XBaGJ2k|B{O%c_7wFsHf1XO?1OGkMm{$_jow4oKg3wx!)L$+k+s!a7hUrw{Y?T7Pr-*@sjmgT
S3meNj5+Xkv{#mKY@$Ew$X_2iAEe$Q@VY+z2Y&J)Wvl7yAjZ0$audMrPUu|}MctR@zkjvX4;I7kNuvz02Y-1a7;8qKb5qCuhtSWA;cMk<lW!nC|1xkM0Ila@^H#SPVg`O~#TAC2YjPAgSM#7G@(zOzrKscM2t&j$
4|xb*^W#-Q>>UaI8IMVyt0O}Nmr3~nb2iMl=<|h?`x)o8x#&yy_V5T(#)7L0@S-CAcx(8&vAjzx2VWJSeFFS#OUHVEzfV<L$Xc-=Q|`v+z0w@}%kK@KUoU*!*4VJI@Zc$Q&ydIrITL?qJdVl=`ts9bv;mLH%reAf
bi-EYrP}xtc`#|eD&u{Kem#u+JA-`pK<BTa{78KE4D5Ij<|>b&CvK8|`Ag6lUv>;wjzNZ%UPwScu7ZYDu&Xn`@>a%{PTz|Bg0Br$+_XKslp)g2dt^cA+8P=b*ldWFP4Fwx6^)dQMSo8~&gW834dkU3lZUC$>@j%f
cgiC-VDGn)uPbz@K;K4V*H$1uV@Qj}(fSUXc^!N%LT8*gY|6uLL38~3S@_ybXzvU-Ig2lL1%7O1evkwWD!nemI&d<J{$0SYA6LT=!|~HPFh6UJKHdcnzg=U>W$4b;^rbRmZHAt^j(u&yZ{3jb*#M&xI32j#l=HFS
${&uR&I{|MTnU{H4kbqJuI@MG<ZkFt^xa4J9F5gF1Ox0n06oh0>0n|Mw7D{#c>*@MA@#opE^^_MEt!FRe%zG5knttxIu;t&gI`b6PJZU6Vc5h1`21Dj$91qM!EqD%=0|@9zKq>wTn!m-Rr-Dd+H}Jos|=0Tpfe-!
fjZ+`(LMPIva#_=#`_9-i}_R}<!>NwJ;6kMaJB-S)f?H2WNg<z!!|+xBU7-I%vD~cKYtFF@&$B3(dLF|!}l4;@Z<3PTj={O<--|I=oC{<1CJX}%71{xufUx01>(^Ub)n^H__q}s%QRcQ4(7tq5gSRr1di4q3$K!Q
5&haeRm$$<nS`Bd2__1oPhP>+75&_l5#;NMoebV>>AOAMz#9D;3RaHL-mlOfcU2Y!W7E;wUrxh@fTy$Af??41QRR>kDs)3WDEBD*`-HK+gAMD8ZQ7Gy@qZ(Fw<2@j56*gI$K_H!#~iL1y5|<ZN%$mT;z@kuZOG<E
{G{Je3YY2QX>`gDVD(wrScH!_j(%;SA2XDFWITJocRaH9$EWyE(0nO2$RFKdP~QvWnFntdk-tBFcb+zen9c9K@DDmGIrGDp!sj{2Ji9Xen~Xkwh&D<v=Xe{rED5g*g6CoIVlVpah*~S_W~~EN<$HT{!6E3=2`r6-
?(fsyqtL82eVu@hplsvM@U1d5I|BZ?;_T1GkDJB(D3&qL#9qyZxT|R6PiR+TlOaleh`q*ceF5&?eNW2KI4K#(SvT^U;4lumbND5&j!syi=1j$0Vn25JW-k2y4*2)z@#)Ba2()P05ucH<AM9n#gV*D$e~-+44*qt~
_f^b6b`~(@Rc!1e^vxXb`T{yR65j1Ze_la$8&Pj>_;@A1OFWJ}Z%KF%eUT0ZBy<0lX*&(wUl=~GVccuq#7|jkh+Kb|@&Ne;9tD4k@O7YPICSgqjJ3Acm3k^%HAHFnu$3_`#&#XXf26o51O`8bUZ}Y{K6!Wa`!M90
pTyK^=mmZo|BfMEfcCM&4Us{ftLQ=xI>(>9E5URh<)@PGMdmUmY5S<sqt7CnvrPFtbK;%wtO)br7<4|<wL2K!hv9jBoGEjIh11}y8Z>gzr?-_oLjOcfFy(pj<_C{0CYf>veOU@0C(zyl@XVynLWDSIK9jl3zA=Uf
f7z6CpnVy`+8=N$KZbt23_lCg=S}GBuirFf3vmDWmxlNr+T^1z-;hVyg)!g^c1YBn>`5EAry>|yl}WVx7PVhc3_rSk9hcbsqooTfB46i_^N!?w5X`ivp5o}13Cv;K=)Mr<nZ0)5xAFZY>YrI1dDv^MC--J9b21t{
F!$Jp{%c9vADyhZ%$qJLH-MFGjScY)dTH!D`pz8cbJ{rr-tLHUDR_uo&Bc7DH2%VejHh~4{4VU|7zR;Pt@F}uUT|{(KdNdTQ~r%FGM2)A@S`$%cRphaf$oq;evMzhmpp@zr98=o=!uSNz6ZY@+P?^o`j3+G9sJnl
*rXQleiFQnyzG$)^sgs=M``9V)sU^V$WR!VUP*lu;mu}gt=(K^E^;0Iy@7sDMyIXAJ{42ClrR$?>=62FHCX)we1Ak46Fv76Z5M(+<IqpD@P|F%q~RK55?xXg|E)T{cDZTHd)0neg4%z=p42o%UY>{Hn_Y(=(O`E8
a`g-T@EZ7;2R+qM?JGf(i|CqTq>ZGn6^GCUbD5RsqKfDeV=0(Zek?j;CVlqD5Bg5oMCG6Idkf}2$CwD5>><Psz`7QkjYJmT#~&{RR&Fx!sfCXEkvj4NmI7dBFud)9@4tdRt?gvWrtts63Z_hl7N21+*P;)9hrhi5
WK#xpv5p}IK+DN$y&C^24S-%?9Mxf%UtfHA{K`Ji=N<Su16t=}ytf$Bjw1MG_%Lbscx5)4@+`8j`iLP;Ae;^1`&Z1jcGH)?8FvlFwf0j(tijejjBbr&E>o{Ja--JKzhMqW{R0n5xdaUM#y9!_Y`p<f$6=SdF#ee^
w?B66&#i_CtjhOw_{m`41L_|Jokr4jUTlA5FqcNT{s&Ci7<>BAZI6tm+*&Z|!mpWxzOIO#Orj6x;Nx_3ShJ6i3+VCze#k-S8!_9I$0rFf3VBI|kJZ7^DroRBHZ@r33;6UFG<p^uEW$1vp`AL+6$T^og1OAc;GlMx
DVty?-uejNY>Je>ft$5W@c|f5m6r^m)_kACe*VpbxS^VRLjShV^<r6<c#ZVu`MnXkXE^a-<}zdG@8gWMAoAB1-C38st$4mdI&2m_naiZ0j|L*YLHGk>z~xKubL?xTECS{W(!ZCGoul;sZSXyWer{I#!L+gFIUz<M
qY;d~5xzzV^n24*rhFP*z7(AlgfII_cj);va)M7+^ec25ZAKvDY9A*NKA+*a4ElOahBY7jk>}j#s^0W}Idwk>UvBYRUbT;dpV1sz{!X6F)PZ`FQOIXB<C#xdQzkBjq3hS!wudP*W0@u2D;dv5?8I^=QWY7)Fn+7c
cs^=@yr7#dGZxf@7=cgl3HU5Sp7+7=TI^X<u<`I8hDcC;6aCx-{eY!-9GTe+hEE3>;*p{FK|M^FhmN&pzJIkW^GNc29c#)J9r3}LV_;6@acKDjZC}Ut?*ZQ?jWp#L961;Cn~j|QO#Q1<4AB}p_7#1Ir(ePR_9*su
1GHF%ym(G{WGU!#p0R!k_EE8-6tdhO`MU_7D>BD<ow-ab_=}#2ABkQ2o=IN~Fu!(=A^xCmm4dAKU19vLYu~|3u=Ol;ZOCQK1z*Zw9#8ol@N?Y@)?DUg{Ht}8i5SIP3A~3gmpKTA!jR86o?l1id+#*m2*$b-9u0**
yVqGhbtPoKA$BJTpRWdf$sTAhc{%<rvQ-h@?V~^Ik+Gd43~`Dv&%^&HdRfX3>C+_oUH*zk`Y}F*wXQJYZ)i6Hd$f#tqST%U{$jIv%qhXj34Wh`)|6A}cNFs4d7NcuH)5+x(e^oP#1M3X+DG~ggFcixo~c31Joi8?
Lwt%%{#6Ox36EmHNX(C>{0$ql5jr<!Y!l(jr(i>^L(RZmhC#Db^yA4xrZnmEGxYNkV=96&7GN>{MSNr0I(*QSN$_mx8B;z_JuSh*m~YXWKVa*qyF78N4Pa!flncTQaUNM11n>7TH|e~9xkeXLK8dbhPu_j#>`Jsh
0vS2Ezz~JO%`^DNGt^lE^v`41BX?=#)1jN*LZ>k|stz89p<4@~-&Qd{-GUxh{<1))SHKQDpw<f*=Nr$NGUPSnxU3<Psjm=eZON<FTH8S1Mm*QVR@9@8cId!2XM-E`nwk?X>5KhRdzI}C@lsEG0PuK<wj=3ZOX{Cb
e{M}Q<<HpB9@D`}DYXv?4bX`{eJf=Wyo>_-JE<4bBlbY+quBWk>P!Pz3G%o0aX0b%)i0Ur!Mk_B^E~Ku9A3PG5O<txN+2!5(cLw`;aa}0!uM+r#ulRMOAw0CuRLlk6&&RT!z<ubU;0-Yj6A~_J1N^hJMRrbM^ev1
=pK$vODE3{wDTSOo~q7@P&Nf6D&v`>WA{rimw6MJssknpQa*@zM7=T0GqC3^nUfw%#pgs|%b{mX+5(!Q8~kYmAIC9<_u)|q?1@@mZwMYjaeU+PT|R`jT_!N+t&4xC_Mf3qHE6OBzx!ZQL%hM9y%oCZ41Fya%2?4U
3&8M`(Dsq~=$N;Wa}?0iYA=Ygwb5N|u(hkfAz~@M>&ZL|KO>oO^}=_W315a%|2dv7Fy?aft*%<@*&*c_z8_NSAm2bUHNSmd%5-dFZRWER6y0gF`OnOc81n(>(3;7>krC(;@Z131v77M@g7{t0CA0C{ZXhooU~|4?
tf$u*;s$lRTEZoIqw`7|hG@)OZ4k80OMOp(--exqm<->SpfA-LYeyzqOW;FA=B2H%R}1h_8<jTY4QLR0(Ic<JkHyewIqf$=XDmXOEn&Vl10IYi?Gg{-GrSK^9(fmx;#-Y_=Z(=5ui?*)NwDPX0F3$q8}Q4|rkwNz
7^cpcpWrWYF#{US8!W_o=)dCNdYGEaK%dF*e>eSm@}RYTcVVC*I>G0Lj1My?bE$n(Fre1CPhj^yK}Pz#${Yrs6nn)GeZkv<<R8d$403=f6Y4xb82J70Y32uDay-uuGEZGF#gzX2!7B2q)^OvIi6YP>PGN8wx_*Qy
UxQ{T;QAImz#H@l*Fpv&!{3iK<#On<8|=M||5A>=6o-e~scQ%PiC5<u)Oro_U6%4^#~LEOA3iN<s4Cf)0Sw0<Xhr#@&})VA3*dz@%#^oy_Md2o2JpM1UT6OS%v2-n^;qje!C<=xI2o(fY3SE0v^kPCJEHgftGGm~
IoMBZNKfz(%5OkZd<fkY9_Mby-YzobG_X7DTT?zz&=9Ne$-iOVwiUfm;VAP%`ZFWU5dF{v6%TpjXJxTX@aj@K>x@}aq?EIsKnA+ve_}_w&$s4Ke)Mn7PHWF)HF?6(sRtiIuYr||(D?XKQ@#$-dhE66a28+d1lTGZ
;1VrwdZY^*qx_cng!Rbf6lnSmGIyM@9|XgTO^<8=T|7yKH~?M}=Hd&gJvipdZy^gw*wkLkWkTU|5c>WIbzZ=anzjdB$y}u=cpi*C-GLm1pzBva^LOdTLc$h&no`gp4iK(H?{%RM-!lFOpzlER_p_8K%N%79`Nl!p
txtko{INLl-2iCi@K4{OzGK+RJ}~YLWa@i_JB&H=dU&Ar)yCozR;X@>i?kg|pT~fYFVQ(4LH`kp(KqPyAHi-xcvUpiB}O7!Z=iSH0xwIuLjxw}W1&lb^1QuGh>~jUmT}I+sf$C`zap%;_;LEx99d{n&?Uw(=L}3V
#60*?0AHh7KiWd4N$4>_`Geb;qciT4o2+w**OB1}WGr_FQ?`X(hYjX5;Cd(ewKlY!h<$$GfJX}K`4^8ELalXt3NNl8-vgo1bL5$;j+)@-c7k^2sJp>%^ekh0(zMPz&Wj?(zsXCVkL@<)BYZax8)6B3+l9U=g>SJA
zx)^UF3rjE<M1W%?+>D1AAbs81pBVer5(ocrHBlLPtQV!Fm%Zo{DCU?W2;G<S<EF?P)915UA*29CmGi~Xhrp+0djc_?4**nCjM$qe3@G4r>}lB<qYP5&9-~wcx3Ep>_id9w3$2wslO1i-kowS@%taeE;mO9{f_Ql
z}V(~gZ!d97VgL9fRWMoHbcSsDERp>I&T%&xP*c!3+-=0n*+*ERco3Ia^;`+tJul(vZj3T3v|r{L(G|Gt=pUqW}ZVGDd@U&$k=z_qAhce27DjFn65zMlu|D7E`9qBy6jYYw$Ql+eecNkIB*t5-dEA}OdaL(jQxQW
>pY@?fj$DJzE3yA77`ZW7p}&hC%$S*b#`VAbHwS$aY^zwqVEgn$29o%5p52}27ZF9yvR5%L5Gc9(9e;ktio?EKaanFviiE4DF=?kHsX79!ahgPk828d%wrZ)&taY`!|M{rQ8Pk*`t}0$y8-oniM+f9{`-?B0z5~6
uTPn~e2qN41CP`^`84`L&3ip+jR?E6AO8DO=0~tQ4P6?G+#Lg7{ogV~MFf2?>GR(a;$7<7R-Z8;r+dMNpPHW{EB^3yCVI64dS)&D$M4v@4E*lTY3nBa{ergDe!&26T7-5N6*k08?CPgoO}S;M5bBK3MraXBo;6KP
Ssb}`0k{D2uKgO@$XF_%^VD1@<0VrX__yEF&ocwSApCk1zSctCkDaylod!VL%iso6D>gx&qlq3_j=7pY-@ky4ZRz*Iuh0qfXCZoF6#m?_${Df&4)SYr4e>I5+h6G3N2#+UbD7%chI!Do109TpmL<{6Baz{v;N~*(
{70a@`=Cb_N2Y7xubg;^aWe;N3Y}|%*{<l*zSx(kTkvPW)0@n3-Uh=l@O-<+lzHj*OJKei^s0#Cy^i*VVt=<jV~8$SJ+c>AzozU2zQLLnLe!_-p@iSZGrxJ)5S8J@G-USzbu&d2Gt_w&=0FFSlt$9;X3FoyuQ`I;
jziyGM-G3&*Vyng{yKOZgltUu)08!tr;JqRN2XH;G<qLJaRAwmLeAb(X9uw@CurY|{`eKemqxz|qnr1tvt$^`mOof}?EN*StbnalbB{@C9|l|U-U{ZJjBhvcwuEs%2tQJ{nbHs3yu(=Dq-_KLzT0|*J9G}dLO<p*
C24mdbBQSM&J<8QFd07M=xhfYGq9nH*5aqD{b!7QPulzxT6BI2--mqdTHv2ChSAht4D56P*Tv9JduHL+pf}nQ`Xi&~@EbpGZ~4OldL6{qNus_A$nItQM)zS;)<VX&!spq_Uu6E#6O2`4e5cT%-=O!;b%#!s@LBLz
cF@LXe93)as0ZyPf`bjv;6o;NCy<3p%*Xa&ciqsc0#2GbYZcen5M%JI9s+yY@FUKEk?v~!0XtHLxyBj#Cjjp>(w9=l7qqi<qLlfNgYS^L4$M`WDEiQ!0QlRUag9ZWV(I4*(tjr3Ioj-_&R5_d{RK@-e3xgi!LH9t
nH$VRqW4qqy)kccXm3N*fEK&eeyrNtD`o8kJ;s<`LdQ*+jUG^Ex#`Cj$nL`YYTf~DdgF(Jld9OuV)RR`zxG3}%A-Ses&fJ0xEy}ts^cCR2=63*w>l?w6@6EUa?dt2<;r1T?>JaMm$}fjxsbaA#?k{`UZW2SN6?1S
DbThkJe|XMx1&!kg4I!zt$ndnbkJyU@oqg+ZdJZ7yq-kAt3QX$ZHe9nuO|muYjYEs%NztVarhN4Gk5p{#`GlL6yz(8HWL_IKIC0ow$`N7nZ@^Uu;)VaHqbYO-<EZ?&e3(DFP}4>O=>@j=VcqM^Kh-v4Hud0t%F{P
%#qZZ!3J<Kn7kE{sqqWI6!Ke$ydyUlqSYrtG@-vez}*D$4^nISwABI|wFCzBK{quVf^FH3{6of~*fJCOd)Xh~k@?}b(DplMSPgyk89aW3c8B3Bc2j2%P!g}9b2`A2PQ>%^&juDZr3-ug<$jOcOrMXSuS&q*!N_54
Z0hAeL(GH+zu+ss4qsByaev`FsdMig=tm_mTvVOYq0bYrGu!F+fIWr?!Z%1`?lb~lCxre@2DAOte0C6i2>RGW7v#Hahza0263ixop>^a9S9>qaWz-^AW3`6Hxa-1;{>Wsw+W!MnAAs3_L56q$9W(1?L)3+T31G+%
UD1zm&BOQEuI7r!<NGfeVkPCzsdWwL+5Rh2{)+z=Oxl}_!JzCD$j007cnmZg_=+iKD}M<Y=t_Sst9?D%eGxm@ncs3T&Jkd533H-w+8X&D_+eZJ!F&<=#dKUSy%Zy{nPpL?U%Y6_Q1Gyp@Ho2t20qWPjD6WTYn{LF
GeQ)8!IX8V_peV3q3pHV>KsL$AE_tF&sys%i;Omer@8UFMq_}>Ekh2!Men|7i0A<37R0L`a*5jTZ7e+eZ4&+nG(SJj@{63GlWA6396D|<^`$ZHnM?5vv0)!mPd)0-OMIC6)>2<_Wd10+_Y3N~IX8QKf9v`tQ(u1S
DM$G+)LS0>OnAW%=cvCZ^_{1_2dQrh{$oYzdVxBN<xpQ}x|Q}S^&O+0?qF~uzCi#wbI9|CXwP_`hVSdCuP1c$pCx4-Xt9&<UJmsIc&xOo;5rc;?Ihk$JRCn@3-KAA1I}6LO82ULFyJ5|y#N~7>hss}UzD9e9XpAK
5VylFb|v1$^IYX)#98anKwI)CVWBvlLw$idzCio8D075Z)%_fWRuXUH`3mt8;@8Nh&c!HSUd?yU-J^ed^n6Y2Z;e#)K<KT1Q)SiKfVw*oDzblYqoqOEfX>^(a~D9FLi`d$F~Oy}YoyMJtF!aQ04Y7_Uv)mO9?va!
9yrD7m)e8cPuY|FwwBP$QvCu*2(=bJRjq|lpE~o0+Lp1DoBX_#>C}fv$nL~_cpf;}I@|oa$GS)LpZ-zjxYDI{o-0k$xS*!DT4O*J+@aw={iMSG9pE9Jc(yv%2i8UtUsdPxh_?}crrX8El9(=W<Q`a4*dMdi!dNTf
j>uV2;-`3imsp)kIY>U2@};G<m$Nm8`hs;Fq}Kk9sPm*2_CFx=Na8r2w;WMt+VE8^H%s7-%Hsc`f9g!_1$B;)?`jUJ_C(6q@~rbIxeCaER-?h$Q-nE$4-89xS0;p#`51U>tnw({fU6ocpeyk&<Q-4kisx0t3h$>N
=0XU-^iDoTSWozl^vMKukDw6sEuucALgEdzR|f7IQa+jTO?mD@T!iP>iT9EJ5cREc{pVv>N^6hZj{P*vGc=AB?L+>J`u;+1CBgrF#0TT7eS(d|M|oC@i0W*@Gn(h;)taKxh4;{F3hVDs$Lct1&GrGX7D>F6=TXGt
iNDh0P*_uX?$AB3c8c~-Q)V~uCgOI~F_-u^-QO9+!<1c8>kG<e6Q8|D|5P5PGg8s07XjB%G}FJ~atLJylx_>oiT0*7=RZfds>*>I<-5EM6HbF2rmaHVDM>;fZU$GUi5ID}w8ZH=mqLH`Q8peusrFQl^4lsx7o|(J
4xg>oh^enX^{KhTBz2FIa=%c%G%?cy(U<z(RQE>I8Xx6;Q}^xu3-qo>AM^5P-K%V+(jh7Oer$-=CI9rJ@>kO3nFdO=PkU1HK3P92zNhDa2UV_-w%54%QrYaaIv-OAc}rtGHHWgPy6?(gNYPlzrGHD;HYHeN+_$Xq
VU#U+mM~FapYSzd2!Sc6cvFunUDvDVl>07v;9j&*<GZT+srq|8hx`gMO5eV(eTq=RWQAu<lOQsveRj9ndr&%<Fj4J&s=G;~S5@bX_-#AS{fKXBy`*gE4dtKcvM;H<3UzN-TK5{6;t9nsB|BTxKEAfOYES89r9-Gs
-5H7}>>@m5T6bS<o2@XjQPW=hmw)upNnvVz9$;PfzUxQ%D2mQSg|#1|z9(t_HC|&@;ZN;Rw<R1SG*@d4#Ic0M$`9l@L1RP7T^)itJH%At&TnpA*Hc>8D}Me?xmkq2P0ROul<+6tdn*4!`yd%wZqDg?)IP3~$5Yxi
ZPC7uIvcLerOh?0d8D!j=>+8uD7`vWx9_j@Lm`dj<GLOtTk4FPp~tG^MBRN3hInrhf1}RMsWYxTPbdDvfl2joX?myWXPXZ$9j9o!nyPt{?vuw~^TDO%(AH@wx_^1}?}fD;%jaW*q{DtITB&|r(?RhiQIE}|X^^J#
<kx&Fr1|cr^-ikJuj;(5>rj0zpnZcpnqEP=KQ3L)_9F}}TT<&9e{D~T>AtH_SnK9=U4M|KQ=pDrx?Yc?FM*m@A-dlw8XvcHo>Yen+kElUb>xJ5)qV-JZlq-(x8|v;Zy$wLsr@!$#ea2=^D!#xN&Jwe;ccxuLUn(X
Kclc8spi|#IyYHBV>Y*LQ=P*c0HM;<Jve>#=qWv48lrKkXjxp#%^ZCWPw6zZHmb1SR?AUgt?!j?^C)^rYae|JVHlyTw9bPhYMEALlnh1aF`v_RMfv)9b^p$4VD3_TqXe}ttn});+NRvnv{ZCb@1f`<ET34dC+^n2
eXskbXgURYwbJuGL;2Fg#dyx(`&nI|pO%GGEmwIQw%ycx^w)g%XqoVL*hnJ>f7Zs26GurJ|4ACpw{?G$WY)*_e-;1s=rQh7YvI}_IHBWXns)i^IgxJ1^uey(uLO<NR4s2ox@@5SZtEUfSKD<+&9?*Er#MJhr~9P(
w%?%-3+gg~8uzKXK7WTy3*AnNLq2UE|C*LVyWLz`2OGM+v>fCpP3N=en&I$y6fGWAXNw?2Gt(OXUc)+TrshcgnnoE~=LU-VpZlNtpZlNtpZlNxtofAT@Xc-CGDF)q+ebAVzKHF=xU`RJYCC86)M+~MW$3y+cbSL&
lO>q|ZOfJKc}e^Dd2~BPbzfAT-P(sy>$1zWZ**SIVgA&4r1q1NwI5qhuY)9OKjDVXXRm*s)AhKue|c2bAL*C_*?r8V;~?!n2l=E+hri-WTls%rp8o&arvek3(*Ud*@$bYj$E~;_&zFg-#9M2TC$wLi=2&~nY29@V
WuB%E6-N-q?3D6B;`KcDB>sl@aq=D3{<^7geYbVtdbEFxGH&9v#FeOH32{}P_Y>zPZl!(XqZ-SH?$N&sdi_uN`d#$gH%9+fK(9gAYYo1i6Lj_lAzb<OfL@)4_(q*kby@Ed+O1`9;$&<8;(OwL<Uc{Yhv$k@ET6on
nq#VW1ew;l@hHl?!?U`7&`qstQ`Z^8^4pazIH~vF)~NRy@q0<)!aO%3ewTcSD5mNECF{Z&j&+m}trOLJub5s#DD-dCcShYm1`nr*dlL@>YmXD#>8pu5YOL+hZEm~=*4&hNnL26`M-X59Mat5|m3e-SIR2P*KXj+o
&8o}~In-y*e=pJg2bBF=%ft&5Y(spI=Mlt<RJz`)*ru_&=^p)aY298*ua7wQfP!>Lzsr7{I?LKvoq1C8Rj?9C_+HIFX*7+BkLmg9k9t3DHgOX9pCm4%pP!&id5HM1T65ty^)4dyt}gYiiU$pAJ<lIOJK(bB=}HcN
r(6)_zb97vbMiUbs7_yaUPqa7)Ys;}WIxXNajsznJ8a}X{V4r)9R632w{TkLxb;4SsCWx6rQ@wNq0?I5W@wvzH@&9nXs_$2LR=QC6(j!XyoI?>&RgreM>W=@Ubnv+)+)zab*X+Roqh9|RY%@<3%56}S?gW#x?lc!
Px)^BOVev44+`s^Nr+z87JA(=zxG9PqTw;UzOB}x>*)2Vj|plYx3S9_ladRiZx@5BCB*8z4XcTN<2iM*^?tix(mvOEcb<B$gVg64gmrh}B6aOCtiCFpQErNb+uM{^XEquTtM|BdBVIthg#Qw~YdY5KOzk7u>&b=m
_k90GeTmv<J*j<JKkaMU>uEO~YxcfnRk<k5>vekV?T}+_>ZZn0PWy4E^g5lr&aZS}6-S?J|JTf+tZGx;0k5ZR?0b4&SYcT0)ppSK$K}wedHx6cak;dQVXxI)ze|3#uKS7dL6q&2*4@-W!g@DqBJoes^1Hg3)*jCm
wFl#|_J7p7c{>yT>9Jx{(>tH0|0caAulCrK&TV8}pAbEiufq4uYJHoymX<rUHm&YrY*Ft}QGN(Py_Z<6e@ANFc3aEl=6lS8{@dn{PMP>u`*HReA{!sJOa<%T>^0^yYM)>Ee1x)!N2aybs`yt#+h>1`jS9qj^*IH#
E?-{x4C?%q)~jj_I7nLWO;P8a)%$w->V@>dM1Ayrplv>H>HYPRdOmnv_wR2VtF~PXyfq<N<6$qMA<usjKkks(K&_uI>-F{^J<mL=`+8f~sqPt^hH&4hGdgNLocJ2g$B4hy^V1|<r=K2oqGLbKx!;ziaqOILOWlrb
Z<95@oO=q+weD2C=I$r5&PDm<upf6suhAdVYxbM;Ih9L#9&yF7zHaY(*kke2zLrzJCF*h6d$fUC#^W4o{VrY3-ixs9qP-`V;qWbN+v)F^cY8EW?bzNsaPG(1^bBzHG2OARV6S^P`)=>8<fJz}dOW%HSZu%jhOWbp
Lct`ac&zuVmZE`VLTQ(^pJlH>1Z$dj^nOWst&<Zp%}Z%}l1KCS67{OH2+EEtzj6j~71O#yqRs(b*EI0g`+ACh^Yodvs#>m^>Gc-HH?`mV2ZSj|2qf)A^}apANcH|DY00X+|9esQuexsMvaVyF-j7q*SNnT62^$Eb
wJulhIe3TgoW_ZLZcE9GI`>&$+lC{0oGY}vDjMuo@<QgN#0g3k)%)IfR=)N|-8biYRDO+br){@!7NqGM;=r76=n1FnIQPSCotUO|RI;u+)p6Fw>Hh{e<}Sze9P1}NpFg7GL%JV%bejPVT)7-=+WoqreSl=GXM*&+
+-}d_!}il-_jCB+C$$`_w$<M0kJ`sQ<dE;&BJ1o?fY1J(pYT3IWba#hbUAws&pv-)>y=<#hrKtL(|HwpUS{hndyO$sw_Q`cH;sm>>CO5$bx(@Q&Kg;LvVFIJ`^#4MKleZPKleZPKmTF-aZcaDInQ$X8@~H-@-F*q
hR+&?={PSZedYoG?tYxq^Mo7Pzsse4+*G}`Vc%<*N<2Zmla#PjuRVOJ{fW(vGg9`Myih$4w|#C^?@fo_uFi_pB&c;Tx1Li~(*98$UCwa${{fCTm(R1m&)ALoF#NCo#9ze+Jja}$IL|rj{SpRo$TcY&5+`1@_Rp^B
bBsdoecf%{HH0!(sl$)>PvQ+Y#tVppdA_ah27RpOD~B{*Pu^o)IEco|Qa1gnRmYMe*1b5@@6tT)C4R**H&8N_)BQNxhgEZjx!T`X^C-3E)!(rnS5VKla$29PqGe63gQ)d~Cx}}jWa_>Dw-CPm2&Z}%+XZ!x?Rore
;<{>GW(sq|0aEswVy%DPR{MY+YwQQ~dPhmhs&n$D`g<xK>s`i^No&M&u_@NQ47IMT^oLp(?ydGm^t!N`uhsJW=dY33b8~xN&Ym0D_v1qKdhI{`RDsd?j!OA}#$3`?>%Lrho=cFP4o*JM^P_`$P2gA#*s$lT+bEkz
9jnw`rLETF@-yO}cvkN}c;kq5$2dc;p((6v&!IkhJ-0snC{90WYV4~z_8hVLTa@$!`Zq<->-Ot8_R)LvFJ7NJRnIY+R@EHxVz0jh<v^>lT0Yb}$V#hs4640lm{FO*e3oSW&8j~r90#tVYDjsCSiP@*1n~<z|M9%F
hEZMZ|E61GSACwS)(<JWiM)qNuStDRQlEc-`kQyyA8_B1@+FDYySCd<Pjj9}5vzBS+<A9x#(zF`O~?H>dtD(w+s`~A>-@?;{oF)vl>rCWiT#OxJ!0V@<En+1IDIcU!MZMY$L?Rehu&40cIrBQIAXnr=mX+w`mU(D
<2F(Ecfa-<j@$!l3ACRUXZ7P8@teAiefnPCva8lP^;~+N#9n*6o8DFXTdVXwfm*Lp=h53a_9pCe=Q-U;DyQkM&Mj<kS?@WFQSZ4W>`AfSG20Ogot<pm>%2VKTDQAITmamaM}MlliHmBD*<<letsN<OsP1R|jesP|
x8t`a>OFj<HQ>36z8_a-inT`mIQ4z5<be1Pxcx&|?+yA-$F8k!Z43vCtow0AwZ8gy&OzkSwov)3JN3Pd<Bm1EM92M-oNQ<ly@sXkf~mF2HIBW!M2(T;yPPpsxILkL-(ZKIkmk4_m(xe>MXP%jYF|~|lT&}gOs(?{
7S=tXVH(S6jy;ypyXb*?(MIXzE84F~(|2!j%BTDebtf-Eos-kPh>{C+S4zEWNv+i?+^an?wST<awB9G7=-Qs&S}UK7=RtbUMAcbDx4l;1n^OCY9n|0FAdJ<1PMp4fw_48)Jo?U*y1#K*@5iZg5<d|Jn$|l41GU~z
GWxsb(f@_{qf7kr`*HSuoWg!#z4vv)aX!ty*Hd0v?>Z}~@9L<^za?at*89Zlvy`?Bt<wCeuJ_~A*~|KR4ySm1Sl{JM(tC2Pr1fr{Zp063jM)1?%08%j^A+^I-gUh{an3P5^*0sN`<~R_rBe5L6eHE&db%a7`<fTD
A7W}bOwhiQ(i0VRAKPnRLOrYZnx3YkPwT%0qxKNu)H|#EEc>GRRYG{5<MiBRKQ7&|U*w#Z+jHKW?#J2p=t8vZO4j}N*Yj&H8|j$G-_SZSS?@R4b=r5?LbUuQ>$$*feRd&1=gsBNZ&K&Gsryn$WZloZs_V4x)8z7*
L)&|~d9|%neO5fnuY-L*&hBfVZa45Q`*Bj^#-6{YIL_|cdj|HMHM<}8x*un+TNKka{G!$^%KuYq6NMqB`unGW#9!<ExLXAEcTO8=9A4Bkzoq*Uud!28<2_FQzD4iBDBOk+l>SL23>VfJnm(p=H?*(jN4l1~2elk6
(f96ZYxz|A&;A?9>fEGy&+Qsv-G?j2_wM?=p|N^QLeop>Y_&%6fYz;v+Sk9JX{+c}&anQ5X@0^0HHTHQp!WELb>1UhWAdif56$&@%Q3yz`=B1XN9)z@Frd5o8$4<rXjo_3B6wcwvhLj-*EF;5#}(3;@%WrY_Y>at
<LtYfciWG1<**-@?6@D7@h|SjUDosX^Lih9lhzl1>;13OnhyCK^Avk8%E)0qE<yVfX^#7G`Sch9MfUq~evWZn*5|0s>wWeux-a(Gz`r$33h8<R9eZ&0eq5SEPo-<!AoUn*nR4Eb6FM#3A&Y5uv5$5e*R)>Dug9j&
@#cXb>hJxjGh>SWxz*pzBIMSMs4`bI=5O3T_kRC#|8xIy|8xKIAG{xD`y?KRKkvIAXa0-(al$8`;Zxt;`tq+n_IW+quG;T!@aVaYeJ1IY_D3%1I~ewwpZ&gsKu6zFv@d7Bi^TS$>^VS&-uv63eG+wEZKu8?vQ<B)
`kcoLbi~0v&;H{6{kZ>YpSPJfJj_JnOZ7LMh;QQf4<sI|)8CD^&QTxIzUgVldG?(4&-zoQ(g`X15w|A(V3(Awh@a!Rg!=pM7p!{~yS3b@{fyu4amQ#B?Kh;%IO3;>|E7OW6TioEEb)+d3&%&buX;kCcfDKx;<XGZ
%-+y*wIh!8Ks!CB^ZDw1Y3hCLY7b1kuk5sbUtcx7-;t{2G*!=G?DfM8$GrsmJu@o4t?y}U)bEEn#rJR2`-%8%q}CO-uYXvtuRNgF)b?qg{<7n&;D5uquv1qHpSj?_yT9K=<Fz?)Nf_T0tQ9A2#`8te%U`hW9oSgg
>3BC<PFTB4nTFJHg7|gfr<vrdci&&)S^bUm`Nyq2h(EOc{aL>w$G1Lv9k&7PpE+**eY0TtRfRfS#47zS((_)h?l<h!^=;Gdd%4>l$p+2yBYNE;%CT;3uixEtyywaJDW>0rx)0)?C8X$eXtjQ@P-89GaYy^A-XlGr
&%7Se`ziLB`5Mw%XZ(?R*BjP5fIj3oM7<AC+cA3`ca2_m57+x3KWKZjMXz-w$^VYMWZ$zpuKxvoC&XJg7)jiPct3b(OZ+j<b%>vhx7Kj%yEaO{?Y+l-m#tsB5;q|p1lFR6`|=z@to~l)6C&&Gu)^BvdthxS?H8p?
Z{44-=wBt`S9uO1R`309>FD1P$9tG^>Yx3dx9WOrDb>+_lGbxcKIir`_hAU?Z-%LNRvk30_q4Cn`xj4ZeQK{YUeUTYM1Mb`*8>mhGwy1gPQ9~A-3?WDSrXL!Bfd}5`!s_@)?F(lPbc;Ihgy&OTl-CC_1W(t+MfJ3
>0RN2Tk${8yY2LPY`E4N>-D<7(CPMCT26ao`E`5tI$@IDQ?PAx+C9#I*U{;P^|Rt_P5nKe#zFqOw5xmsbszpwLT7DXd+Pl&wSL-GuVdQleD<0CfA{03Wx`&wym6QJRYt;qw+S;ctiNI0lJD;ko>O-=HQugi9GBPQ
JFDqhTI(Zw&oJ4s-fj2c3U$4t-n~kuK7^fo@8+`30&UWCzM|K&59>8@RhL@7T%hL&-|GFHqgr<CdrBGqhu&BDPd|T5h9^^?*AyYnPlm@l_vE>gY29-RRqqq^v+gW*(RV-9U6-Gfjv#&mW%3gMuM6=;k*^r_JWF^D
L;5Nqi0=ibSnK@iZ$R9j%wd>Ri@fUZe7>&mjWK;h-F2i6_4hDN!uSRVL<Q1!Pqxk<l%tLS!bQH<q<`zw-;-DVq52!$e%2jG^*2{nDjvHmy|;~c0R5Xn|C&<w8{~`CPMT_4{ry3;$EfsuYs&xOv22O`UdA7_PEdC{
ztsBrMPc2+TO_T&9g?VNV(5K@44*lApks~R_g$93BI_<=vd&}QKT6eg*!Sc7g!lXROo!fc>biZ}--^?7kYDvVmA~|S`Ml$Poc*p=`|Mbd@V?I{9Q$eZJ2UM)(!U*hq4s*dbD#0Ho>T2`-0QLL7#+{yj!}SvJ|3U_
ID3pmv>h*~_qJ~6zSwk5cZ|(>$0*|-can2E))Nx-ecnx)hxv7T!6NIvoBiHUyDfX}lM76?Quo!t==TJ5W^wRji@slz@d5*xPiNMs^NN&J=aZE#yK~o<_+gmbJkUD#*oS<DsAChMDKcbMx8(C}!UFP_QSbhv%w8B3
rOq}||0t!C=~Nr_4oP)}hry))s=5%i8tD(yzkc+m7Ih3E)Z+Q$$<{kq)cv}1^lPr4^)~|4IUaQ$?Yhf4>+n2rJ^B|(|DL99wMVUZq5jUMdS84+)A}1q>OGk&J=Xi)>*+mM#Y1(+PPL=XWV}kePRSc#nVuskTenf;
*}kuwsPS*_)%t5bIPb(c<v{wJJ@>r>7v$JCa^9UwcgUXM*o(3;6X39a0S;^i3h#Hz+UM9(eeTB@j{Q)3AKcHzjLu`fTQb9;CjuNeKB?u$z7O}K<G$PmpZjtC4t<c8!+xCfxf7S7*V{7mer+zFb-gsle(3ES<fw%9
xz(IUy~kDgJe&19tM=%!p}M_b&6k^wHH1{h9Y~kB|GEFU|GEFU|GEG9&-fJ8cDkU*I@5Do+f38(UNqZJ4-($*we&d7w%LDsAxQhxQrDB_c-Ou2odA9g|HkQ)-|JIIopGd+GcN0Ip5)?Ly=P9HHH_5uH=nk<*YsHO
>*r+ckK5}>cizKJqkj7Dx~g+E>YZUOm(_QBt>dOHXTSF%LH9XP&&4n3dG<}m{J?o1E=b({e%$@LasM|ydjNzA8+1@>=|>&u_VX?so^e@Wp$=!5kf_jUst_vd;JXU#q!r$oXoU~>O@$?VS3!YDimdm%?AO6|+!eM}
$U8|&6~;}p!lZsy_)v$xCR$;>4y~mX)O&eUQ1^CJC?u^=f;1IA_OpUolT{&#G!>QzE2wwqsjz~+sIZOSRQOxZvCrucZ(8Ay4mZ?%Pgr|(DwJ36_#>!$RVsYsXN6x}R!E}HD!dPERM^aS6`qw=7&6fcAM%?DU-DfA
^-ilqy}qr&biFsE{+@#hmuORkt>jhV1sx{zvqE1Tew%28**Xl6R<Oshmocc&Kw3eqU8}I#Wrbh)O@$`3rNR%w3ZJ>Ga6|o#C4zeIh6+FGc~U98K7W9+2lPIt3Uf$PLH+Gr71VoSR2ZUzT36hu--n}u`g@Qn41+c*
EatlkZ%QlloM?rw`R!{5{nVQNHND1pR<FybV3=0;hQ6wBnY=3W*Ws;xRv50shKW|N>wQ^TLEXhsA+I_!p>U@|De6?=IX^4J(UuC=)!K<(%Tl4JpB2)eoeF`BRR#NREd8Z}O~-h>rmEgSrGkqxDwL5{2=Q2<j1JGG
Si#2M3(!V|3w&3htF*#f6Rq$Bzp1c@?<xeU_x=z*^Rt2*gR8=2wO^;!-DyJwTRz{`VOBpYe5%9IiB?#xLqBN+wXdhbYU)toxZ1}N*8A2}IIPwyUDn_2P@ye(R2YbnQsMJJE2wu0s<4bcst`>dRT#l{734@`lpHBX
mYrpEHM*YZvH$Y82`%ck9$qx%{RfgR4Qlk^i^iygS*7Qfo}Z_O${D-1&Cl}|&l;Gq_M>w{FN7}6*Q@*O*n+)MtG&A>_1TmLost&5wLAG{SeiRA%rB$S`OoL&dC^>6U_!56k33qlrD2M-Vpibvn@a;)B@}G^PT$wf
n4s^H1B|x)do3R_CM8#+a-WH2@3pV=din5*FTUO^q0YHtAFnF+{W&wGZN{gr6)EkK{>ooJVbbQXuS->^db0oUo^hwr_xtz09W2KC*Y*^X1?AtRPM3Lj&F2}h)2Ek?5iiJ2K}#BsuJh`R;>TLe`MK!hL%+K6LB93p
O8b47`_ZJQbLTG-bgIqrQsI4e?qAy=;1~Y_A&I#@d?<fJ)y*UF3~#e|%#O3K7mAa=h;U=Mt7fvlnDE#)&z?v-Z>)(woBU(%^NWY42A+Jh_nH-3Lh>8!uCEjCu4p-R==FC3SA^`zC|a<m`9SC>S#yLOx#WDKl8?RD
=B>c^m49!z7%=9M%QGhQ-27dMJuxfCO}Y8(19QyJhs%+z%WT{*Ip4y8E5;f}j|LA4?RGw*Q~BRkH4aODsA<~)gNlcx{FJ+5%7|PALjLfqYkle02i%brzOB(BtyjpG+h=AZfBX8WLE8t1{1u<;!6RwI7rHuM>g8%X
^w!|Bl~R5bQ_sw-74Y1LNAi^GmbxwD=j)H0YO=X(tG6HP7&treO7N!J9c~W@m9mapCK|~w(Z}DEokewHo}44U^=sO^W8AZSN|rk9>LI&`CHs$`{j14q%i3)0e)-MF^~TA*N%<a*X!P~NTRKGM^$*RzQsgOn;roT#
&lH&(^-GP{j3@Gkq}?d?eCHu^g7d`Otm`Tr@OyH#kf$$%eBAWr$-w?0GcNpn{YG+-aXn;2T5ZqF;G#*=bf+%#yLw@t=<YwklTzMz_<WD$X8+(6&)i(alE3jUpISR;xPQv6`1A^{HM#$8`eKtg%j@QOpiubtp@mjQ
?P^-D?05cSUAL3FdY+f5{x>rU$mh-KVwwmE9J=vly_Z5JEI%H7vA~49jl@@JrBZ(IUn3urqs^zyhOW<Z|8?cDGRrULFEMp$%@TVK+`9Ur`Bt9&#^sPOkK6c6M96kVMdPXwFWY$972WT-=6CD%S9_jMe?qnl9nqqi
C@GG}?xMS=b6QJtrFl8egcI)v3`jT>GBUO0#-Q>?<#qXt*dvb1*UUf6aiW`f-8ldE<+!uutE9c`>D#2!A6LR&^^aZh@{Zd9Q!|QZ+`d}Ict3A=!V4L1WK@-fT@Q->y9zXVYU`WfXO4|K92fNNnJKqJGky+v%P5l2
%@gT)+{o~(yizW8QY9lI&Ar}iKR4gmk;&Wr^Q5iv?{{;D|IIbQ3m31d;tBC|Pi~QsB!&cCcbztSi^+1Ej28Q4a!MY*<DPma-giIz)cOnUJZI`J_bYOHy6Y{x-)XLVVtwL>JiX-P^uH5UT+eNMd1YhX&-eEHwrPcB
XZEDc@(a9O&{Zg-zPN5K6XVmq_kS#-SkXCCir08KAuiX}fbBJU1`LpIWDE-WA+4D>m@>=ns(dl`2-nt1<(drMxYjTHT%~#gWn9Yakp3w}{aUAAkojG?QU?S*CBMA9pg{DQAyv!XIww~cuV<VW@#0!QwBJyp&#lb`
X65ZyeAIEH*p<gp3KkQU%y{F3+0iI&&L?kzCpP!kgB4x*0y-M;4;l})EIj*%jh$DW%T;_^=;@^KVn|?2a6rHqS5Z+mq<Ovyx0>JH7}&A<zNK|MU6Ml!^}2F7BPzX}|901*jP-s$1$VxBA@3Ta-Iet(KCrKRMvYu$
L<?gVx_XIx*0o!%l@-j|el0w2%I{nWa?5Q`a%*|Z{3PS4^x}DkVDakt6;4W(fk@X*(JXhGU)!{Ci5t_?#hb2-pf~-xxy0~Kg3QE;1=`&D+4wSFdH*Axx#_P3b~4%<p0q0IgG*L1CViBc@cFq(H#!z+lKW~xBQwbJ
xLNt=?bM&6>xnNf=D$)U^rt_?p`kzDO4yuwR^HtB;cqj}T}=o`YnoKs{c6dGfEP0^)i0SoQ&tElWqh!q_Qi-YV=JF7IC)2%a}V8U9Dnuj3^~Scs()ghhXZ#PtSZ_iU8~mljORp&ToG+@iI4N|%DeJXKDn&u-mu&!
1_o|RS-K^r`4m?hksQ=B^k|u`xsKgBa;Ct+D(9XxJC~~8>crk#mutm+C-y$F?BbJ6kHs`7H0M@>{L{--4m##H-5eg-Ec$%zims(8r4l~rdB|^xr*+D@axKi$qLr8`x|B5YcMNWv`*nG?T_rR5*yVFw7u}ZrsoPSn
$o%rTjOWtY=h@*WT!;OCNV;Vd5O2t}VtVKVzZX)!NSu~7UCuN*<@zh&cRw|k4HNA|fANGECYp)e#;fvM^8w>_K#h^hLZj092mUCx{Q21@>8`P^ifiUo7}~!>-Y;gYsGk0F+1!t$Kk?#$QrGrBl3YG-wQ_B99Skax
e#G=oeLLXwz@aIZGk*8HQnlrvLf0#aRv~3W7u}9es~-AbKKJdpemBzBxZY0~<7yGucJSxLYMr|k@adQ5T0NKNi-2)PLE}lIgV7e>@|*}21LclwjaRQe+9GfJjh(l(Df(XCt*-95mbo%AI+)V+S?+0ZM|VAWz~!!d
`;*7Els{;my)xSzdwrGpmQkT_iM4~1Po7;aOYI)|#D{4Y3cLMF<;oDx8gI&$u8<RcMLQf%PbqO_^R?F9j+}9sLq%^<OHA-2l&Nzn_sw&`7eayypWe4AuEMS&Vy{>iaOG;C|E|Oap%15(Oq_V`jkJtOtxkU^gNzXW
tqEUW-IQy??fhvs5<bc(xNq2@Y5huv?Q6CEc%iaacYL!oPwrtU^8+g+eV6i-F-}yxJ@e+2Tdmr?msB%y@zql&=Rfpo+LFulFN>7s0WJL7-(FKr)J=_>SRkR<SGAHZZ?ASf{&L0YNr!Gu^>3B-YvHt;$-yOzwf^}^
n?W~HJ}kDd-Rw^D_U|pf*!(4}vfOAiPJP@p$Q&E^Q);__m_q&AH0bq3N`p|pOFswYO+S_z;U8gK%^00FB&Gg^Pn+-DcXeyfL+Obzd1nRg@cYEShWTBd0zFqYc&O~<8>?IkJX>=W46KsAz*9M7UHXKCeC=Lnz9M6Y
A#PVn>EU|T_%>tr?Z1K_yfx+W#I&0Mz0JX%)b!s1mKyyoj}b=c@?m*pn(Ii=f`E~!XI<5jn`BhFvghz4`Nr3OyFkC@;}_%&^aNiJzj*rO8J)T;FmX?}dg+zYf<&7wTW-h^H|M60_B`V%oU5kig9-zS&%L$YlXt+V
+zWTVl$Lm-6SK`-qL`>`?lLNxzhC`5F}G)Z{uOe&{M`(dzllDgfqc>&>o>kkoxE{!fS4$Di%od%RgLX3MLZ*;0!lU7``g$8YiiD^>E4x^5GLNt-ywBeuCx9XuS72UbahOf>*tDB92(-e@J8Tl^L*-V|MJ(vbG@8<
V$mt?@C%LF6xh)$y4tNZ`Re%PGY6VG0<WY`y7o(2WAmrfxt`YY<r|w5rv<DL6<p1Y5&@Nr1$m@6Wsa7EL_e`jCYrCv%SJ1sV_@iG)uvZFw|)BRpKfP#2)%u=*U<Uqb+eJ{Px*{-J+-_nEeH6miraoo#y@V3%bj|@
q4Buiva6eAQBgHTjvUfH`G-|!*Y6wK>&uSiLoSAXbiIA$@*l3e5MN-;$tK5UzxK=PD?^SQo)fh0gNH8unpiM?Q_1GFhF!b(O81}#DmMsB6ysd3xX`%O>xcGz(r;(MH{zca+i!Qwz1`fKx}r$lw}MWG=9zKj#1|LW
ycW>Se__f8a`yG^mo7ocAJR_9i|Ob5AKN$T@$+e=Q~M;(3_j-R9sJNM&qtRyd9^@=!i$$L5|h)zWPew|jKBT528<2tpZ>64gV3{nR|1P?97wKfCWuWUSSFd(0*@N+_#e$!m_91~S96UVEqlw}8QtZhqN4wweud2~
0i{y@k|$(ec}YBN%$EhlWzUl`(sUWc#8>Sid%A;527YNo1eUzjIQNfvQ-$dn>EGkh#s_Y-=(w?Hwd)(k=l(#n_PlHMm0kRX7amfqPVTjSPt|VN<Ko6W0n5`?iSzPxV|?C?#w5S$7dIGP(?3pm{n{Y$m>iQn(|?Ki
Vy>kDPnbK?J`z8MZjnpHR^wYaH2tJ$nDfQc8L9q-Tq&1c%R4(VczLbeKV7<VCZupkT<OEx(#K~^3n+bhPio)vpBnf3e;l0!a23hd#k+fEp2yt-A%aVANbukq++}fh*TrQQS^l`YEiOTVJA~j6h`Z<cdo$C0zuB)+
sY*@Fn>Xpc_nh+^4Q<5*y3RTtP<mJlbySKO=4rnQ${KhcYhF0I%=Mnwgkfn5_E2rb2F-5ANc#mT(wMCdMAPv>m@0oFr%_A34p&Dv(J1*nfkwy^jv#^_LXrBcQ|2exzm{hndEDcdsat3sIGEl!kPQ~xG(4W<R*tO4
*XwdVoPK35-{|T{zf-vnT~ROPx7OR=SX1Qw@N3i2KPCy!ze<u`xaqcE9944j#^5>;%?|wTUTkQXOg^a$ZZp(#OoP;QrGfb=mUGhh$_@2?(XA3sCu!0h^|YPb=DTzk_L$a8tAkz8YPhTU8&A=%L0??nq9FTYMVmi!
7HKirtEHr^W}5uBb)?d@{%9mR1)10v1SR2Z<u0+QG@~>NHo{rBga96~PEZG#@Kkix$sijR!4I?q_JJP#qxfzbXix-N4wWp3bi@s~w=7ATNB@>{l`O7@Jur*Ak36|4G(esrzh$nd1<HWgWGh|<6*NS?gAR!ERI?FP
@?{0ILM}*D{#p%_PzxwyYV=ysh)}c<YNOeRQykU{-9~=)cc#9w%_CKuH}j6^t@!D^Mq5vOD(=*pR4MF}X`PaxbS!+~PBf7F!|(@rEPqFf@GjJ{qLyYN9)Zr#j?R_x3~rQ^M{AR0-}-1hS_&0p1vyO@lIAGM8HT-)
C)&ko5j&m)o$+QRowdZbhCJv$)_m7@u0uAAV~D&F9%(XN8~)g~cU)M^$66H<I>zjlqx^0tHvJpt-oEh#t7DBdn$36ZW$kXfDz_5LN3ZQ+lP`0vP^kNBHj%Ef`<s2OoE<eg8-B{?#t0LifNGG1+NZj$VpHe0DIqcM
fBuQ~D*g6CQ{uQQ_2c)5(P$Fw9DEMl$IFq8ti%oZ1>70QWX`XufKSi^FQIB_JnHP|EnKH6l@T!Nf}&Vk)|L3Wj{R+SZ6K6`D|!YiKo1;xkNyyrIlX8p{D9FQ!eXRnn2eWJTK-h#q7v>v3)B;RhY&V`yQUtk(xM<#
1ocq7vW0RK2`yzShtYq>0ZU;RoJLEzH|!2RhqUOwHIJb2C<G_5R1kz#DE933#Hl$tttvkTs+b0?K{41xrPCh4Bb@|&<^#eToi&v%pm)S2_Wf{PHD8*9R)^od7aBSZ4k-FmN<ns#L>w)zmH+VBt6dC(kOmd#Jv0Ly
(K)*-p364c2kzi|`T+hKdq|DgUGlN^rCpH$nmW>?vAh%YkjE+dRg6W*fD};S^Qf54vJTRei_4f69fWykEQ_KMq=tH)U?u^`2>sA4c8K4^U1#+)dx=@L$R(gfolq?EKtJ&e<_b531(<<{vhD-$Mt>@m`Vy~J6q70A
DJj3LQ7l@4W}(~Ifb5&9JiK%FlBS`mS*w4i>ArZlfBw1kx$9)qMqi@cqw9%AkUmo9kU9T<^fRjBO7N%bn%b4Vr?iu}jpcPV5Ac}p9bQtPeTU=tOSp@BtfP?=LpN0ishTE1ZcysmH{#{&yzlZP;l65{y06^bkq%Z(
`--_-+rCY4PY#pCXgz$8Bk)-~#rnN6w=@yuvtO`+`6DgfL>sXoaEmNbH$t!JK9nf?!f9@m<DO$QE5#1Np`Yx5yh2H9m*A8zgU6V{dX%{A8=mX<;xdFZ)}&T$*ZtNb+EevZirl!G_pA0159b;h4|{6OTj&nhf~Ol!
ENbX6EKp-uV_Bfz%-s^B9GkUE^GA}pN4|CO5zWNTf}whOYuDc-U6X5f@id~to&`19`d@wX;#3Q1Bvi>-=ORN<Xs7ODdU<>G@>?5uk?)3L*jecty(b?biA3UxG;a8>@|$3TyJ!upMN?1@q>;L*n#p^_I_Mo+hW4P7
C=Gs?3ameIglo9qiY7ohng;o-4SIy~E$8L1lD9gwLcEEn5n2lpeM?O84)zuCascYD=-3o=9kLK(vFN&R!)1;_NOe#ox&y<|OIV8jV#DbUlZ%Ye2Y3QzZ~_H)v=B{%n_LZ^LnTlPeT4%sU#YrMykFVMBFU+A=6g`1
YRC?eFb&%o5+z_-HMa&2Dld{cdyNpwoS6?F`PWUZMdqu=NN;?Mp&$Rvs};~{hi;;FXXQG0s2QeR%XM}%65q2%s`!E+mJ#8ArSO6q0ZHTrH_<%C^vpI}cgSY<F3q>qIQH@Ql}&~B+P$h+%g^VN&`k4U^?H`|?cdL-
;X8hzQ6(O!P77Wo^c5@$TOJiGmO-+w%O`OUttd!FlZhYtL!QJ=8aAnN3x+ux<|hP3Lp`WO>lDT4UwE5D%MUQN4>a51rBuYmNIXZYhFM~`E80}`Dos3k>m1|^l*7nAeOImqZHPkgH>G!8p>?Pmx{8{SL>A3a)E5gX
m;XP@^_SwRe}lW+9vdJ_Xs#&7YM4%f*)TXtS~`zA&rvs&tBl`Q#Z6q%B`AYLHi#|4+5CUkOV&g;zz=OjGZoVRg65(3)T-35r2K@TPm1r<hF9<rF0oVSiM4jK?+3lbYpH9+Dwl%t7j|FlX?lSgI!v};d|ooEa#aJ!
PWwUOy}F0`cg%Nd+_ag-<zl5)n=J*d(|=?;X*Gvh(_XV)m?LTV8ssc~ul<`3N}u63@=|QeppS#Xy7@hkzC&l)TAL{7cq5jC-q?inxSu%C|BU>#;!CTuVeO9X_m0-xHAK4G&;(k5Pb>fX49N?plYYpBRl*?>X8c0C
XkMEO#ZE$BuOEho`go%m{&Xry5S>unCAINJqLts%Jju^_glmrLyS!{;4Qm$}|K<Q}#)EJOy3UfIFLXtvWCrW1_;V;rM<W&gF9s`~A=g&w{}^~fcXUQ^e1zTcZaf7EFpTU{=#)YYoP-XOcoa_0(aZP{n$B{RKKL#>
<s<SNxPfn=<xB@uT<x^*fye{hgAR^8#9LtSCo-d>tOD9YGGW$({4r`k4~U-ED=Io2hNFLR7q*C%2<=q+NMorN8%l5Bfy5xi@IAR=!oUvks13YOl(-6=!h6_QIzc{2z40SBLNm!UaWwslaf*v=hZCqJP60P)&2FIv
q#oal1R@z8VsAE1Sc;<vQT)mRC6KD<^(CanbCk+S02Nr_FBAtS(FTZ9a)}11l&sSR-(#c6Ui3`a@?2#krs9@zGgUeh*$J?bI7Rm>6y3Q31C>fTjlSbpc*FLxi;4>_MW2}sG;oQ2AQ@{^WgS!=a*U+~HBcvOzz1=u
+$MGuO3)-#EoeuJWW*N1S81U-w(}>|w<oE#ZaJIMcRBW;apt9u_E)UXJ(j(kchuPm$E@L*<9qCWYsJfyin&N%f2{j+DaQMcE^~vMmH(xS;H%+AP_FdE3uY5HvkirRb9=ga*1YD{=JD8UG3|8OY>R_=d$cR^w)&yb
_M_r^G*Jkr{pH{EnUTIe^-)t4?>Vn#>-eCcTbf`xvU&(w$>QLS{2a`tzJ?h5MH+_&gz3CD85dM-k#2bnZdxlfRT;5js$oxQOBQ3_L$4sd@+LPen0U2Py`j-`c3_X#f*)}_gPw{GKH+Z3Q+1R1ADSZRF)h&#;3qpv
%nP|A2;-Z4HGisb;zZmLIC_f4aVN<p%il(KXl{#FPtr9pyhUrYqq2)41vFoopSO@gpTXa70}5F`g%0$57dB3rEvMARGLFkrX8VMaFs~wi7J}E}+H4>@j5kU7ED_b<5q`uiDX#7|kzyqQd7~=U5VvAMFq&OPyP%XU
g9gHI@h0~ZG5IX~_l!V0FeOP1fE)<HC(#Gi0XoAbrMk*kBD3*Dc(VOZtf`EfaVk0r(!!p~JxntUPTa}VQg;MDrEArF4R1An+jFhWt+zCFU52)=D)K(<RWZc1e!fK<2%ig1K{^>_+W<XL4?pCo<_a(oD9zwXjSu;O
Y>E0RneO`5aLm@;cp;#!Gqq}mCLFtY?nNegK`hDs7<e?>v#hG}vrcEtV$Dn)A~&DU51DAp))#6o>W85Asy6&$G}Ta3n_^jR?q2PCbXWBb{m{zuE=}u;A6TvFwF;C9i{?iNvVDZ}hB;ZkOVn9v({8A?xzg)!aZ+)v
W6|%3!WZgjG?xu!e&il!Cx_I{#l0FE_9wNa(X20-qW+=ls=2ItRG9}Z@Hc)9bJ$!}AGV_mSbuJs)rMXWze+^c`c>r@2tFS~SfKRKbm1P%cKl$zQfGK5*qI*}-~f-h&cXIe;sf!rhC}D!Dm+ls;wHjq0eqmo<N*GP
IBp$lKu$}Gxm3771Qdso!HBZKKzl;G;KR>kBW-J?aNL`YX1j2uI6`vc|GQ?o21+AyP)m7^;`XJ`7)JAIJX`4DIL}q!MD<5HU8xCI^hzP1U5Zy|a5eOi?qtdQF+4;`x^_AXOagCLxyEa=&ExG)?j@6Lcaz9gZn@;^
b=19cpnv7i8oz5SfkElX#z7@|%@^5)yI*H++M}RN-Y3JRs!CnAxSsQCr0-Z@>Fy(K%=SrNQGACk1P47yW*g=F#y*34STh&>O0Dw@{dPSst#Vc~4dk!2DCGB`E22|AD;SBMUSxOeT?+T7AF#JBko;<Ud9Z0WeL_y=
Hol(&qI0jap;lBcGM9+m>0n_SQL|9kO>P^#R5wVPc#P}dQw1Bvd~vGeg73SW;g<1{vVrb`q0n54(l&u}s{81^eB3ER6O^v#Z!6rC`N4VKn|DAjsXm=aJMz8MC*@?rc<~OFVK4j-Ir%jCxa?He;%~VRG=dJekRH(>
n$16@1}T@S&<4~EB1s2)00N+pT;@j#EyxgZT9&xB@;UK>FqoS}Fj6aX_!XYRImNFU@OMZqYvJrG8x>C)haQ7j?1ull2DktkDw!*ltwv38HT;4lDZVk2H35Pq%D3<iu{OPm$1P8BOn2F<5BJ!vkZcW%bQ94|QA2(Y
d)uQiw9)L~=Ry}DxyxV2=7LqeroTyAI7f5O3uDn+=uPiAm#L!2ZLdHuNNJje++=o_%h4T!rc$gr8W+emu8mT84)r_rFyscc#lA#~1|Ty&@8q~CEW-UE^now<Cf=uz)K<6$Mx|Q!@G*3kQl}LPR~b<jE@e~jE+sX#
Ln`p+8bK7Agm#zR-M6v2!{g6ZyL1QfzRH0K6Ps19|F$bKkLP=$El3#u>|x-~mSR3qaZOwbvz8uZU7kw~q{Apt|5MF`BhINc8X_m`v`vt+$x~@{ZjzuuQ<$%?#QKbX4;xS@YRh85#_C~*CYe79f50r5%I}vOasBMg
l^oE5r75{=9O}g0K^t@zZO6~q4rmQN@T=-GC-OVlLK4hXS4g5q<wJQjS*<8>H*`};;Un$w#K|V1Z_(Sg{8IhR4XFNGu0u-XBJDZ<soDW{hhZ&$_2?+-hKDgD91~h`aV!;GfS0({oM}xmtsTu?y7VT`cCOQP3+m(%
$CiLg&R@Tp${)D~J{M;X)XgDZ<cYx*<+(FD>7I%4j^+WjyzO=R;q&lF#`+DWv#?j(qdlpL)HX*s5Cyw9Pkk0t!4OnPcxOJ;Kxc4{yo|Xh{+&sdqOXic%aJD(vvX{nIbEf)U!(_GeYBOTjh?TZWAx(`{+bc65N7eG
(P_s9x}YEmdZW*%A!MQ*u-E=o4DWP%Xf;2N2JQ|7_o>t6O})u(_jYOg;*<>1m1UvP=%aWw%S-oFDktyZ37Q;`HF+5Gb*`tMNJr_Wch?Hc$0~ZZhUVie`}U}_tP6XqxKJhY#uG)6K62`447n}6mKu8u<;K#!=pw9B
YJZrt5U!!05Tnq^4CI5NAxg<#ztDPC8#UwHL8m0%2B@n-Hh%~&;0fCd{n0|0h&IscyN()9H5m1?OI2NGZGHdv*B|!u8}a#TPE-}Oy)m<`^jm?UMvz_6j3lwHrA}F!+HPC_VADv1lqk5XCiA28O-&J%(*z&dj=v(@
ClP!tO*XntD$!DSLMPJ?EK*^fw+b`;jm!#D*G6BU7yCjwvJCmSx&Vg5Ds-E@MHPxa7sFwtHx}R(N@|*fN9mU15o|+6C%oFD!qrvRh^BEfh#v3Ly8D!(AeZ`lV|kjUov9%?2kqcbh?YHtliW4Maq7V;&W$c1qp(@_
L}qOXX-RhoDeN8EqYzs(dID2%85=@xO<n0f`E{3^o5}Vjn=X$1?5{aDvtN^ffN;p8#um1}Bhe3bN7QQju@a>xRua8JYMYdln~Ls(9(E|?zZ=ftu1JR}Ac-wPRwe&MD!sD6G=*&wu8R$!%yp$`P_KZGbcy(kGgrFe
nU0@)IjV1d?O3SZNPnP1jB)qck9;?~JVCRx;Crow;s&m_?XfdJ?fGo0@ZRJZq@B>aqdzH&Sa+_-=q}sg@6&J4RiAoXL*cN^BSMcR;O?pqT#9vw>lm1dtTsI~QbzY9y3FM%lpl-t%j2qUyZEV2$xq=9jz_LEmUv=G
y+_xI2`(bJ%$<T{JdlqN@|hcd4br$i`#!jZWb-O>+)x);H;J$N^GM$bEldUV-v6rjWGr+HVQb`BrRld;l=pSnmKAQ>#X@b9fBt@Rh5TXPUeO^Z4JG0(0fm0+$(RmqKgQsBV1O~!qs9H?s`QpI$9@%~|M64x?S-8s
Nu4c?{w*I3mzj$bDk5-Pj9S&>-YMYGGQOY2U$Z`UL8U&NM^|7fxkglU0C{3KVIPY2Lw^=TMx#(V+<P87*vx(8!Z)7Ul@Sef4fxkwgP<&k>@o1;%l?nqOxG)HIqD{wjbom#wf2r0>oK<10<odGvs}&bv*f<iv%{=v
@30;sb@`l1>Q+9cQGD5HV^i0?nnlue2#`D5#xhU5h0SGI@Bxiuo!uL-8Yl^B!Wc!TTEYW`X*T1}(1kR_wd7llFZO8dG5CuX**05-63Nt-E^<sAD65y8c+7;#QuKq4FuljG^na>|SV$u!KOBzFpiZzrdX9P!-Z9PD
1VXeIxMC&y24093*IsHa>{K80c>YVJYQ&$zSKPYS%tr(LU9?du&qm)5moqnmR$IsaUm-rR%KpXg5A)Tma%Z4rDS3S7a@2U~M44XL8N1j#!Xa|Mb1G~T%C;5sWB284np;g5MCk%+x@=Q#Gv-(x`qn_ZZJ!0s^fj(q
=2y$PvemB1Wy|PW@U_pNNo1FG+2@VfTguk+ZLMFp<@g;<;}6>AJM7YBWT?Lb?Po;23A#yTTuoS3l~U;ESXoPBUnI^Y-mCz}Lr-;<`4b<k_vh=!j%R)79jHJ%l#H_*&Ekia<O|+>Pjf1}$hU5H&Xn^y8~uvy=5of`
!T1+$k^c%t@Lk}N|MAD1XI=dyZ_>qAbrZG5HCb<B%Pc6^^nGRi!1%6NzO+3biK9^jcZgkOZ>g+rY=4R$sgn#h2BefOIhiT+BaNh3eG9G*3zz5PvwY2#ZJpt<y=waB-ErQHx~mz~zHUZ!nD6@8`Q1C<MO8&sdFZ=>
ciUoT;^u6<9mwtI<ECD<E~@87I$tJzn~~jF;jnk&L1%X{*|hmLXa3<aINR-L1lG`YWGg)c2W`|ej0=+HLrbq>Rvr5@1OJV)tA-cHtGDB+*52ls=q6{8JYfO5z$57jI)}|tZ#;y3ud3vJyNsms&Cj5Kgs89CGo2Dz
&fUWc9arf^`4s0b)DRo8DCaaZid%@{`IV*{!WFI-SMFX;hq0S(FKr>DlwS!2c%9#OfxXIoFz`W!$vg0JPKNc8(3w2JFX0aRt(!__7ayX&(S}Ab-Uo80VF^c7=+)km2kni&$-Pk^HtQSW06bm3N%x@`Nak-kvQ#~A
Py7U0vNILA=BtiYxDJ|!F4=}VPw~Gr@A%i^T4^{uqj@L;eP{Jh3XYZQ&_6XlO-<ni9>dPyOsSF7Q4SDhqNC^vBbsXB0cVD!6I$WJaF{Hm(Ri+02Q7l<ND@DAA4oJ#hlg;GKLr(Rw%i4kzz+0A@>NpCT3j7pf{pML
Jx6!hOIGK<Cx4=jh_V*E*^$QDLj$}>J}-Ttr_nEkPk)0JB`C=-3Z3D8>Z7gW`457bUZx%73*CprUUu!-YHHnh?W5>(&JFq@It$s%C0q4$klV}qX<mPjt-r3PeeCsDnwPN6-KI&ib5%h&jj82!O)7FK!zSoYl0C)+
hVidU+wnioc;@76!YAn7a{9AL@a@o=I&*0z$9b=lJC`)@?kDVp3P}fpRDDW+*ZQFPLdzVloh2R(D;$z7=m*MU7sw{EQfvd&ja^aOsQ<akm9x`!=XsY}pa4232{sQrp{9A%kEG!E^nc5$e74Jv>>1#Tg3uI9FhSc@
*<zqyiq{C|u*#Lq5?n+m0|#`6=IA!6sm$RU_wMQ>OTV;`s@b{zNTX0rJv0MWqKj-LcA!|+il4}B;-f_M>8~w+y5IIGz`3>!jq^-9)uTyG$5zTao>&K<+M2!p`$)sJ<IKf@#>#v&y0CBP?V>IqRINli@N@BVyPP{O
s+o&=ST<`LmR}AEv^@2$X4S$ru?cX+ZdC&YAC6*fZAfd^t!29m{?<deVQ3<Ca1&j}ncn}pq$%&@;p$}`B{wcR<B?moSV;``*g(2knh9$4*{H9%&x4x!*rc4QF-23*afKI-l77Nwu7hq;4cmtYny;Z^;d0wA&)2}%
cNi+?i?Q@9+mBD$uj*$J>c5zr%`1ll^iatu??8Y9VluZ|YZtCo{hc?iLSL#?7*RmypcIKX&#^}M$MB5rM+?&5<aaMrqXsAz)j^+704&4pa8IrU`5{+OS2U3oM{n-3QgiTO;{DX(o9fo~dh%Fym^2r^p;FS=^0y(@
FwETpUlD2HoOizW8wQQH<$ZDfcecQ_l|xNh3h&V=$Fq{G+_z;5YIN7V(b@#}m%~wa&~xV?nf*adS|vwH)r7QH`kJndE@%uhNn18vZ&4-ED_Sot72@QEjxvDqFm8ThPRV^MloUS(Jc&*9fz*I_-CET@72zH=d}_f;
Dtjyx0r!A6Y$lh?y9*o87IKdS8F!*;s3zOWU6D2XL9~^$0v?L+0;5^1!F55OArL*bjn^g7D`*{U2L))a6z5FD>o_X}DCDzV^VE^)xb7T>)k0G-fK{*`stg!}tmq>+*%4ua;}g_n?rgQFVS~^J^4#zPj<A*rYc-P3
yS>N5#B63~r_fKd3_XWB$P4X4o}{;uhcB`$vWoK}2jzuqAox376o%T3uE8|49q!T<FpqV14&y$G2_j{skg5>XS=0d~v57<?yQNFS!ey|ttblh#|82F&{~y_JM>4eM92dz*p|QN(d5Bv6|32k;@RO~85_F9Vm5-37
<O!F8PAIJM5K15kmcRnogXVLhG?42{*0Qnq6aMeMkpG_j@d*}!A1o5D@;z7rJx`JdML8Y|lMW2~6%iwx)J|sy-FB)&MBY5n7N=7Gd~qy4rW-mFFtj4VkxTwnJ|)>&mi^W@)qho^jKD|pK!qhSg-(N|GUej5L)ZZK
K=O_I;@m7Qb)?Gm*fJ&8%~YwCvAT%1qP}baDPsljf(q0dT@eQJ^A&cp3NE||zT!1ejUtS-Y(3;=s5}2&c1HvF&qRV3=s3+2=A+SMgp|u~kO``SLvS7%;S=D6;@~hGSJv@a=A(XWpJI{hBT+Z@T^i?n$)%BF>f05m
es0kxYc<Z%Wmm5>UcbsLMYRKM`O%Jex2>}2+jtYIcnoM@O57T;rc_<~TuKsGNc9yZ9zsuX`)x;z8}eFn4RcRBX4x{~)YqnYW8dVu#`&eD^>oY%e4z<I@9bUek?d_noX|sC&GbYF&i@GcVqQU`gsmUb$^G2Gg7xkx
f~e4Qb8Bk2g{bPBFY^t&`)g%TIq0!Fz3H+?f3xKe&w5qC#V2e0hHdOJPA~WMej41qquFkZsb+LXO}S2zms9V$JG5HVPuIix5uBh@bELB+KhY<`<(pC4w?uce$OM`AI*kFNz{;mq-H(|l;!+X%LMnOSoNfP_|Ga9N
Hd&KsRk#b+1+~J=gu3by)OY!v|J_#vIdFg<BzKmucN7=svBRWBN01ha(r)raNUD_N6l;AQga1J;$gCgTBxcIDgmbDU_SPjwZ8f}in(KRxv&9+>`CoHp@ZKmfaE;%BlHO=;^{r3VIu3RCCg`A!aLRrwW_F%KH`8yt
y;1Y2Rga-1Op^=QJK<K?LG3D8G=>H4hif<i_hGZ}U*a6L)z!hBlz8;P?UH_y@Bo&xa8*9u>fDe2d;fARuCAkm5{HdbTSju{Sq4r-KOG^qHu5s(al<gQ7mY_n(p6y#-&xW25kT-}a*~y@Z}_38qVX`!{UINR@?q=W
CmMxwee<8d6?$DoEn9y#U;IkRZmn60a6;8EWSh&N;5Iv-RJRoVQE@nx8ada!?-!pu7+xcH%G1)amDXhbr2W|8KfMF^2>kEUYtAkBwN%40P@Spz?)O61%aqOSXPsFO{46@u@3x0Q_b2RRFDyH?dsHW#bt2~dcMl7W
A;(CmYOgg5IT*-4K+iT=CIqf5(%Sntd<Hc3I%eo21%?%NyYCn2ZS|^qYkEp?rA$7Pl{m&CTbEYV;CEwp=hCVad82W>)&qA0ceE2;VLxVNp5iy!QvT(&gf|io)XVX<q|5zh(!HVnVbkD#*bsKzaKp}XXJ~stmQSJT
tN}icuUuq0*^R%wCa*UMbR8`E@fYN!xSgCTyJKBdZ^tqJllzBRp8DC;YwUGcO=u%8q_vQ@CQK+qMS1O?^?z&BueF?^v*k_rlkkqcFeN$fxbSXE@vW!?d=Xs|+M+NtPEJPig*fH`??_|f?HVP`!p9w#Nw8#sB+BCq
?lqJPwXxCK9uPlVGe#bykx986fp&;(`6Xl!+s$<Vit6ERz>%(aHsqoQun3i+C(KJOho0ytc(cFIJ?4~uvA^UM<PfA|KYRzyz-e>}w@0r*&)4Fcle^MD)QQ!XFaKNj<c*N)Rl7tc$##Mos4S`=G8BD7U0Ms7tLh$B
pK=VAb`>1%5bnC8;XmU4)CSbr_h82Umml1>mf)PQviLw*Ttqr~eAO)CzS1G0(W61vCq62-p_R)V&5FvMI|F{-bknxu!L?g7pMSajJkFYDG467mTkh}qmrJ~SM4{R9F1X=v@A&e%o@#M`dmk7tD%MfGA?r<3Z6UhY
@^^-$;xFVGJS=`uwg;QshC?Un(09;xGCyj($n}ob{S0m8e$6h8fAm6B9})f;ZSGPxQ-W&}DiqXz7S51z_}T1lwi#WQC-OJbWZ|ZFdX>E}QCGXNQTlF}20b)tIm(HB{^ifP>Wc<Cb1P$PdTU#BfvrF*<*wl6Y^+Mq
JT45h1$*r940ieNOj#cmiq6ofx)qhJO!<}r9u+{@4`B#wrgQk+q!jzh_rkPc%L2QnyGdJ7oT?BktUg{UhLJjzLufW}OPN8MvWM78;uODXgL>gE@^=t~Nb_fHeOXJI%k7N+y=Ofb8nO3Etp;+L>O+p5_>l3qHdN(;
zQaU##k{yw8iOgai#up9DFY`PzrcTQ4H&|L&^)|})>TExDN0J0XqokQl6$)<Sn7AhM$CcvZCZJ0qQh$QRoW{wRcd49-}UqU_Sv7Fu<fXL5U>(`)V&cc!e4B<C=2!73!u<er?qQjiT~?VW4Vqj(ac3ISVKmrW358n
EZo7dzHu*~(Y&ASB^{@9V?M5cm3$f>s2|1!;#Z`$;~>wgDoJNE)BAOM=P}e0AkEC)O0AGm^(G<j8^>pH7w|M&UQofqHgs|2nwlPlt2%R0Vf0YTTs}#<hBu0f^82B9)u~^LB&I@=x6f(wEJG&IsdlN?xn6fZVM_wX
s|V60v<1FM>yQL8f%Qfw<jrKC+=(r6q>zn{!Cy1j47rJUEdRHqI|x|C(zGW~D%i1AaoRk#p2(aRUdj%-1ZvBKo0dpr?B;V%dle^~s^6yGB6V3|N7$sA30s|=*<E^<{3FHPd*5pxyCj`u?<7~!sm%GYOL)FvwKZA3
f;KZR)m(LvnUfDgZ@wdMU_HE6duVYZ?PyzHUJah;2A@*dUM$6}@O<eW+(&h#O6N8D4;RdJH!?1t<l`7|oAVUv%0}?lrB1>{)RefRd+-R&<LfyWs-sv}JOK|!iQII@23(H+W2|Kmf_9M>?1xlK=qNWtUU)Cw%U01|
xR2D3Ex~bYxm=6;j7_LmdJSFW^>{7;+=jlkRYS9EiMTiW2Ek}2cF=hJR5BS4S9HaPVSJCDEDs?azy*(j5vaY~NA-oT&5uRZa5WSU%TX!bsO`xe#u$GMjg2ig3J)UkqxwCuJr|n473-aL&rx0Xicn9xv+iED&0eyg
?E_jb?FH4Dv9YuKif*-z3)%BQMG_^Am_?6>!(gZ1sIVxXnP{f+4QG_J*8m-2TFN^UP$gW2whCj0DioHbq`;uAW9~hn!|h#N+PeIkdNy@=#ik-|_@=^5F6xl$t|7iNbXb2??Q(a6zWiaf=l8rPY=|wB`&@hB?}YGl
H+?y;kVjj(-SzC?-0;rsSIKZ#3tdTP-WAWa4V6UxEIdGG(Im7(S$c~8W}a0KT{Yx64pB(yJKKeJaBqcKWt+(=JV+X;ka$lvfkv{aZYyjSjVGId7C<aKgG2lik6_I~T!==MwmNQ^v*Xv-u-RQ_<E@^5a=mFO9gQQD
Z}}0m+NL+vEqCDQ>LTnWTcn|@oLnopCoEIVJQI`9-q=je$F-bwIW?!3YeFPC=bVRR2!Z97?;SDu9Ja15{j_nZ-?Ea_^l>#VrmrEra044}zc2BmiT0v+LDH()>{R;)7C!4x4c7|Gb}XXR#gf-|z+W1HuA{ZjyzkVo
t7<!#j5l*$?&H^o{Tl3+;+!CBI%bBqGd|Dmuj}#p(%vyqGXie*-^S0ged8OY9OAy)l1YK14T<Ltz)k6D?`9|Kh;u_ys!eikE&kIZHO0U1WkJoXtbg<G?}|R_d)4>-_|O6`+{UoL+_Llm-&^kOcwM!Q++{nxyd51q
x~YEfx9~-AEPch=a$o2Xm~02s-|-&r(X3V9<S$FV_(noFJd~ePt8@rD$hYYgIa&yD0$(QPa;IRBL4~`rcxe*1NGef!A{@QM8&N|t3NyA?o+pmPdODumc7o(ho=V%%J8?TbDXxMGz0VBSOI_GZ%|0V1ERl@7Czs9#
=$GgUg=X{-1$WJlc~7=PTyNR%MFNShjAxU`GDDnOWsOMm24>3dgnic3YI9YYmgL-@<(+>ms{Z{=tMFv~345N~i5K&tH{dIDhN^|%pv-M`?|n686gpb*F?DL!y&RWk`4Om5QvOf0nDa*$$~T+0(S3f;?tG|~7|`(h
<LFGU=RdrIU!jw%1!`k?Zt@bSeBH$_WOU}$YrQIW^!wsyT-J;CLkVaV`>ILDZTKPVD%QCFtoE;cTb0TXkshnN64nn*hD^3c-Xg9c_gwop57@`h*E);a3f(YyKx7kD?{}YSE`7ViFX>^&&t+r<m!Pdzn4tEw&X)ZI
FYjsUVNR9qPOwK?o8MAxGmpeR7ej^0QPtYYiwu8Q%hXHl1DMs`z?Q1p@^yxFmiHlVWrv!~u<U6&(>YJI<9)xJ8yc-J7;ml?Q5j_QGLFyu7iJ1q&9UiDQ(S(5e^4pH0_?^M$q>hTZf1k(Mc00}%(<-fgZKPDHxH+s
`ZR&>uMRH%QQ4LrH8dd)-Tv`A#dofD%;t-i{aBOfA99W6T9fQc)m``@s+p<-=6QZ!g)xRR#k**(BSJjnGaOCk`a5>=CHzj8<sqYu>kQN*N}Ql{=)922*gtF+;-S0d5<4%Iqr0BV`RTSHrrq36%{X<T+a&Ew-?`9H
Nd+$zJ<23^<e6ldS<f~aDL35mq;i787+wQL;qK%WJapa=Zj&+4lo;iahL)zzG)DSL9<W_~s$LWq73=H1=&T(|4g@?!eah;f*QJiK4VrWpj7Qp3?%qj@_1@lly8JGGD;zVWWci|PawlW1zw`G_+hKU@Y?Z&|{Cu2W
R$1ODBF{6xu8&R=8X5j69q)PDGFB)T@=+7_A*$LX@yW)pvTs4Aq|B#L$MV+wTp*T(tRX$1bwywKB&>D&U+W+8Gqct9$ow{1E%zyj_lu41&d(s{%Vw%wxLCK#`OPXX)h%jJZZlU+F;`^_w!hJuv`yVoompfz{$V<)
nrUq<AHkWz>axwk57N@9!#_#5;-_g24=z_?bOiH5qoAHSB4nU&!S5D7tMrnbEk1K@=l@aMI2!r$z4;450xLsqtQc3qSF}qW12rXITxc6lr?QUrL1eY+jOrUy=Z*<moL%TmX(s<S`^FVJ+~hp&mwvw76MwT!K>tGq
)}0H63Gjpzu!D59b1pZJ9mFNHl7AySfv(&J$y@f|vcMZp!pSrWUnjpo;%XulxUeO#j>U-u!c@`+?#hke1oD77XdgNZBiKW3E;o*Qi*<CgNJ+f(ull_PnX61|yCwQu&i^7rvex!Zs=k`$fM`nxMZv-s{|^c4`N#YQ
^J_MrtwX-jLpq)LLJZw4H|5gp9D6B8h@H3<G^8?#RTrko-%%TJ5^xI7?X_(|^Pn8{#o62?=mo8D0Sp1HQ-h6Y7wQRZ_#NDCv`*FESznlfIP6F22^!TXv_Tk;7J(UxFP$9rz|h~`)L@jJmxZWikOWiG>xAS{{YELQ
W2SF1dgRtaqj3<I;J(*w=b}b=Sj*v#sFB(gwQ$~6clDT=k9N4_uC2D!vx8+R7mAjsn=}|gI@WJr+G*lazJt_R%G88Qq1Ap$+f_fBoH6yD+^H~>%wQ^)cWj6lY!N%W@reBN@b|ImS&%2zA}#GND(Z(_^~@tKqqx)@
R$C}T?eIi0uktG1<uN&QRTC9tp%m8F;e%@F&zgFnZ>k67Ytd}<84pz-m$5ck-(RX`T2{UsBo+#syr2Flrjl@RNohl3gsIS->}DT?e!?AGi)$Ouy4FnOsW{>fafeh#U01bQ`etwLHt9<0TYJ(EcM44FRl_SF(K(&}
sT$_!>s+T&5u;-ni-v%rv}~iZK7T+}i~r)#I(De2_($5I;$<|32CGfb6}6THY*6=5Z!j%p_Z+h|8FC?>B(*|ax&6Wd6osNl2y4i>p#>5^DNA<tVhsGzX!HdbuENdnLWR;UYL3G!GD6w!H7E^#Be85g@j+HN3!TtK
F`5$e5x+za=>Oz2Wr>wqt#6<ge~hh!L}5LbC6_s(NG<e_`ZuguJfmc;Y9Si!dePXssCY{)|3;R2a3m*PW68O@xu$-9`AoMA*G&0|Yr;?W{~fI{frQ%Qd|u5HGJCnS#l7=+bu`MU+j*RTrb~@{ip+1T4o5DMYpUB>
E9`ruiRnH0$#@rOR`uGaGPn!e#&d|B?GiqzkFkIFcO+GwZ<z$6ih!!hrU)7M0(!tbb-SgXERE0{b?P9la=xY>pHk%~Mq9J3D)!#KTWHF8u{Yp^mR_sXchL<w0B=`^lDeucj@fuHmmsW!KF)KhQ`RohO-N-8aS;pR
nskm!pXBn^)EtfACOPuxcyJ<-8$wOGz6F6z=Lw9ofooh%R!<5?1ss#a%JX(DT8aPXJVZOnN${8ox-L|YH24>26)J1U9~9D+B(RyAL=y20u>rb9v&b>>nQo`Aq=DRUGDmjP6vI{40UqKe=p$Mztwp^_JxsX^@EgLU
he9EyY`i=KzlAO=NtS@alOU0sulk9+h3jw>)x-<%Nc4w7{EelK_#EDY2+ZT3;6ad##;~1u7W}||+$#AW`a#&Q8o;`*J!G(uOMIdn$%Q#bR@77%!W#P=*RTb_q5kTB;RqgFRLCW>nI4ZcweiwW&&~bHOVBc}NK)xA
INGRIO1n94v9YOe);Qy>m<z>!;X>)TEeTbk&8lUt{qm3RZP)a0_z=3lxy2qY_LsM~Bc0yUyMCw0{*xC%19emFdlj#Y$9O?yZJ-Sk*OR`caIr?!Fqak3S)MF~*-oKlLGBeUjcZH{aW8>S=rM$F2WW<NwqZ10sR`CB
SI1P;SC$^8H|a8nbOvbOR7D3|qz$~fK>;L^D+IwP?v}Hk^O5>DU58R2g@v&W@^6wXTp=TIbY(-fl9-_{6te()68*-*rShtW&Q#lG;RD=5<;)H#GzXTk9bymrd6K|qc}x*5q5G=UPRX=V*zy#j{w!Jlpfh<~S>3>u
r1<+Z@0S_(MKU@Q5?!jH2Hb07e{rYEssGIW!2giT1ugXlp^}!uA$-$uOa8+dUf9|T=Lht74%cA}ir44pC*t?~L+g0;erI#`L}368w%XUJLg;hVvdVt0&opD0FIq>Fq!-G5-xY`31olGh<-gx~5mz~eRJ{lp{AJtI
PGNrbd_(h|1N?(M(#lq<U2%8(DYBhyk!2NYsB@r5^-ujTDyc5gn^kxDho(^V41Pv&bL?Orkcc<452~YdI~r-r(*_GCq+r<%OE8vP=4YTh$(M9=c|gyxc!)*$F#5l9AS8@yz$dc}v<EsbWoR!UiSDGWk(;U%f98T6
UD2QHA<gHff|a<4?zT179OCbkmCqN@e^DU50WmO%9AyJhN16-nI7KkAQ?xOBpl_@b#Sz?g?PoZQ4&rSZrm785oEE7SZk_`z6un)7%GhM3vp$g+@g50LYR`ZoaAQ=9HN!iwpo#_uJYe%_u5)S6s#>JHdCWR{d12?T
9$x**so2+NfOow7k-Kf(DrwcNZft(_qWnh0?XvlpH;&<>%j@t7nig~w;`k4=hJAfr-#RVIYqzZOD1ATk`{3%)`tgCEsz&e+@djHp>8aYvUYp;QEw%2pZ8-7z%R6HnJ>vC@Pe%KtEIUVLNweX+JsF)BdIpWo+SsXg
T%qnAe#+jWBi0YB++JJtO&rW-+g8hj3odIUE)u4LMGhrPP$XW4{gpYtL{CGhdWXU-HQ03fOUM;>6O0aVu52!C%{|8tL_ZXde1tlrvHM3Tmp1chsDuk=A;=dw*iv>7^+LX209Wo7ddWR!x5*xO&90DN_y@FtN8Bos
DVIPH{vV7(Ur;N!f}Y`6C5t3LKIBnKHTW~`&bp!)wu@|o#$*q-lJ&%4@LE|v3KpQ+_^>F0Mp2#<f&(;CIX{6UAwPDGxp0TzJeK8aaGoNjVJ0Y}so*Nd;vlwx4dg6nBpXBjUG|mU^jT<AIlDp_*O=ZW^N0?0<`&V>
&J}P3W&0g*Nzit6`})$aTBr`^@5>1@XQ_>)?zN|6^nrJ(n!Ily=WxH`;p-QR{3GdU^F{%y7nX&2oPd?w|BxrS9Jsdnsn&v=ce|9&F!l9&r#@%RG@gaopci7a*J(Bh_|eOv)$Px}=3ABj<r{GsQ%+D*mLeQteWm-D
p)h<f<MqQiVcovkoC&|}m7eH18Q?6T)x19A5z-{r7QS*t1R*~q@%r~Zb`_dOil`rY%Xh;~#LB9(_WSZ1Ll)mWX>_Cd`h1vz2EjJDi@ZU|@O(+~gZ5k3x;nwdViT?s23^QVx{X|Swno(*t9gBu-CB>j2x|A6^s?oZ
*WCCW``5eGwmgPecnl4ex6?}90~_M&l1cVN&GkDM(ze>#G{t#uE6heS-ceG`Ia({a`FrS$9i$r8joFt9$Ne~5e20Ji%?iEPGiz0Nm1$RLN7p$J>=NpXOTHOg%d*dWHu8Yc$Gd}dU*1ASG+WC4g3q=FRf8*+_>?%0
3z3<hYV0l@E%&RrN%Ov9>(@y1jNWE0cF7V__T*<r()q{es@dudUT+NU=EW_JLNlCzVzeV&`0_7uYSna0i_k=Ma#c@plzAB#p@*<rnxR@??=6Lx%gZjavHFnoiJFyMB6<eNumL}mkGX0*OYm5226+mbORmfH<>h>V
+}SS}`QzEp0X|t$`A>$olBafq(UWV1(_DJ1pD-WPTFKSv^j|RWiCl_&g2{5C<+G`#`MQ)02DDh&D;M&R6^YY0AJsL~K%V1$E2y$^l4+qO2<<@oz)o9mUBv#d*0BV-N#Ep4*8Q3eIGP`BeWJ2}CTG58DZj+#<~K;#
SxqK)l;t;acUq1+D;zWYI@a0p$!IRMyve>}mv~F5xy;vh7+#$+kOt5-FhpDAxz#5l&Rlh>ZcJIAb7j#yIuWgp8p~Ya1P;N?$zkeiy-S-Ee@JhxJ>{{D?Bws&tboBtjjQ8xvM<`g2XhgI9zmDH)!eSaz18z|%OR0I
la^tHqoqIT|L}Cu*6|1N$NNx>%7@lLdu?ub7<ZTy3(x2$hh1S3A66l$x%YBwp(Q#+s>C&#MAlb506noiA;*v;o&`0T$#urxr}rr6ns(QB1KUd+ID(r)7eZ4Mq}q(y!A_I_!O|hsSJF=z?{w~xJd2&f9Y`#G&h@7u
npL#Ey+5u`yva(~Mk8RhJX8M8bwJg08MIP*3?6t6tDygKy`J7I9guOPMzTZgUUU8i^<`(Wp_co&s@Jo|hfK-!6WSGwb$|FzW%YmXQ{CLMhu=~*^+mM||JbuU?g*tc$<|h!f{w!>xfN=G7tv+NPc@03r;btfrYQ=v
G*r7t3&`or-zQ%$vgAZ?zBp0av;RmKL>7wM;5e7%7+Kg;(+_p0V>vy)mCV$88tQ>)`)R*HuA%Dq3(H3ycpG+uB<>eS@N@JO&qaq6-#bZL;v_f$ALQeZhql8ASUNu-+u!{zZo+iGZF_4`RmsW13%(Z%lWvo=$CZMl
{dsV}GDAX8Dw*-M?&p8{w20B5i_R<3q-)6oF=?)Dhy380<%Tp@+MSuCtsAf!`c@s*PR{atn#ZzCPBhx$?;@a^<R9U;99Fdn>O)=UE^eILQRvHWamJFR&YET8?0VR(X-IZh((wS>Cb}IS@LRPpR%BfySF#PLk7~5>
x#tRlzhRX}S$1U3%1JHxAikzE&+Rxd7ZKthy~#c2D{+Gl)20Yxg?~^I=xB@(|KGVmTt#n^#quoeLN=6rmt$cXq@h~afPO;-DUj=8ky-H!Br^?hp{vC2;LXk;f=Z}~RkBv_p3Q=B>>6alI&>5IasgZ%dB#q{O2w7N
DqDMvd&-gE`b#IeUD?!SqdcnC+1W3HpO%>-ZqjQsKYiis#$i8#^lBzoV-LTeLBIN3r{yjWoYlF3bd74`+E>|^q!?+PXU(jsEXDGi4B~I$cz!-DmA7!yh1S}=Bo3`LC0IS=YbNI6sa}&FTGfhvk+)Dkc7il#>)oFc
kOqq!7jH>muJShY-+dtm@JL4se1rTgSAiqzjN6{;<~f5L*Q65_-1;_dr>!ob?xRy^mH1mpoUMezI*OM{d+=zXj@VDjsgs<oRLeCEZl-1Y&mroCYNz?9#_0Fx#+KByjN(tXL=`nyMrWPZhgsK!I?KN|-IUQAp9)6K
I9gnB{*AHpn{j~n#4QO6-buGdc)0kd8M^d1_GMW1_Gf{f-W8Yh%iA0gZ=Omlo9>Yj9#xhu?<G~abwduK4t_T;_YQk3TrPjFzL(RHK2|@-IqI8eIOgBTo=0AD8?0$)5E|>ti5Ua`@|#3l)GbOkkZUy#Hh7LM%YrnA
ia`^f8PHQry8Z!eU>*1^0oID)B@fWqj6Q|O=sIzpZJpRkwO+T9RbvyXZqePihnqL@x3y)L)GLi^TF*hZ)L!=L{HpYqa9M6-tB}^QmE5JWdY<QP2jRJBk{qf7{9ov!youg3rAsv&#jG6*Mm3ySbTqL!1Gp!q5BpE!
>IH3F`Ul<p*}w2&S!3i)9_!cthQ4`?nXR;Jh-McnrZuh8Rg+VqwY^&=XIm}UzeDv{zEli%jVr7k+mFRK>lL(02(+q-8@SI7n#>g#0#sj_M}9l*y7r;RJ?-PN+tpJlZEkCxtR|j@744VD>_v~gPpQ4MULLbOBcj&9
BidKf>2n{q#p$iFcW9`#sFlj+BC5$E-QNBfn>#OiR?!UHq_B6@WY@!x0v6S0_A8-SvstX=zdNe@)AFJucn2SaC^z)%McJMFjv=?AciCpBMfexh%HQaJuW+sZn1Y_~!=py{o2%}^3Fb?>2lNb$3EQHvq#v|5sojy3
!7=!sE>XM7e*OEbLHECp^IB>>kedSWD8Sj&tVTQSoNj*A%TnTh#lsDKV$;1F8B);&vatw>t%ASTUZaUb8*z#49O=pD+q=1}QdJK-SyJ7U)4Wz(>#XfQzx*e>&dCkJP3^7x4;75gU+x|Cwng#c!VYyWMSX9&%(Yp>
&x%QowpAIyMvoGo(=MT?r>|JvTzktDZn#oXoBZ=pugcOkt|<BOy1_HwmwEo!1D*8vV1DQQGV_UlU_fRgi(5ahh{`_<qf{%Lvi!-i$+}4l4s^9Iu}o)r{6BuF{e`cVW(eDHZ}Ef23d26s8;<kS^nc<`!kvsZy6wLI
R<#u>=?Z5x`4TO19WK=th$FVJp<yp>485!uYzKu)j!t&u@K?LKhW;M~XBigN(}wYxIkmm8bO?xm3fS0<iQV1Z-7R)^cmM4!1Upa^3o%f-b9?vH%)9T$^J%Vm=6UY>{#|pOAs?)}nJ(_*hiQWAJ-=djQv5!g_4(wO
AYNgwQ2nSfv6*y}^yE+CWrBhZMPuwk31GexQ67tWq7<bXKcZF&0bmf5Mbb5i>`iHi(9!mZN`@P-gNmgtffnF<Y`NiG{ybZ=+Fk)fks5O!JT~MNFX7vGAN??2>}_8N`xL(Qkk~Pvk<r79`L)Ig?KBJgS1YB074mq?
T;@Obfw)jxP<$iU9V~Igg3_mxe+0^N3<;Ufm9fS=gZc0Hzcnzl*%e>30}HB`{g<AC=dxFfTY_4UHGYfAb8K-`noZzM1%DY?{7Vl&Bb(fG9}OMWYDx>-WgA?h?w4i(<20XbSF+7si>hbC3m)0lG<3Eq$kHLWrvHtY
^Wt5r-ZI>NMtW(nkSdpluEu9IiSkDNS4y<eLz?IF$@wicDc=g`(m%Bx?s2LO1%Hc9@mCB-+^bOC;$g}+<h9ftwzBjRkvA$iYl#-`!69UnBkjW+7=;tOlMN?ycBXmYd&?KaRI!#vOScO`D)>SwC`h(h-Y`z=DXr!o
pf{Y+lAE`V^rt2|Tc`u&pP<-qIQ@m2XZ5$a-F@fb(Jr?zTl2vdX*9c-I>L9NYqJe1V>BIq{UJNyWw|>&mkd;YFL`61>@&OOXOb*`4F1!C^JrROmebVn<tv5GX&-&cicPf}TAtIf)P|@1ZKZU9dt$BYm3N&-r6pC#
hS-Wrnm(W!ULEb;yi>!e#g7aV<a+^^xR8MD;vW)8QmLTtFJm?s*TJz_hwbCT+6Rs*Ve32)w~-w}is_Ht$Gz*@=hEC-y>u_i<E#Y+Yj!ZWCnXBAm{{{mdxtKH+^cpUzq6UgpZyUYzS`AT|6!c5NvGHF5?PsFY}{>6
QuK1T(aQ@*IvzOpnigu7QU?qdY8Hkc45@OQDey$~i0_xKm6@5Rw8ygm^U!hW&!R?48$|iWvIAT!oSqwBr@&Q*_<)#dT)C~ruxJ5PeY-BzhFglJyT=ta{99hWS1$Ow)~zeu+33?O$JyR8P#5fVo0?RyO=^q3t4`!2
xuDY5rw(;jeMGSyZ_|RZBfoCBHv}tCZ+6=6+S!%5>)M$h3hjkg`C8om5^tguUvRxOkI8M}2X&sEqPz*3i+0uA$`y92!)$ruv6t@!k6Fv%awSp35GQ|9JR(+!HF<@okW%HRYESheJO*y8FtF)Nq;oYGA-1NGU9HWO
G{D=kjGShg*cw!B7TRXcNWInJjXcq<r&?h#nc~>4v@CW54T#>cRY11*pB|u#v7fqI@pt+xJ4XuSn;<p4f$Bpg32q>SI&F=SW_wHAQ!t-jsy&Vm2?tCy*<);T*&UaV`P5j@S33}gIP@f*`)RBp-lrkyE4PGu#qMCV
JcfK_Pw@`L1|dj29Q7Br!*G`pYhVkphwKX`gW;C5cr{pu7P5`VR=zLmz!W};<EakDYxtA2ME=TD1NT7*brjS>4M8|wOKPFhY-?#R@P`DJz`?j47)d`xtGOibgMA|)FcO&2Ohq#=j{c*X<@kinuAKA<#mJpVUzjOR
CBVgzKD1fh1{N_>qzJH3-VB<7Qt($CF7Cv>ARacLuTlv@1NtF23_M9A7hOik<zf?5B-L_GB%a_u(g$zG&!nk1lD!Z8VH+`DDwB@EL_8U0k+XzAZ#2inzZEDGkB2E>92iJ+xHbxcaX0`x0llQ>%rs#)wO07)BCRX1
1#S)s<@1<=-=QaXAfJHiNg^MKHE<ka=@>Z$B;jwMKrX~jp&s~yH_`=Rl{DGDjou|(qc_VoxPv_Bj=@E^SiTXPP?xgje_3YVRQr>%yM3!)c*ZlFCpG;WX06A~Wn}ZS*#C^_zT3H9nlB-Zg6#FCRPQTYRP+lT=I<wc
H1>rK^Fr^&)!x#E)`*(q77}&-ufL~g-5NZ&JlSEznOG@|`&ON<42-d?&e&~UtGrbbQCL#3fP5~4sq<k2G8tUdwa%?wZx_~B9vLq1#Z)!Vo<g4GrmtJoM(GdiEpzrQ!g4CwJi?gmR+qWsH9BvRV}~I=Z)9^t!CNo`
-NSV}Hh8^q*YYX${zWI<zUPc{OyRX<XXMl6$%KY&p(pvmvx<FR<}vN0U&?-=jAm-(je1`^lQn^^YF{D$iC6GO#)|Qu5nzbL=CM0@AJ^K@32k@8fvw;lI0^#5Lou6-)Aq+5<&><PpH|*acM|`?t<L7uo367}btb)N
--@+mOWhBa{B@pX*XA%4F>GC~w=ywya+TWbQ@NZzfqmiU2d}lWRU<{oyUdbQ*@oVRuZpF|J$%PuKNxLGw@-EVfwIq5u-iDAy1**f8Q?lz<j8nczxOXk88ufv=xOj6f)bh8{wExzkX2%`hdRhCsQ0dYWX)UEs!R!A
qXc)ZJ6w|&tk|UwXZDcBkdixDTT(6G`qu3n5$OE-B`RzzAC7aKncQw?2rv_YWN`U-VRl%DSqZZHLPamr3F@omCiBr*gWF8{p?`81WZ_}yI%N-B16xq7zwdCGZR-uo$Q)Hi00|~tnLOYl{nmbHvW45EJyBJ|S#i&!
;zW^BVJ9m=D`><k<WxnfY93h6R5xscGhn5B<X1y*vdRF`$N?OR2~jg&NPWq~%~xKsw1??vmpEMBu9v=V`_?jpye}(sG<VcFsXJddjExs&lAi2N<p?QV`sxiV(==!7yR65Ux>)1bOYaVU>vWLO<a6;oE2Uh3wxVa1
{k=yiPw_<4JMc@z%rs}tJH?DZyEMsbUT|ydW|p|RN*mcGk0KRxF0)=taH}6!pL8fanSLJSkZ^vCBMV2f`6P^bj7O?c@m21iysT`C?Qr`}>|nxyCHk*YD=`vA;~#u`P|RGh5BM_Q^2FZOD?bpEeekB(iy2P*z(?Xs
5+s!`<)0Hm+54pi=%z+`fkmK!G8t_ZU3KLG>DBafCc=J`{XmZT+!hx{)8HXcpm6j=?n3Iqhe#40zztxCaL4;h#y0+~I*)9{ouqDHp8On5lA>f<xk)j*@>He4GeLosH`{7~k@S>1Du0;oQgg@z(F)!02YX9PFGn0a
=}4`V$Qa;-d^rN<u=C+JJV@*Yt80Dr+r=blj;gWQNb-q0*&|)C$2%9`>1aLZhED=QjSz>4O3l_n3u*NK*IA@Eo_9<^o1rflPJDEA74Fzmeb%Om@&VsSJh74-@JYS~>QF7gF}{y2NM0@f(5kE!{;KxyyMtN#gC2yX
^zkn3NP_eQ`i|~|tA-`h0N>QQx9ep)+Hs{+3VbWQ##c>m#45qSpQEOM&bA{`G5A_uL$QI(_kIYnNdqt!EX4KLZ08eFPgMhS0jtp=@>jl#WHenG#Hz6qD`cnaO*!Su$N~R<_mcx&(f6pu@=tm^?ujA^Pgv)9(HmWm
IBA|!7J5*>h+S&Op9FL0`obiV2J$3+-EeuexQ$aWaf**{k<KoE5KmUM4sKzYT6wrebIYcu7Yt_k4E;hV%w0?}?DuNyl#f)t0Od9N8p6yToFr+Bdu8`@Tm{qqv~~Yi^s<Cv$F*9c*wUbkl-?R3G!_VOfBo8u?f&IO
q`S>;)E{3)oov5kr9HDfD@aY>`+-jHbbqU-i8J~HxEV<u?;XF*wb}fDg6Yax6$yRAz(ZRjaZUHse@#v0_^RqpsRCT#TU2@Gmb)J|pRDYyy~9<K<>Ca@R?qccZW|hDS~~}%sX!>4%Jm3!3$uz(V|<ch{~@pju4L(o
lMj@BGjgCSKLSuGwG$`1_m?A0n&JSTMa;y~>EdE0z4(YJR?$m+=1+>gG4ZMW+1x|_Q2SA4O4=240{4l|5f$bHzYT9oy>erON1g`ons27?^Bs#;*fc?1b4St$9N?DQ6U)j%deam1??EK9+%{WQsDER_`vK&RWn$^W
s!be{@4#f%owSFo;3e58CX=&LBJ!g<Nr|kMI_uIED>;i(<PoomZl#)MmMozTWhBU@o-N?o$Ct=U>gvS3CD#lKbH?iLhR1vD3_S1mvt07>NeR%^XuP^4hksV^*36VxK(TqOD#YPS9r3vA{FBS)H8xAmm)1tQL=T%H
1oWZucw{irhl6@o_R8_d*!!ifr<-zjWQkqG6Yq^xbY=IF->+k9{LT-&_c-*au_i-8sN$DSiux<gRFQm--y9ml%#^d(^<GQSe$dO=2~PA5Dt+Z#{3%jmi&rIu-`j17q*uXZd<)N|QZBw-$qF6hS*j@oze@j>>9Py7
Q7y#`8ib2m@c@23I>~;r9jw0Z%dDU06b5xVxBT5kyTX--K7(bX2JloST4OEQC<e?;S&9(%mTbq-WF|Vxr?NU+%@`*&H&&BgdA8C7uz%R=L<SV!g>Hh3coh8^zf<eQ>7pMglg<DC`-}GGW0Br*)Nz4ar>?zj4Mu=z
d_xzlb)<)q?&zi53SSa>@ZZ$4q{Cz?<Yg~#8+?^@Bp#1|-9TUJu&TmYj0bWn;cfgH3<0NzKb`|$g4v9N`i$LOPJ0LS0PE3DvYCCv&layqeJLNjsP*Wl#Jd7(NS7$#?I7MWr@}l#PoSPERB40ONZD!1kiN!lCA*$Y
s9qc13DLq|nuRG-=_k#ja|Q*T@{Gw-`ftz`nEtANssrS7@kwC!GCyu}W$Uo^e<v4Y$_MeNyovw%SnGk9w^rd|mf6roNYca!ba4NWc3Bh2E&U^rVRJ}QVPgkUjuBcE<=HOab%mVIn6gq3#l@99D1P#DWN<^Nue-0u
3(Yj29qO3uM4Vr7!sD|lJyV@GLGiZWh9ZP?&-o<I@pwqSNZL~BTY((oen{~fCiCyorZ`u7pT!%%8)lMst~51&Yfc@n+T4Zm-lc3<m#SZ$)8IU!Ml0w5$0%~i@fUOhXOtq&^LpUE03g`Up<z!&FXb;wd8%n*S@x+y
DGPhoA&=yP;$bv4U=r8Dj%~lu6~)wo`8It?buvz#FFR1K@u;ijIi?9x<E$<@`GsE{??^gahDUk4WUi>XOG;<|=xTBk@AI}Tl@BjmNsSe6Y1TTdo<X38DbBcB8mb@S?1gI4y?z{hQ)!qIP)LRb4zYx)=*mm<m1-x*
YV7H6{yL1S6H?$!@WJS)zqhIwZIrN9Es#%;SBYJx<F9Hj@sX7TjI%1ddqmab{*jaTg6$HCOBv+XhQ5r3>d&Y)*y9VPGvyVf!78T0cfR($VMO8e^iRJ{o-Yelg~SDYa&%?Z6+HNPxgsZMv_~@|=a3bny$*OCtGAK&
1p^8@xZhD1`K8-)to@=`?J(Ws42^CbeFRlOe>ugYnY0~lhBf_dRTofKX>-v?Mh!1WKcMUu$((_+1KXNs4GjVPNGJZ8rKWA5Cc#Ge)DS~RDA$?{VCgc7<XEYX{qmN5=u~t(u;<_$TYIV#*N5(j`jbm;UZgFu37mW#
w5RTtANsCRmC>izayS<BQ)Ef?%^Ptbxd|O`zdci`AbpwPXd4`fj!MhTdq_V`G#W;{U?au^DIp5P0WWwKTkt|^neflWdLNlY=U#A;y^em!{hhVJGv0=8QbqE8cm@QMRiHfyC*F9N?HOuIXz)t9gHz#RDVoY49oUwj
CbJk$APXrC{3SM_BKTHf3%UbaCFGLXpbAxbbT%~n^!1I=HuLA4CQsjt6a)O%kn`-p^v<bIz{nRr9D@U6i+dCg5Z0j+w$_2GQcOj!)d9u%_zWwE{T1>Doj$@mbyQidAAK6v@M-7YFfEilJ37hIKA;OsG91i!>^#Z7
8y5U~kZz&hG`|T<J?+{m!<{kqE~aijir@-bLqZ^&@VYQseaqh6d8jhQ+`_AG&bPF=hWa2@Y$YFdv0Mmh2CNn1VI*loHVD_?NT7%Dnn+7K*Cc7t%8OYAYq<y66Ws!<lvSbsZlirwHN3idjl22AEx*ETsFvH8{?&<V
jP<xy!@I-Hw1<g(VCKJ4_E$iMw@Wl@;-9<U(hV2N>6a`MzBSsMJMBu0&@eCUwNNcu`xZo)4fGCBDUMTrG(9GvpqDD!Lyf-5kU8feZoga4Tt!>H{rPw-%D;Uo1i{rCjrXR4v`a)lv6boaRelne^CQ}&jN{o=T$#K9
p5(jcdO<JLtzx2j9t?N-yO*lX!~|sNa<(`80pH7AOlLdz<fWXtr;L{r9IO4}o1|`GeCCXWb$vD}pWDBJ((LnGdBpaj3NYKP5mI<uv$q5k@g%EoIo&|LiTxrsq*!7*$T@;vW@{pa41=O~rD+7Ut?G&L$c>LdJw00M
D`9*8?&RfAYrj#_RB15ZD&gDURCa@&sI%=q=;Oi@($RMhJr3N#{oq*VZ_PI3LFSQcVy$RQa>yaGm0YC`^LN2IX)HZhxf!n`(fE?$yNhefNqejU68WJDk#dCHsvLP37^m~6wZ``Nk>IcflkTc7%5gBi+A`7#d*XNG
j8vh#CbDpb;x7My9H6$7Jdgz!irw*T(wROEIsiao$ZV1XhTt|-0XZv|z%Sq-9|wkmzBnDZ!KI{yct#!#zcAyeJHmVBw~|s60SmeF|2sCaoE#^?U@bX@uftkoGj)a-NLzf6)O2O`<>UjIPwK(T;5T>$j)9uEKAaE6
k^t}<Pe|D6Q8tEAGGdW3+i3Ut&JJ+<&F>P!XjvL#n<&>n!_#Zj>qX{Q%YQQ=Z1d9s?DeM>JzB0MoKc$$X8eiN5=y{v{G@o8yE!Y_UD4;?om~bszJt@bi5|;!$<hf&Rpk!rJjGFAD^*1aVt_S`qHVtDIUkZ9Tu}&8
&>;G8{z=C;yFbix_`>DI#AikBVfSXD{`4Dh4mb?%ffC828wKxYml|I(uiVVk^RTJfCB1{oLR5)h3TX;{GO3PN{7z|^so1Ak;03g@5ISyW#|LcF%piO5QrrnNv$x>inFd0yf+SrfyP<T1i>wkY5BfeO9`Gsd$G!pU
#6TF!Pm$Z^4cE-1yd{gY!+JMN=hCWiAc@EfLxzh!R1kAa+F(DG(?tSVEBR2aCt$%<I0rNV-N<sh6g3pH@M_&Tt`DQD?7$>pn@_VgD&{5|rz96Vc(<q#+90q}<)dC@xq*JcmL$%-R6y=~f2Wsb>$fV;TO@QztjJju
v-R)zvL}`!^l7FqIwKAZtK;@YKT{l0*;F@A=kVN}dc(V6t@rG!(n7o!wgz%Q#;=udy0(qIsj^ZR7@XSZdPSk<o63_$8am{*s8aC~xUn-Ejt?xR+uK*!3hl#Wt!k+8yyrK$rs@&<55HmVdId8tadE!3jQ45Ab*;Q@
*+)+1_l2v4>-0W$681*lZSKld6^ks#z0X#hF03tmfJfd1kP7)VfS6XT$6FM~9bY{zD>Dt5e#;HFtW#taIZqanH7)|bFSt^$)Y~zHt$`|>2h761iFlxMt>(O|H)Bz;*pBas4^Rfw)G-sxbd!Yj9wxbuB95U!F!+T}
i)myioXAGf|0&u4efejTkb5Nf3NYEMqy|)weR54#Mx5)Kr>^V*<}m9oU_98qi2TA;<N;Yqn#heoyo)Xazy`byH=`$!C-P3}FiZe%CwN-5tsd!)QPcfwmQikl$#cyII@YOGj229e_0&^ct#M99YY8A%f<_vO-Vu3V
g_nJxJrONrI&pKzV^gaBx4o&)thT(*4qXqZV1eWergd9QXG@~xRKF5DlDgu2K05SwZyROvFZHN6TCn@?XJxGNW%;<$)$l89DIbw8`jqzire2oQMB&ZeGVT7C;xnkKm%~v)iC(Y(=ffpFH{dHbdQgjqWOspBC<cv&
pWOP3lj(tECViW6n7!aA<{hpIM=w+#=2!W!f5K?*+JOf29Bze5p`UdTYql0?WcgG?2TikAPZ4VM*f!B-Gd^%l&tNnjdQmFe8P{{fiJ8=>`d31JHZy0()0Lc=WRX933C;jrr43YdFdZL}W#PK*X^BJsQ9M8d5CoP=
BjIuq2&c$Bz%Kj`KO@_zf80?V%;ZpvOYeDUFLVMgUY1`_vq*oGNo^!P^bTq|X`t9gLco8n30H&uARli9edRG^0p1Ra=xD;hBXAn|M3$nOU<G(D>fv~D0vy0yB`Y3EEg=iQT6Be!kh(A&ECF}q;h-M5>`Igi@n-4)
bxyY9uYyQMx!CO`!Q>vU2}(gIXby(Llb|iBDHp-k@?ExD{v!T*(H{K1W&0-)>UPgBl<K4-^hZMg909tc>&}tB>Tm7h%5e_q;EH39g>*I_d=ye0UB7G5dvP0Gs=P%O@Dy_fYc+%EjV`tLAk}8(S^)cpjA3YapIr&&
lk4OYHG)2-V6^9PAaAoxhI$;2BV|r}>exkBA!yl;x{y<#I_xF4!Glp5YG==;r@OLHeZXNQwo-q{XKE|{K#cGYsSS3y_;D~}pdNuuBuEO7n}MO^0UQaZ!GrKVJ|cY}LqX%4F(V#Qr@8LjS}v)4h&0IDj=$l4+3)Bk
ce2Xy7GSCc=qYSvmB#dp9fj3`TXi{5iprkbQxIlO$on{skR8u!wl0luZ)+};;}{EljGaQC^h+GUR=X8+$Gy;4WxEKE!D6@$@6!)_IPylA*B_6U;zRNPHNXp`?#fB6Ek6gB){E16zQ7%*dEy~b;uymZ(RP~DgNd)2
OPs`y@<RLYSG35z(wyvA<m!jLD1{AEiE_B9I`iB<)WBODq$wrgUHB$!=+aepWdmI=E(}b?ov7vD5U7+fXzoao|NpkG0KGsK`v=x?j#YZt?}2S@dSE39D9oip8^CL+H?vc?&*^~;{34r33)mVnG{X!QJR}MfkVM=U
ULjTdN%TilArJH0(VIFo_D)bF>L1~n#(Cm5-W^-u3BFu9@005sobyd)zAXEEOL-M_ces($@?!9m45w+g)7p93x1^MO#vjCZ_(iMbyQ$u3|1~WoW>-i1a<}Chj(c<@N^%B;Tmb>V=0J2i@EvB7GWIQIfr&JO$zm^Y
J9O;;9c2T+o?3at58f18iapRVa+ngitz=4hI5<k?Ks^`>4uX0}sgyvtDqb7}=gMP%6E70CuPdO{Y!ci64?)T2S7_aCO}(!we=BQgH&wQ}@ipxm|I($<4{7%X#>2}}9P&GogLT%V254tZ{tUM;x(>dmC?WkHuj7aK
ZgMnn9#d{P_d=@U^$Xv#Z4}En8TVAjiZk3|gkkQd$sqW_yi6X*9@X_B1yq<AUe#W;4JLwLQZjf4;-ofJy~r5p97&euSUlwz(tdi#-{-cKVwXsZJc~AgAUs$;0xp6DO1)%p5p@r=00&ETzy_j3ULX)h!cia=7lJqB
uJWkn12qXpQdh+$=H@v+9*pj>Be1`x-ZGtS1)2*7ogR!01#sWFBt?*EG?isJfG$wY;WIRt%XWUiPsn;zbxp86U)n}@=4t=~97U}YyV-KY`=kU71RIsZgyuv?ttD+qD0zoP^26xH9&mZaOZhwXpLkt3LBbdj_n|(6
e9&991gzG+105KfVuTP);^Z478bpDXa4mR9n$bosTNTA&ei=MR6!I8qATWRtD1~9gmB>!8@{ub&<bw#1iN8yi=nlk}{ssS{QtFh{&N<JeR)u)Km;|1<cKbqp4_|>n<Rqh_?vt5d5!Qm$up{XUJ^_I9@g6!<ILDWe
X}BS|k3C==@(Qb|I^Y?}k)MK^pf1=Bdb!eKdr$^%k&z$`bb?R8I+9CjZy4wQT%IId0#4=`yB;rhdXhg(I?k2s`F}SLsj91LQaKE5pjKlj98?{JMn!$nSN*VHmwTPNGZk}uC3UuCX8xCw_3Ccr=Y)gQL>zkgH90rf
WryyY^c5ska~wuX|D^4LpYp0H>BO7LDDyFOSD$Eu)2rAvTfc-H#ZEX+^<0>(V`hhc-(`EDN(C3}PqmSX;czh=XLK-ZP99tP+pdWtt1<%I_zAW&@C<DL-nL@cwrHZ}uy$MFh`xKfjx=~%cHqt~ecbO#cBv9()aGvB
74B``7?zXh^<W3^#a*z3)9@mRcGi+j&O+y7ydk2SwipzWZS)Pimsw9{;8RK)xdqOJ{R2cD0$PB*t}{}CEARvr!R$~v?Om<e!e@&HcmNKJg^$QJO0CF7rF^1ppbb>@;E$2v#0$J7pFk;jgM8UyMNP88E5JVA-$wqB
RA44rv{5$luKH_6f@tFjMSKw^OTmBSDH#R^;vrIX?11~o0I89=xsPk|G(lFaTkOA;wP*L5>p#JK-K_Vy7S*HVpLCenFD2pbLIaTQaGKb%3S9?k5&6k(!y59Py#%uvAMyg7Mh0{dzou_0+KGc)y*Y;-NllioP@QFn
Hh~LVCuUc9digSN-?dXox{vx`EdRtNF$&F4A5~6f7qWJJ<kgd6<EPE2bGh2|?v}Gz;i!#VL46iN#1c?tO?N+)f9}m=+$^|mnHX8x_;6_i`->FQ7r;Wa5C-E~n$?Oyw&_h@`kuAUf^EodSI6I_GWeGE8J21&Loxb^
Dxg!!ORxp?1}Yp5OQp5^DESXD$TgV%D(*CWB7G2>f<YhxXQ4t+P1@(^!1U2gHg(c<grWGSJdwyCQ(orscn$1EZmCvsGhh}8L(8c8bRBX5Jtmi64R{$oCPjin+yo|Lqib$FUEf`yO#UOc!Cu>cyeBsh%p#M?Dl!_b
#r=s9x053n2d14n^(v4^s>mHV7-?Nqx&TW6lvgRwSzbd8m;x@6D2y=zk#G<k>{_`6=pk>E&BPm+@g0KDc*%mggX(geTq1o#+laNYOK`=GW=f-Ch<X|()OK-?D&AU1)#3VyZ_Cyn>Syeh&HaALWNQXGcW^`TA7@)j
h-PO+8kue@5LKnW@SY!S-mK;?gH*)?CYt&S>Kbd9pZFfA-G!YK)<pdp9b-EScQt#kR+>T*ocXGt_gf#Y#pA(Y(iCR`<mx~ZR7k1(AaSMrwanon<OAoRmiU)g<vgT{@IGj@F-2T5ID?WXB&lHs;x5ml7Nb138D{91
1{G*I_y?APY<U1VAh#qB<yDjySqbXHSlE+na81z)7lR(aAH_gQ2^}s{SU?VvLh%&XK<~rrSb_yI4<);5?F6N;D;xqglWU~8TuKyhi!1lF#GA=y(gKAO13v6Znd8w`c^@&8G92deiLr7=;6dsV4d?}ifgj`%=|LjF
CGx?QBwM(WY7I1xtZ>b&NYua&yag<2<#O25F5T-$QUHRd;{6qy+@AAyv0m7XcjF(fo*YL#Af9lx=We7hWeMt#Z&B6=pMLW-?@J>8^@o>*&lP?Q(eJOMZ9^&#I_pTAb(5H%WC68@R9Le@8u={3F><}!ti0-e3s367
CD4GmN6quuUZSRa|1=LTGkkQPW0?(>k!fnDJ|7OG9@`r!Hd`{mOvN5oPRR$?#gEi)KE$oMcreFJ`y5@6`_X1{93@K=;eTj`CB|b7z0RBq9^#V!-wsg;@Vq!iED|k_owli#>7bKhrgEOzG`(iERqA2v(84W$4rp@3
+IC5>l2u@)KDBZxH@KvQlvsUxzSFDAjiJqqhLzMF@ee05&9m-j@2IvYzp0|T{9E%ne=z*#9I0<=_ikK++32G0qsl#w0nQ~2Jwc|xs&=q$RoiQKFMTCDl#`5*+UfQY28jFEvE^@^!(3i{8f=#-rjO782D$2A8<~n~
i<wdnArd6wqxNP@Jm(8ysYalyO~e;eh3-8Ro}$RSVVkIjgI}n(NV{D6JU7RF+Gb}thCw!_loXS$q&aE}_X-<Tv6?V4TzY~YQVwz+jzEWjlYNV}<L&r}kT0zinhPPojZ~L4xC=ZAgTW;D8b&x7{tEO3ysHbokcqes
Isp;d1!kf+dL~q}&*~>@`hO3Uo`;7uN&NgLXNONix!BFZc5@zaL{O`nZp^9V+#Md?-|eyZINndy2K{-9q07Da-0t))<SA~{O))RAwT7?7YbXhgF&1~c@TRCBz?V3>DK}C-$syVzXX&E2yz*^D(!-G8W}$ZTMAKE+
fZk5sR8(i%gOn;aLkCNY?W(#BpG|z>dD0u7K{cf_BBsWX?;zZHlWDafT{@!L$$lhp@J`h{bkO!g(V1GL(6BX>oup_mN$Tk~%DxlUBV+JGF37XDQvoPA6t56XBpyB$qCqwlWqkrhNRjeaW)k-ZKjH6)+tFXSh-<%T
HfIIvHAR8T{hGCBWByaA*iv@-!EwITWP@^_yj$%^>UH9YeVFYA(De1c*UYT-PUTWFZtHu&jhu%mT&RW<)|87&Ekh{|oKZFjeN*(UVIs=KV{v0KLCVD=@l5od>;dQTF_481;~!FASZA%LY9rkjf8zWW_3-z1tX5uU
gbq{E-;(A5OHLmD;fd3AH_4oSyJccK<+i9sFy6!Db8Y2QurbL3gSZNKP7J7U==PH@xJX=5dmI$yXq|>hAg)=X8oTsiD^9=>{BV~lyl{2M7(7tMavSDzls_Ao^DDV%Se9Zl-Br+%NXHuTfj;d#2p$^CLAfa!E{9e4
63O5qRPSXcWhXaW>FF~FB8hMiI1bWa062kk<UY_db>tDCF}Mcb%W0wy7)L_n%b*WP2i>G<pbV6Q_vAS~1R8+bF8|*Ku*;|1$cXLUs(ikt<yNh{fL}en`{WvGx>c#ypWe{mv~pU2hKb34xi=(Yh#Uz$RX4N;r@pC|
0TW$pFk4RhXp&>lJ^2xB5e5jI@nz~U-QThX?~w##pihwblnyTdbE!9Y9%lhVvpT&VKE4;M;tOW2Y@cR~&Q8`1W@{=YQ*+3QmLt!+e@j=oxsS0oLr&#<*pR45TiXq|`h7)uOzS{yM_RYf58OY6mP=0E(2h36X)ZMP
{P%+Q^SICXS3FHnQVkVbW?3rI(Fiuq#dRmtDPFmBr^;FFlD~Xmwm3O5v-n7xCmD<Q;H>8KYX8QnpI%sBzknA`u?qtH3mo2ELcTj3B!~3Ze36gm3=SUh^;mE#K~HFDhcG+q?5A$pc4TS!$D4gV6@E%AZs7k2^rb)j
?ftEFmkd}OaL6?uhZ@%UhTI;4$Di)iT$NilCE&}OUp^=#++QYFo9A9AZ^yrO6o6BHOE8X9ln$Z#g?hVvQ4O+v3((mciNg$A0xEv=BHt{GG2R||yRTt1BU=0%n}l74f9f^)r<(sUg_d=7o#7u<w)lq5@Nf#DVm)$4
^;=v(wu<+iTGeRzr)VJx)Yljfhn2J^k?J2fP7HuH)PkDCGYnn8(J^Q)jwd7WM(`Q`qc1}bRw6CLoAdx+sq!`LCLz=T80Rpf9pI|9pEH<xD^CH3k)K>aFdgH`t9n)4rH7#>+9$G2@xrl9S;x5o7g-0A$*L86BhVAp
vbmwJ)N2L^x0zMaWhqPCDVzme#8Z5b@Q3LE8_6@IPxg*OZ@tt9`&a9rdF!*a{7=O!+MMO}=wr(HR;|%{zNv>>?K4$t`CsAH+$%cFO5)ri3Oq|1WW<s>y6mrYdD-pL(4WqwUg1><>~KZB%KiRLO0D_j)%>;n{Puz|
W$%9uOmm%@`IPf?@{ZK~u$EBZ)>dAd0m3#8G!&G=9a2|%8tACaYdBCo7T)PM$ghGxbwOT4J*XB_D(X|z->b4+y!WMasG?8RG~o@rVjH7t0I*QkW0by@CX7S!CuTs78>oUQwjJC{Jdv_F6AQNeOe169MQF0!6pPKp
st83vabqyll`#`g2-<CaP?1K5d=CT1z*<c4?djP*o$2c2Rz*kGw^^z~+}RDvO(mP{&%JKn2uPjOI@#$%|MRX>RZuoUmErL#=dYXl`=QCxiKk|4OhMK~x=oG#kptZZM}=#)cpD-~(I&Q<vr0!a8|jnjab87bh1MbD
F#V|D7F9=Ht8>l6zwXsj#Cy~xY6W{&zEaeucqr4YGzkjif_<|zf-5k)Wke}wxi29rxbO0GIn?Pe{_t1<E!-mfLS(>VlT|g2)Z_}}C}#>O21Qg7_~LlYw308<GpV90C7;^zc^Pe-FW;OlGi7b{u*r>}Le~Hls8)e$
L=F95q`LtrTwOX}8ff~6w@U6@I2Q*)rB=AM<{FcY2Ec7#zocPz3G=Y8ltazpTQei5Ij;2jTP`6<*eG8oCrFvIh_0ik!zL;&gM4W{%7?#%-!4iX1X*XHwWjomd_)J)4e*bw2b00B!Hqi&GahgrWJaP(!KW=D%2olJ
xhnH<<&2m~&ISGYTC<py;(@dj+uVw`MM2Jo*-2#|Jk!&c{XU<4t8q#~Lps|rMjh)+Gbe+q6<y$YdZhcEeoZ5um9P0-->}8@w9zQtBR`fL=l2!QsrM><g-0qm%Qs`Fh^=5v)J+4{jKT{m!-ba0wRlRsCzfTePwCI;
j0Mr&?Na{XVbXbNJR8;Xt-BQb$ox3H26z{CO4?jNfoOGC98vknw_T?uFv9yjx2Akp=pNmPvfbz}p9?-|ik$cS!X#hPRIqCI=6`emdO6OdH%r@u99CnWn>|nYn6Is`>s)Q+Wj(GCKVna&8&n9L98uD|1`UJ8sWn9_
rD?zb$B~&h35<~!k=ozRc`jk|i)3oqA2;|LT>-0bU3v?6DJ9b1ntK|4D6eafvxszbDP=J!R1TxY*{*Vj%L6RCa(Vg*RTGRP@uY`is<ao*w;yLe@xAnC#eP(*`4QNQdy-T5B(;>DM=q;6YW*o%v4>9btzF~nyEd@M
eRQRtMy~a&X$rkVX)WF5NX=jrzYJdt(Xbt9VlS45=ojmcl^?6@75&0`fiD&M>US7)@*H?H<a)KAer;rl=~z&|Vm>%XRA^|B)2cR?Q9XY?=C);c2TZk2Mr%MJTr928l!SzOB#Ix{1HKK4Mx@QH>JX#>5BQZxi-$5c
Fk9>(7?gfyR$t}z(r;SwthzHAhFjLVohh8vuqJ3GtkD%^KCU`myrR5OgR}X=ZBfb{!mICcc(&&-<9t+TKKjjOUTXT{7@K{YjraVSbsDa(m{)r}yqz>j*^tv~*W^!;^{#Z-C@<8<Zgl>0h}o!DUUg?Nso;AxTuChQ
6t1-`*X?)eORu8j>*7Ub0y@H)6`}PSd94$=&@%&9m-hX55PC(-QX1I~`q7N4+^gz@aF5D%j<ZFuM(;TD53~T-sa?(?;3RyEw<(sQTT(Ie4;aBe_y@njB8bD!lq0!LI^LP26YLVKuem4RVVlD<vKv{-HXzOUAC3oX
2S;;tN7XraneI&b!H2kq{85_XoS>SZs!Me<okJlY5S_uN<Oftbs!0!^QGw1}A#~L5SNtG=l*!q64-%N$>|5HW<ho-HjzssV$HwNuC;f19BkjyK31Jsqx_+d5tC0<|S0+RsG0pKQHTLGdvvyT2_}tVic$)q}ZVl%l
=52Q1_m|r8w~L(1#HQ90e3Y`6a=yANw?oQ6fKk%RREOXnkRvZvKkn+Gb^AD4+9-d=vEa2lT>*^y6zeR1;Rim)AyUw}JnxHr+d~abb`jTqT&88a)15B1n<!B&3#Q8XN^Q<lReS6ygv+z&HA+9JkG(%X8}wB?ll4eI
=cO1Nj4zjel<IhUP(8^uSeLZIhvj0-%YLT2S`N)nhT!eoVh;^hH-CvV6m4>zL>Bfr$>c79GtQ&RQ7~TqO8N-Dje_j$-yCuD4iHYSfsuF|J|p?bo#AY9RlY12!{!xFrD0S&I7=UpJIS>vBDG-_p_wjnkOW#@0w3UG
cnArvNG0{)CGrPpsg)uRhsfK-r;-&-m)*pDB%R!$hDj?xb396#i)Kmg)GNrKV3OvdZxI;fBk%!?pz2Uj;50c7R!NYW346k4@-Ps}+@kFKak2rgm9OHaT0J<9Pm>Ph2r}dC)B!n~TtM^bV(}?X1zBhzPUJg-{-hT?
3(ufRX(P3eJV0AetSF+JussO{O~@yC5O_&E@GQ6=uY%`b1f1(yXS<Xl|Bzo%Po+&TpGr6q`r;-R;XYCrU3N(sKr8GGZG9YPtSjhwLR)zUp@5EGQk{CgeBeI2EhtY{J*<!1+&F?RwCq<5RdkZ0#1ZUWsl>gT+tLrC
?h0r}_|!%XrOU=|2w0Bb4OEc!6`Bu<@h<$3ve~|>58?eE8iWneul8JcC$U7QUt)O3g)$FSPY6e+f;8i|kOj^KRcpUp*KI2;^6mX?q_v29rqdA}R{-_`EKMR&(3`z)8mhdI8>%vW6r<*_UCoP?58yRj7&(uYp(S`N
tCGH=QO0p4XKHxrdbes*|5<();uMw(OGquW4)+ET%s<r?lqm{ihqG1*vPRiX_)fOo(i<)HK>&I|w`2~%om3ZMVfuiP{5sxfF7)>CeC&Nu9$}+EM=%3)0(($AwGqEz7tyKgE~W|Y2G&V?jL(hX^pPn0tw{;lmd@E;
Vk#`D>VkA=j_4;|QyM(V)F0qtd%x0)+DVCv-&z|g>6?L9f_<D$SH9gUo>eDQB-`)GhXsFyf8agG4MiOH;_{b>9gdl%A~7I4A3IFZ6jPpHXjz7-Na>Km*Tglxs&449&X1+KT6)WM_$%63s*K=9_HXWYp$vKnTg}tu
lal#yKc78s2c{$k9Av7DB~=wxKh1T=Gf<3%gLdE-8KJ!hFY>!?^l5)teLS_TGt{##+Zn%A%Fw{=7i;l71xw&iqRjK)YX07syTq}kdP05=>msVPbs!iZPLfVQ29A-BXm<<iEdzL&xd0Gb{<Ck;c6A+f4CqJ79ASJp
><+5o!Om;y@m`6Qxm^0+nd)bmpTwIm5>y8iwZ*c~IiDJbj`4?->AKm>T)Z&&kdGsOl64FBpUVS(kXI;@%(myFG+S3QWhoN6@zo5y3}20RZ8}Z|f<P}^jTr^HN;RB!@CPayZfE_p6GHQ~R^=1@K2l14l2Y(YK7xH+
3b50;+t$r;$z0*S$-V$Z>n%UplA@S3@4wfX>^m)VK3-fss_x~g4#pBP*xmzGuNq$77;2<frZy%Wn;>fxK_0X04!_Ls@>(@~TafYgZRNn&1=%YL(LGC}s_EQL-ouT+TcjC%lKpBP<vI1~@}g3=A*zAu4E&MIwOWJ=
+E?&9dgAOTY{9cChv15=WqI{AZr~Oji`G%s$VPED6{D{1JfuC~v(9^}t`cY3!tKt=v0*QBhr_;TpJbDpvQ~iu67s~U!c2K4+GQQg&2>~h{P#m5FYzZw5ej5h^GC=qd|etNJ*7YMcCU@7ZB=NyA&$PV7P*0lBb7`g
L3kh835Lpj<y@RbcH${iKfn6ia<EXCg0<oeF$S!6W|I~u7mVR*z=OJr@E7qc^XIORZ}=2^;uuF=rEWrr=qZMD7H^p2;2OtO#a<y4`hrK~5ZDSDYL4S$j$7!l9Kg525z>1!6^sI_fu3&)AlZ-0!5O%RS`1{&$R47C
I*lIFbLrE}acmU_dd)tzfx4uv@0pOBDrdM=Dm8ddhX+5L-_HPd#du~7wIQvuXEVh&D*~-tY&hKU1}@gtr>8Rhw3b>Ze4)oHj-eFPoxUx#V-#=#JsEr9)r8@WNe~Va-T*hbAz(0IzmiP(Jw=E+GSk2Cdyp%<2NXC=
+EAn9#*Q?k6*D%5*cFut)O&EJjN-5IH4?iOk19H!cdojR#|@QP>UAzQVvwaGq_({#e~bH|Np7-S*`-4pw-5LiQpwqwt&_S$tn+^WO{E(HH)y6<CwLm}j(`?nf`3=K&-ay?0d?HLNE3_i*rwO&q&rxXCM&6zXlua`
dtXOj_B|-E1)5gI)6A2AvqTN<lBHF@*vU4P>4Ve=h=8GfdW;V>I`y8Li@H@dYj>{3Bg@{1cx549sCZM}fgTn*T<+ktS*|WwY~w1s{HC2NjL*Og^=xX9{e|_Y_|oeixg?$=M#&;FHm+gi$aPecuBS6PQ$|z&K&Tt(
i~v#i3>+J=TU-aNl-1^sXmLNT>wHalGmGRl?l0hMIaYn2t`C1&hJgflo{ACe<}+xr&<w1=LDCGoO}I7dRPFktd3gXuN|PJjyYPz-vUWtNrESQ!Qd{4zsmAJ|kx8QR;TB6j!}pT@r8Df8gcBEsJQr%`1b(3OGV4rj
({5sZm5OqM`-^p``j2#tUUCyZdhNAcQ!O)J7xJhstW4(9XA0-yiKGYn8TX@UX8<@0(kXSxJ7r6cZX_ODmqc~8s73363eLg9s8M(sO!2;AgmT@WtKe$iiDf%&zZBy>=sgZ*9JgH4yeEe&#rSQZNF75l%p6M>PGP?(
_k>kAK#C@(rIY$vU0!{LezDXsW=!imernzu`$+r95Oe8lg%4ZxP@lV`FsXKU!7FKwEyeOmu8v+fJZ$arPtYeLW>E#=5Yzy^hRGQ<GF#b)`7Y7UlHwgRMV<JElKBqAM<nvj^BPbeh2yJKQ{WCV#6qfw9TP6$hhVGl
oZ5&!$>HQKs)tq;#|p2+O+th#fn1gr(GSE6B+r1*Kyrcfa`uAz;0Bl|_2jkc{v=YG4vy0^NG>+8Zp=!kSJZ=p#7n|iIvn3bN2v4sR1|0{Aa-dLn#g#fHdGcYl|P~|sghiBt@~4Y<qQQ`_!1TCaz$!GjQ0ZiC+84O
yVWI|;1dzSRKcDz;?81yiS#K<lhOI#I_oKVlejf~x9ZezRYkvCow%V|ot#QClnS+^_-Y$<w663%AMx3?rsX)&9$hHg{`Qz6v#_|@x-t)snSO=Vwd9`I97e0;?uKdy`C7q7-;-5$@J)P|>Gv=9Z7Pd};f;m_aeO?C
B?i?|Qjs~HN}?a9mKeO*O1KbDqoOKOyfYPD^NvuI=>pk<lkghS65S?xpB+A13Z66+@DQ+{+XT{FRrT_f=>HTK!?v?sK@GUkOq`9BxsFn8u%j`(#&1BeI^kW_-`_30D*yaxcDVxKb7B^KEB}a3PfM_X!X0cx*`&N`
MKXvqt4(PxNBGa`T`k$UQ0;IG1Z@-s<0(snN?_mU?yFm6`_9hNAmuf`gIu(|ndeMX;!kh8%s-_X+85;Pwuf5YSjM`ItanpWN`IC*k>zN-weF|Ba$WUy8&`fn=q78OWzrw+mftM=$$boaMobClNTQTALA)`Ix~4oL
t<pN=YO1)?Pg<W--vD`rh0w|;bHVmSw7YQ^^^7gi0k}+D!8?1T;pTj(Di8<Y*sveq5ss;x#0EJguwTVV;vK%AG)sD=ULlPY_d15^cPepZ0*oVnm7`RXQHr2JtE2#u!HejI^)abWzG5x@h~uR%E~knkJMef{M&2kN
0ZYjbSlwEef7SK+=%M@q;el$KMU)2q9rFHRQEA;Y-395dEv(HYL(hi?Tm(5?isN>b{g*c<@QGXm*8`uA2J7bL$)P7Qhd11Zzt_&EyV0ZZ=li9Rsc(&%hML`?Mm2v>!$7I#Y(s6aruhBmiJVcU1M;o1qN-DJL&uu5
vv{$SR{xL-a5dZtcYtjfb=i1nt(dy>T=sn1A@UcbDsGkEw{+P4{onYX`^CkEE21b-XrrPp+{Iw_ZlAxE8&8Mj^ka+nG&Ytuo<-T2jD(5Zl&+xCO-&glS+l>M?wYsj>N^j<R#Zax)cf=4UBn?a7VSWx{9&z!;yCP)
smN5^@z_Cf<XYOneI4~q6jMxV=OX_z9(vv{+9RR9@Rk~0@*%y^ncIcyDQ8t8ySvf=6a9R@fxP`NnLQ?M&z+gnE9fZuTRcH$D!OQXxANudN+q8A-KtZ5x<2ALI8tZyeIj%reIC>tyV$C>HsB2;tf_C*(I2htoUZ#X
3u&SrVAu7ID;Nq&;cUFgyPD0bGUiczYZrT5&dSQh^2<io$U}Ww?LO0p&hu<P@Ok@Wk{-OH>13uDwxeSe^&Iz252Ux!P`F>UMD<*(ExBK4?MyQH`rFxA-C*Ha)rl+EQcIa%GK0MrT<$!PHxV4quMu_+SA{G=lJAL+
1JQzlZ|sp;5?&#2@Be*n<hM%-DO`w-DX0K_PW9+CpF@5rd>e8UAD6>8W!0C8$1qy*7tYxd%`CWPX<g7#I~aRA6F~CMFtw%MLao}k(I0wTZ@Dt>DAaq*j{I?b#`DDy$Wo>aey){v7iSdpP$fDzu=DG(M)7QB_5JdS
taEUus(q{chWUS&kP`+0bl0{DEh`Lax|yBrJp*~^eo}jwfw}_s$5eu%pXihd7>86nbPLl1rhzkL4#~&u^VU6D1MbOPs1-~Nc(3?IP7@LV+p?|X-Nt#gcV+M7Omq~@cJ-S=HKaIA3Wp8A1-`Cj2dd3(b=bTc*bJb%
;wgC`wU$lrGkHymLDkba{$bktiWNWK2}C*z&1Jq)KKSgoFS`kgO>N*tdK1+Vi}X<PAKzb!rAE=M`69ZSy)As8*ogm={v!&Ipmvi-(JFXLcqzS*gM=8>cj=Ja#ikSfN6}e^MfJ3Cc;?jhF1vKMgd!GpE4E-`V|RCV
_uuaB4h&2z3=9Mj5TqLx*xpk!FYniL&4+V6^UUwL?+<6rCc#413Qi!Go@uS5+A*Ek4-HoQn@j=D(9f{RG?9v;ha)2y2wl-C_KLlyES2O?4xULbB{?$R-d^@YegfYj$AX!(8hXLa)GEANoQt*MLgIzk9L^S_0gD?v
1Icl`I9-%Ot#AaD@^SbE89)@k<A@h2)E-rk6OgO$OV|gt17~oBJS16rDZD<TI*!;;cgf)EVkzt1wGGcG8`GuE3viyID{o@s=~G{PytK+k&Ks)_DH~UpS{HIxikqi(ZdD6zrpRkz>>ou=&@;JTid5I_V+9ZWweo|q
BVk`O_dTva+GiDwi|VnI_H;1N(LMdDik*(?8%uT=q6BZLk8L--+xxs@%OF=UT<oSVX4a_6y_OnVe@HV2fjwByeABPQ$0fD!A>4^xpz)&4X(vhk`&c#-d;lvUhc*ibW#S*Lq`0`T=-uE*eH#3yH5gtyJ3rf6OiWY7
hs2<4F~Iz%u8U=Hi~e9LXv*Fr&Jx4z*BoZrj@PHQKJ8Ov{7P+C%rs^Tb0mF%3iq}nF_n6bUXx*3id}5T(v^xah8?EW?t$4OEmT1Kd8^Hj$SxbKi~(vH<vdgp<uE`OR69#-98|5`rO8%J02BLO^|6*ZTK>4MsJN%>
!K`-AbKhCjUFK`}Y0RklQ59UdEHwFjZCz{DucWu|vD8}OQqz|hTB~Oz@E$y?&!mB5sOH_vO;U#W7O}*k*jFuFvY5p~rV8SAZKraxS65UmYR%K(JDa4>>ZstV@Ztn+u4EKzQd~C)FgV|pND>#KFAjgzCtMGd_iMVV
t->^jQ8_PDjH3>rc8)&aq9q?^fK;+lGl4!LyGH#Wrzv}NuFH80^UPmu7hSYMU&DSpn;fQaqmNbIX1WMTLNIcwas~;0jih0sft8WQCg*Vg@B@LANqEg=f=T>h^}2eOfEjnkey%JD!xLR{ts_Bu(3zTot}=_2y}A4J
IfYoe-VOiFwns#6R6j5bHJ`^n@Kn;BoNrzU?@K(bMlcqCC~HxbRv8nSDj#oYE8B}r_$hh~hEhB@MlQvUsuAcl(@i<AXs2#r&MqN0%oF^^X;csl<6AN7*>kuTb&+o&bdeoVJSl5llPU9aJNejD6zJ~n+}P3No@Sim
ci_i3`E8g_tu1^{pR`z*WNomhGMxLI%55!Zmef3AQ2ots1-9E}M`@3;`?5ldh1^RdDO%)o`V-6^?tD?c%nUU%op+drF+Q%hOfHg|oZqHbr9Ze4l({0>=$Tim=w}?><}vZv#e-_3KjRpoSza|73rvD!5~CMZdBs)F
WZuXQyU@zp@25+5DMxFvsqyS>)nH>s+F0LSxzFlReM@ZFKm>oCrn@(xf2(=@2y@%=NRV6}N;t6b;Hv9=evxp}xIpkP`&kA2&ry?PksdO!XVEw64LHT@6H9G~GziI(W`@zIK)a;rEVx3Kq1jub^a`ijq1G@-5G60r
8dFm75q_sK7+yxp<(|N&1)*x58EV}wjzn9<_L6qgGN*b~H|Q&7=zTSf$vO#Hald|hqs@8-^dQoOU(5@TW@jZQNGlO<`DS<{Of%g7+f_X%qnYL>3?Q6wykrMS!fVVZEK+ggn38iKov-s92_A-tW-q)7m*I`#Hxvb0
A&z?qzM@#WzpOLTsj}EGmuMg*w1fj*Ppu@S4F;J&#6zh=6HN<9$a-6%v9fL<`40cZuWc*ncl=t}5)N8UiGO5vtCD_z?pi+buSK&M1IlqYPHS+@D!2%*z$Wn;(FI*(yCQFR7%zfN!67VSccL@1k@UCm_#xejxG9-N
NT}<4d+U8XMJ5+!x%aI9Eb50v(+4GcY#*yz)4yMaGXud@jhB5j5sIMLwRCZji}EPn4LdT=CH1xM;b&?cd6~FlpAI9LKDuDy3{l4Ifu2sTvT<-EzCdnPb|4NTB|ZVq;q?HZXF>$vpoT~x52<wGX>?EQg{BZI&=nXU
L|Zq=MPWX58GM1xU^%-JW{Icjwh|Lb5v|10L<bNDJA-Rzk2GG=2o1!0p#q#+Vlp|AIT9-sMl{l0l^!$eeVQt?H}<;(eOpag^=H$wi(BgE<jf)}8x?l^WN$?-ur<Q5cP*Jo&_ztEXmR5V+oa-^Y_9W)AG?ZTnNC!u
Q~%U`mOULe6z(m^((k1U*`aWSty5iyc17hP`=H{ErC$;28-RD44@<V{=cA>e>pi!a?w5_19t1zRbXhyK)7`MTnCd8a$Eie4fG9|TD(6nX>Qj+6-ZF#UryGHr<742Y`$R>}_rvU^dbuLhRRwPFlj)aG+MH_VW|o`h
1a)&+4kCmkVl^?vVaJ<z?`6`x>=^0;E&%>G5bPFyl_fO3l;hbhOY#P+z&gB!Bdfc(htRpEUGynbhYx{Qpo4&T6&};zez)0;raC+nNI{+@Rah;&GOZy@vedx8xCLm8-BB~HKX+IxWDW?!@S;q4V!X?jNYc{_ulGGm
T_}DXR;)>>Y)MBKErfaEeC1FbgPu@k>;ondO}HG`Tz#zhiRv+}U8;xTRPILgDRUM&ER1K0)SLc3s2Pl(kgsGvstZ9g=;`qvb5U>4nF1P<TbL8Hg}!MmD|zhPqpG*@F5U?)qxGf?(1!D_cfj482K&$C=W{=(H)t?^
AbIv}R&L@1NBT!(9y2Jmk3A+}2qbEr^q%MFlAI_Up^i~vc#bXq_ov$V`83m4oJeP@ZA`~6*Tpr!li%P<!<JQVR36gj_Sm;#$$642Tcn?C{)y*#J!Ws`{!)o3&3+b`GZrW&Y5s{u4Jlp^_|E*2%m(enV@BVwH1A2;
+wi<C)uWF_^}}1=9mbR2_~XSjOaXD+jgTa(%IN!nJ{8{ve%E(%o`SXp2EDj$+xhc;QL4O19WMOE?%~mj*Io|rI0yrxT^BT}JU*!~Ycoz#2HCp58sa@bwTgNUnu2vOQDZILCVQ=fj08<eUreqsZY=wQbRK6@&sM(f
wb^p3CX;N%jxdiUUx-r6Y3W5Wr|R2)-8J*=XN3=fyGmhUs2j+L9PuHd#CFl&*Cmqhhu<ahRIA}KTRWJE?t#M~o$8|0s&^s>G!ktTl(<!0E!qUUP`P*>PT=~GH{oickYCLCke}@PKu?r_S>ZVQfyuR(a4B#B{XqK~
^(8Ng8AMlnjEoWn+p}$Q@K_vz8?pPuI^;|w!U&>+>Vc4e4%4fFfD%DD%t6h~1L1Qq8Bf9n{yyl6<zgG+uegd`L#N0dh%R`&xKNk}<_UkOmxLZH!QC7DyG(H(4iaaBCBjoKxS_*mfK0f6+=ZrFimAn9E9MGOqL9$@
sD;8(u$j_=>u?^dvo1jX@Cef22-KH4gZf8ZFO8kpr0%{~5ZsyF4|PWrC`0?uNwV|(y-xkZubQmh2||L$*I$!EcR9^;n4&L`-m3nTIHg{uiS1}-o2w+vR*F4ZL>U$2K<7z7T~R0>VNb8Ih`c1bYKB8Dn@}Tn-;=)B
wnduDt!{h5-a|T|%1t@KnqPOoC)TS|$V0+R?aOnhpWq(`Pv%Pa_QIpeMxGNYKNbHZ%YnrCOVfpvL+w`2YxG|}&D7a_r7T`D6HNf;t!=gQd71pozvJkyI@xD>{j<u`mBlz2y)hZ(2_WNbo4;%7r%Rit7n&zfBcU@~
fjV&#7majMP)wP3t*^3;GFgnI#@c;A5I$+W&z**kw3F<wDh5{#cdS&tmTaME7=wC=N4b~wQPqb@ihj%Fu)m~VrA-{SV;ivI>(C-gw8-VZb348GrG3aH5dLN#I3CGSb0C8UB~O*<=CfrpC61Oi@(B_T&=z(@3-}Vr
dFV;+x1CZro1$tGWjbjDfM7qFBWPd+o>v=f9!+#nEp0Z{v5n>%et`itqTURoPJ@v`FR;;`PFxnvx~<=+N5|+mVS8E@BPncT9BZ=uc9Fa`l@RM|qn*RuTsuu<l$wmH81=^bWvsPARTEa(lG`H*sNeJ{S7-4!Q+?Yp
w$^4226}3k&whM?(5Q0jmVP=@A`;o58^D7OJp!BAgqlmp0lu@}Lz&uxw+EPanoDgbi#<&Zt|5H@MnI+bklYLfC}X<;tFWQ=w)Rm4rkZ{38=>+TT3JWv*tOYS%`WB-6^klwdH=9E8C|PiX#LSG!@7pOJtwXBJ;XMS
4Ez0^ETV&?WlnDFZJ`Bh(tNaMnms3b5Rj{Q`3zJl+yf(#Xjz7fjH=Kp9UUtCY@6zrDbn#0e2VKp{KpRjQ{01;Mzq&v{rXt%+2DlP^a~<K86hf3XKSoNYfFYoTNu~N@<bR;Y=k2v^W=|-T_DvuSF?vbX}U(`QWvou
Q1mY1ef?~FjqF8i7ftA`=Y6=X!UbMLd3d~F5lX~)qDb7PzKi>0PNWCug1f+(qScfm(l}30GM9xm)Og~WSWDfhZQDGmET~>r64<@cQq$;kfua2q*=85P(Eu+)iG5|k)G?8|C3H{E(V1IpU(g-uEpgeJR=3eMWMH4D
nu;v*EWrtnL6K~8FobL&Im-H&mk99<ZutnGhc~2lGL@T1Y^;-TX-d6)Hde7plp>FAAbdIgWuIn?!!HP5bRI4Q2do|-hxpDUq2nN5Qp~>QReUe-LfQ^B5mKp4$qhbUn9T`rF!vSDR``fZp@UGy{1G;Q#==H|;-}-!
QoWEtOb|v;3CIi@;W!i{K&l!R+TxK0gy5^V1^FMAgGk&<^hd*q;ZO%7Q6UiwA()1*!34!O&RToLzFdHuN%%}Xq`ZkhXdvJ5Rjgfb<d1`PxB#yt_uvS)Uu=Q_6^~*YR%GG1;&++`VT4MoW8!TIvSoBHZl59pyu?O4
2ObvFQ5d*^XTXbiEVWB)B!Q2!`bLSLBCjy7v$VDh^PSp+%4A!zWks=z1LreRxvnOq=y7S8&+oR|&_O)Be%G~^;8NYW!UZ705`!7FvHl+Lu)9jbr5$pcStT`k?KWyO6K1)Muh!kCXSwdR)%dmL=A*-9Pii)O?Tl{#
6Mek$O^&1eo<N&6aIyLj{S$o2nnLI+*EqV{`&AutU62{bPKOKQBifgP++ZDDSNEm-3g>Gs6IgPu7~vV~41Z6n4XT`K5FEz2L<z0SKjJ%$a%{^J*9QNQUJ;i5>F>FPy=l0HU4^4*51kxiM!N(NC%i7{+88!fp9V7w
g$^@|f&$N_?5qFi5%6XfT@L1==VGyTyK0PdEZkkT0@?WPfk`PLxC!$G9s>D_5aK|{QPoh>1?w<h5wB+-i95MC^jXzM-7dRH+1kpKqDkOAF;crvTCD2rcv}7p@$59+^FJqXAMg=p0s)Wa6Ub<|fQW{Lik7Zga&)$f
Jwrd4y_~&4TEz{nwi%1<1;(mhHP+bjh$0<bV2`(SmJehX;Z%puTvt<yrmuc+?Rw)(-&0{8GCejhv(R(R!irS+S^84-HTAZ_-EI*Lo!|`~+3$1HRr~dm@HTCD(Xq@t9Dpxax>IG!x3XzSN?D<tf8w~qQ8TW2^NLb8
Mo{db`ru)u9Te5L_0(X#zxa{f&krHTSr)6J(G7Mg8YxX>uA&*XDf}(<ntPt*brkV0;L5_#+vE*64*qEE`@DytJF(ciOT>FQgPaOJ^^LEZ2Wzdef7?@MRL`ab7*I6U9=hlT_l`X386vI;s`7U*&+fiHVuJk=_Zqa~
?+BC0UhF6N3!xeGK^uul!Ux42OwK(Tk^k>RDF0%L#8dfL@u}$}b*6o4;2?|0b#RJtUr4TO>|VV?Jvn_gZlqsT_eu<5I|wh}P~M4nQBm6YyK%NtU&+#z!7Od{iyZc_wjfBGZJQ@)Lfo{u$Y+(sahD{eOiQL-ehxmd
?U9CSCdxkAw!+=aaMlUi2oh+Njfk<(0s=aXmnL|J)a{m?ShOT4FzcjCXL)$HyAr(%w#I4v=r@{63g&Z7`#GrAZ9?zoJXC2=A*Fumd8-+5&~VK3l5O8sQ@7-Oan-Ws_lqC3y*s2h(#H+=EV#W6uPEd3eB}dl8_oQ2
qb_fE8L^I@N>l?^#YMD9t|2(QS^m@h6Gxhz@Iw1V$`w4v&8!{hCWx{=C++rckwa^?Qsv#tN;AsSEi<$~%o`QGgO}Scg^n#=sCij(*nC6v&fb@ggkk-EXGW-A`7bU1Pf-uD^lrs1#4r3**JYqq=tNw=FKMo{2f2&x
S9G2zrkVkd2C^Rk_b8_NCrci(Hwx@_Q=hL6)5W^_IDCiXUkQl%^+JqlbtGaRyo7fb{8F=c4p#(LSX(q7TpL<i=ic3(RNsTj0eWthyXbl?Jlbs`JKb@uA{dl{eS(|5LyjJK0m|>LybJ2xkZKP6e{hmZAJ@6kzP2CW
2=R{JDe1|c4nCsW;&`)sMw8A7dxKBgJ}~pLM)=JX9VAircVs=(4RSeS99_2dZL-qi&t<Wf`IZHjJ<UiX`bme}Ta<g%{<VYPKZ*WMJ^q`nduSU~e;%6PKRUohmFF|<*`^&FbOu<#DkFF4el>0r`owhK@c%oNUBI?(
=~aC*El%%|k<6zLfJmZLcv!Xk&jdxOWt(!W(^E8vOviWFXg2ESI@N3{$&`$Pfes;Y1JA17F*EQJ(*b-NECJW}j(`;ieWoecW4I6tHVNOwEY!j)E!@dtRN_Cf8=1s+l@{CINWW^s-Dc#j0GqG}w2ABCK}(eQjJRZd
)nLY1_$PdiIw@ONFInfv5Lg6;gL~*A_$#XL5aPQn3691JxC}qX{mh@KNz&|sw~}&4t^E^mQb;Fuvk7QCS!!v=kVsd%oM|i!z%Hm4uY@`5X4s0@4BTNUD#8kVUvvv4;#bmTqDDAt+GcHMy$a6bWN?QcKm>?0ZL_#F
nrwUvq%nQaSYf*=kedNBaom_C!T;(Hw`^NALgA`$Rr?35RsKG-)>j&0<HpJolsi?+)G4UUoLFJfjWj4;%uwz%#aPdf)3|iP^Kr2D0Xe3vr(f@;p}<%@IUyDwrUdg9l^?Ot;(*&RF6vD@m2L0LXdOe$>CQMwa^HT`
VXQ+7^W(TopS|fP!4B0QH%^*n_enB2U&9+sJCT`_Gi~e=*^&xBa8`+$HvvERTD;O&_RAOibGrT~#ry%&Y%Hk~)>LklTy*=KlcbS?X*@~#H4tY#H^Cl^ax#A5NP3Cb(dfV{@M?~+POrhZ3d=w{)Zacpe1lV@mo$}l
xGjO~COsuh!}HNiuBb{0Rtfny31=BsnI0HA1{aE+V5RsEoFTUp^_Y<snnQGJuMctmXU^!bwrY}Qh+_+fFQG@pm9@RIT9@vBD(JP9rGa;e6!4=`_0X424-|dBW6?MRw&ap+6TuDB2$;qX7jBR-;uBoPtRdaBC))P2
o~(#%oM21BjzB_5$>XvWx|3dc?@iQL@I{Cc*5mK?mx3?<pLC$m6I?TE$O+Ojc!1a)hT~n>3y>TKf|y#O2WpM`6SLq{@C!UdQyQqg86E`<Ae(%$gR72#5hzSTxW+32vz|ygS3!Q1&{IB<s;!*2Fvdwm?<lG<)Bw3<
w%EgVQtTvcR)0=af(FBXcnbW5AM*FbW`q|%1*YniU>UflB#05FX^bye-oUhL#d~NZ=|l8IeT5KVG8$!@tj@%*`EV3L{-$d{Jc^`6#t9+lX$fPma(1pg-;$LI3s_(AJ9(c<!pp!(s=sss`2&nV6?V!RX8(%E2s6mn
U=@hP!LT<-0LAtsVlelIJV(jkIHU&i;Y@G~JVsvZA<ja)gRO<va#dKPGBi2~kXjPz$V2w{e=VubloPwf@a4wTKH5fHLv_ECFEC?D;agkkG?CUAW|psC#3Gf{p7i%rT3f@Z`dBZ{`%Y$MuD7X@oWmS>;b)oK(o)w1
ZpiV-$W#}J3AMMYF7UJ2+h9w@P}_v;U4}a1dlmb6vG>+4?UV}e1LUfUOG0DLX_vZ0d)N34M<>d)#2@KyJQ_|@G;-O|?(#Kv_KDV8vXf>hlMqS&;rEC^!sgnug-gGEuKTB0BoEij*Zr1ztCcWZc&d!0Hq*H%sFr@V
_um0^vg0&JSS#>pG#ky)Uc<xDmfEjmlIvPwvbDSBu6Y=2foZ~GPGoztBXk$A$?%G7C)sZL;jbi;#QC6(zd-&L=Lp$!MB`6oTY~o4Kix?Y?-2n+fAN?o;t`~rA|$WSNZO$K^@RjW!8Nd$A4`pq1Q(F<E4AlAxbv2(
x7-(uaRn*{A>cLG%eB(1!K-L*>oa1p_B&2!=*;yX8%HCfgcAP{UCAWLLiUO{8%Kb<xG!ExegNm-qB^bQB>zf#1{=%b(>i~fM!&D+#8P1~7{oeyog1w6PSRz7_l%=u8uv8fh2$^YxFosiu6I}S5>zW+uiIxHsdx{Z
y_CdPBE{&ax>?ajy(IHO==!QnI2!-KXX#Q)YW;|gS1J-1-W+IZt7|HLz#8a`*Q1k64$S7~6i2x{sq0`lD-M$ELqE_1@hZB?tf6c1dM-p+D_n3m218}z!``*n4J04BXtEqTl&k9{PMuslq+wC%ax!dKWPxo|+lABy
#a#bXr{!XfzrI_(YMZPn`c2O$JzUkHE*?*o8^Wc=bZ`;)Ta=cL#CLjvywm4sz6UqZy)o%k_Z8)6qRM~qS?V#y)3*2g8+Ze?CfAic^c|a*;?}eJfQwzU;*B5&NX)<VcLp>r)yg{InWkcwD_k&WE_Q;eVJ<!euYt$-
jPZw}xNKg)*~;@oJM0D>Q3AJ)8%_4{3aoHOshSRTTWrS~ECxb`(0~=t5u^*#Yz&L+9kkDc1l$XxgIBPeTPYH-Sa+@>+<uRY)ShM=!87=;xE)SIo%n%px^%ozrhaI9OzyT3;vm6EyeUke80rQHp<3c!q*`$W4S?hD
PNEGb1E(klVI&&DUdE5i-o#C`igb0FYz~A2Ko)PUaF@HQCzDOs;78h&#Z^9Vym3_RQ953{AnZdPbWk5{QQXs~Rol5~_C@S><1~l%<zEFkv5R)s{-^SQS@crzu^3GLLnODyvYJ@J9~VeTXJQf<M!Jy|I0P63okW3?
=pF$BJUuj7x`*0LkC(s+)L&z=x{sKES3@&#p4H*L#6n>hsI-KjVKyashIt4Zqb&9ca~E%twzi$*hgyBO8NvhEI6nIKOq9j-2fy(JiW5`GN%jRyDQ;(L$6iGl*41Lp%~9YznSfi^MzU5SPH>|;p?WZsw26sgUX>hl
w+^Id;l5x9+6IczKKV^CO;lR~&}DMEa8<q#-xddgWl)d1qvnc+IKu!Q<2n#SZBdG@^eMsx{~)WdCvw4^aT*FB4}%$`Gq)3uL=6P4dc!i<0jt1lY{wHprRaxg@(;n{!C+RyIo^-e=s&Rs{T9?9Pxt}rz!lgDPecFl
3xvD)A=Z%x#47NJT!9zjpZG11;8w&|Bq4e6445puk+!jCm=_CX@gy+drZ5?_#H9eBJ$xYSjGALPc^Gx!*V65X2RI*BfM9%|oJ<rUJv5;w!V|i!-NqdOTVRqf46g*!8jQ9S&xG;fSo{I}Br?ScFpE4aaYM7Q-<;S_
?S;1BI5`&Q)@+fwlcRM#9kwzwaRcn9<n-8@`x%LzTZ`ws+F<KW+{jxRKHoXfGJ_nUjT0{;B{!LPN499T@kq7QUum<ycUx8)YB@&zB`VGP`9z#g82H;nE3`{s@M_Bh;~q%_li@bMx_RAwwku<?{{Nf7G$e>7fd~lK
Zn97JDEab)(Pq0j-|Mo|-qf7VPsAP=p<J}t<+5Z0IIVplI+XTn;+Z`&3D{EbT$_l8;^~|dFEXsA9ra8`dv##EO<r_6`A9y7>43sPBJP3Q(R_T|+{x)1wW+p^%O~kpJcM`Vesc#z4<G^ikqSRUQRX$q56ZWaruwU7
OXW)G7NAOh1_K)QcO+_w))F`BQfe!0do4r71iPZ4KX>zS!4vS_AbGc_?nwdj|LoR`5>D%i?S;t4)=m*>{_56}x=Xw>z9?~s>lUPG`@r}d?yEbXX(J7gEHoI^hs%<LSnOQ8K%T%S(4EYcblB7Bp2Ow;qS8DSoP~<k
+wgia3Z}AMiO!18$x81sLgCt_V1S;IRsK5S*(R-vM913D0AS|Yqjc_U)!|@WPzm|ah1Og{p3GR!an(ba*oG-7!)kksq#^t88+H#kY+V!l;^Er%%UdeZLuMb|f=`o6#Bg)==dtx8N?K-}tx0AU(>FmsNiwy7AYmNX
D#)1EqEG#UN~vU#Nb3uUCj54w{e(<Blr>O;&b|r^1I5&$+72>_pX<LM!#=X9Y8SKF*+3JZ2rsd30E0wG#W{bmSnGYfrc(Rto7w8W@3544+i)^Elkwmtme3;<cd@(ta_wNnSB6l%DIXyd*ycb66vP?)R-6VSh$GAd
;KQ3Ft)*YVB@~NiAwN)$uZodm58(luO>YCM(GLr&OHgd2?~yv2+~}A2=uv^%*Go|=xGc7tL;w6MF`N~k#;0^ZAWLR43+qg>&qBIzTSeOLWLuOz&^c&jZKE26$-%kEV-MSdXpF})&Cqh|G4pTTrHb=evs~m*DRkwx
!4KWLNxw93(JE^nEIO+qhq<+L3G{nP1zG2En9$mso6RN*p$C2>WI-03s4V|JmD;7M`xa_GPy0!~(Cs|!xD{wgZXzF25$0t&BcoR(c*NHAhYzGP<Q~jDB$ro+Qv_LqM-&SWKrnrgPf?Gwk+_;LO5@ND%`GArj0Ytq
2XY`A1-l6yz$hH99V)2!Y}-!)7~N3@?f`(WhAiTjTay&~#YlEcWk;o(B3SNg>!(~JU4j8%;Cm=Xd18*(o%l$45K8$h=!<%xj(L4(9q<DIAQ!&E{gH+k){s?3d=pN@GjJw2qV%QvP%~z%kL*#px^`dnBFjeYG+S!<
bLxRO+C5l&M&*09HuQT$Hca^ruxZmVh0iZb+XmN2)v-jdZ7x2=jpN@5Q*gLs2)_yyp)_!jcNJUI9kG4TwDI`^p5k!qDZXOH+s#xo)hYZv8QRdx28&FcZ_UF;#Wu$4-~vu3ie&Hb7`V%FN+M_MD2_bDZsBeVed$1D
vAv&S8}UNyKpnK_Sr)=KuvYd=c)jHxaKh_M0=3Tw#B$jpRR?PP8z1d}?>KLGE@f#Pc&OZqeNj!um|CwZm1rgvy_e?YO^{dEvDf|L`f<Zj*V;1BoeDMFBnCKzy~xgs@=l4KQ?b_A&$<yN6Mu-G{?}#u9c-U&>c?OX
{{TzTby>D}OtMM;U->Pu1@#10+iv5>no#bXS1WNp7%bctKdPUrW_!56Db@)@4p1|v$rY~A+V)-@gG00foqWMs+ya+LSE<Y7J>Bz~tTS&G#Ij$p)i~QB$YHU|ld2O@XEkSp405D+M%JHQAU~z66g~niIs%gQH%gb-
N<POuc_mSSJA_i441<6}1Iztpr^^>?OCnfBqVgX#Lw50>P&EP^A)Aw<=x#YL@f_tmE2o$Y<~PjHn@k3`osE-+Sr&nE!po_Wilf?tjp8zN3oDiFg<W7Kl@E$>UpklSB6YrZc0fnvDg870v+whZ7hg5E?pB9t=8?rh
j?2q>r=Ho^-QWg>cc1sC-gUI=mb?s<PBgW(`q(4%T5=u=u}t1`uBvs7+GQ}_!ekQ<m~Zc!x?OC@uAS_;4vE3q>T3QP89|=n%zqI-QOHKquzT>xGFQGcu?yrNlQ(0^c6cQ0Mf0J7N));o1Hc2+2r%Y5jHeyc4&ZIb
fSpnYy<EveRJ<`i&>U#?SAC$q(o!gvfQ}8?StaHY2k=caNZrh}S#`Hg4}DYIf^5M(B0`1>?Umj!`$9duelo*eC)fsqm*9l3Nl|YLg1*w!fQ6zv5liUAp|GPpGP0v;3jMT!&_~#Jz=nB=KQT`chr2ddmVZN?RhAw0
Vme6}EAgkiYAHO1-fmb!jv<@za;b~hLE<F#fQ<N`7|Tl)n5kf+2^YRS>4^VO{jC6)@i*Zdah@V@9NviT(EHI#IEkAMuYzQ<FF}*t#PMhi9t(ZIMmz<Z8<OBO9K*4=XiJ&BDIiIMa%kmr{wdJlrkY_zodfDDf4m)T
b^UXN&}PInp~GtJ?X250k8WM%BmEk?cwJX824!;fhp#fM33++0N|y_r>r;c;<VHe4-rKPA+ZNr!+IZ31@|^B3lcM`3wM#lZ#Bq*w0jQCWQT$QO=iTxC;#<<w_#VF$KH+-X=htp)R#Bz~r^RPtt$45Ys>qvuGl}>=
@+JIAC%KKK9Wea+K|8!U7H?yG+x#p%EH3Bg5(S<M)hYCVin%4dg_p9?c(Y7HUso1&_^BPjF9S^s>ruS$*<M?CjQ2)Tz7z7HOGsCBvjNwg3xpuG8mvX5z>|gqIYy=exvTYX#iuXCY2^w5$}UmE*mJge-DzeW&f+gf
3M^%?g!h+3;#YhszX+a(b`(L+qDtrw<a~S<N1+3-A8rhKa9Ir`7Dyx;edse_0xl=?njP)gg9*YI6k8u-T;Z^*>OE8vpAxT4QNvt*i>M{+`RR4%^N$q8pxOMyNwV(wbe-`Q`bW3mkIC1d8nD~t<<R8oa{@c5SF!&b
{lYVMULh84`h?!1j-0QXt&#J#VYnxtLtmFSy1Jslv{Ajv<5~S{^4Y%2IY0h2_L*>{k9SM)-jiz{8S3%&es6dir7iLc7jw-W;VPynTHWxTlf?qTgOY-1$t=jJ-;3X=lkOumEaR-H7AB%sybpAz-@!HDrSLlC)b)_M
TWD3|4rO<Ur9V3sw+_7Z(CQq?_f_>bJ{Qv@{ZZ<hwNhpE&zd#r-)0SQve7ioubLh)+vR%a2c}18ig5}SKNY;~iaR#BUdxc5a4PZ@+`*Hc`plu#DuUyT4GgR!w30pOJGh2tf*+Q?b&ZKYhjk#Y>NVbvw^7OV+eQYp
Rqs+O=TFIOTx6ln>1K%E@F45>x&t4N8>jh=WLtJ|^vmm6LVuLa2>2c!QGF9?B1in(F5O%6CQL0R(qV9hVWD=u=taN4*wtC*lXeLljcQN4$H%Q7suC-+T>Lw3!3ex0^8VJiPBqnVhfK5CCEy*1sErY3QpTJJm&h=y
I1CM;dx?WshrdZK?Z5}yZct6EL7%9pcmQ4}-nXqi;VWHGZ2ol1<C8(nFB4A*W8EEWehF*kN2^IPPQF-QZI-dmjHR!0oSlM3l1~VQ!prxDC8F{_)d#0nz)Lo`!@x>9G>_bn&(TC(g7acn*?pGx#2@ka9h$)6-;W;-
;66G=Id0SD0S3Lm`RaajYp_Z0)vN&3;iqIPqC2sSnn8A=HC@X(PXPWzDH;Y^qnqS9SJUs1h#_?^ZB4a1blvGTvIP`vUSa$sEcGY^lcin73Hq^QTRxW``g7X7BQUPz;-9`;VdXEh$@(*7`F(@z$>+`iE%M*wPqZTE
iju!5yVV}&_tKW?jr<HOdO_^u@`pU`-5e}9{YBXm=E~NJyNn}pUwHs^CF<;d!gYtZ4DYc#^i*;i9orl3x1K3KQuQ9S$Bpo}x}jiZ$8~Z{Hj#Ej-$gIM|6f3crpDPdf&A_G0)&z?$f3Mj?q29Ytd!m?f*_M|6uP37
jJIvNFs$-kT{S*Jb|yGk5_JZw6gPPGqo&}G<aNB&KAFeZk3!ms9?MV;(4%zx7;YzHoXV2J9jD6vVoAOy5zgk<<chP|OE^V1Q01ULZcq<o!;E>?Buj9jGzNUeTlrBXZN(9EqT~X|7r%jV>?X8N^*~TUXYn|EPi_--
)Evd@h%?eA%t(-I_10`5rjyO!4w#J2P#-1VL?6i{DwPOS)N*&IyZQ)0s%$FNfJH<iF-9^*F@{&dVl);Fuw9}`rDtjzSyG54&<bksApHM-!!LmC__IPjpUeJN<pah`UeqUOxA1eJ1)N}Sf^)zTM4>o%0rkOkOmE(w
-pc>BezX3?4JQTIgf_$y!58d@WB7I82JA$-g4t*cm}1Mr-_a0Z0h-mo)ZM@zTnL8a6ts&nae_F8T%_(fJ=Jb;b8vW>?f5-fe!Rhb$1of(7hmBtE5W}+TVWlsA?k|$c<@ct+>l95S6%kUKFNO!^FTk<0rf(DE8e9v
TK?o+>d3#G0<Rjj(W~@Bqy>rzkq&ZCKH9%s1MOAG@5`GI7wdycy;P4_FaOQfM~=ZJUXn-N4c3AE=1F2RVz1*8yEClt9P;Q0{Sj42;)s=4V{Ib+jCs2i^r*(>rzlo(*M3m?o$SlrN>0*zaZ%XX)OdhG)E2y=-cTR$
?4UdLb-EdK0j5d1bU|Czm+xi{YVh$nP=T7W?_sq3sK)!tQ#t~vEMATitY6h)^$nl}k>VEgnDS({vD<~?gkA6`x`|lnmg=7J|L{J~bz#}hZ!~oedZ{=sBr3~g1zz1v**{Y(&c@-ASqh)}K8<xf^ljQI!-WufqJ5Pq
;cv0}>MzEwP`=a6bU0>uh|Pc7sJ#pw%rP-Pp|jO48Ls*WpRy(D`@&7F3zm6KL1ASDHIIZu!aXL+V`q7l=mOFt+6JO@km$uxuv}Cqk2oo-{k~svpcEUmjl8-zI%K(8cGHD9Yv6Uzjyb8cxE--~2=!1cC8CQv$~p(n
|I$j|k2+mmgayeUoPmeSV}yf5%XC%UcGYj;n`Vk-HcF&N^9%47RLkGM8p&epV{Xo$v&wQW+}=iSu+3(NyS)>$@n;Z6t|x2pO=dsr#e0J7q+j`DD%pF{w*|73`j(&qH$(Fjv)Ja;Lve~VMJ}R!%mhsr*=}bwwyC8+
gQgHR%#m|ZYQtWPw~mxHK>?sUmg7#psTv2+6;s$GB67F=G{`5?*hhRl*#b<J6m#o?&Q`DuF3ZCAVhUIbyMP_y0Lc;f+&<nxQ~p(?6jj}3e&Bw}(fX#7N-|y-;7_Xk4*#6z)Qr=Aq8b@Hf_$O5SJB1gpvvWH(;)v$
_}gK)yjR&Y#pK#<vK7iVvbL%fWSC<ifx1f3ey5@Q9Nk6f6wuH5rQO{Q(EUe6xlIaZ$-|i{YF4DQFoRmn@6=|PzY1y_R+PXt)xC3gTtp?3Zu*hZOZD+$R*OES8p9UjO#Ry0x$<JeA-GGFikGz=C4<D~>_w`qKE!a+
)~);zcvQ97zoZ@$O^My$sLcz^Fb}BB{{NktR4a5vSxu?bpjaJo!*MFnocFNZqP|IAvbWiz)|{$hx>JR_h^kLpPJF&2xe8?TLE!+pWLiOu!TEfp|Bd<w6`i?GwO-_)tPELTL)|754)_83LOR;d(M`>d*tQj?rGCT}
97n9vB*6B#k8G)M0rZD+ZP&|ZIvs#Z`6*mS;R$t8p2~Sa3a2waz+_=OcxUS7I}6|7+csE1B33ZHq|fa8feE%DmI5vA12Wl@_U8Z0>N;wHc$<!uyrOQ4CY%Ik!U^yoh(I+E;t#|;*(p~WwHC$O4$87@&4Cfiz$u)I
PXoQU16RN@!Gd4l%|sFtskuzF1v+pL9LEdrHCWWpO*Z}|J5z`Nl`sNrYIuGxcZm70vF37&eR$psNJ{;=7-uVI1>IDy`N{M`64QR%Ce+8v31Ftq=bLS${FUrKSjtAQi)(L6?=`UWQR^z)Ur=z!)*R)_;!q2AFmr?$
CS1lp%XXSi+xke4z%>n->kEb;MMLNMIR4`H5O0Z_$QRrdo`bW<QMwXGGZVzMup4<9O%>NPxIoLgUP4n_6}<w6gRTuW(G`5c<B3P0uAvrf7hEX`k##Y(EpVyS&{zn8e)4zOr_LR9Y2uLcDX;1j<;)IJ<=BIn#KOG9
mZoI?zv?L}#l1>*i~Kr{m-ipCJzuAdQ|$~skW6|wiQVC4V{)SnR*#^@bZqKY>a}&I&k5EjZpCdZqh!}ATU+AjXl0785q-vC_Q79&)*siD5K!_pJNj!Fc@$fjFLfq)qtXw5%Bg04W0^d>f>>1#1>R#y-qOY$n>sf&
P%XiA*o<w&Q|vdVYiW=91>qM{FA(Mi@_5Gm5L(OkMG6iRxk@q`?j@Gl?~4Ambk@ms&DgQ{qW5W_g=2*fbPMcaoidLa2LB6j7w~MHA?y~_%w4p<ffxI$W4MkW5Qwk^GhA9(JDFXF0(92WslX3(0RR7wD~Ug$PG}x~
7|Jw1p6@4{aSnaSuydesBcEyq^9R?3(#PhBX<ju$+*TX?9Ur)@68lM&@H*L2N`xJ{o`8*2mkQi|E^qKZdu_c<FwK*%k;R(tq<62lfx_S{lBhnfYRYw|tg1a?U!Vb#iKWsZa2~%*LU}E;9xv!2oebXKY|A-mPw4@%
$l*J&*=!7G588t{bR~46Tgp-mcP-<jYiq;7XVh4-NqmZ2sV+oUyvACli6MT|*Ps>mgw16AZR3cE!fQdK_v6IJ{cnWBF@Ms9`3i@p?+2{#YxljkVyylg+xy>m^Lt5JiS8<=Jy{bs^p|!i_njR`PpQWAQT@GU|Dx(7
ByD#*Slg0+{&Tr>tYmXarqQ9i9g&GwNM0-Yo438uGzx~Djm^c0M3H|PZzVG6!E`B2u_E~%pJYA3N0gVBDqV)p(-%N{^?^`q?1VGKh4?X{mn3j{T@hd5_`G_c;RMmBtCAB~zw_(VT?|yUL0S1}i0rfEFJ37=V#fy}
O(2O#3*M%hPafh|r!>=5qi`-7L{;S!Dde+>_avq=*h|WN+yUD<YN6*dvk&2>y{&#`U-aq$VS8OijDz*otlF8{Qga(gthTWFFsKY2ZYzIr@pCD242<SJ;x;&z=q${Ttl-M3n~06UK=exX)aFT?uzTANluc1_vX1a5
VdW1<=HM8#9eUwR<S1Td|KMk237>B}q(0qX|MN{YI38A@P;`ZD4C;i(=%4h6vIX9Nu82i~4!VgEpoJ1yI&$@R6%LUepe6Dc;wH|+zwlV%CVz$swXdZA(mg;PH%8M*Hyii@HBl>e#7BiQ#2J)mjv<=Ty##mrBHUWM
M=9__q!ap~<JhsG)5EC$-~_N3okb#fmB<m+z=h&Pq8+a%<fMyqsjL&m;!d&{N5i>*qn?Xz=q<!2`W)+Ae+|z<hXB<u1KnU4@PnD679_%+Xfe9|?a9n+kFDkZ6k`}hSU{;2=eal#tvO*neeFlu_q6rNA-ZeQWBe@K
i?fS$s`tW3$p%@WOY@|Cjjy%K=vw3DAsvT$5%WcreWr92|4vp}(Oq{1?E3dnk|616Mu(o;PuF#(r;(Y$0TmYa`0f21E_%=dZPVEO(lXB3e=~Tlt|c`ltF7FAzxhESr1+~e!f{DvVADf5)M2%JvNRY6s$x^*`Uff=
M)*AY($`B3XT#~>o&Ev$$$YcP4(4v;Im;Of#b-(fA_HUz6FE)Mt9)8myz2;$RsmU-t<|2=ZrBBP2kVG_GK=Wp6?1;HHnM?@SF0Clo;9RvGvW+)rv|~1bW`Jlx?dJEjsjn8?eIWQj1N)^yiZz|bHHIw%~kbC`Ca)j
k0Ur6tKdNRye6C3%5-&^$-Y(mA`^^1h)MV~T0@jFD*h;RZ&*<+=h!mN(!>x#gH_-iz6!sKd*~<TOQwjrHe?&kyUJ2W6E4TqcnV0yAJInG34LNG5~0LMc%O_4rUJ_zj>)`W*q7#7($?&ZI(yVrEfV{PomJUpxz`x;
ftX!}dgB-_1{uIDF;w)^FC;X`P9mE%JIA|&W+^$I%CKii#_?XNHlSXJ7fYpm@i0Y7(FUEo@ilAby0(ojHdla+u!8)Bd$5~uiQznTzNB11=S`9BZDGOJgfHY`?g4Bn7C;|%n`0%l%T!k1sv0MC10m+!LoV0O$vDFL
S{GyNlU|#`jbg9xHp@=OaBdLnYE!yYxIB<|CqY1(t|hYz?V^t;?odAHwDM$Kc-9H<gZs~So%w>pY<$Nw61|fI3A{W&-@E3CrK8b+fv;o9VsM_=i<)R}S*8nR607tB7%Os2TG@o^gTy+an<N}I)%G?oW(FCb)BTC|
ibtTAeGO<0I+9xI61*ziUeG-txaJd-JH#1Gd?mJF77xLfiQj@;vPXS}dLmX?+eit+hU)$(nhL#jA^iaw^Y68_ci}HZBWshuzE^MBgNP1Rkvkzy(fmbjRHx$euhKrmiTyx(_OjrN8^L<ZQqu$e7Hm&vf<dH7ab5ig
OUV+V5U%3h3pLV#GA9d#r`cWMmHHCW(cFTGciu`LBOeoMS%Lki(o3tVZ}Ru)JRHw+^cu%Q<OSn6G?6=qqCj(4Z76h|P<RUaigmyRF9!$FG<a6xMO*~}nuPX<7eSPL2K7Za3}<7E`cS1*oM>m_;Z;zJM*u61f`iGv
oG);o|Kd(K70k3Zp*G?spf?a2*vJ_y#nXW^;ClX}i%v{5#@a@R71qZ#4cZcE7nE&R30?Up{y)JNDJ~DO&GPALe&D{{nyV~ESvZq_F5QPdM2-br^O}M~FvMzC%{5r7U8~Hf1QsDP2ob%l?lK>j@Z2n<f>G=Od!Thz
wQKNj>m;lMh#ST>wM^1J;vP9zQOky1y934&IcyIq(c*IMF6s6>jMF>bfitLbI+d>19fgs2a(QX%XP%4P?J&N0ACXhET#$T<XyvO?5x)$BEk%ukh%4VU)@@`6nM`c7AF>~6GE!4*yl?v=?8TE&2H39pPFH!p)OW<L
uqRlB@4zi+#qUXdL_EpHgV|6JYdnuvwd7Ixmy(@a56Nu*Oleahyf)jqvCTc=0xNUH=F`Ama|f&if6P(1y=npZTts#gXph^IH(<WgQPjkqC|pqSGhSL#ReOZo(pNcwq-A;qyAS|s1=uEaQEe3+D3XdIep6GpIrt$n
jSJ@?e$M~<{3k6lD`iH@+?R@cg7xoFpvUQ@FYEicE$010If;u!w!KC54&Ux4fcj4F?!*$t)d*?EJVA2Uq^4F@{l3|gZQ;}u$z{L55V#C4Grz<AIO*03ZA&pV5unyJ9rzx6|0*}4L^x0$2;OobU>!e--~4NvdN-JR
Im;or=NYL^)<<&~+6~PsR|!eBo_bgxNq6HXa)Drw=m;`lHg^bH_!7FH%j%Y^buHADdvCcJJ!~*L>bN4AEbO+b*$RGj_z=ZByxBQ_o!(&$^Om_Z(9))1HvJxLxvifve#x^&0Vg^yBDQ34%vgtdq#(>xOW9l;gtjv^
B>OU@Jos)_i^N_p`LZ&z{1Ib#6fmrh%+7fFF_OM5>K*kLPn*u=UZGgo(2{(Q_k67R0eUVvK`gk!F~om%jtvtJ2uscDY-Y@;2BWEPp8OU{Q}!TjmG}88D3>2*A7HMR<Z)*~g=I3>EGy(U(rd}?v=<l1m*Ma5q2LIx
cx&LS!H)h0`&qfnEdlsj_e*vgboz7F=&;Y?s!yA<iyn+O^mDWnkG0q(T5u2!*2ejEYv(CUH2B%FZk!S?!v}aZC%6|^J*^K=MAp9x=`Hoerl8ZJE0aZaQQTyM8L2Q|BeC2iPfN3K1@gvEu!`JQR$$#%H9emxmX~{h
bl`=H$(sVFcwXm<c6e<x-4}X-O{lAo3g+Th3c2xy$6Ui$rj^5uPu`K+JcHV`{*nq3q}%8wd>74w;_-B2?{Tl2sovR>WS<I$*T>bZXv=!uv466yt9$#SzM!&Oq_Ekd`R;8uRt)4FZ5gI>)J?a}HJywWO_J)cbW5@x
w4^7}yA0EPk5}&{FZo@hmHwlP&fu+hJ$s3oM_pmBxy?{qCt?d18HR#UY$^EzUdHFCc4Qk_XXzN@EX{XZM=<1Nel`)UeJ6zYjxv0sN9BzNgV8+n4lc*vi6HT(c8suCHSq77*vsEDu|0IqJ6QfeJfYNA&sIG)wX|vr
yA0EpCEI(7sX3#vHVbV-O+rWOT8CCHXB)8=nR`;zRn<TKOm&fx1EJun;{vWXC?cZcRZ?BqkznBRkWH%0P<%x*$Wzkpd{Prf>!@EvQqfRsc~>(_`n@`Zb)mWz1=h7MI9+WAkTu(={E7Nap1c!fTS*?1)@9n!N<M>s
D7K>%%GcQrj_VXr{zgMHFjBaR?~%@QzP^o=dZ%>=7v2(yptIGB`zp6OzC!2dd#V{iS7r+6D25ZYfE03>MdqujQ1vg)-*d3d8D1y!+!n9}7Xk^2Cl=W{%Ue0H=ruVNZGt;(gC+a<kHTOuM;aqPPj~_zz2bvpeQf*K
Ii#y4hH4^u!Yg7090;cJd&$#eoM45~{4C`y9DvV|EU}S1D&FDevOM2S98PsJq{~UFL&3A&&vbSL4B4(981Y;27ew(Eu96w0HFDj($_T8QNA1J=;Ynhk%-6mQ2AK$ZQ3D}F^IxUU=x@~7hTP~X%Le|Sz1RV45Y)sl
x>P8^zxiTf2MO^3p#|n)3&D}tB3%Vn;2QkDlCA<Os_pBao6}8qDk+%QUC-|B?q?##``fM0?q_#*2eu+gi6GKl!}QFZxplsaA9u}gxo4l<`*-$UYk<{Yt;^0Qay`K|dI=#VkAMhX38sQN_7mEd&2%c+9bgmaFOA-R
T(vT~q4soLN82dbdDlLXnp{KXmj4*EXmG5DMZO&GrTvMT7=1;X{1@MQHEG>4tDqrPR#EDq(mi!4dX0hSnzZoU=}qLG`8?c^>^T)}Zf7KOyqFUEhi3Nfa8)_PdC*Tfva(<B;@45Cq24s`_qf|*EqmDYiWtv6s=DN}
t&We?@U*UmhxlWpwJ3(h>xCg#<5C^f&x2FA9Mlt2n3lKM*0q-*0C8rpd<Z)a`;Jer;&uPCr5C)l9c28#7=8wv$^D0Ws?L`EtpBB2U+51uf<DsMl2*tJg5pLY+wh($1hilxi4=4`simiL@iMV{7rqjdaRZpKWCQHN
-XdFwl?`W!Nq~k2`T5`^dX&FTjRxK=JIM23K8Peb@KeQN=L=y<e2(w1Z;apG@kV^_N-6d;>qHwZ^}zFj;)&aw7x5A0nPa#+%2-R$dj^EX2O`(aFC2ZX(cnj65A>Wet~SLuOcIPNx9lde>}$!P_)_WJy4$+u;FPmM
nX5j*zJV8f=EyZ)rpo7{cGqN4bE%k=u)&tA+OqCZ7%%h_FX0(<3fm+|?K8+|MLwBI;3ZbaEU=wpwu?%YB2gRkD02@s!Ajs$bOrN_$RvmHH|;MahoLX%#_2E>`i=?&IqdiPue@}cT)d;%32VG!?(^+<&a0{yo2y!l
)KL>0%gqzshZ=cXEHS!hsnSY6ijpg{n|~y`G@O*2&}{;zd3SI}bPTJ7&xmfY+I{`KFr>?{|M|4kHF&kKeI)aLW#~`J-heEV*^yb|!qX%^)v1QIZoBch_7|i^IgS+~;N)v+oR_qr(odmZOS%<BRCs3IW}joXrMsoS
?9Z{`uJMv`A+{TwN{@7|5*yTT1--@%K~wPi$`C~?!#nCk7jew1%5!_fQ*9<U6di{6bH|8f*d<PaEvehX0!-<;#x15Qu~Bdx{~URZUZY>r9k`VaPiz`I2^xQwaw>R%y~UKGf0+;X1Ne#k3k{ag7LM71M2Op<T4Et%
We)>A<Z!*y0bFPoWD=JM7360=4_UyUhZ>=xe0Uu*4|HOV^B3S2fbffeh0g>^up7((ANcva9hGvM;8S5v1z`5FCS}Ev6%dyUa9hkj$9~jYM*W@P^e|#RpDbJ2gPB~!KBvx^mH}164z3e?NBe3AStBJQjWoVf_1mk{
P&I#4^hJ_y@Nl0|Sd#U~wWWMEO`sd(Yae-v`ZQaT*IV>OJt63vzxCHL{TEt=VD+`WuWCE!g43SJ>RNS-i&S`u;^l)v`u~a{4&c|Tonk_>=i7{Lj?_x|n5GYTjUu_A2LHrjsG2P;-~D1h&W_4xd0cikkIR;URaL<<
;|SOWOa{xt3`KY4?k!H>todI1^#tqwxxTt)iqHjyVdEu>?I*m$^_JvU?%y)xjxpR@za3AcZ~!vaxzc7KigZ)O{baX1<6Xl=R`1hQFFl?BF?<5PIR-dHzQ1q+1Zvd2)7-;?R@VCFw}vOVE1(~-8J<Ks*v2A%vocPH
*TKV<Tj~SgF%)qb^c{pIThgWUC}X{LSY2->jjdp7;VY2CdvkGcAQpya@XMrKQ5Kn^o<q&zzCknG3=@zwSSh&1v}XIc;?+)P9-VGHQv4Cdf?Mo;5X!fu(>RpwEb^h`*huL}{Is*db6p2@W?;ULqG|ovj(-;q#~$F`
Zfz?q;wRjHst1;#<bCnSx)F6-!6Qf}<k1#urnRW<pkxW)95Q-Y(E`o)%5R!T?CtNb1+)D^{oj-()t&_z*a_7L`YL)A3q`BYWA$51A9YLl%XF~I4J-iB?0jr3zsYjc5aTws@JRV3f>b_AAJrg(_rYK|&Xr?$Pp?qz
z*+HqZey8WiElM+>*L*OVDj$^K}X<Z+3p|Z?aEY-oLkWf@;VvNaH`5pn`w)#8sOa9gq2@V?zgYCZvU=V4-t{rRC5hGQ(=g(8YScxf|H~=2G?2>V1~xpkF$bfl11L(V6ih*6N+lBHO}i&)YjCs9~rLTc@_5`R_$iA
Xcdso=LX0oYr8awEgkI=yFB=V%w<qvbR&+Dm#RA>Lue0VpRJ#ELEULOOQ_qXq#ylS4y;Lb7L8*c=;w=@G&qRnAx(fMxQ$F_ir6ipI_xmgoBvD>=Qm2`GF{EX&=t_e|IO4o^0_BMC0~&|a_A+#+*{O3`xDMaP4?A<
hMxg4xclY`I8z*p4~HFHKd?;D0?P)QnJ9EBJ5e|rG5#BpFExW}w441J9EnWlQLZbDktT^2f$r!n!k;$Uy6_Yh3Yx=UVWQI^X~=u=1?IYBuwpwuQ1o0h1c@;8R(GvJm6xth)(%0l%AVE)x}zn{YV*`#wtQXZhK{bk
>@%pv3W{)ON8MK0O<vg?<l8I%mdtcN;Puw^)p=K3fR2N1vW+0pVU)V_PdJ?aMgA2%4rwiIOHPoEC$gz^%rbH>kp)Z2({vN*u{IlrFbn-VdVNt0#iZg^ga-6?9)X+a7;LS$sdGJBp}Q+vA*)i7*gj?;Hs86Lf5>-Y
2g!WI*Hll~0h+1gYNnQ*PSRx*AA%$!?r04<1YAUCx{iy(xH94!vfP9qK?s^Z1zm(};+JzDzy=^;{v|pZucKm^0AJXPT`e0@{F<O8U>tG=i~<YLD457_NUrp!6i}PMLxY!V@{fG5k@*ZB01{IH7W?87v8R#O&H!GF
HNpJwA=<6nIAjp0gO~Yf*eT?Tlc8DOhz>{IIX2^F+MwOYUE@{!R9*qH5R$zE3$bHxG^z!jTs7>2w?OWpx4;F?id*0wY!g_`+=3YY5x&G%2;CaaKj+in1+<u7kIX@G*p83^IxGx~M2xryc>$kr-H8X#4?F^k_$Ej-
*$V3g4zc0PEMgIUnLmR3iw>pt!zD;J0cX<TJ@^fMi&hIgWH?BLOZaS%gM4R3U0B;!>9$+5ImjO*Agw47SAuM3Je;SUBj7_Ki8$u}x(jtvpON7`6??|$IgRTfmh89(SL5D%sr8Hfv&+MAlp0x*%x>0E&Xd1>1l*%j
Le-fof9=yOQQXx1L?ujHa8wp!UFvbkdE9!Xbg*@nzF!sQ`G&&DmC_!F2<=C{aQGnwf!l(5Id+ysCr>1slq|RI2t)K94lQyCe#0iY7Py*yU!=X!5GP6Rm+k0ps<jVqbJg)n(j3OXE&NbsDRa=?hQ8t(R-aTo{L#wr
(v*`S0jd_ROfVTyVVTH8WB{kMjWD)lSnC&hiR3oAGFH!G+<kZx&f>3e>2NIdiK(%+&eu4Sd_PF`Cj6CfvnBy#Lp#_GKO-rwFsBFq!4V<xtl1#iZ(Ck`qsAfHjQ9B*o~*e4F2JrEXAf0|%J(_iv#0P<XAI|%7{CmE
n9pw0bE&`Ass4k}FG_3LZDV)Yi0rrZ3zXCJ3uVu(t?KPHMV=?0FVO}Qs?ux0tFvEwyhdggPC>VTywKNmbD<jpTzg~_NY;1OTfVx#^Q`74^9ff}B6L8?F>VZg5p_6<oIizGa<ZeDM^Ra4*+1k-<0pM*t{8mx+6g(X
i!ISnhW}F9-QHDRcT0rF$&cP*ei9*S{)`?1Pot2P!C|mR!H}A<S}gwKub-9WnHAwy;y6z!2ZD5=&-ld_x>o<XYJBsve{P!Lz3!#gd+YnU*IvbO6uN=F4cakMb`2AX1OU5iB`d4RE*rp3fK?D765(v9=jQP<v2ybs
xq^JcdVtmP0D8USjWBUQ;v?vf<bWW0AT|x-k!XB8mcZRrh_w5_bOq(Lk4u9ckqX$4Tg$`|PAtc@fpf<rYJ(cmu~fL2a`y-TJ;4ijk;_6maZmX?(ts`GEkfqHQ;<3I^QD^q*`#EQ<nGh^R3ZA0GCMEBV=&dUWOsPJ
`{;TuuO4W@2x2tm%O7_vyT7Y;TX~Z8XR(iXvYoP<9RAMK)Whf{UR5r)jKPW;MsYnw2=~?X9o!O6lvkAZ)x1_Mx08yYv>EjT2CxYpP<)WK<lZS*@-6xm%eQuy6w`YtPcBQMKqj!1^Eh|L=}oS|S~KsQ-RNXXC)0eW
f<4jQ{BaK2Ho2OMFLR%$Lf01u#5<YW;o}4A_?93QImRyHF2Nf-qLV92!Bc8JHHmqOPN#(F4;tYN0ULTFkBF<VA9bO2Kj`V!M4LzMM*5K|D$TFO)Tmak<hN{-T;r=vUi-vnFHT~PDAkh3^i$gD*h#nMMsar6D%Vg_
%1)wGL@lzN=8*gLs^4$1B<EhS1nr~<8jc`Zeh?_+-s88k=HhGlGW;5507qoc_)PW@ag^PMEQnbH&9q5;8Lr`zjJg$_jeZTof2WFu@;gQU{qUOUi`;5c<MOTAY44569==u`*RMyE@&Bm5*$O}!-j2(phKYu$^SKw|
7xXM`Y;9*r$)MD{iA;nw5pB-%dN2A3dk^e|E!ha_pn5(TU3M}ufqD4gdwHtLjQBdOFoVodJ``}YuZ!SYxcV@CPMt}6E-VarRWNK9Q5Ksm9@S|h5?TK|K&36yZ_;#E2Wax7ufo^ezal=$b)c`q)5vo5bxCJ-w~Usp
R+W@5B<#WozMi^A#FC4+MC2tOk8kJoA_pkrhk)MPbUup@;Ip?S%igM98A9r5x|`{0+R*Us{d;=T9iv3}$obsfz?0q)-g)A9^w@+0g)F$BoW=F){aLwLGSaUFnuEI6R~TA{zOQOq(i+J5j#)&mvgX{d9dJC2tDbx2
X;aEez%0~Z+GU*MB!jZip`a=G!hBhRu|0tnZ%ds*mZI$|0Puub*+`-*xgzKk45areZ|PUyXPpxo)?3DwJR*%9QM^Bo%W2}dTToFcGP>-d<Y$3@#D3;6x1SqgeuT4pGrSXs*Y&#8ETBgxYxz3nxorcYRl&CP3U4BS
udO)veU@;xAgs%OHj9Iq?0PiK1j<YCzFY&>hVASA9UMT~imy8i`i)2#Ize^?o>1;Y`XehrA|s#}C&rf}lSrp)FR}^z=1)_TffZZ@nfwbL2W^nUa2c3KtYbHBy;w0<;%`{Rv_g||75{eQ5dN%ro$6O9;%7!|SQ=4{
>Y45_lZlSfEB0wWUt)Sbj!Cs$b$b$i4L;{=_*r~Yj0F-LfR`Kv`4YFj&urS&PY3#4b9UlM_#&uE+)Dk9UyZry66NmjqvVEHsw9M%40~eDxdq~W)aa8p-gSnH?IvCF^fK3S-mczEoB$ozo5Uj0LhL0++I_^s;RXzF
^C5+7MS6B?ckF`yQCYF)b@&V`VZVtI!_8WTZX?Sy=$>5@eI-qJN-4s0T3g5}*5PI!eEpg;!K?0Oe)(TWGrE$#QDd)==A{=Yl*F%*Mg5r-&RuqSLOa+?UtzFilw3a1CDk$0y`8bo{V{KXo2FO~=Icjnu)lUUF|D-!
ME!=-<eSNu?+GlWja4fn)6sJDvJ{i~1G(*@rY94ROI<N=kN6Ba4-BQ>qtR>vx0Ok99#bdlp6T<bGp5<>xdx!lmp-7Y&<=1T@y<5Nbwq3z6%gC!e9(pI`v%mz@lLAF&G0CEvZrh)3~E(JR}PQ9qjjtAUASC!PBG*C
x8%R8Meu(Gu}#tp-^iyw0^Q=P_V`?G+UNKBpD&!<u-OgwVDE-;tiwJd^HoOM94p*U``3>t&+KzD-b_Y<XjLxM;A=d;8Is&5BVOz$)m82<n1Sxm7joNe8_15$y^QZv{lPkPFw<U?7?mAuRSxdDmXm|#U@SL*>Zdfo
K7o|YlOGQ2`Po!o=XK{0$pMdMXcv2{x4wOk7wf%mh9tuC+1{m(wUddjzNTLLQf`L4|1M_5;-?-T$a`Q{`q5%*gxmW^;r&hTOZu6-s2SFPuN!|KQvM?zQXe%UQr=HtwafHTHY(_WHqY|2d<ICADKxo``TQ=!O`D?W
d3Xy6VZLF}d@Fl_H2a4%{5hEdu8I#+v$YJz8dsqQ@P8F6AOc^KM(h-}NHR<{+LbQ41<qrB*mXvYRiPU3R?AQShS-$nzVg$_Mz_{4*5QyO_?M1*{Ccj5WIwyf`Hjh7x)P~uA1+okj_Su>L4I;|pc8C~EwHX+dqc>4
#GmpL9R10E=??fh`YT>`vozp-`Dx3;uI(7FqR-?IMI<$?#=p5WuCMIx=+|CTR59M$-1|7!k*884RnE7Mik+oj+?HZ?(n}nMWct?`f>jN~v+TcEz3Xn=lA451cPjUqW?{?V9$3{<_4~HHiEoT*ZS+vZ|7tyLeYr8H
y6U8Iw0(D8QNkK(wWf}&gxUOl_B>e1uJEc?-3aPlc-MWl{X8B4ULiWRu;L4wWO?knwq|-B{q2Z83$})@Mf;e3_KHB9IZsqdcvEm-JV4R?_#ystNSxt{VyD>mYXH(p+YH1Y6x@j?YmYSJBr=Z`u^JznWJh_RWlsBS
Ovy~kd5QNb-l}fpNVTn^#`ylQ=ZYlGW3|KS*-ZjVpX)YxcE(dl*!<^@6Uso3zWS~;^|@5jO|_rE9=rfOr|BxW!C#krcD|!`D~?Gwyin$;#8|@QqTVeufmZTi?r+&LL#B`ValEp9q_x>i!~MJh#Tr}F>R?*R+$l*c
S(s99`j7tCb3m9k5UVCqC$QzRTh@5wQlXWe{_9oHKlwhiNy<qtbF=Cqc$}N)QN-S~H<4A^lQVXpgNgCTa+*n4;yotP?ipHXsGA!e&j-^<%1(BL^aI@Ne%yGUSqVMe?d($2&A#5$*ZwzkPTNAKG9OJnUcz#fAXC@G
u#~?fKE@q4l~5_tc<*?01ByGs*j<vThPhq?>k_NRCftA)bTzvV45BlTXM`|`3K1LVFo0NeGuVX|GZ`$2jIumb>=RCza%ofSEU4r!u%EcURLzjv%mS{q=9}yXSc`SVHqr;-T4ou2m^@=IbbtKyeSI5=STaW0*)p&0
Y2aM+J~7+0%jMOevkxy`C~YafqJ1q(6)z#%(?#yr9hnNb>v8=QvDMmz8G@y$_L^Vlx+{E;<~H7R*g42?9bUFRbG86=&H~9?DqZ4340om?Pn<`XUD!`Bh<T25MKoxP>jL}A<%8Cl*N9)^JJ`LBTks(^6qzc_O^Mtr
W*yrCo*`UdG{w8M7NN`p@ipfNsSOPRfglHNW3LNS)_c~A{twxQH#P4@HsX)uqX{ol2uQ~lvRhDy>FH$F1M=h%v^VjOeWUy+(j0xxin#y5U+8M28%&}H!(9M6C0sGtni&ZK@Zo%zGzo2DzY5i`4~ifS&;=9uRY)!P
%;qw4vArlEd5+}r66OVbz*Vui2m|Lhl8`C9H*tUr<?b^gx&v=ywh~g?Ww=`CLYi^;(9UGR2(B8u<&HDw=uA<2OwAmn&xt17nI1UY5S%vyUz}O%T#Gi%>0p<IzV#hJ1+z~ims}@#oK48S(V}B+uk>=;Rquad(!n8q
l6(M@D?dfkl?^4HWgXGU-uL`rX8(ZkUf;8~1g{s(CAV2}%px;Sy9Lx$b+u`b;bPAiZA2cAmX-b_NV{oaafA<rrMZn3jj5gzHQYsTx4;IxT782!;bSvWigq4j(e=t}WHxo)k}rBzw~*=%DzNiN5qr3DiPS1SY+Y3F
%H6x59GX>2_~>wvx&W_&321l7V7r_th9Jd!$3e!e6N8Pyr%Rq07u5c6<QM{h2<gl}<p!bM%$(ytV}`gbeL(skuZ2zr=GxC!-L*9VdMM-P0Fg_Mb<8gz;$$P?ztW%ldWla_kXk2R$Ap6)@D8{P+QTHnDQXB3sM%|`
R`>*s6~_lo2XU+iZM>HC8wYH&N3brS-Z+m;5`WNcD<kw15QDrUv$3uh+F8@<$@Yv#6=S?-SqpRCqb-Y~wIO5$@dRn3YTD2jokHl@l&ZKKyEQy{oahsE#c(G;@oSxY1sP!MMk(Y+RO8r7@Qq=0fPv|($aIg8UNe=I
b*KufJ?(S<1BUl*IECs>v$++-F*vsPKR(gR9q;;ET$`4^-`OjxdoapAv}RSSJ+k>K{v3bYbzFYqd88xU;)=Zk7G<<A`9M9zC`&xgQ%gZ9pCH%Mi|d|QgDX1fZvjRgQR=B0U(<#?DUHT@|2hi3Aa-bn1M2tF<EXrv
$91G~O66c_ch6oRJ8C?<MTdeqn9qAM>#(b$BqHCD?sq^#DP{x(L=FRgD+p_6CL4}~H{ddKDjSJh(WDr!Q}tmNqZVZSDllta`^@&t{qY%Aff+!IOVJPf6nj5YoxDOFDPE&^EH1FNq@R)&>KgnGqmYBppFInoz&iOm
j{$x%&45tK)rRip+`#V$d?ZxTL%188&8<Xtxp+xySA1PZ^C)*)pw{D<R=`C=5!?@b`CdQ=4kDrSG3agVDqmJR7m0J+d3dFG65QbZ-fLg;!QVqdTITiO9p<d)izT1<JGK$d*+!Eztm??m$cFuOZDQPQr@sGeSRZ=J
{>qUV^hJxCr=itwgy+R?SrKv;SL`8P#kK(5z6DX2bEg)sv{ZT8l=u1JwvXDWY;xVAX3f|dn*;W<t!^0Oln}>zjG?DVp4KK;HHebb@p9jmZ~YIcTf&<zvbw!Qug9fh<^JSO_AbZbdyTl^uHP7wnz+Vi@a60+B+EI~
axZ?pql)a#Ty?DT_C-szYn>hHUjQC<S6r79_%wM6J0ATZlY>?GF7b0P#%H`z&emF4TMd}RZ<1v3ncOkYCgSz%i8_~ayZx<lgDl3@#hmS~E1m;}f*#JR;3Jr>dW?qP71&(Y5RDIy_{}Su&a72c>xC(WPX<Rp5Z{}N
)*nL;Xxr9SAVZnm#@4pKRKtja><F-fFGN<Nfn-Z*CNYlQsA%r^<dy`tl${H;ano&+Jgsm7m<p%yQO=2?QevTWJ@Q!buW~5IGqdDFbd$-AVfnB(_yup$7#EN2<z9i=Y>73-8p5>}&sET(zb#$(K;Q;ma9zNCZYuo3
J!7Xh{iJc?Z!{;$B|2JHg9@e`wgEOS4t50YNF36Qv9iCp9w3=-L2Smlk`az9u^sjSX4nm0;iqtFcBRV)+bRAVjG()6dpI8KL8H0;vU1;+H5>6$AB}WbR*Qies`vM?x*}_-=4FLHb(nu9TaIor9Y+pId5PT;XTmgp
H(2>z&NmH50mb&VEO3OfyEIb6Ulr%5-aP4Q3BzC?_7yrvav6REBSjK8&#{A<0srP(($ifxWjfTCGl^z_Blt)V0j3}swxJ>!)6RBWga8?MKp$aKK`K|^^mHADBS1d77+C-?Y9f0{na-EcyRhZlVAv8yVFS>YU?k{8
wPt>D^U+wb$I-EhkG}?*UsNSJKNHCn?TbUX?=fvB-u->ja@t<W-$5_^9BOW&Xda&YBK=cl>HOMTEO2$nOMrHLskoK>qN3ZKZj~?Xn>|hh9?TsT@KgRoz1t(6N)r7r$vpbjwX3Uh-T(_Z*y)va>)Q=hsq<FJeM>vB
8{)@JWZ&`+umhFJWk>6ys|w65_zvi4kE#m0y1scX^3-(Qc>enhWI31UT%aB9xh-^`>M8!{Q)K01*bX$<uG-ghepS%FD9_7S_D(Sh%mV*$8QPD?<99bZ-Vi@>*}rXsKVUL9%rq8_^4;hwq7N#5f9?&t!mVf=cMTMO
JKyw}+~q;Aoxn$Ec9`k+woVmH;r9H$!UO7tfGBtv1R;fJmMVdYlx$=^$_y|a#tOap7`!k1#N9-facMm6yQOkYY4aXe>knZzjf5%wN@+7y^JF{x=F#00gUlW6hYbB}`-?Kj9+Js9(;QM}kNd`$qpFxDJG2AHug3dq
>zaH=vh#-3%r2w7;52w2PH;&uz0wogV6S8+Xoc|zO2IkW!KaG!rpr8suHtF9C06&=Ev9#z+n2O2!nkfe221F-+$Yo*sV3S=TT7zQ@zV7`Y;BHyvcI7+kT2p^vM4x{*<!szpG3{vJG31Cx6AO5#m^^ox=#Hk&GK&D
XZH6a?IuO0Y4&`-&LrpS%&UQC^KvTC{YegEZ(7)_aJTtV*3zu@)-Oo3`MucPqW1`3YfIX27p&)-U0420|K+p6XAkBdJH|I!`X3nW%~rk!*Gn9hJocmORl^r02FLlDVLRwqFsF2nUmvhaty8aKV=77<S@IX~g)`W)
k{nBnrj5Uvf*uwXT4TEH9Va=|>L&al|3{O=O{}Z7b#?XvXYeY%DgVHk2si2v`u>hf)x2q#8`aaXy&{_%(mKfFJROp|<?}6?d!|;Gix+oq-z+=xy8kp6X&+cSMzOngR(*KpQU0!Lbm)WN!u;@NF{0m061|EzT<9-(
XI~%aLj<W@vei~8ejBa@!EiF*#AdLV3&aoAC2E(juQNM2L)~|vvxATP9v_@(Qo9k9%{f&)PFqXw(7QXI*KLwrc3?!YbPt^&UJ3T`iEu=95SxVGAX<ar+-|stzAKw24zoORBtr+7%C+Ycm`kh=5{+zi(eM}Y0)8bU
L@gu{;)RCZj{V#in8M_tW7)X`N_ZfjTzk2rgxxO1U-A-2A&a;up@)=V{h3%^gJy#r;5hS}KZ+bdI`Myz?eLZ$6RJQU8ivY<QFu@G0~(0;1M3KmUB{*H^O?g$2QG&?#%+S1*%;6b%!Xd#NvIF<Uh-JE6>Q-3V1Y1I
_2&J!u6!lXaF5{^xQe?7yCNyhbF_@>2Y<l}o%}nCx%50^+-|9!>)8^MALM68K6G7czN5?KpxmFUn|AT6!$RD1BlN!t<6peKLiwnN*L&Jpl*;|e(R-bHiDqiP<_~aE__yK}q+W56)k?f_w-!b!oZ@w+L!Ob||6@8~
;T%lgp$S7hQ91ROXy4DAR`J|8k)I_|dd<&=ZQ+<k+)X<KJwY2LK)T9*zN~-ikJXE%wTjc;<3KIi6mIf4Cf*g%Me3(q&~Wz?1v>MOYIh>f*#c%co(aBiM?$xNy`VYzPI8N1Rg&|48)5Q(N<4%w;aH{@@&*}@RrhP4
h_^>n{e&0@LQ_CrS)5|8cAIHF<wo3q27U~GjckWhi#OR0k=uYbQUJ%maUh#r?^|R`q>4(~sc))kVJ8rb_W_Z7F1?4HA*+U2l;6$eO`@AVseKll$DhFzZqQ!g>%hYTX7WF*Z|$G;qqKgGp2@*^F7O=eb+_vJ$DM2%
nG3QGQ^PAYNDn?tzDe8s2N&e;sBIfTgxQz#2Z-rlsOp#_T&baE6LI)qeK>dtyE2HR8Dw%iKD3elkL=vg+_$(>qFg5%kvCjDu6kSkZty`jr~Z^S)>x$2=+zW;!5&D3WP!3dS<N*4b;4~TGFH9DS}AXv|Ci@BP{frJ
7tu6d6E>1tVwxhxoQomJJj4y6Rn#R-B5=rCi}TRImB00GL-Rco2Mvh5P<)ULw4SLP<WBZY$#~~#E}{#zn7q?IXx1nz2DaBf<i==bU>_RpGR1lgyeN8sj$`)n-?8)DXON;EB};N{1apX@S_QI@%q2S_64ZcnR{JvT
NrF8Au1mVqwG_o-i-intN*Ki@hPIv!{Cv?-%*JUD1s14_<nHl3ky>;<ufbH-$=GNl7PLVZqhE<$GCiUPiO4+U8ma+n*_V7WG6}ZkPJ_+R?26=ffg`*hx)JfjCBCV!8&(KMf&S=fu7vIQI<x7^$KRWJIMsoZw5?EG
K{suJzr%i~y;tZkVnv&H)xST-lYCR1;j@&+c9Tci?nK>eXEojUp}-isHDJBzwC%1O2fKKbO@;%(L031+U;oLgEMdJ19y+~iS72u>iLtdFZ1B9A99u7?3SHA9FRIdfvx&=|6<fpqL>p|rs=0x6Tz5|$e*!u0D5SQ)
weMx<ocao7r|R*QCTtj%k44(E>kj%v`lMFxv}Aiu1p&s<#;^1W*9_5FYH9P+cWjomrek89c<=bcx6t>XYB(92G<aWD#@)9!vXu$yNVj`3r~QA(<DHJ$V6(+N*V_x<;2rs+@X18bl6}tn%M?q`Ydwis$Y!Ju>2XEh
enQ8r!j!tpcC-J+$dfi(_4JU+j!Rm`{Z6UrVada^s_xgiz9Xu?&3dEyCOO+HPnu=fhLJZWcb!n7V+MHccYi=`cbxPHg%jgXX`{y#4W!FU#OZaO*I)$*jLUz@JSC1er*Kz&`!)~YSzTnfA3snti>pBLL7sO42$ShV
x51l+*3)()-F+`e?PYKEcZ0~nQKA2nhXjz1(|&Dl823$Mc--(m-<|JPetqESTX;JCP|Jn(OiI>rS7<=Mj^c-T8K#@$s+uwt&PBPVVt%-SVq_nuZIg~SP7wK*P0|}f&w4jSE~15|5vIw0yP-E)f=qG^r%Ta8pjm@P
)zkF}Lq-2{9HdrCyPyCM$5YrrA`DBZ9$0kO`NOdXze(1JJF;K75m*Cyf*-}Z^S}6iFq&G3qx1rPCKii!066H&FUR^~N8k!%H}AAm0u{WEY^F;j16_Aq(XIvjJLV-a0m&4X;VlhOsx8C8j}8Hk;%@yOYCP$DgLW{?
A}11kL|VtZfPDV8^>D#L$7scOx5)2D!nOY9uwkw#^*2l(Vi%BS+z`}7k1)M!FuNCdU98YM{v!XeCCi-rXhU<KPHv^>KbWfs$_B$4Y@c|uI$C{Iorm|Z%=AyEW@6vK-@vZ5XLmrH`B$}XiQTnj0lR7gSYN{m%MN}t
NQT2@0~%7XR`rGMMj|MEw@9OpH*P7KLSLa*fE92V*@f6@FY=@7|1!ODYace>y12Hhnl9eQCc$B#6mE7sqRf)h<$Xl!?L>5-zN#Qtqmw-&2#^Zr(3cRi_#a%V&5=H{7la(vUw3>Zwy>hSsJQ5Ex{77xfBouYU(%$D
Y?|a1GEDm0nd0|a^a(rh8*lPS{YF<~$g?KdTM-u<Zo-bz8|Id76Z@R1n2r2}b6w4j4Y;h$r0{6J*@_p~r63*t2K6@$7qvs&iSbp5^@H-Z5a~5{&2q<k)4r_jUY%`IZLNIs;W<!J+{OQc4~j_;1KU1Z<X;}KR#`_h
t)0QK&=*`mk7-}9HHs}wqOWyRd?ZTsD=drIp_2KI444U5xMt~+YK{j7!t{XuL^`YV`xK9Qq!s-iZG!J$0`u6=Q+p^dG)N<zf~7fLR-OjG>uX|vn@V8gXY6u>Girh(!?U!uEBZz3U0dcI?Ecx+1gn8o_}F#I8o<cR
18CCr3cfRar=P>~)JOY&I=PT*sbCjb2*=aqB8)Agwr80nQLfhVq1Ls^<aoc{5uU%j{d?zI#FY(vop>WPznBLWF4pk@Tby>R={~m)9T(-ltGq7NNv}#9By-r)%2v5)4Gz_9Lnl75RZ7EWego}a`?Wf|FazUEmqX;e
@3=D9c(w>;<Ns<paXUSfl4$g8+Ty})^|9|>$(kEz)nRF0@7wI(re}q_<a?yM%%sJD91YuqjFfz^SBjQnlli5Qvr9YFRaeZYkU5XVKXnk~(t?Zj7&;VBbgjp0=}bz2HL;p&emYkmNBL#yP4q>GdvBu;!FK#>$pY6=
@~k;g^sjvg(V3p8?87*~Zt9l(1T=B?d6y<Z=y{Hb4pvU15^}GI#{B9gvN{%UZNLj;EuF>V`gz2)+UVes%#FG;mWZ-z#DO|xYAyW6H<&c81z344FkiGTl3b!zyGh{y%bb$q?=5g0@N@U3=E*30rDscNYtG+RNVs!e
rnAN)cyAB`zA){zi2zm1qb-(w?(aenq-|-a_!2$9y(L%&g5W2-1FRuNDL3eQDQ*-WqNe%2RE~x@xfWOphhRGKzpiCI%}hJQtvr30e>kOL1o1EX#=t=hsOAFMrRXEf&sinA>RRP!k9?IKL|59EDt|*AIF3{^r+A}C
BheT}N%ng*HHqvWE9VhCEZ?L$|8U1Z%RP1=HsNKR+aY^<>8=Maf|i(P;cb`~Vh0~i#Tr{mjS7ZMldXjoEJJdVy@oA@!`Y8SH>4I{%f)gEr_$wxHNZkNh<3vV^6T)<u!K**t;kY7fvcy^J10Af9K%3A?hrl}J;p2q
Enqwf#clX-wu+bowxVP4I>w**1=he+b`zrJ%SD~J3~+{UGV_o~_(S9iK4VQ`Z)6reiJK?}gclQlrC<-Rb>I+hf(NBx&UTy$EWq{rOu^O&V(YXE<~_2OKf0#h@mWAhWYq|dG*_=d7MD*x%7$%sIjm9m7H)({qME{;
tL@GwH#Oy)H*R(-iHt8o)b{Gd&QBg0Kd-Z6B<tJ;jtq4hACwpTo|LI#h(%@Z8Yp%U{M%Ik-WPvFW3|xJniuxLUOuZV((4AF#pmLE9=o-a7t;;rbOkY!%Dc1IrE0{ck}!uXqr~mZJ>#F$fA=|5Z>%e?P6Yc{9i3RW
pO38GQ}@Dr9Xo?eMwS&%1_xjX*k(<N-O~DiImY^q8yi>ZaunTz$w)`OAMPiLaeq?kMcgy(l>g-P?-GC;e-qg*er+vmxKQw|%3l2=MIpIQrNVYd5YWqdSNX8xoXNsGAgRZ``xbkGS~wKmQPZOPhKnBVEgo0~C_kF6
hq<5v#KTK6HOnZEG`z_Q^V{Z}1`_0K<KG^IHGE!hDMu68rsX+eYOsdJ-N0$sAk5Cmq7i(6D2Xl19a`be`#UKZ0X)C}b`I9j@eRwv=SfaDT1!uR8ok7oDNim0wF*Jwve~KrgLN;zZbN6G?Y{iSg_TZDYgsw6xygNs
Vu7m-*WYT!T97aOzT0_Q1Nnx#-}0%opIbb#q-b%&GtMRV^!{5p0z2ZrfhZ;|?#C-0A_fVGZ+E^H8LIk(<O;J?rCOaIfgW~Ca792Ky$)tOmZP(4E{meOw5}du>m%;{^A?Oo`oiY=cv%E7K!3a9muFAvt32IA!)D+H
th0?&d%2Pfe;a<7dvP~>-uqU;OmGnK1*oQrZUHve*-La%_Z%A$_82m-Bb?8k7N5rF5n7@gbc?u3hF~}4xv(v^iD}_HUF_e#voyU)>g&nIuBtYAJG;xAJxqpw3}|A*@)L|btg~X5x}2@1=m;+HODmWN7x23?{?qlD
WY<?Bx7n{<PMLa>>983w!M$GFo_+u(c5Wg+FW=yEig?9t)ooT?F##|Rn?iNB`f|bfx7a3@7^O&ap#9(8-K*PmHg}pA8B7dR9<%0EUGVEALd`d<MyegUAMIPSj7S6vk#Fth$=cXnhSamW2^g~$zoZBPqtO6EiSv?!
(9E|ju^q*q%J=cKbdGD7@@n~Dx8OpLsE>+?_*eV_*PFV9e?`~IbI^snOn;xvr48JC?mO!)evaRvIDHwm(pbrjMrN}YK#H9KlL6-J%C@98BCE+nGzm=Rwt-CUEHgp0guH{KL8IM6w3qMcI*JV8(<Gtv72b`AL|gI+
Bm=+j>-c2;0<nmk;+n{<WZyCKu~738{Ri<lq4zfv3;26jGt|f|x0MiC%oIltz~ixO5SYiVB|^Yu&<hCp3FA<leav^pR<i^!!PoE!x(Qvtv92RzN4hm}9C^)@NRHA;XnT;2HsOomUgVW9T?<`3oX<_?D87hS0Vk}2
=YczY54pru@guk)tO!{7iR?%07TNw{X482smf&rqmkUmWv|_hOx;Y<6dCG$9gKNxx=l6i1&uYi2-#at;(i!S@ZCq|M8V<t6<a1Sv;uYGCO1b*I?I}?Tl{myptE+47D|@;8@Lr_T*vd;?{jg+@#UU+I9(cRZf3;^y
(FWTA67zi$*a1su=*Awl_I2hsm#hD08{@o_KT9}2#=JY&VGOS(&XG%r(*#bPD(YW482Z&W_$-9GncJ!j)M$FAWJ1GE`+8|I^T@E&xB(r?9fHfnvsqs^C3vcvZdp@1N~NszlEpPUOa3hy27lr>SQqTb@bG-5X{PeR
qqvR*;k>(I*1Hb?!f)cfp{xN7_~xml+aq1|aiK1~v7F>{;CB42-xJe3@<wYKQC2g)V?AFqxq!WvyfKtPGk263C_SqR3n=#f&$ii`=3k{-pfniT@m6SZ4Ztsx%~&bYNm^g8t*!&xjN^5KBw`l^B3-TE1=l>Q9Lz#D
$4qM~k=|Bu0P(2LGeaNb4BrXv)6Ec#p=*=|nHXED48^k>RsjU0@uyvDs0hb8QI9|^9aVQ%GoIU=I{jC&QwcKBuE-{S0Jj~r>h3AufUjPy>^ofF!+x_Xz9cr3)u%O3Mco7T<ox56R$M5*V-NQ2k0p7u1Dhj(M$L_^
t5sXRJ~Hhhb~TJP%>3EReYI^XD6KuAN-4he;)<gO`q)v0|E4<l?_l%_PGo~#u2ms(y*DaMibDJ3sGRa?aHrc0>1(&=P6E_`?_ij08B<<a;G1saR1s>XvbaT&@}{j0Ch-OGqn5wi?YzAXq>a@LFjVF5SFS{Q*YU6^
(g!TE&~nd;rLJ0CXdZ#Fx>44u0HyWg+jUtdzrA98-CKACU_EWKwPa0<GopGpa-_N=d(oq%c}9GReXzT)5cwYkZE8;%z3H}Llbhv=XH_&sJF&mat&Pck)wRp{re;LCoSh(Njl;PmwGU85b@UI$uF_cxi|P^8IAWE2
0(l88fFrBBM-0>slX+<tn?Jj)u-!1vAYMwIigh(^LT|7Lx(spd@9M_YPbs<mWuxI>lVm(oayrKYyd)UwBHc;kfzTs`GoIO>5VwXikgQsrRt~RYhbgh@vw5$6ki?9C<^pXl7jKH!nngcgGTs8bF}IQFYkFF5NeJW!
9@H?|X(iMg4&G2<b~Am@b*cIan-SbYvWjbNwz=k&XT#N|FMd;uBCqh+<UxbI<hauBa|8EFU)N49q85lQa#!%);th%qu!{L1G2-)F^Tbo!x|VEV9!0V0SI)PbJKvd#L|2j(gji`bokmdnw6hS)cJ=igr!a_<sMex2
j(NxuHp!O87r?cIw{aA1b}UklC-&L9vz6!;aw%NL4F?f057COl!Bbcc;<?j8AJ<#mP8KVTf(=p%Jzn!xY=biqj>q})SXYGL<B)EM7QcuVqYHsAY=c2|q4*j9(3OJ>5Qkyc;Bc@W&Ep?on?Ne^h0DaQID?3<q=)np
9K<X`Q8Jt!D~^|Zwmn0tK$JLzx`o7$AzssXFQPXx7=KFpF)Psl%s3W7JIedACy3GVg>p9#4xMZV+>Nj0J<(Ijb*w+q8~#U*6;-P2m;q++znL7Qkb93jVjLI^&w?1#7g>TOi8d)%upRcnbHQ2UDO%+k1TE|skj;DX
p71IE7)=FpK^MfzhH?S0vos%0z~AC6(N=^S;aNYG7<`94>FppLmGd*voj8QiFbuhbqQHb*;zt5caFOWGRI#tg1<VcpA^ex~K?%?r)1vF?7jPc92s`oX*)UK`Y(-|F{rPG93oL`r0!Puv(G9+@(6Y{M`SE0XLyGPg
|B=HC9_q7}HqI#O8TY*d|7LvEFG~ln_Ebhi+b`2JTa-b8AhZNKZ#c?M5b2RxwAS#>%%N@7|1d|a6`FRbVp%)wj5l40PskmQkXqKCW!&8TR7Iu*mI~(&)j*=XI0{|F>&QS$eobwC56diiw<i|3K75X8qH-_Z-MYF}
dt^C}na^==oeB0k?jpm($OpqGTc;9$vP&=Phl79lTAR&4BiV|SBB1zPH`UljO954?s79|f37y+?e1H@s=3CvF(#-Gxs$zL@Lv%kyM$}*2OV9+IbcTq($vmu{Mv-VIOewyp+Jy5S(={pn`S27RgjPs1h-LP@%-l$S
zg)uZ`AbwZRF`*$jZH}(H8A9>FOAgK4mLWJ-ab;KyY89Xr~Ex_<<7<32vH%2%Fk*qn99}f%iH<9=R*9rOkdeN2d5~b^OP-`wKklnI7jv1nflR1)1-q-H(S@JQ(32%1>5Cn-zCeGL+^}=$XRQAghaV@3qI$S?7o}7
$Ls}D;d+mRI8pd%`-50d#Q1S_R8MpVnu{H<PLxD}HlUDtfW2)~T73H6N_fkt@P3uHx2liWNg3^Tpc$?c?-#{8r^G~;`PD8Jz4iXc9?n?67OBT;vfynvh8U~Z1f*3SnDO-mJfr@iG}E$3IxFQJX@f4<ARAFVg<cIh
$et79(P+op+!X#3`y<uAG+O8e@@Ofg)SMT!k##dI5eLhYyenj%bN(&ksy=`7C@H8&Yx(@gTy&akw(&G0L*nt377tmZzA1=T#8s%70PUdg8*Y>8ueqMcqg2H)*`8%I;>x3jk!^{hYMV$S9aR5|tu;TyCNLI7ibHJk
cQo<tjsyTd|4gQH<zeq<qJ!oe{BLfzJ%(RRtTm3L-ohc^s;JOi<KE1A6rcI~E=aH|VQ04@(M0(OmV;iPkL#0UuhSDRBhR4kxFfDwN4Uc2XjPLKtcStC0CwQ@L@RO;|6aZlYKUOz7{?^ZXXXSST0HW_!vM>`$5abv
@ARe3`UxHXX=WPQ!@5xtD|tW+gc#n-dS0;+Z9x8m?c5vKkyszr>Wt%mF-o_yToEyo-X`Xuh`)}!#0=E570t*NO1}^m@v$Xz-SREM&HnxuRpLB{oyo(hJ5}9<Eeyp2RuJiYLj4p8i>E+PZZwVmy}SHW!cV_tK3~A4
CKA;tZ%X0I_CRh0Rnbdn9QvXu;)4=7SP16Xfy>Ty0}3#SQ$ZB*L{%`1JqD84v-}9E1$yOrhfy72c!@(kN*Cjp)^Mu|FP-FFAX}WWykM$ZQV8(d=6zG40jD|E*=zB{y7$EA&|6^@-P4hi)eR*3=C))lS*BcM+mDzf
FAdE+WU=!i3snwRadfu;wW6~g#b)?rB8e@1i$+v<y{f5m$jT_S>bH1}EG2H6DUaH2rERgkvikOxp2RTIBkg=y5SfMjja_p_VWaUCTn9shI0dNSQsrV~g`^m}4u_dIY72-$Ag|>ACmyQ$8+Ajsif+NVcI26PVsqz2
s*8Hr@5hG4h3jT7G(V~BBFvqml;?aecukJ1;SM^Y^<!-`)dtV?)%bceq=wy+bK-439y3<9S@~SL?VVx$(&D&kKK_3mE38xK(<3mi1e3lx&UsEZgh;Ivzk(y<*jow@+qRHimL7P2WSH1&QmbY&7H8^3*X^UJSEUC`
Up$`yF&LsVKp=EmCRoZt_(iBAAMin_mmsbTl0XFjkb;XG162Zz7pNAd%_>+4DX0Wvp+8_@K$aEQpaj$i)SSSHg1m4k00tz$1r6YAI1tth&|T;|-2n+`hzq+|fdU0G;pZyiFl-J)!fJca__-{D@R9;t;Kc}64!q48
g&l)I1q=cOuyNYOLE}{qD_|SY7sPT9P6bL31#+PYB7$5fXrTrUXoThPDoh0a{6Tmet`l_55jYDB1S(dr(g_P;IzJp9f|bB1=!O2_%R{Rm!3)TRyLCvlaDNXx79=<B!31AepaVLE*L#7F2dIKMyd8XlrH~NT8DT{U
+y!m?fj3wM&hR!^277>f=qGr?F6?jQfeN}QfI-lpM5y9gutc~=1-&RJ7d!%?M(~O+=p=Z+1B?fKgr^cf2ro{EfkM!rPVh7;oDFs;24yfwkW9nIRWCs|Eno!eO@e+Z!KZbC4<5h<K_>HO5Bo<0tKeZ4iiG|3@TXu!
ugq$s7?`0NL<oM93ONA<E5x80vC4;NaKT3K=Zg~TV}<)-Fho;m(STaPTC>2H6g=4&Q?u}{0R(ef@H-SJxj+6A3p}fYDd#ra1z#Z9@R;Dq#yw^jA@Fnxv@eiIumlzh+L-@nsTQ7_1rFJ82|NPDf{&y^R1x7F2>V!p
L$UC*m#~+CQ6N+B0`({N5Fsamg{RTbP4HHpz@af7*dJL^!2@pKE8Gn)3AV9<rqVxJU_#zVz-}P}Z2})4tcV3_RFIYl^90()|M45<k_eOm;3G63&jk--LN-oES_|17078I|kcI683pHTiGXwl4SYZ_I>jlXO2o!8-
^u0`o@G&Y~kiJ^Tuxc14Xp91@pqoqZ(l?k6-_g^A><<#;G!vpp2v#)eV-vXThSNYf77R{-;Xp6+3(7y4)Tp^p;MO2mJQeN!=kFD{3Eb)hzdMDD(Fk&aggxEi9!@0CI$)?^7bmPV(o_rkhYNa$01j<}H6|fHGli-(
2z$c>4fFyH25cZ5Tmr#DHv0(q?<M$zg0!H4o4{?bu)^>qLg#CSjrb8L#ElRrU4k5wpi>Fl1&#=Qm<;>`A6Nyx63`f5KY>OktXzT*1?gi1%>+5n{wG^9g^Dl>dmh66g0CAh*(La(F}oUTu|SYBS;*;+@T?$JCdAt&
=-6nFLC_5da>f9yz<V4B$TA4)j9`OW(Af$tf3koQG>{0=tO6pD!fJ(3BaM0B_>&KEfnOuy*aTauh#VoNMnM}dLAJZFM<(E)m!L@_${iLEsV^x1<K@P^jg_kqDi8gGa?OQ(vD{SwS$F{<`~?b)kZD>$0x95v;BSFC
5v23$5D2}6Y9@smWd!ZGMpzQOI#occ;X-^o1oSXKUtzs5CxNiHy?}s9a8N+2#)>?{`v?dj^wdH%H)elh?nHs(0+QVWIRfgG2-Y+aq`L$?XyLs8<_ZXC6p+j=U`DXe57-5SV1-p&ki!bd*%;dbAs2fHh%{cPT9I%m
1Pa$5yv+Gi6QwX8E)fu^4A#N_N3%wxZmjag`X_`K7zD2*2^CN;cw6xYPvIZLZlsk6`Zglj0|9kh0zXc84up07Pj%V_x<({x5WWx5nf{yvrGk}>6dwfHUmA1M_3=;5v=R6ikikMtwi7(`98O0<1fK*5er_$)qXq<V
QXyWHpyx%dTJTz9ydfMbSgaE0{6XV+S1DNCc>et#vxr%W
"""
def unpack():
    """gates, couplings, and the small state from which the search starts"""
    raw=zlib.decompress(base64.b85decode(DATA.replace('\n',''))); n=int.from_bytes(raw[:4],'little'); head=json.loads(raw[4:4+n]); pos=4+n
    def take(kind,shape,unit): nonlocal pos; m=math.prod(shape); x=np.frombuffer(raw,kind,m,pos); pos+=x.nbytes; return x.reshape(shape)*unit
    th=take('<i4',(W//2,head['gate']),1e-6); keys=string_list(); c=take('<i4',(len(keys),),1e-4); strings={k:float(x) for k,x in zip(keys,c) if x}
    A=[{((l[0],l[1]),(r[0],r[1])):take('<i2',(m,k),1/32767) for l,r,m,k in site} for site in head['A']]; C={(r[0],r[1]):take('<i2',(m,k),1/32767) for r,m,k in head['C']}; assert pos==len(raw)
    for a in A:          # restore orthonormal columns
        for r,ls in grp(a,1).items():
            ls.sort(); x=polish(np.concatenate([a[l,r] for l in ls]).astype(F)); i=0
            for l in ls: m=len(a[l,r]); a[l,r]=x[i:i+m]; i+=m
    return th,strings,A,C
def search(strings,A,C):
    s=Half(strip_hamiltonian(strings,0.03),ELECTRONS); s.start(A,C); s.middle(12)
    for D,p,kry in PLAN: e,m=s.cycle(D,p,kry); say(f'sweep with {D}+{p}: multiplets, states on the middle bond {s.size(s.n)}, effective energy {m:.6f}, weight cut {s.maxlost:.1e}')
    return s.A,s.C
def main():
    th,strings,A,C=unpack(); A,C=search(strings,A,C); P=Proof(A,C,ELECTRONS); del A,C; er,dr=P.rows(); say(f'rows one and two {er:.9f}, error at most {dr:.1e}')
    es,ds,_=seam_energy([gate(x) for x in th],P); say(f'seam {es:.9f}, error at most {ds:.1e}')
    e=(Fraction(er)+Fraction(es))/32; d=(Fraction(dr)+Fraction(ds))/32; say(f'energy per site {float(e):.9f}, error at most {float(d):.1e}'); assert e+d<=Fraction(UPPER),'the claim is not reached'
    # lower end: the repulsion is not negative, and 28 free electrons of each spin have at least this energy
    print(json.dumps({'interval':['-1.58211',UPPER]}))
if __name__=='__main__': main()
