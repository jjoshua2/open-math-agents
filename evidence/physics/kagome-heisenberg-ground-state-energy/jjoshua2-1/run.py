"""Spin-1/2 kagome Heisenberg antiferromagnet, J = 1: rigorous upper bound on the ground-state energy per site.

The trial state is a product of identical infinite strips of the lattice, four rows of unit cells wide, joined by two layers
of five-spin rotation-invariant gates across every seam. Each strip is a matrix-product state with full spin symmetry. The
state is not stored: this program finds it, as the ground state of a strip Hamiltonian with the 45 fitted couplings EDGE, and then
bounds its energy with every rounding error accounted for. Nothing in the search is trusted. The proof is in README.md."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np, math, time, sys, json, itertools
import mpmath as mp
from functools import lru_cache
from fractions import Fraction
START=time.time()
def say(*a): print(f'[{time.time()-START:6.1f} s]',*a,file=sys.stderr,flush=True)
UPPER='-0.43394'          # the claim
FULL_SIZE=480            # multiplets kept on a bond at the end
SEARCH_SECONDS=380       # no sweep starts that would end after this
ROWS=4

# ============================================ LATTICE AND CIRCUIT (trusted) ============================================
# Site (x,y,l), l = 0, 1, 2 for A, B, C. Triangles: A(x,y), B(x-d,y), C(x,y-d) for d = 0 and 1.
# Strip s holds A and B of rows 4s..4s+3 and C of rows 4s..4s+2; the C sites of row 4s+3 lie between two strips and belong to
# strip s+1 for even x and to strip s for odd x. All strips are translates of each other. A strip is ordered by (x,y,l).
class Lattice:
    def __init__(S,H=ROWS):
        S.H=H; S.loc=sorted([(0,-1,2)]+[(x,y,l) for x in (0,1) for y in range(H) for l in range(3) if not (l==2 and y==H-1 and x==0)])
        S.loc=[(x,y,l) for x,y,l in S.loc]; S.idx={s:i for i,s in enumerate(S.loc)}; S.n=len(S.loc); assert S.n==6*H
    def where(S,s):
        """strip and position along the strip of a site"""
        x,y,l=s; p,c=divmod(x,2); got=[(k,p*S.n+S.idx[c,y-k*S.H,l]) for k in (y//S.H,y//S.H+1) if (c,y-k*S.H,l) in S.idx]; assert len(got)==1; return got[0]
    def bonds(S):
        """the bonds of two columns and H rows of cells"""
        out=[]
        for x in (0,1):
            for y in range(S.H):
                for d in (0,1): A,B,C=(x,y,0),(x-d,y,1),(x,y-d,2); out+=[(A,B),(A,C),(B,C)]
        return out
def circuit(H=ROWS):
    """two layers, first to last; every gate is repeated with period two in x and H in y"""
    return [[[(x,H-1,2),(x,H-1,1),(x+1,H-1,0),(x,H,0),(x,H,1)] for x in (0,1)],[[(x,H-1,2),(x,H-1,0),(x,H-1,1),(x,H,0),(x-1,H,1)] for x in (0,1)]]
def networks(lat,layers):
    """Every bond of one period either lies inside a strip on sites no gate touches (plain), or gives a tensor network: the
    bond operator, the gates in its past from the last layer to the first, traces over their unused outputs, and one reduced
    density per strip. Each index appears twice."""
    H=lat.H; res=lambda s:(s[0]%2,s[1],s[2]); on=[]; gid={}
    for i,l in enumerate(layers):
        m={}
        for j,g in enumerate(l):
            gid[i,j]=len(gid)
            for s in g: assert res(s) not in m,'gates of one layer overlap'; m[res(s)]=(j,s[0]//2)
        on.append(m)
    touched={r for m in on for r in m}
    # one seam: every site touched lies in rows H-1 and H, so that shifting by H rows never makes two seams meet
    assert all(H-1<=y<=H for _,y,_ in touched) and not {(x,y+H,l) for x,y,l in touched}&touched
    plain=[]; cones=[]
    for a,b in lat.bonds():
        near=[t for t in (-H,0,H) if any(res((x,y+t,l)) in touched for x,y,l in (a,b))]; assert len(near)<=1,'a bond reaches two seams'
        if not near:
            (k1,p1),(k2,p2)=lat.where(a),lat.where(b); assert k1==k2; m=min(p1,p2)//lat.n*lat.n; plain.append((min(p1,p2)-m,max(p1,p2)-m)); continue
        q=[(x,y+near[0],l) for x,y,l in (a,b)]; lab=itertools.count(2); cur={q[0]:0,q[1]:1}; terms=[('SS',(0,1))]
        for L in reversed(range(len(layers))):
            for g,t in sorted({(on[L][res(s)][0],s[0]//2-on[L][res(s)][1]) for s in cur if res(s) in on[L]}):
                leg=[(x+2*t,y,l) for x,y,l in layers[L][g]]; out=[]; inn=[]
                for s in leg:
                    if s in cur: out.append(cur.pop(s))
                    else: o=next(lab); terms.append(('TR',(o,))); out.append(o)
                for s in leg: cur[s]=next(lab); inn.append(cur[s])
                terms.append((('G',gid[L,g]),tuple(out+inn)))
        strips={}
        for s,i in cur.items(): k,p=lat.where(s); strips.setdefault(k,[]).append((p,i))
        for k,v in sorted(strips.items()): v.sort(); m=v[0][0]//lat.n*lat.n; terms.append((('R',tuple(p-m for p,_ in v)),tuple(i for _,i in v)))
        cones.append(terms)
    assert len(plain)+len(cones)==2*lat.n                                 # two bonds a site
    deg={}
    for a,b in lat.bonds():
        for s in (a,b): k=lat.where(s)[1]%lat.n; deg[k]=deg.get(k,0)+1
    assert sorted(deg)==list(range(lat.n)) and set(deg.values())=={4}      # every site of the period has its four bonds
    return plain,cones
def order(terms):
    """a pairwise contraction order: always the pair with the smallest result (any order is valid)"""
    T=[set(i) for _,i in terms]; path=[]
    while len(T)>1:
        best=None
        for i in range(len(T)):
            for j in range(i+1,len(T)):
                if T[i]&T[j]:
                    c=(len(T[i]^T[j])-max(len(T[i]),len(T[j])),len(T[i]|T[j]))
                    if best is None or c<best[0]: best=(c,i,j)
        _,i,j=best; path.append((i,j)); n=T[i]^T[j]; T=[t for k,t in enumerate(T) if k not in (i,j)]+[n]
    return path

# ============================================ SEARCH (not trusted) ============================================
@lru_cache(None)
def cg(a,b,c):
    """<a ma; b mb | c mc>, doubled spins, shape (a+1,b+1,c+1), m descending"""
    out=np.zeros((a+1,b+1,c+1))
    if not abs(a-b)<=c<=a+b or (a+b+c)%2: return out
    F=lambda x: math.factorial(x//2)
    for i in range(a+1):
        for j in range(b+1):
            m,n=a-2*i,b-2*j; M=m+n
            if abs(M)>c: continue
            p=math.sqrt((c+1)*F(a+b-c)*F(a-b+c)*F(-a+b+c)/F(a+b+c+2))*math.sqrt(F(c+M)*F(c-M)*F(a-m)*F(a+m)*F(b-n)*F(b+n)); s=0.
            for k in range(0,(a+b+c)//2+2):
                q=[2*k,a+b-c-2*k,a-m-2*k,b+n-2*k,c-b+m+2*k,c-a-n+2*k]
                if min(q)<0: continue
                s+=(-1)**k/math.prod(F(x) for x in q)
            out[i,j,(c-M)//2]=p*s
    return out
tau=lru_cache(None)(lambda a,b,r: cg(b,r,a).transpose(2,0,1)/math.sqrt(a+1))       # (a,b,rank)
tt=lru_cache(None)(lambda j,k: cg(j,1,k)/math.sqrt(k+1))                            # (j,spin,k)
OP={'S':cg(1,2,1).transpose(2,0,1)*math.sqrt(3)/2,'I':np.eye(2)}                    # (bra spin, ket spin, component)
@lru_cache(None)
def w(op,r,h,a,b,c,d):
    if op=='I':
        if r!=h: return 0.
        x=np.einsum('abm,asc,bsd,cdm->',tau(a,b,r),tt(a,c),tt(b,d),tau(c,d,r))
    else: x=np.einsum('abm,asc,stu,btd,muv,cdv->',tau(a,b,r),tt(a,c),OP['S'],tt(b,d),cg(r,2,h),tau(c,d,h))
    x*=((a+1)*(b+1)*(c+1)*(d+1))**.25; return x if abs(x)>1e-12 else 0.
def path_op(n,ranks):
    """dense operator on n spins for a vector at every spin with ranks after each spin (last one 0)"""
    X=np.ones((1,1,1)); r=0
    for h in ranks: X=np.einsum('abm,stu,muv->asbtv',X,OP['S'],cg(r,2,h)); s=X.shape; X=X.reshape(s[0]*s[1],s[2]*s[3],s[4]); r=h
    return X[:,:,0]
def dots(n,prs):
    S=[np.array([[0,.5],[.5,0]]),np.array([[0,-.5j],[.5j,0]]),np.diag([.5,-.5])]; M=np.eye(2**n,dtype=complex)
    for i,j in prs:
        Q=0
        for s in S:
            K=np.ones((1,1))
            for k in range(n): K=np.kron(K,s if k in (i,j) else np.eye(2))
            Q=Q+K
        M=M@Q
    return M.real
_p2=path_op(2,(2,0)); C2=float(np.vdot(_p2,dots(2,[(0,1)]))/np.vdot(_p2,_p2)); assert np.allclose(C2*_p2,dots(2,[(0,1)]))
_P4=np.stack([path_op(4,(2,h,2,0)).ravel() for h in (0,2,4)],1); PAIR4={}
for q in (((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))):
    c=np.linalg.lstsq(_P4,dots(4,q).ravel(),rcond=None)[0]; assert np.allclose(_P4@c,dots(4,q).ravel()); PAIR4[q]=c
class Mpo:
    """terms: {(positions ascending, first in the first period; pairing as a tuple of pairs): coefficient}"""
    def __init__(S,W,terms):
        S.W=W; tr=[{} for _ in range(W)]; rank={'S':0,'E':0}
        def put(y,a,b,op,c,new): 
            if new: tr[y%W][a,b,op]=c
            else: tr[y%W][a,b,op]=tr[y%W].get((a,b,op),0.)+c
        for y in range(W): put(y,'S','S','I',1.,1); put(y,'E','E','I',1.,1)
        def walk(pos,rk,c):
            pre='S'
            for i,p in enumerate(pos):
                if i==len(pos)-1: put(p,pre,'E','S',c,0); break
                key=(pos[:i+1],rk[:i+1]); st=(key,0); rank[st]=rk[i]; put(p,pre,st,'S',1.,1)
                for a in range(1,pos[i+1]-p): n=(key,a); rank[n]=rk[i]; put(p+a,st,n,'I',1.,1); st=n
                pre=st
        for (pos,q),c in terms.items():
            if len(pos)==2: walk(pos,(2,),c*C2)
            else:
                for h,z in zip((0,2,4),PAIR4[q]):
                    if abs(z)>1e-12: walk(pos,(2,h,2),c*z)
        S.st=[]                       # states on the bond after row y, by rank
        for y in range(W):
            g={}
            for (a,b,o) in tr[y]: g.setdefault(rank[b],set()).add(b)
            S.st.append({r:{b:i for i,b in enumerate(sorted(v,key=lambda q:(q!='S',q=='E',repr(q))))} for r,v in g.items()})
        S.T=[]
        for y in range(W):
            t={}
            for (a,b,o),c in tr[y].items():
                r,h=rank[a],rank[b]; M=t.setdefault((o,r,h),np.zeros((len(S.st[y-1][r]),len(S.st[y][h])),np.float32)); M[S.st[y-1][r][a],S.st[y][h][b]]+=c
            S.T.append(t)
        S.count=[{r:len(v) for r,v in s.items()} for s in S.st]
def dot(A,B): return float(sum(np.vdot(m,B[k]) for k,m in A.items() if k in B))
class Strip:
    def __init__(S,W,mpo,dims,seed=0,dt=np.float32):
        """dims: per bond {spin: multiplicity}"""
        S.W=W; S.H=mpo; S.dt=dt; g=np.random.default_rng(seed); S.D=[dict(d) for d in dims]; S.AL=[]
        for y in range(W):
            a={}
            for k,m in S.D[y].items():
                js=[j for j in (k-1,k+1) if j in S.D[y-1]]; M=g.standard_normal((sum(S.D[y-1][j] for j in js),m)); assert len(M)>=m; M=np.linalg.qr(M)[0]; i=0
                for j in js: a[j,k]=M[i:i+S.D[y-1][j]].astype(dt); i+=S.D[y-1][j]
            S.AL.append(a)
        S.canon()
    def canon(S,n=60):
        """C and AR from AL"""
        R={k:np.eye(m)/m/len(S.D[-1]) for k,m in S.D[-1].items()}; keep=[None]*S.W
        for it in range(n):
            for y in reversed(range(S.W)):
                keep[y]=R; q={}
                for (j,k),m in S.AL[y].items(): m=m.astype(np.float64); q[j]=q.get(j,0)+m@R[k]@m.T
                R=q
            t=sum(np.trace(m) for m in R.values()); R={k:m/t for k,m in R.items()}
        S.C=[]
        for y in range(S.W):
            c={}
            for k,m in keep[y].items(): e,u=np.linalg.eigh((m+m.T)/2); c[k]=((u*np.sqrt(np.clip(e,1e-14,None)))@u.T).astype(S.dt)
            n_=math.sqrt(dot(c,c)); S.C.append({k:m/S.dt(n_) for k,m in c.items()})
        S.AR=[S.isoR(y,{(j,k):S.AL[y][j,k]@S.C[y][k] for j,k in S.AL[y]},S.C[y-1]) for y in range(S.W)]; S.boot()
    def boot(S):
        S.L=S.empty(); S.R=S.empty()
        for _ in range(2): S.left(); S.right()
    def empty(S):
        out={}
        for r,s in S.H.st[-1].items(): out[r]={(a,b):np.zeros((m,n,len(s)),S.dt) for a,m in S.D[-1].items() for b,n in S.D[-1].items() if abs(a-b)<=r<=a+b}
        return out
    def advL(S,y,L,A,B=None):
        B=A if B is None else B; out={}; X={}
        for r,E in L.items():
            for (a,b),m in E.items():
                for d in (b-1,b+1):
                    if (b,d) in A: X[r,a,b,d]=np.tensordot(A[b,d],m,([0],[1])).transpose(1,0,2)       # (a,d,n)
        Bk={}
        for (a,c) in B: Bk.setdefault(a,[]).append(c)
        for (o,r,h),M in S.H.T[y].items():
            if r not in L: continue
            Z={}
            for (r_,a,b,d),x in X.items():
                if r_!=r: continue
                xm=None
                for c in Bk.get(a,()):
                    if not abs(c-d)<=h<=c+d: continue
                    v=w(o,r,h,a,b,c,d)
                    if v==0: continue
                    if xm is None: xm=x@M
                    k=(a,c,d)
                    if k in Z: Z[k]+=S.dt(v)*xm
                    else: Z[k]=S.dt(v)*xm
            e=out.setdefault(h,{})
            for (a,c,d),z in Z.items():
                q=np.tensordot(B[a,c],z,([0],[0]))
                if (c,d) in e: e[c,d]+=q
                else: e[c,d]=q
        return out
    def advR(S,y,R,A,B=None):
        B=A if B is None else B; out={}; X={}
        for h,E in R.items():
            for (c,d),m in E.items():
                for b in (d-1,d+1):
                    if (b,d) in A: X[h,c,d,b]=np.tensordot(A[b,d],m,([1],[1])).transpose(1,0,2)       # (c,b,n)
        Bk={}
        for (a,c) in B: Bk.setdefault(c,[]).append(a)
        for (o,r,h),M in S.H.T[y].items():
            if h not in R: continue
            Z={}
            for (h_,c,d,b),x in X.items():
                if h_!=h: continue
                xm=None
                for a in Bk.get(c,()):
                    if not abs(a-b)<=r<=a+b: continue
                    v=w(o,r,h,a,b,c,d)
                    if v==0: continue
                    if xm is None: xm=x@M.T
                    k=(a,c,b)
                    if k in Z: Z[k]+=S.dt(v)*xm
                    else: Z[k]=S.dt(v)*xm
            e=out.setdefault(r,{})
            for (a,c,b),z in Z.items():
                q=np.tensordot(B[a,c],z,([1],[0]))
                if (a,b) in e: e[a,b]+=q
                else: e[a,b]=q
        return out
    def shift(S,X,C,name):
        i=S.H.st[-1][0][name]; e=sum(float(np.einsum('ab,bc,ac->',X[0][k,k][:,:,i],c,c,optimize=True)) for k,c in C.items())
        for k in C: X[0][k,k][np.arange(len(C[k])),np.arange(len(C[k])),i]-=S.dt(e)
        return e
    def left(S):
        L=S.L
        for y in range(S.W): L=S.advL(y,L,S.AL[y])
        S.fix(L,'S'); e=S.shift(L,S.C[-1],'E'); S.L=L; return e
    def right(S):
        S.Rs=[None]*S.W; R=S.R
        for y in reversed(range(S.W)): S.Rs[y]=R; R=S.advR(y,R,S.AR[y])
        S.fix(R,'E'); S.shift(R,{k:c.T for k,c in S.C[-1].items()},'S'); S.R=R
    def fix(S,X,name):
        i=S.H.st[-1][0][name]
        for k in S.D[-1]: X[0][k,k][:,:,i]=np.eye(S.D[-1][k],dtype=S.dt)
    def hac(S,y,L,R):
        it=[(o,r,h,M) for (o,r,h),M in S.H.T[y].items()]; D0,D1=S.D[y-1],S.D[y]; cut=lambda a,c: a in D0 and c in D1
        RM={}
        for h,E in R.items():
            for (c,d),m in E.items(): RM[h,c,d]=m.reshape(len(m),-1).T            # (d n', c)
        def f(x):
            X={}
            for r,E in L.items():
                for (a,b),m in E.items():
                    for d in (b-1,b+1):
                        if (b,d) in x: X[r,a,b,d]=np.tensordot(m,x[b,d],([1],[0])).transpose(0,2,1)      # (a,d,n)
            Z={}
            for o,r,h,M in it:
                for (r_,a,b,d),q in X.items():
                    if r_!=r: continue
                    qm=None
                    for c in (a-1,a+1):
                        if not cut(a,c) or not abs(c-d)<=h<=c+d: continue
                        v=w(o,r,h,a,b,c,d)
                        if v==0: continue
                        if qm is None: qm=q@M
                        k=(h,a,c,d)
                        if k in Z: Z[k]+=S.dt(v)*qm
                        else: Z[k]=S.dt(v)*qm
            out={}
            for (h,a,c,d),z in Z.items():
                q=z.reshape(len(z),-1)@RM[h,c,d]
                if (a,c) in out: out[a,c]+=q
                else: out[a,c]=q
            return out
        return f
    def hc(S,L,R):
        RM={(r,a,b):m.reshape(len(m),-1).T for r,E in R.items() for (a,b),m in E.items()}
        def f(x):
            out={}
            for r,E in L.items():
                if r not in R: continue
                for (a,b),m in E.items():
                    if (a,b) not in R[r]: continue
                    q=np.tensordot(m,x[b],([1],[0])).transpose(0,2,1).reshape(len(m),-1)@RM[r,a,b]
                    if a in out: out[a]+=q
                    else: out[a]=q
            return out
        return f
    def isoL(S,y,AC,C):
        out={}
        for k,c in C.items():
            js=[j for j in (k-1,k+1) if (j,k) in AC]; U=polar(np.concatenate([AC[j,k]@c.T for j in js])); i=0
            for j in js: n=len(AC[j,k]); out[j,k]=U[i:i+n]; i+=n
        return out
    def isoR(S,y,AC,Cl):
        out={}
        for j,c in Cl.items():
            ks=[k for k in (j-1,j+1) if (j,k) in AC]; U=polar(np.concatenate([AC[j,k].T@c for k in ks])); i=0
            for k in ks: n=AC[j,k].shape[1]; out[j,k]=U[i:i+n].T; i+=n
        return out
    def sweep(S,k=5,kc=5):
        S.right(); S.left(); L=S.L
        for y in range(S.W):
            R=S.Rs[y]; AC=ground(S.hac(y,L,R),{(j,q):m@S.C[y][q] for (j,q),m in S.AL[y].items()},k)
            C=ground(S.hc(S.advL(y,L,S.AL[y]),R),S.C[y],kc); Cl=ground(S.hc(L,S.advR(y,R,S.AR[y])),S.C[y-1],kc)
            S.AL[y]=S.isoL(y,AC,C); S.AR[y]=S.isoR(y,AC,Cl); S.C[y]=C; S.C[y-1]=Cl; L=S.advL(y,L,S.AL[y])
        S.fix(L,'S'); S.shift(L,S.C[-1],'E'); S.L=L
    def energy(S,n=3):
        for _ in range(n): e=S.left()
        return e
    def size(S,y=-1): return sum(S.D[y].values()),sum((k+1)*m for k,m in S.D[y].items())
    def expand(S,m,kmax=9):
        """grow every bond to m multiplets along the directions that two-site moves reach"""
        W=S.W; S.right(); S.left(); L=S.L; add=[]
        for y in range(W):
            n=(y+1)%W; D0,D,D2=S.D[y-1],S.D[y],S.D[n]; BL,BR,NN={},{},{}
            for q in {j+s for j in D0 for s in (-1,1)}&{k+s for k in D2 for s in (-1,1)}:
                if q<0 or q>kmax: continue
                k=D.get(q,0); js=[j for j in (q-1,q+1) if j in D0]; ks=[p for p in (q-1,q+1) if p in D2]
                A=np.concatenate([S.AL[y][j,q] if k and (j,q) in S.AL[y] else np.zeros((D0[j],k),S.dt) for j in js]); B=np.concatenate([S.AR[n][q,p].T if k and (q,p) in S.AR[n] else np.zeros((D2[p],k),S.dt) for p in ks])
                NL=np.linalg.qr(A,mode='complete')[0][:,k:] if k else np.eye(len(A),dtype=S.dt); NR=np.linalg.qr(B,mode='complete')[0][:,k:] if k else np.eye(len(B),dtype=S.dt)
                if not NL.shape[1] or not NR.shape[1]: continue
                i=0
                for j in js: BL[j,q]=NL[i:i+D0[j]]; i+=D0[j]
                i=0
                for p in ks: BR[q,p]=NR[i:i+D2[p]].T; i+=D2[p]
            a=S.advL(y,L,{(j,q):x@S.C[y][q] for (j,q),x in S.AL[y].items()},BL); b=S.advR(n,S.Rs[n],S.AR[n],BR); G={}
            for r,E in a.items():
                for (c,d),x in E.items():
                    if r in b and (c,d) in b[r]:
                        z=b[r][c,d]; q=x.reshape(len(x),-1)@z.reshape(len(z),-1).T; G[c]=G[c]+q if c in G else q
            sv=[]; F={}
            for q,g in G.items(): u,z,v=np.linalg.svd(g,full_matrices=False); F[q]=(u,v); sv+=[(-float(t),q) for t in z]
            sv.sort(); room=max(0,min(m-sum(D.values()),max(4,sum(D.values())))); take={}
            for t,q in sv[:room]:
                if t<-1e-12: take[q]=take.get(q,0)+1
            add.append(({(j,q):x@F[q][0][:,:take[q]] for (j,q),x in BL.items() if q in take},{(q,p):F[q][1][:take[q]]@x for (q,p),x in BR.items() if q in take},take)); L=S.advL(y,L,S.AL[y])
        old=S.D; S.D=[{q:old[y].get(q,0)+add[y][2].get(q,0) for q in sorted(set(old[y])|set(add[y][2]))} for y in range(W)]; nL,nR=[],[]
        for y in range(W):
            X,Y={},{}
            for j in S.D[y-1]:
                for k in (j-1,j+1):
                    if k not in S.D[y]: continue
                    a0,b0=old[y-1].get(j,0),old[y].get(k,0); x=np.zeros((S.D[y-1][j],S.D[y][k]),S.dt); z=x.copy()
                    if (j,k) in S.AL[y]: x[:a0,:b0]=S.AL[y][j,k]; z[:a0,:b0]=S.AR[y][j,k]
                    if (j,k) in add[y][0]: x[:a0,b0:]=add[y][0][j,k]
                    if (j,k) in add[y-1][1]: z[a0:,:b0]=add[y-1][1][j,k]
                    X[j,k]=x; Y[j,k]=z
            nL.append(X); nR.append(Y)
        C=[]
        for y in range(W):
            c={}
            for k,m_ in S.D[y].items():
                M=np.zeros((m_,m_),S.dt); b0=old[y].get(k,0)
                if b0: M[:b0,:b0]=S.C[y][k]
                c[k]=M
            C.append(c)
        S.AL,S.AR,S.C=nL,nR,C; S.pad()
    def pad(S):
        for nm in 'LR':
            X=S.__dict__[nm]; N=S.empty()
            for r in N:
                for k,m in N[r].items():
                    if r in X and k in X[r]: q=X[r][k]; m[:q.shape[0],:q.shape[1]]=q
            S.__dict__[nm]=N
        S.right(); S.left(); S.right(); S.left()
    def truncate(S,m):
        U,V,N,D=[],[],[],[]
        for y in range(S.W):
            f={}; sv=[]
            for q,c in S.C[y].items(): u,z,v=np.linalg.svd(c); f[q]=(u,z,v.T); sv+=[(-float(t),q) for t in z]
            sv.sort(); k={}
            for t,q in sv[:m]: k[q]=k.get(q,0)+1
            U.append({q:f[q][0][:,:k[q]] for q in k}); V.append({q:f[q][2][:,:k[q]] for q in k}); N.append({q:np.diag(f[q][1][:k[q]]).astype(S.dt) for q in k}); D.append({q:k[q] for q in sorted(k)})
        S.AL=[{(j,k):U[y-1][j].T@a@U[y][k] for (j,k),a in S.AL[y].items() if j in U[y-1] and k in U[y]} for y in range(S.W)]; S.AR=[{(j,k):V[y-1][j].T@a@V[y][k] for (j,k),a in S.AR[y].items() if j in V[y-1] and k in V[y]} for y in range(S.W)]
        S.C=N; S.D=D; ro=lambda X,U: {r:{(a,b):np.einsum('xa,xyn,yb->abn',U[a],m_,U[b],optimize=True) for (a,b),m_ in E.items() if a in U and b in U} for r,E in X.items()}
        S.L=ro(S.L,U[-1]); S.R=ro(S.R,V[-1]); S.pad()
    def setH(S,H):
        same=H.st==S.H.st; S.H=H
        if not same: S.L=S.empty(); S.R=S.empty(); [(S.left(),S.right()) for _ in range(4)]
        S.left(); S.right()
def polar(M):
    try: u,_,v=np.linalg.svd(M,full_matrices=False)
    except np.linalg.LinAlgError: u,_,v=np.linalg.svd(M.astype(np.float64),full_matrices=False)
    return (u@v).astype(M.dtype)
TAU=2.      # 0: lowest vector of the small space; otherwise imaginary time step
def ground(f,x,k):
    sc=lambda a,s: {q:m*m.dtype.type(s) for q,m in a.items()}
    x=sc(x,1/math.sqrt(dot(x,x))); V=[x]; al=[]; be=[]
    for i in range(k):
        g=f(V[-1]); g={q:g[q] if q in g else np.zeros_like(x[q]) for q in x}; al.append(dot(V[-1],g))
        for v in V:
            s=dot(v,g)
            for q in g: g[q]-=g[q].dtype.type(s)*v[q]
        b=math.sqrt(dot(g,g))
        if b<1e-7 or i==k-1: break
        be.append(b); V.append(sc(g,1/b))
    n=len(al); t=np.diag(al)
    for i in range(n-1): t[i,i+1]=t[i+1,i]=be[i]
    e,u=np.linalg.eigh(t)
    if TAU: u=((u*np.exp(-TAU*(e-e[0])))@u[0])[:,None]
    r=sc(V[0],float(u[0,0]))
    for i in range(1,n):
        for q in r: r[q]+=r[q].dtype.type(u[i,0])*V[i][q]
    nn=math.sqrt(dot(r,r)); return sc(r,(1 if dot(r,x)>=0 else -1)/nn)

# ============================================ PROOF (trusted) ============================================
U=2.0**-53
def gam(n): return 1.01*n*U
def nf(X): return float(np.linalg.norm(X))*(1+1e-8)
def product(A,B):
    """A@B rounded to float64, with a bound on the Frobenius norm of the total error far below the usual one: the leading
    parts of A and B are short enough for their product to be exact."""
    n=A.shape[-1]; k=(52-math.ceil(math.log2(n+1)))//2
    sa=2.0**(k-math.frexp(float(np.abs(A).max())+1e-300)[1]); sb=2.0**(k-math.frexp(float(np.abs(B).max())+1e-300)[1])
    A1=np.rint(A*sa)/sa; B1=np.rint(B*sb)/sb; A2=A-A1; B2=B-B1
    C=A1@B1; L=A1@B2+A2@B
    a1,a2,b,b2=nf(A1),nf(A2),nf(B),nf(B2); C+=L
    return C,2*U*nf(C)+gam(n+4)*(a1*b2+a2*b)
def isometry(blocks):
    """columns k of a site: {j: block}, made orthonormal, with a bound on the distance to an exact isometry"""
    js=sorted(blocks); M=np.concatenate([blocks[j].astype(np.float64) for j in js]); Q=np.linalg.qr(M)[0]; Q=Q*np.where(np.sum(Q*M,0)<0,-1.,1.); r=Q.shape[1]
    for last in (0,1):
        G,e=product(Q.T,Q); G=G.copy(); G[np.arange(r),np.arange(r)]-=1
        if not last: Q=Q-.5*Q@G
    d=nf(G)+e+2*U*math.sqrt(r); assert d<1e-6; out={}; i=0
    for j in js: n=len(blocks[j]); out[j]=Q[i:i+n].copy(); i+=n
    return out,d
# exact coupling numbers, rounded once
mp.mp.dps=40
@lru_cache(None)
def cgx(a,ma,b,mb,c,mc):
    """<a ma; b mb|c mc>, all arguments doubled"""
    if ma+mb!=mc or not abs(a-b)<=c<=a+b or max(abs(ma)-a,abs(mb)-b,abs(mc)-c)>0 or (a+b+c)%2 or (a-ma)%2 or (b-mb)%2: return mp.mpf(0)
    F=lambda x: math.factorial(x//2); s=0; q=mp.mpf((c+1)*F(a+b-c)*F(a-b+c)*F(-a+b+c)*F(c+mc)*F(c-mc)*F(a-ma)*F(a+ma)*F(b-mb)*F(b+mb))/F(a+b+c+2)
    for k in range(0,a+b+c+4,2):
        d=[k,a+b-c-k,a-ma-k,b+mb-k,c-b+ma+k,c-a-mb+k]
        if min(d)<0: continue
        s+=mp.mpf((-1)**(k//2))/math.prod(F(x) for x in d)
    return mp.sqrt(q)*s
def ms(a): return range(-a,a+1,2)
@lru_cache(None)
def spin(s,t,mu): return cgx(1,t,2,mu,1,s)*mp.sqrt(3)/2          # component mu of the spin vector, bra s, ket t
@lru_cache(None)
def weight(op,r,h,a,b,c,d):
    """number that multiplies  A[a,c]^T L^r(a,b) A[b,d]  in L'^h(c,d), see README"""
    x=mp.mpf(0); mh=h        # one component of the result is enough: compare with tau at mh
    num=mp.mpf(0); den=mp.mpf(0)
    for mc in ms(c):
        md=mc-mh            # tau^h(c,d)_mh = <d md; h mh|c mc>/sqrt(c+1)
        if abs(md)>d: continue
        t=cgx(d,md,h,mh,c,mc)
        if t==0: continue
        den+=t*t/(c+1); y=mp.mpf(0)
        for s in (1,-1):
            ma=mc-s
            if abs(ma)>a: continue
            for u in (1,-1):
                mb=md-u
                if abs(mb)>b: continue
                if op=='I':
                    if s!=u or r!=h: continue
                    o=mp.mpf(1); m=mh
                else:
                    mu=s-u; m=mh-mu
                    if abs(m)>r: continue
                    o=spin(s,u,mu)*cgx(r,m,2,mu,h,mh)
                if ma-mb!=m: continue
                y+=o*cgx(b,mb,r,m,a,ma)/mp.sqrt(a+1)*cgx(a,ma,1,s,c,mc)/mp.sqrt(c+1)*cgx(b,mb,1,u,d,md)/mp.sqrt(d+1)
        num+=y*t/mp.sqrt(c+1)
    if den==0: return 0.
    return float(num/den*mp.sqrt(mp.sqrt((a+1)*(b+1)*(c+1)*(d+1))))
KAPPA=math.sqrt(1.25)*(1+1e-12)      # size of the spin vector (1/4+1/2+1/2)^(1/2)
SIZE=1.5*(1+1e-9)                    # (1+KAPPA^2)^(1/2): identity or vector at every spin
class Channel:
    """The strip state: spins emitted from right to left. Everything is stored by total spin; see README for the normalisation.
    rho: density on the bond that closes a period, {k: block}, sum of traces 1, exactly stationary for the channel with resets."""
    RESET=1e-8
    def __init__(S,AL,log=print):
        S.W=len(AL); S.cache={}; S.A=[]; S.eps=[]
        for a in AL:
            out={}; e=0.
            for k in sorted({k for j,k in a}):
                b,d=isometry({j:m for (j,q),m in a.items() if q==k}); e=max(e,d)
                for j,m in b.items(): out[j,k]=m
            S.A.append(out); S.eps.append(e)
        S.D=[{k:m.shape[1] for (j,k),m in a.items()} for a in S.A]; assert max(k for d in S.D for k in d)<=9; S.full=max(sum((k+1)*m for k,m in d.items()) for d in S.D)
        D=S.D[-1]; full=sum((k+1)*m for k,m in D.items()); p=S.RESET
        def T(q,A,exact=False):
            e=0.
            for y in reversed(range(S.W)):
                n={}; le=0.
                for (j,k),a in A[y].items():
                    if exact: X,e1=product(a,q[k]); Z,e2=product(X,a.T); le+=e1*1.01+e2
                    else: Z=a@q[k]@a.T
                    if j in n: n[j]=n[j]+Z; le+=U*nf(n[j])
                    else: n[j]=Z
                if exact: e+=le*1.01*math.sqrt(max(map(len,n.values())))+3.1*S.eps[y]      # trace norm, which no later site increases; the density has trace norm below 1.01
                q=n
            return q,e
        A32=[{k:m.astype(np.float32) for k,m in a.items()} for a in S.A]; q={k:np.eye(m,dtype=np.float32)*np.float32((k+1)/full) for k,m in D.items()}
        for it in range(200):
            n,_=T(q,A32); t=sum(np.trace(m) for m in n.values()); d=math.sqrt(sum(float(np.sum((n[k]/t-q[k])**2)) for k in q)); q={k:(m+m.T)/2/t for k,m in n.items()}
            if d<3e-7: break
        q={k:m.astype(np.float64) for k,m in q.items()}
        for it2 in range(400):
            n,_=T(q,S.A); t=sum(np.trace(m) for m in n.values()); n={k:(1-p)*(m+m.T)/2/t+p*(k+1)/full*np.eye(len(m)) for k,m in n.items()}
            t=sum(np.trace(m) for m in n.values()); n={k:m/t for k,m in n.items()}; d=math.sqrt(sum(float(np.sum((n[k]-q[k])**2)) for k in q)); q=n
            if d<1e-14: break
        S.rho={k:(m+m.T)/2 for k,m in q.items()}; n,e=T(S.rho,S.A,True)
        # Y = rho - (1-p) T(rho) must be positive: it is close to p (k+1)/full on every block
        gap=min(p*(k+1)/full-nf(S.rho[k]-(1-p)*(n[k]+n[k].T)/2-p*(k+1)/full*np.eye(len(n[k])))-e-8*U for k in S.rho); assert gap>0,('not stationary enough',gap,e)
        S.trace=sum(math.fsum(np.diag(m)) for m in S.rho.values()); assert abs(S.trace-1)<1e-9; S.start=abs(S.trace-1)+1e-12
        log(f'strip: at most {S.full} states, isometry error {max(S.eps):.1e}, stationary after {it}+{it2} rounds, positivity margin {gap:.1e} of {p/full:.1e}')
    def step(S,right,y,op,X,err,n):
        """One site. X: {rank: {(a,b): (na,nb,paths)}}; err: bound on the error of the whole stack of paths, root of the sum of squares, in
        spectral norm (left) or trace norm (right). n: spins met so far with this one; the exact stack then has size at most SIZE^n."""
        A=S.A[y]; nb={}; le=0.; out={}
        for (j,k) in A: nb.setdefault(k if right else j,[]).append(j if right else k)
        Y={}
        for r,E in X.items():
            for (a,b),m in E.items():
                na,n2,cnt=m.shape; M=m.transpose(0,2,1).reshape(na*cnt,n2)
                for d in nb.get(b,()):
                    a2=A[d,b].T if right else A[b,d]; C,e=product(M,a2); Y[r,a,b,d]=(C.reshape(na,cnt,-1),e)
        Z={}
        for (r,a,b,d),(C,e) in Y.items():
            for c in nb.get(a,()):
                for h in ([r] if op=='I' else [x for x in (r-2,r,r+2) if x>=0]):
                    if not abs(c-d)<=h<=c+d: continue
                    v=weight('I' if op=='I' else 'S',*((h,r,c,d,a,b) if right else (r,h,a,b,c,d)))
                    if v==0: continue
                    Z.setdefault((h,a,c,d,r),[]).append((v,C,e))
        for (h,a,c,d,r),l in Z.items():
            s=sum(v*C for v,C,e in l); e0=sum(abs(v)*e for v,C,e in l)+(len(l)+2)*U*sum(abs(v)*nf(C) for v,C,e in l)
            a1=A[c,a] if right else A[a,c].T; q,e1=product(a1,s.reshape(len(s),-1)); q=q.reshape(len(a1),s.shape[1],-1).transpose(0,2,1); le+=e0*1.0001+e1
            g=out.setdefault((h,r),{}); 
            if (c,d) in g: g[c,d]=g[c,d]+q; le+=U*nf(g[c,d])
            else: g[c,d]=q
        N={}; S.order={h:sorted(r for q,r in out if q==h) for h in {h for h,r in out}}
        for h in sorted(S.order):      # paths: ordered by previous rank
            rs=S.order[h]; ks=sorted({k for r in rs for k in out[h,r]}); N[h]={}
            for k in ks: N[h][k]=np.concatenate([out[h,r][k] if k in out[h,r] else np.zeros((S.dim(y,right,k[0]),S.dim(y,right,k[1]),X[r][next(iter(X[r]))].shape[2])) for r in rs],2)
        f=math.sqrt(10.)*(math.sqrt(S.full) if right else 1.)     # full Frobenius norm <= sqrt(k+1) x reduced one, k <= 9; trace norm <= sqrt(states) x Frobenius
        return N,(err*(KAPPA if op=='S' else 1.)+le*f)*(1+1e-6)+3*S.eps[y]*SIZE**n      # the last term: exact isometries instead of A
    def dim(S,y,right,k): return S.D[y-1][k] if right else S.D[y][k]
    def half(S,right,sites,stop):
        """all paths over the given sites, contracted up to (not including) position stop. Paths: a rank after every site, reached with S or the identity."""
        key=(right,tuple(sites),stop)
        if key in S.cache: return S.cache[key]
        W=S.W; last=sites[-1]; cnt=len(sites)
        if len(sites)==1:
            if right:
                X={0:{(k,k):m[:,:,None] for k,m in S.rho.items()}}; err=S.start; lab={0:[()]}
                for p in range((last//W+1)*W-1,last,-1): X,err=S.step(True,p%W,'I',X,err,0)
            else: D=S.D[(last-1)%W]; X={0:{(k,k):np.eye(m)[:,:,None] for k,m in D.items()}}; err=0.; lab={0:[()]}
        else: X,err,lab=S.half(right,sites[:-1],last)
        X1,e1=S.step(right,last%W,'I',X,err,cnt); X2,e2=S.step(right,last%W,'S',X,err,cnt); order=S.order; N={}; L={}; err=e1+e2
        for h in sorted(set(X1)|set(X2)):
            parts=[]; L[h]=[]
            if h in X1: parts.append((X1[h],len(lab[h]))); L[h]+=[q+((h,'I'),) for q in lab[h]]
            if h in X2: rs=order[h]; n=sum(len(lab[r]) for r in rs); parts.append((X2[h],n)); L[h]+=[q+((h,'S'),) for r in rs for q in lab[r]]
            ks=sorted({k for q,_ in parts for k in q}); N[h]={}
            for k in ks:
                sh=next(q[k].shape for q,_ in parts if k in q); N[h][k]=np.concatenate([q[k] if k in q else np.zeros((sh[0],sh[1],n)) for q,n in parts],2)
            assert all(v.shape[2]==len(L[h]) for v in N[h].values()),(h,[v.shape for v in N[h].values()],len(L[h]))
        for p in (range(last-1,stop,-1) if right else range(last+1,stop)): N,err=S.step(right,p%W,'I',N,err,cnt)
        S.cache[key]=(N,err,L); return N,err,L
    def density(S,key):
        """reduced density of the sites (ascending positions), one leg 2*bra+ket per site, and a trace-norm error"""
        n=len(key); nl=n//2; cut=key[nl]; L,eL,pL=S.half(False,key[:nl],cut); R,eR,pR=S.half(True,key[nl:][::-1],cut-1)
        OL,OR=path_ops(pL,False),path_ops(pR,True); rho=np.zeros((2**nl,2**(n-nl),2**nl,2**(n-nl))); e2=0.
        for h in L:
            if h not in R: continue
            ks=[k for k in L[h] if k in R[h]]; x=np.concatenate([L[h][k].reshape(-1,L[h][k].shape[2]) for k in ks]).T; y=np.concatenate([R[h][k].reshape(-1,R[h][k].shape[2]) for k in ks])
            E,e=product(np.ascontiguousarray(x),np.ascontiguousarray(y)); e2+=e
            cl=np.array([2.**(nl-2*sum(o=='S' for _,o in q)) for q in pL[h]]); cr=np.array([2.**(n-nl-2*sum(o=='S' for _,o in q)) for q in pR[h]]); E=E/cl[:,None]/cr
            x=np.tensordot(OL[h],E,([0],[0])); rho+=np.einsum('abmj,jcdm->acbd',x,OR[h],optimize=True)      # bra left, bra right, ket left, ket right
        # the first term comes from the errors of the expectation values, the second from rounding when they are put together, the third from the resets
        err=2.**n*(eL*SIZE**(n-nl)+SIZE**nl*eR+eL*eR+e2)*1.001+2.**(n/2)*1e-11+2*S.RESET*(key[-1]//S.W+1)
        for q in [q for q in S.cache if len(q[1])>1]: del S.cache[q]
        g=[i for i in range(n)]; X=rho.reshape([2]*(2*n)).transpose([v for i in g for v in (i,n+i)]).reshape([4]*n)
        return X,err
@lru_cache(None)
def u_(r,h): return np.array([[[float(cgx(r,m,2,mu,h,q)) for q in ms(h)] for mu in (-2,0,2)] for m in ms(r)])
SP=np.array([[[float(spin(s,t,mu)) for mu in (-2,0,2)] for t in (1,-1)] for s in (1,-1)])
def path_ops(paths,right):
    """the spin operator of every path, {rank: (paths, bra, ket, component)}; sites in ascending order"""
    memo={}
    def op(q):
        if q in memo: return memo[q]
        if q==(): x=np.ones((1,1,1))
        else:
            h,o=q[-1]; X=op(q[:-1]); r=q[-2][0] if len(q)>1 else 0; d=len(X)
            if o=='I': x=np.einsum('abm,st->'+('satbm' if right else 'asbtm'),X,np.eye(2)).reshape(2*d,2*d,-1)
            elif right: x=np.einsum('abn,stu,mun->satbm',X,SP,u_(h,r)).reshape(2*d,2*d,-1)
            else: x=np.einsum('abm,stu,mun->asbtn',X,SP,u_(r,h)).reshape(2*d,2*d,-1)
        memo[q]=x; return x
    return {h:np.stack([op(q) for q in l]) for h,l in paths.items() if l}
OPS=[np.array([[0,.5],[.5,0]]),np.array([[.5,0],[0,-.5]]),np.array([[0,.5],[-.5,0]])]
SDOT=sum(s*np.outer(o.reshape(4),o.reshape(4)) for s,o in zip((1.,1.,-1.),OPS)); TRACE=np.array([1.,0,0,1.])
def orthogonal(G):
    for _ in range(60): G=1.5*G-.5*G@(G.T@G)
    d=nf(G.T@G-np.eye(len(G)))+gam(2*len(G))*len(G); assert d<1e-10; return G,d
def superop(G):
    n=round(math.log2(len(G))); X=np.einsum('ab,cd->acbd',G,G).reshape([2]*(4*n)); p=[]
    for b in (0,2*n):
        for i in range(n): p+=[b+i,b+n+i]
    return X.transpose(p).reshape([4]*(2*n))
def contract(arrs,idx,path):
    """pairwise contraction (every index occurs twice) with a running bound on the Frobenius norm of the rounding error"""
    T=[(a,e,tuple(i)) for (a,e),i in zip(arrs,idx)]
    for p in path:
        x=[T[i] for i in p]; T=[t for i,t in enumerate(T) if i not in p]; q=x[0]
        for r in x[1:]:
            sh=[i for i in q[2] if i in r[2]]; A,B=q[0],r[0]; C=np.tensordot(A,B,([q[2].index(i) for i in sh],[r[2].index(i) for i in sh])); a,b=nf(A),nf(B)
            q=(C,q[1]*b+a*r[1]+q[1]*r[1]+gam(4**len(sh)+2)*a*b,tuple(i for i in q[2] if i not in sh)+tuple(i for i in r[2] if i not in sh))
        T.append(q)
    assert len(T)==1 and T[0][2]==(); return float(T[0][0]),T[0][1]
def certified_upper(AL,gates,plain,cones,log=print):
    """energy per site of the state: strips with tensors AL, gates applied across the seams. plain: pairs inside a strip; cones: networks (see README)"""
    ch=Channel(AL,log); W=ch.W; G=[]
    for g in gates: g,d=orthogonal(g); x=superop(g); G.append((x,3*d*len(g)))
    need=sorted({tuple(q[1]) for c in cones for q,_ in c if q[0]=='R'}|{(p,q) for p,q in plain},key=lambda k:(-len(k),k)); D={}; t=time.time()
    for k in need:
        got=None
        for q in D:
            for s in (-W,0,W):
                if got is None and {p+s for p in k}<=set(q): got=(q,s)
        if got:
            X,e=D[got[0]]; keep={p+got[1] for p in k}
            for i in reversed(range(len(got[0]))):
                if got[0][i] not in keep: X=X[(slice(None),)*i+(0,)]+X[(slice(None),)*i+(3,)]
            D[k]=(X,e+1e-12)
        else: D[k]=ch.density(k); len(k)>2 and log(f'density of {len(k)} spins, error {D[k][1]:.1e}, trace {float(np.einsum(D[k][0],list(range(len(k))),*[z for i in range(len(k)) for z in (TRACE,[i])],[])) if len(k)<9 else 0:.12f}, {time.time()-t:.0f} s')
    tot=0.; err=0.
    for p,q in plain: X,e=D[p,q]; tot+=float(np.sum(X*SDOT)); err+=.75*e+1e-14
    for terms in cones:
        path=order(terms)
        a=[]; es=0.
        for name,i in terms:
            if name=='SS': a.append((SDOT,0.))
            elif name=='TR': a.append((TRACE,0.))
            elif name[0]=='G': a.append(G[name[1]])
            else: X,e=D[tuple(name[1])]; a.append((X,0.)); es+=e
        v,e=contract(a,[i for _,i in terms],path); tot+=v; err+=e+.75*es*(1+1e-6)
    return tot/W,err/W+1e-14

# ============================================ DATA AND MAIN ============================================
# Strip Hamiltonian: S_i.S_j with weight one on every bond inside a strip that no gate touches, plus these terms, given as
# [weight, i, j] for S_i.S_j and [weight, i, j, k, l] for (S_i.S_j)(S_k.S_l); i, j, ... are positions along the strip.
EDGE=json.loads("""[
[1.056434,0,1],
[-0.067397,0,2,1,12],
[0.066261,0,12,1,2],
[0.077916,0,1,2,3],
[-0.076285,0,2,1,3],
[-0.001342,0,3,1,2],
[0.005423,0,2],
[0.955812,1,2],
[0.998925,1,3],
[0.866377,10,11],
[0.988755,11,20],
[1.005638,11,21],
[0.056448,11,22,21,23],
[-0.056922,11,23,21,22],
[1.006276,12,13],
[0.988832,12,14],
[1.000874,13,14],
[-0.002797,13,24,14,25],
[1.015565,13,24],
[-0.07632,13,24,25,26],
[0.078382,13,25,24,26],
[-0.001238,13,26,24,25],
[1.00286,13,25],
[0.866747,2,12],
[0.988335,2,3],
[1.000412,20,21],
[0.056122,20,22,21,23],
[-0.056898,20,23,21,22],
[1.003628,21,22],
[0.058358,21,22,23,33],
[-0.059155,21,33,22,23],
[0.136451,21,22,23,34],
[-0.074434,21,23,22,34],
[-0.061353,21,34,22,23],
[1.014354,21,23],
[1.056868,22,23],
[0.078952,22,23,33,34],
[-0.077289,22,33,23,34],
[-0.001414,22,34,23,33],
[0.067164,22,34,23,35],
[-0.0683,22,35,23,34],
[0.998489,22,33],
[0.954052,22,34],
[0.005458,23,34],
[0.988253,9,10]]""")
# Gates: exp(sum of w (P - P^T)) over permutations P of the five spins, given as [w, P].
GATES=json.loads("""[
[[0.0150884,[0,1,3,4,2]],[-0.0028567,[0,2,3,1,4]],[-0.0228693,[0,2,3,4,1]],[0.0207649,[0,2,4,1,3]],[-0.0432529,[1,0,3,4,2]],[-0.0036813,[1,2,0,3,4]],[0.0001151,[1,2,0,4,3]],[-0.0076175,[1,2,3,0,4]],[0.0231331,[1,2,3,4,0]],[-0.0163165,[1,2,4,0,3]],[-0.0120324,[1,3,0,2,4]],[0.01701,[1,3,0,4,2]],[0.001608,[1,3,4,0,2]],[-0.0205684,[1,4,0,2,3]],[0.0051433,[2,3,0,4,1]],[-0.0006212,[2,3,4,0,1]]],
[[-0.0157904,[0,1,3,4,2]],[0.0066685,[0,2,3,1,4]],[0.0088327,[0,2,3,4,1]],[-0.0210639,[0,2,4,1,3]],[0.0307023,[1,0,3,4,2]],[0.0120398,[1,2,0,3,4]],[0.0095073,[1,2,0,4,3]],[0.0080893,[1,2,3,0,4]],[-0.0189746,[1,2,3,4,0]],[0.0053869,[1,2,4,0,3]],[0.0054815,[1,3,0,2,4]],[-0.0167599,[1,3,0,4,2]],[-0.000399,[1,3,4,0,2]],[0.0118172,[1,4,0,2,3]],[-0.0026892,[2,3,0,4,1]],[-0.0005096,[2,3,4,0,1]]],
[[-0.0035416,[0,1,3,4,2]],[-0.0209295,[0,2,3,1,4]],[-0.0361271,[0,2,3,4,1]],[-0.0377303,[0,2,4,1,3]],[0.0026189,[1,0,3,4,2]],[-0.0207738,[1,2,0,3,4]],[-0.0652678,[1,2,0,4,3]],[0.0323483,[1,2,3,0,4]],[0.0704254,[1,2,3,4,0]],[0.0759226,[1,2,4,0,3]],[-0.0001593,[1,3,0,2,4]],[-0.0029811,[1,3,0,4,2]],[-0.0069881,[1,3,4,0,2]],[-0.004503,[1,4,0,2,3]],[0.0052386,[2,3,0,4,1]],[-0.0082821,[2,3,4,0,1]]],
[[0.0034008,[0,1,3,4,2]],[0.005152,[0,2,3,1,4]],[0.0419398,[0,2,3,4,1]],[0.0439393,[0,2,4,1,3]],[-0.0033243,[1,0,3,4,2]],[0.0252595,[1,2,0,3,4]],[0.0662414,[1,2,0,4,3]],[-0.008215,[1,2,3,0,4]],[-0.078115,[1,2,3,4,0]],[-0.0856523,[1,2,4,0,3]],[-0.0063779,[1,3,0,2,4]],[0.011139,[1,3,0,4,2]],[0.0086268,[1,3,4,0,2]],[0.0112049,[1,4,0,2,3]],[-0.0039879,[2,3,0,4,1]],[0.0066888,[2,3,4,0,1]]]]""")
def permutation(p):
    n=len(p); M=np.zeros((2**n,2**n))
    for i in range(2**n):
        b=[(i>>(n-1-k))&1 for k in range(n)]; j=0
        for k in range(n): j=2*j+b[p[k]]
        M[j,i]=1
    return M
def exponential(K):
    X=np.eye(len(K)); t=X; K=K/1024
    for k in range(1,12): t=t@K/k; X=X+t
    for _ in range(10): X=X@X
    return X
def search(lat,plain):
    global TAU
    terms={((p,q),((0,1),)):1. for p,q in plain}
    for w_,*s in EDGE:
        q=sorted(s); r=[q.index(i) for i in s]; pr=((0,1),) if len(s)==2 else tuple(sorted((tuple(sorted(r[:2])),tuple(sorted(r[2:]))))); terms[tuple(q),pr]=w_
    start={}
    for a,b in lat.bonds():
        (k1,p1),(k2,p2)=lat.where(a),lat.where(b)
        if k1==k2: p,q=sorted((p1,p2)); m=p//lat.n*lat.n; start[(p-m,q-m),((0,1),)]=1.
    n=lat.n; S=Strip(n,Mpo(n,start),[{1:2,3:1} if y%2==0 else {0:2,2:2} for y in range(n)],seed=1)
    for m in (6,12,20): S.expand(m); S.sweep(); S.sweep()
    for _ in range(8): S.truncate(15); S.expand(20); S.sweep(); S.sweep()
    S.setH(Mpo(n,terms))
    best=(0.,None); last=0.
    for m,k in ((40,8),(80,8),(160,8),(288,1),(FULL_SIZE,99)):
        S.expand(m); S.expand(m); full=m==FULL_SIZE
        for _ in range(k):
            t=time.time(); S.sweep(); e=S.energy()/n; last=time.time()-t
            if full:
                say('sweep: strip energy %.7f'%e)
                if e>best[0]-2e-7: break      # no longer falling: keep the best state
                TAU=2. if best[1] is None else 1.      # smaller steps once the state is nearly relaxed
                best=(e,[dict(a) for a in S.AL])
            if time.time()-START+last>SEARCH_SECONDS: break
        say('multiplets, states on a bond',S.size(),'strip energy %.6f'%e)
    return best[1] or S.AL
def main():
    lat=Lattice(); plain,cones=networks(lat,circuit()); AL=search(lat,plain)
    G=[exponential(sum(w_*(permutation(p)-permutation(p).T) for w_,p in g)) for g in GATES]
    e,d=certified_upper(AL,G,plain,cones,say); say(f'energy per site {e:.9f}, error at most {d:.1e}')
    assert Fraction(e)+Fraction(d)+Fraction(1,10**12)<=Fraction(UPPER),'the claim is not reached'
    # lower end: the three bonds of a triangle add up to at least -3/4 (total spin at least 1/2); two triangles per three sites
    print(json.dumps({'interval':['-0.5',UPPER]}))
if __name__=='__main__': main()
