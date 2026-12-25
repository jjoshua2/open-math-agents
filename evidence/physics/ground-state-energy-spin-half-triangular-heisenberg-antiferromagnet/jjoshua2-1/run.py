"""Rigorous enclosure of the ground-state energy per site of the spin-1/2 triangular Heisenberg antiferromagnet.
Lower end: marginals of the ground state on 16 neighbouring sites are consistent under all lattice symmetries, and the entropy
of a spin at the edge of the cluster given the other 15 cannot be negative.  A certificate for both (Gibbs variational principle and
Lieb's concavity theorem) is evaluated with every rounding error bounded.
Upper end: a product of identical infinite strips, each a matrix-product state; the state is found here by an untrusted
optimiser, and its energy is then bounded with every rounding error accounted for. See README.md."""
import resource,os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np, ctypes, gc, math, time, sys, json, lzma, base64
from fractions import Fraction
START=time.time()
def say(*a,**k): print(f'[{time.time()-START:6.1f} s]',*a,file=sys.stderr,flush=True)
# ============================================ LOWER END ============================================
# Site (x, y) = x*a1 + y*a2; neighbours differ by +-(1,0), +-(0,1), +-(1,-1).  C = SITES, c = its last site, B = the other 15.
SITES=[(0,0),(-1,1),(0,-1),(1,0),(-1,0),(1,-1),(0,1),(-2,0),(2,-2),(0,2),(-1,-1),(2,-1),(-1,2),(-2,1),(1,-2),(1,1)]
turn=lambda p:(-p[0]-p[1],p[0]); mirror=lambda p:(p[0]+p[1],-p[1])          # symmetries of C: rotation by 120 degrees, reflection
MOVES=[lambda p:p,turn,lambda p:turn(turn(p)),mirror,lambda p:mirror(turn(p)),lambda p:mirror(turn(turn(p)))]
NEIGHBOURS=((1,0),(0,1),(1,-1)); SECOND=((1,1),(2,-1),(1,-2)); J2=Fraction(0)          # J2: coupling of the second neighbours, in units of J1
# Overlaps of C with its images: (sites R, lattice symmetry h) with h(R) inside C.  The first two regions are kept by h.
def part(*out): return [p for p in SITES if p not in out]
OVERLAPS=[(part((-2,0),(2,-2),(0,2)),lambda p:(p[0],-p[0]-p[1])),(part((0,2),(0,1),(-1,2),(1,1)),lambda p:(p[0],-p[0]-p[1]-1)),
  (part((0,2),(2,-1),(-1,2),(-2,1),(1,1)),lambda p:(-p[1]-1,-p[0])),(part((2,-2),(0,2),(2,-1),(-1,2),(1,-2),(1,1)),lambda p:(-p[0]-p[1]-1,p[1]))
]
u=2.0**-53; f32=np.float32
def gam(n): return 1.01*n*u
def nf(X): return float(np.linalg.norm(X))*(1+1e-9)

class Paths:
    """Spin-coupling paths of N spins 1/2 (partial spins 0, S_1, S_12, ... , times two), listed per total spin S (times two) with
    equal last parts next to each other.  A rotation-invariant operator is one matrix per S; the exchange of two spins that are
    neighbours in the order is made of 2 x 2 blocks (Young's orthogonal form)."""
    def __init__(s,N):
        s.N=N; r={0:[(0,)]}
        for _ in range(N):
            q={}
            for S in sorted(r):
                for p in r[S]:
                    for d in (-1,1):
                        if S+d>=0: q.setdefault(S+d,[]).append(p+(S+d,))
            r=q
        s.p={S:sorted(v,key=lambda p:p[::-1]) for S,v in sorted(r.items())}; s.dim={S:len(v) for S,v in s.p.items()}; s.at={S:{p:i for i,p in enumerate(v)} for S,v in s.p.items()}; s.sw={}; s.ct={}
    def swap(s,j,S):
        if (j,S) not in s.sw:
            i=[];k=[];d=[];f=[]
            for a,p in enumerate(s.p[S]):
                if p[j]==p[j+2] and p[j+1]>p[j]:
                    if p[j]==0: f.append(a)
                    else: i.append(a); k.append(s.at[S][p[:j+1]+(p[j]-1,)+p[j+2:]]); d.append(p[j]+1)
            d=np.array(d,float)[:,None]; s.sw[j,S]=(np.array(i,int),np.array(k,int),1/d,np.sqrt((d-1)*(d+1))/d,np.array(f,int))
        return s.sw[j,S]
    def apply(s,w,S,V):
        """The exchanges w, one after the other, applied to the columns of V.  Rounding: at most 5 len(w) u |V|_F."""
        V=V.copy(); q=[s.swap(j,S) for j in w]
        for a in range(0,V.shape[1],64):
            x=V[:,a:a+64].copy()
            for i,k,c,o,f in q:
                y=x[i]; z=x[k]; x[i]=o*z-c*y; x[k]=o*y+c*z
                if len(f): x[f]=-x[f]
            V[:,a:a+64]=x
        return V
    def cut(s,n):          # the paths of S, sorted by the spin of the first n sites: S -> [(that spin, slice)]
        if n not in s.ct:
            dim=paths(n).dim; o={}
            for S,v in s.p.items():
                o[S]=[]; a=0
                while a<len(v): k=dim[v[a][n]]; o[S].append((v[a][n],slice(a,a+k))); a+=k
            s.ct[n]=o
        return s.ct[n]
PATHS={}
def paths(n):
    if n not in PATHS: PATHS[n]=Paths(n)
    return PATHS[n]
def word(order):
    """Exchanges of neighbours that bring a list into the given order (order[k] = old place of the k-th entry)."""
    cur=list(range(len(order))); w=[]
    for k,x in enumerate(order):
        i=cur.index(x)
        while i>k: cur[i-1],cur[i]=cur[i],cur[i-1]; w.append(i-1); i-=1
    return w
def moved(sites,f): return word([sites.index(f(p)) for p in sites])           # the permutation of the sites by the map f
def front(R): return word([SITES.index(p) for p in R]+[i for i,p in enumerate(SITES) if p not in R])   # brings these sites to the front

def loewdin(Y,k=3):
    for _ in range(k): w,q=np.linalg.eigh(Y.T@Y); Y=Y@((q/np.sqrt(w))@q.T)
    return Y
def gram(A,m=128):
    """A^T A summed over chunks of rows, and a bound on its rounding error in Frobenius norm."""
    o=np.zeros((A.shape[1],)*2)
    for i in range(0,len(A),m): x=A[i:i+m]; o+=x.T@x
    return o,gam(min(m,len(A))+len(A)//m+2)*nf(A)**2*1.01
def polar_gap(V):
    """Bound on |V - V'|_F, V' the matrix with orthonormal columns nearest to V."""
    g,e=gram(V); g[np.arange(len(g)),np.arange(len(g))]-=1; return 1.01*(nf(g)+e)
class Basis:
    """Orthonormal basis of the 16-spin paths adapted to the symmetries of C.  blocks: (S, dimension g of the representation, columns, [U_1..U_g],
    [bounds on |U_p - exact|_F]).  An operator with these symmetries is sum_p U_p Z U_p^T with one matrix Z per block."""
    def __init__(s):
        N=len(SITES); R=s.R=paths(N); wr=moved(SITES,turn); wm=moved(SITES,mirror); s.blocks=[]; rng=np.random.default_rng(0)
        cyc=lambda f:tuple(len(o) for o in {frozenset([p,f(p),f(f(p))]) for p in SITES})
        def fixed(cy,k):       # spin configurations with k spins up that a permutation with these cycle lengths leaves alone
            p=[1]+[0]*k
            for l in cy: p=[p[i]+(p[i-l] if i>=l else 0) for i in range(k+1)]
            return p[k]
        for S,n in R.dim.items():
            tot=0; ap=lambda w,V:R.apply(w,S,V); lw=5*(2*len(wr)+len(wm))*u; k=(N-S)//2; a,b,c=(fixed(q,k)-(fixed(q,k-1) if k else 0) for q in ((1,)*N,cyc(turn),cyc(mirror)))
            for kind,d in enumerate(((a+2*b+3*c)//6,(a+2*b-3*c)//6,(a-b)//3)):       # A1, A2, E: multiplicities from the characters
                if d==0: continue
                def P(V):      # projector on A1, on A2, or on the mirror-even partner of E
                    x=ap(wr,V); y=ap(wr,x); Y=(V+x+y)/3 if kind<2 else (2*V-x-y)/3; z=ap(wm,Y); return (Y-z)/2 if kind==1 else (Y+z)/2
                Y=loewdin(P(rng.normal(size=(n,d)).astype(f32)).astype(float)); Y=loewdin(P(Y),2); d1=nf(Y-P(Y))+(lw+8*u)*d**.5; g,e=gram(Y); eta=nf(g-np.eye(d))+e+2*d1; assert eta<1e-3
                L=[Y]; E=[d1+.51*eta*1.01]
                if kind==2: L.append((ap(wr,Y)+Y/2)*(2/3**.5)); E.append(1.8*d1+.51*eta*1.01+(lw+8*u)*1.3*d**.5)
                s.blocks.append((S,len(L),d,L,E)); tot+=len(L)*d
            assert tot==n
    def turned(s,R,dt=float):       # the same basis with the sites of a region brought to the front, and the error bounds
        w=front(R); return [[s.R.apply(w,S,x).astype(dt) for x in L] for S,g,d,L,E in s.blocks],[[e+5*len(w)*u*d**.5*1.01 for e in E] for S,g,d,L,E in s.blocks]
def lift(bas,n,V,EV,X,out,err):
    """out[block] += (1/g) sum_p V_p^T X V_p for X on the first n sites; err[block] += bound on the error."""
    cut=bas.R.cut(n); nx=max(nf(x) for x in X.values())
    for b,(S,g,d,_,_) in enumerate(bas.blocks):
        for v,ev in zip(V[b],EV[b]):
            Y=np.empty_like(v)
            for q,l in cut[S]: np.matmul(X[q],v[l],out=Y[l])
            out[b]+=(v.T@Y)/g; err[b]+=(gam(len(v)+20)*nf(v)*(nf(Y)+1.01*nx)+2.01*ev*nx)/g
def lift32(bas,n,V,X,out):
    cut=bas.R.cut(n)
    for b,(S,g,d,_,_) in enumerate(bas.blocks):
        for v in V[b]:
            Y=np.empty_like(v)
            for q,l in cut[S]: np.matmul(X[q],v[l],out=Y[l])
            out[b]+=(v.T@Y)*f32(1/g)

# ---------- data: operators on regions in a compact form ----------
def classes(sites,irreps,beta,seed):
    """For every spin and symmetry class of a region: eigenvectors of its Heisenberg model and weights exp(-beta E/4)."""
    rp=paths(len(sites)); rng=np.random.default_rng(seed); out={}; ix={p:i for i,p in enumerate(sites)}
    ex=[]
    for x,y in sites:
        for a,b in NEIGHBOURS:
            if (x+a,y+b) in ix: o=list(range(len(sites))); i,j=ix[x,y],ix[x+a,y+b]; o[i],o[j]=j,i; ex.append(word(o))
    for S,n in rp.dim.items():
        I=np.eye(n); H=sum(.5*rp.apply(w,S,I) for w in ex); D={}
        for k,(g,pr) in enumerate(irreps):
            Pm=np.zeros((n,n))
            for co,f in pr:
                w=tuple(moved(sites,f))
                if w not in D: D[w]=rp.apply(list(w),S,I)
                Pm+=co*D[w]
            d=int(round(np.trace(Pm))); om=rng.normal(size=(n,d))
            if d: Y=loewdin(Pm@om); h=Y.T@H@Y; e,v=np.linalg.eigh((h+h.T)/2); v=v*np.where(v.T@rng.normal(size=d)<0,-1.,1.); out[S,k]=(g,Y@v,e)
    e0=min(float(e[0]) for _,_,e in out.values()); Z=sum((S+1)*g*np.exp(-beta*(e-e0)).sum() for (S,k),(g,B,e) in out.items())
    return {k:(g,B,(np.exp(-beta*(e-e0))/Z)**.25) for k,(g,B,e) in out.items()}
def plan(cl,pairs):
    """Which numbers are stored: for (class, class') in pairs the coefficients between their vectors, by decreasing weight."""
    key=[];ref=[]
    for (S,k),(g,B,w) in cl.items():
        for a,b in pairs:
            if a==k and (S,b) in cl:
                w2=cl[S,b][2]; t=((S+1)*g)**.5*w[:,None]*w2; i,j=np.triu_indices(len(w)) if a==b else [x.ravel() for x in np.indices(t.shape)]; ref.append((S,a,b,i,j,t)); key.append(t[i,j])
    return ref,np.argsort(-np.concatenate(key),kind='stable')
def unpack(sites,cl,pairs,val):
    """Operator on the region: (1/weights) x stored numbers, both orders (an average over the symmetries of C follows)."""
    ref,o=plan(cl,pairs); v=np.empty(len(o)); v[o]=val; a=0; rp=paths(len(sites)); X={S:np.zeros((n,n)) for S,n in rp.dim.items()}
    for S,k,k2,i,j,t in ref: M=np.zeros(t.shape); M[i,j]=v[a:a+len(i)]/t[i,j]; a+=len(i); g,B,_=cl[S,k]; x=g*B@M@cl[S,k2][1].T; X[S]+=x+x.T if k!=k2 else x+x.T-g*(B*np.diag(M))@B.T
    return X
def times(a,b): return [(x*y,(lambda p,f=f,g=g:f(g(p)))) for x,f in a for y,g in b]
def parity(s,f): return [(.5,MOVES[0]),(s*.5,f)]
R1=[(1/3,MOVES[0]),(1/3,MOVES[1]),(1/3,MOVES[2])]; RE=[(2/3,MOVES[0]),(-1/3,MOVES[1]),(-1/3,MOVES[2])]
half_turn=lambda p:(-p[0],-p[1])
def keeps(sites): return next(f for f in MOVES[1:] if {f(p) for p in sites}==set(sites))
STAR=[(g,times(times(r,parity(s,mirror)),parity(t,half_turn))) for g,r,s in ((1,R1,1),(1,R1,-1),(2,RE,1)) for t in (1,-1)]     # classes of region 0: even k, odd k under the half turn
def two(sites,f): m=keeps(sites); return [(1,times(parity(s,m),parity(t,f))) for s in (1,-1) for t in (1,-1)]
def one(sites): m=keeps(sites); return [(1,parity(s,m)) for s in (1,-1)]
# ---------- the proof ----------
def geometry_ok():
    """Exact checks: MOVES and the maps in OVERLAPS are symmetries of the lattice (they keep neighbours), MOVES keep C, every region and its image lie
    in C, and B shares no site with its image under the half turn about c."""
    steps=set(NEIGHBOURS)|{(-a,-b) for a,b in NEIGHBOURS}; C=set(SITES); (X,Y),B=SITES[-1],SITES[:-1]
    def symmetry(f): o=f((0,0)); d=lambda p:(f(p)[0]-o[0],f(p)[1]-o[1]); a,b=d((1,0)),d((0,1)); return {d(p) for p in steps}==steps and all(d((x,y))==(x*a[0]+y*b[0],x*a[1]+y*b[1]) for x,y in SITES)
    return len(C)==len(SITES) and all(symmetry(f) and {f(p) for p in SITES}==C for f in MOVES) and all(symmetry(h) and len(set(R))==len(R) and {*R,*map(h,R)}<=C for R,h in OVERLAPS) and not {(2*X-x,2*Y-y) for x,y in B}&set(B)
def bonds():
    """Neighbour pairs of C with weights that add up to 3 (first neighbours) and 3 J2 (second), moved by the symmetries of C into the regions: per
    region (site, site, weight)."""
    out=[[] for _ in OVERLAPS]
    for J,steps in ((Fraction(1),NEIGHBOURS),(J2,SECOND)):
        B=[(p,(p[0]+a,p[1]+b)) for p in SITES for a,b in steps if (p[0]+a,p[1]+b) in SITES]; done=set()
        for b in B if J else []:
            if frozenset(b) in done: continue
            im=[(f(b[0]),f(b[1])) for f in MOVES]; j,x=next((j,x) for j,(R,_) in enumerate(OVERLAPS) for x in im if set(x)<=set(R)); o={frozenset(y) for y in im}; done|=o; out[j].append((x[0],x[1],3*J*Fraction(len(o),len(B))))
    assert sum(w for o in out for *_,w in o)==3*(1+J2) and 0<=J2<=Fraction(1,4)
    return out
def exponent(bas,X,T):
    """-K/T in the blocks and a bound on the error in norm.  K = average over the symmetries of C of the bonds and of sum_j (X_j on R_j minus X_j on h_j(R_j)):
    for ANY matrices X_j the average of K over all symmetries of the lattice is the Hamiltonian per site."""
    A=[np.zeros((d,d)) for S,g,d,_,_ in bas.blocks]; err=[1e-14]*len(A)
    for (R,h),x,bo in zip(OVERLAPS,X,bonds()):
        rp=paths(len(R)); kept=set(map(h,R))==set(R); Y={}; Z={}; e=0.
        for S,n in rp.dim.items():
            a=(x[S]+x[S].T)/2; H=np.zeros((n,n)); I=np.eye(n)
            for p,q,wt in bo: o=list(range(len(R))); i,j=R.index(p),R.index(q); o[i],o[j]=j,i; H+=float(wt)*(.5*rp.apply(word(o),S,I)-.25*I)
            if kept: w=moved(R,h); b=rp.apply(w,S,rp.apply(w,S,a).T); e=max(e,(gam(10*len(w)+20)*nf(a))/T); a=a-b
            Y[S]=-(a+H)/T; Y[S]=(Y[S]+Y[S].T)/2; Z[S]=x[S]/T; Z[S]=(Z[S]+Z[S].T)/2; e=max(e,(gam(20)*nf(a)+4*gam(400)*n**.5)/T)
        for sites,op in [(R,Y)]+([] if kept else [([h(p) for p in R],Z)]): lift(bas,len(R),*bas.turned(sites),op,A,err)
        err=[z+2*e for z in err]
    return A,err
def eigen(A):
    """A = V' diag(w) V'^T + E, V' orthogonal: w, V, bound on |E|_F, bound on |V-V'|_F."""
    w,V=np.linalg.eigh(A); n=len(w); o=polar_gap(V); Y=V*w; return w,V,nf(A-Y@V.T)+gam(n+4)*nf(Y)*n**.5*1.01+2*u*nf(A)+2.1*o*float(abs(w).max()),o
def partial_trace(bas,E,top,cut):
    """R = tr_c of sum_p U_p V exp(w-top) V^T U_p^T, and a bound on the error in norm (E: list of (w, V, bound on |V-V'|))."""
    R={q:np.zeros((n,n)) for q,n in paths(len(SITES)-1).dim.items()}; ct=bas.R.cut(len(SITES)-1); es={}
    for (S,g,d,L,EU),(w,V,o) in zip(bas.blocks,E):
        x=es.setdefault(S,[0.,0.,0.]); j=int(np.searchsorted(w,top+math.log(cut))); x[2]=max(x[2],cut if j else 0.)
        if j==d: continue
        f=V[:,j:]*np.exp((w[j:]-top)/2); fr=nf(f)
        for U,eu in zip(L,EU):
            Y=np.zeros((len(U),d-j))
            for a in range(0,d,128): Y+=U[:,a:a+128]@f[a:a+128]
            ny=nf(Y); e=eu+o+16*u*fr+gam(130+d//128)*nf(U)*fr*1.01; x[0]+=e*e; x[1]+=gam(d+8)*ny*ny*1.01
            for q,l in ct[S]: y=Y[l]; R[q]+=(S+1)/(q+1)*(y@y.T)
    return {q:(x+x.T)/2 for q,x in R.items()},2.0001*max(2.01*x**.5+x+y+z for x,y,z in es.values())+16*u*max(nf(x) for x in R.values())
def cholesky_ok(A):
    """In-place Cholesky of the symmetric A, ordinary arithmetic only.  True if it runs to completion."""
    n=len(A); nb=96
    for j in range(0,n,nb):
        e=min(n,j+nb)
        if j: A[j:,j:e]-=A[j:,:j]@A[j:e,:j].T
        for k in range(j,e):
            if k>j: A[k:,k]-=A[k:,j:k]@A[k,j:k]
            d=A[k,k]
            if not d>0: return False
            A[k:,k]/=np.sqrt(d)
    return True
def largest(Y):
    """Rigorous upper bound on the largest eigenvalue of the symmetric Y (Cholesky with Rump's error bound)."""
    n=len(Y); x=np.random.default_rng(1).normal(size=n); V=[]; al=[]; be=[0.]
    for k in range(min(n,60)):          # Lanczos: only a guess
        x=x-sum((v*(v@x) for v in V),np.zeros(n)); x=x-sum((v*(v@x) for v in V),np.zeros(n)); b=np.linalg.norm(x)
        if b<1e-12*(1+nf(Y)): break
        be.append(b); x=x/b; V.append(x); x=Y@x; al.append(V[-1]@x)
    m=len(al); t=np.diag(al)+np.diag(be[2:m+1],1)+np.diag(be[2:m+1],-1); guess=float(np.linalg.eigvalsh(t)[-1]); step=1e-7*abs(guess)+1e-300
    while True:
        t=guess+step; M=-Y; i=np.arange(n); M[i,i]+=t; tr=float(np.trace(M)); g=gam(n+4)
        if cholesky_ok(M): return t+(g/(1-g)*tr+4*u*(abs(t)+float(abs(Y[i,i]).max())))*1.01
        step*=4
def certify(bas,A0,err0,T,w,V,cut=1e-15):
    """Rigorous floor from L = V' diag(w) V'^T (w, V: dictionaries over the spins of B)."""
    o={q:polar_gap(V[q]) for q in V}; L={}; el=0.
    for q in V: Y=V[q]*w[q]; L[q]=Y@V[q].T; L[q]=(L[q]+L[q].T)/2; el=max(el,gam(len(Y)+4)*nf(Y)*len(Y)**.5*1.01+2.1*o[q]*float(abs(w[q]).max()))
    A=[a.copy() for a in A0]; err=[e+el for e in err0]; lift(bas,len(SITES)-1,[L_ for *_,L_,_ in bas.blocks],[e for *_,e in bas.blocks],L,A,err); E=[]; delta=0.
    for b,a in enumerate(A): x,W,e,oo=eigen((a+a.T)/2); delta=max(delta,e+err[b]+4*u*nf(a)); E.append((x,W,oo))
    top=max(float(x[-1]) for x,_,_ in E); R,eps=partial_trace(bas,E,top,cut); lam=0.; tops={}
    for q,r in R.items():
        l=w[q]; n=len(l); x=V[q].T@(r@V[q]); e=eps+2.1*o[q]*nf(r)+2*gam(n)*n**.5*nf(V[q])*nf(r)*1.01; d=abs(l[:,None]-l[None])/2; k=np.where(d<1e-4,1-d*d/6,d/np.sinh(np.where(d<1e-4,1.,d)))*np.exp(-(l[:,None]+l[None])/2)
        y=x*k; y=(y+y.T)/2; i=np.arange(n); y[i,i]+=e*np.exp(-l)*(1+1e-12)+1e-11*nf(y); tops[q]=largest(y); lam=max(lam,tops[q])
    v=-T*(math.log(lam)+top+delta); say('floor',v,' error in the exponent %.1e, after it %.1e'%(delta,eps),' largest eigenvalue per spin',{q:round(math.log(x)+top,5) for q,x in tops.items()}); return v-1e-12

# ---------- search for a good L (nothing here is trusted) ----------
def density(bas,A,U,cut):
    """tr_c exp(A) / trace, with its eigenvectors: spin -> (eigenvalues, vectors); and ln trace."""
    dt=A[0].dtype.type; ct=bas.R.cut(len(SITES)-1); E=[np.linalg.eigh((a+a.T)/2) for a in A]; top=max(float(w[-1]) for w,_ in E); z=top+math.log(sum((S+1)*g*np.exp(w.astype(float)-top).sum() for (w,_),(S,g,*_) in zip(E,bas.blocks))); R={q:np.zeros((n,n),dt) for q,n in paths(len(SITES)-1).dim.items()}
    for (w,V),(S,g,d,_,_),us in zip(E,bas.blocks,U):
        j=int(np.searchsorted(w,top+math.log(cut)))
        if j==d: continue
        f=V[:,j:]*np.exp((w[j:].astype(float)-z)/2).astype(dt)
        for x in us:
            Y=x@f
            for q,l in ct[S]: y=Y[l]; R[q]+=dt((S+1)/(q+1))*(y@y.T)
    return {q:np.linalg.eigh(x) for q,x in R.items()},z
def log_of(ev,clip):
    c=clip*max(float(w[-1]) for w,_ in ev.values()); return {q:np.log(np.maximum(w.astype(float),c)) for q,(w,_) in ev.items()}
def shield(bas,A0,start,rounds,polish,clip,m=6,power=.1):
    """L -> ln tr_c exp(-K/T + average of L): single precision with Anderson acceleration, then a few relaxed rounds in double precision."""
    L=None; hist=[]; U=[[x.astype(f32) for x in L_] for *_,L_,_ in bas.blocks]; A32=[a.astype(f32) for a in A0]; A=[a+x for a,x in zip(A32,start)]
    for k in range(rounds):
        ev,z=density(bas,A,U,1e-9); ln=log_of(ev,clip); new={q:(V*ln[q].astype(f32))@V.T for q,(w,V) in ev.items()}
        if L is None: L=new; t=max(float(x[-1]) for x in ln.values()); H={q:V[:,ln[q]>ln[q][0]]*(np.exp((ln[q][ln[q]>ln[q][0]]-t)*power)*(q+1)**.25).astype(f32) for q,(w,V) in ev.items()}; say('round',k+1,'value %.6f'%(-TEMP*z))
        else:
            D={q:new[q]-L[q] for q in L}; vec=np.concatenate([(H[q].T@(D[q]@H[q])).ravel() for q in D]); hist=(hist+[(L,D,vec)])[-m:]; G=np.array([[float(np.dot(a[2],b[2])) for a in hist] for b in hist]); G+=1e-7*np.trace(G)/len(G)*np.eye(len(G)); co=np.linalg.solve(G,np.ones(len(G))); co/=co.sum()
            L={q:sum(f32(x)*(a[q]+b[q]) for x,(a,b,_) in zip(co,hist)) for q in L}; say('round',k+1,'value %.6f'%(-TEMP*z),'change %.1e'%np.linalg.norm(vec))
        A=[a.copy() for a in A32]; lift32(bas,len(SITES)-1,U,L,A)
    del U,hist,new,ev; A=[a.astype(float) for a in A]; U=[L_ for *_,L_,_ in bas.blocks]; EU=[e for *_,e in bas.blocks]; L={q:(x+x.T).astype(float)/2 for q,x in L.items()}
    for om in polish:       # L + om (new L - L): the slow directions need om > 1
        ev,z=density(bas,A,U,1e-13); ln=log_of(ev,clip); gap=0.
        for q,(_,V) in ev.items(): D=(V*ln[q])@V.T-L[q]; gap=max(gap,float(np.linalg.eigvalsh(D.astype(f32))[-1])) if CHECK else 0.; L[q]=L[q]+om*D
        say('double round, value %.6f'%(-TEMP*z),'gap %.5f'%gap,'-> %.6f'%(-TEMP*(z+gap))); A=[a.copy() for a in A0]; lift(bas,len(SITES)-1,U,EU,L,A,[0.]*len(A))
    ev={q:np.linalg.eigh(x) for q,x in L.items()}; return {q:w for q,(w,_) in ev.items()},{q:V for q,(_,V) in ev.items()}
CHECK=False
# ---------- numbers ----------
TEMP=77294/2**20          # any positive number gives a valid floor
STEP_X,BETA_X=0.000225,1.0; STEP_L,BETA_L=0.01,1.0
CLASSES_X=[STAR,two(*OVERLAPS[1])]+[[(1,[(1.,MOVES[0])])]]*2; PAIRS_X=[[(0,1),(2,3),(4,5)],[(0,1),(2,3)],[(0,0)],[(0,0)]]
STARTS=[[(0, 0), (-1, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (0, 1), (-1, -1), (2, -1), (-1, 2), (-2, 1), (1, -2), (1, 1)], [(0, 0), (-1, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-2, 0), (2, -2), (-1, -1), (2, -1), (-2, 1), (1, -2)], [(0, 0), (-1, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (0, 1), (-2, 0), (-1, -1), (-1, 2), (-2, 1), (1, -2)]]
CLASSES_L=[STAR,one(STARTS[1]),one(STARTS[2])]; PAIRS_L=[[(i,j) for i in range(6) for j in range(i,6) if i//2==j//2]]+[[(0,0),(1,1)]]*2
def numbers(s):
    """Whole numbers from text: base 85, then adaptive binary arithmetic coding.  Every number is its size in unary (probabilities by a running mean of the sizes,
    learned from the counts so far), low bits if the sizes are large, and a sign."""
    d=base64.b85decode(s.replace('\n',''))+bytes(8); n=int.from_bytes(d[:4],'big'); code=int.from_bytes(d[4:10],'big'); r=1<<48; at=10; seen={}; e=1<<12; out=[]
    def bit(key=None):
        nonlocal code,r,at
        if key is None: a=r>>1
        else: q=seen.setdefault(key,[2,4]); a=(r>>20)*((q[0]<<20)//q[1])
        b=code>=a
        if b: code-=a; r-=a
        else: r=a
        if key is not None:
            q[0]+=5*(not b); q[1]+=5
            if q[1]>4000: q[0]=(q[0]>>1)+1; q[1]=(q[1]>>1)+2
        while r<1<<32: code=code<<16|int.from_bytes(d[at:at+2],'big'); r<<=16; at+=2
        return b
    for _ in range(n):
        L=e.bit_length(); c=4*L+(e>>L-3&3); k=0
        while bit((c,min(k,24))): k+=1
        for _ in range(max(L-15,0)): k=2*k+bit()
        e+=(k<<6)-(e>>6); out.append(-k if k and bit() else k)
    return np.array(out)
# X_0 to X_3 over T: the operators of the four overlaps
DATA_X=["""
004OE|NsB-+BJ+;Omk?wz5Teep!}boey8v8EBf%JQt=R6^;!Oq0JD}Hm6>NkcfDw(P7qUjPuM~_Z}SKV6=t3edoMB;NQlwfpzD<&dJxV((lk)|u$<Jlg>a}+6U<!+3uS+f`8ywT-Eg3y6#nf5p)iTie}O=AEP;Te3&(q4Sn^Ne#lgfAmW17Deww1=h)I8$VK`0Wu+PK(rp<32=(n2p2Rp;Ty8d_XnnL9V-KSIw6E8K`x-A<04p(?BNEZ1+IDmp-`5Nu|FGDtcy4^@=!W2#tH-q()!RHp^ocz8y0)bKLy^Y0+!j(`A5a{mloYRn4N*!_cyDwk%a9)@KINvg^mw=2*An8T~mNH^WDqq8VE#!0fyW8H4Hd@ICD(Z)-{#lr7VAeUiO9#?Ljht20Ugu&ntLDe_Jg9~i<`c@UMkbb%;iM9n>v!|GXn6_w+`IrYjGK((#3+U7VZ}e~gkP;&aLF&>I6XFZAWr{hYD(Bup$K`|2du>XDy)y06%Z?8!kYM7Sov*8wuI%eN=CN^n(1x!cSD_=94m=qoUH4DG~Hpt>&=Rte_3@vogHO<drEY81Nvp#{|yMlW&mx|VeCZtcly9l*L~t7VmORwaZ{`x3=goeD?`!OXl@Qz{pNOMb_1vEm7qlRM!SLUp3KTsj2kC1AP#*^dwfHyXh=<JQ3sDX^ZV#$Sn%ugSh}FJ48U~x;>=x@9{X;rjdD?Cphe@)s1Cg8REs14m;=9W`ujL%;4|)Q)_F@Zt1q<n!CZ%Or;`;fMumf=_}<&gM>_|z1fPO$ib>$b7{<A9BXLpA`_~_p#|gG>w#K--VHcQ@ZtltWe$4d7?GNr3=3?zm*rkPCnc_%J%RFzgl5S5Lq|c7ep7g7$^Vg6ycEc?=wy|$1%Uu<sO+5zXVVL86he3V>2nZ@%;{fHQ#;s=nULnv*R3`72G}~%Vc@tKh!ji2ZSFP;G+X=JG5phz7z0U3Z^-gT<HtxpxAX>g>YNhTVOftJJvGqa)#u#HJLes)`zH?LOMVr!X>%MM6D*gjx)~bjN6Mg{%gQn$LKEq5fD5N}gb|~$$V4P<|pBH-1;_n)OL%!(n-`pHB#tAF%Pp)(~?c{^T3v-EUh1ET4@{t>6@cT4Y1l<08*Q@VP)H3dcQ!r4DQyFiw(6ge7UBD<ZZnS5UF=Pf0v6BcpGnHNnagi~IoVT312K&h(?%JI~?eG>j=U|91h~r3D4)M!fPiK5CChn}_$92yxn6?b1EJHlMB#e&LF*>j)QGfXmDwMpV^x{aeeTNfG6c|3$cm&cJk_V(Kq!-A-|Eul+r^K4v;v_^7pzNo_w%R>F?>A)(#QAIlXBcNN!GzxH`g7US`tg0mG#UVq3^P_&ktk~B-|GTkjA!5td-@7L5(`BH118fnAK@cOVZ={E5mu`J-d4cnQH}(XHwkRs%7b-H_*yzbC@jEfo5~8h{C2<micxP4NtPCqixHJCdM-2R<-o-{F@t#J7eNbnL<Kwm4v*NOqHoSZNf8_<fy)~QhN-=&(LTK|={EcV+hET5Wz$yi-aIp6<Ox-ZpjS#I5Ldv=1XY;f<ybrbB62-n9ySRHqNoem6SZ>&#j%C8Pmm&Gfq3Vh@W5Wb;V1=SP9lAE{GNdx#P(_YZ<?>k$;|F^F~~vcxA&Vnn^I=vpBqu=Q2~$3HvRoK>nGxv93T_kkC^<xA^^z^6~AV6QfH&+2mW*dGTaiWo#S8zFRP{y7CnLV{X7XYAlg?eHS;17r}=f6hQDcF_X9!nQ{1~xks7SOF9eP-|Bpa(x&89sT{<e`+pwqyf;=m}As%^MXXEZtzW<{_)L2{w^8flqe1CFYVG%^vca`p)i}TY6C0`orY#<+YbQ$HO)C%Pw7Y_=&@n(Ukg8+bRROl|Ho(g`}_=-7GS)b?;dACP5z3=<JHC~Yj(ag$9KVDS4RvHpr3{Phub~f^#zdLKMWR+8^qBE5_-G6{DBdxHd6O*jBVufqg>?QY{_1YCUq^wKEvQGq9?(ErzT!CvfSHQhcYJf`sXJL<0v}PN5!>u#xR0?cY=Kho?zVA3BIgI-}oK=}2VhE>Gv8arsgsC}($hxm+?yYP+AgZhi;1%M~^v9q(-$e>rxuEWj65S6plV>=Njju2n<r~&hBdz0=^7U+ipt-qYQVr5zl^-Ze%rd&`NDy2xr&%dnomc%f3H~w~S;Il!nZNXXOp=vviU`!**Oo3c#)FJhSKNZ|F*jyT<gSt+V$yO7VbAXmS)wx=iA*vJGlC6+?IFtuM1rt|0nX{lX0Abv?7rdYi*;rK>E8<dl0!B`Wl08dw1wfbQGXNB>{cErG{Lzhq_*t?<N(p<%d%K);!|171*!f<45sjXWuGNhC-<;2GGClV;|1Q04jNFHcls^?rgEmjYRM*O?~0Jfoe?nd_%iLrkQ$xAeMOw4MXX1`Atd<7d(taCv0GBGQ1k47Q(2hN=*v}=^4K7PP&3%nbt1to^JMUHp%Fa2zp8X&hAZNwhFgX3Ov&tBQW8ra+A&+rbF2Br4}COgM*K_eYRX5G!O}csp^4{!e~_kdD(_KWJ<$-mIo)sGuPh28MU~kfSiRjrXAX0dm+Yk^vz)qmZ*z1gtkRkDQ>v%T#r3(G;bNA_T|U4iF*K`{(zoLX1CRYZTYTu1oHhia(B#^ic9rAF`Q4#>ua!JA&mLW!Wg}K&MPCiCGhL)-GglLw4egL@Bv)1m!N>$LM;&C#%=WT`b4&FUcJs6_gTF#<wu$+@6!8097V?#~r#Bk_BOLI~Ad0nfG7Ahb%?;J*LV{o{5L%W8NvE-IHc{>P+Uak9TV_bTMYW!AKt^p+lC;S5E?TwA5M<-IcX&l~QzOURIf;N|C0m8Cbn_%}Z&v{Uk1NsEn6)O~6$_4)D{ktnhy+tT7nq!XHb`mRb`uXOvV{KDw;Wkdt$(0pOvh0pr^SGQjs|sc;u}mT*hHqxpX!&J0URW=3@h!hy#9_>K@pK|3pZIN4+~#h)Y{`DoSDr<x5H8Uqc`j!t%_gm2)<_oFB=6PNiDilg(Pj$CAK;Q`_$lB%(#_s`D5uWZ$neYih+j0OW%ej?lx)qLRSgym_N7zgmvU?@W1pHa&(JJ-oINaVTxQI{7Fx%XkBp&oD!*cTyOsf<Gp045ch#OL~{av+K*?gNoQ2m&>r%)h9KbT*m-%LxkIOu6s(wc2kD|f94ken=YF~F3!h$OJ{<4Zx;k|Ct(xxKb~D)Q_vwkq!=_7~OxDFkt^XP0S`oPKtGm1dajrlLo;``>3rz}#QG1EwC`HDKND_S@EJK@cNnF$@W>{bDduxS^1*lysWOr(J<DaF$5W%tn_gBuemZz#$3SO*YRS((}E2t^9Vx_xU)H|?*4^lMvqP0n5u^wNh48`*9KDu~YE}#~hKF#C0hPgm?U)L)#nH;Hc@ED^-{Em@pGz6)R*g0iQ;Cx2kO}R(r@hlUU_oRYQQmD?wrVO|-kAoiegZ6{Zw(H9<1<AT;xZ2%388ovFtmlNgYgrEKb2n5}X_DJ1KKY;^Cp<QfuX!t+FxPj-|D-aZ>k_PUzvv-2Msd}$OeRPEVLkOmg;cN$OEe~ZoUA3Dw|@hJK<eNtm0^_<|EJrar=JAL+PCr}ARW|!0P^6IC;a*e8?}{Exqxyb<#l1&VCOnb)E3QkreCuD`VySUOyC9Ok0H-MO+zqX&29IU(|eMrPzsLpPTUXt2wEZUHDv22pJ5HwXnNo+`{4F?U8M-LPArK!vX=5SaL(388`+%icS(P3-qDncJZRn!TizP@e|(4&D9;Lg8f__8_XUmLjRH*5j7TDs+^#B1o5j1KuA+`;YOz%^p;UaQUN50>+)jflun5)-mmCIMZt~M*PRmQ>?61;~LRFEDRt6KteRiwpxHv<CSslI6cQT`#cnS?!!M+>9&Z~0WafWq%cYz5@2H?|6zZ1>C1YyNw1Mmm34oe0T<Sct1Ln$7+s|=iGPDO_Pfg-qdzU8e_qIXwz#k@#?d)1Z?TeQI+B}xtT^Kx=Wqdr?tov_<B#E&{rK^-r^=MZMS!4MlhTnJKZk?hlrno5l10a>+hZk_AV9dC4?t_Kf&uH5NBxM(`~lH}HKu}_hf
)h{f>{CE06(CAo~cu;835WT?gL!HX3^FM208ocadYP1>l1;SXJ@Lf|e?WU{NrbZwC{QS(!`u!(9Z2=Y9e+MVgb8JW}a*@Kz)Y}ZiZU^td#Oz{Jb_pD}&|mT@jK<it>;(a|-oC#Lozr?Q$yG4$Z04wGO3N~ie~$5OX>BS!S{!u@$bM<c1UM2abL)YOr-mHcP|gw%rXwvXNJB@htMfG<G|=-ho^dum7Rirm6D6P=n`TKexX}u5c&&g8_}{T(Zk|GP<`l7cE?q}IM0F^?gJ+T1E_-bOSyIT_9CtfCca6K4fS3;dtu!*i04=sW)jQJPAnMBLXW#p-MN9xJNGFFRLL+||o@?2jn_>hm?0n}>I?tbN3P8$D1cdtu83El!*(`FE0P}eL0lnVhcFFeb)|0A>PQ|g`w`}`E7t?Nx(yPKC6EZdiRIeJEgS>AwK=NVfIt>{*$$v>(xrbZ*6bchVtl{(taM9x`8AtfGY8B6SUYYpUF_5TaO7_88dw#qMdre8Z{$q-R3{=VDDB3nP0aE+mgW^G|hQT*7&mP44;&;GFol@8(_$>BQZXk&5!X2qv*v|9mp)Ti{KAG)K2BR8?Wrvx5)5RdMAsBJgHtGX(;|*~zEyyaxj9&)q-Mc!M-a2;{)**P?+8a)J^yVS{OMkuAy{+?^6I?2l2#^M`FCQ_pLn#W`&j@1V6JnMS@kmfKasnuU*p1M`Q@1=9B{^b9@%=wBelsH9ibmi89>9A$>othVkX5}Qvo#sGU#?oj98*>^B%IK?8tsoJ5fr%5xg$%?{0v~bZQnIRCf_gv{!!pqZ&_H_AXx9>^7fve19}*f;+AxJ9=#NA9(adQP8rF?_xWank@7)J#b}G|sDd0=Vya1$n};8Bl1>PY3+y2+iOZls!212A7UEy-P>UuE`>$7}CXnAd9mTZ}DtSk6I6be;c&n%7tWgSE3xQ_tRjbtA@FTN1?W16>V43y1vNrMDWT5-k(WOmhoHMWZ0NxMkZ)tnejF*|}TR$kF10u*_Wf!F@-S(72{ZZ#_(MwtxlPLdl^|N*=H&ZZu^7lIyuwlP8P{;eZOI2aJ^H9^q<t(^=VbV%6q#rug)m|~F*}6Ts_ZQRS=S5-zm4qgymk;^j`!ELKUlNk7HjDa!G&ZO>L`sU%+nzu+RZ*71U<byKl_+0XD0#Sdd19xpy9~~77D7+#8<P{>7J1|wNeg?_N#CnqS_*5TxH5=W|16!i5Y3I<BMuqHH9UQvcPfPI7yxNHLJ@qH6i~6zrO-eZ@pEfh72~_w?rY*?VE**ptsXkV<;zgBH$!v7b$*Ixe}k{>1u)NAHMh~px-s(HmzCC8l_KO)ZGbfLs36;_&3<8yrii7eUf52PN{9D|QS<Uv<{H+3=qLn^>58I!*#L~eS`iQBjy;8htyWZnzrxw=4$6-X<RyNAAUX&r`A-8aGM4j!Z1^bFq{rpkP@<9lc^Nn?25Zy8eT7)nkN3RJy~}R9AbnHV5b6a4Ea6f2z)hNbx`5=h>Yz>&s&O*VQSUA~=7t)hg*>7lXT)OycQF!3$cf~M<!f^J1;!@3O^}H>*;yRP^o9&K0;jjAOUh^Hh%AWkxgL<AgiI_oXO0(9BB+{ryBeth6Kkl7Fhk3Eor~8q=ewG9&aaYCK)3y43t0Mx3#Uwei%`kK^19Vo+d!~qmns0o$ry}8bxy&;DUHQrw>{Nv^dBAwT2?2P1A4-8VdOILvxkSR{UYBuB;Ct~iKLj1()oa6!BPP}OhYqewNCAP;byx(fEm7ip|S6v9_0#WF-gWzY3xlj3+9KluVF?e^IfGX&uZ<WCzL^JKF7O?+GgW|ifyEyA2H!me=+z4G}M8XGh!27bP|#oxM8%nh=>dCO0!AmkhyQ%i83SQIK<~%r^5AN?PNdAYOq*FK#xq43Q&zNy&3T;?9r6QxKWk__3g!ESyrY|1v-&;lIC^7nQy%ETl?RT1a16^O<a^uYkEY)^h&J52-K!{*}LFHR#Mk`eL^Wd%R$tsx#vTDJ9E(1O1)v}%M+Mf#sx2_K8^Fu`qB171k-iPUEy_=%I)mps;=hRdzwnkRh_+i|8uVTFc!eJS%M3U<Y9y331wZC^$fFsL!99PRqj!F?tFbDy1~gT{2)uSlgJZOm4#P1Y6iJte<20Dib>Dj7c&1|Mc^b-i^qcPc*qu7BnaMq8T|+lPfetVBtTZ+1{TqUY!Am%)t0JTL_STRXn3RTie%;FBwKltzv;YEsp^H7INQHLf_UYU9=x6tdh{ARNitE~8iKBhdR~My7k_TA9$WF1_WfSEyIGy+)R|hz=h3#r<$}>3MS-My0CqcyfIT;QQf;8*Vz)Mdci#<VZA`6OIp#uS|6PNfqR?~abBF<u=CmZC6xSWIufskap30L<vU{7y5N96|4xQ|kYb~yOL^M48=2F+Vd#Q_kX09)ZQjH8E{B>akqzb9(^ibImh`xh)7x(maMDQeSk{)NA_TI-@5_JgyKp0C6k@^$7PcH-leJ<pw_m>~{)&dm`vL((pG<`cb?(;Di_D{ZSSsSO(F<WuJODu^h11AW}+m(Xg?Ute@jR!Yhnrot#NU7PP|27NB2Ew~+gtWhvhNsW5zRt4H5<I8|gJKhJ;CtT~R&t3V&u%)=vqaOyMRU&aYGk&Pb<A(P4*gK-I(aIbM3V_}IWnc&07VSY`%^Aceb~*^IFxaLCn6_jTWkzp&#?UCHN{DqP#qKk=KmyLm$4s-q)(?a%XqOzhf+m!p}VxalPC43|DG=jW2X;NQB?FvfdTlgq%k9T^gg#-)~xdP-bYf#)IRP}g;Lz@feSVZNUj4d>rAySaDb|AV&h`BSxuQl=AX<<ZFw3Jc}+;agTX|+T;zGe6}J+i%dAk+24@I2Qx5<oK2pfF!5;H@<a<$Ylj<6bqi7=%ZZ-B!^UaerRr_K>N$!i*)c+lyOh3$o@R^l{3UB%q(r(6BS8Q3FS!n4@xJkrd_ogfoNk=5#r>U{*Veb550FHwRmZRpyF(Q{2W)tVe#(D+mJ`J#AdqF9trY!)Nb7qY3(fASPcawUi*H@|y?eu7xj+=lekQSbP+=kT+M^%+EnrRYc&_+vtIf)X@s2JxY0ENA(PkvuMcRk*5VMQ_k^BRTN^3g@qg+iYoz95O8$u)-U`PyCB)Fm<D!?oc2R+PdfisL4vlWcWgyGY2(r6g#nl9+?+^_<jjMC2CJ(LIh(_Tw1Ml+~H{Ey=>nvcUOoMYC$%43fif=O_4B6}&M0df%TOFoCVMl2@6CJ~S5uc$D;fgpTHYc;h)(B6l;roJTKlCTs0a)*7&hOh14Wu_>Bf@+N!n4Vg(_Q}!rD+(ce3gcE~RwYM4S0S+0ub?b9_qa_Iod%8IU(D~B?Tp1(;fmYj)dsn0SQ$)Bv?)=A(jUvLl%|B~)e!p;K=AA3NyejYVMx&-CKCn96^Q7wf_K4?%+tAKMfI6@O@7U-4a&@~45G~+NvtCt%$n;H#Eg&f{h4ep3OfKHfRoTqQWfctpa%o0e6=7{5G+A*bEL{yd%ns+#n%FTb<2h88a!BZw@^e+`{s(<WPezGvQ!}b!2VDgzZ<W@#0s&9mRyU4fUw~oWEUz&?BBY*RbblYbSJOW)d-Tyv41Y~Yai#5p<~=1ybb>ysB$UeWd{T<2{v^0}dE2rNb5Lw_BVLkw5#z<6#zt#MQVKR$SR11aELPXU_Omt{mBJpoRmP^87hRs-hbGNwPp~YgOi=8R&AuI3z+Q4SBppVsJSLT7G4>dzsEeIraI|}<3@h=SPda%<encVbP6(J27bbY>x|w2DikxnjPw+v|TP&g-?U`SAnK`R?J)SP7_}8cRG6Bn1%pv9{Ptf2YQ2xs6nymh*U~&u^`A9tLO0v+a2q7-1oaVS)wJDK__vz{q<Bina(<uUL@0Gh_9Q{3s#Hzk(cixj9?ELd`jX25LR<&k{d5=q_M7vr0l$68ZbkH3z(CJ<&2@tkKsq><s#w@fe5@c38;vJ}x2y`~=7kuzyLq17r<4>xX+O!aJyS_+TDYcNFn_?uy-=$rt<qXB@N%o+P-c9fq=5*mj=6w_eNE8INs6S!ylzljAmQaylc<A+kTs^<D
=!>M}Us3)L4@ceV1$1_qI`x!b*~;*F<C|06;Q#)j>%tG{QLFsj_MI%6s7=h3s}DR73Y7P)>9tMl(8YXlc(o1$sF{i;B;QhlSB`Wg+#=*msyp>}6X6>1;KJ7$I+K;p@tUE^B<$P*si5G2W9J!K9OU|Wd-@2aW8u0Wj?g5ij#7H#B&~kkQ&HyAWW3&vp+t@<pJBKjSAKGcLQ;x~!Z@uf3-l?7`2w)qjTfEUzqyOKAZ7BFyO4ySX5=(9H37dAOfC%CwquVvo^UPaDIx~3_XJw$B}&(CRTkRX_e1nbj88^fXE^y{#1NP*TXT-5NjK2#I$aZXUaPO2ug?Z(_X93hxRYm-=UOiKdT1ee#UGRfC4}jvegDaegj=bWJbe5tP<O;5&6Pnl?j>21HI!0yk-THWc(R|;T(J%}HnIHS(B<`6{VFXoG5ZKaJ1J0DgQLe&S)Nm~e~Iewj*g)C?I<@&hyz+2%|1x57@STaO@FS#vHlfBCs%n}IT~R)3<kh%_q&}_PpA21szWug=V||vE8bB;0Ha=rI<IID{~axAEH$&|QP~}cG1%?>beA12v+Dnx!>%4*amGW*qZ4JdRqr<XVSeXRUnJ>xWG}DGmxq4h%eni9#e4Thzkq4x&=GRB@sgm!+md6F0Sl~-OFh87Cnv{lvg(bMqj>|I9qo2)PiH@a3>>vsb>EHf^cNRQJ(4|I=ax&P;4S59Gwtt*P*WI3ljnl2TvTk$p^N%n81u*;w-E-i>$ZkQxT5X{(EuneIwsYG$`2sv?fAwuScu}{1eKk)?+2dNl(NWH$XJwxZKo{u*wR_S59nUg9FkdVn*#Tx7}@-(RNj!)Uo=XKmlHsnl81|AQx{PX!hqpg>Z~I*Jf*&hs1jhTrX>h?&N?{OIGu1tTw~)F5k3RwzkO-vJ3k`qC{{F_iG<2mA~w6`c{{ny@(7#rpoJW7ErdE2%N;xy;T6{E^+4Mwt{FzDl-~?+m>JD_Ia|`|rBK3?S>0zC)8H=N_2I$fB1cwx1n|xjz9m9G@hKCW?ig3KW*15)Gm>IR6b7d@nPLx$rXM2AyL<79Itf`XlR){B3vUkaXEuJ6N^<3cKB41AegiZOU;3al_4gJ1swI?=Ty_{=H~u_9ct=WJMlXxt+NP4HP0N}XbSe4M51PhoWJ%gwYq8XS%eb%?B}>GyBgah~8o`ThyYVJAENe2qIDB`}M1U54P3CS)A~KD3lO70H2|tg#;+*I|aGOv%<u{<4Fo+h>iKLudsXH5n=x7mQA364wNVsogYMh-#&uW=>x`}DQ{8PIZF9q}jFwfIkX~5oruVwdc4*hR#iKf9KqeT*J{AGSbmvXvs;i1%m9lniIo<k@%%9YS)d)6xY)Xcd&;-{%J00p_PX3lvC)@a8hC2NN%dy@MTylMOlFB`X^CYn*XQmXAd_QQ<qH6ft6^BL20r<q$+f)*T<tZ>eS^N1pSkgB6ZZ9T9~;c06G>)e~GtGR+Pgz$4PzZyDk!?eDBncRKwAHFzGmTyJMgX4y{8uxhBeJ;=k?6Z;0_bO^@>(8`$O`<A4Z+)$9xnfXISf!T};48YT)*eSsP8QfPwEDSR1Sv&!I8&>b%+^Fh8*;8G!fMpE<W%G`Mha?8j))i83K*0qC~ysjvqw&8pZ=$fofL#3BL}5v&fcuM3U1B{U;0}-l6PvG9o+|F6{tTGAO?c&gh+X#zjvw(b$DrZf=s2`$9gNvUfo7Vo*<YdHWG{CCXz&khs)bRFp@ft41D0@Ag%Xephfl=;v$bzC?Pj;?BJ8=W9N8S10I($*pr>^@;Dx9MXSb8TMx!My8?I5$r_qkeBa@~L2x#jBWYsvf<Nm16k>f*B2$Xu2OP8L6drT}DS;RUTq%7mM-zN+CN8-C%5<s;S?ZYdT5P_7{eQ@M3G>Q3lAkJ}Wf=)rTUtuX4CRFL0bWks^yluA=d3jf1YVRGJl;}kdx$Q%Fp;N<=;>CkeBc%Ttib5A|I-pTW}A)r2|HSs@3o4VTTFC5ys9={)rid|8%XO9bjQ;|e&g8Vw1;gRMb}UHR6^kJ2=Odz%vR@)L7f{f^7p2P?b|=s`_jbmwRIklFwxlqO`)gw_#|{DT&NX?n2LpEvs!3RJE<ETF+YPVV54^F1lRTgyF<p6oDFSf8shVL-KI;vsDmAk@-TIY51_O@^tcrurV!c~&mbg{Wu8+=j5P5K4VOZ==zK!DK1jPR>u_+a&qtdy{6uVog6kHebgj8O-;wOiIU=Vp4I=CtM#cyb8{lykuw?v|&4-2VdNB_DpMD<<61s){m$~_+<BqaMLrSLG#!lXonD@7Pn6q$qq^Ie2op)|OiAiz1m0ad<2)c19upQS}ef%Tkwc*%n>}6aLEc4}a@=%b-4KPRSEf)GUY0OdUJJ^XFfr2*vs``Z}VkO?8rxU%$5<mT)w0B3a6T57>nPdP;RXs7t*!$Z5O~t{<VxC5jbqi^Vzfbxl?h^TrTJu6@{HTUg?>TR%U1-@ZrP?O;O0e+xxLK<`@Fy8jDW$c^mBNm6P1U#cmxh?ubRv>*IgJSSX{Ar`VV3j$0vaOXMwCOSLPCDDu@3>32s6)`aGZodsaSVgN1Lnot*d}#cfB2UmIY5x(zR=#Jrl=wm>KtBh0J7=@&)|BTTOC`!fvgqu{g!+1{eUf>l<uN88Q2Mfcs0$;Qgxxhj|cH?<VSBLD?E0x$AC;o=bu9Nav%wvtjj_I<^sse`GZLP|`bzaprXsqDSv$uI0*1D;P^-v|owj#g_ib#*NN=*NN*F1$(!4a!vAgImCXbz2fbtGghCkvVW-6g#zw`AxVUUEOEUFajo6+S++-4#I&6BZ>u1iw-{(fN^rUIeos>mA<@>z!F{XkfJ=krKl0VU=a?u1=6Fqe<0Yj37;(AJZD*QCX~3yxJ%4`>4&PjS+z8XYG*uu$<exajP{arPOR%8<^=oS1VM$@nn?fWk;N-`N8Hs%XJLMOXfsDGD+vrc&Fjihv;Z&y4&-r3Jq?_u-{+euK2WK^EM8dAR1n5xwmhVqJ&Ad)(Cn4Zp1oE>AcO+g`LFeIpV<||pdj9&JCXpPeZ`ZW=-j(2Cph2>dOUO>gKz=R6&&2)Z@8yzF3J}b^URm=gu^;)1{On5JYVHJ)3UD*Nt;!(OB-v0*A;sWROHQ}T8}^Bfn@{amDkFV!XKsHRpzhV#HYcX+s?tY-`o{Kk2B1PY&zQV5CUrP;@+mn84TfnQ%dEumAgaZX&ZI9Yv>gu~_c$CCic4T(f{gZiFE9o+9{>}yv!6rlMjIN2UeA0ufq;WC!T%5r(_$N$U>BMRx3juU`U>6S`35q1KPB;p%7t(nWj*G6Cf8zfskR6MpANMgTAaeLZ)AM3`=^%0rW-hVWk&U=*TX!Q6OQIHCc-l1M^Os|j$zO-N6cz)XSwZcPhiVcL(q1UZ<KfqDqBa$&dieFA?Qq2$5&)kz_Od%Ci(mIQuRaOQpe~*FC_il5Rpt%RGq|iAY^jD&vJm}*cNX_ei}w6gb~@Utsb!PVw-`;z!mdIgt`?r!eIn#{w3F>m!u$%4M>FyJ--&?<mCe%DW*L9FpE|sq}APKl=5Xx{Pbm$X}=?>$`L7`8qD%Fb(2nBMxjUXA&lsp4-}8TNaM4r!XLgb+jxh0MOUXGoeqF(6<{JtKEP3|w64d-re%k2MxV#bEr_$$K(}+zXR8)QkjSPW7!=CVvM*l4^voRb0*n(GDhpXPGfUvRvyom5=r&s`@2~z=|JbAH%FA9`;rL-1NX1BQbVGxcg1NY0uWthy()nQiW7=?igk2m#*j5GkBm{uxhW~`Tt}nX<;S2OwNB6h=*U)W)#?V1(+?r15e;g}$;GRvBu|s>J-?MnM5k&0--(8L+DcTwz6@1X+^xa&muUbVL*H<}Q(o-KqcZ}$AmhqU72(2d>LqH}CaF<KN<@H(75i}3I_nGPYa*A&K%Edx-$id!V=&%|lN!_;=h$)Mnn4}CChqU+fjBpyy<R_M{2+tsA2q&;G8|!gv3@~ln62ic8+2&0<*a_K;0;SUjRN`Iqm~Cfi9whUwD9!;!msEk!nUs@(b50isrhuQi?}K%J4odz2+d2O@&W!g*
^SQ%wE4nJh^wMc`Z<};Rts8)S+2aK({gDdZsIvUqs(j5B$p?cQ%VU4t0o;Hv+jTJH0`GLzRd4Oc6BFX0g>XFZQ_AIW4<|M+U2+jQhYzY8GapXJkRVdk$Q+b*@yqRKXT{ZT-R+ZTa{&I+*sjdnmc-NFOg<?TuPyrzu$}9U3=GsOhHURUJL7tvbvib@1o==R18{2D^2<*!X}aRBV7!T3Am31JfpzLSs1vvjy^{qLykn8$M31t9!I8rzeSWn&5}6|7iSbg`2#<BDib>`+vL$PJ>%mZz)cXbMQ|tRvD$bO-foRm&SPz@#da~;Onkj3aGTz&3^Odfz-6US3JLC6DjT&XhuKNAjjrXuUgHQQAnDyVT2GaFZEBlz_nkKZM&t8<@{#YS?A1HLSlCqc{dq53w&`-I!#Wjr|2VpjU!UP)7?Ro|QDux!O?|Y&zUaZcj+YhD#374r}dpu4xj{)lQ*?8xNu(N@_T}<xHc1IXjCVo5qiA6-=^_}$D*Z5Y*NbGx;#$MAi4AESV#5Ux$yc>YrH3|<y4WOz*kq2~seZC<uPQPGN+D5QTdL5qwn)z3e`%@!dz!;Y<rCtfMWP5ANk&+S6K6#{bsvy5@osIPA9=)9?_cvcPlf-<m5i0RbEoq;tzWao)4b6B<*`IrrcXwgyy$(_U-A*z@TVX_#LPyeWBx-a+v@nVi+yh_DPk%n-h!s0<8k$XzfSy;Wz3AfC10m4-7`t`Zs)ORQsOEP5<O~B?6IY2>Y82gmvX-;irJ(N>C!$LD3Qbl5$*WMwi>E%>QL^2FMP08rES9Wd?qgTE`UE|)>~C#Ls^8FzO`v1;a;vWN4uyRfAkp@>b7&bGPQ|Su;-G#ySAGYtb%FhoWT}>|Rb)gb0ge2HKF<?@BdpN5|JZcM6HgOa8-cj_yA0#`U(yhf9$`Mzo2y{{*b|ZQnCGH%j<tBuh80~2^w(=kM-+CeT>1O#W)0<rfVkiQbX>0clYrVOl^GKYJ(;knGq`R8>A}Z*w>p2-bUEh7^WWYk-%#?p0I57=Tna*}QR!s=)833B7w01EBC(BEOkzEn<76+$6`7@=$`vI;wYA5ay#TvGON0Unf@FS8_NtdD+b`foCdQu_IX10->$v$7<+55B*2iUUG_rd(d?#g-@ci845X_GMIG)+c6K9S#lyFlWgrK44({Glj2o+d{=w!~{0Jga)!VK$gLgcSM8C*O85CnKN@#2?Z`d!X5ow81LCQ#eFN;fF7Io%?OVdk_qSey=T3}2WhEpn4ZWZiDAQe;i4PYO9Hq1Ua_^Zey2mo9#Nk_qp#$Avv1m=@xQt@ESB!$){5ohsP|6M@a~kdOR7lHUik2(Mahg;DZ}LD6Cld#(K+A->>x$^7xvZ9O9F5lvw)Zc<%~5Re-Zw$FhYT>iu4!_r#jIw|8Am|w8zV>=n-oBVxpq@P$moGBMSM40C(oOU|$l_)l$Im_7`dh+cn`ld7Wwy=FmrPKc-62SK@>50yCg-(`5mSX+_w|20{TeqkBU62XTO9v+Z?LSB@d8rIuBSdK6=48H1c+Frzb7uCQh?`fd=EJDi6IT%Y2$fu-nOEV#n0D%kp!S*Ew!jzJPUyhcvWNssRmF%t)o50`$cbhtCLv@p=vj2j-b;PIkU-@mK>+WrD((%QW|qP@#iH0Z!@srz_AmddTLAfaS%dDsfNi|teg<gcNMrp#+1N#-Lx(fIOe^d}kgQ|NmY2icPwRtUOtZYqUOi(3M3Y!u$`D{-mfGTJ>*Vn(Q;mZZOx5X*HpMN|_GUu2tTGyk15dZ4>B06NY5^_p@IS|Aw%u&_zk1^JB1epLWNd1RCTuYZ3nOMgEc@UYP@Q||u2a15G(fhEZfU@zG%;l;HGD25#+GPpuF0uma<B5sW)}>1(MB1gRI+mn*5VqP7q@oJBeUQegfAp@AswE6At?yKngMw2WhOj%ZD;yOT=W?;P@UT==)WMq2<q^nstC)i5r)Q@EWlnBz*!N$z|#^2&`a;z0ZY#*K^g|g6s>1zO8I!JoM02aB<HFUsmIwWnK>IK{{U$rg`LZ~L_h&%Wt$Dyvl2wCH6@HcR*vJR)sk+mA_N*n5|l1KN8OIEvq*z_WpZ|9T}3|_SU(q^Cy<g?@H28)6xo%C2p^8S0=bc@E-0F!i0Hep2D!AoKPG4hiOHzt-K9-V(0dX)e`~ZZE`XrYB5TA4>T>X%uD2?kFhVXy#k}0yNpu^BTYt}e(0-158Nv>*i<-yXaL{ruY%kt&^3cIT<Tq{juFm`ZjV$!S;SD|Ze*4Ma<}fD#36P&!#KJ-e_4~2W6BVoWRSe6+zc^*l#TO3EKHSYP1m_5C;)W8It=w=@on*Dt8B7&DPh4V4KD%U|Ij-w%E+NR<o=;ko2fQqj#xXW`0|XVV>Kie@B*wB}hyKTGpt%@v_s5N$FSO>D<a$B>8JnWffO%ZDo(gg=p*X0araKj&;#{_Nw!JQ>khWfd1!e(M6HlzQ_ti_#bb~fjnQ4^eAsPD$71LTNkVb{$M?&Y?#tr0K7e}cO5XH{DPJNp<R~Br3_qK{B6}MlDO+l0DKT$X9j4mBPg(D0-(a;MfhdrAdFa*hoVr+tcj_qU4_c`frN3qdyFS(<7b4H<iR`Jads8OU(cQDos?CyBQ7LjA+Wr)daboC)C5ofz6^Ip^<ovD8J=Qj{z+Cj=g`pR6Zg#|{t6D-ZDRGtwrm_a)q@@vNa>c}vpJck;4-d#0xyt=omeDUgQR;mGZGMEDxKCh4h(zM8n240O*;U>;28mUIZ@uz@K)$vvh;;AeUxee3RDGixcDP(G#;L`c8F7aP1!o0inEneo%(9(m(#w|uB?r>N?&Vnm6z%JUGhooe4C>u$Tpgl<_`RDo)H!<(amrNZH)oHzANW}w4dckES<-HE??$v!pn~$#==eE!yDGa?yPN%00`i{Fk&M-BY0ua;=)r*o9foAW2^lW<5$0*ob*05uoxA%0vWv%l5nI$_V5a->JzH9b5!)P#2b5xMu9@X@2Q_NP#`j1J@-L1CJjk*>4+fV5fQ$u4u-5zmHa{J({r1Hw>0LrvTkwQX+N-~{9hI#)hWJKD^?rKkgiYvZvVCE!jSf$^9R#Sr%V!d-3IvXz&F2P9EOr(JfZj|NTDPhP1h9pTi?NZ%4a|4eZxT0uCz@zdsKECbh)r2$H=Jl~<d8OS^Rf$tCIctnqU@HZK1Fjp?7XAv{^KMUhZqTfOqt&WGJV?lr(2tZPFBw!F>TqwSI>eiQ!evecw-P#Si(v{)ey|rV$7&Rj!RuY}^tY)DNLK=vN=0b|bmy#BL*k8eG8<ri)<E=(58Lw~bfisCu0S?;BmBU@9)aq0lK8ID&e`JRGUU&;Q}kYDd%}+(p)gVyZ>sg({nziDS{ckXz=_BOX=^pF&GWPI>xlT<*Q-TtzA}VXY36eKHnQ$CG@8293A8NiW17~xP%d>SJ$=j_1EL6t2}~IU?lDc>++M{Ww-`4AF-nxnL9C^NgSN~xX(^<rBwO{C$MWOtG2JJP{u2=F@N9zY#66i_g9Db^ITFX@xNhA0;^9&>RMi|{+n2VNNdFGNavTyPJhhfoX+d<nI}E;0iHF;=K{m6Z<v&-CG^y>ob8-;%{x!V@c2-0?ksq9#@E@kcZa4Pb;d;7#q25*k;4$R(8K-<qSa1MRu~A84HFXT3p071eA*{dbM!IT2O@x&F`u6wuFB8veL!Gt9H0-b^?}UzskU}+a@4RsCfT#!3KicTUwsz6U)Ov@I$Rev5y2@TY9mR3Zr!SSg53!Radhgg5o4ly0f=!&vRJwL8!SE_ssR`Ml#tXwJPY)-~sgvtK6VQB<<pMxX#DF3C&K(!I|MGR<uK%Lv;k)~;|B_Vq0w7E%i&}j2<IP{e(dp!{%d9lrYS|wVwHUzvH{YpygA+(ALZ>GYnH$$F=2@j^oY&Z(B75eX7(In<nv`@lknj;~thLKE!E$MsTtegq+Xug5PU(+gR*Lk#2`}es`kPlK0n-()dgG(7CBt5;^6iJ<fo;_&?e0CR+hTgMaC@wgR^vRIJk6wJi@Y_qc{h5kTg4J1@<UXtPuJn`3%xSwl^`ba48%LScdZo*
xrqBF{*_w3!A8o>w#fr#$h5A~V6^qn(C3H6z|ke-R<Tck|1{NTIE5>)f#VY|R~r>$Fg#cTg41P`0rdN}0n3Qkoz48?WUS1)Y-L>`$lM5Yx3@!JqOS|38;5?&uTPqd^^F~VdX|SCWUerJP-ZPm-D%*4hK72$&Kq*4*6sl&{Mh{i?nPW=Z8XtxTAp_&MC&dA{F}O7JL?Gyh6K}Gg)BhBqjvnXe#Zt@ES>TtcVtEK_@g#_fr%HKV-e~Jub&LR*b_V_rd-vJ^V>BRc6mRHFtz1-OA7Q^_Y{lJp&{9(elyEv4@vZ>>zKjcfz>zn@%SK~$AH$3P1f$s*&@LyxOP3yjm$FTrdW4_@BNctc?8chII{!)%XUb88nZ<s123dG5)Y~BAAak$sy1z^R!`3~TPQ6Df=}|28&`j2_rNi48Jer+EMpvISJYwHA0UOfMOdY~=O9^LdsISW%K_*%?=>ZZi;W%}t1d=zxb0FRmT2ndIdJyu9f#NRO_67(LaGK-9@{iegIs3Z1T`kWc><QxD7tvSGgO1oy%wb&c_QmYjR!xY)mhX(hf(7PGtZ7d>LLW@o{>MEaKkD397yJ{r2w{d=mbGu82(9d>)l4){|Lto<`(7T>gW<kvYzqza!iJCdEN4Q#|-zpB0{n}8j_AQp!$MU7htH1dX?8r)kvMo-bTeLY*OhGanxHkrfFZhgi)`oHd40k!WCL;xhnO^ZuWG+k;_=+9m;G<P>huBYNP@Bqr4YPo~awzG=hnhKB0d91jBspe=YaqTc|7^D}A!u*cuOp1I7ISFM_x*Ao)AYRAIi^q`owD+Id~&vK_-upXk<5R6~2TCt@KqH1*Ct0)jFQWB!n{?j)jx?Bo113Q+sK9vQ`HS4GP!h))-rK~5d5M*zynK+-IlVKuiTY%SS|g_Ej`OvRYFXSWV+ET|KUCm;C3%48hsZZ<)x1tr-D0W;WvytfjL2E8ams-|i0Ok-O=yQT|qqlE;g(2l0dAP#wn8*HYT-D-vgNCsUNSU^TWR)9QOHd=I-lC$FE$zjm%PlVzuaK3Vg&b(&sWG)O2=)m^XwK-568KDarVyOVgqKIk5p<<G#)s&)KEL@bfVbngvw&odG3B-KyuFc^au<W_1p6%x5%=}{_IYHjk!4~(e<x5+|Ro>P_E76Ul4Y|`lQ%H-jrH(cL0v3kQ9myWF*H}29X@@+Ic<RSaq>5%8b!@JR6>GOU#&x}OK!*Or$_r*!IDi$<CI?%IAFl@WI((mRO+5}Oe6Pv{X((Df79ByBZ2jwMPkrBWr-U}1uKK-BVDf-*cM|9htLn<I_7}Z|vwxI6C`AByeUltPusRs7c5{}nI<GLYi+1wDc(uPDe$b8Ec?N|T<b^M3qZhX1rInJ#Rlkb+{mjipJu<j!@Cd`{gWs7*ir*CgIMe>p|GkOPsh>tuYC9QKMe%Zjq%ilOKf0o+PvVqy(>K{18+BD2su5Nd+hVK0RTXmUmi4z?uYh#9bO`p@y|NItmlVdN{Y&N9k+u5<^lOfJwo$*uTu9G(;$=LE@>%k9JYR>^<ND)#B2(w_&jIo6<^?ePv!(Cw&{e=5;r|@@QlkWwJ!QL7QR=W(kC`y;o<e8sP8_(u20gXyXhT0Rvj!DGLloMvGr1A-$q)dh((31m-0%W@?&{ocm|qE;6S{g47t{ctB<wIiB8SVl?(<rwcU-gH>`X<p7gL7OSF~y9^S}82ZMz9<5L@>2iHX&XW}&Bak1pH`{_mvhZ7ahj)IzT8u$-J6^8hT16C7Gtw+O3uz^WLf5)`yHs+RXT(g0P}H@6lZT``rQ#%6xENX}fOgen0#J(st0BOJkmN@k!lx>&YdhdAvY`?r#i2xcgs&9mK)qK`KxtIelnHh&Tf$q9BS`b;*%*yCuT(GWs$ZbjOfHk?3F{Ld7*SzZetoe~`U2xwj9KB0U_V(Sa5q6d2ss*2aLv73nD&4pe(V#rR=L4KZ_9LERTd2$zvvGg2LORS%Aii5y`go6M^d<bh^f&9xjx&2D`ZDHM}+KhX9ZS7YG{hip8ez{*Ju5)ts@Hw?W@~Dk@5^wzLGgi@T-8zz(bku0JK@*J42LYW0tRGx@9bRb4{_`I0P}GInf0^v7_2}(Ye+5hIH^oSGdFlwi$mY)oZu}oL65EZc?hag2a|5_vQ&$NfSxI*@zx9M-qY$3?{18<r`l48E>Mg1(XB3ha6)3tqW27o9O)???IS53Al`#!WzZ6@mnf3})4rHq#V|y#!?92*6KDeHL$?69>f#BjOh3C_V+O}exKAy{Ty?4fetR?Gh0aQzcw~yuK^r(h)MqvJ2>zmnRxpftwA9@XSmZleR$}KJRI}48tXQ=u0u;<qMw)Dzhi(t5WOOem3YGqe5#M=)ZZKJ|RnAzp3L54?1u`qMwSH9W*N{;sTfw7s4*r}=g&@y}-D3o^ftvHub10xhEt_J{=^RBP;SmoL8W^Ag1H^?(8u^H>xos-@JJ2r?m4ZAETNO%|Y5iD86UexhFAI7N+Vo%=@Yy0Di%ANT+U2!QvqY0~@>7x*?1y30oLUdj)sLH+}kV%~=mtX5re?zJCee{VS7-wy4P|n?F(BOK?vFv5VChNFqe))tqx%0Mo?2AZ@X|ENa`(6z3PDR_Ouv|<wrfHu`@4LimR;@9>-cN9;*<<K9Y3b{APV({rb){^-Z-0s~W@ap-atsDpt4-00xVL=(!`%P}2o>f{e-0%pmT$t>870?eVFb=ly)$l}n$&PuHYadYhy(z|z|q<R6SJK%5K$v4BPMKR^%eaQbrbkOAB~A5R1V-baTh>-`}xPTBHhaSpK$lou`;RZiZD!y9$VB#MTw22Va?%7<2s@Y5s@r9$$Zq4o=&Z=7ysX<B2CB1_yqW0QKXrUv3E?}RT`Ks3<+MPW<ahAxr%Agy0d?JI(b#VW-QP?cPPYiqjMgOhWpRHOzs&7h;O%^n%xbhtv!v*^RFox5Anw(Gn;$nNR)W{1>3(%9}=+bO2Rk=Tg3sEnROCwP3XgLdLB$CG_$2}bnNLi8?$(D*zWW67$T|mqQILm>)p{k`TYhq-45%3qn}gu1mu}GO2K_)lf73r(?5?rE0|(ftyPIFJ)<w%oaS83R5D@mw@#lr5Y7He{(~n5LtU%b4)VB}LVbuR!-qYuXq)p4y&XX=8y@$0otqzGX_r_5rV}5xZ_@H;o1HxB4%~%LW2ubwgd5gSw*P4BcEoonx=-O5TD{Hfs6*8y6Ta$6kZ+YV>^RE_jwZ1JN58EY@OAA7M9r+n`NNAa^%&)U+y#)Oy7~aBXDw2wJTjFsq+Do}&zN4rxJPTP7HLK-?4REVL&=(%9+f0mt>5IJsQ7`+4>ZHX<xcTI(fEBiy($F%B?VQ8V<dw*uJD~BJX>H?11792@p`wH#B|DTm{A|aR_+(X%*P(|!%!kuzjH(9ycu&sDRfu@x$`?+!`bthjOzrONC;x#4WW8{J85heu(%DI`U$7d-;>7(hxV=S6J5|2GHG$vM*TUvEs>sJVHdIDcF=U#j-0xO{C7e%e(+al{4c5igQFlJ(HxlnWaBsF1*gbFsMYaGl`kuK`(oP#Mq?kB4I?GD8XG)5NLx?~+8*&d8s46W8b>1i)j?PwfldYb+fg>94X@|Fr~-)mITZfbC@tlLmJ`HOfS`oM-G8hJcfv)BCL{t22I}z?clayZOoRqDzz#;Y&3KcV$`*To&|9mFoY}l_WW5dqM^n;Ac~(y4mQ~1<IeAk3x+leEXK4?SeU2_!>4oN@JLVX;4?<9x<xh*4JH&GP`OpPFKi4M0j+`cx1Wal~ybGKi`ObH<UO6+mIH`jGT>il=b;lP#V#_WZ2@IU6d3U|A#Kmu{r^RoznZfmb)Tu?&7qgB7i}@xM&_K7^`|TqqOItsPjMkUl8`jnI_IMpi)vv-?{>$5s(q+ivG1bdczGVk6D0PG9E1^OO%v=(dCI_+SkSc;}0nb!x`B?Kvg9zf;_Xbrhdj`;<zC_Q0_6X`{w}C!XC-3wc&lTK?$<S<B#hz_Zc3+~y{biK=hKH;oP=3jPaP09k%L2fD4`G!dP%H`Dwl3p~6M!$?%(fId4cTf6GN$jr)8(TO
BhrK<knZ$a2W7r3Ubhp67h;wMEl{QX;3f_-G;+NekpHbx2gUm<TT{Kc;@%mg2Uy4c+W^W~+3#wu>Mk0`e;F!Evhob$^*QWip@y$NC*rUjblvKXa<f`sU8?KHu;R{<0&ajG^uu+TfEbZd30aRNKsO;=SG2fv>~xo}7nO(uRZ+JnT4QmxrWLyD?fW#UO;<ip43qu&c~WQhbdg!JY46`d#*$ODd@Nkzp!SArtUDje#RH1c6*)!s%VN_wq}VQ&(am2AZ5?Z^AJ@)=a?gKVhC&@N7Ff8kU*#Lc2_lM8>i?E_V`lxdbZkJEU@a=%FV6Bx%Z{Lp+sj){#wJkw!}`GL6n+9yKqnqo{}Zw81gl4mFhCJZ7J4qkt>CAPvS}5zIHq{0nRI9heBpky!HzaNahqYJl6e_b2MOze<*wZAm}=Bx6^Fz@SF@KXb|__d6yF~9yP-s(uZXEe`KvaqlxX6%Ef45{rtUY*gGCUFw5n;Gol(z5c`O**9a^iL!;#0=C-Tz-BwKmAW_n3L`y;`zFEQa-?N#mF_-j|a1X;&K3+$HQQuE{jY36v!<ORxAidJR!t3FYT8T-&cH_496W&Ds`LkBsL1T4%kmYjdG46oJY9t4`c=w!1Fdtu6<%d#zO-MpM<kyN;_L(T-iX|=bdUoFoUNGX5m_a-YQK)M|2c+B?QLwyjOv)fX-)$%w1W3}bz1&PnO#`PX^tZO;k#kX#8mDP0%ZEX6?6pYk^!&KL#Sjir~WTDWK-gszYh<h-jYL(XMos#$q8+|Z~b{wF%Uk*0biKcVfaCoY3t`VEZ?FqPbiNRe;68AeiJxHvyJaw{W^zVk1eBO&ubGR3vm_L5=4rfl>zSDg6i)j)lOnJRI=dj!~UxdS4uz*#zW&ELFoOYri@WutBpxE|e#ePKwjUBzHry0~bcFvy=j!S^g3{VO=t~!&SzU@YR74-EB9?+uKwTsEx7fs&R6HX*l5`@LIBAV@|yvOu$okx(1%xEa_Qz!6)iF&WVg7{2+6GI}rwL2}=VS(ZI2mwqpY33y%znnlwXb1WACNQYMhAmENQntAShCTPdl-_*<CO<!BF60aev(T=%&Azx;bXcM-NS)947&RfU6UczC41hp>os`eiQ?(O!qe~Xh+3OHa3uwD)MCcM5JB%N!(j*Tbt0AQDjRoR|<B~?fej}j*(E^_kzXz*pp7}{&N9X|ps9c><L+?S~^-l%PRGH~l#_<}GCZw8L1in48Lr(6ksaM7bk3s?Z%S-CKx0ot%YoH+Hy=v<`<J|c<cwX!hZ!$H4eaK>VGn^X^y#BL$v)|O;a%IAIdY69$-BW=EZn_uc`X-7$pD9L|w`_J9NqrB0A%AroQ&y&7exx&O1SadC)K{>j&xQ@re5Fj5aCNe>vA_+QS92ENT?U86Pocu82)8LaJMaT#?i;U>q$hMF&85MhA_WNkU2u-5(KG2&o2rjw?eCD89KZ{UkK>2ZYBeVFs7xcV26(}hQ<~`J$WF|)1{!2xBHpb&C8=(CrQ#THu@^0lP%H0x|IANaSL9bnX;&`bX8drq8QT_ZXBiaPyZ0}9_A<5m^g0MXo`FvwdS(HNni833vWeJ6IOMF|&Znu^YNq&D{RaC0s_|1+_d-m$9dGVT%Gmi?&8G*}2(UFr&0+x}EgMGOV`N1_!Dl*$_Q!`x^yO@&V!^O_AsKA>s#AbCt(GUW2&}jNTF!F1(v!EkJ$k(3w&i9wLi3UU+1Ft!-=7KOCJAN4t{JEp%uT^`ay&_)8rL`1tHN9Bu62@ZeDAAs^TfGc!qDb6*jspq$`RSMTA96y4#4SOZ9KsU(K0Te^DL;8fuaylLFRdIFTW1~ZrIe|MVahIYqoY~^n|3UsS2~NdVxdxM=9}ZS*`lv$5B3))7z#y?mm68;>Kqx19xy67P0NZ3+=idu^6O+S0D2v=HTMWlwu0{&-yAeKM_7!!<ZgTr8DBl!v?mu=IUQ4lSxwxb2swM_zpFGrnMRCfdN<FnVzsz+pS4A%yyrjRrx=;D&`4^qAxtDL3R@@G^WvEI@Oa6dlyrRgaU#sy-_9bY4YZ75<l!wg2j?i0GdMGw&<%6O6*XJtNM^{R&PHW{*sV(3S@jR8>%iKL=d0tleTsDT5SNzBXd6Dr5c+E&W^MS6eT!?Xjl1PWNDk$spKXIAQ3wDS|9x47K~-8_N)xt&eS1d{@9JE3&i~}UDq}T;}vqq%P(jk=DB6Yecsk(76bb+5wF2w9Bd~w#8Tc;bC5<lq^AoqW(c^RrPzc`+bqlnY~ynMPDz3JLv7?aZtmb&qc!9;Yd3ZI*$R=ZTCFXjiDZL={M|QmEN9}A3-{z;XvGr>7e^wYT4lN;`&CL-Zta&iNLBX=9OR7>PDvg{ZTZ1{rSy?-p5zj<MBWcRg<tTdQr$2m;USPD86XYw3|1Y?DjZVkeBD8fos_xdZn@g4Xmq9$7PSJa%7h+U?r~g-HKnk(;&Son>DXhefN-4*=7UUa5z<JfTJ$`;7@;j<O(EfgY2~?N0=0{PQ9AxnonY7ijw~^?3!S+9yN*GD4}A_*$$(}hVyk=b$9U8_Vx5G(2*YCXHQjbYn$nw4$`u4L|FU4<Z5tdD!Umj|Nc>sTpF6I66t6jq=<A5?ETcFf@h%m&ID`|-l7f2hU7!%mre^d-0rPW#WvckDr*rXUk$u5Jk99)yna@B>`ETD3)BVSR&~I0{Mp2r1#`WN>LHjz<rndKIas+D$8c*xP$uidLOX*lK6+JLRJ-yPvi^os)a(F|y!N2yzz$eJO^1KOXPL4EW2lR%1Fpx@-m^9hIhMVNuHV9z^>EC1{YFheSW}M1-;!d8!30SJDF2FmM+D-TtxsYFjF_U7*raEw9q4F<M4WNF>CimO<me&jzy}7hh;bRBm;E{?nk9sjD8~2y>Pgflp|B&GmbE9YZ#@L3$LFA&+q_nkC@e~xZx4N{&Q9WoVZXPC)jo-tAouEfSS)VwfJrmfKp3pXQYHQDGk0c=_B?N@XF><Q$N|#YCUVNvwrGaS~MQ5*>kA4>CAUAP9(`F1XWNbuBoux<kK0!drJvblI(rcNDk9BlMWmr^<bXBggHj1vi^KKgkL{HG`hPDN~qi}rG_S@!u?)LnTj~uFtfp-Zh4OLuAE^j=Sot-rcEq&B-yarrhMumuV3aJDIS#o0|aIB>%`(wtoXJx_|SuV}Dsyof0p4eAjQvipkEVUi$7GMoU5u%rq?av{CiHv#v=O#t4N}{k34e5E15lro>_3C0s-VIcdjwS184nnHpe)*C@wnHRYh6&`olE1TT+fCyLt{a$P<i!oWS-I_dS^b7hCVR{drK6~4kWapL$NqbYXcX3LW4)9$)B+oAk979Hs8)QQ?&o4%CLe%k<;2M-UTzmLO+Ldo5@x%)*cqnp4}wN%wK9VSdH3ARuI?>9F^;gDWZ+^J<2I6XM7t@j!E{`;C3YuF58~y#g94KNYrx3f;zIQv+cafsZB^OP6fs3ChGY(VX~9bn_Fow17Y|hC(8}oRl-NP5w~shd+&uF2M|;1Sn!u_HNukNRjrppCT3t2Vt=Ha5Io5NJ_35q<)v}wd4IeO!ssoqyD0$bM|GCsOs^ZcV!7Ol$$v4KoG+>W#l^%c(#u>#>FYp++8E#~I9$i{0=OGDd^KsE^_Obn(HU@AHt8Ds(DYLCNLds-NU3a%_TMM7UmD;J#SQ_a1qmYX<UHFi>RY3jq;2^_5&%_)X1##xwa3+{<)s~gF<Jt9kpxQeDs=78^KH_K?WSkMMw{TQ)NTI3_K%xSnfm{C(pk?pY*VI-oQf4*=vd3zjhjd*oLk5xBmt+^3Uj7?MhiduCA9CqQh2g1pDMerm_`D@LbS)zv0(65xEI69g=@k<{5=64duvjhbRKe<a2*^g#YVMh=9}>0wvDOajkv#I}07^2fl_wd%RNj{b!-V{v3U^&W&xhSaO@$MPRVuAOR8A}amyGDAdU9mm5Zr1X(uLluKfPp|phuL*<3p+fC{<Ds)#mZIa3cU$!Pdyl3Xghu8_0!cSVBf@tVJhj52wY-+=Pf<x(OPlxh}{zim_YNR@_VqcOayy2bC?`zmqme(wyN*g`4k8
3YU#^Adx;a(&6EaI%PVTQ4s%-4MDYX_|Vq*4SmN_WjC#Sj^+}QemMJ2M#(nBDv%Csx&y@N|FXDJA@B#CO@B^fI&n7nrdELfLv`{fiQ~@leEvJ`)3(vQ$Da$d+o{NAAr4&Xtg>Qrcw_7n!(>EwfY0_!cW*9hK2ZZvO21@S1RkIno;|qXmzL_{MQ(t*1g{63FM=iOI~M(~5js2wt$qz*qpC#ZFZSID)B24EDSfYZs~_vyIbL-JZ(~%nYmWtx(y)}a8#?M8XGpuV<9VS|N~hi5%fetQCv92}O5>1X*%h|mfBe`R`Zuu|OO{$zc^K+1bkc>XVAX_4E_cmP-*V&<)a-sqT!B!$f_N^kk(*aV*4xZ+8>&_{BL@5+Rp(PEhhW4Z)r|L>v7AAvsrqJ95po?c&{%7w#U*jZ%`TZ?WzscTxOTTq!k<_EhS=$qT`EF=3|w#bITBrnv|S(%Y`h`oJ{SJ`>(A27(RX@v!mW4PQhRg&&`C76kIHF<1^Rp@JOX>dgxRu=o@k)t)_6ZsWwK%zQc4Yh<POy@+et-W1Ihnvr^_7^OovrZ=>3`p=yTYkDLFsTt&#j1Br4^?+2fu%{CS!5)XrA>R!VcHC|=TJX8K{yODZ6tGgE<DZ~yLDS6}kGIKn|B5Mn_wAJd1!b=`l&+f4hcnErS#&1aO#7<e5Z)((5;g$INyRs;<ageR=ZfU`otIzC%0Kxo2daf)$kDYzf-*V}}ktq%_h9_QQrfG()3v<Lg_kW=e-Pl*RH{Aek%wIucB@_pc)>=TYXW3bGizW1%4exFfX$uls_M7YmS*b61EK41I#$b->3#y&JAU+b`(1zof}20RE|LI66;@;>Pk!gR|Xj6q_;nvHvP#_jL-x?R*}hc9_59j2S4`o~xf*-;&@o?=!kzPGw0Ry8NRG0vHL{_q1@4modX_ON!1n^L%ShHGTO&ZaegnY_jT1(b~<rJxO7dHD^4^kGLF%(_KaX+*7OjX@p%d3e2TQ8uH%yZ>ElhkI~XXD9Vgd(&75V@=Wx^9=Gutlu+fkhaC}SlV;8aA%&2Gf(I74gCE_<A?Sz1QtJ^>=?DMtuZ`v7xG=4t1#Bz_b4DIp8%I9K%1FBg{FU>Et{LZ*^6Tz&_}~#6O4XY8)nqNMRMZwWOV*m!LI{sDFX7pA9T0c+Es7F%_K#o`yBnb%GyV3Xo=_r|8G3S9SMc!W*obbbv}1L{?8ls`h9qY%w)zrHp>&ITMm27|9c7&Dg2@l?>D*+FS5U~m6h#39AHG_zevnJg8^CU%jIy}=6)1+5SVB=&wuC>ysedm<Q3$F0zmWJzBm3BXwn*Y6@*HxG4YECi<i+0j+P|8LTLmY0yIjFmZymDFK@VA_!Dr@+m&+rlM_b_vJA~9atFk?`Q5(Ai^*&hh+{inraEHs<DPyoLp=}xh&YNdxu%8Kmp-(<8!v6(B~=QP$w;y{qOd3iR;O9N0}QWw;fcx5vNQ4%Hw>~utG6b^o3CvYs8{U7MSRE)GfeG%mye+^WI%u${Gj1>EDCC|)Bl6!b;Iiev|)@+zO-?UTv=_+6=xRdx5*wHKLvViPmI&q-omyCM4x>(^$I0;XhL|HyvUmKFFWwsH5ZiF8`9=g;jm44R;76V;#i4%3kud>N>4|vSn!ABf$oS+*VXHfha$sGpn=zwZ7i>CU0o;oK&wV%=;Eh6pnd}4igTTJTY?b(MqX^}KoB$CrGTum1g-fsay|TNonrO{y$XN1fsN5>cqmDSmI7>s2xi1dr?d|{se^V%4I>GQ6i3UwB+KGU?h0d)&=TvHGJ5x@dP=Nx65?{GH*Q$`=&Oj)aHsPh4Wd{QPv{H^a16D(cAZPasJA&4Y-eu{+k--UNQc=T`tpZ=GuXJs%0!CmmJs$+7npiF72SKRONPT=KincR@7+~yfOx`Kv!*bN6D2@fKw(#*z@j)6qTu^}M?55rZFZKkz%DnRZEK~+-DHgk>8P<eXsKL}Aw`^v5Sn{YLJJH#wiBQb1=H2sjyYMi>6vQMjz0$NRwG8s1oo+~Rz3#~7S#D_x0x<6dnQ!}1TWl4Oc>em9(TVmU1Q5U*?)nJRjXny%d@e*a51dpA~5RVAo5En$L7<n=@+}6nU(%?Y2#fSNDT@<WR05JZP}p0Th(8&eo-sA8?(A?LrHoD{OPEQIW*4~;I3>am^re<S^X2&pM9}Pu~&hYvYj5wZTF)-r|pRdEj9SBRjm7L<Hs-0i@Wd2$W^a)n+7EiGd-%l7merz16cU963CcwGV5vFlq7>r^3rW<GtS|PI}QFdMZYU$ZkKg93dJ_(?t@W}K{S=b9E|0-Hw@U7x*Yc=c4II!K)C_=InI@^v|-QV-?*ylS8`3BJP|XZOqA7$7Tdva5X<C!#Ne!A3puOqH)998h|bJ{OMrI*(c^dSMYVL$nWnQ;X3bP<PDnPK-)QdqvI#4+uH3o^`9uij3T3AQF%Tr#WB71V34|GHf}ldOWxks+Zjw1QmZVI3tR_cI7Xt)VD;kCLcp;M15lzs7iKLRmJ)sOe8T>kgDajK_V+c#`653mFL-IS<bEySRFgGjmsIld_IWm}VHNp-9vy!(+;%;}}7#Yt>gxvz^+@86A<kZ0GxMAG9krq#ve-KO6=D7y4n8UyFtMXEFPWL?Xr}z}tI68=7-#%6evq4&`DVALU$t|9#LX7>FJ~C3P#MhD_AzE>bP~fYqld8L*WTeaWoOE;%Pz}##505*<oPJ&Yf(N?XamfpBXxx7qFGa?}mF>0si?zFdM0}K@q)0^xR=eXl9;A5<Xzug*2kUVUWNZtQ!kv+Tg}NTH%dphIUn%ONZa@<+myYJtm!~X<zSZOQL#U?^pyskILJ<^zijruS6W@S2Hq9BZTEWV$>*IiHNI%5=Wdx(`5%aEexTFF4UIEJEBT7YA-vs@x?rr=I1Dx#-!)HpPd_*^bXxxku*{ds>8a&<pHmIM5G5ddnqU1?o0j5?JKoXAk%Q7<gF!aSbyX!$`+EB6q-jjbKVag*MK9NVV5}ga@=PAMM@n*LW1I~GbJBsI|#<d4-^`<4k&M?C)i%avGVENeO9!VMjt7?3U3~aR%JAzQZhr12lIlIY|ZBpvJ2=s$yh-|sH8mPW;gcntuEqX_~#R<xj8c}r_RX(<<EQ&8sc<kN9moyr^@xkEI9%U-|{w0lCx#9`wji~J{DIam;d<s^!!QQ#@*V&JSaeiR|?p(b+%R=+9IjgkEuj2~UPtB2^S{Y%A4Z~rnhBO37Q!SWo^St(HUYqq>Y?*+=NL3PEQr|?)_ku7HPGB>b;?DXgQ1SQ}y<?qNMvc;`PMA{&n=bUf^4Q%YH^-haHsPV^s+2^+HCdy`89(3v?13VCd6V^tkxd85>nY8;_hQt8*WFN`y(q&bC8ZpHX#X%B+#TW>kLlk7369nN7A?fG&T8dn)njEl-MC0r{$-HEWFG~KRAa$JH)88OZ8w=V4uG<1oI7^LjO@V@4=wfaGCt3(Gm=GVbl_Anx%m9LW#BGcH1!*)UF;ZWmT}ct*RFFj2csMs7y*s9y3xq@h#4|_cC^kXr1(~uTe)-6E83C<Nhb7knb#I2hgT|zY54tV1prRfvP=""",
"""
003nk|NsB-i~U-SIp+S~lh}cK=26#Tfi71XY;w{{`@Ygo&|mi22W84OLLomj>>+n}b!xwGzl9^5$&7K+(;O^6LHB-kijJY%W7BD_AXq>cAoT{$zDfqCWFuNeJHx$!drI0bZoWxa@6S4*>#&zZIF#eBeW4d<1U*5|#;MYREhep!2bEKG2#1BTgl&*BH@T@n6UTXR`p}_ubIPl%^<HJUfS!oAdlrhU5CnI+#sr%$A@uNgN5;CGMHcA4XotP(IX~&83cvaoOhTLvAY{z^D?R~0{GlrQbuV)C76x%bf=;2mxj?ZCf7zh@W2^7MduC3pqgc-P%}?3Ra{Ze3NwlDt=S+QkPH?9immaza^PnBezvrlf#-<B)o5D6Dq;?GrV?8v{ou`n7u^$@|U#3Ggr#Ql;MX=Lj((%DLas7QfkU*RZzQyf}6`f{bHuO%ayo5%t)Z*;~k2ma7u*mW!KJZCj#L2pAkjk$kAI-^UfqORkKsVh~nGEVUZ93<EA5g<?Py10sS7viIwXg1L@5A2Y7mY)syWv^L|HFwOD+wblr)DHccaN<9>6A5KTK_YJskNM9*G0AMX;7zcQEP-^(I!x80%<)82Nk@bOV)q|t)Ys>)z=?j5{>2T@`aDlN9g<g4>ws-b2C}!Y~jvlRFq$O;z5P}$V!?XUE#{8K7;hs7TzQOJJU9eU3+Yr3m#NHSiDhWuY)~5g2N1rqTC>Z#?rKww&%}40?aMlhC?4M=S5HO(SUP-e~y8kHPL{5mtvbuj}!sM{zyat6MiIq>Z3*fC+uL$0;b>q%uB)p0)~thssI~`C>&Oga;;{oN8`Cd(>3iCnB`RA`T2K7h{?>${l9ebWxR~K8&Qqum0Av=<ceA&=e4g3d-oP1cI@+yXYE}#XA0~NSpvnLNn>wEUHvG2@@}LfW5ZqnAD_}DE1NZW->YU&LNzT#ySn(250X>|pUOr@B#Ly&$iqC!a8vGa2<TTix-Ip6n=Dj9lmOzb?Z6pme5&@t8dQifADL;LGQZdd02AzuF|h0kzked&SUvRn?=?JNCB<%9SDUeaV}`SBd4*e-Os$GB{Hf9vYwTMp_OrHmQqQadjE)w3*ecPE9NYFZgVmQQDr>6v75wNoDvFp}qw-xmEru8^u?e5U?->T4T~qq)fv^0;Z4u*f&<~)YwZGD-5C_J_Q;^s-m9<;G!Gh&?wN(FuTw?FQB)XKPgOZrFo%Mu9`uSHYtf2A$DWxfI+=wQVujhv(0rJ$u#GLypj{9`F-+8j$Vd09|Ejy$>4Hc|xZ1e-=L-Aze57Tx<wWk$tgdRarT|CXlQYizm`#7iN4pt<sqOQUf=(U)GHkhd|!!+<kkP(un=q@e*72D4L#!sY~a!4DH7QG5r49k3cQA#mRY;NDjG)e4j;?!bNLM;SK>?Rgptm)Bs`59c%F1K)|o&>e7J;ga7qqk{&d3$m1xu%7HwdF#!(LeZU@gy+GD=0qPjX<{^Sw^Mc4y1d|YW90d%hu&QyInW&ml!L1Z}_(lpQo2c+m_xZZ8URh$4TPD5?mkxCEkL8fFevKzrkyqOzx@khwu|@q-xf)mgVqsbKZ&7jbUU9@8bu{@Qgsf`&e4_HX<4#2^`CDi);&>M$mBlQ7lz3>is;md|ix<nuRy=`8?x{?2yx-ka90d))59uKf6rhA2zdHFrRK!JMlS77H)GEzLQNsnF}3j5Tv5qfoBfx!OIzKy~gn3?f^TkX!o5=#a6l$h6Z3<?)P1L{!<WkiQNbim@#xgf>k2bb#=-z&#Zzxu7Lx}0NH^>DOvr)Z>)fb%S}Y5pJtof>I2q-d~`s8jQ<)(7G>X;z#sf%01gV6b0OyRFX6+NgaKx31;Jzm7NKhliSBy!OX1CbnL^WbX3~h=R;}<mk=znLt#IfM&NgE{)voI%3o?GoRG6Q>qReW6+(uH1L0n}FkvKb4wanhoku>KI``YVG8_~KBMt=7~Cv2JK8b?<orcFh7ibbELi72Ij7(s!SPnxlvT1uq@ew7Uz0#{lhe-=e{)Jk!HP3Nap?zeoAM&*rSd+YG{yWuAYKfsRdAxu5!z~O%IQPCx|o?yK+0)gMl5WcS0*@ev$j5q@wd{c!@q3{LoO-at*f@NIfZsHT4#gdDjl(}{pS~fl?S!;~_`)4Gkd`<c4oklHMnEnAu$SED<IsY!KK;TUd2F$i9@#<EDDRQ`70x8F18anJq)_YqTV6aX3?<kcIsW^n*18W!At%nz`ox7{`&Ku4K(g#I>;JVnFmK^&Z?;9`Nd!lcX{HuW#U&kaMG$zy`r?6U+ZAgFkr9-=>p&f-mP0K$WBPB0EbowXN+-)fN;&A4E0H0%HP78wPa%Ao!8#kBKD%$?a$GL>e`yV%#D~JxR2yyJMxIr-P?99syxUH9gm92)AoC}TP67ui^d@1_0sg*oh$98;{7|f1s3`6Z1-{-dDTvtSRKA{r?J4e_V>p?!%qd%_(VuRG&FR6iX<6fviqyfXx%(fI>zG3pWk%!_{Vm}|XPvf}scGzx7{3x~<*M7J2*+EdG#Zy+bqpr?}{l+Mp8EWN`1nkl~TgASYTEU<VMw)py)->f^{VLORl03RcN2!KHV-U>%zYHFP0jEYfRei}27hBB9mhasy_QwY15D-=e#O!5IO>B4k^Z|q_pxC%4_?mwi$S2KRDy|350ZPvUU_beYo?IzBT4!fFZMI4%Ik7!1E-35YIOrGu10ol~VHQHJT`VsirOk6nm*2}f%0_%vyc49{ZRB#6&S8}tNcyq(yzd;A$h5o6<xwW_Z5n-+4geQu<i@%o{rs2%mXUz3at=Pq`7LJ+22WAqpMv^2c*|GU&}qR1)yuay`oV`mI(MzjXXMeQ@M7~_(Wkvr!<&%~?c6KDJkkQL4~3=#oHv=hYt}`Vl99_HcEQn#@zYRc(K}XFv3{2e7qzpRRHn`o>;rpy8vX1N0>07b!@NcXB1v(rx(?w;JL4ZTpZ9VgV8h=fQ23)(3={P#S4USRGxi_hhGlfdu!i*iwMNsllz>Ko^VtKdUDn{4-9{P;k8?RenNI1+C=Ya&j;9i=I})#(;w2==BuI=W__v3ZTywR^p->ZqYAU*;&tz>B@M*NWFzd*}EuH77$vbHeQY)YuO=~2(v*=MyCp3O@qIPSBM(ffK-NOA_moVxZNhAIHdWe2=Edq0CyFIOMm|8v_4;Pom$s5nu<*lygnJmA1_%+4b-r4x-f&4m`I`=3s#T=viLKs__3_;YC=e)GVUVwI9<}z~4vp?Qv#f0PvtQo&q{yvmd7Vn<E{xPiB1o1XcHUQ7o=<dXP?L}~GPzYupnIhKloqEPbnBC&aKm7oPv)(KBac()9SjUzglrP*Lq2ocKuZcJ^UZ&eHr~d^u2vf(N*8LRG@L>ObwYo;=ydn>xl_we6LDf1@iYtw|I|wGMaY)Mf1V<Q+j2MmLsPXDdxKy+Eef6?hYdYk)2veKq8}OD+6o7x}7>G?tJHkC1UW|gJZRt%}DTVuau-`MJxX@g^rlp0S`IJd~1k&2@UnWA?(Fo??dPg8}XA@kiqMH^tvHTJv0oaNv0hYT{Lp0uZYs6V|1%a|=c{Cfa=gA!BMZLhN6pf{`9Qt$bB{y<{VgUQBSWvg!O7`m!@G|Wcp3dCjle@Qud9(%7ibW04VMmG`xZ(g*g4;g_7v{GFoDESTT4B52%y`5>U^v>_bVVLP>dk;;b9w5vus7g8f88#N!eQO{g=5wo%%c3EKj*{}TXllzDF4qvP9qWmXvrR=OFC=ZoIVc1TJO`)iLQwIz4gw=AJMofo*mazG-5gcdiJYAR)-0fx|dCefF)O9DWGrBWjcnfwxbb=9Mg;I*zU78!Oa$+{7>Mp3w>8jI-*mX@u$qg6*PtvdHBR@rx6XYHEQCOAoVG#6RXBUav)<=^X>L7#X<u_<mZBaG(ZnIdh@bF2J<_HUE5Tz_q>YQ2hfa0(;4w4A4ih%-*P1}T4$BmSLg)Uf*>UZHsL9s1EK>`8nK&XMnZ_E*<o$Vp;Pf6{^uUkpC5E@RfA!WgC*?DK6O3=oq;~A!%ev_2r@wh<f@>6x9r=lfRs078I6XW2BHk7gf<x=ILBLl
&{krIOS82{rB0H0zw&Ef=a}ZRp~3Vud1a+(l*|iVGlwRfPkeO2M{z=^I<JdZs|O)#KssYCWl<q@O(Pb&Kj5e^_i~k>KDu}-Km7)QJU9$2**Qr>mE;3I|MN+KdFSJPOszfHY8s7xrPr`W@Nr{np>)JK3NcOZ?@M~F^HwX>!sC{DVa!X`{qh}HsvgpzB_YP0t0mX_g2&Z|QziHag@uL{UTl+cke53>nCUbs&fRX)AAM(~t_HIk>ddkdnNVNZ=E%=?-HxW%M>Fq@u*b4>ja~n<!m^U5O1v1SOm1kD&P~=)HGmW6Zgkw@r($J>L6US|ut}_cW=IQ;@fn|B>SaNjx(xom$Pc7Q$_etLDcfDIC0PR>oOX;HesY)-x)o@NCWACRWU70s>j@oe-?r;S=_E<rENI6(Y$s^wylWhFs43*81%8fBT_6}wYmeYJw5ti$>j&&F36Ayvt&;BMl0_vEG`ebjV>3kvzFg3rB3vr^7pxupG4o?a`f;?4ryV6Cz7xQX0H-5}S$(O29)XlNxVr689r<A4I|r|BaQeeC=pVDHjYZ;vRG%ydLj?#JvG{AqlAbT*>eN4#FSMGG0uGyte`ZV~2m2}^G<fcl-OvS?63`64pK?s}2b(d+x|rHLX2aACrfS*hN>dVF?+B47yd%P0NaN34m1H^e@`Ppp@b#Lq!v=}*XnTuvU(Ss+$XFUmIXdNW!-ov^(<AdA6*<vqs<>w=@B$*CA$4J>67JZ0qsfw=8}3r9^CSC4<}g1Q!0&2JTSx?B6`!^C0S)DQP^2+}ii<Gvqr9JT>vMpL86W$Z&<maU_QzgYQwBgA%D`L+fz+Nl_NI_!<e6qBU~d|_<g1oMrFRCY3mI5iWz$eaB}`{gk26+EVq6GuE!T-*b<fr(?$CK}>|{J5@zS_Hiw8L2sQWnHFhjeCDb+0~`<1cBL9CdmWaX!oac4cTmP;I8RphID<>vDlJ(33_yKNwxmiiGT)G3@_b+lERd(>5eb+|aC8v#FS-y&<da<<$Ia8V{gi5>1gA25>`@CZjc5XB`&h<(~Eiv787z2)B*4%3X+f27d!mr0HKd4cQX%Ze}_=U@`J=GmR(VHLJGgwJzUPaFC;N%vYg=!96IOdhE+vJE$1`ITj<&f^Ftj&K$OEx}WNK&qX;rA-(@5fn~~X_tv3n)S^tJ6g3UF3Y@(t@s%z!{&n30HmyOD73LQG6f-wp4)851ZUSSWJO4;H4YC3M3R?bG4sfaQ<){@3RqzmZq!Cp1OXQ8GEA>}W&?lE2xxSg69c!MHq?6z_Maz!jN#8|wlZ8`&LgOha~U47^Q1hEI@-4M?U&2~g9F0>j)4^>SL>NB4z>AXuS5UPZ|xpLTX2}|puEWLHuL@VOm)6i>?&16{kbN?yv28&@~Az`E!#{`FhZCa5*t<^8k<|p8h(-P20e_I-`>5GEf*_--O<w2e(Uw&|0ozykF39P_a}kp1|&t|A^@_t5a#Uu&}ocayE<`;2;CQ;+cy^w3Bxh$>kG<=`FDZX#s-cOj^V7rD~~yR{-{D6nF^dsso2($%f>oEY5z4EzdV)7JzV4M$Ab)1&K>?&%mB5?`AdLtxIqC9!(;)bW(U)mB<%mx;$1EqC7x%UtdQI&9fc^(!S40d$L$b<rpK98d*kC`*94X%>u9ETRnfj1CCLFdV=OOB9_E>u`fy~ASKBgm=P7GI_<W$RigV{mqf|zEW3uWf8wc)>%E{6@3ZLsKD~Z#T`76Y-M)TOpy05^`8^+!i4E=|ul%2kV{3d&V!9f^_=*;}D1W9Ru1*X({>pF|;d-B-oBM_{xOqi#6N5A<3pDM$J2!EOY4)D0uk1zI>p3yQq2ys8}PV<$bDpqeJE;M%~D23V&-L6S~Y@eOSDRJWCUIk3ups$lSBW|rWpwMI(EV0!D!i%OH#WBX)DQsilbo`oj^>)oCA<brSRY-FpSs}iBce)l<7?eXJ9SbWsV@Y^+W^~oZF2X`SFofaG#zqI8?^>Psk~kR_V7$sw-d_yoC!QFXM+uZKeqfiFWRPuOuahVy*VGk$%0&9SR?_au*^r^!=GkrSt&ONBfFNPgbmvB$kOR&}%vs$cj;X=??D=pJa!`u0HsGNp{K(N4wz?F!3Z!Xv^A5({GHaFnsA&0{L%X>_weT=g%lrAi*Cvjt$W0E(;n37lnnYlV!Qka|LxDA>%=OS`26qXsv1VY`^@I0ibUdgA7~s%F(d)rx1hkh*gLB_3PxB@May;hz&;{j~{G9e~@^f|j-Lhn6Tr6kLRQ2x=eg>5LMN@|KS5yj>xA$y3+1>pl)(fLQ5Q^NUjO}`Jj5(Y4?4>K|-S%nIWaZm>yyij`LEW!YW%d_r+TH%|Jwc3d{NYBDO%t?5E!$UCr4GH*TYCuUy-o@tcb2{)wPcnFL0uP7df?`i^!N!l<_T_tx!0g~<!b+}#RF7EG@0*>@jrZY5~24M#3BIZp1S=5Iu?|*V|sQNWB9D=v&P=ZsJ$Uc?;x*I)IZPz88xX6j}XGLR6T1PB1e4PFql&_^fCF1d>_(|B|(p&D1;O&bsB3Zj-G!`m&-X$q>yu&LT8g^N8`!3Fd0YZSU>NCTF<w9Gi}lLUtpw3oH0YaB$i2P2f>r<-a+MUj7}}tR!-<3$V?6H<n(O7Fp0pQ9U0}5-2quP#{z4r*MZErntsL>)_rW8)!0aHCO@rDYN%-L!&WzP^{B)txQNZz=&i#w@tRa|=Ck(TU{m$Xig_raMimlU-yZu4SeIZ(5G(L_b3*ZGbcg7@kK*_KfU%eq+Q!mOjly#3oPZJd>yoH_PRs4L0|Uk~7FSoI=seBoL{BHTcm|x2L@gNh(y--r3wC;dQrA2T`qC-vGb1-kL_qe*!`)wz<heaWXdfZXuw+#F1HBw9?qC1k_NUxp?l|gWCiZ89FP2qapwU_d&UHo5xeuWsgQ{gu_}f3jaxlBc4S8R+6|$(&7p5S1SJQ88>x2bHVW8G#hjC%a%8dw?CU|ioC@f}0r4Pfch>BV^84co^rWmz1%YdX{<ntif)*T(JPoIGrLG>e_g^r}f$+tY_hO7EJ6cW8HDEu*${=0m~--h6)eRoe`^ODPGjMS{wC9&54B+#=}rRlOQ4hT_OTG6(4?vkv^q5}Y$E74R0cfHITt*|hd;6XJ%UtJs57-swBKQUxRjNMI^FEXLPndycl1_{a!@l!tJ9puF0;Cb4BKJNV66)&E+Oy=iGP;OG1TmP-SpZc+;XlPx;YbR!CLQ`K8gR3%By)jOrGllwP1`MZ)BdfU|{~T<4CFpw``&H*e&q|7h2r%iT0pN-fo|z3lT-8eTan<TJJBa3<sV+?+em8$X3f_33onEis(?U3cobTYaca7<mOoRdPDC@(<u(b*OL^!*d{6_oVT;Bow!*WL7Bn*V=7g6U0NEv&<Em8LlUl{^ipU~@v@AHybf2J}?Ji(S&bSMXkOop$)6n{eaEgA?qK4K@l!bDX|6pW%!F(4`$W}o2+4&NR&-27e~1=x_&WZpN5csH-Ea1{mU_m9kpXF*mi*@RJYJOr8gfVZ6*Z%^=@@8T9QPjn6C5`vn%=LUHKa8YH1MFc1#5SMZ3dTbs>#$MO%3K!(TZDhptMkb%jW7Su#RiR&h{xtE1%ST_J$7dkZ!;loXX29_~jx0Oh{>X?Y<eA1dBHzg;9C4~PzFAZgd~GVqQc>TR%lA0-2I-zW$zT;0_&V4`*+)$R0CORD3+!N(z+m*ii4a|>4Ja1J7X}sKvLl!Q=`!V85)Ixz^SL6aaSizb7dNLTBlThkhmOBnl8Bf!R<59-#8inj(+RrNktk^?15=XV^HXps6HS?}rtDE%OQ$aJLfTqd`kJ+G2xew}Lmxef_(ljUN(<Fu{~TuH;#X?paD0H^4n+fV=-Qk2N(Z<wkk7o&C^FsyP>d5T)VW5&Eanh1liz^ZdHgyJ{U^lIdQ79u=dS3jo6+#hiBc3eotn6PmU4dM>mh{owfyezR=3Va70V4*5jLh4gysElBCUrjv?0-E`y;dFA?E+KQnYk;sXkfb-4%P*{o{eCP9ufnJJWd?5_lnf_gt7}lv!n+VcSBm^l!t$9kYw04}AJ_
eZn04EI^h1{_E!E^yKfZ#KyZ#TcJ;1o@qdX4wzw1qJbpz3;7)k(jQ?f)LdZaNF@f|ua93-0T*nZ;8;(TG1h=cgsqc04gRls8WX<y(#-fU7S_Et>`s>4fcW1*7z}y-T}qwAay(q65m)HZf8Q_lzX-D+5m={(F-|gxb+WD3rB89Z=7)zwOClL$0CBWG_AJs+$#<}S%0k6z*m8WdGX_WrzN0e!a5wpcxXHzGLHJR7s9QxosFMfn{vC@#kPiG5X2Vl9Yt&6Zg0RjSjav4Hz%(O=EH!6mB{)w-)WR#4?LKIzBM{3sOuiO04B$7afT)~f;i&9~Wu%+*nd0k*E!f2^l?01ehD^Q$9)Nhm))}we_#mKil2p9pN--vM!{8@v96sctuvV-CQ7f+G?;?*S0<Ihn9?=S0#9H(Cb;AY;3ut`qr5n}|Y<E8F>fBAoIDlTGq0jTQw?8t$E_Y6y#xC^x4Krp@qU`W%-A0O>Zwrx!_>(5`4+^(VZZ13MRX!1qp0?-206J?D>Pk)8k_>o%kVbSELWCCVZ6fVyu?sg@-@z7&|B5s0fhz530-eh6{7{)xhNTiGTrr^Ka+|~c1$6e!953arKQ9gbnV`B`s_d0oGO)ZK<1+xaeY&Q+bJt0?`xS;{Eei9#Swa+L-`6ci*g2m4neK1(tn`rRl)PgZW21l4(?L**$U&PN#uv6JcT|#2+>EK~3yXFRw#6;xhG4%HUo$}dLTUyMS^j8E^~OX#njBR)lCn!EXfj7;-HK#iM}hiC4`WN!Pg)3qFUpW!l1U%3kW)aJwmD=M0uV7=B}eKw`lvpoaW!|aFn^p>cTgaJWp>~V7Ou~Df)fIz>{YLHVw{wIwi21E{@-Eh9*M@^rlDWRaW&T*ECr?hpMvHpS@JHRU_ZX#*WwKZ1c>B;k4=e&tLipWv9o}EK(GBU*x7)FMU>YzY*C%_Ik|vA@}~GsrDkqv=!VqOu`3b?C0b#-9mYY_-!HeLU*LS29INNUc#!F~Y$Ga+Lt@MVCq9VJG>CK7!PsPQtzZY|Y-69U)Zfi<JEWFf!`|ba!kFFAO#1T$F-TZGh}0!9KA+%sM#2qS>g{=Ox6`4q?vEFsEbI^W%A`T~h&buNPQius@!|vFJ=@~)n~R4Ft`?zChD#(sC%5I{uK7xU0=6p!=8%|g#}H?!?<O>BO*`H_Z{cj|@#|dux;0EiN5wEcGKL68>r#Df*HXV%eBT_em9w9LoZ6y~s+KH4<L0pfNzI)}^-`r@tf4w9-SScf0^>t6fD(xgIRt{d?U@ExRA<K}<$XjeMno`~!$x^ZBq;o2<<dOlc6osjhi?6UTA=S_sc##@*DksOC8VKF)cSTL(ab6{OV21!U&B+0cgQE|@ca`YqFP1{Hc%=fcUfb$l)9o(&i)r%+Xl`dh{E%(UPNbnr|9K*4gwH5N^u|*H$GxQ_in9+La~}5<u9Iw+MXMsMz@2H_`9~y${qjk|5`yDip?}S9;rJk#1qbS4;#QXl)!-N4?}U9ZB>0p%H?nzzi0uTzCveIO8bVBhV8G6b(f$t#bKEsmg!kv#Pjepc)XARKT?h29X)3H&ZgPvp~>V)D8VSm^$@2nM^Ba_EQ3EXNg!TE_yC4fvnd>cc9b)t%!#bNAPZ&gz@zqEF}T#lKHKwCN$9A_Iv2?PeTxKy^@@-uielIEfyug7imOy4EeA~tOZ&<iCw=*37fafMldQHd+0--@gF!)()Fx;fx}1DFn(#RP7lxme1oRfCf{`I{Qzw+<<SBmPEef5&Cy=Zp)Y6B+*xQ~>bZqIA5yI3?CV6+$C<)UO{WleO_8`QGB3V@%+*>)GCWN0eQgE2NOKBX&bQ74o(`(lL_YCkYbM6yJ`@g{AXY^)!wR=`OW~_`VhJxn#)h-j=5R}jV-Qj5m0w;Cme1-GkU>lvOWxI0&r~GO3f8|yZV1KfU82vvfNHV8l+iP+KKS>}Q;*e5n@i8kxBV&g4TmLf%?y4oY&_{-CSK#@!e|PREX5#;Sug4cfk_<x-a(#19`Ck^~+HF}`ytMGMvqcOLtO<Wenn2$Wcu%jS3>LM4l%%?pl4PGrrGlwHL7cP0R3a7q7`o~lsiN+f(ht(~oHa&Ds1;~BA{rVCTShnev*_d!U9z~h=U+Rn3++}I&_}=Ux_1=8zTdB4({JxZ!ujV!xzhc8S-7FlA9x*r^nw0UiS#|<t$7~$A33F9gQvhVhNUC)`$~Z_-~G~aNwW#8X}4{&Ng`|kZi16N**t?I#Prov%9YWxkv?nzmp(j#bOmwf6EL&&Pa{oYU+KJ)sfeGoC|lSNwVGja_2qyM$WVK{N~Rw#L*y8BUKilC8a2=mGpiMk^~8w(v)dCBX~~|?f7Ri<l)%SXH;UlKNQkPXN(R2bvN742o%T~LBK%p)#GW&d>tKft$7kKe_y(6Fk+O<bU$~tz>&4gBcv+efBVX^CaIL~Qe}IC$K#*CWuOoMb%O`yDBE->hF*rQm0eHhW%u6`nnOmcVt$(t<gTVl_7a)VSEIv#2&VdP+Y)DxR9D5g68VxINT|h*~z_HT#$+eg@30}%|LZjfDO^4)!j6xluxAPc&6&+g_RTrnE3G>6ZSVuYMHo=1c@%5|Ni0;&g5osNE(GC#oc(awr1681B+^I1_B(@U&Qz|>@T+l8-PTP+j%SW$nix`t{Lx?vJbP0qNmDfUB8T<b~#1jm2riIc@SxybErR1ir!y8!|kqc2wJtDXbZP{7(M}|RS!KM#%vGjXmjO?H_U9s}wNSG$u^+2MejmGWx>#WGoQg5xTz_96f(ya-=^(8Oh>_NN`K!9KQ=NT_-vTkfjsB;k2M+!YWV+?8XwM?n}PA~kdx>KZ{4t6z%mxc3t^!WsW;W5jcr$M1ehC^@unjYuV1l5LCN;OCV5dZ8ryuKl^#kq6xt(0j{%T%;@JjO3l!c<_|k{cLHWFdXfjP_@T)IkTU>k4pE*x;;==nr|$o+d@AsvIm@KanYxDr_4&bI9Yg)s%=CJON!+Ga%|#NJ?pBgd=H5&BO|Z{qQ4US_~Z2D%e@<pDi>I(Su8OR)&dAz%END#QG}u1q^=Zk4uS`5KqiYVwN5*h)b4=Av&X5#E1|i%q4ce#2zPU`uM?i+d#eXX<x5d9L3sJ73_<MXhX2$DgeTn4UNS(#6G)zy==t_8^n6e0Dm0_Zw$3p%-N39;EKz}m*Y1BCNmT4!=KPkG7;7Q^+;N!)mYe_peri}h#6eU(-9A95HGT^QHa&atzfGw)kuVROd$3}sff`}J_YOuR4p$O0Y=i`kR`m70+K8o(Tu#HBl7clR}t?Zjp}Vl1*s$;*^3JQUza)-w5$9F0$-Bb9~F`Plf5SN{O5xJ7m$~}nR9f&@dD<*HMD!QqV#xtt<Mwt01sIrVnUVk4n%JxIXiye7Bq}iorICeI9wrXht1SO2Gkc>QYtLFHN0jB!eB_0q0L{x`ZbTyGDtwi-6ih|ebsoOscki7$gLhD%{K#txDj2OYBXoLx+?8mcB001%MH@ikarlDRv=H}#A|xE&5`dKqZI9~2kYa*;+Kzc^vw_$x%gs&`O#<CO!rw^FxaSZnoEEq1>7b({R<fGVIwc$5&r>1PY-grxo*C5!b_B}`)EP0fOQAunp-zQW0KrkKE*>>sEOL<{4GM@>{fito3TR^>DWzPRB>E!2yDRWaKxlbJ|tD4d<%Q^`RQwTCGPNx3>bL#2%>@&rIC)A+9#0|Z0|~(=Ar$GQ|+_myG*7wc0WWc9G&6}<%$mbbBdqGGuKVC!y2T|f-)Q&ZoHt6rD@eWZ7y5)<axEA9;uq(0%l3##?FcA)pMJvlRQ0(CY4vQg2|-8yT|pq+slKn3XM7xg{tQTyQ{7pY=0ir4dg`A5XEdnx7L`Tc<cMy3;C0ra77*iw6?0+t?9>Ezdp&K{rASA#k~TY`%g6aE{ZUyuHC6@EE1}qytrsukG4%5qAKbGfsm8b+K<U)*<7?p8Yob*yk~=td$pZ%CrGU>v8n4sl&oe5Qh~e5$E*cGI$5a0&?|BXKdS8{`R4iZI^-zLbly{_Cfun5Ek?cbaze=pxG|5SM>*I;&x6Q{cK6WvsQXdHAf~)Y
F=-QiRl_(JOY4sn?+Z5DX;)uX`(FeV55HMB^y>kR8ZAJ5p2msjhn2$0MiJnb4fJWFqic!U0KrJ`@4+r9e+Qy@9Q1yKG^$4)mQo+Ojf*vpy0cqX^Xt%vS<RtGjL$w1(Ccz45T5Zz)#*Pf7QAAkF2c(@xOCvL)c5)BB>wPs7rl+h;6Drx^Ii!Tst!_7vmWkRo_*)c9$#P*2UOu2&nUu);_^!HO=n(aZRxPcDeq|Wfzq1U4Z^|N96XQl!}<))y*wfo^|_Rnhg+Rx<()V_L|#vsC*f7yj1|GFi-iGTM0rn~Ovv=y2;M*rgb=wfvA^K7lsl;BY=JB6k}3u0T`*5G_enK3S!Jou9tAbf88{n$5Z!K;C+hChb6@7m&l-C2@5MB%a|!cp{~cLFAJ~hQsPHtKj>KJ&Cx4XG>fA0Jb!4=Bjtse&)$fQ^h0+#m&vt;fKP3lSo1eSR&evzkSCs4jgjIuNDDA(sRt)Xk70~@NMs!Gq&jj8!_0`<kjq@w^gSV!Ej*LQMpky1{(QZj;8*#R4-D*!%+W%;=W4)0_F}rrkF;>TN-6`*%6SmA_edv*~P%b_N`TzcGtZYPPKV5t=DdfX{_ICXwKZ1ynqr7t1Ey^#+H*tDbC%dJ8!l0I5<|WK#qGCXmBg`loD$TJYQ*Kw#9?(xMkB#{H&?3#TD5aLk_D3*8a}f&26V~)dYrO!s=Kz-)8(#6ScYLH8qzWdfX_>#=6*eR!8%z33rX@Jmg)2r3dZGEMH_|B%tfzfqgFe}idpU!CWQOPj5;vf_fPg2bLNFn3>2-(XQhK8+QpwacxlSov0?PIc3sM&Km8x@q<A_PRvjaxe)Hc$LyZf5Kiq>^eGl3O@l6LB9rzN8TLH@RQl<$FNEeIcj3%88AfpY59K78ihoi2zZMMTK1DcM4ZPRPMcNx)PLCi%p-amYJ2JN?l~O=bGeVlaN^_E4A9Ca35~Q-NDm&n^P}tCm(--8CJfk$b*A_^Ih-V<VcP{Qb_JD+f|kuwUx*hl=N$?G;6UC&{P%PWILSrt3fb9xg7Q?H)*o;O&^ROnT{|>+VSHy!}-rSBgZj0x<yN7cJJ;sGAm)UzBu|O1KbhH5IL1i%*d!EK_89lA#JNX-l0t{)sI^V1RR55w!9k#Qq?g4c3gBWOg(q-SF%rfv_p29V-jD3h;!_7;M3j8sYDuXzElyMA$xuz@mnT$t+@SyJ|CVY9p*z%YNe~T%djg`>LpgyK>Xobo<p^hq`aqHciWKvw2q6t61sqXl&zO80xEnBUEp_VyqkyPZ@y7_-K+8heb7aUj~HpL{COMaOpQIedM5E`MBUAmV10j1pmN_Z#;c6kE{L>RVtVZ)HqCuZ2eiGu;4iy<cNt<b&Pn|FrV>|W(iJyEz~rkg-hg;Oq5H?^hz&X9yi5Ce;2g;r8?2VQ#2>TZ?G(mUls*OZk(r~aj0N-ZdT|D<z!ZeZ~ZA2G2p?m59}=i6(O&;yey{Wy=oE3yYaGeufBo!!K>Qw2s#P2y+<P%D@x8SLusioo!bM>YV?y~9=}q#s?I~pObFIa9s@1Nh0z`kD+*WPDLJxdH)VgxZgub~ytLqE4O)y$KIBzHU-xLinfckXi3TBU>Qtcw;9iMm9vK&*$BxbN2_BA%9t`2U!5`Ti>npi#qrGzK)Rtj}-3i3TcjepYX(jTawaQr7l&X6UbgOkr&W16~%mUgN%(5S2hrZn&FYrC;IUu=`NX7Q+7GlE2Kf5I`W6PT=S7*VkUzGeQ#Rh#xS&^(^TYlJ85VE!@)MfCUS1u$RwP#;ZTo!91Q+<s1wxW-dJ=Ds05<hg)kS%br3mZfWAxDFj<s8|5F_GJFi6!fp&D<h(3pAiLkV@da`^ziQb&u5+xpl$Ks~#>TIx2{lFIFsy%jS4zO*cSN8DUlcu%gzH*w9^v?TB^?crRd%S=jqoP-;ncP*@E50LZr<-vPg@R%O(FaesKAxdNM#gtw5S=<Zd#M}1Qyu&89j>RA3kO#w&ZLkP-^9iKDt`>)OFwFYwI(T;<hCKvhSK&8)w<<MxIh-F$?wt6l>B@l9{jIgBGjh-YBIgr24_4N=NlOd++PfUSz?^P6PRRsg0I!eD$zU6^{S7HN7Hs+1gUf|K%oLsL7VWPae`n*e=`2<uno^_>}w`Nq`8>4tz0G1>AV#U$hIs=!#bhT3>b9XEaO)L`b^^vV#UV?WC_84$B)cB{`RH=@VL@^n`0HE~`^98WKow{HmV;}_nDj(kt>vtu;MXi0o&7>usZ&)FUl`I=DfczL{ms>Ntk3qVh!LG6Fu)Z3rHlv<Grjk@JIZ>B}PB;+v6+ua!MW|*F2@d2{kldJ-a<|UlWoKIlZYHwWs^uPHW{1d^(~{^mkskVdQ=tot2(69OqPk>GElwe?ygHROXTAF4NZ_Hd)rTa1hEJl8upOz1*}=~AlLeJL$%0@=d)u%TArSiize8rl%jo)8+aGLMn2U3v|3U0tWlxedqJT2qVx!Fk4h`dl3diN~5{(-F0&h<c?EOCHE^k@r6Mi@6aiiee+;tHlK1y-ZB;Itc0+Y-Q5&$OLI#-aB=I@CIAn_{(Klaz>!2TK`d$gvI4O>n;PD7HhM+Ol|o?qj#%vU}fd4glRB;gCl15M=^Pf#o3UMarwz>BV0WX=%O5h9JgZo@#<l67lDCmvkli&J~*6Y~5l^}cmQM$+b;gluiD2D2X+?dkyfq}cHWO3&m77#h#v5cJ$6kZNaEITmne2mRh{=;51N4e44X^l_R|Y6X<R{_4WO09TERM`*Qsb+MQDyP90Hon$kSZ-mB|s!H#ZlNX>oeBinY?1I$p^C?2)h@BU%=7>rl_JJqw{NjES41Lp|eV$M=z1qoYvto;Hje5PY<vn1l8_LZ<+R{3@xK=SfPY@`_I^=a;ep0*JN(g^M4*KQ>b+rya`SOrpYhV=e&*Y9LtiQCx3mkN?c^~>21~BPnpakk=b^BX`5*VM;%}S`pDgLL030dQsqAw?CB1I2Ew4yojJMwl!9>PPMun>tQ<ot@#{w19XN>Ry|($2kS&UoF2fnABrm7_5QjNpbK3S-HRpvzG;D7#g_l=ILFpD#_SCX}ue0@k}u-4cgUX62V9qt)RhO^JW{%q|}wLsB3~sWS~BM!BMJ=z>%aZx4HYfSTQj#|w;6St4-??MtO$B@QXS%sJu1)Q4Au;NMxi<N#R@hneTE4q|1lr_09|vpKHii{h2$I{Mog{}HHZCy9$+tLH^y!zt`l9*Nj<8bd$0*Bs(O>p6c8D~`HSQdvcm6bdqxFFORQEr*FrhVVvI&&K84-9>eFhL<?AJWHZhQxEsns&r4ugFZm@)hO4lnKSmnwlD~zYG=2z$4RgayX~J!=HzZDXYDYdqm+C<<yU;-EB<|LBGo|-d`g?skw|JE+!N2-C0qcmZYSxQt%PPx6-$7g#Z#-1W<6BP$JT{WDj?pAfr12*fQwHDRmagnuR8`rd#V5>9{5FjwO<}Z>?4pcogt`AteFQ|7?CtD#zXYkXCH*)2>@R#uy))$2wj#$z&BjOBo47)csx<!EMg4_$=>0%9D14AH6WdzaI=~6b&J*j0ZM`5$DnIJx?B1oKo6F5&D~lUGjOF63Q~BKcL>*1!;6U~^TV<Pl9rPzRH_YGUZok=4K{^@#S;P&^P1bv8yY5qJl6-##iD!S7w#DCgNV9_pnaDM6iN)h|3->fbZ4MV6MM@uS6Q>74p%NoIt)enJqVC~kH&pk#`t^qYoQtUcIZ(xO^s?KU-!|aGxJ*)7*l_@IA1EnAh%f$_SBT$_X#VAKMk=gB`H99&bULQvkHxYe^y*%hbiVw3Hhs>T+6FN(t-?PxiJ(lME+qr0dA?pjJZK(E!s5I!QJh}oo8_c6+q#Vc2A$mfxKoxC|!s3-`3?=E5LTb<DHjvx*V<MgdunN8{aVpI?CL8&t?dgNrJg{-Twm0N9jK|avcoux023rm95n{GvlP#@l!}c!3Zq+=TG(*s6D@AH5iUDFZt97xHMsA`OvvM`y2jbFlX&CK{Onp^~=_F)29?v%))6?FE>XY%KQ^5ns#w{A??!nDJO2vvJjLYUGnf8F}wqQ&uWO=
L&zpN9ycnd>+6tI!ml|Bcv<Tvpjnwg#IkRpS_I#8k5_LRfKvZr%3AjjCvwE$l2fnja?}V}E=Luyg+fxVlNEozW(K5S4$aC)QHt#;y9gt@+?G~|T>)oiho1oHiQUv!CW>75V%>6&GkRKED*r$=V5cP6S*)^IU*YTA3(EQp<JzQK5`_anI4$45T3biBSJcJ<Rh7en+>94$;}eW|mnp{&Ha92|XSpCHuQ$6ttB?bQ!IW(%6Hg||j_pbN8ygV?Z?u#IG3+NuY49y$UsMaS8u7*mw${R(y|jf6K1t#?xp114jRbQ^?z)zBJ`hE|4INyg(2dd+NeJurh{rz~aPDg8%a+{l<}k-)wgPxJq~0p<S6nP7q^XtRN+z?Znn{&TZ`v`?_)W0{blPQk3JH<<q3Qc4FDSM<P@<0_gZnVTIuVnUa{ido{pnf1o$YYQ+wNmJ4<^h2Lm247%62o~O1A1Tsb`P_rPHLS(i}oAk$QPmeTW8E0uK2QCuPO;SL1xti`JM$<{;VU&2RCfSz?}z)e20F01U&!o#+Fxtjpb61ZEJqr{i3GoLR&yY`nP6m?B)tOzB&$LaCUN-Tn%l(q0MZ_y{iuIH<z`A__oe^Yv6PvrgZl^GNCJA|a4{Ir^zY2ImrEM2;=0uU094w8fOiIakJE!|gCOgK)i@r<9q~F2og^couOY@hKt1RkM2-MCRByS8m)M#&daEVxqRG#On<I`!;{J?b|N(@M0!B_&7V)K4nC3BdTiQv_A`aab|jP#$1M*Izs{jCI^TVfMKi<F%WK5H-OWd%yRB{s%5oHDzaT5=oo%;-5@a6^!XyLh65c4ode|PO%nkUpDv)Zo+^KL6M7VSr|c7MWw{CMkB^^|7~YDZ1A=I5hj)?tow3<WPJE3sXD<244y77%u8JT9S2d;D4dNAq`HRnyW?Ogl!zunDh7g`!4sF+y>>{Y?Tv3YEXkCgiahp|`^38Gmj_{$QL?g_POcYBj?_Si^EN@XLa$V9icO-{fvxsgTqQ$O}k!>Pd;3dhY(wz65Fr!4f7fO-`*X8klYM9(8`;A{;IEW%@1Z+nm=lRWyr}+)6<!i}>z3K5EeGg0o@qR$Z)NaE&M&Zd@V|KKKpcEN7qkLN(z0o-M2CKXwz5qf=S+~A%e4>PkD1LmN`Zv^C=#*+J@n;&@lb&Oas1T^~@-0Bl`n2z!wnY-xhSY;4W@$;K5TCXwL3h+kxMgUiA1uutluyhzpW{IJ3O4cRU3r%dhmQ3q;Js0!6`WoS{tfN*;|aqnKQ)z>ZlOU)2iCBU&P-v-`9s{lVrec+n>OcmbKf5_l$IS1F#KtypRP_5EGRA)0Om|<eN}(`=PZ$fUeP+59^0b|H3O=#dz){oUHG5~{6-|%^mWcn_w?3`Mc%C%4sHeIj=`RTat@PwIAk%=I^OTGkBF;ni4TJMOAV%g*`hvCAIO%Or=ErH?<iwysU_)h5_RVgvLZNHL=oj2sP)ORe6YzLv&hf;$=6<1^n<O6<4+IA92{j2fh-i>=g`f;3#kx<PwSXJhYsUA*Ee?1vTv&eWmdndw1r2xW%uLZ*-Bm8B@I6RTW<zGDG!N{K0?|(l%+^a6zU-RR6fqfK!ObR<w6Pxrm0UFtvD2Uc>asZc*WZsH9>|`_yk#Zsh)LQ!;7$eQVUc9MDWp&tqIKR(l8gV@}c19B5F0^)fn;M3=6SNSO(Pz^26oR*R$~%{DKy5#T9}I<#whujnb#~ZMy#3>%3>+nMH@8s?0TX64Q@U@`fg^R;TJ3w&v#@O&mjLgkXZWFJN$gA*VKr5K|6VA}nrMv42473S_FPIM8{gOt&W`;?cxF1x4u)VoBbhj<0Q@32lz15@iW}qNY%9MW5m6Y~SUqH{g&XyaM9wjZJ_{gXVEDM+6E}&e8-WtVXnGH@WJ(%Gu#>Jl)t5Gk?hwpClVL7|X}6l}Ms1Z1JoN?{z%7qlW&M{shpf@l8Jzx%t2f>ZRldbtylHr*8Fm4Oj}ZGk^0i*x{ibQaS>q@4`S(^bLnU`zIe90m4wxrJ2zD-Rk;2iiTbwMu)Y{9wLhg0S1wCn{f8w0}i}WwYys9QD+2UemIjWab<pHBc{Z;SfKZWijPRR@yrJL&jl>7oSEu#8@~$7zk)k$Iwi_X1vUx3e$t#DfO`<LM5w{M{&@9Q<XYI8?(G?noR!bdqINq;z7>`<%nhm9PuPOK=zNffAKys~F9Ly>Ebw^0&CKImQZtX~P5X6_C-a*PRCnN5kVRvL=xE8US7u3eI=E&KQTxQBNj}*X^%*1(zWy;=0DXPA!tOYN#2?FzURIhi_MC?VZ$OT<=$z>4f8~*l&ZTxVP*l{f<5G_c)<l9oZVfhoP4cq&hYkp+BNz*(Flic$U7};IV>c0%k#nwIL|!6h3iy=^Vyu^j9uT@uiN!Y4W_wRNF;nY0v5hnHPqDCUSk7Zr#N~&5?tYZY&avA1ZS;><Wn9pGdK$Y+#C}~~4af3GgSLyKP+ZsGvD855eK7Fa<SBZ}q6H%;Io!b73xBxQw^f^4_eSnn9l4Zn5eU9>*NsOH>6^_z&D0l*|4Pj0*akcw-)1hk)5=YmSGt@*M_FN*$OWzi<oc`qWlbpc1aX~jRtvUAa&WPBE_#3>rA2Qkz0@n4>WP58%U>6-g{X<b)g+zVLNpi?C_AU9Cr}ZZl!F&kAU4*XD^f~h`q2sTd%m09wg|3SB$~Z`^I;EV@t9tW*F5nylaJU<(>#vNdedUt1c2RFrD>EmrAACBCQ=isKpMD{s+e~_n#Vn!n5r`Tv?REuPMjdiYRG8Llv$7)S@A@1DI%8o?v|BHkFlT`>u&+HP^}3uq+sbCiS^s>R&=efgJhUo4SlaQ?~;OPACm8R?hYl!3c56$hVM}NnJ!%9y1v4hv!%WJyh|6Qw>4e5Nfnt0x3k@iGt|)(&-bZ!(5Na;-!kh5Ix@b!HHg}`q_ag{xk}fA32KNw|7>xtUej+^143LwW}k$K&005ccCS5RR6dy|o#|ckA1INDCm=GE&R0HQTO>gO=28^;a}7@&mnfHxdWUyoV9+b$f5p0w)V7W3BK=`pp@5P#$~A8Ku9Z>WNjbXx==?c*A1U!ci9-CN8lFg<Ow8^vR7w;`jdtASbhC%Uc!wQ4w;z7~WJHkBvwm!+d5|OD@HS=lZd=vaft-Okhfabuz1tlcj?kt!B5zUq2b9a_gsu|K!-cV*n%>e_L%cydb67N-0Fc|);uDabIveZQKMwwAv|=!-Ng9@D^@_mu20&zYIEV@O3f12Hj!F4-*%J03<vWk?Yxgcx>OI=`F2C6X#L2v6dHJfOC7YGNEVN5K3=@&iTr#GZp~Dl|Dh4Tt>15IZZ(_S;w*32BGhlnhevU*>*VL22QZ;>N2mec${dSF7c3foCd#w&J$8;4d)F01q>jA}lz;}Q1(wC%?rwG?|7^l_ugAU@YlVO58E2*>e(%I@Lu0*vFGb7zxFwrj$S+Cyej_V=qO4i6^7LM&LDYWp`!VsJm%-mkAi-ie>RL%cEt|!{dS9Qg>Bi!fQ9!m6$eQj$@0Qk9Hk4Svk>>@T>V&%jPa|BCar4Bl4nkKDdA@zv*Gy=a{*P>a)h=_H1-LjB6=q`d4#4B>!W+t_s2#9qMq2VYkBTNyok2W`=kMka+G$hgV7xLj?)++=#6)Xah=JCj1UDJ)5vSGlCq4U?rAeFl302MRo-afoT$Z4tv5SqU=w&bAeU6%Z`@hZr4IurrI;BUR$0{O!|;eFRVd{ObbC~<!#w<|aN!*W}MxyBR-pdG6*UCzulSMr=Gr_#nXJ#7SM*JrI?i~(}5S&sjj!W;3Qi68Xm7oZ>Xig}|Bp1E&(JZu;aNIQfmH)BAjR)Q^Nv*LCw<S*xGqncbt+-WD_0}g$4wbHl}N?@rf3;BqI2X<8VPk-S$>PpH^$=$EQ_cXFuCS>3F#(x5A&T1`F!{N45VM5!(x4qQ|GOsEIbV3-^k4x=zDw58_<UK|ZcqLh`-Vmxr+gNh6))W+qCS)CCA9jo{DB4feqznzduK5t@YWl}sn=qu|UPrzwH7+>_3L6K8EE!+_3Yb=K5qRfjFG~uv!*n%ofSl8A2USaG
J$-C?qRhT9C8xXZbQZoEOxqj%{Nn+Ez4R1$Vh_C)abRUY?p&VU#H~=U4<%zDGFVb4cM_K&uZ>lWQ;%*IGBAnNM~rKD@CHsV8iT7|AcmOopld~Ow)4->KD~7-pFJ)DXZ92962b>#-*h!U{0UZ<6vD6)^R@G&CRWw6(cI$M%m_5~xpY66enbsN(kkd<^RC)M!CSaCj#Y=DasN8ll8=8y;wsdbw**_-xKgmBNh|)@#AdgU2AI@&PfU5r!;D_bVayvdD*&;ClbCCAa7kszf32C-G{@d>;S~ED+AiHf?SLrp#M<2;i!6T3#-U43AlD}-k-Fk{M1EtNM2qUsdqsNDX9%7&@FWEpZ=L^FCULHtZS$65@8?R1Bj;Z;K$KX7#a3XAj$an3hp{^hcy-7T)vv0A76)0x56qcN=>t~hv5F_rj!|HK_aF5-W0s=a4??y-SIke6oy@E5|2>z>_NUgDvgY5wFCNrsBBk%HBlez?6tI9acOOF=?1`8kQaQ;I0ZR6QE{0<jCj#43m^fGfRgc`EbQcsOwsUdegfFqEE|i8T;w?2LqOvY@<;R*VMbQ_lpCU{*q2h^t><E!>Q^@<NDp;ipDsI~s>3ER3lFw7di0jp9Zkb18;Ej?To7Fpxr{Oec9|VCyd!tBG_4TvD)2#7}MimI&_-;%Wj_IS`XSnH$uU36W?8#swJ%_^kxjM)%wVi+)8xP&W<u&4AFE(fSX=E6cO)7UR^1;0F;AK_<Qhlh!-{3cH<VGJJBsBT}))uKfNAi#ptm<XcH7-0Ui4)S2utc*nHAK}+LK5b1;FxtD6WcC(xSrzlaFay=qzX0|k(cZtOV8cplWrwkrilRhYgR;|s?meU3Iu-F8P=fkk>V7B6Sp=sburMguta?W+Fxx{GV(49^>j*u+xFBqOveXKdn2W|vMQSCSKddA6-dM3+pMgx)q=K*IdZ)fV)PJf3i6AxM<ww2bAUQ03vYmt%XQ0+)=X5XXq%y^1j9Bk=(=e}<AE;bkZ_Z4Yg{8C&TwL8>VR-&slm(r-Di85Ic<sUCNmO{y6zPG!^AfZR@6~&g~^#T>ozDpDw{9(XIp1kC0A4}*1p9~sd^aW36HUUiA@wrU3F%DR32ot3}2n-FJ!<nP*7U*^4sZChEIt7dZFcT)+(X9t8IRoWU_HeQjS>nU^9OfFmdgE0%%tDlEZPcHwA7U!*`pii(tiTBiQoM>K=VL#mWJ5Wf;yH*fky*jxsO?Imdsfq2*014){g=IJNBY0+!(RNEC%AF64+XXvOE*nx5?$Vtq~t6ndtmobr@6Z{-6<)FznYXaYzftQ<7ZmLjHQ^Ie_pbuFbvZYlJq#<Un+9wKMoe?t_*VDmn`VTZD#u%py)iOt_iob{NZI;K@i=)ThuHMm*pHLZvF)kzXjlHmElzy;;6t8jLUwd*|EmvaqRIF>IaAf`+QnDp#I!S1Xp<DbPnOa{hA$H>@B4ElM$<Cs?&&zo&^lDJ2+q&<i9PJOZiDMh6%?hDOaR@z|$ppYOSDwpmazif<(6m-~I#o7&PL)_QTQ*QjTEWGomrSZVOVceJ2lGlof0c<0tC{M_kOVk^Y$DM=N>0}|I*zZ8i?#5&Vl<a%<+nw<C4fb$hv6JjnY!E^-C++axkw*fnUI>y)TcQja+d(6;cpgT4K5r3TN<aMu6SmDlgo`)vpw22<L0p@!$E-c~7Lg#|C6qc@NBLyG@z$I_fU8E=3Ke+(%}MY_RM+i_Nq{igL+(b6tcH`VHzJ?5HC7(HrLG#s=G0>pi?Zlqv7b;-GC9H>?@%eNtosk7^OWnkiNieG0N9OD#pQhnD-FLL)cSM!?;eNOMJ60N^qrioM8jr!a6v0m-Rocsq-976^(mx`yZwAD01uy6PcU2(eg9v2Nkoxa@hjb}F&MH?n7^U766ysyTH-Kapqm9Ku0NF6b-p|Gis4O|BBl^YmxlwjzeiomNAt7@Ujb;}sG<>59kAYL_CV>#U%NPKHFkBuiQ+Ybg#QL~+qR+t#Q$WKRS7Xef$~JjsLPx9Y*;9%G>K>n!;TR$>btWdKt$bd7LC|Q>0wC5t$|_~XHb8XSoD|;v5)4Qx)g3<lbn%}C-$KYf)iZ$6Q@4~E1IV1`DtNq{z(<?Pwbw|_4XGz%_<^*bSr{=!9yN{d$(7J-argH;|w|XJ!?Fj#!L6j6;N?eTtN(xuEPcfJa4THoBkA2P7M_~A~G$RZ7yXje59l}Zw%`E^wMdME9j;f*dl$>g=q(MbJ(PwaI@I{8cCEva+p9b8y~cmEsPSz><4eXl0uR1yXi{!d6XGel%dvZZer%gcgXpA{_N=#geG7hNw9Y}E2hUW@SngBJCPVTlXtn}$kQquTtXvr3@tcxtBRj)<yjJsukIcA-dVpzyDvN4bKFu`P$xs-rdeFsRlJw}7{(;#7AeN=K)vEO@}dvP9)$yru~E-Qos(^CVrN+8_uu}6LwI}sIUAc+9u?nq-$r>&YsE<zeTRqSv;T?f|IuBXehdiNAi}g_>@%AxyVr9j;e4>8>gsEc)TVFfP96gBX>;G;iBTo|1#cN#uJ?bCJX>*AE`H&fCd3M=<}la&nR>}b{KE@4s<FhFy`>L`-bLH#S?Mt*^AM~wdF=wzBdWBz4HL%7-)46M@)Aq6QKLSU@QZL<CnXnB<*ldocq*G$#sAbIxBSZ8hdks5(336kgX9h1u}-zDU}~A+Hr}x+%m39_54iF%>#O}tejD|Tp1fM7u^n15N)5U-G_=fpt}s+R5Zb4A6H}GWu9V}69j;*}CB+Ghq9iDmN=nm>NsY?pGiATwcpb6}9f@1=Z>4G-*ge&V5Edq4%}{EcuOQ(h80Hv>fIbvXyi5*h+bzC%p#Eilmio}cCspD@gxsuJfbS;MP%dQ`!Bq7-s6(Zr4)h~5Xgq^1^0?u(#2YaEmI_!S#-<Et=cW(Y2JEuDliQMJ(99rUM?y|cIp%ARGPB2VtxY`-ZH-+5(OQ<_Jf}XZUwFwJ!PFHU<{TezETgtn<q)i_3qImK!+Cwl+uLmW<=%mTyuBnhM62Q|Fx1Dn2OWzvog(WynrDuH2z>gqG)hwE9=Y&^96as=KFP;vP`cGO3E(#18LR1Yh@D0h5ug{VQs&(7Vhsq8K5Wcs3f97eJC$$!IB?+IW2k0dij%6%^|>bRsRb%&kL3G7gbh8woi-}F7oxMw6mv(b+p!-N9dL~ty5kDFm-@m#vL=|yds+}UX%p&X9Mf;lCM>oR;P@cQEB6vTJWs5<`<HbgC4N#xi;ZneRBH2C^ZJK&2}x?IrL%+Qb1`oV-Li*vUC)w``d8ps<-`jCM+mS5zz2^lmUf&Eoq_WjmWq%oH5DKVDNW?C2FBsSu?StWs#B1+-K|E+?Y;I)6RgATu5wczTGjB)#-AK=M~)RmnUE?-U=ERszUtCH0njPkIFd1?tcV)7o<)0C^XyPE_hY6=sv;)Pe|@vW31TzmWto0a9g%jSCjW~t#;@th%!RlXmD5Q;tXKHxfFWD)EC+>3TGJ2yG$-11i|N&{CF9W<*zDPuod$66#rTx-xeS2k$0K67$w}WVm5@M>8bYRKle<VDaZ~9jZSL94-5!=W#)rKecZ9L`>u>Ru>-K}_E%A8ts>5oDNS=s%XG`a7!16h%h!uI1H!SJ7QggHu1tNYoRnKd=vJ0u32TEN0dLTvMmLfxbL>SrQHBZrNuuM50?`2+j%8GHcU{Exf)Pa2y>O}%&0TI@*mElJQFU5m=9A7{<v%NVatcY|jn0O9l=eNwutq{FVU>6?dc=A@=<d+n>^l>lHd6+ZOkNo?K<qfWar;z>fslzg=cAl7lz&uUk;Biw=`_go--#fW8`5V%rO}}Nw&n0Ps=4Q`AnLuRGwLI@b_farWi?K;vOUE9p#p0R)9XQ@&@%0QasXdbkSVr)gX!YIp0!JZ`DxIFF0Re~B+7tD|!w3=Jfl^G|UKylEI_dJqNtdXePOd6d|L2S&UxdC-gWm-W5+B;0JQhw{_0OhdKyl*fCk{9A_h{`1W&3i<xN(F2{x_?2M&wE0qyE`QF|{5-T1u-0ZkedgsI+#I3;MUz2XWqU`OfV+(rRLfMLrLE
?G_kAyGv@B7fx}X<dyZzEWjrG4|Lwz9R+EON~^%{)7*V#o8+$Z>=k@}?ooN<u_2;jxe8^;v)AQ4`9kXJ%LPyGS%(PNcFvU;G>&g!g7NcGt;KCvug(#TYv93jwA-juj+aP9*~@xbMfKtL27Du7t|j@PkK=URQ>ONPbdRDv*SoqSwlO7*;U*}(7G26hUbo{Fx3kGUsw)TT9Ql%isuxpK_gul?rImm$4$h6a-a$Dh*~93#LUYy}VmVyt!Px7Y?@m``vckz{Z3|{0vI&Yag8_&7Z29PqeWZJvc^?<f?8Gq*<qGY+vjZxIkKZ@>#hX$_x7J!h|G~~TT@t{LtK2puDn?^A6Lu>TG$1SZl@#*1m!!f@3+W-mZ8!#oTA|e3P(b)Ec}NX|2*%DQut?(jsHrf$c5AW_(X_UL996>K3`>|YpsLt_-uEP7QTz4&dJ#@1q1wQ?y1q$aYt<MUR^hijc5hWjwbJ7(&r2d3b^1dW2e(cF4WyT*G5F@9p=O%P<CGFU=peLKqelQA9zQ*Mb%UueBQc~F=w%nM0>_)vz0oKU6jFWXKxI^DrkS|?Z$NrCu%1xPWTD@Y{&3Rn0$jOpyM+nn9H5ntrIhSu)a!XGMOr66fdMaO7_E>NG6H7eO3~)?^3vd0e{~BEQxtXAQo149v?}sjtBN+HDYY;wOt>6s|3!qG?4k;7Z-pI%xUfqSf!Yw<UcnARSMfhS3-_1D;|JFaXCC%>#9DWKtR_QSLSADvO-5BhwOv)n;#KV1N<=!1l=6HVE!jU_gL@EaA$>W6t}eI7G8y1JCLOtn04<{SPa~`&nE5G*n?mHTTGgf|C>Di3;Os^D@XbR2+Hx^aGJLI<M?^D*+@1rE*!T$~i^)eXLI;;)Z(A}7#jn_|i$GOPQx55<60@Q5dg85`;{i3IQU0_@4A=Vjp??(N8UsAs`Rv!I2Jo-#OJ1OT{42>QNsRxCK7a7YkQI5dZ_G>@BZ&V({$`jYFZ5qWLuX1hIGVy~-dE014|=bUH1nm%PJaz<E`{hl+W#J~g#zpd6~Lr>WK`PdcHrs7dty>3rAo_ByAt<_WvAJ%Q*Da&^|RlB%m7pzEeiG7c=#YvvKG}?yBS~mBg_6UN7KWvZL@!iA05vTKu@xWp7vx7={URcQOBdP|7?gzIPxj~?R!S1y2mweGtB<Tz#n>Z*=n#T*4>WzD)(o-Iu!q8Vr+37CBNJH973?h*={v~)kj7e`&a%{v~@?2I~7NB)+u=RF6=28CrEaF0^r{D?f(&2cEuGrqbiEHbvMWCMc4%^$01eXP7G_+P8#4Q@Lrn8Xq@@xDHoON0;z1VjE9jmPFEM;f}N*U`)FHOXfM;;r3>7F94bJA{Z6JlbpI;-K73f*`NSL$k_xzNa5n>c+>PUbp7qW<3IY-eHPQu7M*}Q<`qL`Ae;)B#dIK{2DzGo6xHB`Ss<4Ii-uaIz31wvYh!ikDj<RmFh9FHmpS@=29B*xT+tcQT(Oj~h5?P@vsYK@G+AXkoSZdeJxknG9m2BTOEP&w*|5q#USNiHK8xbKK$VdeW0;u5JsWOPZ>)U}uH>(DNY5V?vF>N}-%-W0Dh_8Gon1>g?5KOn~Oa1xzC2vFUu4mp0*`=359eY&`!nSi{^QWkG0?c6oL#E)3aCep@43hiIvjRFx3XW-NBL2Ok$A@7V(j+M%FR4Q`oUBy$+rxOC=1CCQj1|;#F)Vv7wjvjAO!3k$x}`$|hFjf@>A;yfJJv5kf5<>Y3;J?Q;1kFj!m!73!6{_kC(X@MPckD9ylg|Bk0$}xRyM!|-xy9r3`aC4MqSA&^acj<5UOy(yWc2cK9#syL_FKEg&*wIMN48u&1*9j9n>CE(t>Z$J;Q#*O9Wvvj;b@r1u|&f0_;FW2h9oRJ{oL)5Zu@>i08xNyr;z}bZKB1-ksUN&1i@yzYxf#rV6PpUds!AcoEG4(9Z>@IE_LfXHK}RhR?Sx-N0!I5+ACNDu851=uG{j(IwH6T7|PIMM)wH_KNQ?!>}V8ZeS|Mg%(3oO5$N34=gQ9WM0k1qC=JYboJ7kbG9Uo1A_LO3W{RcYfJf1ntLwF0ym@q9Afkr*a&<84%o+iY+7`8akVUD*I>zF8RxE-R3+1Iu16D(y&<2Y@p%mI)acnLy4eZ~4e+p0ig=EPSiCqS<*CI?)p}`WxVmsiL+w_OJf3)BsSe>c1BoJG7U-y?i@)xd24OxFpiz0}0g_WJ@V<Am9K{MRzcj37Q?b1P%dz)&KoWl8aZy;V2WO4Xu><Xn#qTLG%@P}~|C99j@G@f<?ACQBo1!Pf&4mF7?lwAb1;~+DtlF`*;hcr^6CNjQS76l*jh746utvb;32(4vGmnmFl>G|gs5{9lgsPI3QnjL~YGITXlsaCO0E$+VWc^e?(G!e`e4+2EnrT~`^lL;v!m6;GN>Gsl7~i0na%MCnUGaHdjCs_aILNRBYP}OZ%EC*pz*lov5p^a3!prU~D^14`Xargm=#lB!7dn?rPcd|w^)}YwLpVfHQS|_SdG=J7sRPL<HYq{1)o>%kKa+#t8B1|ZjV0y#ia2~|l484NAMffraX@xSfEj(SoNUV<^PMzBog9LdL??6JCYSqN;DhN`x?1sweI4(q1H);m;JXM(i{X$(VG$f@P7c(1@dGikEcjtA#mJBruC83JqX$t2<I)~4tTwhFyQ^+Lox6BkGtuLkNLpx!Zt^!qV94II(;9$?2|l9FDrMWJNs@ulUj*t+{2)n~sj!~1Nf*4^pvnnB()Cjb#@PhFKbruaae#Cft@gN_@Nm?w|5l$?Xv8rG;~TN_c`~$P8p8t!>O0;u@SqykRpfu`Zuhe(JY=IE@8835Uig>re7n0$g-P&*P%m1ecvbSXS^{{CbAu-aHE-HQT}Osh2rmQBl+OfsIj&bGb9gw<ExQA2<J%WMJH!_vbb<x04K!3HtKSX?C*(!%#n*-<1j&_qrHF4mgG9dYbE_9q98>-rUXb?m2yTSG{`rIiOt79+3)llM?M1TtstWe{mPMJz`O6pZi`J3*AhtJ&BX%QalK&WQV0jGCcwPu+u0;7r&>^{sb0&#)P4ti1OJmF+O|#Mx4=O6c?wyR-P|GSwg0DfE!lGFpgk^jOYO3b@A<m|yp~{>a2o5kaxAnq-E|`Cjql?%>i8u7qh(hD|U41ZHO)|Uw!tE9{>bpx!z+@lXT-;aYF7z4)d@d7~39^oW>X4<r!&*=*+PYMos7d4yBT@YL@PY!9j%W|mPa?^$&u~UgF{gg}#IF0vKY_zrcCoV{h5hBJ!f?*CrZrX^$45=`>C;fTNigDr%@QgTPqd{Tykfs;vADqyjO)AUl9|LyXrITxJ(2xHdkB??J?*-M$puY@OqNm|MpUq_%-a?0i3YJAvL`Kif5(_hxHT>BrRIZ#s=zcXj_HDx8!;*L65%bea}Yz;L~bC&OZqpn4j~U2@D}=b=t*t}Zq&o5dVqrVIiWsM^moXaQ=xNPaoA=IDSj?JSMfQ9?Th$`lYUjrn)arf#pdi1sA|ggxnoBqsu&8bQC0Q|Z>Rze=Q}2tXOKgin0_@UK&>ESAQPJFx+Hx$p$0fQ!Q54wM5CS<Pn8WSmISQ5!b)P+>iThdKoiq@KN*K>gdZ44{e&&5$-De3!G`JpggXqa2hsw{L8q+4qj-3QU;E#x^zir$2_Ce~n)FE81wDdEL-}el1W#|6$38itqSzzf^`G6x%-fUfdJKvb6+7P2`-=+ba)F?8YAQs=Ndncul}Ez7Q&3OEM$A)7vyWet8PLRsVysYILlQy`Ks;snI@vkk2Ja!%IkTEMyR0pwKgL(F)g_>`_399w0}yKZebV~f6F|OW2muJ$7NX=t)Tv5nqYIulWBM)?U)&2<khh&Kmaiv-NVb5YW-+UrTLqr|)S1b=nJd;b5H1);o^duc2l-)AZHgb$o*<gCUOH|ys7GeAtyaOqdBd_?EJ@7ol1(y@P7}of11PG7D*Pxc?P<B$v~|mQWR(vu%T*=CX5=PTHpa)R?bLw*Yb5-aNr@VyLe&RP@BqV{s~RE>tDgb-B+%aq!RGz^R9xR6U~1Dr6{>$?x(-y4@rky4DCbBF
S~JPL(&h2ti9UIqUDg|1MQIh6AjbCFGGpxN((mnnAq;PgjF0w|zS0hXb9TN1|CYN*$7;mpx;xvxgK8WbR1?#v&3s<g$=BB;fia~%&(H5KO}$X*xS8wM|Lbe(zBcx4rfU+^Qu+Vekm7tYukHNkDXqLua}82p!c*6$BR5mQExC8&1xd)$<bu5_4yiWnR-ahr9&qo42VwJXxSN0)@_6H5{NZ8LM2+E>XhT@u0$(Q9-i@Rz>_ko5uPcR*X%p8snMqXcV%0{g@V(f~`5VkN;1Tnbl&oSJqLbCASNg8E=OMmHAk<)d9BAVuDN;HEob0)~UE+(`Ud+gO;A`Lw>X#G7Tb=+G7%f!Cw8Hqu{LJ!)3V5G-!Ol-2XIQsyM##*>GqRdsVw|`mY-RWJXFrW%asj@+Z5jeW_##aB2zn(31~I^=krjchyZ*zLlQMqEz^~4_ni4rtOt9AK^|<mevZ*tD+t)=~v{5@=&%@H)^Bktf?!;Jv_+zEUdwI}lFm}d*?sw}zkiQNUeBe^SmvKZ2m>~DcCv3Ebd$ROB=5S#?!ZKTafx>AqIxcBqhw7N3$+ZaRQ*Z11FKwR^vo<Efq^6FCG*s@`q2O6lA5#_8x6Vu)=xtjtd&i}6U<f^s#4VL}a8=<Gq;q*Y=6>*#fkCJYG|HaH(Kr@wMjtSif{99N`~q8y-FqGB2jRxR>KnVDW^IOhcrVWs;1&oWLjGCc3mhL>-8>nTTfm9XROI@uhlBzijcAxwa^lPgRg1hT!al?|<xgf0gGGONkImBu;#YWK;DHPp@DhcDdzHC}YG{P_Cr5E2gy9?H{D)-&(ZtZE-BdHMrn}X)FZPmVTzyHLK!^e<u(Z7>^a!8RPeUT{!7QGOm3c0`oRC+0Sft$7>*d2(zLS>MIc=}L&1KQsvuXhAk#Kj;t8dt)h^Uws!Uv3ar$8P}XKw#me({IQ=V^Gq6UJC|Ag++zau{VWH+vtQk@jf)FbFZ5mEIb@dzyxuY(gu+9`U6X$_ypYEZP&o1s9zga-~fG#nJ53RO5s6LJsd{2d^(SL}a_}ELQ!m5ZeBg&bfV5S=hlk?wa=k84+oBxQb!-Y~Fhg4BjpJ#~_d5ne(sVKOiSHwXW667$0{aK|nhQ0Y6xOCe}Ay^;RppL^aCyg2nfY%)FF!7rDdxu2Mx9smE5x0x43$cr!U<WU=>7JD*^H""",
"""
0048ibN^LO`i{@XxVe@hI}wGvz;y%1B}!I5m95y-w@4==TS`a3F-7t7;myNY<krJjb`|k|;_+?r6a^*PCUvkn!mV=fNF<Oz+303-zgHK1O?-+>6LPW&5?ZaQT*R)6AS~FRec4paI#`C>Y8VJ9EbDo-_XQeh2<17Ym$_9mi7!ZD-_)u;QPMtSjimQQD_9<f5e{p?KV6WeAceu0a`GZ=<7#g`kANNUB5tce*H6tOXLcq?cpV|s`{sr+Sr5n&EonV5IP3k!@4iIWhu0ehVpM4<71Xh^V9=@^S_lyr8uBZ*+rj+7b0LnHf^ZckO=aFLMv8qf(!W)Lw^CB)iTbEqxcTN$eq8NfpO@n?z+q?*D>TFp{uRbZZ~^JaA&;X+cQ&T;M&gi{q;>?*@Bcxlb;w`BVlgU5NK{7iM3&XNff-BuA28cydZrv}7%IL>n5NF$UKZ#LclBq325oE+%7ue%Dbf%*26M-F1$L=i(g&XustLk6952>@d4jY$V^T(+97J|$eJkCFQe|KQF7+4uDe4R7)4XMte1V0O-~`f$H6Q6?20%lh*l=e*YP!neK9LeNl}3s7nCJ~Bur?Zs;sYVf6Q{8^O<imn_$O8H+KJ0me!mlS4xKVsJ%;5bb}+)Q-vQb3Gtu#87bHwhk>5#&uy_4GM&{BlahhieI_Ln&##)K9H-{}9PAWy}F@UL&so{P8;>gNst#SC$?lp(1G7ySveX0u`C5>T`Z*26aLLd`{yVsARsQiozes~Ej?(xq%3t0pdOnO(v4`v_+AqCl*$u>t#lRp0+nKepw=%As9U~Ld$e6Lgo+Fpnu;JU@n9&N_XmtPy61dPTiA={}RX&sb$gvBXJ_@Wq$Hb5wHg1zQJtvGJTVvayUQ|Z4tWm$JdxYk8nCv!?006XL*NO8F`&$d4F=~A{f?YFYc{?3?sM3RnThRQH>caUfCwbGcbH4hCk1-~6$P_kjg;4%N)+ylA!<pH+OK2?2*PR}@+dU-*iOwnlc?AK69Q&X$Y>n;tE<OU=5G@w(3Ns1hydPnN9zY$@=xDE*dXuj!`&fkx4^xOn?3psa)n&x8Dma^?U>KqUFvnt0uj07IZz<D2@74(C~jQ{(hqN${n!U9+?ewJ9*En8N}6Ktd&2XTX^PQP~zI(I@G#l+MR_kZKD<c>X8*wH`uB3HiW?5Ml|MKR^-C$<ipn=kNsMzpP7xOkWf-s29TOA9|CCk>8gra(dAm<vEk@GEv1(;gr|UeiP+Vhs6Wj)1mkAr<J&v@A?iS{1tih}#xw8CXbF+uigjGFxI`oDBKDeo0^gQYK|QFjl9NO78uI#q8gu=1wh+`H|#%Crp0R?XLxw<Evy?cPDMZD|&ctjI@%N)_^10!669ml5P<m))z`1!W5e$1KBtcYYUG&jnCeaZ(v%;F!Ogm)oG}S&$t*_=y6<b3=kOtIGfBGqAq{u;6_{yS?BdkmaK+`NN9S*KQ{b%6;FILUj>~2#7K*Oex-~h8e+%<?ssCkCRM-zHmK#7GL5a-*N@h;-itArbz`TGah}^DbZ!o@(rr3w#d@BFi7%A$Wj{g(l|7^i;5~(aSBqg-vu@Azk#|PsK(IHBCL6;oj{6T=>qx`7SIxUC((ndWjjMtgex->wM=<1;uSc;(m8uHE`CGCMGN3;|H2C~>ueI6}*uRifNCbzt>}+$xe-~32RQ>5W!YY_aK%wasv=Iz&S#v}aWVtlMI$yY9?B(85{V*E_0McS5;2yHMZZJCkSd={~MdXC`O^kwjrIKb`uGG1~H{*FuFnCxc>h6-Z2FS(j4LT)CW2-yMRw($_{)I|^;pjM;)$S;VEIC)M*a#<rb(pZ$<m$2#$Fw=M9fBg|qV;iXF%C+%GA(N{bp)hK6rnbW#eoKl51YyQK5woGCxy9NX5_>G0$PtRS!RS*o+c>l1EfDGSQvFFpFdPYIy<ZIZrcpWA+C7}O}%)~K0L!0wcm-tIY=ni17gX3YTeEj)dqES--XioLysLp>~Q}_=2&d8F0$hia|zGOW^;FyE2<mv*XfB^i7^<tP<&)dK&-=#)pJJ7Z4pE0ypaZnrEYtf2wk-lW#%kx06n1oG^j*&<PxvC(VdFxIH*Ke%>j&8%O~M(LG*|+T}Q=m^sfuX+$h*nQ&}st=yFKMvOsxH@}3l=rFGj_f|7l-%&uA!9{vm84j&&J$4|*^YSAY($VHy@S^Q~QE<!GUZwk(*l|YQ5sLS9kz`d3vlOqQXgo7uQiD_b!hD$@gfH7NV^TnGzwn0gLk+}inxz}uyitr=`u1xJ}waA%q5=)w~Tg6&%7kk2mXxAtYU==_^-KA)I)#Ea_|Avx7v;Yk60hcx~uF*Hi5s>_?!*f7ea7;eDY{}znkyo>U*%`xHipqoq3W5cY%S0X?Umbo3mPky2rKRuutVA9mw~=w5Fj8J`dE+eI=GTqq<ZjMyK3E?x2ZaD%N#roJXnDWBti*|%Ka^mPRmpepAmj%DR5ZId-Ba=Z`1c!A!NLqlUO7a-`giu0PX^M<_k-&dyL3*kZk0e&0ZUu&yBnkRj&6J3MWo3f5P#rD$r}Uf@uoF_U5tb9hytB!?8KdF^&7RKK!hk_fLWv3wUGiIopb#(#vNYd=!hp@Ii2V#%AB7Wx@z5W-iE))ty1`B>#p&V^-<B9*NoI$Q{z6dJ^7#bXuA5m+90V+&C8((Qjv}7u-F>ruRy#Qz>m3|2r6=;!KYJ6R5a1VoJsr{TAZBMKcpT+xaxENMrXMoU7CzUUZnqJ`&cR;4uQn8s3TwJZT*eLD~ulj7klco6KM6wHi89^X{f)fX<%L$fS1Oy7#RRfV6MV*n3Gkd&VsxO%`Uf0hClBWr0n`s{0({#B?^Ep_GBGx)Bs3aZa@w95o$lGEF%G63Rb(i*6clxI~|1*uf7i1l!wcO;N#JXt~`-TJu8gojhX|^sBs)IpM){yVscMZ<6Sr!kOLc~{Yqsl62eYW)uA4;$#pG$SySa6R!6^mO+5<D%fN+U)#2ejEMfo~aAM4BkZgZ2^5)p5ZSIa#^6Y9JO>FVPWPdUWNkBqK(rjJU4^J*RAHB>`+NqMLZLkgmphbjlIjL?5-T=g7juob4vMq^AA$vzn^Q^_c_b=O*IfzJe0`L!Up!)IhMa3seuh1TA#c8n9Vim=XwXJq&ZhOx$pA2d;8r&cWUAtyiZJP3tjNnfvq8R$mM%ZVC%1||+rbV-}Gc&BMmeozrEvm^R0tOb%G>=7lZs0^%2u_W;rTNfO=ui};b|W0MS-~i#B5Q?w0PDm+lyf*T1>k#@WoPG9kcey8!)buq#5vzgR0(DL2RA;_TaMrrpM4Y>p1o0u;lDzhD5+o~3G6hd+jW0c40<7BT-){Kal$=EJq)Jo$WSX$m_83|(v5TGSRX#~N*3n2sNt_umspR!k3s`fy*6Y#4c#xh)yQlhNPM}G=;Vkv{<IqhNLUawuO}F?+T{`A==xC7CiBkt!U=H+POlj`Xcf;NuRTDR@FUAFv<;P@1AXtbj5wF6gum67MFED0D{b<VyT7#ViQM!en?QlT8WaBN;162KSoFoZgn3vJ!ByT4Cat_86Q@9XwvD;Hd^K{7q;o-J)%k_<5P_9<Z&SCeko))7v#U%8nK9Y!N9IW=XZy~CHw}s4vvk78Hadpt>#450C0x<{Ke=T4v)k}66&iSyusgJ(ogcQ!9y$CVxlws~j8?ZY1(x+JMeMbzEeZ96P2kDw;=qDJ!ET}O&Tt3zy;d3bH(2Wi*eQ{=hlxsjm^SMlU(G=eS<_alq6L=s`DO=CZ^^hNs<XtK$&lqStFU`(@=@gf)`JJ35B|SYvyMSu3YS!uF0{o;UnxzCR-oEKC$~oV>)}a&JD1cMpQls=Q79k5=kj6&$u%^X%1ZTqxjIF)-)-<?mc~`aSnIE`q4Ig5`;7&4`*x}&?Bltf%T^|`{7lNs^J8ei`#I8U^K?}JuV4JC_Y$+&$HK~U%XTj<-|ZE%EIKw^`F*Cp&D4j80^i{J#UBZZXSm*zYzfh_j)9nEqx7e@M%)<cm-i!r=fK>;f`y3zXLYaJa=|@V6Yoq^qpzCjIkinw);hS-ha)Ov@xk+iy4v~@
?R6ktt2N-q-{Uc#gA#|+pNpyhj|9nC2OGutN;+m;HEYYH_=vHbghVCLh$(WH7f-!a#6-b<rcI8Qq)!x<)P(Il`kY}d6kFt>OI$g@(~;RLq>2l}S<vEbOGGb;fseSC3K+mCu6oNc;FH=?$}e;@W67?H@6ol{qD=dBns0{-e-*b5L_fRg(zXaTYJ(R5-2dE6oGP*6F-A1EP#mO1pFQfb`U(I025_eAv7a+b&&dClo{h6fT7Sh{ZiotkV@~pR%Rzgg?>y^+geC~UfZ(cyl|*rqN%ehrqK37;w~UQL=e=>~=2nZ4!MWU<-WF{6xF0qVs&e~4Mju6{4$zY$8|O7&{{VAa<gkV7npx(Y_-QIPhSXsUr*yr^YhKr_W)A!b9m4Yoz{umCI=Q7TgFBBXe5EOAFyEFjCq~)8hpY>f*>6HC@gA_kMqTmWSbj-g_fWnM8mSPdB&KKrOQqb{Cq&PsTw-br-@y&whoZx(!5RHj3xN>rcUIZeg#QUx!crRU^`&%*3s*mWQ~LiV@7FFrGte?<E0Bg6Gxlc;Ofg1heZ)UmtRs@R@|2kR^;@meBLq1#9MsinW-dICo>!g`Z)JmQ$mqa}q8dZ)aI>pw^LREY6cT3*I@sv5OhOHkZdPz>6Vf1S5AC2>lFYA)g6x$n>KHg}^u}h;GhYfm6j{<wp<tF%JPzMpipTJ{_2dx7>i@Jc`P+_>S4ta}YWMCwa&1Iu4VxjvZ%dY7-CS7@E1bZe9M&pL6RR2Wu`?#w8_Tn3ggHtr;-~p|IF3E*k<N*fLtEfx97X>CT@4HT=emSJSX}|+o)XhMIG4mGED2YEF$RbgPmk#-G_Sisp%?bGL57DD>$)PXZ;}i5s$7u#fz+Swup{<INNq*dm0Pzu-U04os+2%VwoX0MMo(c2XFt@Ky!XQ_VqU>XZjdyuCvH_+r@QH@c>xd?7~)cRM!=86t^@CQ-bCJYK3ek}U#&w7<`{u5;7eDR4|*)e(mv6km7fNVboW6kCn3x|&}h;aV5i6n>McUo)Rh!LHMNgRt(zZ|Xa+AkZgLmj1#Yv{d=OrSCw~)l#VN}Xo8dm3Z}!)#a(ppTX|YJ?-eJ$F=-;icJP^BtKWM(IPIbps{e8gKo(Ur(%G7=;6MxQU^29a=955}Yq##wNo|o9n2*aT4!T#EbK2yXA(1tPO;}5PaLY7UoTNdpCKxb4}vWAJM`J2rkoGn0|3M6Jz$aO8Gba}sro5z}1C8<u5BzV&C7FJ>8Wpsoj=BwS~?lCOlKavy_7qFrtpifAP-<M&Iep(hS14;>JlLTSs*4Gpv-M{ln@K!k$s?>0Y#aau$VDxWhs=3Hx1?OX4L^H_25`AB}tlo+J`LUy@Cny}W_*`n#PPx8R7lQpez(6w8lzgMbBeW?q`}kjq#Ds2<lkhOjNjvGi*lnl_%Qg$pJ~#ZMi_zs!qZmG!Vx=BklGTT$wy(z^Ro!}u-WtIFA54dPc_lLaA4x*OvC|ph9?ZHwtm$)nkUvHGlqpVd(F}8H^f4W2p&POKdpHH02$Up^#dm)vhS6G48I)W~LUGBw<|VZih3h(O`uOY>Uw<#cgAm%pkQt{13a4iZ9M_W~=XCzyM<LKqv>y09b5<&zN)9Ry^B6&JWk37i7Z^rgxz~5t;kh2ix_7I+;Ej*{iik8F5{bJXSkaXH*;i8AVgBY?hOLce1VGimSS6e85KOz-tubSZ!3&4frs8}e?<`%;{aDL5^?Sn|sz#z?Yd@Ke2Uo+%0r=W*G#U4I$3cizIgtIZL0p9}DM{<KS2N1(g@wKn>>fsRNYVL>l*ds(!zkRYBkD#Z6(C8hZ_o`DKmHeZnFLUPAcrt|$I+|;z=5D~tS`r(!bPVa@L7DXbOxh<oT$QBSH_bpB0OL+wA=^c4eW_BwW<C(0_%Xe!Xl+7!<`K&R}pne6+<KmD{c3YM*>Q^S`qU80;@;KP|txMGURg~{0k_)&qlu4H_h>0JyGtsh3WJJ=(={}Zh3S>3$4%V(e8x6V#<iJrH;A|FXqY%%eljIZBQ<SzO|PCbL=)O9`evKN1V9SnUq5!u@`R488#(jys^H&tP(2~rb_k`PgsumrWKvg==<9o?d5#QIRir8>gym5P#Evv+PArM5~`?^e7nOvossTjfMaV<`m{Om+7JE5{RR&jlg?`^1RpxG2prZ(&DQPOaAHyBtRXF-1P14`YVCvhM<n?T$@|<T*t#NIk#Lefcyxj)*L^tuBOv#>;1o*0Uu5X1h2;sq&Ih#O4fZ~y8jfgVsZfy5bZ2fMkdWzFIX8kqE^MJcPC}Yl27$(X(NxKKSVuMWt-E^JpmV|tX(<qOVxLg!IUd9ucf5exfic^H`+H)K5>#;xX%Hrvz~Oi-d<1e=#n2(YR+j<GJ)4$Qudce}t^p-duaXacz>JRuzFe9Dc#2j;nmJ2D-M47kR?r-#>g4()VA0g}F2+qNc!vIdw$E7zjxeNcKYfS=^PQ@hCZ%!AV6EGYAx=NhpoNVD2u9awL!9}Mj+wgmqg)akzT5j!Ag773IAL74%w5u`T~Z4j8s#h_AxIa*NBR%w(3A-#Yj9kwL!;Jylu#W-Vh&g<4udLgK%VyC)_&|LibPPFuXt%VUU3JH^$DhUNdo*?<kfni&xu!tRpp7m`?tzPgyJ|G4e(GuA}4=m<{!8^WY5cy#!_)En1PtV-j=m71d-|4Zzx4TIfZUY3V`}<L2!$k-i!`qBl8`KR$7PQGA>)Np^0}ynrU+1dE*vp%~1{jwh{Z*J<-;agTEK>jQ7p9N;=5k#ohhBKv!G_K~_|msq-dG%K&oBxtEWm(N?Q7@QKg+uUOqTSjxrzI(;d+ljzn3aeW9j&9n>Z!$==^i>b@AoqA4vNG+wklo&bTds>XH^xVyUyI*Pk6Xtc#g=e|XF<f+quRUC1q5^4>jBYh7N!~WSH!4D{t<U?X2Vp}I`^VPVldOtdo>5r#H>AAQCeEbqw$BX(f#8MynKqfr1jiZcGt^q;di>3&dnJiyvA>qKADlNS{Mfz}N_EjOv5`t|>i9uBWd9m^rzGM>z6!uq+jj0&F<P&nS6~OKjS^v-4W&WZdFVgZH&q0lHXiN_E8%&%!H>8Ch{Z||*Xt}%8;s%drkHC%9+$Nf@_gF`twh@MEz$r@ojnmjx&RMU1P<t|7)Q`rRR16K;M!wmE`ZQ)z@T>opA$Z?*&(;o;gTx1%5#|==lZLd9w>qb1$F}fsx(JX_`TdtHTr>+IYhzf1i97?GR>$im4ysr?4(A189?h`I$b`os5{WLiJqwgz)m?8b4zyUBiF8|wDXm8%M$-1UPXoH;$QNsJaH<Ypz?Ro&z;wc(E|)e@sM01dfyv}e1^hgE7+a7NL(Pj27hWlo9E(`RPgAwC+@^_N*r{k0L7~Rv0`HAgp{q}-$#qHMaCMl|8i|dR*7*WU&=5|b28}i?5z4~Sunb%b-%uwPZJHh@l<_S9}GTN`FGfcxWJ~~H=G%A{k4VMgKU*v=G`(1z(9T!m;BX$lF@3OYf$>=vu7d||2hSqK6mbWch8w1A@X2YF?jvI*F&G+;BvAabodhxy$3;8sae+?%b{|Z1_;rq2g}~JVCcpa{)j>ab^_#HH>(hBqp8ZzBw`0tN1VT0YH3>c)DbgQP@VUlCHc!m5x3!70kd0h;pFUQc;$t%fk8Nk5w{1UyZG_xD&PpPn!a>c?da;z*`pX<dZYg_oHyLQL!7~}s6WB?=r16FJDveupUi@0ri!#m$Srh^d;K|U1RRs5dix?BDD$ShPY$rUF!sFd!hy=E4CE0TE_Lgval{55D&o!I6wY7Xg8UtJC|=9|VzZ1=jW?|}rl(x+B@87o@qMpK|BnA3hc40lxf1sm<M(Ftb~UsdV6rNpHiPdOE%Gc=%kDwsnkJy81AdtKOS_BEutjJmz~Jd{1LdLm(B0{$kx4BvyooiG)fhQt;h7r@8OE|QR8;Yn6)t{|Rg|=gnwtZhd8RBb{>iPf?c_5WY9nbwhzLKuOa=6`z<#DN2(R5l3H|Mxw2>!BBQ<N9(i4pjF!)s4d>MIG3t`2}c{75cqBZyD7-iQIRN^-%IQ6}F11zy{7M!Q_WZNj*
f`Qv9?cUvy6@+VSEo%iKzyysryAwmKAL<h@;i+cmU~b7Sgl0=2>FVW3FQ~|DX9k<3T@(e6F;U7S0wn}~Pl~D+9}oWByomoVX0eHk&eh#Au#3^D+b#HnQ<<2~=8aDG($*!xI%R3{r?d6SY|mVw3PFoJH|kv8q!`=Hx*y9b*052^<b#raA~Qv0gIn`zSZNWbGL~-&#2fk!)6;*xiD1JiW~k^?@}-yr6LiN$sXSVMqeNbHtTUS5rfM>Z7M%*Ywh^?qntJR016e*xpRelj+x{cw!<~wN2pz87X>%4noY#?&D+sh-FzeqoLerp(?1I>QGqr?0n@^WJ1(QkfEj&8=`Y%ca=_gN{{P6GFraX_Z?b8qM8L(HS$}F=18jNtsOipx))NDeTb`vE=gDH8wq!{JE;l70s=Auu)8V$xjGfOerw9cNGs}`(ufL{x>Wtek$`<)TE#|<qtAy%w@Yb8!KYZ$qxjG?)N5=EtI8(_ns{3C=^e-KvGi7<kiC_FNwqD%glxH;8>lhj9gywpCCN$KmHDBYHaWd<7`Ip-Lt&h)-mT+wwcQ6r<ARSHB<l6T|Eq<Yth!44vJ^YZy>EvniAF*^qUE*ak%R>rEWalrJM<UFKGfvoamj58xdWu}Mm<aR-sN$H@L`d$1ftHfeVu&~+Gak`K`82`0brZZv8WJWsF46J!J8ULj)S3eXO7?lE)%7f^vF|xmYfAa183u=&^fw!b3WN#3Rc#yH?O~)H3QT`EaBXMsXb>X7k9l&(SJ;B64nkfSDYVra6&55*PFJA<H;JOXBt=OAPIvK^LK+8UU@13FgN@zlKW<bN113f|Y$J&R$fuG4K%BPy7c2t<7+`aQxFjiNvRrC_>LOq^$?n*3=-aQVJoMD4P9LjchSN;S_be-ZnP+M-2sRUliRR+2;)s=Pn$j2+g0HVsz05w1q>ylKr7LeN4KVvowDV0~_x6s(HOI!kWo<bP}#Q{^K=(E)oCa?!yx464dVV%?7dzEHBe>hE6XKP$F=rXC>p7PM}dW9YoO`Blez)u^h&b2$T0P}l{@LH*r52{ec{bHyrh?vMc9oz_Q)Efl71=xJMIc$k5SB9fzzWz70gI{u5P#Pq+a?mybS!J>mbZ<3W*t=-n@j8-WJPKv|own@x18RBT4xeQSm)+P8Fkk?GV{S_xOGW9HP3SV&(Bl?IWNs=`_m*%a1XYcq;B&`w>xR9_52GxLI2fKRML;=mfm8wn(T`P1!KjQF-)qcRHIFj>@iJFkXBmi5)d0VCj;%jFFn4Hzu`?%_MVd*6_d0`?aX*Op(pv7K76KF1?N&_JG+SoV+2()#*<@}i%b71v+=w<6@0RND>-~uV?P9V$?FIO5yT{3;ZK5Uw$2e@=nwRJatN258z1&Veio|>`E26XAtuoQNBuN2r`M}cwlyCrohO&}S;A`-0_xR7z(Zvf9&*x3}oIu3ZZFqZx74O%*FPRP2!HplMX}o^}{F8&x!B~Zax^Y<I9tkIAiM;784<-N)U-y_5FGhTq3IoCLSDK^qcU7@Y0h3dy>Z7C9M|iGlTUDN*t56p^?my3`ak#NaPLbvVzJ4G;x|FU(-gNjI^i}U+V|^fL15pv$<<0;OleEqo1Sh>`wdZ=L`CaVLi*MU|zuf_3ll3$H$jl{7OejOlFANQ<c5QvvPKbn9oU72LDmY=0^#(oiVFa(Vh<B@pVlxF6#x+EA<LAmg7(!Wq!mY3zf5;mw{SfkG5iaiN^?)EKu_ZILpWew!;Q<$5yAu5G;8D|if8qUr+)WH2iDUdWb=F8$S7c%Hlfc)tb7LIWzF-ki$ehd1*p4?Vb&7n0lk{CQtF8@?#o-#%bVdbvJ!|{(bi;-00{sn{OtQDy27}k|s|80fFx5jA;lbX>CyWUCK`atu%#7&rOxaiJBaW(ZcxC+sX&{P;ux(;jk>F7K($?W=7x?!2()x9NmJ9j}35BWdSK;ynzx62%#8aP&c_aCT0qQc-AGyH@Gh{k;3c^#^+b!m}5BhvY8h83m3w>V&n+fD=Bxge{Xmyf`x~BF_K!@WkV)zybVV*YM86{EUlpXolY4cukoX4@9z1S{3-CJ7~ybF6RAFd+4eSNcF6ET@>aw$&osaImyxhNjxp@di3HR_7i(X8Ibv?sB71)aS-HdbOCti#`U*O&1hFlFhA%#3%AB!J;369<BR3nY19RKKT8D%j?S7pVWql9X&8yVmx}DpB{NXVXa|qnpeS0oP^E?JB^!o0ScQL4C&P8)$N`=lxqr&CQ9#q({=`*xNUv9d6Zr!vkThCa+DJmH&xIjdA#AWs2lvk)gJ59L^3mp3DO4jz<RGeQW-yPDT+sT{MA;MG1^STV2M_6GzLpv!S#0x;_by_@n5*;w$P0cZK@_vpK&FABg7fuf-Dnm9$+o5JCocJT}+2UDZBge0th=u|x>P#F)`Z6<S*vOiiwRKBkL!pujQSaWW!p*WsoiERc?zb*MXw_Fz4;KK;CX!ihm(C76ZCmM;WcgBDBp96v~r$9zFLWZ2686n{u+hJI{u|A6^ndShncam+;Fag<h{ZeY9F5mjqx>YPX$KQ#O04x~I$gTRrK&H05n$U-#Q;bSEK%+PRLz47-dB@+w~rQoM}pNi)ESFQFQSNK+Tt#{68h@6gJKic56lYD2?C4u(;y3y%i5b*HQ)ysj&-C`F_<n5iQbqRu=U#Hoc;o+P}+I^hoH%k-E8p8e!x_eD_a#BjpjH|^~GPO%P8-AfOa0mh(1|0c%Q*#e$KpymhTzbP%d6(mC)?)f&3yGQ6=bzi$9%VCk-Wu?RZ(32tp#cl9Nb!UyQ}rL^^B`slCYWRO2@SpF9-l7)UBfjPLYYl^XFuDX_A3y%j^IKk^%utBa~j&<sH;Jxb!`*@l^0BO!AW9`D~3Y+Iie#8Mx`p3sL8lPw^!76Qs%N%(8#{Wc<2c$Bacuby9;uVQ(jdHNePD=LuAe#v>pk@q3(ai#6`HUwnLt=9SV&mPz}>d!I1UhRiK(gMo6C1`ejw|)7EPkYzIfC7R4!Dn|S}~)ald0ZhK;fcw*hRw+y|9$B7qyxs!-gZssSH*Q$HSU6Ch1g3RYXJM<XyH|C;afetH?NiGYK0GZyp1JE%O@7H@$K-3?%(a5_Us0^hD(bWLe046ilgb+qAHMu;4N6vGKbg^b=;<Pt^8$`XA(@ct<SGc)C3-XDBSdcgyd931_;!4!Jy3E;pqY+<H0may<Gp>I;ETL06V6Y3E%+@fFK#uJ1h>c^wKlw51YII*}b$IQ1c%c0mt8t9sH#+D*cAd}p$!nJ}cXa(`xRI0A#}iVPBZ>DJG0_Lzpvv-U1#*|5D)Wjhfb0|gDWu;jU~c9;)S?CTLSbyxtOKE+p;?&CH;N4TmXY*R0KPl~^8-9?@S28Jws!<WOiS;*OSta*yCOv|hV$<Gq6k^d22hZQ_qe8h2Oe0@%t=E?g^R!FhV(whD8p7>(onUpO`&}&n!{kaf0_kN)+#nRElTRjOFHAnf|W@7+9(@xgyc~4Nm}bGvi`3;xeV(2X|1k&%h_L%uOInN+oi}6WwL<vi?RPP82=cBW^h(t?bObP=6ibJd?rnCh?D1B6?xuow*?hkhh>XLBwtfFJoP+_Hc97gVj*o;BSe4vd(!c2?i{<YDRB^L^@QTU5e!3u>e!V^M|qnvK?G_}eM|SWM6^*!C&#`oO`OpN`F*Lpvk4p*SA5!_Ec$bkV3=+s3CCG*RTSEG;&3ttp^R^1b%o*+a8m6uC1ZO0)K9Dw;BhVl=WUmaXp`{zjuN>8HCO{Ng(UobabMHQ5e#zxKKp?$Bs729Xlm!is(B7t_R=6TiMa61;z@79#>`6n>OLe}ZOY?NzbTu8J?4(5O>)ej;+rLZ>A57n3FMKAd0sBdj=u?Jjx|O#^cLs=@p$*nEZc<j{|NY(6MpkHAy%?qcuY@`Vh}1mZin1sb$+JQKoc`1u|}u=lw%FH)$0j(WdB@{a?epmB5nL`3wtbu!X2U&3>`sKVb6i!`!-Ug3acl<Bi6Tde!B-=Kjw?_;DoX~9Ur++_#w=&uZ9?jQYlEMirOvyb-B@+M%X(LA|9eVQ$|s~+g*oe
$eA)(T<5ZIP-;!NnpJz53Y=XQ@(e-n$xCM%W%{^;$uz*})xWT5F6mN6umZPlcK)kqpc3~-+=*<Ig;e8Vwd%KRpzkQL=HS;j<%4k$<EG6_$K*$~TZ5zR*|nAe=APPCCM6*yjzL}A+5y7?p4*Y!JkmP^^=eLc%Ak2bhT&hD1<f@zs2$H1z62*QiKi?S@=)0DOtC4w7lSZdZ5u?7XWgL6W>8zp9)1=DPVxdhF_I&wy{8o4V+#wrk$PI?OeRyDblpIEVvQt-3Be?OYBs8NwNIghzE=0VV<x%UKOeF60<$a+XmOr&DRlIMv<B76?&mMR;+}%`9%_CI<hHzBP){S(Q(^!c5#^1*z#C?5hfV_rp?1phw&yR(ektR6|Kh;AUE0s*g5)X)1xuuTjlE%UpiBySa<>a$cOphj_a;d$R1-#QfFFQ*34zq&;5r|fad~;YC6X=D%2ICF9lgAiH^n>R<)(PuzVkJ-8~GtO?5ZG%0xEkDW8nwJ423%HgkM*5)zN5v6hR`EiLg}FL%jMt7?Gyrth46N3nK;`p-*OfG!qa$(ynxkQpS|@>pLm>zw4+OZ3QmH+>ANHJtCS%_cBYSTa&W>_Cf#&piALqKa|rJ_X9V>`ql~b#<Se;avqulXu`!dZ|1O!NN$->+EC8<t<y>!LXl|-aInEC_V6KMgFhy~{VpyA&YeIHgDG^E;cC5(!oX6`2ou~@W)3fGB?qZdFYR2sKGHFbhp<^5>K9obwINRUP+Y`SkF<KYrOvu1D2`lwW4=+Trb<7bb9LL0*W!RM2Q935lx@E+vxP0)CXxP0$^Dn+P|+-<C(S-c!R5LVv5Sqj7JCV82jg#@o5*}^t9*I0C#0}aeRIE5U$!MoJP&5)9vo+$j#{togN~*FyrgXQv8)^+Yr*;n08GJd#K$o%Msh`)>cFR#f*wK{U;v{3?!8`^14ymrOh_kSy-ar+f{9{qW83^Msh;VXQD0s%dmow&mU^U?UZ<0kQktp~?v<6Dr=_$mXHOP@S*nJ=ezWciQyB{I#YI!?n&q;NapDq*zQ7mJS&{1j*QT7iJM0M}{AgJ|4LQaA12E-KhKCjP03`N2-|#2SLr3QBvg&&o79xJR@`s`vVYz&_0Y<u!O3E25E3hRFUddm2z{8XlIK<Nw53nINhm5jvQ%{nFanftYjV`9xrpoFNt)~n?pU4b=-SU=Z1e)S$-PjghpX^xzo32$N@W7uCwj_#_pi4AOXT`2*1FTM&mWMcD%BF=hV2Yn+_=*!LqoDS#)Lky4RoB~GDo%?2rzzV3CZS>h>SgPXsE>}fd^1Zoo5z<Z2C;?}Tbh;7*#y!Q6SiYNBd)8ogpWt~0-0QvGgmY^aVa~Qi<s4}K+XnV$*E4&eH?hbTTK+2GIw$IZL{AwV|EykgXt+}rxS&i!h1Q68=u(or2*#1MVphPZ1<vr)+1jW8&Qc8I{)W6st~}=6nmNWd!)Y;3`rSq`L7mf61J!`z`z_oyzR!R(I5gyX`qHFHondH`Vn2OIMrqr2t`)16ZFW_SLVmCDAbaRrMgo29{c(0KP(=UEI1hYG>AQx<>t7GMmYj9kbtifZ8%RlqIsC|D1s<$fK=XKg%2?I&W#<4oHn?pY)-28Ek&m?yw<HEw3Y>j=sy@C?_)T{{YVkMb0zf#@m=VZ?lL~31z5%GH}e%9$%b0>F{TL=vr1!J1`uMDerX4kM=WoB)J(Ma0E(?CefoRVpE=Gnl$Ob!_%*m#jP*Q7TSZ@x%^PfvXZ%8T5=bFVX;Mvx-Ji{mH&40FDg~MBh1S9z1?6E9{$#~)=aS{xD94Spah&ZEjywuN6#9R?6`{U4hO`rriETT@BzH$84^f)1dm2e|JKgNES$XktYk2*6kjNGIYx2%wLI;gjH_TngR9!}|<NEp$$n|d0(!+Onz9{@vmmeUpsUu`ZaSOKEn!>Ci<JpXZkf-{+g<7Gu+Edx^1NK^6lBUl~Q`4}iyv%eq<Sh^+6U!($_Ve7aH-8QJcEt=avBsXTh3d^$I$pp3SmB7NaDDDZ2SCk!r587&G6_aM%RDv$bKAjJUXeKvMZ!@i5u~W=CyT|k#;&DaGPi)!m=oV)fscAlZZk2$!l&6~y04_U{xs@_EZ!J$u`=P4bZ*6yE9wF(05NoPPof~6q`}Ap?N{mw6+5BczWbw_4nVI)AX@=PB@o>3h(I_e!ixu==1i&?mq<5(@2C3jR{{bUFtj@ncwE3*o}0K&HDW{1Kcr_>_+(wDi=bc2NiNH8YZmbv($AcDfBVo-y~@D9WdNfc#*@=oa|_Q?i_a;eRJE1(jN*4>@4^E0n4g>>+u8@yopS1CR(7w(*lrDw!ML|j_UVUVX6ZmLcsrhzV1zORBJqY@iAej;(RWlHkm??|^H!U6u#`ENBE;#fwSm40u=gQL9?vkvIth(bmJ0O^Q>4L^Y89hdv#{_P77c9WL~v&D*)m=QsU+th2m9TPompYAhHO`G-h;Y&(u#oqKl2kXqF~)k?iD=fbrtgH#|p<PRrL7foi=JPS}*c+T4Lo06ol_&&l;se#yjVX?sc=1js)$<8P%`DD=DS14J)owdN_81xHv!InY0h47pTJsk=J*>_q8wNq;;iyUb2?td91tYYV#i0!O<f#*DMP5$2EZJ`hw&feRQGSZBIK4Zc8={=P>4zxMVlnaK&vBDlsHxcw@&|5_MEZp_EE79Vm=Ey>o!uePqFjqzS%}6=<!|K>n3WQic4d32ifwW_u`5e1(V2U$;elc0bPBV_|T>A|X)j>uzIvXhT>jak`?MB?{u{ZPc9yS*=pJz|HF!+)kdh*FyQPc~?{^eQvidl03E-mZ<1EEoWnvAtzoYeZdo*TEaVxPRlBhfvph+?gZ%1m?(GR`Nv8!VUUM>wusgQKhJ<1D^qhCZuDM=U-4TgXz@v5&G=PVl(_*4A%M)O{ry{#6CYmIa5QIgKdkt(%O@lyY7_U5252G-659_*5z{z<&Q))WXJ{|A>P<ZLJ^18&JP0K8*p)goqKBP>bjx4?ucrsKpzRbFC1che(V*H$I7XUB+fjD4vXu<=!H4fch0;kuQce=y!OvStYV}<LPw<*4G@x2NaLkW<&DNX<^37vr8)+ms91N}}^V!+jPHg|IDzju=igg_XVe@i?=UY!$5*i&>+vI%t^Cz#k`Iu(qeB~oxq?QDO)lFQIHrH!cteV!@$v}Vq8!e2B7UxRNNdPvAWMm|!QIF@aoXu61)fKN&#e6Et#*c@S?YIaSGK|Os;hZY~ydV1ZTF@!>TXFI=ZzIYfyc23D6+Yy(?o(^-L;~HOO~15G5?jpOU)~Iwj9?8<tu<R+jwQXrnnt=OPm&G*Jm1B66sy!7IOPA(=)&3$$Z)#a?y2NqvcfN?kw8PTL-!mQ+4i<j@P*+FlC8ex%Rd`<m1kcMi}9(}mx?V{U@CuugFY)F%?8Cs+mT0(Y3+fOkTpp0LHdsJ_gPLozDjdZha->Qn$45!@u`Cj_=BH9-_3;OZ2K!Vz{oh+I%@~J8Mh@#S4p48cGyb?ykdHM(RyJKU{gJ@<S9^e?r!0O(#%V{T*%n&+J0t{H>jX=2Nhl-J5kg0J5z=!@#t8HqWx7yhON$l3+Dsy2b3!b2*1tK%Kh;HEsRt)AacoBUrBDZ`45-Q52)~Ebv?yaEC4YBZ0XMo5<FQOpnn3PbyYYmJcwUubDh*ej4HL2^y{oerwJs##~*)ocoCtqLLzn*k7csN28<aen$`XY@u}w9*&>qhI-Ls3bsAr>-+VYw3*PO`wb3tPuu1GOOJ=lW@%l>JaB`uUo0CFjy@{gN?ops5GBav|K`m?X+3QCHoU2x|h5W<6g+59I-<})PVGn0w!~&j?=@9%l+4;(`7%oJAepm)U!fqN~yV*LfRRRg$t_Af2m^st=%fWM&w99K_eVbIyeyFl(EdIfiDW|CA1(DgQpdhIHkV3-+sv<q>j;Iw$9)PoQwU|)9J88el#+@m)F!@lq7ngvtf3x*%tU>Fx{<eHL8+E?uDMHr5#@YXO)<iLn&xrs&Q#FxONg~c|fjj~t?Y0+6p6dZSVdi_$JvzLOTQc;ToRRA`8F<`p8mv&gXGcZ#
VkKlA+H^$ZGG5+wSbZKNxNXm~Y>hn4^beLrHGxC2PtvO4nHc8>y(1Y)2J<c7q5%tpXl7#4Z;EM22iE#|pZC)P!0i377GvLpoH*prpyy>H6_t<`*d0dZbcFxWl*BZ<O!xJK0DR}!RDK=sdm=tPi1~{U-6r@M`9ZEB`tH7=KAuN8N|(XE`fc%*;!u|ZTa6;1kv>V>nJ|c~0>=k9I%xlrsVRJ?ooQ0<Ocu+Ap*q`NK=t6~4nT(h>3oPE7OwI}z`C4NkptoO*w|LG_$%SQ2mDtp_AyoLMfi8)-+BJ}+-xP}kN23^f-tP89e(d^kyh;K8S_Dv<DtjqP};(ok)#bq%~~+^A72E3z(C1oXn6HA3LqGz(LHlNvG|xI|3BtX5C0U$%BHw~0XZFOcd?t6J7fcbzyy;?#^ol4(sRJ3l+$h+%3?xL;f^CbUmTyun<`Ig+M~emsW-=37q+Jgeb-jJ?ey*}WRp|MpB{D=$)JZ|;j?ethshFJtZ`qG!nJk+u&q#!ntrosN~tUED0|m@K61fnNJE9DozYf{lwS{>2nb_X;${n1dG7M}T!3(R;KN^raE~G7PHF+BZ?&ClFtze_+UCeuc==LH!MSbrL}(VmT|r=jAbBQFi!M1|ql^c(&}5A2m}9`}-xwcmaGnZS6kY-b*x3+c=cfMtIU_BTtF-b^7NKK-hLaAN*P(L45o061;d;F?HF_+daC5pJ_mNA_i-kfGY5h=L(9e=7niZs4{2wGD%(ev5!1EhwmV8gi!aYUzwwlNjRtm`kJGH)Ma}n`cEOpaj{4CY@MG7B_t`s7?&n5LGQrHnikZ1Z&9Eb&mJHGh<uM}3}su1#J*qyJR@}#BbRyQxy9C0iptK9l4u*ssGCjI^X<nh!wZV)qCCO3ScyhOYx=;qwXJpm}v^RN!>xY8UdhhJCaA$V@A&1b*;A-aPO`McwEZ4fW^^*Ttiz$mZ!M^>OKdi{ozk4b{S#mwL7ue6m6^Xo|G!U104)>1DvbT<~G3X#I7svx-bYo~!!ZTs`}DBcKbTMw}g<w<BbGe;-%o9!Sv|F~t;(F&so2If<>{dNr+Y%hAQ#b73c_$)0)tJ&-ErR;XHj6CK_Zu_U~@uXQ&y`<G;)n6I?3UE!C!t|T4==<OYWvKnAD{@l0KoFIo?=3vgO-ke&eQ*$SO1u+^j}T1r8k!PdPfHpdz1=eFB*ZilT#0WMK%f|+dyDo+muFwHN7k{`hy})Xu;llaBXNnptKO3_o0Ph4?<?>nL$Ipespm3qwh(_W^xn6(sEXd&5WJUkjul!P_s>RgebfD@cWw&={IaGQDf(CQ6N>0m7C*3khQSaS8Xz@dUzYBq8|$9=Z*OV6Zf%fBE_5{dw&N&VPtBwjyTb=p3B78V4dzMuP+4~xFEQ4`K6hOuivIJ#$2l;Bs`UN*<t-)Ott`-BQhgUjf$WDO8?VXx+&G)N<Maw#!sP1V7?e|4|INGbro0d*u|;>~#Mr%0nR8UX`oozOYO!!XgM!orUv$2m4@&c5-lNy@(mtqdl1IHSCh0W97p#Glpzp|dL{l9$t%Ns%!z>1>=Uxu9($TtXeyZDROJyQhZj~$KSlu!Y$J*?`STi+MPgF1BW*08*OjeIptx?HeFOp{VKK6Z;uV2b}peB-W>j^!k=}@tkU;oDwjBwJt9_nKTm043;v~HA<u0YUgFVN*i>F@""",
"""
001FOfA*@V?c$*ysqQhTcx>8}pS4vYdG$Bq*r7dljom~u7C_ER#$oe)wQ~Gs<GlEsJOaW*A^|sQ{CIMV{14E^HNsf@hEE*JR6|C2G(j`_H~bCwL}h1}QK9GcRg(9k*P0$vv-fY3eu)SVE@eDkeA_&}lwp*A!ZUf*U?U-iK=WxAXZkbHLQvZ8R<Rh5Em3x=`CpOnFo*YmZWdfF@f{fJ_4$>u&N1_m^77d&Chu~+UnxiGyM3=uZ%0yrX+Gu0N;{R<Fg(iwb7QgOE71YnhJk2(UhgStjyo&*%7F(qNX@2|IMLLNI8-x>baye93=3V1h{*!&v?}oL*Q4&k6Wu|EtR9VN&FdSs?-?!J6Qr~)y(W`j9WMIh%jNYKrp;pW@c%R~h(ZlF*zzddEp+@u5fo_qG}+{gB8~BQ_tanA(?~rhH0?W6NT+H++B0-J&~}x8fz=jo-u^hCZ4U$noQ(Y7&C(osFnkiQHQ+@INv-;iqX7ZB^}Ma5J>8wKVaR-vc3WQ}d;9c44PUC*>BOn!cP?73Ul<fE0B`~yMFlOcllI|R;c{=nx*mKH-)-zvlc@If4E|y3W)rt#pDuAx*ck__Ipc86;CvXUe)fR{Gp-*PJ>0GPUa{Flv`5PZvRh(PbRA3YPpPx2Uqc>hzGH&2x67{2iSBOcf$G)#PF|34p+aef^ATotc*5^t5=EX-Z@Zc`O3m4vL=u<137biDD)nIxx7UL>19Caq>XlJg)P@}KcZSG+ok6WE-*}kr&GJmGob5oF`+Us<;Ng;lAa~sX*0A;u#x-!@+EG8*KlLUfIA8TEDfDN^NSwZHMQ48GRQ;oEsKRX0i#YOaQ&3By%;eGyxVS)+G9$0dSHp`2P<-myYkEJ&5|2OfTVTFzU|mj_k^4wT0r}?sK!7J**pv~GoS~^gkM$V1kXpz5Ang+eJaAPLe!uP}EqfiJ)ugI%royrmo-4l-HJzv?V>ssK=qIzL-R{nZI1VL@xK>$RxnIQ+v^1mKPmQsV#I|3$aZZZZhAhEYAzH(~-A8m=$d4a5FDBVNN_><tac-3Oux4?nv~CLgQVjDboDBaU<XMxUKE=JQsV<$C#$#iJfm5_YIew1jg-~ttBP;cdD$<j!vy`{`jg3}6xXaD5mc;Xl+O#$ivrj*scVx^VgPvv`mrX6kUsr`&m9GDjvGUjNki{{&Y-B8wIy4vVr&mlc6hU@vI$xk`uQTgz-Cq&JILi0S_QOlmp18qN*qbm&6!3Lz$-c^uPW$)0GtNd}K^XsI!SY~gKxSCtOK}2Wv$}VRuKBzM8j39C#Q!Rb0+`7L?>1#ypn?uw{Wt@&g+)c=O8spcmF=rI5|V<-C%i85#YDp)ikU)^e$gdmSRr)o3s5np?C2aSgbCCFdgd=CQ7GJ_*F-wCLtMDl#Bu{^D5^#SSKJ~Kj+@8dy`OA7_H>N*v}wpuh1yW+;&~UxBCAAIV^M~>&XWCk9{WOOzZ;Cn1MF*y4CZm!8T+K@s=a#iOz$cUz7jh7VQnpF#Y=PO!eb4Hka{SQAmceD-YCI{2iz76xjmC#>D5skw9!6`xG#iLwU7oJ0}hZ&HH_>oT?r7Nh2*U5JT!lx-@x(uZU!||(bUu+&i+!WH|+4F%{q&rqfD2YDN@hslZ!7oG)n~+h89CWnE3&8RI-l{lew+=e}MPa>qY*Ig*Nlj|4xlWCSmF&)m&uCE~@tL#9{U>5NdbH=2>Mp|Mx!I4NiKH*@}`y3PG7TJ^GXQ+jW(}00nEFn;VWTA$=W77ix+bSZ~|@Dlq#mu6xElMqODR#ty$pb?RW$ARzR&dR9Njfl=u6v72^Y6vz2`=@rLi^2*GGm|+N@)wu0Vxh!MxM=ItDhmQr^DX#g?e1u8hdp!r)b~as0`+p)x4#nWJjTK&JNMz`oU?2)Bz~2mVK`=S}HbV{uHcT`|>G2|K45*V`L7;}9>`MVC4)YF%IA?&@#t-=xZ7t#PB1dhcZgB<ZsqyPne^XCG7uVzPf@a!QkNrjzS6CLe+X~9tD0Kce2Dd~DJ3dIj?{dJnBpv|dVLC1noGAm(?b8kj2{A-A>4XS7oIql<Y9L;>>y)ca444JPX%2xbOuDy{rOaCY!pO1eF3Fpg36oMYHOc8BbqLsSRE{p_8UA-z4SKSc#D7O<=Qt7W)mv^_M>gk<LQs=+CsG{Q>m&M5T;4vrx;IaRR(L2HDgPV?j3R^~a<3YC+FR`(;|?!?{4>JQ3pj{Zkp+_MGjRnen|YxUVqT0D32Zs3O&sg=oh#kmM(Q<IHuk|N$^qRJIN+c$c?%-enLq8;MA=k{#ld}Z++>pzIR=ENE#S2&1PeR{w)SZ8b<CUtc}>`3n&^8a+!4o%0VUzieroVFhJT@$-DITmF+voUSKXJ7*SvF`Sb$Ta$fLuT$oo^7oAc3lSBXPJ^49m7)q{Zho?fs}>Y>>HZ)F$E5Eb*1hr18adkbuNvh8^Zl#|cxaQr58R6pv6f#(%lsjW7Oky+I@mj#vyl=7v*m5y*0pqdcv;=*3PfuW%@YmwdRMiwEp5w$Xo&uz1Wzv<lDXj7sv5;s%x*+^{dlqmwU7WI7vV~CiMiW{@QM|5@-NAN_8GYH0dczb2=aXe>eVzAJ^rr_(s+ESw-wu?FMJ?Z+G5F`3t_Ju|ksY1S&_iaFyJ1qTP73s<eF?-vL=p-Hxn9?uW5!s={aJO_UYfiGSa#Dzz)CexPBn8^mZf>-SFT|f7x<*k#p>J+iu{TJ8cmRC0Pwn4}`8&o~&X<Vor{-=^EtW+TpCQc~4Qt+<&oYW`epLB;-6auh8i#~AB>sVqF4B@eT+-P@VztIJ?@$R^=Vh2?FN}V?h-64aEgcyN3;0d8_tDt7mzHMMUcfxcq<1CA28V{II4G${fHrkzFo$YUJ*@nmV!7T5**zh46_<ZP=BYAf{M6f27`D@3(vH`V$09{35%S<%drr`#a^&dRk6;+uk{EEV;C%#?_kmG$BQl@#T50Jj59gK8tesAH4e)h}UI&{tJHxGWb2^U|r@eNCW`)m-#9<!_M|;s(oP*CH#EEG#_Jf>rl<Om!<J&TuH%^l7k_cbpFV*?g9~{Uqm$z+`r4+t=zO7z>FTGRMU2I9H{4|u?pip6!bZ5ucl~D3OM=xz&DrWU`g71@y+Of4%5cn&AfR;|ZyvMqg*tdH9Zhw)y(&cfFF{h9b3vRL9sHMh#bcw`jf{tswSUmX4ZpX*86h|%<<V&k^klybT?kf@@M%Bc4P&`Ge&GLqQ6=f(194V8j|0MCNuVYrOD(O;+*XFAFz1;X4-$Z%*x^KK|`gz{$@Mk?4FhS^bN^4)E$qt9fosD$Wsb>e!^mj2c7SEW)%~1"""]
# a few-body approximation of the average of L, the starting point of the search
DATA_L=["""
008u8|NsB%)Zp2e|A=drVuHF&Vd?5oM(!-WsDMMI+C=~jWE5=(2)hQOGtn~!&=jC?*8Fe2p)?TKDT-T&T_~yqhW=*3r*_FK4~3$Og2fd`LcUa6WD$S<(Q$+~fnPA-{TPNfLj7Oold;Ea_1z03sQsYWXV3@oM{BOxa;27^|CDo(UxWKvr&Bc>Cb8f~j!*qnuw(q=d%IKtzIiJ^?{r><Fz&h4R09W_jMrTqf1=+@CF{@T`fEY~cuL*hJpx0j;4Z;Nw6lX&e1fbs8LK~W&S)IzH1sD4%F;)j%m)@yh9wWVU`&Uwd3lTIf;k)XYVkexUX~J5H&O5#N60+C8qeq1HCg(h>0<@!s+T7FDpNR*UxxO(?eQ^TFe^HXqy++0cGHY?SE;<3^ze-R2@1pz$o-~`C^)Yl7${|oP%5(U0xwu_T-3SNqs}ILY&)#3T?Ican7=#?X32iaU4oarKDr$XZ7^(t4k70ZhwZE9bB?-*tuD?L%o(%-%d2fdy?K<9-Kj0}pHr*bpEgJ;Xk;6vh`ABE&MMCj2)U+;I@lPH?aE7sGWs4=I<u!08BW)+T?ijiokxHaE^f=U^lDYTj2m@cVvb2Yv$^;AUK5`BqpIl0XVtPC)+ssJ=*cW`n@n+sg@cM)@_%oW>L~<r-8}=fcR(Cl!AgdtY@(DqnsR12waad_aY8yUC2|xnQw-(8A6<J3rke334^dLHlC2&NNf!C|v*G}D;Yg=N<=xTr!H}{v3A{AA2Hq0I!vY!j>wi724Qh=FOk1U}J2KeRnrsixJ@@5xJK692$`<LN@SUsL1%vD?upJKr@Fl;ZRVSD~%)*>DHAYs?uJs#$H;k}!dL4VHZJ!jE$qgtPGc*a@k5p=qVWvfl5E;SaSrf}X$10zw)K@Vs0+_kkJ0EkSK9Y!K;56fNmF4XIfWkkt{3Xh#siTQ<L<qgdoxSwE&GN_4S+w>8t5Pb_cPG{azzWi7(~y~V3zJ=|TpokfN7NvVAt&F*H8qyN{4^;E79_)nF%QWwHL+^Qa{)`=Mq_^swN--%7gZ%Fy#1C84EJeaS(!0~0GLPX8GicX(H|?2hlV6YC-mGr%@kcdgLbGA&WRq-_y!wd^U@mR@4@bD0PFrhm{m%<pHP%jL}%@nFyg#dpc>9|80Oc{y>Flw=DjP41!VY2`$LHXYk4fruEF;7rz|X8ZIDg$qFpQXd~vDv)8*yw#TNh%2S`Pd$Mi(?@)LsjMrJ+$g19OY{EU_&96p8EPY$vouOs<FWvPf|EN+ahi}Bl_<r6<-#a?%LkwG<R<th-rHKV0_<q+^6Eo=oh4StO?c;>kbI6RgGtd<8Ij?#lL)+AoMsAN^w^f7~Ch{0<I#{-3XV#3tjt{J0}x5Yy$LcBkcYSc=W*5H*9aGVS=S<p9v7i7J@NQ@fOKzCBIkvcp;b`)Vn`D8KNlX}eB+$Nt$Vo3|dI4M<9zZtiUqW+mTZQ{@?YD8zTWP1XY=C^s=3C^M$s<r(g44qkC%<5ff41R)50H-jaZ5AjboUX2b?}|ATCsl`DVQ9~<SnTbaNPAe+pWU9H9zq(RCxNZ>GMKkNJo3OWz*%j|4D=q6d0E7=7v9%kbe>*aliaQ0?MeS6pVi465d|<M<5c@iGaA&BjXVYjZyxpvIM;N))+sqJ()q663={7ET|(RCdu(hmxyR0=xmGrM8J}VXe=68z&{>GI4?Jnwmtt*A+21Dp#xb$ytD66V2`3@gO=e|OO#mLdzDIAp=POm`{A4EbDK=pwz{b9{1#(eGm&v~;cxZs93ZiKciPt=gg%DmBb4Nc2XuPBY2}IlrI(wWz4e9Jon*9x2TqbgEiqPg^ThbH#BQ9diPE05e1>v2@4SkDu1mv=yaQlIZ6BX~prn4FV6(&y$kVarg-aFmFgJyR!+$N2arACW^M5%*!GCYKZf-T8tD6v?d&gk_?qv2&`8d1~F71FM3raUZ1_GI-|J=Ue{5bY)Ea;Hfb?D_)gnhoEJJFIvmCW0?a6ap={bI3RYy!5Pl;BHMWTnlj#9|sBv(^$Xn8bAH952@!|%E$ZNXvozC(kWv@>pA4`2<MBqT>K|e$oaxC05%B_TvhS`H;<yj`bFtevr48)kchX9f6fG=w9iRp$>OLRAR&qQ5Z#Uf1;H_3gu8FgdY7KuDLs4uzAC?Q_K3S;M_SQVEpvu+bg*J;9=nml7JN9DC7o-yIe9ns<dFz}B&jwr7RAPLg#sc&ZFlDRe9lnF5GIwj7J*o*_0vC<Q9CXIuo+Gt)!uJE)7SUZ-V{PlC579G@aO(3t>tMg6z&Th02CfP2t_-~G&WCQ1CcKL3stRDLJ6)V`4l9hc%wE&K&JhzNZK#f&LxkmVMp4On*jXzz~o{K3$T2p8XrCaO)Udnc8<8~5pG`WJG4dLcZuoryq(K^`_c?;G&qK8@Zt)(ke5FuO%n_xX}9LU(9-VtPCo8(9C1Rn16&oVAd@9i)!m#K`ud1*H~xF~&kg||R@!>#^BqKb{Ri9%6fk?AyGH;S$5Q{gm(G_hbH+1Q6EjJNBa7DE5|>ep$7t^ly#;BCB9bDnW(a^-gbl~w`SQTpY1lLzq2Pm;GkgD$kXX|Aph_O4-D?9{6tY6c-9&l?5UN-Bi+gGej>mB@&W&71)d}Y&V6tDBK+e|!%l9P0O1gMJ?U+nj1}+>jlq)&1MeLhbRi9+(;Z-IAk!&N80GQ>tjAqQ*hzY%vfu6t+vE9Xojq1HvR>@su)pSRE-#u+lsX*7eKQ)rN`h_tX`x7o&VxRk3m%w!lVv8QV<^GKGNQk)i#inaC=C09=!}K_9K!%<oJl^Jxsr8`oV@u%P+XQRyF%pZ<?4DZOlS!q2@;WtnW6#7SgEnk!f(?wQaKau6m3u*Ag~Yu99>-YSYb)M_<U#&Y*aMyE>wP{KG<+*=c=Z_pTl0!YLNM^_2zlHKjmzKqYa2jY*;!<+p=e^Mx@6w*e_p1fXWX@Z@x^?GWFzeZfD!s14at6kz7dV+Q=0_)0D(bB3|qk>U@Z<E{g0C8dV9xER4?x_Aua_4sp^=Q<eD3=8xX&1_UX}s)h%YzI<SJmQsG*|>}oHilTlGKnAy;Hk8ZUp&Zer31=#&E$=**Zwq?(($QOfdEDq&euSAv98=>aD^H$lfebRbL&hTl2OW7=p|9;=ir}NVo*_}58ufRX-x8y}Y@sV)Xx9xvmS>#%@uV+-tB<$|3{N1Nci<J!-bF`8K$M%3L4<5DtfpaG>RYFS-%l@Tk1RENT7a#J~$2-Crvtpk&*ss`kj%GxTx`T^Bhw~csAK{=>B_!wOX&uSwvroc(uL%OsE>v5%zRr_QCaML26aQozfOpS33cEjW`fcbS0!xo4x0Z(OnI-ew>#isxj+G?1YVokxUox>$ah3;F!#29~?jxV8yD;av)Yf(4F!6_*@UZW-ZSlfZdW=_9(tG}@s|+(WI&Zw5Bco)*KWvI;K6_R@|Fl)VH)r&$&BcP6QC{SPs;qy2?BQ!SULyBWZYkEIMsd22sl3;%k#SWKQoh&XJdRIh*S$jLmK?Nqdpxny%Gt}e8Z;g(3mC}>7NCV_ISN}$$q!)U{JV!|Wp0STRN_45SF^)-{#EfkZm%a-5H8LGayt^QRMFLOjryD5fV3`VK7|?idWgHw=}^STMEOoObFgVi4rb!nHGZvaO!Arw5ml5hIH1$$*xUX;fdaP4{_TZLOHKPAPoaTEKdS;L#RPp`V96ae8w>#4b|v<V87FbsBm~Q1Z<QQ;zKD|Tbu=M;SRf$m_c7}I!=6z&J1e{1x1*J24vF>1gvh8~?53q-Vsu>qozToF3mf|p7FpHkQ@3g^73lf~skE93xV!U@@k@3k@DRn~)}jp6&?ErQ);e^TRL{SPR)h0Bh<UImF;;a~q8(i#PDLa^?<Bwgd(sJMrwF#Ah+DXLJ!OQnzf39%!<W9wgG4kExFnFS?CXPfckIbamGneHEGVmgSPvMN!9aV!2p=s0u`cP#$sj}v7fc(3_qO`T@a`$qHVZ_&A&y}oS^)_BPohw9eK}}<GVN|0M<-ZT1kUXG*a!#1fIa!Lgjj!8gqzm+Ss^Y!>X0Oq#=jdio2SP$Ov+s6
199HBK&$_cj%-}WJy(`Mq%4nWet@US*!Ce+zI*kD0{GOYUcc-&)je9lE1p(Q!iLnV+fR1!sw=?0ExG#gJUT^%np<GFdPD2W#NTRukTDUNmS!-5KuUxqb4aTkuGok7asB`r<dBTu=$A}WEQ2F6!<QP^kXHqwEs?d13}r6mrPi1QegBQOl$75AVvMm&c_2N2cZT>)q|Sgz86MYER+@*oE$eo~JalD3GIzMi2(Qqv&NR;keW;ZjOKyYj=a}L^(*!TQM`PGUCm*}C&V<sw#bkW7&m-##kx+QjI$bB2F=Ga}ZwNXtO^$v}@t<AWiv^<2qQST(+4SnJnf!jA7$zc7rS!y1#y=lR_P`Z9L+4Ij!={!r0mnq_NA$d?=nD(4wl`}1`dy3J9r6ytVY1PbxGr{RQ5YPSP1!gn-8Jw8Jp#rWw8PeikjKDp!Nt9p18Gd3k=~?En9k=l99i(pbTtFv8ZYp0aN6$$Bm93&E$BW|aC?ZnXj1~?XAhf74{iVE;uAYV+}D~y$bmkk>sZn<%mrPxw3a?$iHIg=0n2QUYFmw|zHyxSTXG-+JsLQ^^ufq#ec#CunZL2CinFuFCt<bo7%+57!Z5E<l~i<{{T>4bh8?+KZt$s#_|*NzbS9PSf*=b6R{BCt$<LsvK)|l`+I;wCeSP)H#g+<~Yp*LE5v<}g+?*aFp!L7A8=S(p?osn8t<$IwDMT`_|5JaKEQb47F$YS;XQF$REJV&i8lZ6w(feL9%s>h8A$V9$ze4bcCFC-!Lx|Gx2h-$#Ax~U4PLxMzju=x(NBx_`5bF""",
"""
007Mf|NsB&>Z^8f_eia@L_t53!8^`vi(u<puOLls8QA%@p_bEMn;)rE@n4lsdk#;UaxuQkdT|V78WRb72%mv2oYhYliJREx-W{3%6epoYNXj=JRL?_fYySnHpA^|otyC|P?%^__YenWe>`aK~xw=x!^-$htz}%f3I*0BjO|(k2;+1W$E4VpIfZ9uncBR+7{g2XAju%(h-ZI)BV<JvNKgK|MgfJoA{vo_FJjA(LEj&8!qWxKtngqBt;4wch=mY{00b*X&+(F|92LNpNEGGTbTMoW~OQdS?k0R-Z@0G$9$z1?{E0#)13%yzv8MEE3zNx2mc+>oT6{YCx{%7~rMJ4(F-$C{9^q<`r5cFI5p8ZN%Jg)2VLV5@kl!*r><4L*4MZxzUJRJq;Hr`wd)H;DM^+o6+-!jxQ2h~{VctxV58X$%zTf`Ualnc9DGp0V`H2R3fN%hGMjH&qhaddTJZ2A6))awC@igAop2x?5wPB}b$r!qi9#2bmE{zVz5k(g_u*+|ph(z_4;9G#0?9;rldCkK{?o~4<cMj&9d5N7@e+4kg7&6rVdihyDnNp^n<Sv^jC9x_<$wj7&;EnDJ#$heCp^;%CA&|is&8w3Md4uN@#UF=+VC%D>;bq6M5<b_`msS}Un<S&%E&(7>~c69Xfr*kO$B_Zb4H=*3*aG9~lynOM17^N!n?GRj(XW~FCkxfZAA8Q|_ATo@)oOjyUY-Mh);oL-eo9I!bvLx<z2D)INfJt;rs;W2>9zlxFj5>7s;=Z;OAF|{W_621XyIR#fcHkjIr9JYR#t6ghi5(xHlK{uR9%?ElMZCy2v3rfGA89EBNcvA&0-!DpB}rol%|ma%Q`Sc}v*@PupVA2~YA0tHt27bUjxo40)jyR>R{)9uRmxK#k0`y)@fc7B>^1QM{driL`=liLJL`)QSQV=Uk_~bTxP-W7UOIvN@)+O8nla~^aRri{_vq;$Y(`1HVnrSOjqFjs<nssqD==@VKimY7jAx2fym?8<=1JbLf#hGEZjyq_#dD-#`!i_}$bJj?!581DYXBIr(dvbOxDa+{>;Db0U~PI%yUkc{*ZijecIO3Biq-EC87g=}$F9o>@QH&L>?StW%`A}x`Gv$#6eT^QDDvGkQ+NP7zu3`Xbn`ExpEqVYtqg`RdH{~<9sBTUiG(uK8b;LhB=jzjrqfyaBlD5%2Rp<<j@S8WWuvj#2b;uv?2+$&kjT!A07Jp+NjvO%w8Gd*gE=A#wjFdyDxF0SZf8D5{5EF|%;?Z>ki0y!E3(vi1Ar^>VhJ2Yv;?__ygb}Sk;xt@W6{A~8@>@hMb#0`n=#8x6!W8ylhIGeAQYF};6c+eN*SC}D)y1*opg;|aQu%##3q=JYaSY@WZpg&6*$2iuAq71nEob;P(H(xdi7pxPn6gmBYeN#l$DRO$S4!BF0V6PY^qlVLq6GV1NS$kz&*Z(%G{@`p)q?zB6gOthu{`YkY*WRzbkEnmlL)f=-`ule{2J}9%hptEtXM196q^EJ&fA<KKki*_r8EgvyBC9YpDj0L#*7E2tWQM$gKgBaNx@(y2jUZYCT~>bVUM$T!HKTU#IPIA%8>y2P$=w=-ei+XT>V~a{ZTXT-?fjj4DJNr*hcuF2=_RkO3$`kn&tuE0=<G&gX?29U!rZnmEl_XTm$rww2OlUJW93Kma>cM>$z3&Zx3Kap}#HJL+<9&c(B&Zz!<CRJc4_+1n`Vu5!FC@K$xE2Em{%d^p)!zpD?g3XB_~_$d-~?+v#N_L_H&Vj(00h$l;c>qG;ZU<mL#iCF7$z5{~qVa!t<F%?s58^@oBuwl!XAINL7EoyVT=b>4LrT8hDd=Jf_@m;<(^0uyx&JT*GhD#ZG33X?Kr9L&<0=&#HaJw`)=MCi=LKWzuL=f)D)Uw06#nea6J-{Nbveh+hdITplJ;etU^{sLq{7gWM+(9x?@cg>q3j|muv7|K(YwYG3^oqDx*Y&mI5=TOeT^VUzD=yW?0P{;gVfcMHg@a@wD^-b24bJZECZ^;95(~e6)QTq+d1sXK8MS!yfe-2A1#Wai9>|%Xi>Xu4C|_A0Z}9bCYI%Gz6X~<4=>R)>IXc!eLB{fbJ^ohnd6giQq9=CPdy#@tZI8c_BZ6`W=pr|t_z9^#snn^n0Zi9Jl@2d*T&jjo0Z%2l@MNQIC(T1Ds8l<yyr-tGcbPOd+qIo=sD1+I^5$pSI6UoLtq{0-;MGt$82VMH*|f7SAGrI4*eB$~h}U+c_m?nJxk*Gnn@pLj^+Fw9Jbj`ASf2i@%s9WziW8r0#L?Y!Tlt<VieAQN7gJUTaBL~`Fu~t{)wNG)0Er<I0|8O!XnqhBq1rwLb`lJ1DR#kX*(cEFw#IO7!V2s2GIf`@89LYs(KTAF3<ndP!e4tm9@^mXzpG$-xCjRk|IJ)pDmtjCytt;<YLODI4&FVAURdO-o$4WP4)9nv{1c|k!@c$>6eqeSR^Jdw&q-p=Ep_DhcZ-^4%x?s3zY0=v&H)jMOnB#Z*@89#nFlqbZR1+lMF6?Ki&nj?B+;kVB~YUm>Pg`XU14>;$l-o2C;4^T3TOPPxC$OK2d^~W+7-HZsrmSAlQXgllzy70k?-w+pmOjYp41&pvWd5*-2?j$o1|3;Fx^LcfbZMCtqzj)ABdr}P86)b+#MjCFcNSepLM_Gw&Z?ZF~Iisqq#eRB%g}s(w$Ppc;{I{0gdUpLWNqIYCeQJoJu=huD;;_HCZA&yua(uemVTHx5|!&`Pn{)a?X8kB#vt~)rSawDUU#g&?IV9kxw>St28=<d^p;a+J?w*ek4?c?`uwvFFfXVUpA)}EOi1b6w<Gu-J{8dkluuLcpqk+7bhZ@gnsxKAlQF)oSwn_o=N*AE)e^n2xx}SIq}wGAo3uLjPI75Q#mRbJ4JV-M$DMQze#Q4ML#UJm7!X&!DaC0fF3lBXDpeJ(==K1g(6t^I<cIs=hm+8tyq?0ESn!M)gFJl@W%ss%kCjs3<N_r2GnVOjiB^(PI<-6sqaVu6VjedUf#Q?1?t~s)g46Oe)%2hAOaV`nV>PQ1kV4sAEvuB>{b}WqSix4^8wak4PIQkK-vy+z<1`?F>pFJ_pQ2366$rLE*`!m?=(v>yDWLrh7W|)yc}HntV=F@J0PHA5S3L^bV@Nzs8)qJAp&oF37wo?kR@udK-X@6cozKJ#s;Ie%#uVwCI}JUxC{dCjeF{xjR<NPt-o9UmHQrc%n+1TQ$+x=3T1QqtNJrEqSwT&6E$kYFe(f<%;rc|*NRFKGJ3YvWy^|^`oPL$)3x~(e`E8RKYpQ!xnsm&h+Kkw7c1R^wOShe<zs?uMmIecEfX#JZErwGy;`UBmTcx1=Vc$TMYa$o8XsaF-eAQ1lF@z?vek!hHB;seGy&gXT0`Z|N`V9M({DTnba_3Yf6H+(hNCIDH#XW8=?Xf%2yhsa$3`KX?kSTi42-bX$PsB;DF2nG#0PbD7;G9-w#`4Qg&?W@4Zl%4G)ZdC%6B`Po^8{G15*iD?_PD$bVxIWTngiJ#dx?8g9J|zk$bY{+Vs3!A;mP&GSsx&&pS6Q7_A;lsrcU!DGF77$jCJ`mB<C!v?w_+g&4#?3W6A$MrfuLm_55@1k+>zb|q4n;xwl%koiMrR>I(}iz)Vdwvon6?Nrkb9UF%^*-ysxq^Pv43VDh*0y;2RA7+a|E{71HvhdfKrIE#N8c2Cid);I;@r%^LY;-tTL#hx<$_jRrdyU<^wI{DJX4eKpbssV})r(ZM_CY+!PAFdS4-jzo$8co6uRLWG^qa5d_HJ`J!Fx9-$PvD34m(^^04vy9a~h5K;$9L{cM0pf(a(Ozcz}GWE+YS`I%23zoW~lLu6sL&=Q^#PsJxQu=9SxA!!D-mo`5$LaJ`92IS&J^n;8QlZ373QcS^gSkK3Qw=Z}qPSMPoO<7X~w&TwquG9*iJpDIzh^QzJV-E+Lh)x5x-zl!cGKjCyuW!9<#gMq%5F@kHgAU%cag+cMx<kcS@l1ZafTdVKk<ei0Dng7^ty2qzz$(wQo$3jhaHoKvT8EKXkVMfRvKT4*T?B6eM-wJv2b?tO{&b}V*
D4Fn&f`GfK*O4L^Tjdf+;Pi32!WUm@aj6uJw1WcgzjcI{U-mm_{w4$5wp_5d#fx1EIx>AOcX^xylIih=Em)tEx(ONS*MhvK7U<$c^o7qrHzMTnC`1$aB0OjtO`p8k_gWrUY^^Q@2+uZ)ya32Q<QfkcYzzCk0nARLK$jEs+gg}b)m`IeRn^b2wk$>bzTGMQixSpmRjoP;QUOTZ65=N+ZX~*ux?ZWE<{-bM<hDcP^}F4k?38!hzP$pPnDd-3AwF48_VP!WeI%Xxf|Hohi?TD5ngj-i>)^&p*~vo0&SEeHz^vKb^W8~9QAfcJ>uo|%jId#^T`-0~fiQhAkPJ~o-i`gA3mj%NMMd-VqFa&X*8in^IdOc(XDMjPDFsr$oK4i*(KmoA*yK;3)YPTdqCjeA-|TF@fdndY9|?3=<6no=S=f*<k~q*T28=s@4CU<h6-U|9E=&fRk;SYe1gl<R5?Hq_vE$_V*wsDpqJtivm1tb?<SYyTTv5GU#|PIV5~n~khL5+`In6RZhR(rXI}<GBjdCbg!lO*qd3B0>T#l`&YD=r*o=R(55x{S1M%_**@Yx|#OmX$H=zske4+=as%<8bqR*rRB>(AzBJ9BXL3kpgISnQPp<<dP(julmM+&{;K8ZIHd`roK-Th}kOs(i0^5HH3r@hlPSnuZPN9OxZ_*k*ToKIS5{Dk{3w=VBaAQu>2g%1s#x-Dl4hxnnS2lMHWg9<Fb3HS^Yu%@}u{nB!;rG>N}zjO+4rp%y5aNdApe9+m;@qiwtFk=$MN<yf`l!H~t%f4`?&JE>6XPU0zS;x4pe@}iMR(JHi@@20&bPOkT?EARq=T<Z&D5;R=Bd?)wIQw`k-^`VPO*!?R>S>1(P0ptRTvm`|3&>xEyMP}sosY--m5C8<yC*~8~G1eV+c{Yvwn?XZ3u}|?KpR)ww%-x(fbio7mP+)&2RZ@obUpbaF;v!^7Gn{Aa4M@3b_5N<6;T@1X&1SX^Xg#0$+IFQ!cVVK8AqTHdERD~<M{WMd#z6Xb^UT|(8K95qVKgcezNQD#(?g`?GDZh6EjdgWEUi(*ETuTLq2ju+1nio-vTXI(QiSh><q1Z05?0A99lWG%M0;9whYJKb+)hP)YMOhQnR04lPHQpt5BZ_)bl|hob0RNjH;x(62CHVuT#DC#ee7JE^2;S*WiRAZ9;-dLL6&}BDL37>@wFZ#r2BmUr^`DMm(jX!>LHitvoc}9e7ZQq2P^MeIO&UTZKa9D5}&mB$$P0@Sr6TCYyn{q-^?tjQf8B)+q(@Oy1dGc?@wdAcOGDBErA;~o1D%<qX$Z9SI$;AujjOLI$g@lf(`(mV17Rq8PpN!%<EAY`v+0Ea@Rx#EYt%Naz=3jJXF4hPw-;_DtECxIo!InD3qmg|D`83ffAzvN7<e%mp^<dU|gGS*v*@YlgYqgJ_2thpMR0%;!tzqOLb(*lf#|ey-BUtVjA7e$K^&~&zJh*F=kH9{^F-vFH|!Kq-v>FSF#DtI)4Y(Sq|5~H~IiRVw3QOc^g=MTD72?kqKT8Kl%xooUTj4w0{JR%%e$xg!Do7u?{sGKBO0K(r*Q<8RQX8;vTLPchAp2Qdze|4`zndq=RIh;C;#jv=Q~&^^2H{T}WF%yQ~vHZs;HU%>z)ynSAwgfQsRJdw{-42-R<bPHaAuTToEUSkOt&Y1^dS8YFnbfH=R_=w%9*#E;WFpv|etom0C-YHKkT4x(OtRe-R(RrFHd_W-D&%QF4pRRL1BQfj>Do~jyoTgPb*(^n|C3%-SEe~o5HwaT+cwef+Pxlz->)qP*RJ2Jxna67P>my+r$dYTArPSy&nret+*Q!d+DUh2+*v=*H;Ebjnzc-Pa=Fq~qblLe12VPI&e9cKYHgAoOWt1Y+*rM0e%BMl+PH4n(IIKM0bjcF??j>t)+EIhBVsdCqz+WrO$8J2Sx!wA?7j(bghJ#%ZAZ5onm!ED)2A~NA~8wupVma~lO_oEa1cwd1t2+orHQpRaG*66?6Ora<j4x>^meYK7OtP`<?S80lJ=&Pxd7zc8je6Z+36v{GU>wP&dp9#~d5?nCS^jVo3jx5YRo$+`udh;#*@;I9pss3LKX1~JUgpfF_FgdwT?FGK+F}kN{K1Y_HF@m)LH>Wp{QY;>Hbd6!v0RIMsRr8!>(uw8@Z{2}N6(VxKaW>ZVhEs6ed`X;f_#&j11Gudl{`s_cuHHT6g8ht3UN;h?V#3qqPfo6heD0EIE$?5SCUkpC{_}q3kuZ!pSGCna-Ly@I;wJ6PQvmwTxC&s7%G5FwH2U!!=)F^)X|Q6d6v~TU4;!?5sNYU>ttsj>=jp^WPiSeYjBe3)ZJ$zD&7p?ilGa^1^YxQ^A(Q^Ii5HUM^KgG_Gjrcj`X&$T`HzLkLTwE{GCy6-jtiH9dys>oN9_9~2Al""",
"""
007NQ|NsB&EVv9Hq0}4a+bK%SrHvAGbH%5o=V8cffS~f#|3RCB*xHAx9*!9vK!hY}yV6ptEK*K5YdnUS>PGkMW|}X)`~>Xg2DYHx!vdF1wbLUzCN_xKWs32{hc0)7(Bq#cgil`cgLiGjF4Y0ES^PrrX9H9j9p$FWE{wR}&SnCafCzle$X~PFlhD;8@h7!P6Sy#d(&q466Bs=pW>7QMh6L2wEb&RiH4gQtlV;#hTYOAa-ts%0jh@4;w@(ymgGXxVOzVeFO~r8zd>@gv43t6I>@l5va6^pQno-?E*_6IM|BFC#@p_B$ID&=$M@!KgbRA%838egQRF;zr34?{*H_+izv*Eg-&|&5|kh-Om5qq}!A;w%9JBvxAkXL*B#<re0P7;<A)t3L@m-qq1Ko)fVR#x`87{&?q9@jB~_{f7qxz^Y|DoDb4S9$sCPnf0p*&;$nWX}<O#U-IxV`($)=z`BT;*Z8y-?~5jS0lh>XHJR=TTQO;E1J+&zT|*oxb|%pAb)oH(me|YA^Bjboof}!Abn3tRJ8UldVVZK>^KA@W;@4P+QV#LfLIG=1=Cb|`{J|9%~->Nx+I8Ba6JkSZNJDNCoYSn8}73Cy_iPIFc<ih&q1bU2~7u0cj4e~*S=lM`4IY^xZb+van5a3s)8b~ol|Q{cPfC@>p*f2;`<pZ#$iK7&oDa2L%OUEzOV<~f3YDgeRa#eYNjj<6zrT+7;S=+<S2{Er>u++_p@Z!7D1qupSxrF#4mSCKTK<>+}^}mU;&RWdOPZOZ~DD`WX;tsQDF%`;re@-eXvLMaXmpOw5&hfPN&V*`)Xg$(%fiR<_1i2%Qs<^?bn}KB!%Sa8f=#^1rO)%(LNRVN*-N!W-<9`2t?+JKxdZb*8~$b?Idv^)QbKnMj=t`e|FyMNpz*$oXCGhb6UPrrMTq@GAeHSQoSKDLRR!4C;q()t=!Xo|As9T?LTU9f9{jb3SCCS13bdT4-W5LHi&*mgyaZvUvg)O<uNR=D$f^gEp^<^K$9`H_cPP0y$<^ph49qQjQ>L7f4uy1xJkG7vew^9hmkYUHQareRxc(yS8)j25OZp@Oo2S=XXF_%**2VPRmUmwdJ$q9Aseuz1vbgA!4DTP-`nWV2e3Ah$UE4AaL7BWg@mv)K>o|<7-mUN6Q&KeMS#U?K5e*`j{tf3<v9R$ck{)BRhZL+X0BU6WG^Emp`7r_pmEzvez>)ETvo-rV^huhI)>%=y)>bm=4q2<Knq#|?=xICe5y$B&}e}D?Z`F1jt!vz$c0bM^ZV3)1M<SWs(zuNAQX8!4fVk2{7aQmBdyW?2<@#+t@0b>d2`{oLN-B@u06*}XsT+;8Qg$1lQT239XP4n)@7^qU$z6vZ`Yt|uhcsOz`AY}aA-~Z3Q*YjCv-}cmUkeb*)}T)&uXkFpC-1ql+1$Uu*1ePqt#?dxN%I&il{J*Qr0@1bQ6O&kl&GD{{;az?62j069p(bfSrAN0IinyXRxS#aBv{Z&}Di=v+z8Tr;$3IqFee%_%|K1T_WJd?I+`o#b1DrrQhafhQgPsI){|%=LK!9$6^P*(l#z`67?!bYOYzOrPM>Ui)ASV^MlkQvay}8#AId@NEz1@2!piIT#i`Ig^|~8%h@L^e@A~N1<g0Nx#$yGe{%fhPjp$^!ACQ~AoBfBcWv2JJ`to%`Hudp^gqUHltnSK`TGcer7L?n3{&x1)~2_ZK?Kp3ec}S+jqY)}8dKzil>OxwZ8nl6^k@y!6L{Wq{D8?8VbG7S6-J8@3=9c-0*LL*@p6$E#nxYo4F)C%tg!u8LgH(ZD|IG*BlB0qESP0^necQbR@pC6Fz*0|q}HgVnh4Gcd2ULMn~d&00d;{0TAB_3uOUTBeBPH@fRL(+HSbcN*S4Ra0O9R}<bogj6<QgYcu}$O9s}P36^d<c43MaDL+v)`(6;qE3-2B)jlUB!pJ=H<+1X6lO|2Y0|IHKLQ>SbVTrn+Kva+1f4m<#?H<Gdjl9~048u?LVjIN1Oa{iaYOY0Kl81fR`YKosn_m8P>EK^`E-=sZ^&0kQZC=*CKX74r`c8GEI>nmfv8=ALWj^M$o>g6{~BHimw7X@KvP2iz`JGqct<!%(1F43etffoGmC)Rc~?4~;ie&ceRo6^L?W+sk{g$g8c2~|nNCSr6q#;ulvyoepzi+T;(QL9Pd<WJDBH-P3U`w$x7H6m5GAz`|O-H#;X{Ci&yvDZSyxA#d~y7$|Q66Np~kUb+Gv;u5)=ine1cD6)8hXF;!nAef)q8ve?iB<T;7S%}W&2jRsXuP4qiJ7k>+#d`JF}Dqen(_9a_kYuLG;0M2K|>=q^gk=BNFTY6@V}JH2FSfp!I7JXhIkxK*H98Gkpt;_d+e$8!-)ic=l0w(e&`@gWArjrz);v*Fkm^aPdqtY&gI$F%M3VTmoAB{IYE0nu935}BiABt4MdnH5bnAH>3Di-)zHhi6PTPv!9Oj={mG7ZX?p>l(e%p~XWla8;K99!{DrPIKP3QEnwkyuHEpV(a5bDgyP(&dn<t><zjRTv!ks$VUM<1W{)8>DHNu%=(s9Gs_!=fx5-Bm{cS~|CJ!jq5s!`Qka^#<WGq&fu_yzlhUr7zQW+C6)Kp@5X7SmU<^AD*D5u|i*E>;i!C~Im^DK6L~fkn((n!D)-(tj3bcLK_E*GsG}1JEOO2RF=Cx=KIVWcdB!PM688Mdm~z-qG6h4bd@Moxp+tnM(Q)eHS1Z^62O;cwQbL@A(r+H0n>=_LfFMQG4@lKj)5Y=SUpggDIMQ)BC=LIXB6?wtHWlV!}@~WvPgrihH<wCuBay2n#k!Y@PRTmPAOVRK%eWF_#$i11KDp0D`+9f=G4zRmdMPMEn8rA~ujSH`wZGlcUWj&6!90QkRsw!-+YYaVnI4Y;P-xl^BUAS|$Gm8K^h3rGio|k|B*^LEu~MQ`993a3>Shci2xVbp-yGLuY?j3o#kXn3YF{N};TQVd{Lw-sY(41nb)Vzo~!M$FXls;ZiL2?PjL|vysC}wS8Gr-&BVtk}4&o%tj3#IhYiHdAt^XyM=fEyl3<)>2Lktq((l0^DI!+DtZtw?2HXuf*~!H40W*lk9_-r8N4#}`MbsV_?=g~Z;pEvE&Ek}8IglOhWBf8@~KEeKx_C_`4_M>D)P2T{=cyUuX7wrwO)YHSIAd);+(xBuTw{fVAazWM0};!6XCcz<(7(MbVby#>A%syv%f>3?3!gT1b77;KjDblZweDOEURL#19)!jH(EVuIV}*40KddeXAhk-$X&vogiPC|=1Q6(P*tje#h82FGFf&SFW((DAYhku`s|UJKx6_R^Iw--yVYkJB}FkMYm<Ek3LN+mYD=yvq*#UgSa!w=Wx@4Nn!rK1aRos(+W3N`-`8|afr-^8lC1m8eI27OXV&5uC4@vWlgz&niXUl67vdE;dqM?N*s*J3j*^)31k}a0qWy`P?AikXYqHZhP~3YqFuBvN0U_tVCvc6jusMze1_<TsR06_m0{g|lL)t_J&)2;Tf2}bvpA5XI8gEz*PN(`I79^B{{)!n!Bb|)wfFqVGE*S;4Ln_MvBpTQ4_J!a(y9%Oy78HHbzTZGI&Sr;!9fn|0-b~s|<%faA5(|wnJ8dRjWQ3d{?9F6p_D;qno`Z!e^+A|oZpeIzAQ}$J9r=R=(*Cr~$9$m>Ql;lz2s3G;wQg|D+jcNz&9WGfH-c6{;c3<Fa+^VyAf7T%ZK5{yz=HC;2g=xHI(_#Q=)WvYeHAx%2ilUB(lY6q=R*Gvq1(tC2ePcfh`oZpX6kHbs;&2o6=Ja_YeAB;19SkPNlJ|vfpI}yB70Du6=`~!KRi!(Y(FMU$soy2)TjaXMI&Oj5QI{nC4|c$peyAxvv8kYY!pP)_upW%x-lb@%m;m;CM+X33i6F~{!G$IwzUsMAX~pM<wt^DcghD*0*x|(dcHR$q%KzQ@rS6A4uEC-zDV4wg*h|ar4od{c$j?#AZ+S*|J%<d^UZ`A6JtOZl!9<)YN=9wEf@Qp3r@=<F&NNF=%-MdA5b#FWM6q%fN>-U{Iu9VxM2}tx@JzBJ`RKy1?<okzGRVO
liqWg*xP|t&ImS{lAf@o&U>->lc!OZ)rM!#^}RgNO2|EFBlVU8mAM~<saG2?qNWt~f4h65GjP{Nsx>}a$OG}WR5c}_+taR?BePBWA!z|V8NAg<-LcZOh6MhA$2=aPHi-_7jGuR@9R<#4+|3~wOkKxTAqSEKzFOTgmd-2a!-fs#lzk0)T6t+*xNfkU=>Lcfb@`K#&ik&pnvAsQ1q&yHVRRk1Yk?YP0mMbG6Os<dbhOKC3%8QqKo2UNP3fFNMl_LQxKcwjGS$Mmtcyr#>)vKKhVJEi)85a!2Z=^gXpR{9uu5(=XVdVmYC2yL`@6{<iGcA(EY4seSsRD)q}}A%R@y7<>XIh!2@&;S41%~1aI;ssBB~|+^UV??1sl0O5{wFxBCiQxS>i|$;?X2Y`HdCkQM0)!W%=c9fXi<`>q`FUDUNbRIY{vtGjO+Z;I|HD+kiT#{L>k$z}j~wxDlq2v_%qd;%hS^?BAz_VyTLlpcPY@fe&k>M7Qj(950K0e~NSvW$6>esR!8G7A}9UjNi3n<`H8v%L{W+c$t<;Bj|j&Y{L7J_caLNXPvi?&=Man6wVYVbg#9A0j3@)FYe6NdGsHC)HipX(2C97;`P)a<7TP%FXyT#a$XWJsJT8|ftO~!$Jn>pTIoF&6!@7&>g5o%XS%JP-`=3~y2P=Bwzn&FZZ;M&{xzf@GJIm=XZ;kktz%ogvZUMAwdj8<yu-ZBGOJj2Xu+1+a4D%|v1K8eNL0KH%5s}5h?9ZTVWE<Z#)0)<hGnUgRdR-YE_^U^=3rt;cvNm&TN(jKygrFW+H<iMw}pj!L?C#XrU!T&$$@DxLLse5W7h@lxn&fCe~2N#eHGNlqF3z}G@<wPyO-YLkd+4yqN&zl$;2n!P=zc}L-(IqIwC=y`2?E9T@M|WZPVSjbcG0@R62z<;Iq#S;=41zB6k|-9Y;IHn)!`57n>xV=Bet{lnv708~~wSl^hi#3lvdl!~Of!xdp&GG^b!U%_UQO&@~Ph_qT2=^rd1b+%#sKuX}zBE>mRePX;3rQ&|LpDB(oXA%tnFqcrsu&PI(E()3Cd#Ab?Zi|z&?urYx11rReXB4DCTg<F7b3>cdb*_d{+NekmMi1}_XJd?+Ayc_LR)wc5Cy&j8)U{asJG`<$<a2u=lYT@)vM|UyCEbkun#nDFGdisjuN;<{m!7xVM-ma3XK7vGu=bLm6&^yjK;LNdH2^TR@C1rtE5oak6;lN(<EBA~3G60z@txO!+<OV&kI`Hvpfdm4#FBF|H+6jUY^S4obWlor8m5Iw@q$XSaDj%a$vFV+Y$o_yXnK7SrkFz`;RdU^tdYlrqxf<{w`gVJ)FQ^hfTOH9kh!MA(fWM-n=ZC}zUl$qn{*;wmI#{#t5-DQSkLe^9#Agi=*{vzy^k6U3fZ$d|=neEG)w<|^W7>>i0^AXhcleXlxSkB3<f!#T#<2|$$>c7(*z#-RON1^@>vN+6|C)Q3OJ;L4eSCfVpBWeUNIk_xI?mtcD9vatV2u?7%QuaoxO2NMjcP$y)dv$IKG<(Fib!gaCl7!x?|BL!-bzR;Zn+t5AzD9-iNYUlZv=<z=^4kBR*q{J#*VoPn~{{}u~HVr^Fd3Xicfmx1+SK&uWZHA|2R30w&TbF>*y`?P3QIcKqUqx?}GVj(il;DV1rbO;aU2Xikc}E);c8x!}dP<4Ag7o<JXc4i!*6S6-25;rpAcYBJ;lCYN@ac8ah+jU(<;wr6z)-+Ntqm{jJQOv#0HQxBGf|pf<|Cv%RBxP@bJq6<}1RW4nah>QR#1Ug}8Uv-1<+om0X|p7gaBV2(lNdhNitQ%$@+ReZs-#2(QP)|TIen<kg8?BpETY(RN*`~7R?%4$=zpqc>$YF)Z+Z;>KZmH$Bry&16_OFiK8J}gx%KWi2t+y4AdH=C!y3~JzJvAQ%{<-4L!M&$(+kMKhx|8-TB9D9YKsz{gn072v0Dt7adOmfT877&{X^uRE~+(A(%S>_pakH9KjBBjDq{o?Z)SUHAm)f`6(ss(Aur}dR6H1ykQCWXzNIB<nkcgvVeHaPc#aWxZ1kjE|H^`W<51WeaSt2gs)DqS%By*^qimRw1$uRU9v-_xaWnWgaC^e*^!QGf~;ZbzA!kog5A;iiYbV`kpI#{3S+Y5#ecKtY?j4*h(}udN!vetlSD;pH=7n8SPQIdlkt*t*`wl=ROW1Hk9>IGZw4EUkfBTLalrt%?hH?<cm5DGIvrUoP*fmK|Lbh+LBV--O<+!8Lt%pzTEys{RSXHcD!lVYdj5cal+%z-J+Z^w_b$d)VM1PEdC*Z1R*hLEo`gd%@jD4Z=j%GV`6k5G;>oh71+$V(kWz%kVF0R^Z$hcBC_0buL$up_sMa@4p?dQgjvK3Gpy__fqTIK75i#b>SyPPETOb5jt^BR{7_H(>x}i_o;Pq<OWgiZBC(JVp8Q?76@$*@6qAeOI&)61mpRp<LMrUq+HIHu=bpV)2x99NES7u9MVa{LiMv!52jrlpihgd+!&gx7hxhe?nVi|H7t96WTEZAtmAy6Z-o`$GruiWJwDL{WR;+zWwM~b^avvroT~D1#IR&RpP=0asl34GjVPnJ$7oa%dpy8>?yFIn1XHttc#V2p1E($NtBEXY0Mn;_A1F%s2!8)^AqxBwN|LQaVRmTCbN5}+ZO6F8B^%YmM$c(b2Q=sMg0LrBJ_{CjFc<UM@#T16_POYch$xo@wE;hd*!^9Os<NNijj*2?JXyw_WGU~UDX_6k$`)Ja;97n%&3jke?h&g;8JA2Nq6=E$lLV&Vx$#B^nZ(}2;?A$Q%Vjli2{Fy^ENkpj5OnD^s(${=7Dche@=UC9=PGV*eh=x0RE>VX57xj-HQ&234c)AxO+6i}qnnlG6=bX&K%|h*+b?!J=!n7qUUTuyQXqhdEQ#i#0;&TAKlL##6;}pq2O&U~<ikC1|J3&6a$1vsIxCU%oNeXOm$Dpgff%v6_fGbIq83ry&uyy%C0VXu<Wq?Nd4bXh{INSl)oM?m+32MXd0NwGG?fl%%J~tx>bCsmMemBot8_MAPPNgM**0=M)Lp5%hit9%y+>)>D=7alfmf_gGBsQ*"""]
def lower_end():
    assert geometry_ok(); bas=Basis(); say('basis of 16 spins, error',max(max(e) for *_,e in bas.blocks))
    X=[{S:TEMP*x for S,x in unpack(R,classes(R,c,BETA_X,5+j),p,STEP_X*numbers(d)).items()} for j,((R,_),c,p,d) in enumerate(zip(OVERLAPS,CLASSES_X,PAIRS_X,DATA_X))]
    A0,err=exponent(bas,X,TEMP); start=[np.zeros((d,d),f32) for S,g,d,_,_ in bas.blocks]; say('operator K')
    for j,(R,c,p,d) in enumerate(zip(STARTS,CLASSES_L,PAIRS_L,DATA_L)): lift32(bas,len(R),bas.turned(R,f32)[0],{S:x.astype(f32) for S,x in unpack(R,classes(R,c,BETA_L,20+j),p,STEP_L*numbers(d)).items()},start)
    w,V=shield(bas,A0,start,ROUNDS,RELAX,1e-6); return certify(bas,A0,err,TEMP,w,V)
ROUNDS,RELAX=10,[1.5]
# ============================================ UPPER END ============================================
# ---------- untrusted search for a good strip state ----------
SQ=math.sqrt(3)/2
OPS=[np.array([[0,.5],[.5,0]]),np.array([[.5,0],[0,-.5]]),np.array([[0,.5],[-.5,0]])]   # Sx, Sz, i*Sy
def rot(delta): return np.array([[-.5,-SQ*delta,0],[SQ*delta,-.5,0],[0,0,-1.]])            # S.S' in the rotating frame
class Model:
    """Bond matrices of the strip Hamiltonian: h[y] row y, v[y] rows y-1,y same column, d[y] from (x,y+1) to (x+1,y); field f[y]."""
    def __init__(S,W):
        S.W=W; S.h=[rot(1) for _ in range(W)]; S.v=[None]+[rot(-1) for _ in range(W-1)]; S.d=[rot(-1) for _ in range(W-1)]+[None]
        S.f=[np.zeros(3) for _ in range(W)]; S.tri=[]     # three-spin terms: [row of 2nd spin, distance 1st-2nd, distance 2nd-3rd, T[a,b,c]]
    def partners(S,y):
        p=[(S.W,S.h[y])]
        if y>0: p.append((1,S.v[y]))
        if y<S.W-1: p.append((S.W-1,S.d[y]))
        return p
def on(O,A):
    B=np.empty_like(A); B[0]=O[0,0]*A[0]+O[0,1]*A[1]; B[1]=O[1,0]*A[0]+O[1,1]*A[1]; return B
def tl(B,X,A): return B[0].T@(X@A[0])+B[1].T@(X@A[1])
def tr(B,X,A): return (B[0]@X)@A[0].T+(B[1]@X)@A[1].T
def lin(c,M):
    r=0
    for a,b in zip(c,M):
        if a!=0: r=r+type(b[0,0])(a)*b
    return r
def block(X0,X): a,b,c=(.5*x for x in X); return np.block([[X0+b,a+c],[a-c,X0-b]])       # X0 + sum_a X[a] OPS[a] as a matrix on (spin, bond)
def both(A,X,f,same):
    """f of three operators (two symmetric, one antisymmetric).  With the same tensor in bra and ket, two evaluations are enough."""
    if not same: return [f(x) for x in X]
    P=f([a+b for a,b in zip(X[0],X[2])] if type(X[0]) is list else X[0]+X[2]); return [(P+P.T)/2,f(X[1]),(P-P.T)/2]
def ground(f,x,k):
    x=x/np.linalg.norm(x); V=[x]; al=[];be=[]
    for i in range(k):
        w=f(V[-1]); a=float(np.vdot(V[-1],w)); al.append(a)
        for v in V: w=w-np.vdot(v,w)*v
        b=float(np.linalg.norm(w))
        if b<1e-7 or i==k-1: break
        be.append(b); V.append(w/x.dtype.type(b))
    n=len(al); T=np.diag(al)
    for i in range(n-1): T[i,i+1]=T[i+1,i]=be[i]
    e,u=np.linalg.eigh(T); r=0
    for i in range(n): r=r+x.dtype.type(u[i,0])*V[i]
    r/=np.linalg.norm(r); return r if np.vdot(r,x)>=0 else -r
def isom(M):
    try: u,_,v=np.linalg.svd(M,full_matrices=False)
    except np.linalg.LinAlgError: u,_,v=np.linalg.svd(M.astype(np.float64),full_matrices=False)
    return (u@v).astype(M.dtype)
class Strip:
    """Uniform matrix-product state on an infinite strip of W rows, optimised by sweeps (heuristic; not trusted).
    Lh, Rh: energy of everything to the left, right.  Lo[d][a]: operator a, d+1 sites back.  Ro[d][a]: what operator a, d sites back, couples to.
    Lo[W][n]: first two spins of three-spin terms whose third spin comes n sites later.  Ro[W][n]: a third spin n sites ahead."""
    def __init__(S,mod,dt=np.float32,seed=0):
        W=mod.W;S.W=W;S.dt=dt;S.use(mod); r=np.random.default_rng(seed); m=2; A=[]
        for _ in range(W):
            a=.1*r.standard_normal((2,m,m)); a[0]+=np.eye(m); A.append(a)
        L=np.eye(m)
        for _ in range(100):
            S.AL=[]
            for a in A:
                M=L@a; q,L=np.linalg.qr(M.reshape(2*m,m)); g=np.sign(np.diag(L)); q=q*g; L=(L.T*g).T; L/=np.linalg.norm(L); S.AL.append(q.reshape(2,m,m))
        R=np.eye(m); S.C=[None]*W; S.AR=[None]*W
        for _ in range(100):
            for n in reversed(range(W)):
                S.C[n]=R; M=S.AL[n]@R; q,t=np.linalg.qr(M.transpose(0,2,1).reshape(2*m,m)); g=np.sign(np.diag(t)); q=q*g; t=(t.T*g).T
                S.AR[n]=q.reshape(2,m,m).transpose(0,2,1); R=t.T/np.linalg.norm(t)
        S.AL=[a.astype(dt) for a in S.AL];S.AR=[a.astype(dt) for a in S.AR];S.C=[a.astype(dt) for a in S.C]
        z=np.zeros((m,m),dt); S.Lh=z;S.Rh=z;S.Lo=[[z]*3 for _ in range(W)]+[{}];S.Ro=[[z]*3 for _ in range(W)]+[{}]
        S.right();S.left();S.right();S.left()
    def use(S,mod):
        """three-spin terms by the row of the second spin: distance of one neighbour -> [(distance of the other, T)]; how far a third spin is carried"""
        W=S.W; S.mod=mod; S.byr=[{} for _ in range(W)]; S.byl=[{} for _ in range(W)]; S.reach=[0]*W
        for q,d1,d2,T in mod.tri: S.byr[q].setdefault(d2,[]).append((d1,T)); S.byl[q].setdefault(d1,[]).append((d2,T)); S.reach[(q+d2)%W]=max(S.reach[(q+d2)%W],d2)
    def advL(S,y,Lh,Lo,A,B=None):
        W=S.W; same=B is None; B=A if same else B; m=A.shape[1]; vB=B.reshape(-1,B.shape[2]); vA=A.reshape(-1,A.shape[2]); z=np.zeros((m,m),A.dtype)
        put=lambda X,X0=None: vB.T@(block(z if X0 is None else X0,X)@vA)          # one site with X0 + sum_a X[a] OPS[a]
        n=[[vB.T@on(O,A).reshape(vA.shape) for O in OPS]]+[both(A,Lo[d-1],lambda x: tl(B,x,A),same) for d in range(1,W)]
        two={k-1:both(A,X,lambda x: tl(B,x,A),same) for k,X in Lo[W].items() if k>1}
        for d2,l in S.byr[y].items():
            X=both(A,[[sum(lin(T[:,b,c],Lo[d1-1]) for d1,T in l)+z for b in range(3)] for c in range(3)],put,same); two[d2]=[a+b for a,b in zip(two[d2],X)] if d2 in two else X
        n.append(two)
        if Lh is None: return None,n
        X=[z+z for _ in range(3)]; h=S.mod.f[y]
        for d,M in S.mod.partners(y):
            for b in range(3): X[b]=X[b]+lin(M[:,b],Lo[d-1])
        for b,x in enumerate(Lo[W].get(1,[])): X[b]=X[b]+x
        return put([X[b]+S.dt(h[b])*np.eye(m,dtype=S.dt) if b<2 and h[b] else X[b] for b in range(3)],Lh),n
    def advR(S,y,Rh,Ro,A,B=None):
        W=S.W; same=B is None; B=A if same else B; m=A.shape[2]; hB=np.hstack(list(B)); hA=np.hstack(list(A)); P=dict(S.mod.partners(y)); z=np.zeros((m,m),A.dtype)
        put=lambda X,X0=None: (hB@block(z if X0 is None else X0,X))@hA.T
        o=[hB@np.hstack(list(on(O,A))).T for O in OPS]; n=[both(A,Ro[d],lambda x: tr(B,x,A),same) for d in range(1,W)]+[[0,0,0]]
        for d in P: n[d-1]=[n[d-1][a]+lin(P[d][a],o) for a in range(3)]
        for d1,l in S.byl[y].items():
            X=both(A,[[sum(lin(T[a,b],Ro[W][d2]) for d2,T in l if d2 in Ro[W])+z for b in range(3)] for a in range(3)],put,same); n[d1-1]=[a+b for a,b in zip(n[d1-1],X)]
        zz=np.zeros((B.shape[1],A.shape[1]),A.dtype); n=[[x if type(x) is np.ndarray else zz for x in l] for l in n]
        third={k+1:both(A,X,lambda x: tr(B,x,A),same) for k,X in Ro[W].items() if k<S.reach[(y+k)%W]}
        if S.reach[y]: third[1]=o
        n.append(third)
        if Rh is None: return None,n
        h=S.mod.f[y]; I=np.eye(m,dtype=S.dt); return put([Ro[0][b]+S.dt(h[b])*I if b<2 and h[b] else Ro[0][b] for b in range(3)],Rh),n
    def left(S):
        for y in range(S.W): S.Lh,S.Lo=S.advL(y,S.Lh,S.Lo,S.AL[y])
        return S.shift()
    def shift(S): C=S.C[-1]; e=np.vdot(C,S.Lh@C); S.Lh=S.Lh-e*np.eye(len(C),dtype=S.dt); return float(e)
    def right(S):
        S.Rs=[None]*S.W
        for y in reversed(range(S.W)): S.Rs[y]=(S.Rh,S.Ro); S.Rh,S.Ro=S.advR(y,S.Rh,S.Ro,S.AR[y])
        C=S.C[-1]; e=np.vdot(C,C@S.Rh.T); S.Rh=S.Rh-e*np.eye(len(C),dtype=S.dt)
    def hac(S,y,Lh,Lo,Rh,Ro):
        W=S.W; h=S.mod.f[y]; m,r=len(Lh),len(Rh); I=np.eye(m,dtype=S.dt); Lb=[I*S.dt(h[b]) for b in range(3)]
        for d,M in S.mod.partners(y):
            for b in range(3): Lb[b]=Lb[b]+lin(M[:,b],Lo[d-1])
        for b,x in enumerate(Lo[W].get(1,[])): Lb[b]=Lb[b]+x
        left=block(Lh,Lb); right=block(Rh.T,[Ro[0][0].T,Ro[0][1].T,-Ro[0][2].T]); L=[Lo[d-1][a] for d in range(1,W) for a in range(3)]; R=[Ro[d][a].T for d in range(1,W) for a in range(3)]
        for k,X in Lo[W].items():
            if k>1: L+=X; R+=[x.T for x in Ro[W][k-1]]
        z=np.zeros((r,r),S.dt); extra=[]          # three-spin terms with their second spin here: (place in L, matrix on (spin, bond))
        for d1,l in S.byl[y].items():
            if d1==W: at=len(L); L+=Lo[W-1]; R+=[z]*3
            else: at=3*(d1-1)
            for a in range(3): Q=[sum(lin(T[a,b],Ro[W][d2]) for d2,T in l)+z for b in range(3)]; extra.append((at+a,block(z,[Q[0].T,Q[1].T,-Q[2].T])))
        L=np.hstack(L); R=np.hstack(R); n=L.shape[1]//m
        def f(x):
            wide=np.hstack(list(x)); Y=(x.reshape(2*m,r)@R).reshape(2,m,n,r).transpose(2,1,0,3).reshape(n*m,2*r)
            for i,Q in extra: Y[i*m:i*m+m]+=wide@Q
            return (left@x.reshape(2*m,r)).reshape(2,m,r)+(wide@right+L@Y).reshape(m,2,r).transpose(1,0,2)
        return f
    def hc(S,Lh,Lo,Rh,Ro):
        W=S.W; L=[x for l in Lo[:W] for x in l]+[x for k in Lo[W] for x in Lo[W][k]]; R=[x.T for l in Ro[:W] for x in l]+[x.T for k in Lo[W] for x in Ro[W][k]]; m,r=len(Lh),len(Rh); L=np.hstack([Lh]+L); R=np.hstack(R); n=R.shape[1]//r; Rt=Rh.T
        return lambda x: L@np.vstack([x,(x@R).reshape(m,n,r).transpose(1,0,2).reshape(n*m,r)])+x@Rt
    def sweep(S,k=3,kc=3):
        S.right(); Lh,Lo=S.Lh,S.Lo
        for y in range(S.W):
            Rh,Ro=S.Rs[y]
            AC=ground(S.hac(y,Lh,Lo,Rh,Ro),S.AL[y]@S.C[y],k); C=ground(S.hc(*S.advL(y,Lh,Lo,S.AL[y]),Rh,Ro),S.C[y],kc); Cl=ground(S.hc(Lh,Lo,*S.advR(y,Rh,Ro,S.AR[y])),S.C[y-1],kc); _,l,r=AC.shape
            S.AL[y]=isom(AC.reshape(2*l,r)@C.T).reshape(2,l,r); S.AR[y]=isom(AC.transpose(0,2,1).reshape(2*r,l)@Cl).reshape(2,r,l).transpose(0,2,1); S.C[y]=C; S.C[y-1]=Cl
            Lh,Lo=S.advL(y,Lh,Lo,S.AL[y])
        S.Lh,S.Lo=Lh,Lo; S.e=S.shift()
    def expand(S,m):
        W=S.W; S.right();S.right();S.left(); Lo=S.Lo; add=[]
        for y in range(W):
            n=(y+1)%W; AL,C,AR=S.AL[y],S.C[y],S.AR[n]; l,D=AL.shape[1:]; r=AR.shape[2]; k=min(m-D,2*l-D,2*r-D)
            NL=np.linalg.qr(AL.reshape(2*l,D),mode='complete')[0][:,D:]; NR=np.linalg.qr(AR.transpose(0,2,1).reshape(2*r,D),mode='complete')[0][:,D:]
            BL=NL.reshape(2,l,-1);BR=NR.reshape(2,r,-1).transpose(0,2,1)
            a=S.advL(y,None,Lo,AL@C,BL)[1]; b=S.advR(n,None,S.Rs[n][1],AR,BR)[1]
            G=sum(a[d][q]@b[d][q].T for d in range(W) for q in range(3))+sum(a[W][k][q]@b[W][k][q].T for k in a[W] for q in range(3)); u,_,v=np.linalg.svd(G,full_matrices=False)
            add.append((BL@u[:,:k],v[:k]@BR,k)); Lo=S.advL(y,None,Lo,AL)[1]
        nl,nr,nc=[],[],[]
        for y in range(W):
            kl,kr=add[y-1][2],add[y][2]; l,D=S.AL[y].shape[1:]
            X=np.zeros((2,l+kl,D+kr),S.dt); X[:,:l,:D]=S.AL[y]; X[:,:l,D:]=add[y][0]
            Y=np.zeros((2,l+kl,D+kr),S.dt); Y[:,:l,:D]=S.AR[y]; Y[:,l:,:D]=add[y-1][1]
            c=np.zeros((D+kr,D+kr),S.dt); c[:D,:D]=S.C[y]; nl.append(X);nr.append(Y);nc.append(c)
        k=add[-1][2]; pad=lambda X: np.pad(X,((0,k),(0,k))); more=lambda E: [[pad(x) for x in l] for l in E[:W]]+[{k:[pad(x) for x in v] for k,v in E[W].items()}]
        S.AL,S.AR,S.C=nl,nr,nc; S.Lh=pad(S.Lh);S.Rh=pad(S.Rh);S.Lo=more(S.Lo);S.Ro=more(S.Ro)
def optimise(mod,plan,log=print,S=None,until=math.inf,**k):
    """Search for the ground state of the strip; plan: (bond dimension, sweeps).  It stops when the next sweep, judged by the last one, would end after `until`."""
    W=mod.W; last=None
    if S is None: S=Strip(mod)
    if S.mod is not mod: S.use(mod); S.Lo[W]={}; S.Ro[W]={}; S.right(); S.left(); S.right(); S.left()
    for _ in range(10): S.sweep()
    for m,n in plan:
        ready=lambda: last is None or time.time()+last[0]*(m/last[1])**3<until
        if not ready(): log('no time for bond dimension',m); break
        while S.AL[0].shape[1]<m:
            D=S.AL[0].shape[1]; S.expand(min(m,2*D))
            for _ in range(2 if min(m,2*D)<m else 0): S.sweep(**k)
        for j in range(n):
            if not ready(): log('stopped after',j,'sweeps, no time for more'); break
            t=time.time(); S.sweep(**k); last=(time.time()-t,m)
        S.left(); log('strip of',W,'rows, bond dimension',m,'energy per column %.6f'%S.left())
    return S

def edge_model(W):
    """Strip Hamiltonian whose ground state is used as the trial state (guessed, no accuracy needed)."""
    m=Model(W); A=np.array
    m.h[0]=A([[-0.4182042,-0.5578086,0.],
[0.353866,-0.130577,0.],
[0.,0.,-0.4003296]])
    m.h[1]=A([[-0.5317912,-0.8398788,0.],
[0.8843865,-0.5476303,0.],
[0.,0.,-1.0132262]])
    m.h[2]=A([[-0.4989214,-0.8665749,0.],
[0.8701089,-0.4945979,0.],
[0.,0.,-0.9981066]])
    m.h[5]=A([[-0.4942297,-0.8671379,0.],
[0.8629288,-0.4984121,0.],
[0.,0.,-0.9980184]])
    m.h[6]=A([[-0.5103546,-0.8365131,0.],
[0.90392,-0.5408394,0.],
[0.,0.,-0.9697081]])
    m.h[7]=A([[-0.5335974,-0.5521844,0.],
[0.476774,-0.3183289,0.],
[0.,0.,-0.3133661]])
    m.v[1]=A([[-0.0124065,0.8909181,0.],
[-0.8268335,-0.1599699,0.],
[0.,0.,-1.0102983]])
    m.v[2]=A([[-0.5099575,0.8518794,0.],
[-0.8644021,-0.516172,0.],
[0.,0.,-1.0013787]])
    m.v[6]=A([[-0.505494,0.8495808,0.],
[-0.842352,-0.5137407,0.],
[0.,0.,-0.9958604]])
    m.v[7]=A([[-0.0265634,0.8689613,0.],
[-0.8748418,-0.1649803,0.],
[0.,0.,-0.9270971]])
    m.d[0]=A([[-0.6557677,0.5237121,0.],
[-0.5446882,-0.8293716,0.],
[0.,0.,-0.8890276]])
    m.d[1]=A([[-0.4879791,0.8719589,0.],
[-0.8709488,-0.4822318,0.],
[0.,0.,-0.9937081]])
    m.d[5]=A([[-0.4764168,0.8698479,0.],
[-0.8692883,-0.4760334,0.],
[0.,0.,-0.9963303]])
    m.d[6]=A([[-0.6536276,0.5648755,0.],
[-0.4652741,-0.7059513,0.],
[0.,0.,-0.8495648]])
    m.f[0]=A([0.3267935,-0.7751946,0.])
    m.f[1]=A([0.0235336,0.0337703,0.])
    m.f[2]=A([-0.0063276,0.0014979,0.])
    m.f[5]=A([0.0031441,0.0092288,0.])
    m.f[6]=A([-0.0457692,0.0140161,0.])
    m.f[7]=A([-0.2553471,-0.6419196,0.])
    m.tri.append([7,1,8,A([[[-0.4213326,-0.1484733,0.],
[-0.1344523,-0.0995953,0.],
[0.,0.,-0.0689208]],

[[-0.05189,-0.048529,0.],
[-0.3014176,0.0194249,0.],
[0.,0.,0.2911667]],

[[0.,0.,0.400949],
[0.,0.,0.0546564],
[0.220692,0.0388424,0.]]])])
    m.tri.append([7,8,8,A([[[0.2584201,0.2843881,0.],
[-0.2889318,-0.1601688,0.],
[0.,0.,0.0454466]],

[[0.4248281,0.0497093,0.],
[0.4396677,0.2210713,0.],
[0.,0.,-0.1409793]],

[[0.,0.,0.1916626],
[0.,0.,0.2397977],
[-0.2430724,-0.0323344,0.]]])])
    m.tri.append([6,7,1,A([[[0.1522057,-0.0350586,0.],
[0.3236118,-0.1135307,0.],
[0.,0.,0.267977]],

[[-0.1084196,0.068186,0.],
[0.1918732,0.3573834,0.],
[0.,0.,-0.0299472]],

[[0.,0.,-0.1095275],
[0.,0.,-0.1086602],
[0.0300219,0.0954533,0.]]])])
    m.tri.append([7,8,7,A([[[0.0773902,0.0731804,0.],
[-0.1603925,0.1017164,0.],
[0.,0.,-0.0489426]],

[[-0.1741549,-0.163497,0.],
[0.105363,-0.1635088,0.],
[0.,0.,0.038148]],

[[0.,0.,0.0170069],
[0.,0.,0.3237164],
[0.1336321,0.2639875,0.]]])])
    m.tri.append([6,8,1,A([[[-0.0408185,0.0453017,0.],
[0.1015595,-0.0286327,0.],
[0.,0.,0.0388588]],

[[-0.078705,-0.0682413,0.],
[-0.0718675,-0.044003,0.],
[0.,0.,-0.0039789]],

[[0.,0.,0.0041472],
[0.,0.,0.033577],
[0.0128242,0.0021495,0.]]])])
    m.tri.append([7,1,7,A([[[0.0871532,0.0308973,0.],
[-0.0188699,0.028714,0.],
[0.,0.,0.0037092]],

[[0.0224549,0.0857357,0.],
[-0.0421111,0.1420803,0.],
[0.,0.,0.0476905]],

[[0.,0.,0.1112749],
[0.,0.,-0.1324282],
[0.0214255,-0.1452583,0.]]])])
    m.tri.append([0,8,1,A([[[0.4310115,-0.0352205,0.],
[-0.1185403,0.3273307,0.],
[0.,0.,-0.2269912]],

[[-0.1231347,-0.0043028,0.],
[0.0336086,-0.0333607,0.],
[0.,0.,0.1225354]],

[[0.,0.,-0.4121914],
[0.,0.,0.0461732],
[0.1233945,0.2521449,0.]]])])
    m.tri.append([0,8,8,A([[[-0.2389975,0.3173731,0.],
[-0.4003673,-0.4182202,0.],
[0.,0.,0.2961278]],

[[0.2159677,0.0637355,0.],
[0.3644469,0.1152813,0.],
[0.,0.,0.0459224]],

[[0.,0.,-0.1185099],
[0.,0.,0.2598933],
[-0.1375759,-0.1216239,0.]]])])
    m.tri.append([1,1,7,A([[[-0.0936674,-0.1322454,0.],
[0.3486787,-0.2642208,0.],
[0.,0.,-0.0339746]],

[[-0.1002839,-0.1763954,0.],
[0.0449396,0.4801773,0.],
[0.,0.,0.1524146]],

[[0.,0.,0.1253751],
[0.,0.,-0.1041106],
[-0.3315976,-0.0193779,0.]]])])
    m.tri.append([0,7,8,A([[[-0.1578921,-0.1411055,0.],
[-0.1806294,-0.0695461,0.],
[0.,0.,-0.0989009]],

[[0.0406047,0.1862779,0.],
[-0.1609863,-0.1361544,0.],
[0.,0.,0.2726279]],

[[0.,0.,0.0159211],
[0.,0.,0.3078091],
[0.008229,0.0361129,0.]]])])
    m.tri.append([1,1,8,A([[[0.0306976,-0.0773883,0.],
[0.1066123,0.0954022,0.],
[0.,0.,-0.0463144]],

[[0.0242198,0.0914625,0.],
[0.0086438,-0.0793428,0.],
[0.,0.,0.0551973]],

[[0.,0.,-0.0202692],
[0.,0.,0.0253225],
[-0.0180268,0.0015431,0.]]])])
    m.tri.append([0,7,1,A([[[-0.0119702,0.0795712,0.],
[0.0575831,-0.1060546,0.],
[0.,0.,-0.0262472]],

[[0.0760527,-0.1010266,0.],
[-0.0786535,0.1971238,0.],
[0.,0.,-0.1792685]],

[[0.,0.,-0.1374184],
[0.,0.,-0.104148],
[-0.0040171,0.0127226,0.]]])])
    return m
# ---------- gates, in units of 2^-15 and 2^-12 ----------
GATE_F="""
00031|NsC0|NsBRfUnIWV|r+W`ilO3UEG<n<lWdkWh4<ZJQQd9k7Ivbh@=n>Y7)~_JMlSYMweN>yY=gFh9OPq!|Sxx(v<@4*O!n7UI3ACqXYx{w1l0P98F_lL(EJNiokUJpiXbPL$!vwE3vPSp00})J$=eMiT|gLW<3m&kMOt-73zr3`nv($gEB<Wz8h4hN{f_30LQoYu!Nb5D2!)bjzXnA3=3~ai`$tj#epsZVQ8JX|4=l^ywvf-MJNVrHsBOH&R1rQ;0i4<<FX;v0B%G(Qmuxl)u-n;8DdxjrwS8NN0qj10N2RMcMrBHKQ2GC#EYifB&w)D&f3+-NnR4x4bxP;9{sFBo$+a|8Al6$T2*$}Wt+#qOF9y@`P`@B@G#qBKjUCp61aoKKBG6D+i24{)vr{oPoxcYBDN$}o;M2ilFob|&HBxUB}hq!BoB!Z!9{~14nE*%Om(`%RjsN$*hUqAF7lL(2?-%8A-XI@=m`U6^ee^?QN=Y67-KUycJ7^jq0?+W=6ruQub3$wTjS=utiHa8fVlhioPdEM$$?D?uY#RcG|i8~;JVT3vke-K9SNV^7*RJZ914zGgA)@0mkMQ}HSYogCV{{<))0_Z(b=Ni5`zQrSby%kmtXT!rTg-O%PsL0vWb%G;%uM)"""
GATE_V="""
0006Y|NsB%ii7OZ?=9E{Z~6YDHBT(6D7<3<zvLzFZme9LLTMQibGZqHyWb4$BsYj_U(=#fRa9e;T?2M$sn&3T7S8u_LzwmV)wOX&BG5?J`dx9QZt}M>0-=4tV)MHNr4W9#2r9O1cluQN@9#h+iIxvMsPIFV;UnfuE(bKU0Co$*5tEl%U6-SbxuADlt0QB!cH|WDM&1N9?6xyH-^}fW#!0=q=G5f{tOxypcDmq(_%H+W+!YA6r6mq!6k3%vvsP`C>(DbKQgQ(3%C8vi9D^|UYot;@jua&3m!jhh0QvzNM2pToEbGd{_Ui*^Rla8}y)Zz^48FD9&xWjQxS#okpa>G1aVo6VtQq?)yq-N}5&5@hyc1@9MaE*})~IizyYH=jWKwae=9{XA^go9ya$0wc18<0CO6V|l4-(A0Y`=P%Q)#a7s!N+(C--xZr9#o|46J?Zld$sWWnwP<Oa8TNs_7s@y!{W$*d%3&6R`ZqY18J|=mR1dk&@hc7_ORH2}1sG?v_>x4O8(%2)!(g`zU^U4h<W^+-SxjNgg4=S0d|x{~vaXqyA+iZBK{v@=LCwSpyC#R}S^^6GT@G3E6+Vg+k2ZE5PfRLbUC82c>k~OO$??i?l^-PW?0YEp9j?O*4-^+dVQniamyOhynn#ZAeG0h}76WFS&a5&jnaA0Aq@koiQZ2o@n0#$G2Q5qUIH71o3n~mSTisqNd6{)4%Z!8Nb4MVa>}B7B&!Kx0lU8H7>V{n#~L}zVW={Da&nXuk*yfzMopIWWMtw*7ke%MCgNYeqJSG<c?5&8dpzW?ZDRCN*hD;{w_&@yG?lLh61MxS&t3UFrZyF;WVR@_%%9tKca8mG!~P7{7fT>pTj7czDLqigQ>d1oHE<rbbJ8?Z8X;D?QY^TmQ_2xl?#_Tgs!WS4Z_h{4nU2eD-;64M=k>$Mug-|?s-gi#dwrLYAHQdL;|~IAp+^T&1hxWVd84Ll-)n64Ax?-LjciO`fg~Gh}rM4G|xgm{)vQYff2!~{_Iak#(EEUD7Zd?2@>zx@@<x({6NDx#5vS{v39~c8V&1M0`%l3c@;*6zDn}6NU(eeWILG0MIL6@wfZIJJjS0$YXfg87k_M58X|G*MTT=-zKi8eJ|Av6Uy%uj9sIcBiZBnjlrXE7xr5reT6!$RSvVW7"""
GATE_G="""
004l1|NsC0hbRwDvT44b>(#m2IA4Mk5?AxqpP2me4Y;^uzat0I@nIS~A!I_1Iop}ovv{l2SFN{SEFo756BcDlPICCHcKhkRwb7g+;zoi>mhmvzNH0<-b!R?Qjs`_IJ|>Ub(nShm<VG8>;ufdYb=fOk41VyPJgn~vw{_ABUn50=6(QjLUE3#o5BdOzEQk^SSw-;w`|xYjUc@v@8PG1LNb?h-E$f9AWTT-hsO3DD3dTYG6;E3tZ#iqHi~GtYx?HqUP^unA0C{w3Q6;{KE1u!;1fH}43`%ZlR~jCnuBAJ1I1#0}Nqc{Q%iYJ<16G1-XnsOhr)wa=o(PXr^y;}CH@~HXTBlQ`VaA>m-d1K(z_m>C8wGA51$-DTal@DdQuy-?)&ekTg{(8BGHo-<3jl+Q%%2y`RV|LdY<^_-#!9);C@H=<;A2Che^Co~`=5e`f6z@4qJ^}{??eiG234jjq!DH|fIBP)lO&XASJCZn;eQ)c4qPc$Z2#vYX35ZYsBq-u1`y+CL(CIxDJG9!oJ)P7JLk+9m`@`BG>@LaApKKlFa#vYZuxX8t`}o)75{ypcgImU3S2YBa!+|MT^p0idePFwumBmGu#Q=DdnnvZz3V2JUSpE{GML2DOWfRk`YHp8Sd&d9!Q1K(Oy&ppCQRx~Fg;aXt5_nd53K-w_hFAoSBHtCWw%lR7m#6#j6^B8han(PGG$@?)Fs-}hIOn?^OaE~Qh995L`|D#wdTc!OREL!_h<_>r8RG*XBcWv7Lx;SnVdI35Qs_b3jzufL-B|`g+*&w=r^lc_~i=uN!+Wz_T3IdbBfu4-Cx;YGq?T{QZEG6vn<z@2~yQay=d_bZ*<4ySD~4A$GrzS#M9~hmzF!rd8wPql&{v2juNg@$V_L%hL$}~bkSaRIk`18sUVNsY<NO_b`$s)?~E5ga~YyKz0Bd5+~VTONYHp`T*5y)R(K*L-0_&9jw>W=@5}rKFCO=SEMj|nzJ9uCBb&sBBN^0vav;{fco}4)vfu7D9=flb02EV2MLuizdsz?(<AXbaz6`L{-@W~545)}+8->w5z~&^<3`EbYO>2W*9x6tlA=lZFA9*WyNGKyHW8S15_Tnf_MGKPW853CAIQ~u{PlLII@^h?=bKHycH*8ZCp}bhyOq+`@)MZLn#?=i%TlK@RmRhb5f3-z`<x?(Qvpt(mD}VKR?gOB&%D%Fj>_~9{5FT0(i%Cf~rVkpv8w8fR3U|!PIg6>=Y@WxeIiRv)rvU2U>0IZs1mv+v`~SQdC7<77BO)dhpK-MX1LIS4HYpiYAiJ)hBULfy<We3^GPr-)yYc~|GQ`7qUz%qp<!Ap#49D^EbWNN$YhS{BG}5W|V|zk3!O$HEs3PE8()rrVsT!tZNM^gtPWf)a=ZS|t5UqnIZQ!If7A@d6<1JZl5<Q=T<{CPNf^P>f`SnHK0Nl^JZzQJTP1yd&G*X`0l=*#uMNr=vW!|hrnz*@qu|fI)ExPn}6fOUMZ+uZTX1ke8_=Vi*r7p6oiM@H725w8*^_UC%P-+L0R7c$vs4))?M6|X=j9V0kL^rG1kH1}4?(am{!|d#cCXN?`Voz$B8Y~eNr%&Gnb1!KZIE@@;xc`m?RZA_&1Aqf3+x+N~vJ(pwm4EKPy$<5c+Sc*l8dzmHa`C%zmL?#XtKrJbkTQmmYrWxURIoV*<>vvrtV103l@;`AhJ<a*?Hdbx!K<zmEjZ1`q9FSNERpR++aluktSbb<;K%Mmr2&HZ%MIh5pv=7oZW6+*lY+-Y)6}7{s}sxv#obn;UNKha3hp0$Q&_DUn?lm|uWq9+QhI)1sn)jYvEZ(3V{7c=vo$PZ12Nr`7?Knvvj|bXG*Mx}f|UVI<Np)agC&^?L-%Heu`3l+KI>-pf&>Q8q;&ZqB&+Us>oqaBf&-oZma#;Ly?F{`a5)P)#kN8g?q1TWG+s`rCu=tFcjVi|R=2-<t%Z~P?LO=Uoq19SW8Y2zyyzfRnQPv|89Ok6?dL9j0wtOfSdWk)9zx|tppL2W%`Pc9%yd5u|MpykPurDife-{nVV+KBs%%1stJhpzb8Q@V3UaF<6LA+rU8GaVVytKF*m=wxJhDgJZMs~>7JW{nQ(k5z#*3RP86_5~yt8H-e?6|dLSePIeavk_s(cPusbkdxewN%*C39A+>YrWV8*=ydBDX9VU72nsjxt9`ZXW2L|1{w^3hJ{%rxlBVCj@B3_LLbt_bS`vwh2a3onnvEh(})a=nUsbB39rA>K*3goU2$|6GAd$RuCjPm44KvG2Nw$Et|n*$xByKyYt-bq!-q9FMMkkA!z?asGN`No!ri(U=D^(1ze7Z_RFuYn?JbT^w(exd!-3@QCD;vRooR{$2(8h;95w67yqVe%0@#dxI@K#GS_lHSQ+60s!e*S>BL-JRSX4uHF<m<RxTjOM@7r^4%WvMOj2o-pBWEky8gXT>9ya98J;fp{?+luoFQtuK3Td|DZ@^SpH_Lmh?SMab;bA|v2W$THU&a&g(@rR`wT`~A8l#&SVo+DQW*T57QfO!nm@JvE2lHm3YSQtBE*;QuaJH<8DK{Cg%Y9@4@jNd*Q5qC<%wmL)3itDb&E$z1q6@d7uXU>gF0E7Yd2^VHClb-=2nCj4jK)9x_-DiZB<4s?aT?&@QW#0s2mKKR9AJlki5i~qeQFey&!w#TGZB@2f*W?mK|x`W0yHdIq=jAGh5mIWEVQIow_HrdDUZuta0}2<*SNXWsx+iLO1)cWf3PJ1Ue(Jcu()8Z}cb(w?#%HJTXJ+IiNhh^Nhd~7aIA55;jMZ)a;~M2jX(6i2i5x2;9K0gX+%zn{*$}q;PpH2_>tY&PayhxPIG5AGOGU)9(px45}G_s&pjL^1<O#c1Z6e{Z6E>zhqe-3Vrtq?YkW(&7oi7-G>$Q!W2jTq~!vA+fcg;R;zXUmsPMNrVY(#Yw0VB2d5i^utd|=zR^58G;m@3>|k+;j_fU-A#;aU0nQG*^XF|yB=TEs5KNT}i#Ri2Jpyo`70`p`)MJC^-pu^p01VBSjGzNR=?ht@pb&S*WZ#%29b-jJ;==NGeNrizfJxGn^Dxb#zTj4NWt@|>#~^H>Bc`04gP|a;=v#&)mdV~lXwA}d1pi@0+xm@=zJ_I&W2eSMt41(`jCo3QL-C0eY$^1Ql-G2v$yZ0{0u5BsreW=5j2TwuS<7~u5maO#%lF%kwG_yQOmZ^1Mzd!^uD}$(h9EJF4~ll%s2om7?2PZX0yD65DKN@bd12Etf6xQPqXZWr(T<NDgY5&2Q1-{G0=@{P1u;OOhrCmc2zpN&x?D@G=T!qwC*XIiP>e9<H^gw@dnRY&;^)P4x<riGzArhS&vmsS7--$IyQqZOahaIGDyR(r^e}{LW_{oOP83<RN|}16=0{T4U{}!yp`ASTr26;G;381S6sO{<$HgDXJP=Ec?h*CLPR^XJyytq*F$^jvtmlPNC6uJB)Mr9y{`J1}(7kWku^LXD$TX3loCJEUljcYR$p8I9LN&3u7v|@gsMzD?$*k6UM*u<R{{-}P=<MkuXFJ}VM-;(|G%57lEHSwhBGZl50FN(9g!NQ6yH-eV_8<#iolHW=;gn)lybS#`YV*4<{|;$x%_uS3JhD@>i4A3|DQJY6`-rP$`u+0T{0?so;v(6PP()+0uys_sCiqIP>vI>yCmVrz)icxc+y49-!2%>~g*NJ-_;MuBHmAvf4b8h>1+Bf*$EhO4(Z5RN_;mnQALiQzHZ|<>ub)HmY<_FjO`?exl(q$LH~Ad24qg<C9Ddas%dsSP!T?dKdSz}*6FtWlM@f*>Zh~MSw!hXjealRkse|oW8S97Q&YdE!uB!c8{`ngZ-H-?0PgA)MUu()QXl0^^tx7c0wO-XmppS=LV2WR=(mNc{8>U1{_am#^2n~pg;QV-*?i6lFQZMT^r$<KGpz{;Wj*3Lm$?xg8j{`tnNL@+ZK<(|Q4{2S+j}1{G;eLRe$~_+*15KnB2qc<u9<Bk<Ih5w9rtZ!qe$?FbI&s8Uo{m}XPxDuZNlz-A2$U3M)77NOO7muki2#|#T`K@B0uYx#>s`cht9);T8*q#O
+_vks*Q{ehljC#+=L;fmMYJ)$F!=iSmvRn0<jJ@fYEn<L8YZ4Uo$W0?T-L08hgH-My}DHrCQ1yu{b`9k4(N0Lz2b@;&BsaCUS+w=F~QF2QDDvGMgxJqZ&HWExkdTxNBdG9cG3T<UM56L%#cafw+J-f!P#^3=jb)oO#c7*PK5qe))`IIt9%Y^6OZ4i3YrfMVeO0ma9`vFbz}ZKX2f^V=~=98WK=kk81{%;++>#D8180BXcwJjPfj(4BLkXvr6e<>nsmb+wd;0ynzkbJNlqS<p2-@#W4mPplp2wGacli4r9|STRU4yQW6ppLyZY9o>LaDOP)J#e1ReN_;o}MYopL1veFu7baW;6w4}-TE0g>+x<N^-Op--|zVKxY8q46Bs^Y+hx5<2ZitU&9*#W{UGHB~GhuKeZ3@TpMp_5b6(H->j+FpuvSg@DMBD}=9Lq1i3F$_~ny3pt5<eTw1`YeM@;?*(%@;s~<t@YGt$*00+OSv&E^$6CEr6|$5tW&>Cs2vJT7)W#Lszg;*9>>a!dZr}6{ZR#M4VCR#Oc_j(2&R>pyi`uGs#Ee$43w#%1MQd{Xn7N;R>5*XG!yR2chYXJlbq8UR%;}ji)4q22=||)zO?Vqz2L-L^QFe+LQ?E5TVDx6P;bTYsC{Y_-ToO<-Jk9u=CV&#gWPz`cI2sMV%PKP>%uj^BjHs}EUTq3z*ZtZ0*-@H7yLb%U{KT!}ioIBEI(`6atxPa91`cweFNUup!!AfqbVF$8DgVr-BJ2BbPP&&jRP6=V{bfb$PGo0c9?(8)E$pm1yPH^Qa)^%CAu?52nCfGk5in7nkLRu1d9=FL^v<T78^v4yqrxx7crkQ=Mry19rE57RI<Vea-aWD?dsAeG{958aqEkYT%$5Rk3r6vjDlpeWqUY>qu0ukvS0ESPN$@MeKY`od3)+g{im`gFOsd|U`A5w!ygsXVPm)U@HSIbu;3(nxkDk|9n!2+;cMcZfwUyfn)ruU_k$X_J1;b~h0-E90tP^&&G<4^bqLIi<hwV#EYfS+<vo!rF@Rlw=^P-K2fy2?#RVT$Hfe}FtfRYKU5ux12b0m~xj}7F#;4N7i_t{mE`u-NoDubmfF-xph`^xE$hlW=_$NpcSyAAq5GPR!4DJ}B@XniqW+kXjHC%q6AO+pG+<a2>*Uz@YT7ME++vpu!Lw#%5G%$9?}7!+(N((4Nw2;=^OZvus8xjCcK1>VX}?(icz7@-eY^&})!jHZg%b_|a)0YI=Ge!jppQRy_O@2?6NS|#hAO+PR42Ad6f2|=%Ev59<;QC|$(SDU3RSw<Fk6NlC7d(Z(Q(u@_va(NRDSL=^^vEJq$;4Y$cT_lHjK-!P^eRkcX9e?dgMp>iY=VU;e_BFMslwpu*NdK*N^vZO6Q8uQd1&n1qHK<v#XmOfw&oz@JitdyOoYUoLhYU~F@Q(R#>mmYu1`={eyW~@msx>L7-XqZQ^0TZ&5R#cgD=;Gkz??utXRcA><uNAgUGKsXGoGaGX-R(qP#9xgh3Eom%h_x7SYqbuCdPw1a?*|dN+x^oU(6lm6@=rK!pQ+lm|T$Z7+hFcV*?A9I+s`|yt-<V!!CBnV!oP74IRBh%KvV0<OZb-1>KwW--RY=!XUeUBnIky(&0+O)UgbaQyW5*XFk+8gy~>mlUzy;h?wUA4Pph$oDcnzUBlZ0pmFtbk<Y#^Q=9{0p#b$dd~q{e&{FUaT-=vlR4-5GSDpSe5T=0y6hfeA1vp+TK}LfhVF_9K6;Tuu8=#m{2!k_IDO+2u{^vYk;({HNwmQ;#z!5TrH?(A=g|TU}Wzq2+Dtpuy6(E4KVlquitWptwBG+1uSF~ATguYa@URjf6UFHMz&t&m6I}6rhx2Tw>kz5G7#RIz&4mtEEVAT?!M>q5N_wpF*{DOqXU4{Fl-kSAvgI<xYZpot}C#R=`ytVWc1WJVq>`$|h?V}-i^b?K+U{gA5aB;Q$1RUK2^Z?g&r_Q%8V?`2s;i~S1J1hW9a0o>r+rz%fC=KPfsG{tV1(w8k3NM~BxbIH+^a|?wGB3T8d?^5K1R08aYI#-<_O&4+^=CF{1FW;zV2zCMf5R{S+*B@Xt~Y3y)Fy06AOO`IMyz;@(s;9T;9OX2f4$W{NV%t=eZF)K?j0YHGE2dtwhucm4Os@Z+?Xr7{pHw6MN%>?fxW5G&JN80s!pKbj?)xWHJUwXJeL?EO5X`xOMWP}`iL&Bo53aompnWHTd+UNTRaQ)npA`L&A3F&A(|SDf$OrbRvfDhrSA6GqSGF9USMxf2cc8xmCvY*B8k8;y1QhJQogp%sW;P9740}*U{+_9uiLI(!Klb6@fc3(^M|6`aR;M;JtS1B?W(h04g-5{-lhn9&w+V{XU387W+xK6SmnY3cv#S;v5$a4)5A|~Pp243mZZNHE7@E3D}z%HI1lj<5$Y!evvx6MD2J_+Cz7Z~t9Qhr>4kA+VS(G0J_d^KVikt)w_8LZWd2DA)%Mv%<)xY;yv5AE!`uTWqIZtH6^P^3G_S~?cXA}i_@F)7*!)I0m`xQ~xP`0l+6Phfs4x{sggA{BItM=?l}G+DYV7e7yeC6l$12=KA*bvAV(jIS&!UX5V#VkjYS%X6g@nSDXw@~RN6xVFzq`G~o9%EGWUiIE?Dl42Y;H4EsbU$Ah+?&}YHUK*8;o%(P(WAia!Ws`T4WRtS#tqNU7);%>Uht_OeRVB*Y}f5;aq~5&U~wgw>AkEI?GaaX>x@Sc73FY<>n602xx5ayX_lDyk;Pp{EXoqeuF5XIJu8onfc~E?{8bD=V#}g#niIJL?$*+EYb(sY>McM4ItXza|K%FEob9A)FXyODaoV47}M0>G`-jT^GiW)D}TnicHl91h&)}oX|uu&v$oz^9yo4*FBfdGwN&Fd$LAW>Fad<rYlfKN%vZ=0*VU-JT;cW1KH#licErreMyC3rwht<k@Xqz)iduzW`wSczHVuBZXD0mBADeqLT?-7c_kWoI02}znh{>Z{0?hd={asIhb&M0vrNQm%=HjJNz-L+R3OXl`ux8`{*P-qOW9f6j^Y^;HZq>6^pFD9d=P5j)ohw2CN<*5cVNt(cnGQY)Z^?tunK4h1-dKR1=UzYxKd9h@Tzw~c5r=e!Y~^-Lbfh2#??ZK7F_-mIIaq+!)%3+!`BVtkhKRB7c49z(kGV~Q6u)*%{%ud64mknH1_DToG&PjuW}}Zb3Y~H^7*ux-<m?H#(@yMVP=HAx=DRJA&0dmQ&<(xX_LvmLi_imax}v`gD1%bC**;)-ua2-lr1=i{#GIBD<FFnJGZX;X{v!qeZ{C4pGTaPMrd<M6P+vm<Q%L1P<e3*Sl5deGzU_Z~gy-gfPj)A5AE_nfU<?;T)M2()o-O*`8o@N*#7cuCzZH-zGY*lYru=p%y{|EqW>QP1civHlZ`&aOv}24uTf=Xat2Nqh{yU%bB?#9iKA1q01KUL!yX&I)V_+Z?5^C3`@N=n3KrcLy?D%WlWBG;j7*lAnXPZ6=<@j{*iJUv_F4h>x&ZeBC;sTex{XKZKN@=%A?9<$5JO9k+GmNu>9V03xugbY9@N`%fL7IV%<fhj`jGT|BBX`sH>PF3PAZ~5|%cCbpzUwJt(Gy?xjX~RSnCw4AMRAr92NtunS1@6P)IM!_wT63aGM8ZsdAJBsl01F6*l<*hsS>WTmr+*UX>K3+KQA(dn?oB%UKo#V;vlW@xd5{~xWHY$zL*?^8bVHGVzVfZp5F3aMr)MeLub}xX0U6Mnc>?G^l--bIyZ9=C-x8Ed1s2%z6-Mf&4D@(J31@J6lC3+Cw!ikUHm?f0NLCPI6Ke_CJd7yxdaOUfzR@krY}l=*Pk!*5Rp%eCMI1YAEihM;;~3K%cilhk>Fp?dGM9+I@Bh0_`M=joI|UV@j`t~h8)-pK)mse5y0n23qHzhh#|Zo6!<KIe9jB+{e7$!*U?g-@Vv3>ORs-yl3eGIrs&%V`Q{Y|B~7JTuocu2Tz<cA;`PWX9I<BwentVRN3>cdk3A17BLme~YY+svRKOnO`u~1Okpcy95kFxMMY8+)2%FrC(8RuX17g2O98atb
wIvZx62qn&Z}u~#k}^{h{(h{fvju+<hjN4%3=jlhW8lN~x@UfT&piP}Jtgyw#@f*%o}ew|_DFMAlF(os^Kfj5Vq#u{yA@I^4EioSd6Qc)fU=|925nwK_92ScVQ-Hfk3rV<0|CedQY^1)uB~vL_}qkwU~?B`b^NWpB~mosf7X)-2?6ZLI~c((O{q6!?By1Y<$HO82m@T`nN+mzOzN`KwB{fOCfSd0I~ZOJz9M4jDnqCCtvbscl3{%6^v1o)n}OAN{Y38t7lPC2$TvYiVC7hKzQROz>UnjK?S-3BsoU{dGkm9X3UBw*lEjt|#7-bAz2mbSC{e|WkHrxdp8cLbvmh2Sf40vn&p!aLF1FVp$U?;EZNsv^&(zl0o9p)eY<)e3v&qV}_ID!W_6eZI3ZOO4xSEQ&A$1p!O&c%*j3BUKl|XBCo>^8I(_E@F^?wwSm2Ny|9RkjshO=>2&Ul^J(JJ?6eB#3t-BgXS9qqT`{DU7tzSlJ#kciu6c&Ix{*=&`&OL-jK<QYtP_H7b*l!W6T<ygvFDe}2?74_<`hzsdWx(~VmTNbDZ3|!RLb&NZGSvuzHe<ws6)+7>jp+CN!A0|O8K|1LJ67=J<7_*|ZvucmhzX)QIq$KEX;y1qsP-05)@TQ0gxKt6u;T^ndnud{faeDz=6dzQWb-G994p+d@-<M1GVm6|V0QhuA=&N+dPn!iyNmS;`0!+SOUmH6`lv^%x1gp+IiTSwm+(Ef$*Ds?IT}D`VaQvEwwKGf7g?r+DQo8E;5+Y!ip!jWjLX4(8lhsj&kd&fkY9qN4_cq?K`Dp%dtgXIm$r@HNHp3A2f-?)Izjn8!93gQ0KAN!u;^+k$5eToEFpSv~e9Ga&Yg&{6+)xw*J9W&kjYN?DeV{bLfAHe*F3W!0O8Fjm{w6o>A}+t2j;w|TDo>%-a7J<u_T>CH&zcsQvEuzsfT<+GwR`q(O%F&MGO?_RT==@ND7w2(Cv9!S^#ofDYBSlRlPGq4<^gr|gnfZd>=r2L9P^`aH(LoD(Y<-B_x7q8X$drH$X$=>qb|pu(X@SXACt10+ucDss*G3!0-MWexzqG>tEqiVK-=F)3xzkG{peRI>AMfJ^zImsf$x#W3?|$KoP<zE?*q0<Cc97zd+c}RAWiI6^t%0fk8MExzsV>&a`0!Y)7xD)G!xG4a2f#2b8u$xPmV~xZ!*4<Z;Z>`-!v28M8Fr%4i%8RPkDMe@s`I6JPgNZe=N67d}TRNaE@@Dcd3&A{%yOet1pjV`1I=$TtdKM`t#`XbD{A#QfM{{Aa-sGP?ugV0e><qMxNq4zlTDE{WcCJZw^qLz0k|50f{@0hgdC`t;u!Jmr4CR)BTkxOSDcYYuQn}g9u;T0FSjI@rm;S-6z<i4v54fx+30;1H=ce+w@c%CoV{0pp7UT?LE1Jjl9f?k)@8TgnT)h12@0B;Hj&<o=&-n2d-G!ScC;{=Sp2rl~is<JKcH8`I~^)>ZnWG$YWiT@eRlVnQ99+sgjnoc7d_1hJ;NXnl?U3dc*X`V$u-&`z+>lFUh92mCSNK=hi#GI1DPC7YdG}q;o7ZvC^+ajf}as2%OP&SPmL=tn+h-=HdWJ&ct|a>z|joa0b|`h#XQ$Z_t3iKXV+2Cehl8h}t`Qbr((%;kj`j$N;H*cQ?Zxd^d4t8fli{2i0y1H<sx+woq~P)H3)^HQYRS0dl$Kpm0%eK<&)2GxvxwIsNx9*Ig!qPnKk1GO`+4Ro;kq5tEV%8m^xoRH;)AD*vtu-VFqNEZD>kr#ksl#1Gk*P_n+&q?G`pFnCv+{D+8tUNyoKh2boruysY{n6l#}j7q+jjpGtFmzncR#cjR0eF!n*#z|e~y_iJ6ZEirV?|Yom@7gykg9BZdZ)xVN4VkszRrzDJRpys19Vj`pdnl3$%Kj3<gaxxxl27LYo6>QWu8K7Vn^*UJEc4?BH_L^BuLN?aPhwL*mj+Ot{&`Ml$4|pcBg4W%Ok_Rn7A|B^9V=r)rXr;qf-f`Yz8S{n<xaP+-1(^Q9vdZFk{je+T?N!v7B{_Y&@>KCy*suu-S4ck)>lgIMUj}v^4cP7`@uG}JG})R?C(24D<0aw`wZ9zwqvrB5<TQ;tPuKYaM9(IuJ$MQZS^eq0Bf<ycY%^MN4rn0oE6Xw0e_`BX324;NcKvB4;i*4Js&@Iek{glejjm19uN@^tD%FD*%E8XyTr@1YyRz~esSn2Ol+-wZibOAqeu>rx$H`U-55?F5$%O@{MdDZ^?E&#54c!r!Gl3a2t2Nh0N%+qWEwzQF-|ik<E8fV8>5Mk)iI*)#OGL0@xsSg$Lkl~J}IU-b25Kfp<wkwpDcC*ausNzFbN_KR8TqNk}a`;v&rgNq@|<Mbd^zh-iogRf``2`@bv8p`N~lqD7s^L`|H=5)CQgNB68ofs)#MdpVgNI%tG_43Gxj&L6C)#JUTlVqZb`ipMEm8a*{|3A;QgaSG@Ms-`H}DJMrM%>(IXAj@*3Uun}uSJVT+RXv6wg*V|#~R1*YuSXvnUlJ%9IZMG2{*x~K_Pjsd{uD4scw;g0TELS|Q!aK19VknHXO-cdA-$~n%5JwFatfuaM7b#>}3pkL%4OxentbDy#Ya4Aa?XC=O9W>e5<;^*(X)_|F2MM(o&foDJ)i!AK+7lYrS=%I81b7`aA?sJlm$_$4`GVyn8_VuRm5<_*2#f;o^ye%2&z{l)%DEJ97zs)l-?%n2$a`Y+P|`H>LzCKnr?K?-o8s2YE0=d#_@Yb-GRs6XOw&3jqkfOYzR7)z<{ogiD0&CxXJw#-xzjSD%=4vn&o*dk@;J?1o1nJZQ~J^VDv{-*a2gm-zAB@kI);jK@Zhan&sULO6f|mp-hqlfChswT>&O$kr5~qQ9H9M{&~fKLA5hgGnBLF0z3IBOILJQ6O;^3yJT`{Pe;Swnd<Q;Nwz`~QAuXg6sSqw$I7{{!Z9=7Lhw)axlC}kd*^b_F{8s|rB<p{V(VJ#apWv%%tIm#OdD1X^h%1!Lf-m%(nt3be0f(uKaINxULDaZx3pp$|wIMa>WH=1o5vXi*o;x~F=UF{X_CC2-A^O|<-PY#vd+$IW^iI49Lx%2oHWpYoCjROH-;sQO%$ZbE(^*LwJWwOx1f>Q}2eqUj4i&%-qS4fO{BTW7GFXP>7T&$=lt<AOaEbE*Gl&Ko{Jx@~{wxuRU9s-`b<BgI>LAf??oB*M!zxiM>6sK8T%{KtAZLWVJB*{y;sS9K(1ZV?M$PPnLP$E9XA&W#Rw_0E36t7X;bGx-DQqO~JgecVG}Vb%3XZ)C5Up42D7|h0y^cfX>hyh1wu*1z0yTAskQ+icGQ;?cQZnJE74Qi1ERC{Rm~}H<kQ#sJ(TU66SlJU{#@5*&aCCikd3Q3vdynr7DMf@7>JBJ$p*8#zEv{Wi%9LmQAq)|>7|LA)kzD5@#UQ{KI6O?0TqLys30Ay2e!`eZRY@DIvug9Ly%Ousd&GC=5t+^mFd(D#IeAHs4g|6d)i9;o>FwbK@}Y10<y+AbQM9RhuJr=4DVSQfSY#2yl$mOPx6B;(+E89quPHS|=SsizxOH{O2z$+CD8|U3)DyF(cGov;S0DO!j@#E+S;Wu0TB%_J=BPbwVXYE;XT)*tPi?c2E%UK}X*;z_nV4=5(LP-ZUOOgmNRCMBa>BB=faiPUs_4IrVMcz9?Ai%H49IlBU)?P%iX75=a4X(=>9pvq7zmqwT~TS?G_N%6zRx)hhQh~rn)&>>knfxAL!L7fR}h}O`6`GgwWyj!&4wpgo^=i1lXrv>iPcisbbvGj(UX0cR>k9zA-&T2YiQgJ-nYM!?;+FH$={c1Rp0lSTd`ivt8+%cVelVl(xnOmYz_aWEJwdIzrHWVDa9|G`6!7(%yg=+0@Np94>Aq*dpYELX><E#hOj6o%|YPCCp=4~eJz>vWau7MAiR*6{H!jjq(5D?8ZUN6Q}0judKeR=AtkPy0Z`!;22W`fK3RZ+cF;42cy9j(rqtZHJr1YF<3eB5Ofbi8H-7EUL@__Dh$C6ALI3guyQ>U%?q+2&Gj-NMV(TIabz57qsWCTcnMYYK#(gfZ
?h#o8p<}nU4eN<5uyr{58K5$+zwGaPCK!%8^Y}#rbNJX%D1+K~1t7cMJ@ve2vrBT1sYp5)qfQ%T%cCc-TqBAF89f*H1VcM>c#h%)K!B%i3^M6h!7lI2^#iQ)f$_oyK6^X3mcmZScW@GLo4hy&(tM)wF^X7wkUPWAtdyVH>H$*TvYZ&A{n*Cih4ic{B}e9%>|vw)D??iMadNN+i<o|RWRpAVl8DC|M{PTG@^2-t|8N?rTgR(@C?hyt$3L^YhUWqyZw;l$4qX8jB-&qo74SMuY6)f|?>t3@p|<U;JT7HA-S4Ngv;>2x9;Gj}#JCJg@&58S9{FX=+su_fGpYk-!LZYcH1$iqNBMqK(e!`NE{mBI;(?^6SB`eC&xydxx`|v4iDQ;O*4}q;&%k}>L6KpjP$kCXEG-ekN4syL1Bq8Q&-SiP__W!+8qzvuhzC|3MWYZHAx|q>@w`7{H(OYrd_)9AFuMbROgorY@0E^k{P4dLzE8RXok#4z#D6m0o{MudC8*g(3LUhmeoSK#&;P)?2?fs4RH!G(kzomewM?N=h2{b18f5c@NN9oe$DyoJ#sZ`RJVot3*o{5)(P#sXt2=-_dCBFW8;a9D2pU%ZQUmspmc95ea-L{vT~!*N`YHp~M0f-wkXs%PjRf&uJZ9FVo)g<oFs^oM)k8KH2%o`!^Bk8G2JasKU9;9R^0;4{IJuGQc$Gk)Mk5Mt&Pea6y^uA4W}vACY{NWGUxU8rK2;gir*f+E5#$HugD&5G(e^v>zxI$LF@E$>&|4xEB0ZR`VG^uAxqv|rkq=9xxM1Cn^=bI`AtKTU>mOxHD`_ZIPoj;5#B;VqGQG9~kdjcNmPU%(-~tENl2cJ9hvM4ZrBnHRJoK}A^8dSX<R6?Dzr*}@cM`sVOdBONN@79ik+yxsCIiQF1lpO|%b1btXRqrd>9m^s<{YU2`v_5h;qT$XF{Dx2xcoR`ungRdiFo)+xovpey4lYHd4|mj?RL`wdM*4_++z<jLa~MEgbFfU*KwW+*$MePAz#}%V$2ED5sRMN(q)bkxn4a`MuconlkUHZEy&EM*C*Rh-Liwjj@Re>h}h74+?UyR3f);Ro#|A>)IFi(vc_}VWDhMb53^zKKkV#Xe_R)DIK)QHCOsI=VSZKxFnJmd9ky~8%w61xEnuHLJbMXLhpRX0x#D~sW0cvaPT!x17U<wPH5Q?NU{;jJ%5oC_rIFHj@zNT4=e=-{hIrTFkjSbMGc=~0Z5ps7Vzo(IiiJtK0wxe&`Mz*AH$EX9hKXVlK#x0X!0x*&P3l~h^)wOd=uOYajg!IUXM}Ilv5pA3aVfw3`DjV`#*g$VzJp3)(>Y^BYq|9m&jxrik+d)_B~}Kba!KX4sP5LHND5xT!dkJpL^qb{S@k?BfUFLn6wt?LmZ3R|(<Cemi`LTCcS;dFbwt*`4wo%``ud=i2V{5Bpm6fyj{N7lw0A7O+w3jdiogfnpZ=4p{|0$_?|iVWNFiO6B=xbYne+n%o+m6|^hb3%CnG(s=tVE^wh$_Q3|d(mHT>F(t>8XW4SJT;$exdlM8|I8Sl0M89&7*(>&xu?Ak#?t*t8J`QF=#?^L)7N#p@-d*B;Y#Wa)NIf&`l@R53w1e3NQKW^xh<tUWUax9S2o39kb|-)W?u3S-fkw0fE}Im2h8(p|{RBZ>r9^IEZ}Zljj5$wY1fnpe$lbwg_G;2mSd1H!w>HRbrwBGpSOQi5at)|A(?Q_=URwXEDY*5d3wf923@ICP<u<D+qH{wsBg@O6HViW1DiX^Xt1E5jxLzoZnjB7|Y%9`z4a4Vr};=zvdsB@4y)@8ORHS8ygx;*r<*RM$IQ7|Nn`99IKz$mG__F=N#Gr>o|?kj$GlcFG8`1PjjoWocc%BOsG3H<vCzq6RF_8aWu_{Q%J$G~fJX#c7Wx0H@ch<kVUywO$diEf=ixwx;|>|89*y;hUMr<qtVADuu`Znb5l4nUZby<Ye=6UHKODZvY!}^t1_>(DoIUePn%<b1jo@MX`SQPrt$~w2k*GQxo6{xlmm07TI<OeKq*vfX{!#+q50?!@NB)v5p_`^XvLgqLQM;SlSlz(XqQdsx+2i84ep|ZKA5#j&{RiWi=i>0=z19g{2BqrlOrzx`N5T`PjRVuxVi-PJSLvL{AgczxS@<{vU*NDX80u0{B^J1H*4Yn#AXa^1#X4B}3H7GGfBn6l9{Vw8Cw9El*QcGHQ%%A631Y-|41UuBC8~!-?t75v#~9u5}e3!8k-Q`{>jqCWv`f{z=9N28qBGpenTqlot+#BLkF176eP67Y{}+7E~vVz;*H_TD^~E5=L976}-4oQQI9dQDN#z4wa4qqx~Ak^mF_DnatO-&U&wA;y#}}N~UgdJbHuI)JT4j)sP^LIC(?&7_YTA(J#B)dxc_cmP7c*?G%q2O^{^0GH6Yn_TGI=2pR0-3H(+y!bW_OWPl-rI%A2Y=b&kv3UD^pw(0F4EM(5x<p7P)b&v}jBJ}UR55l=P;@?AWvV(k7=pC^=7@=x$U7PUXm*mr8t-)pt4zIE47KARkdil0q+kH_fV1KZ)U_%ouDZS7(lgB^S=eyd8QbV-HdWsOmYs*4>9<jav2IN=Kd-<%_+`k7S2p{u-1keJ45&&tlN?}`1(G04)tQrxtXYklxrBl}skht2hpXKd8QHu+@Efb|J#$6UJo$2x5Vd|4S<=PIR|1#%*KAj@Ne9ofWOgnKq5RMi;AO7X{4eg<9`+W)yJZ%<#--r(}!7Io;FPiB)Zw-=M&F@Sl`~I@(zJ=pq1Uk}9Y=zeRaBxb@mt4l%IzV_E;|jOSAOCnd9C*qh*xWO2iT?O74kD2w1Wx7GON9FHcd*8`P7R(TEMvR-_#1lCk&skie0X=AlN8X>Z>}T6zD08t=C4t&aV8GGkLd!QFh@`uKO21MAN9N~XyeTkC{Bg?9ab3F=kI*~V3TaJ3HjCWuUes>bC;k44vlv&>k*wsESr}^`TBqLlNoP6xivz2h^?tGZ5iJ(5^Wyfthv6G4ri_~m%dy11)^hJFwKpeIL|CwScpEjo}vBNJaep#AfykLwc@mRU&+FqHwhfvVqR;MFpsX6d#hFJE|^r25ym|75jn^1<`v(jd;9-_QMcn`!2Az!e!VadagtF<HFr1xvjFw2=P>bNhQ87G%|0P?a9I%}g&atMC&E8x^F%JFW^WsonmdP9>%}%7FxYf#GO4cU|Ae(Me3-E)H|<7geF!BhI|eK<gVp4|n`d*>D3|NNn*1!gFl!}h8a;`0<g6r?S>W>y<DqWiif=zsqbTSLptWwAAIv#}XDTXb{`Yubi)l5Kr@6_6*_ew>J}{Y?@%|-C6{G^glPI%sc<C?k>cA~#D(py|q9dh<J})As%wR%yyf==etW*37lm6cJt<A;s%0klsbjL8Wmeh6lV{(0KIY0mozin@MF=g5<{}g3Ts;N4lyP!QAB~)uy2)D7xZ{0@pn?%5MsI;;gSgTh-6MZK6g?RD~<}shAMol#X3u^o&NUvu1(kJn&^+e~+#Xg*w{dO=ddw^kjNubD4kx8`S1?Dj^m^LOs3$=07TDYRXf`kpT@5`@*>>uue$CR5Rhjw8nKqnh@cvsNxYI^XpK)G((yP*Q#-|egCoyj0zM0s^Tpb_i<xT1sr;_W{jj_SFOf==G)t`+&A=$H!rO=6PRqRFN_r?45Bb5PNMoK(k*r9bP;_MUsa#XBxVh)1BdTa(=`7SVG9#|i*@pc2AARJ=b(f=4*Pq`0Z^%Ehl8_=!WJK$aA=0bT#I+>62fGaWFZfS4d#Y!yhm3dX%8^tMw!%^$>!o{RroHKRr$ENGIEY9MV8zbzWa+Kk-M_~RqJJ=hn4tNH~#w63sXLq6oIoDC7X!08+$ENR)xz-h@l`0A<-$X?bdt91~%oPJXmwA*Ki=KO>RpsLAd5M<$O?Ji`{?3_M4V5}Ai3v+)gh~to)%*`YvC9^gjpZV3szg5e1T9Hm#xjOj+CbEc`nZqVD34a2M6GdbCR8h-{5OoWFxr%m(G9nLWsM_j82s1kNGwSf=;>@K#V1_?&6E3V%W;%zpr4T#N3q?abI{Lax
;~sM@c9^as1X+naKQl9ZphV&;v6V(L1i;6V{PqQ#{z2;qeJE5dY2oylHRdLt-0PQtw{1Wgv%<iqpdr8Jk2>QgD-JUr8iHyghObWW8FWrw2zv9m`5In8-gNE%p~plOEL|qKGh+S9wCjHd{X1Co)T^Lji)7K?ERjVw&{m$5!0{DA0wNB(zo+;=;9+(gT}>jX!LYC+AJyZnA?|eJ>R;&Y7j>CzVWLW~;R}cF30}cMFmmcH;SO}d3nmeL(V{5t7#-LcKh<#lk)e5WoW?Ux#ov**O@8isX_xi_`Bj~X-ai%ZRJuR&`4XhT{ys{|kZVAG(8Ycv>yh(%B>vu|#<jx8U)TCNP<h<>0sG#{1<n&ccMMrh_r<C56^cArXc2%;u%T>ov~+2f|4)wr3+-!y=dN<g2z3|3-e)_oEMKD{nJ~8=(`v6sC4=j=Fdtbs?cV8GbMO>_WSUju=G7`)SYc%=TK%3+8ckv7$FKC|<<ybd^T5T~XK(83<CDdPN$NUOP<2m19p>ImF4_Db(#S8fuP4L)2}|nSQWS7%d|jn2OU%l;Vuig2S~Qf7^+h@Vca@J;rWrul&SCfq9+kWuyK4|ZLL|z{?K3r5naBwT7qiJckvt!<A(fjg9-1j*HBe}gz`}Tq*~T7N4()!(I`3Hv=&Y6IQ;p}&USA*K#(8UldjCs`(hBH5*%5i<j3rx9HDn9zIzc?8>z|}Dy>6c=xUNaf%<~CMxJ(%(JT}fdk}9lHf3!oaL50{h!^+=(TL|tTYHiyFJK6G_J^+klA6Xeco=9lTFZAoCbq!9B&hGU_u6WRKw(C`-1BrBR)j5WNgLbFcU>~6i3INj*@mF1%>Fp9?#svCyoe#m-ckj00O?HbF{@lw07ZLr@!Z%vOmS4fU5KiFAf=8(*`4NLp)WL+XDqMrpW=H;TE>#(QK$obuVq*@C68Xbzaw>4!UTG9v)e=EQvZfjsGtbRSRfG{rNkDqC7s%SMkyl_6`=?kEANZqWR71p?<EkO9+zjdXTyPZTysY^+a(R)w2V!b{n`d+Kxz|eJ89c!q9JGDSeMbcA!Y#o#H0V^wRVK93uCcyK;Dce>$O*bETjIdVRLgmJwzAxH(FS@Lne?|I_IJph%udpLE74rMRqiT%mX9E*G?NMaD;{VX)80Xqi{R13Fi5j*ZQFiUY+5B`N2|jn)~d){WAa{1IySZS`XL5X^Zk_sv(F3aPtBH?4;}Xy9m?ZXK&w#=<cc;}moFyjl^H*Ql+5i%h}jKhkqFyC+^jW=^%62FFBo-1DO9sGD>^FfjpW`pQUPn9sP;Gz810JGzB7-)-Wl)5NRRzx)+Z_v<??V2=N8xMCj{Wjx_;c@5(By_j(4y>!KtaPB0yFbpT~wse=jO!pc~U@L;jz`ILKdS?iTkV(TDyRQE4I$3($RV0F9uG;(ZwKeWe>X-@~hA%`=wAyS&M~pZ`(GmQ+V;-iMw2_dTDP#?mZZp5B6@=4GiZwTK3IE3Kgl^wgslb@LpvviZJ@X~J)lneU|JtiFc{jcu!j?1ZYqh_Ea|ll$vx`|ZgWi{w^&;*9s%J(=oR_8OKZX>Iyp5qZ+wZeuo0YPoQL9)DLS#dHo9*mpcy>WAUIAIRUe+LY02(x6-Sxox|2KmlW^LE!3G!r(p5QL=ya`57mwgP2)e%`sMCf$&c9eZs#-GK}Y}kCg@`q=iAS_EKD2%Q0fMUs<0QB$|1;X`#fLE+14N`2lmy=JB=PnB+CP$Afrf4EF2_He{i0%Z0vm7UFfuS(rk)HP2s~lc&&I*cVo`)rmVLr4mOa1Q0!QwOFp#$vYcni=FNh_s`4b$(~{)ojy1;w<3BEGIe0VZtEa|tA0LY38#KrRq^jeY>)%jtjQn^m>4;(Z?OPp!b7(cSby{FWC6aThuc&s77DSd-a_6R-p$~rZIpPxFKrdF#0UrNP$eu!6Nk;O4;>6DqZuaQE6MoTbQ4@t*I{ZcXj6I~P?U#mtb$5ed#H*Ua#86*F(4K0#(pv?_!*$B9bF7rsz&P)LKGtVFO>?Y0Gw{9H&R6P;oY9J8@dShiyH$YxVw3wug{pX@Ji7b*zpHMf9-$|2Y<xZN1ZyEOiqHf*52~N8|3(o&oV(W5$a@d<t9c84phnlJyL=z!;(&S*v_~XlK_1uKOZu%$f(V-8Aw@yKu%Z*-xAcp*1A4nN<|ZJSRB=aOwd!77}+l96yX`W!2!^semdae$E;IW1&`2J<ED#Q=8B4G*B13`;ZA#J;3!-BiQsK>|8^iob2qH2!4{K$#bkILZ#Wcu`Se}aNL-0o-0qx|CP{}xymuda|4|T1iX#nc+(B}%4o|ewj~rV)`U)7rLCVJ9e_wPp`|KoMn$ZI2;9I)Ep#nTATjQop$g5S?NYk);e#7B+HEafyJ=8F*CAMM(jX!?rslc-{Jr@}UF7VW<Xt#jj!S5r3e719dimns{-LKN`>*uz^I8hP}Q(hG{aV)3@-X5oC*IcMXR=9ZSNV1fIVy=U*M>^Zl?sfsFgb7wDk&c&D$^YME3~}#smFCWd+!@2Wmz8L0=-!B+Ep3III^Pq*kxQ&UT5e%5=qE4DIAU>ZNYwnGKyesYbuc(Hf|LGRExDf%$r6el4rshI(ZIr;M4S=cZ$21?h*adi&cDKS81Xx=A&&VvGPC+jYx)ZifydRQScQu({9e?bT*VJ1XX_m4KotZyRMRiv$$5XqrSX%Acw|2c$N}=uI3(nazTMBcVVqi2f%e(3z9cj<R3iZ2=Bo38#EVH1S5}_CuzctXe>*&i{FEkZG9Tm}Oy01Bsodt#as4nz!ka_Jh%uBw?%IEt<<UEd%jueqE9sVMX8NLFtFDrE#0J~)pUn7JtR@gd=&^`?>9V>WiKRh!HMfKPQKf?Qosln^gZnX9Cv{F?t}iqbFnEJwmWhr_aj~Z^ER^Ck<Q$i&*TNh;ZIH0gFdu}tI4(e9*X}d+Ast_8TMjiu=^t^KOy{<XF~;ZX(!ZRu>lQZnD@8v5L4_m~gri+0u(I$6Pv$|Tep>pXY63FF_ybA+jj5DNK~WMtjPRV+aFis@dj-~hzla*$tDj7^=5_NTswu!Ext=2}?j9ytwM6RxeaxfjkaZ+|A2b#@j$@%pM6QuW`HAUjV!g7{C)myzp$A2uL_PX-*k_c~N9-Z2fQkk1&`$#kgCeiGNuq;ln!n_p>a7p0G-p}A_F8YJ3ApK9`noFlr!E%YwAwbP6&nDZjY*RvM)M9Cu~0sg#-FV}S+$pS$klsv9jQb~3*#_MKn;Wk4P1dx`OZo{rIC>Q@^)c2K69*fyR+zSJ`76cj1FtM1Zuj9S}_K=jTiwS)v2d72&Dq;=R2*_5;}OuMpKzs6LW4WySal2HK_MAY-5E;ZKK82M21U($t~7uN~(=-TM9&0G2t%X@#EVnmdELYMn9JH(6@32E_N>+Q-4tKEkfA&i4*S>q~V925SI<*xl+Fptk$xj=p}*O*1z~h9`ro%_Nwr1*AOXEAs_RGz!$@&=gggWXByO;sM|Z<V1H?%cYatB&P9P+5!RBCZ8f4_$IdTolU$41yx&oy>6f15tS)j`UN-|%VE_g!!WukVTf!JjmZ)l-Vhp69H=jz?l7%2DnmO^1|2j_xG7yM(&Q|X$i`5Zx_BUW=Y67PR7l9yO^sUZy_6ywtxo_As*RS6J@bMqAu<u>=9;}a{dvUN-9vZ#jSDQ<Y-Q`8sY}Ig9*G=sMx!U1WML#EyLx{+XX3F2u%~(|yzLg7!;faJ-Yk}}A)OZLH>b#uDxV37^<zD+7C8337ZWu#7*0RBJweC(~w$$kokqg6iFxTPv06~xKV)>iY+F|}`YM!-E;p6;M1<r7L#Ns5?kA$tsLTm5RLyJ)GUrK)H5K-?$Xz#?}$#E7J*zW{&m5dbYwO;FA3A<hH`4hs!dMX@gKK!ab;I%3ueWVDEPu8#P2;&D>K&X@d;$yRc>ou5~R<5(olaol#FQUl9b)%}Gv6Z#P#kmeAlm|aVQB08Lb{!VFP4#8#*3PZeJv<)PZfkUEwHVKq@%Sur1tT`U+2J2bu+0#z<vpFIge&3&?0P&?{%Mv;A^G68t{jCIK;aexVYo$dS^3wp
Z5#?-6>MNs;~XgwOw1$vTbIHB-ls}|yAv{uYbj#cL%%qScxih4(}75vd(r2q`&bS-q5c2`cmzgFE2|g+E1^|kJLA7-OE#^|ya^_xW(2k$F=R|TgU&o3!b~I3gfTPL2qH9PQ!Pp6tP^JinNa&NVXh&a6u|<NHA!VHnW16qzrtWqqpgJMu-E`T6-E%yjf9|CJs6~^GL@hAWdkS=yk-*i1X)aK*p1|@it~ipe<Bbd7q>Mmt9#-yNYniZeM)L80ImtR%vA}E$nf5rO?5e4i&nW%y5q%|?%TXCtv+!7dy`a4I?#x02oPG%icKJ3K?8r*!LDD;<2jlU+OCDb?N#_gYS38qt(HpF=ex4!_Yx7ZRy-_%seEbqTDs0nCO}=vxu`1F`MIE<l-LKR6S3XMB|GGa-`+FZmszreuW=}u(%r^ozDqNh6IUR-Q8t|uj_K#rE3-vl*q`Y<iIy@i6T`cG-POcEPedN=Pl9mFtCyglD&NpQJqp7R%Rx~978>kHwr&M8v3<z)exn7Pj^adsd*=&rXleRqD0vEBnDHM{`dv^NK8aqhoQ~Um4g{zszyJ{?Ri-lw!-=<;^Xlz*Z2{T$Yx0pO%DQ7rU?s$6dh^dwy<X6KS`@7v+ZP;G;Xe=I$A*(3Ltub02IeRP6w+&bcZ-3q-=C5NcP&AGm_(WE!E|l9%Y4=t4oSPUJY|+=$IAj?P8;J8@IJkEv{Iqb?i}Wo39rvXRF+&vML@-!+*@jprjgbE;di<>|3T-S>fK&2v<S%SV)iqth#upSg-cs7qA=s$`2OP%3aZOwMvwFd$C&Qu{TQjj({q4e$|%W*6}`hq_c_o|mt#rGz9G4Y>y~cNR=l1nNF~l%kFTc71(t33mw+vaAk~f+Y~>!6oa||cMc3x90g}A0h2WTS_}1P$&|iCSv@vo>?3q9SG&@V{NcRC+?T-!Q4VcNv#B@JPl<??IZ5IANJP>LK>?beNZA(<v*a2!p4TtxI=|hmScmI4gcz*JVQ#gS+%LR*#Q0T6q78hgnqHk|zg02^R(D*Gh>w(0Piun5PTD#0W`bO!!Wu>nZ;v=6pfLjA)-~AxHbn5Up8INEwX5k%=ct8Jq{Cz5zRrXmu%Gjt-%UwF3ge;3A!9r71`F5w{x9oN+)=$z$seKnezmN8-wdNV87K$bbn%nQ;LwRH9f|N;&?<kn?P(z++K;Nb8L^N+=b7>|%=xgULY8!5nPq18&MOu@a$QEN!h7ztYG8FhtXJ~W82)&~BeE*K+e4*AM#Cv>3VltP3Q~Kicr;-JopH>!P`esC{a6NFeCNisY$BJ+y%o;*=NnWd9cWyJ7dI);PcyHeebvYsD53VBEYcXB$!1;)%6=Q1cP|#rxS;*R?kiZdu6<A|s(kO#7%p|D!_y{rwpt9RkF!+_=-9o2dQadGSL`N7cF;H**-ByRZy{;uuDN%71tc$nr+@@5d7LRzQnCb*!aruK-tQGIrFj6QR6BSFa2lf56UgF-z_#J4p<K#WyZT0js&)nWPhs=DDiDe#TG*u`>Vi_ccXAw7<7b69UJHCqful;(;_i|eXd5r3;48mg6@^Tk`f-l4+G0$nuv%GrTvFl4RphykU{q-4hE)Kw5Fs(^;=}6TRNx##_A)v}H4htlPkst~u<2h3D-EQYE8`o5>)3Lla8TCar_5GITk2pckqtTO)a*|DjY&XJ95XG*$+YWN(4xuXia3};Prc$9%$Uo&GQ{ryk3!lnRlBWE22?n3WturmgOr{MG89M=kvdv5ZIy7(t@sq-fdc%r8wlVedHt<%N;kZY9^r%307pme4ukpaQ-C(fEG0}cUls+a4uWsw4Ly>{AVJTl*4g{&dnvza4L`5dYddTxABDWC$`h$%XE%sw5B7ZZgp~Z&909@kNmj|9oM<*TBZO^}n8&WX=#I<j=A*A;44OgBXdYJBH0~fWK{1m^L6Wi`2#?4CVuIvuH)XMI37PO~71GDyjHBWk#tu1O$tLoLc(THk?1S-T$#HxYNI9XOJ4e_LWx#zyh*x<c-IKvSd>9B*DMqHVfqEOjf$-;{4oMSN_2-j&IhflWYq|hVwxH_`pSyh+&0aL-(ZD!xG!*}xJvUA<jzE;j3A`292wYMM(MFeo!aK7~4h?{|Esr8Cy;Uf8~9B1T2iIxWfs~gci<|Z*qCs+`+HnI$STM)1By%~%CoSLGKsr=Vob)jkiqR|KOMJ=5TEwqc43I!)&4^XVRucnX3!A;OX4?j{EUS{^wb%X2x%XOKy5Z_a!_$iLhilH!BdwTdcmzQY<`8IYw-Na;2`;WVcsZ-NQST~8Wvl<gXfFRh5XCF}0;NeO=Z?Osc!2i9;aVmd~lG!?dbBsh{UL{TVVvT$J#wIUq$=^bMdycyskCIIYC*$S6t%_Min9Z!RR0aeQa82NxcW1LYfv0ftO1}G2S{=tV{Djbyf#>)^o|c&sLdwUcM95#nqdX}Up2nzh1LkgKY?;yh_Cj6wgJ+;#d#=Ix({{<L6Ma1MR6qbzC*Ar!D5JgoG9yzwk#9n4oKbJ?2JBlMsBiZ5pM=QBgr<<0E@W_45}Bc!GVcumkK~!hV#wPM@SBExp~fAc-zqLf&fj~Kh{&g%%fbp>Os39tIICd==Mj`wk}V)!TFOn?UNa({^u8)L$itCtzJBpE=kjhJsS-mk(<X!#8H`;u4~qhY(Gyg!HS4X8apB#0T%vIGIaONj#AsP@Z7tx9jc;ABPf1&wao`*FZTa3-g$I8~k|4KglFsAf^Cx%1KV0WDp2snI2g^fP@&b8g(hMG+wMo*^axFyjL#~R<y=P-HCWIfrP@~JQdF)ksC2DUlR~N8@CsbN#k)4Ikw4~4X#lqfie9@SdUw285m*6b;$*M|Y_eD@g(JWX)qAmj#U!n~WmAk3STI;|jk}4*>bFn-3+%S?bnB%R#&iPoSaGK4-;sBn$ZgvZ5<tcM-SKXQ~$Iub*$YD_<2j$Tek*I5~?{5ym4&#d?<M<p0hG@+mT|`6NYFws4<@4^#LpX|-GmCan7Jl^I?y7Xr?v5rMwthLLLR{Q|#^Ce6kFw~TsE~xJs))l$*lnL{r>>xhdyD|j^3N|bSt7c;jb?bCT_?nmPmevS%I#j4dK}BYtgocp4gWyQeY=cPa1;nFITT!y?le=r=_G!JG>91&-g#{y9<y(`z6X@eH%BQZ5@lLm{Ay#fn6mn7H$PWa(WiYG9Ert^Irsd<;OlStq>}CGD&I-R9TMeeJLQt6ja>%!NG!<H1vh>3ir)GeK?9=9mHO2g!Zf(?YR2*DbU}(z7b^u1qjfj<e9v6VS?i2QvN5H+{rrF6A13)bW@~n{1`PN*H_N?^&Pmo(nkfSVLb66Y6b;z{znJi1C}pV0;?u-(+ka<ly5W@KfKQiDCl7izj`rtjTr<joS#7Ys=RHJ9x*95CP*6Bditaev2K;`s4gz{-vCyIHhuMUVaBv0Ee8<oK*!a0FpWdX+IxOjKjf7iZ$3~LYY7$R``dCDWI?4!0@3n0kGGx&~)&8utISWtpk}}-qpBg>)_GWzu<0+6m>FRprgQIER@!$~xNiI<$CznA*2<VQH^ZQM~auiI7mESUOaq;5MY_XZ{^N*R!C1j~3S0kqPErkknf(O9oqnJ?}7`B3Ux^~opK?Ix{3I10}B$e$#hMI0WChJRw88|OPsXm)nQTFua4juF_fg7nT*60K+<n<D_f-<I^B_f1ka}NIUjll8r6y<21jQXd{-FP0_Zo6=oKdrEL4jhLdFl3YLm+GdfDuDePt+e2R2^JkQ`l5EGAL$dsvd$$n2j^1Yy>aTNp{QA?qJaA6F+hsHZXPejFP1Eo^FID~J4X+}@e4%KLi+dWd4ka149S4iIV!ahhoh+h<5JS@EyqZr%~*nbtY5vE)p^kM$si>VnsJ(|fknSAhKTpTnfZ`pJ|S!Fdvgo)k@_O-J{sfr-lXY=xUl+8K~SXNhx&VR!_W4WhMY&b#I}zh3#nN7zol)?;8n0WGI`r9ASACw(p|NR7QR(FwXcpak`98yP1uW_0aTX5LL(Ysoj9S1An%xN;(<SFRxQnq^M$XypM;IbZ|u^`BapQBmrTJ}BA||=
r<Zb;TZv$~>a^UGUvOPSRwOu=blRxb9>506oRydY7$-h~S0R*K<fChdfSB9#xsBt@jhQyB%_T|n-PRcLN)ksFVacUFzyB~{-dMV-b^9F9F&p4*nN0wK8LenjE4H#j#72my@1sHcwN$hZ(Q+e<B7$tEY-s<&&{n0#v^;B^U*4;sYg2nju{XEGqkD6(r?@k)mj@*g8$Jtq7bRFXb?|D_4e1VB-R^nu2R3lw{KbmQ$ZMrJEpY_E+lF*$Bnq6Xa#1q&?ILPsYyO)rq_L&p;9tBoxTRyy0SK#yV0?3a_}N--z%~wiLtaG^d-8*dNHelDHsT2WRRr<bf+8Q+NUQ_DH_$B9HYDL?er$Y#d1i(O$5uy<1itZHTH$q`Gy=Eh?t;!NRRV&9qi3@KGH9Wjh9OGdUgl5>G$X|7xUa4`u304o)KF(pP9UDw+w??c#Xe$ZJ!a%vSUm*Tcop56!ST8T2L|IAMbT|KF`@AiX616Q<K!2^leIPFErn?VfN(pGDpe=%>K@L>))s}DuZqA+pDinvQy~H6BU>iEyhI+K-@XQkM&VVpN;UL;UwnwCRcDb`mAZV`>H9e0C0u1&1{8aozx!v2H)s6B5aIE3nRf5vTU_(Os3o+lu{Q5!@XpO{$%8WQOLs9)tFbD(K5UB$3F=gN{&Dk?2k+=Ar6-QkP-*cOIq`a2xJbJ~S!qxfUiyMA0GnxY0tE8m_Y^>}?yJJ-i42@vL0)RO#UN<Wux#p9zT2Vv34C-cvUx%S_N!_seOiaB#HKn=v#W;<YY94ke_BGl;cBAEb>BMVh<<Kf=rb^~bxsNW*pe?Te#UWLZ?!{CDDyM7PPb=+tH}e<w`C3$QW5yfmj4aRHVb^cz;nT*;0I~L<M<<sRHWYSOXF|k4W96{$=|UJ=ic@3fl6`5DQI<{$7+QA2atoj@_RX$nBQBmhcl-S@H!$s^F*l!*?J;jiY9TtoD=CcNn>gD5+ojjK->{HhAyV$Ep2i5j<f2Ov|t*e>8t3u?CwU9P%mb6teEialao+-7U_qZ>LqfqDZu+LV%?u1x}}^;11y*5t@r97RUn}TiOx0$tF|#<)(Q1n)nz_V1v^wVRIQp{<@fiL!imR7sxc3@zu7Qm-Eb0kwyBtw85S(x@^pqjZw_O<jSABJjGwMr7^D!p!_=ypt>3r@WJc5d9cL!+ynxpM%59{hPi-0`h3d)X2+MALf(V2au!_-#3V5)6gSGE3<SQg4dHE==mmGee{qFBk%0kY0Bi)oyq#|VYZ*;``8Xq2fs=Tyx$D{=$!9SIGORD7HsY^&lImt0k6WOknzy>D*T}<C_-Uxh{PnoXqbL~Mz^&jB=F{lK8P(aG_b9))M(Cl&5rDuUUZtj8#eKzOFSLC(({r(`5*4UioUjM~D)vre63GMO;oZ^|-L#KBEvpL!H0Lth-(;5f)>I+4eXS<@fH)eS5ejNP&ykz)pr_T#giesg+i(6Ok_YSdU!yp&8`w|JmHS%Fk4(wT0p_UK0R<-m=j{ZQJzR|T5q<dxQ#WJr*5d)|RWb77=t7QNkHGVTf8$HbA)bk~WYOfK)sjAtq0<apf1Ld@!BW~VSU20*y8@N`1t!)-SD;-xAm-zPmLjn4Fz?T;kp*;azXT~bPn<*Crb_oBcVB%N`szc1MTr^yeissrG=bT5d5kMChbG$kgUiog}#!{X$fPc}c!fClB+`zmDK&tWqNBqtp0;{!ciBC0+vpe%#=aY||3I~;{C!lbyqo_tzs*NXXY-QTCT|@z2)e-m=2NZJ4k+UX?e{^lcEGfsTDUlV?j4QGEqA^w#;e)0TP1hi2f!;8REomC&0lMiJTHef<^ZY_a840V7fQmeGrp<B=H{}+oz$=+@7Fvy0H^O_^W8)a;CIef;zYM73>RrM~x%RDbNAl>dN^h02QlAL4yrn#|@we(7JI&ojS=TE<e$V#Z((Q|ErjpRfXJR~*xm;Abej^+ob43SJ0Um#!bKr{l&K5Zj_t6$>C8c(FYIgorNV~9*?G+LQj8Bd2V{;A=Vvi+<3OVTsFd87h#5{Z{%TU_4ty0<Ne~A4a!=Jv0qjvBK2qw}lFw_d40OWk_jQeWVuW4=1*C;o%C<ZYNG}`=rT>`AugcoSRokP2Td3^Pea~n7;HZYUi+GrCXW7{kqI|$adN-{x;)D;(CVhc@0E-E1D7W(R*-XB^!=-DWdNR-iSf@L1@w*(geJCWxiV9D#WEfG%2ug!gs=xdlC(fMvDaCz)8r|!wCpZ^~tZ_!rMGQN3<qVSsCSo#cx4bFNfK(If+We}<G2I!4HYqA(3z5Dw$g*s;m&07g22j&$oKz5^Pz>L+I0!)T6>Alb}YRRv~TMu&;%CYL`$Qgn-`6n}zfil`9)1u}h!UKi6TKRsI%)j^LxHO|SaTKbwU%!hCxr3~a%~VUj_ynRN>hxavrS6%WA;M{tW*&-Tb19CuL-N-U4#V_Ned%ODkixZWR;9eJw3lvQ&}YVn_$#(kTLSM#N522l)R_6ol9tzK-^!P^+}6zOREdmYuA1L-(YGhD<7*Qd0{DvzpbNjsRp%Oe9gJh`%6<=mmi-W?ACwdI-H;(wWawwaNtnUlXV-iShwn9Q2Nd|@$wW0j(?6<0)L>os^$4TloaZ!q+}uK6RHwEM<(26G^1`Jfz2egGAFw28;KwV!!!p#r!(m(`b>L5lyyAOBX%z3jp|~9Od{RW!fLhb>h8Ww|+%2=2CH2J1>ou5~{F{rPvCnaap={S<2Qw_B4OSyHvR!WK^i43O)wT*d#0$DN{eF+vW2#RK!LZKwR^9!@O@`<o`P<cr>i^_*3y;L#S$5)u+Yur+bia9zgeW+f&^N!}PXYe14uXtum39zDofrj@5K2wpSuRCXNxoJH=b;gSg}dikgv2D#XTbsGN5vkwF=(wV&k>^xjbYNmT{Gq$CQx+)dxa1(o^*~ZP7ImmFL~1QKCl1x2z#G$72ZaLwIF=6?rSd)V<gE<%EVi9_}@WIi(B#xx=CZy^qMRn1-nfRhY5aF*l@BYTlh`G3R_BV*4FM6U5az~#q9Sxfthr0+$|TKhJ9t++Pi)rTFK1@$HbKa595w2=w(|!;-~4A>FN~a3y2^}6g~n(4*7U<I?s5R&#w_dAkJqoFgg<buIdLLt=2vVQDX(kN@>8;{OH>#WaK8rS3N9sSMN-;Yp$3BwZtLii=>F`Dc!Z!OS!WLy^-h4vGpiYTMtBv!IrTEqW@}nKbIwcbWC4r1X}fqK>jNEu0MIrDf|_?U^-ra$2c6B&23Ob?oTSrf+)SJ`xi;=8VkZtsZBJnoH$zyg_Br|BQ1O2j7Bg9MkyS(y;F!0Q}gy5Oc*yP)36jKGkWz;`WK!5c0JzJ(8yG)mwb~d%jg=Ev=G&U3gz6|tZPIM>H8>waPLyfcZKK&$mXlGe&eLGR-~>rKC{0;%!l6j>|^dFRAPKD*3CA@12{S8$7>i5tGnmjBK39^U5<ioF%cY1fBBp_hCN&g@IhA8=K$J172$ApZpy$C2#bBU8H73zf>_U>0{;C$oFAmgYf?iv@`jV13r!hcwy!4zNELF2a3pF#V~@B$-~kzLCWv?bUm=U%lZR7pH^j%|(5ZaVtd9n2XjUK)=L+ae5~N2~OK?&RD%||U_1Fg>l$6pQqsxP~U=K5dF0V9AE*i<^3vvxrAMRQKzXz13k8ckG$vuhp-8TwbY--@a?!I=C+yn1U9Xd->EJTHJI}Y_rM@{iKR4i;PmI^iNe)ry-b4i#gSH_m%pGOexkTI@`Tt9IhAcgvY>PzFjLm&F3CA(u$B@d;*B(2WgPq2<n{w{*Yl9p3RvAGD|EebhcREbWoK%dG#i#Cts1k&$_j}6~Ha+6Jb?!G5rLuKN+@+ZY@LP@Px;%t>KOh}VVhq$~X4u`+S$36nZu#N0%vHYk?c)|wQm(9m`&SyTXHVMK`XU(;_kW>qJ5aEiPO0JG!6&?OxPv1;F%i|ArOudg&l>$FgSAl{%?Kq<vIR1jnzQy@bN2U-6>TikBTI2a$HLU4}hJuM`&_eed@J)q7Ir~Y+2au=}2K|<=a&A~PeH-UB(zMsNUT1ceM)&zBxe}ASdiJuq
jzB!_xYN=$Im?f&Mu8LL<%7h$3)#ngQY(uS0VE=BVBe5EGt&1J(Bco18{N*BO1u;UYnIo&WbR;yGxKN;d{{a>n^6pR1_SIL*9h97-UwtPHYSd8BnXgmojxS+m|mhapxqbn9)8oBGZ>++1^NcZczTY7?8(Qt80+vQB5Oo0Pl2PUv)s78@#Vj})1fanaB@}q>+j!<w)&IWvE8)?G4=&EBV@Ph8hj%YpC}-bgn49+Sya?R-i;vv_#b|_&YM&f!khgf2d!b}fRLzWDLhcSKmud1q|~pNy47g6=Uy9<@;?=1l<jwS6-1;CAKMfY&cTG(P1n-ps2vu)^AG%lUcZB3sURFbtKFOQ^J=v6=wJL_-f`_M?T9^gG2X-uV2)UICrz?iupOIjUs?0u_Ns*PTynay&;o>Bc0NIm5canJ1J)AODq;!>Gt8K*??&b)C*w<^(%ejXzhZW+bRSA8c=aZMiy!Z`l@Rwiz#EWWN>HMqbdac>c(~BYs%E9~vouNlfBhu4$6G%aWtx*v$B5l@&zS3eT$qtB`J!IKalcV(gaa~5_+|o7jj-_ZC`;VYaPt%}-8M8qJe8P3P1e6cR31s_`#HUC&T|}!9dxQ4e2@Vxnoq(IStE;X=vK6`y>7Y=Hq9g{sM8PPHhT7=b@q@z?6u}1|3L{mR~=Lx*4pW98>Qz8o$(8!M$8JUBuovRV?D&x&~wcA!QAvnIw_Y2_NU4`+8553p9^GRtn8q<eE~WI7(=!PRQ;Y?{`O}}(@*;GJS{uIb$hBFG>ag>7(5JG<$Oo5gH4L5cdnB~=mHVv%z3qi^@Ff!KKaDwV&<^7-&5Y~U!&6s)lnF>rzopCnFmWT8UJ5pqxLF!PK<<tdObRi*1MT3%CHZXK-37BjyL~YOBZ4P#vhSOP#;&X#5yy~&fg96Ib_uSwJ|03_0-hc5g3_$Kr4Hlco%fxw0im6N<Ch7+6?ZOUf_)Sm4?CA5kD5FdXy`L)Gw5nz?wITpYI;CY?Zw#AYxGZ#ga<)7D3-y;wAY4YB=?3XrG+f$PD+PL|M5k0+#3@?kw)0LPS}xdBh=h3U7HN+6&HwxyVVu<BV`uXPi7Sq)&2`g0t_(X9z|_GvuKX!FTt(2qq_TcMHDIkeFUi)E-7#6I?P>qj`q+TcHcrTq2aF3&}7_{rd5}69YM#1^DVg_30iTLT|Rq;wcdnj~}>o3*vL6t&JNM;)4wH>%D=?Y0hk~@ONJ_y^oI8ea&7tJ-_5PyoKX8A~CE*()OzqrFgZ}n);bz^9m8P*?uQ>Qk*3numaO1d#xgxL|m#}F2(&G<C&Cnu>CZ`huD*DPQ25=x<JlL4F1W>a9!M%7=3Cx?1cQI^iWmyd{Bkb?g^emKnK;xTC}gANLiV3&W)>`!i3nXw52)Y?Kj_|5QyN7Nr59Sp=y=1WcwO+5=v2Tv>ku{"""

# ---------- trusted evaluation ----------
U=2.0**-53
def product(A,B):
    """A@B rounded to float64, with a bound on the Frobenius norm of the total error far below the usual one: the leading
    parts of A and B are short enough for their product to be exact."""
    n=A.shape[-1]; k=(52-math.ceil(math.log2(n+1)))//2
    sa=2.0**(k-math.frexp(float(np.abs(A).max())+1e-300)[1]); sb=2.0**(k-math.frexp(float(np.abs(B).max())+1e-300)[1])
    A1=np.rint(A*sa)/sa; B1=np.rint(B*sb)/sb; A2=A-A1; B2=B-B1      # A1, B1: multiples of 1/sa, 1/sb; A2, B2 exact
    C=A1@B1; L=A1@B2+A2@B
    a1,a2,b,b2=nf(A1),nf(A2),nf(B),nf(B2)
    return C+L, U*nf(C+L)*1.01+gam(n+4)*(a1*b2+a2*b)
def isometry(A):
    """float64 matrix Q (2l x r) near A and eps with ||Q-V|| <= eps for the exact isometry V in the polar form of Q"""
    l,r=A.shape[1:]; M=A.astype(np.float64).reshape(2*l,r); Q=np.linalg.qr(M)[0]; Q=Q*np.where(np.sum(Q*M,0)<0,-1.,1.)
    for last in (0,1):
        G,e=product(Q.T,Q); G=G.copy(); G[np.arange(r),np.arange(r)]-=1
        if not last: Q=Q-.5*Q@G
    d=nf(G)+e+2*U*math.sqrt(r); assert d<1e-6
    return Q.reshape(2,l,r),d      # | (Q^T Q)^(1/2) - 1 | <= | Q^T Q - 1 |
class Channel:
    """The strip state. A column maps the bond density rho to T(rho) = sum V rho V^T, sites emitted from right to left."""
    def __init__(S,AL,C,iters=4000,log=print):
        S.W=len(AL); S.A,S.eps=map(list,zip(*[isometry(a) for a in AL])); S.m=S.A[0].shape[1]; S.cache={}
        R=np.asarray(C,np.float64)@np.asarray(C,np.float64).T; R/=np.trace(R); best=1e9; bad=0
        A32=[a.astype(np.float32) for a in S.A]; r=R.astype(np.float32)
        for k in range(200):
            q=r
            for a in reversed(A32): q=a[0]@q@a[0].T+a[1]@q@a[1].T
            q/=np.trace(q); d=np.linalg.norm(q-r); r=(q+q.T)/2
            if d<1e-7: break
        R=r.astype(np.float64); R/=np.trace(R); hist=[]
        for k in range(iters):
            q=R
            for a in reversed(S.A): q=a[0]@q@a[0].T+a[1]@q@a[1].T
            q=(q+q.T)/2; q/=np.trace(q); d=np.linalg.norm(q-R)
            if d<2e-16*4 or (k>40 and d>=best): break
            best=min(best,d); R=q
        w,u=np.linalg.eigh(R); X=u*np.sqrt(np.clip(w,0,None)); R,e0=product(X,X.T); R=(R+R.T)/2
        # exact initial density: X X^T / trace. R is within e0 (Frobenius) of X X^T.
        t=float(np.trace(R)); dt=abs(t-1)+4*U*math.sqrt(S.m)+math.sqrt(S.m)*e0; S.R=R
        q=R; err=0.; s=math.sqrt(2*S.m)
        for a,ep in zip(reversed(S.A),reversed(S.eps)):
            Y0,e1=product(a[0],q); Y1,e2=product(a[1],q); Z0,e3=product(Y0,a[0].T); Z1,e4=product(Y1,a[1].T); q=Z0+Z1
            err+=math.sqrt(S.m)*(e1+e2+e3+e4+2*U*nf(q))*1.01+3*ep
        S.start=math.sqrt(S.m)*e0+dt           # trace norm |R - rho_0|
        S.drift=(math.sqrt(S.m)*(nf(q-R)+2*U*nf(q))+err+2*S.start)*1.01     # trace norm |T(rho_0) - rho_0|
        log(f'strip state: isometry error {max(S.eps):.1e}, change of the bond density per column {S.drift:.1e} (trace norm), {k} steps')
    def half(S,right,items,stop):
        """Contract the strip from one side up to position stop. items: the open sites (None) and inserted operators met on
        the way, in that order. Left: matrices of spectral norm <= 1 and a bound on their spectral-norm error. Right:
        trace norm <= 1, bond density rho_0 at the end of the last column, trace-norm error. One matrix per value of
        the legs 2*bra+ket, first site met first. Exchanging bra and ket transposes the matrix, so half of them suffice."""
        key=(right,tuple((p,None if o is None else o.tobytes()) for p,o in items),stop)
        if key in S.cache: return S.cache[key]
        W=S.W; m=S.m; sm=math.sqrt(m); last,op=items[-1]; inner=last-1 if right else last+1
        if stop!=inner: X,err=S.half(right,items,inner); todo=range(last-1,stop,-1) if right else range(last+1,stop); steps=[(p,False,None) for p in todo]
        else:
            first=len(items)==1
            if first and right: X,err=S.R[None],S.start; steps=[(p,False,None) for p in range((last//W+1)*W-1,last,-1)]
            elif first: X,err=np.eye(m)[None],0.; steps=[]
            else: X,err=S.half(right,items[:-1],last)
            steps=(steps if first else [])+[(last,op is None,op)]
        def times(X,B,nX,nB):
            if len(swap)>4: return X@B,gam(m+3)*nX*nB
            r=[product(x,B) for x in X]; return np.stack([q[0] for q in r]),max(q[1] for q in r)
        big=lambda X: max(nf(x) for x in X)
        sg=1.     # an inserted i*Sy is antisymmetric: the transposed partner then carries a minus sign
        for _,o in items:
            if o is not None: assert np.array_equal(o,o.T) or np.array_equal(o,-o.T); sg*=1. if np.array_equal(o,o.T) else -1.
        n=round(math.log(len(X),4)); swap=np.zeros(1,int)
        for _ in range(n): swap=(4*swap[:,None]+np.array([0,2,1,3])).ravel()
        keep=np.nonzero(swap>=np.arange(len(swap)))[0]; where=np.empty(len(swap),int); where[keep]=np.arange(len(keep)); lo=np.minimum(np.arange(len(swap)),swap)
        X=X[keep].copy(); nX=big(X); cnt=len(swap)
        def expand(get,out):     # fill in the matrices that are transposes of the ones kept
            for i in range(cnt): out[i]=get(where[i],False) if swap[i]>=i else sg*get(where[swap[i]],True).T
        for p,opened,o in steps:
            a=S.A[p%W]; b=on(o,a) if o is not None else a
            if right: a,b=b.transpose(0,2,1),a.transpose(0,2,1)      # the same formula, with the roles of bra and ket exchanged
            f=max(nf(a[0]),nf(a[1]),nf(b[0]),nf(b[1])); e=0.
            pairs=[(s,t) for s in (0,1) for t in (0,1) if opened or s==t]; out={q:np.empty((len(X),m,m)) for q in pairs} if opened else None
            for i in range(0,len(X),16):       # small portions, to save memory
                Z={}; Xi=X[i:i+16]
                for t in (0,1):
                    Y,e1=times(Xi,b[t],nX,f); nY=big(Y); Y=Y.transpose(0,2,1)
                    for s in ((0,1) if opened else (t,)):
                        V,e2=times(Y,a[s],nY,f); V=V.transpose(0,2,1); e=max(e,e1+e2)
                        if opened: out[s,t][i:i+16]=V
                        else: Z[t]=V
                if not opened: X[i:i+16]=Z[0]+Z[1]
            if opened:
                X=np.empty((cnt,4,m,m))
                for s,t in pairs:      # the transposed partner of (i; s,t) is (swap i; t,s)
                    u,v=(s,t) if not right else (t,s)
                    expand(lambda j,flip: out[v,u][j] if flip else out[u,v][j],X[:,2*s+t])
                del out; X=X.reshape(-1,m,m)
            else: e=2*e
            nX=big(X); err=err*(1+1e-6)+3*S.eps[p%W]+(sm if right else 1.)*(e*(1+1e-6)+4*U*nX)
        if not opened:
            full=np.empty((cnt,m,m)); expand(lambda j,flip: X[j],full); X=full
        if len(X)<=16:
            if len(S.cache)>=16: S.cache.pop(next(iter(S.cache)))
            S.cache[key]=(X,err)
        return X,err
    def rdm(S,open_,ins=()):
        """Reduced density of the open sites (x,y), with single-site operators inserted at the sites of ins: a tensor with
        one leg 2*bra+ket per open site, and a bound on the error of every entry, for bond density rho_0 at the right end
        of the last column."""
        W=S.W; pos=[x*W+y for x,y in open_]; items=sorted([(p,None) for p in pos]+[(x*W+y,o) for (x,y),o in ins],key=lambda q:q[0])
        so=sorted(pos); n=len(so); m=S.m; j=[p for p,_ in items].index(so[n//2])
        shift=(items[0][0]//W)*W; it=[(p-shift,o) for p,o in items]    # columns are equivalent
        L,eL=S.half(False,it[:j],it[j][0]); R,eR=S.half(True,it[j:][::-1],it[j][0]-1)
        k=n-n//2; e=(eL+eR+eL*eR+gam(m*m+3)*max(map(nf,L))*max(map(nf,R)))*1.01; Lf=L.reshape(len(L),-1)
        M=np.concatenate([Lf@R[i:i+16].transpose(0,2,1).reshape(-1,m*m).T for i in range(0,len(R),16)],1).reshape([4]*n)
        M=M.transpose(list(range(n-k))+list(range(n-k,n))[::-1])       # the legs of R were added right to left
        return M.transpose([so.index(p) for p in pos]),e
WORDS=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[1,0],[0,-1]],[[0,1],[-1,0]]],float)      # 1, X, Z, J = i Y
class Half:
    """Matrices on one bond of the strip, one per operator word on the open sites passed so far.  kind 'L': everything to the left (spectral norm <= 1), kind 'R':
    everything to the right (trace norm <= 1).  Words with an even (odd) number of J give symmetric (antisymmetric) matrices; one array X[k] = even + odd holds the
    words even[k], odd[k] (-1: none).  err: bound on the error of each matrix in the norm above."""
    def __init__(s,ch,kind,X,even,odd,err): s.ch=ch; s.kind=kind; s.X=X; s.even=even; s.odd=odd; s.err=err
    def step(s,row,opened):
        """passes the site in `row`; opened: a new open site is added (last digit of the word, base 4), else it is traced"""
        c=s.ch; A=c.A[row]; m=c.m; B=A.transpose(0,2,1) if s.kind=='L' else A       # L -> A_t' L A_s ; R -> A_s R A_t'
        n=len(s.X); nx=max(nf(x) for x in s.X); a=max(nf(A[0]),nf(A[1])); e=2*(2.01*gam(m+3)*a*nx)*1.01+4*U*nx        # two products of norm <= nx each are added
        if not opened:
            X=np.empty_like(s.X)
            for k in range(n): X[k]=(B[0]@s.X[k])@B[0].T; X[k]+=(B[1]@s.X[k])@B[1].T
            ev,od=s.even,s.odd
        else:
            X=np.empty((4*n,m,m)); ev=np.full(4*n,-1); od=np.full(4*n,-1)
            for k in range(n):
                y0=B[0]@s.X[k]; y1=B[1]@s.X[k]; z00=y0@B[0].T; z11=y1@B[1].T; z01=y0@B[1].T; z10=y1@B[0].T
                X[4*k]=z00+z11; X[4*k+1]=z01+z10; X[4*k+2]=z00-z11; X[4*k+3]=(z01-z10) if s.kind=='L' else (z10-z01)       # value of J: J[t,s] A_t' L A_s, J[0,1] = 1
                for p in range(4):
                    e_,o_=(s.even[k],s.odd[k]) if p<3 else (s.odd[k],s.even[k]); ev[4*k+p]=4*e_+p if e_>=0 else -1; od[4*k+p]=4*o_+p if o_>=0 else -1
            X,ev,od=Half.pack(X,ev,od)
        return Half(c,s.kind,X,ev,od,s.err*(1+1e-6)+3*c.eps[row]*1.01+(math.sqrt(m) if s.kind=='R' else 1.)*e)
    @staticmethod
    def pack(X,ev,od):
        """joins arrays that hold only an even word with arrays that hold only an odd word"""
        a=[k for k in range(len(X)) if od[k]<0]; b=[k for k in range(len(X)) if ev[k]<0]; j=min(len(a),len(b)); ev,od=ev.copy(),od.copy(); drop=[]
        for x,y in zip(a[:j],b[:j]): X[x]+=X[y]; od[x]=od[y]; drop.append(y)
        keep=np.array([k for k in range(len(X)) if k not in set(drop)]); 
        if drop:
            for i,k in enumerate(keep): 
                if i!=k: X[i]=X[k]
            X=X[:len(keep)]
        return X,ev[keep],od[keep]
    def walk(s,rows):
        for r in rows: s=s.step(r,False)
        return s
    def pick(s,p):
        """the words whose last operator is p (0..3), without that digit"""
        ks=[]; ev=[]; od=[]; X=[]
        for k in range(len(s.X)):
            e_=s.even[k] if s.even[k]>=0 and s.even[k]%4==p else -1; o_=s.odd[k] if s.odd[k]>=0 and s.odd[k]%4==p else -1
            if e_<0 and o_<0: continue
            x=s.X[k]; X.append(x if (e_>=0 or s.even[k]<0) and (o_>=0 or s.odd[k]<0) else ((x+x.T)/2 if e_>=0 else (x-x.T)/2)); ev.append(e_//4 if e_>=0 else -1); od.append(o_//4 if o_>=0 else -1)
        X,ev,od=Half.pack(np.array(X),np.array(ev),np.array(od)); return Half(s.ch,s.kind,X,ev,od,s.err*(1+1e-12))
def overlap(P,Q,nP,nQ):
    """<word of P x word of Q> for all words (nP, nQ digits), and a bound on the error of each number.  tr(L R) = sum L_ij R_ji."""
    m=P.ch.m; a=np.zeros((len(P.X),len(Q.X))); b=a.copy(); r=8
    for i in range(0,m,r): x=P.X[:,i:i+r].reshape(len(P.X),-1); a+=x@Q.X[:,i:i+r].reshape(len(Q.X),-1).T; b+=x@Q.X[:,:,i:i+r].transpose(0,2,1).reshape(len(Q.X),-1).T
    out=np.zeros((4**nP,4**nQ)); s=(a+b)/2; d=(b-a)/2      # b = tr(P Q), a = tr(P Q'): even words: (a+b)/2; odd words tr(P Q) = -sum P_ij Q_ij
    pe,qe=P.even>=0,Q.even>=0; po,qo=P.odd>=0,Q.odd>=0; out[np.ix_(P.even[pe],Q.even[qe])]=s[np.ix_(pe,qe)]; out[np.ix_(P.odd[po],Q.odd[qo])]=d[np.ix_(po,qo)]
    big=max(nf(x) for x in P.X)*max(nf(x) for x in Q.X); return out,(P.err+Q.err+P.err*Q.err+2*gam(r*m+m//r+3)*big)*1.01
class Tensors:
    """Densities of the edge spins of a strip.  side 'A': top edge of the lower strip, sites (B0 | b1 B1 | b2 B2 | ...), third row r;  side 'B': bottom edge of the upper strip read
    from right to left, sites (T5 | t4 T4 | t3 T3 | ...), third row s: the same pattern with columns 5-x."""
    def __init__(s,ch,side,log=print):
        W=ch.W; s.ch=ch; t0=time.time(); s.log=log
        if side=='A': s.inner=list(range(W-3)); r,b,B=W-3,W-2,W-1; first,last='L','R'
        else: s.inner=list(range(W-1,2,-1)); r,b,B=2,1,0; first,last='R','L'
        s.r,s.b,s.B=r,b,B; one=lambda kind: Half(ch,kind,(np.eye(ch.m) if kind=='L' else ch.R.copy())[None],np.array([0]),np.array([-1]),0. if kind=='L' else ch.start)
        f=one(first); f=f if first=='L' else f.walk(s.inner+[r,b]); f=f.step(B,True).walk(s.inner)       # (B0), before r1
        f=f.step(r,True); f1=[f.pick(p) for p in range(4)]; f1=[x.step(b,True).step(B,True) for x in f1]          # [r1 operator] (B0 b1 B1)
        f2=f1[0].walk(s.inner).step(r,True); f2=[f2.pick(p) for p in range(4)]       # [r2 operator] (B0 b1 B1), before b2
        g=one(last); g=g.step(B,True).step(b,False).step(r,True); g3=[g.pick(p).walk(s.inner[::-1]).step(B,True).step(b,True) for p in range(4)]       # [r3 operator] (B3 B2 b2), before b2
        g2=g3[0]; g2c=g2.walk([r]+s.inner[::-1]); back=lambda M: M.reshape(64,4,4,4).transpose(0,3,2,1).reshape(64,64)      # words of the second side in the order b2 B2 B3
        s.near={}; s.M6,s.e6=overlap(f2[0],g2,3,3); s.M6=back(s.M6)
        for p in (1,2,3): s.near[1,p],s.near[2,p],s.near[3,p]=[(back(M),e) for M,e in (overlap(f1[p],g2c,3,3),overlap(f2[p],g2,3,3),overlap(f2[0],g3[p],3,3))]
        log('  edge',side,'six spins: error %.1e, %.1f s'%(max([s.e6]+[e for _,e in s.near.values()]),time.time()-t0)); s.f2,s.g2c=f2[0],g2c
    def wide(s):
        """density of ten spins (B0 b1 B1 b2 B2 | b3 B3 b4 B4 B5)"""
        t0=time.time(); F=s.f2.step(s.b,True).step(s.B,True); s.f2=None; out=np.zeros((1024,1024)); err=0.; g=s.g2c.step(s.B,True)       # words (B5 B4 b4 B3)
        for k in range(0,len(g.X),12):       # part of the words at a time, to save memory
            q=Half(g.ch,g.kind,g.X[k:k+12],g.even[k:k+12],g.odd[k:k+12],g.err).step(s.b,True).walk([s.r]+s.inner[::-1]); M,e=overlap(F,q,5,5); out+=M; err=max(err,e)
        s.g2c=None; s.log('  ten spins: error %.1e, %.1f s'%(err,time.time()-t0)); return out.reshape(1024,4,4,4,4,4).transpose(0,5,4,3,2,1).reshape(1024,1024),err
    def value(s,C,tol):
        """sum of C[w,w'] times the density of ten spins, for a given array C, and an error bound.  C is cut to its leading singular vectors, so that few matrices cross the strip."""
        t0=time.time(); C=C.reshape(1024,4,4,4,4,4).transpose(0,5,4,3,2,1).reshape(1024,1024); par=np.array([sum((w>>(2*i))&3==3 for i in range(5))%2 for w in range(1024)])
        m=s.ch.m; cut=[]; lost=0.
        for q in (0,1):
            w=np.nonzero(par==q)[0]; c=C[np.ix_(w,w)]; a,d,v=np.linalg.svd(c); n=int((d>tol).sum()); a=a[:,:n]*d[:n]; v=v[:n].T; lost+=32.1*(nf(c-a@v.T)+gam(n+2)*nf(a)*nf(v)); cut.append((w,a,v))      # density of ten spins in words: Frobenius norm <= 32
        n=max(v.shape[1] for _,_,v in cut)
        def gather(h,row,last,j):       # opens the sites in `row` and `last` and adds up the matrices of all words with the coefficients cut[parity][j]; part of the words at a time, to save memory
            h=h.step(row,True); Z=np.zeros((n,m,m)); e1=np.zeros(n); err=big=0.
            for q in (0,1): co=cut[q][j]; e1[:co.shape[1]]+=np.abs(co).sum(0)
            for i in range(0,len(h.X),12):
                H=Half(h.ch,h.kind,h.X[i:i+12],h.even[i:i+12],h.odd[i:i+12],h.err).step(last,True); err=max(err,H.err); big=max(big,max(nf(x) for x in H.X))
                for q in (0,1):
                    w,co=cut[q][0],cut[q][j]; ix=np.full(1024,-1); ix[w]=np.arange(len(w)); lab=H.even if q==0 else H.odd; k=np.nonzero(lab>=0)[0]; x=H.X[k]; x=(x+x.transpose(0,2,1))/2 if q==0 else (x-x.transpose(0,2,1))/2; Z[:co.shape[1]]+=np.tensordot(co[ix[lab[k]]].T,x,1)
            return Z,e1*(err+(gam(600)*big)*(math.sqrt(m) if h.kind=='R' else 1.))*1.01      # error of each combination in the norm of its kind
        X,eX=gather(s.f2,s.b,s.B,1); s.f2=None; Y,eY=gather(s.g2c,s.B,s.b,2); kind=s.g2c.kind; s.g2c=None
        Y/=16; g=Half(s.ch,kind,Y,np.arange(n),np.arange(n),0.).walk([s.r]+s.inner[::-1])      # each half of Y/16 has norm <= sqrt(32)/16, their sum < 1
        sX=np.zeros(n)
        for q in (0,1): d=np.sqrt((cut[q][1]**2).sum(0)); sX[:len(d)]+=5.66*d*1.01                                # norm of the exact combination: at most sqrt(32) |coefficients|
        val=16*math.fsum(float(np.sum(np.sum(X[k]*g.X[k].T,1))) for k in range(n)); err=float(sum(sX[k]*(eY[k]+16*g.err)+(11.4+eY[k]+16*g.err)*eX[k]+16*gam(2*m+3)*nf(X[k])*nf(g.X[k]) for k in range(n)))*1.01+4*U*abs(val)
        s.log('  ten spins, edge B: %d combinations, cut off %.1e, error %.1e, %.1f s'%(n,lost,err,time.time()-t0)); return val,err+lost
def to_words(M):
    """coefficients of an operator on n spins in the words; site 1 = first digit"""
    n=int(round(math.log2(len(M)))); M=M.reshape([2]*(2*n))
    for k in range(n): M=np.tensordot(M,WORDS/2,([0,n-k],[1,2]))
    return M.reshape(-1)
def orthogonal(G):
    """nearest orthogonal matrix, to rounding"""
    for _ in range(60): G=1.5*G-.5*G@(G.T@G)
    assert float(np.abs(G.T@G-np.eye(len(G))).max())<1e-13; return G
def seam_energy(ch,gates,bonds,tol=1e-7,log=print,check=False):
    """Energy of two columns of all bonds that touch rows b, B, T, t, after the circuit, and an error bound."""
    f,G=[orthogonal(np.asarray(g,float)) for g in gates]; h,v,d=bonds; con=lambda spec,*x: np.einsum(spec,*x,optimize=True); I=np.eye(16); t0=time.time()
    on4=lambda o,i: np.kron(np.kron(np.eye(2**i),o),np.eye(2**(3-i))); S=[[on4(o,i) for o in OPS] for i in range(4)]      # spin operators on b, B, T, t of one column
    vert=sum(v[a,c]*S[i][a]@S[i+1][c] for i in range(3) for a in range(3) for c in range(3)); right=[[sum(h[a,c]*S[i][c] for c in range(3))+(sum(d[a,c]*S[i-1][c] for c in range(3)) if i else 0) for a in range(3)] for i in range(4)]
    inside=np.kron(vert,I)+np.kron(I,vert)+sum(np.kron(S[i][a],right[i][a]) for i in range(4) for a in range(3)); up=lambda O: to_words(G.T@O@G)      # Heisenberg picture through G
    W4=np.stack([np.kron(np.kron(np.kron(p,q),r),w) for p in WORDS for q in WORDS for r in WORDS for w in WORDS]).reshape(256,-1); F=np.stack([(f.T@W4[k].reshape(16,16)@f).reshape(-1) for k in range(256)])@W4.T/16; F=F.reshape([4]*8)       # word after f -> words before; legs (B,T) of the left column, (B,T) of the right one
    A=Tensors(ch,'A',log); shape=[4]*6; toB=lambda M: M.reshape(shape).transpose(5,4,3,2,1,0)      # pattern (T3 t2 T2 t1 T1 T0) -> T0 T1 t1 T2 t2 T3
    err=0.; E=0.; MA,eA=A.M6.reshape(shape),A.e6; wide,eW=A.wide(); B=Tensors(ch,'B',log); MB,eB=toB(B.M6),B.e6
    FL,FR=F[0,0],F[:,:,0,0]       # column traced after f: FL[B1',T1';B0,T0,B1,T1], FR[B2',T2';B2,T2,B3,T3]
    def pair(a,b):       # a: B0 b1 B1 b2 B2 B3, b: T0 T1 t1 T2 t2 T3 -> density of columns 1, 2 after f, before G, in words b1 B1 T1 t1 b2 B2 T2 t2
        x=con('PQxyzw,xbzcde->PQywbcde',FL,a); x=con('PQywbcde,ywtuvs->PQbcdetuvs',x,b); x=con('RSdues,PQbcdetuvs->bPQtcRSv',FR,x); return x.reshape(-1)
    def add(O,a,b,ea,eb):
        nonlocal E,err; c=up(O); E+=float(c@pair(a,b)); err+=nf(O)/16*512*(ea+eb+8*ea*eb)*1.01        # |c| = |O|_F/16; densities of 6 spins: 4096 words, Frobenius norm <= 8; f only contracts
    add(inside,MA,MB,eA,eB)
    mix=lambda M,i: [sum(M[c]*S[i][c] for c in range(3)) for M in M]
    for p in range(3):       # third rows: r under b, s above t.  near[column of the pattern, word], S = word/2
        (r1,e1),(r2,e2),(r3,e3)=[A.near[x,p+1] for x in (1,2,3)]; (s2,g2),(s1,g1),(s0,g0)=[B.near[x,p+1] for x in (1,2,3)]
        Vb,Db=mix(v,0)[p],mix(d.T,0)[p]; Vt,Dt=mix(v.T,3)[p],mix(d,3)[p]
        a=lambda M: M.reshape(shape)/2
        add(np.kron(Vb,I),a(r1),MB,e1/2,eB); add(np.kron(I,Vb)+np.kron(Db,I),a(r2),MB,e2/2,eB); add(np.kron(I,Db),a(r3),MB,e3/2,eB)
        add(np.kron(I,Vt),MA,toB(s2)/2,eA,g2/2); add(np.kron(Vt,I)+np.kron(I,Dt),MA,toB(s1)/2,eA,g1/2); add(np.kron(Dt,I),MA,toB(s0)/2,eA,g0/2)
    log('  pairs inside: %.9f, error %.1e, %.1f s'%(E,err,time.time()-t0)); C=np.zeros((4096,256))
    MW=wide.reshape([4]*10).transpose(0,1,2,3,4,5,6,7,8,9).reshape(256,4096)        # (B0 b1 B1 b2) ; (B2 b3 B3 b4 B4 B5)
    Fm=F.transpose(0,1,4,6,5,2,3,7).reshape(256,256)          # legs B2' T2' B3' T3' B2 T2 B3 T3 -> (B2' T2' B2 B3) ; (T2 B3' T3' T3)
    for i in range(4):
        for a in range(3):
            c=up(np.kron(I,S[i][a])).reshape([4]*8); P=con('bPQtcRSv,PQxyzw->ywtvRSxbzc',c,FL).reshape(4096,256)          # (T0 T1 t1 t2 B2' T2') ; (B0 b1 B1 b2)
            c=up(np.kron(right[i][a],I)).reshape([4]*8); Q=con('bPQtcRSv,RSxyzw->PQbcxztyvw',c,FR).reshape(4096,256)        # (B3' T3' b3 b4 B4 B5) ; (t3 T4 t4 T5)
            X=(P@MW).reshape(256,16,4,4,4,64)       # (T0 T1 t1 t2), (B2' T2'), B2, b3, B3, (b4 B4 B5)
            X=X.transpose(0,3,5,1,2,4).reshape(256*256,256)@Fm; X=X.reshape(256,4,64,4,4,4,4).transpose(0,3,6,4,5,1,2).reshape(4096,4096)       # (T0 T1 t1 t2 T2 T3) ; (B3' T3' b3 b4 B4 B5)
            C+=X@Q
    C=C.reshape([4]*10).transpose(0,1,2,4,3,5,6,7,8,9)      # T0 T1 t1 T2 t2 T3 t3 T4 t4 T5
    C=C.transpose(9,8,7,6,5,4,3,2,1,0).reshape(1024,1024)          # pattern of side B: T5 t4 T4 t3 T3 | t2 T2 t1 T1 T0
    log('  weights of the ten-spin density of edge B: norm %.3f, %.1f s'%(nf(C),time.time()-t0)); err+=nf(sum(np.kron(S[i][a],right[i][a]) for i in range(4) for a in range(3)))/16*1024*32*eW*1.01       # entry errors of the density of edge A: 1024^2 words, edge B: Frobenius norm <= 32
    if check: return E,C,B,wide
    x,e=B.value(C,tol); return E+x,err+e+1e-6       # 1e-6: rounding in the contractions of the gates, see README
def gate_basis(q):
    """columns of G are stored in the eigenbasis of the four spins of each strip next to the seam, in the order of their weights p; the step of a column is proportional to
    1/sqrt(p+1e-5), but it drops out because every direction is normalised"""
    V=np.kron(*[orthogonal(x.reshape(16,16)/2.0**12) for x in (q[:256],q[256:512])]); p=np.kron(q[512:528]/2.0**20,q[528:]/2.0**20); return V,np.argsort(-p,kind='stable')
def large_gate(q,V,o):
    """G from the vectors of 256 reflections: number k has 256-k entries, the direction of column k in the space that the columns before it leave"""
    M=np.eye(256); refl=[]
    for k in range(256): y=q[:256-k]*1.; q=q[256-k:]; y/=np.linalg.norm(y); s=1. if y[0]<0 else -1.; v=y.copy(); v[0]-=s; refl.append((v,2/(v@v))); M[k,k]=s
    for k in reversed(range(256)): v,c=refl[k]; M[k:]-=np.outer(v,c*(v@M[k:]))
    return M@V[:,o].T
def certified_upper(AL,C,gates,bonds,log=print):
    ch=Channel(AL,C,log=log); W=ch.W; h,v,d=bonds; E,err=seam_energy(ch,gates,bonds,3e-8,log); log(f'  seam: {E:.9f} for two columns, error {err:.1e}')
    for y in range(2,W-2):
        for q,M in [((1,y),h)]+([((0,y+1),v)] if y<W-3 else []):
            R,e=ch.rdm([(0,y),q]); E+=2*sum(M[a,c]*float(np.einsum('ij,i,j->',R,OPS[a].reshape(4),OPS[c].reshape(4))) for a in range(3) for c in range(3)); err+=2*.75*8*e*1.01
        if y<W-3:
            R,e=ch.rdm([(0,y+1),(1,y)]); E+=2*sum(d[a,c]*float(np.einsum('ij,i,j->',R,OPS[a].reshape(4),OPS[c].reshape(4))) for a in range(3) for c in range(3)); err+=2*.75*8*e*1.01
    blocks=14.8*math.sqrt(ch.drift)
    log(f'  energy per site {E/2/W:.9f}, arithmetic error {err/2/W:.1e}, finite blocks {blocks:.1e}')
    return E/2/W+err/2/W+blocks+1e-12

def memory(): return ' peak memory %.2f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
def free():
    """collect garbage and hand freed memory back to the system (glibc keeps about 0.5 GB otherwise)"""
    gc.collect()
    try: ctypes.CDLL(None).malloc_trim(0)
    except (OSError,AttributeError): pass
def main():
    lo=lower_end(); lo=Fraction(math.floor(Fraction(lo)*10**7),10**7); PATHS.clear(); free(); say('lower end proved:',float(lo),memory())
    # a slow machine gets fewer sweeps and a slightly higher upper end: what follows the search takes about as long as the lower end did
    S=optimise(edge_model(8),[(32,8),(64,8),(128,5),(256,4),(400,7)],say,until=START+580-1.08*(time.time()-START))
    # the float32 numbers in S only define the state from here on
    A,C=S.AL,S.C[-1]; del S; free()
    f,G=numbers(GATE_F).reshape(16,16)/2.0**15,large_gate(numbers(GATE_G),*gate_basis(numbers(GATE_V))); e=certified_upper(A,C,(f,G),[rot(1),rot(-1),rot(-1)],say)
    hi=Fraction(math.ceil(Fraction(e)*10**7),10**7); say('upper end proved:',float(hi),memory())
    print(json.dumps({"interval":[str(lo),str(hi)]}))
if __name__=='__main__': main()
