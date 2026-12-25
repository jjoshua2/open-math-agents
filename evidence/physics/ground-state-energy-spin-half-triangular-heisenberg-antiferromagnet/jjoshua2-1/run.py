# Compact transparent verifier; packed() stores only numerical data.
import resource,os
for v in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np,ctypes,gc,math,time,sys,json,lzma,base64
from fractions import Fraction
START=time.time()
def say(*a,**k):print(f'[{time.time()-START:6.1f} s]',*a,file=sys.stderr,flush=True)
SITES=[(0,0),(-1,1),(0,-1),(1,0),(-1,0),(1,-1),(0,1),(-2,0),(2,-2),(0,2),(-1,-1),(2,-1),(-1,2),(-2,1),(1,-2),(1,1)]
turn=lambda p:(-p[0]-p[1],p[0]);mirror=lambda p:(p[0]+p[1],-p[1])
MOVES=[lambda p:p,turn,lambda p:turn(turn(p)),mirror,lambda p:mirror(turn(p)),lambda p:mirror(turn(turn(p)))]
NEIGHBOURS=((1,0),(0,1),(1,-1));SECOND=((1,1),(2,-1),(1,-2));J2=Fraction(0)
def part(*out):return[p for p in SITES if p not in out]
OVERLAPS=[(part((-2,0),(2,-2),(0,2)),lambda p:(p[0],-p[0]-p[1])),(part((0,2),(0,1),(-1,2),(1,1)),lambda p:(p[0],-p[0]-p[1]-1)),
(part((0,2),(2,-1),(-1,2),(-2,1),(1,1)),lambda p:(-p[1]-1,-p[0])),(part((2,-2),(0,2),(2,-1),(-1,2),(1,-2),(1,1)),lambda p:(-p[0]-p[1]-1,p[1]))
]
u=2.0**-53;f32=np.float32
def gam(n):return 1.01*n*u
def nf(X):return float(np.linalg.norm(X))*(1+1e-9)
class Paths:
 def __init__(s,N):
  s.N=N;r={0:[(0,)]}
  for _ in range(N):
   q={}
   for S in sorted(r):
    for p in r[S]:
     for d in(-1,1):
      if S+d>=0:q.setdefault(S+d,[]).append(p+(S+d,))
   r=q
  s.p={S:sorted(v,key=lambda p:p[::-1])for S,v in sorted(r.items())};s.dim={S:len(v)for S,v in s.p.items()};s.at={S:{p:i for i,p in enumerate(v)}for S,v in s.p.items()};s.sw={};s.ct={}
 def swap(s,j,S):
  if(j,S)not in s.sw:
   i=[];k=[];d=[];f=[]
   for a,p in enumerate(s.p[S]):
    if p[j]==p[j+2]and p[j+1]>p[j]:
     if p[j]==0:f.append(a)
     else:i.append(a);k.append(s.at[S][p[:j+1]+(p[j]-1,)+p[j+2:]]);d.append(p[j]+1)
   d=np.array(d,float)[:,None];s.sw[j,S]=(np.array(i,int),np.array(k,int),1/d,np.sqrt((d-1)*(d+1))/d,np.array(f,int))
  return s.sw[j,S]
 def apply(s,w,S,V):
  V=V.copy();q=[s.swap(j,S)for j in w]
  for a in range(0,V.shape[1],64):
   x=V[:,a:a+64].copy()
   for i,k,c,o,f in q:
    y=x[i];z=x[k];x[i]=o*z-c*y;x[k]=o*y+c*z
    if len(f):x[f]=-x[f]
   V[:,a:a+64]=x
  return V
 def cut(s,n):
  if n not in s.ct:
   dim=paths(n).dim;o={}
   for S,v in s.p.items():
    o[S]=[];a=0
    while a<len(v):k=dim[v[a][n]];o[S].append((v[a][n],slice(a,a+k)));a+=k
   s.ct[n]=o
  return s.ct[n]
PATHS={}
def paths(n):
 if n not in PATHS:PATHS[n]=Paths(n)
 return PATHS[n]
def word(order):
 cur=list(range(len(order)));w=[]
 for k,x in enumerate(order):
  i=cur.index(x)
  while i>k:cur[i-1],cur[i]=cur[i],cur[i-1];w.append(i-1);i-=1
 return w
def moved(sites,f):return word([sites.index(f(p))for p in sites])
def front(R):return word([SITES.index(p)for p in R]+[i for i,p in enumerate(SITES)if p not in R])
def loewdin(Y,k=3):
 for _ in range(k):w,q=np.linalg.eigh(Y.T@Y);Y=Y@((q/np.sqrt(w))@q.T)
 return Y
def gram(A,m=128):
 o=np.zeros((A.shape[1],)*2)
 for i in range(0,len(A),m):x=A[i:i+m];o+=x.T@x
 return o,gam(min(m,len(A))+len(A)//m+2)*nf(A)**2*1.01
def polar_gap(V):
 g,e=gram(V);g[np.arange(len(g)),np.arange(len(g))]-=1;return 1.01*(nf(g)+e)
def lift32(bas,n,V,X,out):
 cut=bas.R.cut(n)
 for b,(S,g,d,_,_)in enumerate(bas.blocks):
  for v in V[b]:
   Y=np.empty_like(v)
   for q,l in cut[S]:np.matmul(X[q],v[l],out=Y[l])
   out[b]+=(v.T@Y)*f32(1/g)
def classes(sites,irreps,beta,seed):
 rp=paths(len(sites));rng=np.random.default_rng(seed);out={};ix={p:i for i,p in enumerate(sites)}
 ex=[]
 for x,y in sites:
  for a,b in NEIGHBOURS:
   if(x+a,y+b)in ix:o=list(range(len(sites)));i,j=ix[x,y],ix[x+a,y+b];o[i],o[j]=j,i;ex.append(word(o))
 for S,n in rp.dim.items():
  I=np.eye(n);H=sum(.5*rp.apply(w,S,I)for w in ex);D={}
  for k,(g,pr)in enumerate(irreps):
   Pm=np.zeros((n,n))
   for co,f in pr:
    w=tuple(moved(sites,f))
    if w not in D:D[w]=rp.apply(list(w),S,I)
    Pm+=co*D[w]
   d=int(round(np.trace(Pm)));om=rng.normal(size=(n,d))
   if d:Y=loewdin(Pm@om);h=Y.T@H@Y;e,v=np.linalg.eigh((h+h.T)/2);v=v*np.where(v.T@rng.normal(size=d)<0,-1.,1.);out[S,k]=(g,Y@v,e)
 e0=min(float(e[0])for _,_,e in out.values());Z=sum((S+1)*g*np.exp(-beta*(e-e0)).sum()for(S,k),(g,B,e)in out.items())
 return{k:(g,B,(np.exp(-beta*(e-e0))/Z)**.25)for k,(g,B,e)in out.items()}
def plan(cl,pairs):
 key=[];ref=[]
 for(S,k),(g,B,w)in cl.items():
  for a,b in pairs:
   if a==k and(S,b)in cl:
    w2=cl[S,b][2];t=((S+1)*g)**.5*w[:,None]*w2;i,j=np.triu_indices(len(w))if a==b else[x.ravel()for x in np.indices(t.shape)];ref.append((S,a,b,i,j,t));key.append(t[i,j])
 return ref,np.argsort(-np.concatenate(key),kind='stable')
def unpack(sites,cl,pairs,val):
 ref,o=plan(cl,pairs);v=np.empty(len(o));v[o]=val;a=0;rp=paths(len(sites));X={S:np.zeros((n,n))for S,n in rp.dim.items()}
 for S,k,k2,i,j,t in ref:M=np.zeros(t.shape);M[i,j]=v[a:a+len(i)]/t[i,j];a+=len(i);g,B,_=cl[S,k];x=g*B@M@cl[S,k2][1].T;X[S]+=x+x.T if k!=k2 else x+x.T-g*(B*np.diag(M))@B.T
 return X
def times(a,b):return[(x*y,(lambda p,f=f,g=g:f(g(p))))for x,f in a for y,g in b]
def parity(s,f):return[(.5,MOVES[0]),(s*.5,f)]
R1=[(1/3,MOVES[0]),(1/3,MOVES[1]),(1/3,MOVES[2])];RE=[(2/3,MOVES[0]),(-1/3,MOVES[1]),(-1/3,MOVES[2])]
half_turn=lambda p:(-p[0],-p[1])
def keeps(sites):return next(f for f in MOVES[1:]if{f(p)for p in sites}==set(sites))
STAR=[(g,times(times(r,parity(s,mirror)),parity(t,half_turn)))for g,r,s in((1,R1,1),(1,R1,-1),(2,RE,1))for t in(1,-1)]
def two(sites,f):m=keeps(sites);return[(1,times(parity(s,m),parity(t,f)))for s in(1,-1)for t in(1,-1)]
def one(sites):m=keeps(sites);return[(1,parity(s,m))for s in(1,-1)]
def geometry_ok():
 steps=set(NEIGHBOURS)|{(-a,-b)for a,b in NEIGHBOURS};C=set(SITES);(X,Y),B=SITES[-1],SITES[:-1]
 def symmetry(f):o=f((0,0));d=lambda p:(f(p)[0]-o[0],f(p)[1]-o[1]);a,b=d((1,0)),d((0,1));return{d(p)for p in steps}==steps and all(d((x,y))==(x*a[0]+y*b[0],x*a[1]+y*b[1])for x,y in SITES)
 return len(C)==len(SITES)and all(symmetry(f)and{f(p)for p in SITES}==C for f in MOVES)and all(symmetry(h)and len(set(R))==len(R)and{*R,*map(h,R)}<=C for R,h in OVERLAPS)and not{(2*X-x,2*Y-y)for x,y in B}&set(B)
def bonds():
 out=[[]for _ in OVERLAPS]
 for J,steps in((Fraction(1),NEIGHBOURS),(J2,SECOND)):
  B=[(p,(p[0]+a,p[1]+b))for p in SITES for a,b in steps if(p[0]+a,p[1]+b)in SITES];done=set()
  for b in B if J else[]:
   if frozenset(b)in done:continue
   im=[(f(b[0]),f(b[1]))for f in MOVES];j,x=next((j,x)for j,(R,_)in enumerate(OVERLAPS)for x in im if set(x)<=set(R));o={frozenset(y)for y in im};done|=o;out[j].append((x[0],x[1],3*J*Fraction(len(o),len(B))))
 assert sum(w for o in out for*_,w in o)==3*(1+J2)and 0<=J2<=Fraction(1,4)
 return out
def eigen(A):
 w,V=np.linalg.eigh(A);n=len(w);o=polar_gap(V);Y=V*w;return w,V,nf(A-Y@V.T)+gam(n+4)*nf(Y)*n**.5*1.01+2*u*nf(A)+2.1*o*float(abs(w).max()),o
def density(bas,A,U,cut):
 dt=A[0].dtype.type;ct=bas.R.cut(len(SITES)-1);E=[np.linalg.eigh((a+a.T)/2)for a in A];top=max(float(w[-1])for w,_ in E);z=top+math.log(sum((S+1)*g*np.exp(w.astype(float)-top).sum()for(w,_),(S,g,*_)in zip(E,bas.blocks)));R={q:np.zeros((n,n),dt)for q,n in paths(len(SITES)-1).dim.items()}
 for(w,V),(S,g,d,_,_),us in zip(E,bas.blocks,U):
  j=int(np.searchsorted(w,top+math.log(cut)))
  if j==d:continue
  f=V[:,j:]*np.exp((w[j:].astype(float)-z)/2).astype(dt)
  for x in us:
   Y=x@f
   for q,l in ct[S]:y=Y[l];R[q]+=dt((S+1)/(q+1))*(y@y.T)
 return{q:np.linalg.eigh(x)for q,x in R.items()},z
def log_of(ev,clip):
 c=clip*max(float(w[-1])for w,_ in ev.values());return{q:np.log(np.maximum(w.astype(float),c))for q,(w,_)in ev.items()}
def shield(bas,A0,start,rounds,polish,clip,m=6,power=.1):
 L=None;hist=[];U=[[x.astype(f32)for x in L_]for*_,L_,_ in bas.blocks];A32=[a.astype(f32)for a in A0];A=[a+x for a,x in zip(A32,start)]
 for k in range(rounds):
  ev,z=density(bas,A,U,1e-9);ln=log_of(ev,clip);new={q:(V*ln[q].astype(f32))@V.T for q,(w,V)in ev.items()}
  if L is None:L=new;t=max(float(x[-1])for x in ln.values());H={q:V[:,ln[q]>ln[q][0]]*(np.exp((ln[q][ln[q]>ln[q][0]]-t)*power)*(q+1)**.25).astype(f32)for q,(w,V)in ev.items()};say('round',k+1,'value %.6f'%(-TEMP*z))
  else:
   D={q:new[q]-L[q]for q in L};vec=np.concatenate([(H[q].T@(D[q]@H[q])).ravel()for q in D]);hist=(hist+[(L,D,vec)])[-m:];G=np.array([[float(np.dot(a[2],b[2]))for a in hist]for b in hist]);G+=1e-7*np.trace(G)/len(G)*np.eye(len(G));co=np.linalg.solve(G,np.ones(len(G)));co/=co.sum()
   L={q:sum(f32(x)*(a[q]+b[q])for x,(a,b,_)in zip(co,hist))for q in L};say('round',k+1,'value %.6f'%(-TEMP*z),'change %.1e'%np.linalg.norm(vec))
  A=[a.copy()for a in A32];lift32(bas,len(SITES)-1,U,L,A)
 del U,hist,new,ev;A=[a.astype(float)for a in A];U=[L_ for*_,L_,_ in bas.blocks];EU=[e for*_,e in bas.blocks];L={q:(x+x.T).astype(float)/2 for q,x in L.items()}
 for om in polish:
  ev,z=density(bas,A,U,1e-13);ln=log_of(ev,clip);gap=0.
  for q,(_,V)in ev.items():D=(V*ln[q])@V.T-L[q];gap=max(gap,float(np.linalg.eigvalsh(D.astype(f32))[-1]))if CHECK else 0.;L[q]=L[q]+om*D
  say('double round, value %.6f'%(-TEMP*z),'gap %.5f'%gap,'-> %.6f'%(-TEMP*(z+gap)));A=[a.copy()for a in A0];lift(bas,len(SITES)-1,U,EU,L,A,[0.]*len(A))
 ev={q:np.linalg.eigh(x)for q,x in L.items()};return{q:w for q,(w,_)in ev.items()},{q:V for q,(_,V)in ev.items()}
CHECK=False
TEMP=77294/2**20
STEP_X,BETA_X=0.000225,1.0;STEP_L,BETA_L=0.01,1.0
CLASSES_X=[STAR,two(*OVERLAPS[1])]+[[(1,[(1.,MOVES[0])])]]*2;PAIRS_X=[[(0,1),(2,3),(4,5)],[(0,1),(2,3)],[(0,0)],[(0,0)]]
STARTS=[[(0,0),(-1,1),(0,-1),(1,0),(-1,0),(1,-1),(0,1),(-1,-1),(2,-1),(-1,2),(-2,1),(1,-2),(1,1)],[(0,0),(-1,1),(0,-1),(1,0),(-1,0),(1,-1),(-2,0),(2,-2),(-1,-1),(2,-1),(-2,1),(1,-2)],[(0,0),(-1,1),(0,-1),(1,0),(-1,0),(1,-1),(0,1),(-2,0),(-1,-1),(-1,2),(-2,1),(1,-2)]]
CLASSES_L=[STAR,one(STARTS[1]),one(STARTS[2])];PAIRS_L=[[(i,j)for i in range(6)for j in range(i,6)if i//2==j//2]]+[[(0,0),(1,1)]]*2
def packed(s,n):
 y=np.frombuffer(lzma.decompress(base64 .b85decode(s)),dtype=np.uint8).reshape(2,n).T.copy().view('<u2').reshape(-1).astype(np.int64)
 return(y>>1)^-(y&1)
def numbers(s):
 d=base64 .b85decode(s.replace('\n',''))+bytes(8);n=int.from_bytes(d[:4],'big');code=int.from_bytes(d[4:10],'big');r=1<<48;at=10;seen={};e=1<<12;out=[]
 def bit(key=None):
  nonlocal code,r,at
  if key is None:a=r>>1
  else:q=seen.setdefault(key,[2,4]);a=(r>>20)*((q[0]<<20)//q[1])
  b=code>=a
  if b:code-=a;r-=a
  else:r=a
  if key is not None:
   q[0]+=5*(not b);q[1]+=5
   if q[1]>4000:q[0]=(q[0]>>1)+1;q[1]=(q[1]>>1)+2
  while r<1<<32:code=code<<16|int.from_bytes(d[at:at+2],'big');r<<=16;at+=2
  return b
 for _ in range(n):
  L=e.bit_length();c=4*L+(e>>L-3&3);k=0
  while bit((c,min(k,24))):k+=1
  for _ in range(max(L-15,0)):k=2*k+bit()
  e+=(k<<6)-(e>>6);out.append(-k if k and bit()else k)
 return np.array(out)
STRONG_X='{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;VPr={#^hhgGC<eN!;m=7loyAD%y}gauw^wF60_Ff22n{fQem#*P;v&9k3G{nF$y3$KxLTy?&W6^JFa8<h!UnxCF@NRz7zGL;mg3OIo*_Ni+xs^aV<t@b)#9a|G%v6>zKH^GBIbNR^~@o5pxXb(*uaCc94LZ?clAXTD>9dxQh)cR{has@=qTQNUE*GaA+SMV+V&KHfJ3s@oJvs0PxvsLKifm7&_28R0dnu+`9c!q}-MNvgat4qf=vGgFYsf*{9gJg7f551?*uNmCdB%$lzD4lcTwHM4bwijLlDHr>Yiy5L#~@B~KUyqEH`jXe6t480MDsLGE#CsS==hTbo_*-xh0Iul@u%#7P|dI@K|_!<4dt4MBri}s*b)~%KOX6wN0Aq+fnbEn@~f&zwbZ?uRISik};zc!OouqD_%BR=?14Y=M8iJo|y2Ja`T@LM^A@mB*f6toYZ<N4Isg00uQn~whnvT_vST(>qz6h6Ui`U9W6o30=h`UHK$3oxwzUC%0M3~;kew)VuEgJmC<YaQHa{>+ZFgUMNDu|q`8mg4H=?{EBKr+90VI-Swq_i)aNuZ+Zf`#0qgu%a$#!gkuqHoR^&)_C)D+^IrH)BH}-rWeo$wUt-))rg_>RI7j=ABh9wo6+yo?)sd^f*p5FII{TpaSdXyxma1+<~U5MkwR7s(d5~8Sf?_eU!;q(#lWCEjN!%;zT91=5;_{%Bl{G?yb~D6JL=7Rv2!WhW(DyCh1hMqzJmR0>52i8KdWAn7e=W?V!!|vzZl!tpuJ)}vR^6uV038=Kmr(eDlx4lzKY|JU56|55q*XCEJ`VcQ&`MV)i$S-pRtj1@uaF9s@i~3V$Mz=*cm^Db|ucA$mKoX(L#;Hg(lj~6>9D9>yB{EVx~H7Rj7rJ)$})l8G<g{2Whlz_j>Ck(l8*K=q_CC1p;?epQNk8!(xGXS0(>E2v<97{2{5W7u#lYSbp!;(>_c@jgb9D%Bgrjs5R7sNEHe{Cz5~CPY_kERMihpX2-5GiFm1ur&TolJ6HK0G*KEdg8>4o#FN2h6SdW8);B5@?B8bL<=Qk$$9)TN72-6L{VOAulrPh4mqQ9uH!OKH^%)UuBYs{F&A7}s>$pFmLWF?G9c`ZKXS%a&8v$NBH`L~Y*8mY8)tHo&46<>xK`ez`CzMzQv;3xtb=NR?Kx4R(^WyaqSdum{rH%jjbxP4Ux%*6G3~;4vY>tNT&hFFla19$svl)+H;Na=SRJx)`B6p6_?Q>8fz^qFC0dd!gPe->3E|Z*F>(BKx9?>nCpnh<3UZmT>izA6$t?uJpu(9Ye+Gz7BE}bCQiXEa>T<TOW)Z$71mQsI>KEx|sJCOOdu}LhGq-3h5YijZ{@xt1%lgS{$r?{h&ZQxd01XOY;hPi$7iqyTB6%-@rK4bZ24sAi~)q3}SzH(K-@mjwiij^38aPlwrgg5BL&)#m8uqv3Pl)k{t>sV^C$?9?m%38LbzheC7XzjfUBm~O5VWiBP@VdQ{rp!;GswE%7K6V&P94vS+9|a-Um#^D>@=DzOtilzwI!&P+VDBy5KIdf*4bU^u68ZL@t_us^5^W1`Z8xFL$eR)FohgpYPOuA+qlV;Wfr;?xEMIm&(&VoqA9{<ldjgN_V&_<l<Fu(AfO>Mn%h1{vL=Q;K6~V*mL2lIcTwd;0n=Zw)cY&0Zp>xMk^>Wb4R$pHx7rH35)r-X*uTFF{flJsR9BU4Q4;5uKFZS<U;xjC=8hGfmS^PkdOd@^PmC>z8Lo0gwG{@0LXo*E#`*VVl2j3GrS21T@-@J(gZ1;v(tFI^7d<XY&vPu6K?Pv$9b`2HKqvnCvtSri0zgi^h7_yLPt?;||V8|1dI@X)~<}M|Jdv`0{6R*I9@m|pIrB}5iY)DCS<Qkbl2+P&0_*PX?ur<1zP9xOzE+*Cy9or?Hvp>YIiRlwJQBO|%+@#^&Usu9-&;-rQMfW}?)l}9Xclc_{qrT8M&lA5FI*~>4*Y%6=8AFMzbP-b&!l(iJw%nQ39X4E#I-8$;k(P&*eIQENf*A4GskwpFEokWqFuj&63%iZ9P+LsH9m7FG*9_2c(E}+`PEfzY_t|`_gT3nIumZf`F_E!}`oE_*F_Vv>=Y(qkB_gd#yyuN^1<Y4W{rk&GLXb@_!^$xMjJ@?N<d(27{cA~2&%$;6;P*aq?Q$&s4<-@99+Xuq$Yxw`vS8zfIEQmA=4zWregLUHDr)!-MZ~)Z$q}>6!;2Y6xGi$I6Wha1OwO^5g+3?gSPvRLs1>`HrufkH2-sJm7*OZxW4#&wG5C%T(^1%^>I2zWTj0K#vYq@1LUE{V;c>j=np80V#lb?;oOxRvoq&oI?W_EV#V_0UL>fW4x>kDF9zDL<SE&^a;+5ntwIPyNBoP+39CCU3d4`#yqIgM*V-01uXHo(5n;|l)du3K&Eg@9CIQ>*|9a8OtrHuy4-vXJL1`!J3m{r>-8zn}pWKZWl%iaMUE6X#TNO*;M9EIWZXgX&bS(c-Ig>q&^`p`4h9T3d+$Q#@?s2=t1k!;s<&l>i!=e;vdH~mjThCY}IR#L_4ssr?+gwReQp5o0T!{ovmK`r&n-GPzEt{%Zfflbpp=metOD$Qtji#~NG@8kh0Tk8epL*Z~00|>%>kjB7tgdPN$=%$5yHp8u}bfZE;?hd+Uu_VGUk3>e3zlfgHvy$Dc@ZL-$FJ<EoNxK2s62F3)Dp*m)i+H|IvN3HuK-QF)DX~fg@f0(8{4_6rWlp+kV~qm-BE;dQqRB(7;TyG{7tKd%&+L@E@^c2MhELFMnf%y?^?j9v{pCmM7pow9%!Ltik#(^pnYuyRNoCZ`wFpoueuAx>^G6NpsE+_s-T={1CUih*)v@F!Ph|4g<2t~Ta@=H43$H4CKx|QV50`k*1@ZMJ0Xg8Nyv`yrQz3wnn+{Ujm9%<TOIFM8$A-EMQjJ$MmY={Db~?m1dr@k89_tkn6!U@tDr$8%{;!iJa~=<N@=x2CW>U>WT=RZpG;#{h{4MtRv$CLc-L^3~dl{IncTUJElshOlOB08}S)g`4;Roym9CD!ZNj*%DXSY~$450u+`0!OH!;BZO*6|nEYtTVuaTOhT*yRQ2cm7FLB`7?ab_C1`*%_0Kcf(wH#72s*-M${YAa96=KnXUxP&AMQ$=EiD1B!Ep@@aoQVPpA0D|ucVJFQtGKXVUk=@^4m4U6m8OAb0ZVY)LSE$-N8WL(7XpgKFp<?D2II1TFE$OJ}e(Cx-pf6t1bhL;pZgM_nAc&v1PRQ4sJQgzV{`LGA5`*}Nw`GGEpV9X6=*)>JX+D=Tl5$a|X@|}8?z|Z%Q{e8rfmPgNU-T&oNfpAl<i+0dVXN*{j5R`DHZ05R-gBC^7A`V;tAMaYr)?D4-t`lu6;Tj}~qBnj}$4O8#>AwU6Yye}Ju)ThvJ7q)X4<B7SnQ1`j;@ofQ>tOUdDXscF1+aDH=BYhC2*4t(WG!&Dm}zWGjyjvwJUV)W6qVzd0Ys!<ruDPsOXsZP<Z3aDZ-n?dPOL&?HZ>{4a&D?52Bpl$6PZSJzS`)xwVowByttiNke{b-T7p7112`W9j)Fo$AQiuIw#qwSG^u*f$xsff{yn~`+#73^@^*z!HT2gka882B5D+`V1SpIkZoiDTj_pl6+-P7<zc0+Vo{v+#6sAvJMAWZa{4;+rc$8-XPV~Nafu78k2QHzb?3OC?oKdjHC1Clr8838^c3NE9=O9vh1xtpA6VDAxjRsm?SWCqS_JtSQE(h@G1ziUsSU1+q8z`5E*uiVezh9g~4G|nyq58bQu0o#)I|vlkjm-lG5@EMh^q?O?7^NVGe#Jb)4p+m>ZwT=`b@0_bF?*mY)@9D`pmfQPX&BV&Pf<aFqg8e(cqY_4*tvGVji9MOi;1y-iC2+h&Xij+o_mLESAH#tC<?)bnYVGJux`g7LK%*&@;++=p%}6{Nq#1-DUt=Ex>mn21Ce{%N3w52S?uVUp`k<;$Gr#LA)z^F{L&?-)XBm`D$f1Osew5;_;zDt*+pk%7OcT1y-3R-4s3b1d2wudUlj2rd@7uU-OFE!c?`L!zh}OOU^oMh85J|dCJ2~alJPj*vH{2#)S@fLeF`W;pM;)9e5=Kz7-NkLuMpNh%sWiRHxN+{aONS&yvl|0WnKuGe41m0<6*kXDgPnFx@oiQ&qHr?HFl`GI4XB*G~Y;Pdz9LJT}y1|Zvo->RrmW;Pu}IBf$U?qhI!TDzpLlCyyTYkNn@Fk`^7*{j%_>Mp`YfY7;w;mXm1jBASAR929C_$en8mLVrg5$gzAN{Ju%|_UPUJz7QOwvYPY^P-H$>TXHAdVEVZiR5KWGY8bmpt)I<SArHI_>0D-Xt)!J)naJvn7cwmR(8*6P54neEjgNh#BhNIUH96e_y!B@(Dzw{1->N$ma&w*=n(<)5za_Sb{9Y8)0L2)KM(HqOtO2Mn`HIIUpXsCN58v>R9GDXTL=^`8G4I64YXR5JVwAr~ggjW{_iSi0E$xj)uDKiR*$1IgvJPwYFFcxAU&g$GqPEv|wAlw>^XMdnCG#*_aEUInN6tQ)4k8-S-X8#j=eqLb17w#*oDf{q=@si(KS(I>+x|0rVy&hX2ob3~Z6fHWc2hD>vf7<1n2rE!`oqG3;cu(+Os(aqkRybRi78RiT#c8;wOAbAV>^7EF>Y<eO8Z@*Un4#h27Exl#&d@>JU#(qC5*|M@rNeRax)6~ev@wmtq^PJamw*9T+M@Bg1i0M)`hmxVt46>7ZfdIC**{rO`L#pHw|oxTZTF5zZ!-9V&{9|m6s#s{(c2eRpXfB~vq5i3!ve?y`CypN+)x{T!Yx4GeLau@g?Gsnx2gV_2P)joQ|EUUy0e9T&GOC47+_OkDC6eyaY6=;N|8)4-nUCumm%jINu58Y?Y=TKL)7S1^(>;5$s<3i#jeCQ?|wD3V>;hExFXyy#JJdpQi0^>J#JDwO2d~5h;c?-WG}_dls}5fz$XnFEhmYlqMa{<eO(h<ta#qtf|6Q*>1qJGnxeF|n_g=k21+weJaf_B>9vZxy?f*f6<L~3t)RK<0K0rVc@;q}@G5UqJkcdTX7`nl1LE`^RdTIrhWz^1^#iPnZ-XlLWlvwu^o{Tx12HO!CX*INL?IjGXvQCM;qWT@Pj<{KDd?P=k}Nz|4%u!sB=Dz89DXoNINle=yp89BD|;G4w*nQ1wGknSTBf&w|M1y)FjW?iZYjj$KmX`Dmz9KQ8=s;^5`lwsli(!MaTI|{Jb4or1eP!oI#E9~SIUI_gFbHFnNDWhcdrdsqd*Lu90!ZI8a;YoNQdkr(7cjRQ6u8b?vpb7N6MZK)F-i{12xaylyJF)$M6ENa*E)wf6RP@HrNd_={i7h9YC?y0wV2jCPYgyA*RWP(w;ucd&Qrf@S`U?tmWABqd_42L9T-TVHX}54*URC`nj>|pJu02Ypz~(5<vh_;fV^X*S;0T;@AywW;xX2f5T}4w4f`y{qzGe<Ki3hEy@XLn?{ZtI4Lb4h#hL6Zz)!dW^gMR{aFOMg3euzogIkSI_jtV_+cI<3*0I`XNozs)_86g(d{+~Auz5E==3nwLW6m813#izrjBAZ`@R>cn)Wfo_W5!82LA7wC{J{KdglP}dbIs9bNom2Y`I<C6Q&Hx4pnbq-p5?Z%*-NBiE>zEfvIOuO)FRrz7bEbjj7~<RC=va-pp_&HRip$I>=Q^!bZN*uADR3B_aRWfADAOwjeZ5c*vx)_CaSED$uitANEVJOjDgP4I@FH`sP*pdzV1t(>@e}Q6)7MMgIpq{W&4L&7n<yS~PlkdDOW7UT}K&L`_|t4(0h*Q)Ai2QYv%fo>))Z*dLu#>KYWP)q|lSa>KM(IsXFp=iJuTg_X5nF<V~{92YOD7Jm}?gLNz~9<?Z4qt$FH9M=oqpGq~~I=KeztOOxz<iI}@Q`!0YNt>-(2%Iq}J388+_P1#RJ-a)kW{@UxuZ&FsouY07nzEm>$qc>LdY9xXfoEpysyH4-vBDAjpP@#BQ@$1tdN8u-K#Cj5glqvK#l3Zcfa}Yve~ye6jsLP&TB}g}tD<^sbJHm32qvD5Zk)VR$9-k5!?34X%dVmtR9dcrnot}+iMBx?VI*s6KyNHymojy#Xoh@A{QD4WJ}r`qi2OSovR6`J4x0bn;y~jd79ME)jFR&nf=oyVW+mIOfuM+YkIhUuN@iST^ylNBM-HwSKA`xrmLMfS1-x37)rioI4x=a-AvOZN7Hfl%^c7~6w~%B;!X6{pl4uH0&tNPxt_2A7tbHK)5yDo;=ClO4wbi46Vqw%X)l2%nD)$}N)sz2%dvnAgOBeFxT*<vC@-C-4JK(uVUDaj4Z2|f*pr1y&DTCYE$)qwAtCr^_AGZjj4!Lzu1ZaKdU*ytr*ZBI5G6wTLT$WSc9}se;ke&W~0@BJe(2#J0nJ+>RCHgyxM~wSk?{t%c6p_-iVLwA%$wX^^p9tcN!gD=Ai`eC5GzP;iZ8woBW6&xL@#m#xDY@8mo!yBcX-Hz>ql^yZ@%!4+o%hP@4l50CsRx}%5X<*zHWwN&r@8;5a{Q#GK2nNF%G@ui(SnZ)xm_f7cWrhG^%yJ~efBt)0SpQeT>X|pM!A~owqK8y0qGpel*cq239U$cXk8A2OauhBf<yc4i@a-L-SYU?cJaVFSnS+y({o14U7ym}2afmOie$AyM%DONlTSphof>_<D{oJA_YoLx;K`O3DP>a09UIaAM~1_vG$W(9^88;`(n?^KNR(SICr+79H9@iR`$E_%{jQNbaf6wDDE1XBCOGJ8%f-WO<5g&9f>Vw+LbQl!sS$%0(9;}4r9|vtIH{=OMKKNHo+65gc7}>{BPIs%&UFq1Y*i_ZG(YhfeTPCUnN8K~q<>{U?V^~d9@<PCmB1O+gBbU!9^c4lS`LS^mK~Idc<*}Z6a|?lXb|L#I^_q#Kdr&x4WHoDi5_RjHmhFv*<`@01a721Ehfs7P{3wu1TKu1e%f<f$L?-2K?S>Dl<zbuL|M%9|H8TreF&4zefWLai2=|kp`}kCQ}uN99fu+5(bvQcjQN}2s^!b;<&C?$d0`|{f(t;4iO-0K!nIx6s3_vHlQ&yttBwi-d4R#5P?4JnlZC7sav!!sdQSbM!)!D~ThBm^Gdxfb5L_L3TZoICmYfhPA0P5dDy)#Qhd21U4s+&<9{((c^KA=M>6QHT#t>K67*e~S5Y#d0su|RoK~MVzDI{Ea=Om<FJ!Wy=?DJW4gU-%W8AjZoURDL_TGvUeNOh4vuvZarz7GfYO9@iE763C#WOk(rasj5tyNnax^Na&(#^D|-;|05Yi2y?IERUUWbW>-@4*`f+^^&=s$~dP~ZD2;lPS|61kp0Q?o8`e?fStOaIu8qk<=PJpe7>%ixK0cA>h4}wq!^`G$V84;$U_k03Ps~PItMcE*TCbKuN3gP!}|xm(du^hI}ff|@D4F%z9lP&6Hf4`_IGrnqaruS=NC9$yfKCcf`%MlxwLG$ijnJ=sx_tzpBaT`pb+Dt_=DO%j}F`?DTUmk=z(6L>%{^pY^7)M2n1K>EUkyfy3VNdm;ywK#*v3_BSD+alDrJ@kzqoNd!H`Gs*K_-%Pqk}JGa)%8$ttP!Zb+r{DXN_0SA<e3_D?clJ-KqgM_g)WTRLQ3Q7TMjaqOXl_OafjVMF0^{-j(lA=p5#4i?H{?Tg>c*Vkv$>tVT&ksu(_N{HMx5V4Qpy({Zs-%#p&@uwBOH1%%EcDH0<kQJGBmv!Bl~F;frTuM*(;g@yUelBKd_=VL!N&|`udqX%f#oz_E~F?uHG}G>)8~t;;g#ekSK00b(fhZ6X@}oIhrCPnxA{qiN9UM9)*a3m2@LkOxty~y@LRzl?X<x?du190CxlCMGM6<ZSyCUKk8i<Bp|e5v{yl8o;*ntJD5y?qj)i}vdHy^;BD)cGa;x3q_Nnmqf6_(VOXd~xgNmsAXZuHzk#Y9lG>txQm+>Kbu3<zPPse{tf6;M)5wga*@viV}09`by^Y~^>-2TUoJ4qC%-X6%fSY9kRC7IyoYP7(6eQb&?0<EX)xyCh$DXurz#em6-7ZGJaeRX9Y6ZpybX2!~B@*;iA;4uf`zqT^9dh0WZU3}9!^PA(+Na>|3>?KU&;r04ro3ggs{(R@KTNDM#OkyqSn_3&bf~ZSUA*|kotjGzge#t!(i)L&qnUK(p>{AO^9|!-a;CG<s&$fu_4OYKM4`-7i8*mKf<1lcIG!jo3P1)SThlxFY=0waSP(B>Yf7G{XdDp{Uk|&@SZ=o%@SnK5)-#2vvqiXqLP0ma|ix40A%D%v{<4I=PzZs9s_Ou1Pdq2MXY!O>;>2~BY?^$XN|7k{_8`~DOx^$$FbOM#*x}}7{o`h9a;SC5ZOVK7Sc*FO-g&(GGOQ?+%))%MuW&f@gL_=s=tx)di_1%Dk2>Fs34XE%?s{lkQz>Sclq%WnSWWk?|Wxav%$h~dUbOfi*$?kIqeqJ|(Eyh}80fWLuP{{e8;15!GUd?J{kuSw{S}A{mG2BEX!iSoRcTx2p*ca$On@dQ`%TRI%np*L9&Fsn|g<)Hgw%4X1sE~#q>oriQx5e3y+W-G9zD^qwX<<&m<PUtHI*tfF^$dzA4k>!uRLF>UUZ;;WK_`kGxh_p5aA&{SuB!Tc7tn8>1h+Q*y>|(6wRRil+d%dt{On>dP~2rR%<Gs4KCDBIsCWLXjk7nNeNJCHG9;8l_HXX$jn#tV@suTthRf`MOWOGfkT5z(jZ=-Co{&JZrD1}|%F?+2(Jv~n!_KjU*WcT!AT}SQVlTqN_}P2*4nBLe`^{Fk??hFw?i^e3cbjg?*Sqh<3tzCP>4p@MqdJG>>{uxxiZj&$&U$PTO@JF+*H6gR7ziobVIMTR<Fv-uB^n_X3OcYBJv}w=K+X!mw3!LwZV1b0vLh$Pqc3^+Q`ArhI8(!(Cabr&sTBlJAAa7oQB+7Xj8fLsa-Anp*ZHXI8$xg`kPpB0yS9m9giBMOBTvD?atH@=F-s=E&DRJ~Ct&p?In~)b(XD7REU=OdR#}ZjHz5Q%=v2}AeF3cZDv%!qXrio9E$tD#(~^?%J%ngSXe5UITqQ4_vZ~0q{1WKxX}P7x3knF055s7p2-XaY)Y<LjVe#Wu#<&fNQ3rvO=vn05{g*3P0ksax_w`LL2HH8~ldbYU8Oq}P>Yv}dWeg%PDly^)GGJC^>O#&&ZgQWm^48}WgBMVa8JdnpY5DZXi)<~#MmzwKdSF!3r(=l?Q6Gxyvz|Q(4N0zj58|rST_vZmh=R5Qp^Y3+y2M+)S#=|%-dPuaTF6PmezhgShj}8U=`F*QH7blhjJFvr{P^*Tkci@#*lrQh);R@AO+gb$DYK799tPN}6*+9CE`e0Bxe9m*%XtB(rI#?Whmj<gC;=1bN(D41h?yrTZnU#c5pa=nc^4Aq2B>49)V2sQ)@)LH6b`;CRInBE*CO?&@iW@5&M$jEql#d@8fGw_j^^c{djAcKZXT5fU8Os#M;Y`%v7ytl3y&k*&Qs(>go&5kIG~#Oygd}~eLoQh8`<<MS=Rsq#0i3lt_BkW6XjIXh;_OMg8$&dBg@>B(;1f|G(L1wLmANC$j*9Ue|L#3V%XhPu5E2xfEFFuInSiIvSIm0Q8a)ewPFGlDkM_M-Gz^6?acIh83S&v5`f8m{1$KYm#2WL)hZemem!(I)xtCZ_&%dC_!aj_W>w6I^riE+NDcV=AFYwk(w}PAJ?E2igiDw+GSG3m7h4q<S-Lvs^CmZ2A}u#(ysVa(pOwar`#NOU>avf46<%dqG4==C*ug<{f)yf3*&-FVCTRzm3CR=+Yt_0k*ipLw^I}L;C95;*y+aJt;7KBcm~%_jWaM;xz;8SnBhXaQ@-*;KX4Hf>A?r#pqf*QnvwX;_W;i_rFGH#MlYL?h?_gww_HEUy?ml?HzM*!gw0lw-Zn?<KoiHtfNUX6IVq<PtnrKm;nN`-#j0z-g+D8IG81{C+_>0^$Shw5HUlsB_pfX)twZb27`-`5+Odw(Qy7PROF5K=eshhGFMxlS8L!kL<o)@Gg*SU?RcJTQ4qbDR4w+=E$0oUWjcn+OJ48Hy33ldAxj(cE4p@)}sM^iQo7ORId2s*U~At$aM=GR>R27At%H{24k;~_fY9kxaj7Xe(0W?>fs<rIAKF&lmd5CJP;oc|-3R^QYZa2h)SVQGcoda4VV1hUBs0xNW@rTYKCQG=Eq{JEv`Y%m*6&Tlm8vZTJm_q&ZBN94xNG-(X%<j@4*Q1xC#DwiS)vT&pk%XX(3%n1K?88s)Z!eIcTgi0feBSg1jI?cPRAk}qO5USij*w`)Jst4T6Yz;*<rinA-fWnl;(umq8_EX7G@7nDTGE+D-9-%!AOTUcCPsWMb`iKTZBs>aSNfI`UxRQgG5%c{vz!CkXm{J<OX)^!kd%h8}<jlPgVJ&8fQ9O<mMoom_sI@d5y&RWbm`R7XUyI1>!_+1mcphCCA&05e;`2S+Un4fRiUBn1q=luf<o+k%|6i=6Zq273=^m6#eMugErDYjlfNTM|P%*?HaYkLTso@{u&Hf==ce3V1DL-xfB=6KAbzW0@2M4xB>RF=4o8(^7nAxj)aTFsIlP*{lcJ>GFkDR%xOu8)(qH%ZiaOt$WgJ{n1n)x%SJodt+wxJ+d-#BgA+|DvTDRQG~kWu4iufx;r^t=|C;X3<5Jykfhx{1h064Gt?{N?EBv1r!wW<tI|6WapzGGx~#?_^hbee+agiv@?|LjW#US0p~cJHSp1tiuW~lnwCvct)YniA@E~AZ7*s;!ZHrnk1)|Wg%=Yc?i%p>50zi;{r#Kpt<il{jdTKGU4||nyS7fR9{fNp}NZmozKAKH%wCuMzsgVJ1hZAYc^7iqHD1D+<H~mslf8oNTpWIS+mDI;wM%tLxrR`$-d#uJg@oJUaVt0;|!(|nXvkmEz^0CejB79WuoxmTWc2sjfRG{9Yy&P<TEmCyN;oq(1E>BAsUuB_@y@$?QJ6h+fdm=l_a~88=vPbJ*t6h*F8f`5AKDpaMyF=Gv#jF7<n$^M-}0U*B;<_0Xf{>bfbk3%D{)8G3je?b+?3&dlS$xe;JP!)JY_R#}4_Yj?oq*|Em69UNDXgLOl-Gdo5d49z9(EeOrgB>ED*zmZWr7lZdMXSoyXQ;_suJolKGg5zmks)?vAwKzcUYbEAf(^?D9yEAQ!pDw1UPh?*4r7}^b~A`9{U^%@QBSspdd{def~ZBH~l;zX*AbD;QwqcY>0Prc}`wykA6IYF|7Mf*On<*s*HJPl#1lWX`^nb2uY0SQXADYHHQFL}38b;S8@`aqH|yw#bL!Pz{~JAfZL_vdetkkyITWg2VjI-Az2DBV_ubU_1{+rPMsayp=cU(2EZ#lf;ipUNf@aLgHi!I*P^gr=zLOMAK-*gsu2J%j<cf}_1cJVvxjq$O^@cvN=r+Iys5G4seGXhD^XOeuWMTDUBgP2dL))Q>w(1zy3vIt;B@&aIDdiwO##oPJQ*1WSCC5wv#YH+7@G9uh45xwT5_EZgGPE;Qds+iCsQXDc174s6<@H0ws>0QH$kKJ|EyWnMGq^S<&pE0u-WeJ?NZPLS3Wk3cFuXIMCH4H@|;gTpI)@t#w?l0eMWGEcX4PAzKh#gqFMGbaXCGT*{BFR8y=&1A}NSOs50c~X*bS2oF}nI&P8V8Cr^<R)j7x~-}sh=a+Jo60@I(|OHSL)8e=5z4W5-4EK7g-yOy<_`kQ-^bPE8T7d{7Qujq<}HQ}Tt~#vI{)CReo0kF-&yH08w2>cZuD$@`u}<wxu1z%RLw4M-)|OnM^6VRbkX5KFq3qEy#WVx^OBKifC9To+RlkZMXd9U!|t>uN=AYQJEAddL+WDjH2oQ5G3037JlO9`RT(o=;IXo&&m`IuMuB=Mdg{iH0KB6ZlA~9m5pZPE!`y;8$;@Hs`PEhQyyFuyr0+f6R6-xZv!m=XO`_{9ozYG*MUGdljU6E71#S7yIuw&XGdbLjp#Fv)TOZItzG;l7lZ#Saccgby?kn2`OC?TK1j(N<f9jnF_(`FNp7Q>jcUzS1JX{v(p~<_;hmQrFPhy`1wp_6_>Ccea8FFmZ+Tkg|4a(M$XjOCJLd;cxoY!}b+g*4*ENuK8VlxIMN?%l>x<ZytjVKt@#20<VnZyb2zTlS$SpTkg)Z3Awk}l0g4sMtt#nP;cqL{OWs%2AY;^Th4_mreGsaoWtoP?mJ@=IwE)?*egD=s$X+}@?w1>%jEdizikWZf`vrhh^8{CDC#P&4uGsBWOcybD#6)?o~tbrbXZ?qAXpt8m0)Dtqn-g0&yWKyACPHVF=WtiJ@ybdh7-A(S&%VY`HTKLSZseyF#9q|KVgUw@wF12#1krn)yOu?}~7Nk`+9wzl#~)2WlS*Dn(A+^_QR0n3T|E1K+hwXKMZxk3d2;G-+h%6yrFh*(68pv3K-j07PQkxxlzrDWAUmm(<<-`}edfl<7vT@!-wVf{dIM3t<TAdY0MBayF})KFD!F<OKOT)=;3%WUbpZODH(?(d)t^|i*tXRZx#hcv)?pt>Fd7868(%I?N2gt%Z@$dJ<F?c?yj2*q{KnF#pANa<bc7Ug@69(w#p|6raCPuW{x-WT;9fV<%|<4^w1bI=8@dSI?={Km0(MOq-(D6t}Sf{qDkwoJhs;RGtVWwT9!2*ReKvd1c2Y%w4&-cl(`fe-6aBSgju$k~JxMW|X1fRY$U9A_c&!}KRz4T$N_l)EWBGwqK}y5Fb&lxkU&E@2Gtd5y_64WJZh>9!xMvQMQ<R4j=&;`uO|S#AhL2u$@m{}xam=8LvCO)Ud#tMST!!6C`K&JhbGr3nM`YSIO`Vmw$w%wRP+&w`-}8mM0VC>M36BolXbA)*DDL*U;}F6V7ftWbn$bzXDAhVzR_8@LsnX<ZZktJAyUONCS6Dgm}=cA#*rotD`9SlK>R@+1nG+j80#xM08J-*MF4d{S8USMx8VIe+UyL1d%5vIdb7Au(CV?Tbh=i}hi3AE$Gb4E8~c<B=7ac$Ew}EGbNHsvtkmfAIZv7l;97%)D$wf)v2)7dh}+59djU4Moao{mUBh@kr@L75|9@d%Amq(AU@M87`RMis?vzgeq3i+82;opKeb6_K8zR%*V@qJPQv?>c3;=Zrd%Xbq5^7u&t8i9#cr_5PMy9zNTt5tB)1wu_$R-N#d>S=~Eux0<khAeazidO??u=$=x^QaHixzfo0tagR0Or%g3XJJZg(N1RQ(yx>|q>Si%{z90X+b9A)?*`mLFBu-V(ODx@i1x8D){i|Tlmu0W#M$mfuUIbm<AxQ~FG(v~4sIzn=j3;2=e>EXb0gmZ@RfgX>xjlbJgK8#f|T8nA`!KK9MR9^4-DGkmnEduQ0RRl6%q*q1Q5Kg|JvR(!?h;~)W3b_)|CCHJj?oud+y7^*ZJ!5t1UF|$#yfFaK@Ef&+Uy<5FE6mT(E$TvSQsIJ{)gIjraQAfDdWI&B!TUV;$Up7FNbw%b)29G<2;5=$H}fnzY(EwmL;RdA2~L1XCZD)<<g3t$rz>fGrFX;HS?gp>eMUbEL{PKi!f1!qmr5w1BZ{938s*r69Hvi@q0-_`%1$SfaigmA+3)n0!>FC8m*aA_yVR!-K-h&qlZ0@d`;?P^Dv@qtm578)r}g9tnc|-T5GaxAA^622MLi~~oG9GM9@c!QWZgxts7HqeIDC>^w-VwN1Z*t9{>akRZBUYj7P<aJ`gTYL!7OVexiSRYYcr83Y97XPoE3G_3%99M`bufTg|NxqF;yJAdCR@&fTp$gtX*wD+Gv3U@U|=3mEzI$V^)AnB}3uCZy^4?vALirm3+w1#dk+Gqe4@v)$Qb)A+paS3Ona**3C)<`CGO1w3g8gn~OMUN@&2;v*<&p@edj=r#85!;a9*wpR^+IbA0Bnva+Yz7gcSL%<AYr;Sb06Pb(|$B8Apx<&rqezectf;7fllMVkQsZ7Wr3QyjQs<_Kty|M!4uw^z)&y3NbP$i0TI30Y5bG$(`~n2%22h>6<73Jna|eddC{;ir}^rVDE@=({Ion=vZM9SO(ANXTy#P*+W~P!K>CcJtl{W-anG{=<!)D8Oi9sd<u1wW1-gOFQL{iP+CcdU>X)dnfYNI<aowqDtVMr4n0_@5=Za3-6}Ap;sbiNfH~#l$3Zq6{ZDJ_|tZJi*sgem5o0GpX7!-^rs8ow2x-TaA#|ggo{kcpm794;rt*F_fuyEukt1(LtM@WTDlpZiUna0nqdD*{@&v0b}!id(`Y2uKx#5S{vnEqf*iGuc|8I|a~SVeOG7dL^hcLmWqOBfe9@OE-;D8-q|OE;>t!37LQ<oZ@H|_h%MJBO=4glZTDlfb?J$x2S_Ix61a_4VHLqJ$`SeHSVIO7{x<y6^K9Y^a(np=BIQ0OZ$PQ3xXV1D#hSJEEY}gG;+<WvHL)jKWYj;fCsqVh^3vB^FW}ISC1}*E({_MM|ob~3BQ8FbR3krb#!aFx4h|~$*foXB}H|vOWCJXiDNlg{kHWOf5g&KGg^0hR67x}el)$P8P?{eknuVSTl)U1C`8R3l1OYWoO_jwM10TO3(98h0wvak}}c1DC-ymbE(t2S^77Cq+;tt1zbW+-t8vM7l>y9p!PM+X9#2h~6gkZZK9!o@pytkL&?`wR+wY%OC1*$sGqO}mP>Y12P1bwD*q>dWqT)758jqnL@a0#k**^1!AoWa~E+`?_U@vPFG8K~if9*V!AM0wv6<+?F3R{@hInn`LcW8-{lBH`;^NkUMGT`yM-a<SYw_Ls%7e^Zg6d>Hc{PO?l^k%j@aBhFCzMl(l!0sE@SqIrAC{91q$CHISR%;of4Mmp8(S3csWldwbQ9Mv6oQAEQ&%mGrspOrE5562skKZADrgem`B2>>V}HCW6-SvY@Y<qHgZDb3T1>^76|xWeh5_qVV46CGOr2FoK$;S;E{(B$mG}{FGfIfn#<Zl`X|G&eAsrWoAhaG$ct)4Y*}<0ZGH}v#7XupW|;CRVc>Frzyo~yge>KgoamNU<KY%^3Hw{THofO_HU9TyZP{nXUj#cVpip(SLV-L(rN$ShYvJ$R<ed|*!Tpa7^jkhY=#wHFZ(_=Vo3cvujS?MZA(@Uh}XQmrl96VjRo0|&vVTltt|%g%-rd^r!rTOr^sxoOEXosgaTicU0ROV8Hm^e2W#rnX{n7Xao@3sDA-B5{Rr!2?+m-gEb(q8E}Sf%3)aKDPg5W^F^%KW;4<YVTUPi0_MRyJR+d10WNx9UVk^nY7-7%Tr8h6BgXdm#i|Fs{5VHEoNGc=-IC_UYlsDV3+>)yUR=xKChf_%o#45le1LImUfh8$|<dp5dmHV?QXh)8~*yLxW(TSIxNT_Wj!JCQ)Xw5D%>N+yM*Aq}~vc8F%+Eqm;z|s~IrOj!c6cXFw&tu4ytn^&q@@W2&hT>G^`3kK_6NWgEX(h6)JF*)gm~4ZfOoHM*g`s^hUI&2MS@P^3<Sehc#h+g4_}#1S^#iN~-0$q`W#Q^^;1FXLXz?%rOnl(=KwPv}0C%{N^TsvYiipk{|9AgmIhrFZpQw#LcWSfG?ee0)7zHh5JC`-)I_b%d_kX5`(@ucLs3P1VmrQ{Fb9)~6(>bSkb2Ftoud&~1#ltYf$HY!zt?LeU!?rvYEtS7K_7LH-y6js}#T%?7)E7hXku=qdJ4xx91Rsg`&jYX0Gv4~jwtw-QB(czMTuU6HL*i2mz8EjMn^+GWtgE+0t$b=NbAOvzE7_;Y!G#1CaeYx;t6n9oce5B@9=rRPFrTt)YFOf%4^DYZ*<VkpR5D~v4xlfFAP2sR`<Ad3)2iXX@o3~)qWzC9l8W*7@lhmyGnN`o)Gk>7^g=GUZu+mC>!TnDc6!iGNnXlP?|S&%beZg_T|&73a)B#ZI@Je=u@UL5_lXo#CV$P;O>ZI2BV68&lB~zD0~ul_A_2onse1hFkZ!QF$O<k=#+mb6i_~iUxgKHJ=>~VVkR^H^9V&~EOB9u%d2Hs<r|3{UWwVef!KZ&HLV(!kL>2|HE>GiflVR8QP-KFQv}nLSELC08+KpJFI>6;EeDH|~r6YH%LIms^9p>Btx>`Rz155%p?OM#?YzqSe7OSd21Jo{wVKT6>OMV(Bjv0;N3-STRW$2)DM<jNH2rxfsy0~01A8n>H{s0w7-!r$od?Utm_E(~TIW*Vrgs?$#W?-lW>9#vNQ0-)`q-{N;!bHzRmiS@_Lv@H(-zj1po^*Q<q(yUp&%X1KZ*&RtV|?HY1vmS6P#Z6-V_}_W%DpC<tloA-17-(c)6(j-!S@}RzjhSslO_Wg?(UEY7^Ahlur;E}F*e6D!ysQP=vm4_Hl@E=v?2H{U!qe&k&>xhh%>EWlok0_lNWZ*Stl3uDZiiE1vFvobRxBy-NtskxYIAIJVYWp2aH>2H%ck^+q!HcwQdKr%BViayW|5SQKRkDoiG>ak2H|27&3f|iLzFbnZp6TU=S#Dsa7@IL{QAE-0^nqag6-`PI1Az^3H_9z(dSRitqX;BoAdN`yaHb(ct9*;>G4=TaqhO6VoxgQLhy)2imw&6T{rNk_N`baQtqgkhd5cE3!VSi0_evHZX9Z?DhLx8B|ZWqG24Z-Kb<4zfkxx)!_?1Og{gNx4VqgC-V;O4Jx+j=}38~5)u>u&wQXU;xAZZ!};(asrHE8pi{hN@`=SG3cs~yqUjKpN-H^jB}Kw1t{?%me4Rl=G?_ydQwLRz81T{>x9ezH+N!6J7~w8>pS@8+?GYvpfb3@{t{=6O-_c1uO*PU{syQh%l*GfpR$zv*Hi{gb>YnLc#XbnB!yC3YCzPRQV+#L;IoZ^}CF0)>w^1Cl&Fq>enjIJZMUd<YW|h@*Cat-*mP-L2G-rwbzKfAjPKP7KFk9FHzqMq5NcI)X<ar1b-N3V%?k^h)qMh1&Rc|X3P45jSw2(;*aII7m3Zsx5ZX86{C4O}{4&Os<OfOV699WCzR%1)}z3Wkr`rWOvXRw|CmP6M0eq~k>s?HBt@yoK((>Yh`fh)AsjDHu;<l`aabVj+;oJ%x+^tQ3)nxkmoQ=x_1%IErg+(`ib>3ICNK~+(f-QEd`TUVh5;<b06$lP~&<&3v&Ae&aVac03ZE(pvFLjA^g?Oj!}Z8HVQ6wy{3k8nndi9=|CzFMh=9@H-PP#)KQDb}=~nTk+yYaf=c03?5krCGdaL!?Qpq{z3njO-0H6)j?WV5IDKwnurqNxozY9B~+6Vag2X7pwZt+}L8shv%EHUtr;`%X^s>;j^T00bXQ>(o5b69isR7{(r2jCGvu|>pQBioa|DL(NCWF&mr$TW~(&y42P&5z_hmE=4l#cE}1kzMF8F<+DLC8l2gI~#?!XGYyF}aRI;;llpWxP80))Az~Q@N`M>7uJLv+)@6!K_ifW0*&@W4URCv+;!v&NcI)@fch5%#L3Gine@HrayHhXr<ZEja%g1{ps>~S-y%QauIZ>h4M2`+X;u4x|ejc#zc{j>HA+tHg;(UY0(7TwXx{~!QYR^?11%Nt5?Yq{%B?qrAIFhb?>(Tk4Zl^Z1fhR2=eXte;QYjhbdV;=w~&t_eA*@z~B1_=+vZY1uwbcv@8y=t!Z2iw0s<h&;<IRzt({)B#GQlciY<5+DM*n>v?lQp)i5X-4d6x(N=WMrQ@i!{F7JZIv{u>IF51))E<Ed)m^bat9A0Kd0f5h=wFMVQ_QBU3$2c9V_V$TRG%gt$e@O(ibPjcs8kPizpM<#Uj?i3dZ#wnX_4>elLVE)#u44OMxo_|WOq)tL*vK!pE%-s<UU8J;Mvu=Z*nL9x?WQ%S!!6rWl?+W$Y1sxT7`bPgrcd6(`}*w(3Ng&H6}aDIix5Aa$PqDSAzb>j`&MB^1N-Cw$5Xrih=foo)O$Tjj$!k???WU2xloD{?8NfBlS1)=EVB>H2AKc?9_d*7#LcFK!qI?caLW}jq|3#KKek%akUJCH1^n>ijC9J&3*NB-g&wi|*vK%jPcAxl#*rNg!48SX&VE^0-x?Fa)Nv+%$ot3k7Ty&*8c7;=lOr4Mb4=Tv9rH6_3A>CWT_&}ntp3*7|403z^g^$7X)ws`c$y>@eEH(oE3kcxHUZ7}Hh1S7F`u~+Mz)orfIvc^#NkWRsI1AaK~2^JX|Iq&Pja<tMnJ`f$9YU+jsZ1mbM=kXPMNzJ`PL_16P2;aTZmqq}fs8gbcbLPZ*c~8$^@un4!aWb5L9intIEdYH7@St_@mq#T5wdMM?M*!1Jbc$?!z+I8lEXl~HxUIPMtmi0wUB{JoVhOFW)R)RPOIwmm!Rb9KTUgm(yfat25D&?9!5jBUhNX<<xpAx2S7_7ZQ@G6ga<a5hk={qm1P$gw&pWe77KGGMOWwygez5ouTcM1afKSD@o@`|CXHQ(UIqL64gW8g&nR*iE044x7)E~9n64lpu)0j5unVbCkz9!K{LYf{}2L>@aX9ESe?>>>=sK-#1jP<8?E4?8HY+q7Zm0@_9qr(?ID!=ureza^Di@y0XQm9>(%g0kDFcW9c4s}HqWj{QFYISy(Dzm5e+4f$;&OpTrEbn3^umc4cy<OqnG6{<%5-wye(pkIIHrYx;WVY>&!QB{YqSgV&Q<-iy5L~?$0E(8A7@=b1%ZgGXpIV$SW%*3Zb?5;oZhvq77_GW3Qd)2p$LE2!`Qbs3lg|PkHp{0k+Y@;6Fn8H*$pIE@XYJ&+yd}Xv!$&LlaFcmkO~qm38!9n<Q8T+b&QWu~wGu{k-08IBE72QCuNFzHWtO92s%%K!l@(!SZ|JZfZ&a8#&KE_pEfo;x-EQTvc$KOb2>Q&UjJ#6q^FyR^WJsMEJ4+dw^Dp9m5lj<sq{f})r8jGUNx`ibLlL*&cQ($*=T(*cwHR;^lg|D&XzR^Ck^*uNcZZVV`FCfsrSOiJ4%O6o605AXwsVJG(lyO>-RqeDm{@TE;CQ<GLN|>uAlHT)Y*78cc55E7-B2!7KF=4Wxd2CwB?@Hxv&W_lnVI1)cay%cwVk8Nq&!tKit|JMkztr$Ah-*eilOzWJ`9s)K=i7>|Jni4m*_*y4;2Ma*6Ka#7NC^(9F+iB{CDb+=3uRz1o|ozb`Z(I_B5pCHQXULLa8(3Fl?V)EF(s<?B8Q@n8=ati4frRrUkDRKy&JNlPgA#9UF8#)?eQyv{@&xlAl&x+q;|wWLDzD%-h?Q6}R4bDfisg6z{(X0YM3<jKlSEd2tbjf9gOIKrJ=>dDuMu8^%hi(LNZgS9@uQYQ#9@_f5U|0tlb4j?MdSK1)Qw4gJ7~3_{;Yn#t!{^KH^D0uh&F$kN~59o&E(Z$OFS;R)z|R?;)+!6EhVdTo0h)Z_!!OTt<p9tKBFfl{8-o9{iJR=jizb&5!mL!k~VTkTFFbLL5-LgnJvPh!!5_BhxrS6MZtb)%E<%yY)uW5WTegY2l7X*jS-tZJ07gZF~Q9g@CZsXM>ghcAsjHS$<L1Ew+~?tl36<h1!Jbbr`=SfDc49kA#>!CD{ORLdq8-%I2a$aClt+!SkNlxILB%6;LI(1W7ID>&Uatjzy1Tl!@>^7x+-ErB3BqK1Y-eS2HUT)gX-H2-iP6X38QuUq=f5jXha0=<tvK26Fy^DECW_lz^#_>EFFTKB`EjzxW7eO;8png7_XO$Pln`GJ$u%15X55Mjios32V)<hrH%pDmW-1L=a2&H;ItbHL}ZLM7b!9&`a4D4E(k2@9Iw$|<LdB9x}Cy@=G$^w7O}xjMU=&|^3aV;Q`y)7a9!I-1KtQV9TB(sULxKMAXbkt#PKK3O-1<n@%mIXz5Qp!~WQiz{oNwoojab<5?3+*DjaSpYz3X5tCCi~0}(BV<+X#Derd0Snu;{;@;6e90;{<+aiV9mT6Kavklo7-hE(us;;j6$p}<38-{JJyH|Z0R8N{k=o)=$0|BM+=Z>`4F4#y4myw_ME;$gCzL*A=vr`XznJ4d;Q~tngslnEOba$4YcT`sOI#gN$Bfa+2!lK2w5nuPJSu_mMOdk}jET`}lUs~VRmIpMBWO0?2T>6ofNkPJO>tk339Eqh=_l-q+WdxT(y`Q#Z1^{_jC@lFWKDH?WEOLuqaRT8h8yqn(0%d%GbYLHU5mIj?>r)EW$u6WOltwQ5~TmL-&i1HaRsQu7+@^+RC&+RthpC<DYe&^upi!@IQnNj7X8&F()TmjXUwADyZNV2Z~Rjgr9Bid9^#aR-n6e#T2<Qe$MDHKbbm%h*MVu|+Fxy6(hMJ16?~YRv_1&$qh7Z^Wd;Rdi?WTZ|2Eaj>+Y&c8^i$z$?e8N$&t(lw<t3u-F}ZeDipIVUI+$HVT>@nMq&*&?y#WzyXZm55qcKm4E5rMIX_;uDk(2}(Q&PA@Z~bZtn8NI@G{}-zLq;fa{;}#AHggcSqSBqLY&akAWeqR7h*I4dHn-z9cn&FwPubW6`9$^l(DCH;-U9z-u+n*2((+b1GPJQnv-uuaRBAqu`!14=QVe|$C%4(f^(@=A*0(d#>UsVa~=Y4_cYpU=fC&Y1f+GYxxGQF{`t?A!<Ha^d1olbXTrllRE5$I@ovbSL+1vR)XWj9{JF&7m;^pDIvb;t7>`+~JpSTbe(#dNec0wP(;jjY$_qd$$`{$cvA+62_78m|D90wrb}%ZvH2k^jZV)G8dZ9P3F^>+ibFK`VN$fFsv*wI7gSuJWxcne>Hv*YZG4*E~lzhy~Ps2wzVu*LL%!^^jfk>8)#m61fb?^_x*51?YNL1@FH2*-}hSr_*b}a8%4zD}kflY>{(}H%G(;45;6!AhBAwXmw^RW58fH?SegW@(daI$JQ84^&nGSUnTE7D?ZVnX+E5vJP4s8b>w51Ndu<eUp06}bb6(i?Cf+W=mD7d?W8-JvsrY2=GLTt54~mc@evk&b)ebLxfWjILEw;EzJaDShi$de~kll)s?<yeXl)f#5(gjPu>v9!8sZ(@B=OANDwkbu}fRA^IUra@p+3_hs3TqNBsV!c6E(%-wod`@`B4Wfm_Y^`WyFAvf;hjzwO!u-Ob{mGLnBzSWQ!A!kGyH5l<F74g3m1z%^SgVJldet!9%HK*Q}uIPS{bTpD2Hh<|g=jQ95`~bqiy&YIm@FjC7vfuo}!86DTykMHTJ`=wSp&cq@?*@&dje(M|HXq^Nw5?la7I2Ku8{|YW$q)4J@3%?;A`q)#P?erx#~DzdA5S(tNy8&HD;gO-@@a4uV44Z;Kp&ddi2QKI$BVjR?IMRiyZaVxl2f0SbiDqIGFXK3)+eql=!h%XKf!L@4W-cs(P+6Y-Yf`&mZBlZMp|uvn%HXh)@2CP%XyX8z?|PDr4Ioh-}C?av`+I~;?tR`v3Z>ztOtD!iT|pxk*M2zls_qd@XsIK9XH=E9}}zgi&jI}dwwJBN`W#zu&x-d7@tMON48PjHok=Y5y%N$EGWf6sW^-~k&sRsu{VY*<gB#Jm;{7;EPPmTf=;wR=SR)O0n*S9xNV{FTI*JP+DvU*1rMxcCqC&FpDlTygvV)bh5oa%iLPk+fFSgVqXCY*Sj)S(n>B>!!l&&Eid`sUfqy}Lodl;!76oEQThNK1JSIGF<+A0el6G%RS6t_Ijy`8IGpQZMdB)Cpy16vajs-LqBY)A{>WqN|F*KfCH>~|y^3CSuQ-MV7<S(?{oJgJ@(GGz%s-tQ7ttvvKwG9$KHZ|WQ%{n#=09iL*j|KzI7cBio)8GDOQ_HZHLU5@2IPrxp&inG&V<xwlndEv7!>jBBeK!*`jn|;rw*X#}P~4^)9PX#zMoQ4p4eQ?N5*%{^@9e?mb{$=5Y3nr3Gn!DV(Ol6Bg}i@3Hm_7GuQL#9gJ=tT!0VwUki-@mXPm^OdDw=dmXSHE)>c)(X6~(SMg8ZbHfFppW1gV|KhaA83+g1s{Um!IkV5a~2WlrezP?GytOx`3F7{lZtw2Sb0X{z<eTeH}o5ZP9{T2hMKlMyuhO~eYBB2rRr6CYg64A|hDyEiiaZ7mbBGqdx>AUEO=F=@HT|KhnA~aD^t3)o&cTDnOnmJatuGk6;GKwIEIQ4l(OGR#Xr``k6xY)oY$0G=J{QH4aMA-?80kmqxEihZ-7T9Wv1R_MLW&gNy()%`%?1!%SnWMS4xpl2<tqF9Zq|2ZvthcP~s|hg!+Dz9REB_Lr6&MckX)}Q7{fy`RQ)!DL)&}p#2%J*9pW<83mUAd_ES%Rguv@;14idtdwsX!CJIKbLOP*V35Dcn{G70POv2*1ld4IE?;hlr>QJ{1vK-TZ|WZ4xhzdoLuNaK>(-!gPe?j5tqxg2V7)3S9h0rO^H=u-%)?j!k0$6oi%<|K#Lf0C*jD@Y~WM4Tsy(anFBs{@h|r6z@pKu+(hE|+jV58pdDdtM*(ED_p^(>UkSIEtVIIh#KGDhxv=P;$u!TR^a^(UYOg05;io#O`k|^HB1?DoS^m10<UrQN_!r*GJ>Rb`>o8-bdU}qo$|BFj|%bP{qMPKHT{+0LOls>Ld~_NJ)!V7Gm@_n26ZipLxBq0AU=m6(HI5YnKi|vYxwmgo`kMV3UddqYxHi8(BIDiC5E8pmhPleAZb!4`KY9J3Kq0Igs121n;+ITQ$zI<Op($8Cxk8;sG?R|49rHXO>vCvX&}N^QR{G)vO;C7Yn<PjZhso%1oD=&zYvq{+`D7yvUt_lib_Hd4Zo0K?yyr@fG7~)X3CCHj@NmDi=aV5;~7xhO2~IlY)3~7JL+>^%lR7PP}++G#?X6$?~>T6EQ_Uc}?p1XmmtiSbuyU-6)MpLd|Xari)&1l*7hU`#2MluG?-e|IDOM&_wl|Hi-ncz-;t1Mb*5=?y?&dlzFjrzCE-ZPT-Kd(emhnSp)qiOS(*W{R(f*rO_7XQKqzoh*&|C;rI<9YYj9y-G#5ndIL8SrsJ{ObnUDpJG$62YU|yws^pstKdq;Vl9^Nu4mJ5B#`XUP-5qY1(<-d`WRyz6PwaZ==JaHfCe{v#A#m#%(tiMq9&~HHYqaGuQw5UmB{_$H0H#6z547p%=Bo6Ft^g1;*N@>BCwC=Vn<kwYW<ER6YVGoA53jyju77V)hht6mZwQb)U!wl%U}ZfFT+W6P=0n35W)PFinaV2kkej4@eYjFJ?ikNO+5L^I)ZbZCN)_yJIzNZfAS5Y<w(zY5Hv@`=Lf`REk9p#o6LB$sn1_(d7Z*Z&ZMjdcmL7ouvA^Qt1d70Pdb-%NafbSjvb=7<0Q9g9q4`fhd5lo`L!Ku;%fo;2L02`TMUq=3RQJVb$QZj~&}+uvdcvLjzq<v6A%=glLQkV1ZPr`KyM!B=_#ygZSd73X<ByymA=iEfyp1oiiP4zV=?IX;Y2B7D8o=}WAnR1S=UxPZ|JUvhMZ-(cw3ro$w`y~{Gh~pUc-y%Zq;+*uDZlLHGE7tMhYy-DfN)HkG~^Zq9isXCL6>?zB~s|;Ed<&J-XVS*1(jSVKnKzgYO(17%aUp<uXAL|efN83g?*Y~+c==><m_Tb-QiS~81Iu{S`xj|U@^V={r3Lk2cr%#!K*qTgShUwd9?20TA_5_JJzwYq*u^<k9D$)kXB{b1CuwW+eXG|49~DJWrCb!r3J_)bpX*{pZk%KM7gyb7kzt!T|f-mA)yIKz>e_Lcs`#@Ko>b;T$N&5Q>7a=Jp&T4SV3~mD#*{=427@dwL^IEV%R4{qDB9d0hf5xhD`?CXKg{Gw*P++CKVPK!VHxZNV}ken^{Jq@5+PL56~A!Lg0*d>O_85S_YIK4trlh_uQ`@xF&9)gVs-urb{b7*!Wpz-Gd)`D7cI=Ct#+58Jm~j&A;2iZ>K5hIa;C!j7PvUv+dVRD%gc?IkJ=wl#w92l5DIipVPzfNc(8#=Ccaor4a&FOXS%e*3;w>V4<<$%Q1hKa7zg!Ht+^@k;p8o9<OI07J%Gl{<lke<45zc+;3v~@}g1FAJ?(CnPxaUt@`_@-mbE8cLHGnEjvv&&O3v8^{=HlZKOT)uAh`_*pg>+PlXp7c6xYmA~J^xfGevF*cju%la}eG+V+zWOVfQ3jKFFNgs(KmC83(g0GxY>uYm$Y&ZyjmT(-RwH)9*o1_9GL#XXLV-V!peU#UB{c@*oSQnf8{F-S~IrU=7mOpdl%Nsq?L5q4Qr(?*wZ_c1s&Bb7HBUAQc_6c{1;MRjmE6kk2)>-DDdL#ny767ADyoYyiwAUupGmbaO-65{Yed6<^Gi}zB;4shstJ~}MCDgdfv(!Bt!4(+JB!=-vUAG-)rM({oAf}l7#W=gMDya1m05SPs*GEJ6uha|jNbihrjAZs~9qa~D=8Dq}LA`y_G^|6D+R*LupE?c<rwIiHL0K|ESdB)glz>G2V@}~0Q<jUn=R%^(l+tn8sC^9!YP8ZEn8xy+2Y#Z62%E(dt-C{yrkbEa>mn$T_*3(KnHGU4;TM@Xsa$CdL>O8++JAGx((8k2}NwgAs!~C0pyu<tNQ}+~CsuwK+;j1J@)LKLdn<TJ#PE|gfgd?p>=T{t%`uZX2hzwN5*GX#XydU=O>&Dc3L6lQzuzYA;M^sTO$OKv5i7KXSJIRsfY8J^Z667hjK%M;<gfzId+S4xeDQaWLcK$8adbo`kfA$|K4euYCH<QL+EUKh*9<+9H=C{Sp(m@f9%lQE+1HOj0tZcX2iuwa+a8}Lz{k<9-d<czN`*<ch-=)!S%R^43Pe8+oUr#LSH61cAf=|Q4{)b#cf^_%3l3ljEq#xddls}e9F+w-^<x<%)V|HbTwxayLi#%gt$Q`SMaeNOU*i5^LJ@98^a;|X&$}NyMjx?zT49bWumPF(`*>s#8-2Dw1hLc`zVj654;6u_(W$s<Wk12e`d}`+~LL$Rw((<HE7GX#O5A40!bBh&@myF6e?dgWgrip$T&RuK>)|~k+zJWidCJ==mSI|MhC2Cf;EHt}2pjnoRJG*q3xI8Rm^?FRpyy0Bor@_!N*6;F3{_D;?0$r41n9QpP=&+1dYZPJXJS$^@EJY0uU&Pe6`ggcfaQ8rXI+w2VT>PF*>S&sUiCRNNCl#G*p$DW;uyDeE+a1^^C^~(67%C0bzVnvfMpK(0zBDf-BChrM!5~RDb}|k``GvuP(n^<E=4wd|X2Yz>nIMX1HD!CmRQ*_UXe#Foeb&{>%){k0m5YWZDQuN-dSY1y+Fgwnt}f1yJsp)*J8+B%Z0$-uXFhqraIBw&t2a*}PwW^np{TGT7n|&~zhf@o2N36?+k%vIDVsy2QvWVCuTB#X^w;s2NVgP%bWtmrR;sNz$Gxma%B0<B98M1EV=f+8;sElv+KyNZJLGD-IPmAr1=%o!ib;tgO4pkt?)oEp$CKZ4wA<fD=$$epm)<KiD+gF=A>d_sQ^M6Hc^eSEs3T06W)S&_K{kJ3P49PVnHIlg(+xQG(Te0*U1>ZI!D;~IW;+ns*XV+6lK!!vTc{lX%>z>D@$@yypJxlN$ynbGlyZj~Y!E`O5a|&(3uM(NQYnjLMcpNZOc;wqT&2|-O9aV3Iu64`AaEuh#SC8}?Vn<g2uz(jVd9F?Ov_?`pe+&rP4PXl2oe$TJSLK-TioT#<0epEIU(0Fl1>bH2@(*vAI3zY+%N6}kU;W)91!j+#|;uuhFBl@8{3Nn9ae4-x!wdi{Fezsy({Dc|JtN12jvQ)Y_4Nic(_FRNhj7}{`Vpm-B(Rw6n-JZ&?v}4;Uf`}4jRMZxD;ramV&kBMyOZWSFDBDep<}!G35(d?KR4RuL}pv<aIE}hh8oCDOnjcdr4+~KKw8-C`9*iI4h5-8jmruri*=*gj^TNZS0J{yA9QDN^G~HhD}e=1kEc49^?IXmtq!AfX<|fCNmbIAw_y#{2f|&$|~|T1URU&xT5sU_4pK(fgq^DZ*HW?xlO-B-JAb7a_m1=8^^2RqA~a*Kt-vvZ1hT94SangU7&>AXrNDCR*4D8oy!iRpW!W)bW1jy80ipbuLNK^Y~B9Gb73h~gnGHRjzbTg;t7V#-Q%Uv7&e`Dy=y{~zZW%MjFxZSqaQ*bEvJIG$BiB=RN|+XcQ6?^&*|WVlfreknVF~n5$aO8Y$mB!5HU5r!F|H4W-=lTE%8(cwm40{v+AR9kXd%iIWQWNS<+RbVP2Hv+ypFk9!TD!{esUreu6_{Q8@4WTBVBPk0nvkFEiZ)mnq0E=6@;>36az#a6dZW-aMd^U5BPXQ_9vGL7q=IHPDlVPAEJ3kkGXg%-#9-di99@U<b4VgIX%}r;es%87)Y>=k|~p(eR%7(#P~#3n77Nu^uDHFylp`cZiEYV4;$^gdV(t9~^q%-(=4@WfNUJg92>GxY&~)#pT*HXrq`V2FYI-_1pXPX%`6IO1<^9fO(-TM9~`kGv%FdP`Md2LNYAfn^Btf0?%o;tHb$aDKD~yqu19jaDOL-91#x4KA=!=fhX|C4cX*0^9;JS75@@G9>*3wEtL5Fn<>@MeGDo7Jc%Fs`=EJrVqg<x6Ni$Ef>G*h=5GJxmrAh0Zvkoq)N!^zpv!H`=Gg?Lrj=sft39>oJRfc!*J}#rhB5|kW^oY8f870ocY5C@gSGE;@X?Y#bJq$vC;abRoTF`qjT8R0b1Alldi^<Wf03KhTK7zK_o88lmFY4|Hr=MbCiHhI=85D=-1mn&dIhg{7=0z`(O1#Hev3=k$F&uODyR9jvoOzoa8jEDH|Cg-VC?BfAyj}DP}e;HsbxyP>7evmO>RS4bLIq7ivnVSHhLh_C#g@LI1iSoo##jY2w6*SZ!bPIC3H?u980u!0qP&8Ub~YF^HKBsb69Mbk64X=-PSH!)c`nxI4mub6cBENVeRJ}#kI|-FZ#M*qW6g(gtPR(z~Uf1f!SxundN=n$5FLtNnVQxU(T!D&rxWdd>)@cJ<@_8E}+_M{<d4cZ0lvy9p|S6B%tPv<)xMlEdZ@-s>gDS`M+|uQ_@be`FZ8!N3SQ+F#wqjooFI5T!{M3A<2>Vmy*g7QwoW!oF|S1(%u$salY%e5W!f~<=}qfPKKf%7<(Y&mPGupb_p`<dI7F4pwH4G^~wq2Mr^VHHqv(sh+)p;Fn-cK?AthgsClL#ypl0a&K1u^W+))4xo}iT#W5Nagb4#Z*yo(D8`Qnt7#C5+8p*nHN17BrWeB{nQFYZ(m$od1J+;!p<T$fDkA$xrj)|XvH;ym`0M?ofsgNgDAk12I%x1XbNUbu4EdV*UL>&t{zJY7|6B;BdPW&B?8RypV%F6h$AHNqH2$Bw}>aN<I(M^WP*TAFfO+@Rh#<|+Yx(2GJ(5`4LI6y*@rZht*Fn4!c7mYPjQ%cADn6nwu$1sF9BQ7*^VC(s8H2KjfnK0Mg0`YFb7sKn|78@(B3PTV_6JA^Ydr#SXC;TJFupvJ}KU2=XCxg?8agAd~GK_33DU^%sz_Cq^CmpxJLHm`%9pHW_b#m>+NEVfmFmq48?q(5_v~ESCI`!F?i1)HDKZBYZ;p6CRwJrrSV__*m)`9vz>u>;6g%@({_MoT52p_R7;Dc0~H~A`a$lZHjbf{=t;qU}O3b<3dK;!4GX{E$?j@vK-7OWn?!Wmj4z)9W{C06Yc=oAFz>c1-pUrZw9PX53CN*en(($!klHYZOMS~8IM@8Mk>w=*`EH(qm<oj!M8RtA3)K-*M1xs;ia6Uo{yHHre7jYwDd599pkhI*jcFvBrk<BjtMMiUl}aHkw%VxUfgb+%`2sQjDeGCl_)k*qDi^C1hw{Kz8dT$2TD6j0V!+gOYrF^b?vSd2mCP_w@HB?s6!`4~|&YWtl32`!Ou%B#BSC?JRXHVJp-YC<vqaal)+YY|-1UG!>AB{DQnEYq~R2ZYt_`9w_N&%*@wLeOBiMS{7jrsC-HR{8&|w>7*dJTgJz)cmU3aip_;)B}&Sy59N483hg(6wlLJQq~5G57q6kSPXB-S&vQ)_0G+bFlMYxn9<3OaPnw?z>Pck7|TA&U}xs!T7u2_s$fg-PqH~0mGc1Z<2#P%`3hrP+n939UJ7iq3!<d3;dgZnCrnV5wr7Lxj_6b_{W)zywxEp?X5ps=)_u#*ooPYqkGLzy6clt`hA=^SVszdBg})h~6JsO+hj4r(Kc1r?#ibYrQwHvPPVPS#5*O3dfDF90$cI3-Au&uV18o($BOE<|&|<y1mob=t5hnQ_w*lM-Sa76GEC6mejAD6X@o)(gYzLC87x1JoHer&lATq~GLM_LIha|AV%iqwJwww;Rbl`(58oiCY^I;|eo9P(+L9rYHQNKJ7Lt8-*3zM3D5+ds|$aq;B^fN%jq7Kbo>Mz-Of84%UE^T!TBTA0#kTmubsm6_UG9C_<U0YV_9tdfe?xtYp&Jab#^L*OA{_OMqfmb_!Gu7FL)i19A30lp*0><hJ6lEvnu2@i=9<?Rw;G@!Q3rgK3xYe~z?|!tY&D8*FlUY0$Hn%_VXoDnvnFMKbVXcyt?L8gk;(O>a5J-$aa+RLw*~7eD!o%vp6^?oo!v(NmsoL;$YJRA^W+QxL`(5d1_myfBh-8_ZB;*q(fMK7rPAiD<Y!5Vy@2`id2qQ^<@sDSr8D$5TFvrUAW!t2}$tTGGZ=r@b)d1O+$(h%V#|@N(KWR#JWclZ!c0zBSj3LV%T9WzNaN@b?A~&@rZO9|efUyi(edIhX3B&)p2pcG^IE(j-i<~?);erhx6xRwJLZG_~;M3wfez)<Ps=W-KpXBMha`)n;5(SBUZL?d@nM|isx3BQUrYZp!oT-qad{hjBchXHB@8cpBLYyM*`E}?9557aTxuRh6l$vR+u#QD0$x1LP*h`vmN0zls5dbocd9{Z$Yc6UkAPjPK&<Lg`&=h`<c6f@H`W6Yo-(6BcXbVVmoXBvn9P_!xmOoZga4ykEVwF?&wi{p#uxnX7Kp{onHxi>qU^vv-smf)>PI!I%Tbc3j;Y4!o-=($Ur)%rujcG#zTI=jZr{Uv?ZV(9wOhN)u?2(e+qwd6%lyDB01NnSCs+>T3Y&!B&fN860x==7Jg;(8o;>=nD-N42}knn~&e^c$8Z#l1~<z2PPBDyzHlTz^t|3_X(ZdQ?!cmSBJ)~;!}G!;LXc_H8q9)8F&Y|+XqE|C;>cK6fEf%T+k5|cBj`N3wM0<X>;5lrqqM7!OHnYATsp)scf)?lA5%u?VF;^uIDSyh9z_^xke`0vX1Dr>Vc0LZ&#XK{B@R+-qC+Hyqvk7h@vVeEvj1kVAw4B1F`h}SXowdSiQKXJzFP=h(3Vr$&Qj}r}u+V^|El-cC5=k~k0&U2TjZBT=Nd2WkhBXBFhRU&iKpU6PR-N>M~0mHi$jUmKRX&dSssnRHNDfMCmx)srkPSTr-DP@p453<vbT6R+86#c(yZKanz#1EGXo9bcqz4R6$7c9eyo<k6`yM~_!FC&K<^r?IM{k&Y?@^@z{B1>2=y^FnCoJXx0JhHzikp%76Q5Ft#!e+)374hIo;f>$Wk(On!sWd7K;9eB_9*bsaLiTPj+HaH?B52`ivdn^gY4VTyM~yo^EkkJJL@n5?`4*8<EWn;yxAG=K>tSqI|7b_)d(K7@cK*ZuE2Rycy|9;HGCd$89(v*DJ=(8zWu}cxXEJx-Is@8S2;D9A%<BMBatRb&t246LX&>j(gJYy%V?7j*w1cUCfVb)MR@G(|d><Fqso>j-%vXd@*5sr-g)9jGPTCK`_7v;nrVdx7Af+fZe6*Fj)iVh-JLAe!Nm`udn!QO6rHO4vY3;S1zf2{1TzWX)t%y*l=G>tE>a|E#s}LjI(2#$m3RkDya#7}+e{H&bH6t;?e|?lr`j2@Jhi$(ePvDpL7gzIJ03KD*^MH`ji8N$MM<$@a#S2JY$KIQ-tXq-qT2}0b`KESnKSR*cMDOis=j>T1Cmaq<P-ZrBH}u1`Q}2c(4?>gV3fm?Sgha2TDGjnB-HFjIRiMZzYTIi((j|6<q*mE*ImQsiBwc)_6;?U?rt)8*r~Ei};Mqv%e}`!r!aq!WAU?(4wxg%g-%7}%$W99zcyMR9)L_Gt$`(xp4ZjOb(4puKt<V@?Eoak&Fn^PfJ%fDN7QQKla93f)NsQYZyA7OW%O#NBhKlqVOD)t;xI@9`fXa?&lUWswI~qR~x$lY7#_!+qPN7ewmQDV)O!fs*ui(H!fwiy8n-#bxRk|9@G_UTtR=_3YBBzZlUr7z)hBT0IH#)cg2K&@yA~+;b=iazb_$fkq0LefI!quA3+jDpVs(wb?P{ck3kyZq=DWExE@%eRo9@ZjO#1|Z4$7R8XQ_B*#ZU&bWq}Un7Cg0r1&QkHS#OwC``LiRK2V1<mj|R3|rgszgO&3ia!zEp};B6O&8O`SkOX8Ag$-_8k#X}n3a(LOumA*7{;9QVDlqKfyY0`m2q)H}vk1di^ZJdxO)@`iRY?sZ`;igq#PPSt*A&j*fzS<A-{tHXcn`22C7`)QTRp61-`-F;$8^a<VymQ_hpCB0(!@b6viPWYTm421dkG1qNSll_V=X&IlDbnF7M09ukYO0z1m)mO`G?#Qzdc3?kM5R@<&`}!jYhBV7FW1M-osDoo{TQf%;{3mch7IH`d-VRY$&V8~*l6R{SjGfNy$UKCqtd7wVTR_TsP(p{d>Pi#{YR!1kcGIj$xa5~msDY~ymp}kD%??Vn{j%`eViciIHsy8LAsR<ZHco_Q=xT@;f^+yu|8qTg(q0%5+df8kVo=~p3tn)(o3MFWKWw^Wm_(26td<Sn-L)~con}MxB!+2xPa0gi#7POo_C~DNNJ+fAyfYzLF>Hz(?2C=WBPl1n<KH+F?c~<hHpkstev6JR_cq#n5l;7PJvultFcsXh@k-WxZHydlaVaiW4k*}B9rkj$U!iG>)d6bTeDr0#%VeIc|S`~v#IK!f63IIPZv0&FE2z;G<Q{R01Y^{C~|F~HG$sM*l*WdG=^fW?CA1g8nD`kQf)1YYwV+NB?-iL(lMi@Rfn5J{laZo`K+g-RnEXr$-M0DHt{EaEAl!jQU@ZL*V=ROWam+BAMy$&KC2-**Ko{3Y^04d9>`21)kHBpyvfK;Hqn704-$bwD`P2LTSiGZ<+#6Khj5wLO<K6fgBzLX&jS^MS+{#LqYC}hjIv7Sp`v|6cdh$J9s>oSvuX4hSY57A3)%ypACx!s#;2WWOVt2242{HAo$JWjcn#`$LdRa7>JXXFBDzy|^fhKD(c&RSXC>NlEQwtC@P-SZzr&AL-6>`cnw(D41a-f>p}^jgcuYwM{Ffu+xDyK&Z*W<0Wk?Th1FTjM>ozN)&HgCFYfmbc1eH@Qb!vBM_xGzw8=rmNXmh51yPX=<)E%m}htfBXUk4*V)tMi7u3NJqBVzc14wUUPYh4})rWL;HT%FX{FBI=u0v`?ql_s59w7Mv;fXsIbl?;NIt92`aOg@HJMNzddFBx3b%$ng+jbx?z`I&4;Fs}b$lj*hIi0lZ^tX;|c<4ka@UD7{((dI{xQ&XJ(Y761}<!7V&Vjx$=(L1WZU@XQdI>T~$^f?#T3)C)T-fpZ8dd7!7*ZcR++BQIOhkImkmV%(S21&6nZ9S@(g%^_2Ubjqia``SGst947J{3>IHa?Lf3h9NG;>Oq3<-hw~M}Dn7%1UCCXMgr+$aPD85$zw(xV_2;o@!4u<~iJ}Toby+c8o(W^}X{CSHLmD*8WkCQucwO1@Z$#o<;j!21E3oNw|o>M<g*WdShnj=uH*f15fWle+YWe<k(T&Hz!18P%&puM(bV%;~w+W%mQY#Lc9VSI8M^ojMeN&)`GU7#`pxsvynrnk^k9{!<OkIqi6u&+J#?@bpunsq#3#&wSFrKfZs2}!JAp50F=-qnrP3hCPus3haT~Qm470&Q<`#b>Xm(?9$Ms<1%{TRJ>!AQVfxs(;780g7Ts-Eay~EkaDe+x|B}M2>s^mY6O};f(jAg&<ZYN|A-3#=$%_q2peG2o8<pG8m*?$hnlZQe<Z2EB@b5`&$1ry}kiUjNtH&6dI<#LppLlKNufwVKTer02%381flLE<p7_(n~mVzLVt0;oB3ZHwFw}rD>ZB|Nt(nQ|}KaJ5@VaBAA5xW&-gG@N`v&%z7H~#+yT3C35`LM|(K`R&e;xz~@xC{;sGv<9{tIySRDQnA%moBgq!@AKcFf@v7<Warb=HO1I5yjuOk~OU>;Y1XFm+y9g6*<!mhSbJ}5x>Z8Kp}pl!xq`ew)uzeu$O8Zp4(7UIz$Z%55K7K=Ti`gAKDL<U22%b@1KsX1alPlOrq|t3ro!$nzezJZvp|`GD2pCE6AA2yQ{eZUZ5vy-Yha-d-^@{2;M)&1as6{ufX^fa)8}T0SI3vA~BJkT{5Bf;mru%Wo!+E=cq;b>>5&7AkUH)m88p<3q=R9B{Rjf9H<5h!)+4*PsV`XqhNu%U4w;TUFr1XTLuOIhweH1b(mmU5xn*TPg3NOjE<}dxyV*h?pkE2D+{*@{pHD|Wen@V2?i~7TDXo{-;cOPR4AwwYuiSpf5^Ol(LEIrzTc4@G|?RbMbJuR!Ze0Ino9VO+8WvgfH8%`6CYv_Q-kWJz(YyDAFhF1flrq1E>`eoP={P}+g!2kCLX&219OuR*>-$ao@jl(`^(hXl*O@YiBeQIEhky-3`YqG`+pIC!@2TfxzoFvWd(QY9(3R$5w60C!4p*g5R`jWRrWy^2h&?uP;bmu3=aSTYPNEA1~^%oYIoicy-^l9iMMj>ErjWVoH9@?S)fM)Cd`D(KTzIS0wHk(e%Yqgxe<ni7as^sVO<~1smzabNxSkJcOGa2k-o6w<mSE?NE36o&fu9a-d>G$MGXR6PR>54oMw)(Itq6GjO=MLe(uJUeLkW59tNa_xYF<0LkY05;$WXiPE}~-M~1pron}hsd|13Xo1f%fYsQ$=2)qv!F<Q_ifbDhf==BkubHQL-U8e)npE`cunY>E^R$@w6-T<ZSY+ikWpm#saNy0yZVw~zxe|q45lSpN$&7oxt<FAJJT-)Nti@e#T!2I<V6FY1PD{5veW75(Z1PCLSpf+<;03DFE;iK7Z!b7IGRNJA!kbJ_q3KHc7h`fw32L0LNdoqZ*SyKHx(A37EI-!W0Uwy1jw46?KHbD0#gt)G41uLBLSK5s}z}mK4mU6pMHf$Sif$4(@w}j?CuXI=t;ZFRApQG?<c<~%rPW9bfiJ}!=km+dfnnsZ&)glM1|4dO8=KH=XGrroR-h7reEN>ea>E%15@r6}`{*>j4J&i!M+$rvW1=1d_F?|S}L0WI*wQ0S;0|d%R^O2P3is|oq0j!BrqbSG9@4g);M(OuR6Z3~Jk+zkZ#XsCJ=>nknN5i`#heEzD5lJM#5Nsbe<u$gu5j>FmZL=L1rilZh`s={U;Oc55UCP2}l9T7I$l0?rT&Zg{eh?_=RdY-Cfd|yi$3?#5aGP?KK>*-5r06yk%TR3Mue@gmhU|wo=R3Qtp?@bEP%p{gUmEAhbyF@y%(K0RPK<9$aw(&MUf9+H^f!E{bD&?J087A9P{nm%ltpQzef*Ce`D7FA%c(w7`K8!UHI`vt{@K66(Je*2ea@m?u3z;XJ?A1<T^exIm_`|6z)lVJin6$jry+$xz3NgOTdprBlHko%yzN|PIcq|lT``Pk@F<EzsLmD8MRuCuq7SF{P<gvI)hJ%1#OkD=V>8(5?<fMitZES7gf(rZ%BMPm4f*gvYk2JZLQ5_#h2x*^nan9l2=Y0Jpx<%IK!DX{2Z#;T6A%A;cpM}e91y4SV%A>#y)4pCK7t1r#`Spuygk__hVYR^nAyPxTARWJn^!SOVa@vrD){KMAfEbSXg!eH)DA(Q1HrT=rn_t3m<Z?&+0tJ9%PFC}VoDh$l{;gPHBSN1YL;5!fuP|x1}v0a94O(K0Owp+vV1g72$E`L7q2<~7mT7fuAGLKDj|Suzv`~`dpQIcAS{T~`nF)%!8;sEac5bxg>i2832KGJkIKvG=^R)Z{kSOM=HTSM3%2WC<RJdA2rw`7#p`Thk>X_`&@b<0xD}AE8m`+a9m}B8w^4hbL!a{o;Y;}g<xH|CWl_F|r=dC^&A~%Auh|ziFi{Z9#O#P8UA-!!_}GbUNMsSIDLw7|Jev3v;FVtv0$fvn`{?=CTj63+{7F%9jB&iD1)zWMFa4Sgw#+uea+kkVNFX_*B@u~N=`1vQG43SK3J1zwf(lQDB!Q25!T|=t@Hl3-t1VkH(Cm{FF2Uy<ByG-BPlp{i=#y1DHq(VVjC}E)+;2Mtw`}FL4>v9mKC)4lb@tUE#rlQPt><8?wAJ{YS*~R?tT+-WU!E)A$pP+Y@n8GHV=(uNv#NXI?N9O`uP$3S_KVWSrnwEnqK?el2^MKZ4|NU?jY{5W-n)|m9t)`kT5;MmR~S*dJz@gl&#tuKQZnzVGTSvRSaJ!71F^bM-cxgf_u+coC}LDKGCHB%B}E6FP17~brhC6IHhWxc&}{CU34i8UVNt;YJ|Fpn{@dc!r)j~0Ez+&ZZ@x+Ppf`t!Pfi%1xOf}Pg|;An^g`;kpX0$t17O(l*I>1Ax4B{B8r8;!1Eo;DBe*%kl-UxI<pqS`u=0Fk)%qDT<yCt4OI+dhxl91Sf1cKZ%b4;yk^H`uxEay&_8l>kcG?CqJRbHrit+g!OA9#l%D1;|SQvyFM1l}tH~o(LI3K~sG|wkl)*87*`!+yV?#HCsih^G<Jlt>&g_gU+DCvw?{tziV8g)24Mem$6_*H<3gTWteOBIgEd473|cU_T8qc=QTgd@yy+gV%H2oBcs_7R^IUst~#*c6@oNrjN{owesx3Vdjh0s9mp8bCl2w_|o1qTg(QUQsFG$>bVIYw;H{Oy79gfBo=T>DV>>y+|ED7KEIF9enMjsNJ?KJH4IJl(}ylcM(oq7DbTZNC(qBx+n|I@5}LHe)EQ^&czWS3$ut+L?8%kPL0IF%h1gMC+{V$6EcHuog+#`4Y3xavoz2Z#)<x5jtldxCLt?YJwRvTWcdd_d3ko1t`(VCn4DalDt5fv#^0XVR}^DMwXgsV1^(yI8mVh$c`a1!)3?1}nD$s{rIwJ=e&aHYC9yb@V1UFI9V!6o$NQ0|%00i0l+h<&SIKiJ6<By|ug-m>Y5jjZos%Lf=XqP<rh*+lX$U!8NksqZkEOln5bdyfb1a52fQ~%=o|3e7D54Zl&K>C-3wuyT1kCe&t!gq07<XVKWKDv)*`U=gQL`^y>PUyr$MYtXRP6-RqMmADc6pNF`%_f9V0+lcN{ekR$_DB@c&CKF?R9=eo8z3TL}<<AejDU>BV%hfdEM}xyHwDLW~;bl$oURJegEqQg)F@(0Ce#w1x!cSE^87PFM&EVxc2z;bqPzLdftT(aRFz+NMcSp4th>|2FE-dq%5o3-m!zUB!D*>ZhQHRbWF!2zr>fdgxL~LauZR1Swgh1Y>l!=L?uCcY}*rqWuJ4VZOJS3hW|Jh{QB8{uVaka8cz%YYEuWT#dJb2Fc8HOZ>c^qtktu47|$>GL`JoJos1*AjZQ(s*87FZckih|PRHzUy>&iA{$ka5X|}*gslK;;+YYe>(mOd2JyWh@jEeDZmY5_%pWiWPT@vvG4y#oZoojCi3Sm5jubZ-GRO#*D<Seecn{jnFtG7BH-?tj-m1P9BZG-*V0go~%=tNW60Zn=p1-U+6*hlNjTuPxR9ML2en}ICBTk_w`TZ@~L;ZKj(>zI)SLSSV4ZAw}6bnjbuqy^wufPsHB=wK5=@w1U-TiMBxjVb{zKGX~ZZ*(2_q(1L0X=7(D?3_QR3>#9kry>5CnHUCpfjKx$bRuNqv9)4>TH+2%vS1MSReoG+=i3YF8}h=X)#^XB@IZMPb?7+C$seYczPJ>yo(Rrj^@lk_lCO1+KGWEE#M(Lu|8Ynxg7Sz0)GOud<ow4BE^Ey%H~NSl#{A*U{2*nEQ|x0SLZ^;8VOd|Ii4`s95IujePW=FK9W1r2>@28#N=k3Jx>Ycgv((dwEO)}d1~A+fB(3<3YPcs5zSyeg#FR1OmIZqGc^loA&XoFQIYuOFJf6mdW*#Ag%#lN>=NZYr=%YdVaMZDdbxx$BoEU^}M+!NJwEsl%adEXG@cswW*G&tk<HgJvAKAL+9p~%O;kF2T8i%Ji0<%)~6Zz76?ao)UQ9=UJJJ;2S-YUw9tK(N@kYAMcT;x^v1bKB;wGJ`L**-lIytBR+I*&!JN)!pmdqr`n8CzfDkS5fRhH665p40iWQ9AO|i(l2RtTo4WGM%9Hwda(SS0*pn_6k)whMcV{6ZfcLfPLcsZdL1;6Cn2>`pXPgVu#4I%Svsl*UxY9yM)APB_J~!Z=f70!J~PLGeVzoFSj^O&?ISIWx^V=2e^zr)q&Emy6Epy<YiofZ?S-0?*`4a$Y~GN!qT;h&~}##?<KK$-I2KZ2LVbTt+QO)166<wXNK2UY5M0;ik_7N&mf|mqK#aS(ok+@Q}5eH4wu4}7WBi8gucH}s{jZbbC<~WVO7Y`&pR|(Vr0^r6pB7SE%qiv^pH;_;5q2KLP3qr%_uDKrl)6X>hh^a_8WJ!V&0Y6BLJzpD$e1qC_$r9?O?x~JPB8WZTxcwkmh<>cxCt>1*F=uf|mlJTbNwZ>CHfjvB}s^9my)e?6TyHwlSr)OaFfvX;=VIXZaDFF{}@~=;`m0F%DAOx_Vd6?B0Tzd`Oa`+iHte_EKptG$yRg%ZSg4z!5Pdps^yt0L69NI9m7bApbjqaVd^T$vD0D+gO?w0knr$qa9mtO)BD*RL0UBU`C~UJmowYI-F$v>sK>~@ykhuB>Q|F^j1trmaBRrENt;^_oZv~0?&gLXDf|cZZ8ch-MLvRV1Qt<mjtK{%qqD3MOxk-J&IVZ@D0PPVmWNcB*9j$%k~S4;}JTI;+uvM1B4n+ch|TARR-Eu8kt0nGZAs3(NSsBDWiI;!YumX!UreT(fhe&vM&sSdN(vM3!3<0wBdA*Nf${9ul$~9s&G<cTIC%Fyj(=is`h&bJl#LJGmQ|=l?`OQ{B?eA!fh}5skql31P5)$W!%MibMtjJw>Hm-cy*9UX9Xex>`>_TwoVSjm}2WJaw>0YPr%q?_r~JNq?p951#L?A!pj{NTG#u}Z%=;qrsO2e5!IAP9$tu`h~tbgryaZI8Q)rzWa{USWV@Z9X~@*?Yzm(S*<*9;YifG%>Vb~M6?n0AQCZh9G`UyP=qc|<M}KJQ!Uu)p?3t?)D=({4_Zt1m5CKZEF6N=ZH!sL>&GVA$-PmEf_wtu3+N>d3o`8Pm$1Ty}H1TIBz+Ha|!CP8)y@_!>M)@BiR*B+)D86WkNFXU`x|(9B_gEf#`^uraI9=Rw@J@D^A3)L&*U~kyt{bY_iqkEKQ|p0*Q&XViEo@g{0XymVU&KiOD`5l}?qc|SNqiq!#(fH(`j=yh1243arHf$!5E+Kq{2jx#_uilw&OMcpYcfmjBSb79mtBkG0Pdo{X1QNJZRPk=0#*n7c>Gxz5o04bH;`X2p@naUb2TlIhwWocRH!b{@hsD(rKXr5SM&zmGd8-T$d`tF42z|jGIF&cfnm`00aXT@Q<sIYlzs5oz?_aM{_pqX?j)dfhPl%%CPVlx121v7&Ae%ueGQV);y1U_IGOzABv=ua8$9g_0*UC;E~p69ExkVn9E4BRSr@ATqjELJE;~7g-(uz`W-x3C@KCmcnqt9WC`|+8Qyi12nbhcvwBIV8LzN?6qHIRkY5lL&JB`W_!%eM+`PBA?-q0tlRQhhO)LUwB{$zu6#)h77R&W*w9wW@5yIha!<*_wr8|51v_YQ!F2Xb@S*5pqPy5l^TD%=AOI%b{Vo~~b%Ixap=VK7bU7>t}<yCCNfW2#+t^AQL;lJkenR=4~W_mP4>Ni|6GUkpOYiW2b1H7)NKI+DHx&biC=Myjlc7P6!3TX-&;hN4tLuaiWm(vVng%<qK_l6W}a4#xg^VFF$sw&Jt#wl>-*k_Er<lhX}v+7m7uC90-J?0Ms=(7%;*{Vm%V;}-<Z!=!Thn7+Sg1MAiMU5J9#VIgf|$H|E*8s8q<z5tME(<lN$<@7gB!%eO+NgLN2qnzNTEkUDee#mxI=WMTRki;zD_{A`axr@F)1vouHkImyIczHgvkMo<^D+yv+|C(B$<K~OK`xHuC9E4Z&0UmB2)1Y<|usBRRa*CooYa1G>XB#n2M(*Ge@;@A;4#y<h>dD^sTe7SlOLIbzgp0fG=`3sthZ?}e(AYH72=aatk<+?9^pAqjYnI@;IEnw;xSx9M$4YUGjR^7`oG;-zdK?>newBlTvq_HL=56zTk$BY8N`mcQB9KJ5HraaB)VT|7UD^@HXu_ks-zW#k#}ncT*)Ee>F+R3Tk)U_NDnk}@{g?2!->jsR8plWzZExs;Gsw4wJb<itQdQcN+nIBt$K~sT9sv;t#_n#(bhx0ChF~tlFia4Q4Y31QX!14-D~PTvT(J~iyERK}v<j8XAYJplET931?*g(Fj0kN>o8JWp5BCXGbf;;qsi0~<sY~yX4wx6<M>_G`T!9z1I(y9bXk3V`zS*Te|FoF?#$WhPZwr@8mULF&SG}t*0y?qKg-<zc;f?FWKAF=}g!Kt3Z|u$W5y<K=?qs$ZGyq1e5Z0fbakz;oW5-}ty^?rm5)UcVIetmLP?Lp4pYpjTf0B1i4foDKs5&llN4S9}YndC}+H>&NduJwtS<eyL&f1Y=EP^scfWhX!cdS^P6|;*GeD*cuM#9j>VLqcy!an4QPSLK_a<zI=<<K_-RlP}Id0rB6*z{9z+MCm^6uZ{()#>y0Yuz2NHC=*&ArBu!ai8;uA1Cki?8LcRn2t~suYtO2c!<Yew5<c0w-;f?>@7LmWt{lkZv0BYNc@URkpEp$mFp$ePmub8D$Jv%y41z!iL@Smg+hDD<#pCn?@+5<g#(<#qJHY9yJd_*%5h3yxcH<BEbYbinJw#SkfTZESbLug|1!~?QLlV?=TW6u>X0_{Wnk0;YI+q2he|Rgug)3rJq>NAFe@}Lhiit{n;|iI<Oj|nueMYoF~gL?m}>mI@e@;mftmn$7?<O^x2kgYFPB>jsxrBBXd<?iPNy=7w5_iuGK82nEf(4=U?We~ELJtw50wD>z*=ZeL#x8Ncb!t|=F68|Tw=_iNAH=F$UCD=>uYQS*x0agS83!ogX<EP3d6(v3AV7c;T@$R`5F<m!|!V#*@;7>rQV=DV32#$S8Gq$$z`OP1j=2^;AA8BU!^&anHg+>XD!gF0ZuIRWiNpVc}D#jM}FeRrix9F-UT0hxaE9Bce#P2PKOzH_uB<#^)Kj!D1J60K;O=wF9~WW0T&|ss-b3Q#F<7AZ~_kNs^V%&zoK#8SwI*Qw^b<fub#BS#}O24Zy?PXvk^YEF=l}R2GEYaN53jzHFN>)N%A&WF&G@5jV4|$PoOoK+<=Fdc;zIGLIsB8b4zf3*(e9=y*bFUH)nJR7-n}Krf%%keCtiU)k-a7#Iv^Q@*)6JSpVX2UH7qQz++jU;^4xulHHn4H}^_7!TOPILU&`|QS!Y@$KDc=LTx~8hk*5_Fn{;UM!9@-@Uw28H#xzu<UYx-b$9Tel^O``I^kSW_i?7%tm41xF%rzRLs*sh@Fbb42PPgX(X4pR+CL#&ZOdOs^xtRkMM?h;n2^*C&56_BO(^>4>wWpTbWye%5jineDa(*Nop**p<)&P$84~$dzlZ088%bUm5g_inh)z9@n}kN>N<g4Dzy~8wcA8A!@4lPt@2#dPDhu2}6Tm=&`@1IMc-pq5LjvkN<O2>Wg2y!2!1@v{7cArd1tHmd{iY#ep1G1V_CPoZ1MJWLHBCD%;Qv|%WfXepB5FK)Q}T+e!WYlNXc!QcKeiLp<3O?K9lIc*cQi}~=A>nVoEdg00NS?um85*jO-H4e=Go`b-mUOvZU|+RCS&9rY%1wXFr%ub2o8on!z8fD*5OpRmQ>+&r0<7=WjJx9+mcfZQ+vQqe1D-~c1xd2Xr<1Z;p7JV;zKLADQ+0fBo~q>B#>0bcJVEqVu^%F-~FxYG<`DCtN6jzS`m`BkRMJO)TomM56GdhoOaVxgp4ulf7OUx9o_}`sd`q&sJn!B--yznIODHu;$u|x?z^<L0V@S_xQ_#_C~L2$om^J8L;#kb9Bei{iNB}L3L+&!fwYG<0`|3A`s(w{&B1Dz*Mb3nmY{SccrdwY1O~n<s%B~@KQ`_Za85pY9vk|gofB^@y6l0j!cIe&&sp-Jlq7vKD3PkL0`ByI2$*1JUAkskEOoM2eC|TO{;GBZ0c<3|I00Ew>D#>fMK7_J14!^jgEN85F|x2;M|ejRh&Rood8=<td!lc|*~(Sm->JH<@pU_`0E+x51Fssm_imf(7lQA^X-ogvFSgGvrR8B2_}?uH<XP(%c8)tFDVxqsAy#5P_0d%g(6U%nv8M80MM`uZ+MwPk*3gwIQ?qM??RYlh=zvvYqatayUsw?h%vd!A`tzr}maq-74>0qiE+B>(txe*i6@`xSy<BSC*f-m6x(?8d=c5Hq$r=|?numa6RB}*&2k?>o2nM~dq3}FN9}oKl7?OwY^AIyJz799#k!_nH3etr@<{dh7VG-MB+z@A%RE9soydKm?v&-wq`=O{_B5hgYvmX4G2=#Ma$llQ*6H~|i>s(8kwxU^Bh1wRbxz9I;1<K}FJaN|aAj!WR)KE6+qDG(h(M{cP#4<&Qk3CVNQqsJ9yOeU=o6HfXOhDoXQ-6TKfG<SK-A`5O)q)u<9ek&&XRW!&uO98|986M*nQ2(6%iUSM6!HJKTd^~s!58P2TEC!Mg)r1SiO^cf&}Or%+f=&z;y)>}sVclzPX=RuNmJmfr|w>ixSOBST^J);lqvezdfj<mxQWGhz{pSz+zB#3)Y9Y+?FzBg#Xp_f9A}ARzFXyDPk?sb(7yI!BN>P9x)dmA6tI}T8LzOJCi_W#e6r~8mCoYL1i1UiVU@G+`ejo+bJ1606W?#dNlp=(W^iCJowp#BbUj)*QVQk!+4eZa+oJNL-5mOCm7oTM2>sm%SE%v_TN^@FR#rZJ0{cV8$=5;SQmLk|Ys&rt4zSyDlIr3diAk%b9wSmG=&SP6{Fa9}gDUy1Ip<=E3E(7jNU%=@QRP{4twbKEV$8wckeac0^5<4^27#K6`=V14yzy>E>~kW9|2qjKEaKMbL#{K{{AJk=zv=5<{BLQj+9kwP3`7`l(;`R2p3F>4tkPA&hQsI6MorRtsOwS+QH@o=S5Bz0IAtAAQPY$rbtz<luATk)S23eJEHG*!$yK4&&a<ckRzGLk;c-(h+<KE=VjT?s>OLPz^7|OQss=de#x1(VL&&Jc$05!oF2rT5v8W;1!E3%%z^lMMT)be&z)h4YP5})ZjE8^ks4t|X;qJ{FGj?`-%CM_0Z~#54jG%v@a{=9~^QrpJF=6E)Rq`N6Tm^k!&oyVY#2#1P5JYQy+7*{3l(4+@J)7g@Q3e;=6FR$orZ0O*Q*9)Wg9qN1J>!C&&^bB?dQZ_Zz)rLw>f}yym0pMZKxY;M%tsJJBSnigHn3{PH`F{-><<>FQuOoQkkL*Z0D^mL%zni+NEf@Y=!^o`(OSKeM_)$B7XJc>3pD?oguk3Z!F+Uw4{*^$7(EiVm__0|-9G5&ikhf=Ig_1vvX)9rhbT6>k@Mx@>ph{R4bss<y?<)+wZ?Zr2A1eWnf`I(X!J4B+i<K(Uqjjp39S6VnZK!iAh>xd<W$RUPYGG4C%GotOXL01#$^Sn=J5I9oyF(Hk{mrQPPm5e$gfT^akmIucA!(MoIxJLDSn4D%ok(4UH@47LC@oXc}8rw*$RqYLxTzn@I3DaHipq*X`aDi>+uv0^~mt%3_S7P`Q`G6Z#<hj7ad#(DGq5Z<gOvY(jS;}wHYaqFdTz8p<I4;k5kk1&gXn*v9YMC+kSExL7xi)7PHk|L3!_Kh{-g^ZqT5`hipZVeby>Kd(`AJ-+G^Bpl~6Et<=mhvU5v~sz;Rk$%;ZWVH>_|A2j@xTd_4BnH&pZ1YDs{TUcit$}hO$?d3kze;D#Do!-lJd=emqXh`6Sl`xXh`A5_=CzCYr>?dfRDL@z0q2S@Yf|Qt^f2Oa6L3!Uaj5w_kR0a?2``4cTlE8R)R}~^#3p!M$Ro0iGLKt_6Vz>OCM7}K<;R#I3P47<Y0LEV!5-KqjeAmjbl?YZjxj(vk8&$b(vupOuKxxQKKY=P&ayz?{pca1;;)Tl}5X1p~NFMi~?;0Rz0?`BQ^mu+V8JDd2>S5@5)(+bz*+ZxizkYqetazXPSBm+v@QeSuRAUq8_#}qR0j7rv&(fS|2xn?;P#NsVY+}vx^)2|8E$4}F7j>&9sn`2h+~c!lF~O#kOjkZD{t3!<6o|1zMOeI&2W*z#Fl(wN3?LT*Tj=(&w)DEkmrk~SNyaF0<n|ZAXlh*k5=RV~+FP;BX!_wELgt0^gbdh6=%Qrnm3|;j<Hq1Tpm-i=+)m~sKkny8d!gO1(N^u(F}u`}rFW(QTYM0EGy_TrR3FS6SbdpInVnZr*)spPpuCUbZz=AdX;0N)TER>9JTL341PfXK_qVC9f_{x*bf_e~1+M(s+o9-rzG#Rc0(!?TlSxU78BXree!9o!GM+SB#C|$;vZWT;;3?gZ{?BST<+^fRM$2^=j}dNplwK9CU>U?i$=vO0q!`wi(2zm|p(_oWu_nBIr9&l&vYDo!Zn(Mi2~hc_X}eOKH_Uc!gsI8{{@m0ux&0@`+BdRY_NQimCqCr0t#GuGb*G8}QEBq`GCNx*-^w<Vgqm!&?qBhSyhVfYSm`Ki7{-p`BxMdxh4#ET+;M{!b@f9%cc$gNJ9X<#6<(Rptu9^~fuBr3my}%n5F&2RY4vIQq9u^invn9@gf%%RZi2!f(eA2av==Q&0SXHo5AHf$&B$W4#@LAWR}SSw;{TuUwR+YHeNI+8GSO{Ow^3VL8SE0H{<}fub;I-6EE}M9i9V9{Bg7XE>Hl8T#PBR926+#o*jmY6MWz1GvbSyz1$Y73Rw?NhoQUC`a&ag-76J1n0usMx?qwbWyyjiW#T&D-Tf6K0kJ?<cCi2k0jG=QUP5b9d<SQl{prspW$imj*pP~Adt0ny>A2yQ<E0-`xEadenBykxW#O&W%=Pj7y$S6W4S#L#irew1XJdDYpIJv%Fyc>Zk#V3fhDkaXx^{emyWTfsX{!{Oyf*)p=ebkyzwLBJkj@gjt>OGC;wgCyp?<tz-2P7+`BP2uUN{J#4FGDZ{9O4f;qusfCtG+}44vuHHZ4y{d;or<=Cx$eo5+7m3WhyPCP(A>QV;B=R-LXElI4a|g;>`{H*TO)~Jc@ZetQ<Pbqu5PD0e?M<UQv^1-<Br$S0-~Oo0w_x`EoU6Fudh(>}sP?POcf4Jnzc>=FY!)wD_pfRSg#a3V8be$&lo{o9n5n{k9SBc>ZM$+E8dhpBjZ;_E%eI=N#^vnV4Gq035pV{)s@t&x3|KvJAWtEgd%OGy@1*aE7KxX#Vx8@nLH;a*Avbfq}<quMqn~Zgcj+FLjaRN}zZ&AG8pT^jO_Y4!JmALPZLqy`+E0CsQ9-*4+0_KhwkIqHZ0-q0!&iB-_n9EM>w1%fY=N0+-oHu0B(=>C+n-&CQNo5FO{qWMwtp3YqgO#k<0&k__8#lGjBn$&A~KZ@L!)<<3%Yi!HiH@8uRfSR<|P#jf7c<<Yhu1W*9{B@);9M}GX%awu8FuKjNHpKSDauwZZRF{b43#_cz7ja%sq4|v$m>RO<*`-ai>=6t^ZrTxhs##h(+(pHPE>sPTw-XC!caA0a`P)xuB!b>?KSM*nFtQnErvvBB~jt$}fZnS^Fg|I4tclb64Y@DCe6;NgPG%+)h`)9TP#o*rpD3P(Qs^5OtA-m)X=-RVY(u(Zis{LU*lfy!L)~fK%Iiau@g3E&@sXLR7OdF<1bfL4zf-8(Gv|l)VV`!B<`R=G=_-8=38T?T(6%7K_22$%1*-Usj5{Mu+I0l+YK~7|iu@4Ews`-oeC835wFt)-On@akWg^Df})JE&m%e2OfdwPzT$|}~J0p&Y9TBQ-}jGQn0r^)Z_(4sco7)cMTP1`iShCn#;Q(Q;Q7n@kR0k58B*F};anwRm;V0?*WW>+<t&t9whj!2n1AB18%r(iXJBT)O8ZEuDmBC3^v4X*@r_CR2aShAd1uU+H5XkMGO#y%tb$-M#ZG~hi}M3~uswGpKi`$y4#M~s1*OvJ##otQe8J0KqHSja|Mlh`(Rct|^bgOfNjCBEsAf;Kk@;rBdw;y0j5x*fS>FD^Rqd3nmvx|PbZEpD;FtPiO_=x2;sM?=ze*V5?v1-*!=NC#-`!6-B0T+OkJ=TkrLIIF!qi@^-2Pc>~Sk$!kI66%F|7IsfxRRXRn?Z@Y(MLwYBSGn)kv|d>O3}VvQTdJ8`Q#f~$DGV<ej<dnTql9ZypR@?rPtRQ0=yNq?R1g})Nl}g(A-5Yu<1H<{;(4Wv$u(DNWYXvHk`&y6M=(#kO2HaK|AskHLI=4dE0_y=1OV0=8?}oL)^D?$(8s&o2pg>|N?;TTF$v?gWmRkZcJ;7xsW6$*4*~h$dCz=NhB5$7cAcgJV3Rqf^uY_M+B|)3wL%qSH^-0T!cuMDJN77WrfGT9bXc64_ieb*_oa|WAz|)+kdWT{^0q6+H7?XkI>7W~GYzK;<g_izRME>-VitOC6Z8H3AWA$Yq3a_F3B77qmG_}>sIJu@QUjQ{QmNEOEYw$>zh9aUwq=O&qD>()9{VG2WkAc7XLHl7^&x;=@QL?Wk8VA7mM(JdFqB=*&_K=Dd(egXH+UlQHarCE3Qzky7-@=eBrje{y*QQa9|7g^@5o-Cy#@3NvAIy(6tz#$sM9Z!)VWJ9S#^PbgA*Z<Dkgw~kwk)eOS1cO6Ij9<L2_p&An|>^7wiFBw>ZgO0kH)vjH{?O##uYnoL1OLcVe;S;cPs&G}^IH!We`uO;!}_XTlatiI*1>Xy~u;W*-Q5LO=O!T}TgxpvyBSu``b!Pcnz=Sk)FvY@xeA1v0O1^-^CRjL9$0D3a>O81@+#9HNkIifx%Yff7I-=Q01$sO2k*cNl4xPcb!}k7dd%7e=s>=io@CRZq@~^*SFkYnsT(_?oj6i;`P<a8h!t8V!KdR^29^!B9l^nuF`6DAMWQFEZr`FGhk$13$~%iZ@-bJovWSudxC*QXl~!n`|A(sgi}E)eoi8F*fPv8BcEyWAvoIXBFsh?zO@#4d{kY-0)CFum?_X<Te~}VycviSjpAGwbk`!1D6+Sw3irAX_}|=&ybkIG-cG9L!l`l@4NTAIfOI#%X$B>nObW{1+LM$H&FW*1GTCrinnhXun04+rFu)Ju}fgR7>+Sj6ZAsFmF*?VBz=L^FqAf)?GMx~n6}+iOvGVcKBf}cgt>&tTA5vj@)cux{d_E=R5!B}7aNhi$exA&Ly1)IdA@z_ew6hzgm?;P+$Fc!$Jzi@1HosEq#V5GgYugqugs;-*2~X6Vi8*~W@XSCSJs>O$^Gqo3&*lZY1j&AIZ63Svo`1|(k(;u>A7;?9uN#@<$-D*z0*2QYoGc<s^K>Ohv4;n-y5kd)v4MoS#6nKvA_&oQyVQYtT|qKrUDUFdFl*%$<#X9Ykz6)bJej_nqAwXR&C=eD>g8yVJFOebro+DxWupm%;bcIfSjwb@NI|GY?9IlSW(jj=G!Qbi1XY1AzThuMa;hkkeG~L&Mrm*lO|0wAIVZnBl0uw&x>y+{QBWKPhbfFG}Ww`A$*SkXT;++2H3z04)d#wSInl`=)X7cfK``{@C~C;(uw)$idZGy3&&gM_;Tej_-2R7@8MlxleL;xN#mn*0E8Bv)=5!FXhC@s)cy}t2TFl9!Yk4QdQaf$#$@>d3DhF3V$~EZFn7Bre92LF(qg|$5NfR~aovF;bCTLx%j*|mya&AZ9syU!#;n@VT*(yD%xSF6vqiP5F_7W>G)lvWmR_o8ebwf|Gbf8^dLtde7-33YC*8Tr>WV%3l0irrAC_*O?Bes$1GiDMhkz(;vGGhO!`2Bla<9C)&4evWImXgE`irgj^XAKU8kl+@UQ8C9vr=B(nf=~4O6UbC{0@PaqP5A3v$BI=G7s1{wWyQ2S=2lp!))fsmn+cid9GH4#G2w?Ry>N1Z;TQAnJfreW{iS)vYFfR#c0BSM(`MQ)cSIfU#x-2h#pSnl%e_5r>?L_^D4oJJu-s+C79zrPRJX^CjNKP;MQ?PtIJ4>@lg@a=yWJulNH@l)`yd30Npos8Q6g2I9wnk?FS4v4B<o-Me;A(5E2DRBbQ51uXFI_K9@eq6Ef|Ow6Kw{BoMUitq2s|HGcVo%5N+#C73xj_5syo<6KcN@02yYm2NlDku*QE<ikMt=2es4woxX}gKw%W(wfe!Be<;F%YZJ&o~~>+melNVma2mzo|QbyY`bRL=L)yQNWWoy1GyyLd;lo-@%e~m7ScO=XSj)MuB2<~@j+ved3UxVjwi@5`Slz4i)vJ=F2h+YrbtV=H8z{tR7)sf20!gN4-(V#7SOVPg;6!1qlZhilJaO4ES4vYZ|{`Z<amc!1i|CJ+!Xgx$Kx3Ukp5WaQ&4Hyv4*=apRIioh7ubA7dcDQnD~XOmUNmEb_!shPt)-nTd(Wd-uH17v18>7o}v^EO<Zg#uDI`CsWH|V=W^Et$BGepK(U!5Ku!@?z|t+8!-eDbRoQm!!=WdW`r{Rcrr)CzzAwyfrp6~u<>$?RF|d~_xJ-gyBB@LVLFtS%(<E!u9adf|`ES=~xCf4{^E=_EjP8ErwqwP$Trkq;q4F<wo;ArJCd1IXa^bvbEK_h@s!GN@>=fM{>RnE<JQrg8v6-T|w+Aai9b(c6R{scWKWNTRw$fNd(yO?EI#1@0_u|49BnB2|1(8q#bUErO0~`?Nme^I%s;rxa!A{K|s{roR8lQ9Y5{Cl27l>%CPUM}&oOTgYfS}Zb`jl+4vmdIec3mVYHBvdkvO#bDZ*_5$#5D~$J`+|jQ)WB|>a__m!wso3OMz}7LXuxm`smw6=4k|Xx)2SgQ^abb;`J};Wxfq}{`3l$`+pNE1GDZNzcVo|H<|42lTA#8Fl;T<9qhd=fZ>fb%TF8w^GxoYlmD>z8^duce&(xyuY<K)WG$1`L#ePFhQ4s>mc^9ov1n-`_vnTBJo5??0(L@AqEUsS{IvKt$AoRh)QQ;<Ho$~nOrA*sLT1qhY^3K9hKF^BU8*c1ICj}-#HT`%+_W6HOt*(w_X7A(6_qvBs?wp0S!{#%9_Ykr_CdEwj99(+<h`EkN_7AMB*Rl~cE)>IGTxbz?cEfEKKPRoc&uP7YgV3uJq*6zT49ybqJF8p?CZHu6#QF&SaP4?vXN+S`NQichuvzed#AXs!sm3=u>&q9Vz{tG96P@hj!cp&Di1z2>P<MA!j>`O^!HzFh=oV_iTFXjX?)ntbxFX5n6VRCSe#?ZZn(HTN}uNY%XD=q2-WRx@=7VlcmK3p1-c8VrdSbqRQgA`A8XsjSbQq=UXELr&kWUSA5ZqULzwZ?YlZ+ghA88~eb4wS@N;NjzIcXYlY^9Su0i7}25&S?wwETqeo@$?iVu;OA2ZjxLV~Vnfd`KJug3qVim2m6pEcVt_p!`;n;tmuIK_f9tX76PZIh@c44|ohoT@+^X<OrUYrFeE*6x9^+<N6mg5#k#Tt$&P$FG|B+(qZewk>V!ZLQBaMg0%SDp9mwZG8c0?&n>Nm9+*+cmvEI7rC3QFz7_QJQ@Qq78Z-09sG^ybs-Oz$$^pQ_SHcrh_Q5l<Kv+WAHs)h47PGg8`^vQc9%duz>Wd;CT9Yy{H0?$USjUiD+xqbd%?WLp?2}Ka{RiOP-$_w(0G5g?Y-<M`&a=4WKgUO*58J#qUmpdJOpc_?jA0_Bv(_^c@}E#RRl(F2XTf#!t2_D=h#SQB|DEt^j~wZFnBAnu8zl{=cYF|Wt1Aj*!Ls$TnL2PHvOw9TtJwOMVIRageRy9gGba@nTi#Oav6(^=`=(b$_bdtpXS1^6>pxHFTs{_q@^NrLI=U=oMA^oC(4{-v`_&t`<DaWesGUl>DYwPNab7H^uNSjt>oudY++8S<N3hz&(>;fycKwM-dB4I8mh(-agyi)j~T|tR1KG%RB6jug;yV5#C-=;RQ{v5+zDb1VCzr$KuI|KN{6<H$HlF4$K2Cq#DMJsJAk`7PQ#<f=qIZIg!AeARr#GW+ZB3Xuoz_aBV(WYn!@}uvGKR<#j5iZlQc_dv%9L4Bf$>>GBH_qiWO9>;?gbcI73|EYWdZP`W;Vss&=oto@Rt@Gfh}yX=X43zpzeqm8h1S;F;0YXj6Bb)Fu*Ac#T9!d>u1|lsh6;rE37aB5@`6`R9NSxtTc<{XPybjl)lTIU{)1*7TFRMZwwX!9eu_nhn(%E^whQI8B&NXhIwfSv5@*gOxB>y~B%zYIZX`fEdap8v#6N<07Ua2b3Nj9hbzy>z|150xiiaD;S+ffDqg47sjBDTOzrg1Ws=*Nq(B|N7ii>)s6>L`Y}6n%LeH7Ygf`LjXR!acXtIq!ftFu?+x-Ai$qb)1q{%FbPc#3kR6&>EubT`I{o~h*}kn=?qHr64*d=kM_@938Ne{d#|R@JfWWpuqU_}He|V$xAdHmuGD|5yu4RfkM+V^HKuWBCFfaexy=X)3!{XxS!#bA@NV@n(#v6}b&otShbg?sWp3+4cL8ngU)D)*@^KRNh|EqC>Gt+a7adT9*YrK#8I0ca-^|E9DlIpZI#!Y5fs#w19k~zpM_aQ*PN)D0tmzZspeD*00Ni(#kX<_=i88J-<QU}1<ZV-AN^+<3kP2`q`3gg>5yH>^h<1ilOKZ%x@!*5s~g~dbFhfOwLHN?i#|0xpSITEj`^^Q6{s+=j(4TxJ0`$c<Ll>AEf!^zCU8KoN$Nc5=>6!W_+ij*EsM|to!+B5V=y^nFw7-GpgeOa>7;vQD1)>oA`P&;)DWXr8iFPQTU(y4k4IQQ3qPOAXMnX#kCzx%$iV)&sY5M#bFf;b)u(r~Tgr*b`<i$Pd6*oEoiT->l)N-ABl$-5PtSn8ik86Zb_<0{QNbDXv>2YNTXOE`I&oi2I|E$~E|Xb3sW=B>omw@RBG`1=7#R$3hlX#?SbBGOuk?l?85YnQP2imgPq?+EpsXSW213=D@L&8G15&B3#CL&)9Wkh91i@y$wT9{0&3I`tw#x#3d;rU-J8Y&I0<7OTfKJC5qnCbKJ>9;vu;$@`P8(&74y%+_of<NhEsoS<*-l&TGGY8?NMul?^Fg$~zQ#4UI~kZg31X163D$bP;AowB1s?kVF?d21*Ec5}+hS8#KlVbW(yw=bTU4Sdtj4Fi8=Dg+L*Gg%Dc=3J~$wuFwT#u!|y*AK=&Ku*lXQ{S)^icM9f_H}2J`YNFSkOGTxc|N_Ir&1W0ij16%{6qDxn;W?iV@!xcc0z`9+#HYUKz4pmKMSlGJNL2XZ2p$Wba(kdg@YIoLI!5*?ZmXWScAmE;uwJtboA9bixK`FZ`uJ;R6LfCNojHItDp^)5}RXuRhv1i*&vLWn28E%d<TUsC4S<qyZk0pu`UAvIDaCQS8rj&sf+s`Qg=m0It{rsr4qS15MT7BFTeKlV+|FlTN`OJAm84H7BvX#9eE?TDye5ReZs=^8p3w7{0~VLU4${_$RWFK5!7#Zj^VmbEsfHvSMnSWzI1i_i>+M96_LE*GyOdxU{L4EWV`~crPjw3b0H4_+O(jgz~J5t=R+1(ZHN=$7sb$w#RCu>+gG^qY>{-7(wCG(kT=(gh0vVpa{22mC)d^gl%QSk9(PD|-Z+0t%DLllekkkZN)8_mU;f)}^Eka=<w1!=ixWuEWi`b6KdP+alW|qy&|V8aB{J{O8!0aNP3tQ{G*<WQzb!CpBo*)YZ=m;1u?G9YO`g2UZV4UQi~v@R@?=%tQW&X6h5hSb&CtWAvG1()Tp<V1gixL`EC04KgVWCKs=oRqboTKK>D}Ul@kQSvQ_}Gd{W2|Xrmr@i0a;rY;`1*tn~0#-yi(mOK<fppDNwy_RO0fjQ1RT!r^^KK?kZol8{3MR{Gupk#`;k58DkO}frR?1F%nEGJ>Uxebki5<%Vs*vFMfR+J>OF4$4oc+L$KYd&Z>1oOpOZ0G0`~+Tr1#IS3H7|Z-AA5>Jxx-I`aHH;%8A7Fz-j|l=BPxjpRZeKoxE9rvW>1i%~D6q6Yc7hwX8xYXI;rIp$A>SW7s`_CZm02%IFObab)>>i+_3K?9&CQxlfDwBuCcLNew2-(Zv)dKR%~Cax@h@y}EsKX@kjmaGU_fl$S!hb=xsby}F{m$NW6^+oc`%JU-{{g9I4T5gyIB)Gi8fsew&As<*tN);#UGt#BDOu7DTffBgj)r_fg+jfaa?gQ=JKqWqd&rI+Di`Pj87!rtu@Z=g1JT4ea4`+yct0o_FB@CRP?=ouZt?ql#U<J=GK$#Mi*&aRty0=3JbiuGrkmbbLhmUTLL1q+HVd{G(E!6d^%UW=jq;$FD)=sQj90)9Jj)fHqjq?9o$f0BIwS5H#Qjj+;6v418@lY8x+g8RD5nF$fZuL&3V?uTVlrTu~YgSi@Md=UN=ae}QmVs*3O6R{is#6hhERlK2_S<w2#C&2x&aHL(Z9J061z~O?vj${$asw3C+l0xZC&yPYm0q;$wtIP8w@v)oVG~fYkvnxk0oyG}?;enRM_lcJuHba(G<6`OCh1J?OcOzNXCwJxG#PgF9;N0cP&?YWDT0Z%tyrA_-r_N?;*DEC(H(9hxPH<I-LKwYI8`BJbZh@&shLYT6g<LwYw>)H5zE&LY)wGu4WB0(v<3xQP}TjUl%P)N^GE2h1SY5z+sFW0>sat!&e%6Tt4F2)2e4%wb{f`na91N*B0AX$)9hdoNyw<;9T}kFhiM!?yk+_qY>_fq8g58XJAa0oL=1a|9RLT#G4DE5Y(yp{$wM>cLJoc6{RO-Ut(T46i6~Z6x2$qtd8Q=3M3jg0-n%eL_x<BZmHjj^{d>k}gER1!^N}N;0dER0Pu0Qt(!WgkA$i*9fLv?F!vF%ry4^IGBJzw1gp5)<WdW5CdD4XDD*{+rf5N}5L>CAe0o`GPE8_Vg!y|O^<eQ(PoW|?6Q1t$(5#eY<;*v5sS{e3zyVEsMl&lxyU$y6-zWpcssjO4vVl`l`A;HbKNg$P}OIa=T4)ntpoC3TmvfAg~i748cD6mUg<8053VV{!{!p*?@!Ux}1t9@^$OPxgt(g&)Hq`#5MkmQ_$5!eK_(g1q=jd?)90dyGj)g>)t-Ku#QrvM6!?`anc%PeTMedthwRA3;C_d9Ml7E;Yqo=NWSGn*47H?r(mO!lw5-nd4S=oR2Q-4|}Jj4YCAPiOERJ7`>4SvAbmA#;rX<iX8#q1og&xsK`<n9ZKKmiZ7Bmet)_4nI{MUUS+r#b~G@6XY4l&Y8{!fTm(4Lv6ij2cWk5QxZsTzjnmyzJzEwRU2`lnyNZC@z=TeXoW2}7T?hRk@I7-3j9OK!x<ZaC<w#T6>6CtVPCwUZtXfUOk65(j!QbG8ls~GUuI|2)=xy?bw?gO8=lvV@DT@ve$OzZSCRxwT-68F){e#+DVMbrNf1>PQnakCS#!JCC}sj|BnNRk44LC)p-ODRM9q>JM~4m5-@amlKL#xI`pjz(b#%l|sba`j31tI$v6$ofUSw7bJS}E{35r@l{Uk*!tPz&9g_srT=4T8)M%*63;PRHp)$OA0w$U_)4yRwE+#+#)LmHLeKF)?!N}ymYo3xCrn4dw?^voYQwWn8Gzx^g*|7t2X+*0*^;s~mvP6&VmPKBkj`)TM86ijtgvR{X#&ujdWmo=XxPS(vIsn)^72cJ;QIg2~?x#sBIDc%hYQ<7hB6*73}T6@Av2~*)e-$6}vNqkRGGJc_4xlg_+PMhi~hRoJ474i7O609@-ahtg<vM3%~fDMS9F5P50AFpNO00iSH7-igVcFdhwN#WDf9Yi%>Q;{~A8*2$`-9S!Wt_u)iszD<MK@3eoSuSba#T5RS_^~}dA?QluSN8qUC4iTS24_aQXd2d2J;juKz)UwfY|@B>m?Yxccn<fBG?iwfj$B}mP0YTCd3qpM>_6_8F3Qj=Z+%AN3DPK5>_ybrfB#cHkYF7y=u<?;`xFV+Z%Mf2O+^SV{2UHjR7)vycv<bPx>bzX9*W`+r;#!`Lhr~lXQDivn0tMIF$drUQgG^(D)#++cg#Ez>q;woE%1OXZy+W3raL|`TYHsL)*x%-E*Apc-{ftEoO*m%i%<u8zHkylt`u$~S*<oh2<YNGlu7)aT=BCSR=y<F$cznz9g+A1;;#NObf^Vku#?wLBS2i5{KLaf*iLYA8*M>;*L}<0ph_V9)5-aFZQ-z-KY5-IY=28vPbydGVf>_mn~RNq$5NWivkLk{W&VqL+Ja`V&q5}G+^<B&7ldb&bNL-A@nCAb#Z|14-A35M1Xo4hbBWgmjhNW!+_i*a7xjnEzUF`sL7Uvw4nO0%0nJ1~Z8#{D(t&gU?B@UmTNr<}r~q6ST!p%<um?@MHY51>fGkluEc6xQ$W`(Lpq35k2N#MbdOW`#)6v&%Jk8AX?Ga`s7B1+-4pV%ffvSkbc91w?`GI5w2KJa{iI4i|tHK-me4M=(AWTnz3^m2=(yu0+v3hG4aWc?NLaJ;#cw7@$k?y^)aR6e_Q?hrD+qqBgw*>YpfQQthgtmawJpx)P0x7`^%VytzhdjwPQeXRfrYx)+EFcWEAfF4Mcr#hKQGIJ<pAAA_Zs7$ghDEf5u#Q#%_q6{m57m_|(`r+4Tp|SdY=a76wc)VA?e_%ELP3$$l$B0L#zg_L3*fx5{4r#aMB?uFf_`J?Lo2^H)6`%vdC(cXfS|og!;058<KOp1r}oyC5#xpfe4MS<<7%^IG^nqE<exwYYWN0lv;F*ZV_;(=K8gZvIzPXL%IO=lb)|X-Mt4zt0IjVZw{*-L3Nl;q(I)@lS~#LGeR7n8^xg1LJs~t*B=$WOl|`x&A~|bgE^b<a4n*pIx<IE;-xS%cMQb|J62wTNIMF#iZ!XUoI@i!uW@s8YIio?!Y7gH*1do99nr<NzmPf)mo~8Zi>gGt&!Nxr##43G<ihxuV4kk=Z@l0l5*uH<R;8(e#<g-fC34P$<p7?F3#BWjVt3ovLkGLI5nsZGIjb_rx7LN{er+F>#LJLUbXtT<m7j6={OmpZs0qWRrfaK4Z4bOX7w|Q6J(^5S+IY^Z1<H2dN96gsdRwrLIJC{7ST-}^4lwyX1`f;sxTRr$(rwZj1OV7i>EOZS}W{m1P@aVqyF?5kK?*W&9w%F5is%y;k>`;~O=96S8f#EBS4m$xY^7y&iznEx83PY!il>xz&DD*N?QhHiIP7DM=I!83;$PR<zu#|v%Vk%H6uT}M+O#(gG$i0{Ju$t$HO6qYCEmv7|r2TGqRjjD4Rw-b!3<8mkI)yrl6E(J&Zc|aZFbAVVNNrHec+*#6K+b>sUGT{9+g~bYAZiMfHGJhu3^*U;U()2ySOLOU%snJ`jW~8l2q3LznQ|bYlR*3VxngOp?Nou7I(-i`WxEn~-!RuW2Qfnu82nILh>kielb3+|Jtm~P{1mPVyv%3PGOw3FAHXV%0Rk0c#pjx8o(~eU>Bq17BLx(he~9+aFpB9-5%L)k$&$D8A;$FYp^)d3oZH^FR;V`?tHVMlN{VL-cn?Mc%|J7z79&<00KtzoJ8yg@I~vppd*4jxy!yA}eE+s&1fFi%c&`&ys%3%4#~FI@YdSzSv>cE*0eDhA?m+%GYGq^Yaa8snB=!mEKmh>)_(G4JpvuJlPgcFo`N!XDh(<<g=^rF9DKGSfMD^cV0QdNZ;B-(N`3+D8XT`36vM6)bCA|%1RVIqS5V}9N_BEl9mtnSlEEZWw-1;5B*}RB$Pn)ES$u$H=3y#l;mw|jYjAUGo%-3Xdq1#c=7eYoTPm?AOSfxNGqF42Rt}N#3gKEkB1CuZL2)V4ix8>IWxxUD$40JZ-TQ9kGq$Vurh?}HuwGie1w;&H#x@u>vC34*eYa}amaXsWDrZoo&DyMIIJP6H-Z}Y8rjm;S9*2We8y+~>aDB)l$<`e78Fd?l#q+BCaaCJ<CzkIfXU#EZ{CdMZ_5~cpW88U{DXsUW>G#vhWM!Z32Kv2ox7_e;$q6Ux#@-C?hq+A~Dm9<y{6OLIdb5Y2MBvSN6jrqed?jb7vzycjbO|4M(27Q@dI0xSb8|l7~iaQ<kJH)Q7t^qZJ2RCg)&SFK32kX*(T}~<5oDm9?Xhm+DdHr_PjcjVbrXv2&Y0+~#t4K{Xn4e9F3!*Rz8{l;w4U1-z-<A{BRw_+^FM>9||AwsUw)n5$!_MX2<V|uRPva7+S76AiQPOzE?*H(}T;WiEP1N_X+i@b8vd@;FQ{VSnI=r<4A-25Rf7CT6H1*y-3JtYmV&3X#trz^-XhoA&>{~0^f$q9wY~E(D?#XFTP_ERgAANJ-0Fu=rDR1${Icn8z1NjkZy%^}p24^eHYA`qZ(c&&ZYYy42a$Xo*ods4kUkzn8F=KQzUv>^lZ$^0zSoo}KKZX;z9Y;&}q-Y51rqrgt1!fk75$aZT95U1;Z0AICzEk;>G*GTy7v|Efc|U|ecXJ<mPZVLA#gd)zSi;EboaT(a(b^<8r-`P+Ovfe3jvl^5R#l1^$HlDtdbrP*2*5^~zH#s0VD)<JDG!E|Gh|b`ndozs8_z~*b4G1_#-j{`g@$|wE_xIZBrOvDdfZ;+?s%*9#gc;C*MEKvF_f69`>!O537QKg(tDo@0vJi6eHM=*fupb&w?It(7}q3ZHEa5k`SIM%Fq`N*RdvN7ArK=nSH}q-k<7cmjgxoqe3CDQ0bW8?*J3OLuR0W5qNnj7(S6{cW&+KC0u#!U$KTvgl6e%k<}g&Um_#vVQ~}fY@56_K>}UlERaOmWu6GyN@@6R(2HO5*8Eg1vQ{TQUd=js--Z6|Z?f;v(7{A7nj(?U&(saNoja``EyluPSx;$HHOjl|%{ZD5{Sy;s{u!1UXt$ddmc`qQQ|3*a*s0=kIyv2EamLFv7JbqEM8IO0I3odk*GCaaw^d2xSsV<Cwb~ei?;5&!4*VlWGBwknO&U~4b#wSpxBhd{C(ruT6|K9*qQeFHK)3A|!wD%=Y9mH5{C^qTF-Zx2e92xS!HX-HrBV1Ps%X(4Pe-FSciuwak@pa%b!B0o|g-zkVplm(@@*(l<z_W%CeWG{J*@dIm1_-Uswzmd~M!xw2`(i?uQV7^5P~k>AlS!gF7B}EVu`Ve*HDO%jvFC?NK!qDm^0y1++ou{8-H8rDSEm7yrrqNs33wZu#}mh>kwS=)!*F==#AW>{I{SkMzIt|~d*qn#sE<CqO<8L-o*iJ=!dFmNB#%!>U~S}Aw2j%B!a5KWH_jQCgP@z2%g(-KTBCk{w11<WTi{ut=ZBRQUuIkB>z#l|8wdqTS7*6K6}}^K$S6s-aqh;EG~)xU-Su5oaJz3Bvoaki(LdTo0%>6O=imVzf3)*#Zig@N=eEsKbR;2@6(yO?4F7l$@b02&curiTg{DXhY_|XB7LjX#HI2ao<<mH=P=cZkW8nRC=#yjfLFQg4s5(z={P-Ov^Igg4WooqQeg9(uIZWli*d#GCS4jo~y`}eWymz1fN%!9?eE!C}$a0i?_Ez5Iq`)o~Zu|OKtTd;k`rQXq$kB-rD8~<%Qnb#n9e3)ETqJ60EMQ(0Ni{1HlOi9{SW0nwgf^$?v#GvXO`1|@`DP4HClH32QDeCzNPC24A2??h@DB|TX2kA!T<8B_&cPuYs0{|)UDhu!`#%T)!So2DaQg=6y?b!^BHlK7AHafKY*3m`uoQ4I+6m-!(aYIk$Ya)3czh1Ue0L7akbMyQTBMR=eGn9lZ1FQWl@>-e@ynB;VbA2`nUpa#W<^+j(@#)<IC?;4*q!a2#lvze#4Aund51P&HG9#Y!QzfPW}WR1EEirrT$;GVPOc^@S&AsS*9e`}fFo%EiCrc5;$lRenUGTPSay)_Q@DvZ8=nG$qvsm$l|;AVgW>3a$;o)Uqiy+n&Pj1O$JzOtZv!`NyIoCD%HzTSz0A)XbjIbb9Bzd>{L*KEtRq}Y)s+XWUj~G!n3Sde13==9Ucd7dExGu4)nxZX)<w!n%UDxSY>UnO5dS4<;XQp!kK&V@07h-QYc<jVVY54=x=~xXGs$bU`AY&(w!7%a08&|J1AA8k_zhn>c;%Z%f&Xn`(CP<8hUM2IT7~%w27|a4^%Tu1bK+k!gz8tHWFu}8kORU(wiTez*1h8_!)T$zO*v;~2gj5YwNH<xM-%twD&5Wjq}$C5{J(Kv4sL|-nfsQeplfQ1$0lD}{jIFOp#NgVl|N8tbYe`vjomymD1N%0Jo}wGEM4`iC!@snRH9blDN^SegRr?0xAQ2-5bgnR#~GMA!?L`-$BlJi1qivEg4wnJ{?9Vbnbsb}9gJjPIb=vt^_PpeqUWF?XWa5Md?}|+=XQUbSAa<7`dkq}YYZmFm-f;XktPVHoBo2SrP#RI;nqQF+=x~E`Migx$gDJq1G}-_xP?4me#|!);4AR;MF~WMzi!LG0SAZez&Lplqp70{wsly=>rc>%!*9uw#Ors>>)W%?j&4l_`M~;$ioV^V%JO{8r*d2d(OdRsLUm4Vr-}l3;;mPL0ZA+w#STq*p^R@?Ac7*oPb&0^(XX^u)+6b^#mO8%s?4b+o*Wgl?TgNK*s><~mK+bizZ>a&>MaY6t_3s8p%z0jXQrZ<dKFAkpOil>N%Df_DVoWgQ_EYsF6{x`!K9-<K%e_hgqUi&ml<!oRJ#rDYB6a@<SxootuN<vu~vc_f-~FgRmn;mly=K=pfpsvant^>c@~$))Z|}6FQ)#Gv8D$j(HEdXMOJoCVooiF2eCmNh+xjaEkU~PvF}d5AKGL5vW$2zuS9s3r`$dy*^3aavtjw><6#BlP*H{D*MFSeQHl#4CM*<USL(J5m_-m!mV$aVW5zmt0@Aeu`8@gwC3uQwE@6>Xib)m-w~P6a`ac}M=fYY&gBw}ZfMUXvxT~M3r!~&wWy(MG>NN(TjhG*-Tl@!75cfXsK0#b7t+IkEh@!$Y&rZ}H5ve-$=cSbmj>03y1fi&d>V0FID8pUHs)_7)hOW#(c{~vXmgeN}hzE)6Z6a~&$-~>VyLeZioF7vjMAP(+n53|pfMuaj91c}hXY9HU5F7u=oBD_}C%8Q9HnO%CmQll8;wtDo?#fS0I$&YzoP&&;lw55{0%U-~sEK;&UQ9%3`o3m=Qc~vEG6;!EK&_t-df9_W>yg2)=e?X&Q?m67`9M=70p{C}9({~&Y<0xm^>reusUioJG6mqNYR7UKN*V2e6wr^ANC3Z2o?I`=&j(hn(B+PX;>;Y6IURX9iwf?a>=igKGrS(^=xX43!IsnM#fKri6xW|HY8K)&RK&@<6s-dqboq_G0ED`@6Vo5@I=N@uhoyR`G3oE03)hHaOr0_^sTU>QN96<V`rvT#`-9>lX~Zp@&W=G;Fg10~-tJsJSBz-oLq;{)EpF5{Uqknv*_?s)TCY2dliAYQlBCSalr-@XN~}cMHPvI(m~gkzt0mQS-3;;M)~aJMt^W&80us^h+@1oi{pPVHZ$SOUS0uWYZnoH=ETl4Xn<=aV<ZVJY)YOe7L4=<#SJ>}WuB~4054~fs3@B~vg=wg|HEOB@o1{>sA5>LiGnad^4veK-t-g+Xe%(HYW_z^21vfnq9?d1k-5=<J3t&wm$m9~6AXDgQ!_n~@E!G013D>inoX+cpr^q^YlRu!etR9{vd$YmeJ+q1x%MVhyx+_XB5ko#@)tQJ4R|D;cWc0Wj#!5^e8Ar)<FURs4@ss}gvyaWM9kZ7;{463JGCVlTRldSDIh}D0#0*_hZ9ND~RYOQADSHea{^tKu1oCx}OQY{-0#F@c;Ae3<TI?H4kg?)sBjRB#^#PbLkvqs)tYLnF6Eem{yQ4Dh#2=Gy3O#0D$#*0I_*VE_d}KuSGRX#j-LFt0(TX}Pmf%+dtn9}+)Y%rGk&=VaK#vrsiZr)jMnx=!EY<$yw36hy>kEUIbg^ha{vdvS;dnr6vU?X7W+82Wpw#S`MB_nF7RWCBNIpbfyn$N`&PV<GpIbj}_DV^wr|vt$p1f+;aO_DPO*b_!A2=sfv*k*5If{Yt5!$xQ48*T{-3dssF+%zxyKt-*7qN7gW`O^vW^9_)B8l_`BVXnt??OzHnhht3CJRo)NoM&;s}IisfSebb-}Ff^-rV1yXr;EtLTvUyG@PCKtHjZZe5aHpedr{3I59q(Xfe0&<an>=6|8ak$PH{n%&`P<*;@31U6S3gvHLaM-bz>ufZE9DdSoBI;hPp_d0j!^Q8bz8wwnmj@nkj}ugm5a3>xT=#sP}lpGxl>11HdNvcQ^;!j5tL{f?KA2L+cr^i)pu4t{;hBg9^6(D`^d?nNDuzK1FR*RPVLr$5M&CbbGo<o>r@-};cI;cU8J1QbkTL`-kor*D57dqqY3AhDo2xBU5ZH`x+%so0(1_>{w_IpL8ku>*4twm^tKFR8!2mA;4+x?9ctqmJ|jDg9oSLW~Q80hS47P921|`xUKhRETK*F7JkAj2@%5YD(%mpm;#Uri9ql`}M<uNWr6J%9Hnc1JT`}pc{PZ(jO4$-?1s!Q*g`uAvMb1P+;{r`Xe4yJj{1I0Ykt-(<}7ILFoO_C+B@k2Z<ant|lW?$tJTz{}|JIugHDXk}S5(47|?7-N^%Y(K2uHG|*=WhA;ZeB&!*Mtr7OsG%#fk9=o%Zvt(7&1+K8#?xR2NOYzC9_u-`+w)Oql-i`=WM!j&1L07)cf(IB_R;N<MvjxE;r2=$QNd+8<kYNVnQRQO+67H2Vvn{e0Bk$VN!q@ZfmTb$lVpk#hG9iR1ZZ-bsz$wPf49MQPrvN~lG>b?n9*mT%S}dL4o;G+*Jh?$wYdZ4*N7<=&6=8}A$}HV6p-1%}+)8CFwQ5V@nYMI295_7ASyS2N4;cuTN15`!u|SX*C(=d7cJFM@%YXmI;0)CM^`7KcI37+8`dYCX0MIAELruPq;@rBA4}W>4f(r5)B|k(^FudI;+K1In;P!}w<HY?Y4T3Yd{*#}#Bm7~N^?r7%qf+4UUpiP7z#A7;wGQNR>>>)#gAmii{z{*&AivMJagT;~;CTaa&hcT4)Uyli7YO!CddoKzfD)Ic_ua6Hz*X-yQSH)vp?aSA+65xqlm-fX+lBOzZ)#c!yTzKV?VPhRXDqdveFEG;W3K`OWgmu|f^4)65_XbRyUUatu>deg1mdh?i54~{`AGr;jBtj3K11&7Aq-Vy_u+n+Wx9Go*B`ul^;i};<~wrd3$EuK=zCkjjiHM$p#PO#zAA?Zw&^wmY)bX1fnV*crG5O2wJ~w>zCL&Q6nweN5aTxnH<_g8M*9l@#hwHGgyG5^@_sjTN8|pmcq_F@+fEl2`B}wVzVXaYFJlXfFTVAsF_oiw{TwnV9&$blx;Xu%g$8*Hi^LP)@FB<Gn~VYu&e(pgvK6Zta9T{~i9&W(Xdj%TgI@RZh|Py-nOTxuVa@!2m+L#$vuoFgf-L6U6)7`G%S92WkG058+^P>KN$)brWukacAwXzXncB2k#Rk4st6+iDAopns2^rpMh%ajC4K)Ae2}2MVe}NxYQ64&}c>-2OR@Sw7`i)B>1ie(6OxSACa;5+`>awDGzoEZ^Odj*^CaVNN%w=dsA^2#keEid=eXms3`@pyBq}4vXRAkl{3iB-AFVV&t4ba6bz;hbMahfZRXJc7XFtoxyhKJeJ8tpt9A$-1=suM`52sIWK1!!J3V9V~J3C91SUyt=Rp(vreh{C|K?;zQ|?E%ff-<lh*xj0S3R&%LfBfD#&FDpTH#GfaxH|x<+S<dUy33iqdh7uDxEl_CHa+dp_BPm|dIMV`Dt11r1>&K~hiRx&*LNIJpA%~?c!xVgB<^T3BmT}_G!(c|gfT?P#1|*~9E`YraTQFT2QEkyGSMrDLmd*SyK45oJ&BYJDtYUKO(wb$BR2{Vrt!0tS0g~YS(l%BY)8^XU+xE_w(D;riDt}D>U|Pf<PHvjqJgL-P^qC4nu#EepCj19UH&t_K>S(YO_N@ktC&PAP3c7A{TF(1>rUx-ACirhTMK$1X4kU#LcM!2Ciz|z`7c#qPF5eh`?#sdSTRg*y?k&f;)<;L1gBUKNi)=5mCTh^01I`dI7|q5*nO+LbN~J8ae1QCo2QYFC7cQWRfewfXO6&Ki8_GbieYR}~yy|(|vFa4x7ZyKOg^`sodXDKLQXMBfdNid41~HJlN)a8KG}3L&4=In&Q2Xw?|C4$^3ZXNUTWO_@haNK+*}255G#u4XiYCPoX((1uaz?I+Qz<yULMaJLk%>&lg<&m+^VZ@|e84%Bvfyp}VE{J_&ccD~e5hl;@{|4FIX3LKfeKDTW<A+GAjXUERqt5UmJNsIeAx$_`t)TkM*pZ6if6WqIO)3%1!*JlZ&2LgdfO)=R6gJBQFj)YN%D=beb3rq+i*XRS<0|k4{xjp1X;Ec{K9#v8Y8oRh%o3h`Al|Op^y9i#u!jsEWMjM9=7)e1#)p0x-&3B2p&aQ7SR7P^j}LW*5W3Kte+%`&%;dGC$0EUO^Qz5aP+CSy1nl06grVsK<5;Vb62HYwe}BZ8uzv>F~O>-97w#!vQ!2AN2eD5v(9Opj6nR;H%BpYd$x`JLpsn#OqOwU^&0k+htA`@7!s{v)GtLjXYaW3Kje*}2a85(La_?9R8qVRgn-{d4N|HdjBgPVS~m6PE%|MJofaJ4Cpf3Tw<c%S%TBUFi`%3@;|-#?{+Rc|*@W*zrpNl2x{xY;Q$p{u>rKR{t&9t=)+Lf<sqO%j!b=+PKn7?F{C$^V`ctfq7Uac&O;r3cXa`Nm`2*wI>LJAL)T1*HjVZ}>BSvqBK0(9JKc6y8TH}ui*u&%U_9SA3lx2wOAK(SNW1=i?&=Noh8bS7wrjt7p8QLmCI3+5PV~`7<FA+(VT5{mGd|u-eaOt#{T-Y}Bd9hMHI(u%ka>xdCdVX0FC%rs;y6m)J=$iBfO5g{emzBZE(35;|Xcw|qipi;9M2&#l+Oi}R=rFy`_W#%-;bQXExansocO7j<)uMxF=p4Z5mNea%F3%bS_2u6*^i*AZPGXai(slI1P|x910Fr=}Vjt9&yU;QrmJMjIR<5F)mqh@Mba@VYO92+qqKjvz;k{)Uizt(2E9*fEwmb7m;AE1vwB^Ww{)6s`*r#mmVeH*mL5Mu#luYDxjZs)OhYQ;R&@qy9Mc#qCz<CJr{x9?DGAwgGq9-P%Or_MLuq$D_+AQLei0rK?eAUUKQUooO#T9jrT8qt+ke}14wbo70$=;xPDd1QFquJ^lP@<4Y-6y{q)Oat#G5KBBuJ^95`-Qj^^_!3qVG7Lq#K-SjL;J<JA`muCKa#B*QFn8)$cciG*W<sfN@{t<(R`GL9=gCdqp0b)REjZ1VInwFO*dH0RrtL-C#|CJZ~U<@*$o!yN;}Ami}50xwv?`476xN<poDekrs<Z=cTHo`3+||LE3Z=zPmLEUoVDG<BeqJ9q}GW)cGOQ?=Ywzv17W=5C>r04zQXM^Rs-l61`>>mfs*(MS@TP$3e6Z*dd6mvetUg?#Ia(S^X-{E2sQ3<n)6bcEW6aJ_78k<dL*9kfjGS`e>zJq8?E4xwTEn$@u^QTZ0dP?N|ZN&TBw8<uB=^dWqp=6L(VfPZ{3Rn)Cz4o{*e%5>E%dQJ8R8s=XeM{f>Tm|>~b;>BI{k%pqp(U-<e8OgZ`|TF0_b#i7^x7BjeE$8zHbHUUoQ$f6P>!#^k1bbyDRDpwG~ej(zBGZK@;0wQ^v##KtflIc8;@ouqS?o?ts4BUiQw>ph;Hpcqy*RalNQMBuqS=(cc1cyCL3xvhRPsn3gB*vvf54v4XyN~W54qRdSh9uv9O%kNU8zCPM8ZrlDVDW>6s8tJ%|x!&})j)p%|TA6XDW&O$55Z?EGCe7lm&x+=-L?8&p2O2DoI!GH=yospp(n7b_i_GHP1Sg?aEa%V|T+qGm81j8;ejCW?XixWE{9CF=!S%Z9;F?7AcEg)Z{ZP*a3@;`m5vjvGC0(xvCD*d!+e*~34qd&Yu05Y#7T+2F^cs>#xH^Mr(1tp0XWkMw{|5o)O3So^?(69peyR}tO$@Qs^$_z=ML*Mv(iC@N(O*X;<X$HaVgv;g<(Uh{V>CAXVsvzL51dmauMu+oeWC#iUVX^YLjIeSxax7?DJVz!=6rGXqZc#OvniE>yXrA2ZKJ2XY?UlM(qR2{#jaV!@xEhG5jzYlb^JR*h+);hYoaNcgclOhF7t`8f(#K(iHYtBi>Y1j;Af?<31aWvO^Sa6DOp2v)92AGfbl@}zNkuArB3Q!pE)mxq)B%(x|+q|qIIN+SGsyBkH|8tG%MM{w4*H+>>`T&J2(At8{v<)e#Q^Vgv*b1G_eer!BN?2UoEGuv>w}}vTJB&SZX<Q!m4R=`ZKA=NtA9TKm<Es42ZGoASAdz*%O4Gxrj55*(7_6S9p6Nl#<JFD6ae0&_urm*|Z>O_wfrecv5|8EQVU|f_ludc#1*7bW_KP+m-3M7~G;L2Jo}sHO{<Gd;8u`JI}ay_LaD;ptp?Oo54?3%{uj7l*%G&`5pp+Pu4AYyl$fw$(s?EbJ;$p6w(s5d?p3@MpSrimzArpyE##6C~fOjnw?|>LByE^Ygu#MB`K3+$M@Rlu~#uDjLdb90WqFSG|6M_Hk}=rqm4pJ99(VLvIX2MU8rSwHL>qx5S)u{bwOU)4H2SMh=L_Vyyz$rc|=*m59z=NFgl?eg2iuQP=>y5^eB*J&sI#D{m~siJkA@j$dG;*!n)l|8d8I=O-0mSQ>x^wu)SoY0J-FushHxFkr~7VYusPFDdsKJFAl7vd!Eu8-G3><ADj(8RC@EJZ-gk{*LG`R17_<<<wh7VF(noHNYhc0r$W5%1fn%du{1~`N~b;vg=R}Fg2m6|*s5969b$ZQWi!p3oY|@<n!QY)=4gsa+}{u4D(0Uj6c~B=bIr7^G%G01<aOL9ZEog8aad{E|2?EkBXDBsO6Jap-fxmLw15l;j+$0SqC!VHkYOl|YJ7=1LndeKeGq>(zc$KtvJ8UCRi=FymYcB~vbw&;YTVviQHW_sx2mNVelyG9?^M`eNSst6`f%132R}xQ+V_HSF|fo-Yra@`FQeGBV^3p2@SHQJ@1Pw(iZbS?%J_x0lka#iq}v(rkRZ*Br@q5;R=jbslsgg*S*~4Z_vB|#&^*UTr*@t}c9Et&f~&eiua`D;Jk97i<SAdu@WnyO85<852J*60XDfU|1B;8w#lr$Z;%0K?VCgfS&A6CZ`=S_Gj^-%2)WUA;Q{*N_XfD=|S4M`TdA1bYynf=h5Qgx%WYpV*7}Sp+*M|l^m2se^L+^Fek$tT1x?SL*7tg-N4a)+=pBn>O)Gayjy`%647H=M7SK(<hSxRRpb4v?O(kLbOmmOX@k7(7$-eke18@xe;+}1q*Ly>Vwm9&=>81*j^9@|RDPppGSmn61!^8zS4qDLQPV#%TDFb~4q#F&-MXdO08^JsW^>3ym;xnsR0Bjb$TJ2VpZ{HW^c23f+1HsU~BA><r$fur!asW5p&c<@*$(!c+dcszM@@wEL|iGixpM(eD}5^W3g#oe{avP!^78gM66cc3a$$Ab$GAAvv0(F!_spmJGW55t<dV+r<M>s&4`OQ)ua8(h)LsHJ5YJ!<?=r0jF+-VvE1%dGAy<m*B*kHNJDS{Xw1Fn+7NP5=Y&4-_xRhlQDcb~&h2_s@ICcCl48ybbqH5FSYdfHaLxp4RxQ6(v3Wvb>v}bJ#`EPBm|)CHGm}K~f$KFu{H4tNM1Azk-IekL_S%Sv|}Zz|}ftks9}G*GKGW@JmFIV;v0$l_zC@ibNKGILjq>koUEGYzDl|D8GR#u8$GV#>$Q#EP!nYUsHYAdEFza8G298HBeT|)l#^lXDbZL*4o+v!KM~uO~c{z@Jt#8V&@rCmA+Qll}yu|w&jjEF#&E^QGQ*96^SP4G_7<@1-u7gs8t@NdmE7-PSPbR3}1WXbB`Wy#}szBX+V7Lxr?0*MXdM!?(=JG1c<*D>B`B}Y><JZ9T?y|zuYMXRJaaXP&(8STrI~>NZ92m@s|I{*$!p$Vb{S4o;2}cBl3P$7?5g85YFN=<*s`gOBKWePLyDqU>g%F(77tSc$7A@^LNkr)m_8YZ`Tl9{UqLVC^OL?h?K!Y78Nm+JVc$8@>$|jcI0ZzG{oAxN8H=4m*2?KT!eqL8Vx$_9Ya5*wr(zss+MV;&C6}!27>_;?NJW|Rz{H&+{?TLPwn;GA9)i)(9}wn=yRSscpjWG69zOa_NDP&Y~1!#*k48}x2^K;SmUfFw3Q>G(p#h$)cVXf8|Yem!M?F<eE@VHqi@Qtkqd=T4Bhs89hJbahJ~gWu9HC7*?j|@ZG?9X8_c@S470`uR3{eeB&|ciy}GOdFb<KEsOx0jCC*5LOd3j>p)O(@X1>CtQ|wk_{K4-KhWGLq<IX_yoUA7A>90&&jva#$RPS9%k;^c9>egMmhz8#-;Oc0Mp8~S{X+mbncIe~?F(mjNVkq1QowP6{3cE*Rg$fd0x8}_N-&3|_0;gqj#<i=gdq4K<thUQ%kSTuvWmyF-MM}P1)dR6GWcle)WauiYp!w$jn=?O!G;ps}jSZ=uWqK0^Kl+U<k}mNSDiqAJ%)Wz2*Rs=V#~r`6ECGAxGn(LGDYUTC+`sQ>7?GZ1yq3Kb*Exy*Q@ZktEyh?x&m7QPyymGM?6>>=Oy|(bz2&{pqa6y^z$)?e7hr6ec7KP7Y%=EXj=9svZ`g?3luR3%=+$SYMh9(L)Lx{NLebsRo_Fi}Os)sr0&^4kJDf;WFjHW<@<4a=z#1|eYd&$1KD`mC-KG@(qnAEX+}qzKvzOiR<az>HIHSQfdb{V}ILrGYdhXEO^zu>#ArWjW?9bpWiBQWkvK?Q@Zl5ru)7{QH{W80NdmCmSt4*QHpga|+py?&9ZERj!d+mG<{9x5SpN52yC<VFIh95>zLWz48WpfNZSA7!=3JX5sVtrsvOGDPkj%aa9ke7o+KjR4f=+zqu%zar&3bkbz#y0cNxF`&@Yj{#S3bVM-+Zgi+@7SJ?!g;7^iiZTHjZ@*GP`3MvsND{?fH&unbG>x{w9R-(BE1^hvo79JRN=cLpBdHK<quFzoR)8(xt~GExQx>nI%MXnn-%Pc!JGy9P&pV17Xd8hKtsf588>CeG@@gL8$kiFiWWFtlp;Stw7><R);|}_SL@7H?X@x+043;((=8FpKLQ;ixl`9UYP8lgRpnBk?`2}Q{FqAv@rKAipVRjbr(4T^JLis};2C#q_H^%XZ>61a&y$}0bKPXctc)Y-D`+rOubXDKFgpkxJy9C?3vxHQC$FH0HAP#oz+GGI1Qj@F{2>7!N+bT>6K@sIPKe`Quo@`T%P*1S%a@4YpJuchKV(~wN=rRy0!G3CWqZ4aOq1rGJ$I#fUbiVO%p!#xtat^W3hq>{N*=(ceLNAm$;r(BDFt{~Zd`{$yQbIXk4>rm(97lBt#!LO2Uf)J=H+sEbzvIUR$`7PL@~zEufa*lAdm55u_0U^=TE@!;%I|Wme!Yt^*?Go3l*q+Q<qn2A@)DrA{SW{yV8A@_4xciB{DfGl^<vE`3ldsVeJodCTaVz0=DEe5k#wSP+^!4P2j<}Vd*Qisd~B(`z{5x6jql`0%;lYdp#oW?ImSvJ$+uSYlieU#E5geCp)`aNVis`HoR;_Jczd03WHxEFl*4hxSX8aj?<g#kJ{W%)=rO|%lk+X{(#Spz#VAg(+@M%ND`v#Lu(9`{PoSCe3!b-p5;;*xHvR!F4Vu*h3&d9S71X6OL?bzA|Q^FA^fcj>Fh3(88TYxa2%t}Ntjp+gYFULBEc!^(oKl&K=PrtZODrnp1}0K$^%8o0ixyP6+<18@dU~u;I$Ap@8lyyg2gAZ6VERNtW_G5tW+o=LoIrjiK|`GIWS*rreFuwnu>WL&e|Pv+<^^&PSLqTcvzPt)X0X}J?dHZa0tbBL*V8Qwbd2SJBB1(O&s`Jq*9ny7iUkd2c!sWC9~O}b`VmFtDN)v7JJ#iuLtHfrKsnFU<~UoUXy<8c*pS0QmLGI*EC5hPy>a8x=t6@0KulD-LAnB7xTZIDQpk^1<s$w9e~*V3{YDYcuoNCuT6mt*5i##riY9eg{fKqClQb9IsL#-pOGe#jh)m6S)1J3D!wDpp(At{A>@L%R$Vhir!d9`Px7bROSGUBcZWD;bzdJ&@IudWI(~K<-@resA%jl}cy~zJDu;dZ*$yjX`f=bwbV(<BCxRC^mkAP)Z@{dYxcTqoa9>svMtpVoe<I}F$yv}qa(M(>an{wo{A>C?v7pKuNpWN=d&8oIrwI-E(*_VNp5Y__QC7q%MtTmk&o}6h@9}OgG(8hJD7ED(%!;lc+k#9yzDP3*5p(kF$QUGnfT(R4OUey`O!E2&Esa3MIskJ7q)%B4aV8*!Y^sfusB7KJDe1?xY@_*ONja8!mPQ%N#BhC?nEfmd9tZf<-W{S9!H=uG)mv&qfCy)1e_-#cJz(oG&4SCpL+zN3N!rSjUSksTa}yZ@3Cy;szge-Ssw}gAD~XoS8xQ8&0rPL_GH2ot!lb7csWs)9P|j!4moS8K&*_{(=&Wha=Sw`4%4C%ffBN`j;I!luH9<Ktr)9@&@lL_egmMGS`ROzWHEO7e+TDwj;c1@Gg+^%J&q2CotC-QM)})q*7-QS1u~1`|Kg_{{<?E2o2nWKty+w~u-O+*SNY2%g#m0O%dPW)X)c2Xg4qkikkZ%z8NgvNdGt0af&gr$Qnks3`ZH`p>u9imRU98-b$4<$Y5}Da~gbxb1XgBC-sa>?zM4pYm7^zospQ(9(BoDZsk)GKVV`|}S1)3tBHVs|b(z7GO+#@Q0z7LqqB5p-|^OkWv$*JdsGS>v{WhCy%ZH#FR2#xJ`WzOm{xru3tGM5wj_##@@nkJ~zyNidmq72$EUpjBW8cmhCpGetWf4)TRfE<uHN_^EgdRFXlW`P~W1C!~P+5?y0#vXW+AzT6U0v<D_Mdq6Je8lFdn2I2&^D+4{TpCEt&g+*k&)Gf~TNz3fd<%79Y7Mp@FK4%j_zdsTvB1yZ)>={v2B)cdX<eM?2~a5Q_zV+QKz=EUz~th#ZZ#zGKY?L6G&41Zga%`od)m;(A!5^<;cbDHH>-xZ+OdskUboZmw;Sn71E&X`1?y_(EW?jEW+Ji#RX%dzEe-~2h#t*g@VlByJ5nIwb1kp7sD%gpu-w>)1yb_GU9A*Oq1<0OktvAA9ErBjMqEuF=Y@|nBCE%Tdt6FXbMk2fVM)capjpEW>T5!>Kwdo%rJ?+;H46aK(XdQWcOX(KzIG23z@??jD^PKW50Mg4PeAHz_e6HdgY=%v*zq(B@BY8>udEBGb}qx|7a$w?>d?7s2M*rOh%;&gz?AX=Z=||oFhyJ^b?d{`+vh^b5?J>Rx~DzYId|OTq&ypmJV@QRZ$AAu^arrF{1Y+Zt4vB(q20}0nUeE;2#gCrzIi9&#*W%%-2JbKGWu%(Ky-Sf@;L^Pw57|~2@*9ue+w8od7fDP@6p69Yy+FlABk;lI?wKl+)0a%-_0w(q-#%DB9$3*>t2|42W?$)BvH#z<3SfOvB_2iYh_WSl1fTay!&4qNLMZ3$k=zMf8!t~9VT>nijv5?O&%f|bmz1b3o|Zv<Tr(qT|ct!e?+!gq9E<%8t5Pj-?vP255wgPhDQRsD=M0@%^S(_z*_UW--wLZ`(0oG;q=$WX@P6h+iJBta4Gc*3I8@j^f;9rlpYt9F}ZchXO#pEL{}fLmsK0U({Rfk&AeISKi3)rq$idb5LP{a=pbgMHJ0{D#hW0OsqJ$SF70ZF5_a2917iHTEK8$^q}MTN@-uF4trp%Ti=jwHzN^%vez4zT!z>#veg4YfeV%?y19_*;R;#tQ?Gp&hPRi|NhdcFQToB9#SWiI96T;%w(1cM`edJPeLCw}o^&~O(ouC2sOd~|dh^BFqcjfx001Bv;?he$tKr72(=sz{H+bYC>J((=#fwg=PPQJ)psuhIzQQl#8H@9o_&Ys*BWGtw_NM^|x;N6mE_W7eva-P^*vL`NQdM;}d6=C!LI1+--e8f1UPlp%b3e)~C@)S_y&_@@Ll$d8d-|%~{5N!L1F&899FCD|pG@k>%<V*f^sHi3!UCNPJ5X8RG=!mVJZ-o+5MJ`f%;l%gYeyD^xbW<`ix7eRSX-sZMthGkXNTGZCPYSJ(;MGh~ca(Bps_3{T*sTqNYHbu-K<ca?w&)|Fv-kB_BlCwWKP9z^aqkrR)lbT{MARS(+;@uLc%-h23KSDI$?!bqZwl%OOMacVGS%~?XqH4_Xg6`VXHC~=<`Hbz0VDz=Ut7yKV*HA^Ys1WyBLYKSB!^?eX82)$;1G_eok620o<pAzyP<pc5cGX2e1?H9t|eT8EQP#If+!w*j~2;=VtGewNB#=7V*=5DDz~F|nBtq^dwheb25~4`Kia6w_M_(AQ_2n_CF5S8H4RZFNJ~Hv?IL$yr~?CKR_Pve$c4JjgiqQ*tv+L$r!_D0FT`=W@{`lx3mBOL+|Tq}{1<9$m4^rs&R~U@8L0g9os!sIWTmNseT}`3+ROQ{e)f7*a0TUb;>vi8n}I@$N2XAM)55muUE9i<J*d46k*(WCl>+#fdT-OEAouU>|4gkG?;UhLhbR@k7T4?9M;b0!re>zWpFs(z4K2Usi%DT*36{f2G3*^BaH$GWYpK==6CWq+6bZr_8&E|{=nI_Q(Zapxd>&Y=cMd*i%G0xGS+>9eSylu~zOmER-6yyt$6kO)NhSXY#L9q-=3w-bnV9*IN7i8V=eCr^4zhK-)~es=;dp1#DGG>-dF5WT@s5r>baKTeF+dL=AKS1A`@QxLV2>%o9i)GXQ&hOBaHr8J8R)F0W}q&|Mme#swumc993-p%%ic;@=|TV<L(zA&5tuwdEi0p8t$ivlef@5L%TSQ7!|d+QZ8|9fe8nZ@*!d#SJ~ysYqA>Srbx*L4!{{s*+Aj&MnJd1DY|PBe;Q6ZeuLgk#AemCFFu^2E61>%b(LW{}@Ii(U0(aX_Xud$989tiIaGPwSmwdO=<~Nw;(Ck4wAu2&0L`#e+N)hNR_hV|uLQ4GQI$hu>TJsVF#b|3K!gp|ciSgAB=&kE?&te<uWe_3h#fb82{(dvTvB25Y+wO>hH|WzU&Nizj;?hwCz=_E`_EYaT0Eqcg(c%@U)xWoJ^FVro1Uf!&OaqgL1Zcx8qE2cOS*iTGKT5}vRe%X)eJy_0X#Qh{T$|a4{ZF(jOip1j+@dIY&<?w0KkMTh25hEpWeZUZN@(Qu=b~imuWRUR{U5}fVmhxh-dm&P*QBDVp`k_?t@mSl6T-+nM5oyAaJ8|6uNXkDFf^$J{do3?wYOfJ2KUmY$+~c8QiTSTrDCX1<eG^G?b=n<^+s~-4u|%jipFUcenZAGZ<0l$O)XzIRd9pr#td3Rp5rIn`jXz3IL?v%F7hH?xs!1pp^?R=!pQnSMIXKHPg$v`&y(X>)Oaym2RT;~1dmPAT@Fmf^u-;Bkv*aJ{igg6<a|@we#<dG+G1g8<H=fT^Bg%rI%OCs>bP3sUH>?_A39Xn@ZtQ|5f(+~jvRu)x0Z+Pev}<~6!C>U!s_|p`~ma1F3e#ct#>LmjR49tp(Z4bJtef1^JAFm@s`OMBMlfzx%50BPvXHOCWY<?FQaO2gyo@VBk;yySNEW5@L)(z_*OtlN9ekfRbQQJn4<`q6|79!1S=Gl3zC-GS-<+qe~=5L)6Yn5VRit~h5{fYVrg$9BcT2gm<-&wmL}&V%$v-1J*vKq(52;bxZF<I((F<a{sXBxFqpefG5UE>?<-0$;7*hzE+Zh@Z*-(Gh`JAc4p$uVV6NpIzTFe2<<qvx^?S#Vx=j7QASHr!o?;nyF_E|7<_pz5Y>E;Pu;@P$0M?n#*8gSbI?E&IR(DtY2%n6|jn94I20=2*CNUCC)HcT}yhdcL;3SorRo;5#ILmlAZ)IdkZ&o!hU%<LD(M)w0MxqqD=Z$Oyn(Mrj>djHqvAWRd<LFs1serOdTkjY*1K+jx759654Cic5yM~kZpQ(d>ca6GHcw07-(HRqlLJF~#O*Z;l_Vx*=gsx?BzYBVTPfvUQQ|K~7{{mXOoGnTM<MmecJHuANT_yWR;lW>h)GRbMC^)8F%-ruZSP<1DQ()oVmm40*g2@Ij1Zb{$a~UXiQG*&`^pN>e7(+Q_y>#fztN`J027R2;=mB@C%$f}~4I<%CJD3$k<_s<SF8fS@MNi7-9i2%$&ybu?<^fyU0_mn}xepV9Ky-{Gk)Ftj2t9g3`aD68ERHOU9jX50?S`|LJG?vEB{33D`UfE?P)6a&)clU4p1$X`VMhiW7%8T=)_fzLLr9aiJ-rny8ZOWAI>@InTPSg;sdA_lFK-aK={679{nKgKV-aYneXD6hC?@b4YJp0hpomk>R(>(l-TG=RqTxS>nMZG+FjrhW(V~RWy{jSM@UYDTE(X*R2bZ=$bxfgq_(9*YPx~!%S+uVSP*ze7W<EhC$w!>&yKqgo&AlkLxJ);u*s4sJ7Maq_<(Kj|l0{_r-E?B|H0uziJ{FT+RgShF9gJWx2)YLIXNtt~VQTTtLIMg+4+)L&vRPZ29_$l%=gVw13XX4+I0UYrwb*cs6g~*kwqMa-Rw2v1mC7P2<?8PA&US5?DwQ(vb((ceWE~^<)Ds1Xh}t$-sfHdKR_-mQdNA-?3CBT-1artygF^ULj5^YcG;`xkwyJSZri^BxxW0BLhcJiHOm=oDZ;YF4od{$BMi;cl1v)wnR-xQa(in9lmoB8vY670uZ(3PEPVOU+jt5`xWFwxLeQy7E9P9GJFX#q}T|5MH2Kb9=vpE??WgM$4$1rN>SmLqh)M~>o7TQ>{n-f!dFrk*n8YVY{ff`!k;#TZy%bl4eWLpNsgIup2L#J_0X}_f7F=`1&bg{vrwBYy7QKsQv13b2%1~Cx(<C0mYc_Q42D7~0$NYkz;<UG-RSfF<{$`s5UzFJ%d46#{A1<N*pGK81M*XI!Ky5Alw9)>lTm!*<#`yWnyfN}F<xAvNaP%Zh#4%+$+w={}c0o}uUB8}Ark$QH^X?;B$s|1ckCN03Yu@|2KHyP}j%<I{G{BP_NLmc-F!p32Akuu)a=cVP^xXS8@HP$bsji|Qv5{6p*wo%dmlc5CEO?qf2FIG9LjzMo=ufp|jy4!2YMpy}&d-B|_+1d0L7q~rR$DqlJmsRxRyFLc=L#{XJab7}rDI+E+syHzQbaAgj>H0=v2p9(u^G#Dvz<`5waeF#_q)>o*;J})(S7KcFUoXK95y&q&{_INk!s}<^>dzHjCX&^u!D13gvt&2?yN>Nvv67!U4~~p^LTB?&gXKBz4i(;$lln!In$*#A!UD4{3}uh$8_A+a$Oun)R|fVYrv1)8Y>^Atra7WM6Ev>e`Cp$X$bM-Mw0a_KsB)C<qtMVstRcF<G8p~}WFG<_1;Yi8;SZ;ucASh2cA>P6C=rHF&0V4~3`5=XR>*B1i_G}trKYQg_D;t++N~%<=#}4&Zr{xgyPXQuxkkmtllf`!BY{vF8{q?nmNyVWxUe!EVs}UCEAvj=mZQ(faRLL#IExunTFG@ibZpB(l9RLEW%V5Q-P5dS;etdBXMwMGVqg~2+@s|he7N|$q+CCd&Z?gu8XCFGZS~-fCxl4vb-}ipC6u&s+irdo#I|gE5uVH(u&%Lo3wo<oWkFIVf{njWI`L&0M}t}=`}Arq9C_K6|1fen_a6yE2%!AO8#=p$|M4Vv61)PY7_dsoh5L)I`M5W}LFjN)GoAdD*oSRXaRq6j6I<eWANSPPn9%fugdz6FTpacZ8YJj<{w!GZLb%=Zu}cc{vE3$L695l$k&I>6OiO*alP{(YBy-qIdDoU15c6ju1C{N$E~q#Rw@vv!vqtloOE^-#i7g!&_P;v(Y$jWXR5=`_D0wN87XG<FgecKXCzC*LK1eDk|H#9Psh|}~;?yurkG6ST)6_f=i%X<?)Kh&7>!Wyh<d@ng4ogWiml%7MFBjY!wi|M1(EKGGMmVlcYqKN4Nv8y#+He{K`EOS6MFkJFE)6z~LP|L56c}__SyL2Q$k$FpBH!h`VEU#aIpbWIR+x-pX06=9THNq@UtNXTor0UYzCvvbI231}lf27mF`dIaqgcG`nyb}N$)%uxJ~UVnI(E<%3^XY?O}^k#0DrZS@i<Az)Ju&-)1lFa)a<3gLz-;rq>#`iFADccnKgE#2@$RO?~MM6W7)(U%dX+c|FNHn8W2g^iX-v{gIB%ru#pHIpoza)rVpGt6agv*DV4GOLYLaTi0DW2#<I4N(RuLI>#$h9xLG>fSrZ}m{94pS0CtS|f|BxXtp$#02d6iUPFL3!D<SX7-SXl^&UZZnhm=?aKe+s)VAX3kgd<*>uNcIEF#0U*Gb;r0aF@8BD)r+VwjYf6A?YP`T5u6At_$s+9?aKQjG=4ukySU?zro<Oj##<V$nR)|NI6M>T0aWHDs_bG-anur%3&9ZFF)ao!ZiN_(`n9qUv4~ez86=5C9>I^FgL5rKkgLaO&A=J8bXha6PN2p7!H-3m=qDlagai0N-2$8akP?&iafhdK#A$EW3kS7#nA^lQ+lpn$>7xv9Ydt7y*6pHeHEr4G?v0csx)#!hmv^|Pi&VEP&}p2r*1-~bGqshZh;@ynKslg0f*wVc|9Ch-XjHVDX5x<8rXOM568$YA9+lBy|H96mqfmtaVvCqwbw(C3YwV4{9Vxvn53@>WN`#m1GW*hi8u5=o$VqWrr1#VtLrEimm<L^)}fZ|NE=(*5W@=dE9v&+F6hv4k-J;?SUC#?Myra~+XB3JTGs(DSP7esF*^9?Sr@yDx@t+O^)e6*mXQZR=^F9K{MBvXorhw0TiZAhBPp!sN)1I~CFv!uqW5B&O=*OT`_m@e<cWC`n}>@)mgFKAXfZ|;!N^LeEkV||!(Yq`4ph+GJ~bgWp9CpUlNsZwg-%$pdE2}%8HvkvP_M<(ca(qdmaB2rCR-L0&`*A%motXe2uYi1E4i0$nR|D3d=K(D!N8Ebl>1$1a&|7ERqO+rc@Seb;^a(phkF&_m)=MrZb`LgltkHvRbheop^5!Gj^T(e;H80c0TJY{=^-|c>z5UIPY3wu<@)bmrJbW;Ut{~5ksM3vn==8JJ(I;EnYe0^&^N_^-qW+UImcR!k}$XlkN~!%k5QIXPNDvr+YMwMEYcwjmQ=wlB<_C`9ufj0y5u5u6L{vej2I$VfzhQzYZB7&^3YNi6B_h4Peev-cGmy-1D_!X{D;pZ!sj<qXBZyQ<dQYjO7<4@UPFx00x2$?xLXF*O2^4xx+|nM>SCUA%u~%gVZNcy?BpKf0eyc1aMOrxbu91D#aGB#%W5<0T)%3O{{N;tNFxB2cCmt+Hj%une2Rh7sx+n(7oWiZr-yX7GASYd(*)P8Xr5DBWSO%ud^d?jj=+EFQP(5%nP#wvYc+ay#ZU+AhPue#Yw@7TvSywnOb3!*<-i*TA1+pFGzZ)p_(r%0$v{U2ocPo_Znscgd3FU?B?Z1S!hHm({$jJL)(YUF1zcuJJp6O?o2&>`(o0);5VoLSsab5_JC!C{ln%gfFjq^g0isOXVAP&1Yzat3c9=`9S%eaLNlWhniU`>|mLFUmmn@ojHCBmAsa3?aOcm?atP>DmRH!ZFAdjsNJPF>wTnh+nyO#Y{+#S+u+6;5TT3Gca4ThC2V0g3eG3!H3A3N7*c3n>&)@VbwSiXy%t=f@t+2#K+*gh={k`z!{arPVTj+%G9&1ravZkmIJfo+zIHNZ5x`TV2IHH-Wmox)X~7&fbZxsVUQ@hU{33QFvk<z#YyX_z>5Dct<cc@GMukN{X{w7@#rRgY<%9?74f3J=k)$dKlo5kmxH^OXs{HuT5iwQEZjjI^weW`Xy)5+WW`z<VA%1qNy!Us16qyV!G@`WD@n71GRzNQto3r8+4^lghkc!N+c|te?<%=Qy6s(%tTYvOn&ZfD(fIg!l{b>w3|v91GMHb6%)69Xzmj&H}3<Jvp?QI+&Tf61+YYMZQkFv_!UnbMls&vGOE>d4P6Dm{Lh=1e1_Timy6ka2$aD0XjIAf3O)qSykcjhQYx)M~9q<mCnrd-_$0Q2#)^gHYa<47ovb<x{l|H+NOv@Xw)<B)FV++i;3~kqiib;V>ac0@#!sLJ=NKswmUUW#vieF!vz>`BvcZtkE-O7bt<;nf{Fr^I};2oGQHmrj})dwXSSc<8ukGGI5V2;-w>{)<8_5i)=i37;m~ag!9W=_)I1sK$w|8Viast`&{!<hJAjuttCH`OPLIf5&^PyPMD<{djQ25zdp^IB)3M}rP`!OHdy>$e`?;bXYV!Op+IO69-kNIlm^8=Q{`(&+WcNRTIoy3-Gcz4@Zn8cwS(!~v+nz``8O9X&P;uEhDDMU~t!3h}{Bk;jl;-!sMD`2c=??xtX%6`jWMZDUk!ic@(kg0gTSy1#3wrsCqXze!%6Esxq2LV>>iM6N=fQ@GYV+bR1D7t@8w=V1ORzK1IN;w;CB9`TnIHVQH10OCx6Oq2uwJ8BJ4LEM&ykv`wMDGFYl;4e8Y{4>0aRqi8cyq-TG^3pY>~~H@2jm+nbfK}Q>5X_1g8HXkxCJ}u3|<YOCdY=m=Lau*2Q(}3g!7~FbireJ((z=4p}1Af72MoD5@1RoB<d*ivx#IS5)_!CBPa*a8L5hdMl65nlC+CEM%%BB$SFz{MFpY?loGIYK8cI<BF#om9&Vfnfu;kNBQqDt)WQ($a^QEa309}KuZ_q|5HPTFvw5(aaUWJI;w4Hp&o9wRM341S&*u*>F_VUVyMn4CR%a%S^_Q5Qal*~8u0iR#X3n50CZqon>-}skuFH)te%-;1W8PMP59Aq4VM!t<EZHlreY1oV2ur%s2>)pl^81PBSU1UfPC>+EbpKnA6+_UhVS-Wicl1f7|`w_lf^1g(ASrf+9THd5@O&Wd;2jI_lG8a50buEF$D4W@T3`=Zf)AY_XEy1dXoBE{~8sw$=O4Ai(OIYwR_YquCI4#l`FX5;cG*|0#}U+?I9zg#Y^uCRUMa+5l&d>0ZD$o{EKEVWEhbP4k|-LFJ;w#Is_eII0u7it^*|RUD9FJBh*(1tqvD26HTj7SO8O?!e(^zX4+V&{jnEzlL>%aIj|?vHaT=95XKg&xy_81#Z4L?4%!ni7<CTO$Ui(+@2Y9f^pc%D1Kq_{+BTkCm_K|VeQn|n3iiCoxO#0*t=T!n>uH(i<MoPD%u4HF-OCYy(g{S1e4(F3OM~=)!PI@J?#y!LW9?oUStVl<w>;J5Ip+bE-&-w#oi{ho<`i|~lSHKU3vxH<=#U61uDyyd;)d2JM+j9BDE4u}Ym&NNkc!xRIkXY~Z#u$}-~_DSam8@VP0G0FD5AHbN1Qzc$zd)f$IBj$?qdbg7jYSdJ7VPg*pbMiPHvSM9g1)=P5s${BSd8KZG~MzC1Xntz#w14s4GmF5n(|^LRG58iv60HS-}O&6tX#QF_E<od4;$@ewyI0XR~=31V9j~x(>ya<r7u(k%t%-=&y5b$4lVh`9b8Vd9bE)D0GG1T*Ta{AQeM|yWS6UTw=dYdy;Y_^G`so^7eSiLFkA`vS%O6HT%dMF);Zv2vcF?qu{J6vqk;}5K?DWxW&T6J34}t6;{Op6Y47OUZGA1D+YAtFn}LL>|vB!<~eeTwciTg1DRMsyB)Ti2xA&S4WmyvB~yJNIX-=mv*noR@>nxm6{nT$O4Twp9&vxcl|r}bXunxu9mZeghCgsonv-Q4L^KBEnfC{5isS-lRXOM?&oPU(_Vw0g#dS{fb*v8j(WQ8iC(~8Qz+U_r^poWX&2=>kFGbtdWMHa9m(_0%RpPm6mYrfZgY1DQj3FoWvN{a@eCseFECd;2dD|+jZ|wuHIvP`1B;tYC<+eRnY<^NY0q)l5>XL9j_r!vzYZAyg?pI#fa+UmKYZcQduAdqrXfPkLYA&Vsi6-&Rmu}Xr>Co0=9U(o$6g^Y_$;Gfi4=B^Zm&VTBPSAXNsV>BdASnIyBFWz}8Pl2`H*hH1iFZTIDM?}dQK9Cg!LW`eDEc`u7M)uL>y_52(!Y{9y0Y9W6OTwdS3n2vH+b)xZi=<KE-oO{Wgma)qSn5$tzutITex95^EUS;4fRN;?O4PGd(<`qv?Jx~BK`OKB<--6dOun?irGOe=wuu#ovNnFnm*Bo2z0%*7s|}!Rc@%Gak9Hc*%UX6&0eS`ZG!54qEKz4ftc9wSs(;O@eOs5h;<CGeN24d3``Zz8ncqOB1=mT04X~Qq-W;0gq>Nk4S9ZLDSj6^Y5Qp^=^WyhwdcIvj=F#2CvHI@8Rf|o!g{HsuaYyX!q=1J`R?GC(<7(2aSpweIuda*b_v=q(tMdM5`<g3Srr597zefd!~!kDf<`6P7AVtrj-dr+GWTcJnSB4GuMxr!i_#<j)!z5ledxKI=3<vRRh-oUp{~Dt(UR)%<`(88duCR*kUjp$tyaeULvNF?4ZdIVH0+Df)&q-AVD&yY20wT|KaVP(jHg5;n{C4*6w;SA!iHXvnW(Npo;VqeyobTz5G`IX3mOy&AR@S{_|xQuilI&z**OG|sE2M|UixhW4d}Mk$WZY#jwH+S7esh7TojNV_Gcba_cZGv^poU`tNFq@cBL>~6@U2)N(be_pN(&#p^i>sVe;x&h8FHpM**WRz$^p+WAY@Dg7^-xy35PfMM7!!lD9qo+}VVto(y*#PZiIokSkfoxw6&P6sGY5^<Mz?Btfl}i#B~I>f&q}^ASay?{2H!rlA|9xP%XM{3V((=JsvI?RvWE{cZPJExHd?`KmUyRJg?P4^i{|VcT$Im(63WawkuRh^t=h<mRhEo&9v^NG!joLL~1zvUSrOL$*6sw+1#XwOn1@u#h_#pn>5#jtY;I{H0$0@7%Bh!kwoUYYn8;iE%2Y)pj53ZDen_ZceV*fZMZfdAcPJ;2F;=I5u`|2yDf2u?JWdPk5x}#K4{`7}XP?j<A}E(pL5nczA;w=$X9)kpphrbD@#fSLgO2@3J2pguE(a)t4&PZWKIAt~6!yrYrP&i=s^qp;2|O@|Zoc1cj0Gb*1(ANZUJWQNh@Jdzen<&bdJH(kCMwu6{BeOU)4f_WGQanOm*=nAcFN%Glx)>jUX$1V;ST9fyvAFK;rj_AT-DtRGV$6kXeooR9lpt94;$HX9F;lRkk&#tzJ++<$BLF98*1Fw=UaMDn&O)mBZzA}BD$ZAC_s!Xz+QSNttvKrDJun3}4QQt_g8QRp<<=+PnX{80DDgwy?nr|#uZu`3}M43uqI9+NM4V&cJknEYNnEGE-cGFgrwBQ1aM)BqFoXn^)gC8b)f2{oXM=eDGcr7i$t1zi>sv+Grm<c7lafBXFJsnpI@zQJC~x8MX0GE$06Ny`NR=o70ov;H#}r3inrJTE*!9%+-B87Y%0rnaaVi)`Br8<X~vTzt~8RZjW3wj*a@_&PJ5Vua}?h|K2w$|TH<7;n7fmUw>r>Qzc%yYvizD$+=Mk6&03lv6&B*ar^R1N3vn;(O@3!f)Yk1pk;txE^a=;m6t>l)IuYU9ER5F>Pw82R6DpSXL(a&ihMMkF<_3knmO`mJoMzm!O4TqkevO)}MV+>!B0+Zfe>1qad}#F{=FQX}bv#1-S?y&2dbh`IZR)xdbm2r88K2>aCC`Ok9byLrfMfTKf7ROGDw?_}n`Zm<W|W9l`5sN!lzcbw%h<TbK-`li*h;9YJQfIE~D=b)}Z1_US$5Q}e^HUJmW2R*D%dEg+2?Dy91z^AiS*CJsASds9#hRghCQLZ#2F<!>jJ0Bj@)i`64?ro1rnq+nF7F1xTn&yqru2Tng)qj-%9Q0J9jq1tbP%842dG@->UvK-B1zBHGQ8w`uVBYB<<J&kKm7xZposD~?tY<rmUmK0E#jV4V=eSui1;d&S<QetjA##u@$54D<CmTiLw$J0uY<(;VYm%3CeB7#ssH$z%oKdGt13)<tgPm$cu6SOQr68ur~SLDMQVCgSO>vrw1VGm^|6+k1YwnO4%=V+bQixs}nEUKH>ucl$)qlY9$XE_q5xGi)je}VI5$3h^By7vM3Z%zqSVruj*-!6U<WX1yA+u`2-?3Tu3V;&WVGbv+vcK~OdJ+O1Rp9Z2k&S9@jzkEo_0S{5DJApO>zZij<GG(;1Wl+h57ZXf1^rc#s-=_$s<{AZ&ssEZJua7yd44G?ElLs2*iav&=%{bas!%QoDu;hEYH@dYY{!VtHZF%X;CLlLW21Hy^$%nZ7mZELrday|hU2VhRs4dv+;T~{JD@t>`j|});p^cdJbtkol=l;kh_%z3=l>WhM#AE6sF`5aTI#)W|BG_h4&y5h~>(FC~{HVR}`KrH6zP)C~;U%Ubp#{Y=gwbFmdCp%X#lIfZfLHp|PkVPQX4p7;`Xta#`Tq;iyuk~qqD$yEDpvF^zdD<!qVm=JGY6`v@PW?<+fHjs5w<Ii>8QKphf7YGZ(1VZ&+&1J+NAd>P`nZ%msEAj!RdfZtiPF*LdoaQz$>TrC4swhFmV7lnmexb<#pz54&aEymd6I0W1pw=4QUt0LkmA>%o&hZ+(SCR<uGskdHwJB!6BUk2Y+?ZP@WBkt<UCl=$5Lbx#ND#u|T5gY7bABQ@8P(xh>&ClTqv)mwEE^C@x?Xf;TkJK1NMKBIl8;?hNG{x4G+sYclP_;gySoKam!5Kyvd7S0ZXCh-5Pj_7Ivgs=Id{oq-Y?<#NSr8BRJ8!cG0ROrmcd>Br?3t1%_9k>r(*YwVtDn?T&gHhy{|fyZ+#Oi^vMRCg9?L%36mX{F6Id=;0$`Z6?^PAFzf+D*;$ZWVfB*rB`A>I};k$C0bml!9}*6`La6X-=`b=FdMI(Z=q+OJ``aAkqE7)QRtypQG1VgBX=hailZ6P~|9!NdapH7k#H#M@_;blJkt=ArX}Bvkudpyuzf*{vKaBO7PJ1C}y^~7kg*Yc~S0+hzNZMu*sO0(X1qSUY1Fxo&ktdlW|JBb<PK>@P1dXUWBY>08M+jq`gVDolrix11^0T9hS4#mGjYFS4x-xzbm1{ik?wGbT6a9oU>2wSM0xWb$rI_`ICs*92ZqVSl?8YEp#5IA>f_v2AHWtdrDtL37kFnnRY%RBC7xxaC=#gdK!kTRM3=oMcZk|rp3EIDK>yp?+eTtvo9@|KO6le+WI*AeA|q~2ykz&e2g^3)GvP}ak=Br-_J|~9AytdcZ2UJyO5~9i@E>t@=Q*6)U-+V94Ue!y^~~;y;88;r;IMM>q?2Y<ETvgei@T_xonq<Fkh+1BJR39>-3YkzN0X9U)|3Vlt`x5BWeNbaGt%0u`K|;-1x;&THx%+iV2z*XxCXe9(Ey#`&Q!1Qku4-(QZivWH-<`%NOZzOQONRH$QAo*x`k@2T7-}0LJ)(RvljZi(Mm7>~9B9p;fI%cB!iDWwXmt(fTVQv;)hDb;+7j-tsi8yffdChaB6t1)eKd51;@5)QywpQwtLBA8DAX=C&1xPH|cA>cYUBv<gQ1BsW7xRnH<23JB(AH~Otm<mTlCj_Ajeao2+PfiddH6V#@$>HwBu!f(QMce-P;f2(_pKGfG=sj}EHQjvPoIAb{z$Af<Mzaq0rYpEG%<Ce}#Ns2NqY7<Xmy3^f`1p)^q)In3SLO#<6${-G}1uDue{#Z$bX&tea#unl)_ck(qy)x=UZN9)1ML{?9$E;h!^b-QNesLl&c5H=*XTG!80t<FPm!PSgd>00-b>If&Wo%Lq?bJ~4rIkp%CA8ndRRJ?(6jAB>Y;xOk=~C`VxJBTJIV^%W-R2}oooU%CE_cZfUXuWz&k5q|7|`mpE+3H?STI!@fcZ)MUW}Lz8XAPunJIk#Mz+vSwtHk1D$<+aMf^*<j9_HSPK{{El;-?-Rl<@_U+NHo$-nz0*rpX=6$w8pOOmWtpig>YT*uUAw*5Rud|OF%jOlSwX!u#{ilN$dSQiZFA6lvDUSx%VvF^HTd2ovs`7AvEw?i}1snj_U6kmLpqx85meGagpJsf<Ssk<eY5$t{ft5PBl6b|nljNFePf&k$Ds(+ALj43a(lC&2|62W@M2XHrKfj!x5_Z;1O`!?rcVih_%-A}nX3#r;j?@2;mVkOFGYoQHVVX6h>Y*)t610}Him2}O~S5OX~|6N%}OK>p?>GYV`$YMB%{7M{wtrsAsNN<{x*GK=ToWA{2q`4{0JS)6Z3_dc&(<N!TVQpJ63+^se6r(U$Rp4fp2L6`nh4W}}1SNP15_-m$l$kq+>T2o2^TYUPKk5MGSk&UaWKP`Vg}nalLJcjvZ<HnsX`UM1=i(M!Pjm5($<ib=b<V;uMoI|k>mTt!cj_Vt2_+>NG9p%jF_bO5H$2PC>#C^X^O~NG-KLBVCn~Y$#@{IP?KL$NAl;=*R92HvRuS<Q^IdZB@0a~KKaog@uQ>szKR+DDj!l9C1z^2l9CdYx&}^l4i_wVhRbUnu8U6uW6e#UxkPZ)*Cx$mtvSoIwC_b5>>>Oj^V8E}^$?%q`_I+7|M9n=<zo_7IO{A~*hK%_IF=sLh>p5`i9A7lFVC(fAC9-(`kJl`1PI08%uZG(iX=ez!0RUZ9$;aqGN#yi6d3@o?wBz^OknJAbwv{6==qZBej%_PM2JZYf`US20FrdeWI2b<$-u>t#u9NO(n=t#3!@F-k7><VSUY|qz43T9xj$(IeP}KBz<?4qo-t@cs>^6wm8luv2JAg;zW@J5AQ$_7y$c^=U@NlpuCkc4dhc>2gykO~oi`Lhp#Z|a_pu>lFm*R|AWwUr{fFP7_zptPE>|cuO2Eqw)J6o6IE0C~h+qGxet_A3fh-yauZBq<`Ez4s~%moF05JcBdo&<}RgFqGcP_zeKM1|--f(%(;`Ffg0oW3qTz-?YvuFR}dp---DuU<$t9f!Fg=#>ktQzpe6KCoMcr5xL=rnnpXX+E-<2IAKLP|XGbKe+OM<TUAUVbYTroy@Wz%SF{Z=vpod)PE+T)rGJcGp35y(u=g|5l=|f!w^2ujiRVUh|`$~LSB!@?c~iRppYO_$7F${4#J?+t8FG^-2N7i-vj~I`ak?@%H=B=$_C*m<J@Qk1A7WJ!4#s@FH<{FRqKXFT9?L!YLq+Q#^l6zf!<&IH0q-1t5bza>-dB;HlRQ_NR8ussxgd9GOULeE>!;UM?*vkR*%rX{UQXfJucHTP$(C54+~^zmZKrsn0Qm!TKV3FAm{>A!?e0_04;Xx95q^5zSk#Yu4ZA3Yn5)V0Fj*&emgKjw(;$)K(4&;wNqOyMcH{zrMo*~<yKwN>Qjp%+5-jpgby4tVb55<;<iO~8EgI?Xkpg6??l9<c~G6S{}U1{2kwq69WHLW(Q}hB>%W38=w)(7Ig9Y!Z$_yaJ2v6}JQ37qU({id?l5aHBTT9v2vUo9+3u}xry5Pmd00&PMUUmvdnua%HJa;$KC)K500p~#?{igLB@N@uH)PfZ0xA7$nFt{NN@^h~%U2N$RX$THFvqPHr@SXg!i1DIXZW(Q^<I7OtV!K0`f*{cyQ4N*=!LEkO?nLV6Z~4E-v|d(9ulwr`SvM}y*GxOyrQe(N?_33ba~kS*;5)F_%Pc&lY~IbP6i^v&~ha>ed!vBFzU4M5W|3ZyWGkY_yBf0oOMOQEqV7rhjy@2wgl!((NRBqxdJG^+Bt-w?BLX)J_;NoMAJ_d?PY(_kd)n*5tjtjwJ)PQ89!Zbm>m{-x$=n8M&=ntWE6riq__uuKN(&sRf7w`FUg?cW8Xo$JrKmGAZz9<sI&Zm*W(T~R;huS+@E04NIyN#kunqE+wl4oEWyDE+2>`s<HNK;1Fz9cloioLvK<@&8Hvc28i`}WbAmGbL_jw8xYAKU(VoI3+Je$2W7`~R$}~}5DbO>qKz?%~Fk1I3K?m5uI%Zeg`wWQZ65^Lgv!uI;+fb6>XCFM-?~)=dL*fYVf6U*tm5bSSn9NT~U(<Edkz%`Oqo1%|S?Y$PiP*;<GOfwBU<(8~sd!UV-$Z)6{dLM%!vwMoaQzZAMXltYQgN#DL5)gv4qcju9R~;9wh2xUO!y19X8xSRHX;K=e33TYYfS<K#g@@#);==k=uXN35&`QD)Vk95Z&+PhgR0~|Fan8o^i0Uk)ruilB~UJt^dtq;+tJivO`+On6s};6SPMFd@mGj)+X9S%D&93?>K7jcWfrpEHdyC?%->|Kmk@;iIQ?u64DcV+L@5Yps}}(P;DgaUUNPD^ZAhq2AB7yCSV=sc)RE^BtMC(wp_?DZDrcmwufCzBkf!5Wa>8y-X-`TF*SZe*dJXsOsq`u7sN$V1$~2<XCcgB%>f8dv(i*0m<uf)uEt2}k!>Lu$zJ<Y@WX~FimwY1f8J+@=yOO|=qLcaRl`<XnOED4^<e5iI*aD9_$33SgDSbL@%~K-xJ!T`doiKYhVTPhZN7ZLWKgAjE(5^0~p4NTWHP%dJs-Yd7O|V0Q%G~TKTttT&$s%W~4W%lL)`R|Q1Xuaft0^sh+Uard_A)tMfp7@S{#5d3v4Fu?6rQ9uOU0;UQBsR^V>yui15U}foDsqZq?vZiu?lZVps@e1^fezjC+j`70q8$E{WGkz!lLVs5N!lj)-?S=JU|-D122%wZnSHSRU{lTC`dIjiWI!%aqD?mIH!&ad)kP_%e=Lvr+uacdiZpZ`l`dU>>9E_bh$;NQG$bxnem^csvnh-&oLmUM(Lv;VFk*rNx6qGv>KziDgf=rLP_V2W~J6~I5UP&e&9D(jo^@DnzAc}rQmH##|DpA<^=cp(8j;BJu-R>Th1Zjr}4dX7|PmVO7D$ZV2u*TL3tm1eRnQ@+ElS$&&G`E<ghc6y<P{!=L3*LHfBcErIE?YjmV@AB6bYK2w+dW1jj!T#K4)AlpENtDj2BnOiFHI^xmeHBdTKKJH6#ZEi69lhh7J24G~JybKEpANph{ljou-3QzgjI?J07cY$|5@CKw{C7Nu4MyS!P_67C9IA!lNsou=ICXvM4ArvPEDtdCTb0d!h+uLx&g?uS}ZiqQvKDYHjo|CUESV4r;O*C>s&g}Rn!qXEOOFy77(!}Qqn=|<;1n;rNraICF60o0tv?MEIA0rDSB@)4v2!YA&=uV%u#VKJoySJ)0}PV{E#9tdF6Qi|%o)*(D~S5rf-DJ1{C49?fS##}2NYjC_GzBA>vly{#+j?U$UC(;*vJHIKlz1e*4(twsJUxDE)lco^U=FdXp{4AkKBKzER%!&HJ@W4UX*($R6zJcJI0Jd~BrWC`{cJhP9k(HZcp|ZV?sI<VjT(6|i6+RW;E~wTBB%R&+Ce|Hb0xbu37x8y~b{Lh_@v}>oO0A?V>$u$O58yrPOW^IJ8f2V8l;nT8w_|qGs`uoBU4>`wUT$U$^^awTqZ!yfF1Qk>bSE+!Dz&-14=^}{YiLoXZ>ppg4(q!*Z^S=l)i13TDuB=Z`x*4v?yfJN`M)TV__)P=MzLjpR8<V5taM`WyFC6o{-cQ=4Lr~g=EqR+P{kxi0J~>DnGd29>TFTE<wC6iPc-4IEFfsX4bfNBFn7@(Rz1mIkY@u2rhlJB2MyI_Qm$GU^ZNScd#JAzLc}#H%AO+?e-A{{F6OLHSn8(7lIITEx+Q<1Blu~7FUk~_R%$O|<RYFkZAh?vXAqk(m#Uc6Bm<X5-N?6P$zu}wfU6-RSt&`Ur*moF{=}UsPvmutI)#o}E_Dl~4=}43RsXD|Ujq$NV)+o1hAa2d4EuM)ddBa#2_pjqmG<8TLNX_v(l<CpH%Jd-W%`MZwParzDkd|h!nf#kd@EMw<$79+(KjCOFzH!FuJWQxzDbMjA3*y`?~0}uVe;;F2@)w~UE;C#-Tn7@dluv{nBw7b$hE|&-m*-M%)0+#f2?xyhNs2A0zzkd03FutE`o!S)Dxe#uiA}A1@sNVb{iT@gS5GNh_iFsI$v=)GT7qUK_Eqjiuyu5pre-4Hy<C}hGqRe5{Dqw5cCyL>xfTo<tLTFL`&Q69`@Caf~UVV8Lcp#*THXjG4|UTYR6W1lzxA{f_M$`3?AbUHY8U*#Y=!j+4k9=$z&<z534G#nn@dOOeXE99ZsBW1s$`%(W)5eegOqKNpNIzq}bkJNYH7LASP%rR?UU#Q_-&5I^jOn5@0Ni2!Uwx=Jwz{R9?AF1?0DR67$Vd>6v{#Mk{WNlqWCdn=_KKjM_=4Cf3yCXC12tFt}(@?mV*6Z+6=^U6FwR-;QI->P=q&A&;Mazk2_U)Jkwi4_)UcrSh+BkfOTVaC6!bzqoaU+p38%1ym6#uZg|Go@j;&OYKbRgj(lAy&sMeqDyoq4|gDF@zX8;<EC%~;vFfp9Df1}@^pZ<hIR@BN5LO-3e7`SmMkNIkd7%CnL?L6AUJIq2~dWUTa8D7T<cq2sr^#68$Y=yybePh4T2tNPCV;RL*eHU7!8z3O#T|q)w8LfT~tXtE$&{~SI5auTaV@?MGzF<UKM>U(S1{-cHf7K6J6kCP*zooRd3VbsW*6;{`2#wevJy!1;oJC3%`w5($F9?pO4nD=YpVR_>@?=BO_u|?&WmrE4Q5;x1{o5`Y^}QK9(eIOkS1@lZk?DQ12SDdxsa8r1O{2Iwv-5x#wpsTYUJ$J1|u~>yB3jFhGGh0Uk!kbFWm5#@nLg%i-K=!#>aTxla!NU>^ukaO>*xDzV}nPtKrVa(en(?0pXnJi72hxv6M_&}hE7v_z0c9RqO7WrCB!uSE}3{ct}pzFE}zQ-<~1lm+fdzNoE9gDe-hb=7i+a`oht;1o>lM@Il1;kCy8>H{u<$2^rg9RNgDPKQ1#XkqvCj>1Jmb@`*y22*7i%t5)V6Wll-0zk=h%^GVMt-?B=AjU;+BKtO;?!rj$iiTw}RmMP0DP_gHa5OMRq-Oh(;WG(tq$$}YzssF>cNM$`oJ<|#vBl5t8xoIs4^fxY1j+F$F)aAWYFKJET>+XHrz{vnva9(;2vAAlw{7qna9!Yln)*}H!{2Ks1r5tTY9bgM6yBk3hQgQAD>FIW8rM9Tyd$u}L(&si*%KWcSbb7HZ{5u#jT@=%&>tk`r=Y1C$F{Muk|V)s086jNZ^R_SH^MHgi$FhHW2+yJ*E7(~-jSE%tf=*T4)+qU`EQ**x2i?xlxNY1slZ=2agh!SipTxE-es9L-boBvWx`RTwYBw4ID|dOb|aqa@K<G%B%*T&Ihn7Ln-Npzj&+6i1N@l&nhoTl66{}(Kt<6cnHJiS9qKEVWEazkp7hKefJU7X_!;bq=lY!zT;CAe#lJV*^GP<L0gJCD0@+4o`)!9ehOUH<-w#<nMJ761uapK}9Vg@9@WBat$_t@?uHp<IcsJOIOrf}9&ZV#n;0*T>xw-!HAF{rf>&Sy8)y1+A3<NgYucrWVSIk7b7J#LS!i9l|R3=wc?KyhEa%k1DyNhMmwrDHDa&{j2;Ux${As6}(`GoTXD>jm<@%TgZ8Tg1KZ#pgJAKq147p=d}C%=xVt@dFV(-uWT@dt8(=-C7PQq;f?={nEo)i$W`fRya7^vHJc_)i1c+cX@%^crW%S%5&I1-ZY{dUQSTQ%yFy-!WaIe*$F~H7AnH@VjE)Q~IQsc=vss7~5Sd7fF)IvI6Nl7)`-j5Y%4_?Jeuh)nJhfL~D?s=I*_zkqS;@)V(Xp_Yy}5DfALM6Hsw}4Tso{D`9}i(x>LrvVZWz%h<QX$r_RtfWAT<(yxOVhoH8SlfhKCi>z|~oAKSZ8vXiqq(O#TE^rx9)xb|;sG25~Qp*X6lF?xw2m*F>odP+X4B^C>M(rbaMQh`nlSb_vKmaMvF3J`W#bj|fetP^(>-z9UCA$3j>?Y0arAQ}j4G_K=9r8pq>`rLfX|ja(TV(6BI9w<4DSm2N>IBr4>ZCNl*MP?Xznw-(JOc?0UzbDEsE9&dX@YoS^QHGryJUN048PVQy{b)6#7@~sr&uzbFUQ_&Zon6WmNg>uda*dAc_&momJu>%m)iCOC}^e53E-&;9d42v)z9KchK8E^CfH&tZAm`@{f7Xt+&5FM)66}0h1)L7EHS2G<a25sMz6LOlC1vPpTmvpb020{f)BE482>bP5q60VGY#ieck@(!ii7|zvH6_kBrI|f4v{wjVxE882&BC0pQ6?+O&k?At#uO#Ac+Z?43?4K1$GnX)nJ!2pGucGQ>5T(pi%R{Oc~f4H<o8Co(bhc9C({k5<AB&gM<Yj{WR4A#W0Q3h82X@N2Y;Hg;6URujnYX8f>?$)ontxce(vc?;7QiKQfcfAYeL=^9z`om%j^jl%0rU2`v~C{A1GK$L4Gjvz=#*LO?#{CLvI9TNF453@N9ppy2X?XrujX9HMcM)c&<h*5XR|bj{_y8x$ApbIqdU;o<-%Q&6E60oe9Ry)I%?d*0)%q=JVG9`<y7H_IY0Ctd0vZFmsO@hiIw-PcKk`6H42wN6YuTerKGtP_b#OB3|!x8@nXZ!^B?Vz(Wr?De&t^7`9+!l`fBPbsUOFbnsg=u9V6=7MH^3w=`z8j0aS@3wbbx5%zNJVoVpyc9g~3Y?~_f^)Z_8o6W^5}SMWM+VVe$@4_YMKtX3f9|@z3og<TEtR#j78M}vO>>k|5R-{@Dg{ClH*lAdm-oMon>DP|Kuz@E=#reT&`5Z%ZpeyOY`lv*)xncG>9njUULQj!1hgzy={D|bP?tSXv+^}y#lfNeHHl%vJM(kqPc=LsSTTbo)?@GNxdpR`UV&b~8q<=ihhIh0&(z?5GJ#y@@DG?@ER%pvZ*M<~%(lju;b!=@UvLq#D`a~SP~BsEMeKjEm?Y~`)%vjf>b6s%lM3&dxc&%(nrC(gme9>*4Xz<?P>zsnr_SmC$&owx2C{=Amm$1R9I#U$x4xB!Y=!%imsOVXN649wDrp7LL)>~5on0{NSG+P3Ph@gEBLdEbm_T%AaF#|Nh{g}e4b60~?pjOL8MH+U?$beKidd-5n0@u@l?(pRVJ7~qtf&@jlK7v$00@2jVfHB5Z}{U`%0qrpE=8i<@Fp0q1nz)`Gz1=}V=(c;orB#AI>oM&V;(k<c2|N6tjXSPR8c_+k-LpALlrWlQ2BPesW&JxHh}&A$)`8+Cy9&aSE0)VgJ5@~)1Jx13WF6b(OCZay*nDHt55nPf`q3DwCm{$T#W4g38TWv2h0?au<0JB`6czQZY6tV^d-Y?S_Hs_pl{Y2gjN2g!u#USSqju}cOZL7MPc==#qc|~^_2LM7s(w2mh1{<hFjWG1%nw;lyV&66K%H7!q?YxKK)gSf+Mnt3mB6P<ZBre1o+r6(09NM;;Bw~wkZh(aStf`O-AqBn5*tK8!Y77PGKxtNHfHI8S*&gM4!+3y247j+HznnZ6WIq8>ShsPVRD_#KG$_qiMAFdg!Ff{QMoSe|*%K<+b!~XFxB7P;*t2;}NNbYVnDGNz|ym>`M9sCKA1pA?(@zm(q!dws`))XypS)J}T0+Q#TO?`HtbVfk?b`5D-7V-8|Q+Z14!K>>v-@#nC7y`c>J2NF3R$Ie2LIQ<wxETY2Srwxj_7iz>lU-d`r*gsaa9+Y`)Wf8ssK^_3c|XY4cF1!8~x+pA)H7=q@+ohNqQ?Eih_ncu4M93GN~z0=!&13PTj8`v~$+?ybC|2`1Mm-dsd8G(D-=&)RW0$Uu#065MSZ<B*+d5;b)8&6W*eKaltg0XY!GMwZGLuwT0tPg@4PFCs*-orX0PdYCpmcPF$vB<#HOp+=75hG|&>qFOo7QO6I6Q5@E%bJB)ojux%pGFm(B1-vmcNn}|UJEryKMQ^n@iEZqQJU??3_w1-$#&IpG4S-u7s2C*;-tb*4{0RrEX<F1?xQG1d3bzBYI=&^;I_2v%;6HXQ}0M5uz5}qrazAV_A%WrfJf|C*V$o*@FrW!A!Ib4Dg$!PgsynGSA(oM*fX9r6?(*0MXw_UHJGPfL(GazMJ@M^380b5V(QOJ2A8K4E#bhCC5}e&$`BBKY&*F4%6JNayit#-$v0W_CQgLMh1C@bHSfF8jwkmkE}X-^o1tyCNTQvVa7J%)WMCsaHT1g4Ndg4Cv~pT8*&=VtGjo}(9{8bzWndZSGmC`1#qBTmYI~YbLvc|^fw#q|$cY*}TTd&Mjkr+`TbBHzIfx?Y7dv?&Mp?htk;6($F@x1A*rHHY;XSZrYP-I;zn17|B!u+6S}GNxWaAiO8rm-G>T#W*%0a=}KQzj0+OLb=pe(mDJS`Z5C*Q#O5mK*ohU#_==I96xamv;v<%9;&xo}V3Ru=5UdfViZmyU^B6p@f3r{_9xGyVXWDq79aiR9AwDXqbm%{V8r^M>KZ&|Krp1-9TfG_g8#K*d!bv5^)b#RO$1<w42*$6r{XDO~pVyk_YwIJ64aaV#b+3map;FOXw}DG=PvDja>=zU)9}N<eS$a>J2U+votu;N0v!Ow`}ehhj+OC&c~IER+JJ)6fq4HSDbqyEFQ%kSoUuYs~ofQF16iIH=EvcVSD`K_9xU9`<dY4Kw#D*XbK8l{v6lIo{}JAm-mnMHEPU!q9WBgK{NENwd;k<!FC_R{l4d{sZ$t&DB=Y9_%XD_|ut+ag9MDY8$A<hRNech2@+{l=tKcf{~6XgGR`)R@PbUfetanXG^cdLVIj;k#Ae6+<9Xxaw$^+CTuPrkdR;a+Kq}N_l(#<0_U%eO#6BqV@6IoUhFkxZ-|W2=O?RVhl!+<ze3{P#4#}bDig1g7w5LWn+`~i2*MX`UX7P7mxl=1VzwVoT9_aq#-dy%{|mZlL7r+UaOznb;cLoAHCFhFg4u5}+l;t$B_)UqG3`<*VeVgW_(}ssTt14_SFz&IC>!O}dSu@;n$UZ+DZ%aDel=<JgJqOIpYoIs?V{iCMwd~Emd~Joo*vryHoMa?3|r3tgG(X{E#we=EEcnnLkr9#if|Z#FATxiX}83ub_-&$2|}UtGi<);lMWsX4$~b_dlY4p-#XV9u~Ujt#A<Q)qTcj(KVG78o)1Nz`FPi?7c+X(U#=sRDAhy;f(|vLOA$%m!O22RrZW3e)cb=)ADYvdphv?!@{rziav9?qmET|gl3%cBf)pq8tDx8q*vg@ga4Ao~>};0eeP{p%{|iRpA7MkA`Cb1cWRQ#Z9037)2WDHtJ|$9_@~k%<N^SrxZXiJON@*+s!&_?-!5p}jwv8fPZw$J7P6O=6*O=#%unM%1;TOhKD7J@;uV;!-Ga40Pgek|3b}aQr9c8SoL``*-epX$yMAYFIz&IaOE&nB}IpOYDP5i6Ss751p*LnN*C)OLHAG<+4ebomBXuKfg`4A?VlsV5EV3Gw^j}EfuybaZOuuqR<4i*^QG=GfU>AMdg+>mkaK)=e+L5+Mb3hmp?n*2;B6WQ9kPDA@kO8g#F0UYd=K|)l8<>NMO_N054^|(B14x)1k@rwn5fc+sThJ13dQs6Dfw&rI7va?;R?w4u!FKvQIIA$Q#7r6SYhs8t?oO@LwG(vfFPLb1b+Lxo{XMEna^+t_ig7Vylegm;!*<BGBo&#<9S;!$2;rlxJ#i3n=C-SGVxl%D5;f<d>$8O(u-lD{YMtlhQbH=_lF^OXyphRuFIByO)B3zbbMaD1eDErjl{n*M#%4U7V?4K>*ibF_ebj^t3k3jX3-oy&gZsz5*xyLhUqW48IQa6@gQvBk%LCa6>l8DGsm_*Vr{bV}i9n}mqzBX>k%><mk8)ZDApdvEsQOK7JaVOOac5bY8dKLJ1<pi~k*<ejskZJ)`7@W%Q9yH61Fg1&4v`xne7*|3sv@`<t;7ST^Z#PagW1FI0(R=;4kcDCG$mcTg-q?wwV(S<Xn?HP=#HZ;W=KstwO}S6<7r_OF6&vyk<=W~qJ(QHr{7UsDIu$SeT113QJi8jpy<$6%QMaeJ&|aM6Pqd(C#p5H=uCnI?!hyv@l?K&>T^Iblty^<cGeIqNmj7{c&TSiEo_t1)5T~+il{f6Y5&2JK>>MfX($tgRk|P7bi&iI=pB7~58~l@tt_TXMsO>MlqBn{q#uOKd11B;^rPuai=`O@M>jqcZg2(WVk?z%j@<;Vl4T%evR;O-gO|K(CB+9sLC@ZZ?r&_e%FRx%tY%`}R;g|C5K|{ArIW=hYaw^*6(q{V(#PI?5bq1Pi5+kd5!TM=FE8D-ba4P9gCnjUY>uN|Qg(3g$WbifR#agK!k1o2#&y~rYl|d(4A&Y^86pF=2=nZmeJWaGxGb_szUYEQ7j0vrH7Rw<VYMXAm>-HdyGaYj1`az|<UZ8#pzoX{(+C$BKO$aHyI5;Xr@OufbM!cZ;yBEP(*9%s678<Ylwe`66C?#eJuzS)N?hFI!o%DCj#K-R2!h;J>;JcIVuu2hX2om67?I{6~NIdzb=XHaLUslTm(ARU0Wjw7zIBh2sdo1rg^(o-r$dk<2vF(}KLU`4f`j)C`K4-P2$i?y!3Xd;8bLS!1)OC%^7hDuN9C}t3m7A;<^(_wcU-ta!Zlv^{#0XvWe-~f*2)1%d!HiW+MvT5nJQ8k?{vT81Hm(L-*XQ$|H1`tY264LeE4yYQ^m8qC_!b))UKLJ*8}8PpeCJl7%w+Arr=kRgv~|i6=8<_4Zf|&PeWiL{2$Qtw?PqoVc%hLexQ=7*e=hy+4Li5<aJGK7D%&<J+>@PG#U=8x>81R15HFiNi(Jz!Txtv8Aghn|45X&<!cb~G1*bpe9Z>mdRfH_m_xs8%IY2MrYH|I>k;SvLCpGj;*YL?3mA8q<+<T%$2)i#00i?LU{>%?#`4_2Ke<|#Eunia9(xd4<HL)F0Y4J8+`rqS#ya4P<ysf|sRzX!nUI00KWk*}j`L9UA9cv;Y3{Xo?A#?R04isK<95vDXCP&`2E@QG#@K}qB=K@QIRh|A_Q8(3NDtX-pcTr_q6b2q^19&Nex(Koq!B|KGwWQeppZu@ZaeEN$Z8uKswiOg4DdO1tNyHP+TG0DSdlx2dc}6!U*O}IAR0Wjv+4*>@`4*TRv(6HW3#H~5eO=6EzlLjTIKl8Qx%R^$w}bHn7Yhk~g);h<bRt!wdSF)rUP146<TTspK#&+9h$&5MT?YdXl4kOf8Z^l``43QLUrnYLDn@(S4OqIh8my^zym?nU97d3_LGUfQ^u9I{C7TAA(x>2<>m<BxXsFm5e50z8LDLP+j>XG!UaqK>OEWs<EFE0k4XGn;CQ4jxU`soE-jy7{Ch$<QvFS0Dk_(@~SC3#2mPWc09ZBaN?N%t##?hM=^f<`JZ$JUwvg__1BCv~z)3FJrbuI(WzgZ--B^(*ZvZ^L6wMHz{N&VW2p|8o~T(cftUWT_<1<_^nY?4|;wq)tDiTX6!4?sKr77pP{-kH{v?@(2eARtn{l6m19jDCsbk356BG}f`;ta}m2;n)#0$b2jnxu_0t-MRb$<FWhdM4^G2hNYbeO6(N(#<f<OQef2Pm9l-Ex?Mk7jB5+iaTtg8N`i}lf9F-u-Y9CaO#Ft(`tBlfv9f=TVlsF7J1Y#Iu=kZpC?WcXmjUfjzfNh;CY@jzDczt)aUVry<S>%F?_?OwIOy%@XrwfdkrHaMlPF_g&(N<>N5`f=T)x3hcJ|wwx=XHYm+*Kc_wNKwPE0f+xFyN)hIz-7s|tBvW6IikVM1iYn%QhK4Gkop>;D++5u{7AO7j&?oGCuAAl)*q6|-;$hVvVGt-LS#-nq`$^+6@OdFPn!Yk#BR!m~^T6sFs?Q6zJgI^RA>N8OROL%h7d7HwKH57rApB(S}%RS_(*t%V7olKqY%QX9UB8OD;==N1wxyE62y7n?cO#+dmeQI&QVITv2r2EFyqM|T_iKKrg4T}(CR3(L-Q4#-Ba3~g!J&%uMxF>Ac_*NC4HVw5TQoahV|Ung-2yT}VFH;TSQMs?R68HUz2vM|;+UiVH+<}gT!d4>mP)A1gbeZWKdRoyJH*bCgjlt>6e5j;nqDQblDq;!E)Hza1z-m6$K86i=b4mIGddE8XGIK{1ng387+t#>*|-8cUhG;>fsZnIVsm=dvPn!lN2wy{@Y6EYE+w;@XTqy@@$&h7-mZ0K!}djBn)quC>^(6hUIzJJhb2*aGDh&IDJMOnD<hPRw0?3o_?dwd_YZy-z7mP!nYcbpNI@9Z-b;lcN5&7<6~-E;wuROx<EI52}>+eq@(2QVoch~+V$@K-q;PGdv64!!rm{W&Y9#3gibXGYu|oU4KQRJQ<X2BvMMU85C1bS_njPIVjLl!i2PSoz0zpF@jL+MisNJJ!xQGrRrv?|~CHaOdsSgnSI7=x$7A6CNkyd|^pFYl9mVd9s;5fBTdT4FRBaRW#v{^gzH_-D4BUP+h_UZNsqRIv}P@-{1id-Tw?nXKS(Buph)3CmTMqd4)~vho&kpv8F?P(7(z5E7XVB+M_jiM3v7gQi&e>w29`fV7mvYQhdIjocKI|LdQ8Y<`<J_HV>wGTbNM7H(lLSc;1)>MM(P1A?3&&5~(w!HaNr+$T>8(m9|1;FuyPHtFm^?K&Gv0A@HrkGuB%X1^{&n#96UEI0mpgbCupV#MaxkQgoVb!AqzyUx7KOwSRm?nVt@c8mWL&<6(REh)9remX`r@fs^58#w<x@yr|@rqD|mlp1|KQ*j%1eXNl7mLzEZK$>+*)ACgWjB<F)^cTJiL^}}z1b9FrrG@>ebJK?5nFDAuGzp@ULs%&>~U=mfmJ0Z$$L`#};*r~;p1R3?a#F}pV@ohAoci__O39G{sOo8#^H<aDyDXO7!&OSTme2X}^bJ>bwDtGUwLT<X|*40KXO-!T}Ok3c8u%?Y%k+Ypwzbw({^W|r4l@r_slW=w!hCF0$W9*9`9PS;$Zu2Uu9N|p(KFE)CmrBFr8~xv!NGd$hFOSEdGzt*!d+w>>2eVx;774$Ib@^6Gc)+i~VK~PjaEChXOhen+=&Xct=BH9x!;9?Vuy-n9CU*iQ=6+qxbTQ2kpwpb(xdajUF|r#|N;uOQT?GjlddzAOKO3z7zmoMhJ9>22b8Yo-t#Sr@iN7hNC)`0F>24;<vp)mq3`3?vsT9`^-sBDk9IE5lDG;QsMidaQ?{X>Is9X=23|$Uz;01D=zPVoJWmK*k1Dk_UYo=jpiB3Z&ARKlifiuW|mcXhHoB>g1jCUg`E&1%$8C$q6J;M{E#I9&#LRxD+dUskWE9w8#MtaXtM2KLLjY}bEjz2xl4UzNYN3Yy?7Sa|Y@&mG7E8{5|RO;XW5%fNmFxf4q$avJ9smIB{j2-i`;Vpw8f&S;&qR-qA)XbB(zL+jVp3?4blzMJm27QCO4Om$&8RS0nxQHqX@eB44vo+^_C03!4lhUk0;?U8*xji3a^8&e}qFmmb!<DSDKe_^U0MRO6tOmgnLz<o`E+Z`64Yz=_p}EN)Ys!ze9kbxKfS!OR7cEsmta4Mi2~V$+1zK=(Y?vLC0r})N?2s@1Kw{C!JSv(9^kU*)SvO!{OVhE!@J`;<kYbg0_-Apdgnuc<yG>yao0tdKwpJgR@#u6Bs75LvYxW{_khyY^9u83^FS^|HO6(8QBYQ-iSi$u<dypjyhr3M)^Dhi<xYhLw{+$vM@H7`8;K9I&)K2BwpcUcsL6JoJxx{^#iM;!TdSOTFs-6r@M2Qvp0Q~#i@w(6~zoygFKmsZ)i?pdOSWfzn>b|)-G4Rn=#oCjN$#(pdb{cdfalUr%Oy!OV$S~nl=7@>#2ZBhAq2}%Tc)p51tc`}J$dT9n*`=>+57h$pQwKh~OygbA);$<m!>;3;pc4CZRr7HT<Ncvc=@F$)O-fL6e-SLK7Ole=AY8b;Y0h{>c@d2b`H6x<K|?2`WE38>%m1Hhw!gpou1P!~0VoDYPA$eq0hw#vflTRw-#|^7fYBcwL1)(nciOWA7lFPw{ryDt)ibms4-}<mJ%W=n`~h9I@`!^NC~l@j?M<Z4o_&w6vYCMk`|L_s;j>Z^pe%)gIGU{PtpxS+bVr~0A6gA{Dp%HF(=0>&nK}Z~a7qJ;5-JzK6ZCBYjWGOcAICO;^7my_b5Z+~68N(dj<|UD?I7OHcM<q+=Mdi!mipzTQ2{K1*q;Hb$-Q>l2J*5uK;c*D&$WQ#pC#|nc^=kj8v^z@M{&tYp5p;^3=!)~Fbui6ll(`UllzelWCtDN{$bA5)U_I(!eKG-%}SQFgMYZhd(LWaJAB)00?$Gu7(9Qvk4(edmeIw;jZ|>P8il2>t+xIFM$unoOmc>5AEHNnsaZN*=oo_~FawU03cYdC!Dc4>P5P3LwLa8eP+b#!fE2L~iOEEB)y!sPpe`7XQ((J`dH2YrR3o7@H>eXxuEA}v@2iUOJ)R|xXL?9Wu3Exq*4>eC(RyP%s~v_Fl+Po1X*cU1$jEV48Cv<SuF(&4#_;{Ahoz+;@E$c34*Ixy0|`kas^;7}eTQ)*D|T)nyU-CPLFF~x{PHkbyi)}IN;{PCxYG2Ld%xcngRbVdQncs*0000026HcS(%_R500EJ~1enYVh41A}vBYQl0ssI200dcD'
DATA_L=["""
008u8|NsB%)Zp2e|A=drVuHF&Vd?5oM(!-WsDMMI+C=~jWE5=(2)hQOGtn~!&=jC?*8Fe2p)?TKDT-T&T_~yqhW=*3r*_FK4~3$Og2fd`LcUa6WD$S<(Q$+~fnPA-{TPNfLj7Oold;Ea_1z03sQsYWXV3@oM{BOxa;27^|CDo(UxWKvr&Bc>Cb8f~j!*qnuw(q=d%IKtzIiJ^?{r><Fz&h4R09W_jMrTqf1=+@CF{@T`fEY~cuL*hJpx0j;4Z;Nw6lX&e1fbs8LK~W&S)IzH1sD4%F;)j%m)@yh9wWVU`&Uwd3lTIf;k)XYVkexUX~J5H&O5#N60+C8qeq1HCg(h>0<@!s+T7FDpNR*UxxO(?eQ^TFe^HXqy++0cGHY?SE;<3^ze-R2@1pz$o-~`C^)Yl7${|oP%5(U0xwu_T-3SNqs}ILY&)#3T?Ican7=#?X32iaU4oarKDr$XZ7^(t4k70ZhwZE9bB?-*tuD?L%o(%-%d2fdy?K<9-Kj0}pHr*bpEgJ;Xk;6vh`ABE&MMCj2)U+;I@lPH?aE7sGWs4=I<u!08BW)+T?ijiokxHaE^f=U^lDYTj2m@cVvb2Yv$^;AUK5`BqpIl0XVtPC)+ssJ=*cW`n@n+sg@cM)@_%oW>L~<r-8}=fcR(Cl!AgdtY@(DqnsR12waad_aY8yUC2|xnQw-(8A6<J3rke334^dLHlC2&NNf!C|v*G}D;Yg=N<=xTr!H}{v3A{AA2Hq0I!vY!j>wi724Qh=FOk1U}J2KeRnrsixJ@@5xJK692$`<LN@SUsL1%vD?upJKr@Fl;ZRVSD~%)*>DHAYs?uJs#$H;k}!dL4VHZJ!jE$qgtPGc*a@k5p=qVWvfl5E;SaSrf}X$10zw)K@Vs0+_kkJ0EkSK9Y!K;56fNmF4XIfWkkt{3Xh#siTQ<L<qgdoxSwE&GN_4S+w>8t5Pb_cPG{azzWi7(~y~V3zJ=|TpokfN7NvVAt&F*H8qyN{4^;E79_)nF%QWwHL+^Qa{)`=Mq_^swN--%7gZ%Fy#1C84EJeaS(!0~0GLPX8GicX(H|?2hlV6YC-mGr%@kcdgLbGA&WRq-_y!wd^U@mR@4@bD0PFrhm{m%<pHP%jL}%@nFyg#dpc>9|80Oc{y>Flw=DjP41!VY2`$LHXYk4fruEF;7rz|X8ZIDg$qFpQXd~vDv)8*yw#TNh%2S`Pd$Mi(?@)LsjMrJ+$g19OY{EU_&96p8EPY$vouOs<FWvPf|EN+ahi}Bl_<r6<-#a?%LkwG<R<th-rHKV0_<q+^6Eo=oh4StO?c;>kbI6RgGtd<8Ij?#lL)+AoMsAN^w^f7~Ch{0<I#{-3XV#3tjt{J0}x5Yy$LcBkcYSc=W*5H*9aGVS=S<p9v7i7J@NQ@fOKzCBIkvcp;b`)Vn`D8KNlX}eB+$Nt$Vo3|dI4M<9zZtiUqW+mTZQ{@?YD8zTWP1XY=C^s=3C^M$s<r(g44qkC%<5ff41R)50H-jaZ5AjboUX2b?}|ATCsl`DVQ9~<SnTbaNPAe+pWU9H9zq(RCxNZ>GMKkNJo3OWz*%j|4D=q6d0E7=7v9%kbe>*aliaQ0?MeS6pVi465d|<M<5c@iGaA&BjXVYjZyxpvIM;N))+sqJ()q663={7ET|(RCdu(hmxyR0=xmGrM8J}VXe=68z&{>GI4?Jnwmtt*A+21Dp#xb$ytD66V2`3@gO=e|OO#mLdzDIAp=POm`{A4EbDK=pwz{b9{1#(eGm&v~;cxZs93ZiKciPt=gg%DmBb4Nc2XuPBY2}IlrI(wWz4e9Jon*9x2TqbgEiqPg^ThbH#BQ9diPE05e1>v2@4SkDu1mv=yaQlIZ6BX~prn4FV6(&y$kVarg-aFmFgJyR!+$N2arACW^M5%*!GCYKZf-T8tD6v?d&gk_?qv2&`8d1~F71FM3raUZ1_GI-|J=Ue{5bY)Ea;Hfb?D_)gnhoEJJFIvmCW0?a6ap={bI3RYy!5Pl;BHMWTnlj#9|sBv(^$Xn8bAH952@!|%E$ZNXvozC(kWv@>pA4`2<MBqT>K|e$oaxC05%B_TvhS`H;<yj`bFtevr48)kchX9f6fG=w9iRp$>OLRAR&qQ5Z#Uf1;H_3gu8FgdY7KuDLs4uzAC?Q_K3S;M_SQVEpvu+bg*J;9=nml7JN9DC7o-yIe9ns<dFz}B&jwr7RAPLg#sc&ZFlDRe9lnF5GIwj7J*o*_0vC<Q9CXIuo+Gt)!uJE)7SUZ-V{PlC579G@aO(3t>tMg6z&Th02CfP2t_-~G&WCQ1CcKL3stRDLJ6)V`4l9hc%wE&K&JhzNZK#f&LxkmVMp4On*jXzz~o{K3$T2p8XrCaO)Udnc8<8~5pG`WJG4dLcZuoryq(K^`_c?;G&qK8@Zt)(ke5FuO%n_xX}9LU(9-VtPCo8(9C1Rn16&oVAd@9i)!m#K`ud1*H~xF~&kg||R@!>#^BqKb{Ri9%6fk?AyGH;S$5Q{gm(G_hbH+1Q6EjJNBa7DE5|>ep$7t^ly#;BCB9bDnW(a^-gbl~w`SQTpY1lLzq2Pm;GkgD$kXX|Aph_O4-D?9{6tY6c-9&l?5UN-Bi+gGej>mB@&W&71)d}Y&V6tDBK+e|!%l9P0O1gMJ?U+nj1}+>jlq)&1MeLhbRi9+(;Z-IAk!&N80GQ>tjAqQ*hzY%vfu6t+vE9Xojq1HvR>@su)pSRE-#u+lsX*7eKQ)rN`h_tX`x7o&VxRk3m%w!lVv8QV<^GKGNQk)i#inaC=C09=!}K_9K!%<oJl^Jxsr8`oV@u%P+XQRyF%pZ<?4DZOlS!q2@;WtnW6#7SgEnk!f(?wQaKau6m3u*Ag~Yu99>-YSYb)M_<U#&Y*aMyE>wP{KG<+*=c=Z_pTl0!YLNM^_2zlHKjmzKqYa2jY*;!<+p=e^Mx@6w*e_p1fXWX@Z@x^?GWFzeZfD!s14at6kz7dV+Q=0_)0D(bB3|qk>U@Z<E{g0C8dV9xER4?x_Aua_4sp^=Q<eD3=8xX&1_UX}s)h%YzI<SJmQsG*|>}oHilTlGKnAy;Hk8ZUp&Zer31=#&E$=**Zwq?(($QOfdEDq&euSAv98=>aD^H$lfebRbL&hTl2OW7=p|9;=ir}NVo*_}58ufRX-x8y}Y@sV)Xx9xvmS>#%@uV+-tB<$|3{N1Nci<J!-bF`8K$M%3L4<5DtfpaG>RYFS-%l@Tk1RENT7a#J~$2-Crvtpk&*ss`kj%GxTx`T^Bhw~csAK{=>B_!wOX&uSwvroc(uL%OsE>v5%zRr_QCaML26aQozfOpS33cEjW`fcbS0!xo4x0Z(OnI-ew>#isxj+G?1YVokxUox>$ah3;F!#29~?jxV8yD;av)Yf(4F!6_*@UZW-ZSlfZdW=_9(tG}@s|+(WI&Zw5Bco)*KWvI;K6_R@|Fl)VH)r&$&BcP6QC{SPs;qy2?BQ!SULyBWZYkEIMsd22sl3;%k#SWKQoh&XJdRIh*S$jLmK?Nqdpxny%Gt}e8Z;g(3mC}>7NCV_ISN}$$q!)U{JV!|Wp0STRN_45SF^)-{#EfkZm%a-5H8LGayt^QRMFLOjryD5fV3`VK7|?idWgHw=}^STMEOoObFgVi4rb!nHGZvaO!Arw5ml5hIH1$$*xUX;fdaP4{_TZLOHKPAPoaTEKdS;L#RPp`V96ae8w>#4b|v<V87FbsBm~Q1Z<QQ;zKD|Tbu=M;SRf$m_c7}I!=6z&J1e{1x1*J24vF>1gvh8~?53q-Vsu>qozToF3mf|p7FpHkQ@3g^73lf~skE93xV!U@@k@3k@DRn~)}jp6&?ErQ);e^TRL{SPR)h0Bh<UImF;;a~q8(i#PDLa^?<Bwgd(sJMrwF#Ah+DXLJ!OQnzf39%!<W9wgG4kExFnFS?CXPfckIbamGneHEGVmgSPvMN!9aV!2p=s0u`cP#$sj}v7fc(3_qO`T@a`$qHVZ_&A&y}oS^)_BPohw9eK}}<GVN|0M<-ZT1kUXG*a!#1fIa!Lgjj!8gqzm+Ss^Y!>X0Oq#=jdio2SP$Ov+s6
199HBK&$_cj%-}WJy(`Mq%4nWet@US*!Ce+zI*kD0{GOYUcc-&)je9lE1p(Q!iLnV+fR1!sw=?0ExG#gJUT^%np<GFdPD2W#NTRukTDUNmS!-5KuUxqb4aTkuGok7asB`r<dBTu=$A}WEQ2F6!<QP^kXHqwEs?d13}r6mrPi1QegBQOl$75AVvMm&c_2N2cZT>)q|Sgz86MYER+@*oE$eo~JalD3GIzMi2(Qqv&NR;keW;ZjOKyYj=a}L^(*!TQM`PGUCm*}C&V<sw#bkW7&m-##kx+QjI$bB2F=Ga}ZwNXtO^$v}@t<AWiv^<2qQST(+4SnJnf!jA7$zc7rS!y1#y=lR_P`Z9L+4Ij!={!r0mnq_NA$d?=nD(4wl`}1`dy3J9r6ytVY1PbxGr{RQ5YPSP1!gn-8Jw8Jp#rWw8PeikjKDp!Nt9p18Gd3k=~?En9k=l99i(pbTtFv8ZYp0aN6$$Bm93&E$BW|aC?ZnXj1~?XAhf74{iVE;uAYV+}D~y$bmkk>sZn<%mrPxw3a?$iHIg=0n2QUYFmw|zHyxSTXG-+JsLQ^^ufq#ec#CunZL2CinFuFCt<bo7%+57!Z5E<l~i<{{T>4bh8?+KZt$s#_|*NzbS9PSf*=b6R{BCt$<LsvK)|l`+I;wCeSP)H#g+<~Yp*LE5v<}g+?*aFp!L7A8=S(p?osn8t<$IwDMT`_|5JaKEQb47F$YS;XQF$REJV&i8lZ6w(feL9%s>h8A$V9$ze4bcCFC-!Lx|Gx2h-$#Ax~U4PLxMzju=x(NBx_`5bF""",
"""
007Mf|NsB&>Z^8f_eia@L_t53!8^`vi(u<puOLls8QA%@p_bEMn;)rE@n4lsdk#;UaxuQkdT|V78WRb72%mv2oYhYliJREx-W{3%6epoYNXj=JRL?_fYySnHpA^|otyC|P?%^__YenWe>`aK~xw=x!^-$htz}%f3I*0BjO|(k2;+1W$E4VpIfZ9uncBR+7{g2XAju%(h-ZI)BV<JvNKgK|MgfJoA{vo_FJjA(LEj&8!qWxKtngqBt;4wch=mY{00b*X&+(F|92LNpNEGGTbTMoW~OQdS?k0R-Z@0G$9$z1?{E0#)13%yzv8MEE3zNx2mc+>oT6{YCx{%7~rMJ4(F-$C{9^q<`r5cFI5p8ZN%Jg)2VLV5@kl!*r><4L*4MZxzUJRJq;Hr`wd)H;DM^+o6+-!jxQ2h~{VctxV58X$%zTf`Ualnc9DGp0V`H2R3fN%hGMjH&qhaddTJZ2A6))awC@igAop2x?5wPB}b$r!qi9#2bmE{zVz5k(g_u*+|ph(z_4;9G#0?9;rldCkK{?o~4<cMj&9d5N7@e+4kg7&6rVdihyDnNp^n<Sv^jC9x_<$wj7&;EnDJ#$heCp^;%CA&|is&8w3Md4uN@#UF=+VC%D>;bq6M5<b_`msS}Un<S&%E&(7>~c69Xfr*kO$B_Zb4H=*3*aG9~lynOM17^N!n?GRj(XW~FCkxfZAA8Q|_ATo@)oOjyUY-Mh);oL-eo9I!bvLx<z2D)INfJt;rs;W2>9zlxFj5>7s;=Z;OAF|{W_621XyIR#fcHkjIr9JYR#t6ghi5(xHlK{uR9%?ElMZCy2v3rfGA89EBNcvA&0-!DpB}rol%|ma%Q`Sc}v*@PupVA2~YA0tHt27bUjxo40)jyR>R{)9uRmxK#k0`y)@fc7B>^1QM{driL`=liLJL`)QSQV=Uk_~bTxP-W7UOIvN@)+O8nla~^aRri{_vq;$Y(`1HVnrSOjqFjs<nssqD==@VKimY7jAx2fym?8<=1JbLf#hGEZjyq_#dD-#`!i_}$bJj?!581DYXBIr(dvbOxDa+{>;Db0U~PI%yUkc{*ZijecIO3Biq-EC87g=}$F9o>@QH&L>?StW%`A}x`Gv$#6eT^QDDvGkQ+NP7zu3`Xbn`ExpEqVYtqg`RdH{~<9sBTUiG(uK8b;LhB=jzjrqfyaBlD5%2Rp<<j@S8WWuvj#2b;uv?2+$&kjT!A07Jp+NjvO%w8Gd*gE=A#wjFdyDxF0SZf8D5{5EF|%;?Z>ki0y!E3(vi1Ar^>VhJ2Yv;?__ygb}Sk;xt@W6{A~8@>@hMb#0`n=#8x6!W8ylhIGeAQYF};6c+eN*SC}D)y1*opg;|aQu%##3q=JYaSY@WZpg&6*$2iuAq71nEob;P(H(xdi7pxPn6gmBYeN#l$DRO$S4!BF0V6PY^qlVLq6GV1NS$kz&*Z(%G{@`p)q?zB6gOthu{`YkY*WRzbkEnmlL)f=-`ule{2J}9%hptEtXM196q^EJ&fA<KKki*_r8EgvyBC9YpDj0L#*7E2tWQM$gKgBaNx@(y2jUZYCT~>bVUM$T!HKTU#IPIA%8>y2P$=w=-ei+XT>V~a{ZTXT-?fjj4DJNr*hcuF2=_RkO3$`kn&tuE0=<G&gX?29U!rZnmEl_XTm$rww2OlUJW93Kma>cM>$z3&Zx3Kap}#HJL+<9&c(B&Zz!<CRJc4_+1n`Vu5!FC@K$xE2Em{%d^p)!zpD?g3XB_~_$d-~?+v#N_L_H&Vj(00h$l;c>qG;ZU<mL#iCF7$z5{~qVa!t<F%?s58^@oBuwl!XAINL7EoyVT=b>4LrT8hDd=Jf_@m;<(^0uyx&JT*GhD#ZG33X?Kr9L&<0=&#HaJw`)=MCi=LKWzuL=f)D)Uw06#nea6J-{Nbveh+hdITplJ;etU^{sLq{7gWM+(9x?@cg>q3j|muv7|K(YwYG3^oqDx*Y&mI5=TOeT^VUzD=yW?0P{;gVfcMHg@a@wD^-b24bJZECZ^;95(~e6)QTq+d1sXK8MS!yfe-2A1#Wai9>|%Xi>Xu4C|_A0Z}9bCYI%Gz6X~<4=>R)>IXc!eLB{fbJ^ohnd6giQq9=CPdy#@tZI8c_BZ6`W=pr|t_z9^#snn^n0Zi9Jl@2d*T&jjo0Z%2l@MNQIC(T1Ds8l<yyr-tGcbPOd+qIo=sD1+I^5$pSI6UoLtq{0-;MGt$82VMH*|f7SAGrI4*eB$~h}U+c_m?nJxk*Gnn@pLj^+Fw9Jbj`ASf2i@%s9WziW8r0#L?Y!Tlt<VieAQN7gJUTaBL~`Fu~t{)wNG)0Er<I0|8O!XnqhBq1rwLb`lJ1DR#kX*(cEFw#IO7!V2s2GIf`@89LYs(KTAF3<ndP!e4tm9@^mXzpG$-xCjRk|IJ)pDmtjCytt;<YLODI4&FVAURdO-o$4WP4)9nv{1c|k!@c$>6eqeSR^Jdw&q-p=Ep_DhcZ-^4%x?s3zY0=v&H)jMOnB#Z*@89#nFlqbZR1+lMF6?Ki&nj?B+;kVB~YUm>Pg`XU14>;$l-o2C;4^T3TOPPxC$OK2d^~W+7-HZsrmSAlQXgllzy70k?-w+pmOjYp41&pvWd5*-2?j$o1|3;Fx^LcfbZMCtqzj)ABdr}P86)b+#MjCFcNSepLM_Gw&Z?ZF~Iisqq#eRB%g}s(w$Ppc;{I{0gdUpLWNqIYCeQJoJu=huD;;_HCZA&yua(uemVTHx5|!&`Pn{)a?X8kB#vt~)rSawDUU#g&?IV9kxw>St28=<d^p;a+J?w*ek4?c?`uwvFFfXVUpA)}EOi1b6w<Gu-J{8dkluuLcpqk+7bhZ@gnsxKAlQF)oSwn_o=N*AE)e^n2xx}SIq}wGAo3uLjPI75Q#mRbJ4JV-M$DMQze#Q4ML#UJm7!X&!DaC0fF3lBXDpeJ(==K1g(6t^I<cIs=hm+8tyq?0ESn!M)gFJl@W%ss%kCjs3<N_r2GnVOjiB^(PI<-6sqaVu6VjedUf#Q?1?t~s)g46Oe)%2hAOaV`nV>PQ1kV4sAEvuB>{b}WqSix4^8wak4PIQkK-vy+z<1`?F>pFJ_pQ2366$rLE*`!m?=(v>yDWLrh7W|)yc}HntV=F@J0PHA5S3L^bV@Nzs8)qJAp&oF37wo?kR@udK-X@6cozKJ#s;Ie%#uVwCI}JUxC{dCjeF{xjR<NPt-o9UmHQrc%n+1TQ$+x=3T1QqtNJrEqSwT&6E$kYFe(f<%;rc|*NRFKGJ3YvWy^|^`oPL$)3x~(e`E8RKYpQ!xnsm&h+Kkw7c1R^wOShe<zs?uMmIecEfX#JZErwGy;`UBmTcx1=Vc$TMYa$o8XsaF-eAQ1lF@z?vek!hHB;seGy&gXT0`Z|N`V9M({DTnba_3Yf6H+(hNCIDH#XW8=?Xf%2yhsa$3`KX?kSTi42-bX$PsB;DF2nG#0PbD7;G9-w#`4Qg&?W@4Zl%4G)ZdC%6B`Po^8{G15*iD?_PD$bVxIWTngiJ#dx?8g9J|zk$bY{+Vs3!A;mP&GSsx&&pS6Q7_A;lsrcU!DGF77$jCJ`mB<C!v?w_+g&4#?3W6A$MrfuLm_55@1k+>zb|q4n;xwl%koiMrR>I(}iz)Vdwvon6?Nrkb9UF%^*-ysxq^Pv43VDh*0y;2RA7+a|E{71HvhdfKrIE#N8c2Cid);I;@r%^LY;-tTL#hx<$_jRrdyU<^wI{DJX4eKpbssV})r(ZM_CY+!PAFdS4-jzo$8co6uRLWG^qa5d_HJ`J!Fx9-$PvD34m(^^04vy9a~h5K;$9L{cM0pf(a(Ozcz}GWE+YS`I%23zoW~lLu6sL&=Q^#PsJxQu=9SxA!!D-mo`5$LaJ`92IS&J^n;8QlZ373QcS^gSkK3Qw=Z}qPSMPoO<7X~w&TwquG9*iJpDIzh^QzJV-E+Lh)x5x-zl!cGKjCyuW!9<#gMq%5F@kHgAU%cag+cMx<kcS@l1ZafTdVKk<ei0Dng7^ty2qzz$(wQo$3jhaHoKvT8EKXkVMfRvKT4*T?B6eM-wJv2b?tO{&b}V*
D4Fn&f`GfK*O4L^Tjdf+;Pi32!WUm@aj6uJw1WcgzjcI{U-mm_{w4$5wp_5d#fx1EIx>AOcX^xylIih=Em)tEx(ONS*MhvK7U<$c^o7qrHzMTnC`1$aB0OjtO`p8k_gWrUY^^Q@2+uZ)ya32Q<QfkcYzzCk0nARLK$jEs+gg}b)m`IeRn^b2wk$>bzTGMQixSpmRjoP;QUOTZ65=N+ZX~*ux?ZWE<{-bM<hDcP^}F4k?38!hzP$pPnDd-3AwF48_VP!WeI%Xxf|Hohi?TD5ngj-i>)^&p*~vo0&SEeHz^vKb^W8~9QAfcJ>uo|%jId#^T`-0~fiQhAkPJ~o-i`gA3mj%NMMd-VqFa&X*8in^IdOc(XDMjPDFsr$oK4i*(KmoA*yK;3)YPTdqCjeA-|TF@fdndY9|?3=<6no=S=f*<k~q*T28=s@4CU<h6-U|9E=&fRk;SYe1gl<R5?Hq_vE$_V*wsDpqJtivm1tb?<SYyTTv5GU#|PIV5~n~khL5+`In6RZhR(rXI}<GBjdCbg!lO*qd3B0>T#l`&YD=r*o=R(55x{S1M%_**@Yx|#OmX$H=zske4+=as%<8bqR*rRB>(AzBJ9BXL3kpgISnQPp<<dP(julmM+&{;K8ZIHd`roK-Th}kOs(i0^5HH3r@hlPSnuZPN9OxZ_*k*ToKIS5{Dk{3w=VBaAQu>2g%1s#x-Dl4hxnnS2lMHWg9<Fb3HS^Yu%@}u{nB!;rG>N}zjO+4rp%y5aNdApe9+m;@qiwtFk=$MN<yf`l!H~t%f4`?&JE>6XPU0zS;x4pe@}iMR(JHi@@20&bPOkT?EARq=T<Z&D5;R=Bd?)wIQw`k-^`VPO*!?R>S>1(P0ptRTvm`|3&>xEyMP}sosY--m5C8<yC*~8~G1eV+c{Yvwn?XZ3u}|?KpR)ww%-x(fbio7mP+)&2RZ@obUpbaF;v!^7Gn{Aa4M@3b_5N<6;T@1X&1SX^Xg#0$+IFQ!cVVK8AqTHdERD~<M{WMd#z6Xb^UT|(8K95qVKgcezNQD#(?g`?GDZh6EjdgWEUi(*ETuTLq2ju+1nio-vTXI(QiSh><q1Z05?0A99lWG%M0;9whYJKb+)hP)YMOhQnR04lPHQpt5BZ_)bl|hob0RNjH;x(62CHVuT#DC#ee7JE^2;S*WiRAZ9;-dLL6&}BDL37>@wFZ#r2BmUr^`DMm(jX!>LHitvoc}9e7ZQq2P^MeIO&UTZKa9D5}&mB$$P0@Sr6TCYyn{q-^?tjQf8B)+q(@Oy1dGc?@wdAcOGDBErA;~o1D%<qX$Z9SI$;AujjOLI$g@lf(`(mV17Rq8PpN!%<EAY`v+0Ea@Rx#EYt%Naz=3jJXF4hPw-;_DtECxIo!InD3qmg|D`83ffAzvN7<e%mp^<dU|gGS*v*@YlgYqgJ_2thpMR0%;!tzqOLb(*lf#|ey-BUtVjA7e$K^&~&zJh*F=kH9{^F-vFH|!Kq-v>FSF#DtI)4Y(Sq|5~H~IiRVw3QOc^g=MTD72?kqKT8Kl%xooUTj4w0{JR%%e$xg!Do7u?{sGKBO0K(r*Q<8RQX8;vTLPchAp2Qdze|4`zndq=RIh;C;#jv=Q~&^^2H{T}WF%yQ~vHZs;HU%>z)ynSAwgfQsRJdw{-42-R<bPHaAuTToEUSkOt&Y1^dS8YFnbfH=R_=w%9*#E;WFpv|etom0C-YHKkT4x(OtRe-R(RrFHd_W-D&%QF4pRRL1BQfj>Do~jyoTgPb*(^n|C3%-SEe~o5HwaT+cwef+Pxlz->)qP*RJ2Jxna67P>my+r$dYTArPSy&nret+*Q!d+DUh2+*v=*H;Ebjnzc-Pa=Fq~qblLe12VPI&e9cKYHgAoOWt1Y+*rM0e%BMl+PH4n(IIKM0bjcF??j>t)+EIhBVsdCqz+WrO$8J2Sx!wA?7j(bghJ#%ZAZ5onm!ED)2A~NA~8wupVma~lO_oEa1cwd1t2+orHQpRaG*66?6Ora<j4x>^meYK7OtP`<?S80lJ=&Pxd7zc8je6Z+36v{GU>wP&dp9#~d5?nCS^jVo3jx5YRo$+`udh;#*@;I9pss3LKX1~JUgpfF_FgdwT?FGK+F}kN{K1Y_HF@m)LH>Wp{QY;>Hbd6!v0RIMsRr8!>(uw8@Z{2}N6(VxKaW>ZVhEs6ed`X;f_#&j11Gudl{`s_cuHHT6g8ht3UN;h?V#3qqPfo6heD0EIE$?5SCUkpC{_}q3kuZ!pSGCna-Ly@I;wJ6PQvmwTxC&s7%G5FwH2U!!=)F^)X|Q6d6v~TU4;!?5sNYU>ttsj>=jp^WPiSeYjBe3)ZJ$zD&7p?ilGa^1^YxQ^A(Q^Ii5HUM^KgG_Gjrcj`X&$T`HzLkLTwE{GCy6-jtiH9dys>oN9_9~2Al""",
"""
007NQ|NsB&EVv9Hq0}4a+bK%SrHvAGbH%5o=V8cffS~f#|3RCB*xHAx9*!9vK!hY}yV6ptEK*K5YdnUS>PGkMW|}X)`~>Xg2DYHx!vdF1wbLUzCN_xKWs32{hc0)7(Bq#cgil`cgLiGjF4Y0ES^PrrX9H9j9p$FWE{wR}&SnCafCzle$X~PFlhD;8@h7!P6Sy#d(&q466Bs=pW>7QMh6L2wEb&RiH4gQtlV;#hTYOAa-ts%0jh@4;w@(ymgGXxVOzVeFO~r8zd>@gv43t6I>@l5va6^pQno-?E*_6IM|BFC#@p_B$ID&=$M@!KgbRA%838egQRF;zr34?{*H_+izv*Eg-&|&5|kh-Om5qq}!A;w%9JBvxAkXL*B#<re0P7;<A)t3L@m-qq1Ko)fVR#x`87{&?q9@jB~_{f7qxz^Y|DoDb4S9$sCPnf0p*&;$nWX}<O#U-IxV`($)=z`BT;*Z8y-?~5jS0lh>XHJR=TTQO;E1J+&zT|*oxb|%pAb)oH(me|YA^Bjboof}!Abn3tRJ8UldVVZK>^KA@W;@4P+QV#LfLIG=1=Cb|`{J|9%~->Nx+I8Ba6JkSZNJDNCoYSn8}73Cy_iPIFc<ih&q1bU2~7u0cj4e~*S=lM`4IY^xZb+van5a3s)8b~ol|Q{cPfC@>p*f2;`<pZ#$iK7&oDa2L%OUEzOV<~f3YDgeRa#eYNjj<6zrT+7;S=+<S2{Er>u++_p@Z!7D1qupSxrF#4mSCKTK<>+}^}mU;&RWdOPZOZ~DD`WX;tsQDF%`;re@-eXvLMaXmpOw5&hfPN&V*`)Xg$(%fiR<_1i2%Qs<^?bn}KB!%Sa8f=#^1rO)%(LNRVN*-N!W-<9`2t?+JKxdZb*8~$b?Idv^)QbKnMj=t`e|FyMNpz*$oXCGhb6UPrrMTq@GAeHSQoSKDLRR!4C;q()t=!Xo|As9T?LTU9f9{jb3SCCS13bdT4-W5LHi&*mgyaZvUvg)O<uNR=D$f^gEp^<^K$9`H_cPP0y$<^ph49qQjQ>L7f4uy1xJkG7vew^9hmkYUHQareRxc(yS8)j25OZp@Oo2S=XXF_%**2VPRmUmwdJ$q9Aseuz1vbgA!4DTP-`nWV2e3Ah$UE4AaL7BWg@mv)K>o|<7-mUN6Q&KeMS#U?K5e*`j{tf3<v9R$ck{)BRhZL+X0BU6WG^Emp`7r_pmEzvez>)ETvo-rV^huhI)>%=y)>bm=4q2<Knq#|?=xICe5y$B&}e}D?Z`F1jt!vz$c0bM^ZV3)1M<SWs(zuNAQX8!4fVk2{7aQmBdyW?2<@#+t@0b>d2`{oLN-B@u06*}XsT+;8Qg$1lQT239XP4n)@7^qU$z6vZ`Yt|uhcsOz`AY}aA-~Z3Q*YjCv-}cmUkeb*)}T)&uXkFpC-1ql+1$Uu*1ePqt#?dxN%I&il{J*Qr0@1bQ6O&kl&GD{{;az?62j069p(bfSrAN0IinyXRxS#aBv{Z&}Di=v+z8Tr;$3IqFee%_%|K1T_WJd?I+`o#b1DrrQhafhQgPsI){|%=LK!9$6^P*(l#z`67?!bYOYzOrPM>Ui)ASV^MlkQvay}8#AId@NEz1@2!piIT#i`Ig^|~8%h@L^e@A~N1<g0Nx#$yGe{%fhPjp$^!ACQ~AoBfBcWv2JJ`to%`Hudp^gqUHltnSK`TGcer7L?n3{&x1)~2_ZK?Kp3ec}S+jqY)}8dKzil>OxwZ8nl6^k@y!6L{Wq{D8?8VbG7S6-J8@3=9c-0*LL*@p6$E#nxYo4F)C%tg!u8LgH(ZD|IG*BlB0qESP0^necQbR@pC6Fz*0|q}HgVnh4Gcd2ULMn~d&00d;{0TAB_3uOUTBeBPH@fRL(+HSbcN*S4Ra0O9R}<bogj6<QgYcu}$O9s}P36^d<c43MaDL+v)`(6;qE3-2B)jlUB!pJ=H<+1X6lO|2Y0|IHKLQ>SbVTrn+Kva+1f4m<#?H<Gdjl9~048u?LVjIN1Oa{iaYOY0Kl81fR`YKosn_m8P>EK^`E-=sZ^&0kQZC=*CKX74r`c8GEI>nmfv8=ALWj^M$o>g6{~BHimw7X@KvP2iz`JGqct<!%(1F43etffoGmC)Rc~?4~;ie&ceRo6^L?W+sk{g$g8c2~|nNCSr6q#;ulvyoepzi+T;(QL9Pd<WJDBH-P3U`w$x7H6m5GAz`|O-H#;X{Ci&yvDZSyxA#d~y7$|Q66Np~kUb+Gv;u5)=ine1cD6)8hXF;!nAef)q8ve?iB<T;7S%}W&2jRsXuP4qiJ7k>+#d`JF}Dqen(_9a_kYuLG;0M2K|>=q^gk=BNFTY6@V}JH2FSfp!I7JXhIkxK*H98Gkpt;_d+e$8!-)ic=l0w(e&`@gWArjrz);v*Fkm^aPdqtY&gI$F%M3VTmoAB{IYE0nu935}BiABt4MdnH5bnAH>3Di-)zHhi6PTPv!9Oj={mG7ZX?p>l(e%p~XWla8;K99!{DrPIKP3QEnwkyuHEpV(a5bDgyP(&dn<t><zjRTv!ks$VUM<1W{)8>DHNu%=(s9Gs_!=fx5-Bm{cS~|CJ!jq5s!`Qka^#<WGq&fu_yzlhUr7zQW+C6)Kp@5X7SmU<^AD*D5u|i*E>;i!C~Im^DK6L~fkn((n!D)-(tj3bcLK_E*GsG}1JEOO2RF=Cx=KIVWcdB!PM688Mdm~z-qG6h4bd@Moxp+tnM(Q)eHS1Z^62O;cwQbL@A(r+H0n>=_LfFMQG4@lKj)5Y=SUpggDIMQ)BC=LIXB6?wtHWlV!}@~WvPgrihH<wCuBay2n#k!Y@PRTmPAOVRK%eWF_#$i11KDp0D`+9f=G4zRmdMPMEn8rA~ujSH`wZGlcUWj&6!90QkRsw!-+YYaVnI4Y;P-xl^BUAS|$Gm8K^h3rGio|k|B*^LEu~MQ`993a3>Shci2xVbp-yGLuY?j3o#kXn3YF{N};TQVd{Lw-sY(41nb)Vzo~!M$FXls;ZiL2?PjL|vysC}wS8Gr-&BVtk}4&o%tj3#IhYiHdAt^XyM=fEyl3<)>2Lktq((l0^DI!+DtZtw?2HXuf*~!H40W*lk9_-r8N4#}`MbsV_?=g~Z;pEvE&Ek}8IglOhWBf8@~KEeKx_C_`4_M>D)P2T{=cyUuX7wrwO)YHSIAd);+(xBuTw{fVAazWM0};!6XCcz<(7(MbVby#>A%syv%f>3?3!gT1b77;KjDblZweDOEURL#19)!jH(EVuIV}*40KddeXAhk-$X&vogiPC|=1Q6(P*tje#h82FGFf&SFW((DAYhku`s|UJKx6_R^Iw--yVYkJB}FkMYm<Ek3LN+mYD=yvq*#UgSa!w=Wx@4Nn!rK1aRos(+W3N`-`8|afr-^8lC1m8eI27OXV&5uC4@vWlgz&niXUl67vdE;dqM?N*s*J3j*^)31k}a0qWy`P?AikXYqHZhP~3YqFuBvN0U_tVCvc6jusMze1_<TsR06_m0{g|lL)t_J&)2;Tf2}bvpA5XI8gEz*PN(`I79^B{{)!n!Bb|)wfFqVGE*S;4Ln_MvBpTQ4_J!a(y9%Oy78HHbzTZGI&Sr;!9fn|0-b~s|<%faA5(|wnJ8dRjWQ3d{?9F6p_D;qno`Z!e^+A|oZpeIzAQ}$J9r=R=(*Cr~$9$m>Ql;lz2s3G;wQg|D+jcNz&9WGfH-c6{;c3<Fa+^VyAf7T%ZK5{yz=HC;2g=xHI(_#Q=)WvYeHAx%2ilUB(lY6q=R*Gvq1(tC2ePcfh`oZpX6kHbs;&2o6=Ja_YeAB;19SkPNlJ|vfpI}yB70Du6=`~!KRi!(Y(FMU$soy2)TjaXMI&Oj5QI{nC4|c$peyAxvv8kYY!pP)_upW%x-lb@%m;m;CM+X33i6F~{!G$IwzUsMAX~pM<wt^DcghD*0*x|(dcHR$q%KzQ@rS6A4uEC-zDV4wg*h|ar4od{c$j?#AZ+S*|J%<d^UZ`A6JtOZl!9<)YN=9wEf@Qp3r@=<F&NNF=%-MdA5b#FWM6q%fN>-U{Iu9VxM2}tx@JzBJ`RKy1?<okzGRVO
liqWg*xP|t&ImS{lAf@o&U>->lc!OZ)rM!#^}RgNO2|EFBlVU8mAM~<saG2?qNWt~f4h65GjP{Nsx>}a$OG}WR5c}_+taR?BePBWA!z|V8NAg<-LcZOh6MhA$2=aPHi-_7jGuR@9R<#4+|3~wOkKxTAqSEKzFOTgmd-2a!-fs#lzk0)T6t+*xNfkU=>Lcfb@`K#&ik&pnvAsQ1q&yHVRRk1Yk?YP0mMbG6Os<dbhOKC3%8QqKo2UNP3fFNMl_LQxKcwjGS$Mmtcyr#>)vKKhVJEi)85a!2Z=^gXpR{9uu5(=XVdVmYC2yL`@6{<iGcA(EY4seSsRD)q}}A%R@y7<>XIh!2@&;S41%~1aI;ssBB~|+^UV??1sl0O5{wFxBCiQxS>i|$;?X2Y`HdCkQM0)!W%=c9fXi<`>q`FUDUNbRIY{vtGjO+Z;I|HD+kiT#{L>k$z}j~wxDlq2v_%qd;%hS^?BAz_VyTLlpcPY@fe&k>M7Qj(950K0e~NSvW$6>esR!8G7A}9UjNi3n<`H8v%L{W+c$t<;Bj|j&Y{L7J_caLNXPvi?&=Man6wVYVbg#9A0j3@)FYe6NdGsHC)HipX(2C97;`P)a<7TP%FXyT#a$XWJsJT8|ftO~!$Jn>pTIoF&6!@7&>g5o%XS%JP-`=3~y2P=Bwzn&FZZ;M&{xzf@GJIm=XZ;kktz%ogvZUMAwdj8<yu-ZBGOJj2Xu+1+a4D%|v1K8eNL0KH%5s}5h?9ZTVWE<Z#)0)<hGnUgRdR-YE_^U^=3rt;cvNm&TN(jKygrFW+H<iMw}pj!L?C#XrU!T&$$@DxLLse5W7h@lxn&fCe~2N#eHGNlqF3z}G@<wPyO-YLkd+4yqN&zl$;2n!P=zc}L-(IqIwC=y`2?E9T@M|WZPVSjbcG0@R62z<;Iq#S;=41zB6k|-9Y;IHn)!`57n>xV=Bet{lnv708~~wSl^hi#3lvdl!~Of!xdp&GG^b!U%_UQO&@~Ph_qT2=^rd1b+%#sKuX}zBE>mRePX;3rQ&|LpDB(oXA%tnFqcrsu&PI(E()3Cd#Ab?Zi|z&?urYx11rReXB4DCTg<F7b3>cdb*_d{+NekmMi1}_XJd?+Ayc_LR)wc5Cy&j8)U{asJG`<$<a2u=lYT@)vM|UyCEbkun#nDFGdisjuN;<{m!7xVM-ma3XK7vGu=bLm6&^yjK;LNdH2^TR@C1rtE5oak6;lN(<EBA~3G60z@txO!+<OV&kI`Hvpfdm4#FBF|H+6jUY^S4obWlor8m5Iw@q$XSaDj%a$vFV+Y$o_yXnK7SrkFz`;RdU^tdYlrqxf<{w`gVJ)FQ^hfTOH9kh!MA(fWM-n=ZC}zUl$qn{*;wmI#{#t5-DQSkLe^9#Agi=*{vzy^k6U3fZ$d|=neEG)w<|^W7>>i0^AXhcleXlxSkB3<f!#T#<2|$$>c7(*z#-RON1^@>vN+6|C)Q3OJ;L4eSCfVpBWeUNIk_xI?mtcD9vatV2u?7%QuaoxO2NMjcP$y)dv$IKG<(Fib!gaCl7!x?|BL!-bzR;Zn+t5AzD9-iNYUlZv=<z=^4kBR*q{J#*VoPn~{{}u~HVr^Fd3Xicfmx1+SK&uWZHA|2R30w&TbF>*y`?P3QIcKqUqx?}GVj(il;DV1rbO;aU2Xikc}E);c8x!}dP<4Ag7o<JXc4i!*6S6-25;rpAcYBJ;lCYN@ac8ah+jU(<;wr6z)-+Ntqm{jJQOv#0HQxBGf|pf<|Cv%RBxP@bJq6<}1RW4nah>QR#1Ug}8Uv-1<+om0X|p7gaBV2(lNdhNitQ%$@+ReZs-#2(QP)|TIen<kg8?BpETY(RN*`~7R?%4$=zpqc>$YF)Z+Z;>KZmH$Bry&16_OFiK8J}gx%KWi2t+y4AdH=C!y3~JzJvAQ%{<-4L!M&$(+kMKhx|8-TB9D9YKsz{gn072v0Dt7adOmfT877&{X^uRE~+(A(%S>_pakH9KjBBjDq{o?Z)SUHAm)f`6(ss(Aur}dR6H1ykQCWXzNIB<nkcgvVeHaPc#aWxZ1kjE|H^`W<51WeaSt2gs)DqS%By*^qimRw1$uRU9v-_xaWnWgaC^e*^!QGf~;ZbzA!kog5A;iiYbV`kpI#{3S+Y5#ecKtY?j4*h(}udN!vetlSD;pH=7n8SPQIdlkt*t*`wl=ROW1Hk9>IGZw4EUkfBTLalrt%?hH?<cm5DGIvrUoP*fmK|Lbh+LBV--O<+!8Lt%pzTEys{RSXHcD!lVYdj5cal+%z-J+Z^w_b$d)VM1PEdC*Z1R*hLEo`gd%@jD4Z=j%GV`6k5G;>oh71+$V(kWz%kVF0R^Z$hcBC_0buL$up_sMa@4p?dQgjvK3Gpy__fqTIK75i#b>SyPPETOb5jt^BR{7_H(>x}i_o;Pq<OWgiZBC(JVp8Q?76@$*@6qAeOI&)61mpRp<LMrUq+HIHu=bpV)2x99NES7u9MVa{LiMv!52jrlpihgd+!&gx7hxhe?nVi|H7t96WTEZAtmAy6Z-o`$GruiWJwDL{WR;+zWwM~b^avvroT~D1#IR&RpP=0asl34GjVPnJ$7oa%dpy8>?yFIn1XHttc#V2p1E($NtBEXY0Mn;_A1F%s2!8)^AqxBwN|LQaVRmTCbN5}+ZO6F8B^%YmM$c(b2Q=sMg0LrBJ_{CjFc<UM@#T16_POYch$xo@wE;hd*!^9Os<NNijj*2?JXyw_WGU~UDX_6k$`)Ja;97n%&3jke?h&g;8JA2Nq6=E$lLV&Vx$#B^nZ(}2;?A$Q%Vjli2{Fy^ENkpj5OnD^s(${=7Dche@=UC9=PGV*eh=x0RE>VX57xj-HQ&234c)AxO+6i}qnnlG6=bX&K%|h*+b?!J=!n7qUUTuyQXqhdEQ#i#0;&TAKlL##6;}pq2O&U~<ikC1|J3&6a$1vsIxCU%oNeXOm$Dpgff%v6_fGbIq83ry&uyy%C0VXu<Wq?Nd4bXh{INSl)oM?m+32MXd0NwGG?fl%%J~tx>bCsmMemBot8_MAPPNgM**0=M)Lp5%hit9%y+>)>D=7alfmf_gGBsQ*"""]
ROUNDS,RELAX=10,[1.5]
SQ=math.sqrt(3)/2
OPS=[np.array([[0,.5],[.5,0]]),np.array([[.5,0],[0,-.5]]),np.array([[0,.5],[-.5,0]])]
def rot(delta):return np.array([[-.5,-SQ*delta,0],[SQ*delta,-.5,0],[0,0,-1.]])
class Model:
 def __init__(S,W):
  S.W=W;S.h=[rot(1)for _ in range(W)];S.v=[None]+[rot(-1)for _ in range(W-1)];S.d=[rot(-1)for _ in range(W-1)]+[None]
  S.f=[np.zeros(3)for _ in range(W)];S.tri=[]
 def partners(S,y):
  p=[(S.W,S.h[y])]
  if y>0:p.append((1,S.v[y]))
  if y<S.W-1:p.append((S.W-1,S.d[y]))
  return p
def on(O,A):
 B=np.empty_like(A);B[0]=O[0,0]*A[0]+O[0,1]*A[1];B[1]=O[1,0]*A[0]+O[1,1]*A[1];return B
def tl(B,X,A):return B[0].T@(X@A[0])+B[1].T@(X@A[1])
def tr(B,X,A):return(B[0]@X)@A[0].T+(B[1]@X)@A[1].T
def lin(c,M):
 r=0
 for a,b in zip(c,M):
  if a!=0:r=r+type(b[0,0])(a)*b
 return r
def block(X0,X):a,b,c=(.5*x for x in X);return np.block([[X0+b,a+c],[a-c,X0-b]])
def both(A,X,f,same):
 if not same:return[f(x)for x in X]
 P=f([a+b for a,b in zip(X[0],X[2])]if type(X[0])is list else X[0]+X[2]);return[(P+P.T)/2,f(X[1]),(P-P.T)/2]
def ground(f,x,k):
 x=x/np.linalg.norm(x);V=[x];al=[];be=[]
 for i in range(k):
  w=f(V[-1]);a=float(np.vdot(V[-1],w));al.append(a)
  for v in V:w=w-np.vdot(v,w)*v
  b=float(np.linalg.norm(w))
  if b<1e-7 or i==k-1:break
  be.append(b);V.append(w/x.dtype.type(b))
 n=len(al);T=np.diag(al)
 for i in range(n-1):T[i,i+1]=T[i+1,i]=be[i]
 e,u=np.linalg.eigh(T);r=0
 for i in range(n):r=r+x.dtype.type(u[i,0])*V[i]
 r/=np.linalg.norm(r);return r if np.vdot(r,x)>=0 else-r
def isom(M):
 try:u,_,v=np.linalg.svd(M,full_matrices=False)
 except np.linalg.LinAlgError:u,_,v=np.linalg.svd(M.astype(np.float64),full_matrices=False)
 return(u@v).astype(M.dtype)
class Strip:
 def __init__(S,mod,dt=np.float32,seed=0):
  W=mod.W;S.W=W;S.dt=dt;S.use(mod);r=np.random.default_rng(seed);m=2;A=[]
  for _ in range(W):
   a=.1*r.standard_normal((2,m,m));a[0]+=np.eye(m);A.append(a)
  L=np.eye(m)
  for _ in range(100):
   S.AL=[]
   for a in A:
    M=L@a;q,L=np.linalg.qr(M.reshape(2*m,m));g=np.sign(np.diag(L));q=q*g;L=(L.T*g).T;L/=np.linalg.norm(L);S.AL.append(q.reshape(2,m,m))
  R=np.eye(m);S.C=[None]*W;S.AR=[None]*W
  for _ in range(100):
   for n in reversed(range(W)):
    S.C[n]=R;M=S.AL[n]@R;q,t=np.linalg.qr(M.transpose(0,2,1).reshape(2*m,m));g=np.sign(np.diag(t));q=q*g;t=(t.T*g).T
    S.AR[n]=q.reshape(2,m,m).transpose(0,2,1);R=t.T/np.linalg.norm(t)
  S.AL=[a.astype(dt)for a in S.AL];S.AR=[a.astype(dt)for a in S.AR];S.C=[a.astype(dt)for a in S.C]
  z=np.zeros((m,m),dt);S.Lh=z;S.Rh=z;S.Lo=[[z]*3 for _ in range(W)]+[{}];S.Ro=[[z]*3 for _ in range(W)]+[{}]
  S.right();S.left();S.right();S.left()
 def use(S,mod):
  W=S.W;S.mod=mod;S.byr=[{}for _ in range(W)];S.byl=[{}for _ in range(W)];S.reach=[0]*W
  for q,d1,d2,T in mod.tri:S.byr[q].setdefault(d2,[]).append((d1,T));S.byl[q].setdefault(d1,[]).append((d2,T));S.reach[(q+d2)%W]=max(S.reach[(q+d2)%W],d2)
 def advL(S,y,Lh,Lo,A,B=None):
  W=S.W;same=B is None;B=A if same else B;m=A.shape[1];vB=B.reshape(-1,B.shape[2]);vA=A.reshape(-1,A.shape[2]);z=np.zeros((m,m),A.dtype)
  put=lambda X,X0=None:vB.T@(block(z if X0 is None else X0,X)@vA)
  n=[[vB.T@on(O,A).reshape(vA.shape)for O in OPS]]+[both(A,Lo[d-1],lambda x:tl(B,x,A),same)for d in range(1,W)]
  two={k-1:both(A,X,lambda x:tl(B,x,A),same)for k,X in Lo[W].items()if k>1}
  for d2,l in S.byr[y].items():
   X=both(A,[[sum(lin(T[:,b,c],Lo[d1-1])for d1,T in l)+z for b in range(3)]for c in range(3)],put,same);two[d2]=[a+b for a,b in zip(two[d2],X)]if d2 in two else X
  n.append(two)
  if Lh is None:return None,n
  X=[z+z for _ in range(3)];h=S.mod.f[y]
  for d,M in S.mod.partners(y):
   for b in range(3):X[b]=X[b]+lin(M[:,b],Lo[d-1])
  for b,x in enumerate(Lo[W].get(1,[])):X[b]=X[b]+x
  return put([X[b]+S.dt(h[b])*np.eye(m,dtype=S.dt)if b<2 and h[b]else X[b]for b in range(3)],Lh),n
 def advR(S,y,Rh,Ro,A,B=None):
  W=S.W;same=B is None;B=A if same else B;m=A.shape[2];hB=np.hstack(list(B));hA=np.hstack(list(A));P=dict(S.mod.partners(y));z=np.zeros((m,m),A.dtype)
  put=lambda X,X0=None:(hB@block(z if X0 is None else X0,X))@hA.T
  o=[hB@np.hstack(list(on(O,A))).T for O in OPS];n=[both(A,Ro[d],lambda x:tr(B,x,A),same)for d in range(1,W)]+[[0,0,0]]
  for d in P:n[d-1]=[n[d-1][a]+lin(P[d][a],o)for a in range(3)]
  for d1,l in S.byl[y].items():
   X=both(A,[[sum(lin(T[a,b],Ro[W][d2])for d2,T in l if d2 in Ro[W])+z for b in range(3)]for a in range(3)],put,same);n[d1-1]=[a+b for a,b in zip(n[d1-1],X)]
  zz=np.zeros((B.shape[1],A.shape[1]),A.dtype);n=[[x if type(x)is np.ndarray else zz for x in l]for l in n]
  third={k+1:both(A,X,lambda x:tr(B,x,A),same)for k,X in Ro[W].items()if k<S.reach[(y+k)%W]}
  if S.reach[y]:third[1]=o
  n.append(third)
  if Rh is None:return None,n
  h=S.mod.f[y];I=np.eye(m,dtype=S.dt);return put([Ro[0][b]+S.dt(h[b])*I if b<2 and h[b]else Ro[0][b]for b in range(3)],Rh),n
 def left(S):
  for y in range(S.W):S.Lh,S.Lo=S.advL(y,S.Lh,S.Lo,S.AL[y])
  return S.shift()
 def shift(S):C=S.C[-1];e=np.vdot(C,S.Lh@C);S.Lh=S.Lh-e*np.eye(len(C),dtype=S.dt);return float(e)
 def right(S):
  S.Rs=[None]*S.W
  for y in reversed(range(S.W)):S.Rs[y]=(S.Rh,S.Ro);S.Rh,S.Ro=S.advR(y,S.Rh,S.Ro,S.AR[y])
  C=S.C[-1];e=np.vdot(C,C@S.Rh.T);S.Rh=S.Rh-e*np.eye(len(C),dtype=S.dt)
 def hac(S,y,Lh,Lo,Rh,Ro):
  W=S.W;h=S.mod.f[y];m,r=len(Lh),len(Rh);I=np.eye(m,dtype=S.dt);Lb=[I*S.dt(h[b])for b in range(3)]
  for d,M in S.mod.partners(y):
   for b in range(3):Lb[b]=Lb[b]+lin(M[:,b],Lo[d-1])
  for b,x in enumerate(Lo[W].get(1,[])):Lb[b]=Lb[b]+x
  left=block(Lh,Lb);right=block(Rh.T,[Ro[0][0].T,Ro[0][1].T,-Ro[0][2].T]);L=[Lo[d-1][a]for d in range(1,W)for a in range(3)];R=[Ro[d][a].T for d in range(1,W)for a in range(3)]
  for k,X in Lo[W].items():
   if k>1:L+=X;R+=[x.T for x in Ro[W][k-1]]
  z=np.zeros((r,r),S.dt);extra=[]
  for d1,l in S.byl[y].items():
   if d1==W:at=len(L);L+=Lo[W-1];R+=[z]*3
   else:at=3*(d1-1)
   for a in range(3):Q=[sum(lin(T[a,b],Ro[W][d2])for d2,T in l)+z for b in range(3)];extra.append((at+a,block(z,[Q[0].T,Q[1].T,-Q[2].T])))
  L=np.hstack(L);R=np.hstack(R);n=L.shape[1]//m
  def f(x):
   wide=np.hstack(list(x));Y=(x.reshape(2*m,r)@R).reshape(2,m,n,r).transpose(2,1,0,3).reshape(n*m,2*r)
   for i,Q in extra:Y[i*m:i*m+m]+=wide@Q
   return(left@x.reshape(2*m,r)).reshape(2,m,r)+(wide@right+L@Y).reshape(m,2,r).transpose(1,0,2)
  return f
 def hc(S,Lh,Lo,Rh,Ro):
  W=S.W;L=[x for l in Lo[:W]for x in l]+[x for k in Lo[W]for x in Lo[W][k]];R=[x.T for l in Ro[:W]for x in l]+[x.T for k in Lo[W]for x in Ro[W][k]];m,r=len(Lh),len(Rh);L=np.hstack([Lh]+L);R=np.hstack(R);n=R.shape[1]//r;Rt=Rh.T
  return lambda x:L@np.vstack([x,(x@R).reshape(m,n,r).transpose(1,0,2).reshape(n*m,r)])+x@Rt
 def sweep(S,k=3,kc=3):
  S.right();Lh,Lo=S.Lh,S.Lo
  for y in range(S.W):
   Rh,Ro=S.Rs[y]
   AC=ground(S.hac(y,Lh,Lo,Rh,Ro),S.AL[y]@S.C[y],k);C=ground(S.hc(*S.advL(y,Lh,Lo,S.AL[y]),Rh,Ro),S.C[y],kc);Cl=ground(S.hc(Lh,Lo,*S.advR(y,Rh,Ro,S.AR[y])),S.C[y-1],kc);_,l,r=AC.shape
   S.AL[y]=isom(AC.reshape(2*l,r)@C.T).reshape(2,l,r);S.AR[y]=isom(AC.transpose(0,2,1).reshape(2*r,l)@Cl).reshape(2,r,l).transpose(0,2,1);S.C[y]=C;S.C[y-1]=Cl
   Lh,Lo=S.advL(y,Lh,Lo,S.AL[y])
  S.Lh,S.Lo=Lh,Lo;S.e=S.shift()
 def expand(S,m):
  W=S.W;S.right();S.right();S.left();Lo=S.Lo;add=[]
  for y in range(W):
   n=(y+1)%W;AL,C,AR=S.AL[y],S.C[y],S.AR[n];l,D=AL.shape[1:];r=AR.shape[2];k=min(m-D,2*l-D,2*r-D)
   NL=np.linalg.qr(AL.reshape(2*l,D),mode='complete')[0][:,D:];NR=np.linalg.qr(AR.transpose(0,2,1).reshape(2*r,D),mode='complete')[0][:,D:]
   BL=NL.reshape(2,l,-1);BR=NR.reshape(2,r,-1).transpose(0,2,1)
   a=S.advL(y,None,Lo,AL@C,BL)[1];b=S.advR(n,None,S.Rs[n][1],AR,BR)[1]
   G=sum(a[d][q]@b[d][q].T for d in range(W)for q in range(3))+sum(a[W][k][q]@b[W][k][q].T for k in a[W]for q in range(3));u,_,v=np.linalg.svd(G,full_matrices=False)
   add.append((BL@u[:,:k],v[:k]@BR,k));Lo=S.advL(y,None,Lo,AL)[1]
  nl,nr,nc=[],[],[]
  for y in range(W):
   kl,kr=add[y-1][2],add[y][2];l,D=S.AL[y].shape[1:]
   X=np.zeros((2,l+kl,D+kr),S.dt);X[:,:l,:D]=S.AL[y];X[:,:l,D:]=add[y][0]
   Y=np.zeros((2,l+kl,D+kr),S.dt);Y[:,:l,:D]=S.AR[y];Y[:,l:,:D]=add[y-1][1]
   c=np.zeros((D+kr,D+kr),S.dt);c[:D,:D]=S.C[y];nl.append(X);nr.append(Y);nc.append(c)
  k=add[-1][2];pad=lambda X:np.pad(X,((0,k),(0,k)));more=lambda E:[[pad(x)for x in l]for l in E[:W]]+[{k:[pad(x)for x in v]for k,v in E[W].items()}]
  S.AL,S.AR,S.C=nl,nr,nc;S.Lh=pad(S.Lh);S.Rh=pad(S.Rh);S.Lo=more(S.Lo);S.Ro=more(S.Ro)
def optimise(mod,plan,log=print,S=None,until=math.inf,**k):
 W=mod.W;last=None
 if S is None:S=Strip(mod)
 if S.mod is not mod:S.use(mod);S.Lo[W]={};S.Ro[W]={};S.right();S.left();S.right();S.left()
 for _ in range(10):S.sweep()
 for m,n in plan:
  ready=lambda:last is None or time.time()+last[0]*(m/last[1])**3<until
  if not ready():log('no time for bond dimension',m);break
  while S.AL[0].shape[1]<m:
   D=S.AL[0].shape[1];S.expand(min(m,2*D))
   for _ in range(2 if min(m,2*D)<m else 0):S.sweep(**k)
  for j in range(n):
   if not ready():log('stopped after',j,'sweeps, no time for more');break
   t=time.time();S.sweep(**k);last=(time.time()-t,m)
  S.left();log('strip of',W,'rows, bond dimension',m,'energy per column %.6f'%S.left())
 return S
def edge_model(W):
 m=Model(W);A=np.array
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
GATE_F="""
00031|NsC0|NsBRfUnIWV|r+W`ilO3UEG<n<lWdkWh4<ZJQQd9k7Ivbh@=n>Y7)~_JMlSYMweN>yY=gFh9OPq!|Sxx(v<@4*O!n7UI3ACqXYx{w1l0P98F_lL(EJNiokUJpiXbPL$!vwE3vPSp00})J$=eMiT|gLW<3m&kMOt-73zr3`nv($gEB<Wz8h4hN{f_30LQoYu!Nb5D2!)bjzXnA3=3~ai`$tj#epsZVQ8JX|4=l^ywvf-MJNVrHsBOH&R1rQ;0i4<<FX;v0B%G(Qmuxl)u-n;8DdxjrwS8NN0qj10N2RMcMrBHKQ2GC#EYifB&w)D&f3+-NnR4x4bxP;9{sFBo$+a|8Al6$T2*$}Wt+#qOF9y@`P`@B@G#qBKjUCp61aoKKBG6D+i24{)vr{oPoxcYBDN$}o;M2ilFob|&HBxUB}hq!BoB!Z!9{~14nE*%Om(`%RjsN$*hUqAF7lL(2?-%8A-XI@=m`U6^ee^?QN=Y67-KUycJ7^jq0?+W=6ruQub3$wTjS=utiHa8fVlhioPdEM$$?D?uY#RcG|i8~;JVT3vke-K9SNV^7*RJZ914zGgA)@0mkMQ}HSYogCV{{<))0_Z(b=Ni5`zQrSby%kmtXT!rTg-O%PsL0vWb%G;%uM)"""
GATE_V="""
0006Y|NsB%ii7OZ?=9E{Z~6YDHBT(6D7<3<zvLzFZme9LLTMQibGZqHyWb4$BsYj_U(=#fRa9e;T?2M$sn&3T7S8u_LzwmV)wOX&BG5?J`dx9QZt}M>0-=4tV)MHNr4W9#2r9O1cluQN@9#h+iIxvMsPIFV;UnfuE(bKU0Co$*5tEl%U6-SbxuADlt0QB!cH|WDM&1N9?6xyH-^}fW#!0=q=G5f{tOxypcDmq(_%H+W+!YA6r6mq!6k3%vvsP`C>(DbKQgQ(3%C8vi9D^|UYot;@jua&3m!jhh0QvzNM2pToEbGd{_Ui*^Rla8}y)Zz^48FD9&xWjQxS#okpa>G1aVo6VtQq?)yq-N}5&5@hyc1@9MaE*})~IizyYH=jWKwae=9{XA^go9ya$0wc18<0CO6V|l4-(A0Y`=P%Q)#a7s!N+(C--xZr9#o|46J?Zld$sWWnwP<Oa8TNs_7s@y!{W$*d%3&6R`ZqY18J|=mR1dk&@hc7_ORH2}1sG?v_>x4O8(%2)!(g`zU^U4h<W^+-SxjNgg4=S0d|x{~vaXqyA+iZBK{v@=LCwSpyC#R}S^^6GT@G3E6+Vg+k2ZE5PfRLbUC82c>k~OO$??i?l^-PW?0YEp9j?O*4-^+dVQniamyOhynn#ZAeG0h}76WFS&a5&jnaA0Aq@koiQZ2o@n0#$G2Q5qUIH71o3n~mSTisqNd6{)4%Z!8Nb4MVa>}B7B&!Kx0lU8H7>V{n#~L}zVW={Da&nXuk*yfzMopIWWMtw*7ke%MCgNYeqJSG<c?5&8dpzW?ZDRCN*hD;{w_&@yG?lLh61MxS&t3UFrZyF;WVR@_%%9tKca8mG!~P7{7fT>pTj7czDLqigQ>d1oHE<rbbJ8?Z8X;D?QY^TmQ_2xl?#_Tgs!WS4Z_h{4nU2eD-;64M=k>$Mug-|?s-gi#dwrLYAHQdL;|~IAp+^T&1hxWVd84Ll-)n64Ax?-LjciO`fg~Gh}rM4G|xgm{)vQYff2!~{_Iak#(EEUD7Zd?2@>zx@@<x({6NDx#5vS{v39~c8V&1M0`%l3c@;*6zDn}6NU(eeWILG0MIL6@wfZIJJjS0$YXfg87k_M58X|G*MTT=-zKi8eJ|Av6Uy%uj9sIcBiZBnjlrXE7xr5reT6!$RSvVW7"""
GATE_G='\n004l1|NsC0hbRwDvT44b>(#m2IA4Mk5?AxqpP2me4Y;^uzat0I@nIS~A!I_1Iop}ovv{l2SFN{SEFo756BcDlPICCHcKhkRwb7g+;zoi>mhmvzNH0<-b!R?Qjs`_IJ|>Ub(nShm<VG8>;ufdYb=fOk41VyPJgn~vw{_ABUn50=6(QjLUE3#o5BdOzEQk^SSw-;w`|xYjUc@v@8PG1LNb?h-E$f9AWTT-hsO3DD3dTYG6;E3tZ#iqHi~GtYx?HqUP^unA0C{w3Q6;{KE1u!;1fH}43`%ZlR~jCnuBAJ1I1#0}Nqc{Q%iYJ<16G1-XnsOhr)wa=o(PXr^y;}CH@~HXTBlQ`VaA>m-d1K(z_m>C8wGA51$-DTal@DdQuy-?)&ekTg{(8BGHo-<3jl+Q%%2y`RV|LdY<^_-#!9);C@H=<;A2Che^Co~`=5e`f6z@4qJ^}{??eiG234jjq!DH|fIBP)lO&XASJCZn;eQ)c4qPc$Z2#vYX35ZYsBq-u1`y+CL(CIxDJG9!oJ)P7JLk+9m`@`BG>@LaApKKlFa#vYZuxX8t`}o)75{ypcgImU3S2YBa!+|MT^p0idePFwumBmGu#Q=DdnnvZz3V2JUSpE{GML2DOWfRk`YHp8Sd&d9!Q1K(Oy&ppCQRx~Fg;aXt5_nd53K-w_hFAoSBHtCWw%lR7m#6#j6^B8han(PGG$@?)Fs-}hIOn?^OaE~Qh995L`|D#wdTc!OREL!_h<_>r8RG*XBcWv7Lx;SnVdI35Qs_b3jzufL-B|`g+*&w=r^lc_~i=uN!+Wz_T3IdbBfu4-Cx;YGq?T{QZEG6vn<z@2~yQay=d_bZ*<4ySD~4A$GrzS#M9~hmzF!rd8wPql&{v2juNg@$V_L%hL$}~bkSaRIk`18sUVNsY<NO_b`$s)?~E5ga~YyKz0Bd5+~VTONYHp`T*5y)R(K*L-0_&9jw>W=@5}rKFCO=SEMj|nzJ9uCBb&sBBN^0vav;{fco}4)vfu7D9=flb02EV2MLuizdsz?(<AXbaz6`L{-@W~545)}+8->w5z~&^<3`EbYO>2W*9x6tlA=lZFA9*WyNGKyHW8S15_Tnf_MGKPW853CAIQ~u{PlLII@^h?=bKHycH*8ZCp}bhyOq+`@)MZLn#?=i%TlK@RmRhb5f3-z`<x?(Qvpt(mD}VKR?gOB&%D%Fj>_~9{5FT0(i%Cf~rVkpv8w8fR3U|!PIg6>=Y@WxeIiRv)rvU2U>0IZs1mv+v`~SQdC7<77BO)dhpK-MX1LIS4HYpiYAiJ)hBULfy<We3^GPr-)yYc~|GQ`7qUz%qp<!Ap#49D^EbWNN$YhS{BG}5W|V|zk3!O$HEs3PE8()rrVsT!tZNM^gtPWf)a=ZS|t5UqnIZQ!If7A@d6<1JZl5<Q=T<{CPNf^P>f`SnHK0Nl^JZzQJTP1yd&G*X`0l=*#uMNr=vW!|hrnz*@qu|fI)ExPn}6fOUMZ+uZTX1ke8_=Vi*r7p6oiM@H725w8*^_UC%P-+L0R7c$vs4))?M6|X=j9V0kL^rG1kH1}4?(am{!|d#cCXN?`Voz$B8Y~eNr%&Gnb1!KZIE@@;xc`m?RZA_&1Aqf3+x+N~vJ(pwm4EKPy$<5c+Sc*l8dzmHa`C%zmL?#XtKrJbkTQmmYrWxURIoV*<>vvrtV103l@;`AhJ<a*?Hdbx!K<zmEjZ1`q9FSNERpR++aluktSbb<;K%Mmr2&HZ%MIh5pv=7oZW6+*lY+-Y)6}7{s}sxv#obn;UNKha3hp0$Q&_DUn?lm|uWq9+QhI)1sn)jYvEZ(3V{7c=vo$PZ12Nr`7?Knvvj|bXG*Mx}f|UVI<Np)agC&^?L-%Heu`3l+KI>-pf&>Q8q;&ZqB&+Us>oqaBf&-oZma#;Ly?F{`a5)P)#kN8g?q1TWG+s`rCu=tFcjVi|R=2-<t%Z~P?LO=Uoq19SW8Y2zyyzfRnQPv|89Ok6?dL9j0wtOfSdWk)9zx|tppL2W%`Pc9%yd5u|MpykPurDife-{nVV+KBs%%1stJhpzb8Q@V3UaF<6LA+rU8GaVVytKF*m=wxJhDgJZMs~>7JW{nQ(k5z#*3RP86_5~yt8H-e?6|dLSePIeavk_s(cPusbkdxewN%*C39A+>YrWV8*=ydBDX9VU72nsjxt9`ZXW2L|1{w^3hJ{%rxlBVCj@B3_LLbt_bS`vwh2a3onnvEh(})a=nUsbB39rA>K*3goU2$|6GAd$RuCjPm44KvG2Nw$Et|n*$xByKyYt-bq!-q9FMMkkA!z?asGN`No!ri(U=D^(1ze7Z_RFuYn?JbT^w(exd!-3@QCD;vRooR{$2(8h;95w67yqVe%0@#dxI@K#GS_lHSQ+60s!e*S>BL-JRSX4uHF<m<RxTjOM@7r^4%WvMOj2o-pBWEky8gXT>9ya98J;fp{?+luoFQtuK3Td|DZ@^SpH_Lmh?SMab;bA|v2W$THU&a&g(@rR`wT`~A8l#&SVo+DQW*T57QfO!nm@JvE2lHm3YSQtBE*;QuaJH<8DK{Cg%Y9@4@jNd*Q5qC<%wmL)3itDb&E$z1q6@d7uXU>gF0E7Yd2^VHClb-=2nCj4jK)9x_-DiZB<4s?aT?&@QW#0s2mKKR9AJlki5i~qeQFey&!w#TGZB@2f*W?mK|x`W0yHdIq=jAGh5mIWEVQIow_HrdDUZuta0}2<*SNXWsx+iLO1)cWf3PJ1Ue(Jcu()8Z}cb(w?#%HJTXJ+IiNhh^Nhd~7aIA55;jMZ)a;~M2jX(6i2i5x2;9K0gX+%zn{*$}q;PpH2_>tY&PayhxPIG5AGOGU)9(px45}G_s&pjL^1<O#c1Z6e{Z6E>zhqe-3Vrtq?YkW(&7oi7-G>$Q!W2jTq~!vA+fcg;R;zXUmsPMNrVY(#Yw0VB2d5i^utd|=zR^58G;m@3>|k+;j_fU-A#;aU0nQG*^XF|yB=TEs5KNT}i#Ri2Jpyo`70`p`)MJC^-pu^p01VBSjGzNR=?ht@pb&S*WZ#%29b-jJ;==NGeNrizfJxGn^Dxb#zTj4NWt@|>#~^H>Bc`04gP|a;=v#&)mdV~lXwA}d1pi@0+xm@=zJ_I&W2eSMt41(`jCo3QL-C0eY$^1Ql-G2v$yZ0{0u5BsreW=5j2TwuS<7~u5maO#%lF%kwG_yQOmZ^1Mzd!^uD}$(h9EJF4~ll%s2om7?2PZX0yD65DKN@bd12Etf6xQPqXZWr(T<NDgY5&2Q1-{G0=@{P1u;OOhrCmc2zpN&x?D@G=T!qwC*XIiP>e9<H^gw@dnRY&;^)P4x<riGzArhS&vmsS7--$IyQqZOahaIGDyR(r^e}{LW_{oOP83<RN|}16=0{T4U{}!yp`ASTr26;G;381S6sO{<$HgDXJP=Ec?h*CLPR^XJyytq*F$^jvtmlPNC6uJB)Mr9y{`J1}(7kWku^LXD$TX3loCJEUljcYR$p8I9LN&3u7v|@gsMzD?$*k6UM*u<R{{-}P=<MkuXFJ}VM-;(|G%57lEHSwhBGZl50FN(9g!NQ6yH-eV_8<#iolHW=;gn)lybS#`YV*4<{|;$x%_uS3JhD@>i4A3|DQJY6`-rP$`u+0T{0?so;v(6PP()+0uys_sCiqIP>vI>yCmVrz)icxc+y49-!2%>~g*NJ-_;MuBHmAvf4b8h>1+Bf*$EhO4(Z5RN_;mnQALiQzHZ|<>ub)HmY<_FjO`?exl(q$LH~Ad24qg<C9Ddas%dsSP!T?dKdSz}*6FtWlM@f*>Zh~MSw!hXjealRkse|oW8S97Q&YdE!uB!c8{`ngZ-H-?0PgA)MUu()QXl0^^tx7c0wO-XmppS=LV2WR=(mNc{8>U1{_am#^2n~pg;QV-*?i6lFQZMT^r$<KGpz{;Wj*3Lm$?xg8j{`tnNL@+ZK<(|Q4{2S+j}1{G;eLRe$~_+*15KnB2qc<u9<Bk<Ih5w9rtZ!qe$?FbI&s8Uo{m}XPxDuZNlz-A2$U3M)77NOO7muki2#|#T`K@B0uYx#>s`cht9);T8*q#O\n+_vks*Q{ehljC#+=L;fmMYJ)$F!=iSmvRn0<jJ@fYEn<L8YZ4Uo$W0?T-L08hgH-My}DHrCQ1yu{b`9k4(N0Lz2b@;&BsaCUS+w=F~QF2QDDvGMgxJqZ&HWExkdTxNBdG9cG3T<UM56L%#cafw+J-f!P#^3=jb)oO#c7*PK5qe))`IIt9%Y^6OZ4i3YrfMVeO0ma9`vFbz}ZKX2f^V=~=98WK=kk81{%;++>#D8180BXcwJjPfj(4BLkXvr6e<>nsmb+wd;0ynzkbJNlqS<p2-@#W4mPplp2wGacli4r9|STRU4yQW6ppLyZY9o>LaDOP)J#e1ReN_;o}MYopL1veFu7baW;6w4}-TE0g>+x<N^-Op--|zVKxY8q46Bs^Y+hx5<2ZitU&9*#W{UGHB~GhuKeZ3@TpMp_5b6(H->j+FpuvSg@DMBD}=9Lq1i3F$_~ny3pt5<eTw1`YeM@;?*(%@;s~<t@YGt$*00+OSv&E^$6CEr6|$5tW&>Cs2vJT7)W#Lszg;*9>>a!dZr}6{ZR#M4VCR#Oc_j(2&R>pyi`uGs#Ee$43w#%1MQd{Xn7N;R>5*XG!yR2chYXJlbq8UR%;}ji)4q22=||)zO?Vqz2L-L^QFe+LQ?E5TVDx6P;bTYsC{Y_-ToO<-Jk9u=CV&#gWPz`cI2sMV%PKP>%uj^BjHs}EUTq3z*ZtZ0*-@H7yLb%U{KT!}ioIBEI(`6atxPa91`cweFNUup!!AfqbVF$8DgVr-BJ2BbPP&&jRP6=V{bfb$PGo0c9?(8)E$pm1yPH^Qa)^%CAu?52nCfGk5in7nkLRu1d9=FL^v<T78^v4yqrxx7crkQ=Mry19rE57RI<Vea-aWD?dsAeG{958aqEkYT%$5Rk3r6vjDlpeWqUY>qu0ukvS0ESPN$@MeKY`od3)+g{im`gFOsd|U`A5w!ygsXVPm)U@HSIbu;3(nxkDk|9n!2+;cMcZfwUyfn)ruU_k$X_J1;b~h0-E90tP^&&G<4^bqLIi<hwV#EYfS+<vo!rF@Rlw=^P-K2fy2?#RVT$Hfe}FtfRYKU5ux12b0m~xj}7F#;4N7i_t{mE`u-NoDubmfF-xph`^xE$hlW=_$NpcSyAAq5GPR!4DJ}B@XniqW+kXjHC%q6AO+pG+<a2>*Uz@YT7ME++vpu!Lw#%5G%$9?}7!+(N((4Nw2;=^OZvus8xjCcK1>VX}?(icz7@-eY^&})!jHZg%b_|a)0YI=Ge!jppQRy_O@2?6NS|#hAO+PR42Ad6f2|=%Ev59<;QC|$(SDU3RSw<Fk6NlC7d(Z(Q(u@_va(NRDSL=^^vEJq$;4Y$cT_lHjK-!P^eRkcX9e?dgMp>iY=VU;e_BFMslwpu*NdK*N^vZO6Q8uQd1&n1qHK<v#XmOfw&oz@JitdyOoYUoLhYU~F@Q(R#>mmYu1`={eyW~@msx>L7-XqZQ^0TZ&5R#cgD=;Gkz??utXRcA><uNAgUGKsXGoGaGX-R(qP#9xgh3Eom%h_x7SYqbuCdPw1a?*|dN+x^oU(6lm6@=rK!pQ+lm|T$Z7+hFcV*?A9I+s`|yt-<V!!CBnV!oP74IRBh%KvV0<OZb-1>KwW--RY=!XUeUBnIky(&0+O)UgbaQyW5*XFk+8gy~>mlUzy;h?wUA4Pph$oDcnzUBlZ0pmFtbk<Y#^Q=9{0p#b$dd~q{e&{FUaT-=vlR4-5GSDpSe5T=0y6hfeA1vp+TK}LfhVF_9K6;Tuu8=#m{2!k_IDO+2u{^vYk;({HNwmQ;#z!5TrH?(A=g|TU}Wzq2+Dtpuy6(E4KVlquitWptwBG+1uSF~ATguYa@URjf6UFHMz&t&m6I}6rhx2Tw>kz5G7#RIz&4mtEEVAT?!M>q5N_wpF*{DOqXU4{Fl-kSAvgI<xYZpot}C#R=`ytVWc1WJVq>`$|h?V}-i^b?K+U{gA5aB;Q$1RUK2^Z?g&r_Q%8V?`2s;i~S1J1hW9a0o>r+rz%fC=KPfsG{tV1(w8k3NM~BxbIH+^a|?wGB3T8d?^5K1R08aYI#-<_O&4+^=CF{1FW;zV2zCMf5R{S+*B@Xt~Y3y)Fy06AOO`IMyz;@(s;9T;9OX2f4$W{NV%t=eZF)K?j0YHGE2dtwhucm4Os@Z+?Xr7{pHw6MN%>?fxW5G&JN80s!pKbj?)xWHJUwXJeL?EO5X`xOMWP}`iL&Bo53aompnWHTd+UNTRaQ)npA`L&A3F&A(|SDf$OrbRvfDhrSA6GqSGF9USMxf2cc8xmCvY*B8k8;y1QhJQogp%sW;P9740}*U{+_9uiLI(!Klb6@fc3(^M|6`aR;M;JtS1B?W(h04g-5{-lhn9&w+V{XU387W+xK6SmnY3cv#S;v5$a4)5A|~Pp243mZZNHE7@E3D}z%HI1lj<5$Y!evvx6MD2J_+Cz7Z~t9Qhr>4kA+VS(G0J_d^KVikt)w_8LZWd2DA)%Mv%<)xY;yv5AE!`uTWqIZtH6^P^3G_S~?cXA}i_@F)7*!)I0m`xQ~xP`0l+6Phfs4x{sggA{BItM=?l}G+DYV7e7yeC6l$12=KA*bvAV(jIS&!UX5V#VkjYS%X6g@nSDXw@~RN6xVFzq`G~o9%EGWUiIE?Dl42Y;H4EsbU$Ah+?&}YHUK*8;o%(P(WAia!Ws`T4WRtS#tqNU7);%>Uht_OeRVB*Y}f5;aq~5&U~wgw>AkEI?GaaX>x@Sc73FY<>n602xx5ayX_lDyk;Pp{EXoqeuF5XIJu8onfc~E?{8bD=V#}g#niIJL?$*+EYb(sY>McM4ItXza|K%FEob9A)FXyODaoV47}M0>G`-jT^GiW)D}TnicHl91h&)}oX|uu&v$oz^9yo4*FBfdGwN&Fd$LAW>Fad<rYlfKN%vZ=0*VU-JT;cW1KH#licErreMyC3rwht<k@Xqz)iduzW`wSczHVuBZXD0mBADeqLT?-7c_kWoI02}znh{>Z{0?hd={asIhb&M0vrNQm%=HjJNz-L+R3OXl`ux8`{*P-qOW9f6j^Y^;HZq>6^pFD9d=P5j)ohw2CN<*5cVNt(cnGQY)Z^?tunK4h1-dKR1=UzYxKd9h@Tzw~c5r=e!Y~^-Lbfh2#??ZK7F_-mIIaq+!)%3+!`BVtkhKRB7c49z(kGV~Q6u)*%{%ud64mknH1_DToG&PjuW}}Zb3Y~H^7*ux-<m?H#(@yMVP=HAx=DRJA&0dmQ&<(xX_LvmLi_imax}v`gD1%bC**;)-ua2-lr1=i{#GIBD<FFnJGZX;X{v!qeZ{C4pGTaPMrd<M6P+vm<Q%L1P<e3*Sl5deGzU_Z~gy-gfPj)A5AE_nfU<?;T)M2()o-O*`8o@N*#7cuCzZH-zGY*lYru=p%y{|EqW>QP1civHlZ`&aOv}24uTf=Xat2Nqh{yU%bB?#9iKA1q01KUL!yX&I)V_+Z?5^C3`@N=n3KrcLy?D%WlWBG;j7*lAnXPZ6=<@j{*iJUv_F4h>x&ZeBC;sTex{XKZKN@=%A?9<$5JO9k+GmNu>9V03xugbY9@N`%fL7IV%<fhj`jGT|BBX`sH>PF3PAZ~5|%cCbpzUwJt(Gy?xjX~RSnCw4AMRAr92NtunS1@6P)IM!_wT63aGM8ZsdAJBsl01F6*l<*hsS>WTmr+*UX>K3+KQA(dn?oB%UKo#V;vlW@xd5{~xWHY$zL*?^8bVHGVzVfZp5F3aMr)MeLub}xX0U6Mnc>?G^l--bIyZ9=C-x8Ed1s2%z6-Mf&4D@(J31@J6lC3+Cw!ikUHm?f0NLCPI6Ke_CJd7yxdaOUfzR@krY}l=*Pk!*5Rp%eCMI1YAEihM;;~3K%cilhk>Fp?dGM9+I@Bh0_`M=joI|UV@j`t~h8)-pK)mse5y0n23qHzhh#|Zo6!<KIe9jB+{e7$!*U?g-@Vv3>ORs-yl3eGIrs&%V`Q{Y|B~7JTuocu2Tz<cA;`PWX9I<BwentVRN3>cdk3A17BLme~YY+svRKOnO`u~1Okpcy95kFxMMY8+)2%FrC(8RuX17g2O98atb\nwIvZx62qn&Z}u~#k}^{h{(h{fvju+<hjN4%3=jlhW8lN~x@UfT&piP}Jtgyw#@f*%o}ew|_DFMAlF(os^Kfj5Vq#u{yA@I^4EioSd6Qc)fU=|925nwK_92ScVQ-Hfk3rV<0|CedQY^1)uB~vL_}qkwU~?B`b^NWpB~mosf7X)-2?6ZLI~c((O{q6!?By1Y<$HO82m@T`nN+mzOzN`KwB{fOCfSd0I~ZOJz9M4jDnqCCtvbscl3{%6^v1o)n}OAN{Y38t7lPC2$TvYiVC7hKzQROz>UnjK?S-3BsoU{dGkm9X3UBw*lEjt|#7-bAz2mbSC{e|WkHrxdp8cLbvmh2Sf40vn&p!aLF1FVp$U?;EZNsv^&(zl0o9p)eY<)e3v&qV}_ID!W_6eZI3ZOO4xSEQ&A$1p!O&c%*j3BUKl|XBCo>^8I(_E@F^?wwSm2Ny|9RkjshO=>2&Ul^J(JJ?6eB#3t-BgXS9qqT`{DU7tzSlJ#kciu6c&Ix{*=&`&OL-jK<QYtP_H7b*l!W6T<ygvFDe}2?74_<`hzsdWx(~VmTNbDZ3|!RLb&NZGSvuzHe<ws6)+7>jp+CN!A0|O8K|1LJ67=J<7_*|ZvucmhzX)QIq$KEX;y1qsP-05)@TQ0gxKt6u;T^ndnud{faeDz=6dzQWb-G994p+d@-<M1GVm6|V0QhuA=&N+dPn!iyNmS;`0!+SOUmH6`lv^%x1gp+IiTSwm+(Ef$*Ds?IT}D`VaQvEwwKGf7g?r+DQo8E;5+Y!ip!jWjLX4(8lhsj&kd&fkY9qN4_cq?K`Dp%dtgXIm$r@HNHp3A2f-?)Izjn8!93gQ0KAN!u;^+k$5eToEFpSv~e9Ga&Yg&{6+)xw*J9W&kjYN?DeV{bLfAHe*F3W!0O8Fjm{w6o>A}+t2j;w|TDo>%-a7J<u_T>CH&zcsQvEuzsfT<+GwR`q(O%F&MGO?_RT==@ND7w2(Cv9!S^#ofDYBSlRlPGq4<^gr|gnfZd>=r2L9P^`aH(LoD(Y<-B_x7q8X$drH$X$=>qb|pu(X@SXACt10+ucDss*G3!0-MWexzqG>tEqiVK-=F)3xzkG{peRI>AMfJ^zImsf$x#W3?|$KoP<zE?*q0<Cc97zd+c}RAWiI6^t%0fk8MExzsV>&a`0!Y)7xD)G!xG4a2f#2b8u$xPmV~xZ!*4<Z;Z>`-!v28M8Fr%4i%8RPkDMe@s`I6JPgNZe=N67d}TRNaE@@Dcd3&A{%yOet1pjV`1I=$TtdKM`t#`XbD{A#QfM{{Aa-sGP?ugV0e><qMxNq4zlTDE{WcCJZw^qLz0k|50f{@0hgdC`t;u!Jmr4CR)BTkxOSDcYYuQn}g9u;T0FSjI@rm;S-6z<i4v54fx+30;1H=ce+w@c%CoV{0pp7UT?LE1Jjl9f?k)@8TgnT)h12@0B;Hj&<o=&-n2d-G!ScC;{=Sp2rl~is<JKcH8`I~^)>ZnWG$YWiT@eRlVnQ99+sgjnoc7d_1hJ;NXnl?U3dc*X`V$u-&`z+>lFUh92mCSNK=hi#GI1DPC7YdG}q;o7ZvC^+ajf}as2%OP&SPmL=tn+h-=HdWJ&ct|a>z|joa0b|`h#XQ$Z_t3iKXV+2Cehl8h}t`Qbr((%;kj`j$N;H*cQ?Zxd^d4t8fli{2i0y1H<sx+woq~P)H3)^HQYRS0dl$Kpm0%eK<&)2GxvxwIsNx9*Ig!qPnKk1GO`+4Ro;kq5tEV%8m^xoRH;)AD*vtu-VFqNEZD>kr#ksl#1Gk*P_n+&q?G`pFnCv+{D+8tUNyoKh2boruysY{n6l#}j7q+jjpGtFmzncR#cjR0eF!n*#z|e~y_iJ6ZEirV?|Yom@7gykg9BZdZ)xVN4VkszRrzDJRpys19Vj`pdnl3$%Kj3<gaxxxl27LYo6>QWu8K7Vn^*UJEc4?BH_L^BuLN?aPhwL*mj+Ot{&`Ml$4|pcBg4W%Ok_Rn7A|B^9V=r)rXr;qf-f`Yz8S{n<xaP+-1(^Q9vdZFk{je+T?N!v7B{_Y&@>KCy*suu-S4ck)>lgIMUj}v^4cP7`@uG}JG})R?C(24D<0aw`wZ9zwqvrB5<TQ;tPuKYaM9(IuJ$MQZS^eq0Bf<ycY%^MN4rn0oE6Xw0e_`BX324;NcKvB4;i*4Js&@Iek{glejjm19uN@^tD%FD*%E8XyTr@1YyRz~esSn2Ol+-wZibOAqeu>rx$H`U-55?F5$%O@{MdDZ^?E&#54c!r!Gl3a2t2Nh0N%+qWEwzQF-|ik<E8fV8>5Mk)iI*)#OGL0@xsSg$Lkl~J}IU-b25Kfp<wkwpDcC*ausNzFbN_KR8TqNk}a`;v&rgNq@|<Mbd^zh-iogRf``2`@bv8p`N~lqD7s^L`|H=5)CQgNB68ofs)#MdpVgNI%tG_43Gxj&L6C)#JUTlVqZb`ipMEm8a*{|3A;QgaSG@Ms-`H}DJMrM%>(IXAj@*3Uun}uSJVT+RXv6wg*V|#~R1*YuSXvnUlJ%9IZMG2{*x~K_Pjsd{uD4scw;g0TELS|Q!aK19VknHXO-cdA-$~n%5JwFatfuaM7b#>}3pkL%4OxentbDy#Ya4Aa?XC=O9W>e5<;^*(X)_|F2MM(o&foDJ)i!AK+7lYrS=%I81b7`aA?sJlm$_$4`GVyn8_VuRm5<_*2#f;o^ye%2&z{l)%DEJ97zs)l-?%n2$a`Y+P|`H>LzCKnr?K?-o8s2YE0=d#_@Yb-GRs6XOw&3jqkfOYzR7)z<{ogiD0&CxXJw#-xzjSD%=4vn&o*dk@;J?1o1nJZQ~J^VDv{-*a2gm-zAB@kI);jK@Zhan&sULO6f|mp-hqlfChswT>&O$kr5~qQ9H9M{&~fKLA5hgGnBLF0z3IBOILJQ6O;^3yJT`{Pe;Swnd<Q;Nwz`~QAuXg6sSqw$I7{{!Z9=7Lhw)axlC}kd*^b_F{8s|rB<p{V(VJ#apWv%%tIm#OdD1X^h%1!Lf-m%(nt3be0f(uKaINxULDaZx3pp$|wIMa>WH=1o5vXi*o;x~F=UF{X_CC2-A^O|<-PY#vd+$IW^iI49Lx%2oHWpYoCjROH-;sQO%$ZbE(^*LwJWwOx1f>Q}2eqUj4i&%-qS4fO{BTW7GFXP>7T&$=lt<AOaEbE*Gl&Ko{Jx@~{wxuRU9s-`b<BgI>LAf??oB*M!zxiM>6sK8T%{KtAZLWVJB*{y;sS9K(1ZV?M$PPnLP$E9XA&W#Rw_0E36t7X;bGx-DQqO~JgecVG}Vb%3XZ)C5Up42D7|h0y^cfX>hyh1wu*1z0yTAskQ+icGQ;?cQZnJE74Qi1ERC{Rm~}H<kQ#sJ(TU66SlJU{#@5*&aCCikd3Q3vdynr7DMf@7>JBJ$p*8#zEv{Wi%9LmQAq)|>7|LA)kzD5@#UQ{KI6O?0TqLys30Ay2e!`eZRY@DIvug9Ly%Ousd&GC=5t+^mFd(D#IeAHs4g|6d)i9;o>FwbK@}Y10<y+AbQM9RhuJr=4DVSQfSY#2yl$mOPx6B;(+E89quPHS|=SsizxOH{O2z$+CD8|U3)DyF(cGov;S0DO!j@#E+S;Wu0TB%_J=BPbwVXYE;XT)*tPi?c2E%UK}X*;z_nV4=5(LP-ZUOOgmNRCMBa>BB=faiPUs_4IrVMcz9?Ai%H49IlBU)?P%iX75=a4X(=>9pvq7zmqwT~TS?G_N%6zRx)hhQh~rn)&>>knfxAL!L7fR}h}O`6`GgwWyj!&4wpgo^=i1lXrv>iPcisbbvGj(UX0cR>k9zA-&T2YiQgJ-nYM!?;+FH$={c1Rp0lSTd`ivt8+%cVelVl(xnOmYz_aWEJwdIzrHWVDa9|G`6!7(%yg=+0@Np94>Aq*dpYELX><E#hOj6o%|YPCCp=4~eJz>vWau7MAiR*6{H!jjq(5D?8ZUN6Q}0judKeR=AtkPy0Z`!;22W`fK3RZ+cF;42cy9j(rqtZHJr1YF<3eB5Ofbi8H-7EUL@__Dh$C6ALI3guyQ>U%?q+2&Gj-NMV(TIabz57qsWCTcnMYYK#(gfZ\n?h#o8p<}nU4eN<5uyr{58K5$+zwGaPCK!%8^Y}#rbNJX%D1+K~1t7cMJ@ve2vrBT1sYp5)qfQ%T%cCc-TqBAF89f*H1VcM>c#h%)K!B%i3^M6h!7lI2^#iQ)f$_oyK6^X3mcmZScW@GLo4hy&(tM)wF^X7wkUPWAtdyVH>H$*TvYZ&A{n*Cih4ic{B}e9%>|vw)D??iMadNN+i<o|RWRpAVl8DC|M{PTG@^2-t|8N?rTgR(@C?hyt$3L^YhUWqyZw;l$4qX8jB-&qo74SMuY6)f|?>t3@p|<U;JT7HA-S4Ngv;>2x9;Gj}#JCJg@&58S9{FX=+su_fGpYk-!LZYcH1$iqNBMqK(e!`NE{mBI;(?^6SB`eC&xydxx`|v4iDQ;O*4}q;&%k}>L6KpjP$kCXEG-ekN4syL1Bq8Q&-SiP__W!+8qzvuhzC|3MWYZHAx|q>@w`7{H(OYrd_)9AFuMbROgorY@0E^k{P4dLzE8RXok#4z#D6m0o{MudC8*g(3LUhmeoSK#&;P)?2?fs4RH!G(kzomewM?N=h2{b18f5c@NN9oe$DyoJ#sZ`RJVot3*o{5)(P#sXt2=-_dCBFW8;a9D2pU%ZQUmspmc95ea-L{vT~!*N`YHp~M0f-wkXs%PjRf&uJZ9FVo)g<oFs^oM)k8KH2%o`!^Bk8G2JasKU9;9R^0;4{IJuGQc$Gk)Mk5Mt&Pea6y^uA4W}vACY{NWGUxU8rK2;gir*f+E5#$HugD&5G(e^v>zxI$LF@E$>&|4xEB0ZR`VG^uAxqv|rkq=9xxM1Cn^=bI`AtKTU>mOxHD`_ZIPoj;5#B;VqGQG9~kdjcNmPU%(-~tENl2cJ9hvM4ZrBnHRJoK}A^8dSX<R6?Dzr*}@cM`sVOdBONN@79ik+yxsCIiQF1lpO|%b1btXRqrd>9m^s<{YU2`v_5h;qT$XF{Dx2xcoR`ungRdiFo)+xovpey4lYHd4|mj?RL`wdM*4_++z<jLa~MEgbFfU*KwW+*$MePAz#}%V$2ED5sRMN(q)bkxn4a`MuconlkUHZEy&EM*C*Rh-Liwjj@Re>h}h74+?UyR3f);Ro#|A>)IFi(vc_}VWDhMb53^zKKkV#Xe_R)DIK)QHCOsI=VSZKxFnJmd9ky~8%w61xEnuHLJbMXLhpRX0x#D~sW0cvaPT!x17U<wPH5Q?NU{;jJ%5oC_rIFHj@zNT4=e=-{hIrTFkjSbMGc=~0Z5ps7Vzo(IiiJtK0wxe&`Mz*AH$EX9hKXVlK#x0X!0x*&P3l~h^)wOd=uOYajg!IUXM}Ilv5pA3aVfw3`DjV`#*g$VzJp3)(>Y^BYq|9m&jxrik+d)_B~}Kba!KX4sP5LHND5xT!dkJpL^qb{S@k?BfUFLn6wt?LmZ3R|(<Cemi`LTCcS;dFbwt*`4wo%``ud=i2V{5Bpm6fyj{N7lw0A7O+w3jdiogfnpZ=4p{|0$_?|iVWNFiO6B=xbYne+n%o+m6|^hb3%CnG(s=tVE^wh$_Q3|d(mHT>F(t>8XW4SJT;$exdlM8|I8Sl0M89&7*(>&xu?Ak#?t*t8J`QF=#?^L)7N#p@-d*B;Y#Wa)NIf&`l@R53w1e3NQKW^xh<tUWUax9S2o39kb|-)W?u3S-fkw0fE}Im2h8(p|{RBZ>r9^IEZ}Zljj5$wY1fnpe$lbwg_G;2mSd1H!w>HRbrwBGpSOQi5at)|A(?Q_=URwXEDY*5d3wf923@ICP<u<D+qH{wsBg@O6HViW1DiX^Xt1E5jxLzoZnjB7|Y%9`z4a4Vr};=zvdsB@4y)@8ORHS8ygx;*r<*RM$IQ7|Nn`99IKz$mG__F=N#Gr>o|?kj$GlcFG8`1PjjoWocc%BOsG3H<vCzq6RF_8aWu_{Q%J$G~fJX#c7Wx0H@ch<kVUywO$diEf=ixwx;|>|89*y;hUMr<qtVADuu`Znb5l4nUZby<Ye=6UHKODZvY!}^t1_>(DoIUePn%<b1jo@MX`SQPrt$~w2k*GQxo6{xlmm07TI<OeKq*vfX{!#+q50?!@NB)v5p_`^XvLgqLQM;SlSlz(XqQdsx+2i84ep|ZKA5#j&{RiWi=i>0=z19g{2BqrlOrzx`N5T`PjRVuxVi-PJSLvL{AgczxS@<{vU*NDX80u0{B^J1H*4Yn#AXa^1#X4B}3H7GGfBn6l9{Vw8Cw9El*QcGHQ%%A631Y-|41UuBC8~!-?t75v#~9u5}e3!8k-Q`{>jqCWv`f{z=9N28qBGpenTqlot+#BLkF176eP67Y{}+7E~vVz;*H_TD^~E5=L976}-4oQQI9dQDN#z4wa4qqx~Ak^mF_DnatO-&U&wA;y#}}N~UgdJbHuI)JT4j)sP^LIC(?&7_YTA(J#B)dxc_cmP7c*?G%q2O^{^0GH6Yn_TGI=2pR0-3H(+y!bW_OWPl-rI%A2Y=b&kv3UD^pw(0F4EM(5x<p7P)b&v}jBJ}UR55l=P;@?AWvV(k7=pC^=7@=x$U7PUXm*mr8t-)pt4zIE47KARkdil0q+kH_fV1KZ)U_%ouDZS7(lgB^S=eyd8QbV-HdWsOmYs*4>9<jav2IN=Kd-<%_+`k7S2p{u-1keJ45&&tlN?}`1(G04)tQrxtXYklxrBl}skht2hpXKd8QHu+@Efb|J#$6UJo$2x5Vd|4S<=PIR|1#%*KAj@Ne9ofWOgnKq5RMi;AO7X{4eg<9`+W)yJZ%<#--r(}!7Io;FPiB)Zw-=M&F@Sl`~I@(zJ=pq1Uk}9Y=zeRaBxb@mt4l%IzV_E;|jOSAOCnd9C*qh*xWO2iT?O74kD2w1Wx7GON9FHcd*8`P7R(TEMvR-_#1lCk&skie0X=AlN8X>Z>}T6zD08t=C4t&aV8GGkLd!QFh@`uKO21MAN9N~XyeTkC{Bg?9ab3F=kI*~V3TaJ3HjCWuUes>bC;k44vlv&>k*wsESr}^`TBqLlNoP6xivz2h^?tGZ5iJ(5^Wyfthv6G4ri_~m%dy11)^hJFwKpeIL|CwScpEjo}vBNJaep#AfykLwc@mRU&+FqHwhfvVqR;MFpsX6d#hFJE|^r25ym|75jn^1<`v(jd;9-_QMcn`!2Az!e!VadagtF<HFr1xvjFw2=P>bNhQ87G%|0P?a9I%}g&atMC&E8x^F%JFW^WsonmdP9>%}%7FxYf#GO4cU|Ae(Me3-E)H|<7geF!BhI|eK<gVp4|n`d*>D3|NNn*1!gFl!}h8a;`0<g6r?S>W>y<DqWiif=zsqbTSLptWwAAIv#}XDTXb{`Yubi)l5Kr@6_6*_ew>J}{Y?@%|-C6{G^glPI%sc<C?k>cA~#D(py|q9dh<J})As%wR%yyf==etW*37lm6cJt<A;s%0klsbjL8Wmeh6lV{(0KIY0mozin@MF=g5<{}g3Ts;N4lyP!QAB~)uy2)D7xZ{0@pn?%5MsI;;gSgTh-6MZK6g?RD~<}shAMol#X3u^o&NUvu1(kJn&^+e~+#Xg*w{dO=ddw^kjNubD4kx8`S1?Dj^m^LOs3$=07TDYRXf`kpT@5`@*>>uue$CR5Rhjw8nKqnh@cvsNxYI^XpK)G((yP*Q#-|egCoyj0zM0s^Tpb_i<xT1sr;_W{jj_SFOf==G)t`+&A=$H!rO=6PRqRFN_r?45Bb5PNMoK(k*r9bP;_MUsa#XBxVh)1BdTa(=`7SVG9#|i*@pc2AARJ=b(f=4*Pq`0Z^%Ehl8_=!WJK$aA=0bT#I+>62fGaWFZfS4d#Y!yhm3dX%8^tMw!%^$>!o{RroHKRr$ENGIEY9MV8zbzWa+Kk-M_~RqJJ=hn4tNH~#w63sXLq6oIoDC7X!08+$ENR)xz-h@l`0A<-$X?bdt91~%oPJXmwA*Ki=KO>RpsLAd5M<$O?Ji`{?3_M4V5}Ai3v+)gh~to)%*`YvC9^gjpZV3szg5e1T9Hm#xjOj+CbEc`nZqVD34a2M6GdbCR8h-{5OoWFxr%m(G9nLWsM_j82s1kNGwSf=;>@K#V1_?&6E3V%W;%zpr4T#N3q?abI{Lax\n;~sM@c9^as1X+naKQl9ZphV&;v6V(L1i;6V{PqQ#{z2;qeJE5dY2oylHRdLt-0PQtw{1Wgv%<iqpdr8Jk2>QgD-JUr8iHyghObWW8FWrw2zv9m`5In8-gNE%p~plOEL|qKGh+S9wCjHd{X1Co)T^Lji)7K?ERjVw&{m$5!0{DA0wNB(zo+;=;9+(gT}>jX!LYC+AJyZnA?|eJ>R;&Y7j>CzVWLW~;R}cF30}cMFmmcH;SO}d3nmeL(V{5t7#-LcKh<#lk)e5WoW?Ux#ov**O@8isX_xi_`Bj~X-ai%ZRJuR&`4XhT{ys{|kZVAG(8Ycv>yh(%B>vu|#<jx8U)TCNP<h<>0sG#{1<n&ccMMrh_r<C56^cArXc2%;u%T>ov~+2f|4)wr3+-!y=dN<g2z3|3-e)_oEMKD{nJ~8=(`v6sC4=j=Fdtbs?cV8GbMO>_WSUju=G7`)SYc%=TK%3+8ckv7$FKC|<<ybd^T5T~XK(83<CDdPN$NUOP<2m19p>ImF4_Db(#S8fuP4L)2}|nSQWS7%d|jn2OU%l;Vuig2S~Qf7^+h@Vca@J;rWrul&SCfq9+kWuyK4|ZLL|z{?K3r5naBwT7qiJckvt!<A(fjg9-1j*HBe}gz`}Tq*~T7N4()!(I`3Hv=&Y6IQ;p}&USA*K#(8UldjCs`(hBH5*%5i<j3rx9HDn9zIzc?8>z|}Dy>6c=xUNaf%<~CMxJ(%(JT}fdk}9lHf3!oaL50{h!^+=(TL|tTYHiyFJK6G_J^+klA6Xeco=9lTFZAoCbq!9B&hGU_u6WRKw(C`-1BrBR)j5WNgLbFcU>~6i3INj*@mF1%>Fp9?#svCyoe#m-ckj00O?HbF{@lw07ZLr@!Z%vOmS4fU5KiFAf=8(*`4NLp)WL+XDqMrpW=H;TE>#(QK$obuVq*@C68Xbzaw>4!UTG9v)e=EQvZfjsGtbRSRfG{rNkDqC7s%SMkyl_6`=?kEANZqWR71p?<EkO9+zjdXTyPZTysY^+a(R)w2V!b{n`d+Kxz|eJ89c!q9JGDSeMbcA!Y#o#H0V^wRVK93uCcyK;Dce>$O*bETjIdVRLgmJwzAxH(FS@Lne?|I_IJph%udpLE74rMRqiT%mX9E*G?NMaD;{VX)80Xqi{R13Fi5j*ZQFiUY+5B`N2|jn)~d){WAa{1IySZS`XL5X^Zk_sv(F3aPtBH?4;}Xy9m?ZXK&w#=<cc;}moFyjl^H*Ql+5i%h}jKhkqFyC+^jW=^%62FFBo-1DO9sGD>^FfjpW`pQUPn9sP;Gz810JGzB7-)-Wl)5NRRzx)+Z_v<??V2=N8xMCj{Wjx_;c@5(By_j(4y>!KtaPB0yFbpT~wse=jO!pc~U@L;jz`ILKdS?iTkV(TDyRQE4I$3($RV0F9uG;(ZwKeWe>X-@~hA%`=wAyS&M~pZ`(GmQ+V;-iMw2_dTDP#?mZZp5B6@=4GiZwTK3IE3Kgl^wgslb@LpvviZJ@X~J)lneU|JtiFc{jcu!j?1ZYqh_Ea|ll$vx`|ZgWi{w^&;*9s%J(=oR_8OKZX>Iyp5qZ+wZeuo0YPoQL9)DLS#dHo9*mpcy>WAUIAIRUe+LY02(x6-Sxox|2KmlW^LE!3G!r(p5QL=ya`57mwgP2)e%`sMCf$&c9eZs#-GK}Y}kCg@`q=iAS_EKD2%Q0fMUs<0QB$|1;X`#fLE+14N`2lmy=JB=PnB+CP$Afrf4EF2_He{i0%Z0vm7UFfuS(rk)HP2s~lc&&I*cVo`)rmVLr4mOa1Q0!QwOFp#$vYcni=FNh_s`4b$(~{)ojy1;w<3BEGIe0VZtEa|tA0LY38#KrRq^jeY>)%jtjQn^m>4;(Z?OPp!b7(cSby{FWC6aThuc&s77DSd-a_6R-p$~rZIpPxFKrdF#0UrNP$eu!6Nk;O4;>6DqZuaQE6MoTbQ4@t*I{ZcXj6I~P?U#mtb$5ed#H*Ua#86*F(4K0#(pv?_!*$B9bF7rsz&P)LKGtVFO>?Y0Gw{9H&R6P;oY9J8@dShiyH$YxVw3wug{pX@Ji7b*zpHMf9-$|2Y<xZN1ZyEOiqHf*52~N8|3(o&oV(W5$a@d<t9c84phnlJyL=z!;(&S*v_~XlK_1uKOZu%$f(V-8Aw@yKu%Z*-xAcp*1A4nN<|ZJSRB=aOwd!77}+l96yX`W!2!^semdae$E;IW1&`2J<ED#Q=8B4G*B13`;ZA#J;3!-BiQsK>|8^iob2qH2!4{K$#bkILZ#Wcu`Se}aNL-0o-0qx|CP{}xymuda|4|T1iX#nc+(B}%4o|ewj~rV)`U)7rLCVJ9e_wPp`|KoMn$ZI2;9I)Ep#nTATjQop$g5S?NYk);e#7B+HEafyJ=8F*CAMM(jX!?rslc-{Jr@}UF7VW<Xt#jj!S5r3e719dimns{-LKN`>*uz^I8hP}Q(hG{aV)3@-X5oC*IcMXR=9ZSNV1fIVy=U*M>^Zl?sfsFgb7wDk&c&D$^YME3~}#smFCWd+!@2Wmz8L0=-!B+Ep3III^Pq*kxQ&UT5e%5=qE4DIAU>ZNYwnGKyesYbuc(Hf|LGRExDf%$r6el4rshI(ZIr;M4S=cZ$21?h*adi&cDKS81Xx=A&&VvGPC+jYx)ZifydRQScQu({9e?bT*VJ1XX_m4KotZyRMRiv$$5XqrSX%Acw|2c$N}=uI3(nazTMBcVVqi2f%e(3z9cj<R3iZ2=Bo38#EVH1S5}_CuzctXe>*&i{FEkZG9Tm}Oy01Bsodt#as4nz!ka_Jh%uBw?%IEt<<UEd%jueqE9sVMX8NLFtFDrE#0J~)pUn7JtR@gd=&^`?>9V>WiKRh!HMfKPQKf?Qosln^gZnX9Cv{F?t}iqbFnEJwmWhr_aj~Z^ER^Ck<Q$i&*TNh;ZIH0gFdu}tI4(e9*X}d+Ast_8TMjiu=^t^KOy{<XF~;ZX(!ZRu>lQZnD@8v5L4_m~gri+0u(I$6Pv$|Tep>pXY63FF_ybA+jj5DNK~WMtjPRV+aFis@dj-~hzla*$tDj7^=5_NTswu!Ext=2}?j9ytwM6RxeaxfjkaZ+|A2b#@j$@%pM6QuW`HAUjV!g7{C)myzp$A2uL_PX-*k_c~N9-Z2fQkk1&`$#kgCeiGNuq;ln!n_p>a7p0G-p}A_F8YJ3ApK9`noFlr!E%YwAwbP6&nDZjY*RvM)M9Cu~0sg#-FV}S+$pS$klsv9jQb~3*#_MKn;Wk4P1dx`OZo{rIC>Q@^)c2K69*fyR+zSJ`76cj1FtM1Zuj9S}_K=jTiwS)v2d72&Dq;=R2*_5;}OuMpKzs6LW4WySal2HK_MAY-5E;ZKK82M21U($t~7uN~(=-TM9&0G2t%X@#EVnmdELYMn9JH(6@32E_N>+Q-4tKEkfA&i4*S>q~V925SI<*xl+Fptk$xj=p}*O*1z~h9`ro%_Nwr1*AOXEAs_RGz!$@&=gggWXByO;sM|Z<V1H?%cYatB&P9P+5!RBCZ8f4_$IdTolU$41yx&oy>6f15tS)j`UN-|%VE_g!!WukVTf!JjmZ)l-Vhp69H=jz?l7%2DnmO^1|2j_xG7yM(&Q|X$i`5Zx_BUW=Y67PR7l9yO^sUZy_6ywtxo_As*RS6J@bMqAu<u>=9;}a{dvUN-9vZ#jSDQ<Y-Q`8sY}Ig9*G=sMx!U1WML#EyLx{+XX3F2u%~(|yzLg7!;faJ-Yk}}A)OZLH>b#uDxV37^<zD+7C8337ZWu#7*0RBJweC(~w$$kokqg6iFxTPv06~xKV)>iY+F|}`YM!-E;p6;M1<r7L#Ns5?kA$tsLTm5RLyJ)GUrK)H5K-?$Xz#?}$#E7J*zW{&m5dbYwO;FA3A<hH`4hs!dMX@gKK!ab;I%3ueWVDEPu8#P2;&D>K&X@d;$yRc>ou5~R<5(olaol#FQUl9b)%}Gv6Z#P#kmeAlm|aVQB08Lb{!VFP4#8#*3PZeJv<)PZfkUEwHVKq@%Sur1tT`U+2J2bu+0#z<vpFIge&3&?0P&?{%Mv;A^G68t{jCIK;aexVYo$dS^3wp\nZ5#?-6>MNs;~XgwOw1$vTbIHB-ls}|yAv{uYbj#cL%%qScxih4(}75vd(r2q`&bS-q5c2`cmzgFE2|g+E1^|kJLA7-OE#^|ya^_xW(2k$F=R|TgU&o3!b~I3gfTPL2qH9PQ!Pp6tP^JinNa&NVXh&a6u|<NHA!VHnW16qzrtWqqpgJMu-E`T6-E%yjf9|CJs6~^GL@hAWdkS=yk-*i1X)aK*p1|@it~ipe<Bbd7q>Mmt9#-yNYniZeM)L80ImtR%vA}E$nf5rO?5e4i&nW%y5q%|?%TXCtv+!7dy`a4I?#x02oPG%icKJ3K?8r*!LDD;<2jlU+OCDb?N#_gYS38qt(HpF=ex4!_Yx7ZRy-_%seEbqTDs0nCO}=vxu`1F`MIE<l-LKR6S3XMB|GGa-`+FZmszreuW=}u(%r^ozDqNh6IUR-Q8t|uj_K#rE3-vl*q`Y<iIy@i6T`cG-POcEPedN=Pl9mFtCyglD&NpQJqp7R%Rx~978>kHwr&M8v3<z)exn7Pj^adsd*=&rXleRqD0vEBnDHM{`dv^NK8aqhoQ~Um4g{zszyJ{?Ri-lw!-=<;^Xlz*Z2{T$Yx0pO%DQ7rU?s$6dh^dwy<X6KS`@7v+ZP;G;Xe=I$A*(3Ltub02IeRP6w+&bcZ-3q-=C5NcP&AGm_(WE!E|l9%Y4=t4oSPUJY|+=$IAj?P8;J8@IJkEv{Iqb?i}Wo39rvXRF+&vML@-!+*@jprjgbE;di<>|3T-S>fK&2v<S%SV)iqth#upSg-cs7qA=s$`2OP%3aZOwMvwFd$C&Qu{TQjj({q4e$|%W*6}`hq_c_o|mt#rGz9G4Y>y~cNR=l1nNF~l%kFTc71(t33mw+vaAk~f+Y~>!6oa||cMc3x90g}A0h2WTS_}1P$&|iCSv@vo>?3q9SG&@V{NcRC+?T-!Q4VcNv#B@JPl<??IZ5IANJP>LK>?beNZA(<v*a2!p4TtxI=|hmScmI4gcz*JVQ#gS+%LR*#Q0T6q78hgnqHk|zg02^R(D*Gh>w(0Piun5PTD#0W`bO!!Wu>nZ;v=6pfLjA)-~AxHbn5Up8INEwX5k%=ct8Jq{Cz5zRrXmu%Gjt-%UwF3ge;3A!9r71`F5w{x9oN+)=$z$seKnezmN8-wdNV87K$bbn%nQ;LwRH9f|N;&?<kn?P(z++K;Nb8L^N+=b7>|%=xgULY8!5nPq18&MOu@a$QEN!h7ztYG8FhtXJ~W82)&~BeE*K+e4*AM#Cv>3VltP3Q~Kicr;-JopH>!P`esC{a6NFeCNisY$BJ+y%o;*=NnWd9cWyJ7dI);PcyHeebvYsD53VBEYcXB$!1;)%6=Q1cP|#rxS;*R?kiZdu6<A|s(kO#7%p|D!_y{rwpt9RkF!+_=-9o2dQadGSL`N7cF;H**-ByRZy{;uuDN%71tc$nr+@@5d7LRzQnCb*!aruK-tQGIrFj6QR6BSFa2lf56UgF-z_#J4p<K#WyZT0js&)nWPhs=DDiDe#TG*u`>Vi_ccXAw7<7b69UJHCqful;(;_i|eXd5r3;48mg6@^Tk`f-l4+G0$nuv%GrTvFl4RphykU{q-4hE)Kw5Fs(^;=}6TRNx##_A)v}H4htlPkst~u<2h3D-EQYE8`o5>)3Lla8TCar_5GITk2pckqtTO)a*|DjY&XJ95XG*$+YWN(4xuXia3};Prc$9%$Uo&GQ{ryk3!lnRlBWE22?n3WturmgOr{MG89M=kvdv5ZIy7(t@sq-fdc%r8wlVedHt<%N;kZY9^r%307pme4ukpaQ-C(fEG0}cUls+a4uWsw4Ly>{AVJTl*4g{&dnvza4L`5dYddTxABDWC$`h$%XE%sw5B7ZZgp~Z&909@kNmj|9oM<*TBZO^}n8&WX=#I<j=A*A;44OgBXdYJBH0~fWK{1m^L6Wi`2#?4CVuIvuH)XMI37PO~71GDyjHBWk#tu1O$tLoLc(THk?1S-T$#HxYNI9XOJ4e_LWx#zyh*x<c-IKvSd>9B*DMqHVfqEOjf$-;{4oMSN_2-j&IhflWYq|hVwxH_`pSyh+&0aL-(ZD!xG!*}xJvUA<jzE;j3A`292wYMM(MFeo!aK7~4h?{|Esr8Cy;Uf8~9B1T2iIxWfs~gci<|Z*qCs+`+HnI$STM)1By%~%CoSLGKsr=Vob)jkiqR|KOMJ=5TEwqc43I!)&4^XVRucnX3!A;OX4?j{EUS{^wb%X2x%XOKy5Z_a!_$iLhilH!BdwTdcmzQY<`8IYw-Na;2`;WVcsZ-NQST~8Wvl<gXfFRh5XCF}0;NeO=Z?Osc!2i9;aVmd~lG!?dbBsh{UL{TVVvT$J#wIUq$=^bMdycyskCIIYC*$S6t%_Min9Z!RR0aeQa82NxcW1LYfv0ftO1}G2S{=tV{Djbyf#>)^o|c&sLdwUcM95#nqdX}Up2nzh1LkgKY?;yh_Cj6wgJ+;#d#=Ix({{<L6Ma1MR6qbzC*Ar!D5JgoG9yzwk#9n4oKbJ?2JBlMsBiZ5pM=QBgr<<0E@W_45}Bc!GVcumkK~!hV#wPM@SBExp~fAc-zqLf&fj~Kh{&g%%fbp>Os39tIICd==Mj`wk}V)!TFOn?UNa({^u8)L$itCtzJBpE=kjhJsS-mk(<X!#8H`;u4~qhY(Gyg!HS4X8apB#0T%vIGIaONj#AsP@Z7tx9jc;ABPf1&wao`*FZTa3-g$I8~k|4KglFsAf^Cx%1KV0WDp2snI2g^fP@&b8g(hMG+wMo*^axFyjL#~R<y=P-HCWIfrP@~JQdF)ksC2DUlR~N8@CsbN#k)4Ikw4~4X#lqfie9@SdUw285m*6b;$*M|Y_eD@g(JWX)qAmj#U!n~WmAk3STI;|jk}4*>bFn-3+%S?bnB%R#&iPoSaGK4-;sBn$ZgvZ5<tcM-SKXQ~$Iub*$YD_<2j$Tek*I5~?{5ym4&#d?<M<p0hG@+mT|`6NYFws4<@4^#LpX|-GmCan7Jl^I?y7Xr?v5rMwthLLLR{Q|#^Ce6kFw~TsE~xJs))l$*lnL{r>>xhdyD|j^3N|bSt7c;jb?bCT_?nmPmevS%I#j4dK}BYtgocp4gWyQeY=cPa1;nFITT!y?le=r=_G!JG>91&-g#{y9<y(`z6X@eH%BQZ5@lLm{Ay#fn6mn7H$PWa(WiYG9Ert^Irsd<;OlStq>}CGD&I-R9TMeeJLQt6ja>%!NG!<H1vh>3ir)GeK?9=9mHO2g!Zf(?YR2*DbU}(z7b^u1qjfj<e9v6VS?i2QvN5H+{rrF6A13)bW@~n{1`PN*H_N?^&Pmo(nkfSVLb66Y6b;z{znJi1C}pV0;?u-(+ka<ly5W@KfKQiDCl7izj`rtjTr<joS#7Ys=RHJ9x*95CP*6Bditaev2K;`s4gz{-vCyIHhuMUVaBv0Ee8<oK*!a0FpWdX+IxOjKjf7iZ$3~LYY7$R``dCDWI?4!0@3n0kGGx&~)&8utISWtpk}}-qpBg>)_GWzu<0+6m>FRprgQIER@!$~xNiI<$CznA*2<VQH^ZQM~auiI7mESUOaq;5MY_XZ{^N*R!C1j~3S0kqPErkknf(O9oqnJ?}7`B3Ux^~opK?Ix{3I10}B$e$#hMI0WChJRw88|OPsXm)nQTFua4juF_fg7nT*60K+<n<D_f-<I^B_f1ka}NIUjll8r6y<21jQXd{-FP0_Zo6=oKdrEL4jhLdFl3YLm+GdfDuDePt+e2R2^JkQ`l5EGAL$dsvd$$n2j^1Yy>aTNp{QA?qJaA6F+hsHZXPejFP1Eo^FID~J4X+}@e4%KLi+dWd4ka149S4iIV!ahhoh+h<5JS@EyqZr%~*nbtY5vE)p^kM$si>VnsJ(|fknSAhKTpTnfZ`pJ|S!Fdvgo)k@_O-J{sfr-lXY=xUl+8K~SXNhx&VR!_W4WhMY&b#I}zh3#nN7zol)?;8n0WGI`r9ASACw(p|NR7QR(FwXcpak`98yP1uW_0aTX5LL(Ysoj9S1An%xN;(<SFRxQnq^M$XypM;IbZ|u^`BapQBmrTJ}BA||=\nr<Zb;TZv$~>a^UGUvOPSRwOu=blRxb9>506oRydY7$-h~S0R*K<fChdfSB9#xsBt@jhQyB%_T|n-PRcLN)ksFVacUFzyB~{-dMV-b^9F9F&p4*nN0wK8LenjE4H#j#72my@1sHcwN$hZ(Q+e<B7$tEY-s<&&{n0#v^;B^U*4;sYg2nju{XEGqkD6(r?@k)mj@*g8$Jtq7bRFXb?|D_4e1VB-R^nu2R3lw{KbmQ$ZMrJEpY_E+lF*$Bnq6Xa#1q&?ILPsYyO)rq_L&p;9tBoxTRyy0SK#yV0?3a_}N--z%~wiLtaG^d-8*dNHelDHsT2WRRr<bf+8Q+NUQ_DH_$B9HYDL?er$Y#d1i(O$5uy<1itZHTH$q`Gy=Eh?t;!NRRV&9qi3@KGH9Wjh9OGdUgl5>G$X|7xUa4`u304o)KF(pP9UDw+w??c#Xe$ZJ!a%vSUm*Tcop56!ST8T2L|IAMbT|KF`@AiX616Q<K!2^leIPFErn?VfN(pGDpe=%>K@L>))s}DuZqA+pDinvQy~H6BU>iEyhI+K-@XQkM&VVpN;UL;UwnwCRcDb`mAZV`>H9e0C0u1&1{8aozx!v2H)s6B5aIE3nRf5vTU_(Os3o+lu{Q5!@XpO{$%8WQOLs9)tFbD(K5UB$3F=gN{&Dk?2k+=Ar6-QkP-*cOIq`a2xJbJ~S!qxfUiyMA0GnxY0tE8m_Y^>}?yJJ-i42@vL0)RO#UN<Wux#p9zT2Vv34C-cvUx%S_N!_seOiaB#HKn=v#W;<YY94ke_BGl;cBAEb>BMVh<<Kf=rb^~bxsNW*pe?Te#UWLZ?!{CDDyM7PPb=+tH}e<w`C3$QW5yfmj4aRHVb^cz;nT*;0I~L<M<<sRHWYSOXF|k4W96{$=|UJ=ic@3fl6`5DQI<{$7+QA2atoj@_RX$nBQBmhcl-S@H!$s^F*l!*?J;jiY9TtoD=CcNn>gD5+ojjK->{HhAyV$Ep2i5j<f2Ov|t*e>8t3u?CwU9P%mb6teEialao+-7U_qZ>LqfqDZu+LV%?u1x}}^;11y*5t@r97RUn}TiOx0$tF|#<)(Q1n)nz_V1v^wVRIQp{<@fiL!imR7sxc3@zu7Qm-Eb0kwyBtw85S(x@^pqjZw_O<jSABJjGwMr7^D!p!_=ypt>3r@WJc5d9cL!+ynxpM%59{hPi-0`h3d)X2+MALf(V2au!_-#3V5)6gSGE3<SQg4dHE==mmGee{qFBk%0kY0Bi)oyq#|VYZ*;``8Xq2fs=Tyx$D{=$!9SIGORD7HsY^&lImt0k6WOknzy>D*T}<C_-Uxh{PnoXqbL~Mz^&jB=F{lK8P(aG_b9))M(Cl&5rDuUUZtj8#eKzOFSLC(({r(`5*4UioUjM~D)vre63GMO;oZ^|-L#KBEvpL!H0Lth-(;5f)>I+4eXS<@fH)eS5ejNP&ykz)pr_T#giesg+i(6Ok_YSdU!yp&8`w|JmHS%Fk4(wT0p_UK0R<-m=j{ZQJzR|T5q<dxQ#WJr*5d)|RWb77=t7QNkHGVTf8$HbA)bk~WYOfK)sjAtq0<apf1Ld@!BW~VSU20*y8@N`1t!)-SD;-xAm-zPmLjn4Fz?T;kp*;azXT~bPn<*Crb_oBcVB%N`szc1MTr^yeissrG=bT5d5kMChbG$kgUiog}#!{X$fPc}c!fClB+`zmDK&tWqNBqtp0;{!ciBC0+vpe%#=aY||3I~;{C!lbyqo_tzs*NXXY-QTCT|@z2)e-m=2NZJ4k+UX?e{^lcEGfsTDUlV?j4QGEqA^w#;e)0TP1hi2f!;8REomC&0lMiJTHef<^ZY_a840V7fQmeGrp<B=H{}+oz$=+@7Fvy0H^O_^W8)a;CIef;zYM73>RrM~x%RDbNAl>dN^h02QlAL4yrn#|@we(7JI&ojS=TE<e$V#Z((Q|ErjpRfXJR~*xm;Abej^+ob43SJ0Um#!bKr{l&K5Zj_t6$>C8c(FYIgorNV~9*?G+LQj8Bd2V{;A=Vvi+<3OVTsFd87h#5{Z{%TU_4ty0<Ne~A4a!=Jv0qjvBK2qw}lFw_d40OWk_jQeWVuW4=1*C;o%C<ZYNG}`=rT>`AugcoSRokP2Td3^Pea~n7;HZYUi+GrCXW7{kqI|$adN-{x;)D;(CVhc@0E-E1D7W(R*-XB^!=-DWdNR-iSf@L1@w*(geJCWxiV9D#WEfG%2ug!gs=xdlC(fMvDaCz)8r|!wCpZ^~tZ_!rMGQN3<qVSsCSo#cx4bFNfK(If+We}<G2I!4HYqA(3z5Dw$g*s;m&07g22j&$oKz5^Pz>L+I0!)T6>Alb}YRRv~TMu&;%CYL`$Qgn-`6n}zfil`9)1u}h!UKi6TKRsI%)j^LxHO|SaTKbwU%!hCxr3~a%~VUj_ynRN>hxavrS6%WA;M{tW*&-Tb19CuL-N-U4#V_Ned%ODkixZWR;9eJw3lvQ&}YVn_$#(kTLSM#N522l)R_6ol9tzK-^!P^+}6zOREdmYuA1L-(YGhD<7*Qd0{DvzpbNjsRp%Oe9gJh`%6<=mmi-W?ACwdI-H;(wWawwaNtnUlXV-iShwn9Q2Nd|@$wW0j(?6<0)L>os^$4TloaZ!q+}uK6RHwEM<(26G^1`Jfz2egGAFw28;KwV!!!p#r!(m(`b>L5lyyAOBX%z3jp|~9Od{RW!fLhb>h8Ww|+%2=2CH2J1>ou5~{F{rPvCnaap={S<2Qw_B4OSyHvR!WK^i43O)wT*d#0$DN{eF+vW2#RK!LZKwR^9!@O@`<o`P<cr>i^_*3y;L#S$5)u+Yur+bia9zgeW+f&^N!}PXYe14uXtum39zDofrj@5K2wpSuRCXNxoJH=b;gSg}dikgv2D#XTbsGN5vkwF=(wV&k>^xjbYNmT{Gq$CQx+)dxa1(o^*~ZP7ImmFL~1QKCl1x2z#G$72ZaLwIF=6?rSd)V<gE<%EVi9_}@WIi(B#xx=CZy^qMRn1-nfRhY5aF*l@BYTlh`G3R_BV*4FM6U5az~#q9Sxfthr0+$|TKhJ9t++Pi)rTFK1@$HbKa595w2=w(|!;-~4A>FN~a3y2^}6g~n(4*7U<I?s5R&#w_dAkJqoFgg<buIdLLt=2vVQDX(kN@>8;{OH>#WaK8rS3N9sSMN-;Yp$3BwZtLii=>F`Dc!Z!OS!WLy^-h4vGpiYTMtBv!IrTEqW@}nKbIwcbWC4r1X}fqK>jNEu0MIrDf|_?U^-ra$2c6B&23Ob?oTSrf+)SJ`xi;=8VkZtsZBJnoH$zyg_Br|BQ1O2j7Bg9MkyS(y;F!0Q}gy5Oc*yP)36jKGkWz;`WK!5c0JzJ(8yG)mwb~d%jg=Ev=G&U3gz6|tZPIM>H8>waPLyfcZKK&$mXlGe&eLGR-~>rKC{0;%!l6j>|^dFRAPKD*3CA@12{S8$7>i5tGnmjBK39^U5<ioF%cY1fBBp_hCN&g@IhA8=K$J172$ApZpy$C2#bBU8H73zf>_U>0{;C$oFAmgYf?iv@`jV13r!hcwy!4zNELF2a3pF#V~@B$-~kzLCWv?bUm=U%lZR7pH^j%|(5ZaVtd9n2XjUK)=L+ae5~N2~OK?&RD%||U_1Fg>l$6pQqsxP~U=K5dF0V9AE*i<^3vvxrAMRQKzXz13k8ckG$vuhp-8TwbY--@a?!I=C+yn1U9Xd->EJTHJI}Y_rM@{iKR4i;PmI^iNe)ry-b4i#gSH_m%pGOexkTI@`Tt9IhAcgvY>PzFjLm&F3CA(u$B@d;*B(2WgPq2<n{w{*Yl9p3RvAGD|EebhcREbWoK%dG#i#Cts1k&$_j}6~Ha+6Jb?!G5rLuKN+@+ZY@LP@Px;%t>KOh}VVhq$~X4u`+S$36nZu#N0%vHYk?c)|wQm(9m`&SyTXHVMK`XU(;_kW>qJ5aEiPO0JG!6&?OxPv1;F%i|ArOudg&l>$FgSAl{%?Kq<vIR1jnzQy@bN2U-6>TikBTI2a$HLU4}hJuM`&_eed@J)q7Ir~Y+2au=}2K|<=a&A~PeH-UB(zMsNUT1ceM)&zBxe}ASdiJuq\njzB!_xYN=$Im?f&Mu8LL<%7h$3)#ngQY(uS0VE=BVBe5EGt&1J(Bco18{N*BO1u;UYnIo&WbR;yGxKN;d{{a>n^6pR1_SIL*9h97-UwtPHYSd8BnXgmojxS+m|mhapxqbn9)8oBGZ>++1^NcZczTY7?8(Qt80+vQB5Oo0Pl2PUv)s78@#Vj})1fanaB@}q>+j!<w)&IWvE8)?G4=&EBV@Ph8hj%YpC}-bgn49+Sya?R-i;vv_#b|_&YM&f!khgf2d!b}fRLzWDLhcSKmud1q|~pNy47g6=Uy9<@;?=1l<jwS6-1;CAKMfY&cTG(P1n-ps2vu)^AG%lUcZB3sURFbtKFOQ^J=v6=wJL_-f`_M?T9^gG2X-uV2)UICrz?iupOIjUs?0u_Ns*PTynay&;o>Bc0NIm5canJ1J)AODq;!>Gt8K*??&b)C*w<^(%ejXzhZW+bRSA8c=aZMiy!Z`l@Rwiz#EWWN>HMqbdac>c(~BYs%E9~vouNlfBhu4$6G%aWtx*v$B5l@&zS3eT$qtB`J!IKalcV(gaa~5_+|o7jj-_ZC`;VYaPt%}-8M8qJe8P3P1e6cR31s_`#HUC&T|}!9dxQ4e2@Vxnoq(IStE;X=vK6`y>7Y=Hq9g{sM8PPHhT7=b@q@z?6u}1|3L{mR~=Lx*4pW98>Qz8o$(8!M$8JUBuovRV?D&x&~wcA!QAvnIw_Y2_NU4`+8553p9^GRtn8q<eE~WI7(=!PRQ;Y?{`O}}(@*;GJS{uIb$hBFG>ag>7(5JG<$Oo5gH4L5cdnB~=mHVv%z3qi^@Ff!KKaDwV&<^7-&5Y~U!&6s)lnF>rzopCnFmWT8UJ5pqxLF!PK<<tdObRi*1MT3%CHZXK-37BjyL~YOBZ4P#vhSOP#;&X#5yy~&fg96Ib_uSwJ|03_0-hc5g3_$Kr4Hlco%fxw0im6N<Ch7+6?ZOUf_)Sm4?CA5kD5FdXy`L)Gw5nz?wITpYI;CY?Zw#AYxGZ#ga<)7D3-y;wAY4YB=?3XrG+f$PD+PL|M5k0+#3@?kw)0LPS}xdBh=h3U7HN+6&HwxyVVu<BV`uXPi7Sq)&2`g0t_(X9z|_GvuKX!FTt(2qq_TcMHDIkeFUi)E-7#6I?P>qj`q+TcHcrTq2aF3&}7_{rd5}69YM#1^DVg_30iTLT|Rq;wcdnj~}>o3*vL6t&JNM;)4wH>%D=?Y0hk~@ONJ_y^oI8ea&7tJ-_5PyoKX8A~CE*()OzqrFgZ}n);bz^9m8P*?uQ>Qk*3numaO1d#xgxL|m#}F2(&G<C&Cnu>CZ`huD*DPQ25=x<JlL4F1W>a9!M%7=3Cx?1cQI^iWmyd{Bkb?g^emKnK;xTC}gANLiV3&W)>`!i3nXw52)Y?Kj_|5QyN7Nr59Sp=y=1WcwO+5=v2Tv>ku{'
U=2.0**-53
def product(A,B):
 n=A.shape[-1];k=(52-math.ceil(math.log2(n+1)))//2
 sa=2.0**(k-math.frexp(float(np.abs(A).max())+1e-300)[1]);sb=2.0**(k-math.frexp(float(np.abs(B).max())+1e-300)[1])
 A1=np.rint(A*sa)/sa;B1=np.rint(B*sb)/sb;A2=A-A1;B2=B-B1
 C=A1@B1;L=A1@B2+A2@B
 a1,a2,b,b2=nf(A1),nf(A2),nf(B),nf(B2)
 return C+L,U*nf(C+L)*1.01+gam(n+4)*(a1*b2+a2*b)
def isometry(A):
 l,r=A.shape[1:];M=A.astype(np.float64).reshape(2*l,r);Q=np.linalg.qr(M)[0];Q=Q*np.where(np.sum(Q*M,0)<0,-1.,1.)
 for last in(0,1):
  G,e=product(Q.T,Q);G=G.copy();G[np.arange(r),np.arange(r)]-=1
  if not last:Q=Q-.5*Q@G
 d=nf(G)+e+2*U*math.sqrt(r);assert d<1e-6
 return Q.reshape(2,l,r),d
class Channel:
 def __init__(S,AL,C,iters=4000,log=print):
  S.W=len(AL);S.A,S.eps=map(list,zip(*[isometry(a)for a in AL]));S.m=S.A[0].shape[1];S.cache={}
  R=np.asarray(C,np.float64)@np.asarray(C,np.float64).T;R/=np.trace(R);best=1e9;bad=0
  A32=[a.astype(np.float32)for a in S.A];r=R.astype(np.float32)
  for k in range(200):
   q=r
   for a in reversed(A32):q=a[0]@q@a[0].T+a[1]@q@a[1].T
   q/=np.trace(q);d=np.linalg.norm(q-r);r=(q+q.T)/2
   if d<1e-7:break
  R=r.astype(np.float64);R/=np.trace(R);hist=[]
  for k in range(iters):
   q=R
   for a in reversed(S.A):q=a[0]@q@a[0].T+a[1]@q@a[1].T
   q=(q+q.T)/2;q/=np.trace(q);d=np.linalg.norm(q-R)
   if d<2e-16*4 or(k>40 and d>=best):break
   best=min(best,d);R=q
  w,u=np.linalg.eigh(R);X=u*np.sqrt(np.clip(w,0,None));R,e0=product(X,X.T);R=(R+R.T)/2
  t=float(np.trace(R));dt=abs(t-1)+4*U*math.sqrt(S.m)+math.sqrt(S.m)*e0;S.R=R
  q=R;err=0.;s=math.sqrt(2*S.m)
  for a,ep in zip(reversed(S.A),reversed(S.eps)):
   Y0,e1=product(a[0],q);Y1,e2=product(a[1],q);Z0,e3=product(Y0,a[0].T);Z1,e4=product(Y1,a[1].T);q=Z0+Z1
   err+=math.sqrt(S.m)*(e1+e2+e3+e4+2*U*nf(q))*1.01+3*ep
  S.start=math.sqrt(S.m)*e0+dt
  S.drift=(math.sqrt(S.m)*(nf(q-R)+2*U*nf(q))+err+2*S.start)*1.01
  log(f'strip state: isometry error {max(S.eps):.1e}, change of the bond density per column {S.drift:.1e} (trace norm), {k} steps')
 def half(S,right,items,stop):
  key=(right,tuple((p,None if o is None else o.tobytes())for p,o in items),stop)
  if key in S.cache:return S.cache[key]
  W=S.W;m=S.m;sm=math.sqrt(m);last,op=items[-1];inner=last-1 if right else last+1
  if stop!=inner:X,err=S.half(right,items,inner);todo=range(last-1,stop,-1)if right else range(last+1,stop);steps=[(p,False,None)for p in todo]
  else:
   first=len(items)==1
   if first and right:X,err=S.R[None],S.start;steps=[(p,False,None)for p in range((last//W+1)*W-1,last,-1)]
   elif first:X,err=np.eye(m)[None],0.;steps=[]
   else:X,err=S.half(right,items[:-1],last)
   steps=(steps if first else[])+[(last,op is None,op)]
  def times(X,B,nX,nB):
   if len(swap)>4:return X@B,gam(m+3)*nX*nB
   r=[product(x,B)for x in X];return np.stack([q[0]for q in r]),max(q[1]for q in r)
  big=lambda X:max(nf(x)for x in X)
  sg=1.
  for _,o in items:
   if o is not None:assert np.array_equal(o,o.T)or np.array_equal(o,-o.T);sg*=1. if np.array_equal(o,o.T)else-1.
  n=round(math.log(len(X),4));swap=np.zeros(1,int)
  for _ in range(n):swap=(4*swap[:,None]+np.array([0,2,1,3])).ravel()
  keep=np.nonzero(swap>=np.arange(len(swap)))[0];where=np.empty(len(swap),int);where[keep]=np.arange(len(keep));lo=np.minimum(np.arange(len(swap)),swap)
  X=X[keep].copy();nX=big(X);cnt=len(swap)
  def expand(get,out):
   for i in range(cnt):out[i]=get(where[i],False)if swap[i]>=i else sg*get(where[swap[i]],True).T
  for p,opened,o in steps:
   a=S.A[p%W];b=on(o,a)if o is not None else a
   if right:a,b=b.transpose(0,2,1),a.transpose(0,2,1)
   f=max(nf(a[0]),nf(a[1]),nf(b[0]),nf(b[1]));e=0.
   pairs=[(s,t)for s in(0,1)for t in(0,1)if opened or s==t];out={q:np.empty((len(X),m,m))for q in pairs}if opened else None
   for i in range(0,len(X),16):
    Z={};Xi=X[i:i+16]
    for t in(0,1):
     Y,e1=times(Xi,b[t],nX,f);nY=big(Y);Y=Y.transpose(0,2,1)
     for s in((0,1)if opened else(t,)):
      V,e2=times(Y,a[s],nY,f);V=V.transpose(0,2,1);e=max(e,e1+e2)
      if opened:out[s,t][i:i+16]=V
      else:Z[t]=V
    if not opened:X[i:i+16]=Z[0]+Z[1]
   if opened:
    X=np.empty((cnt,4,m,m))
    for s,t in pairs:
     u,v=(s,t)if not right else(t,s)
     expand(lambda j,flip:out[v,u][j]if flip else out[u,v][j],X[:,2*s+t])
    del out;X=X.reshape(-1,m,m)
   else:e=2*e
   nX=big(X);err=err*(1+1e-6)+3*S.eps[p%W]+(sm if right else 1.)*(e*(1+1e-6)+4*U*nX)
  if not opened:
   full=np.empty((cnt,m,m));expand(lambda j,flip:X[j],full);X=full
  if len(X)<=16:
   if len(S.cache)>=16:S.cache.pop(next(iter(S.cache)))
   S.cache[key]=(X,err)
  return X,err
 def rdm(S,open_,ins=()):
  W=S.W;pos=[x*W+y for x,y in open_];items=sorted([(p,None)for p in pos]+[(x*W+y,o)for(x,y),o in ins],key=lambda q:q[0])
  so=sorted(pos);n=len(so);m=S.m;j=[p for p,_ in items].index(so[n//2])
  shift=(items[0][0]//W)*W;it=[(p-shift,o)for p,o in items]
  L,eL=S.half(False,it[:j],it[j][0]);R,eR=S.half(True,it[j:][::-1],it[j][0]-1)
  k=n-n//2;e=(eL+eR+eL*eR+gam(m*m+3)*max(map(nf,L))*max(map(nf,R)))*1.01;Lf=L.reshape(len(L),-1)
  M=np.concatenate([Lf@R[i:i+16].transpose(0,2,1).reshape(-1,m*m).T for i in range(0,len(R),16)],1).reshape([4]*n)
  M=M.transpose(list(range(n-k))+list(range(n-k,n))[::-1])
  return M.transpose([so.index(p)for p in pos]),e
WORDS=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[1,0],[0,-1]],[[0,1],[-1,0]]],float)
class Half:
 def __init__(s,ch,kind,X,even,odd,err):s.ch=ch;s.kind=kind;s.X=X;s.even=even;s.odd=odd;s.err=err
 def step(s,row,opened):
  c=s.ch;A=c.A[row];m=c.m;B=A.transpose(0,2,1)if s.kind=='L'else A
  n=len(s.X);nx=max(nf(x)for x in s.X);a=max(nf(A[0]),nf(A[1]));e=2*(2.01*gam(m+3)*a*nx)*1.01+4*U*nx
  if not opened:
   X=np.empty_like(s.X)
   for k in range(n):X[k]=(B[0]@s.X[k])@B[0].T;X[k]+=(B[1]@s.X[k])@B[1].T
   ev,od=s.even,s.odd
  else:
   X=np.empty((4*n,m,m));ev=np.full(4*n,-1);od=np.full(4*n,-1)
   for k in range(n):
    y0=B[0]@s.X[k];y1=B[1]@s.X[k];z00=y0@B[0].T;z11=y1@B[1].T;z01=y0@B[1].T;z10=y1@B[0].T
    X[4*k]=z00+z11;X[4*k+1]=z01+z10;X[4*k+2]=z00-z11;X[4*k+3]=(z01-z10)if s.kind=='L'else(z10-z01)
    for p in range(4):
     e_,o_=(s.even[k],s.odd[k])if p<3 else(s.odd[k],s.even[k]);ev[4*k+p]=4*e_+p if e_>=0 else-1;od[4*k+p]=4*o_+p if o_>=0 else-1
   X,ev,od=Half.pack(X,ev,od)
  return Half(c,s.kind,X,ev,od,s.err*(1+1e-6)+3*c.eps[row]*1.01+(math.sqrt(m)if s.kind=='R'else 1.)*e)
 @staticmethod
 def pack(X,ev,od):
  a=[k for k in range(len(X))if od[k]<0];b=[k for k in range(len(X))if ev[k]<0];j=min(len(a),len(b));ev,od=ev.copy(),od.copy();drop=[]
  for x,y in zip(a[:j],b[:j]):X[x]+=X[y];od[x]=od[y];drop.append(y)
  keep=np.array([k for k in range(len(X))if k not in set(drop)]);
  if drop:
   for i,k in enumerate(keep):
    if i!=k:X[i]=X[k]
   X=X[:len(keep)]
  return X,ev[keep],od[keep]
 def walk(s,rows):
  for r in rows:s=s.step(r,False)
  return s
 def pick(s,p):
  ks=[];ev=[];od=[];X=[]
  for k in range(len(s.X)):
   e_=s.even[k]if s.even[k]>=0 and s.even[k]%4==p else-1;o_=s.odd[k]if s.odd[k]>=0 and s.odd[k]%4==p else-1
   if e_<0 and o_<0:continue
   x=s.X[k];X.append(x if(e_>=0 or s.even[k]<0)and(o_>=0 or s.odd[k]<0)else((x+x.T)/2 if e_>=0 else(x-x.T)/2));ev.append(e_//4 if e_>=0 else-1);od.append(o_//4 if o_>=0 else-1)
  X,ev,od=Half.pack(np.array(X),np.array(ev),np.array(od));return Half(s.ch,s.kind,X,ev,od,s.err*(1+1e-12))
def overlap(P,Q,nP,nQ):
 m=P.ch.m;a=np.zeros((len(P.X),len(Q.X)));b=a.copy();r=8
 for i in range(0,m,r):x=P.X[:,i:i+r].reshape(len(P.X),-1);a+=x@Q.X[:,i:i+r].reshape(len(Q.X),-1).T;b+=x@Q.X[:,:,i:i+r].transpose(0,2,1).reshape(len(Q.X),-1).T
 out=np.zeros((4**nP,4**nQ));s=(a+b)/2;d=(b-a)/2
 pe,qe=P.even>=0,Q.even>=0;po,qo=P.odd>=0,Q.odd>=0;out[np.ix_(P.even[pe],Q.even[qe])]=s[np.ix_(pe,qe)];out[np.ix_(P.odd[po],Q.odd[qo])]=d[np.ix_(po,qo)]
 big=max(nf(x)for x in P.X)*max(nf(x)for x in Q.X);return out,(P.err+Q.err+P.err*Q.err+2*gam(r*m+m//r+3)*big)*1.01
class Tensors:
 def __init__(s,ch,side,log=print):
  W=ch.W;s.ch=ch;t0=time.time();s.log=log
  if side=='A':s.inner=list(range(W-3));r,b,B=W-3,W-2,W-1;first,last='L','R'
  else:s.inner=list(range(W-1,2,-1));r,b,B=2,1,0;first,last='R','L'
  s.r,s.b,s.B=r,b,B;one=lambda kind:Half(ch,kind,(np.eye(ch.m)if kind=='L'else ch.R.copy())[None],np.array([0]),np.array([-1]),0. if kind=='L'else ch.start)
  f=one(first);f=f if first=='L'else f.walk(s.inner+[r,b]);f=f.step(B,True).walk(s.inner)
  f=f.step(r,True);f1=[f.pick(p)for p in range(4)];f1=[x.step(b,True).step(B,True)for x in f1]
  f2=f1[0].walk(s.inner).step(r,True);f2=[f2 .pick(p)for p in range(4)]
  g=one(last);g=g.step(B,True).step(b,False).step(r,True);g3=[g.pick(p).walk(s.inner[::-1]).step(B,True).step(b,True)for p in range(4)]
  g2=g3[0];g2c=g2 .walk([r]+s.inner[::-1]);back=lambda M:M.reshape(64,4,4,4).transpose(0,3,2,1).reshape(64,64)
  s.near={};s.M6,s.e6=overlap(f2[0],g2,3,3);s.M6=back(s.M6)
  for p in(1,2,3):s.near[1,p],s.near[2,p],s.near[3,p]=[(back(M),e)for M,e in(overlap(f1[p],g2c,3,3),overlap(f2[p],g2,3,3),overlap(f2[0],g3[p],3,3))]
  log('  edge',side,'six spins: error %.1e, %.1f s'%(max([s.e6]+[e for _,e in s.near.values()]),time.time()-t0));s.f2,s.g2c=f2[0],g2c
 def wide(s):
  t0=time.time();F=s.f2 .step(s.b,True).step(s.B,True);s.f2=None;out=np.zeros((1024,1024));err=0.;g=s.g2c.step(s.B,True)
  for k in range(0,len(g.X),12):
   q=Half(g.ch,g.kind,g.X[k:k+12],g.even[k:k+12],g.odd[k:k+12],g.err).step(s.b,True).walk([s.r]+s.inner[::-1]);M,e=overlap(F,q,5,5);out+=M;err=max(err,e)
  s.g2c=None;s.log('  ten spins: error %.1e, %.1f s'%(err,time.time()-t0));return out.reshape(1024,4,4,4,4,4).transpose(0,5,4,3,2,1).reshape(1024,1024),err
 def value(s,C,tol):
  t0=time.time();C=C.reshape(1024,4,4,4,4,4).transpose(0,5,4,3,2,1).reshape(1024,1024);par=np.array([sum((w>>(2*i))&3==3 for i in range(5))%2 for w in range(1024)])
  m=s.ch.m;cut=[];lost=0.
  for q in(0,1):
   w=np.nonzero(par==q)[0];c=C[np.ix_(w,w)];a,d,v=np.linalg.svd(c);n=int((d>tol).sum());a=a[:,:n]*d[:n];v=v[:n].T;lost+=32.1*(nf(c-a@v.T)+gam(n+2)*nf(a)*nf(v));cut.append((w,a,v))
  n=max(v.shape[1]for _,_,v in cut)
  def gather(h,row,last,j):
   h=h.step(row,True);Z=np.zeros((n,m,m));e1=np.zeros(n);err=big=0.
   for q in(0,1):co=cut[q][j];e1[:co.shape[1]]+=np.abs(co).sum(0)
   for i in range(0,len(h.X),12):
    H=Half(h.ch,h.kind,h.X[i:i+12],h.even[i:i+12],h.odd[i:i+12],h.err).step(last,True);err=max(err,H.err);big=max(big,max(nf(x)for x in H.X))
    for q in(0,1):
     w,co=cut[q][0],cut[q][j];ix=np.full(1024,-1);ix[w]=np.arange(len(w));lab=H.even if q==0 else H.odd;k=np.nonzero(lab>=0)[0];x=H.X[k];x=(x+x.transpose(0,2,1))/2 if q==0 else(x-x.transpose(0,2,1))/2
     for a0 in range(0,co.shape[1],16):
      b0=min(a0+16,co.shape[1]);Z[a0:b0]+=np.tensordot(co[ix[lab[k]],a0:b0].T,x,1)
   return Z,e1*(err+(gam(600)*big)*(math.sqrt(m)if h.kind=='R'else 1.))*1.01
  X,eX=gather(s.f2,s.b,s.B,1);s.f2=None;Y,eY=gather(s.g2c,s.B,s.b,2);kind=s.g2c.kind;s.g2c=None
  Y/=16;dots=[];norms=[];ge=0.
  for a in range(0,n,16):
   b=min(a+16,n);g=Half(s.ch,kind,Y[a:b],np.arange(a,b),np.arange(a,b),0.).walk([s.r]+s.inner[::-1]);ge=max(ge,g.err)
   dots.extend(float(np.sum(np.sum(X[k]*g.X[k-a].T,1)))for k in range(a,b))
   norms.extend(nf(g.X[k-a])for k in range(a,b));del g
  del Y
  sX=np.zeros(n)
  for q in(0,1):d=np.sqrt((cut[q][1]**2).sum(0));sX[:len(d)]+=5.66*d*1.01
  val=16*math.fsum(dots);err=float(sum(sX[k]*(eY[k]+16*ge)+(11.4+eY[k]+16*ge)*eX[k]+16*gam(2*m+3)*nf(X[k])*norms[k]for k in range(n)))*1.01+4*U*abs(val)
  s.log('  ten spins, edge B: %d combinations, cut off %.1e, error %.1e, %.1f s'%(n,lost,err,time.time()-t0));return val,err+lost
def to_words(M):
 n=int(round(math.log2(len(M))));M=M.reshape([2]*(2*n))
 for k in range(n):M=np.tensordot(M,WORDS/2,([0,n-k],[1,2]))
 return M.reshape(-1)
def orthogonal(G):
 for _ in range(60):G=1.5*G-.5*G@(G.T@G)
 assert float(np.abs(G.T@G-np.eye(len(G))).max())<1e-13;return G
def seam_energy(ch,gates,bonds,tol=1e-7,log=print,check=False):
 f,G=[orthogonal(np.asarray(g,float))for g in gates];h,v,d=bonds;con=lambda spec,*x:np.einsum(spec,*x,optimize=True);I=np.eye(16);t0=time.time()
 on4=lambda o,i:np.kron(np.kron(np.eye(2**i),o),np.eye(2**(3-i)));S=[[on4(o,i)for o in OPS]for i in range(4)]
 vert=sum(v[a,c]*S[i][a]@S[i+1][c]for i in range(3)for a in range(3)for c in range(3));right=[[sum(h[a,c]*S[i][c]for c in range(3))+(sum(d[a,c]*S[i-1][c]for c in range(3))if i else 0)for a in range(3)]for i in range(4)]
 inside=np.kron(vert,I)+np.kron(I,vert)+sum(np.kron(S[i][a],right[i][a])for i in range(4)for a in range(3));up=lambda O:to_words(G.T@O@G)
 W4=np.stack([np.kron(np.kron(np.kron(p,q),r),w)for p in WORDS for q in WORDS for r in WORDS for w in WORDS]).reshape(256,-1);F=np.stack([(f.T@W4[k].reshape(16,16)@f).reshape(-1)for k in range(256)])@W4 .T/16;F=F.reshape([4]*8)
 A=Tensors(ch,'A',log);shape=[4]*6;toB=lambda M:M.reshape(shape).transpose(5,4,3,2,1,0)
 err=0.;E=0.;MA,eA=A.M6 .reshape(shape),A.e6;wide,eW=A.wide();B=Tensors(ch,'B',log);MB,eB=toB(B.M6),B.e6
 FL,FR=F[0,0],F[:,:,0,0]
 def pair(a,b):
  x=con('PQxyzw,xbzcde->PQywbcde',FL,a);x=con('PQywbcde,ywtuvs->PQbcdetuvs',x,b);x=con('RSdues,PQbcdetuvs->bPQtcRSv',FR,x);return x.reshape(-1)
 def add(O,a,b,ea,eb):
  nonlocal E,err;c=up(O);E+=float(c@pair(a,b));err+=nf(O)/16*512*(ea+eb+8*ea*eb)*1.01
 add(inside,MA,MB,eA,eB)
 mix=lambda M,i:[sum(M[c]*S[i][c]for c in range(3))for M in M]
 for p in range(3):
  (r1,e1),(r2,e2),(r3,e3)=[A.near[x,p+1]for x in(1,2,3)];(s2,g2),(s1,g1),(s0,g0)=[B.near[x,p+1]for x in(1,2,3)]
  Vb,Db=mix(v,0)[p],mix(d.T,0)[p];Vt,Dt=mix(v.T,3)[p],mix(d,3)[p]
  a=lambda M:M.reshape(shape)/2
  add(np.kron(Vb,I),a(r1),MB,e1/2,eB);add(np.kron(I,Vb)+np.kron(Db,I),a(r2),MB,e2/2,eB);add(np.kron(I,Db),a(r3),MB,e3/2,eB)
  add(np.kron(I,Vt),MA,toB(s2)/2,eA,g2/2);add(np.kron(Vt,I)+np.kron(I,Dt),MA,toB(s1)/2,eA,g1/2);add(np.kron(Dt,I),MA,toB(s0)/2,eA,g0/2)
 log('  pairs inside: %.9f, error %.1e, %.1f s'%(E,err,time.time()-t0));C=np.zeros((4096,256))
 MW=wide.reshape([4]*10).transpose(0,1,2,3,4,5,6,7,8,9).reshape(256,4096)
 Fm=F.transpose(0,1,4,6,5,2,3,7).reshape(256,256)
 for i in range(4):
  for a in range(3):
   c=up(np.kron(I,S[i][a])).reshape([4]*8);P=con('bPQtcRSv,PQxyzw->ywtvRSxbzc',c,FL).reshape(4096,256)
   c=up(np.kron(right[i][a],I)).reshape([4]*8);Q=con('bPQtcRSv,RSxyzw->PQbcxztyvw',c,FR).reshape(4096,256)
   X=(P@MW).reshape(256,16,4,4,4,64)
   X=X.transpose(0,3,5,1,2,4).reshape(256*256,256)@Fm;X=X.reshape(256,4,64,4,4,4,4).transpose(0,3,6,4,5,1,2).reshape(4096,4096)
   C+=X@Q
 C=C.reshape([4]*10).transpose(0,1,2,4,3,5,6,7,8,9)
 C=C.transpose(9,8,7,6,5,4,3,2,1,0).reshape(1024,1024)
 log('  weights of the ten-spin density of edge B: norm %.3f, %.1f s'%(nf(C),time.time()-t0));err+=nf(sum(np.kron(S[i][a],right[i][a])for i in range(4)for a in range(3)))/16*1024*32*eW*1.01
 if check:return E,C,B,wide
 x,e=B.value(C,tol);return E+x,err+e+1e-6
def gate_basis(q):
 V=np.kron(*[orthogonal(x.reshape(16,16)/2.0**12)for x in(q[:256],q[256:512])]);p=np.kron(q[512:528]/2.0**20,q[528:]/2.0**20);return V,np.argsort(-p,kind='stable')
def large_gate(q,V,o):
 M=np.eye(256);refl=[]
 for k in range(256):y=q[:256-k]*1.;q=q[256-k:];y/=np.linalg.norm(y);s=1. if y[0]<0 else-1.;v=y.copy();v[0]-=s;refl.append((v,2/(v@v)));M[k,k]=s
 for k in reversed(range(256)):v,c=refl[k];M[k:]-=np.outer(v,c*(v@M[k:]))
 return M@V[:,o].T
def certified_upper(AL,C,gates,bonds,log=print):
 ch=Channel(AL,C,log=log);W=ch.W;h,v,d=bonds;E,err=seam_energy(ch,gates,bonds,3e-8,log);log(f'  seam: {E:.9f} for two columns, error {err:.1e}')
 for y in range(2,W-2):
  for q,M in[((1,y),h)]+([((0,y+1),v)]if y<W-3 else[]):
   R,e=ch.rdm([(0,y),q]);E+=2*sum(M[a,c]*float(np.einsum('ij,i,j->',R,OPS[a].reshape(4),OPS[c].reshape(4)))for a in range(3)for c in range(3));err+=2*.75*8*e*1.01
  if y<W-3:
   R,e=ch.rdm([(0,y+1),(1,y)]);E+=2*sum(d[a,c]*float(np.einsum('ij,i,j->',R,OPS[a].reshape(4),OPS[c].reshape(4)))for a in range(3)for c in range(3));err+=2*.75*8*e*1.01
 blocks=14.8*math.sqrt(ch.drift)
 log(f'  energy per site {E/2/W:.9f}, arithmetic error {err/2/W:.1e}, finite blocks {blocks:.1e}')
 return E/2/W+err/2/W+blocks+1e-12
def memory():return' peak memory %.2f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
def free():
 gc.collect()
 try:ctypes.CDLL(None).malloc_trim(0)
 except(OSError,AttributeError):pass
def main():
 lo=lower_end();lo=Fraction(math.floor(Fraction(lo)*10**7),10**7);PATHS.clear();free();say('lower end proved:',float(lo),memory())
 S=optimise(edge_model(8),[(32,8),(64,8),(128,5),(256,4),(400,5)],say)
 A,C=S.AL,S.C[-1];del S;free()
 f,G=numbers(GATE_F).reshape(16,16)/2.0**15,large_gate(numbers(GATE_G),*gate_basis(numbers(GATE_V)));e=certified_upper(A,C,(f,G),[rot(1),rot(-1),rot(-1)],say)
 hi=Fraction(math.ceil(Fraction(e)*10**7),10**7);say('upper end proved:',float(hi),memory())
 print(json.dumps({"interval":[str(lo),str(hi)]}))
from decimal import Decimal,localcontext
from fractions import Fraction as F
import io
w=sys.modules[__name__]
w.polar=w.polar_gap
ORIGINAL_NF=w.nf
u=w.u
def nf(x):
 a=np.asarray(x);z=float(np.linalg.norm(a))*(1+1e-7)+1e-140
 assert a.size<=100_000_000 and math.isfinite(z)
 return z
w.nf=nf
def exp_poly(x):
 x=np.asarray(x,dtype=np.float64);assert np.isfinite(x).all()and abs(x).max(initial=0.)<=128
 z=x/512.;p=np.full_like(z,1./math.factorial(16))
 for j in range(15,-1,-1):p=p*z+1./math.factorial(j)
 for _ in range(9):p=p*p
 return p
def sinhc_poly(d):
 d=np.asarray(d,dtype=np.float64);assert np.isfinite(d).all()and np.min(d,initial=0.)>=0 and np.max(d,initial=0.)<=64
 z=d*d;t=np.ones_like(d);p=t.copy()
 for k in range(1,129):t=t*z/((2*k)*(2*k+1));p+=t
 return p
def largest(Y):
 n=len(Y);t=float(np.linalg.eigvalsh(Y)[-1]);step=1e-9*abs(t)+1e-100;i=np.arange(n)
 while True:
  s=t+step;M=-Y.copy();M[i,i]+=s
  assert math.isfinite(s)and np.isfinite(M).all()
  try:F0=np.linalg.cholesky(M)
  except np.linalg.LinAlgError:step*=4;continue
  assert np.isfinite(F0).all()
  C=F0@F0 .T;R=M-C
  e=nf(R)+w.gam(n+8)*nf(F0)**2*1.02+32*u*(nf(M)+nf(C)+abs(s)*math.sqrt(n)+nf(Y))+1e-140
  return s+e*(1+1e-7)+32*u*(abs(s)+e)+1e-9*nf(Y)
class Basis:
 def __init__(s):
  N=len(w.SITES);R=s.R=w.paths(N);wr=w.moved(w.SITES,w.turn);wm=w.moved(w.SITES,w.mirror)
  assert tuple(w.turn(w.turn(w.turn(p)))for p in w.SITES)==tuple(w.SITES)
  assert tuple(w.mirror(w.mirror(p))for p in w.SITES)==tuple(w.SITES)
  assert all(w.mirror(w.turn(w.mirror(p)))==w.turn(w.turn(p))for p in w.SITES)
  s.blocks=[];rng=np.random.default_rng(0)
  cyc=lambda f:tuple(len(o)for o in{frozenset([p,f(p),f(f(p))])for p in w.SITES})
  def fixed(cy,k):
   p=[1]+[0]*k
   for l in cy:p=[p[i]+(p[i-l]if i>=l else 0)for i in range(k+1)]
   return p[k]
  for S,n in R.dim.items():
   tot=0;k=(N-S)//2;a,b,c=(fixed(q,k)-(fixed(q,k-1)if k else 0)for q in((1,)*N,cyc(w.turn),cyc(w.mirror)))
   assert(a+2*b+3*c)%6==0 and(a+2*b-3*c)%6==0 and(a-b)%3==0
   for kind,d in enumerate(((a+2*b+3*c)//6,(a+2*b-3*c)//6,(a-b)//3)):
    if not d:continue
    def P(V):
     x=R.apply(wr,S,V);y=R.apply(wr,S,x)
     A=(V+x+y)/3 if kind<2 else(2*V-x-y)/3
     z=R.apply(wm,S,A)
     return(A-z)/2 if kind==1 else(A+z)/2
    Y=w.loewdin(P(rng.normal(size=(n,d)).astype(w.f32)).astype(float));Y=w.loewdin(P(Y),2)
    Z=P(Y);d1=nf(Y-Z)+128*u*(2*len(wr)+len(wm)+4)*nf(Y)
    g,e=w.gram(Y)
    eta=nf(g-np.eye(d))+e+32*u*nf(g)+d1*d1
    assert eta<1e-3
    L=[Y];E=[d1+eta]
    if kind==2:
     L.append((R.apply(wr,S,Y)+Y/2)*(2/math.sqrt(3)))
     E.append(1.8*d1+eta+128*u*(len(wr)+4)*nf(Y))
    s.blocks.append((S,len(L),d,L,E));tot+=len(L)*d
   assert tot==n
 def turned(s,R,dt=float):
  word=w.front(R)
  return([[s.R.apply(word,S,x).astype(dt)for x in L]for S,g,d,L,E in s.blocks],
  [[e+32*len(word)*u*nf(x)*1.02 for e,x in zip(E,L)]for S,g,d,L,E in s.blocks])
w.Basis=Basis
def lift(bas,n,V,EV,X,out,err):
 cut=bas.R.cut(n);nx=max(nf(x)for x in X.values())
 for b,(S,g,d,_,_)in enumerate(bas.blocks):
  for v,ev in zip(V[b],EV[b]):
   assert ev<.01
   Y=np.empty_like(v)
   for q,l in cut[S]:np.matmul(X[q],v[l],out=Y[l])
   mat=v.T@Y/g
   err[b]+=(w.gam(len(v)+20)*nf(v)*(nf(Y)+1.02*nx)+2.1*ev*nx)/g+32*u*(nf(out[b])+nf(mat))
   out[b]+=mat
w.lift=lift
def exponent(bas,X,T):
 A=[np.zeros((d,d))for S,g,d,_,_ in bas.blocks];err=[1e-13]*len(A)
 for(R,h),x,bo in zip(w.OVERLAPS,X,w.bonds()):
  rp=w.paths(len(R));kept=set(map(h,R))==set(R);Y={};Z={};e=0.
  for S,n in rp.dim.items():
   a=(x[S]+x[S].T)/2;H=np.zeros((n,n));I=np.eye(n);de=32*u*nf(a)/T
   for p,q,wt in bo:
    order=list(range(len(R)));i,j=R.index(p),R.index(q);order[i],order[j]=j,i
    H+=float(wt)*(.5*rp.apply(w.word(order),S,I)-.25*I)
   de+=1024*u*(len(bo)+1)*math.sqrt(n)/T
   if kept:
    word=w.moved(R,h);b=rp.apply(word,S,rp.apply(word,S,a).T)
    de+=(128*len(word)+32)*u*nf(a)/T;a=a-b
   Y[S]=-(a+H)/T;Y[S]=(Y[S]+Y[S].T)/2;Z[S]=x[S]/T;Z[S]=(Z[S]+Z[S].T)/2
   de+=32*u*(nf(a)+nf(H))/T+32*u*(nf(Y[S])+nf(Z[S]));e=max(e,de)
  for sites,op in[(R,Y)]+([]if kept else[([h(p)for p in R],Z)]):lift(bas,len(R),*bas.turned(sites),op,A,err)
  err=[z+(1 if kept else 2)*e for z in err]
 return A,err
w.exponent=exponent
def partial_trace(bas,E,top):
 R={q:np.zeros((n,n))for q,n in w.paths(len(w.SITES)-1).dim.items()};ct=bas.R.cut(len(w.SITES)-1)
 es={};rounderr={q:0. for q in R}
 for(S,g,d,L,EU),(vals,V,o)in zip(bas.blocks,E):
  x=es.setdefault(S,[0.,0.]);assert abs(top)<1e6 and abs(vals).max()<1e6
  j=int(np.searchsorted(vals,top-36.));x[1]=max(x[1],1e-15 if j else 0.)
  if j==d:continue
  f=V[:,j:]*exp_poly((vals[j:]-top)/2);fr=nf(f)
  for U,eu in zip(L,EU):
   Y=np.zeros((len(U),d-j))
   for a in range(0,d,128):Y+=U[:,a:a+128]@f[a:a+128]
   e=(eu*(1+o)+o)*(1+2e-10)+16*u*fr+w.gam(140+d//128)*nf(U)*fr*1.02
   x[0]+=e*e
   for q,l in ct[S]:
    y=Y[l];weight=(S+1)/(q+1);z=weight*(y@y.T)
    rounderr[q]+=weight*w.gam(y.shape[1]+8)*nf(y)**2*1.02+16*u*(nf(R[q])+nf(z))
    R[q]+=z
 eps=2*max((2.01*math.sqrt(x)+x+y)for x,y in es.values())+max(rounderr.values())
 return{q:(x+x.T)/2 for q,x in R.items()},eps*1.02+128*u*max(nf(x)for x in R.values())
def certify(bas,A0,err0,T,vals,V,cut=1e-15):
 o={q:w.polar(V[q])for q in V};assert max(o.values())<.01;L={};el=0.
 for q in V:
  Y=V[q]*vals[q];L[q]=Y@V[q].T;L[q]=(L[q]+L[q].T)/2
  el=max(el,w.gam(len(Y)+10)*nf(Y)*nf(V[q])*1.02+2.1*o[q]*float(abs(vals[q]).max())+32*u*nf(L[q]))
 A=[a.copy()for a in A0];err=[e+el for e in err0];lift(bas,len(w.SITES)-1,[L_ for*_,L_,_ in bas.blocks],[e for*_,e in bas.blocks],L,A,err);del L
 E=[];delta=0.
 for b,a in enumerate(A):
  x,W,e,oo=w.eigen((a+a.T)/2);assert oo<.01
  delta=max(delta,e+err[b]+32*u*nf(a));E.append((x,W,oo))
 delta=delta*1.02+1e-5
 top=max(float(x[-1])for x,_,_ in E);R,eps=partial_trace(bas,E,top);del E
 lam=0.
 for q,r in R.items():
  l=vals[q];n=len(l);assert abs(l).max()<=64
  x=V[q].T@(r@V[q]);e=(eps+2.1*o[q]*nf(r)+2.2*w.gam(n+8)*nf(V[q])*nf(r))*1.02
  y=np.empty_like(x)
  for a in range(0,n,64):
   d=abs(l[a:a+64,None]-l[None,:])/2
   y[a:a+64]=x[a:a+64]*exp_poly(-(l[a:a+64,None]+l[None,:])/2)/sinhc_poly(d)
  y=(y+y.T)/2;y[np.diag_indices(n)]+=e*exp_poly(-l)*(1+1e-9)+1e-9*nf(y)
  lam=max(lam,largest(y))
 assert lam>0 and math.isfinite(lam)
 with localcontext()as c:
  c.prec=80
  a=Decimal.from_float(lam).ln()+Decimal.from_float(top)+Decimal.from_float(delta)+Decimal('2e-10')+Decimal('1e-65')
  v=-Decimal.from_float(T)*a-Decimal('1e-60')
 w.say('corrected floor',float(v),'delta',delta,'eps',eps)
 return F(v)
w.certify=certify
def lower_end():
 assert geometry_ok();bas=Basis();say('basis of 16 spins, corrected error',max(max(e)for*_,e in bas.blocks))
 z=dict(zip(('X0','X1','X2','X3'),np.split(2*packed(STRONG_X,94988),[30954,56840,86464])))
 z.update(cluster=16,J2=(0,1),T=77294,step=0.00005,beta=1.0)
 assert int(z['cluster'])==16 and tuple(map(int,z['J2']))==(0,1)and int(z['T'])/2**20==TEMP
 X=[{S:TEMP*x for S,x in unpack(R,classes(R,c,float(z['beta']),5+j),p,float(z['step'])*z[f'X{j}']).items()}for j,((R,_),c,p)in enumerate(zip(OVERLAPS,CLASSES_X,PAIRS_X))]
 del z
 A0,err=exponent(bas,X,TEMP);start=[np.zeros((d,d),f32)for S,g,d,_,_ in bas.blocks];say('operator K')
 for j,(R,c,p,d)in enumerate(zip(STARTS,CLASSES_L,PAIRS_L,DATA_L)):lift32(bas,len(R),bas.turned(R,f32)[0],{S:x.astype(f32)for S,x in unpack(R,classes(R,c,BETA_L,20+j),p,STEP_L*numbers(d)).items()},start)
 vals,V=shield(bas,A0,start,ROUNDS,RELAX,1e-6)
 value=certify(bas,A0,err,TEMP,vals,V)
 w.nf=ORIGINAL_NF
 return value
ROUNDS,RELAX=17,[1.5,1.5,1.5,1.5]
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--lower-only':
  lo=lower_end();lo=Fraction(math.floor(Fraction(lo)*10**7),10**7);say('lower end proved:',float(lo),memory());print(json.dumps({'interval':[str(lo),'-3/8']}))
 else:main()
