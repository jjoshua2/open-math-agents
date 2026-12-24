# Certified 8x8 periodic Hubbard U=8, 28+28, t=1.
# Lower derived from detochenko LTS PR #346726, Apache-2.0, pinned head
# 233385b42ab8b2674d3e3724f8315071903efe11, source blob
# ca1b7e106f633520c9e577363dd4fabe32c18a07. Full attribution in README.
# Original extension: ext36 includes 28 prior ordered local pairs plus
# 8 ordered axial nearest/second-neighbor two-hop pairs.
# Cold numerical proposals only; independent exact integer/radical proof.
# Existing own correlated Slater upper unchanged, losslessly compressed integer data.
import os
for e in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[e]='1'
import base64,lzma,itertools,math,sys,time,resource,json,gc
from fractions import Fraction
import numpy as np
orig=sys.modules[__name__]
EPS=2.0**-53;G1=128*EPS;G2=4096*EPS
"""Hubbard trial determinant, with exact projector mean energy."""
import json
from fractions import Fraction
from math import lcm
from pathlib import Path

def inv(m):
    n=len(m)
    a=[[Fraction(x) for x in row]+[Fraction(i==j) for j in range(n)] for i,row in enumerate(m)]
    for i in range(n):
        pivot=next(j for j in range(i,n) if a[j][i])
        a[i],a[pivot]=a[pivot],a[i]
        x=a[i][i]
        a[i]=[v/x for v in a[i]]
        for j in range(n):
            if j!=i:
                x=a[j][i]
                if x:a[j]=[u-x*v for u,v in zip(a[j],a[i])]
    assert all(a[i][j]==int(i==j) for i in range(n) for j in range(n))
    return [row[n:] for row in a]

def projector(A):
    assert len(A)==64 and all(len(row)==28 for row in A)
    assert all(type(x) is int for row in A for x in row)
    prep=list(zip(*A))
    gram=[[sum(x*y for x,y in zip(c,d)) for d in prep] for c in prep]
    B=inv(gram)
    den=lcm(*(x.denominator for row in B for x in row))
    C=[[int(x*den) for x in row] for row in B]
    AC=[[sum(x*y for x,y in zip(row,col)) for col in zip(*C)] for row in A]
    return AC,den


"""Certified fixed-point Wick energy evaluation (integer-only NumPy + Python Fraction)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,time
from fractions import Fraction
from pathlib import Path
import numpy as np

BITS=25;R=1<<BITS;B=R*R
BONDS=[(x+8*y,j) for y in range(8) for x in range(8) for j in ((x+1)%8+8*y,x+8*((y+1)%8))]

def mul(a,b):
 # exact floor(a*b/B), including negative a,b, without int64 overflow.
 ah,al=a//R,a%R;bh,bl=b//R,b%R
 c=ah*bl+bh*al
 return ah*bh+c//R+((c%R)*R+al*bl)//B

def triple(a,b,c):return mul(mul(a,b),c)

def fixed_projector(A):
 AC,d=projector(A)
 # exact rational rounding downward; no float computations.
 P0=[[sum(x*y for x,y in zip(row,jrow)) for jrow in A] for row in AC]
 assert d>0 and all(-d<=v<=d for row in P0 for v in row)
 assert all(0<=P0[i][i]<=d for i in range(64))
 return np.array([[v*B//d for v in row] for row in P0],dtype=np.int64)

def tables(P,OPS):
 assert OPS[0] is None
 ap=np.array([o if o is not None else (0,0) for o in OPS],dtype=np.int64);p,q=ap.T
 A=q[:,None];C=p[None,:];D=q[None,:];J=p[:,None];
 cross=P[A,D];lower=P[C,J]-B*(C==J);da=P[A,J];db=P[C,D]
 N=mul(da,db)-mul(cross,lower)
 N[0,:]=P[p,q];N[:,0]=P[p,q];N[0,0]=B
 def middle(i,j):
  m=P[i,j];x=P[A,j];y=P[i,J]-B*(i==J);z=P[i,D];w=P[C,j]-B*(C==j)
  T=triple(da,m,db)-triple(da,z,w)-triple(x,y,db)+triple(x,z,lower)+triple(cross,y,w)-triple(cross,m,lower)
  T[0,:]=mul(m,P[p,q])-mul(P[i,q],P[p,j]-B*(p==j))
  T[:,0]=mul(P[p,q],m)-mul(P[q,j],P[i,p]-B*(i==p))
  T[0,0]=m
  return T
 K=-sum(middle(i,j)+middle(j,i) for i,j in BONDS)
 Z=np.stack([middle(i,i) for i in range(64)],axis=-1)
 # asymmetric rounding harmless; every entry independently bounded.
 assert np.max(abs(N))<=B+32 and np.max(abs(Z))<=B+32 and np.max(abs(K))<=256*(B+32)
 return N,K,Z

def certify(A,anchors,weights):
 assert len(anchors)==len(weights) and all(type(w) is int for w in weights)
 anc=[tuple(tuple(o) if o is not None else None for o in row) for row in anchors]
 assert all(len(row)==2 for row in anc)
 assert all(o is None or len(o)==2 and all(type(x) is int and 0<=x<64 for x in o) for row in anc for o in row)
 ops=[[None]+sorted({row[s] for row in anc if row[s] is not None}) for s in (0,1)]
 T=[]
 for k,O in zip(('up','dn'),ops):T.append(tables(fixed_projector(A[k]),O))
 nu,ku,zu=T[0];nd,kd,zd=T[1];oi=[{o:i for i,o in enumerate(O)} for O in ops]
 a=np.array([oi[0][row[0]] for row in anc]);b=np.array([oi[1][row[1]] for row in anc]);L=len(anc)
 H=S=0
 # loop row blocks to remain below memory budget
 for lo in range(0,L,32):
  hi=min(lo+32,L);X=a[lo:hi,None];Y=a[None,:];C=b[lo:hi,None];D=b[None,:]
  N1=nu[X,Y];N2=nd[C,D];ss=mul(N1,N2);hh=mul(ku[X,Y],N2)+mul(N1,kd[C,D])
  for j in range(64):hh+=8*mul(zu[X,Y,j],zd[C,D,j])
  # Explicit Python integer summation avoids int64 overflow in weighted quadratic forms.
  for i,(sr,hr) in enumerate(zip(ss.tolist(),hh.tolist()),lo):
    wi=weights[i];S+=wi*sum(w*v for w,v in zip(weights,sr));H+=wi*sum(w*v for w,v in zip(weights,hr))
 # Each spin determinant moment abs error <=32/B; each product <=66/B.
 # 512 kinetic and 64 interaction terms with coefficient 8.
 W=sum(abs(w) for w in weights)**2;errS=66*W;errH=67584*W
 assert S-errS>0 and H+errH<0
 upper=Fraction(H+errH,64*(S+errS));lower=Fraction(H-errH,64*(S-errS)) # interval for trial energy, NOT ground-state lower bound
 return lower,upper,Fraction(H,64*S),dict(H=str(H),S=str(S),errH=str(errH),errS=str(errS))



UPPERDATA=(
'{Wp48S^xk9=GL@E0stWa761SMbT8$j;SE7c>|Fpoh=t`MB33bKuET-pR-3_U1jYlGRyuf09lA5#J5i&T4Cn=YKYR5FFX_j@D?BK~2kP4!;{R=4ba5KB`e~P6{(gLdkVT`hY(4X*Ag0@I^N8@<ubkJT`PA>?Xo5=z&?ClO=%=8i$JBCo&#Z`<uu1moYnsqCFpRmJMI6Zyaj=YHy}|pD8APM}5{A$0y_}_y$;D)bFH-a9Zn0V>VYF+63}bl4?Jp;%CWnxJzH<P0G@wbVeQUv5a`uOQewK%+kWw`}GwbYxF%u!0Qtd&K$1JbFRKD1HXi){0v^S_hej7kb>p5%<Qh$=o*sUfjwl1p<@>5L!JSw{Hx3at}JTt7li{}iq^&x=NQUVq~Ff0z48-I9M+Z!X|@BWLu2cEX-Y__{q<~Nqw({1Xd;-+b_#Q&uu4Tf^(lGQ}e0Q_hwU>4i|bok8OUJ_owLCsPG90jPgQxgi6ZXGtQJ7RCJUfUYe_NqMu8AK4)sjE2&6KxC2x@tLJtkvw*j3IB>-Hmai$EYV0-o=IGo|(wCGw+EoGMYG2-x0+m-Hy^Hx+C3-T|4+dDKeQWw6ig?%7t%_!4X-3@47K~7KRKf9;HD3TC;uHF&1xu-`grqOFlh(GeRz-1C9>8-0;^&&kWslhTYSphaRW?(XnBF+xP?Q$f;>p62b<v&Si+qsPfv;*2e+Wl>fzioAzHle3!(gy*f|>a06>Cz2vG}P6%&_uj)sMw9-&m_4E8Q_$1RqQsG}m#ZN{V87S~GhjveBDei79sK9@whqFVvUR&2J+406|DyoToxBiiE{GnW-IaDlh{}~1oOW>@kxUFw%Guszh({i01EB9)*D$7kG2mwfYFD3**r(1@jTY|A?hi{gcbY!vknr)P+%!(O-u9SS0s$mc$5bbHN-py%hdEy+f>sVJotw6(%4H73lQ`rNaQtRwAN$Lp-6{U%;prZeF5H)4qvOW1if$e+Znlogg8Fv#Iyy5N^pardw-MJiig7x50|5xd@L30JsNZ*`IYwfL|p1IrMnAOWR<XId3@x7(;@dFYj^Ko@`h2wudCsaf`QbT;XN)R5J;?O+}a-z*~bq<ABQlwGu3V?)&Ybp1m=2>-X@PJVTB|Gt5KVep<Lk?;5MFV8cNhrL3`#3yIesWN2Tiqa@1BqF9cfWJ7G2BY#m;dUYI;N$BQWbzJ(<K-?InA_P>@gh?dK(eE9ku9mLj+vPJ=vwXhfMx<IS6?3CNaf^y;Z2uT}r{Or_%FB9!z3oVycNg)-Appe8-G-9($Jiz7x~C9WLnGf)Wy*I}l6u`%er%5&nA59xkqR8T<d00atY@4P%#|px8U-rQ(mAuXqnzTndJY++<NMlRjWZw_u@Tz8?j@IQw(qm5395-1RWDI+7qxeXTj$tvukon$r&Ka}c~!ZY8I@b0vC7QCQM<Ri=I($zMf1SU^(R1Bo*6QXFoo10dnB-k{(A0zyKl=brSvW!Akdqen#C(fENv>(S-s)zh6=YAw<q#ZsOqp&_6VE_D|@C!($M7UnVK+ImR)ppLRx73C|=QHnc**TnOCfzPl>&9bUA&jgfNe1St@fV`N4Xgcn-sNewWJ3EgrJGY&C35fC_vWE#jVDINX4tBPRR*58TA8#Dxz7<JJ-xfL+$Fg@H#9LdoPsS(;A5`!+#Cbqf1xT*FsIB|{YCw6Arlic1HUO#Q1<yzN;662wJ5(&<egBn9Tqi1&W@0}Q*z=e+YB2H9n?QtLLT$E_z%mJ{p+Ra2L2)7tL|U#SlB_gyv@O*JG7o9KW;F5-KIJWF0yiSTT;n`B6L6!R?RUak_#_}dk_Xl%UL0b83ho2!&q?tRLt=^W8xtca$ZRX=m-;QL=4F;t?u`A%TEJWsagI`@6cl_=6?B*(F9!BW<J(j&9i)#KCC{`&Jt*c$u&ti7L7@~XGNkkhM@!t>Qv$`_8<WdqWB4s`5B~9{U9W|&YgjGHUtw-UVYBEWuD;s_Yrrtt_9*N|xGol$fJQcsY#WW@vgxj<Mil%WhDm1j?eO!KN%{xPaa}<vjQo3^{Jk}sJ6@5>>Xj;Q)lN>v;-Y_4;_9'
'O($MXao{ffl!MCl53B&r<9)A>ycXLtRempOk+Oi%Jxf0fm+vpXBLbMiG9FJS(!sFTRg#!Z7kXG<F`EGcT&)W;r^UfQ&y1)dVqlU~!BS@xPIhO`iYAf*ntrE^c#n}EMaKY~(l$4+SUga0G)4?5-zv2hb6FK!l2Rl3c!wfaanC__}IJ@wQEkgHzLGgrq_XG$B$Z=xK)+Is>`W+gxJkvTOUc1V<9%GXahw@cO(K`&0|3VtN6D%9<uL@NHcRh{k(mx7GDH_>0?ePssnA|}A27R@t1{gU3hDk?)6x}?>UedrowWXUQ-XohUB{M_&T)7BM$8z&)whVzZhXU04Blt>-vyic^PHe1i389MG}`l9X0AHc1Qb&MG;nnuEc!~g@dn-P1qKQaQKA)D6n8MRuSnf8pW6LW&OgSW=sV_OLt7X)d#=d;7!k}62c9zn>im1JgYkuhK5G^zNGzkw^%=bR@+@P5-%88Y`@j4z=C1tpZ`hX;5&x#8-O`uQq%MM9g}@Www`r5Lx%C0*|0t#D9mfI}?T)tqM;;8~sR(_gnp2HV(6n3b(qOF;Bckg2ECd5<LG{O5{Nq9F*ba!oSrGPJc^-Z#c}TG+&=#RvTfOj_n`49MB}Z|*GVKdAZHp4nihMJlq;{%vK9;7SlKv+5CM6p_XdHvL+U(((;*<sgvRrb0v9K!BX6+=mV>u=FJ)PT$p!c(Rs`j;!mu2u5^q(2g&eCRZXUFLCb0Pz*BKNxuUk*1m0N_gOc8P>PjyN^&hUpT9l0oNn^#q*6?DrI~Q&pi_o?VB%@e=(j6G!x%WIu5?1UgD-;va0+Tq2Y(CeFS|4ev{*+xv=(`o;jthAxz}!fPZss|G;0f>{Q1f3>TTu>BEQJn98E|(fq4^=n+u$Y%Qa!|9@TpytFgEaTndx*EoU_z_qA;!iK?-L4CXRRNW?77Me;Y}8+_yARY3cQu^rZ%f8#f#xuHy0z)BOz$a&9PInczyk-N(*TG_8w-XN#73V&>>9(Vmia~5yNh@ZdbbRlt&!K$|{6|i{w*ZZ}Q7;#fQ&n+mKbq`cM6aD01CIjVIUAdDnc;>33kdGbCFJB(%N{R;$6?6<4-{<_NG&w><R(*4j@%(^HtFw}o;ZP=Tq|`tl@O=3Dq8vaWbttP@|3Mb(?);-oxZjXKf9f}n@;;&uXh`WLhcrXfqser1KgYedYJLv-s*j6cJ{ZBGi9+hB!s;c&@=dRb{YicT;`b}CgB<$H*)VX;f1qyIDKfTJPp46N?O{_J)U!tE-3p81)r37r^t#J&=P{eV!t40|DsPc|i;~eW4E+e1$c=^={On%%oN6idg0n9!H`_M6pLM+qp&4B@f;nH*(9M#&ZdM5EP=`N0w=l)<Wc`<y+h(3I6>-E2M>xHK!ELl!@rd!<Gfr(p$4HP8vr72{@ZLFA1REwl8Vs%f<^cE`Rcf?3u(O1W)jt_B{rVo?7Jc{=E6+cdvQIv@X=dGu^i7EdY$$bJ#^L^Yz?KEzp?xJbx+I3sA6lRTQFe1HdM(Cu%hW-RI62I=z?O6=fM1qhCE>!xm2V$`<bTwuE{5lVkY6_z4jSSTp$U<br?fC!ylQ^QF*x~}`<y9889_x_(ew#b&SGDPhicoh>1;qisH*~dyEOk8F4_<%nO@Kx(#;N^RP_yY+s-Gbv!V=p&n5)6U!&(2^USP}<F`)B2VJuv3cx21vaE;u4JCkEBPR_00w$7l@os{!6i<hD^&RovNUsM42j;(7dUsb{P8u3%2HY(~Z^o0!zuN`(_(Q=6GeV>^1!16EHx-{&DbwW{CkoCkwFQU#E10)JqiEU+!-0kI_<|8ft*|M*D^N=$2v-PFbq&o^gw;qk_FAv6P4JP4Pd~!zFn7k^1q~i^aZvDfhyEO=&S)p=ZUO|J&zEVcj@09kDwVCOQHEJZ&y)1f9U=PPc-wp4>7RCx7{ht$8mmk_ul}i1Jj#LQ=l;f<5}><_l{g<p-LPyrlmf>vuou?eY2f$fYKovPrd_3Pc=)%fqw#dw{`#vT5ycObe31t2=-He<4U1dOzo&+xd!k5q)4Mz6Q&r&caJ&ewq3A|)bRa0-lS8!1cD}RH*'
'KhlFO^il}jSrIK>rE66eSU&UpE%FAAT803i*O#M?SFyQrYKaV(3vetL2DchTXy6MD-Xd*OP(FViY#D_o_|_yF>6k0fu)_8(#e}Id*BWY6RXIvjy+KS36ZPJA25O#nHR771by1R5}Mtjt>R!QKwsf}>HS~gJhX%Jah{c-xtc4!d*K~Y!Y!LOLEPkCSR>Dv=$_jW>*WJ0_|VFtv_a9+>T)Q><u2oC!=E<=n3#2t%4K9mv#DWVIU5TMVW3tPV9R>Zl?3;r(diRm`8SCJ*;QCwR|F_nffxX-cf$jdIVl;%*YvFjr3~Khy8a3nPFqNpPu1YsiL+M-Zf@NcPp$$sQ3RHhw1*I@k;trL?zXaYAkxq7ZE?0sTm*~GM3E=xU4O~kovea{is0?*muu#C7eXh?QWb&IR<LP~?IhTubzFXuNtc#h7d$Tt#Gn0jab>ka#0#h8LhSqC>AS@@Vb~Jd+Ep6_Fh31dDEHowy9-Ld`CmhlkbQVw8!@35y+x&!Uh+?!?sWWqzIKz|;=~Jhr2N6S@tOR3zm<C$*~@6|E#>NsA|b(>fN?{PyWJ**rPBcX3=^?oB@i)DP9e#uwxokBhqC|4=zdC6f7t=_^LE?z{leRLhtKEY?5(ky!CYYq)<AFM$|1(zxNMk(fk_@0{8DHyf;U49iJ(`Dy0ieWVd{pads$+BtF*$H;Y}s9lEm2>9FuWoh7B^av1`b645(lB$3V>4l!Sy0zQIkpAE9~@I_q<q_X;{Hr1GOPh@KH6Cm4BrF^iCVC~t_fb8vX~0o`ALF_}2(EiaR8_fU6%HEJ$6@a*Y~sqs1x-M>HBeUFt;n>_21{NaQ|H+LVfmTk?rcWru(hETOrO^yh*hu>dnP><;7QJo!vExu3lsSQdaXLMw`>-PQP)`rf0#+L_C29(W15q9oE#4w|Vo85#57b~u^q;`Cr+@b`uDPmjdC}?Aq7gqOnMAuWQqFpMhaWqj&6!{t&wm1K-LP20_w<?j&yYKyh0xC=Zo(Qr(Dz{drC?xt6NDd-K619Hj9HYRutV@N<bL3>unDN)-id&I(=2*6HpZAI%<XnW63S{g!R!@pP0Pb_aY8yazx7gu6bdKYN?*x}+k+l*tR=_BQ1cch-8DU%bn3~8WLzL{%z;-Nz-DUXMqRCtZBK$oEcz{FNab7%kHn2OztVyQXy;nB%`0oNZJNUMsYh~&}pmYsWOLNO32iLyK(Xjn42Ewp_dD30Y009#22Nan+2(5Nv9?<*;)sO`ZuVvtE;g4GS(s7K@{xv*UlA6@ibkNupYo?0x>X&EaV$XmpJFSQRDkQXj%uTQ9Urkr*7Dzw9QD%+1pE)A(Y#nA1R2CiU&0-D4>L&RZH_S^<Jpw^Wwr;{1GP?lL=Hz+_-Z>ZlhCv3QzF_#<$9!-&^X)yt#*R}*A*&ki(UlY>Kyieq&DZ~D--LKnQg6sSOo<PC4Ud=_TsZ5D#qe@ABO}U@vM=X(Wkj^fz_AWZ+u|Zl92;jL-@)7IW;8VsEip^l74LC%JxLseY<IEN;JJgk^P5UQ14^nf916ObIb7VHDK4XnJt_~(Z*X!e+~Gbp&cjerU5<P}(Fwgf!D^1+FDyU$kg+QdFPOBIglrf5SdwR<F7@JN+>;1nx>#2)^G5o>lAZlO_Ee8slI&1H=5UWz*2`??R*%(lUYV>G1?q=Z{%+twF}%?HCzK1&6`~U^R!fs##4czSxhQlX@lTaA$i^y=6`ok_)?>optPCU(7p1v*ke3=UPT7Uk*im!<p^i!eVg>EK9%+0dk#t?`vewWu>WH|@qFkk{sCo#l!s?G3h{_BC*N$!Y#D5X4gXY12i=5MpcnCxH;?DLzR41;}Ot1<|0Fa1(iYSb^@qy+Pi`T#?31fv$Fcxy@HpBe_Wv38xM*mAZjjuDTaA8AIi{c2rC*WNQ^`-4LmFx)F@EtIX-3hARZjG0S?7gKr)C1;(lHjrV)k&HN#2O=+sx`q{&)3?oT~(5r<)qwi^IkzZvBe2VE+#qV@07K=HJ|Dl-l&e7+X2eSoMj*Rx?o`W<bX{lbfQ)Zu?+)4cg8);)$(U244)4^*PDbH$3fFlL!bdf_+*J'
'DVUN_b2j!~bnJ<lI1+anp`d1bmQ&*MKrUY)RB-vf!$kiU2snqyBrPMrE_4*aoo4q64I50`_d}!3RTnBz<tjk8R2dEdF$J>FWAMMVEpWq&M5-!DSjpAkrwohSq<36p4G`e*8ZP$sawXD^1>}1N!d?50Ug8iG4L4H4lza+6Nm@C~*PrG5@(Wza>T3tZu(Wx-TLw~dsn83pT+T~BY-eT5^rxFZ|&Y4S!%v2?Lkri!L<xvD8lSk(!e>o?ruEZeL9fJj96AAis{Y@jwK|Z6qn@H7nBAN^T6?X)IkNkknkfU)aXU7gXOA`5!M6~W{R<S7_iB#J`*f33^N2y;?CfNQrLF_!b@Y-XKvsWDXFKFc|>g}-fZ@9Ua!_0XfoqBk*ik4${)0cR-PfC>_yj(7z6sF$;@;Wn8!aiw`7VRjG2D`QXeY-3l-;7i2TG}rQ$rcJ;(V1O3KaLW2Q}g!b`NGRPkwm!UY{N6uoEz52OODufqG!NbZ2bW074#p^14OnYLg;W_2t!YZcqi|V(CLKf_8SY@Kk1RiqfO-mrHy*(?e#J<ErkRp6&Gm~e$2*vkLeVMjVQH}<ZP?ykHnlxzSFdN6^aRhT{`D$&G~fwq*by!O#O8YVwC>=t7Oph;#wcY5Up`F5HY_wqq`Zk41$182>X~Yn_=%8RqNso1JGHmYkm}GC6wU7<fsc)?0}~u01)Jgp0qj5o-cpwC@)ijNI}*qgz07_HB5+F_MZcib-!q>Ifnqc*KkvF6Maa|aYf_(_v!ef#sUNe@u11rIAN+qO>scr>BZ9{jkuPTT6eCE=jvN)YUU8Msn~*oroO#P$$9><rDTg=Ky21&>k;V+pk+kyh*ekGNPFJr#d`_y;~!`Pry5FW(lDdkih`xs=0L9W8R3P^yv<IzB9CwIR^#U>&xdP=joo+qgxqsr{cI?`;ZGQtFRIpazecoYh<c4`<WOOwMKVg&CXdFM`XgSozD=H5(%48uKSznKz-5@iGOK2u;FXoHI11PCBbVKP=dca0i$#fT>XylbnWN|5^N2X0kT_c0BY^vEnYEd;`~{p?ws!h0Ymdy3^dNVM$$Ss@NdJ1Rv&nhaonL*3fEAMwXzZMk*Y+QceJoR(pqTxeJ;dkQrE#iU9E)m6-gx{nw&?)Q8JGAlS<7b2v43-9GcY8p9}qy(N-ihr+amNNgPBGS^~r4P{<W;GlgqiIO5FbF1hR@ie&;>5!7{n08O7_a_a2O<!b%Xf;;;Vkkt#2Ygd8e_kDWo?YX7&x$y|Xc-s2<TE3%;ArA7#G^L@#@%cj?MX{fs6q58g&ljSU>riNVp8bQr$W>$0Qbr=f2H7i^sM=qh8|9+N~F$v{T%`#j;Wd?`a@G=caR<+5iame&6S_l8EC0UYfBvCqn3CLrmLw>L?0coPG0d7}lZLBmKRX(eF`iBat89#cj&B)*Ewp``rRr8yggTWlwlb_Q4)Vv>aUyw17WuITn<P~eWTmnlw+>M}K+k&<wmS^r$*c2@F0-6#5iz;?QYS~;EX-lvewQ=qG>Wy0tvC+?GgjZKLq$renb_5gxhUG?V13|mo1YjD~31MC?5zhm1=21TpgOYC?p58*xSB=gqlU1Qufu|e$V*_z%ZN&i87Aj2pd&ulOE;P;JYaIT{q6?U_mz9t}?%T9W;68Ba@L7(rVPE4JP?~DplThGW9+iKs9Kzmo#}y!e+!_eG99h*hmDumBzY9?|k_Dt6%Um>}kAI_5X0Vw~i+mgWp1pPA#DWY282{$V#w<>|avx_gs=DtO#U~mRiRmics>TGMi!U@w&#qIZ<%>zVuX)s!xpgRj1_y4=KCswds6h+Dcoz<Ns@+CLA$(!yP2i?z_~1mZ&{)%j_W$Nrti93-qeDovwr%4_v*wc*3~v{gaYwu^n6O_nlHcy5{BiuZe*NiLhC|o>zxV(kQjOP!S-dEYm>T1`yxiAA67}f@`fKgCQ=K|5yc?$OKFMmwAe~Yr>!XXMW^u8UI|a)6-aH2k$qA<4uX<W<cpA&n5b;wgAUk;j4Av4@XUV|cf>(AJJw%=IGXkVX&wAlL?vA%uI7ONQvBAt@0j5jA6Jd@rb6>dhiS'
'OymeH;J`w2b-KeN-sh5frtrgDQGlslJ-E`-doS++a(sKK<1{rXdF;C_@WbFJ{YQ^F^!r`50igBaZmexM0VT51ox8o&<3FB#<S?b-8HBaG5UNc+}KFtPfjf_=$r6LE%pz(Cda~P_PA^vw9dt0nDOa>k7l5@5(-u;VPt__kEhKt6#@@&_>64!#s@b!V0*=vIM_C5%EKb&rDQC7hdMExP>VdTnH<YgTsJ25zOgeN~~ahE{)GT9}T>{f!h8hiK$T@VrhY41o`|JHJU#EvMfx^F|DTjZ}U{8Dn{p~HiOs$66c)iV?3DLSR`+tK$f|#)L$}Y7Z(XD0#+TvWDY>s6m}6xOdxXW8FsiYbeq0HOoCh%KEl^SP3w?6Nxa6GX~4pd+@hp^5<I9H5lQV3VX4iGD+Eo+1(;hHuaoBau?+&5W^3<Z$Th(ree>`7D6q6UvT<5&A228PiMa@v#qI*0K^FLX4p97|)lR#Vn0ak#6qy_{2L2xqEE7iekeBskiz4Sc3rHZ<#*YO~oKoxc8F>S^c({A5W+qs>R93Zcz`GT2AN+yN`FXJ+R)GIwJV44~g1mBv(?&{a+if5I=a5w~O!LC?WgF%CE}oy4O7Xr11J0t^^B>Yw7RB=en0~(Fmku>+YE+%SfzzG$V;z(y+B8R^E;e5FKhsZ8fb558a92zzcwfzq8sWRs5BVOk=*tw8jBYLL8pa=wfYE{CLq;zb1{@0wZ_)@m1}0B`8=Z6*;v;8Gm}*yI$iUX@^+2|A&^v&PpG|2yBr1fU<C8W^(Ln7cFGPfz`2OPkP_Z!4u{hM2l;uBY=TF+cQ52LOvMwRZy+K4WQ#o>I@B#k$Fbf{D(^A7F%Tuq+VN{&5Z3oA|VMJ7uo?OoWf!^@_o8H*VVM+zR!xmaek+sk#=;PGP%YA`SmbKwV+*{UomSndS5`;JB4~04FyW@|i$^j`|WL2Zl9S8gS58dm{SY`}V>IF)uN!wgTe2$U&r|&p5v%dG~R6|BRKQ^hIg@F~Q8Js^VQ@&#O+foRewVthxcIECthFX&scUG-2us-(i_gLg;Hsd>|L&-Z_VDK~M93($<g{lm>SFK{aUsT-yM;?X0w&TnL<r4+0roC$&7sr=_YPOe^*mFUDJrSM3+BQBtp@rRgk^)^^)lrTY&4-3P&S-Yb7F`-UW20RzK|jzso#_i)?lH1B0ijh<3C`9uU?r$0g7Ei*yQ=<f)0I|UDP3ffS^KEakyr&#nKq)%%+Wk1_s4poyQ%vZWSlq5;2wWWD(2$zpvL)N)~uvk61;&tl4~ao;&KZX?<>h^t9yTw>v*Clp{sZ@HL<xD7k8f{7#89>Sflcm`}bVn!<g_=dCU5vvSSb_wA1st($D3{jN*je_na-1=Z&&?JE({1f8j*!>dcFJLMUt&e~}Y%4AR$p7j07{sPrm*3>%B~Ua8b;ew-bqRpZ4(9L6`n00#x#0ZJ8Z^vvZH*8cRY$$HX4@*i*{@7>FrHFOliu$RH$kYW@GFt9swsnd~>iBN`d1%X$ERh8CJu@LWVH<L&f3p92K*$Y@NVG#~%URb8;lI&{)jKcM80}dqb^c(R_=Uzm5EwV7c|ND^`O`9fdi65w(r<)hPX5E-~x{mmo<H4CuPbdE;MwH*LE@Zzcr5K<1#hd(n(Md+tX#_<wyi5sr^V+gXKjl)oZPNFbwn?r?gT)p@lEgRi;3Jc{hbW`+0|$0`nlD3}xb*opf)_&)wA;FZSGhY&6ay+xDxtY381zs`+NJLXo_aBLOjjb9uyY^Je~CWl(t^{unz&VxFd5I%D}RWNq2y>DHBerrM#S>|`B|fp62{N00iw3x#4CO>rsz!o1#FmsyYWJ`8%mrDgBLQT0@Rf^@`V<xo)!5*SZ^@G8$3*MqThpx2XPZjPYMeP+3#{C8$apraKdwv?ESkR*vl+k)#BTWxVnkv+JeMY^f%0IMSc(vY!{ZS%W3&#&5o3foGc2;_NvyM76yP`@GSnZa&kRQ2vG~SWN!laee3Z9mv%NzpU-982>ZPX1o(^Kd9Ji;hgd2^8Ij@$m$ziUg-Fy%;BSKTXx(`FZhcGd?E)v9MTG2BIpiQvBNc<l'
'PV$SNy=*!Z(~U0YN>+RGx}Qo$;e|UC?FpH!!O~(RpJqvj?=c|GtN3i>3&aD8!eq(ewG~w+y7QfFeh-xz>>xd~MfuvXk~rr-#UDH}>ejpBs8kT@I{KfV0Rk1NoK%Pzkoj)n8H`iqUv^QOYioF63R3Mu3N}v5mP>|MoRVT*@2IbE*&P|C?!Ds`0*Mb!8C7ZJ|N7#=KdIjSNRjSPOtFV@je=8|CFfoR=*(!Z&J&+3Da7>YpzuQj^tqw!9CX6=l{l3i^W71q+Z^6ZHvCk`+<hpH0nFx$$PY9sOvwbaEsM_3M1Uzoj56j@(h<cnycWTovh^kh9orSgoA_YNb809L1Tty8Gffk)!fcESOK~Jkj}JUtvhN>%8#)}fvI}EpMwl-CeLv(ypvD3vr#K(aG%E0B;=L&wmqWK5oq|0APsB!7AuIHtRT{^1vIDdT)HJ1MJ3@238p7+s4VOzKstY$sz{vd@uj2Qu@3fMqoBQQTx$(YrTqw2*#C3wTR7&L?8>0s#Cw8IGMS&2fFq?8hs?g2dMP<Yh2k%NK)kq7^(XTG0@D5^9QcVe~e~K*%R%TPVtxs1=TcjC#FFGxf5SVOvazBLyJs-4!FN|Z2s)e@=@=fUKh;FU?&2Y>Eo?PbZ<o}PbosJ}i<ilp7lhA?jL&1GHZn^B1TJ-s;x?tGbsiICW++Y=J{9D$gcxaambi8&!5Z3RN?x_8k_<>Nf#t*WB{4V5$KhagG^}RR%meszH4&vr6P!R@(91!zR(h)K>H+pYyVC@u&Y@S`<V@!z)(4)zfRAYDa4I9S0+Cgg<#wzN?rD9*=MOY6qP1BN7wjcG6ox<(YSifzsBUfo!0lmX91=|%pV=+Rv&whwUb-X-Z%-t%=T!34;i6&xp-dSx5bEy7H(}-I6&#Aj~+NpAzqAxxUvHIW5fcQM{cUSHowys2(WY>udeqL%0+J`%)n^Y8sIR^2Y6|iZk{jubJ)^H0V6%j4_>;`j-fn32?nw%DYf@1kdZjr#S>RYMzt2Iu2q%L}dgv(AH@oTD9@K%z2(ZSB~j;1IK$@f(`L$8|%eSA%Yb^|b+Z2^sz(7&#H^ATCb1C>5gS|UgD;lF%OH9ImD7^(MROb|i9yjDsc`Sau+8FaPD_<hq5zcmgy?)|%ekLHIO>tNJSlT27#E0o?FG+!w}2#d|kX;4G*AHGf|?^q^+^dv<3H)0?THyJt`x~DgY4aK2k^g^)H8|oeUI~XZD&n|mwwOa_7ywch=Emcp8S0`|VZtQxu8aZX)nXikt>EY;Wb89m%2^k^S>>@=G)9@@0yU^N=&-9{aQa`3X28|&N-LIQWaTb-4QSt6duq;k9d)8o|bh#5Ely3GGJ$)8rfErz1gEK!i4N(h~GZa|!Tst>U;rcx2)Z=2HDsGWxfBE-<{Gh11gW^i{l()od>bu!uKme#=H|}KT0Dt1|Js?-r)KCcv{K-b+qDcv#2XV-~T;f)(6s2?3ye*d0ObO6-hO0xpU;kQn;Zq@hM@D~ieTe|QH8}dXj14j&`J7R&Q4YbJR#;|#x|N1P43WFNuaL&?6=cZt?MQhMxsN~HEJj(xW4K7>L^iE+d$m|IvZoR1=fyYSQXVwHhp)*~Q3EWBC(`vbtoeO|`?mKIIok#2{A5}Lw$KCHnUWKfe4p*s*&G=K776`*GC@+bF17!^$iAJbM+_kUeuF8XEkJWGB4$Ny6Y>l`PL8Zky<70yYyWq(zVj^B&BHw9qAu+`etn8H#u#AR;4dV8-6qm+FV;;f+RsJS<Ryz`tF^uPOW-Z;V5DHCSpqGhcP+VfTfz0BpMc`h*aV2`7ulk|wBa{dLlWz+y#-kw;Ws>W2@W4GLPHeUlAo+_{8d2KI%h2GKS6J&XDAml<JN!xF}Tew$vHceJY76I^@*tTK)?B5i;M6#WU}Mb+1O`~6X=C|QDT#6r}&Jy!^K|>C2=(_%wTx^h^76ODLv}A3jIZACXLc$dz@0b#Jq!H=nM`*ZoUSw>6m+WIH75z7%l00amW6**%$w5_DJTiB(!@D5`5^n?9PhGRM{2wbQN>-|2;ICcH240p3rPFONw+RL$g0D+D(Jeo>@3T=pX'
'~+&>+4BLUXtq(7OVQ2MPFi#1Wk9xBf7S{gl^(QHQ&>1MKd{qg+o{weDf-ucR;9w&3t(j?FMR6ezS-o8IOaYN`UUBFf%?DFCW!FZ{|mKwuE$!3=4jb+En66}fR8p3?b!=mGC%C&`r6C^l3RZj_nQ?s!g^hNo%LM5#=1rfymLI(6R|GabgSPB>^*!GWPV)NXlDF_y>d4(y|U)n`Q&y);(f>YF)3dUtL@mQ8cyRdRJ~R~X~>Veq{fY__5g4^f{_8B{{^jMIs?x#moI6Y*Hs)e_aY;y!4ZZ!`uUKUE*RC__=2vBCwf1E0p^fxX;UXiAX!i$+gTBZ(J&n#j#~1fE<&(g@XnT;FKYZJzXoG$weD(ufD%Vb9ZS<Y>8$Nf((=zyPNoFeg4P*o7%I`9`dWD_`-A^nY}Ud$vHCWW07{i)`c%`-klkjiS$~8+Hns8w_B}rXM0Mc4uB+1VhtDK<HLx&Q%Ph+@|zosv@k5mhdd+AGX5O?SNSm^f2!J=W$$k!8*5>JkwhHBxP9+Ml@=LTnl#^6^;9-dA!FZ@swy3{~prGt3|8uhZCB<4q;^9vBa5Z>cMIoZw5|HKRt~idk<?|bI+!HTGDg)nNhF_ekbn_AGfAyE2Go-|F@Y~sR|BiLIkFksetV+eiPLac%vcV^j_AXqkb-|SjNp@+*uKQvq@g@P_j3w!)C5~IOCirV_n1g+i&?$f&B?@8prpO!wW)N)64l$>O(2Yo+j6x_c7lL-odwPEOTjSk`I7B8QW=`pP}4crOMpmDV(O`@?X-)yrR0AgiMVKYh-ej6TEj7dc|Hyco5Sy{{{*0#aROf<|H4#Z1?Mq04E=pn>6k5xPKtIY<eY~DkAl(gRV0dY2J`+e_BZs+Ke`nSr^%WnM$<QK$H(_<K;pYQ3~kHg<Upw%{bqxAc*EJX%LVNgGHN%^}4=;v)jrn5&m5t@fw98ll0Pfd%Ti8=zFkR_mTRQ9L<OkmH9JqP<Pkg$@ZVuj;@;)!GM9&>CiLe0oluV)v|6$IbkzTG0yI^>UPsB+iEd(k5BJ02cOGh`W3;j^_S8%M(i_8m~pnx20P)4jg|;t;;k{GS9Z%*p-it>-^HuK8yjd7jGR;9!V{s-(m~5Bx!$E=zYGmree;OV!C?$(k{F21X~VWw`usbZ8w#%d`5TBeW(#UXP|=h=36~mc<;8t*u%0_pn(lAyoz{9hz2wXO@%Ocbv!MG}#`<HLC#Am{Wsvc+<HUDm06WqPN}aiZv}#8D4y)Y3<KxAISt=XjgaPKPN(o$-6k<2jC5^-U%Kak%%}EOE_anB`r`>2!F5cw~<C&SRz^m9NF(i~>C|t~9(-V^>^o;yIXk6nM19y*C&FJ0J1fqtm1KdQ)0}jV9DbZ2q{NZLUImqzjuN|x5Hv41-OwLVz97+bapjzN7KEO(XIw}gdC5@0Dkken|Zq(89cVUL{z(j0;EABD*;RZw|?%fl!lm`bU8!c6WWAV=9d~c6K&{MlePYQ8n2B7)`e?&0gN(bj8jil!8lr2S><3mFR*<5vUY!_)z^FI3d>Ar%9yEgRC|EF?Ekx2;4+|xbES!XvTv0ChCBQN12)T4^1{LlCimQ!&<>dsg9q?+rt#KenkdsoPPIrj7JNAmkgw&_UJhpgC6BFj>zY@o}H4a5N-NEo-xVS)CG=7Ee*A|U-sNb1+$n&n9wPBfSkWyl-?BcKuZn=;S3FSR)*+1zHK6suUv|6?n3=}xz$Nc^Ejmi36BSuu<0_d?Z`l*d2S1act;TS!z9r;D<EV?MBZCQk|)nHK^&+q|PFPCuhKfE5UH@S3&~(veiXhjXjcF$6N4TYcrQA5U6DR1A6F&L1ZK(WK5or_Mj;ia4B?yG3QqEmNPQ-=Lk@sw^GD?+x^u$drtlqv0YLHJz2E_aPCccdZwt$J#8$+I4++#K3nXsy_#&8N(;@m``Ksl#}E=9AV1-BU6$F4W??V^HGIlX6{LK4jlf=?A3~*kV309HHsacIcM&{vVi22iYSsps*{Rwpu@cscW@aD6Z!dt8;Dj#*A~d_m{O#l?`F-D`cHhnEl}us4VG>Eo{i>cut8KV<{-9t`-BV|s'
'<Y}U{&2=3`4u`!;mj7Bc=v_i(TQ_MTK1j%krTBTJFW6n%!&%ws<u0@ngs0aTj|FkJv(9%UoeYRiv{qJriquU>~9EOkRzIF0_<dLVPYD>gm${Gk^6#=0QW&?pmL_P#*JK>qhp_V>GLbppmghFI<P9>W-&>5(w3Lg+Hn@ArNS|9{uK4=V{%7~q`l~j{bf@8F*L}C@Z2~(*Q%bq`(o>#nV9A3L7DLvWt&FDcD1Rm8$b2{^bz0wXZH|C5`rFMuE0;fXj47n>66<_`wXh`?YCWSSB%zB+*b=U3NVa}F%3;y%En+tBUuN;twm-pK$hXWS8wrwZ@*9JhK)l5PR>N%c*+o~-6%GB8LUFHcTC)^<<^EE6R|w7rRGPP+B=991^HtA4TcWUy6e9FhBg+RRBvxI(O)KwEb23p^yC76(d%vtdi5~>29b|R;rdtvJ?Paq)tdLlmQX<X+p6Z%8QbxM2tH&ZPRP@>XSlyxY#3w$228RAGYV~{MN-M9RT0C#!73Iiuy@0dd39@N>#7S7WoJCt8|2V<ip7Y`?>)BGe#F!vQs7-+2pr*3>KaiUxzM{?BQYki6P__1!3V^ystFGnHkxZa5{4n$$0VRdP%j5Qldp&$(=)X^2B)Fj1#oU_{2o>}14*_E^G2C&dwU1uOB0*DHW4;ZjLcksU5l~+V`RuLvX|XZQ?$Mje=R1PKE2cfwWtb5?FUT-R?7=)Z^!p^M(SD5s0#VnABA87#qo(2;!tCbtK2hU8A8sJEKH|*5$wvVb@w-k-fqp*G_KDA4_nmI1kC@m2G?YM?|aOuiBaNro&KsX@e_{_N_{f_JHGnu^ym8JO8;RzhsqQe%D+uT^ro8p;Cvs+v`mv`7|6~eS@RO(OTVT73~JY`04rij{-~m#iBL$8m-?O~$4_BSjdF`p-04!};gnl~b^@fq`HX@rZ`lg)>o_reI)!v(+ivScmCY(67IcCph5HgoPC37~b*ca6H?+IJ=ky^+fl;hSv&Z)l<ONgaWp4Y-oQLeikU5;CYKeSE8+^l{jx*EZ#<7a5qo<!ro$rSUBbG~fjaW<;QqWWS{n<h8CMs9vejbIF7gfMmsr+kTdC#IUf!C6H;MJz#;N}Q_x_cjsKR2S*<d5c26y$-DQ6LAPjk74;o4(BJT}$cslBeq{sB(8e5xs**NzC9{1uO#X#_k2P%&^d(#l1sSL8$33L5RA68$PvFjzi9Ix!+e6sMwQ)*tV-U60*?!4wwZbADLIOCN(`a0h!E$!7eSF%c@(CDM$hV6jFDxOpKD>L`b2vn^x;lh_+gSY_mTNWCPU>0MZ8A;6k$6L7R~q&g+nT#Nub-WIPqHjhgV#8vdwQep&8NQCGQv+$<1d;*1pr!6*0EoL6;#YTQ$OsY-1^8cqo>LS%w1W#wOCe*6y3GK9|ifwH^2WR8|kvS24(_qgWLGRN*!Tp<05yHI|r+~F2J>Iy_u3{VHv4nF@<L85$u?4XoX(OVcbfhA$4r{G+!l2|zc;g>yTxpBn<njTr|%#&X%Yi^4$H~od?_p_#SaujgHjV~++i@OXd4>VSAvT~22`#_miW~RRJ?Q)NsuU;|7q??9?^>K8<>A*zr&<FGpY}jDD+koo7ff^<L<Ms<(j~upxGlRC&EdXm~iet3ZDQB$k5=?#sXYw&a+ay#HmsfnW$P#Oezjf4*AusbTm20)|sqkL)4hblPNX4Q6`C}>A9Sf@z>sC{l1aw6BLJB_3w4|K9N$zLQK2riEn>@~4SzWzbgTaqWhXDjQCEt7KUk(EC#(&^pGtn63p%Z*2L)Xz%Oz9)d4CE6DZFI9HfB+V#bBQ5^Q5BSx?jX`Ue|%@o8{%9R1QqfEJ?>0v8d+r>$3Ck{@#){E?B8B8IIP76xE4y#c@KU+Wh2jNyZOeIPiGO~&Y2*q)m)mYz|O5fFm;B|QUV;)>HYblq9a6Jih#TkkOd;m$~tgjUcS=<YHxb?(lua`p>cIxEiHu<)WG-*<iT<{OiG!497cT}XrevAU=K=-3j>Tz9l<%6U=PzPMZ-^&uOkJlvDW$yN^1s(T4Whe;V6;=7_Spq(=dF1wpbz9w<oTQ`F@pNa$~T'
'x%l@k+=f?rkPZcffX)r>~dR3`k61>Ze4cqWm`YNCMCji`cDGmj)21SV^Zr44<Qh`VMNb%BSk_W*hauT+sS3JWm(X0O+&~FGe1d;fZ+~j4ntPu9{_A*<xqBk$0pL1B$A={#Ghp|n39}Ze?&-U+i(^VD+bsv`apocf`;~!F}i7H?`541cm{WB^HXjOF04zJJW_3B47`_?HSfPylg2&)P<X+JO+uQ3^+X-Z#MnARrZJRerauDZh!Y>l2be^i|fT9ZPr<>7;`uy&kH-9&{}*{&6S|LPDSvZ_X-GRh~l-`|6?`!!GK0|x&v4S2!v$#K1z$r`ZF)GXgE_Z>iV&RC1q;xt7X9w7PaiT@_^&DL$lg}>R~X5FzX%S)za`Os#Igop7G4TSC2b(${s@(F%+&5{Z^Gi@kSIg2c5w?X`f*&HQJ(fAuva`xqF(Fmo*-HxS3|Go)kKflb+=uX1z#AjbD_YI2;QbJ|}dhuf5VE0`gH3derlHC2cr-pwJ-e%h#eH|O=;(DZ%U=p<@x!aMvW$K&UPiLyj@cn&b90rp>bbIQe)s<^)3D~D<UpG3b<TH?1x-LiZ2;1kEsGzUzTBRlr#d+R=*fr4%hWev|?!&n|33E@aI-q}1h0Pp|V|L-}4|+}B>x~^QSGsam3}A6qTIo~AxM(G*INSF!&IJ74zqIt)F-)9oDiJiapcHR|2ziljg@?#a9#NFQvsX<|ZY|@~Sk=BUfPk#N?izEW@fgd*={paS(p{j-D%dHkb+$+xpGnhRu2t@$4du#sgDqWM;#?3(+J`SY46POTJF4lpMd!514oLU1nr)XS2}+0<pCl+Eb^P)_DkkbxNaxNU@Z#mvLs2c1D>F(@>4M*xfq%B*nG93TOX6z3K6rm5xan)kqnk9V7$&4_VL%t5SM0>t+Xj{BaffvJyRZD6VSk*%GXl6oUs3-g1<FmI9}*`Tsbsu&%FG<0krmTQ=rligjQs=!;#ChWWbdna^K--U|22j0w_j;u>h&_Gx**wbd0GtrZ@+F2oi@MQMB5c(5?f{Cu+h{N(Y;1hv#|n%B#hz4=T?A;97&UZ-@theGnie-hNIY@BvZ^-iMxCCCf6fBflfYNcH9k!d1wo880n<B2Tf#oczotqL;0DtAs-`(oZ+b~Eb&?S3@w@@Z>JjU^mD$sr-=OJFL{Y(c5+b#1C%C{OXx+BKB3Alf(Hp)hEsv(8LF^Fa?vL6sOb+NdQ5*edZo1Z4Z=J$kbrd;h76SY)r!XDGaFy0@eUPGJeD+y9s~^Y#ex?~VLNWs*`UdJj<UYxc29esSDk*`PNZU4@3~^i2(djpr5v7~DQkrj*D!ECx!fVMlcU4j=M3_ZrGDmymhIg~eGn7rt7QO6UZ*VoN&~&e{rX_|q#Ah4GQxl0VK@$#da`s_X8<Dt(j;lwHjf~YWRA?<lxwg}qMnoByWYsvc_Nx9>TQ_o3ElmPOq<uo3Miu!dSsK6_1Pqk&9X9C0g@Odg*|`IM*QQt8DMXSYqdh)fmnGdP06A=kUH$EiTXA}tlrN-Cmt4X*Jh*Mo%VoTN9d=GdqC0x(CSePe5_tDRg;^Or%ve>d+~Hq9NG%pkfmHSh<gNXnWnJ^oSeC+vA3u>hEL;#y69(e3l?Y2AZK7mHT5sst}Na>daq31tsXG{a9`Dn_Rb%Pe<-)`bgrBA!_o{RPGLNB6f3X6Tgb@x{+%37!8$S({C*#5swwyq1=(?PXqwqyaH2U#H&emYP@TA=KiQWciPVi5`o9qX5n=EPedD?$#AN?W?Wq2w5RfM6T-Z4W&$OvuKyAx|k=yF>GMhCHPN)a@zNaoC6|(85$Onm&JYrwXGPo+MkzM_Z_tM$S-I!o7Czep=MiN)VEzRR9p&#|6|3qyqMl^PJqZKXbh6|-VJHL>n>#YJLGrTIh;376Js79KrUQ8oy=34$V?z~JPBZm&Sf^p8m#tx03i@bGzc3BoMj=LNjk_Yr$cLcw#3Zg}+Roe1J{>q!aNiOT16|EYsa$`POffFzmu2ZkpYBT78{Y|&;3gwP7fN$ewIp^y0v8Uu@3BTGf-nO~|)vxR1EoDEJ30dXdS0M5DZ-^g`J`'
'yE38cZ9WV9Cu?hfng^j(JagZBWmLh%ET*4u*jfcd{2m8PQt_Ev8}6Sy#hR-lU7P{L$$(_td-^=WoZ`-nrWyB`Hqj6xLg*A-ws=k?MrgiHFb*kGD-8Uh{wh($E4ax7EOu`5vM#1}W&eKIf2wz3mJgTC0@FSw<YX9e%l&FUw*QcsdM;3TNAI{jbFI`d23{sCuw%>-awcEuXW!(x;SGj8xkpP1z`etwo(5KqQm;@z-*wI%c?<DOCjYCHl$m;Q_t3*i#O=sL#VVwo$7G2zCe^n{Kf&A?sxFPN>dVJX{!}njAUYk8@Rt55vgV86ZkX!b1HAH=T8|LKd-+;0Znj9G*1wD5w|k-*5vi;^0HCtHwKT3M$vJO-i^vR%9;~s~Hn(CpNV=3!NLF@v;{=1^(PS3+JEADs*1~JRIZH>6IRzg^b<`;P@V5w%$@@-Z(ciBz7RH-<`&YnarJ|R$oz;k85@J0Q>RdApo~)k(ganzNCDblLBhrc!Xck!<9KY%bsFq2s$z-;AvRhBVIONThvV<76M)wPeGN1w>M_irMet;KFh97CC=*i7%f}Hf95*F>5wE@JX2#?hld;P><CSxM&wEi0D0Q(7t}R+WlwOl%+m}UL^YO$^Ry)hCfBvPd+cBkf`uI~m05vuN?-U*esY_DC?>^h2=4-vu~|UGcNU<qz&6sF{9@FOTfcWGzY;&Ib}XPA5Ej7v6ytiLl4r1p?Qxi!ar;P!dIo|U{<EEn59sf(Sh4>2oSY7^;tBHsbZGENm#h}7qD!MU`gB6yVguhTxzdP+6zmet7`j(j!M0}?-DLA5#6F<GCKV1$kEQq<=3tVzy0a#q)_l9o+oohC1FSc*(6HUT@K0KxY_pY`V3MvI%C<+^@Ym#yr?gv&$O*>2mkzw@h=>ZW=i>QichhDYCuue~Qx!7Rv|>M}u5=J^fp*UR*rk*!pNob_Oh9we_7Y$PbB1sAax`l`?fVs&{1VAg?FHr0VnmfY^;ew+kq;M%Z>$K|P2qfLRP%cOM`)}zbf!pS<tWSNsyX*CHnP1H!ej(8mdf=<YWyJy{0^12xuvi!dtE88!$gS@Mc4b&l$P^^ABKCmO4Pz*{UVB6=~sQUMcV=`;#?OIRu{H>(K*E3%n4$dhLZ`A)vafVvJFq*ArX4`bj^?meGmAe4K|Z4ycZ04va6W(u`+s2#eEnE0LCIqbK#v0maxflEWbSicHB5E9RtXeYgyCgogzEic9xddC;(v^hLk!2^rxFlq^8`f;S$%ej9>Mks0qssO^w2{DWlf>`C|9nFRA^A*3amQ7Ei_!S9dcLO)hNn*-pB>t*uL3c`uxOkWq~_8F8qDBT#)gCQ<tcBvvox?pnk0w8ydpJ0g>o=gR!=g<RX>z19WZA2khc<)I|G;2PyOU1o8Gn8YeWcx=k9<m{-E`YQbm1BOu}yUB7jnM?`D7cc&FQ_a;v0@MMkXbpwL48R^U@ZHbE{9-+KY_%!K@pkdd$cHXRXoy*yyaP?%AN^W1|6t3~QyJmM=Rq&f!QC5@f0bate1Wwi*QNEoO(1cbdSO<C^#O*2Z_eOpB|;E%I^*Yfbd<C0PmHOc(>?;@@6$W4ny5|Zbi0sJ0XF3!BK%tnmaq??Cvu&J3+;En0++vC7954}ox+=2b>af{DF!k#l9Q=25u9|UvJFAz<OfU-sbI+FV)PQ4K9}jW=B3Fst`aX`r23TO>`YVJXT9|@2V6#(1}ED=E{tiq%lEN5428kB^qWWNfRIe$;;%y&_Ji*l!trs1;j@WohE#8EjGwYaMAY#=4qL4@3BH#=7U+fGPj4(Rj<Z)*LP)Pb8u-a|h^Y6Gq7EEn&zz)v)mU?fgH$VM88&Qm8iMd-@Ce2l5`yf*T^UPfrhuWTQBC7(&38CvkKcZjknJ&O+)f(9XXqQjT5?jB=NKZwJEY2c<lw`>lO<bk^YaB4#pA{2Lg%6g#fpbf+Nf_;WZB?LBis=&_Mf+v!PF+2jQ`k~aWGfz{rtB?^}u#M^u$qs(#hg<YJVRiteAAuU>_OyNgzMoNOO%vq(vtXe_fn5QO?rE)*$4E;yhd&Q}3S>`KW{0<^3I7t7cllo-BDM'
'IV_jY7$XJ-BPiL1WCI0#5R)`Jg#mt^*a=D#!JkMB&k1Vjsf)48)<rpZ>s_OA1H(NGjPJ58ji*VW$WJ3Q2S#%YnourP4k5Z|5eM!xdO|Cs7$(Jx5`aiJ8d1d4YJ6qRKreZDDj9~IanNh9!`G*-#PMq8<(`)ZZ<R;~bZEY-j26h=67%5y_vsi6hZ1qPDweFiy8k&F&PXYd@4+eKBS%FPn6(NiJu_O-WQh^yW|;awc9rlE*Nv|W0ex<Zm4)kii<4_o7h@z~J+?XyxR;zOhjxMM>EHWqGYXlp?-}Q{=5dbkVgxrgwH<MA`38d_ol-Zw+G&%1=)&)*cTVyQK!Yjs_Yjnm&1)Jzztqfo+N39kR9^!EahC@?0ELA}tpB=3<Xp3jZ31X@#_}2D`uY}sIJC+z;-Dhhjs`Vl^zrqyOwD1cSIAeIPiX6MBl)vaITwQTF<+R-V957&5s?Cx%k21!&Tp!M#%mL8^0MaK^ko-(F|>UyRD*FfEYN3DAOqu$1lY!yFkzGwV9!*52GZpyMX(_u)}qrxxEfbs2#DV=Xx@sdPGgdmMd2F`sdn~5xU$;@uReYE9P-siS^@(W9v{lF-R}k6Z#6!?-7NxTsZ^+~t9O*3o6XF4g?WxmW=yACZOcpZ<uKTDZ7ea1=~l3XV|2P7KJ$G8%xdW}^B!wBP!%2M5Zp7+0?|z*D-pJvJP(_z39*=62DJLYbyAUiIq?@WEQ&=6`nrE9cYf=%kYyKcb~3cq6vSpC%ngrq6u}0>*3L~p+(jXhDxd^s%})8RjXR6Mn_Y3P|D5rJ<u>m!`~=UvRQNY2GgiKG7izK(m9(!pY;Vp1#sK;^<SqCQ^1VbRFzq_JZ!>~n@~r?D*YRtj>cf_ArN#Z+$E?Fp{{LQ}$ZKhi?1N+!yYFZL{HP7E{gS8_F2BbisBV%^`ymOPrav_Ixg?742qxE|z!Ae&nL60OCn`%fi<vEt*i2U0J6pUIc-9PLM53cW0sBhq5%}MStqOrUT-*&hp?iw0M533|D1zJ#h#atEtMcqelLz(yKPggw<F)x51cRVaxK#LgGw)@O{Kr)J6?BpaxZ<Z=D~>c)J2Z}7vSCn-6edfDV$F=ckK(DXJMptM{b$m5p1>khf8lT--@xbEGRn+S=xWYCycK@D8vy)_2aWI(<1|0jS$7ZtTxp@La3BW#(JYDN)89ATQ41Pq|8f6`6uN}O4VKVd%JGO>)+?c%_;=d#k4i>+_<}T5l}3$0Wt*@)2PD3Sd{<Rc(exUzBNB<Htvs~x17=vgG4yOhN2S#iXX_*$%QZf%)5;2VKKJ(K11UNWv()+&2M0S^Ut6CW&Hxc$f6vMV6DWL9s7TxHpEFgetFB+<jF<Pk1-R$K5R*S$<HKu;q)iWr@Gw~N#o&M=qV$yST&A_$Fq${O#$}S&SfWYf8fg+_akZ3Q5As(xYqGym?dwk99r!+|n&t8iMKh^pYypEJ^KOnPQ*hK=A;Ee&QBLSkYS9q+fSW2MvM*<4;U?>5f%2Jqy5%>lw;7sg7z+4V^7yRv-<K#k61u!yZ;D-D2Xlm=eew|nw!$%MQtDA6rGxB5Jup1gsLWnL3lQ)NhYNG$I*(y^Mb2$8gK0&j?k`dniBi;iWR;l%rzhPXjYc+$LK8<$pDytWThPXQ1NL+`Z(S!^wn5qaHcC%dAj(MMX0($)S?l7@tN+zE6tMOfe5#p`!s)+Js^=G4{<s_S^HMDX$as={?!+*%sNm3ey%t|i(m{bss}Bsb*7^p9iGoMK@Z4Txv<p8V$b1yEff*S~_;EzPOrC_1IOsD#UM@!P0svbRb8Cn+pz`9WQjjuW#1ZpC35Jk^rf(9fA=X%!d@~JPS#Ls?BlhFE4sStB3M26Ou1<i(Hy0$-c?Lxq@q`{)+Q$AYSp;)@rVrZDNlI0ubT>+WyO(#QI$avpf;?aB5+qFRGeq_k>W;l+FhHtT>uy=2=V}-KnhJ*K(FdpkAQ_|(kA!l;<S*>4l$Z59^VemJF&?2GrHZT1Gl#SiLQf5f?fuCK`vHIAy8JyAIylX8LGi&+3v0<iA#(C$X6YVS<~8YWGcvJ&E_~la2!qP?Z|F^uHPu'
'P6K;&mSSFIEMv<m=V1Mm{-b8=_&U#Bhyabk8V`9KmmWzq#-@TT-H%4dVLE0nR+D*R|)+ec>%7NobV9f&a`$m-18hP1ilMt4l#7()v6TbFZb7>l6Rt<-Pc>YgE0za0j){L?CP7Z?tJ$8h5}+`J4k&*x5%bR6VpF~Zd&{RAXORGcASCEubE;8)d?5c=+Y)^4gsUP60=jf?k~JZ5_ZhdznyeS<N#5$mt8p9^Nzqx(-X1xURLq9Tv-DjO&QOS|axg9FUo7~j*LjYZDOb3qDV8o>LceSbXW;6Bcw3!r#94ipz0%uOtvNlenFq>pqH5T%sWpzONu7v?^~{h^!lwag8MoSaho2}~J)tudt1HE$QwYD@UDKYM+sUA)6M3G#EKv5e9*rJkc{Xdj1I4=Af2YaWp@J*Ue}IadSFL3F=hX%v^f&((RMOC#Ko9w#`H0*jow(!z3eyNVmyT2B*tdNBG-3y;0>_yHImFns+OxBSt=FsYIi#FlfZ{9q*Lr@I61#8kl4HNNH;)DCKl$*ObwaBZxa7UsP<^e+&RzH-k6f=;{qM8V|%kph+;Ue$6?$Z|JFQbci7j}MR{{^7W+-)vuP4otAYsT8DA(=`<yDD8FYO`dQNZ2f2CyS|mwlJ+qNiuCLzYVONo$fM=?pUC2{H_%}?kPBev%YA2dxLHi9H*7sM@1E_sPPk|xYh5IMZ|)fKl+Ax^coK#_yvuqFxu#4NYt}3zN*xMD<y38fVly5LHi`tP6Ixp)dsNZ-DyK?q=3H&9CPH3f#uYi2Uibg`r5_O82mT4((ZA06{cVIv+bj9h1kIGnX(Sy+U2+HDa6GxIC9qn44A#P6V8`jV0l=6)QTT(?7ewN3>SiS-!9fR875#pI!n0{rT25{PL$yC47ctIfl6%3f1DiLrXNhj^gYcu8y;Yp%ee)KGqt#{r`8Kf@^us4ExHG*BbYr<~|GQ*EBv~hp<i_i_OLAnDV2^VXG$m5Q5{rr%%w_;#V0xcBoU0klSnOfS_ryJFrYu=aR763*OAgD&WL*<U^{n!1t;({LBiV9EZ7Q^_*XFKtOj~1YxdYZJjfPtgY76E=@L^#rY^c~bGIfvv|K3Dw`K9LLzT(9WPA`Mws!)OSV+WpSXHh%M`+gEw+lm&9)Nep72Z*#9REX?A!_r|Gn{!m;oVlqxm=|Cy=OBSPL@n^Cg;mD*C(AL3f~GeiAlZ1<ER3JLjj*F@W<F{${!?u-{V~(0Dek?YKsVOsR5h7hlvc(A_}>AoR=<=sRrMU;3M0nYD?2?#G00h=4cW|n0xHTsZw9qsa#7{rXt;baeLcQnz3v`Df6N6l5cX+wa^V!aIMDF`kx~b5f$X%H`<A=Anbj|=gd;MuFnk^3y_6XYPhbBz*vC5{-H;V-4|5&#E|pLJ?GT#0k8gv7_!KkhHz#s7ye%wZ0KVA*H1;PU?(LLT!XDcb_JU20#aoC;d%P1QmW-0rS_Fz+7nj3#(K{eihG6xR<TvF0(b_843hu(K4Guqn0kZ3-k8L9DiViPq$7YQLhyXFzzX(7<o-H3FOJLUVXe__!gApf^hnF#396F^BUS?Rbqk_A&s)4_W;g8aqzj54%b89Q~m2oPO9Yal`>y@D{K1_h>8IE)LH_pdr@}1NcMk244zPQyn9!F+G$MLJ^frnZmg;oX>-@Zt`7oy2=m5gsc!S{UAw0#r>j^FlU12r6OnhB)}gx6c!tgD~B|J*5Q{s~_HX^uU;1Tu^d$Q`~Y4tc4iaqld>)db4Uzp*@sVU~%c>lh1+;`NSt-+t7MIH_WQ<kRTzIW)eeS+zSn>8K-74_pNGLCEsriWpvn(qL>^_CHPF+QonX4~A!;9vy)(00D@Y0m7ODd##jqvBYQl0ssI200dcD'
)

_u=json.loads(lzma.decompress(base64.b85decode(UPPERDATA)));ORBITALS=_u['ORBITALS'];ANCHORS=_u['ANCHORS'];WEIGHTS=_u['WEIGHTS'];del _u
def upper_bound():
    _, hi, _, _ = certify(ORBITALS, ANCHORS, WEIGHTS)
    scale=10**6
    high=Fraction(-((-hi.numerator*scale)//hi.denominator),scale)
    assert high <= Fraction(-643652,1000000)
    return high

def torus(L):
    a = np.arange(L * L)
    x, y = np.divmod(a, L)
    return a, x, y, lambda p, q: (p % L) * L + q % L


class Lattice:
    """L x L torus, its eight point operations, and the two-body function W in momentum space
    W(K; k, k') = <c+_{k up} c+_{K-k dn} c_{K-k' dn} c_{k' up}>, one variable per orbit of the symmetries"""

    def __init__(s, L):
        s.L, s.V = L, L * L
        s.a, s.x, s.y, f = torus(L)
        s.f, x, y = f, s.x, s.y
        s.add, s.sub = f(x[:, None] + x, y[:, None] + y), f(x[:, None] - x, y[:, None] - y)
        s.ops = [f(p * x + q * y, r * x + t * y) for p, q, r, t in
                 ((1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0))]
        r = np.min(s.ops, 0)
        s.reps, s.nidx, w = np.unique(r, return_inverse=True, return_counts=True)       # stars of momenta
        s.wt = w.astype(float)
        s.cos = np.cos(2 * np.pi / L * (np.arange(L)))
        s.sin = np.sin(2 * np.pi / L * (np.arange(L)))
        kr = (x[:, None] * x + y[:, None] * y) % L
        s.phase = s.cos[kr] + 1j * s.sin[kr]                   # exp(i k r)

    def orbits(s):
        V, a = s.V, s.a
        code = np.arange(V ** 3)
        K, k, kp = code // (V * V), code // V % V, code % V
        E = lambda p, q, r: (p * V + q) * V + r
        rep = code.copy()
        for g in s.ops:                                      # point group, hermiticity with real coefficients, up <-> down
            for p, q in ((g[k], g[kp]), (g[kp], g[k])):
                rep = np.minimum(rep, np.minimum(E(g[K], p, q), E(g[K], s.sub[g[K], p], s.sub[g[K], q])))
        u, inv, s.cnt = np.unique(rep, return_inverse=True, return_counts=True)
        s.m, s.nn = len(u), len(s.reps)
        s.idx = inv.reshape(V, V, V)
        k, kp = a[:, None], a[None, :]
        s.P = s.idx[s.reps]
        Gd, Gx = [], []
        for K in s.reps:
            q = s.add[k, K]
            Gd.append(s.idx[s.add[q, kp], q, np.broadcast_to(k, (V, V))])
            Gx.append(s.idx[s.add[q, kp], q, np.broadcast_to(s.add[kp, K], (V, V))])
        s.Gd, s.Gx = np.array(Gd), np.array(Gx)
        s.d1 = np.repeat(s.nidx[a][None], s.nn, 0)
        s.d2 = np.array([s.nidx[s.sub[K, a]] for K in s.reps])
        s.dg = np.array([s.nidx[s.add[a, K]] for K in s.reps])

    def blocks(s, W, n, const=1.0):
        """the four families of positive matrices (P, Q, singlet G, triplet G), index: 4 x stars, k, k'"""
        a = s.a
        P = W[s.P]
        Q = P.copy()
        Q[:, a, a] += const - n[s.d1] - n[s.d2]
        S = 2 * W[s.Gd] - W[s.Gx]
        S[:, a, a] += n[s.dg]
        T = -W[s.Gx]
        T[:, a, a] += n[s.dg]
        return np.concatenate([P, Q, S, T])

    def adjoint(s, X, sign=-1.0):
        """sum over the stars of <X, blocks(W, n)> as coefficients of W and n (sign=1: sum of the absolute values)"""
        a = s.a
        P, Q, S, T = X.reshape(4, s.nn, s.V, s.V) * s.wt[:, None, None]
        b = lambda i, v, size: np.bincount(i.ravel(), v.ravel(), size)
        W = b(s.P, P + Q, s.m) + b(s.Gd, 2 * S, s.m) + sign * b(s.Gx, S + T, s.m)
        q, g = Q[:, a, a], (S + T)[:, a, a]
        return np.concatenate([W, sign * (b(s.d1, q, s.nn) + b(s.d2, q, s.nn)) + b(s.dg, g, s.nn)])

    def canon(s, I, J):
        """code of the spin-summed function E_n(i_1..i_n; j_1..j_n) = sum <c+_{i1 s1}..c+_{in sn} c_{jn sn}..c_{j1 s1}>: smallest one
        over the point group, translations, hermitian conjugation and common permutations of the pairs (i, j)"""
        n, V, best = len(I), s.V, None
        for g in s.ops:
            for A, B in ((g[I], g[J]), (g[J], g[I])):
                for c in range(n):
                    col = s.sub[A, A[c]] * V + s.sub[B, A[c]]
                    code = col[c] % V
                    if n > 1:
                        for r in np.sort(np.delete(col, c, 0), 0):
                            code = code * (V * V) + r
                    best = code if best is None else np.minimum(best, code)
        return best


def cycles(p):
    seen, c = set(), 0
    for i in range(len(p)):
        c += i not in seen
        while i not in seen:
            seen.add(i)
            i = p[i]
    return c


def spin_tables():
    """<c+_{1 s1}..c+_{n sn} c_{n tn}..c_{1 t1}> = sum_p a_p E_n(i; j_p) in a state with SU(2) symmetry.  a_p = sgn(p) sum_q W_pq [t_q(k) = s_k],
    W = pseudo-inverse of the Gram matrix 2^cycles, exact rational numbers"""
    out = {}
    for n in (1, 2, 3):
        P = list(itertools.permutations(range(n)))
        mul = lambda p, q: tuple(p[i] for i in q)
        inv = lambda p: tuple(sorted(range(n), key=lambda i: p[i]))
        G = [[2 ** cycles(mul(inv(p), q)) for q in P] for p in P]
        W = [[Fraction(float(v)).limit_denominator(1000) for v in r] for r in np.linalg.pinv(np.array(G, float), rcond=1e-10)]
        R = range(len(P))
        GW = [[sum(G[i][k] * W[k][j] for k in R) for j in R] for i in R]
        assert all(sum(GW[i][k] * G[k][j] for k in R) == G[i][j] for i in R for j in R)          # G W G = G: projection on the invariants
        for sc in itertools.product((0, 1), repeat=n):
            for sa in itertools.product((0, 1), repeat=n):
                d = [all(sa[p[k]] == sc[k] for k in range(n)) for p in P]
                a = [(-1) ** (n - cycles(p)) * sum(W[i][j] for j in R if d[j]) for i, p in enumerate(P)]
                out[sc, sa] = [(list(p), float(v)) for p, v in zip(P, a) if v]
    return out


def contractions(st):
    """normal ordering of a string of (dagger, spin): (sign, contracted pairs, creators, annihilators), by position"""
    out = []

    def rec(seq, sign, pairs):
        for p in range(len(seq) - 1):
            a, b = seq[p], seq[p + 1]
            if not st[a][0] and st[b][0]:
                rec(seq[:p] + [b, a] + seq[p + 2:], -sign, pairs)
                if st[a][1] == st[b][1]:
                    rec(seq[:p] + seq[p + 2:], sign, pairs + [(a, b)])
                return
        out.append((sign, pairs, [q for q in seq if st[q][0]], [q for q in seq if not st[q][0]]))
    rec(list(range(len(st))), 1, [])
    return out


class Linear:
    """sum of coefficient * expectation value for many rows; terms are (row, coefficient, code, number of pairs)"""
    tables = spin_tables()

    def __init__(s, lat):
        s.lat, s.t = lat, []

    def string(s, row, coef, st, sites):
        for sign, pairs, cr, an in contractions(st):
            n = len(cr)
            if n != len(an) or sum(st[q][1] for q in cr) != sum(st[q][1] for q in an):
                continue
            ok = np.ones(sites.shape[1], bool)
            for a, b in pairs:
                ok &= sites[a] == sites[b]
            for grp in (cr, an):                             # Pauli principle
                for a, b in itertools.combinations(grp, 2):
                    if st[a][1] == st[b][1]:
                        ok &= sites[a] != sites[b]
            g = np.flatnonzero(ok)
            c = np.broadcast_to(coef, ok.shape)[g] * float(sign)
            if len(g) and n == 0:
                s.t.append((row[g], c, np.zeros(len(g), int), 0))
            elif len(g):
                I, J = sites[cr][:, g], sites[an[::-1]][:, g]
                for p, v in s.tables[tuple(st[q][1] for q in cr), tuple(st[q][1] for q in an[::-1])]:
                    s.t.append((row[g], c * v, s.lat.canon(I, J[p]), n))


def moment(lat, ops, anti):
    """rows (mu <= nu, R): B(R) = <O+_mu(0) O_nu(R)>, or <O_nu(R) O+_mu(0)> if anti; ops = lists of (coefficient, [(dagger, site, spin), ...]).
    The matrices sum_R exp(i K R) B(R) are Hermitian; all expectation values are real"""
    V, no, acc, kinds = lat.V, len(ops), Linear(lat), {}
    for mu, o in enumerate(ops):
        for c, t in o:
            kinds.setdefault(tuple((d, z) for d, _, z in t), []).append((mu, c, [q for _, q, _ in t]))
    tri = np.zeros((no, no), int)
    tri[np.triu_indices(no)] = np.arange(no * (no + 1) // 2)
    kinds = [(k, np.array([q[0] for q in v]), np.array([q[1] for q in v]), np.array([q[2] for q in v])) for k, v in kinds.items()]
    for (k1, m1, c1, q1), (k2, m2, c2, q2) in itertools.product(kinds, kinds):
        i, j = (np.repeat(q, V) for q in np.nonzero(m1[:, None] <= m2))
        R = np.tile(lat.a, len(i) // V)
        A, B = q1[i].T[::-1], lat.add[q2[j].T, R]
        ka, kb = [(1 - d, z) for d, z in k1[::-1]], list(k2)
        row, co = tri[m1[i], m2[j]] * V + R, c1[i] * c2[j]
        if anti:
            acc.string(row, co, kb + ka, np.concatenate([B, A]))
        else:
            acc.string(row, co, ka + kb, np.concatenate([A, B]))
    return acc


def local_operators(lat, extra):
    """c_0 and sum_s c+_{a s} c_{b s} c_{0 up} (total spin 1/2), c+_{a dn} c_{b up} c_{0 up} (spin 3/2); the pairs (a, b): all bonds with the
    site 0 and the pairs in extra (a set that is closed under the point group)"""
    f = lat.f
    nb = [f(1, 0), f(-1, 0), f(0, 1), f(0, -1)]
    prs = [(0, 0)] + [p for d in nb for p in ((d, d), (0, d), (d, 0))] + [(f(*a), f(*b)) for a, b in extra]
    half, three, tri = [[(1.0, [(0, 0, 1)])]], [], []
    for a, b in prs:
        half.append([(1.0, [(1, a, z), (0, b, z), (0, 0, 1)]) for z in (1, 0)])
        if b and (a, b) not in tri and (lat.sub[a, b], lat.sub[0, b]) not in tri:         # (a, b) at 0 = - (a - b, -b) at b
            tri.append((a, b))
            three.append([(1.0, [(1, a, 0), (0, b, 1), (0, 0, 1)])])
    return nb, half, three, prs, tri


def commutator(lat, st, nb, U):
    """[H, c.. c] for a string of operators"""
    out = []
    n = lambda a, z: [(1, a, z), (0, a, z)]
    for q, (dg, a, z) in enumerate(st):
        l, r = st[:q], st[q + 1:]
        out += [(-1.0 if dg else 1.0, l + [(dg, int(lat.add[a, b]), z)] + r) for b in nb]
        out.append((U, l + [(1, a, z)] + n(a, 1 - z) + r) if dg else (-U, l + n(a, 1 - z) + [(0, a, z)] + r))
    return out


def merge(const, r, v, c):
    """identical rows (images under the point group) are stored once: constants, row, variable and coefficient of the terms, map row -> stored row"""
    cnt = np.bincount(r, minlength=len(const))
    st, rows, C, T, k = np.cumsum(cnt) - cnt, np.zeros(len(const), int), [], [], 0
    for z in np.unique(cnt):
        g = np.flatnonzero(cnt == z)
        t = st[g][:, None] + np.arange(z)
        u, inv = np.unique(np.concatenate([const[g][:, None], v[t], c[t]], 1), axis=0, return_inverse=True)
        rows[g] = k + inv.ravel()
        C.append(u[:, 0]), T.append((np.repeat(k + np.arange(len(u)), z), u[:, 1:z + 1].astype(int).ravel(), u[:, z + 1:].ravel()))
        k += len(u)
    return (np.concatenate(C),) + tuple(np.concatenate(q) for q in zip(*T)) + (rows,)


class Relaxation:
    """min c.v subject to the linear equalities E v = f and to the positivity of all blocks; v = (W, n, z) with z = the one-, two- and
    three-body functions near a site.  Every eigenstate averaged over the symmetries gives a feasible v."""

    def __init__(s, L, U, N, extra=()):
        lat = s.lat = Lattice(L)
        lat.orbits()
        V, m, nn = lat.V, lat.m, lat.nn
        s.mx, s.N = m + nn, N
        mx = s.mx
        nb, half, three, s.prs, s.tri = local_operators(lat, extra)
        s.norms = [1.0 + 4.0 * (len(half) - 1), 1.0 * len(three)]                  # sums of |O|^2
        acc = [moment(lat, half, 0), moment(lat, half, 1), moment(lat, three, 0), moment(lat, three, 1)]
        s.no = [len(half)] * 2 + [len(three)] * 2
        # equations of motion <[H, c+_0 c+_i c_j c_k]> = 0
        eom, S = Linear(lat), [0] + nb
        rows = [commutator(lat, [(1, 0, 1), (1, i, 0), (0, j, 0), (0, k, 1)], nb, U) for i, j, k in itertools.product(S, S, S)]
        neom = len(rows)
        for q in zip(*rows):                                 # the same term of all rows
            eom.string(np.arange(neom), q[0][0], [(d, z) for d, _, z in q[0][1]], np.array([[o[1] for o in st] for _, st in q]).T)
        terms = [t for a in acc + [eom] for t in a.t]
        s.codes, off = {}, 0
        for n in (1, 2, 3):
            u = np.unique(np.concatenate([t[2] for t in terms if t[3] == n]))
            s.codes[n] = (u, off)
            off += len(u)
        s.nz, n12 = off, s.codes[3][1]
        index = lambda n, c: s.codes[n][1] + np.searchsorted(s.codes[n][0], c)
        s.B = []
        for no, a in zip(s.no, acc):
            nt = no * (no + 1) // 2
            const, r, c, v = np.zeros(nt * V), [], [], []
            for row, co, code, n in a.t:
                if n:
                    r.append(row), c.append(co), v.append(index(n, code))
                else:
                    np.add.at(const, row, co)
            r, c, v = map(np.concatenate, (r, c, v))
            uq, inv = np.unique(r * off + v, return_inverse=True)
            s.B.append((nt,) + merge(const, uq // off, uq % off, np.bincount(inv, c)))
        s.tr = [np.triu_indices(no) for no in s.no]
        s.mult = [np.where(i == j, 1.0, 2.0) for i, j in s.tr]
        # equalities E v = f: dense rows for the part on (W, n), used by the first nx rows only, and (row, z variable, value) for the rest
        Ex, tr, tv, tc, f = [], [], [], [], []

        def add(x=None, z=(), c=(), rhs=0.0):
            if x is not None:
                Ex.append(x)
            tr.append(np.full(len(z), len(f))), tv.append(np.array(z, int)), tc.append(np.array(c, float)), f.append(rhs)
        for j, k in enumerate(lat.reps):                     # sum_k2 (uu + ud) = (N - 1) n
            x = np.bincount(lat.idx[lat.add[k], k, k], np.full(V, 2.0), mx) + np.bincount(lat.idx[lat.add[k], k, lat.a], np.full(V, -1.0), mx)
            x[m + j] = -(N - 1)
            add(x)
        add(np.concatenate([np.zeros(m), 2 * lat.wt]), rhs=float(N))
        ph, a = lat.phase, lat.a
        K, k, kp = (q.ravel() for q in np.meshgrid(a, a, a, indexing="ij"))
        Kk, Kp, ix = lat.sub[K, k], lat.sub[K, kp], lat.idx.ravel()
        for i, c in enumerate(s.codes[1][0]):                # E_1(0; r) = 2/V sum_k cos(kr) n_k
            x = np.zeros(mx)
            x[m:] = np.bincount(lat.nidx, 2.0 / V * ph[:, c].real, nn)
            add(x, [i], [-1])
        for i, c in enumerate(s.codes[2][0]):                # E_2(0 i; j l) = 2 (uu + ud) from W
            j1, i2, j2 = c // (V * V), c % (V * V) // V, c % V
            q = ph[Kk, i2].conj() * (2 * ph[Kp, j2] * ph[kp, j1] - ph[Kp, j1] * ph[kp, j2])
            x = np.zeros(mx)
            x[:m] = np.bincount(ix, 2.0 / V ** 2 * q.real, m)
            add(x, [s.codes[2][1] + i], [-1])
        s.nx = len(f)
        u = s.codes[3][0]                                    # sum over the permutations of E_3(i; j_p) = 0 (three spins 1/2, Pauli)
        r1, r2 = u // (V * V) % (V * V), u % (V * V)
        I, J = np.array([0 * u, r1 // V, r2 // V]), np.array([u // V ** 4, r1 % V, r2 % V])
        perms = np.array([lat.canon(I, J[list(p)]) for p in itertools.permutations(range(3))])
        good = np.isin(perms, u).all(0)
        ix = np.sort(index(3, perms[:, good]), 0).T          # disjoint classes of functions; class k: sum_j cc_j z_j = 0
        g = np.unique(ix[:, 0], return_index=True)[1]
        ix = ix[g]
        s.cls = np.full(off, -1)
        s.cls[ix] = np.arange(len(ix))[:, None]
        s.cc = np.bincount(ix.ravel(), minlength=off).astype(float)
        s.ncls = len(ix)
        assert (np.sort(s.cls[ix], 1) == np.arange(len(ix))[:, None]).all() and (np.bincount(s.cls[s.cls >= 0], s.cc[s.cls >= 0]) == 6).all()
        Z, rhs = np.zeros((neom, off)), np.zeros(neom)
        for row, c, code, n in eom.t:
            if n:
                np.add.at(Z, (row, index(n, code)), c)
            else:
                np.add.at(rhs, row, -c)
        for z, r in zip(Z, rhs):
            g = np.flatnonzero(z)
            add(None, g, z[g], r)
        s.Ex, s.f = np.array(Ex), np.array(f)
        s.Ez = tuple(np.concatenate(q) for q in (tr, tv, tc))
        s.link = slice(nn + 1, s.nx)
        eps = -2 * (lat.cos[lat.x] + lat.cos[lat.y])
        s.c = np.concatenate([U / V ** 2 * lat.cnt, np.bincount(lat.nidx, 2 * eps / V)])           # energy per site
        s.phi = ph[lat.reps]                                 # phi[K, R]

    # ---- local blocks
    def local(s, z, const=1.0):
        out = []
        for (nt, c0, r, v, co, rows), (i, j), no in zip(s.B, s.tr, s.no):
            T = (const * c0 + np.bincount(r, co * z[v], len(c0)))[rows].reshape(nt, s.lat.V)
            X = np.zeros((s.lat.nn, no, no), complex)
            Y = (T @ s.phi.real.T).T + 1j * (T @ s.phi.imag.T).T
            X[:, j, i], X[:, i, j] = Y.conj(), Y
            out.append(X)
        return out

    def local_adjoint(s, F, absolute=False):
        """coefficients of z in sum_K <F_K, B_K> (or a bound for the sum of the absolute values of all terms)"""
        g = np.zeros(s.nz)
        for (nt, c0, r, v, co, rows), (i, j), q, X in zip(s.B, s.tr, s.mult, F):
            Y = X[:, i, j] * s.lat.wt[:, None] * q
            if absolute:
                g += np.bincount(v, np.abs(co) * np.bincount(rows, np.repeat(np.abs(Y).sum(0), s.lat.V))[r], s.nz)
            else:
                g += np.bincount(v, co * np.bincount(rows, (Y.real.T @ s.phi.real + Y.imag.T @ s.phi.imag).ravel())[r], s.nz)
        return g


# ---------------------------------------------------------------- lower bound: approximate solution (nothing here has to be rigorous)
class Solver:
    """alternating direction method for the relaxation; the scaled multipliers of the blocks give the dual certificate"""

    def __init__(s, R, gam=1.0):
        s.R, s.gam, lat = R, gam, R.lat
        m, nn, V, wt, mx, nz = lat.m, lat.nn, lat.V, lat.wt, R.mx, R.nz
        s.ne, s.nx = len(R.f), R.nx
        s.r, s.v, s.c = R.Ez
        nrm = np.bincount(s.r, s.c ** 2, s.ne)
        nrm[:s.nx] += (R.Ex ** 2).sum(1)
        s.scale = np.where(nrm > 1e-20, 1 / np.sqrt(np.maximum(nrm, 1e-20)), 0)
        s.c, s.f, s.Ex = s.c * s.scale[s.r], R.f * s.scale, R.Ex * s.scale[:s.nx, None]
        # normal equations of the momentum-space blocks: 2 x 2 (direct, exchange) plus the coupling to n
        w2 = np.repeat(wt, V * V)
        gd, gx = lat.Gd.ravel(), lat.Gx.ravel()
        cnt = lambda i: np.bincount(i, w2, m)
        s.part = np.zeros(m, int)
        s.part[gd] = gx
        same = s.part == np.arange(m)
        dg, of = 2 * cnt(lat.P.ravel()) + 4 * cnt(gd) + 2 * cnt(gx), -2 * (cnt(gd) + cnt(gx))
        dg, of = np.where(same, dg + of, dg), np.where(same, 0, of)
        det = dg * dg[s.part] - of * of
        s.h1, s.h2 = np.where(same, 1 / dg, dg[s.part] / det), np.where(same, 0, -of / det)
        s.C = lat.blocks(np.zeros(m), np.zeros(nn))
        normal = lambda v: lat.adjoint(lat.blocks(v[:m], v[m:], 0.0))
        Cn = np.array([normal(e) for e in np.eye(nn, mx, m)])
        s.HWn, Hnn = Cn[:, :m], Cn[:, m:]
        s.RWn = np.array([s.hw(q) for q in s.HWn])
        s.Sn = np.linalg.inv(Hnn - s.HWn @ s.RWn.T)
        s.local_inverse()
        s.Rx = np.array([s.hx(e) for e in s.Ex])
        S = np.zeros((s.ne, s.ne))
        S[:s.nx, :s.nx] = s.Ex @ s.Rx.T
        for k in range(0, s.ne, 256):                        # E H^-1 E^T
            g = (s.r >= k) & (s.r < k + 256)
            D = np.zeros((nz, min(256, s.ne - k)))
            D[s.v[g], s.r[g] - k] = s.c[g]
            D = s.hz(D)
            for q in range(D.shape[1]):
                S[k + q] += np.bincount(s.r, s.c * D[s.v, q], s.ne)
        s.Si = np.linalg.inv((S + S.T) / 2 + 1e-9 * np.eye(s.ne))
        s.q4 = np.tile(wt, 4)[:, None, None]
        s.bases()
        s.local_bases()
        s.LC = s.reduce(R.local(np.zeros(nz)))

    def local_inverse(s):
        """the normal equations of the local blocks fall into small groups of variables: inverse group by group"""
        R, V, nz = s.R, s.R.lat.V, s.R.nz
        A, B, C = [], [], []
        for (nt, c0, r, v, co, rows), mult in zip(R.B, R.mult):
            ct = np.bincount(r, minlength=len(c0))
            co = co * np.sqrt(np.bincount(rows, np.repeat(mult, V)))[r]
            st = np.concatenate([[0], np.cumsum(ct)])
            for p in range(ct.max()):
                for q in range(ct.max()):
                    g = np.flatnonzero((ct > p) & (ct > q))
                    A.append(v[st[g] + p]), B.append(v[st[g] + q]), C.append(s.gam * V * co[st[g] + p] * co[st[g] + q])
        A, B, C = map(np.concatenate, (A, B, C))
        lab = np.arange(nz)
        k = R.cls >= 0
        while True:
            new = lab.copy()
            np.minimum.at(new, A, lab[B])
            low = np.full(R.ncls, nz)
            np.minimum.at(low, R.cls[k], new[k])             # a class stays in one group
            new[k] = low[R.cls[k]]
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        order = np.argsort(lab, kind="stable")
        _, first, cnt = np.unique(lab[order], return_index=True, return_counts=True)
        pos, grp, s.hgroups = np.zeros(nz, int), np.zeros(nz, int), []
        for z in np.unique(cnt):
            ix = order[first[cnt == z][:, None] + np.arange(z)]
            pos[ix], grp[:] = np.arange(z), -1
            grp[ix] = np.arange(len(ix))[:, None]
            g = grp[A] >= 0
            H = np.bincount((grp[A[g]] * z + pos[A[g]]) * z + pos[B[g]], C[g], len(ix) * z * z).reshape(-1, z, z)
            h = np.linalg.inv(H + 1e-5 * np.eye(z))
            for k in range(z):                               # minimum on the subspace sum_class cc z = 0, class by class
                c = np.where(R.cls[ix] == R.cls[ix[:, k]][:, None], R.cc[ix], 0) * (R.cls[ix[:, k]] >= 0)[:, None]
                c[(np.where(c > 0, np.arange(z), z).min(1) != k)] = 0
                hc = (h @ c[:, :, None])[:, :, 0]
                d = (c * hc).sum(1)
                h = h - hc[:, :, None] * hc[:, None, :] / np.where(d > 0, d, 1)[:, None, None]
            s.hgroups.append((ix, h))

    def hz(s, b):
        out = np.empty_like(b)
        for ix, h in s.hgroups:
            out[ix] = h @ b[ix] if b.ndim == 2 else (h @ b[ix][:, :, None])[:, :, 0]
        return out

    def rows(s, x, z):
        """E v"""
        y = np.bincount(s.r, s.c * z[s.v], s.ne)
        y[:s.nx] += s.Ex @ x
        return y

    def step(s, mu):
        """H^-1 E^T mu"""
        return mu[:s.nx] @ s.Rx, s.hz(np.bincount(s.v, s.c * mu[s.r], s.R.nz))

    def hw(s, b):
        return s.h1 * b + s.h2 * b[s.part]

    def hx(s, b):
        m = s.R.lat.m
        t = s.hw(b[:m])
        n = s.Sn @ (b[m:] - s.HWn @ t)
        return np.concatenate([t - n @ s.RWn, n])

    def bases(s):
        """symmetry-adapted bases of the 64 x 64 blocks (exchange of the pair, reflections that keep K)"""
        lat, a = s.R.lat, s.R.lat.a
        groups = {}
        for iK, K in enumerate(lat.reps):
            for ty in range(4):
                gens = [lat.sub[K, a]] if ty < 2 else []
                for g in lat.ops[1:]:
                    if g[K] == K and (g[g] == a).all() and all((g[h] == h[g]).all() for h in gens):
                        gens.append(g)
                grp, keep = [a], []
                for g in gens:
                    if not any((g == h).all() for h in grp):
                        grp, keep = grp + [g[h] for h in grp], keep + [g]
                for ch in itertools.product((1, -1), repeat=len(keep)):
                    X = np.eye(lat.V)
                    for g, c in zip(keep, ch):
                        X = X + c * X[g]
                    col, seen = [], set()
                    for t in X.T:
                        q = np.flatnonzero(t)
                        if len(q) and q[0] not in seen:
                            seen |= set(q.tolist())
                            col.append(t / np.sqrt(t @ t))
                    if col:
                        groups.setdefault(len(col), []).append((ty * lat.nn + iK, np.array(col).T))
        s.groups = [(np.array([q[0] for q in g]), np.array([q[1] for q in g])) for g in groups.values()]

    def local_bases(s):
        """unitary U with U* F U real and block diagonal for the local blocks: reflections that keep K, and inversion with complex conjugation"""
        lat, R = s.R.lat, s.R
        inv = lat.sub[0]
        s.lgroups = {}
        for fam, lst in ((0, [None] + R.prs), (2, R.tri)):
            no, pos = len(lst), {q: i for i, q in enumerate(lst)}
            for iK, K in enumerate(lat.reps):
                def rep(g, ph):
                    D = np.zeros((no, no), complex)
                    for i, q in enumerate(lst):
                        t = q and (int(g[q[0]]), int(g[q[1]]))
                        if t in pos:
                            D[pos[t], i] = 1
                        else:
                            D[pos[int(lat.sub[t[0], t[1]]), int(lat.sub[0, t[1]])], i] = -ph[t[1]].conj()
                    return D
                keep, seen = [], [lat.a]
                for g in lat.ops[1:]:
                    if g[K] == K and (g[g] == lat.a).all() and all((g[h] == h[g]).all() for h in seen) and not any((g == h).all() for h in seen):
                        keep.append(rep(g, lat.phase[K]))
                        seen += [g[h] for h in seen]
                D = rep(inv, lat.phase[K].conj()).conj().T
                for ch in itertools.product((1, -1), repeat=len(keep)):
                    Q = np.eye(no, dtype=complex)
                    for g, c in zip(keep, ch):
                        Q = (Q + c * g @ Q) / 2
                    T = D @ Q.conj()
                    C = np.concatenate([Q + T, 1j * (Q - T)], 1)
                    w, u = np.linalg.eigh((C.conj().T @ C).real)
                    k = w > 1e-9
                    if k.any():
                        U = C @ (u[:, k] / np.sqrt(w[k]))
                        s.lgroups.setdefault((fam, U.shape[1]), []).append((iK, U))
        s.lgroups = [(fam + d, np.array([q[0] for q in g]), np.array([q[1] for q in g])) for (fam, _), g in s.lgroups.items() for d in (0, 1)]
        s.lw = [lat.wt[ids][:, None, None] for _, ids, _ in s.lgroups]

    def reduce(s, F):
        return [(np.swapaxes(U.conj(), 1, 2) @ (F[fam][ids] @ U)).real for fam, ids, U in s.lgroups]

    def expand(s, B):
        F = [np.zeros((s.R.lat.nn, no, no), complex) for no in s.R.no]
        for (fam, ids, U), b in zip(s.lgroups, B):
            for k, q in zip(ids, (U @ b) @ np.swapaxes(U.conj(), 1, 2)):
                F[fam][k] += q
        return F

    @staticmethod
    def positive(h, low=0.0):
        w, e = np.linalg.eigh((h + np.swapaxes(h, 1, 2)) / 2)
        return (e * np.maximum(w, low)[:, None, :]) @ np.swapaxes(e, 1, 2)

    def positive_big(s, H, low=0.0):
        out = np.zeros_like(H)
        for ids, u in s.groups:
            for k, q in zip(ids, u @ s.positive(np.swapaxes(u, 1, 2) @ H[ids] @ u, low) @ np.swapaxes(u, 1, 2)):
                out[k] += q
        return out

    def run(s, iterations, rho=0.01, log=None):
        R, lat, m, mx = s.R, s.R.lat, s.R.lat.m, s.R.mx
        Z, Y, FZ, FY = 0 * s.C, 0 * s.C, [0 * q for q in s.LC], [0 * q for q in s.LC]
        for it in range(1, iterations + 1):
            tx = s.hx(lat.adjoint(Z - Y - s.C) - R.c / rho)
            tz = s.hz(s.gam * R.local_adjoint(s.expand([z - y - c for z, y, c in zip(FZ, FY, s.LC)])))
            dx, dz = s.step(s.Si @ (s.rows(tx, tz) - s.f))
            x, z = tx - dx, tz - dz
            B = lat.blocks(x[:m], x[m:])
            H = 1.6 * B - .6 * Z + Y
            Zn = s.positive_big(H)
            du, pr = (s.q4 * (Zn - Z) ** 2).sum(), (s.q4 * (B - Zn) ** 2).sum()
            Z, Y = Zn, H - Zn
            for i, F in enumerate(s.reduce(R.local(z))):
                H = 1.6 * F - .6 * FZ[i] + FY[i]
                Fn = s.positive(H)
                du, pr = du + s.gam * (s.lw[i] * (Fn - FZ[i]) ** 2).sum(), pr + s.gam * (s.lw[i] * (F - Fn) ** 2).sum()
                FZ[i], FY[i] = Fn, H - Fn
            if it % 25 == 0 and it <= 1300:                  # balance the primal and the dual residual, then smaller steps
                pr, du = rho * math.sqrt(pr), rho * math.sqrt(du)
                f = 1.4 if pr > 4 * du else 1 / 1.4 if du > 4 * pr else 1
                if it > 700:
                    f = 1 / 1.4 if it % 100 == 0 else 1
                rho, Y, FY = rho * f, Y / f, [y / f for y in FY]
            if log and it % 500 == 0:
                log("iteration %d: energy per site %.6f (approximate)" % (it, R.c @ x))
        return -rho * Y, [-rho * s.gam * y for y in FY]

    def certificate(s, X, F, stops=(3, 6, 10, 15, 22)):
        """moves the multipliers onto the dual equations and back into the cone a few times; yields candidates on the dual equations"""
        R, lat, m = s.R, s.R.lat, s.R.lat.m
        herm = lambda q: (q + np.swapaxes(q.conj(), 1, 2)) / 2
        for k in range(max(stops) + 1):
            tx, tz = s.hx(R.c - lat.adjoint(X)), -s.hz(R.local_adjoint(s.expand(F)))
            mu = -s.Si @ s.rows(tx, tz)
            dx, dz = s.step(mu)
            x, z = tx + dx, tz + dz
            X = X + lat.blocks(x[:m], x[m:], 0.0)
            F = [p + s.gam * q for p, q in zip(F, s.reduce(R.local(z, 0.0)))]
            if k in stops:
                yield herm(X), [herm(q) for q in s.expand(F)], mu * s.scale
            X, F = s.positive_big(X, 1e-8), [s.positive(q, 1e-8) for q in F]


# ---------------------------------------------------------------- lower bound: rigorous evaluation of the certificate
def negative_part(X):
    """delta with X >= -delta for a stack of Hermitian float matrices: X - u diag(w) u* is small and u diag(w) u* >= 0 for any u, w >= 0"""
    w, u = np.linalg.eigh(X)
    w = np.maximum(w, 0)
    uh = np.swapaxes(u.conj(), 1, 2)
    D = X - (u * w[:, None, :]) @ uh
    au = np.abs(u)
    E = (au * w[:, None, :]) @ np.swapaxes(au, 1, 2) + np.abs(X)
    norm = lambda q: np.sqrt((np.abs(q) ** 2).sum((1, 2)))
    return (norm(D) + 4 * G1 * norm(E)) * (1 + 1e-9)


def certified_lower(R, X, F, mu, log=None):
    """c.v = <X, B(v)> + <F, B'(v)> - <X, C> - <F, C'> - mu.f + r.v for every feasible v, with r = c - B*(X) - B'*(F) + mu.E"""
    lat, G = R.lat, 4 * G2
    m, nn, V, wt = lat.m, lat.nn, lat.V, lat.wt
    n2 = R.N / 2
    C, LC = lat.blocks(np.zeros(m), np.zeros(nn)), R.local(np.zeros(R.nz))
    q4 = np.tile(wt, 4)
    main = -(q4[:, None, None] * X * C).sum() - mu @ R.f
    size = (q4[:, None, None] * np.abs(X * C)).sum() + np.abs(mu) @ np.abs(R.f)
    for f, c, b, (i, j), q in zip(F, LC, R.B, R.tr, R.mult):
        main -= (wt[:, None, None] * (f * c.conj()).real).sum()
        size += (wt[:, None] * np.abs(f[:, i, j]) * q * np.abs(b[1][b[5]]).reshape(-1, V).sum(1)).sum()          # sum over R of |constants|
    # positivity: <X, B> >= -delta tr B ; traces: sum n n', sum (1-n)(1-n'), sum over both spins of n, sum of n
    tr = np.repeat([n2, V - n2, 2 * n2, n2], nn)
    loss = (q4 * tr * negative_part(X)).sum()
    for f, o in zip(F, (R.norms[0], R.norms[0], R.norms[1], R.norms[1])):
        loss += negative_part(f).max() * V * o               # sum over all K of tr B'_K = V sum_mu <O+_mu O_mu>
    # residual, with |W| <= 1, n <= 1, |E_n| <= 2^n
    amu = np.abs(mu)
    rx = R.c - lat.adjoint(X) + mu[:R.nx] @ R.Ex
    ex = np.abs(R.c) + lat.adjoint(np.abs(X), 1.0) + amu[:R.nx] @ np.abs(R.Ex)
    r, v, c = R.Ez
    rz = np.bincount(v, mu[r] * c, R.nz) - R.local_adjoint(F)
    ez = np.bincount(v, amu[r] * np.abs(c), R.nz) + R.local_adjoint(F, True)
    k = R.cls >= 0                                           # any multiple of the relation sum_class cc z = 0 may be added
    nu = np.bincount(R.cls[k], R.cc[k] * rz[k], R.ncls) / np.bincount(R.cls[k], R.cc[k] ** 2, R.ncls)
    rz[k] -= R.cc[k] * nu[R.cls[k]]
    ez[k] += 2 * R.cc[k] * np.abs(nu[R.cls[k]])
    bz = np.concatenate([np.full(len(R.codes[n][0]), 2.0 ** n) for n in (1, 2, 3)])
    res = (np.abs(rx) + G * ex).sum() + bz @ (np.abs(rz) + G * ez)
    err = G * size + G * amu[R.link].sum() * 16 * V + 1e-12   # rounding of the constants; of the link rows; of cos k in the energy
    if log:
        log("dual value %.8f, loss from positivity %.1e, residual %.1e, rounding %.1e" % (main, loss, res, err))
    return main - (loss + res + err) * (1 + 1e-9)


def lower(L, U, N, extra, iterations, log=None):
    R = Relaxation(L, U, N, extra)
    if log:
        log("lower bound: %d + %d variables, %d equalities, local blocks %s" % (R.mx, R.nz, len(R.f), R.no))
    S = Solver(R)
    return max(certified_lower(R, X, F, mu, log) for X, F, mu in S.certificate(*S.run(iterations, 0.03, log)))



import numpy as np, math, time, json, resource
from fractions import Fraction as F
from pathlib import Path
Q=1<<44;Z=1<<50;GQ=1<<38;DGRAM=GQ*GQ

def phase_data(L):
 if L==4:
  ca=[1,0,-1,0];cb=[0]*4;sa=[0,1,0,-1];sb=[0]*4;P=1;r=0
 elif L==6:
  ca=[2,1,-1,-2,-1,1];cb=[0]*6;sa=[0]*6;sb=[0,1,1,0,-1,-1];P=2;r=math.isqrt(3*Z*Z);assert r*r<=3*Z*Z<(r+1)**2
 elif L==8:
  ca=[1,0,0,0,-1,0,0,0];cb=[0,1,0,-1,0,-1,0,1];sa=[0,0,1,0,0,0,-1,0];sb=[0,1,0,1,0,-1,0,-1];P=1;r=math.isqrt(Z*Z//2);assert 2*r*r<=Z*Z<2*(r+1)**2
 else:raise ValueError(L)
 return (*map(lambda x:np.array(x,dtype=np.int64),(ca,cb,sa,sb)),P,r)

def operator_extra(L,variant='ext12'):
 variant=variant.removesuffix('_ph')
 radius=2 if L==4 else 5
 far=[(x,y) for x in range(-2,3) for y in range(-2,3) if 2<=x*x+y*y<=radius]
 extra=[p for d in far for p in ((d,d),((0,0),d),(d,(0,0)))]
 nb=[(1,0),(-1,0),(0,1),(0,-1)]
 if variant in ('ext12','ext28','ext36'):extra += [(a,b) for a,b in orig.itertools.permutations(nb,2)]
 if variant in ('ext28','ext36'):
  diag=[(x,y) for x in (-1,1) for y in (-1,1)]
  bonds=[(a,b) for a in nb for b in diag if abs(a[0]-b[0])+abs(a[1]-b[1])==1]
  extra += bonds+[(b,a) for a,b in bonds]
 if variant=='ext36':
  axial=[(a,(2*a[0],2*a[1])) for a in nb]
  extra+=axial+[(b,a) for a,b in axial]
 assert len(extra)==len(set(extra))
 return extra

def maxabs(a):return int(np.max(np.abs(a),initial=0))
def as_int(a):
 a=np.asarray(a);assert np.all(np.isfinite(a)) and np.all(a==np.rint(a)) and maxabs(a)<2**53
 return a.astype(np.int64)
def quant(a):return as_int(np.rint(a*Q))
def mul_checked(a,b):
 assert maxabs(a)*maxabs(b)<2**63
 return a*b
def bin_int(idx,val,n):
 i=np.ravel(idx);v=np.ravel(val);assert len(i)==len(v) and np.min(i,initial=0)>=0 and np.max(i,initial=0)<n
 count=np.bincount(i,minlength=n);assert maxabs(v)*maxabs(count)<2**63
 out=np.zeros(n,dtype=np.int64);np.add.at(out,i,v);return out
def mat_int(a,b):
 assert a.shape[-1]==b.shape[-2] and maxabs(a)*maxabs(b)*a.shape[-1]<2**63
 return a@b
def dot_py(a,b):return sum(int(x)*int(y) for x,y in zip(np.ravel(a),np.ravel(b)))
def sum_py(a):return sum(map(int,np.ravel(a)))
def to_obj(a):return a.astype(object)

def exact_relaxation(L,U,N,variant):
 # Multiply every spin-function coefficient by their common exact denominator 24.
 # Original spin_tables checked the rational G W G identity. Recover its small rational values exactly.
 tab={}
 for n in (1,2,3):
  P=list(orig.itertools.permutations(range(n)));mul=lambda p,q:tuple(p[i] for i in q);inv=lambda p:tuple(sorted(range(n),key=lambda i:p[i]))
  G=[[2**orig.cycles(mul(inv(p),q)) for q in P] for p in P];W=[[F(float(v)).limit_denominator(1000) for v in row] for row in np.linalg.pinv(np.array(G,float),rcond=1e-10)];Rng=range(len(P))
  GW=[[sum(G[i][k]*W[k][j] for k in Rng) for j in Rng] for i in Rng]
  assert all(sum(GW[i][k]*G[k][j] for k in Rng)==G[i][j] for i in Rng for j in Rng)
  for sc in orig.itertools.product((0,1),repeat=n):
   for sa in orig.itertools.product((0,1),repeat=n):
    d=[all(sa[p[k]]==sc[k] for k in range(n)) for p in P];coef=[(-1)**(n-orig.cycles(p))*sum(W[i][j] for j in Rng if d[j])*24 for i,p in enumerate(P)]
    assert all(v.denominator==1 for v in coef);tab[sc,sa]=[(list(p),int(v)) for p,v in zip(P,coef) if v]
    assert tab[sc,sa]==[(p,int(F(v).limit_denominator(24)*24)) for p,v in orig.Linear.tables[sc,sa]]
 orig.Linear.tables=tab
 string=orig.Linear.string
 def scaled_string(self,row,coef,st,sites):
  j=len(self.t);string(self,row,coef,st,sites)
  for k in range(j,len(self.t)):
   r,c,code,n=self.t[k];c=as_int(c)*(24 if n==0 else 1);self.t[k]=(r,c,code,n)
   assert maxabs(c)*len(c)<2**50
 orig.Linear.string=scaled_string
 # local operators' coefficients and U are integers. Every float bincount/add-at in constructor
 # combines only integer-scaled coeffs. Bound total absolute terms for each operator family.
 oldmoment=orig.moment
 def checked_moment(*a,**kw):
  out=oldmoment(*a,**kw)
  assert sum(maxabs(t[1])*len(t[1]) for t in out.t)<2**53
  return out
 orig.moment=checked_moment
 extra=operator_extra(L,variant)
 R=orig.Relaxation(L,float(U),N,extra)
 if variant.endswith('_ph'):
  import phsym;R=phsym.extend(R)
 # Constructor's equation-of-motion integer sums are also exact (<125 rows * 4 operators * 5 terms * max spin coefficient).
 for b in R.B:as_int(b[1]);as_int(b[4])
 as_int(R.Ez[2]);as_int(R.f)
 return R

def project_psd_bound(xr,xi):
 # Explicit dyadic Gram factor, chosen numerically but checked by exact residual.
 a=(xr.astype(float)+1j*xi.astype(float))/Q
 if not np.any(xi):a=a.real
 assert np.array_equal(xr,xr.T) and np.array_equal(xi,-xi.T)
 w,V=np.linalg.eigh(a);B=V*np.sqrt(np.maximum(w,0))[None,:]
 R=as_int(np.rint(B.real*GQ));I=as_int(np.rint(B.imag*GQ))
 # Exact dot product bounds (Cauchy-Schwarz of integer rows); all partial sums fit.
 norms=[sum(int(x)**2+int(y)**2 for x,y in zip(r,i)) for r,i in zip(R,I)];assert max(norms)<2**100
 R=R.astype(object);I=I.astype(object)
 GR=R@R.T+I@I.T;GI=I@R.T-R@I.T
 fac=DGRAM//Q;assert DGRAM%Q==0
 d2=0
 for x,y,p,q in zip(xr.flat,xi.flat,GR.flat,GI.flat):
  d2+=(int(x)*fac-int(p))**2+(int(y)*fac-int(q))**2
 d=math.isqrt(d2);d+=d*d<d2
 return F(d,DGRAM)

def lower_eval(R,witness,L,U,N,output):
 CA,CB,SA,SB,Pden,SQ=phase_data(L)
 X=quant(witness['X']);FR=[quant(witness[f'F{i}'].real) for i in range(4)];FI=[quant(witness[f'F{i}'].imag) for i in range(4)];mu=quant(witness['mu']);lat=R.lat;V=lat.V;m=lat.m;nn=lat.nn;D=V*V*Pden;wt=as_int(lat.wt)
 assert X.shape==(4*nn,V,V) and np.array_equal(X,np.swapaxes(X,1,2))
 assert all(a.shape==(nn,no,no) for a,no in zip(FR,R.no))
 a=lat.a;ph=(lat.x[:,None]*lat.x+lat.y[:,None]*lat.y)%L;pha=CA[ph[lat.reps]];phb=CB[ph[lat.reps]];spha=SA[ph[lat.reps]];sphb=SB[ph[lat.reps]]
 # Global momentum P,Q,G and energy coefficients, integers / D.
 P,Qm,S,T=[mul_checked(v,wt[:,None,None]) for v in X.reshape(4,nn,V,V)]
 aw=to_obj(bin_int(lat.P,P+Qm,m))+to_obj(bin_int(lat.Gd,2*S,m))-to_obj(bin_int(lat.Gx,S+T,m))
 qd=Qm[:,a,a];gd=(S+T)[:,a,a]
 an=-to_obj(bin_int(lat.d1,qd,nn))-to_obj(bin_int(lat.d2,qd,nn))+to_obj(bin_int(lat.dg,gd,nn))
 adj=np.concatenate([aw,an]);ea=np.r_[U*Pden*as_int(lat.cnt),-4*V*bin_int(lat.nidx,CA[lat.x]+CA[lat.y],nn)]
 eb=np.r_[np.zeros(m,np.int64),-4*V*bin_int(lat.nidx,CB[lat.x]+CB[lat.y],nn)]
 rxA=to_obj(ea)*Q-adj*D;rxB=to_obj(eb)*Q
 # Rebuild equality coefficients exactly in Q(sqrt(2)/2). Fourier exponents are integer residues mod 8.
 idx=lat.idx.ravel();K,k,kp=(v.ravel() for v in np.meshgrid(a,a,a,indexing='ij'));Kk=lat.sub[K,k];Kp=lat.sub[K,kp]
 row=0
 for j,k0 in enumerate(lat.reps):
  xa=2*bin_int(lat.idx[lat.add[k0],k0,k0],np.ones(V,np.int64),R.mx)-bin_int(lat.idx[lat.add[k0],k0,a],np.ones(V,np.int64),R.mx);xa[m+j]=-(N-1)
  rxA+=to_obj(xa)*(int(mu[row])*D);row+=1
 rxA[m:]+=to_obj(2*wt)*(int(mu[row])*D);row+=1
 for c in R.codes[1][0]:
  rxA[m:]+=to_obj(bin_int(lat.nidx,CA[ph[:,c]],nn))*(int(mu[row])*2*V)
  rxB[m:]+=to_obj(bin_int(lat.nidx,CB[ph[:,c]],nn))*(int(mu[row])*2*V);row+=1
 for c in R.codes[2][0]:
  j1,i2,j2=c//(V*V),c%(V*V)//V,c%V
  v1=(-ph[Kk,i2]+ph[Kp,j2]+ph[kp,j1])%L;v2=(-ph[Kk,i2]+ph[Kp,j1]+ph[kp,j2])%L
  rxA[:m]+=to_obj(bin_int(idx,2*CA[v1]-CA[v2],m))*(2*int(mu[row]))
  rxB[:m]+=to_obj(bin_int(idx,2*CB[v1]-CB[v2],m))*(2*int(mu[row]));row+=1
 if hasattr(R,'ph'):
  for xa,rhs in R.ph:rxA+=to_obj(xa)*(int(mu[row])*D);row+=1
 assert row==R.nx
 # Constant term, scaled Q*24. R.f before link equations is unscaled; EOM is already *24.
 f=as_int(R.f);f[:R.nx]*=24
 mainA=Pden*(-24*sum_py(Qm[:,a,a])-dot_py(mu,f));mainB=0
 r,v,c=R.Ez;c=as_int(c);c[r<R.nx]*=24
 rzA=Pden*to_obj(bin_int(v,mul_checked(mu[r],c),R.nz));rzB=np.zeros(R.nz,dtype=object)
 for (nt,c0,r,v,co,rows),(i,j),q,fr,fi in zip(R.B,R.tr,R.mult,FR,FI):
  mlt=wt[:,None]*as_int(q)[None,:];yr=mul_checked(fr[:,i,j],mlt);yi=mul_checked(fi[:,i,j],mlt)
  for component,pa,ps in [(0,pha,spha),(1,phb,sphb)]:
   d=mat_int(yr.T,pa)+mat_int(yi.T,ps)
   merged=bin_int(rows,d.ravel(),len(c0));const=dot_py(as_int(c0),merged)
   adj=to_obj(bin_int(v,mul_checked(as_int(co),merged[r]),R.nz))
   if component==0:mainA-=const;rzA-=adj
   else:mainB-=const;rzB-=adj
 # Bound exact residual in radical field by enclosing t=sqrt(1/2) in [SQ/Z,(SQ+1)/Z].
 denomX=Q*D*Z;denomZ=Q*24*Pden*Z
 rx=[int(x)*Z+int(y)*SQ for x,y in zip(rxA,rxB)];resX=F(sum(abs(x)+abs(int(y)) for x,y in zip(rx,rxB)),denomX)
 rz=[int(x)*Z+int(y)*SQ for x,y in zip(rzA,rzB)];bz=np.concatenate([np.full(len(R.codes[n][0]),2**n) for n in (1,2,3)]).astype(np.int64)
 # Any exact multiple of Pauli relation is legal. Weighted median minimizes L1 residual on each class.
 outside=np.flatnonzero(R.cls<0);resZ=F(sum(int(bz[k])*abs(rz[k]) for k in outside))
 # Each class consists only of E3 variables; all have same bz=8.
 groups={}
 for k in np.flatnonzero(R.cls>=0):groups.setdefault(int(R.cls[k]),[]).append(int(k))
 for group in groups.values():
  assert all(bz[k]==8 for k in group)
  pairs=sorted((F(rz[k],int(R.cc[k])),int(R.cc[k])) for k in group);tot=sum(w for x,w in pairs);s=0
  for med,w in pairs:
   s+=w
   if 2*s>=tot:break
  resZ+=sum(8*abs(F(rz[k])-int(R.cc[k])*med) for k in group)
 resZ+=sum(int(bz[k])*abs(int(rzB[k])) for k in range(R.nz));resZ/=denomZ
 main=F(mainA*Z+mainB*SQ-abs(mainB),denomZ)
 # PSD losses by exact Frobenius residual bounds; trace bounds from spin-normalized P/Q/G and local operator norms.
 loss=F(0)
 for k,x in enumerate(X):
  delta=project_psd_bound(x,np.zeros_like(x));loss+=int(wt[k%nn])*[N//2,V-N//2,N,N//2][k//nn]*delta
 for fr,fi,o in zip(FR,FI,[R.norms[0],R.norms[0],R.norms[1],R.norms[1]]):
  delta=max(project_psd_bound(x,y) for x,y in zip(fr,fi));loss+=V*int(o)*delta
 lo=main-resX-resZ-loss
 out={'lower':str(lo),'decimal':str(F((lo*10**6).__floor__(),10**6)),'main':str(main),'resX':str(resX),'resZ':str(resZ),'psd_loss':str(loss),'Q':Q,'root_floor':SQ,'root_den':Z}
 return lo



if __name__=='__main__':
    t=time.perf_counter();hi=upper_bound()
    print('# prior exact upper',str(hi),'seconds',time.perf_counter()-t,flush=True)
    proposal=Relaxation(8,8.,56,operator_extra(8,'ext36'))
    solver=Solver(proposal)
    print('# model built',time.perf_counter()-t,'RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    logger=lambda x: print('#',time.perf_counter()-t,x,flush=True)
    best=-10;winner=None
    for X,Fm,mu in solver.certificate(*solver.run(2500,.03,logger),stops=(0,3,6,10,15,22,32,48)):
        v=certified_lower(proposal,X,Fm,mu)
        print('# proposal',v,flush=True)
        if v>best:best=v;winner=dict(X=X,mu=mu,**{f'F{i}':a for i,a in enumerate(Fm)})
    assert winner is not None
    del proposal,solver,X,Fm,mu;gc.collect()
    model=exact_relaxation(8,8,56,'ext36')
    lo=lower_eval(model,winner,8,8,56,None)
    floor=Fraction((lo*1000000).__floor__(),1000000)
    print('# raw lower',str(lo),'seconds',time.perf_counter()-t,'RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    print(json.dumps({'interval':[str(floor),str(hi)]}))
