#!/usr/bin/env python3
"""阶沿顶面加前立面的独一份图：x -6.02..6.02，s 从墙根 0 到前棱 0.90 再翻下来到 1.07。四张：两头各 4.02 米 @510，中间两张 2 米 @1024。
用法 step.py 0..3；step.py p 出低清整条预览。石缝位置写进 step.npz 给网格用。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, numpy as np
arg=sys.argv[1] if len(sys.argv)>1 else 'p'; HM=1.07
RNG={'0':(-6.02,-2.,2048/4.02),'1':(-2.,0.,1024.),'2':(0.,2.,1024.),'3':(2.,6.02,2048/4.02),'p':(-6.02,6.02,170.)}; X0,X1,S=RNG[arg]; PADM=.06 if arg!='p' else 0.
exec(open(ROOT_DIR + '/scene/work/house_out/comp.py').read())
lum=lambda a: a@np.array([.2126,.7152,.0722],'f4')
def norm(a,src=None,lo=2,hi=98): p,q=map(float,np.percentile((a if src is None else src)[::8,::8],[lo,hi])); return np.clip((a-p)/(q-p+1e-6),0,1)
def desat(a,k): l=lum(a)[...,None]; return l+(a-l)*k
def gain(a,target,pct=50): l=lum(a)[::6,::6]; t=np.percentile(l,pct); m=np.abs(l-t)<.08*t; k=C(*target)[0,0]/np.median(a[::6,::6][m],axis=0); return (a*k.astype('f4')).astype('f4')
GR=lambda r,g,b,k: C(r,g,b)/C(255,255,255)*k
SS=HM-ZZ; r=np.random.default_rng(12); J=[-6.02]                                        # 石条接缝
while J[-1]<6.02:
    L=r.uniform(.82,1.55); J.append(J[-1]+L if 6.02-J[-1]-L>.5 else 6.02)
J=np.array(J); 
if abs(J-0).min()<.25: J[np.abs(J).argmin()]+=.31                                         # 门口正中别是一条缝
np.savez(O+'step.npz',J=J); back=.585+.012*np.interp(X,J,r.uniform(-1,1,len(J)))
n_big=noise(1.6,.9,5,.58,201); n_mid=noise(.42,.36,6,.6,202); n_fin=noise(.07,.07,5,.62,203)
# 水泥面
dc=gain(desat(rd('dirty_concrete','diff'),.4),(146,141,130)); c2=desat(rd('concrete_floor_02','diff'),.45); c2r=c2/np.percentile(lum(c2)[::8,::8],60); gf=desat(rd('garage_floor','diff'),.55); gfr=gf/float(np.median(lum(gf)[::8,::8])); dcH=rd('dirty_concrete','disp',True)
col=tile(dc,2.3,.4,.2)*np.clip(tile(c2r,1.9,.3,.5),.35,1.5)**.65*np.clip(desat(tile(gfr,1.7,.9,.1),.5),.5,1.6)**.5; col=desat(col,.62)*np.array([1.,.985,.95],'f4'); col*=(.86+.24*n_big)[...,None]; hgt=np.full((H,W),.62,'f4')+.05*(tile(dcH,2.3,.4,.2)-.5)+.03*(n_mid-.5)
sand=ss(noise(.012,.012,2,.5,204)+.35*(n_mid-.5),.70,.86)*ss(n_big,.35,.7); col=mixc(col,col*.72,sand*.6); hgt-=.03*sand                                      # 起砂的麻点
ptc=lambda x0,x1,s0,s1,sd: (1-ss(np.maximum(np.abs(XX-(x0+x1)/2)/((x1-x0)/2),np.abs(SS-(s0+s1)/2)/((s1-s0)/2))+.62*(noise(.3,.3,7,.62,sd)-.5),.90,.96))
for (a,k) in ((ptc(-1.95,-1.1,.05,.56,210),1.10),(ptc(1.35,2.5,.28,.60,211),.88),(ptc(-4.9,-4.2,.1,.5,212),1.12),(ptc(4.3,5.6,.0,.35,213),.90)): m=a[...,None]; g=desat(tile(dc,1.6,1.1,.7),.7)*np.array([1.02,1.,.95],'f4')*(.82+.36*n_mid)[...,None]*k*np.clip(tile(c2r,1.3,.7,.5),.5,1.3)**.4; col=col*(1-m)+g*m; hgt=hgt*(1-a)+(.66+.02*(n_mid-.5))*a
# 石条
st=lin(cv2.imread(O+'stone_col.jpg')[...,::-1]); sH=cv2.imread(O+'stone_hgt.png',-1).astype('f4')/65535.; stone=np.zeros((H,W,3),'f4'); sh=np.zeros((H,W),'f4'); k=np.clip(np.searchsorted(J,X)-1,0,len(J)-2); q=np.random.default_rng(13); off=q.uniform(0,2,(len(J),2)); tn=q.uniform(.80,1.10,len(J)); hu=q.uniform(-.03,.03,len(J)); jd=np.minimum(X-J[k],J[k+1]-X)
sx=((X+off[k,0])/2*2048)%2048; sy=((SS+off[k,1][None])/2*2048)%2048; A=st if S>700 else cv2.GaussianBlur(st,(0,0),.42*1024/S); B=sH if S>700 else cv2.GaussianBlur(sH,(0,0),.42*1024/S); mx=np.repeat(sx[None].astype('f4'),H,0); stone=cv2.remap(A,mx,sy.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP); sh=cv2.remap(B,mx,sy.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
stone=desat(stone,.8)*GR(236,236,236,1.0)*tn[k][None,:,None]*np.stack([1+hu[k],np.ones(W),1-hu[k]],-1)[None].astype('f4'); stone*=np.clip(tile(c2r,2.4,1.3,.9),.5,1.3)**.45
ms=ss(SS-back[None]+.010*(n_fin-.5),-.003,.003); col=mixc(col,stone,ms); hgt=hgt*(1-ms)+(.40+.40*sh)*ms
seam=np.exp(-((SS-back[None]+.006*(n_fin-.5))/.006)**2); jn=np.exp(-((jd[None]+.004*(n_fin-.5))/.0055)**2)*ms; gap=np.clip(np.maximum(seam*(.35+.9*n_mid),jn),0,1); soilc=C(74,64,48)*(.6+.8*n_fin)[...,None]; col=mixc(col,soilc,gap*.92); hgt-=.30*gap
# 门口走亮的一片、鞋印泥、前棱磨圆发亮
walk=np.exp(-((XX-.05)/.62)**2)*(.55+.45*ss(SS,.0,.25)); pol=walk*(.6+.6*n_mid); col=mixc(col,col*1.13,np.clip(pol,0,1)*.6); edge=np.exp(-((SS-.895)/.030)**2); col=mixc(col,col*1.16,edge*(.35+.6*n_mid)*(.4+.6*np.exp(-(XX/2.2)**2)))
mud=ss(noise(.10,.17,6,.62,220)+.35*walk-.18*ss(SS,.0,.5),.70,.90)*np.exp(-((XX-.05)/1.3)**2); col=mixc(col,C(112,94,70)*(.7+.5*n_fin)[...,None],mud*.42)
# 墙根灰土苔、前立面返潮长苔
base=1-ss(SS+.05*(n_mid-.5)+.03*(n_fin-.5),.015,.085); col=mixc(col,C(70,62,48)*(.55+.8*n_fin)[...,None],base*.72); cm=desat(rd('concrete_moss','diff'),.8); mo=tile(cm,.8)*(.55+.45*n_mid)[...,None]
front=ss(SS+.02*(n_mid-.5),.905,.96); col=mixc(col,col*GR(134,130,112,1.3),front*.62); mm=np.clip(ss(noise(.13,.10,7,.64,221)+.42*front+.40*gap+.34*base-.12*np.exp(-(XX/1.1)**2)-.10*(SS<.9)+.12*(n_big-.5),.95,1.12),0,1); col=mixc(col,mo,mm*.72); hgt+=.05*mm*(n_fin-.2)
# 花盆周围浇过水的湿印，顺着流到沟里
wet=np.zeros((H,W),'f4')
for (x,s,rx,rs) in ((2.47,.40,.30,.16),(2.86,.33,.36,.17),(3.16,.36,.22,.16),(2.02,.30,.16,.13),(-5.3,.75,.5,.3)): wet=np.maximum(wet,1-ss(np.hypot((XX-x)/rx,(SS-s)/rs)+.75*(n_mid-.5)+.2*(n_fin-.5),.72,1.0))
for (x,w0) in ((2.62,.045),(2.95,.03)): wet=np.maximum(wet,(1-ss(np.abs(XX-x-.05*np.sin(SS*9+x)-.06*(n_mid-.5))/(w0*(1.2-.5*SS)),.7,1.05))*ss(SS,.38,.45))
col=mixc(col,col*GR(150,142,128,1.0),wet*.62)
# 裂缝、鸟粪、锈圈、零星白灰点

def crack(P0,P1,amp,w,sd):
    global col,hgt
    rr=np.random.default_rng(sd); a,b=np.array(P0,float),np.array(P1,float); n=max(6,int(np.linalg.norm(b-a)/.012)); o=np.cumsum(rr.normal(0,1,n+1)); o-=np.linspace(o[0],o[-1],n+1); o*=amp/max(1e-6,np.abs(o).max()); d=(b-a)/np.linalg.norm(b-a); nr=np.array([-d[1],d[0]]); m=np.zeros((H,W),'u1'); Q=[a+(b-a)*i/n+nr*o[i] for i in range(n+1)]; pt=np.array([((p[0]-X0)*S+PAD,p[1]*S) for p in Q])*8
    for i in range(n): cv2.line(m,tuple(int(v) for v in pt[i]),tuple(int(v) for v in pt[i+1]),int(rr.uniform(140,255)),max(1,int(round(w*S*rr.uniform(.6,1.2)))),cv2.LINE_AA,3)
    m=m.astype('f4')/255; col=mixc(col,C(40,35,27)*np.ones_like(col),np.clip(m*(.3+.9*n_mid),0,1)*.85); hgt-=.16*m
for c in (((-.62,.0),(-.95,.58),.04,.0026,1),((.70,.12),(1.28,.57),.05,.0022,2),((-3.1,.0),(-2.75,.58),.04,.0028,3),((3.7,.1),(4.6,.55),.06,.0028,4),((-.95,.30),(-1.7,.42),.04,.0018,5),((.95,.33),(.90,.585),.02,.0016,6)): crack(*c)
bd=np.random.default_rng(31); nf=noise(.017,.017,3,.62,231)
for _ in range(15): x,s,R_,q=bd.normal(-.47,.09),abs(bd.normal(.10,.045))+.02,bd.uniform(.003,.011),bd.uniform(.6,1.7); d=np.hypot((XX-x)*q,(SS-s)/q)+.013*(nf-.5); m=(1-ss(d,R_*.55,R_*1.15)); col=mixc(col,C(188,184,168)*(.75+.4*nf)[...,None],m*.62); col=mixc(col,C(66,62,52)*np.ones_like(col),(1-ss(np.hypot(XX-x-.3*R_,SS-s)+.008*(nf-.5),R_*.15,R_*.42))*.6)
ring=np.exp(-((np.hypot(XX+1.98,SS-.36)-.105)/.007)**2)*ss(n_mid,.3,.6); col=mixc(col,C(120,74,44)*np.ones_like(col),ring*.55)
col=np.clip(col,.005,.75); rgh=np.clip(.90-.28*np.clip(pol,0,1)-.20*edge*np.exp(-(XX/2.)**2)-.52*wet+.06*(n_fin-.5),.22,1.); hgt=np.clip(hgt,0,1); out=(srgb(col)*255+.5).astype('u1')[...,::-1]
if arg=='p': cv2.imwrite('/tmp/ho_step.jpg',out,[1,93])
else:
    def wr_(p,a,q=[]):
        t=os.path.dirname(p)+'/.t_'+os.path.basename(p); cv2.imwrite(t,a,q); os.replace(t,p)
    c=slice(PAD,W-PAD); sz=(2048,int(round(2048*HM/(X1-X0)))); f=lambda a: cv2.resize(a[:,c],sz,interpolation=cv2.INTER_AREA); wr_(f'{O}step_{arg}_col.jpg',f(out),[1,95]); wr_(f'{O}step_{arg}_rgh.jpg',f((rgh*255).astype('u1')),[1,90]); wr_(f'{O}step_{arg}_hgt.png',f((hgt*65535).astype('u2')))
print('ok',arg,W,H,srgb(col[::6,::6].reshape(-1,3).mean(0))*255)
