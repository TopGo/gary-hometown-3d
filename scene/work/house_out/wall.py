#!/usr/bin/env python3
"""南墙外皮独一份大图：12.0 x 3.0625 米，512 像素/米，拆成三张 2048x1568（从西到东）。S=170 wall.py 出低清全墙预览，K=0/1/2 wall.py 出正式的一块。
出 col(sRGB jpg) hgt(16bit png, 0..1 对应 0..24 毫米) rgh(并进 col 之外的一张灰度) 和低清的 macro.npz（给网格真位移）。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, numpy as np, sys, os
R=ROOT_DIR; P=R+'/assets/ph/tex/'; O=R+'/scene/tex/house_out/'; os.makedirs(O,exist_ok=True)
HM=3.0625; S=int(os.environ.get('S','512')); K=int(os.environ.get('K','-1'))     # S 像素/米；K=0..2 只算第几块（4 米一块，带边），K=-1 一次算整面（低清预览用）
PAD=S//8 if K>=0 else 0; X0,X1=(-6.+4*K,-2.+4*K) if K>=0 else (-6.,6.)
W,H=int((X1-X0)*S)+2*PAD,int(round(HM*S))
X=(np.arange(W,dtype='f4')+.5-PAD)/S+X0; Z=(H-np.arange(H,dtype='f4')-.5)/S      # 世界坐标 x, z（图像行 0 在顶）
XX=np.broadcast_to(X[None],(H,W)); ZZ=np.broadcast_to(Z[:,None],(H,W))
XG=np.linspace(-6,6,481,dtype='f4'); ZG=np.linspace(HM,0,124,dtype='f4')
def lin(a): a=a.astype('f4')/255.; return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype('f4')
def srgb(a): a=np.clip(a,0,1); return np.where(a<=.0031308,a*12.92,1.055*a**(1/2.4)-.055)
def rd(t,k,data=False):
    for e in ('jpg','png'):
        p=f'{P}{t}/{k}.{e}'
        if not os.path.exists(p): p=f'{R}/scene/work/house_out/src/{t}/{k}.{e}'
        if os.path.exists(p):
            a=cv2.imread(p,-1 if data else 1)
            if data:
                a=a[...,0] if a.ndim==3 else a; a=a.astype('f4'); lo,hi=map(float,np.percentile(a[::8,::8],[.5,99.5])); return np.clip((a-lo)/(hi-lo+1e-6),0,1)
            return lin(a[...,::-1])
def tile(a,size,ox=0.,oz=0.,rot=0,flip=False):
    """把扫描贴图按真实尺寸 size 米铺满整面墙（可转 90 度、镜像、平移）"""
    if rot: a=np.rot90(a,rot)
    if flip: a=a[:,::-1]
    a=np.ascontiguousarray(a); n=a.shape[0]
    u=((X+6+ox)/size*n)%n; v=((HM-Z+oz)/size*n)%n
    mx=np.repeat(u[None].astype('f4'),H,0); my=np.repeat(v[:,None].astype('f4'),W,1)
    if n/size>S*1.2: k=n/size/S; q=16; a=cv2.GaussianBlur(cv2.copyMakeBorder(a,q,q,q,q,cv2.BORDER_WRAP),(0,0),k*.42)[q:-q,q:-q]
    return cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def noise(sx,sz=None,oct=5,gain=.55,seed=0):
    """分形噪声 0..1，sx/sz 是最大起伏的尺寸（米）；格点按整面墙固定，分块算也接得上"""
    sz=sz or sx; r=np.random.default_rng(1000+seed); L=[]; amp=1.
    for o in range(oct):
        nx,nz=int(np.ceil(13/sx*2**o))+4,int(np.ceil(HM/sz*2**o))+4
        if sx/2**o*S<1.2: break
        L.append((r.random((nz,nx)).astype('f4'),r.random()+1.,r.random()+1.,2**o/sx,2**o/sz,amp)); amp*=gain
    def ev(x,z):
        out=np.zeros((len(z),len(x)),'f4')
        for g,ox,oz,kx,kz,a in L:
            fx,fz=((x+6.5)*kx+ox).astype('f4'),((HM-z)*kz+oz).astype('f4'); out+=a*cv2.remap(g,np.repeat(fx[None],len(z),0),np.repeat(fz[:,None],len(x),1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        return out
    lo,hi=map(float,np.percentile(ev(XG,ZG),[1,99])); o=ev(X,Z); o-=lo; o/=(hi-lo); return np.clip(o,0,1,out=o)
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def mixc(a,b,m): return a+(b-a)*m[...,None]
def blur(a,s): return cv2.GaussianBlur(a,(0,0),s*S)
C=lambda r,g,b: lin(np.array([[[r,g,b]]],'u1'))

# ------------------------------------------------------------------ 扫描底料
lum=lambda a: a@np.array([.2126,.7152,.0722],'f4')
def norm(a,src=None,lo=2,hi=98): p,q=map(float,np.percentile((a if src is None else src)[::8,::8],[lo,hi])); return np.clip((a-p)/(q-p+1e-6),0,1)
def desat(a,k): l=lum(a)[...,None]; return l+(a-l)*k
def gain(a,target,pct=65):
    """按扫描的亮部中位色校到目标色，保留它自己的明暗和脏"""
    l=lum(a)[::6,::6]; t=np.percentile(l,pct); m=np.abs(lum(a)[::6,::6]-t)<.08*t; k=C(*target)[0,0]/np.median(a[::6,::6][m],axis=0); return (a*k.astype('f4')).astype('f4')
def hp(d,px=70): return (d-cv2.GaussianBlur(cv2.copyMakeBorder(d,200,200,200,200,cv2.BORDER_WRAP),(0,0),px)[200:-200,200:-200])
wr=gain(rd('white_rough_plaster','diff'),(214,209,197),70); _l=lum(wr)[...,None]; wr=np.where(_l<.42,desat(wr,.45)*(.55+.45*np.clip(_l/.42,0,1))+C(122,116,104)*(.45-.45*np.clip(_l/.42,0,1)),wr).astype('f4'); wrH=hp(rd('white_rough_plaster','disp',True))
cw=gain(desat(rd('cracked_concrete_wall','diff'),.55),(204,197,181),72); cwH=hp(rd('cracked_concrete_wall','disp',True),50)
wp=gain(rd('white_plaster_02','diff'),(207,202,190),50); ws,wsH=rd('worn_mossy_plasterwall','diff'),hp(rd('worn_mossy_plasterwall','disp',True))
bk=desat(rd('worn_brick_wall','diff'),.42)*np.array([.93,.915,.875],'f4'); bkH=rd('worn_brick_wall','disp',True); cm=desat(rd('concrete_moss','diff'),.78); dc=gain(desat(rd('dirty_concrete','diff'),.35),(158,156,149),50)
_bc={}
def cells(seed,cell):
    """抖动格点的 Voronoi：返回每个像素的格号、离格边的距离（米，带噪声），低清算完放大"""
    k=(seed,cell)
    if k in _bc: return _bc[k]
    r=np.random.default_rng(seed); q=max(1,int(S/64)); x=X[::q]; z=Z[::q]; XX_,ZZ_=np.meshgrid(x,z); nn=lambda sd: cv2.resize(noise(.6,.5,4,.55,sd),(len(x),len(z)),interpolation=cv2.INTER_AREA)-.5; XX_=XX_+.55*nn(seed+1); ZZ_=ZZ_+.55*nn(seed+2)
    P=[(i*cell-6.6+r.uniform(-.38,.38)*cell,j*cell-.3+r.uniform(-.38,.38)*cell) for i in range(int(13.2/cell)+2) for j in range(int(3.7/cell)+2)]; d1=np.full(XX_.shape,9.,'f4'); d2=d1.copy(); idx=np.zeros(XX_.shape,'i4')
    for i,(a,b) in enumerate(P): d=np.hypot(XX_-a,ZZ_-b).astype('f4'); m=d<d1; d2=np.where(m,d1,np.minimum(d2,d)); d1=np.where(m,d,d1); idx=np.where(m,i,idx)
    _bc[k]=(cv2.resize(idx.astype('f4'),(W,H),interpolation=cv2.INTER_NEAREST).astype('i4'),cv2.resize(d2-d1,(W,H),interpolation=cv2.INTER_LINEAR),len(P)); return _bc[k]
def bomb(a,size,seed,cell=1.25,gseed=None):
    """同一张扫描打散了铺，看不出重复；gseed 相同则颜色图和高度图对得上"""
    g=gseed or seed; n=a.shape[0]; k_=n/size/S
    if k_>1.2: q=16; a=cv2.GaussianBlur(cv2.copyMakeBorder(a,q,q,q,q,cv2.BORDER_WRAP),(0,0),k_*.42)[q:-q,q:-q]
    out=[]; ww=[]
    for L in (0,1,2):
        idx,bd,m=cells(g*7+L*3+400,cell*(1+.13*L)); r=np.random.default_rng(g*11+L); ox=r.uniform(0,n,m).astype('f4')[idx]; oz=r.uniform(0,n,m).astype('f4')[idx]; fl=r.choice([-1.,1.],m).astype('f4')[idx]; u=((XX+7)*fl*n/size+ox)%n; v=((HM-ZZ)*n/size+oz)%n; out.append(cv2.remap(a,u.astype('f4'),v.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
        if L<2: ww.append(ss(bd,.02,.13)[...,None] if a.ndim==3 else ss(bd,.02,.13))
    lo=out[2]+(out[1]-out[2])*ww[1]; return lo+(out[0]-lo)*ww[0]
# 1 白灰面：起皮的老灰（两份错开）+ 平整处 + 下半截翘皮发黄的
n_big=noise(2.6,1.6,5,.6,1); n_mid=noise(.7,.5,6,.6,2); n_fin=noise(.12,.12,5,.62,3); n_ver=noise(.16,1.5,6,.6,4)
pk=ss(noise(1.5,1.1,5,.55,11)+.3*(n_fin-.5),.44,.56); col=bomb(wr,2.4,1); hs=bomb(wrH,2.4,1)
zone=np.zeros((H,W),'f4')                                  # 起皮只留几片，别处是整面旧白灰
for (x,z,rx,rz,a) in ((-4.05,.80,.80,.22,.95),(4.10,.78,.85,.20,.95),(-1.03,.95,.10,.55,.85),(1.03,.80,.09,.50,.85),(-2.95,.98,.45,.20,.7),(2.75,.80,.40,.22,.7)): zone=np.maximum(zone,a*np.exp(-(((XX-x)/rx)**2+((ZZ-z)/rz)**2)))
kB=ss(noise(1.9,1.3,6,.58,12)+.46*ss(ZZ,.62,1.20)+.16-.66*zone+.22*(n_fin-.5)+.30*(lum(col)/C(214,209,197)[0,0,1]-.9),.40,.56); col=mixc(col,bomb(wp,1.6,3)*(.93+.12*n_mid)[...,None],kB*.95); hs=hs*(1-kB)
lowz=1-ss(ZZ+.75*(n_mid-.5)+.55*(n_big-.5),.62,1.30); pk2=ss(noise(1.2,1.,5,.55,13)+.25*(n_fin-.5),.44,.56); cwt=bomb(cw,1.9,5,1.05); kC=ss(lowz+.25*(n_fin-.5),.42,.60); col=mixc(col,cwt,kC); hs=hs*(1-kC)+kC*bomb(cwH,1.9,5,1.05)
col*=(.90+.15*n_big)[...,None]; yel=ss(noise(1.3,.9,5,.55,14),.5,.9)*.5; col=mixc(col,col*np.array([1.0,.955,.86],'f4'),yel)
cov2=ss(noise(1.7,1.2,6,.55,7)+.25*(n_fin-.5),.50,.55); col*=(.955+.075*cov2)[...,None]                       # 后来补刷过一遍白的地方
hgt=np.full((H,W),.80,'f4')+.13*np.clip(hs,-.5,.5)+.018*(n_mid-.5)+.02*(cov2-.5)

# 2 黑霉、流痕：扫描的相对明暗乘上去
m1=bomb(ws,2.4,7,1.4); scan=m1; ref=float(np.percentile(lum(ws)[::8,::8],82)); rel=np.clip(desat(scan/ref,.6),0,1.2)
low=1-ss(ZZ+.55*(n_mid-.5)+.35*(n_big-.5),.25,1.15); rainz=1-ss(ZZ+.10*(n_mid-.5),1.92,2.35)
exposure=np.clip(.05+.80*low*ss(n_big+.3*n_mid,.25,.75)+.45*rainz*ss(noise(1.5,1.9,5,.55,22),.52,.85),0,1); col=col*(1-exposure[...,None])+col*rel*exposure[...,None]

# 3 流水黑痕
def streak(x,z0,L,w,s,seed,spread=.35):
    r=np.random.default_rng(seed); wob=np.interp(Z[::-1],np.linspace(0,HM,24),r.normal(0,.012,24))[::-1]; t=np.clip((z0-ZZ)/L,0,1); ww=w*(.45+spread*2*t)
    d=np.abs(XX-(x+wob[:,None].astype('f4')))/ww; k=np.exp(-d**2*1.6)*(ZZ<z0)*(1-t)**.8*np.clip(t*30,0,1); fib=noise(.03,.8,4,.6,seed+700); return (s*k*(.25+.55*n_ver+.75*fib*fib)*(.6+.6*n_fin)).astype('f4')
st=np.zeros((H,W),'f4')
for a in [(-4.74,1.0,1.0,.05,1.,1),(-3.37,1.0,.95,.07,1.,2),(-4.1,1.0,.5,.16,.5,3),(3.27,1.0,1.0,.06,1.,4),(4.93,1.0,.95,.05,1.,5),(4.4,1.0,.45,.14,.4,6),(-5.92,2.36,1.5,.06,.6,7),(-2.2,2.36,1.5,.07,.62,8),(2.2,2.36,1.3,.07,.55,9),(5.9,2.36,1.3,.06,.6,10),(-1.0,2.42,.8,.03,.45,11),(1.0,2.42,1.0,.03,.5,12),(2.9,2.1,1.2,.03,.35,13),(-2.75,2.05,1.1,.035,.4,14)]: st=np.maximum(st,streak(*a))
broad=ss(n_ver,.62,.97)*ss(noise(1.1,2.2,4,.5,21),.50,.85)*rainz*.34; st=np.clip(np.maximum(st,broad),0,1); GR=lambda r,g,b,k: C(r,g,b)/C(255,255,255)*k
col=mixc(col,col*GR(98,95,84,1.6),st*.82)

# 4 墙脚：返潮发暗、黑霉、青苔、溅泥
dampline=.50+.34*(n_big-.5)+.18*(n_mid-.5)+.05*(n_fin-.5); damp=1-ss(ZZ,dampline-.12,dampline+.06); tide=np.exp(-((ZZ-dampline-.02)/.03)**2)
col=mixc(col,col*GR(142,136,120,1.35),damp*.66); col=mixc(col,col*GR(176,160,124,1.25),tide*.30)
blk=ss(norm(1-lum(m1),1-lum(ws))+.75*low-.46+.35*(n_fin-.5)+.3*(noise(.9,.5,5,.6,33)-.5),.45,.80)*low; col=mixc(col,C(58,57,50)*(.6+.7*n_fin)[...,None],blk*.66)
mossm=ss(noise(.30,.16,7,.66,31)+.85*(1-ss(ZZ,.03,.42))-.52+.30*(noise(1.6,1.6,3,.5,34)-.5),.50,.78)*(1-ss(ZZ,.30,.72)); mossc=tile(cm,1.1)*(.62+.35*n_mid)[...,None]; col=mixc(col,mossc,mossm*.60)
splash=(1-ss(ZZ+.12*(n_fin-.5)+.10*(n_mid-.5),.16,.40)); col=mixc(col,col*GR(146,128,100,1.3),splash*.55)

# 5 掉皮：位置大小手定，一两处大的、几处中的、零星小的；白灰一层、黄泥一层、里头青砖，断口有厚度（影子靠真几何打）
n_a=noise(.30,.26,5,.6,41); n_b=noise(.085,.075,4,.6,42); n_c=noise(.022,.022,3,.6,43); q=np.full((H,W),-1.,'f4'); lay=np.zeros((H,W),'f4')
def spall(x,z,rx,rz,rot,sd,deep=1.,pw=2.2,rough=1.):
    """rx rz 半径（米）；deep 1 露砖，0 只掉白灰；边界粗糙度跟大小走"""
    global q,lay
    c_,s_=np.cos(rot),np.sin(rot); u=((XX-x)*c_+(ZZ-z)*s_)/rx; v=(-(XX-x)*s_+(ZZ-z)*c_)/rz; R_=min(rx,rz); big=noise(max(.05,R_*1.25),max(.045,R_*1.05),6,.62,900+sd)-.5
    d=1-(np.abs(u)**pw+np.abs(v)**pw)**(1/pw)+rough*(1.35*big+.42*(n_a-.5)*min(1,.25/R_)**.3+.16*(n_b-.5)*min(1.6,.12/R_)+.05*(n_c-.5)*min(2.,.08/R_)); d=d*R_/.25; m=d>q; lay=np.where(m,deep,lay); q=np.maximum(q,d)
for a in [(-3.05,.20,1.15,.33,.03,1,1.),(-4.55,.36,.50,.40,.15,24,1.),(-5.62,.62,.52,.70,.2,2,1.),(5.66,.70,.46,.72,-.15,3,1.),(1.95,.14,.95,.24,.04,4,1.),(2.78,.46,.30,.30,.5,5,1.),(4.15,.30,.85,.30,-.03,7,1.),(-1.36,.10,.26,.13,0,8,1.),   # 下三分之一连成片：墙脚、窗台底下
          (-1.015,.52,.055,.40,.02,17,1.),(1.020,.42,.050,.34,-.02,18,1.),(-.995,1.30,.028,.16,0,19,.4),(1.00,1.62,.030,.11,0,26,.4),                                    # 门框两侧
          (-2.93,1.66,.26,.155,.45,9,1.),(3.02,2.36,.20,.10,-.3,15,1.),(-3.27,2.34,.12,.20,.3,16,1.),(1.62,1.18,.030,.018,.3,11,0.),(-1.92,2.06,.022,.030,.2,13,0.),              # 上面只有两三处大的，零星一两个指甲盖大
          (5.98,1.9,.05,.5,0,20,1.),(-5.98,2.0,.05,.4,0,21,1.)]: spall(*a)
rg=.010+.16*ss(noise(.30,.24,5,.58,44),.38,.95)*(1.15-lay)+.02*(n_b-.5); off=ss(q,-.004,.006); inner=ss(q,rg,rg+.010)*(lay>.2)
bs=1.52; br=tile(bk,bs,.05,.0); brH=tile(bkH,bs,.05,.0); brick=br*(1.0+.45*n_mid)[...,None]; brick=mixc(brick,brick*GR(140,136,118,1.3),damp*.55); brick=mixc(brick,mossc*.9,np.clip(mossm*.55+(1-ss(brH,.25,.5))*mossm*.4,0,1)); lime_on=ss(noise(.22,.12,5,.6,53)+.2*(brH-.5),.66,.80)*.75; brick=mixc(brick,C(178,172,158)*(.7+.45*n_fin)[...,None],lime_on)
under=C(150,138,116)*(.66+.5*n_fin)[...,None]*(.85+.3*n_mid)[...,None]*(.8+.4*norm(bomb(cwH,.9,9,.7),cwH))[...,None]; strw=ss(noise(.05,.006,2,.5,54),.72,.80)*.35; under=mixc(under,C(170,150,104)*np.ones_like(under),strw); under=mixc(under,under*GR(140,134,118,1.25),damp*.65); under=mixc(under,mossc,mossm*.45)
frac=np.exp(-((q-rg-.004)/.006)**2)*(lay>.2); lip=np.exp(-((q+.004)/.006)**2)                                # 黄泥断口、白灰断口
near=np.exp(-(np.maximum(0,-q)/.045)**1.2)*(q<0); hollow=ss(noise(.35,.3,4,.55,55),.55,.8)                     # 快掉还没掉的一圈：空鼓，微微翘起，发灰
col=mixc(col,col*GR(196,188,170,1.15),near*hollow*.45); col=mixc(col,col*1.05,lip*.4); col=mixc(col,under,off); col=mixc(col,brick,inner); col=mixc(col,C(172,158,130)*(.7+.5*n_fin)[...,None],frac*.55)
hgt=hgt*(1-off)+(.80-.15+.05*(n_fin-.5)+.03*(n_b-.5))*off; hgt=hgt*(1-inner)+(.80-.60+.24*(brH-.45))*inner; hgt+=.10*near*hollow*ss(-q,.0,.012)
sh=np.clip(cv2.GaussianBlur(1-off,(0,0),.012*S)*off*1.6+cv2.GaussianBlur(1-inner,(0,0),.012*S)*inner*1.6,0,1); col*=(1-.20*sh)[...,None]

# 6 水泥补丁
def patch(x,z,w,h,a,seed,tone=1.,rag=.42):
    global col,hgt
    c,s=np.cos(a),np.sin(a); u=(XX-x)*c+(ZZ-z)*s; v=-(XX-x)*s+(ZZ-z)*c; mn=min(w,h); n=.75*(noise(mn*.75,mn*.6,7,.62,60+seed)-.5)+.5*(noise(.40,.30,5,.6,160+seed)-.5); d=np.sqrt((np.abs(u)/(w/2))**3.2+(np.abs(v)/(h/2))**3.2)**(1/1.6)+rag*1.5*n+.14*(n_fin-.5); m=1-ss(d,.90,.96); feather=(1-ss(d,.86,1.25))
    cem=tile(dc,1.9,seed*.37,seed*.21)*(.84+.26*n_mid)[...,None]*tone; tr=noise(.75,.045,4,.55,70+seed); cem*=(.94+.12*tr)[...,None]; cem=cem*(1-low[...,None]*.6)+cem*rel*low[...,None]*.6; cem=mixc(cem,cem*GR(98,95,84,1.6),st*.6); cem=mixc(cem,cem*GR(142,136,120,1.35),damp*.6); cem=mixc(cem,mossc,mossm*.5)
    col=mixc(col,col*.90,feather*(1-m)*.6); col=mixc(col,cem,m*.95); hgt=hgt*(1-m)+(.86+.03*(tr-.5)+.02*(n_mid-.5))*m
patch(-2.30,.16,1.05,.36,.02,1); patch(3.75,.56,.66,.46,-.03,2,1.08); patch(2.02,2.27,.30,.22,.05,3,.95,.5); patch(.955,.95,.13,1.25,0,4,.92,.55); patch(-5.45,1.58,.34,.46,.04,5,1.05); patch(-.955,.55,.12,.6,0,6,.95,.6)

# 7 旧标语：刷过白灰又褪出来
from PIL import Image, ImageDraw, ImageFont
txt=Image.new('L',(W,H),0); d=ImageDraw.Draw(txt); ft=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',int(.46*S))
for ch,x in list(zip('植树造林',(-3.05,-2.54,-2.03,-1.52)))+list(zip('绿化家乡',(1.54,2.05,2.56,3.07))): d.text(((x-X0)*S+PAD,H-1.82*S),ch,255,font=ft,anchor='mm')
tx=np.asarray(txt).astype('f4')/255.; tx=cv2.GaussianBlur(tx,(0,0),2.6*S/512); keep=ss(noise(.50,.42,7,.62,81)+.30*(n_fin-.5)+.12*np.where(XX>0,1,0)-.22*ss(XX,2.2,3.0),.42,.68)*(.26+.42*np.where(XX>0,1.,.45)); keep*=(1-off)
col=mixc(col,col*GR(190,104,88,1.45),tx*keep*(.55+.5*n_fin)*.62)

# 墙上盖的小广告戳子，蓝印，号码早糊了；白灰也盖掉一半
def stamp(txt1,x,z,w,ang,rgb,a,seed):
    global col
    k=max(2,int(S*w/len(txt1))); im=Image.new('L',(k*len(txt1)+20,int(k*2.7)),0); dd=ImageDraw.Draw(im); f1=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',k); dd.text((10,int(k*.15)),txt1,255,font=f1); f2=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',int(k*.86)); r=np.random.default_rng(seed); dd.text((10,int(k*1.45)),''.join(r.choice(list('0123456789'),11)),255,font=f2)
    for _ in range(9): q=r.integers(int(k*.8),im.size[0]-k//2); dd.ellipse((q-k*.35,k*1.45,q+k*.45,k*2.4),fill=int(r.integers(60,200)))
    im=im.rotate(ang,expand=True,resample=Image.BICUBIC); m=np.zeros((H,W),'f4'); a_=np.asarray(im).astype('f4')/255.; x0=int((x-X0)*S+PAD); y0=int(H-z*S); h_,w_=a_.shape
    if x0<0 or x0+w_>W: return
    m[y0:y0+h_,x0:x0+w_]=a_; m=cv2.GaussianBlur(m,(0,0),1.2*S/512); m*=ss(noise(.10,.08,5,.62,seed+900)+.3*(n_fin-.5),.30,.62)*(1-off); col=mixc(col,C(*rgb)*np.ones_like(col),m*a)
stamp('疏通下水道',2.02,1.42,.23,4,(58,78,128),.62,41); stamp('修理家电',-3.28,.98,.17,-7,(70,60,58),.45,43)

# 8 裂缝：主缝加细分叉，断断续续
def crack(pts,w,seed,s=.75,br=2):
    global col,hgt
    r=np.random.default_rng(seed); m=np.zeros((H,W),'u1')
    def walk(P0,P1,amp,w0,w1):
        a,b=np.array(P0,float),np.array(P1,float); n=max(4,int(np.linalg.norm(b-a)/.02)); off_=np.cumsum(r.normal(0,1,n+1)); off_-=np.linspace(off_[0],off_[-1],n+1); off_*=amp/max(1e-6,np.abs(off_).max()); d=(b-a)/np.linalg.norm(b-a); nrm=np.array([-d[1],d[0]]); Q=[a+(b-a)*k/n+nrm*off_[k] for k in range(n+1)]; q=np.array([(((p[0]-X0)*S+PAD)*8,(H-p[1]*S)*8) for p in Q]).round().astype('i4')
        for i in range(n): cv2.line(m,tuple(int(v) for v in q[i]),tuple(int(v) for v in q[i+1]),int(255*(.55+.45*r.random())),max(1,int(round((w0+(w1-w0)*i/n)*S))),cv2.LINE_AA,3)
        return Q
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        k=len(pts)-1; Q=walk(a,b,.03,w*(1-.7*i/k),w*(1-.7*(i+1)/k))
        for _ in range(br): j=r.integers(3,len(Q)-1); an=np.arctan2(b[1]-a[1],b[0]-a[0])+r.choice([-1,1])*r.uniform(.4,1.); l=r.uniform(.06,.22); walk(Q[j],Q[j]+l*np.array([np.cos(an),np.sin(an)]),.015,w*.4,w*.15)
    m=m.astype('f4')/255*np.clip(.15+1.25*noise(.09,.09,3,.5,seed+300),0,1); col=mixc(col,col*.30,np.clip(m,0,1)*s); halo=cv2.GaussianBlur(m,(0,0),5*S/512); col=mixc(col,col*GR(178,168,146,1.2),np.clip(halo*1.1,0,.4)); hgt-=.10*np.clip(m,0,1)
crack([(-3.40,2.16),(-3.17,2.42),(-3.10,2.95)],.0030,1); crack([(-4.70,1.04),(-4.86,.78),(-4.82,.5)],.0030,2); crack([(3.30,2.26),(3.14,2.52),(3.10,2.9)],.0030,3); crack([(1.02,2.45),(1.24,2.66),(1.3,2.95)],.0028,4); crack([(4.90,1.04),(5.10,.72),(5.15,.3)],.0035,5); crack([(-1.0,2.42),(-1.24,2.06),(-1.36,1.5)],.0022,6,.5,3)

# 9 线洞、钉眼、锈水、手印油腻
def dot(x,z,r_,c,a):
    global col,hgt
    if not(X[0]-.05<x<X[-1]+.05): return
    i0,i1=max(0,int((x-r_*2.5-X[0])*S)),min(W,int((x+r_*2.5-X[0])*S)+2); j0,j1=max(0,int((HM-z-r_*2.5)*S)),min(H,int((HM-z+r_*2.5)*S)+2)
    if i1<=i0 or j1<=j0: return
    m=1-ss(np.hypot(XX[j0:j1,i0:i1]-x,ZZ[j0:j1,i0:i1]-z)+.004*(n_fin[j0:j1,i0:i1]-.5),r_*.8,r_*1.15); col[j0:j1,i0:i1]=mixc(col[j0:j1,i0:i1],c*np.ones_like(col[j0:j1,i0:i1]),m*a); hgt[j0:j1,i0:i1]-=.3*m*a
rs=np.random.default_rng(9)
for _ in range(60): dot(rs.uniform(-5.9,5.9),rs.uniform(.9,2.7),rs.uniform(.0022,.0055),C(40,34,28),.85)
rust=np.zeros((H,W),'f4')
for x,z,L,w,s in [(1.70,2.33,.55,.018,.9),(-2.95,2.30,.4,.012,.8),(4.42,.50,.42,.035,1.),(3.84,.50,.36,.03,.9),(2.62,2.02,.3,.010,.7),(-1.62,1.25,.35,.012,.6),(-4.35,1.03,.35,.012,.7),(-3.75,1.03,.3,.012,.6)]: rust=np.maximum(rust,streak(x,z,L,w,s,int(x*50)+400,.2))
col=mixc(col,col*GR(176,112,58,1.35),np.clip(rust,0,1)*.8)
dye=np.zeros((H,W),'f4')
for x,s in ((-1.148,1),(1.148,2)): dye=np.maximum(dye,np.exp(-((XX-x)/.125)**6)*ss(ZZ,.18,.58)*(ZZ<.70)*(.15+1.1*ss(noise(.035,.5,4,.6,640+s),.45,.85)))        # 红纸掉色，顺着墙往下洇
col=mixc(col,col*GR(206,140,128,1.28),dye*.55*(1-off))
hand=np.exp(-(((XX-1.02)/.13)**2+((ZZ-1.25)/.32)**2))+.8*np.exp(-(((XX+1.0)/.12)**2+((ZZ-1.2)/.3)**2)); col=mixc(col,col*GR(178,160,132,1.2),hand*.45*(.4+.8*n_mid))
soot=np.exp(-(((XX+4.05)/.55)**2+((ZZ-2.33)/.20)**2))*ss(ZZ,2.10,2.22)*(.5+.7*n_mid); col=mixc(col,col*GR(120,106,84,1.2),np.clip(soot,0,1)*.55)       # 灶间窗上方的油烟

# 10 檐口下没淋到雨的带子、蛛网灰
web=ss(ZZ,2.66,2.98)*(.4+.6*n_mid); col=mixc(col,col*GR(160,150,134,1.2),web*.40); col=np.clip(col,.006,.80); rgh=np.clip(.90-.14*damp*(1-off)-.10*hand+.05*(n_fin-.5),.45,1.); hgt=np.clip(hgt,0,1)
def wr_(p,a,q=[]):
    t=os.path.dirname(p)+'/.t_'+os.path.basename(p); cv2.imwrite(t,a,q); os.replace(t,p)
out=(srgb(col)*255+.5).astype('u1')[...,::-1]
if K>=0:
    c=slice(PAD,-PAD); wr_(f'{O}wall_{K}_col.jpg',out[:,c],[1,95]); wr_(f'{O}wall_{K}_rgh.jpg',(rgh[:,c]*255).astype('u1'),[1,90]); wr_(f'{O}wall_{K}_hgt.png',(hgt[:,c]*65535).astype('u2'))
else:
    # 真位移：墙面本身的鼓包（25 毫米一格）
    mac=.011*(noise(1.6,1.1,3,.5,91)-.5)+.005*(noise(.45,.35,3,.5,92)-.5); rel_=cv2.GaussianBlur((hgt-.80).astype('f4'),(0,0),.55)*.024      # 墙面鼓包 + 掉皮台阶（约 6 毫米一格，米，向外为正）
    np.savez_compressed(O+'.t_macro.npz',h=(mac+rel_).astype('f2')); os.replace(O+'.t_macro.npz',O+'macro.npz')
    cv2.imwrite('/tmp/ho_wall.jpg',out,[1,93]); cv2.imwrite('/tmp/ho_wallh.jpg',(hgt*255).astype('u1'),[1,92])
print('ok',K,srgb(col[::8,::8].reshape(-1,3).mean(0))*255)
