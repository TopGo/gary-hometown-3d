#!/usr/bin/env python3
"""门牌、奶箱字、电表箱贴、表盘、旧对联残片。都带透明通道，字磨掉一部分。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, numpy as np, sys
sys.argv=['x']; exec(open(ROOT_DIR + '/scene/work/house_out/couplet.py').read().split("A=make(")[0])
HT='/System/Library/Fonts/STHeiti Medium.ttc'; LB=F+'a304e3396d019087ab67af77f5e398977529007d.asset/AssetData/Libian.ttc'; AR='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
def T(W,H,items):
    m=Image.new('L',(W,H),0); d=ImageDraw.Draw(m)
    for (t,x,y,sz,f) in items: d.text((x,y),t,255,font=ImageFont.truetype(f,sz),anchor='mm')
    return np.asarray(m).astype('f4')/255.
def out(n,rgb,a): Image.fromarray(np.dstack([np.clip(rgb,0,255),np.clip(a,0,1)*255]).astype('u1'),'RGBA').save(O+n+'.png')
C3=lambda r,g,b: np.array([r,g,b],'f4')[None,None]; mx=lambda a,b,m: a+(b-a)*m[...,None]
# 门牌 16 x 10.5 厘米
W,H=800,525; n1=fbm(H,W,160,6,seed=61); n2=fbm(H,W,14,4,seed=62); n3=fbm(H,W,420,3,seed=63); U,V=np.meshgrid(np.linspace(0,1,W,dtype='f4'),np.linspace(0,1,H,dtype='f4'))
col=C3(34,66,120)*(.82+.30*n3)[...,None]; col=mx(col,C3(86,112,146),ss(n1,.5,.95)*.45); tx=T(W,H,[('柿 湾',400,120,118,HT),('17',350,345,250,AR),('号',585,385,120,HT)]); e=np.minimum(np.minimum(U,1-U)*W,np.minimum(V,1-V)*H); br=((e>16)&(e<23)).astype('f4'); wear=ss(n2+.5*(n1-.5),.80,.92); col=mx(col,C3(206,204,190),np.clip(tx+br,0,1)*(1-.75*wear)); 
sc=np.zeros((H,W),'u1'); r=np.random.default_rng(5)
for _ in range(26): x,y=r.integers(0,W),r.integers(0,H); a=r.normal(.3,.8); l=r.integers(20,150); cv2.line(sc,(int(x),int(y)),(int(x+l*np.cos(a)),int(y+l*np.sin(a))),int(r.integers(60,200)),1,cv2.LINE_AA)
col=mx(col,C3(150,150,142),sc.astype('f4')/255*.6)
for (cx,cy) in ((42,H//2),(W-42,H//2)): d=np.hypot(np.arange(W)[None]-cx,np.arange(H)[:,None]-cy); rust=np.exp(-(np.maximum(0,d-13)/26)**1.3)*(.4+.8*n1)+np.exp(-((np.arange(W)[None]-cx)/9.)**2)*np.exp(-np.clip(np.arange(H)[:,None]-cy,0,999)/90.)*(np.arange(H)[:,None]>cy)*.5; col=mx(col,C3(112,62,34),np.clip(rust,0,1)*.8); col=mx(col,C3(70,56,46)*(.7+.6*n2[...,None]),(d<13).astype('f4'))
edge=ss(e+9*(n2-.5),11,1); col=mx(col,C3(104,64,40),edge*.75); col=mx(col,C3(120,112,96),ss(n1+.4*V,.75,1.25)*.35); cr=np.minimum(np.hypot(np.minimum(U,1-U)*W-26,np.minimum(V,1-V)*H-26),99); a=1-((np.minimum(U,1-U)*W<26)&(np.minimum(V,1-V)*H<26)&(cr>26)).astype('f4'); out('plate',col,a)
# 奶箱门 21.3 x 23.5 厘米
W,H=640,706; n1=fbm(H,W,170,6,seed=71); n2=fbm(H,W,12,4,seed=72); U,V=np.meshgrid(np.linspace(0,1,W,dtype='f4'),np.linspace(0,1,H,dtype='f4'))
tx=T(W,H,[('鲜 奶',320,330,190,LB),('每天早上送到家',320,470,58,HT)]); wear=ss(n2*.55+n1*.6,.60,.74); a=tx*(1-.9*wear)*.62; col=np.ones((H,W,3),'f4')*C3(188,190,172)
st=((U>.60)&(U<.90)&(V>.74)&(V<.88)).astype('f4')*ss(n1+.3*n2,.42,.50); col=mx(col,C3(176,166,140)*(.8+.3*n2[...,None]),st); a=np.maximum(a,st*.85)          # 撕剩的贴纸
rs=ss(V+.35*(n1-.5)+.1*(n2-.5),.90,1.02)*.8+ss(n1*.8+n2*.35,.92,1.05)*.8; col=mx(col,C3(110,62,36)*(.7+.6*n2[...,None]),np.clip(rs*1.2,0,1)); a=np.maximum(a,np.clip(rs,0,1)); dr=ss(fbm(H,W,40,5,seed=74,ax=5.),.62,.95)*.28*ss(V,.1,.6); col=mx(col,C3(70,66,52),(dr>a).astype('f4')*.9); a=np.maximum(a,dr); out('milk',col,a)
# 电表箱门 28 x 37.8 厘米
W,H=720,972; n1=fbm(H,W,190,6,seed=81); n2=fbm(H,W,12,4,seed=82); U,V=np.meshgrid(np.linspace(0,1,W,dtype='f4'),np.linspace(0,1,H,dtype='f4')); col=np.ones((H,W,3),'f4')*C3(60,60,56); wear=ss(n2*.5+n1*.6,.64,.78)
a=T(W,H,[('电表箱',360,70,56,HT),('0317',360,930,46,AR)])*(1-.85*wear)*.6; tri=Image.new('L',(W,H),0); d=ImageDraw.Draw(tri); cx,cy=360,680; d.polygon([(cx,cy-92),(cx+106,cy+88),(cx-106,cy+88)],fill=255); ti=Image.new('L',(W,H),0); d=ImageDraw.Draw(ti); d.polygon([(cx,cy-66),(cx+80,cy+72),(cx-80,cy+72)],fill=255); bo=Image.new('L',(W,H),0); d=ImageDraw.Draw(bo); d.polygon([(cx+10,cy-36),(cx-26,cy+22),(cx-3,cy+20),(cx-12,cy+62),(cx+26,cy+0),(cx+3,cy+3)],fill=255)
g=lambda im: cv2.GaussianBlur(np.asarray(im).astype('f4')/255.,(0,0),1.2); wt=(1-.8*ss(n2*.5+n1*.6,.70,.84)); lab=((U>.27)&(U<.73)&(V>.80)&(V<.865)).astype('f4'); lt=T(W,H,[('有电危险',360,810,58,HT)])
col=mx(col,C3(58,52,44),g(tri)); col=mx(col,C3(186,158,74),g(ti)); col=mx(col,C3(52,46,40),g(bo)); a=np.maximum(a,g(tri)*wt*.92); col=mx(col,C3(186,158,74),lab); col=mx(col,C3(52,46,40),lab*lt); a=np.maximum(a,lab*wt*.9)
rs=ss(V+.3*(n1-.5)+.1*(n2-.5),.93,1.03)*.9+ss(n1*.8+n2*.35,.95,1.06)*.8; col=mx(col,C3(112,64,36)*(.7+.6*n2[...,None]),np.clip(rs*1.2,0,1)); a=np.maximum(a,np.clip(rs,0,1)); dr=ss(fbm(H,W,40,5,seed=84,ax=5.),.60,.95)*.32*ss(V,.1,.5); col=mx(col,C3(84,78,62),(dr>a).astype('f4')*.9); a=np.maximum(a,dr); out('meter',col,a)
# 表盘
W,H=450,315; n1=fbm(H,W,120,5,seed=91); im=Image.new('RGB',(W,H),(34,33,30)); d=ImageDraw.Draw(im); d.rounded_rectangle((70,14,380,330),24,fill=(168,164,150)); d.rounded_rectangle((104,40,346,262),10,fill=(204,200,184)); d.rectangle((140,62,310,106),fill=(24,24,24)); f=ImageFont.truetype(AR,36)
for i,c in enumerate('04732'): d.rectangle((146+i*33,66,174+i*33,102),fill=(214,210,196) if i<4 else (150,34,28)); d.text((160+i*33,84),c,(20,20,20) if i<4 else (230,226,214),font=f,anchor='mm')
d.rectangle((120,182,330,200),fill=(26,26,24)); d.rectangle((124,186,326,194),fill=(150,150,144)); d.rectangle((210,186,222,194),fill=(150,30,24)); f=ImageFont.truetype(HT,17); d.text((225,130),'单相电能表  kWh',(50,48,44),font=f,anchor='mm'); d.text((225,156),'220V  5(20)A  50Hz',(50,48,44),font=ImageFont.truetype(AR,14),anchor='mm'); d.text((225,228),'1200 r/kWh',(70,66,60),font=ImageFont.truetype(AR,13),anchor='mm')
a=np.asarray(im).astype('f4'); a=cv2.GaussianBlur(a,(0,0),.8)*(.70+.35*n1[...,None]); Image.fromarray(np.clip(a,0,255).astype('u1')).save(O+'dial.png')
# 往年对联撕剩的残片
def scrap(n,w,h,seed,cov,tone,pos=None):
    S=760; W,H=int(w*S),int(h*S); a1=fbm(H,W,90,6,.62,seed); a2=fbm(H,W,16,5,.6,seed+1); a3=fbm(H,W,240,3,seed=seed+2); U,V=np.meshgrid(np.linspace(0,1,W,dtype='f4'),np.linspace(0,1,H,dtype='f4')); col=np.array(tone[0],'f4')+(np.array(tone[1],'f4')-np.array(tone[0],'f4'))*a3[...,None]; col=col*(.86+.22*a2)[...,None]; e=np.minimum(np.minimum(U,1-U)*w,np.minimum(V,1-V)*h); q=a1*.75+a2*.25+(pos(U,V) if pos else 0); a=ss(q,1-cov,1-cov+.02)*ss(e+.004*(a2-.5),.0005,.002); lift=ss(q,1-cov+.09,1-cov+.01); col=col+(np.array([226,212,196],'f4')-col)*(.55*lift[...,None]); out(n,col,a*.96)
scrap('scrap_a',.30,.30,101,.40,((206,150,136),(226,196,180)),lambda U,V:.35*(np.abs(U-.5)>.40)+.30*(V<.12)-.20); scrap('scrap_b',.30,.34,111,.45,((172,96,84),(206,150,134)),lambda U,V:.32*(np.abs(U-.5)>.40)+.25*(V>.6)-.22); scrap('scrap_c',.24,.10,121,.45,((150,60,52),(190,110,96))); scrap('scrap_d',.16,.22,131,.42,((206,196,176),(186,172,148)))
bg=np.full((1010,2600,3),118,'f4'); x=10
for n in ('plate','milk','meter','scrap_a','scrap_b','scrap_c','scrap_d'):
    im=np.asarray(Image.open(O+n+'.png')).astype('f4'); k=im[...,3:]/255; h,w=im.shape[:2]; h=min(h,1000); 
    if x+w>2600: break
    base=np.array([98,120,100] if n=='milk' else [150,148,138] if n=='meter' else [200,196,184],'f4'); bg[5:5+h,x:x+w]=base*(1-k[:h])+im[:h,:,:3]*k[:h]; x+=w+10
cv2.imwrite('/tmp/ho_signs.jpg',bg[...,::-1].astype('u1'),[1,90]); print('ok')
