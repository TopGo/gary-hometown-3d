#!/usr/bin/env python3
"""对联、横批、门牌。红纸晒褪色：檐影线（z≈2.0）以下整天晒太阳，褪成粉白；上面还留着红。手写墨字。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, numpy as np, os
from PIL import Image, ImageDraw, ImageFont
O=ROOT_DIR + '/scene/tex/house_out/'; F='/System/Library/AssetsV2/com_apple_MobileAsset_Font8/'
XK=F+'13b8ce423f920875b28b551f9406bf1014e0a656.asset/AssetData/Xingkai.ttc'; KT=F+'88d6cc32a907955efa1d014207889413890573be.asset/AssetData/Kaiti.ttc'
def fbm(h,w,s,oct=5,g=.55,seed=0,ax=1.):
    r=np.random.default_rng(seed); o=np.zeros((h,w),'f4'); a=1.
    for k in range(oct):
        c=max(1.5,s/2**k); n=r.random((int(h/c)+4,int(w/c*ax)+4)).astype('f4'); o+=a*cv2.resize(n,(w,h),interpolation=cv2.INTER_CUBIC); a*=g
    lo,hi=map(float,np.percentile(o,[1,99])); return np.clip((o-lo)/(hi-lo),0,1)
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def vary(a,sz,rep,sd):
    """手写不会两个字一样：每个字都轻微变形，重复的那个再换粗细、歪斜和结体"""
    q=np.random.default_rng(sd); n=a.shape[0]; amp=sz*(.060 if rep else .016); f=lambda: cv2.resize(q.uniform(-1,1,(5,5)).astype('f4'),(n,n),interpolation=cv2.INTER_CUBIC)*amp; X,Y=np.meshgrid(np.arange(n,dtype='f4'),np.arange(n,dtype='f4')); c=n/2; x,y=X-c,Y-c
    if rep: an=np.radians(q.choice([-1,1])*q.uniform(3.5,5.5)); sh=q.choice([-1,1])*q.uniform(.07,.11); kx,ky=1/q.uniform(1.05,1.10),1/q.uniform(.91,.96); x,y=(x*np.cos(an)-y*np.sin(an))*kx+sh*y,(x*np.sin(an)+y*np.cos(an))*ky
    b=cv2.remap(a,(x+c+f()).astype('f4'),(y+c+f()).astype('f4'),cv2.INTER_LINEAR)
    if rep: k=np.ones((3,3),"u1"); b=cv2.addWeighted(b,.45,cv2.dilate(b,k),.55,0) if q.random()<.6 else cv2.erode(b,k)
    return b
def make(name,chars,w,h,vert,zt,seed,font=XK,tears=()):
    """w,h 米；zt 顶边高度；tears: 缺角 (u,v,ru,rv) 图像坐标 0..1，v 从上往下"""
    S=900; W,H=int(w*S),int(h*S); r=np.random.default_rng(seed); vv=(np.arange(H)+.5)/H; uu=(np.arange(W)+.5)/W; U,V=np.meshgrid(uu.astype('f4'),vv.astype('f4'))
    z=zt-V*h; n1=fbm(H,W,150,6,seed=seed); n2=fbm(H,W,24,5,seed=seed+1); n3=fbm(H,W,340,3,seed=seed+2)
    sun=.16+.80*ss(V+.13*(n1-.5)+.05*(n3-.5),.06,.80) if vert else .14+.22*n3; damp=ss(V+.13*(n1-.5)+.05*(n2-.5),.90,1.02) if vert else np.zeros_like(V)      # 檐影遮着上半截，越往下晒得越多越白；最底下一点溅泥
    fade=np.clip(sun+.16*(n3-.5)+.12*(n1-.5),0,1)[...,None]
    red=np.array([140,70,62],'f4'); mid=np.array([178,122,109],'f4'); pale=np.array([211,195,180],'f4')
    col=np.where(fade<.5,red+(mid-red)*fade*2,mid+(pale-mid)*(fade-.5)*2); col=col*(1-damp[...,None]*np.array([.20,.24,.30],'f4'))
    # 字：行楷，手写的大小歪正不一，墨浓淡、飞白
    m=Image.new('L',(W,H),0); n=len(chars)
    for i,c in enumerate(chars):
        sz=int((min(w,h/n*1.02) if vert else min(h,w/n))*S*.83*(1+r.normal(0,.035))); f=ImageFont.truetype(font,sz); t=Image.new('L',(sz*2,sz*2),0); ImageDraw.Draw(t).text((sz,sz),c,255,font=f,anchor='mm',stroke_width=max(1,sz//60),stroke_fill=255); t=t.rotate(r.normal(0,1.6),resample=Image.BICUBIC); t=Image.fromarray(vary(np.asarray(t),sz,chars[:i].count(c),seed*31+i*7))
        cx,cy=(W*.5+r.normal(0,.012)*W, H*((i+.5)/n*.94+.03)+r.normal(0,.006)*H) if vert else (W*((i+.5)/n*.94+.03),H*.5+r.normal(0,.02)*H); m.paste(255,(int(cx-sz),int(cy-sz)),t)
    m=np.asarray(m).astype('f4')/255.; d=6*(n2-.5); mx,my=np.meshgrid(np.arange(W,dtype='f4'),np.arange(H,dtype='f4')); m=cv2.remap(m,(mx+d*.5).astype('f4'),(my+d*.4).astype('f4'),cv2.INTER_LINEAR); m=cv2.GaussianBlur(m,(0,0),1.1)
    dry=ss(fbm(H,W,9,3,seed=seed+5,ax=.35)+.35*(n1-.5),.80,.95); ink=np.clip(m*(1-.45*dry)*(.965-.035*sun),0,1)[...,None]
    inkc=np.array([33,28,27],'f4')*(1-sun[...,None])+np.array([40,36,34],'f4')*sun[...,None]; col=col*(1-ink)+inkc*ink
    # 折痕、皱、水渍、泥点
    for k in range(1,(4 if vert else 3)):
        q=(V if vert else U)*(4 if vert else 3)-k+.02*(n1-.5); L=np.exp(-(q/.010)**2); col=col*(1-.25*L[...,None])+240*.12*L[...,None]*(n2[...,None])
    wr=fbm(H,W,60,4,.6,seed+8,ax=2.2); col*=(.93+.13*wr)[...,None];  low=ss(V+.12*(n1-.5),.86,1.02)*(1. if vert else 0.); col=col*(1-.42*low[...,None])+np.array([112,98,80],'f4')*.42*low[...,None]*.8
    sp=(fbm(H,W,5,1,seed=seed+11)>.985)*ss(V,.55,1.); col=col*(1-.45*sp[...,None])
    # 破边：四边毛、缺角、撕口
    e=np.minimum(np.minimum(U,1-U)*w,np.minimum(V,1-V)*h); a=ss(e+.0035*(n2-.5),.0002,.0016)
    for (tu,tv,ru,rv) in tears: k=np.sqrt(((U-tu)/ru)**2+((V-tv)/rv)**2)+.55*(n1-.5)+.30*(n2-.5); a=np.minimum(a,ss(k,.97,1.0)); lift=np.exp(-((k-1.03)/.05)**2); col=col*(1-.0*lift[...,None])+(np.array([232,206,190],'f4')-col)*(.75*lift[...,None])
    out=np.dstack([np.clip(col,0,255),a*255]).astype('u1'); Image.fromarray(out,'RGBA').save(O+name+'.png'); return out
A=make('couplet_l','春到柿湾家家暖',.27,1.56,True,2.20,3,tears=[(.92,1.01,.62,.060),(.10,1.02,.30,.030),(-.05,.62,.14,.04),(-.03,.0,.10,.012)])
B=make('couplet_r','福临老屋岁岁安',.27,1.56,True,2.20,4,tears=[(.05,1.0,.75,.105),(.80,1.01,.40,.040),(1.04,.30,.13,.035),(1.02,.0,.16,.018)])
D=make('couplet_h','平安是福',.92,.215,False,2.64,5,tears=[(1.0,1.0,.07,.34),(.0,.02,.03,.16)])
bg=np.full((B.shape[0]+20,B.shape[1]*2+D.shape[1]+60,3),200,'f4')
def comp(img,x,y): a=img[...,3:]/255.; h,w=img.shape[:2]; bg[y:y+h,x:x+w]=bg[y:y+h,x:x+w]*(1-a)+img[...,:3]*a
comp(A,10,10); comp(D,A.shape[1]+30,10); comp(B,A.shape[1]+D.shape[1]+50,10); Image.fromarray(bg.astype('u1')).save('/tmp/ho_couplet.jpg',quality=92); print(A.shape,B.shape,D.shape)
