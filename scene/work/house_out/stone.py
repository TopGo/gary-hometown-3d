#!/usr/bin/env python3
"""石门框、阶沿用的凿面石（照绍兴冯氏民居的石门框：暖灰、满是麻点、沾灰沾霉）。周期贴图，2 米一块，2048。出 col + hgt。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2
O=ROOT_DIR + '/scene/tex/house_out/'; N=2048; S=N/2.
def fn(beta,lo,hi,seed,ax=1.):
    """周期噪声：频谱 1/f^beta，只留 lo..hi 周/块"""
    r=np.random.default_rng(seed); f=np.fft.rfft2(r.standard_normal((N,N)).astype('f4')); ky=np.fft.fftfreq(N)[:,None]*N; kx=np.fft.rfftfreq(N)[None]*N*ax; k=np.hypot(kx,ky); k[0,0]=1; a=k**(-beta)*(k>=lo)*(k<=hi); a[0,0]=0; x=np.fft.irfft2(f*a,s=(N,N)).astype('f4'); return x/x.std()
ss=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def pits(n,rm,sg,seed):
    r=np.random.default_rng(seed); m=np.zeros((N,N),'f4'); x=r.uniform(0,N,n); y=r.uniform(0,N,n); R=np.clip(np.exp(r.normal(np.log(rm*S),sg,n)),1.2,.016*S); d=r.uniform(.35,1.,n)
    for i in range(n):
        q=int(R[i]*2)+2; X,Y=np.meshgrid(np.arange(-q,q+1),np.arange(-q,q+1)); a=r.uniform(0,3.14); e=r.uniform(.55,1.); c,s=np.cos(a),np.sin(a); u=(X*c+Y*s)/R[i]; v=(-X*s+Y*c)/(R[i]*e); g=np.clip(1.25-np.hypot(u,v),0,1)**.7*d[i]; ix=(int(x[i])+X)%N; iy=(int(y[i])+Y)%N; m[iy,ix]=np.maximum(m[iy,ix],g)
    return m
def warp(a,amp,seed):
    X,Y=np.meshgrid(np.arange(N,dtype='f4'),np.arange(N,dtype='f4')); return cv2.remap(a,((X+amp*fn(1.6,6,300,seed))%N).astype('f4'),((Y+amp*fn(1.6,6,300,seed+1))%N).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
p=np.maximum(warp(pits(8200,.0030,.62,1),5,10),.55*warp(pits(26000,.0014,.40,2),2,12)); big=fn(1.5,1,60,20); mid=fn(1.2,6,250,21); fine=fn(.25,120,1000,22); chis=fn(1.,20,500,23,ax=.16)
col=np.array([176,167,152],'f4')[None,None]*(1+.055*big+.045*mid+.075*np.clip(fine,-2.2,2.2)+.02*chis)[...,None]
warm=.38*ss(fn(1.7,2,50,24)+.3*mid,-.2,2.0)[...,None]; col=col*(1-warm)+col*np.array([1.03,.965,.87],'f4')*warm                 # 泛黄的铁质
st=ss(fn(1.6,2,220,25)+.35*mid,.55,1.9)[...,None]; col=col*(1-.42*st)+np.array([92,88,76],'f4')*.42*st                      # 霉灰
col=col*(1-.62*p[...,None])+np.array([88,78,66],'f4')*.62*p[...,None]; li=ss(fn(1.1,10,400,26)+.3*fine,1.7,2.4)[...,None]*.5; col=col*(1-li)+np.array([196,196,184],'f4')*li   # 麻点、地衣白点
h=np.clip(.62+.035*big+.03*mid+.018*fine+.02*chis-.50*p,0,1)
cv2.imwrite(O+'stone_col.jpg',np.clip(col,0,255).astype('u1')[...,::-1],[1,94]); cv2.imwrite(O+'stone_hgt.png',(h*65535).astype('u2')); cv2.imwrite('/tmp/ho_stone.jpg',np.clip(col,0,255).astype('u1')[:1100,:1100,::-1],[1,90]); print(col.reshape(-1,3).mean(0),col.reshape(-1,3).std(0))
