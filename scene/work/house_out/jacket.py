#!/usr/bin/env python3
"""椅背上搭的旧工装：自己写的小布料求解（位置动力学），T 形衣片对搭在竹椅横档上，袖子垂下来。坐标是竹椅的局部坐标，结果存 jacket.npz。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, os, time
O=ROOT_DIR + '/scene/tex/house_out/'; h=.0125; rng=np.random.default_rng(4)
nx,ny=112,60; X,Y=np.meshgrid((np.arange(nx)-(nx-1)/2)*h,np.arange(ny)*h)          # X 横（袖展），Y 衣长
body=(np.abs(X)<.235+.03*(Y/.72))&(Y<.72); slv=(np.abs(X)>=.20)&(np.abs(X)<.66)&(Y>.0+.10*(np.abs(X)-.2))&(Y<.165+.02*(np.abs(X)-.2)); neck=(np.hypot(X/.075,Y/.055)<1); M=(body|slv)&~neck; idx=-np.ones(M.shape,int); idx[M]=np.arange(M.sum()); n=M.sum()
def pairs(dx,dy):
    a=idx[max(0,-dy):ny-max(0,dy),max(0,-dx):nx-max(0,dx)]; b=idx[max(0,dy):ny+min(0,dy),max(0,dx):nx+min(0,dx)]; k=(a>=0)&(b>=0); return a[k],b[k]
C=[]
for (dx,dy,st) in ((1,0,1.),(0,1,1.),(1,1,.55),(1,-1,.55),(2,0,.22),(0,2,.22),(4,0,.05),(0,4,.05)):
    a,b=pairs(dx,dy) if dy>=0 else (lambda A,B:(A[(A>=0)&(B>=0)],B[(A>=0)&(B>=0)]))(idx[1:,:-1],idx[:-1,1:]); r=np.hypot(dx,dy)*h; gx=np.nonzero(M)[1][a]; gy=np.nonzero(M)[0][a]
    col=(gx//max(1,abs(dx)) if dx else gy//max(1,abs(dy)))%2
    for q in (0,1): k=col==q; C.append((a[k],b[k],r,st))
x0=X[M]; y0=Y[M]; ang=.20; u=x0*np.cos(ang)-(y0-.33)*np.sin(ang)+.055; v=x0*np.sin(ang)+(y0-.33)*np.cos(ang)
P=np.stack([u,.236+v,.80+.012*rng.standard_normal(n)+.02*np.sin(u*21)+.015*np.sin(v*17+u*9)],-1); V=np.zeros_like(P); dt=1/60/6; g=np.array([0,0,-9.8])
A,B=np.array([-.19,.238,.7265]),np.array([.19,.238,.7285])
def collide(P,Q):
    fr=np.zeros(len(P),bool)
    t=np.clip(((P-A)@(B-A))/((B-A)@(B-A)),0,1); c=A+t[:,None]*(B-A); d=P-c; l=np.linalg.norm(d,axis=1); k=l<.0195; P[k]=c[k]+d[k]/l[k,None]*.0195; fr|=k             # 横档
    zt=np.clip((P[:,2]-.335)/.405,0,1); yb=.165+.070*zt; ins=(np.abs(P[:,0])<.205)&(P[:,2]>.33)&(P[:,2]<.735); dd=P[:,1]-yb; k=ins&(np.abs(dd)<.0145); s=np.where(Q[:,1]-yb>=0,1,-1); P[k,1]=yb[k]+s[k]*.0145; fr|=k                                   # 靠背
    k=(np.abs(P[:,0])<.225)&(P[:,1]>-.20)&(P[:,1]<.19)&(P[:,2]<.360)&(P[:,2]>.30); P[k,2]=.360; fr|=k                                                             # 座面
    for (cx,cy) in ((-.197,.20),(.197,.20)): k2=(np.hypot(P[:,0]-cx,P[:,1]-(.165+.070*zt))<.019)&(P[:,2]<.74)&(P[:,2]>.33); q=P[k2]; e=q[:,:2]-np.stack([np.full(k2.sum(),cx),(.165+.070*zt[k2])],-1); l=np.linalg.norm(e,axis=1)+1e-9; P[k2,:2]=q[:,:2]+e/l[:,None]*(.019-l)[:,None]; fr|=k2
    k=P[:,2]<.006; P[k,2]=.006; fr|=k; return fr
t0=time.time(); 
for f in range(170):
    for s in range(6):
        Q=P.copy(); V=(V+g*dt)*.994; P=P+V*dt
        for it in range(3):
            for (a,b,r,st) in C: d=P[b]-P[a]; l=np.linalg.norm(d,axis=1)+1e-9; c=(d*((l-r)/l*st*.5)[:,None]); P[a]+=c; P[b]-=c
            fr=collide(P,Q)
        V=(P-Q)/dt; V[fr]*=.35
    if f%40==0: print(f,round(time.time()-t0,1),P[:,2].min().round(3),np.abs(V).max().round(2),flush=True)
F=[]; 
for j in range(ny-1):
    for i in range(nx-1):
        q=(idx[j,i],idx[j,i+1],idx[j+1,i+1],idx[j+1,i])
        if min(q)>=0: F.append(q)
UV=np.stack([(x0+.7)/1.4,y0/.75],-1); np.savez_compressed(O+'.t_jacket.npz',P=P.astype('f4'),F=np.array(F,'i4'),UV=UV.astype('f4')); os.replace(O+'.t_jacket.npz',O+'jacket.npz'); print('ok',n,len(F),P.min(0),P.max(0))
