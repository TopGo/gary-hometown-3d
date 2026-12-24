#!/usr/bin/env python3
"""南墙外皮独一份大图：12.0 x 3.0625 米，512 像素/米，拆成三张 2048x1568（从西到东）。S=170 wall.py 出低清全墙预览，K=0/1/2 wall.py 出正式的一块。
出 col(sRGB jpg) hgt(16bit png, 0..1 对应 0..24 毫米) rgh(并进 col 之外的一张灰度) 和低清的 macro.npz（给网格真位移）。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, numpy as np, sys, os
R=ROOT_DIR; P=R+'/assets/ph/tex/'; O=R+'/scene/tex/house_out/'; os.makedirs(O,exist_ok=True)
# 用之前在 exec 的全局里给出 X0 X1 HM S PADM（米）：横向范围、高（图像行 0 在 z=HM）、像素/米、边
PAD=int(PADM*S); W,H=int(round((X1-X0)*S))+2*PAD,int(round(HM*S))
X=(np.arange(W,dtype='f4')+.5-PAD)/S+X0; Z=(H-np.arange(H,dtype='f4')-.5)/S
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

