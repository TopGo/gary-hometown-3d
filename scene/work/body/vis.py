"""哪些帧里能看到自己的腿/鞋（不算遮挡）；影子：头和手机的影子落在哪、在不在画面里"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, math; sys.path.insert(0,ROOT_DIR + '/scene'); import mod_body as B
G=B.gait(); D=B.bones(G); n=G['n']; P=[]
for s in 'LR':
    d=np.load(B.TB+f'/shoe_{s}.npz'); V=d['V'][::60].astype(float); w=B._ss((V[:,1]-(B.BALL-.022))/.044); X=np.einsum('nij,kj->nki',D['foot'+s][:,:3,:3],V)+D['foot'+s][:,None,:3,3]; X2=np.einsum('nij,kj->nki',D['toe'+s][:,:3,:3],V)+D['toe'+s][:,None,:3,3]; P.append(('shoe'+s,X*(1-w)[None,:,None]+X2*w[None,:,None]))
    d=np.load(B.TB+f'/pants_{s}.npz'); V=d['V'][::23].astype(float); zl=np.repeat(d['zl'],int(d['nc']))[::23]; W=B.leg_weights(np.c_[0*zl,0*zl,zl]); X=sum(w[None,:,None]*(np.einsum('nij,kj->nki',D[b+s][:,:3,:3],V)+D[b+s][:,None,:3,3]) for b,w in W.items()); P.append(('pants'+s,X))
cam=G['cam']; f=1/math.tan(math.radians(37)); 
def proj(X):
    q=np.einsum('nji,nkj->nki',cam[:,:3,:3],X-cam[:,None,:3,3]); z=-q[...,2]; return q[...,0]/z*f, q[...,1]/z*f*16/9, z
for nm,X in P:
    x,y,z=proj(X); v=((np.abs(x)<1)&(np.abs(y)<1)&(z>.02)).sum(1); on=v>0; r=[]; i=0
    while i<n:
        if on[i]:
            j=i
            while j+1<n and on[j+1]: j+=1
            r.append((i+1,j+1,int(v[i:j+1].max()))); i=j+1
        else: i+=1
    print(nm,'可见帧段(起,止,点数)',r)
# 影子
sun=np.array([math.sin(math.radians(148))*math.cos(math.radians(28)),math.cos(math.radians(148))*math.cos(math.radians(28)),math.sin(math.radians(28))]); dr=-sun
def shadow(X):
    """落到院子地面 / 阶沿 / 南墙外皮(y=0，门洞除外)"""
    t=X[...,2]/-dr[2]; Y=X+dr*t[...,None]; tw=(0-X[...,1])/dr[1]; W=X+dr*tw[...,None]; hit=(X[...,1]<0)&(W[...,2]>0)&(tw<t); return np.where(hit[...,None],W,Y),hit
H=B.ap(D['head'],B.A([0,.02,1.72]))[:,None]; Ph=B.ap(D['phone'],B.A([0,.27,1.52]))[:,None]
for nm,X in (('头影',H),('手机影',Ph)):
    S,hit=shadow(X); x,y,z=proj(S); on=((np.abs(x)<1)&(np.abs(y)<1)&(z>.02))[:,0]&(X[:,0,1]<.1); r=[]; i=0
    while i<n:
        if on[i]:
            j=i
            while j+1<n and on[j+1]: j+=1
            r.append((i+1,j+1)); i=j+1
        else: i+=1
    print(nm,'在画面里的帧段',r)
for fr in range(940,1160,15): S,h=shadow(H[fr-1:fr]); print(fr,'头影',S[0,0].round(2),'墙上' if h[0,0] else '地上','相机',cam[fr-1,:3,3].round(2))
