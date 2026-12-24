"""只投影的上半身：头、连帽外套、两条胳膊、手、手机。标准姿态（面朝 +y、手机在身前 0.27、高 1.52）下用距离场捏，行进立方体出网格，再算蒙皮权重。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, math; sys.path.insert(0,ROOT_DIR + '/scene'); import mod_body as B
from skimage.measure import marching_cubes
G=B.rest_upper(); A=np.array
h=.0075; lo=A([-.48,-.24,.80]); hi=A([.48,.46,1.80]); n=((hi-lo)/h).astype(int)+1; ax=[lo[k]+h*np.arange(n[k]) for k in range(3)]; X=np.stack(np.meshgrid(*ax,indexing='ij'),-1).astype('f4')
def ell(c,r): q=(X-A(c,'f4'))/A(r,'f4'); k=np.linalg.norm(q,axis=-1); k2=np.linalg.norm(q/A(r,'f4'),axis=-1)+1e-6; return k*(k-1)/k2
def cone(a,b,ra,rb):
    a=A(a,'f4'); b=A(b,'f4'); u=b-a; t=np.clip(((X-a)@u)/(u@u),0,1); return np.linalg.norm(X-a-t[...,None]*u,axis=-1)-(ra+t*(rb-ra))
def smin(a,b,k): h_=np.clip(.5+.5*(b-a)/k,0,1); return b+(a-b)*h_-k*h_*(1-h_)
def fn(f,s,m=30):
    r=np.random.default_rng(s); K=r.normal(size=(m,3)); K=K/np.linalg.norm(K,axis=1,keepdims=True)*f*r.uniform(.6,1.6,(m,1)); return (np.sin((X.reshape(-1,3)@K.T.astype('f4'))*2*math.pi+r.uniform(0,6.28,m).astype('f4')).sum(-1)/math.sqrt(m/2)).reshape(X.shape[:3])
# 外套（宽松，下摆盖住裤腰，帽子堆在脖子后面）
t=ell((0,-.004,.97),(.190,.142,.17)); t=smin(t,ell((0,.004,1.13),(.182,.136,.19)),.09); t=smin(t,ell((0,-.004,1.29),(.196,.135,.17)),.08); t=smin(t,cone((-.150,-.012,1.415),(.150,-.012,1.415),.066,.066),.05); t=smin(t,cone((0,-.012,1.43),(0,-.002,1.50),.085,.064),.05); t=smin(t,ell((0,-.085,1.455),(.115,.062,.072)),.03)
for s in 'LR': sh,el,gr=G['sho'+s][0],G['elb'+s][0],G['grip'+s][0]; wr=el+(gr-el)*.80; t=smin(t,cone(sh+A([0,0,-.005]),el,.070,.058),.045); t=smin(t,cone(el,wr,.058,.044),.02)
t=t+.0045*fn(5.,3)+.0025*fn(12.,4); t=np.maximum(t,.845-X[...,2])
hd=ell((0,.022,1.628),(.074,.094,.112)); hd=smin(hd,ell((0,.060,1.565),(.045,.052,.045)),.04); hd=smin(hd,cone((0,-.005,1.47),(0,.008,1.57),.056,.055),.03); hd=smin(hd,ell((0,.112,1.605),(.014,.020,.026)),.02)
for sx in (-1,1): hd=smin(hd,ell((sx*.078,.010,1.612),(.012,.022,.032)),.008)
hr=ell((0,.004,1.652),(.086,.108,.106)); hr=np.maximum(hr,-(ell((0,.085,1.590),(.075,.060,.082)))); hr=hr+.004*fn(14.,8)+.0035*fn(34.,9)
han=None
for s in 'LR':
    el,gr=G['elb'+s][0],G['grip'+s][0]; wr=el+(gr-el)*.86; sg=-1 if s=='L' else 1; q=cone(wr,gr+A([sg*.004,-.012,-.004]),.027,.034); q=smin(q,cone(gr+A([sg*.006,.004,.0]),gr+A([-sg*.012,.022,.030]),.016,.010),.012); q=smin(q,cone(gr+A([sg*.0,-.012,.01]),gr+A([-sg*.030,-.016,.028]),.012,.009),.012); han=q if han is None else np.minimum(han,q)
V=[];F=[];M=[];o=0
for k,(d,m) in enumerate(((t,0),(hd,1),(hr,2),(han,1))):
    v,f,_,_=marching_cubes(d,0.); v=lo+v*h; V.append(v); F.append(np.c_[f,f[:,2]]+o); M.append(np.full(len(f),m)); o+=len(v)
# 手机：圆角盒
pc=G['phone'][0]; bx=A([.0790,.0043,.0375]); a=np.linspace(0,2*np.pi,24,endpoint=False); cs=np.stack([np.sign(np.cos(a))*(bx[0]-.009)+.009*np.cos(a),np.sign(np.sin(a))*(bx[2]-.009)+.009*np.sin(a)],1); v=np.concatenate([np.c_[cs[:,0],np.full(24,y),cs[:,1]] for y in (-bx[1],bx[1])]+[[[0,-bx[1],0],[0,bx[1],0]]]); i=np.arange(24); j=(i+1)%24; f=np.concatenate([np.c_[i,j,j+24,i+24],np.c_[j,i,np.full(24,48),np.full(24,48)],np.c_[i+24,j+24,np.full(24,49),np.full(24,49)]]); V.append(v@pc[:3,:3].T+pc[:3,3]); F.append(f+o); M.append(np.full(len(f),3))
npart=[len(q) for q in V]; V=np.concatenate(V); F=np.concatenate(F); M=np.concatenate(M)
# 权重：到各骨线段的距离做软最小
seg={'torso':(A([0,0,.90]),A([0,0,1.40])),'head':(A([0,.0,1.50]),A([0,.02,1.72])),**{'uarm'+s:(G['sho'+s][0]*.75+G['elb'+s][0]*.25,G['elb'+s][0]) for s in 'LR'},**{'farm'+s:(G['elb'+s][0],G['grip'+s][0]) for s in 'LR'},'phone':(pc[:3,3]-A([.07,0,0]),pc[:3,3]+A([.07,0,0]))}
rad=dict(torso=.12,head=.06,uarmL=.02,uarmR=.02,farmL=.0,farmR=.0,phone=.0); D=[]
for b,(a_,b_) in seg.items(): u=b_-a_; tt=np.clip((V-a_)@u/(u@u),0,1); D.append(np.linalg.norm(V-a_-tt[:,None]*u,axis=1)-rad[b])
D=np.array(D); names=list(seg); W=np.exp(-(D-D.min(0))/.018); W[names.index('phone')]=0; W[names.index('head')]*=0
c=np.cumsum([0]+npart); W[:,c[1]:c[3]]=0; z=V[c[1]:c[3],2]; hw=np.clip((z-1.47)/.06,0,1); W[names.index('head'),c[1]:c[3]]=hw; W[names.index('torso'),c[1]:c[3]]=1-hw
W[:,c[4]:]=0; W[names.index('phone'),c[4]:]=1
for k,s in ((c[3],'x'),): pass
hv=V[c[3]:c[4]]; W[:,c[3]:c[4]]=0; lft=hv[:,0]<0; W[names.index('farmL'),c[3]:c[4]]=lft; W[names.index('farmR'),c[3]:c[4]]=~lft
W/=W.sum(0); np.savez_compressed(B.TB+'/proxy.npz',V=V.astype('f4'),F=F.astype('i4'),M=M.astype('i1'),W=W.astype('f4'),names=names); print('proxy',V.shape,F.shape,V.min(0),V.max(0),npart)
