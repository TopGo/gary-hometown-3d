import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, numpy as np; sys.path.insert(0,ROOT_DIR + '/scene'); import mod_body as B
G=B.gait(); t=G['t']; print(G['n'])
for sd in 'LR':
    a=G['foot'+sd]; st=G['air'+'']['L'] if False else G['air'][sd]
    h=B.ap(a,B.A([0,B.HC,0])); sole=np.stack([B.ap(a,B.A([x,y,0])) for y in (0,.1,.196) for x in (-.03,.03)],1); c=sole[...,2]-B.ground_h(sole[...,0],sole[...,1]); print(sd,'min clearance',c.min().round(4),'at',t[c.min(1).argmin()].round(2)); L=np.linalg.norm(G['hip'+sd]-G['ank'+sd],axis=1); print('  leg len max',L.max().round(4),'lim',B.LT+B.LS,'knee bend deg',np.degrees(np.pi-np.arccos(np.clip((B.LT**2+B.LS**2-L**2)/(2*B.LT*B.LS),-1,1)))[::60].round(0))
    v=np.linalg.norm(np.diff(a[:,:3,3],axis=0),axis=1)*30; print('  max foot speed',v.max().round(2)); q=(st==0); 
    b=B.ap(a,B.A([0,.12,0])); 
print('hip z',G['pelvis'][::60,2,3].round(3))
for tt in (1,16.0,16.4,16.8,17.0,17.6,18.4): i=int(tt*30); print(tt,'cam',G['cam'][i,:3,3].round(3),'L toe',B.ap(G['footL'][i],B.A([0,.28,0])).round(3),'R toe',B.ap(G['footR'][i],B.A([0,.28,0])).round(3),'knees',G['kneeL'][i].round(3),G['kneeR'][i].round(3),'pelv',G['pelvis'][i,:3,3].round(3))
for k in G: 
    if isinstance(G[k],np.ndarray) and not np.isfinite(G[k]).all(): print('NAN',k)
