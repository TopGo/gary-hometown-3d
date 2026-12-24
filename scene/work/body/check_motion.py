"""连续性自查：着地的脚有没有滑、裤子有没有抖（470–565 帧）"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys; sys.path.insert(0,ROOT_DIR + '/scene'); import mod_body as B
G=B.gait(); D=B.bones(G); fr=np.arange(470,566); t=G['t']
for s in 'LR':
    F=G['foot'+s]; T=G['toe'+s]; air=G['air'][s]; ball=B.ap(F,B.A([0,B.BALL,0])); heel=B.ap(F,B.A([0,B.HEEL,0])); on=air==0
    st=[]; i=0; n=len(t)
    while i<n:
        if on[i]:
            j=i
            while j+1<n and on[j+1]: j+=1
            if j-i>3: st.append((i,j))
            i=j+1
        else: i+=1
    sl=[np.linalg.norm(ball[a:b+1,:2]-ball[(a+b)//2,:2],axis=1).max()*1000 for a,b in st]; print(s,'着地段',len(st),'前掌水平漂移最大 mm',round(max(sl),3), '最低点 mm', round(min((B.ap(F,B.A([x,y,0]))[a:b+1,2]-B.ground_h(ball[a:b+1,0],ball[a:b+1,1])).min()*1000 for a,b in st[1:] for x in (-.03,.03) for y in (.01,B.BALL)),1))
    d=np.load(B.TB+f'/pants_{s}.npz'); V=d['V'].astype(float); P=d['P'].astype(float)*d['S'][:,None,None]; cf=d['cf'].astype(float); nc=int(d['nc']); zl=np.repeat(d['zl'],nc); W=B.leg_weights(np.c_[0*zl,0*zl,zl]); X=[]
    for f in fr:
        Y=V+np.tensordot(cf[f-1],P,1); X.append(sum(w[:,None]*(Y@D[b+s][f-1][:3,:3].T+D[b+s][f-1][:3,3]) for b,w in W.items()))
    X=np.array(X); v=np.linalg.norm(np.diff(X,axis=0),axis=-1)*1000; a=np.linalg.norm(X[2:]-2*X[1:-1]+X[:-2],axis=-1)*1000
    print(s,'每帧位移 mm 中位/99%',[(int(fr[k]),round(float(np.median(v[k])),1),round(float(np.percentile(v[k],99)),1)) for k in range(0,95,6)]); print(s,'帧间加速 mm 99% 最大的几帧',[(int(fr[k+1]),round(float(np.percentile(a[k],99)),1)) for k in np.argsort(-np.percentile(a,99,axis=1))[:6]],'站定段(522–545) 99%%: %.2f mm'%np.percentile(a[52:75],99))
