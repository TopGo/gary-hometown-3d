"""连续段体检：过完整后期，局部对齐量平坦块逐帧起伏（开/关时域降噪），再看每 6 帧那张（224 采样）跟邻帧（160）有没有亮度、颗粒、清晰度上的节奏。
帧目录用环境变量 EXR 指定，默认 render/final2。默认整段用同一个曝光（只看闪），--real 用片子里真实的曝光。seqcheck.py 起 止 [k=v...] [--mp4 出.mp4] [--off] [--real]"""
import sys,json,os,time; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,H); import phone as p, numpy as np, cv2
R=H+'/'; D=os.environ.get('EXR') or os.path.join(os.path.dirname(H),'render','final2'); A=[a for a in sys.argv[1:] if '=' not in a]; P=p.merge(p.load_params(),[a for a in sys.argv[1:] if '=' in a]); a0,b0=int(A[0]),int(A[1]); mp4=A[A.index('--mp4')+1] if '--mp4' in A else None
F={f['f']:f for f in json.load(open(os.environ.get('AE') or R+'ae.json'))['frames']}; cam=p.get_cam(P); by={p.frame_no(e):e for e in p.exr_list(D)}; N=[n for n in range(a0,b0+1) if n in by]; K=P['calm']['frames']; FX=dict(F[N[len(N)//2]]) if '--real' not in A else None; L=np.array([.299,.587,.114],'f4')
near=lambda n:[by[n+q] for q in range(-K,K+1) if q and n+q in by and cam.turn(n,n+q)<P['calm']['max_deg']]
def track(a,b):
    c=cv2.createCLAHE(3.,(8,8)); u,v=[c.apply(np.clip(x,0,255).astype('u1')) for x in (a,b)]; q=cv2.goodFeaturesToTrack(u,2000,.003,9); r,st,_=cv2.calcOpticalFlowPyrLK(u,v,q,None,winSize=(25,25),maxLevel=4); g=st[:,0]==1; return q[g,0],(r-q)[g,0]
def pair(a,b,k=48,vmax=240):
    q,f=track(a,b); H,W=a.shape; o=[]
    for y in range(k,H-2*k,k):
        for x in range(k,W-2*k,k):
            t=a[y:y+k,x:x+k]; m=t.mean()
            if not 18<m<vmax or t.std()>6: continue
            s=cv2.GaussianBlur(a[y-k:y+2*k,x-k:x+2*k],(0,0),10)[k:-k,k:-k]
            if s.max()-s.min()>12: continue
            i=np.argsort(np.hypot(q[:,0]-x-k/2,q[:,1]-y-k/2))[:12]; d=np.median(f[i],0)
            if np.hypot(*(q[i[5]]-(x+k/2,y+k/2)))>230 or np.median(np.abs(f[i]-d).max(1))>.7: continue
            c=(x+k/2-.5+d[0],y+k/2-.5+d[1])
            if not (k<c[0]<W-k and k<c[1]<H-k): continue
            B=cv2.getRectSubPix(b,(k,k),(float(c[0]),float(c[1]))); o.append((x,y,m,B.mean()-m))
    return np.array(o).reshape(-1,4)
def hf(y,sel,k=48):      # 平坦块里的颗粒（>3px 以下的起伏）
    d=y-cv2.GaussianBlur(y,(0,0),2.); return np.median([d[int(b[1]):int(b[1])+k,int(b[0]):int(b[0])+k].std() for b in sel]) if len(sel) else 0
print('帧',N[0],'–',N[-1],'共',len(N),'张；邻帧数',[len(near(n)) for n in N])
for on in ((False,True) if '--off' in A else (True,)):
    P['calm']['on']=on; ph=p.Phone(P); Y=[]; O=[]
    for n in N:
        I=p.read_exr(by[n]); I=p.calm(I,by[n],near(n),P,p.indoor(FX or F[n],P)); o=ph.run(I,dict(FX or F[n],f=n,sun=p.sun_measure(I,P,cam.sun(n)))); Y.append((o@L).astype('f4')); O.append(o)
    T=[]; G=[]
    for i,(u,v) in enumerate(zip(Y,Y[1:])):
        if N[i+1]!=N[i]+1: continue
        s=pair(u,v); s=s if len(s) else np.zeros((0,4)); T.append((N[i],s)); 
    al=np.concatenate([s for _,s in T]) if T else np.zeros((0,4)); r=np.abs(al[:,3])/al[:,2]*100
    if len(al)<5: print('这一段没有平坦的地方，不量起伏'); continue
    print('时域降噪','开' if on else '关','平坦块 %d，平均亮度 %.0f；逐帧起伏 中位 %.2f%%（%.2f 码值） 90%% %.2f%% 95%% %.2f%%'%(len(al),al[:,2].mean(),np.median(r),np.median(np.abs(al[:,3])),np.percentile(r,90),np.percentile(r,95)))
    print('   逐对整体变化(码值)',' '.join(f"{n}→{n+1}:{s[:,3].mean():+.2f}" for n,s in T if len(s)))
    g=[(n,hf(y,next((s for m,s in T if m in (n,n-1)),[]))) for n,y in zip(N,Y)]; k6=[v for n,v in g if n%6==1]; o6=[v for n,v in g if n%6!=1]; print('   颗粒 每6帧那张 %s  其余 %.2f±%.2f'%(np.round(k6,2),np.mean(o6),np.std(o6)))
if mp4:
    import subprocess; h,w=O[0].shape[:2]; E=P['encode']; col=['-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']; seq=O+O[-2:0:-1]; seq=(seq*8)[:max(90,len(seq)*3)]      # 来回放三遍，够看
    q=subprocess.Popen([p.ffmpeg(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-']+col+['-c:v','libx264','-profile:v','high','-preset','fast','-b:v','14M','-maxrate','17.5M','-bufsize','14M','-g','30','-bf','1','-refs','1','-x264-params','psy=0:aq-mode=0:trellis=0:me=hex:subme=4:weightp=0:mbtree=0',mp4],stdin=subprocess.PIPE); [q.stdin.write(o.tobytes()) for o in seq]; q.stdin.close(); q.wait(); print('mp4',mp4,len(seq),'帧',round(os.path.getsize(mp4)/1e6,1),'MB')
