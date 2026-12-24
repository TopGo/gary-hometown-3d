import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, time, importlib, os, math
sys.path[:0]=[ROOT_DIR+'/scene']
from mathutils import Vector
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
importlib.import_module('mod_horizon').build(); s=bpy.context.scene; T={}
F=list(range(396,426))
for f in F:
    s.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); k={}
    for i in dg.object_instances:
        n=i.parent.name if i.is_instance and i.parent else i.object.name
        if n.startswith('bam') and i.is_instance: key=(n,k.setdefault(n,0)); k[n]+=1; T.setdefault(key,[]).append(i.matrix_world@Vector((0,0,9.)))
        elif i.object.name.startswith('T_') and i.object.name.endswith('_wood') and not i.is_instance: T.setdefault((i.object.name,0),[]).append(i.matrix_world@Vector((0,0,8.)))
R={}
for (n,j),P in T.items():
    if len(P)!=len(F): print('PROF 数量对不上',n,j,len(P)); continue
    v=[(b-a).length for a,b in zip(P,P[1:])]; ac=[((c-b)-(b-a)).length for a,b,c in zip(P,P[1:],P[2:])]; q=R.setdefault(n,[0,0,0,0]); q[0]=max(q[0],max(v)); q[1]=max(q[1],max(ac)); q[2]=max(q[2],max((p-P[0]).length for p in P)); q[3]+=1
for n,q in sorted(R.items()): 
    if q[2]>1e-5: print(f'PROF {n:14s} {q[3]:3d} 株 每帧最多动 {q[0]*100:.2f} 厘米 每帧速度变化 {q[1]*100:.3f} 厘米 一秒内摆幅 {q[2]*100:.1f} 厘米')
print('PROF 静止的树',sum(1 for q in R.values() if q[2]<=1e-5))
