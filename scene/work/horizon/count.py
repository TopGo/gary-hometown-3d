"""数面：不靠求值后的临时网格（指针会重用，数不准），直接按原型网格 × 取用次数算。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, importlib, os, numpy as np, collections
sys.path[:0]=[ROOT_DIR+'/scene']
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
importlib.import_module('mod_horizon').build(); G=bpy.data.collections['horizon'].all_objects
def tris(me):
    n=np.zeros(len(me.polygons),'i'); me.polygons.foreach_get('loop_total',n); return int((n-2).sum())
T={}; uq={}; inst=0; exp=0; by=collections.Counter(); plain=0
def tr(me):
    if me.name not in T: T[me.name]=tris(me)
    return T[me.name]
for o in G:
    if o.type!='MESH': continue
    a=o.data.attributes.get('pick')
    if a is not None and o.modifiers.get('inst'):
        k=np.zeros(len(a.data),'i'); a.data.foreach_get('value',k); src=sorted(bpy.data.collections[o.name.split('.')[0]+'_src'].objects,key=lambda x:x.name); c=np.bincount(k,minlength=len(src)); e=0
        for q,ob in zip(c,src):
            if q: uq[ob.data.name]=tr(ob.data); e+=int(q)*tr(ob.data)
        inst+=int(c.sum()); exp+=e; by[o.name.split('_lv')[0].rstrip('0123456789')]+=e
    else: uq[o.data.name]=tr(o.data); exp+=tr(o.data); plain+=1
print(f'PROF 物体 {plain} 实例 {inst} 独立网格 {len(uq)} 独立三角面 {sum(uq.values())} 展开 {exp/1e6:.1f}M'); print('PROF 展开最多', [(k,round(v/1e6,1)) for k,v in by.most_common(8)]); print('PROF 独立最多', sorted(((v,k) for k,v in uq.items()),reverse=True)[:8])
