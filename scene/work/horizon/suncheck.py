"""查挡太阳：从院子、阶沿、大门、窗、柿子树冠取点，朝太阳打射线，看有没有撞到 horizon 的东西。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, math, importlib, collections
sys.path.insert(0,ROOT_DIR + '/scene')
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
import mod_horizon as H
H.build(); s=bpy.context.scene; dg=bpy.context.evaluated_depsgraph_get(); from mathutils import Vector
S=H.SUN; R=collections.OrderedDict()
def go(tag,pts):
    n=0; hit=collections.Counter()
    for p in pts:
        ok,loc,nor,idx,ob,mt=s.ray_cast(dg,Vector(p),S,distance=400.); n+=1
        if ok: hit[ob.name.split('.')[0]]+=1
    print('SUN',tag,n,'挡住',sum(hit.values()),dict(hit.most_common(6)),flush=True)
g=lambda a,b,n:[a+(b-a)*i/(n-1) for i in range(n)]
go('院子里本来晒得到的地面',[(x,y,.05) for x in g(-6.2,4.05,26) for y in g(-5.85,-1,14)])
go('老屋正面墙',[(x,-.05,z) for x in g(-5.9,5.9,40) for z in g(.2,2.5,8)])
go('大门口往屋里',[(x,.1,z) for x in g(-.7,.7,8) for z in g(.2,2.3,10)])
go('灶间窗',[(x,-.05,z) for x in g(-4.7,-3.4,10) for z in g(1.05,2.15,8)])
go('柿子树冠',[(x,y,z) for x in g(.3,4.2,9) for y in g(-8.6,-4.8,9) for z in g(1.9,5.3,8)])
go('晾衣竿',[(x,-3.5,z) for x in g(-4.9,-1.9,12) for z in g(.6,1.75,6)])
