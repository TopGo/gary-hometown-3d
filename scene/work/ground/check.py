import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, time, importlib.util; R=ROOT_DIR; sys.path[:0]=[R+'/scene']
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
a=sys.argv[sys.argv.index('--')+1:]; sp=importlib.util.spec_from_file_location('mod_ground', a[0] if a else R+'/scene/mod_ground.py'); g=importlib.util.module_from_spec(sp); t=time.time(); sp.loader.exec_module(g); g.build(); print('BUILD',round(time.time()-t,1),'s')
print('gz', g.ground_z(0.,-2.), g.ground_z(1.,-6.), g.ground_z(-4.,-7.2), 'edge', g.y_edge(0.))
u=sum(len(m.polygons) for m in bpy.data.meshes); inst=0; tri=0
dg=bpy.context.evaluated_depsgraph_get()
for i in dg.object_instances:
    if i.is_instance: inst+=1; tri+=len(i.object.data.polygons)
print('网格面(不重复)',u,'实例',inst,'实例展开面',tri,'物体',len(bpy.data.objects)); print('图',sum(i.size[0]*i.size[1] for i in bpy.data.images)/1e6,'M像素',len(bpy.data.images))
