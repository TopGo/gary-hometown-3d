import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys; R=ROOT_DIR; sys.path[:0]=[R+'/scene']
import bpy
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
import mod_house_in as m; from lib.core import *; C=coll('house_in'); m._curtain(C); s=bpy.context.scene; ob=bpy.data.objects['hi_curtain']
for f in (1,30,60,1240,1241,1242): s.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); e=ob.evaluated_get(dg); print('SWAY',f,round(ob.data.shape_keys.key_blocks['sway'].value,4), [round(x,4) for x in e.data.vertices[60].co])
print('images missing', [i.filepath for i in bpy.data.images if i.source=='FILE' and not i.has_data and i.size[0]==0])
