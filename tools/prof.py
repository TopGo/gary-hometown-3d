"""逐模块量「换一帧」要多久：prof.py -- <blend 或空> 。对每个有动画/几何节点时间的集合单独计时。"""
import bpy, sys, os, time
R = os.environ.get('HOMETOWN_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/scene', R + '/tools']
import assemble as A
av = sys.argv[sys.argv.index('--') + 1:]
A.assemble(None, 8, (320, 180), True); s = bpy.context.scene
vl = s.view_layers[0]
def t3(a=600, n=4):
    s.frame_set(a); t = time.time()
    for k in range(1, n + 1): s.frame_set(a + k)
    return (time.time() - t) / n
base = t3(); print(f'NOTE 全场景换帧 {base:.2f}s', flush=True)
tops = [c for c in s.collection.children]
for c in tops: vl.layer_collection.children[c.name].exclude = True
e = t3(); print(f'NOTE 空场景 {e:.2f}s', flush=True)
for c in tops:
    lc = vl.layer_collection.children[c.name]; lc.exclude = False; d = t3(); n = sum(1 for o in c.all_objects); print(f'NOTE {c.name:20s} {d:.2f}s  objects {n}', flush=True); lc.exclude = True
if '--exr' in av:
    s.render.filepath = av[av.index('--exr') + 1]; s.render.image_settings.file_format = 'OPEN_EXR'; s.render.use_file_extension = False; s.cycles.samples = 1; bpy.ops.render.render(write_still=True)
