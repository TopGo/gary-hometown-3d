"""核对风摆：每株的根部位置不许动，只许转。在云端 Blender 里跑（cloudjob.py 输出目录 swaytest.py）"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, os, zipfile, numpy as np; R = ROOT_DIR; sys.path[:0] = [R + '/scene']
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
import mod_ground as g
C = g.coll('t'); z = np.load(g.T + 'place.npz'); out = []
for s in g.SWAY:
    if s + '/p' not in z.files: continue
    me = bpy.data.meshes.new('q'); me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)]); ob = g.scatter('t_' + s, [bpy.data.objects.new('q', me)], z[s + '/p'], C, z[s + '/r'], z[s + '/s']); g.sway(ob, *g.SWAY[s]); P = z[s + '/p']; w = 0; ax = []
    for f in (1, 17, 18, 400):
        bpy.context.scene.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); M = np.array([np.array(i.matrix_world) for i in dg.object_instances if i.is_instance and i.parent and i.parent.original == ob]); w = max(w, float(np.abs(M[:, :3, 3] - P).max())); ax.append(M[:, :3, 2] / np.linalg.norm(M[:, :3, 2], axis=1, keepdims=True))
    a = lambda i, j: float(np.degrees(np.arccos(np.clip((ax[i] * ax[j]).sum(1), -1, 1))).max()); out.append(f'{s}: {len(P)} 株 根部最大位移 {w * 1000:.3f} 毫米，相邻帧最大转 {a(1, 2):.2f} 度，隔久了最大转 {max(a(0, 1), a(0, 3)):.2f} 度'); print(out[-1], flush=True)
p = sys.argv[sys.argv.index('--exr') + 1]; zf = zipfile.ZipFile(p, 'w'); zf.writestr('sway.txt', '\n'.join(out)); zf.close()
