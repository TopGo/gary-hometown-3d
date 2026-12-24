"""量风：叶子每帧位移、转角、整段幅度。./bl run scene/work/tree/windcheck.py"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, numpy as np, time
sys.path[:0] = [ROOT_DIR + '/scene']; import importlib
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
t = time.time(); m = importlib.import_module(sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv and len(sys.argv) > sys.argv.index('--') + 1 else 'mod_tree'); m.build(); print('BUILD', round(time.time() - t, 1)); s = bpy.context.scene; dg = bpy.context.evaluated_depsgraph_get(); X = {}
fr = list(range(560, 800, 4)); T0 = 0
for f in fr + [f + .5 for f in fr[::10]] + [601, 602, 603]:
    t = time.time(); s.frame_set(int(f), subframe=f - int(f)); dg.update(); T0 += time.time() - t; M = {}
    for i in dg.object_instances:
        if i.is_instance and i.parent and i.parent.name.startswith(('tree_leaves', 'tree_fruit')): M.setdefault(i.parent.name, []).append(np.array(i.matrix_world))
    X[f] = {k: np.array(v) for k, v in M.items()}
print('每帧求值', round(T0 / len(X), 2), 's')
for k in X[600]:
    P = np.stack([X[f][k][:, :3, 3] for f in fr]); A = np.stack([X[f][k][:, :3, 1] / np.linalg.norm(X[f][k][:, :3, 1], axis=1, keepdims=True) for f in fr]); r = P - P.mean(0); d = np.linalg.norm(X[601][k][:, :3, 3] - X[600][k][:, :3, 3], axis=1) * 1000; a1, a0 = X[601][k][:, :3, 0], X[600][k][:, :3, 0]; an = np.degrees(np.arccos(np.clip((a1 * a0).sum(1) / np.linalg.norm(a1, axis=1) / np.linalg.norm(a0, axis=1), -1, 1)))
    print(k, len(P[0]), '位移幅度 mm 中位 %.1f 最大 %.1f' % (np.median(np.linalg.norm(r, axis=2).max(0)) * 1000, np.linalg.norm(r, axis=2).max() * 1000), '| 每帧 mm 中位 %.2f 95%% %.2f' % (np.median(d), np.percentile(d, 95)), '| 每帧转角 中位 %.2f 95%% %.2f 度' % (np.median(an), np.percentile(an, 95)))
