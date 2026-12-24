"""逐帧量叶子、果子、枝条离镜头最近多远（含风的余量由阈值留）。check_clear.py [tree.npz]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, json, sys
from scipy.spatial import cKDTree
D = ROOT_DIR + '/scene/tex/tree'; d = np.load(sys.argv[1] if len(sys.argv) > 1 else D + '/tree.npz'); F = json.load(open(ROOT_DIR + '/scene/camera.json'))['frames']; cam = np.array([f['p'] for f in F])
v = np.load(D + '/leaf_m00_lo.npz')['v']; v = v[::3]; near = np.where(d['leaf_d'] < 1.0)[0]; q = d['leaf_q'][near]; s = d['leaf_s'][near]; w, x, y, z = q.T
R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1), np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
P = np.einsum('nij,nkj->nki', R, v[None] * s[:, None]) + d['leaf_p'][near][:, None]; L = P.reshape(-1, 3); own = np.repeat(near, len(v)); t = cKDTree(L); dist, i = t.query(cam); fr, fi = cKDTree(d['fruit_p'] - [0, 0, .036]).query(cam); wd, _ = cKDTree(d['pos']).query(cam)
print('叶子最近 %.3f 米（第 %d 帧，叶 %d）；果子最近 %.3f（第 %d 帧）；枝条最近 %.3f（第 %d 帧）' % (dist.min(), dist.argmin() + 1, own[i[dist.argmin()]], fr.min() - .036, fr.argmin() + 1, wd.min(), wd.argmin() + 1))
for a, b in ((555, 660), (660, 685), (685, 730), (730, 800), (800, 900), (900, 1020)): print(f'帧 {a}-{b}: 叶 {dist[a - 1:b].min():.3f}  果 {fr[a - 1:b].min() - .036:.3f}  枝 {wd[a - 1:b].min():.3f}')
bad = np.unique(own[np.concatenate(t.query_ball_point(cam, .35)).astype(int)]) if dist.min() < .35 else []; print('小于 0.35 米的叶子', list(bad))
