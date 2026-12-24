"""红网兜：几个柿子把网绷出鼓包。求「果子 + 收口」的凸包，再往果子之间塌一点，网绳沿两个方向斜着走，存折线。原点在钉子。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np
from scipy.spatial import ConvexHull
O = ROOT_DIR + '/scene/tex/yard/'; q = np.random.default_rng(4)
B = np.array([(-.040, .000, -.345, .038), (.036, .014, -.350, .040), (-.004, -.034, -.352, .036), (.002, .040, -.340, .037), (-.022, .006, -.282, .037), (.030, -.010, -.286, .036), (.002, .012, -.228, .034)])
d = q.normal(size=(500, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; n1 = np.linspace(0, 6.283, 24, endpoint=False); neck = np.stack([.007 * np.cos(n1), .007 * np.sin(n1), np.full(24, -.105)], 1)
P = np.concatenate([b[:3] + d * (b[3] + .0016) for b in B] + [neck]); E = ConvexHull(P).equations; zb = P[:, 2].min() + 1e-4; ax0 = B[:4, :2].mean(0)
def cen(z): return np.array([0., 0.]) + ax0 * np.clip((-.105 - z) / .22, 0, 1)
def rad(z, th):
    c = cen(z); u = np.array([np.cos(th), np.sin(th)]); den = E[:, 0] * u[0] + E[:, 1] * u[1]; num = -(E[:, 3] + E[:, 2] * z + E[:, 0] * c[0] + E[:, 1] * c[1]); m = den > 1e-6; R = (num[m] / den[m]).min(); un = 0.
    for b in B:                                                                # 果子本身在这个方向上的表面
        o = np.array([c[0] - b[0], c[1] - b[1]]); s = (b[3] + .0016) ** 2 - (z - b[2]) ** 2 - o @ o + (o @ u) ** 2
        if (b[3] + .0016) ** 2 > (z - b[2]) ** 2 and s > 0: un = max(un, -(o @ u) + np.sqrt(s))
    return max(un, R - .30 * (R - max(un, R * .55)))                            # 果子之间的网往里塌一点
TH = np.linspace(0, 2 * np.pi, 73); Z = np.concatenate([np.linspace(-.105, zb + .012, 46), [zb + .006, zb + .002, zb]]); G = np.array([[np.r_[cen(z) + max(0, rad(z, t)) * np.array([np.cos(t), np.sin(t)]), z] for t in TH] for z in Z]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1))]; L /= L[-1]
def at(t, th): i = np.interp(t, L, np.arange(len(L))); j = (th % (2 * np.pi)) / (2 * np.pi) * 72; a, b = int(min(i, len(L) - 2)), int(min(j, 71)); u, v = i - a, j - b; return (G[a, b] * (1 - v) + G[a, b + 1] * v) * (1 - u) + (G[a + 1, b] * (1 - v) + G[a + 1, b + 1] * v) * u
S = []; K = 17
for sg in (-1, 1):
    for k in range(K): t0 = 2 * np.pi * (k + q.normal(0, .05)) / K; S.append([at(t, t0 + sg * 2.35 * t + .02 * np.sin(t * 40 + k)) for t in np.linspace(0, 1, 44)])
np.savez(O + 'netbag.npz', s=np.array(S, 'f4'), balls=B.astype('f4')); print('网兜', np.array(S).shape, G.reshape(-1, 3).min(0).round(3), G.reshape(-1, 3).max(0).round(3))
