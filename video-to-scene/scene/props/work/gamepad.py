"""手柄机身：距离场拼出圆润外形，取等值面存成 tex/gamepad_body.npz（V, F）；鼠标外壳同法存 tex/mouse_body.npz。只跑一次。"""
import numpy as np, os; from skimage.measure import marching_cubes
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tex', '')
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k); smax = lambda a, b, k: -smin(-a, -b, k); ln = lambda *v: np.sqrt(sum(x * x for x in v))
def rbox(p, c, h, r): q = [np.abs(p[i] - c[i]) - h[i] + r for i in range(3)]; return ln(*[np.maximum(x, 0) for x in q]) + np.minimum(np.maximum.reduce(q), 0) - r
def ell(p, c, r): q = [(p[i] - c[i]) / r[i] for i in range(3)]; k0 = ln(*q); k1 = ln(*[q[i] / r[i] for i in range(3)]); return k0 * (k0 - 1) / (k1 + 1e-9)
def cone(p, a, b, ra, rb): a, b = np.array(a), np.array(b); d = b - a; t = np.clip(sum((p[i] - a[i]) * d[i] for i in range(3)) / d.dot(d), 0, 1); return ln(*[p[i] - a[i] - d[i] * t for i in range(3)]) - (ra + (rb - ra) * t)
def pad(p):
    p = [np.abs(p[0]), p[1], p[2]]; s = rbox(p, (0, .0170, .0275), (.055, .0270, .0125), .0110); s = smin(s, ell(p, (.047, .0200, .0275), (.0320, .0290, .0145)), .010); s = smin(s, cone(p, (.0525, .004, .0256), (.0645, -.0360, .0182), .0200, .0148), .018)
    s = smin(s, rbox(p, (.0455, .0330, .0185), (.0165, .0115, .0125), .006), .005)      # 扳机座
    s = smax(s, p[2] - (.0400 - .55 * np.maximum(0, -.004 - p[1]) ** 1.45 - .45 * p[0] ** 2), .0085); s = smax(s, -ell(p, (0, -.0330, .0255), (.0365, .0215, .046)), .008); return smax(s, p[1] - .0445, .006)
def bumper(p):      # 贴着机身的肩键：机身往外鼓一点，再圈出一块
    return smax(smax(pad(p) - .0021, -(pad(p) + .0035), .001), rbox(p, (.0430, .0440, .0322), (.0225, .0130, .0050), .0035), .0014)
def trigger(p):
    a = .56; y, z = p[1] - .0470, p[2] - .0165; q = [p[0], y * np.cos(a) + z * np.sin(a), -y * np.sin(a) + z * np.cos(a)]; s = rbox(q, (.0455, .0018, -.0005), (.0126, .0062, .0126), .0060); s = smin(s, rbox(p, (.0455, .0400, .0205), (.0122, .0100, .0068), .004), .006); return smax(s, p[2] - .0272 - .0, .0015)
def mouse(p):
    s = ell(p, (0, -.004, .004), (.0325, .0600, .0345)); s = smax(s, np.abs(p[0]) - .0290 - 1.6 * (p[1] + .008) ** 2, .010); s = smax(s, np.abs(p[1]) - .0545, .010); s = smax(s, -(cone([np.abs(p[0]), p[1], p[2]], (.0445, -.030, .012), (.0445, .030, .010), .0165, .0165)), .004); return s
def out(name, f, lo, hi, st):
    ax = [np.arange(lo[i], hi[i] + st, st) for i in range(3)]; G = np.meshgrid(*ax, indexing='ij'); v, F, _, _ = marching_cubes(f(G), 0., spacing=(st,) * 3); v = v + np.array(lo); e = 1e-5
    for _ in range(4): P = [v[:, i] for i in range(3)]; d = f(P); g = np.stack([(f([P[j] + (e if j == i else 0) for j in range(3)]) - f([P[j] - (e if j == i else 0) for j in range(3)])) / (2 * e) for i in range(3)], 1); v = v - g * (d / ((g ** 2).sum(1) + 1e-9))[:, None] * .8
    P = [v[:, i] for i in range(3)]; g = np.stack([(f([P[j] + (3e-4 if j == i else 0) for j in range(3)]) - f([P[j] - (3e-4 if j == i else 0) for j in range(3)])) for i in range(3)], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    np.savez_compressed(D + name, V=v.astype('f4'), F=F.astype('i4'), N=g.astype('f4')); print(name, len(v), len(F), v.min(0), v.max(0))
out('gamepad_body.npz', pad, (-.092, -.062, -.004), (.092, .052, .048), .0036); out('mouse_body.npz', mouse, (-.038, -.062, -.012), (.038, .062, .044), .0026)
out('gamepad_lb.npz', bumper, (.016, .024, .022), (.070, .052, .042), .0026); out('gamepad_lt.npz', trigger, (.029, .026, -.002), (.062, .064, .032), .0026)
