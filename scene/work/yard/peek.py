"""布形状快看：peek.py 出图.jpg 帧号 名字…   从檐下机位用简单逆光明暗画出来"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, sys
O = ROOT_DIR + '/scene/tex/yard/'; out, fr, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
cam = np.array([.08, -1.24, 1.51]); look = np.array([-3.1, -3.6, 1.2]); fov = 46.; W, H = 1500, 844
f = look - cam; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); k = W / 2 / np.tan(np.radians(fov / 2)); sun = np.array([.468, -.749, .469]); P = []; im = np.full((H, W, 3), 210, 'u1')
for n in names:
    z = np.load(O + f'cloth_{n}.npz'); V = z['mean'].astype('f8'); V = V + np.tensordot(z['coef'][min(fr, len(z['coef']) - 1)], z['modes'].astype('f8'), 1) if 'modes' in z else V; F = z['faces']; tex = cv2.imread(O + f'{n}_c.jpg'); uvl = z['luv'].reshape(len(F), -1, 2) if 'luv' in z else z['uv'][F]; uc = uvl.mean(1); col = tex[np.clip(((1 - uc[:, 1]) * tex.shape[0]).astype(int), 0, tex.shape[0] - 1), np.clip((uc[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)].astype('f8') if tex is not None else np.full((len(F), 3), 180.)
    e = V[F]; N = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; c = e.mean(1); vd = cam - c; N[(N * vd).sum(1) < 0] *= -1; s = N @ sun; sh = np.where(s > 0, .35 + .65 * s, .35 + .60 * -s); d = e - cam; zc = d @ f; x = (d @ r) / zc * k + W / 2; y = H / 2 - (d @ u) / zc * k; P += [(zz, np.stack([xx, yy], 1), cc * ss) for zz, xx, yy, cc, ss in zip(zc.mean(1), x, y, col, sh)]
for _, p, c in sorted(P, key=lambda t: -t[0]): cv2.fillConvexPoly(im, (p * 16).round().astype('i4'), tuple(float(v) for v in np.clip(c, 0, 255)), cv2.LINE_AA, 4)
cv2.imwrite(out, im)
