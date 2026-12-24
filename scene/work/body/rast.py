"""小光栅器：numba z-buffer，快速看形（不占 Blender 队列）。"""
import numpy as np, numba as nb, cv2, math
@nb.njit(cache=True)
def _ras(P, T, W, H, zb, ib, bu, bv):
    for t in range(T.shape[0]):
        a, b, c = P[T[t,0]], P[T[t,1]], P[T[t,2]]
        if a[2] < .01 or b[2] < .01 or c[2] < .01: continue
        x0 = max(int(min(a[0], b[0], c[0])), 0); x1 = min(int(max(a[0], b[0], c[0])) + 1, W - 1); y0 = max(int(min(a[1], b[1], c[1])), 0); y1 = min(int(max(a[1], b[1], c[1])) + 1, H - 1)
        d = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        if abs(d) < 1e-12: continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5
                u = ((px-a[0])*(c[1]-a[1]) - (py-a[1])*(c[0]-a[0])) / d; v = ((b[0]-a[0])*(py-a[1]) - (b[1]-a[1])*(px-a[0])) / d
                if u < -1e-6 or v < -1e-6 or u + v > 1 + 1e-6: continue
                iz = (1-u-v)/a[2] + u/b[2] + v/c[2]
                if iz > zb[y, x]: zb[y, x] = iz; ib[y, x] = t; bu[y, x] = u; bv[y, x] = v
def tri(F):
    F = np.asarray(F)
    if F.shape[1] == 3: return F, np.arange(len(F))
    return np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]), np.concatenate([np.arange(len(F))] * 2)
def render(meshes, cam, look, fov=40, W=1000, H=700, up=(0, 0, 1), sun=(.45, -.6, .66), out=None, ss=2, bg=.35, smooth=True):
    """meshes: [(V, F(quad/tri), color(3) 或 每面颜色)]"""
    W0, H0 = W, H; W *= ss; H *= ss; cam = np.array(cam, float); f = np.array(look, float) - cam; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    k = W / 2 / math.tan(math.radians(fov) / 2); sun = np.array(sun, float); sun /= np.linalg.norm(sun)
    VS, TS, CS, NS = [], [], [], []; o = 0
    for V, F, C in meshes:
        V = np.asarray(V, float); T, idx = tri(F); a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; n = np.cross(b - a, c - a); vn = np.zeros_like(V)
        for j in range(3): np.add.at(vn, T[:, j], n)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-15; C = np.asarray(C, float); CS.append(np.broadcast_to(C, (len(T), 3)) if C.ndim == 1 else C[idx]); VS.append(V); NS.append(vn); TS.append(T + o); o += len(V)
    V = np.concatenate(VS); T = np.concatenate(TS).astype(np.int64); C = np.concatenate(CS); N = np.concatenate(NS); d = V - cam; z = d @ f; P = np.stack([W / 2 + k * (d @ r) / z, H / 2 - k * (d @ u) / z, z], 1)
    zb = np.zeros((H, W)); ib = np.full((H, W), -1, np.int64); bu = np.zeros((H, W)); bv = np.zeros((H, W)); _ras(P, T, W, H, zb, ib, bu, bv); m = ib >= 0; t = ib[m]; uu, vv = bu[m][:, None], bv[m][:, None]
    za, zb_, zc = P[T[t, 0], 2][:, None], P[T[t, 1], 2][:, None], P[T[t, 2], 2][:, None]; wa, wb, wc = (1 - uu - vv) / za, uu / zb_, vv / zc; ws = wa + wb + wc
    n = (N[T[t, 0]] * wa + N[T[t, 1]] * wb + N[T[t, 2]] * wc) / ws; pos = (V[T[t, 0]] * wa + V[T[t, 1]] * wb + V[T[t, 2]] * wc) / ws; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15; vd = cam - pos; vd /= np.linalg.norm(vd, axis=1, keepdims=True)
    fl = np.sign((n * vd).sum(1, keepdims=True)); n = n * fl; l = np.clip(n @ sun, 0, 1); h = sun + vd; h /= np.linalg.norm(h, axis=1, keepdims=True); sp = np.clip((n * h).sum(1), 0, 1) ** 30 * .12
    im = np.full((H, W, 3), bg); im[m] = C[t] * (.28 + .16 * n[:, 2:3] + .75 * l[:, None]) + sp[:, None]
    e = 1 / np.maximum(zb, 1e-9); edge = np.abs(e[1:, 1:] - e[:-1, :-1]) > .012; im[1:, 1:][edge & m[1:, 1:]] *= .6
    im = cv2.resize(np.clip(im, 0, 1), (W0, H0), interpolation=cv2.INTER_AREA); im = (np.clip(im, 0, 1) ** (1 / 2.2) * 255).astype('u1')
    if out: cv2.imwrite(out, im[..., ::-1])
    return im
