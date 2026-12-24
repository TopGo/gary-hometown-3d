"""院子地面合成器的底层：区域、噪声、扫描图取样、折线距离。只用 numpy（云端 Blender 自带的 Python 就能跑）。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, os, functools, math
SCAN = os.environ.get('GSCAN', ROOT_DIR + '/scene/work/ground/src/npy')
DITCH = (-1.16, -.945)                         # 檐口滴水线下的浅明沟
class Reg:
    """像素栅格：第 0 行是北边(y1)。px 每像素多少米"""
    def __init__(s, x0, x1, y0, y1, w, h):
        s.x0, s.x1, s.y0, s.y1, s.w, s.h = x0, x1, y0, y1, w, h; s.px = (x1 - x0) / w; s.py = (y1 - y0) / h
        s.X, s.Y = np.meshgrid((x0 + (np.arange(w) + .5) * s.px).astype('f4'), (y1 - (np.arange(h) + .5) * s.py).astype('f4')) if w * h < 4e6 else (None, None)
    def sub(s, i0, i1, j0, j1): return Reg(s.x0 + i0 * s.px, s.x0 + i1 * s.px, s.y1 - j1 * s.py, s.y1 - j0 * s.py, i1 - i0, j1 - j0)
    @staticmethod
    def pts(X, Y, px=.004): s = Reg.__new__(Reg); s.X = np.atleast_2d(np.asarray(X, 'f4')); s.Y = np.atleast_2d(np.asarray(Y, 'f4')); s.h, s.w = s.X.shape; s.px = s.py = px; return s
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lin(c): c = np.asarray(c, 'f4'); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype('f4')
def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-7), 1 / 2.4) - .055)
LUT = lin(np.arange(256) / 255.).astype('f4')
def _tap(im, u, v):
    """双线性取样，环绕"""
    N = im.shape[0]; i = np.floor(u); j = np.floor(v); fu = (u - i).astype('f4'); fv = (v - j).astype('f4'); i = i.astype('i4') % N; j = j.astype('i4') % N; i1 = (i + 1) % N; j1 = (j + 1) % N; F = im.reshape((N * N,) + im.shape[2:]); o = 0.
    for w, a in (((1 - fu) * (1 - fv), j * N + i), (fu * (1 - fv), j * N + i1), ((1 - fu) * fv, j1 * N + i), (fu * fv, j1 * N + i1)):
        t = np.take(F, a.ravel(), axis=0).reshape(a.shape + F.shape[1:]); t = LUT[t] if t.dtype == np.uint8 else ((t.astype('f4') - 32768) / 4000. if t.dtype == np.uint16 else t); o = o + t * (w[..., None] if t.ndim == 3 else w)
    return o
# ---------- 噪声：256 格随机数先平滑放大 8 倍，再双线性取 ----------
def _mk():
    a = np.random.default_rng(20261003).random((256, 256)).astype('f4') * 2 - 1; t = np.arange(8) / 8.; W = np.stack([(-t + 2 * t ** 2 - t ** 3) / 2, (2 - 5 * t ** 2 + 3 * t ** 3) / 2, (t + 4 * t ** 2 - 3 * t ** 3) / 2, (-t ** 2 + t ** 3) / 2], 0).astype('f4')
    b = sum(np.roll(a, 1 - k, 1)[:, :, None] * W[k] for k in range(4)).reshape(256, 2048); return sum(np.roll(b, 1 - k, 0)[:, None, :] * W[k][None, :, None] for k in range(4)).reshape(2048, 2048).astype('f4')
_N8 = _mk()
def vn(r, f, k=0): a = .7 * k + .3; c, s = math.cos(a), math.sin(a); return _tap(_N8, ((r.X * c + r.Y * s) * f + 37.7 * k + 511.3) * 8, ((-r.X * s + r.Y * c) * f + 91.1 * k + 505.9) * 8)
def fbm(r, f, o=4, k=0, g=.5):
    z = 0.; a = 1.; t = 0.
    for i in range(o):
        if i and 1 / f < 2 * r.px: break
        z = z + a * vn(r, f, k * 13 + i); t += a * a; a *= g; f *= 2.07
    return z / math.sqrt(t) * 1.55                        # 大约 ±1
@functools.lru_cache(maxsize=64)
def _cell(k): return np.random.default_rng(900 + k).random((3, 512 * 512)).astype('f4')
def cells(r, f, k=0, jit=.9):
    """格子点：最近距离 F1、第二近 F2、编号(0–1)、朝最近点的向量。距离单位=格子"""
    u = r.X * f + 13.7 * k + 500; v = r.Y * f + 7.9 * k + 500; iu = np.floor(u).astype('i4'); iv = np.floor(v).astype('i4'); fu = (u - iu).astype('f4'); fv = (v - iv).astype('f4'); f1 = np.full(u.shape, 9., 'f4'); f2 = f1.copy(); idv = np.zeros(u.shape, 'f4'); dx = idv.copy(); dy = idv.copy(); ra = _cell(k)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            q = ((iv + b) & 511) * 512 + ((iu + a) & 511); ex = fu - a - .5 - (ra[0][q] - .5) * jit; ey = fv - b - .5 - (ra[1][q] - .5) * jit; d = np.sqrt(ex * ex + ey * ey); m = d < f1; f2 = np.where(m, f1, np.minimum(f2, d)); f1 = np.where(m, d, f1); idv = np.where(m, ra[2][q], idv); dx = np.where(m, ex, dx); dy = np.where(m, ey, dy)
    return f1, f2, idv, dx, dy
# ---------- 扫描贴图 ----------
@functools.lru_cache(maxsize=128)
def _load(name, kind, n): p = f'{SCAN}/{name}_{kind}_{n}.npy'; return np.load(p, mmap_mode='r')
@functools.lru_cache(maxsize=64)
def avg(name): return LUT[np.array(_load(name, 'diff', 256))].reshape(-1, 3).mean(0)
def scan(r, name, kind='diff', size=2., rot=0., off=(0., 0.)):
    n = 2048
    while n > 256 and size / n < r.px * .75: n //= 2
    c, s = math.cos(rot), math.sin(rot); return _tap(_load(name, kind, n), ((r.X * c + r.Y * s) / size + off[0] + 8) * n, ((-r.X * s + r.Y * c) / size + off[1] + 8) * n)
def lum(c): return c @ np.array([.2126, .7152, .0722], 'f4')
def tone(c, mean, sat=1., con=1., ref=None):
    """把扫描图的平均色搬到 mean（线性），保留它自己的起伏；con 调起伏强弱。ref 是整张图的平均色"""
    m = np.asarray(ref, 'f4') if ref is not None else c.reshape(-1, 3).mean(0); k = c / m; l = lum(k)[..., None]; k = l + (k - l) * sat; k = np.power(np.maximum(k, 1e-3), con); return (k * np.asarray(mean, 'f4')).astype('f4')
def mixc(a, b, m): m = m[..., None] if np.ndim(m) == 2 else m; return a + (b - a) * m
def blur(a, r, s):
    k = s / r.px
    if k < .35: return a
    R = int(math.ceil(k * 2.6)); w = np.exp(-.5 * (np.arange(-R, R + 1) / k) ** 2); w = (w / w.sum()).astype('f4')
    for ax in (0, 1):
        p = np.pad(a, [(R, R) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge'); n = a.shape[ax]; o = np.zeros_like(a, 'f4')
        for i, q in enumerate(w): o += q * (p[i:i + n] if ax == 0 else p[:, i:i + n])
        a = o
    return a
# ---------- 折线 ----------
def _frac(p0, p1, seed, rough=.18, step=.006):
    """两点之间的断裂线：中点位移"""
    rg = np.random.default_rng(seed); P = [np.array(p0, 'f8'), np.array(p1, 'f8')]
    while np.linalg.norm(P[1] - P[0]) > step:
        Q = [P[0]]
        for a, b in zip(P, P[1:]): d = b - a; L = np.hypot(*d); n = np.array([-d[1], d[0]]) / max(L, 1e-9); Q += [(a + b) / 2 + n * rg.normal(0, rough * L * .5) + d * rg.normal(0, .06), b]
        P = Q; rough *= .93
    return np.array(P)
def _segd(X, Y, a, b, wa, wb, d, w):
    for k in range(len(a)):
        ex, ey = b[k] - a[k]; q = max(ex * ex + ey * ey, 1e-12); px = X - a[k][0]; py = Y - a[k][1]; t = np.clip((px * ex + py * ey) / q, 0, 1); e = np.hypot(px - t * ex, py - t * ey); m = e < d; d = np.where(m, e, d)
        if w is not None: w = np.where(m, wa[k] + (wb[k] - wa[k]) * t, w)
    return d, w
def side_of(r, polys, lim=.2):
    """每个像素在最近那条折线的左边(+1)还是右边(-1)，以及那是第几条"""
    D = np.full(r.X.shape, lim, 'f4'); S = np.zeros_like(D); I = np.full(r.X.shape, -1, 'i4')
    for n, p in enumerate(polys):
        p = np.asarray(p); p = p[::4] if len(p) > 12 else p
        if p[:, 0].max() < r.X.min() - lim or p[:, 0].min() > r.X.max() + lim or p[:, 1].max() < r.Y.min() - lim or p[:, 1].min() > r.Y.max() + lim: continue
        for a, b in zip(p[:-1], p[1:]):
            if max(a[0], b[0]) < r.X.min() - lim or min(a[0], b[0]) > r.X.max() + lim or max(a[1], b[1]) < r.Y.min() - lim or min(a[1], b[1]) > r.Y.max() + lim: continue
            ex, ey = b - a; q = max(ex * ex + ey * ey, 1e-12); px = r.X - a[0]; py = r.Y - a[1]; t = np.clip((px * ex + py * ey) / q, 0, 1); e = np.hypot(px - t * ex, py - t * ey); m = e < D; D = np.where(m, e, D); S = np.where(m, np.sign(ex * py - ey * px), S); I = np.where(m, n, I)
    return S, I
def dist(r, polys, lim=.4, widths=None, fine=.03):
    """到一组折线的距离（米，超过 lim 就截断）；给了 widths 就同时返回最近处的宽。分小块、先粗后细，折线再密也不慢"""
    D = np.full(r.X.shape, lim, 'f4'); W = np.zeros_like(D) if widths is not None else None; P = [(np.asarray(p, 'f8'), None if widths is None else np.broadcast_to(widths[i], (len(p),))) for i, p in enumerate(polys)]; B = 96
    segs = [(p[:-1], p[1:], None if w is None else w[:-1], None if w is None else w[1:]) for p, w in P]; cs = []
    for p, w in P: L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; k = max(2, int(L[-1] / .02) + 1); ix = np.unique(np.searchsorted(L, np.linspace(0, L[-1], k)).clip(0, len(p) - 1)); q = p[ix]; cs.append((q[:-1], q[1:], None if w is None else w[ix][:-1], None if w is None else w[ix][1:]))
    def cull(S, x0, x1, y0, y1, m):
        out = [[], [], [], []]
        for a, b, wa, wb in S:
            k = (np.maximum(a[:, 0], b[:, 0]) > x0 - m) & (np.minimum(a[:, 0], b[:, 0]) < x1 + m) & (np.maximum(a[:, 1], b[:, 1]) > y0 - m) & (np.minimum(a[:, 1], b[:, 1]) < y1 + m)
            if k.any(): out[0].append(a[k]); out[1].append(b[k]); out[2].append(wa[k] if wa is not None else np.zeros(k.sum())); out[3].append(wb[k] if wb is not None else np.zeros(k.sum()))
        return [np.concatenate(o) for o in out] if out[0] else None
    for j in range(0, r.h, B):
        for i in range(0, r.w, B):
            s = np.s_[j:j + B, i:i + B]; X, Y = r.X[s], r.Y[s]; bb = (X.min(), X.max(), Y.min(), Y.max()); c = cull(cs, *bb, lim)
            if c is None: continue
            d = D[s]; w = None if W is None else W[s]; d, w = _segd(X, Y, *c, d, w)
            if d.min() < fine:
                c = cull(segs, *bb, fine * 1.3); 
                if c is not None: nr = d < fine; d2, w2 = _segd(X, Y, *c, np.full(X.shape, 9., 'f4'), None if W is None else np.zeros(X.shape, 'f4')); d = np.where(nr & (d2 < 9), d2, d); w = None if W is None else np.where(nr & (d2 < 9), w2, w)
            D[s] = d
            if W is not None: W[s] = w
    return D if W is None else (D, W)
def cover(d, w, px): """宽 w 的线在像素里的覆盖率"""; return np.clip((w / 2 - d) / px + .5, 0, 1) * np.minimum(1, w / px)
