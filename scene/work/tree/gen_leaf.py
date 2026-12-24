"""画柿子叶：真轮廓网格 + 两张 RGBA 遮罩（颜色在着色器里按每片叶子的随机数现调）。
  A：R 叶脉  G 变色先后  B 斑的先后  A 焦边先后      B：R 高低  G 斑驳  B 透光系数  A 虫洞/缺口/叶缘的镶边
长度单位：叶片长 = 1（1 = 12.5 厘米）；贴图横向盖 0.75、纵向盖 1。  gen_leaf.py [m|h|all] """
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, os, cv2, time
from scipy import ndimage as ndi
from scipy.spatial import cKDTree, Delaunay
from scipy.interpolate import PchipInterpolator as PC
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
O = ROOT_DIR + '/scene/tex/tree'; WX = .75; LM = .125
MESH_ONLY = 'meshonly' in sys.argv      # 只改形状时用：贴图不动
def sst(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def fbm(rng, H, W, cell, octv=4, rough=.55):
    """值噪声，cell 是最粗一层的格子大小（叶长单位）"""
    out = np.zeros((H, W), 'f4'); a = 1.
    for o in range(octv):
        c = cell / 2 ** o; n = c * H
        if n < 1.5: break
        gh, gw = int(H / n) + 5, int(W / n) + 5; g = rng.uniform(-1, 1, (gh, gw)).astype('f4'); oy, ox = rng.uniform(1, 2, 2); M = np.float32([[1 / n, 0, ox], [0, 1 / n, oy]])
        out += a * cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); a *= rough
    return out
def rank01(x, m): 
    s = np.sort(x[m][::7]); return np.interp(x, s, np.linspace(0, 1, len(s))).astype('f4')
_U = [0, .015, .04, .08, .14, .22, .32, .42, .5, .6, .7, .79, .85, .89, .92, .945, .97, .985, 1]
def BASE(acu, cun):
    """半宽轮廓：acu 0 钝尖 – 1 长尾尖；cun 0 圆基部 – 1 楔形基部"""
    r = np.array([.02, .115, .27, .47, .67, .84, .95, .995, 1., .985, .915, .775, .62, .47, .345, .235, .12, .06, 0.]); a = np.array([.012, .05, .14, .29, .50, .725, .90, .985, 1., .985, .905, .74, .53, .335, .195, .115, .06, .032, 0.])
    b = np.array(_U) < .5; w = np.where(b, cun, acu); return PC(_U, r * (1 - w) + a * w)
def make(a, dry=None):
    cv2.setNumThreads(2)
    idx, H, hero, P = a; W = int(H * WX); rng = np.random.default_rng(P['seed']); t0 = time.time(); px = 1 / H
    y = (np.arange(H) + .5) / H; x = ((np.arange(W) + .5) / W - .5) * WX; X, Y = np.meshgrid(x, y); X = X.astype('f4'); Y = Y.astype('f4')
    # ---- 轮廓 ----
    bow, tip = P.get('bow', rng.uniform(-.018, .018)), P.get('tip', rng.uniform(-.03, .03)); xm = lambda v: bow * np.sin(np.pi * v) + tip * np.clip((v - .78) / .22, 0, 1) ** 2
    e = np.log(.5) / np.log(P['wide']); yy = np.linspace(0, 1, 801); ws = []; prof = BASE(P.get('acu', rng.uniform(.5, 1.05)), P.get('cun', rng.uniform(.0, .9)))
    for s in (0, 1):
        f = prof(yy ** e); k = np.arange(1, 9); w = sum(rng.normal(0, 1) * np.sin(2 * np.pi * (j + rng.uniform(-.3, .3)) * yy + rng.uniform(0, 6.3)) / j ** .7 for j in k * 1.6)
        ws.append(f * P['wl'] / 2 * (1 + (1 if s else -1) * P.get('asym', rng.uniform(-.05, .05))) + w * P.get('wavy', .0032) * np.minimum(f * 3, 1))
    ws = [np.maximum(w, 0) for w in ws]; h = np.where(X > xm(Y), np.interp(Y, yy, ws[1]), np.interp(Y, yy, ws[0])).astype('f4'); side = np.where(X > xm(Y), 1, -1); dm = np.abs(X - xm(Y)); body = dm < h
    # ---- 主脉、侧脉 ----
    def dfield(lines):
        """lines: [(点Nx2, 宽N)] -> 到线的距离/半宽 的高斯剖面最大值，和到线距离"""
        m = np.zeros((H, W), 'u1'); wd = np.zeros((H, W), 'f4')
        for p, w in lines:
            q = np.stack([(p[:, 0] / WX + .5) * W - .5, p[:, 1] * H - .5], 1); n = max(2, int(np.abs(np.diff(q, axis=0)).max(1).sum() * 1.5)); s = np.linspace(0, len(p) - 1, n); xx = np.interp(s, np.arange(len(p)), q[:, 0]); yv = np.interp(s, np.arange(len(p)), q[:, 1]); wv = np.interp(s, np.arange(len(p)), w)
            i, j = np.round(yv).astype(int), np.round(xx).astype(int); ok = (i >= 0) & (i < H) & (j >= 0) & (j < W); m[i[ok], j[ok]] = 1; wd[i[ok], j[ok]] = np.maximum(wd[i[ok], j[ok]], wv[ok])
        d, (ii, jj) = ndi.distance_transform_edt(m == 0, return_indices=True); d = d * px; return np.exp(-(d / (.55 * wd[ii, jj] + .35 * px)) ** 2).astype('f4'), d.astype('f4')
    v = np.linspace(0, .985, 200); mid = [(np.stack([xm(v), v], 1), np.interp(v, [0, .1, .5, 1], [.0165, .013, .0078, .003]))]
    n = P.get('nsec', int(rng.integers(5, 8))); A = lambda y0: P.get('rise', .43) * np.maximum(1 - y0, 0) ** .78; G = lambda q: .58 * q + .42 * q ** 2.3; sec = []; ends = {0: [], 1: []}; Q = np.linspace(0, 1, 60); y0s = {}
    for s in (0, 1):
        g = np.linspace(0, 1, n) ** 1.08 * .74 + .045 + (s * .5 / n * .74) * rng.uniform(.3, 1.) + rng.normal(0, .010, n); y0s[s] = g
        for k, y0 in enumerate(g):
            yv = y0 + A(y0) * G(Q) * rng.uniform(.93, 1.07); yv = np.minimum(yv, .988); wob = np.interp(Q, np.linspace(0, 1, 9), rng.normal(0, .0035, 9)); hh = np.interp(yv, yy, ws[s]); xv = xm(yv) + (1 if s else -1) * (Q * hh * .925 + wob); w = np.interp(Q, [0, .5, 1], [.0072, .0050, .0026]) * (1 - .35 * y0)
            sec.append((np.stack([xv, yv + wob], 1), w)); ends[s].append((xv, yv))
        for k in range(n - 1):   # 近叶缘处连成弧
            xa, ya = ends[s][k][0][-1], ends[s][k][1][-1]; xb, yb = ends[s][k + 1][0][-7], ends[s][k + 1][1][-7]; t = np.linspace(0, 1, 24)[:, None]; c = np.array([[(xa + xb) / 2 + (1 if s else -1) * .010, (ya * .35 + yb * .65)]]); q = (1 - t) ** 2 * [[xa, ya]] + 2 * t * (1 - t) * c + t * t * [[xb, yb]]; q[:, 0] = np.where(np.abs(q[:, 0] - xm(q[:, 1])) > np.interp(q[:, 1], yy, ws[s]) * .965, xm(q[:, 1]) + (1 if s else -1) * np.interp(q[:, 1], yy, ws[s]) * .965, q[:, 0]); sec.append((q, np.full(24, .0024)))
    Vm, Dm = dfield(mid); Vs, Ds = dfield(sec); Dms = np.minimum(Dm, Ds)
    # ---- 三级脉：侧脉之间的横格（在“沿侧脉/跨侧脉”坐标里撒点做 Voronoi）；四级、细网 ----
    wx, wy = fbm(rng, H, W, .06, 3) * .010, fbm(rng, H, W, .06, 3) * .010; q = np.clip(dm / np.maximum(h * .93, 1e-3), 0, 1.25); u = Y.copy()
    for _ in range(5): u = Y - A(np.clip(u, -.3, 1)) * G(q)
    def voro(cu, cv, seeds, wpx):
        if MESH_ONLY: return np.zeros(cu.shape, 'f4'), np.zeros(cu.shape, int)
        t = cKDTree(seeds); d, i = t.query(np.stack([cu.ravel(), cv.ravel()], 1).astype('f4'), k=2, workers=2); p, r = seeds[i[:, 0]], seeds[i[:, 1]]; e = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(p - r, axis=1) + 1e-9); return e.reshape(cu.shape).astype('f4'), i[:, 0].reshape(cu.shape)
    def iso(cell, wid, warp, an=None):
        """抖动六角格当种子的 Voronoi：线宽 wid，cell 是格子大小；an 给方向场时格子沿侧脉方向压扁"""
        gx, gy = np.meshgrid(np.arange(-.42, .42, cell), np.arange(-.04, 1.04, cell * .87)); s = np.stack([gx.ravel() + cell * .5 * (np.arange(gx.size) // gx.shape[1] % 2), gy.ravel()], 1) + rng.uniform(-.46, .46, (gx.size, 2)) * cell
        e, i = voro(X + wx * warp, Y + wy * warp, s, 1); return np.exp(-(e / wid) ** 2).astype('f4'), e, i, s
    V3, D3, id3, s3 = iso(.050, .00175, 1.3)
    V4, D4, id4, s4 = iso(.0190, .00095, .55); V5, D5, id5, s5 = iso(.0074, .00050, .3)
    brk = sst(-.5, .35, fbm(rng, H, W, .05, 3)); V5 = V5 * (.35 + .65 * brk)
    vein = np.maximum.reduce([Vm, .80 * Vs, .50 * V3, .30 * V4, .16 * V5])
    # ---- 虫洞、缺口 ----
    M = body.copy(); lowf = fbm(rng, H, W, .045, 3)
    for (cx, cy, r, el) in P.get('holes', []):
        yv = cy; c0 = xm(yv) + cx * np.interp(yv, yy, ws[1 if cx > 0 else 0]); th = rng.uniform(0, 3.14); dx, dy = X - c0, Y - yv; a_, b_ = dx * np.cos(th) + dy * np.sin(th), -dx * np.sin(th) + dy * np.cos(th); M &= ~(np.hypot(a_ / el, b_ * el) + lowf * r * .42 < r)
    for (s, cy, r) in P.get('bites', []):
        c0 = xm(cy) + s * np.interp(cy, yy, ws[1 if s > 0 else 0]) * 1.03; M &= ~(np.hypot(X - c0, Y - cy) + lowf * r * .35 < r)
    lab, k = ndi.label(M)
    if k > 1: M = lab == (1 + np.argmax(ndi.sum(M, lab, range(1, k + 1))))
    De = ndi.distance_transform_edt(M).astype('f4') * px; bodyD = ndi.distance_transform_edt(body).astype('f4') * px; cut = body & ~M; Dcut = (ndi.distance_transform_edt(~cut).astype('f4') * px) if cut.any() else np.full((H, W), 9, 'f4')
    vein = np.maximum(vein, .55 * np.exp(-(bodyD / .0034) ** 2))      # 叶缘一圈浅色的细边
    # ---- 变色先后、斑、焦边 ----
    n1, n2, n3 = fbm(rng, H, W, .33, 4, .6), fbm(rng, H, W, .085, 4, .6), fbm(rng, H, W, .02, 3, .6); ts = P.get('tipfirst', rng.uniform(.1, .9))
    ag = .85 * n1 + .42 * n2 + .16 * n3 + .45 * np.exp(-Dms / .010) + .30 * np.exp(-D3 / .004) + .9 * sst(0, .06, bodyD) * .6 - ts * 1.1 * (Y - .5); age = rank01(ag, M)
    nc = int(rng.integers(40, 70)); cc = np.stack([rng.uniform(-.34, .34, nc), 1 - rng.beta(1.25, 1.6, nc)], 1); rc = np.sort(rng.uniform(.02, 1., nc)) ** .8; sz = rng.lognormal(-3.75, .45, nc); val = np.full(len(s4), 9.)
    for k in range(nc): d = np.linalg.norm(s4 - cc[k], axis=1); val = np.minimum(val, rc[k] + (d / sz[k]) ** 1.3 * .55 + rng.uniform(-.10, .22, len(s4)))
    spot = np.clip(val[id4] + .10 * n3, 0, 1)                      # 角斑：四级脉围成的小格子整格变黑
    npk = 900; g = rng.integers(0, 14, npk); pc = np.stack([rng.uniform(-.33, .33, 14), rng.uniform(.08, .97, 14)], 1); pp = pc[g] + rng.normal(0, 1, (npk, 2)) * rng.uniform(.02, .06, 14)[g][:, None]; pr = rng.uniform(.0011, .0036, npk); pv = np.clip(rng.uniform(.10, 1., 14)[g] + rng.normal(0, .12, npk), .04, 1)
    d, i = cKDTree(pp).query(np.stack([X.ravel(), Y.ravel()], 1), k=1, workers=2); d = d.reshape(H, W); i = i.reshape(H, W); pep = np.where(d < pr[i] * (1 + .5 * n3), pv[i], np.clip(pv[i] + (d - pr[i]) / .006, 0, 1)); spot = np.minimum(spot, pep).astype('f4')
    tipd = np.hypot((X - xm(1.)) * .8, 1 - Y); nec = np.minimum(tipd / .34, .16 + bodyD / .085 + .12 * (Y < .25)) + .20 * n2 + .11 * n1 + .05 * n3; nec = np.clip(nec, 0, 1).astype('f4')
    # ---- 高低、斑驳、透光、镶边 ----
    pil = .70 * (1 - np.exp(-(Dms / .032) ** 1.25)) + .17 * (1 - np.exp(-(D3 / .0085) ** 1.4)) + .055 * (1 - np.exp(-(D4 / .0040) ** 1.4)) + .018 * (1 - np.exp(-(D5 / .0020) ** 1.3)); hgt = pil - .16 * Vm - .07 * Vs + .05 * n2 + .012 * n3
    cb = rng.uniform(-1, 1, len(s4))[id4] * .10 + rng.uniform(-1, 1, len(s5))[id5] * .07; mot = np.clip(.5 + .16 * n2 + .10 * n3 + cb + .10 * n1, 0, 1)
    T = (1 - .60 * Vm) * (1 - .36 * Vs) * (1 - .20 * V3) * (1 - .12 * V4) * (1 - .07 * V5) * (1 + .07 * n2 + .05 * n3 + cb * .5) * (1 + .22 * np.exp(-(bodyD / .0045) ** 2)); T = np.clip(T / 1.25, 0, 1)
    rim = np.exp(-(Dcut / .0085) ** 1.4) * sst(-.9, .2, n3 + .8); hgt = np.clip((hgt + .3) / 1.35, 0, 1)
    def fill(a):   # 轮廓外面用最近的叶内值填，避免边缘采样漏色
        ii = ndi.distance_transform_edt(~body, return_distances=False, return_indices=True); return a[ii[0], ii[1]]
    def save(ch, fn):
        if MESH_ONLY: return
        im = np.stack([np.clip(fill(c), 0, 1) for c in ch], 2)[::-1]; Image.fromarray((im * 255 + .5).astype('u1'), 'RGBA').save(f'{O}/{fn}', compress_level=6)
    nm = ('h' if hero else 'm') + f'{idx:02d}'; save((vein, age, spot, nec), f'leaf_{nm}_a.png'); save((hgt, mot, T, rim), f'leaf_{nm}_b.png')
    # ---- 网格 ----
    ct, _ = cv2.findContours(np.pad(M, 1).astype('u1'), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); rs = rng.bit_generator.state; quilt = ndi.gaussian_filter(1 - np.exp(-(Dms / .026) ** 1.25), 2.5 * H / 1024); slow = fbm(rng, H, W, .28, 2); info = []
    if dry is not None: rng.bit_generator.state = rs; return mesh(dry[1], rng, ct, M, De, H, W, 2, xm, yy, ws, quilt, slow, dry[0])
    for hi in (0, 1): rng.bit_generator.state = rs; info.append(mesh(P, rng, ct, M, De, H, W, hi, xm, yy, ws, quilt, slow, nm))
    return nm, info, round(time.time() - t0, 1)
def mesh(P, rng, ct, M, De, H, W, hero, xm, yy, ws, quilt, slow, nm):
    eps, mxe, gi = [(.0013, .030, .062), (.0008, .012, .0185), (.0018, .032, .040)][int(hero)]
    if hero != 2: P = {**P, 'fold': min(P['fold'], .34) * .85, 'wave': P['wave'] * .62, 'curl': P.get('curl', 0.) * .42, 'twist': P.get('twist', 0.) * .75, 'arch': (P['arch'][0], P['arch'][1] * .85, P['arch'][2] * .55)}; bd = []; ra, kw, ph1, ph2 = rng.uniform(-1, 1), rng.uniform(2.2, 4.2), rng.uniform(0, 6.3), rng.uniform(.6, 2.2)
    for c in ct:
        c = c[:, 0, :].astype(float) - 1
        if len(c) < 12: continue
        k = max(3, int(.0035 * H)) | 1; ker = np.ones(k) / k; c = np.stack([np.convolve(np.pad(c[:, j], k // 2, mode='wrap'), ker, 'valid') for j in (0, 1)], 1) if len(c) > 4 * k else c
        p = cv2.approxPolyDP(c.astype('f4')[:, None], eps * H, True)[:, 0]; p = np.stack([((p[:, 0] + .5) / W - .5) * WX, (p[:, 1] + .5) / H], 1); r = np.roll(p, -1, 0); L = np.linalg.norm(r - p, axis=1)
        for a_, b_, l in zip(p, r, L):
            k = max(1, int(np.ceil(l / mxe))); bd += [a_ + (b_ - a_) * j / k for j in range(k)]
    bd = np.array(bd); gx, gy = np.meshgrid(np.arange(-.4, .4, gi), np.arange(0, 1, gi * .87)); ip = np.stack([gx.ravel() + gi * .5 * (np.arange(gx.size) // gx.shape[1] % 2), gy.ravel()], 1) + rng.uniform(-.16, .16, (gx.size, 2)) * gi
    vm = np.linspace(.03, .95, 56 if hero else 10); ip = np.vstack([np.stack([xm(vm), vm], 1), ip[np.abs(ip[:, 0] - xm(ip[:, 1])) > gi * .55]])
    def inm(p, m): i = np.clip((p[:, 1] * H).astype(int), 0, H - 1); j = np.clip(((p[:, 0] / WX + .5) * W).astype(int), 0, W - 1); return m[i, j]
    ip = ip[inm(ip, M) & (inm(ip, De) > .52 * (.55 * gi))]; pts = np.vstack([bd, ip]); _, uq = np.unique((pts * 4096).round().astype(int), axis=0, return_index=True); pts = pts[np.sort(uq)]
    tr = Delaunay(pts).simplices; c = pts[tr].mean(1); e1 = pts[tr[:, 1]] - pts[tr[:, 0]]; e2 = pts[tr[:, 2]] - pts[tr[:, 0]]; ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; ok = inm(c, M) & (np.abs(ar) > 1e-7); tr, ar = tr[ok], ar[ok]; tr[ar < 0] = tr[ar < 0][:, ::-1]
    # 立体：沿叶脉弯、两侧折、边缘起伏、卷、扭
    px_, py_ = pts[:, 0], pts[:, 1]; lat = px_ - xm(py_); hv = np.where(lat > 0, np.interp(py_, yy, ws[1]), np.interp(py_, yy, ws[0])) + 1e-4; r = np.clip(np.abs(lat) / hv, 0, 1); sg = np.sign(lat)
    fold = P['fold'] * (1 + .25 * sg * ra); curl = P.get('curl', 0.)
    ang = fold * np.minimum(1, np.abs(lat) / .03) + curl * (np.abs(lat) / .3) ** 1.5 * 2.2 + (P.get('cup', 0.)) * np.abs(lat) / .3; lz = np.zeros(len(pts)); lx = np.zeros(len(pts))
    for k in range(24): f = (k + .5) / 24; a_ = fold * np.minimum(1, np.abs(lat) * f / .03) + curl * (np.abs(lat) * f / .3) ** 1.5 * 2.2 + P.get('cup', 0.) * np.abs(lat) * f / .3; lx += np.cos(a_) * np.abs(lat) / 24; lz += np.sin(a_) * np.abs(lat) / 24
    lz += P['wave'] * r ** 2.2 * np.sin(2 * np.pi * kw * py_ + ph1 + sg * ph2) * np.sin(np.pi * np.clip(py_, 0, 1)) ** .5
    lz += (.0085 if hero else .004) * (inm(pts, quilt) - .5)
    lz += .012 * inm(pts, slow)
    tw = P.get('twist', 0.) * py_; lx2, lz2 = sg * lx * np.cos(tw) - lz * np.sin(tw), sg * lx * np.sin(tw) + lz * np.cos(tw)
    s = np.linspace(0, 1, 201); th = P['arch'][0] - P['arch'][1] * s - P['arch'][2] * np.clip((s - .72) / .28, 0, 1) ** 2; cy = np.r_[0, np.cumsum(np.cos(.5 * (th[1:] + th[:-1]))) / 200]; cz = np.r_[0, np.cumsum(np.sin(.5 * (th[1:] + th[:-1]))) / 200]; t = np.interp(py_, s, th)
    lp = P.get('pet', .115); V = np.stack([lx2 + xm(py_), lp + np.interp(py_, s, cy) - np.sin(t) * lz2, np.interp(py_, s, cz) + np.cos(t) * lz2], 1); uv = np.stack([px_ / WX + .5, py_], 1); pet = np.zeros(len(pts)); F = np.hstack([tr, np.full((len(tr), 1), -1)]).tolist()
    # 叶柄 + 背面隆起的主脉（管子）
    ns = 7 if hero else 4; ta = P['arch'][0]; ys = np.r_[np.linspace(0, lp, 7 if hero else 4), lp + np.linspace(.02, .86, 26 if hero else 6)]; ring = []
    for k, yv in enumerate(ys):
        if yv <= lp: u = yv / lp; c = np.array([0, yv, -.16 * lp * np.sin(np.pi * u) + 0.]); rr = .0085 * (1.35 - .55 * np.sin(np.pi * u * .85)); tt = ta * u; f = 1.
        else: m = yv - lp; rr = np.interp(m, [0, .3, .86], [.0066, .0036, .0010]); c = np.array([xm(m), lp + np.interp(m, s, cy), np.interp(m, s, cz) - rr * .55]); tt = np.interp(m, s, th); f = 1.
        a_ = np.linspace(0, 2 * np.pi, ns, endpoint=False); ring.append(c + np.stack([rr * np.cos(a_), -np.sin(tt) * rr * np.sin(a_) * .8, np.cos(tt) * rr * np.sin(a_) * .8], 1))
    b0 = len(V); V = np.vstack([V] + ring); uv = np.vstack([uv] + [np.stack([np.full(ns, .5 + (xm(max(yv - lp, 0)) / WX)), np.full(ns, max(yv - lp, .004))], 1) for yv in ys]); pet = np.r_[pet, np.concatenate([np.full(ns, 1. if yv <= lp + 1e-6 else .55) for yv in ys])]
    for k in range(len(ys) - 1):
        for j in range(ns): a_, b_ = b0 + k * ns + j, b0 + k * ns + (j + 1) % ns; F.append([a_, b_, b_ + ns, a_ + ns])
    if hero == 2:  # 干叶：揉皱一点，再放到地上躺稳（凸包里挑一个站得住的面）
        from scipy.spatial import ConvexHull
        r2 = np.random.default_rng(P['seed'] + 500); a_ = V * 1.; cr = P.get('crump', .02)
        for f_, am in ((9., cr), (19., cr * .45)): ph_ = r2.uniform(0, 6.3, (3, 3)); dr = r2.normal(0, 1, (3, 3)); V = V + am * np.stack([np.sin(f_ * (a_ @ (dr[j] / np.linalg.norm(dr[j]))) + ph_[j, 0]) * np.sin(f_ * .7 * (a_ @ dr[(j + 1) % 3]) + ph_[j, 1]) for j in range(3)], 1) * (.3 + np.minimum(np.abs(a_[:, :1]) / .2, 1))
        hl = ConvexHull(V); cg = V[pet < .5].mean(0); best = []
        for eq in np.unique(hl.equations.round(4), axis=0): n_, d_ = eq[:3], eq[3]; hgt_ = -(cg @ n_ + d_); pr = cg + n_ * hgt_; best.append((hgt_, tuple(n_)))
        best.sort(); n_ = np.array(best[0][1]); z_ = -n_; y_ = np.array([0, 1., 0]) - z_ * z_[1]; y_ /= np.linalg.norm(y_) + 1e-9; x_ = np.cross(y_, z_); V = (V - cg) @ np.stack([x_, y_, z_], 1); V[:, 2] -= np.percentile(V[:, 2], 1.5)
        np.savez_compressed(f'{O}/leaf_{nm}.npz', v=(V * LM * P.get('size', 1.)).astype('f'), f=np.array(F, 'i'), uv=uv.astype('f'), pet=pet.astype('f')); return nm, len(V), len(F), 'h %.1f cm' % (V[:, 2].max() * 12.5)
    np.savez_compressed(f'{O}/leaf_{nm}_{"hi" if hero else "lo"}.npz', v=(V * LM).astype('f'), f=np.array(F, 'i'), uv=uv.astype('f'), pet=pet.astype('f'))
    return len(V), len(F)
# 每种叶子的脾气：arch=(起始角, 总弯, 叶尖下勾)
MID = [dict(seed=1, wl=.58, wide=.47, fold=.16, wave=.022, arch=(.15, .65, .5)), dict(seed=2, wl=.53, wide=.55, fold=.30, wave=.014, arch=(.1, .45, .7), holes=[(.45, .55, .020, 1.2)]),
       dict(seed=3, wl=.62, wide=.44, fold=.08, wave=.036, arch=(.25, 1.0, .4), bites=[(1, .68, .045)], cup=-.3), dict(seed=4, wl=.50, wide=.52, fold=.48, wave=.014, arch=(.0, .35, .8)),
       dict(seed=5, wl=.60, wide=.50, fold=.06, wave=.034, arch=(.2, .8, .3), twist=.5, holes=[(-.5, .42, .013, 1.1), (-.35, .47, .008, 1.)]), dict(seed=6, wl=.56, wide=.58, fold=.20, wave=.020, arch=(.1, .6, 1.), cup=-.5),
       dict(seed=7, wl=.64, wide=.46, fold=.14, wave=.026, arch=(.3, 1.25, .2), cup=-.45, tip=.03), dict(seed=8, wl=.52, wide=.49, fold=.36, wave=.026, arch=(.05, .25, .5), twist=-.55, bites=[(-1, .52, .035), (-1, .60, .024)]),
       dict(seed=9, wl=.59, wide=.53, fold=.10, wave=.042, arch=(.1, .9, .7), holes=[(.3, .3, .017, 1.3), (.55, .62, .026, 1.1), (-.4, .7, .012, 1.)]), dict(seed=10, wl=.56, wide=.45, fold=.55, wave=.028, arch=(.1, 1.4, .8), curl=.5, wavy=.005),
       dict(seed=11, wl=.58, wide=.50, fold=.30, wave=.044, arch=(.2, .8, 1.1), curl=.95, twist=.6, bites=[(1, .83, .05)], wavy=.006), dict(seed=12, wl=.54, wide=.48, fold=.20, wave=.036, arch=(.0, 1.8, .6), curl=-.7, twist=-.35, wavy=.005)]
HERO = [dict(seed=101, wl=.58, wide=.47, fold=.18, wave=.022, arch=(.15, .65, .6), nsec=6, holes=[(.52, .60, .0135, 1.25)]), dict(seed=102, wl=.54, wide=.55, fold=.28, wave=.018, arch=(.1, .85, .5), nsec=7, bites=[(-1, .40, .030)]),
        dict(seed=103, wl=.61, wide=.45, fold=.08, wave=.032, arch=(.2, .50, .8), nsec=6, cup=-.4, holes=[(-.45, .36, .010, 1.1), (-.30, .41, .006, 1.), (.5, .75, .017, 1.4)]), dict(seed=104, wl=.56, wide=.51, fold=.40, wave=.026, arch=(.1, 1.1, .7), nsec=6, twist=.4),
        dict(seed=105, wl=.60, wide=.49, fold=.12, wave=.040, arch=(.1, .95, .9), nsec=6, twist=-.45, wavy=.0055, bites=[(1, .72, .022)]), dict(seed=106, wl=.52, wide=.46, fold=.46, wave=.030, arch=(.2, 1.3, .5), nsec=7, curl=.45, holes=[(.35, .50, .009, 1.)]),
        dict(seed=107, wl=.63, wide=.52, fold=.05, wave=.028, arch=(.3, .75, .4), nsec=7, cup=-.55, tip=-.03), dict(seed=108, wl=.55, wide=.50, fold=.24, wave=.046, arch=(.15, .70, 1.1), nsec=6, curl=.7, twist=.3, wavy=.006, bites=[(-1, .66, .05), (-1, .57, .028)])]
DRYP = [(9, dict(fold=.55, wave=.050, arch=(.0, .9, .8), curl=.9, twist=.5, crump=.012)), (11, dict(fold=.10, wave=.060, arch=(-.3, -1.2, .4), curl=-1.1, twist=-.3, crump=.014)), (1, dict(fold=.75, wave=.030, arch=(.0, .5, 1.2), curl=.5, crump=.010)), (7, dict(fold=.20, wave=.070, arch=(.0, 1.6, .9), curl=.7, twist=-.8, crump=.018, size=.86)),
        (3, dict(fold=.95, wave=.035, arch=(.0, .8, .6), curl=.8, twist=.4, crump=.012)), (0, dict(fold=.12, wave=.040, arch=(-.1, .4, .5), curl=.35, crump=.010, size=1.08)), (5, dict(fold=.05, wave=.055, arch=(.0, -.9, -.6), curl=-.6, twist=.5, crump=.014)), (10, dict(fold=.40, wave=.060, arch=(.0, 2.1, .5), curl=1.3, twist=.3, crump=.018, size=.92))]
def one_dry(k): i, q = DRYP[k]; P = {**MID[i], 'cup': 0., **q}; return make((i, 1024, False, MID[i]), (f'd{k:02d}', P))
if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else 'all'; jobs = []
    if w in ('m', 'all'): jobs += [(i, 1024, False, p) for i, p in enumerate(MID)]
    if w in ('h', 'all'): jobs += [(i, 2048, True, p) for i, p in enumerate(HERO)]
    if w.startswith('only'): jobs = [j for j in [(i, 1024, False, p) for i, p in enumerate(MID)] + [(i, 2048, True, p) for i, p in enumerate(HERO)] if ('h' if j[2] else 'm') + f'{j[0]:02d}' in w]
    if w == 'dry':
        with ProcessPoolExecutor(2) as ex:
            for r in ex.map(one_dry, range(8)): print(*r, flush=True)
        sys.exit()
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(make, jobs): print(*r, flush=True)
