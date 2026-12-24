"""晾衣竿上的布：用 cloth.c 先垂挂稳定，再吹 45 秒微风（30 帧/秒 1350 帧），把运动压成「平均形状 + 若干形变模态 + 每帧系数」，存 npz 给 build() 当形状键。
跑法：.venv/bin/python scene/work/yard/laundry.py sheet|shirt|vest|towel [--quick]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, ctypes, sys, os, time
from scipy.spatial import Delaunay, cKDTree
R = ROOT_DIR; O = R + '/scene/tex/yard'; HERE = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(HERE + '/cloth.dylib'); fp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
A = np.array([-4.9, -3.3, 1.75]); B = np.array([-1.9, -3.7, 1.75]); AX = (B - A) / np.linalg.norm(B - A); LEN = float(np.linalg.norm(B - A)); NR = np.array([-AX[1], AX[0], 0.])   # NR 朝北（朝镜头）
NR = NR if NR[1] > 0 else -NR
SAG = .028; POLE_R = .021; PEGS = (.045, .43, .955)   # 床单上三只夹子的位置（沿宽度）
def pole(s):
    """竹竿中心线，s 从 A 量起（米）；中间被压得往下弯一点"""
    s = np.asarray(s, float); t = s / LEN; z = -4 * SAG * t * (1 - t); return A + np.outer(s, AX) + np.outer(z, [0, 0, 1])

class Net:
    """布网：顶点、三角形、约束。uv 平面坐标（米）用来算静止长度。"""
    def __init__(s): s.P = []; s.uv = []; s.T = []; s.g = []; s.n = 0; s.ci = []; s.cj = []; s.r = []; s.c = []; s.k = []
    def cons(s, i, j, rest, comp, kind=0):
        i, j = np.asarray(i).ravel(), np.asarray(j).ravel(); s.ci.append(i); s.cj.append(j); s.r.append(np.broadcast_to(rest, i.shape).astype('f4')); s.c.append(np.full(i.shape, comp, 'f4')); s.k.append(np.full(i.shape, kind, 'u1'))
    def arrays(s): return [np.concatenate(x) for x in (s.ci, s.cj, s.r, s.c, s.k)]

def gridcloth(nu, nv, du, dv, shrink=.012, seed=0, stretch=3e-4, shear=2.5e-2, bend=.35):
    """矩形布。静止长度带低频起伏（洗过的棉布缩水不匀），才会有自然的细小鼓包和荷叶边。"""
    rng = np.random.default_rng(seed); id_ = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); N = Net()
    def nz(sh, k, s):
        import cv2
        g = np.random.default_rng(s).normal(size=(max(4, int(nv * dv / k) + 3), max(4, int(nu * du / k) + 3))).astype('f4'); return cv2.resize(g, (sh[1], sh[0]), interpolation=cv2.INTER_CUBIC)
    su = 1 + shrink * (nz((nv + 1, nu), .22, seed + 1) * .7 + nz((nv + 1, nu), .08, seed + 2) * .5); sv = 1 + shrink * (nz((nv, nu + 1), .25, seed + 3) * .7 + nz((nv, nu + 1), .08, seed + 4) * .4)
    edge = np.ones((nv + 1, nu)); edge[:2] = edge[-2:] = .982; su = su * edge; edge = np.ones((nv, nu + 1)); edge[:, :2] = edge[:, -2:] = .976; sv = sv * edge                                       # 缝边抽紧一点
    N.cons(id_[:, :-1], id_[:, 1:], (du * su).ravel(), stretch); N.cons(id_[:-1], id_[1:], (dv * sv).ravel(), stretch)
    d = np.hypot(du, dv); N.cons(id_[:-1, :-1], id_[1:, 1:], d, shear); N.cons(id_[:-1, 1:], id_[1:, :-1], d, shear)
    N.cons(id_[:, :-2], id_[:, 2:], ((du * su)[:, :-1] + (du * su)[:, 1:]).ravel(), bend); N.cons(id_[:-2], id_[2:], ((dv * sv)[:-1] + (dv * sv)[1:]).ravel(), bend)
    a, b, c, e = id_[:-1, :-1].ravel(), id_[:-1, 1:].ravel(), id_[1:, 1:].ravel(), id_[1:, :-1].ravel(); N.T = np.stack([np.stack([a, b, c], 1), np.stack([a, c, e], 1)], 1).reshape(-1, 3); N.quads = np.stack([a, b, c, e], 1)
    vv, uu = np.meshgrid(np.arange(nv + 1), np.arange(nu + 1), indexing='ij'); N.uv = np.stack([uu.ravel() / nu, vv.ravel() / nv], 1); N.g = np.stack([uu.ravel(), vv.ravel()], 1).astype('i4'); N.n = id_.size; N.id = id_
    return N

def run(N, X, pinned, caps, frames, wind=(0, 0, 0), gust=None, sub=16, damp=1.2, areadens=.25, area=None, selfr=.0, mu=.5, every=0, V=None, seed=0, f0=0, ground=.02):
    X = np.ascontiguousarray(X, 'f4').copy(); V = np.zeros_like(X) if V is None else np.ascontiguousarray(V, 'f4').copy(); m = np.full(N.n, areadens * area / N.n, 'f4'); w = 1 / m; w[pinned] = 0; w = np.ascontiguousarray(w, 'f4')
    ci, cj, r, c, k = N.arrays(); ci = ci.astype('i4'); cj = cj.astype('i4'); T = np.ascontiguousarray(N.T, 'i4'); caps = np.ascontiguousarray(caps, 'f4').reshape(-1, 7); g = np.ascontiguousarray(N.g, 'i4'); wd = np.array(wind, 'f4'); gs = np.ones(frames, 'f4') if gust is None else np.ascontiguousarray(gust, 'f4')
    p = np.random.default_rng(seed + 9).permutation(len(ci)); blk = np.argsort(p // 1 * 0 + np.arange(len(ci)), kind='stable'); out = np.zeros((frames // every if every else 1, N.n, 3), 'f4'); F = ctypes.c_float; I = ctypes.c_int
    L.simulate(I(N.n), fp(X), fp(V), fp(w), I(len(ci)), fp(ci), fp(cj), fp(r), fp(c), fp(k), I(len(T)), fp(T), I(len(caps)), fp(caps), fp(wd), fp(gs), F(1.), I(frames), I(sub), F(1 / 30), F(damp), F(9.81), F(areadens), F(selfr), fp(g), F(mu), F(ground), I(every), fp(out) if every else None, I(seed), I(f0))
    return X, V, out

def gustcurve(n, seed=5):
    """早上一阵一阵的微风：0.15–1，慢起慢落"""
    t = np.arange(n) / 30.; r = np.random.default_rng(seed); g = sum(a * np.sin(2 * np.pi * t / p + r.uniform(0, 6.28)) for a, p in ((.5, 9.3), (.35, 5.1), (.25, 13.7), (.15, 2.9))); g = .5 + g / 2.2; return np.clip(g, .12, 1.15).astype('f4')

def modes(S, k):
    """S: 帧×点×3 -> 平均、模态、系数（SVD）"""
    m = S.mean(0); D = (S - m).reshape(len(S), -1); G = D @ D.T; w, U = np.linalg.eigh(G); o = np.argsort(w)[::-1][:k]; U = U[:, o]; s = np.sqrt(np.maximum(w[o], 1e-12)); M = (U.T @ D) / s[:, None]; co = U * s
    a = np.abs(co).max(0); M = M * a[:, None]; co = co / a; print('  模态解释', round(float(w[o].sum() / max(w.sum(), 1e-12)), 4), '最大位移', np.abs(D).max().round(3)); return m.astype('f4'), M.reshape(k, -1, 3).astype('f4'), co.astype('f4')

def finish(name, N, S, faces, k=10, extra=None):
    m, M, co = modes(S, k); np.savez_compressed(f'{O}/cloth_{name}.npz', mean=m, modes=M.astype('f2'), coef=co, faces=faces, uv=N.uv.astype('f4'), **(extra or {})); print(name, 'verts', N.n, 'faces', len(faces), os.path.getsize(f'{O}/cloth_{name}.npz') // 1024, 'KB')

NF, F0 = 300, 190                                                             # 只算镜头看得见的这些帧（190–489），前后用来回播放接上
def pleats(uu, W, span, seed, n=10):
    """竿顶的褶：布比竿子上这段宽，多出来的长度变成一道道高低、宽窄都不同的褶（立在竿子上面或歪向一边）。
    返回 沿竿位置(0–1)、褶高、褶朝哪边倒"""
    r = np.random.default_rng(seed); m = len(uu); ex = W - span; c = np.sort(np.r_[r.uniform(.03, .97, n - 4), np.array(PEGS) + r.uniform(-.02, .02, 3), r.uniform(.55, .72)]); wd = r.uniform(.022, .046, n) * (1 + .5 * (r.random(n) < .25)); a = r.lognormal(0, .38, n); h = np.zeros(m); side = np.zeros(m)
    for ck, wk, ak in zip(c, wd, a): g = np.exp(-((uu - ck) / wk) ** 2 * 2.2); h += ak * g; side += g * r.uniform(-1, 1)
    ds = W / (m - 1); lo, hi = 0., .2
    for _ in range(40):                                                        # 褶高整体缩放到刚好吃掉多余的布
        k = (lo + hi) / 2; dh = np.diff(h) * k; dx = np.sqrt(np.clip(ds * ds - dh * dh, (ds * .12) ** 2, None)); (lo, hi) = (k, hi) if dx.sum() > span else (lo, k)
    s = np.r_[0, np.cumsum(dx)]; return s / s[-1], h * k, side / (np.abs(side).max() + 1e-9)

SEED = int(os.environ.get('SEED', 5))
def sheet(quick):
    """旧被单：随手往竹竿上一搭，朝镜头这面长、背面短，一头比一头低。"""
    d = .021 if quick else .0098; W, LF, LB = 1.88, 1.30, .66; s0 = 1.46; span = 1.50; nu, nv = int(W / d), int((LF + LB) / d); N = gridcloth(nu, nv, W / nu, (LF + LB) / nv, shrink=.012, seed=3, bend=.22 if not quick else .12, shear=1.6e-2); v = N.uv[:, 1] * (LF + LB); u = N.uv[:, 0]
    r = np.random.default_rng(1); uu = np.linspace(0, 1, nu + 1); wp, hh, sd = pleats(uu, W, span, SEED); sv = s0 + span * wp; fold = LF + .075 * (uu - .45) * 2 + .030 * np.sin(uu * 4.1 + .4) + .012 * np.sin(uu * 13.) ; fl = np.interp(u, uu, fold); t = v - fl; C = pole(np.interp(u, uu, sv)); hg = np.interp(u, uu, hh); sdg = np.interp(u, uu, sd)
    side = np.where(t < 0, 1., -1.); a = np.clip(np.abs(t) / .036, 0, np.pi / 2); X = C + np.outer(side * np.sin(a) * (POLE_R + .004), NR) + np.outer(np.cos(a) * (POLE_R + .004) + np.minimum(hg * .12, .005) * np.cos(a), [0, 0, 1])
    over = np.maximum(0, np.abs(t) - .036 * np.pi / 2); X = X - np.outer(over, [0, 0, 1]); fan = np.clip(over / .10, 0, 1); X += np.outer(side * (hg * fan * .9 + over * .04 + .022 * np.clip(over / .03, 0, 1)), NR); X += .0012 * r.normal(size=X.shape)
    dv = (LF + LB) / nv; top = np.abs(t) < .034; pin = np.where(top)[0]
    for pu in PEGS:                                                             # 夹子：竹竿下六厘米处前后两层捏在一起
        iu = int(round(pu * nu)); f0_ = fold[iu]
        for k in range(-2, 3):
            for e in (.052, .062, .072): ja, jb = int(round((f0_ - e - .012) / dv)), int(round((f0_ + e + .012) / dv)); N.cons([N.id[ja, iu + k]], [N.id[jb, iu + k]], .003, 1e-6); N.cons([N.id[ja, iu + k]], [N.id[ja, iu]], .004 * abs(k) + .001, 1e-6, 1)
    e = np.minimum(N.uv[:, 0], 1 - N.uv[:, 0]) * W; caps = np.concatenate([np.r_[pole(a_)[0], pole(b_)[0], POLE_R] for a_, b_ in zip(np.linspace(0, LEN, 13)[:-1], np.linspace(0, LEN, 13)[1:])]); area = W * (LF + LB); t0 = time.time()
    wall = np.array([np.r_[pole(s0 - .2)[0] - [0, 0, z_] + NR * (z_ - .1) * .05, pole(s0 + span + .15)[0] - [0, 0, z_] + NR * (z_ - .1) * .05, .0165] for z_ in np.arange(.115, .72, .032)]); caps = np.concatenate([caps, wall.ravel()])          # 前后两层中间一道看不见的隔层，免得互相穿
    X, V, _ = run(N, X, pin, caps, 60, wind=(.1, .25, 0), sub=20, damp=3.5, area=area, selfr=0, seed=1); X, V, _ = run(N, X, pin, caps, 150, wind=(-.08, .20, 0), sub=20, damp=1.3, area=area, selfr=d * .75, V=V, seed=1); rest = X.astype('f4'); print('垂挂', round(time.time() - t0, 1), 's', X.min(0).round(2), X.max(0).round(2), flush=True)
    nf = 60 if quick else NF; X, V, S = run(N, X, pin, caps, 45, wind=(-.34, .88, .03), gust=np.linspace(.2, .6, 45), sub=16, damp=.6, area=area, selfr=d * .75, V=V, seed=1, f0=355); X, V, S = run(N, X, pin, caps, nf, wind=(-.34, .88, .03), gust=gustcurve(1350)[F0:F0 + nf], sub=16, damp=.5, area=area, selfr=d * .75, V=V, seed=1, every=1, f0=400); print('吹风', round(time.time() - t0, 1), 's', flush=True); finish('sheet', N, S, N.quads.astype('i4'), 6 if quick else 14, dict(sv=sv, fold=fold, rest=rest, f0=F0))

cr2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
def tri_edges(T):
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); O_ = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); E = np.sort(E, 1); o = np.lexsort((E[:, 1], E[:, 0])); E, O_ = E[o], O_[o]; same = np.r_[False, (E[1:] == E[:-1]).all(1)]; first = ~same; bi = np.where(same)[0]
    return E[first], np.stack([O_[bi - 1], O_[bi]], 1), E[bi]

def poly_mesh(poly, d, seed=0):
    """多边形内部撒规则网格点（织物经纬方向），边界等距取点，三角化。返回 点、三角形、边界点个数与序号"""
    P = np.asarray(poly, float); B_ = []; tag = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; n = max(1, int(round(np.linalg.norm(b - a) / d))); 
        for k in range(n): B_.append(a + (b - a) * k / n); tag.append(i)
    B_ = np.array(B_); mn, mx = P.min(0), P.max(0); gx, gy = np.meshgrid(np.arange(mn[0] + d * .5, mx[0], d), np.arange(mn[1] + d * .5, mx[1], d)); G = np.stack([gx.ravel(), gy.ravel()], 1)
    def inside(Q):
        c = np.zeros(len(Q), bool); j = len(P) - 1
        for i in range(len(P)):
            xi, yi, xj, yj = *P[i], *P[j]; m = ((yi > Q[:, 1]) != (yj > Q[:, 1])) & (Q[:, 0] < (xj - xi) * (Q[:, 1] - yi) / (yj - yi + 1e-12) + xi); c ^= m; j = i
        return c
    G = G[inside(G)]; dist, _ = cKDTree(B_).query(G); G = G[dist > d * .55]; Q = np.concatenate([B_, G]); T = Delaunay(Q + np.random.default_rng(seed).normal(size=Q.shape) * d * 1e-3).simplices; cen = Q[T].mean(1); e = Q[T]; ar = np.abs(cr2(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])); T = T[inside(cen) & (ar > d * d * .02)]
    a = cr2(Q[T][:, 1] - Q[T][:, 0], Q[T][:, 2] - Q[T][:, 0]); T[a < 0] = T[a < 0][:, ::-1]; return Q, T, np.array(tag), len(B_)

def tricloth(Q, T, E=None, stretch=3e-4, shear=2e-2, bend=.25, shrink=.01, seed=0):
    """三角布网约束：经纬向硬、斜向软；相邻三角对顶点加弯曲"""
    N = Net(); N.T = T; N.n = len(Q); E, opp, be = tri_edges(T); d = Q[E[:, 1]] - Q[E[:, 0]]; L_ = np.linalg.norm(d, axis=1); ax = np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1])) / L_; r = np.random.default_rng(seed)
    import cv2
    g = r.normal(size=(24, 24)).astype('f4'); mn, mx = Q.min(0), Q.max(0); c = (Q[E].mean(1) - mn) / (mx - mn + 1e-9) * 22 + .5; nz = cv2.remap(g, c[:, 0].astype('f4')[None], c[:, 1].astype('f4')[None], cv2.INTER_CUBIC)[0]
    for m, cp in ((ax > .985, stretch), (ax <= .985, shear)): N.cons(E[m, 0], E[m, 1], L_[m] * (1 + shrink * nz[m]), cp)
    ob = np.linalg.norm(Q[opp[:, 0]] - Q[opp[:, 1]], axis=1); N.cons(opp[:, 0], opp[:, 1], ob, bend); return N

def sew(Q, T, tag, nb, seams, uvbox):
    """两片同样的裁片（前、后）缝起来：边号在 seams 里的边界点共用，其余分开。返回 顶点数、前片索引、后片索引、三角形、uv"""
    n = len(Q); P_ = len(set(tag)); isb = np.zeros(n, bool); sm = np.array([t in seams for t in tag]); prev = np.array([tag[i - 1] in seams for i in range(nb)]); first = np.r_[True, tag[1:] != tag[:-1]]; isb[:nb] = sm | (first & prev)
    bi = np.where(isb, np.arange(n), -1); free = np.where(~isb)[0]; bi[free] = n + np.arange(len(free)); return n + len(free), np.arange(n), bi

def garment(poly, seams, d, seed, thick, **kw):
    Q, T, tag, nb = poly_mesh(poly, d, seed); n, fi, bi = sew(Q, T, tag, nb, seams, None); TT = np.concatenate([T, bi[T][:, ::-1]]); q3 = np.zeros((n, 2)); q3[fi] = Q; q3[bi] = Q
    N = Net(); N.n = n; Nf = tricloth(Q, T, seed=seed, **kw); Nb = tricloth(Q, T, seed=seed + 1, **kw)
    for a in range(len(Nf.ci)): N.ci += [Nf.ci[a], bi[Nb.ci[a]]]; N.cj += [Nf.cj[a], bi[Nb.cj[a]]]; N.r += [Nf.r[a], Nb.r[a]]; N.c += [Nf.c[a], Nb.c[a]]; N.k += [Nf.k[a], Nb.k[a]]
    N.T = TT; N.front = fi; N.back = bi; N.Q = Q; N.tag = tag; N.nb = nb; N.q3 = q3; side = np.zeros(n); side[fi] = 1; side[bi[bi >= len(Q)]] = -1; side[np.intersect1d(fi, bi)] = 0; N.side = side
    g = np.round(q3 / d).astype(int); g[side < 0, 0] += 1000; N.g = g.astype('i4'); mn, mx = Q.min(0), Q.max(0); u = (Q - mn) / (mx - mn); N.quads = TT
    uvf = np.stack([.01 + u[:, 0] * .48, .01 + u[:, 1] * .98], 1); uvb = np.stack([.99 - u[:, 0] * .48, .01 + u[:, 1] * .98], 1); N.luv = np.concatenate([uvf[T], uvb[T][:, ::-1]]); N.uv = np.zeros((n, 2)); N.uv[fi] = uvf; N.box = (mn, mx); return N

def wind_and_save(name, N, X, pin, caps, area, quick, d, dens=.16, k=9, settle=(60, 130), pre=None, seed=2, extra=None, ws=1.):
    t0 = time.time(); X, V, _ = run(N, X, pin, caps, settle[0], wind=(.1, .3, 0), sub=20, damp=4., area=area, areadens=dens, selfr=0, seed=seed); X, V, _ = run(N, X, pin, caps, settle[1], wind=(-.1, .3, 0), sub=20, damp=1.2, area=area, areadens=dens, selfr=d * .7, V=V, seed=seed); rest = X.astype('f4'); print(name, '垂挂', round(time.time() - t0, 1), 's', X.min(0).round(2), X.max(0).round(2), flush=True)
    nf = 60 if quick else NF; X, V, S = run(N, X, pin, caps, nf, wind=(-.34 * ws, .88 * ws, .03), gust=gustcurve(1350)[F0:F0 + nf], sub=14, damp=.5, area=area, areadens=dens, selfr=d * .7, V=V, seed=seed, every=1, f0=400); print('吹风完', round(time.time() - t0, 1), 's', flush=True); finish(name, N, S, N.quads.astype('i4'), 5 if quick else k, dict(rest=rest, f0=F0, **(dict(luv=N.luv.astype('f4')) if hasattr(N, 'luv') else {})))

def add_strip(N, X, loop, nrm, rows, bend=.02, tag=(0, 0)):
    """沿一圈边界点往外接一条布（领子）：rows=[(离心, 上)...] 每排的偏移（米）；静止长度取初始立体形状，所以能保持翻折"""
    k = len(loop); n0 = N.n; base = X[loop]; R_ = [np.asarray(loop)]; Xs = [X]
    for a, up in rows: Xs.append(base + nrm * a + np.array([0, 0, up])); R_.append(np.arange(n0, n0 + k)); n0 += k
    X = np.concatenate(Xs); d = lambda i, j: np.linalg.norm(X[i] - X[j], axis=1); rr = np.array(R_); a, b = rr[:-1], rr[1:]; nx = np.roll(rr, -1, 1)
    N.cons(a, b, d(a.ravel(), b.ravel()), 3e-4); N.cons(rr[1:], nx[1:], d(rr[1:].ravel(), nx[1:].ravel()), 3e-4); N.cons(a, nx[1:], d(a.ravel(), nx[1:].ravel()), 6e-3); N.cons(nx[:-1], b, d(nx[:-1].ravel(), b.ravel()), 6e-3); N.cons(rr[:-2], rr[2:], d(rr[:-2].ravel(), rr[2:].ravel()), bend); N.cons(rr[1:], np.roll(rr, -2, 1)[1:], d(rr[1:].ravel(), np.roll(rr, -2, 1)[1:].ravel()), bend * 3)
    T = []; UVl = []; nr = len(rows)
    for r in range(nr):
        for c in range(k): c2 = (c + 1) % k; q = [rr[r, c], rr[r, c2], rr[r + 1, c2], rr[r + 1, c]]; T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]; e = lambda rrr, cc: (.02 + .46 * cc / k, .955 + .04 * rrr / nr); u = [e(r, c), e(r, c + 1), e(r + 1, c + 1), e(r + 1, c)]; UVl += [[u[0], u[1], u[2]], [u[0], u[2], u[3]]]
    m = N.n; N.T = np.concatenate([N.T, np.array(T)]); N.quads = N.T; N.luv = np.concatenate([N.luv, np.array(UVl)]); N.g = np.concatenate([N.g, np.stack([np.tile(np.arange(k), nr) + 5000, np.repeat(np.arange(nr), k)], 1).astype('i4')]); N.n = n0; N.uv = np.concatenate([N.uv, np.zeros((n0 - m, 2))]); N.side = np.concatenate([N.side, np.zeros(n0 - m)]); return X

SEAMS = {0, 1, 3, 4, 5, 7, 8, 9, 11, 12}                                       # 肩/袖上缝、袖下缝、侧缝；2 和 10 袖口、6 下摆、13–16 领口开着
def mirror(half, neck): return half + [(-x, y) for x, y in half[::-1]] + neck[1:]
def hanger_axes(deg, tilt):
    """衣架在竿子上转了角度、还一头低：随手挂的"""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); e1 = AX * c + NR * s; e2 = NR * c - AX * s; t = np.radians(tilt); return e1 * np.cos(t) - np.array([0, 0, 1.]) * np.sin(t), e2
def neck_loop(N): t = N.tag; bd = np.arange(N.nb); nf = np.r_[bd[t >= 13], [0]]; return np.r_[nf, N.back[nf[1:-1]][::-1]]
def outward(X, loop, NRx, k=.55):
    L_ = X[loop]; nr = L_ - L_.mean(0); nr[:, 2] = 0; nr /= np.linalg.norm(nr, axis=1)[:, None] + 1e-9; nr = nr + np.outer(np.sign(nr @ NRx) * k, NRx); return nr / np.linalg.norm(nr, axis=1)[:, None]

def vest(quick):
    """白汗衫（短袖老头衫）：挂在衣架上，衣架转过来大半朝着镜头，一头低。"""
    d = .016 if quick else .0092; half = [(.088, 0), (.225, -.052), (.358, -.140), (.318, -.228), (.250, -.190), (.248, -.34), (.266, -.50)]; neck = [(-.088, 0), (-.070, -.045), (0, -.075), (.070, -.045)]; N = garment(mirror(half, neck), SEAMS, d, 5, .0, shrink=.013, bend=.55, shear=1.1e-2, stretch=1.2e-3); s0 = 1.235; q = N.q3; side = N.side; e1, e2 = hanger_axes(-50, -5.); top = pole(s0)[0] - np.array([0, 0, .078]); r = np.random.default_rng(3)
    X = top + np.outer(q[:, 0], e1) + np.outer(q[:, 1], [0, 0, 1.]) + np.outer(side * .013 * np.clip(-q[:, 1] / .05, .5, 1), e2) + r.normal(size=(N.n, 3)) * .0012; t = N.tag; bd = np.arange(N.nb); sh = np.isin(t, (0, 12)); pin = np.unique(np.r_[bd[sh], (bd[sh][-1] + 1) % N.nb, bd[t == 1][0]]); pin = pin[np.abs(q[pin, 0]) < .206]
    H = lambda x, y: top + e1 * x + np.array([0, 0, y]); seg = [((-.210, -.056), (-.075, -.010)), ((-.075, -.010), (0, .004)), ((0, .004), (.075, -.010)), ((.075, -.010), (.210, -.056))]; caps = np.concatenate([np.r_[H(*a), H(*b), .008] for a, b in seg]); wind_and_save('vest', N, X, pin, caps, 2 * .52 * .50, quick, d, dens=.17, seed=4)

def shirt(quick):
    """蓝布罩衫：老法子，竹竿从一只袖子穿到另一只袖子，两臂张开；左边袖子没理平，堆着。前襟朝镜头。"""
    d = .017 if quick else .0102; half = [(.080, 0), (.340, -.030), (.600, -.078), (.588, -.222), (.330, -.252), (.322, -.37), (.350, -.565)]; neck = [(-.080, 0), (-.062, -.050), (0, -.072), (.062, -.050)]; N = garment(mirror(half, neck), SEAMS, d, 8, .0, shrink=.013, bend=.13, shear=1.7e-2); s0 = .555; q = N.q3; side = N.side; r = np.random.default_rng(3); x = q[:, 0]; ax = np.abs(x)
    ytop = np.interp(ax, [0, .080, .340, .600], [0, 0, -.030, -.078]); dep = np.maximum(0, ytop - q[:, 1]); sx = np.where(x > -.28, x * .945, -.28 * .945 + (x + .28) * .66); C = pole(s0 + sx); R_ = POLE_R + .004; a = np.clip(dep / R_, 0, np.pi / 2); over = np.maximum(0, dep - R_ * np.pi / 2); sag = .010 * np.sin(np.clip(-(x + .28) / .32, 0, 1) * 3.14 * 3) ** 2
    X = C + np.outer(side * np.sin(a) * R_, NR) + np.outer(np.cos(a) * R_ + sag * np.cos(a), [0, 0, 1]) - np.outer(over, [0, 0, 1]) + np.outer(side * np.minimum(over, .04) * .12, NR) + r.normal(size=(N.n, 3)) * .0012; seam0 = (side == 0) & (dep > .05); X[seam0] -= np.outer(np.full(seam0.sum(), .004), [0, 0, 1])
    onseam = (side == 0) & (dep < d * .3); pin = np.where(onseam & ((ax > .585) | (np.abs(ax - .095) < d * .9) | (np.abs(ax - .31) < d * .6)))[0]; loop = neck_loop(N); X = add_strip(N, X, loop, outward(X, loop, NR), [(-.002, .014), (.001, .026), (.009, .030), (.018, .021), (.026, .008), (.032, -.008), (.036, -.024)]); caps = np.concatenate([np.r_[pole(a_)[0], pole(b_)[0], POLE_R] for a_, b_ in zip(np.linspace(-.45, 1.5, 9)[:-1], np.linspace(-.45, 1.5, 9)[1:])]); print('pins', len(pin)); wind_and_save('shirt', N, X, pin, caps, 2 * (.66 * .56 + .5 * .15), quick, d, dens=.25, seed=4)

def towel(quick):
    """毛巾：搭在竹竿头上，对折歪一点"""
    d = .014 if quick else .0085; W, LF, LB = .33, .39, .33; s0 = -.375; nu, nv = int(W / d), int((LF + LB) / d); N = gridcloth(nu, nv, W / nu, (LF + LB) / nv, shrink=.006, seed=13, bend=.10, shear=1.5e-2); v = N.uv[:, 1] * (LF + LB); u = N.uv[:, 0]; uu = np.linspace(0, 1, nu + 1); fl = LF + .05 * (u - .5) + .008 * np.sin(u * 9); t = v - fl
    C = pole(s0 + W * .955 * u + .004 * np.sin(u * 26)); side = np.where(t < 0, 1., -1.); a = np.clip(np.abs(t) / .036, 0, np.pi / 2); X = C + np.outer(side * np.sin(a) * (POLE_R + .006), NR) + np.outer(np.cos(a) * (POLE_R + .006) + .003 * np.abs(np.sin(u * 13)), [0, 0, 1]); over = np.maximum(0, np.abs(t) - .036 * np.pi / 2); X -= np.outer(over, [0, 0, 1]); X += np.outer(side * over * .06, NR); X += np.random.default_rng(3).normal(size=X.shape) * .001
    pin = np.where(np.abs(t) < d * 1.1)[0]; caps = np.r_[pole(-.45)[0], pole(.1)[0], POLE_R]; wind_and_save('towel', N, X, pin, caps, W * (LF + LB), quick, d, dens=.42, seed=6)

def tarp(quick):
    """彩条布：压在石棉瓦底下，搭过柴堆前沿垂下来半截，塑料布硬、折痕多。只算静止形状。"""
    d = .02 if quick else .012; W, H, TOP = 1.72, .66, .20; nu, nv = int(W / d), int((H + TOP) / d); N = gridcloth(nu, nv, W / nu, (H + TOP) / nv, shrink=.016, seed=23, bend=.02, shear=2e-3); u = N.uv[:, 0]; v = N.uv[:, 1] * (H + TOP); r = np.random.default_rng(6); uu = np.linspace(0, 1, nu + 1); wp = uu + .030 * np.sin(uu * 13 + 1) + .014 * np.sin(uu * 31.); wp = (wp - wp[0]) / (wp[-1] - wp[0]); y0 = -3.02; Y = y0 + 1.38 * np.interp(u, uu, wp); zt = 1.155 + .012 * np.sin(Y * 6) + .018 * np.abs(np.sin(u * 27)); edge = 5.735 + .02 * np.sin(Y * 4 + 1)
    t = v - TOP; X = np.stack([np.where(t < 0, edge - t, edge - .02 * np.minimum(1, t * 8)), Y, np.where(t < 0, zt, zt - t)], 1); X += r.normal(size=X.shape) * .002; X[:, 0] -= .030 * np.abs(np.sin(u * 22 + 2 * np.sin(u * 5))) * np.clip(t * 4, 0, 1); pin = np.where(t < -.02)[0]
    caps = np.array([[5.80 + .028 * np.sin(k * 2.1) + .045, -4.2, .30 + .085 * k, 5.80 + .028 * np.cos(k * 1.7) + .045, -1.4, .30 + .085 * k, .055] for k in range(10)]); area = W * (H + TOP); X, V, _ = run(N, X, pin, caps, 60, wind=(.1, .1, 0), sub=20, damp=4., area=area, areadens=.12, selfr=0, seed=5); X, V, _ = run(N, X, pin, caps, 150, wind=(-.2, .2, 0), sub=20, damp=1.5, area=area, areadens=.12, selfr=d * .7, V=V, seed=5); np.savez_compressed(f'{O}/cloth_tarp.npz', mean=X.astype('f4'), faces=N.quads.astype('i4'), uv=N.uv.astype('f4')); print('tarp', N.n, X.min(0).round(2), X.max(0).round(2))

def run2(N, X, pin, caps, frames, press=0., ztop=0., V=None, sub=20, damp=2., dens=.15, area=1., selfr=0., mu=.6, seed=0, wind=(0, 0, 0), ground=0., tgt=None):
    """带侧压的版本（另一个动态库，免得动正在跑的）"""
    L2 = ctypes.CDLL(HERE + '/cloth2.dylib'); X = np.ascontiguousarray(X, 'f4').copy(); V = np.zeros_like(X) if V is None else V.copy(); m = np.full(N.n, dens * area / N.n, 'f4'); w = 1 / m; w[pin] = 0; ci, cj, r, c, k = N.arrays(); ci = ci.astype('i4'); cj = cj.astype('i4'); T = np.ascontiguousarray(N.T, 'i4'); caps = np.ascontiguousarray(caps, 'f4').reshape(-1, 7); g = np.ascontiguousarray(N.g, 'i4'); wd = np.array(wind, 'f4'); gs = np.ones(frames, 'f4'); F = ctypes.c_float; I = ctypes.c_int
    L2.simulate(I(N.n), fp(X), fp(V), fp(w), I(len(ci)), fp(ci), fp(cj), fp(r), fp(c), fp(k), I(len(T)), fp(T), I(len(caps)), fp(caps), fp(wd), fp(gs), F(1.), I(frames), I(sub), F(1 / 30), F(damp), F(9.81), F(dens), F(selfr), fp(g), F(mu), F(ground), I(0), None, I(seed), I(0), F(press), F(ztop)); return X, V
def closed(N, X):
    e = X[N.T]; vol = np.einsum('ij,ij->i', e[:, 0], np.cross(e[:, 1], e[:, 2])).sum() / 6
    if vol < 0: N.T = N.T[:, ::-1].copy(); N.luv = N.luv[:, ::-1].copy(); N.quads = N.T
    return abs(vol)

def sack(quick):
    """蛇皮袋三只：两片缝成口袋，装八成粮，底摊开；口子拿绳扎住（扎口的位置是给定的，粮有内摩擦，袋子才立得住）。按静力侧压鼓起来，各自歪法不同。原点在底面中心。"""
    d = .022 if quick else .013
    for k, (w_, h_, tie, zn, fill, lean, sd) in enumerate(((.56, .92, .76, .60, .56, (.05, -.03), 1), (.54, .86, .68, .51, .47, (-.07, .05), 2), (.52, .80, .60, .40, .37, (.10, .06), 3))):
        poly = [(w_ / 2, 0), (w_ / 2, h_), (-w_ / 2, h_), (-w_ / 2, 0)]; N = garment([(x, -y) for x, y in poly], {0, 2, 3}, d, sd, .0, shrink=.016, bend=.05, shear=1.2e-2, stretch=2e-4); q = N.q3.copy(); y = -q[:, 1]; side = N.side; r = np.random.default_rng(sd); a = q[:, 0] / (w_ / 2); th = .035 * np.sqrt(np.clip(1 - a * a, 0, 1)) + .002
        X = np.stack([q[:, 0], side * th, y + .012], 1) + r.normal(size=(N.n, 3)) * .0015; closed(N, X); ring = np.where(np.abs(y - tie) < d * .55)[0]; X0 = X.copy(); area = 2 * w_ * h_; V = None; S = 26; ang = np.arctan2(X0[ring, 1] / .037, X0[ring, 0] / (w_ / 2)); rad = .030 + .010 * np.abs(np.sin(ang * 5 + sd))
        for s in range(S):                                                     # 慢慢收口、灌粮
            t = min(1, (s + 1) / (S - 4.)); e = t * t * (3 - 2 * t); tgt = np.stack([rad * np.cos(ang) + lean[0], rad * np.sin(ang) + lean[1], np.full(len(ring), zn) + .012 * np.sin(ang * 2)], 1); P0 = X0[ring] * [1, 1, 1]; X[ring] = P0 * (1 - e) + tgt * e; X, V = run2(N, X, ring, sub=30, caps=np.array([[0, 60.35, -5, 0, 60.35, 5, 60.0], [0, -60.6, -5, 0, -60.6, 5, 60.]]), frames=9, press=17. * min(1, (s + 1) / 10), ztop=fill, V=V, damp=5., area=area, dens=.07, seed=sd)
        X, V = run2(N, X, ring, sub=30, caps=np.array([[0, 60.23 if k != 2 else 60.6, -5, 0, 60.23 if k != 2 else 60.6, 5, 60.0]]), frames=170, press=17., ztop=fill, V=V, damp=2.5, area=area, dens=.07, seed=sd, selfr=d * .7); nk = X[ring].mean(0); np.savez_compressed(f'{O}/cloth_sack{k}.npz', mean=X.astype('f4'), faces=N.T.astype('i4'), luv=N.luv.astype('f4'), neck=nk.astype('f4'), neckr=np.float32(np.linalg.norm(X[ring] - nk, axis=1).mean())); print('sack', k, N.n, X.min(0).round(2), X.max(0).round(2), 'neck', nk.round(2), flush=True)

def pbag(quick):
    """红背心塑料袋：两只提手挂在钉子上，里头装了几个柿子，坠出一道道斜褶。原点在钉子。"""
    d = .012 if quick else .0075; w_, hb, hh, hw = .15, .30, .17, .050; half = [(w_ - hw, 0), (w_, 0), (w_, -hh), (w_, -hh - hb)]; poly = half + [(-x, y) for x, y in half[::-1]] + [(-(w_ - hw), -hh * .86), (-(w_ - hw) * .55, -hh * 1.03), ((w_ - hw) * .55, -hh * 1.03), (w_ - hw, -hh * .86)]
    n = len(half); seams = {0, 1, 2, 3, 4, 5, 6}; N = garment(poly, seams, d, 9, .0, shrink=.012, bend=.6, shear=3e-3, stretch=3e-4); q = N.q3; side = N.side; r = np.random.default_rng(2); X = np.stack([q[:, 0], side * .02, q[:, 1]], 1) + r.normal(size=(N.n, 3)) * .0015; top = np.where(q[:, 1] > -d * .4)[0]; X0 = X.copy(); V = None; area = 2 * (2 * w_ * hb + 4 * hw * hh); B_ = np.array([(-.045, .0, -.395, .043), (.040, .012, -.402, .045), (.0, -.012, -.330, .042), (-.004, .03, -.41, .036)])
    for s in range(30):                                                        # 提手并到钉子上，柿子把袋底往下坠
        t = min(1, (s + 1) / 22.); X[top] = X0[top] * (1 - t) + np.outer(np.ones(len(top)), [0, -.004, -.004]) * t + np.stack([np.sign(X0[top, 0]) * .006 + (np.abs(X0[top, 0]) - (w_ - hw / 2)) * .10, X0[top, 1] * .1, 0 * X0[top, 0]], 1) * t; b = B_.copy(); b[:, 2] -= .030 * t; caps = np.stack([np.r_[p[:3], p[:3] + [0, 0, .001], p[3] * (.4 + .6 * t)] for p in b]); X, V = run2(N, X, top, caps, 8, V=V, damp=5., area=area, dens=.03, mu=.1, ground=-9., seed=3, selfr=0)
    X, V = run2(N, X, top, caps, 160, V=V, damp=1.5, area=area, dens=.03, mu=.1, ground=-9., seed=3, selfr=d * .6, wind=(.1, .1, 0)); np.savez_compressed(f'{O}/cloth_pbag.npz', mean=X.astype('f4'), faces=N.T.astype('i4'), luv=N.luv.astype('f4'), balls=b.astype('f4')); print('pbag', N.n, X.min(0).round(2), X.max(0).round(2))

if __name__ == '__main__':
    q = '--quick' in sys.argv
    for k in [a for a in sys.argv[1:] if not a.startswith('-')]: globals()[k](q)
