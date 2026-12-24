"""解放鞋（右脚，鞋内坐标：x 向外侧为正、y 向鞋尖、z 向上，鞋跟后缘 y=0）。生成网格存 scene/tex/body/shoe_R.npz / shoe_L.npz。"""
import numpy as np, math, sys, os
from scipy.interpolate import PchipInterpolator, CubicSpline, RectBivariateSpline
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(H + '/../../tex/body')
ZP, YB, YF, KF, KB = .012, .050, .178, .055, .055
A = np.array
# ---------- 楦面：一圈圈截面 ----------
ROWS = [  # (s, 点[(x, rho)…] 外侧→内侧)
 ('b', 90, [(.0345, 0), (.0342, .012), (.0325, .025), (.0275, .037), (.0165, .046), (0, .0493), (-.0150, .0463), (-.0262, .038), (-.0315, .025), (-.0330, .012), (-.0332, 0)]),
 ('b', 60, [(.0345, 0), (.0350, .014), (.0335, .029), (.0280, .044), (.0165, .054), (0, .0575), (-.0150, .0545), (-.0262, .045), (-.0320, .029), (-.0335, .014), (-.0332, 0)]),
 ('b', 28, [(.0345, 0), (.0355, .016), (.0345, .034), (.0300, .054), (.0180, .072), (0, .0790), (-.0165, .0725), (-.0282, .055), (-.0330, .035), (-.0338, .016), (-.0332, 0)]),
 ('v', .050, [(.0345, 0), (.0362, .016), (.0360, .034), (.0330, .058), (.0220, .084), (.002, .0980), (-.0185, .0870), (-.0290, .062), (-.0330, .036), (-.0340, .016), (-.0332, 0)]),
 ('v', .075, [(.0352, 0), (.0372, .016), (.0372, .036), (.0340, .060), (.0240, .086), (.004, .1030), (-.0170, .0935), (-.0280, .067), (-.0322, .037), (-.0332, .016), (-.0320, 0)]),
 ('v', .098, [(.0365, 0), (.0388, .015), (.0388, .034), (.0350, .056), (.0245, .080), (.006, .0975), (-.0140, .0935), (-.0265, .068), (-.0318, .037), (-.0328, .015), (-.0312, 0)]),
 ('v', .122, [(.0392, 0), (.0415, .013), (.0410, .030), (.0362, .050), (.0245, .070), (.005, .0835), (-.0135, .0815), (-.0268, .061), (-.0335, .034), (-.0345, .014), (-.0325, 0)]),
 ('v', .150, [(.0440, 0), (.0465, .011), (.0452, .026), (.0385, .044), (.0250, .060), (.005, .0700), (-.0140, .0690), (-.0290, .054), (-.0385, .032), (-.0412, .013), (-.0392, 0)]),
 ('v', .178, [(.0482, 0), (.0506, .010), (.0484, .023), (.0400, .038), (.0250, .050), (.005, .0572), (-.0140, .0570), (-.0310, .046), (-.0432, .029), (-.0475, .012), (-.0460, 0)]),
 ('f', 24, [(.0482, 0), (.0502, .0115), (.0476, .024), (.0385, .037), (.0235, .0478), (.003, .0540), (-.0160, .0540), (-.0322, .0445), (-.0440, .029), (-.0478, .013), (-.0460, 0)]),
 ('f', 48, [(.0482, 0), (.0498, .0145), (.0470, .030), (.0378, .0440), (.0225, .0545), (.002, .0600), (-.0175, .0592), (-.0332, .0500), (-.0444, .034), (-.0478, .015), (-.0460, 0)]),
 ('f', 68, [(.0482, 0), (.0496, .0195), (.0466, .0410), (.0374, .0605), (.0222, .0755), (.001, .0830), (-.0190, .0800), (-.0348, .0660), (-.0446, .045), (-.0478, .020), (-.0460, 0)]),
 ('f', 90, [(.0482, 0), (.0494, .0210), (.0464, .0450), (.0376, .0680), (.0228, .0860), (.000, .0960), (-.0200, .0918), (-.0354, .0755), (-.0446, .051), (-.0476, .022), (-.0460, 0)]),
]
TH = np.radians(np.linspace(-90, 90, 73))
def _build():
    S, R = [], []
    for k, p, pts in ROWS:
        S.append(p if k == 'v' else (YB - math.radians(p) * KB if k == 'b' else YF + math.radians(p) * KF)); pts = A(pts, float); th = np.arctan2(pts[:, 0], pts[:, 1]); r = np.hypot(pts[:, 0], pts[:, 1]); o = np.argsort(th)
        R.append(CubicSpline(th[o], r[o])(TH))
    R = np.pad(A(R), ((0, 0), (4, 4)), mode='edge'); k = A([1, 4, 7, 9, 7, 4, 1.]); k /= k.sum(); R2 = np.stack([np.convolve(q, k, 'same') for q in R])[:, 4:-4]; R2[:, :3] = R[:, 4:7]; R2[:, -3:] = R[:, -7:-4]
    return RectBivariateSpline(A(S), TH, R2, kx=3, ky=3, s=0)
_spl = _build()
S0, S1 = YB - math.pi / 2 * KB, YF + math.pi / 2 * KF
def pos(s, th, r):
    s, th, r = np.broadcast_arrays(np.asarray(s, float), np.asarray(th, float), np.asarray(r, float)); x = r * np.sin(th); rho = r * np.cos(th); af = np.clip((s - YF) / KF, 0, None); ab = np.clip((YB - s) / KB, 0, None); y0 = np.clip(s, YB, YF); a = af - ab
    return np.stack([x, y0 + rho * np.sin(a), ZP + rho * np.cos(a)], -1)
def rad(s, th): return _spl.ev(np.clip(s, S0, S1), np.clip(th, -math.pi / 2, math.pi / 2))
def surf(s, th, off=0.):
    s = np.asarray(s, float); th = np.asarray(th, float); p = pos(s, th, rad(s, th) + detail(s, th)); e = 1e-4; ds = pos(s + e, th, rad(s + e, th) + detail(s + e, th)) - pos(s - e, th, rad(s - e, th) + detail(s - e, th)); dt = pos(s, th + 2e-3, rad(s, th + 2e-3) + detail(s, th + 2e-3)) - pos(s, th - 2e-3, rad(s, th - 2e-3) + detail(s, th - 2e-3))
    n = np.cross(dt, ds); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    fix = np.linalg.norm(ds, axis=-1) < 2e-6; n = np.where(fix[..., None], A([0, 0, 1.]), n); c = p - np.stack([np.zeros_like(p[..., 0]), np.clip(p[..., 1], YB, YF), np.full_like(p[..., 0], ZP)], -1); sg = np.sign((n * c).sum(-1, keepdims=True)); n = n * np.where(sg == 0, 1, sg)
    return p + n * np.asarray(off)[..., None], n
def proj(Q):
    Q = np.asarray(Q, float); x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]; yy = np.clip(y, YB, YF); dy = y - yy; dz = z - ZP; al = np.arctan2(dy, np.maximum(dz, 1e-9)); al = np.where(np.abs(dy) < 1e-9, 0, al); rho = np.hypot(dy, dz) * np.where(dz < 0, np.where(np.abs(dy) < 1e-9, -1, 1), 1)
    s = np.where(dy > 1e-9, YF + al * KF, np.where(dy < -1e-9, YB + al * KB, y)); return s, np.arctan2(x, rho)
# ---------- 噪声和皱褶 ----------
_r = np.random.default_rng(5)
def fnoise(P, f, seed, n=24):
    r = np.random.default_rng(seed); K = r.normal(size=(n, P.shape[-1])); K = K / np.linalg.norm(K, axis=1, keepdims=True) * f * r.uniform(.6, 1.5, (n, 1)); ph = r.uniform(0, 6.28, n); return np.sin(P @ K.T * 2 * math.pi + ph).sum(-1) / math.sqrt(n / 2)
SEED = [0]; CREASE = []
def crease(s, th):
    s, th = np.broadcast_arrays(np.asarray(s, float), np.asarray(th, float)); d = np.zeros(s.shape)
    for s0, sl, cv, w, dp, t0, tw in CREASE: u = (s - (s0 + sl * th + cv * th * th + .0012 * np.sin(th * 5 + s0 * 900))) / w; m = np.exp(-((th - t0) / tw) ** 4); d = d + dp * m * (-np.exp(-u * u) + .42 * np.exp(-((u - 1.9) / 1.1) ** 2) + .55 * np.exp(-((u + 2.) / 1.2) ** 2))
    return d
def near(P, Q, w):
    d, _ = cKDTree(np.asarray(Q).reshape(-1, 3)).query(np.asarray(P).reshape(-1, 3)); return np.exp(-d / w).reshape(np.asarray(P).shape[:-1])
def detail(s, th):
    """帆布鞋面的起伏：脚趾关节处的折痕、大脚趾顶起、整体低频不平。"""
    s, th = np.broadcast_arrays(np.asarray(s, float), np.asarray(th, float)); P = np.stack([s / .05, th * .8], -1); d = .0006 * fnoise(P, .55, 11 + SEED[0]) + .00028 * fnoise(P, 1.6, 12 + SEED[0])
    for s0, sl, cv, w, dp, t0, tw in CREASE:          # 折痕中心线 s = s0 + sl*th + cv*th²
        u = (s - (s0 + sl * th + cv * th * th + .0012 * np.sin(th * 5 + s0 * 900))) / w; m = np.exp(-((th - t0) / tw) ** 4); d = d + dp * m * (-np.exp(-u * u) + .42 * np.exp(-((u - 1.9) / 1.1) ** 2) + .55 * np.exp(-((u + 2.) / 1.2) ** 2))
    d = d + .0016 * np.exp(-((s - .226) / .016) ** 2 - ((th + .55) / .42) ** 2)          # 大脚趾
    e = np.clip((math.pi / 2 - np.abs(th)) / .35, 0, 1); return d * e * e * (3 - 2 * e)
# ---------- 网格容器 ----------
class Mesh:
    def __init__(m): m.V = []; m.F = []; m.M = []; m.UV = []; m.A = []; m.n = 0
    def add(m, V, F, mat, uv=None, att=0., wear=0.):
        V = np.asarray(V, float).reshape(-1, 3); F = np.asarray(F, int); m.V.append(V); m.F.append(F + m.n); m.M.append(np.full(len(F), mat)); m.UV.append(np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2)); m.A.append(np.stack([np.broadcast_to(np.asarray(q, float).ravel() if np.ndim(q) else q, (len(V),)) for q in (att, wear)], 1)); m.n += len(V)
    def get(m): return np.concatenate(m.V), np.concatenate(m.F), np.concatenate(m.M), np.concatenate(m.UV), np.concatenate(m.A)
def gridF(nu, nv, flip=False, wrap=False):
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv if wrap else nv - 1), indexing='ij'); a = i * nv + j; b = i * nv + (j + 1) % nv; c = (i + 1) * nv + (j + 1) % nv; d = (i + 1) * nv + j; F = np.stack([a, b, c, d], -1).reshape(-1, 4); return F[:, ::-1] if flip else F
def orient(V, F, n):
    """让面朝向跟给定法线一致"""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; g = np.cross(b - a, c - a); ok = (g * n[F].mean(1)).sum(1).sum(); return F if ok > 0 else F[:, ::-1]
def arc(P): d = np.linalg.norm(np.diff(P, axis=0), axis=1); return np.r_[0, np.cumsum(d)]
def resample(P, n, bias=None):
    P = np.asarray(P, float); l = arc(P); q = np.linspace(0, 1, n) if bias is None else bias; f = CubicSpline(l / l[-1], P) if len(P) > 3 else PchipInterpolator(l / l[-1], P); return f(q)
def edgespace(n, fine, L):
    """两头密中间疏的 0–1 分布：fine 是边上要的格距（米），L 是总长"""
    u = np.linspace(0, 1, n); e = np.r_[0, .35, .8, 1.5, 2.6] * 1e-3 / L; return np.unique(np.r_[e, np.linspace(e[-1], 1 - e[-1], n), 1 - e[::-1]])
def roll(e, H, r): x = np.clip(e / r, 0, 1); return H * np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1))
MAT = dict(canvas=0, rubber=1, foxing=2, lace=3, eyelet=4, stitch=5, lining=6, outsole=7)
# ---------- 接缝曲线（粗略三维点，落到楦面上） ----------
CAP = A([(.0492, .2130, .024), (.0445, .2275, .034), (.0330, .2385, .043), (.0170, .2437, .048), (-.002, .2455, .0495), (-.0200, .2445, .048), (-.0345, .2380, .042), (-.0440, .2270, .033), (-.0475, .2130, .024)])
QB = A([(.0485, .1690, .013), (.0448, .150, .013), (.0400, .122, .013), (.0370, .095, .013), (.0350, .065, .013), (.0340, .040, .013), (.0290, .018, .013), (.0170, .005, .013), (0, .001, .013), (-.0155, .005, .013), (-.0272, .018, .013), (-.0322, .040, .013), (-.0325, .065, .013), (-.0318, .095, .013), (-.0335, .122, .013), (-.0400, .150, .013), (-.0455, .1690, .013)])
QT = A([(.0250, .1735, .060), (.0195, .1560, .072), (.0170, .1380, .082), (.0168, .1180, .092), (.0185, .0990, .104), (.0245, .0880, .103), (.0305, .0740, .087), (.0318, .0560, .072), (.0290, .0350, .067), (.0190, .0140, .071), (0, .0050, .079), (-.0180, .0140, .072), (-.0275, .0350, .068), (-.0310, .0560, .073), (-.0300, .0740, .088), (-.0245, .0880, .104), (-.0190, .0990, .105), (-.0185, .1180, .093), (-.0200, .1380, .083), (-.0225, .1560, .072), (-.0275, .1735, .058)])
def quarter_pt(t, w):
    """后帮：t 0–1 从外侧前端绕后跟到内侧前端，w 0–1 从鞋底到上沿。返回 (s, th)"""
    B = CubicSpline(arc(QB) / arc(QB)[-1], QB)(t); T = PchipInterpolator(arc(QT) / arc(QT)[-1], QT)(t); Q = B + (T - B) * w[..., None]; e = np.minimum(t, 1 - t); k = np.exp(-(e / .055) ** 2); Q = Q + np.stack([0 * k, .0135 * np.sin(math.pi * np.clip(w, 0, 1) ** .8) * k, 0 * k], -1)
    c = np.stack([0 * t, np.clip(Q[..., 1], YB, YF), np.full_like(t, ZP)], -1); return proj(Q)
_W = np.linspace(0, 1, 121)
def quarter_e(t, e):
    """后帮上离上沿 e 米（沿面量）的点"""
    t = np.atleast_1d(np.asarray(t, float)); e = np.broadcast_to(np.asarray(e, float), t.shape); T, W = np.meshgrid(t, _W, indexing='ij'); P, _ = surf(*quarter_pt(T, W)); d = np.linalg.norm(np.diff(P, axis=1), axis=-1); up = np.concatenate([np.cumsum(d[:, ::-1], 1)[:, ::-1], np.zeros((len(t), 1))], 1); w = A([np.interp(e[i], up[i][::-1], _W[::-1]) for i in range(len(t))]); return quarter_pt(t, w)
def build(seed, side):
    SEED[0] = seed; r = np.random.default_rng(seed); CREASE.clear(); j = lambda a: r.normal(0, a)
    if side == 'L':
        CREASE.extend([(.1935 + j(.0015), .0035 + j(.002), .010, .0030, .0017, -.05, .95), (.2030 + j(.0015), -.002 + j(.002), .007, .0026, .0013, .15, .75), (.1845 + j(.001), .007, .012, .0028, .0011, -.45, .5), (.2110, .006 + j(.002), .004, .0022, .0007, -.3, .45)])
    else: CREASE.extend([(.1998, -.0135, .003, .0038, .0021, .22, .72), (.1868, .0120, .018, .0027, .0011, .62, .42), (.2082, -.0210, .001, .0022, .0011, -.42, .46), (.2165, .0060, .012, .0019, .0006, .40, .34), (.1905, .0230, .000, .0023, .0013, -.78, .34)])      # 右脚另一套：一道斜的主折，两边几道短的
    m = Mesh()
    # 前帮（连鞋舌底）
    th = np.radians(np.linspace(-89, 89, 128)); s = np.r_[np.linspace(.105, .176, 34), np.linspace(.178, S1, 78)]; S, T = np.meshgrid(s, th, indexing='ij'); P, N = surf(S, T); F = orient(P.reshape(-1, 3), gridF(len(s), len(th)), N.reshape(-1, 3)); dc = crease(S, T); cp = resample(CAP, 200); cq = surf(*proj(cp))[0]; tq = np.linspace(0, 1, 60); fr = np.concatenate([surf(*quarter_pt(np.full(60, a_), tq))[0] for a_ in (0., 1.)]); m.add(P, F, MAT['canvas'], np.stack([T * .055, S], -1), np.clip(np.clip(-dc / .0011, 0, 1) * .75 + near(P, cq, .0045) * .9 + near(P, fr, .0035) * .7, 0, 1.2), np.clip(dc / .0007, 0, 1) * .8)
    # 鞋舌：贴着脚背往上，顶端翘出来
    u = np.linspace(-1, 1, 37); v = np.linspace(0, 1, 46); V, U = np.meshgrid(v, u, indexing='ij'); s = .172 - V * .098; hw = np.interp(V, [0, .3, .8, 1], [.024, .027, .033, .030]); R = rad(s, 0 * s); T = U * hw / R; P, N = surf(s, T, .0006 + .0030 * np.clip((V - .45) / .55, 0, 1) ** 1.5 * (1 - .4 * U ** 2) + .0008 * np.sin(V * 21 + U * 1.5) * np.clip(V * 2, 0, 1)); P = P + np.stack([0 * V, -.004 * V ** 6, .010 * V ** 6], -1)
    F = orient(P.reshape(-1, 3), gridF(len(v), len(u)), N.reshape(-1, 3)); m.add(P, F, MAT['canvas'], np.stack([U * hw, s], -1), .25); m.add(P - N * .0022, F[:, ::-1], MAT['lining'], np.stack([U * hw, s], -1))
    # 后帮
    L = arc(QT)[-1]; tt = edgespace(170, .0004, L); ww = edgespace(46, .0004, .06); Tt, W = np.meshgrid(tt, ww, indexing='ij'); s, t = quarter_pt(Tt, W); P0, N0 = surf(s, t); dW = np.linalg.norm(np.diff(P0, axis=1), axis=-1); up = np.concatenate([np.cumsum(dW[:, ::-1], 1)[:, ::-1], np.zeros((len(tt), 1))], 1); dT = np.linalg.norm(np.diff(P0, axis=0), axis=-1); ed = np.concatenate([np.zeros((1, len(ww))), np.cumsum(dT, 0)], 0); eT = np.minimum(ed, ed[-1:] - ed); e = np.minimum(up, eT)
    H0 = .0021; h = roll(e, H0, .0016) + .0002; g = .00045 * (np.exp(-((e - .0030) / .0009) ** 2) + np.exp(-((e - .0062) / .0009) ** 2)); tight = np.clip((Tt - .30) / .06, 0, 1) * np.clip((.70 - Tt) / .06, 0, 1); low = np.clip((P0[..., 2] - .016) / .014, .22, 1); hq = h * low; P, N = surf(s, t, hq - g + .0009 * fnoise(np.stack([Tt * 9, W * 1.4], -1), 1., seed + 40) * np.clip(e / .01, 0, 1)); F = orient(P.reshape(-1, 3), gridF(len(tt), len(ww)), N.reshape(-1, 3)); m.add(P, F, MAT['canvas'], np.stack([Tt * L, W * .06], -1), np.clip(np.exp(-np.maximum(e - .0012, 0) / .0016) * .35 + .45 * np.exp(-((e - .0046) / .0016) ** 2), 0, 1), np.exp(-(e / .0011) ** 2) * .9)
    k = (Tt[:, 0] > .30) & (Tt[:, 0] < .70); Pi = (P - N * .0030)[k]; m.add(Pi, orient(Pi.reshape(-1, 3), gridF(k.sum(), len(ww)), -N[k].reshape(-1, 3)), MAT['lining'], np.stack([Tt[k] * L, W[k] * .06], -1))
    # 上沿包边
    a = np.linspace(0, 2 * math.pi, 10, endpoint=False); tb = np.linspace(.235, .765, 150); s, t = quarter_pt(tb, np.ones_like(tb)); Pc, Nc = surf(s, t, .0002); up_ = np.gradient(Pc, axis=0); up_ /= np.linalg.norm(up_, axis=1, keepdims=True); bi = np.cross(Nc, up_); P = Pc[:, None] + .0017 * (np.cos(a)[None, :, None] * Nc[:, None] + 1.35 * np.sin(a)[None, :, None] * bi[:, None]); m.add(P, orient(P.reshape(-1, 3), gridF(len(tb), 10, wrap=True), (P - Pc[:, None]).reshape(-1, 3)), MAT['canvas'], np.stack([np.broadcast_to(tb[:, None] * L, (150, 10)), np.broadcast_to(a[None] * .0017, (150, 10))], -1), .2, .7)
    # 橡胶包头
    f0 = resample(CAP, 121); sA, tA = proj(f0); n = 34; ww = edgespace(n, .0004, .05); sB = np.full_like(sA, S1 - .004); tB = tA + (np.linspace(1, -1, 121) * math.radians(88) - tA) * 1.0
    W, _ = np.meshgrid(ww, np.arange(121), indexing='ij'); s = sA + (sB - sA) * W; t = tA + (tB - tA) * W ** 1.1; P0, _ = surf(s, t); e = np.concatenate([np.zeros((1, 121)), np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=-1), 0)], 0); h = roll(e, .0019, .0017) + .0002 + .0004 * np.exp(-((e - .0045) / .0012) ** 2) - (.0011 * np.exp(-((s - .2440) / .0085) ** 2 - ((t - .42) / .30) ** 2) if side == 'R' else .0005 * np.exp(-((s - .2500) / .007) ** 2 - ((t + .30) / .25) ** 2)); P, N = surf(s, t, h); m.add(P, orient(P.reshape(-1, 3), gridF(len(ww), 121), N.reshape(-1, 3)), MAT['rubber'], np.stack([t * .055, s], -1), np.clip(np.exp(-e / .0035) * .8, 0, 1), np.exp(-((e - .0015) / .0012) ** 2))
    # 围条 + 大底：沿底边一圈
    bt = np.linspace(0, 1, 420, endpoint=False); ol = outline(bt); tan = np.gradient(ol, axis=0); tan = (np.roll(ol, -1, 0) - np.roll(ol, 1, 0)); tan /= np.linalg.norm(tan, axis=1, keepdims=True); no = np.stack([tan[:, 1], -tan[:, 0]], 1); c = ol.mean(0); no *= np.sign(((ol - c) * no).sum(1, keepdims=True)); y = ol[:, 1]; spring = .0055 * np.clip((y - .195) / .085, 0, 1) ** 1.8; toe = np.clip((y - .205) / .05, 0, 1); toe = toe * toe * (3 - 2 * toe); heel = np.clip((.03 - y) / .02, 0, 1)
    top = .0215 + .0045 * toe + .003 * heel + .0006 * fnoise(np.stack([np.cos(bt * 6.283), np.sin(bt * 6.283)], -1), .8, seed + 60)
    prof = [(-.012, 0., 7), (-.0006, 0., 7), (.0006, .0004, 7), (.0016, .0016, 7), (.0020, .0030, 7), (.0021, .0052, 7), (.0014, .0058, 2), (.0014, .0064, 2), (.0026, .0070, 2), (.0030, .0082, 2), (.0030, .0100, 2), (.0026, .0110, 2), (.0022, .0114, 2), (.0025, .0120, 2), (.0027, .0135, 2), (.0025, None, 2, -.0035), (.0019, None, 2, -.0012), (.0009, None, 2, -.0002), (-.0004, None, 2, .0), (-.0030, None, 2, -.0006)]
    def skin(z):      # 每个方位上，楦面在高度 z 处离底边线多远
        lo, hi = np.full(420, -.014), np.full(420, .012)
        for _ in range(26):
            d = (lo + hi) / 2; Q = np.stack([ol[:, 0] + no[:, 0] * d, ol[:, 1] + no[:, 1] * d, z], -1); s_, t_ = proj(Q); c_ = np.stack([np.zeros(420), np.clip(Q[:, 1], YB, YF), np.full(420, ZP)], -1); inside = np.linalg.norm(Q - c_, axis=1) < rad(s_, t_); lo = np.where(inside, d, lo); hi = np.where(inside, hi, d)
        return d
    ring = []; 
    for q in prof:
        z = np.full(420, q[1]) if q[1] is not None else top + q[3]; sk = skin(np.maximum(z, ZP + .0005)); k_ = np.ones(9) / 9; sk = np.convolve(np.r_[sk[-4:], sk, sk[:4]], k_, 'valid'); o = q[0] + sk + .0008 * toe * (q[0] > .0015) + (.0007 if q[0] > .0005 else 0); ser = .00035 * toe * np.sign(np.sin(bt * 420 * math.pi / 1.5)) * (.0065 < z.mean() < .021); ring.append(np.stack([ol[:, 0] + no[:, 0] * (o + ser), ol[:, 1] + no[:, 1] * (o + ser), z + spring], -1))
    P = A(ring); nr = np.concatenate([np.broadcast_to(no, (len(prof), 420, 2)), np.zeros((len(prof), 420, 1))], -1); F = gridF(len(prof), 420, wrap=True); F = orient(P.reshape(-1, 3), F, nr.reshape(-1, 3)); mt = np.repeat([p[2] for p in prof[:-1]], 420); Lp = arc(ol)[-1]; uv = np.stack([np.broadcast_to(bt * Lp, (len(prof), 420)), P[..., 2]], -1)
    zz = np.broadcast_to(A([(q_[1] if q_[1] is not None else .022) for q_ in prof])[:, None], (len(prof), 420)); fn_ = fnoise(np.stack([np.cos(bt * 6.283) * 2, np.sin(bt * 6.283) * 4], -1), .9, seed + 77)[None]; da = np.clip(.95 * np.exp(-zz / .009) + .35 * fn_ * np.exp(-zz / .014) + np.exp(-np.abs(zz - .0060) / .0008) * .5 + np.exp(-np.abs(zz - .0114) / .0008) * .4, 0, 1.3)
    for q in (2, 7): m.add(P, F[mt == q], q, uv, da)
    m.add(np.r_[P[0], [[P[0][:, 0].mean(), P[0][:, 1].mean(), .001]]], np.stack([np.arange(420), np.roll(np.arange(420), -1), np.full(420, 420), np.full(420, 420)], 1), 7)
    # 鞋眼 + 鞋带 + 线脚
    eye = []
    for i, tq in enumerate(np.linspace(.055, .222, 5)):
        for sd in (0, 1):
            t_ = tq if sd == 0 else 1 - tq; s_, th_ = quarter_e(t_, .0098); p, n = surf(s_, th_, .0023); eye.append((i, sd, p[0], n[0]))
            a = np.linspace(0, 2 * math.pi, 20, endpoint=False); q = np.linspace(0, 2 * math.pi, 8, endpoint=False); e1 = np.cross(n[0], [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(n[0], e1); C = p[0] + .0031 * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2); d = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2; P = C[:, None] + .0011 * (np.cos(q)[None, :, None] * d[:, None] + .7 * np.sin(q)[None, :, None] * n[0]); F = gridF(21, 8, wrap=True) % (20 * 8); m.add(P, orient(P.reshape(-1, 3), F, (P - C[:, None]).reshape(-1, 3)), MAT['eyelet'])
            P = p[0] + .0002 * n[0] + np.r_[[np.zeros(3)], .0026 * d]; m.add(P, np.stack([np.zeros(20, int), 1 + np.arange(20), 1 + (np.arange(20) + 1) % 20, np.zeros(20, int)], 1), MAT['lining'])
    E = {(i, sd): (p, n) for i, sd, p, n in eye}
    def lace(pts, ns, w=.0062, tk=.0016, twist=None):
        pts = A(pts); ns = A(ns); n = 40; l = arc(pts) / arc(pts)[-1]; C = CubicSpline(l, pts)(np.linspace(0, 1, n)); Nn = PchipInterpolator(l, ns)(np.linspace(0, 1, n)); tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); Nn -= (Nn * tg).sum(1, keepdims=True) * tg; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True); b = np.cross(tg, Nn)
        tw = np.interp(np.linspace(0, 1, n), [0, .12, .88, 1], [r.normal(.9, .3), r.normal(0, .12), r.normal(0, .12), r.normal(-.9, .3)]); Nn, b = Nn * np.cos(tw)[:, None] + b * np.sin(tw)[:, None], b * np.cos(tw)[:, None] - Nn * np.sin(tw)[:, None]; ww = w * np.interp(np.linspace(0, 1, n), [0, .1, .25, .75, .9, 1], [.55, .8, 1, 1, .8, .55]) * (1 + .04 * np.sin(np.linspace(0, 14, n) + r.uniform(0, 6)))
        a = np.linspace(0, 2 * math.pi, 14, endpoint=False); ca, sa = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8; P = C[:, None] + (ww / 2)[:, None, None] * ca[None, :, None] * b[:, None] + tk / 2 * sa[None, :, None] * Nn[:, None]; Lc = arc(C)[-1]
        m.add(P, orient(P.reshape(-1, 3), gridF(n, 14, wrap=True), (P - C[:, None]).reshape(-1, 3)), MAT['lace'], np.stack([np.broadcast_to(np.linspace(0, Lc, n)[:, None], (n, 14)), np.broadcast_to((ca * w / 2)[None], (n, 14))], -1))
    def cross(p0, n0, p1, n1, lift, sag=0.):
        """从一个鞋眼里冒出来，压着鞋舌过去，到另一个鞋眼边上"""
        q = []; nn = []
        for k in np.linspace(0, 1, 9):
            c = p0 + (p1 - p0) * k + A([0, sag * math.sin(math.pi * k) ** .8, 0]); s_, t_ = proj(c[None]); pp, n = surf(s_, t_, .0021 + lift * math.sin(math.pi * k) + .0012); e = min(k, 1 - k); q.append(pp[0] - n[0] * .0052 * max(0, 1 - e / .06)); nn.append(n[0])
        return q, nn
    lo = side == 'R'      # 右脚鞋带松，往鞋尖方向耷拉；左脚系得紧
    q, nn = cross(*E[(0, 0)], *E[(0, 1)], .0012, .0068 if lo else 0.); lace(q, nn)
    for i in range(4):
        a, b = (0, 1) if i % 2 == 0 else (1, 0); q, nn = cross(*E[(i, a)], *E[(i + 1, b)], .0012, .0040 if lo else 0.); lace(q, nn); q, nn = cross(*E[(i, b)], *E[(i + 1, a)], .0032 if not lo else .0028, .0022 if lo else 0.); lace(q, nn)
    def stitch(ps, ns, ln=.0027, gap=.0011, rr=.00042):
        l = arc(ps); f = CubicSpline(l, ps); fn = PchipInterpolator(l, ns); k = np.arange(gap, l[-1] - ln, ln + gap); a = np.linspace(0, 2 * math.pi, 6, endpoint=False); Vs, Fs = [], []; o = 0
        for x in k:
            q = x + np.linspace(0, ln, 5); C = f(q); n = fn(q); n /= np.linalg.norm(n, axis=1, keepdims=True); tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); b = np.cross(tg, n); h = A([-.0006, .0002, .00035, .0002, -.0006]); C = C + n * h[:, None]; P = C[:, None] + rr * (np.cos(a)[None, :, None] * b[:, None] * 1.1 + np.sin(a)[None, :, None] * n[:, None]); Vs.append(P.reshape(-1, 3)); Fs.append(gridF(5, 6, wrap=True) + o); o += 30
        V = np.concatenate(Vs); F = np.concatenate(Fs); m.add(V, F, MAT['stitch'])
    def seam(t0, t1, w0, w1, n=160):       # 后帮上的一条线
        a = np.linspace(0, 1, n); s, t = quarter_pt(t0 + (t1 - t0) * a, w0 + (w1 - w0) * a); return surf(s, t, .0021)
    def seame(t0, t1, e, n=200):
        s, t = quarter_e(np.linspace(t0, t1, n), e); return surf(s, t, .0021)
    sdT = L
    for e_ in (.0030, .0062):
        q = e_ / sdT * 1.05
        for a_, b_ in ((q, q), (1 - q, 1 - q)): stitch(*seam(a_, b_, .10, 1 - e_ / .058))
        stitch(*seame(q, .245, e_)); stitch(*seame(1 - q, .755, e_))
    stitch(*seame(.25, .75, .0045, 300))
    V, F, M, UV, AT = m.get(); return V, F, M, UV, AT
_ol = None
def outline(bt):
    """鞋底边线（俯视）：前后两个半圈 + 两侧，逆时针"""
    global _ol
    if _ol is None:
        t = np.radians(np.linspace(90, -90, 90)); f = pos(np.full(90, S1), t, rad(np.full(90, S1), t))[:, :2]; sm = np.linspace(YF, YB, 40)[1:-1]; md = pos(sm, np.full(38, -math.pi / 2), rad(sm, np.full(38, -math.pi / 2)))[:, :2]; b = pos(np.full(90, S0), -t, rad(np.full(90, S0), -t))[:, :2]; lt = pos(sm[::-1], np.full(38, math.pi / 2), rad(sm[::-1], np.full(38, math.pi / 2)))[:, :2]; P = np.concatenate([f, md, b, lt]); l = np.r_[arc(P), 0]; P2 = np.r_[P, P[:1]]; l = arc(P2); q = np.linspace(0, l[-1], 800, endpoint=False); X = np.stack([np.interp(q, l, P2[:, k]) for k in (0, 1)], 1)
        k = np.hanning(33); k /= k.sum(); X = np.stack([np.convolve(np.r_[X[-16:, i], X[:, i], X[:16, i]], k, 'valid') for i in (0, 1)], 1); _ol = X
    q = np.asarray(bt) * 800; i = np.floor(q).astype(int); f = (q - i)[:, None]; return _ol[i % 800] * (1 - f) + _ol[(i + 1) % 800] * f
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for nm, seed in (('R', 1), ('L', 2)):
        V, F, M, UV, AT = build(seed, nm)
        if nm == 'L': V = V * [-1, 1, 1]; F = F[:, ::-1]
        np.savez_compressed(f'{OUT}/shoe_{nm}.npz', V=V.astype('f4'), F=F.astype('i4'), M=M.astype('i1'), UV=UV.astype('f4'), A=AT[:, 0].astype('f4'), W=AT[:, 1].astype('f4')); print(nm, len(V), len(F), V.min(0).round(4), V.max(0).round(4))
