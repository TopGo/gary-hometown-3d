"""小植物和碎屑的网格原型，全部 numpy 自己长出来。每株一个 G：顶点、面、UV、顶点色(线性 RGB + 透光比例)、材质号。
材质号 0 = 顶点色叶/茎，1 = 用叶片图集的宽叶，2 = 实心杂物（石子、枝条，不透光）。单位米，原点在根部地面，+Z 上。"""
import numpy as np, math
TAU = 2 * math.pi
def nrm(a): return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
# ---- 颜色（线性反照率） ----
FRESH, YEL, DARK, PALE, PURP = [np.array(c) for c in ((.074, .134, .025), (.128, .176, .036), (.042, .086, .019), (.175, .205, .110), (.115, .048, .042))]
STRAW, GREY, BROWN = [np.array(c) for c in ((.300, .232, .133), (.222, .190, .138), (.142, .090, .050))]
class G:
    def __init__(s): s.V, s.F, s.U, s.C, s.M, s.n = [], [], [], [], [], 0
    def add(s, V, F, U, C, tr=.4, m=0):
        V = np.asarray(V, 'f4'); F = np.asarray(F, 'i4'); n = len(V); C = np.broadcast_to(np.asarray(C, 'f4'), (n, 3)); tr = np.broadcast_to(np.asarray(tr, 'f4'), (n,)); F = np.c_[F, np.full(len(F), -1)] if F.shape[1] == 3 else F
        s.V.append(V); s.F.append(np.where(F >= 0, F + s.n, -1)); s.U.append(np.asarray(U, 'f4')); s.C.append(np.c_[C, tr].astype('f4')); s.M.append(np.full(len(F), m, 'u1')); s.n += n
    def put(s, g, loc=(0, 0, 0), rot=None, sc=1.):
        """把另一株并进来"""
        if not g.V: return s
        V = np.concatenate(g.V) * sc; V = V @ np.asarray(rot, 'f4').T if rot is not None else V; F = np.concatenate(g.F); s.V.append((V + np.asarray(loc, 'f4')).astype('f4')); s.F.append(np.where(F >= 0, F + s.n, -1)); s.U.append(np.concatenate(g.U)); s.C.append(np.concatenate(g.C)); s.M.append(np.concatenate(g.M)); s.n += len(V); return s
    def out(s):
        V = np.concatenate(s.V); F = np.concatenate(s.F); q = F[:, 3] >= 0; ln = np.where(q, 4, 3); loops = F.ravel()[F.ravel() >= 0]; return dict(v=V, l=loops.astype('i4'), s=np.r_[0, np.cumsum(ln)[:-1]].astype('i4'), u=np.concatenate(s.U), c=np.clip(np.concatenate(s.C), 0, 4), m=np.concatenate(s.M))
def R3(rx=0., ry=0., rz=0.):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz); return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
def lerp(a, b, t): t = np.asarray(t)[..., None] if np.ndim(t) else t; return np.asarray(a) * (1 - t) + np.asarray(b) * t
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ---- 基本件 ----
def frame(P, up=(0, 0, 1)):
    T = nrm(np.gradient(P, axis=0)); S = np.cross(T, np.asarray(up, 'f8')); b = np.linalg.norm(S, axis=1) < .06
    if b.any(): S[b] = np.cross(T[b], [.3, 1, .1])
    S = nrm(S); return T, S, np.cross(S, T)
def ribbon(g, P, hw, C, tr=.4, fold=.3, nx=2, roll=0., m=0, cell=None, hmax=None, wave=0., wf=3., ph=0., up=(0, 0, 1), cup=1., vr=(0, 1), rim=None):
    """沿 P 走的叶带。hw 半宽；fold 两边往上折的角；cell 图集格子号（按真实宽度取 UV）；wave 波浪边"""
    P = np.asarray(P, 'f8'); n = len(P); hw = np.broadcast_to(np.asarray(hw, 'f8'), (n,)); T, S, N = frame(P, up); ro = np.broadcast_to(np.asarray(roll, 'f8'), (n,))[:, None]; S, N = S * np.cos(ro) + N * np.sin(ro), N * np.cos(ro) - S * np.sin(ro)
    s = np.linspace(-1, 1, nx + 1); t = np.linspace(0, 1, n); fo = np.broadcast_to(np.asarray(fold, 'f8'), (n,)); a = np.abs(s); V = P[:, None] + S[:, None] * (hw[:, None] * s * np.cos(fo)[:, None])[..., None] + N[:, None] * (hw[:, None] * a ** cup * np.sin(fo)[:, None])[..., None]
    if wave: V = V + N[:, None] * (wave * hw[:, None] * a ** 1.5 * np.sin(t[:, None] * wf * TAU + ph + s * 1.7))[..., None]
    k = np.arange(n - 1)[:, None] * (nx + 1) + np.arange(nx)[None]; F = np.stack([k, k + 1, k + nx + 2, k + nx + 1], -1).reshape(-1, 4); C = np.asarray(C, 'f8'); C = np.broadcast_to(C, (n, 3)) if C.ndim == 1 or C.shape == (3,) else C
    if C.ndim == 2: C = np.broadcast_to(C[:, None], (n, nx + 1, 3))
    if rim is not None: C = C * (1 + rim * (1 - a))[None, :, None]
    if cell is None: U = np.stack(np.broadcast_arrays(s[None] * .5 + .5, (vr[0] + (vr[1] - vr[0]) * t)[:, None]), -1)
    else: hm = hmax or hw.max(); U = np.stack(np.broadcast_arrays((cell % 4 + .5 + .47 * s[None] * hw[:, None] / hm) / 4, (cell // 4 + .03 + .94 * (vr[0] + (vr[1] - vr[0]) * t)[:, None]) / 4), -1)
    tt = np.broadcast_to(np.asarray(tr, 'f8'), (n,)); g.add(V.reshape(-1, 3), F, U.reshape(-1, 2), C.reshape(-1, 3), np.repeat(tt, nx + 1), m); return V
def arc(p0, az, el, L, n, droop, rng, waz=.12, pw=1.3, floor=.0015):
    t = np.linspace(0, 1, n); e = el - droop * t ** pw; a = az + waz * rng.normal() * t + waz * .5 * np.sin(t * rng.uniform(2, 6) + rng.uniform(0, 6)); d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1) * L / (n - 1); P = np.asarray(p0, 'f8') + np.r_[np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) / 2, 0)]
    if floor is not None: P[:, 2] = np.maximum(P[:, 2], floor * (1 + 2 * t))
    return P
def tube(g, P, r, C, k=5, tr=0., m=0, flat=1.):
    P = np.asarray(P, 'f8'); n = len(P); T, S, N = frame(P); r = np.broadcast_to(np.asarray(r, 'f8'), (n,)); a = np.arange(k) * TAU / k; V = P[:, None] + (S[:, None] * np.cos(a)[None, :, None] + N[:, None] * np.sin(a)[None, :, None] * flat) * r[:, None, None]; i = np.arange(n - 1)[:, None] * k; j = np.arange(k)[None]; F = np.stack([i + j, i + (j + 1) % k, i + k + (j + 1) % k, i + k + j], -1).reshape(-1, 4)
    C = np.asarray(C, 'f8'); C = np.broadcast_to(C, (n, 3)); U = np.stack(np.broadcast_arrays((a / TAU)[None], np.linspace(0, 1, n)[:, None]), -1); g.add(V.reshape(-1, 3), F, U.reshape(-1, 2), np.repeat(C, k, 0), tr, m)
def along(P, t): t = np.clip(t, 0, 1) * (len(P) - 1); i = np.minimum(np.floor(t).astype(int), len(P) - 2); f = (t - i)[..., None] if np.ndim(t) else t - i; return P[i] * (1 - f) + P[i + 1] * f
def blade_hw(n, w, p=.55, tip=.0001): t = np.linspace(0, 1, n); return np.maximum(w / 2 * np.minimum(1, (.55 + 2.2 * t)) * (1 - t ** 3) ** p, tip)
def gcol(n, rng, dry=0., base=PALE, mid=None, k=.5):
    """草叶颜色：根部发白，中段绿，叶尖先枯；dry 0–1"""
    t = np.linspace(0, 1, n); mid = lerp(lerp(DARK, FRESH, rng.random()), YEL, rng.random() ** 1.5 * .9) if mid is None else mid; c = lerp(base, mid, ss(0, .22, t)); s = lerp(STRAW, GREY, rng.random()) * rng.uniform(.75, 1.1)
    e = 1.15 - dry * 1.35 + rng.normal(0, .05); f = ss(e - .22, e + .06, t); c = lerp(c, lerp(mid * [1.7, 1.2, .8], s, ss(.0, .7, f)), f); return c * rng.uniform(.82, 1.15), .42 - .22 * f
def grass_blade(g, rng, p0, az, el, L, w, droop, dry=0., n=7, fold=.35, mid=None, waz=.15, floor=.0015, base=PALE):
    P = arc(p0, az, el, L, n, droop, rng, waz, floor=floor); C, tr = gcol(n, rng, dry, base, mid); ribbon(g, P, blade_hw(n, w), C, tr, fold * np.linspace(1.2, .5, n), 2, roll=rng.normal(0, .35) * np.linspace(0, 1, n) + rng.normal(0, .15), rim=.16); return P
# ================================================================ 各种草
def turf(rng, nb=34, R=.028, L=(.018, .062), w=(.0011, .0022), dry=.4):
    """狗牙根一类的矮草皮：细、短、枯的多"""
    g = G()
    for _ in range(nb):
        a, r = rng.uniform(0, TAU), R * math.sqrt(rng.random()); az = a + rng.normal(0, 1.2); dd = rng.random() < dry; grass_blade(g, rng, (r * math.cos(a), r * math.sin(a), -.002), az, rng.uniform(.15, 1.45), rng.uniform(*L), rng.uniform(*w), rng.uniform(.2, 1.4), dry=rng.uniform(.75, 1.3) if dd else max(0, rng.normal(.15, .2)), n=5, fold=.45, waz=.4)
    return g
def straw(rng, nb=12, R=.05, L=(.03, .11)):
    """贴地的枯草段"""
    g = G()
    for _ in range(nb):
        a, r = rng.uniform(0, TAU), R * math.sqrt(rng.random()); P = arc((r * math.cos(a), r * math.sin(a), rng.uniform(.001, .008)), rng.uniform(0, TAU), rng.normal(.02, .12), rng.uniform(*L), 6, rng.normal(0, .3), rng, .5); c = lerp(STRAW, GREY, rng.random()) * rng.uniform(.6, 1.15); c = lerp(c, BROWN, rng.random() ** 2 * .7); ribbon(g, P, blade_hw(6, rng.uniform(.0012, .0036)), c, .2, rng.uniform(-.2, .7), 2, roll=rng.uniform(-1.2, 1.2) + np.linspace(0, rng.normal(0, 1.2), 6))
    return g
def _fingers(g, rng, tip, az, el, nf, L, w, col, sp=26, flat=False):
    """指状花序：牛筋草粗、一侧两排小穗；马唐细"""
    for i in range(nf):
        a = az + (i - (nf - 1) / 2) * rng.uniform(.45, .8) + rng.normal(0, .12); P = arc(tip, a, el * rng.uniform(.3, 1.) + rng.normal(0, .15), L * rng.uniform(.75, 1.1), 8, rng.uniform(.1, .9), rng, .15); c = col * rng.uniform(.8, 1.2); tube(g, P, w * .22, c * .9, 3)
        T, S, N = frame(P); t = np.linspace(.03, .98, sp); Q = along(P, t); Tq, Sq, Nq = along(T, t), along(S, t), along(N, t); ln = w * 1.5 * (1 - .4 * t ** 3)
        for sd in (-1, 1):            # 小穗：一片片斜贴着的菱形
            d = nrm(Tq * .95 + Sq * sd * .55 + Nq * .25) * ln[:, None] * rng.uniform(.8, 1.2, (sp, 1)); b = Q + Sq * sd * w * .12; s2 = nrm(np.cross(d, Nq)) * w * .27; V = np.stack([b, b + d * .5 + s2, b + d, b + d * .5 - s2, b + d * .5 + Nq * w * .3], 1).reshape(-1, 3); k = np.arange(sp)[:, None] * 5; F = (k[:, None] + np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])[None]).reshape(-1, 3); cc = np.repeat(c[None] * rng.uniform(.75, 1.25, (sp, 1)), 5, 0) * np.tile([.8, 1, 1.15, 1, 1.1], sp)[:, None]; g.add(V, F, np.zeros((len(V), 2)), cc, .2)
def eleusine(rng, size=1., heads=.35, dry=.2, nc=None):
    """牛筋草：贴地放射的扁秆，根部发白，叶子对折"""
    g = G(); nc = nc or rng.integers(9, 17); a0 = rng.uniform(0, TAU); mid = lerp(FRESH, DARK, rng.random() * .7)
    for i in range(nc):
        az = a0 + i * TAU / nc + rng.normal(0, .3); el = rng.uniform(.10, .95) if rng.random() < .8 else rng.uniform(.9, 1.3); L = rng.uniform(.045, .13) * size; P = arc((.006 * math.cos(az), .006 * math.sin(az), 0), az, el, L, 6, rng.uniform(-.15, .35), rng, .12, floor=.002); tube(g, P, np.linspace(.0024, .0014, 6) * size, np.array([lerp(PALE * 1.25, mid * 1.5, t) for t in np.linspace(0, 1, 6)]), 4, .1, flat=.55); nl = rng.integers(3, 6)
        for j in range(nl):
            t = (j + rng.uniform(.4, .9)) / nl; p = along(P, t); sd = 1 if j % 2 else -1; grass_blade(g, rng, p, az + sd * rng.uniform(.1, .55), el + rng.uniform(.05, .6), rng.uniform(.05, .135) * size, rng.uniform(.0030, .0050) * size, rng.uniform(.4, 1.5), dry=max(0, rng.normal(.55 if j == 0 else .12, .25) + dry * .5), n=8, fold=rng.uniform(.4, .95), mid=mid * rng.uniform(.8, 1.3))
        if rng.random() < heads:
            Q = arc(P[-1], az + rng.normal(0, .15), el + rng.uniform(.1, .5), rng.uniform(.07, .17) * size, 7, rng.uniform(.2, .8), rng, .1); old = rng.random(); hc = lerp(np.array([.13, .15, .055]), lerp(STRAW * .75, BROWN, rng.random() * .6), old); tube(g, Q, .0008 * size, lerp(mid * 1.4, STRAW * .8, old), 4); _fingers(g, rng, Q[-1], az, el * .5, rng.integers(2, 6), rng.uniform(.045, .085) * size, .0040 * size, hc)
    return g
def digitaria(rng, size=1., heads=.5, dry=.25, nc=None):
    """马唐：匍匐、节上生根，叶短宽软，叶鞘发紫，指状花序很细"""
    g = G(); nc = nc or rng.integers(5, 10); mid = lerp(YEL * .85, FRESH, rng.random()); pu = rng.uniform(.1, .6)
    for i in range(nc):
        az = rng.uniform(0, TAU); L = rng.uniform(.09, .30) * size; el = rng.uniform(.08, .7); P = arc((0, 0, .002), az, el, L, 9, rng.uniform(-.5, .4), rng, .4, floor=.003); tube(g, P, np.linspace(.0013, .0008, 9) * size, lerp(lerp(PALE, PURP, pu), mid * 1.3, .4), 4, .1); nl = max(3, int(L / .028))
        for j in range(nl):
            t = (j + rng.uniform(.3, .8)) / nl; p = along(P, t); sd = 1 if j % 2 else -1; grass_blade(g, rng, p, az + sd * rng.uniform(.35, 1.1), rng.uniform(.15, .8), rng.uniform(.030, .080) * size, rng.uniform(.0042, .0078) * size, rng.uniform(.4, 1.6), dry=max(0, rng.normal(.65 - .6 * t, .25) + dry * .4), n=7, fold=rng.uniform(.1, .5), mid=lerp(mid * rng.uniform(.8, 1.2), PURP * 1.2, max(0, rng.normal(pu * .25, .15))))
        if rng.random() < heads: Q = arc(P[-1], az, el + rng.uniform(.3, .9), rng.uniform(.06, .15) * size, 6, rng.uniform(.1, .6), rng, .1); hc = lerp(np.array([.15, .13, .07]), PURP * 1.5, rng.random() * .7); tube(g, Q, .0006 * size, mid * 1.3, 3); _fingers(g, rng, Q[-1], az, .7, rng.integers(3, 8), rng.uniform(.05, .10) * size, .0016 * size, hc, sp=18)
    return g
def foxtail(rng, size=1., nc=None, tall=1., dry=.3):
    """狗尾草：直立细秆，毛茸茸的穗低头"""
    g = G(); nc = nc or rng.integers(2, 6); mid = lerp(FRESH, YEL, rng.random())
    for i in range(nc):
        az = rng.uniform(0, TAU); L = rng.uniform(.16, .42) * size * tall; el = rng.uniform(.75, 1.5); old = np.clip(rng.normal(.45, .3), 0, 1); p0 = (rng.normal(0, .012), rng.normal(0, .012), 0); P = arc(p0, az, el, L, 12, rng.uniform(.0, .55), rng, .15); sc = lerp(mid * 1.3, STRAW * .85, old * .8); tube(g, P, np.linspace(.0012, .0007, 12) * size, sc, 4)
        for j in range(rng.integers(3, 6)): t = rng.uniform(.05, .72); grass_blade(g, rng, along(P, t), az + rng.uniform(0, TAU), rng.uniform(.5, 1.2), rng.uniform(.07, .16) * size, rng.uniform(.0030, .0056) * size, rng.uniform(.7, 2.), dry=max(0, rng.normal(.75 - t * .6, .25) + dry * .3), n=9, fold=.3, mid=mid * rng.uniform(.85, 1.2))
        LL = rng.uniform(.028, .062) * size; D = nrm(P[-1] - P[-2]); e0 = math.asin(D[2]); a0 = math.atan2(D[1], D[0]); Q = arc(P[-1], a0, e0, LL, 9, rng.uniform(.5, 1.7), rng, .1, floor=None); T, S, N = frame(Q); prof = np.array([.35, .8, 1, 1, .98, .92, .8, .6, .25]); hc = lerp(np.array([.12, .155, .05]), np.array([.30, .22, .11]), old); tube(g, Q, prof * .0026 * size, hc, 6, .2)
        ng = 90; t = rng.random(ng); a = rng.uniform(0, TAU, ng); q = along(Q, t); d = nrm(along(S, t) * np.cos(a)[:, None] + along(N, t) * np.sin(a)[:, None]); tt = along(T, t); pr = np.interp(t, np.linspace(0, 1, 9), prof)[:, None] * size; b = q + d * pr * .0022; s2 = nrm(np.cross(d, tt)) * .0008 * size; V = np.stack([b + s2 - tt * .0011, b - s2 - tt * .0011, b + tt * .0014 + d * .0009 * size], 1).reshape(-1, 3); g.add(V, np.arange(ng * 3).reshape(-1, 3), np.zeros((ng * 3, 2)), np.repeat(hc[None] * rng.uniform(.7, 1.4, (ng, 1)), 3, 0), .25)     # 籽
        nb = 260; t = rng.random(nb); a = rng.uniform(0, TAU, nb); q = along(Q, t); d = nrm(along(S, t) * np.cos(a)[:, None] + along(N, t) * np.sin(a)[:, None]); tt = along(T, t); pr = np.interp(t, np.linspace(0, 1, 9), prof)[:, None] * size; b = q + d * pr * .002; e = b + nrm(d + tt * rng.uniform(.5, 1.6, (nb, 1))) * rng.uniform(.005, .0095, (nb, 1)) * size; s2 = nrm(np.cross(e - b, tt)) * .00011; V = np.stack([b + s2, b - s2, e], 1).reshape(-1, 3); g.add(V, np.arange(nb * 3).reshape(-1, 3), np.zeros((nb * 3, 2)), np.repeat(lerp(hc * 1.6, np.array([.42, .33, .20]), .5)[None] * rng.uniform(.8, 1.2, (nb, 1)), 3, 0), .6)
    return g
# ================================================================ 宽叶
def leaf(g, rng, p0, az, el, L, W, droop, cell, prof, n=14, nx=6, fold=.25, wave=.0, wf=2.5, col=1., tr=.38, roll=None, pet=0., pc=None, pr=.0011, cup=1.3, floor=.0012, waz=.12, curl=0.):
    """一片宽叶。prof(t) 半宽轮廓 0–1；pet 叶柄长"""
    if pet > 0: Q = arc(p0, az, el, pet, 6, droop * .35, rng, waz * .5, floor=floor); tube(g, Q, np.linspace(pr * 1.25, pr, 6), pc if pc is not None else PALE * .9, 5, .1); D = nrm(Q[-1] - Q[-2]); p0 = Q[-1]; el = math.asin(np.clip(D[2], -1, 1)); az = math.atan2(D[1], D[0])
    P = arc(p0, az, el, L, n, droop, rng, waz, 1.2, floor); t = np.linspace(0, 1, n); hw = np.maximum(W / 2 * prof(t), .0002); c = np.asarray(col) * rng.uniform(.85, 1.15); return ribbon(g, P, hw, np.broadcast_to(c * np.ones(3), (n, 3)), tr, fold + curl * t, nx, roll=(rng.normal(0, .2) if roll is None else roll) * np.linspace(.3, 1, n), m=1, cell=cell, hmax=W / 2, wave=wave, wf=wf, ph=rng.uniform(0, 6), cup=cup)
ov = lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** .72) ** .85 * .98 + .02                       # 卵形
def ob(t): return ss(0, .1, t) * (.16 + .84 * ss(.12, .70, t)) * np.sqrt(np.maximum(0, 1 - ss(.70, 1.02, t) ** 1.6))      # 匙形
def plantago(rng, size=1., spikes=None):
    """车前草：一圈宽叶，五到七条平行脉，叶边有波，穗子细长"""
    g = G(); nl = rng.integers(6, 12); a0 = rng.uniform(0, TAU)
    for i in range(nl):
        k = i / nl; az = a0 + i * 2.4 + rng.normal(0, .15); s = size * rng.uniform(.6, 1.1) * (1 - .45 * k); old = rng.random() < .28 * (1 - k); c = np.array([1.25, 1.02, .75]) * rng.uniform(.9, 1.15) if old else np.array([1., 1., 1.]); leaf(g, rng, (.004 * math.cos(az), .004 * math.sin(az), .001), az, rng.uniform(.15, .45) + k * .75, .075 * s, .047 * s, rng.uniform(.35, .9), 1 if old or rng.random() < .3 else 0, ov, 14, 8, .28, .16, rng.uniform(1.5, 3.), c, pet=rng.uniform(.02, .05) * s, pc=lerp(PALE, PURP, rng.random() * .35), pr=.0016 * size, cup=1.6)
    for _ in range(rng.integers(0, 4) if spikes is None else spikes):
        az = rng.uniform(0, TAU); L = rng.uniform(.08, .19) * size; P = arc((0, 0, 0), az, rng.uniform(.7, 1.45), L, 12, rng.uniform(-.2, .4), rng, .15); old = rng.random(); c = lerp(np.array([.10, .135, .045]), np.array([.13, .085, .045]), old); tube(g, P[:6], .0009 * size, c * 1.2, 4); tube(g, P[5:], np.linspace(.0016, .0011, 7) * size, c, 6)
        ng = 110; t = rng.uniform(.44, 1, ng); a = rng.uniform(0, TAU, ng); T, S, N = frame(P); q = along(P, t); d = nrm(along(S, t) * np.cos(a)[:, None] + along(N, t) * np.sin(a)[:, None]); tt = along(T, t); b = q + d * .0014 * size; s2 = nrm(np.cross(d, tt)) * .0009 * size; V = np.stack([b + s2, b - s2, b + tt * .0022 * size + d * .0010 * size], 1).reshape(-1, 3); g.add(V, np.arange(ng * 3).reshape(-1, 3), np.zeros((ng * 3, 2)), np.repeat(c[None] * rng.uniform(.6, 1.5, (ng, 1)), 3, 0), .15)
    return g
def _lob(rng, n=30):
    """蒲公英的倒向裂片轮廓"""
    t = np.linspace(0, 1, n); k = rng.integers(4, 6); saw = np.mod(t * k + rng.random(), 1.); lob = .42 + .58 * (1 - saw) ** 1.1 * ss(0, .12, saw) * 1.25; lob = lerp(lob[:, None], np.ones((n, 1)), ss(.68, .85, t))[:, 0]; e = ss(0, .3, t) * .75 + .25 * ss(.3, .8, t); return lambda x: np.interp(x, t, lob * e * np.sqrt(np.maximum(0, 1 - ss(.80, 1.01, t) ** 2)) + .05 * (1 - t))
def dandelion(rng, size=1.):
    g = G(); nl = rng.integers(8, 15); a0 = rng.uniform(0, TAU)
    for i in range(nl): k = i / nl; az = a0 + i * 2.4 + rng.normal(0, .2); s = size * rng.uniform(.6, 1.1) * (1 - .4 * k); leaf(g, rng, (.003 * math.cos(az), .003 * math.sin(az), .001), az, rng.uniform(.1, .45) + k * .6, .115 * s, .030 * s, rng.uniform(.3, 1.), 2, _lob(rng), 30, 4, .22, .10, 3., np.array([1.2, 1., .8]) if rng.random() < .2 * (1 - k) else 1., pet=.012 * s, pc=lerp(PALE, PURP, .3 + .5 * rng.random()), pr=.0014 * size)
    return g
def fleabane(rng, size=1.):
    """一年蓬的基生叶：匙形、粗齿、浅绿带毛"""
    g = G(); nl = rng.integers(7, 14); a0 = rng.uniform(0, TAU)
    for i in range(nl):
        k = i / nl; az = a0 + i * 2.4 + rng.normal(0, .2); s = size * rng.uniform(.6, 1.1) * (1 - .4 * k); te = rng.uniform(5, 7); ph = rng.random(); pf = lambda x: ob(x) * (1 - .16 * np.mod(x * te + ph, 1.) * ss(.35, .55, x)); leaf(g, rng, (.003 * math.cos(az), .003 * math.sin(az), .001), az, rng.uniform(.12, .4) + k * .7, .085 * s, .028 * s, rng.uniform(.3, 1.), 3, pf, 26, 4, .25, .12, 2., np.array([1.25, 1., .8]) if rng.random() < .2 * (1 - k) else 1., pet=.02 * s, pc=PALE, pr=.0011 * size)
    return g
def oxalis(rng, size=1., nl=None):
    """酢浆草：匍匐细茎，三片倒心形小叶，有的发红，几朵小黄花"""
    g = G(); nl = nl or rng.integers(22, 48); red = max(0, rng.normal(.1, .25)); st = [arc((0, 0, .002), rng.uniform(0, TAU), .05, rng.uniform(.03, .085) * size, 7, 0, rng, .6) for _ in range(rng.integers(3, 6))]
    for P in st: tube(g, P, .0006 * size, lerp(PALE * .8, PURP * 1.4, .5), 4)
    def lf(p, az, el, s, c):
        """一片倒心形小叶，沿中脉对折"""
        t = np.linspace(0, 1, 6); P = arc(p, az, el, .0088 * s, 6, .5, rng, .05, floor=.001); hw = np.array([.06, .42, .78, 1., .95, .62]) * .0052 * s; V = ribbon(g, P, hw, c * np.ones(3), .45, .42, 4, m=1, cell=4, hmax=.0052 * s, cup=1.); q = g.V[-1].reshape(6, 5, 3); nt = nrm(P[-1] - P[-2]) * .0021 * s; q[-1, 2] -= nt * .9; q[-1, 1] += nt * .35; q[-1, 3] += nt * .35
    for i in range(nl):
        P = st[rng.integers(len(st))]; b = along(P, rng.random()); az = rng.uniform(0, TAU); s = size * rng.uniform(.55, 1.2); Q = arc(b, az, rng.uniform(.6, 1.5), rng.uniform(.010, .036) * size, 5, rng.uniform(-.2, .5), rng, .2); tube(g, Q, .00042 * size, lerp(PALE * .8, PURP * 1.5, rng.random() * .8), 3); a0 = rng.uniform(0, TAU); sl = rng.random() < .12; c = lerp(np.ones(3), np.array([2.4, .55, .8]), np.clip(red + rng.normal(0, .15), 0, .8)) * rng.uniform(.8, 1.2)
        for k in range(3): lf(Q[-1], a0 + k * TAU / 3 + rng.normal(0, .08), -.7 if sl else rng.uniform(-.1, .35), s, c)
    for _ in range(rng.integers(0, 4)):
        b = along(st[rng.integers(len(st))], rng.random()); Q = arc(b, rng.uniform(0, TAU), 1.3, rng.uniform(.025, .045) * size, 5, .3, rng, .2); tube(g, Q, .0005 * size, PALE * .8, 3); a0 = rng.uniform(0, TAU)
        for k in range(5): P = arc(Q[-1], a0 + k * TAU / 5, .75, .0062 * size, 4, 1.1, rng, .03, floor=None); ribbon(g, P, np.array([.18, .6, 1., .7]) * .0025 * size, np.array([.72, .48, .02]) * rng.uniform(.85, 1.1), .4, .2, 2)
    return g
def spurge(rng, size=1.):
    """斑地锦：红茎贴地放射，对生小叶，中间一块紫斑"""
    g = G()
    def go(p, az, L, s, d):
        P = arc(p, az, .03, L, 8, .02, rng, .75, floor=.0012); tube(g, P, np.linspace(.0008, .0004, 8) * s, np.array([.24, .085, .06]) * rng.uniform(.7, 1.2), 4); n = int(L / (.0055 * s)); 
        for j in range(n):
            t = (j + .6) / n; q = along(P, t)
            for sd in (-1, 1):
                if rng.random() < .08: continue
                LL = rng.uniform(.0055, .0085) * s * (1 - .35 * t); Q = arc(q, az + sd * rng.uniform(.9, 1.35), rng.uniform(.0, .35), LL, 5, .3, rng, .08, floor=.0012); c = lerp(np.array([1.75, 1.7, 1.4]), np.array([3., 1.2, 1.2]), max(0, rng.normal(.10, .15))) * rng.uniform(.8, 1.15); ribbon(g, Q, np.array([.35, .9, 1., .85, .3]) * LL * .30, c, .3, .18, 2, m=1, cell=6, hmax=LL * .27)
            if d and rng.random() < .34: go(q, az + rng.choice([-1, 1]) * rng.uniform(.4, .8), L * (1 - t) * .8, s * .92, d - 1)
    a0 = rng.uniform(0, TAU); n = rng.integers(5, 10)
    for i in range(n): go(np.array([0, 0, .0015]), a0 + i * TAU / n + rng.normal(0, .25), rng.uniform(.04, .11) * size, size, 1)
    return g
def pennywort(rng, size=1., nl=None):
    """天胡荽：小圆叶铺一片，叶边圆齿"""
    g = G(); nl = nl or rng.integers(35, 70); R = .055 * size
    for _ in range(nl):
        a, r = rng.uniform(0, TAU), R * math.sqrt(rng.random()); p = np.array([r * math.cos(a), r * math.sin(a), 0]); Q = arc(p, rng.uniform(0, TAU), rng.uniform(.7, 1.5), rng.uniform(.006, .022) * size, 4, .3, rng, .2); tube(g, Q, .00045 * size, PALE * .8, 3); rr = rng.uniform(.0035, .0078) * size; k = 14; an = np.arange(k) / k * (TAU * .93) + rng.uniform(0, TAU); rad = rr * (1 + .09 * np.cos(np.arange(k) / k * TAU * 7)); M = R3(rng.normal(0, .3), rng.normal(0, .3), 0)
        V = np.c_[rad * np.cos(an), rad * np.sin(an), rr * .16 * np.cos(np.arange(k) * TAU / k * 3)]; V = np.r_[[[0, 0, 0]], V * [.55, .55, .3], V]; V = V @ M.T + Q[-1]; F = [(0, 1 + i, 1 + (i + 1) % k) for i in range(k - 1)]; F2 = [(1 + i, 1 + k + i, 1 + k + i + 1, 2 + i) for i in range(k - 1)]; U = np.r_[[[.5, .5]], np.c_[.5 + .26 * np.cos(an), .5 + .26 * np.sin(an)], np.c_[.5 + .47 * np.cos(an), .5 + .47 * np.sin(an)]]; U = (U + [5 % 4, 5 // 4]) / 4; g.add(V, np.array([f + (-1,) for f in F] + F2), U, np.ones(3) * rng.uniform(.75, 1.3) * [1 + .3 * rng.random(), 1, 1], .45, 1)
    return g
def sprout(rng, size=1.):
    """刚冒出来的小苗：两片子叶加一两片真叶"""
    g = G(); h = rng.uniform(.004, .014) * size; az = rng.uniform(0, TAU); P = arc((0, 0, -.001), az, 1.3, h, 4, .3, rng, .2, floor=None); tube(g, P, .0004 * size, lerp(PALE, PURP, rng.random() * .6), 3); c = lerp(FRESH, YEL, rng.random()) * rng.uniform(1., 1.6)
    for k in range(rng.integers(2, 6)): L = rng.uniform(.004, .012) * size; Q = arc(P[-1], az + k * TAU / 2 * (1 if k < 2 else .5) + rng.normal(0, .2), rng.uniform(.1, .8), L, 5, .6, rng, .1, floor=None); ribbon(g, Q, np.array([.25, .8, 1, .85, .2]) * L * rng.uniform(.18, .34), c * rng.uniform(.85, 1.2), .45, .2, 2)
    return g
def runner(rng, L=.35, size=1.):
    """狗牙根的匍匐茎：爬上水泥地，每节一撮短叶"""
    g = G(); P = arc((0, 0, .003), 0, .0, L, 26, 0, rng, 1.3, floor=.0018); P[:, 1] += np.cumsum(rng.normal(0, .0022, 26)); P[:, 2] += .0015 * np.abs(np.sin(np.linspace(0, 14, 26))); tube(g, P, np.linspace(.0010, .0006, 26) * size, np.array([lerp(np.array([.20, .13, .075]), PALE * .8, t) for t in np.linspace(0, 1, 26)]), 4); n = int(L / .021)
    for j in range(n):
        t = np.clip((j + .8 + rng.normal(0, .25)) / n, 0, 1); q = along(P, t); D = along(P, min(1, t + .03)) - along(P, max(0, t - .03)); a = math.atan2(D[1], D[0]); sd = 1 if j % 2 else -1
        if rng.random() < .22: continue
        for _ in range(rng.integers(1, 7)): grass_blade(g, rng, q, a + sd * rng.uniform(.2, 1.3), rng.uniform(.05, .75), rng.uniform(.012, .042) * size, rng.uniform(.0013, .0024) * size, rng.uniform(.2, 1.1), dry=max(0, rng.normal(.45 * (1 - t), .3)), n=5, fold=.4)
    return g
