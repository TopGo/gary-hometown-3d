"""柿子树。数据由 scene/work/tree/ 里的脚本离线长好、画好，存在 scene/tex/tree/；这里只负责装起来：
枝干一张网格 + 叶子/果子实例，风由几何节点按帧号算（每帧独立，不用缓存）。给别人用的：fallen_leaves(n)。"""
from lib.core import *
from lib import mats; from lib.mats import NT
D = OWN + '/tree'; FPS = 30.
WD = np.array([-.3556, .9346, 0.])          # 风吹向（大致东南风）
LEAVES = [f'm{i:02d}' for i in range(12)] + [f'h{i:02d}' for i in range(8)]; CURLY = (9, 10, 11)      # 哪几种是卷得厉害的
# ---------------------------------------------------------------- 网格小工具
def fmesh(name, V, F, uv=None, smooth=True):
    """V: Nx3；F: Mx4（三角形第四个写 -1）；uv: 每顶点一对。"""
    V = np.asarray(V, 'f'); F = np.asarray(F, 'i'); n = np.where(F[:, 3] < 0, 3, 4); st = np.r_[0, np.cumsum(n)[:-1]].astype('i'); li = F.ravel()[F.ravel() >= 0]
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(len(li)); me.loops.foreach_set('vertex_index', li); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', st)
    me.update(calc_edges=True)
    if uv is not None: l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uv, 'f')[li].ravel())
    if smooth: me.shade_smooth()
    return me
def attr(me, name, a, ty=None):
    a = np.asarray(a); ty = ty or ('FLOAT_VECTOR' if a.ndim == 2 and a.shape[1] == 3 else 'INT' if a.dtype.kind in 'iu' else 'FLOAT')
    x = me.attributes.new(name, ty, 'POINT'); x.data.foreach_set('vector' if ty == 'FLOAT_VECTOR' else 'value', a.astype('i' if ty == 'INT' else 'f').ravel()); return x
def nz(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
# ---------------------------------------------------------------- 枝干
def bark_height():
    im = bpy.data.images.load(D + '/bark_h.png', check_existing=True); w, h = im.size; a = np.empty(w * h * 4, 'f'); im.pixels.foreach_get(a); return a.reshape(h, w, 4)[::2, ::2, 0]
class Chain:
    """一条枝：中心线、标架、半径、贴图坐标；relief(q, θ) 给出任意一点的真实半径（起伏、树结、疤、树皮高低都在里面）。"""
    def __init__(s, P, r, K, M, pr, near, rng, H, trunk=False):
        s.H = H; s.trunk = trunk; L = len(P); sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s.nodes = sl; rm = s.rm = r.max(); s.big = rm > .026; st = .0085 if s.big else np.clip(rm * (.8 if near else 2.2), .005 if near else .015, .012 if near else .026)
        n = s.n = max(3, int(sl[-1] / st) + 1); q = s.q = np.linspace(0, sl[-1], n); k = np.clip(np.searchsorted(sl, q, 'right') - 1, 0, L - 2); t = ((q - sl[k]) / np.maximum(sl[k + 1] - sl[k], 1e-9))[:, None]; E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        a, b, e, f = E[k], E[k + 1], E[k + 2], E[k + 3]; Q = .5 * (2 * b + (-a + e) * t + (2 * a - 5 * b + 4 * e - f) * t ** 2 + (-a + 3 * b - 3 * e + f) * t ** 3)
        if K[-1] >= 3 and K[-1] < 6 and rm < .012: Q = .30 * Q + .70 * (b * (1 - t) + e * t)      # 小枝一节一节硬折，不画弧线
        s.Q = Q; R = np.interp(q, sl, r); s.M = M[k] * (1 - t[:, :, None]) + M[k + 1] * t[:, :, None]; s.K = np.interp(q, sl, K)
        if pr: R = R * (1 + (.60 if r.max() > .016 else .85) * np.exp(-((q / (pr * (1.35 if r.max() > .016 else 1.7))) ** 2)))      # 枝领
        s.R = R; s.Rm = R + (max(pr * .92, rm) - R) * np.exp(-(q / (max(pr, 1e-4) * 3.2)) ** 2) if pr else R.copy(); T = s.T = nz(np.gradient(Q, axis=0)); N = np.zeros_like(T); N[0] = nz(np.cross(T[0], [.3, .2, 1.]))
        for i in range(1, n): w = N[i - 1] - T[i] * (N[i - 1] @ T[i]); N[i] = w / (np.linalg.norm(w) + 1e-9)
        s.N = N; s.B = np.cross(T, N); s.S = int(np.clip(2 * np.pi * rm / (.0075 if s.big else .0042 if rm > .006 else .0024 if near else .0032), 5, 96)); s.ph = rng.uniform(0, 6.28); s.pr = pr; s.reps = 2 if rm > .040 else 1; s.uo, s.tw, s.vs = rng.uniform(0, 1), (.16 if trunk else rng.uniform(-.22, .22)), (1. if trunk else rng.uniform(.52, .74)); s.tone = rng.uniform(.72, 1.18); s.tab = rng.uniform(-1, 1, (3, 97, 24)); s.vv = np.r_[0, np.cumsum(np.diff(q) / (np.pi * (R[1:] + R[:-1])))] * s.reps + rng.uniform(0, 1); s.kn = []
        if rm > .0095:   # 树结：隔一段鼓个包，有的中间凹下去（掉了的小枝、截过的疤）
            kq = [(rng.uniform(.05, 1) * sl[-1], rng.uniform(0, 6.28), rng.uniform(.55, 1.1), rng.uniform(.14, .34), rng.uniform() < .4) for _ in range(int(sl[-1] / .30))]
            if trunk: kq = [(q[np.argmin(np.abs(Q[:, 2] - zc))], v0, sz, am_, ho) for zc, v0, sz, am_, ho in ((.86, (-.34, .94, .05), .36, .19, True), (.50, (-.86, .10, 0), .30, .15, True), (.64, (.75, .55, 0), .62, .30, False), (.24, (-.55, .75, 0), .55, .16, False), (1.42, (-.70, .60, 0), .42, .24, True))] + [k_ for k_ in kq if k_[0] > 1.7]
            for q0, t0, sz, amk, hol in kq:
                j = int(np.argmin(np.abs(q - q0)))
                if not np.isscalar(t0): v0 = nz(np.array(t0)); t0 = math.atan2(v0 @ s.B[j], v0 @ N[j])
                s.kn.append((q0, t0, sz, amk, hol, R[j]))
    def relief(s, q, th):
        """q、θ 同形状数组 → 半径、疤、u、v"""
        R = np.interp(q, s.q, s.R); rm = s.rm; am = .07 if rm > .02 else .05; m = 1 + am * np.sin(2 * th + s.ph + q * 7) + am * .6 * np.sin(3 * th + s.ph * 2 - q * 12)
        if rm > .0035 and not s.big: m = m + .030 * np.sin(5 * th + q * 61 + s.ph) + .022 * np.sin(8 * th - q * 97 + 2 * s.ph) + .020 * np.sin(3 * th + q * 173)
        rr = R * m; sc = np.zeros_like(rr)
        for q0, t0, sz, amk, hol, r0 in s.kn:
            dt = np.abs((th - t0 + np.pi) % (2 * np.pi) - np.pi); d2 = ((q - q0) ** 2 + (r0 * dt) ** 2) / (sz * r0) ** 2; g = np.exp(-d2); rr = rr + r0 * amk * (g * 1.5 - (2.1 * np.exp(-d2 * 3.2) if hol else 0) + (.25 * g * np.sin(th * 13 + q * 90) if not hol else 0)); sc = np.maximum(sc, np.exp(-d2 * 3.0) * hol)
        if not s.big: x = np.min(np.abs(q[..., None] - s.nodes), axis=-1) if q.size < 4e5 else 1.; rr = rr * (1 + (.16 if rm < .006 else .09) * np.exp(-((x / max(rm * .9, .0022)) ** 2)))      # 芽痕、枝痕
        v = np.interp(q, s.q, s.vv) * (s.vs if s.big else 1.); u = th / (2 * np.pi) * s.reps + s.uo + s.tw * v      # 每根枝的贴图各自错开、略带扭
        if rm > .008:   # 5 厘米和 2 厘米上下的疙瘩，轮廓不会是圆管
            for lay, (sq, nt, amn) in enumerate(((.060, 6, .075), (.026, 11, .050), (.012, 20, .030))):
                a = (q / max(sq * min(rm / .04, 1.3) ** .5, .006)) % 96; b = (th / (2 * np.pi) % 1) * nt; i0, j0 = a.astype(int), b.astype(int) % nt; fa, fb = a - i0, b - np.floor(b); fa, fb = fa * fa * (3 - 2 * fa), fb * fb * (3 - 2 * fb); T_ = s.tab[lay]; j1 = (j0 + 1) % nt
                rr = rr + R * amn * ((T_[i0, j0] * (1 - fb) + T_[i0, j1] * fb) * (1 - fa) + (T_[i0 + 1, j0] * (1 - fb) + T_[i0 + 1, j1] * fb) * fa)
        if s.big: hh, hw = s.H.shape; h = s.H[((v % 1) * hh).astype(int) % hh, ((u % 1) * hw).astype(int) % hw]; rr = rr + (h - .62) * np.minimum(.085 * R, .0075)
        return rr, sc, u, v
    def near(s, X):
        """只对包围盒附近的点求参数；其余给 9 米远"""
        m = ((X > s.Q.min(0) - .16) & (X < s.Q.max(0) + .16)).all(1); q, th, d, j = np.zeros(len(X)), np.zeros(len(X)), np.full(len(X), 9.), np.zeros(len(X), int)
        if m.any(): q[m], th[m], d[m], j[m] = s.at(X[m])
        return q, th, d, j
    def at(s, X):
        """空间点 → 最近的 (q, θ, 到轴距离, 标架下标)"""
        j = np.empty(len(X), int)
        for o in range(0, len(X), 4000): j[o:o + 4000] = (((X[o:o + 4000, None] - s.Q[None, ::2]) ** 2).sum(2)).argmin(1) * 2
        d = X - s.Q[j]; al = (d * s.T[j]).sum(1); q = np.clip(s.q[j] + al, 0, s.q[-1]); d = d - s.T[j] * al[:, None]; return q, np.arctan2((d * s.B[j]).sum(1), (d * s.N[j]).sum(1)), np.linalg.norm(d, axis=1), j
def fused(CH, lo, hi, h=.0075, k=.055):
    """主干、主枝基部、树根做平滑并集，出一张整皮：枝领自然鼓起，没有管子插管子。返回顶点、四边形、每条链的有符号距离。"""
    n = np.ceil((hi - lo) / h).astype(int) + 1; A = np.full(n, 9., 'f'); ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    for c in CH:
        ins = ((c.Q > lo - .15) & (c.Q < hi + .15)).all(1)
        if not ins.any(): continue
        mg = c.R[ins].max() + .10; b0 = np.maximum(((c.Q[ins].min(0) - mg - lo) / h).astype(int), 0); b1 = np.minimum(((c.Q[ins].max(0) + mg - lo) / h).astype(int) + 2, n); G = np.full(b1 - b0, 9., 'f'); st = 2 if c.big else 1; idx = np.r_[np.arange(0, c.n - 1, st), c.n - 1]
        for i, j in zip(idx, idx[1:]):
            if not (ins[i] or ins[j]): continue
            a, b, ra, rb = c.Q[i], c.Q[j], c.R[i], c.R[j]; m = max(ra, rb) + .075; i0 = np.maximum(((np.minimum(a, b) - m - lo) / h).astype(int), b0); i1 = np.minimum(((np.maximum(a, b) + m - lo) / h).astype(int) + 2, b1)
            if (i0 >= i1).any(): continue
            X, Y, Z = np.meshgrid(ax[0][i0[0]:i1[0]] - a[0], ax[1][i0[1]:i1[1]] - a[1], ax[2][i0[2]:i1[2]] - a[2], indexing='ij', sparse=True); d = b - a; t = np.clip((X * d[0] + Y * d[1] + Z * d[2]) / (d @ d + 1e-12), 0, 1); g = np.sqrt((X - t * d[0]) ** 2 + (Y - t * d[1]) ** 2 + (Z - t * d[2]) ** 2) - (ra + (rb - ra) * t); sl = tuple(slice(i0[q] - b0[q], i1[q] - b0[q]) for q in range(3)); G[sl] = np.minimum(G[sl], g)
        S_ = tuple(slice(b0[q], b1[q]) for q in range(3)); B = A[S_]; kk = min(k, c.R[ins].max() * .9 + .012); w = np.clip(.5 + .5 * (G - B) / kk, 0, 1); A[S_] = np.where((G < 1) & (B < 1), G * (1 - w) + B * w - kk * w * (1 - w), np.minimum(B, G)).astype('f')
    s = A < 0; c = np.zeros(np.array(n) - 1, 'u1')
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1): c += s[dx:n[0] - 1 + dx, dy:n[1] - 1 + dy, dz:n[2] - 1 + dz]
    I = np.argwhere((c > 0) & (c < 8)); co = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]); val = A[tuple((I[:, None] + co[None]).transpose(2, 0, 1))]; P = np.zeros((len(I), 3)); m = np.zeros(len(I))
    for i in range(8):
        for j in range(i + 1, 8):
            if np.abs(co[i] - co[j]).sum() != 1: continue
            e = (val[:, i] < 0) != (val[:, j] < 0); t = val[e, i] / (val[e, i] - val[e, j]); P[e] += co[i] + (co[j] - co[i]) * t[:, None]; m[e] += 1
    V = lo + (I + P / m[:, None]) * h; vid = np.full(np.array(n) - 1, -1, 'i'); vid[tuple(I.T)] = np.arange(len(I)); F = []
    for x in range(3):
        y, z = (x + 1) % 3, (x + 2) % 3; e0 = [slice(None)] * 3; e1 = [slice(None)] * 3; e0[x] = slice(0, -1); e1[x] = slice(1, None); g = np.argwhere(s[tuple(e0)] != s[tuple(e1)]); g = g[(g[:, y] > 0) & (g[:, z] > 0) & (g[:, y] < n[y] - 1) & (g[:, z] < n[z] - 1)]; fl = s[tuple(g.T)]; q = []
        for dy, dz in ((0, 0), (-1, 0), (-1, -1), (0, -1)): w = g.copy(); w[:, y] += dy; w[:, z] += dz; q.append(vid[tuple(w.T)])
        q = np.stack(q, 1); q[~fl] = q[~fl][:, ::-1]; F.append(q)
    return V, np.concatenate(F)[:, ::1]
def branch_mesh(d):
    """枝干：主干一带是融合的整皮，其余每条链扫成管子。两套 UV 在分叉处按远近混。"""
    pos, rad, kind, mode, dc = d['pos'], d['rad'], d['kind'], d['mode'], d['dcam']; ci, cn = d['chain_i'], d['chain_n']; o = 0; H = bark_height(); rng = np.random.default_rng(5); CH = []
    for L in cn:
        c = ci[o:o + L]; o += L
        if L < 2: continue
        P, r, M, K = pos[c].astype(float), rad[c].astype(float).copy(), mode[c], kind[c].astype(float); K[0] = K[1]; pr = 0
        if CH: pr = r[0]; r[0] = r[1]
        CH.append(Chain(P, r, K, M, pr, dc[c].min() < 1.3, rng, H, trunk=not CH))
    for c in [c for c in CH if c.rm > .011 and c.K[0] in (0, 1, 2, 3)]:      # 断枝茬：一两厘米到五厘米，断口钝
        for _ in range(rng.poisson(c.q[-1] / .55)):
            j = int(rng.uniform(.12, .9) * c.n); a = rng.uniform(0, 6.28); R0 = c.R[j]; dr = c.N[j] * math.cos(a) + c.B[j] * math.sin(a); d_ = nz(dr + c.T[j] * rng.uniform(.1, .9) + rng.normal(0, .15, 3)); L_ = rng.uniform(.012, .05); r_ = min(rng.uniform(.0028, .0065), R0 * .4)
            if c.trunk and c.Q[j][2] < .5: continue
            P = np.stack([c.Q[j] + dr * R0 * .55, c.Q[j] + dr * R0 * .8 + d_ * L_ * .35, c.Q[j] + dr * R0 * .8 + d_ * L_]); CH.append(Chain(P, np.array([r_ * 1.5, r_ * 1.1, r_]), np.full(3, 3.), np.repeat(c.M[j][None], 3, 0), 0, True, rng, H))
    V, F, U1, U2, UW, RA, MO, SC, SE, TO = [], [], [], [], [], [], [], [], [], []; nv = 0; lo, hi = np.array([1.06, -7.26, -.14]), np.array([3.28, -6.04, 3.06])
    import time as _t; t0 = _t.time(); tm = []
    # 整皮部分
    FC = [c for c in CH if (c.R.max() > .0255) and c.K[0] in (0, 1, 2, 6) and (c.Q[0] > lo).all() and (c.Q[0] < hi).all()]; X, Fq = fused(FC, lo, hi); tm.append(_t.time() - t0)
    for _ in range(6):  # 抹掉体素台阶
        S_ = np.zeros_like(X); m = np.zeros(len(X)); [(np.add.at(S_, Fq[:, i], X[Fq[:, (i + 1) % 4]]), np.add.at(m, Fq[:, i], 1)) for i in range(4)]; X = np.where(m[:, None] > 0, X + (.55 if _ % 2 == 0 else -.57) * (S_ / np.maximum(m, 1)[:, None] - X), X)
    fn = np.cross(X[Fq[:, 2]] - X[Fq[:, 0]], X[Fq[:, 3]] - X[Fq[:, 1]]); vn = np.zeros_like(X); [np.add.at(vn, Fq[:, i], fn) for i in range(4)]; vn = nz(vn); par = [c.near(X) for c in FC]; REL = [c.relief(p[0], p[1]) for c, p in zip(FC, par)]; RR = np.stack([np.interp(p[0], c.q, c.R) for c, p in zip(FC, par)], 1); inn = np.stack([np.clip(1.15 - p[0] / max(c.pr, 1e-3), 0, 1) if c.pr else np.zeros(len(X)) for c, p in zip(FC, par)], 1); sd = np.stack([p[2] for p in par], 1) - RR + inn * .09; dl = np.stack([r[0] for r in REL], 1) - RR; oi = np.argsort(sd, 1); ii = np.arange(len(X)); a_, b_ = oi[:, 0], oi[:, 1]; gap = sd[ii, b_] - sd[ii, a_]; wb = .5 * np.clip(1 - gap / .075, 0, 1) ** 1.4; sw = np.exp(-np.clip(sd - sd.min(1, keepdims=True), 0, 1) / .030); sw /= sw.sum(1, keepdims=True); RMs = np.stack([np.interp(p[0], c.q, c.Rm) for c, p in zip(FC, par)], 1); bk_ = np.maximum(inn[ii, a_], inn[ii, b_]); isr = np.array([c.K[0] == 6 for c in FC]); seam = .34 * np.exp(-(gap / .016) ** 2) * np.clip(1 - bk_ * 6, 0, 1) * np.clip(vn[:, 2] * 1.6 + .55, 0, 1) * ~(isr[a_] | isr[b_])
    ns = np.sin(X[:, 0] * 210 + 3 * np.sin(X[:, 2] * 90)) * np.sin(X[:, 1] * 230 + X[:, 2] * 170); X = X + vn * (dl[ii, a_] * (1 - wb) + dl[ii, b_] * wb + seam * (.0045 + .0040 * ns) + .0016 * ns * np.exp(-(gap / .05) ** 2))[:, None]
    sf = np.stack([sd[Fq[:, i]] for i in range(4)]).mean(0); of = np.argsort(sf, 1)[:, :2]; UU = np.stack([r[2] for r in REL], 1); VV = np.stack([r[3] for r in REL], 1); rep = np.array([c.reps for c in FC]); uvs = []
    for w in (0, 1): c = of[:, w][:, None]; u = UU[Fq, c]; v = VV[Fq, c]; rp = rep[c]; u = u + np.round((u[:, :1] - u) / rp) * rp; uvs.append(np.stack([u, v], 2).reshape(-1, 2))
    ga_ = sd[Fq, of[:, 1][:, None]] - sd[Fq, of[:, 0][:, None]]; ww = np.clip(.5 - ga_ / .115, 0, 1); ww = ww * ww * (3 - 2 * ww); keep = np.ones(len(Fq), bool); ff = Fq[keep]
    V.append(X); F.append(ff); U1.append(uvs[0]); U2.append(uvs[1]); UW.append(np.stack([ww, 0 * ww], 2).reshape(-1, 2)); RA.append((RMs * sw).sum(1)); SC.append(np.stack([r[1] for r in REL], 1)[ii, a_]); SE.append(seam); tn = np.array([c.tone for c in FC]); TO.append((tn[None] * sw).sum(1)); mo = np.zeros((len(X),) + CH[0].M.shape[1:]); nv += len(X)
    for i, c in enumerate(FC): w = (a_ == i) * (1 - wb) + (b_ == i) * wb; g = w > 0; mo[g] += c.M[par[i][3][g]] * w[g][:, None, None]
    MO.append(mo); nf = len(ff)
    tm.append(_t.time() - t0)
    # 其余的扫管子；整皮里的链从出框的地方接着扫
    for c in CH:
        i0 = 0
        if c in FC:
            ins = ((c.Q > lo + .012) & (c.Q < hi - .012)).all(1); out = np.where(~ins)[0]
            if len(out) == 0 or c.K[0] == 6: continue
            i0 = max(0, out[0] - 5)
            if c.n - i0 < 3: continue
        q = c.q[i0:]; n = len(q); S = c.S; th = np.linspace(0, 2 * np.pi, S + 1); rr, sc, u, v = c.relief(np.repeat(q[:, None], S + 1, 1), np.repeat(th[None], n, 0)); rr[-1] *= .55; Q = c.Q[i0:]; X = Q[:, None] + (np.cos(th)[None, :, None] * c.N[i0:, None] + np.sin(th)[None, :, None] * c.B[i0:, None]) * rr[:, :, None]
        idx = nv + np.arange(n * (S + 1)).reshape(n, S + 1); V += [X.reshape(-1, 3), Q[-1:] + c.T[-1:] * c.R[-1]]; f4 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], 2).reshape(-1, 4); nv += n * (S + 1) + 1; f3 = np.stack([idx[-1, :-1], idx[-1, 1:], np.full(S, nv - 1), np.full(S, -1)], 1); F += [f4, f3]
        uv = np.vstack([np.stack([u, v], 2).reshape(-1, 2), [[.5, v[-1, 0]]]]); b0 = nv - n * (S + 1) - 1; cu = np.concatenate([uv[(f4 - b0).ravel()], uv[(f3[:, :3] - b0).ravel()]]); U1.append(cu); U2.append(cu); UW.append(np.zeros_like(cu)); RA.append(np.r_[np.repeat(c.Rm[i0:], S + 1), c.R[-1]]); SC.append(np.r_[sc.ravel(), 0.]); SE.append(np.zeros(n * (S + 1) + 1)); TO.append(np.full(n * (S + 1) + 1, c.tone)); MO.append(np.concatenate([np.repeat(c.M[i0:], S + 1, 0), c.M[-1:]]))
    tm.append(_t.time() - t0); me = fmesh('tree_wood', np.concatenate(V), np.concatenate(F)); tm.append(_t.time() - t0); print('NOTE wood timing', [round(x, 1) for x in tm], 'fused', len(X), flush=True)
    for nm_, u in (('UVMap', U1), ('UVB', U2), ('UVW', UW)): l = me.uv_layers.new(name=nm_); l.data.foreach_set('uv', np.concatenate(u).astype('f').ravel())
    attr(me, 'rad', np.concatenate(RA)); attr(me, 'scar', np.concatenate(SC)); attr(me, 'seam', np.concatenate(SE)); attr(me, 'tone', np.concatenate(TO)); mo = np.concatenate(MO)
    for m in range(mo.shape[1]): attr(me, f'm{m}', mo[:, m])
    return me
# ---------------------------------------------------------------- 风（几何节点）
class GN:
    def __init__(s, name):
        s.g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); s.g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); s.g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        s.i = s.g.nodes.new('NodeGroupInput').outputs[0]; s.o = s.g.nodes.new('NodeGroupOutput').inputs[0]
    def n(s, ty, _p=None, **inp):
        x = s.g.nodes.new(ty)
        for k, v in (_p or {}).items(): setattr(x, k, v)
        for k, v in inp.items(): s.put(v, x.inputs[k.replace('_', ' ')])
        return x
    def put(s, v, sock):
        if hasattr(v, 'node'): s.g.links.new(v, sock)
        else: sock.default_value = v
    def m(s, op, a, b=0.):
        x = s.g.nodes.new('ShaderNodeMath'); x.operation = op; s.put(a, x.inputs[0]); s.put(b, x.inputs[1]); return x.outputs[0]
    def v(s, op, a, b=None, k=None):
        x = s.g.nodes.new('ShaderNodeVectorMath'); x.operation = op; s.put(a, x.inputs[0])
        if b is not None: s.put(b, x.inputs[1])
        if k is not None: s.put(k, x.inputs['Scale'])
        return x.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']
    def att(s, name, ty='FLOAT'):
        x = s.g.nodes.new('GeometryNodeInputNamedAttribute'); x.data_type = ty; x.inputs['Name'].default_value = name; return [o for o in x.outputs if o.enabled][0]
    def time(s): return s.m('DIVIDE', s.n('GeometryNodeInputSceneTime').outputs['Frame'], FPS)
    def gust(s, t, p, lo=.30, hi=1.35):
        """一阵一阵的风：沿风向往前走的低频噪声"""
        w = s.m('MULTIPLY', s.m('SUBTRACT', t, s.m('DIVIDE', s.v('DOT_PRODUCT', p, tuple(WD)), 2.4)), .23); x = s.n('ShaderNodeTexNoise', {'noise_dimensions': '1D'}, W=s.m('ADD', w, 11.3), Scale=1., Detail=1.5, Roughness=.55)
        return s.n('ShaderNodeMapRange', {'interpolation_type': 'SMOOTHSTEP'}, Value=x.outputs[0], From_Min=.32, From_Max=.70, To_Min=lo, To_Max=hi).outputs[0]
    def sway(s, t, g, freq):
        """各振型系数 × 正弦，相加得位移"""
        tot = s.v('SCALE', s.att(f'm{2 * len(freq)}', 'FLOAT_VECTOR'), k=g)
        for i, f in enumerate(freq):
            w = s.m('MULTIPLY', t, 2 * math.pi * float(f))
            for j, op in enumerate(('SINE', 'COSINE')): tot = s.v('ADD', tot, s.v('SCALE', s.att(f'm{2 * i + j}', 'FLOAT_VECTOR'), k=s.m('MULTIPLY', s.m(op, w), g)))
        return tot
def wind_mod(ob, freq):
    g = GN('tree_sway'); t = g.time(); p = g.n('GeometryNodeInputPosition').outputs[0]; off = g.sway(t, g.gust(t, p), freq); g.put(g.n('GeometryNodeSetPosition', Geometry=g.i, Offset=off).outputs[0], g.o)
    m = ob.modifiers.new('sway', 'NODES'); m.node_group = g.g; return ob
def scatter_wind(name, src, pts, q, scl, pick, mode, freq, c, extra=None, flut=None, seed=0):
    """点云 + 实例：跟着枝条走，自己再抖。src: 原型物体；scl: 每个三向缩放；flut: (横滚, 俯仰, 偏摆) 幅度（弧度）"""
    n = len(pts); rng = np.random.default_rng(seed); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', np.asarray(pts, 'f').ravel()); scl = np.asarray(scl, 'f'); scl = np.repeat(scl[:, None], 3, 1) if scl.ndim == 1 else scl
    attr(me, 'q', q, 'QUATERNION'); attr(me, 'scl', scl); attr(me, 'pick', np.asarray(pick, 'i'))
    for m in range(mode.shape[1]): attr(me, f'm{m}', mode[:, m])
    attr(me, 'fph', rng.uniform(0, 6.283, (n, 3))); attr(me, 'ffr', np.stack([rng.uniform(.9, 2.3, n), rng.uniform(.6, 1.5, n), np.clip(rng.lognormal(-.12, .5, n), .2, 2.6)], 1))
    for k, a in (extra or {}).items(): attr(me, k, a)
    ob = bpy.data.objects.new(name, me); link(ob, c); sc = bpy.data.collections.new(name + '_src')
    for i, o in enumerate(src):
        for cc in list(o.users_collection): cc.objects.unlink(o)
        o.name = f'{name}_{i:02d}'; sc.objects.link(o)
    g = GN(name + '_gn'); t = g.time(); p = g.n('GeometryNodeInputPosition').outputs[0]; gu = g.gust(t, p); geo = g.n('GeometryNodeSetPosition', Geometry=g.i, Offset=g.sway(t, gu, freq)).outputs[0]
    ph, fr = g.n('ShaderNodeSeparateXYZ', Vector=g.att('fph', 'FLOAT_VECTOR')).outputs, g.n('ShaderNodeSeparateXYZ', Vector=g.att('ffr', 'FLOAT_VECTOR')).outputs; tw = g.m('MULTIPLY', t, 6.2832); amp = g.m('MULTIPLY', gu, fr[2]); A = flut or (0, 0, 0)
    s1 = g.m('SINE', g.m('ADD', g.m('MULTIPLY', tw, fr[0]), ph[0])); s2 = g.m('SINE', g.m('ADD', g.m('MULTIPLY', tw, fr[1]), ph[1])); s3 = g.m('SINE', g.m('ADD', g.m('MULTIPLY', tw, g.m('MULTIPLY', fr[0], .43)), ph[2]))
    roll = g.m('MULTIPLY', g.m('MULTIPLY', g.m('ADD', s1, g.m('MULTIPLY', s3, .6)), amp), A[0]); pit = g.m('MULTIPLY', g.m('MULTIPLY', s2, amp), A[1]); yaw = g.m('MULTIPLY', g.m('MULTIPLY', s3, amp), A[2])
    e = g.n('ShaderNodeCombineXYZ'); g.put(pit, e.inputs[0]); g.put(roll, e.inputs[1]); g.put(yaw, e.inputs[2]); rot = g.n('FunctionNodeRotateRotation', {'rotation_space': 'LOCAL'}, Rotation=g.att('q', 'QUATERNION'), Rotate_By=g.n('FunctionNodeEulerToRotation', Euler=e.outputs[0]).outputs[0]).outputs[0]
    ci = g.n('GeometryNodeCollectionInfo', Collection=sc, Separate_Children=True, Reset_Children=True); iop = g.n('GeometryNodeInstanceOnPoints', Points=g.n('GeometryNodeMeshToPoints', Mesh=geo).outputs[0], Instance=ci.outputs[0], Pick_Instance=True, Instance_Index=g.att('pick', 'INT'), Rotation=rot, Scale=g.att('scl', 'FLOAT_VECTOR'))
    g.put(iop.outputs[0], g.o); m = ob.modifiers.new('leafwind', 'NODES'); m.node_group = g.g; return ob
# ---------------------------------------------------------------- 材质
def ia(t, name): return t.n('ShaderNodeAttribute', {'attribute_type': 'INSTANCER', 'attribute_name': name}).outputs['Vector']
def ga(t, name): return t.n('ShaderNodeAttribute', {'attribute_type': 'GEOMETRY', 'attribute_name': name}).outputs['Fac']
def packed(t, path, uv, ext='EXTEND', data=True):
    """四个通道各存一张遮罩的贴图 → (R, G, B, A)"""
    x = t.t.nodes.new('ShaderNodeTexImage'); im = bpy.data.images.load(path, check_existing=True); im.alpha_mode = 'CHANNEL_PACKED'; im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; x.image = im; x.extension = ext; t.l(uv, x.inputs[0]); s = t.n('ShaderNodeSeparateColor', Color=x.outputs[0]).outputs; return s[0], s[1], s[2], x.outputs['Alpha'], x.outputs[0]
def step(t, v, th, w, inv=True):
    """v 低于阈值 th 时为 1（inv），过渡带宽 w"""
    lo, hi = t.math('SUBTRACT', th, w), t.math('ADD', th, w); return t.n('ShaderNodeMapRange', Value=v, From_Min=lo, From_Max=hi, To_Min=1. if inv else 0., To_Max=0. if inv else 1.).outputs[0]
#            老绿               黄绿               黄               橙               橙红              暗红
FRONT = ((0., (.018, .040, .013)), (.26, (.036, .066, .017)), (.46, (.17, .165, .028)), (.68, (.36, .185, .030)), (.86, (.33, .085, .020)), (1., (.17, .036, .018)))
BACK = ((0., (.058, .080, .043)), (.26, (.086, .108, .046)), (.46, (.24, .215, .066)), (.68, (.34, .20, .062)), (.86, (.31, .115, .046)), (1., (.19, .072, .042)))
TRANS = ((0., (.039, .074, .0085)), (.26, (.083, .118, .0125)), (.46, (.225, .195, .020)), (.68, (.325, .155, .018)), (.86, (.28, .066, .013)), (1., (.14, .025, .010)))
class NG(NT):
    """和 NT 一样的写法，但写进一个着色器节点组（很多材质共用一份节点，装得快）。"""
    def __init__(s, name, ins, out='Shader'):
        s.t = bpy.data.node_groups.new(name, 'ShaderNodeTree'); s.mat = None
        for nm, ty in ins: s.t.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocket' + ty)
        s.t.interface.new_socket(out, in_out='OUTPUT', socket_type='NodeSocketShader'); s.i = s.t.nodes.new('NodeGroupInput').outputs; s.o = s.t.nodes.new('NodeGroupOutput').inputs[0]; s.bsdf = s.t.nodes.new('ShaderNodeBsdfPrincipled')
def leaf_core():
    """柿叶着色器。A 图 叶脉/变色先后/斑先后/焦边先后，B 图 高低/斑驳/透光/虫洞镶边；la = (老熟, 斑, 焦)，lr = 三个随机数，dry = 1 时是地上的干叶。"""
    g = bpy.data.node_groups.get('persimmon_leaf')
    if g: return g
    t = NG('persimmon_leaf', [('A', 'Color'), ('Aa', 'Float'), ('B', 'Color'), ('Ba', 'Float'), ('la', 'Vector'), ('lr', 'Vector'), ('dry', 'Float')]); i = t.i; M = lambda *a: t.math('MULTIPLY', *a); s1, s2 = t.n('ShaderNodeSeparateColor', Color=i['A']).outputs, t.n('ShaderNodeSeparateColor', Color=i['B']).outputs
    vein, agef, rank, nec = s1[0], s1[1], s1[2], i['Aa']; hgt, mot, trn, rim = s2[0], s2[1], s2[2], i['Ba']; la, lr, dry = t.sep(i['la']), t.sep(i['lr']), i['dry']; age, sp, bn = la[0], la[1], la[2]; back = t.n('ShaderNodeNewGeometry').outputs['Backfacing']; pet = ga(t, 'pet')
    ts, tb = M(sp, .80), M(bn, .55); spm = step(t, rank, ts, .016); halo = step(t, rank, t.math('ADD', ts, .08), .08); burn = step(t, nec, tb, .010); bl = M(burn, t.n('ShaderNodeMapRange', Value=nec, From_Min=t.math('SUBTRACT', tb, .06), From_Max=tb, To_Min=0., To_Max=1.).outputs[0]); bh = step(t, nec, t.math('ADD', tb, .055), .055)
    bell = M(age, t.math('SUBTRACT', 1., age)); k = t.math('ADD', age, M(t.math('SUBTRACT', .5, agef), t.math('ADD', .13, M(bell, 2.2)))); k = t.math('ADD', k, M(M(halo, .13), t.math('SUBTRACT', 1., M(age, 1.8)))); k = t.math('ADD', k, M(bh, .17)); k = t.math('ADD', k, M(t.math('SUBTRACT', mot, .5), .10), True)
    fr, bk, tr = t.ramp(k, *FRONT), t.ramp(k, *BACK), t.ramp(k, *TRANS); g3 = lambda v: t.n('ShaderNodeCombineColor', Red=v, Green=v, Blue=v).outputs[0]
    val = t.rng(lr[0], 0, 1, .74, 1.26); tint = t.mix(lr[1], (1.10, .99, .86), (.86, 1.0, 1.14)); mo = t.rng(mot, 0, 1, .76, 1.24); tone = t.mix(1., tint, g3(mo), 'MULTIPLY'); vv = g3(val)
    fr = t.mix(1., t.mix(t.rng(vein, .08, .9, 0., .62), fr, (.135, .155, .050)), tone, 'MULTIPLY'); bk = t.mix(1., t.mix(t.rng(vein, .08, .82, 0., .92), bk, (.300, .305, .115)), tone, 'MULTIPLY'); fr = t.mix(1., fr, vv, 'MULTIPLY')
    tl = M(M(trn, 1.25), mo); tr = t.mix(1., tr, t.n('ShaderNodeCombineColor', Red=tl, Green=tl, Blue=t.math('POWER', tl, 1.4)).outputs[0], 'MULTIPLY'); tr = t.mix(M(t.rng(vein, .10, .85, 0., .80), t.rng(k, .35, .6, 1., .25)), tr, (.128, .132, .026)); tr = t.mix(1., tr, t.mix(.6, vv, tint, 'MULTIPLY'), 'MULTIPLY')
    dn = t.rng(t.math('ADD', agef, t.math('MULTIPLY', mot, .5)), .35, 1.1, .25, 1.); fr = t.mix(M(dry, M(.72, dn)), fr, t.mix(lr[2], (.128, .060, .031), (.076, .040, .026))); bk = t.mix(M(dry, .62), bk, t.mix(lr[2], (.195, .122, .075), (.135, .086, .058))); tr = t.mix(M(dry, .65), tr, (.10, .035, .010))
    bd = t.math('ADD', M(bl, .8), t.rng(mot, .35, .65, .75, 0.), True); bcf, bcb = t.mix(bd, (.185, .105, .058), (.036, .019, .012)), t.mix(bd, (.230, .150, .095), (.055, .031, .020))
    for m, cf, cb, ct in ((burn, bcf, bcb, (.028, .010, .0035)), (spm, (.016, .010, .008), (.036, .022, .016), (.007, .003, .0015)), (M(rim, .85), (.085, .043, .022), (.105, .062, .036), (.055, .022, .007))): fr, bk, tr = t.mix(m, fr, cf), t.mix(m, bk, cb), t.mix(m, tr, ct)
    pc = t.mix(t.math('ADD', age, M(dry, .6), True), (.270, .280, .092), (.250, .105, .036)); bk = t.mix(pet, bk, pc); fr = t.mix(pet, fr, pc); tr = t.mix(pet, tr, (.045, .045, .010))
    ro = t.math('ADD', t.mix(back, t.rng(mot, .2, .8, .47, .62), t.rng(mot, .2, .8, .64, .80)), t.math('ADD', M(burn, .25), t.math('ADD', M(spm, .15), M(dry, .14))), True); sg = t.rng(back, 0, 1, 1., -1.)
    t.set(Base_Color=t.mix(back, fr, bk), Roughness=ro, Specular_IOR_Level=0., IOR=1.45, Normal=t.bump(M(hgt, t.rng(back, 0, 1, .58, -1.15)), .0011, .85))
    x = t.n('ShaderNodeBsdfTranslucent', Color=tr, Normal=t.bump(hgt, .0016, .8)); add = t.t.nodes.new('ShaderNodeAddShader'); t.l(t.bsdf.outputs[0], add.inputs[0]); t.l(x.outputs[0], add.inputs[1])
    fz = t.math('MULTIPLY', t.n('ShaderNodeFresnel', IOR=1.42).outputs[0], .85); fz = t.math('MULTIPLY', t.math('MINIMUM', fz, t.rng(back, 0, 1, .022, .010)), t.rng(t.n('ShaderNodeLayerWeight', Blend=.5).outputs['Facing'], .45, .92, 1., .04));      # 越斜越弱：风把叶子转到掠射角也不冒白条
    gl = t.n('ShaderNodeBsdfAnisotropic', Color=g3(fz), Roughness=t.math('ADD', ro, .20, True)); ad2 = t.t.nodes.new('ShaderNodeAddShader'); t.l(add.outputs[0], ad2.inputs[0]); t.l(gl.outputs[0], ad2.inputs[1]); t.l(ad2.outputs[0], t.o); return t.t
def mat_leaf(nm, dry=False, fix=None):
    """某一种叶子的材质：两张遮罩图 + 公用的 leaf_core。活叶从实例属性 la、lr 取随机；dry 用物体随机数；fix 给定常数。"""
    name = ('leaf_dry_' if dry else 'leaf_fall_' if fix else 'leaf_') + nm; m = bpy.data.materials.new(name); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); N = T.nodes.new; L = T.links.new; out = N('ShaderNodeOutputMaterial'); g = N('ShaderNodeGroup'); g.node_tree = leaf_core(); L(g.outputs[0], out.inputs['Surface']); I = g.inputs; uv = N('ShaderNodeTexCoord').outputs['UV']
    for ch, c, al in (('a', 'A', 'Aa'), ('b', 'B', 'Ba')): x = N('ShaderNodeTexImage'); im = bpy.data.images.load(f'{D}/leaf_{nm}_{ch}.png', check_existing=True); im.alpha_mode = 'CHANNEL_PACKED'; im.colorspace_settings.name = 'Non-Color'; x.image = im; x.extension = 'EXTEND'; L(uv, x.inputs[0]); L(x.outputs[0], I[c]); L(x.outputs[1], I[al])
    I['dry'].default_value = 1. if dry else 0.
    if fix: I['la'].default_value, I['lr'].default_value = fix
    elif dry:
        w = N('ShaderNodeTexWhiteNoise'); w.noise_dimensions = '1D'; L(N('ShaderNodeObjectInfo').outputs['Random'], w.inputs['W']); r = N('ShaderNodeMapRange'); r.data_type = 'FLOAT_VECTOR'; L(w.outputs['Color'], r.inputs['Vector']); v = [x for x in r.inputs if x.enabled]
        v[1].default_value, v[2].default_value, v[3].default_value, v[4].default_value = (0, 0, 0), (1, 1, 1), (.50, .15, .25), (1., .75, 1.); L([x for x in r.outputs if x.enabled][0], I['la']); w2 = N('ShaderNodeTexWhiteNoise'); w2.noise_dimensions = '1D'; ad = N('ShaderNodeMath'); L(N('ShaderNodeObjectInfo').outputs['Random'], ad.inputs[0]); ad.inputs[1].default_value = 7.3; L(ad.outputs[0], w2.inputs['W']); L(w2.outputs['Color'], I['lr'])
    else:
        for k in ('la', 'lr'): x = N('ShaderNodeAttribute'); x.attribute_type = 'INSTANCER'; x.attribute_name = k; L(x.outputs['Vector'], I[k])
    return m
def mat_bark():
    """粗枝：方块状龟裂；3 厘米以下慢慢变成灰褐糙皮带皮孔；新梢红褐。分叉处发黑起皱，根部有苔和溅上来的泥。"""
    t = NT('persimmon_bark'); r = ga(t, 'rad'); p = t.coord('Object'); im = bpy.data.images.load(D + '/bark_c.png', check_existing=True); uvl = lambda n_: t.n('ShaderNodeUVMap', {'uv_map': n_}).outputs[0]; uv, uvb = uvl('UVMap'), uvl('UVB'); wb = t.sep(uvl('UVW'))[0]; M = lambda *a: t.math('MULTIPLY', *a); A = lambda *a: t.math('ADD', *a); cs, hs = [], []
    for u_ in (uv, uvb): x = t.t.nodes.new('ShaderNodeTexImage'); x.image = im; t.l(u_, x.inputs[0]); cs.append(x.outputs[0]); hs.append(packed(t, D + '/bark_h.png', u_, 'REPEAT')[0])
    bc = t.mix(wb, *cs); h = A(M(hs[0], t.math('SUBTRACT', 1., wb)), M(hs[1], wb)); seam, sca = ga(t, 'seam'), ga(t, 'scar'); z = t.sep(p)[2]; nz_ = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])
    rough = M(t.rng(r, .010, .030, .0, 1.), t.rng(t.noise(p, 9., 3.), .35, .6, .75, 1.)); n1, n2, n3 = t.noise(p, 26., 6., .65), t.noise(p, 180., 4., .7), t.noise(p, 95., 5., .65)
    mid = t.mix(t.rng(n1, .35, .68, 0, 1), (.036, .031, .027), (.082, .073, .063)); twig = t.mix(t.rng(n1, .3, .7, 0, 1), (.056, .031, .021), (.098, .060, .041)); fine = t.mix(t.rng(r, .0022, .0060, 0., 1.), twig, mid); vo = t.n('ShaderNodeTexVoronoi', Vector=p, Scale=210.).outputs['Distance']; fine = t.mix(t.rng(vo, .10, .20, .75, 0.), fine, (.135, .115, .094))
    bc = t.mix(1., bc, (.112, .098, .083), 'DARKEN'); bc = t.mix(t.rng(r, .035, .085, .34, .20), bc, (.080, .070, .059)); col = t.mix(rough, fine, t.mix(1., bc, (1.42, 1.32, 1.16), 'MULTIPLY')); wet = M(t.rng(t.noise(p, 3.2, 5., .6), .46, .62, 0., 1.), t.rng(r, .006, .02, .25, 1.)); col = t.mix(M(wet, .55), col, t.mix(1., col, (.36, .37, .33), 'MULTIPLY'))
    ring = t.noise(t.map(uv, (5., 46., 1.)), 1., 4., .6, .4); rk = t.rng(r, .012, .028, 1., .12); col = t.mix(rk, col, t.mix(1., col, t.ramp(ring, (.32, .72), (.62, 1.18)), 'MULTIPLY')); lp = M(t.rng(t.noise(p, 11., 6., .66), .58, .66, 0., .42), t.rng(r, .005, .012, 0., 1.)); col = t.mix(lp, col, (.140, .147, .122))
    col = t.mix(M(sca, .8), col, t.mix(t.rng(ring, .35, .65, 0, 1), (.020, .016, .013), (.075, .062, .050))); col = t.mix(M(seam, t.rng(n3, .35, .6, .35, .95)), col, (.016, .013, .011))
    li = M(M(t.rng(t.noise(p, 5.2, 7., .62), .555, .625, 0., 1.), t.rng(n3, .34, .56, .25, 1.)), t.rng(r, .012, .035, 0., .62)); col = t.mix(li, col, t.mix(t.rng(n1, .38, .62, 0, 1), (.105, .118, .078), (.178, .178, .142)))
    tn = ga(t, 'tone'); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=tn, Green=tn, Blue=tn).outputs[0], 'MULTIPLY')
    # 朝北、靠地的一面长苔；最下面一截溅了泥
    big = t.rng(r, .03, .06, 0., 1.); mo = M(M(t.rng(A(z, t.rng(n1, .3, .7, -.22, .22)), .10, .75, 1., 0.), t.rng(nz_[1], -.5, .6, .15, 1.)), M(big, t.rng(t.noise(p, 14., 6., .7), .42, .58, 0., 1.))); col = t.mix(M(mo, .85), col, t.mix(t.rng(n2, .35, .65, 0, 1), (.022, .034, .010), (.070, .092, .028)))
    mud = M(M(t.rng(A(z, t.rng(n3, .3, .7, -.07, .07)), .02, .20, 1., 0.), .8), t.rng(r, .010, .03, 0., 1.)); col = t.mix(mud, col, t.mix(n1, (.085, .058, .036), (.165, .120, .080)))
    hb = A(M(h, M(rough, t.rng(r, .01, .10, .0016, .0075))), A(A(A(M(n3, t.rng(r, .001, .02, .0003, .0024)), M(M(ring, rk), t.rng(r, .001, .02, .0002, .0011))), M(n2, .0004)), A(M(M(seam, n3), .006), M(M(mo, n2), .004))))
    t.set(Base_Color=col, Roughness=t.rng(n2, .3, .7, .86, 1.), Specular_IOR_Level=0., Normal=t.bump(hb, 1., 1.)); return t.mat
def mat_fruit():
    """柿子皮：橙黄到橙红，果粉、擦掉果粉的亮斑、煤污样的黑擦痕、小黑点；pk 是鸟啄开的果肉。"""
    t = NT('persimmon_fruit'); fa = t.sep(ia(t, 'fa')); p = t.coord('Object'); off = t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', fa[1], 7.), Y=t.math('MULTIPLY', fa[2], 9.)).outputs[0]; q = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(p, q.inputs[0]); t.l(off, q.inputs[1]); q = q.outputs[0]; z = t.sep(p)[2]; pk = ga(t, 'pk'); lat = ga(t, 'lat')
    n1, n2, n3 = t.noise(q, 22., 5., .6), t.noise(q, 75., 5., .65), t.noise(q, 420., 3., .6); ripe = t.math('ADD', fa[0], t.math('ADD', t.math('MULTIPLY', lat, -.42), t.rng(n1, .3, .7, -.24, .24)), True)
    col = t.ramp(ripe, (0., (.36, .30, .040)), (.25, (.55, .31, .030)), (.60, (.59, .200, .020)), (1., (.50, .105, .013))); col = t.mix(1., col, t.ramp(n2, (.3, .84), (.7, 1.08)), 'MULTIPLY')
    rub = t.math('MULTIPLY', t.rng(t.noise(t.map(q, (1., 1., .35)), 38., 5., .65, .6), .47, .58, 1., .10), t.rng(t.noise(q, 230., 4., .7), .36, .60, .45, 1.)); col = t.mix(t.rng(rub, .1, .9, .42, 0.), col, t.mix(1., col, (.86, .70, .52), 'MULTIPLY')); blm = t.math('MULTIPLY', rub, t.rng(fa[1], 0, 1, .10, .30)); col = t.mix(blm, col, (.60, .43, .29))
    sm = t.noise(t.map(q, (1., 1., .45), (.3, .2, 0)), 30., 7., .72, .8); th = t.rng(fa[2], 0, 1, .66, .55); smut = t.n('ShaderNodeMapRange', Value=t.math('ADD', sm, t.math('MULTIPLY', t.math('SUBTRACT', n2, .5), .20)), From_Min=th, From_Max=t.math('ADD', th, .07), To_Min=0., To_Max=.88).outputs[0]; col = t.mix(smut, col, (.030, .018, .012))
    vo = t.n('ShaderNodeTexVoronoi', Vector=q, Scale=130.); dots = t.math('MULTIPLY', t.rng(vo.outputs['Distance'], .06, .13, .85, 0.), t.rng(t.sep(vo.outputs['Color'])[0], .74, .78, 0., 1.)); col = t.mix(dots, col, (.045, .022, .010))
    wv = t.n('ShaderNodeTexWave', {'bands_direction': 'DIAGONAL'}, Vector=t.map(q, (1., .6, 1.4), (.4, .9, .2)), Scale=16., Distortion=9., Detail=3.).outputs[1]; scr = t.math('MULTIPLY', t.rng(wv, .965, .99, 0., .75), t.rng(t.noise(q, 27., 3.), .60, .66, 0., 1.)); col = t.mix(scr, col, (.10, .045, .018))
    v2 = t.n('ShaderNodeTexVoronoi', Vector=q, Scale=430.).outputs['Distance']; col = t.mix(t.math('MULTIPLY', t.rng(v2, .10, .26, .40, 0.), t.rng(n1, .35, .6, .3, 1.)), col, (.22, .085, .016)); tipm = ga(t, 'tip'); col = t.mix(tipm, col, (.012, .009, .008)); col = t.mix(pk, col, t.mix(n2, (.34, .075, .012), (.10, .028, .010)))
    t.set(Base_Color=col, Roughness=t.math('ADD', t.rng(rub, .15, 1., .24, .50), t.math('MULTIPLY', smut, .25), True), Specular_IOR_Level=.45, Subsurface_Weight=.12, Subsurface_Scale=.0040, Subsurface_Radius=(1., .30, .08), Normal=t.bump(t.math('ADD', t.math('MULTIPLY', n3, .00012), t.math('MULTIPLY', n1, .0022)), 1., .9)); return t.mat
def mat_calyx():
    t = NT('persimmon_calyx'); fa = t.sep(ia(t, 'fa')); p = t.coord('Object'); n = t.noise(p, 90., 6., .7); e = ga(t, 'edge'); dr = t.math('ADD', t.math('MULTIPLY', e, .75), t.rng(n, .35, .65, -.25, .35)); dr = t.math('ADD', dr, t.rng(fa[1], 0, 1, -.30, .55), True)
    col = t.ramp(dr, (0., (.120, .135, .050)), (.4, (.150, .125, .055)), (.7, (.105, .066, .036)), (1., (.045, .028, .018))); t.set(Base_Color=t.mix(1., col, t.ramp(n, (.3, .65), (.7, 1.2)), 'MULTIPLY'), Roughness=.74, Specular_IOR_Level=.35, Normal=t.bump(n, .0008, .8)); t.translucent(t.mix(.5, col, (.14, .10, .02)), .16); return t.mat
# ---------------------------------------------------------------- 原型
def leaf_proto(nm, lod, mat):
    z = np.load(f'{D}/leaf_{nm}_{lod}.npz'); me = fmesh(f'persimmon_leaf_{nm}_{lod}', z['v'], z['f'], z['uv']); attr(me, 'pet', z['pet']); me.materials.append(mat); return bpy.data.objects.new(me.name, me)
def fruit_proto(k, mf, mc, peck=False, only_calyx=False):
    """一只柿子连萼带柄。原点在小枝上的着生点，果子朝 -Z 挂着。"""
    rng = np.random.default_rng(300 + k); nu, nv = 56, 34; V, F, UV, pk, tip, lat, edge, mi = [], [], [], [], [], [], [], []; r0, hh = .0352 * rng.uniform(.95, 1.05), .0260 * rng.uniform(.92, 1.10); top = -.0125; ph = rng.uniform(0, 6.28); sq = rng.uniform(.012, .035); ax = rng.normal(0, .035, 2); pc = nz(np.array([rng.normal(), rng.normal(), -.15]))
    if not only_calyx:
        for j in range(nv + 1):
            a = np.pi * j / nv; zc, rc = np.cos(a), np.sin(a); rr = r0 * rc ** .86 * (1 - .05 * zc); zz = hh * np.sign(zc) * abs(zc) ** .92
            zz -= .0052 * np.exp(-((rr / .0095) ** 2)) * (zc > 0); zz += .0022 * np.exp(-((rr / .0085) ** 2)) * (zc < 0)      # 果顶、果蒂的凹
            for i in range(nu):
                th = 2 * np.pi * i / nu; c4 = np.cos(4 * (th - ph)); m = 1 + sq * c4 * rc ** 2 + .012 * np.sin(th + k) + .010 * np.sin(2 * th + 2 * k); q = np.array([rr * m * np.cos(th), rr * m * np.sin(th), zz * (1 + .03 * np.sin(th + k * 2)) + ax[0] * rr * np.cos(th) + ax[1] * rr * np.sin(th)]); w = 0.
                if peck: d = np.linalg.norm(nz(q) - pc); w = np.clip(1.25 - d / .42 + .25 * math.sin(th * 9 + j) * .5, 0, 1); q = q * (1 - .34 * w ** .8)
                V.append(q + [0, 0, top - hh + .0035]); UV.append((i / nu, 1 - j / nv)); pk.append(np.clip(w * 2.2, 0, 1)); tip.append(1. if (zc < 0 and rr < .0024) else .5 if (zc < 0 and rr < .0046) else 0); lat.append(zc); edge.append(0)
        for j in range(nv):
            for i in range(nu): a, b = j * nu + i, j * nu + (i + 1) % nu; F.append((a, a + nu, b + nu, b)); mi.append(0)
    zt = top - .0008; ts = np.linspace(0, np.pi / 2, 60); fr_ = r0 * np.sin(ts) ** .86 * (1 - .05 * np.cos(ts)); fz_ = hh * np.cos(ts) ** .92 - .0052 * np.exp(-((fr_ / .0095) ** 2)) + top - hh + .0035; skin = lambda r: np.interp(r, fr_, fz_)      # 果肩的高度，萼片贴着它
    for l in range(4):  # 四片萼：阔卵形，基部连成一片，贴着果肩铺开，边上翘、干、破
        a0 = ph + l * np.pi / 2 + rng.normal(0, .07); Lc, Wc = rng.uniform(.0195, .0250), rng.uniform(.0205, .0255); up = rng.uniform(.0, 1.25) ** 1.4 * (1.8 if only_calyx else 1.); tw = rng.normal(0, .5); n0 = len(V); nx, ny = 10, 12; br = rng.uniform(.66, 1.) if rng.uniform() < .4 else 1.; ro_ = rng.uniform(.4, 1.)
        for j in range(ny + 1):
            v = j / ny * br; w = Wc * .5 * math.sin(math.pi * (.17 + .80 * min(v, 1.) ** .9)) ** .85 * (1 + .09 * math.sin(v * 19 + l * 5 + k) + .05 * math.sin(v * 41 + l * 2)); w = max(w, .0005)
            for i in range(nx + 1):
                u = i / nx * 2 - 1; rad_ = .0020 + v * Lc * (1 + .05 * math.sin(u * 7 + l * 3 + k)); lx = u * w * (1 + .05 * math.sin(v * 17 + l + u * 5)); rx = math.hypot(rad_, lx); lift = .0009 + up * .013 * v ** 2.6 + ro_ * .0040 * abs(u) ** 2.4 * (.25 + v) * (1 + tw * u) + .0011 * (1 + math.sin(u * 4.3 + v * 9 + l * 2 + k)) * v
                V.append((rad_ * np.cos(a0) - lx * np.sin(a0), rad_ * np.sin(a0) + lx * np.cos(a0), skin(rx) + lift + .0006 * (l % 2))); UV.append((i / nx, v)); pk.append(0); tip.append(0); lat.append(1); edge.append(max(abs(u) ** 3, v ** 4))
        for j in range(ny):
            for i in range(nx): a = n0 + j * (nx + 1) + i; F.append((a, a + 1, a + nx + 2, a + nx + 1)); mi.append(1)
    n0 = len(V); pr = [(.0052, zt + .0012), (.0046, zt + .0028), (.0024, zt + .0048), (.0019, zt * .45), (.0023, -.0006), (.0030, .0012)]     # 果柄
    for j, (r, z) in enumerate(pr):
        for i in range(8): a = i * np.pi / 4; V.append((r * np.cos(a) + .0012 * math.sin(j * 1.3 + k), r * np.sin(a), z)); UV.append((i / 8, j / 5)); pk.append(0); tip.append(0); lat.append(1); edge.append(.9)
    for j in range(5):
        for i in range(8): a, b = n0 + j * 8 + i, n0 + j * 8 + (i + 1) % 8; F.append((a, b, b + 8, a + 8)); mi.append(1)
    me = fmesh(f'persimmon_{k}', V, F, UV); [me.materials.append(m) for m in (mf, mc)]; me.polygons.foreach_set('material_index', np.array(mi, 'i'))
    for nm_, a in (('pk', pk), ('tip', tip), ('lat', lat), ('edge', edge)): attr(me, nm_, np.array(a, 'f'))
    return bpy.data.objects.new(me.name, me)
def old_rope(d, c):
    """树干一米来高缠着几圈褪色的旧尼龙绳，打个死结，两截绳头垂着。"""
    tr = d['kind'] == 0; P, R = d['pos'][tr], d['rad'][tr]; o = np.argsort(P[:, 2]); P, R = P[o], R[o]; rng = np.random.default_rng(12); at = lambda z: (np.array([np.interp(z, P[:, 2], P[:, 0]), np.interp(z, P[:, 2], P[:, 1]), z]), np.interp(z, P[:, 2], R)); pts = []
    for i in range(132):
        a = -i / 40 * 2 * np.pi + 2.2; z = 1.045 + .0065 * (i / 40) + .012 * math.sin(a + .6) + .0035 * math.sin(i * .9); ce, r = at(z); r = r * 1.085 + .0035 + .0018 * math.sin(i * 1.7); pts.append(ce + [r * math.cos(a), r * math.sin(a), 0])
    t = NT('nylon_rope_old'); p = t.coord('Object'); n = t.noise(p, 60., 5.); w = t.n('ShaderNodeTexWave', {'bands_direction': 'DIAGONAL'}, Vector=p, Scale=150., Distortion=1.).outputs[1]; col = t.mix(t.rng(n, .35, .65, 0, 1), (.115, .150, .165), (.30, .33, .33)); t.set(Base_Color=t.mix(t.rng(w, 0, 1, .35, 0), col, (.05, .05, .045)), Roughness=.62, Normal=t.bump(w, .0006, .8)); m = t.mat
    tube('tree_rope', pts, .0023, m, c, 8); k = np.array(pts[-1]); e = nz(k - at(k[2])[0]); s = np.cross(e, [0, 0, 1.])
    tube('tree_rope_knot', [k + e * (.004 + .006 * math.sin(u * 2.1)) + s * .008 * math.cos(u * 1.3) + np.array([0, 0, .009 * math.sin(u * 1.7)]) for u in np.linspace(0, 7, 26)], .0024, m, c, 8)
    for L, q in ((.17, .8), (.10, -.9)): tube('tree_rope_end', [k + e * (.006 + .010 * math.sin(v * 2.4)) + s * q * .030 * v + np.array([0, 0, -L * v]) + s * .006 * math.sin(v * 9 * q) for v in np.linspace(0, 1, 14)], [.0023] * 12 + [.0030, .0042], m, c, 8)
# ---------------------------------------------------------------- 落叶原型（给 ground / house_out）
DRY = [f'd{i:02d}' for i in range(8)]; DRYTEX = ['m09', 'm11', 'm02', 'm08', 'm04', 'm00', 'm06', 'm10']
def fallen_leaves(n=8, c=None):
    """返回 n 个干落叶网格物体（传集合 c 就放进去，不传就自己 link）。局部坐标：叶子已经按真实姿势躺在 z=0 上，原点在叶片中心正下方，
    +Y 大致是叶尖方向，实际尺寸 8–14 厘米，各约 700 面；颜色（橙、褐、花斑、黑斑、焦边）按物体或实例随机数自动变，直接 dup / scatter 就行。n > 8 时形状循环、尺寸不同。"""
    out = []
    for k in range(n):
        nm = DRYTEX[k % 8]; f = f'{D}/leaf_{DRY[k % 8]}.npz'; mt = bpy.data.materials.get('leaf_dry_' + nm) or mat_leaf(nm, True)
        if os.path.exists(f): z = np.load(f); me = fmesh(f'persimmon_dry_{k % 8}', z['v'] * (1. if k < 8 else .78 + .06 * (k % 5)), z['f'], z['uv']); attr(me, 'pet', z['pet']); me.materials.append(mt); o = bpy.data.objects.new(me.name, me)
        else: o = leaf_proto(nm, 'lo', mt)
        o.name = f'fallen_leaf_{k}'; out.append(link(o, c) if c else o)
    return out
# ---------------------------------------------------------------- 飘下来的几片叶子
FALL = [  # 变体, 从镜头前经过的帧, 在画面里的位置(右, 上, 距离), 到那儿之前飘了几秒, (老熟, 斑, 焦), 翻滚圈/秒, 摆幅, 相位
    ('h04', 640, (.20, .02, 1.05), 1.25, (.62, .5, .4), 0., .17, .4), ('m09', 711, (-.34, .10, 1.55), .95, (.80, .6, .6), 1.25, .09, 2.1), ('m05', 768, (.30, .16, 2.3), 1.10, (.45, .4, .3), 0., .20, 4.0)]
def fall_path(t, spin, A, ph):
    """离枝 t 秒后的位移和姿态：下坠到匀速、左右摆着滑、跟着风走；spin 为 0 的是荡，不为 0 的绕长轴打滚。"""
    e = 1 - math.exp(-2.6 * t); w = 2 * math.pi * (.92 if not spin else 1.5); al = ph + .7 * t; dr = Vector((math.cos(al), math.sin(al), 0)); vz = 1.02 if not spin else 1.25; ps = w * t + ph
    p = dr * (A * math.sin(ps) * e) + Vector((-.13, .34, 0)) * (t - (1 - math.exp(-1.5 * t)) / 1.5) + Vector((0, 0, -vz * (t - (1 - math.exp(-3.2 * t)) / 3.2) + .06 * e * math.cos(2 * ps)))
    tilt = Quaternion(Vector((-dr.y, dr.x, 0)), .95 * math.cos(ps) * e + .25); q = tilt @ Quaternion((0, 0, 1), ph * 2 + 1.5 * t) @ Quaternion((0, 1, 0), 2 * math.pi * spin * t + .3 * math.sin(ps * .7)); return p, q
def falling(C):
    f = ROOT + '/scene/camera.json'
    if not os.path.exists(f): return
    try: from mod_ground import ground_z      # 落到真实的地面高度上
    except Exception: ground_z = lambda x, y: 0.
    import json; CF = json.load(open(f))['frames']; ic = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items
    for k, (nm, fp, (r, u, dist), tp, la, spin, A, ph) in enumerate(FALL):
        c = CF[fp - 1]; q = Quaternion(c['q']); tg = Vector(c['p']) + (q @ Vector((r, u, -1.)).normalized()) * dist; o = leaf_proto(nm, 'fall', mat_leaf(nm, fix=(la, (.6, .4, .5)))); o.name = f'falling_leaf_{k}'; link(o, C); o.scale = (.86, .98, 1.2); f0 = fp - round(tp * FPS); p0 = tg - fall_path(tp, spin, A, ph)[0]; fr, co, ro = [], [], []; gz = .02; last = None; dmin = 9
        for i in range(0, 200):
            t = i / FPS; p, qq = fall_path(t, spin, A, ph); p = p0 + p
            try: gz = float(ground_z(p.x, p.y)) + .014
            except Exception: gz = .02
            if p.z < gz + .03: # 落地：两三帧里躺平
                yaw = qq.to_euler().z; flat = Quaternion((0, 0, 1), yaw) @ Quaternion((1, 0, 0), .12); p.z = gz; fr += [f0 + i, f0 + i + 3]; co += [p.copy(), p + Vector((.01, .02, 0))]; ro += [qq.slerp(flat, .6), flat]; break
            fr.append(f0 + i); co.append(p.copy()); ro.append(qq); dmin = min(dmin, (p - Vector(CF[min(f0 + i - 1, len(CF) - 1)]['p'])).length)
        for i in range(1, len(ro)):
            if ro[i].dot(ro[i - 1]) < 0: ro[i].negate()
        o.rotation_mode = 'QUATERNION'; act = bpy.data.actions.new(o.name); o.animation_data_create(); o.animation_data.action = act
        for path, dat, m in (('location', co, 3), ('rotation_quaternion', ro, 4), ('hide_render', None, 1)):
            for i in range(m):
                fc = act.fcurve_ensure_for_datablock(o, path, index=i) if m > 1 else act.fcurve_ensure_for_datablock(o, path)
                xy = [z for a, b in zip(fr, dat) for z in (a, b[i])] if dat else [1, 1., f0 - 1, 1., f0, 0., 2000, 0.]; fc.keyframe_points.add(len(xy) // 2); fc.keyframe_points.foreach_set('co', xy); fc.keyframe_points.foreach_set('interpolation', [ic['LINEAR' if dat else 'CONSTANT'].value] * (len(xy) // 2)); fc.update()
        print(f'NOTE falling {k}: 帧 {f0}–{fr[-1]}，离镜头最近 {dmin:.2f} 米，落点 ({co[-1].x:.2f}, {co[-1].y:.2f})')
# ----------------------------------------------------------------
def build():
    import time as _t; t0 = _t.time(); tm = []; C = coll('tree'); d = np.load(D + '/tree.npz'); fq = d['freq']; rng = np.random.default_rng(3)
    w = bpy.data.objects.new('tree_wood', branch_mesh(d)); w.data.materials.append(mat_bark()); link(w, C); wind_mod(w, fq); old_rope(d, C); falling(C)
    tm.append(_t.time() - t0); n = len(d['leaf_p']); la = d['leaf_a']; v = d['leaf_v']; pk = v % (len(LEAVES) - 3); pk = np.where(pk >= 9, pk + 3, pk); cu = rng.uniform(0, 1, n) < .03 + .16 * (la[:, 0] > .45) + .07 * (la[:, 2] > .55); pk = np.where(cu, np.array(CURLY)[v % 3], pk)      # 老叶、焦叶多半是卷的
    hl = np.where(d['leaf_h'])[0]; pk[hl] = 12 + np.array([0, 2, 4, 1, 6, 3, 7, 5])[np.arange(len(hl)) % 8]
    ls_ = d['leaf_s'].copy(); ls_[:, 2] = ls_[:, 1] * (.75 + .38 * np.clip(ls_[:, 2] / ls_[:, 1] - .7, 0, 1.3)); ls_[7] = 1e-4      # 特写簇里这一片正好侧着对折、两头尖，盲测点了名，拿掉
    ml = [mat_leaf(nm) for nm in LEAVES]; lr = rng.uniform(0, 1, (n, 3)); near = d['leaf_d'] < 1.35
    for tag, s in (('lo', ~near), ('hi', near)):
        src = [leaf_proto(nm, tag, m) for nm, m in zip(LEAVES, ml)]; scatter_wind('tree_leaves_' + tag, src, d['leaf_p'][s], d['leaf_q'][s], ls_[s], pk[s], d['mode'][d['leaf_n'][s]], fq, C, {'la': la[s], 'lr': lr[s]}, (.11, .07, .06), 1)
    tm.append(_t.time() - t0); mf, mc = mat_fruit(), mat_calyx(); fs = [fruit_proto(k, mf, mc, peck=k == 5) for k in range(6)]; m = len(d['fruit_p']); fp = np.arange(m) % 5; fp[[7, 19]] = 5
    scatter_wind('tree_fruit', fs, d['fruit_p'], d['fruit_q'], d['fruit_s'], fp, d['mode'][d['fruit_n']], fq, C, {'fa': d['fruit_a']}, (.03, .03, .02), 2)
    cs = [fruit_proto(20 + k, mf, mc, only_calyx=True) for k in range(2)]; m2 = len(d['cal_p']); q = np.tile([1., 0, 0, 0], (m2, 1)) + rng.normal(0, .35, (m2, 4)); scatter_wind('tree_old_calyx', cs, d['cal_p'], nz(q), np.full(m2, .85), np.arange(m2) % 2, d['mode'][d['cal_n']], fq, C, {'fa': np.tile([.5, 1., .5], (m2, 1)).astype('f')}, (.03, .03, .02), 4)
    tm.append(_t.time() - t0); print('NOTE build timing 枝干/叶/果', [round(x, 1) for x in tm]); print('NOTE tree wood', len(w.data.vertices), 'verts', len(w.data.polygons), 'faces; leaves', n, 'near', int(near.sum()), '; fruit', m)
