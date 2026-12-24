"""长一棵柿子树：手定主枝 + 空间殖民 + 当年新梢（带叶、带果）+ 风的振型系数。结果写 scene/tex/tree/tree.npz。
只用 numpy / scipy；坐标就是场景世界坐标（米）。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, time
from scipy.spatial import cKDTree
OUT = sys.argv[1] if len(sys.argv) > 1 else ROOT_DIR + '/scene/tex/tree/tree.npz'
rng = np.random.default_rng(20261003)
UP = np.array([0, 0, 1.])
SUN = np.array([.4679, -.7488, .4695])
def nz(v, ax=-1): return v / np.maximum(np.linalg.norm(v, axis=ax, keepdims=True), 1e-9)
# ---------- 平滑噪声（值噪声，三次插值） ----------
_perm = np.random.default_rng(7).permutation(4096)
_val = np.random.default_rng(8).uniform(-1, 1, (4096, 3))
def vnoise(p, seed=0):
    """p: Nx3 -> Nx3，-1..1"""
    p = np.atleast_2d(np.asarray(p, float)) + seed * 17.13; i = np.floor(p).astype(int); f = p - i; f = f * f * (3 - 2 * f); out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _perm[(_perm[(_perm[(i[:, 0] + dx) & 4095] + i[:, 1] + dy) & 4095] + i[:, 2] + dz) & 4095]
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2]); out = out + _val[h] * w[:, None]
    return out
def spline(P, step):
    """Catmull-Rom 过控制点，按弧长重采样"""
    P = np.asarray(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for k in range(1, len(Q) - 2):
        a, b, c, d = Q[k - 1:k + 3]; t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
    out = np.vstack(out + [P[-1:]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]; n = max(2, int(round(s[-1] / step)) + 1); q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, out[:, k]) for k in range(3)], 1)
# ---------- 主骨架：主干 1.3 米分叉，几根主枝，两根低枝朝镜头 ----------
ST = .04
pos, par, kind = [], [], []      # kind: 0 主干 1 主枝 2 低枝 3 长出来的 4 新梢 5 枯梢
def add(p, pa, k): pos.append(np.asarray(p, float)); par.append(pa); kind.append(k); return len(pos) - 1
def chain(P, start, k, wob=0., seed=0, kink=0.):
    Q = spline(P, ST); r = np.random.default_rng(900 + seed)
    if wob or kink:
        n = len(Q); w = np.sin(np.pi * np.clip(np.linspace(0, 1, n) * 1.6, 0, .5))[:, None]; kn = np.r_[0, np.cumsum(r.uniform(4, 9, 60))]; kn = np.r_[kn[kn < n - 1], n - 1]
        off = r.normal(0, 1, (len(kn), 3)) * kink; off[0] = 0; ko = np.stack([np.interp(np.arange(n), kn, off[:, j]) for j in range(3)], 1)      # 折线状的拐弯：一年一折
        Q = Q + vnoise(Q * 2.6, seed) * wob * w + vnoise(Q * 6.5, seed + 3) * wob * .35 * w + ko * w
    last = start; ids = []
    for i, q in enumerate(Q):
        if i == 0 and start is not None: ids.append(start); continue
        last = add(q, -1 if last is None else last, k); ids.append(last)
    return ids
def near(ids, p): return min(ids, key=lambda i: np.linalg.norm(pos[i] - np.asarray(p)))
trunk = chain([(2.31, -6.91, -.12), (2.30, -6.90, .02), (2.275, -6.868, .33), (2.232, -6.868, .66), (2.228, -6.832, .98), (2.20, -6.815, 1.25)], None, 0, .014, 1, .004)
T = trunk[-1]
s1 = chain([pos[T], (2.03, -6.78, 1.60), (1.72, -6.92, 1.93), (1.32, -6.80, 2.32), (.92, -7.00, 2.70), (.52, -6.90, 3.02)], T, 1, .04, 2, .020)
s2 = chain([pos[T], (2.25, -6.74, 1.72), (2.14, -6.60, 2.26), (2.42, -6.60, 2.90), (2.27, -6.76, 3.52), (2.46, -6.63, 4.12), (2.34, -6.72, 4.66)], T, 1, .04, 3, .020)
T3 = near(trunk, (2.225, -6.835, 1.02))
s3 = chain([pos[T3], (2.50, -6.74, 1.27), (2.86, -6.52, 1.72), (3.18, -6.44, 2.44), (3.44, -6.16, 2.92), (3.82, -6.10, 3.30)], T3, 1, .04, 4, .020)
b4 = near(s2, (2.27, -6.69, 2.0)); s4 = chain([pos[b4], (2.03, -6.36, 2.36), (1.82, -5.98, 2.74), (1.64, -5.58, 2.98), (1.36, -5.20, 3.12)], b4, 1, .035, 5, .018)
b5 = near(s2, (2.25, -6.62, 2.50)); s5 = chain([pos[b5], (2.42, -7.03, 2.80), (2.44, -7.50, 3.12), (2.68, -7.94, 3.36), (2.58, -8.40, 3.52)], b5, 1, .035, 6, .018)
b8 = near(s3, (2.90, -6.50, 1.92)); s8 = chain([pos[b8], (3.04, -6.90, 2.26), (3.24, -7.26, 2.62), (3.60, -7.52, 2.88)], b8, 1, .035, 9, .018)
b9 = near(s1, (1.68, -6.91, 1.95)); s9 = chain([pos[b9], (1.50, -7.24, 2.36), (1.34, -7.58, 2.82), (1.02, -7.86, 3.20)], b9, 1, .035, 10, .018)
b6 = near(s4, (2.03, -6.36, 2.36)); s6 = chain([pos[b6], (1.87, -6.15, 2.45), (1.67, -5.99, 2.42), (1.47, -5.87, 2.33), (1.31, -5.75, 2.21), (1.19, -5.63, 2.10)], b6, 2, .014, 7, .008)
b7 = near(s1, (1.30, -6.80, 2.36)); s7 = chain([pos[b7], (1.00, -6.48, 2.50), (.68, -6.15, 2.44), (.40, -5.90, 2.27), (.18, -5.74, 2.08)], b7, 2, .018, 8, .010)
rb = near(trunk, (2.29, -6.88, .12)); ROOT = []
for k, (az, L) in enumerate(((.35, .50), (1.75, .40), (2.85, .62), (4.25, .46), (5.30, .55))):
    e = np.array([np.cos(az), np.sin(az), 0.]); f = np.array([-e[1], e[0], 0.]); c = pos[rb]; w = (-1) ** k * .05; ROOT.append(chain([c, c + e * .10 + [0, 0, -.045], c + e * .20 + f * w * .5 + [0, 0, -.105], c + e * L * .62 + f * w + [0, 0, -.150], c + e * L + f * w * .4 + [0, 0, -.235]], rb, 6, .010, 40 + k, .004))
SC = [s1, s2, s3, s4, s5, s6, s7, s8, s9]; SF = (.34, .34, .36, .30, .30, .34, .30, .26, .30)
R0 = dict(zip(range(9), ((.045, .011), (.067, .011), (.054, .011), (.031, .009), (.033, .009), (.0165, .0042), (.0185, .0046), (.027, .008), (.028, .008))))
# ---------- 树冠是十几团枝叶，团与团之间漏天 ----------
CL = np.array([(2.38, -6.72, 4.62, .78, .74, .55), (1.72, -6.88, 4.20, .80, .78, .58), (3.02, -6.48, 4.12, .82, .78, .60), (.98, -6.98, 3.50, .80, .82, .60), (.36, -6.80, 2.66, .64, .74, .62), (1.42, -5.62, 3.40, .78, .72, .54),
    (1.62, -5.28, 2.62, .46, .42, .34), (2.42, -5.52, 3.02, .80, .66, .62), (3.86, -6.12, 3.16, .72, .80, .64), (4.08, -6.66, 2.30, .52, .72, .50), (2.52, -8.05, 3.55, .88, .74, .64), (1.92, -8.42, 2.62, .74, .62, .58),
    (3.46, -7.62, 2.94, .80, .76, .66), (1.10, -7.82, 3.08, .82, .78, .66), (2.12, -6.62, 3.72, .74, .74, .60), (2.30, -5.02, 2.40, .56, .42, .38), (.34, -6.02, 2.26, .56, .54, .38), (3.36, -5.62, 2.36, .60, .54, .46), (.80, -8.14, 2.34, .56, .54, .44), (3.05, -8.35, 2.42, .56, .46, .42)])
HC = np.array([1.16, -5.58, 1.99])
def gap_many(p): v = p - HC; t = v @ SUN; return np.where(t > .22, np.linalg.norm(v - t[:, None] * SUN, axis=1), 9.)
C0 = np.array([2.1, -6.72, 3.40]); RAD = np.array([2.12, 2.05, 1.75])
def cloud(n, shell):
    out = []; w = CL[:, 3] * CL[:, 4] * CL[:, 5]; w = w / w.sum()
    while sum(len(a) for a in out) < n:
        k = rng.choice(len(CL), 4000, p=w); d = nz(rng.normal(0, 1, (4000, 3))); r = rng.uniform(0, 1, 4000) ** (1 / (3 + 2 * shell)); lob = 1 + .26 * vnoise(d * 1.9 + k[:, None] * 3.1, 11)[:, :1]; p = CL[k, :3] + d * CL[k, 3:] * r[:, None] * lob
        ax = np.linalg.norm(p[:, :2] - np.array([2.28, -6.75]), axis=1); ok = (ax > np.where(p[:, 2] < 3.6, .42, .08)) & (p[:, 2] > 1.98 + .10 * vnoise(p * 1.3, 13)[:, 0]) & (vnoise(p * 1.5, 21)[:, 0] + .5 * vnoise(p * 3.1, 22)[:, 1] > -.58); out.append(p[ok])
    return np.vstack(out)[:n]
nch = {}
def pdir(i, m=3):
    a = i
    for _ in range(m):
        if par[a] < 0: break
        a = par[a]
    return nz(pos[i] - pos[a]) if a != i else UP
for i, p in enumerate(par):
    if p >= 0: nch[p] = nch.get(p, 0) + 1
def colonise(A, grow, di, dk, inert, jit, trop, step=ST, pbud=.35, iters=160):
    """空间殖民。老节点只有一部分有芽能侧生，梢头一直能长"""
    alive = np.ones(len(A), bool); cand = [i for i in grow if nch.get(i, 0) == 0 or rng.uniform() < pbud]; made = []
    for it in range(iters):
        if not alive.any(): break
        P = np.array([pos[i] for i in cand]); d, j = cKDTree(P).query(A[alive], distance_upper_bound=di); ok = np.isfinite(d)
        if not ok.any(): break
        v = nz(A[alive][ok] - P[j[ok]]); acc = np.zeros((len(cand), 3)); np.add.at(acc, j[ok], v); new = []
        for k in np.unique(j[ok]):
            i = cand[k]; c = nch.get(i, 0)
            if c >= 2: continue
            g = nz(nz(acc[k]) + inert * pdir(i) * (1 if c == 0 else .25) + rng.normal(0, jit, 3) + np.array([0, 0, trop])); n = add(pos[i] + g * step, i, 3); nch[i] = c + 1; new.append(n)
        if not new: break
        cand += [n for n in new]; made += new; Q = np.array([pos[i] for i in new]); dd, _ = cKDTree(Q).query(A[alive], distance_upper_bound=dk); idx = np.where(alive)[0]; alive[idx[np.isfinite(dd)]] = False
        if it % 6 == 5: cand = [i for i in cand if nch.get(i, 0) == 0 or rng.uniform() < .72 or i in set(new)]       # 老芽慢慢睡掉
    return made
g1 = [i for s, f in zip(SC, SF) for i in s[int(len(s) * f):]]
m1 = colonise(cloud(330, 0), g1, 1.5, .36, .9, .16, .05, pbud=.22); print('second order', len(m1))
g2 = m1 + [i for s, f in zip(SC, SF) for i in s[int(len(s) * (f + .25)):]]
m2 = colonise(cloud(5000, .6), g2, .52, .165, .5, .22, .02, pbud=.46); print('fine', len(m2))
pos = np.array(pos); par = np.array(par); kind = np.array(kind); nsc = max(max(s) for s in SC) + 1
# ---------- 剪掉 1–2 节的毛刺 ----------
def children(par):
    ch = [[] for _ in par]
    for i, p in enumerate(par):
        if p >= 0: ch[p].append(i)
    return ch
ch = children(par); keep = np.ones(len(pos), bool)
for i in np.where([len(c) == 0 for c in ch])[0]:
    a = i; seg = [i]
    while par[a] >= 0 and len(ch[par[a]]) == 1 and kind[par[a]] == 3: a = par[a]; seg.append(a)
    if len(seg) <= 2 and kind[i] == 3 and rng.uniform() < .85: keep[seg] = False
m = np.cumsum(keep) - 1; par = np.where(par[keep] >= 0, m[par[keep]], -1); pos = pos[keep]; kind = kind[keep]
# ---------- 平滑 + 折节 ----------
ch = children(par)
for _ in range(2):
    q = pos.copy()
    for i in np.where(kind == 3)[0]:
        c = ch[i]
        if len(c) >= 1: q[i] = .5 * pos[i] + .25 * (pos[par[i]] + pos[c].mean(0))
    pos = q
g = kind == 3; pos[g] += vnoise(pos[g] * 5.2, 31) * .008 + rng.normal(0, .0042, (g.sum(), 3))
# ---------- 当年新梢：末端一两根，枝上零星短枝 ----------
ch = children(par); n0 = len(pos); term = np.array([i for i in range(n0) if len(ch[i]) == 0 and kind[i] != 6]); print('terminals', len(term))
pos = list(pos); par = list(par); kind = list(kind); shoots = []
tree_xy = np.array([2.28, -6.78])
import json
try: CAMP = np.array([f['p'] for f in json.load(open(ROOT_DIR + '/scene/camera.json'))['frames'][480:1020:6]])
except Exception: CAMP = np.array([[.31, -4.32, 1.52], [.40, -4.62, 1.52], [.47, -4.84, 1.52], [.55, -4.93, 1.52], [.70, -5.08, 1.52], [.72, -5.12, 1.52], [.55, -5.22, 1.52], [.48, -5.18, 1.52]])
CT = cKDTree(CAMP)
def dcam(p): return float(CT.query(np.asarray(p, float))[0])       # 离镜头经过的路最近多远：叶子别长到脸上
def shoot(base, d, L, droop, dead=False):
    """折线小枝：左右折，越往梢节间越短，末端下垂"""
    n = max(2, int(round(L / .027))); st = L / n; side = nz(np.cross(d, UP) + 1e-4); z = rng.choice([-1, 1]); ids = [base]; p = np.array(pos[base])
    for k in range(n):
        d = nz(d + side * z * rng.uniform(.10, .28) + np.array([0, 0, -droop * (.35 + k / n)]) + rng.normal(0, .06, 3)); z = -z; p = p + d * st * rng.uniform(.8, 1.2) * (1.45 - .95 * k / n)
        if dcam(p) < .34: break
        i = len(pos); pos.append(p.copy()); par.append(ids[-1]); kind.append(5 if dead else 4); ids.append(i)
    return ids, L
def outward(p): v = np.array([p[0] - tree_xy[0], p[1] - tree_xy[1], (p[2] - 3.0) * .5]); return nz(v)
HC = np.array([1.16, -5.58, 1.99]); hero_ids = []
def hero_shoot(base_p, d, L, droop, n):
    b = s6[int(np.argmin([np.linalg.norm(np.array(pos[i]) - np.array(base_p)) for i in s6]))]; d = nz(np.array(d, float)); side = nz(np.cross(d, UP)); ids = [b]; p = np.array(pos[b]); z = 1
    for k in range(n): d = nz(d + side * z * rng.uniform(.14, .24) + np.array([0, 0, -droop * (.4 + k / n)]) + rng.normal(0, .03, 3)); z = -z; p = p + d * L / n * (1.35 - .75 * k / n); i = len(pos); pos.append(p.copy()); par.append(ids[-1]); kind.append(4); ids.append(i)
    hero_ids.append(ids); shoots.append((ids, L, False))
def light_gap(p):
    """离“特写簇→太阳”这条光路多近（米）；路上的枝叶大半要让开，不然叶子照不透"""
    v = np.asarray(p, float) - HC; t = v @ SUN; return np.linalg.norm(v - np.multiply.outer(t, SUN), axis=-1) if t > .22 else 9.
hero_shoot((1.19, -5.63, 2.10), (-.46, .50, -.04), .23, .15, 7); hero_shoot((1.31, -5.75, 2.21), (.10, .78, -.16), .25, .20, 7); hero_shoot((1.25, -5.69, 2.15), (-.66, -.46, -.02), .24, .20, 7); hero_shoot((1.40, -5.82, 2.27), (.62, .36, .05), .18, .18, 5)
def hero_path(P, n):
    b = s6[int(np.argmin([np.linalg.norm(np.array(pos[i]) - np.array(P[0])) for i in s6]))]; Q = spline([pos[b]] + [np.array(p) for p in P[1:]], .01); q = Q[np.linspace(0, len(Q) - 1, n + 1).astype(int)]; ids = [b]
    for k in range(1, n + 1): i = len(pos); d = nz(q[k] - q[k - 1]); sd = nz(np.cross(d, [.55, -.42, .72])); pos.append(q[k] + sd * (.0022 if k % 2 else -.0022)); par.append(ids[-1]); kind.append(4); ids.append(i)
    hero_ids.append(ids); shoots.append((ids, .3, False))
hero_path([(1.40, -5.82, 2.27), (1.335, -5.815, 2.16), (1.262, -5.783, 2.05), (1.222, -5.758, 1.972), (1.205, -5.752, 1.925)], 9)
for i in term:
    if i == s6[-1] or np.linalg.norm(np.array(pos[i]) - HC) < .36: continue
    a = i
    for _ in range(4):
        if par[a] >= 0: a = par[a]
    d0 = nz(np.array(pos[i]) - np.array(pos[a]) + 1e-6); n = rng.choice([1, 2, 3], p=[.40, .44, .16]); hi = np.clip((pos[i][2] - 2.2) / 2.6, 0, 1); rr = np.linalg.norm((np.array(pos[i]) - C0) / RAD)
    for k in range(n):
        d = nz(d0 * (1. if k == 0 else .75) + outward(pos[i]) * .25 + rng.normal(0, .18 if k == 0 else .50, 3) + UP * (-.06 + .30 * hi)); L = np.clip(rng.lognormal(-1.78, .38), .06, .36) * (1.12 if k == 0 else .8)
        dead = rng.uniform() < .05; sh_ = shoot(i, d, L * (.7 if dead else 1), 0. if dead else rng.uniform(.06, .26) * (1.3 - .7 * hi), dead); shoots.append((*sh_, dead))
par0 = np.array(par[:n0]); ch0 = children(par0)
lat = [i for i in range(n0) if kind[i] in (2, 3) and len(ch0[i]) == 1 and rng.uniform() < .080 and np.linalg.norm(np.array(pos[i]) - HC) > .40]
for i in lat:
    d0 = nz(np.array(pos[ch0[i][0]]) - np.array(pos[i])); d = nz(np.cross(d0, rng.normal(0, 1, 3)) + .55 * d0 + UP * .15); dead = rng.uniform() < .24
    sh_ = shoot(i, d, rng.uniform(.04, .20), rng.uniform(.04, .20), dead); shoots.append((*sh_, dead))
pos = np.array(pos); par = np.array(par); kind = np.array(kind); print('nodes', len(pos), 'shoots', len(shoots))
# ---------- 粗细：末端数的幂律；主枝给定粗细 ----------
ch = children(par); N = np.zeros(len(pos)); topo = []; stack = [0]
while stack:
    i = stack.pop(); topo.append(i); stack.extend(ch[i])
topo = np.array(topo)
for i in topo[::-1]:
    if len(ch[i]) == 0: N[i] = 1
    if par[i] >= 0: N[par[i]] += N[i]
Nt = N[0]; rad = .00160 * N ** .47; rad *= 1 + .30 * (N / Nt) ** .5
sh = (kind == 4) | (kind == 5); depth = np.zeros(len(pos)); arc = np.zeros(len(pos))                               # 到末端的距离，让小枝也慢慢变细
for i in topo[::-1]:
    if par[i] >= 0: depth[par[i]] = max(depth[par[i]], depth[i] + np.linalg.norm(pos[i] - pos[par[i]]))
rad = np.maximum(rad, .0011 + .0042 * np.minimum(depth, 1.2) ** .9); rad[sh] = .00115 + .0032 * np.minimum(depth[sh], .35)
for k, c in enumerate(SC):
    r0, r1 = R0[k]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos[c], axis=0), axis=1))]; q = L / L[-1]; g = r1 + (r0 - r1) * (1 - q) ** 1.15; c = np.array(c[1:]); rad[c] = np.maximum(g[1:], np.minimum(rad[c], g[1:] * 1.25))
for c in ROOT: L = np.linspace(0, 1, len(c)); rad[np.array(c[1:])] = np.interp(L[1:], [0, .25, .6, 1], [.066, .052, .032, .014])
zt = pos[:, 2]; tr = kind == 0; rad[tr] = np.interp(zt[tr], [-.2, 0, .08, .22, .5, 1.0, 1.3], [.150, .138, .125, .111, .101, .097, .108])
for _ in range(3):                                        # 沿枝平滑半径，孩子不比母枝粗
    q = rad.copy()
    for i in topo:
        if par[i] >= 0 and len(ch[i]) and kind[i] == 3: big = max(ch[i], key=lambda c: rad[c]); q[i] = max(rad[big], .5 * rad[i] + .25 * (min(rad[par[i]], rad[i] * 1.3) + rad[big]))
    rad = q
for i in topo[1:]:
    if 2 <= kind[i] <= 5: rad[i] = min(rad[i], rad[par[i]] * (.92 if kind[par[i]] != kind[i] else 1.0))
print('trunk r', round(float(rad[trunk[10]]), 4), 'limb r', [round(float(rad[c[len(c) // 3]]), 4) for c in SC], 'tips', int(Nt))
# ---------- 链：每个分叉处最粗的孩子接着走，别的另起一条 ----------
chains = []; stack = [(0, None)]
while stack:
    i, p = stack.pop(); c = [i] if p is None else [p, i]
    while ch[i]:
        cs = sorted(ch[i], key=lambda x: -(rad[x] + 1e-5 * N[x]))
        for o in cs[1:]: stack.append((o, i))
        i = cs[0]; c.append(i)
    chains.append(c)
print('chains', len(chains))
# ---------- 风：每根枝条自己的弯曲，累加成每个节点的振型系数（线性小变形） ----------
FREQ = np.array([.23, .41, .78, 1.35, 2.2]); NF = len(FREQ); nn = len(pos)
WD = nz(np.array([-.35, .92, .0]))                          # 风大致从南偏东来
R = np.zeros((nn, 2 * NF + 1, 3)); Dm = np.zeros((nn, 2 * NF + 1, 3)); own = np.zeros((nn, 2 * NF + 1, 3))
AMP = {0: (.0004, .0003, 0, 0, 0), 1: (.0040, .0030, .0010, .0, .0), 2: (.0060, .0060, .0040, .0010, .0), 3: (.0045, .0060, .0075, .0050, .0016), 4: (.004, .008, .020, .034, .026)}
for c in chains:
    ks = kind[c[1]]; amp = AMP[0 if ks == 6 else min(int(ks), 4)]; L = sum(np.linalg.norm(pos[b] - pos[a]) for a, b in zip(c, c[1:]))
    axw = np.cross(UP, WD); ax = nz(axw + rng.normal(0, .55, 3)); ax2 = nz(np.cross(ax, nz(pos[c[-1]] - pos[c[0]]) + 1e-3) + rng.normal(0, .3, 3)); r = np.zeros((2 * NF + 1, 3))
    for f in range(NF):
        ph = rng.uniform(0, 2 * np.pi); a = amp[f] * rng.uniform(.6, 1.4); ph2 = rng.uniform(0, 2 * np.pi); a2 = a * .45
        r[2 * f] = ax * a * np.cos(ph) + ax2 * a2 * np.cos(ph2); r[2 * f + 1] = ax * a * np.sin(ph) + ax2 * a2 * np.sin(ph2)
    r[-1] = axw * (amp[0] * 1.6 + amp[1]); s = 0
    for a, b in zip(c, c[1:]):
        ds = np.linalg.norm(pos[b] - pos[a]); s += ds; w = ds / max(L, .05) * (.4 + 1.2 * s / max(L, .05))      # 越往梢越软
        if kind[b] in (4, 5): w = ds / .20
        own[b] += r * w
for i in topo[1:]: p = par[i]; R[i] = R[p] + own[i]; Dm[i] = Dm[p] + np.cross(R[p] + .5 * own[i], (pos[i] - pos[p])[None])
tipD = np.linalg.norm(Dm[[c[0][-1] for c in shoots]], axis=2); print('tip sway mm per mode', (tipD.mean(0) * 1000).round(1))
# ---------- 叶子 ----------
def quat(X, Y, Z):
    m = np.stack([X, Y, Z], 1); t = np.trace(m)
    if t > 0: s = np.sqrt(t + 1) * 2; q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]: s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]: s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else: s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    return np.array(q)
# 变色按小枝成片：往上找到“带 4–22 个梢”的那根母枝，一成八的母枝整枝在转色
unit = np.zeros(nn, int)
for i in topo:
    p = par[i]; unit[i] = i if (p < 0 or N[p] > 22 or kind[p] <= 2) and N[i] <= 22 else (unit[p] if p >= 0 and N[i] <= 22 else i)
us = np.unique(unit); uh = {u: (np.linalg.norm((pos[u] - C0) / RAD) * .5 + np.clip((pos[u][2] - 2.6) / 2.4, 0, 1) * .5 + .75 * vnoise(pos[u][None] * 1.15, 51)[0, 0] + rng.normal(0, .16)) for u in us}; ww = {u: (N[u] if N[u] <= 22 else 0) for u in us}; o_ = sorted(us, key=lambda u: -uh[u]); cw = np.cumsum([ww[u] for u in o_]); th = uh[o_[int(np.searchsorted(cw, .026 * cw[-1]))]]; turn = {u: (rng.uniform(.36, .74) if uh[u] > th else 0.) for u in us}; print('units', len(us), 'turning', sum(v > 0 for v in turn.values()))
HL = []; LP, LQ, LS, LV, LA, LN = [], [], [], [], [], []       # 位置、姿态四元数、三向缩放、变体随机数、(老熟,斑,焦)、节点
for si, (ids, L, dead) in enumerate(shoots):
    if dead or len(ids) < 2: continue
    n = len(ids) - 1; isH = ids in hero_ids; loss = np.clip(rng.normal(.10, .10), 0, .5); zg = rng.choice([-1, 1]); az = rng.uniform(0, 6.28); tv = turn[unit[ids[0]]] if ids not in hero_ids else 0.; spb = rng.beta(1.4, 2.6); hang = rng.uniform(.2, .9)
    for k in range(1, n + 1):
        zg = -zg
        if (k in (1, 2, 6, 7, 8) if ids is hero_ids[-1] else k <= n - 4) if isH else (rng.uniform() < loss or (k == 1 and n > 3 and rng.uniform() < .45)): continue
        i = ids[k]; s = nz(pos[i] - pos[ids[k - 1]]); hz = np.cross(s, UP); hn = np.linalg.norm(hz); t = k / n; last = k == n
        if hn > .45: l = hz / hn * zg
        else: az += 2.4; e = nz(np.cross(s, [1, .2, 0])); l = nz(e * np.cos(az) + np.cross(s, e) * np.sin(az))
        a = nz(s * (1.15 if last else rng.uniform(.30, .75)) + l * (.25 if last else rng.uniform(.75, 1.1)) - UP * np.clip(rng.normal(hang, .32), -.15, 1.6) + rng.normal(0, .18, 3))
        if isH: a = nz(s * (1.1 if last else .45) + l * (.2 if last else .95) - UP * rng.uniform(.25, .85) + rng.normal(0, .12, 3))
        up = nz(UP * .55 + SUN * .95 + l * rng.normal(0, .22) + rng.normal(0, .26, 3)) if isH else nz(UP + SUN * .25 + l * rng.normal(0, .38) + rng.normal(0, .38, 3)); z = nz(up - a * (up @ a)); x = np.cross(a, z)
        sz = float(np.clip(rng.lognormal(-.02, .17) * (.70 + .42 * np.sin(np.pi * np.clip(.15 + .72 * t, 0, 1))), .55, 1.28)); p = pos[i]
        hero = isH
        if hero: sz = float(np.clip(sz * 1.10, .84, 1.16))
        if min(dcam(p + a * .145 * sz), dcam(p), dcam(p + a * .07 * sz)) < .40: continue
        ag = np.clip(rng.normal(tv, .16), .08, 1.) if tv else rng.beta(1.6, 10.) * (.42 + .85 * np.clip((np.linalg.norm((p - C0) / RAD) - .45) / .5, 0, 1))
        if not tv and rng.uniform() < .009: ag = rng.uniform(.32, .92)
        if hero: ag = [.05, .10, .16, .08, .24, .06, .13, .46, .09, .18][len(HL) % 10]; HL.append(len(LP))
        LP.append(p); LQ.append(quat(x, a, z)); LS.append((sz * rng.uniform(.78, 1.03), sz * rng.uniform(.97, 1.08), sz * rng.uniform(.75, 1.9))); LV.append(rng.integers(0, 1 << 16)); LN.append(i)
        LA.append((ag, np.clip(rng.beta(1.2, 3.) + .35 * (spb - .3) + .25 * ag, 0, 1), np.clip(rng.beta(1.2, 3.6) + .22 * ag, 0, 1)))
LP, LQ, LS, LV, LA, LN = map(np.array, (LP, LQ, LS, LV, LA, LN)); dc = CT.query(LP)[0]
def q2m(q): w, x, y, z = q.T; return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1), np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
M_ = q2m(LQ); hf = .0625 * LS[:, 1]; wf = .034 * LS[:, 0]; ctr = LP + M_[:, :, 1] * (.014 + hf[:, None]); HLa = np.array(HL); uv = np.array([(u, v) for u in (-.6, 0, .6) for v in (-.65, -.2, .25, .7)])
HP = np.concatenate([ctr[h] + M_[h][:, 1] * (uv[:, 1:] * hf[h]) + M_[h][:, 0] * (uv[:, :1] * wf[h]) for h in HLa] + [np.array([[1.27, -5.80, 1.95], [1.29, -5.81, 1.97], [1.25, -5.80, 1.93]])]); den = M_[:, :, 2] @ SUN
t_ = ((ctr[None] - HP[:, None]) * M_[None, :, :, 2]).sum(2) / np.where(np.abs(den) < 1e-3, 1e-3, den)[None]; hit = HP[:, None] + t_[:, :, None] * SUN - ctr[None]; bl = (t_ > .03) & (((hit * M_[None, :, :, 1]).sum(2) / hf) ** 2 + ((hit * M_[None, :, :, 0]).sum(2) / wf) ** 2 < 1.); bl[:, HLa] &= False; alive = np.ones(len(LP), bool); lit0 = (~bl.any(1)).mean()
while (~(bl & alive).any(1)).mean() < .62:
    b = bl & alive; w = 1. / np.maximum(b.sum(1), 1) ** 2; sc = (b * w[:, None]).sum(0); j = int(sc.argmax())
    if sc[j] <= 0: break
    alive[j] = False
print('hero light', round(float(lit0), 2), '->', round(float((~(bl & alive).any(1)).mean()), 2), 'removed', int((~alive).sum())); HB = np.isin(np.arange(len(LP)), HL)[alive]; LP, LQ, LS, LV, LA, LN, dc = LP[alive], LQ[alive], LS[alive], LV[alive], LA[alive], LN[alive], dc[alive]; HL = np.where(HB)[0]
print('hero leaves', len(HL)); print('leaves', len(LP), 'within 1.3m', int((dc < 1.3).sum()), 'within .7', int((dc < .7).sum()), 'area m2', round(float((LS[:, 0] * LS[:, 1]).sum() * .0056), 1), 'age>.3', round(float((LA[:, 0] > .3).mean()), 3))
# ---------- 柿子：长在当年枝上，把枝头压弯 ----------
cands = [(ids, 0) for ids, L, dead in shoots if not dead and len(ids) > 3 and pos[ids[-1]][2] > 1.95]; rng.shuffle(cands); FP, FN, FS, FA, FQ = [], [], [], [], []
H1 = np.array([.55, -4.99, 1.52]); vd = nz(np.array([1.85, -6.8, 3.3]) - H1)
def score(ids):
    p = pos[ids[-1]]; d = np.linalg.norm(p - H1); c = nz(p - H1) @ vd; r = np.linalg.norm((p - C0) / RAD); return (1.2 if c > .80 else .40) * (1. if .8 < d < 3.4 else .5) * (.4 + r) * rng.uniform(.3, 1.)
hk = hero_ids[-1][-2]; z = nz(np.array([-.56, .60, .36])); x = nz(np.cross([.3, 1, .1], z)); FP.append(pos[hk]); FN.append(hk); FQ.append(quat(x, np.cross(z, x), z)); FS.append(1.02); FA.append((.50, .35, .42))
for ids, _ in sorted(cands, key=lambda x: -score(x[0])):
    if ids in hero_ids: continue
    k = ids[max(1, int(len(ids) * rng.uniform(.35, .9)) - 1)]; p = pos[k]
    if len(FP) and np.min(np.linalg.norm(np.array(FP) - p, axis=1)) < .26: continue
    if dcam(p) < .72: continue
    m = 2 if rng.uniform() < .26 else 1; e0 = rng.uniform(0, 6.28)
    for q in range(m):
        e = np.array([np.cos(e0 + q * np.pi), np.sin(e0 + q * np.pi), 0]); tilt = abs(rng.normal(0, .42)) if m == 1 else rng.uniform(.42, .70); z = nz(UP * np.cos(tilt) - e * np.sin(tilt)); x = nz(np.cross([.3, 1, .1], z)); y = np.cross(z, x); w = rng.uniform(0, 6.28); x, y = x * np.cos(w) + y * np.sin(w), y * np.cos(w) - x * np.sin(w)
        FP.append(p); FN.append(k); FQ.append(quat(x, y, z)); FS.append(rng.uniform(.84, 1.10)); FA.append((rng.beta(1.5, 1.7) * .92, rng.uniform(), rng.uniform()))
    if len(FP) >= 37: break
FP, FN, FS, FA, FQ = map(np.array, (FP, FN, FS, FA, FQ)); print('fruit', len(FP))
# 掉了果子留下的干柿蒂
rest = [ids for ids, _ in cands if rng.uniform() < .05 and np.min(np.linalg.norm(FP - pos[ids[1]], axis=1)) > .15 and dcam(pos[ids[1]]) > .5][:16]; KN = np.array([r_[max(1, len(r_) // 2)] for r_ in rest]); KP = pos[KN]
# ---------- 剪掉整枝没叶子的细枝，只留枯梢和少量空枝 ----------
lv = np.zeros(nn); np.add.at(lv, LN, 1); np.add.at(lv, FN, 1); np.add.at(lv, KN, 1); dk_ = [ids for ids, L, dead in shoots if dead and rng.uniform() < .32]; [lv.__setitem__(np.array(ids[1:]), 1) for ids in dk_]; rad[kind == 5] = np.maximum(rad[kind == 5], .0017)
for i in topo[::-1]:
    if par[i] >= 0: lv[par[i]] += lv[i]
keepn = (lv > 0) | (kind <= 1) | (kind == 6) | (rad > .009); c2 = []
for c in chains:
    e = len(c)
    while e > 1 and not keepn[c[e - 1]]: e -= 1
    if e >= 2: c2.append(c[:e])
print('pruned chains', len(chains) - len(c2)); chains = c2
np.savez_compressed(OUT, pos=pos.astype('f'), par=par.astype('i'), rad=rad.astype('f'), kind=kind.astype('i'), chain_i=np.concatenate(chains).astype('i'), chain_n=np.array([len(c) for c in chains], 'i'), dcam=CT.query(pos)[0].astype('f'),
    leaf_h=np.isin(np.arange(len(LP)), HL), mode=Dm.astype('f'), freq=FREQ.astype('f'), leaf_p=LP.astype('f'), leaf_q=LQ.astype('f'), leaf_s=LS.astype('f'), leaf_v=LV.astype('i'), leaf_a=LA.astype('f'), leaf_n=LN.astype('i'), leaf_d=dc.astype('f'), leaf_r=np.linalg.norm((LP - C0) / RAD, axis=1).astype('f'),
    fruit_p=FP.astype('f'), fruit_n=FN.astype('i'), fruit_s=FS.astype('f'), fruit_a=FA.astype('f'), fruit_q=FQ.astype('f'), cal_p=KP.astype('f'), cal_n=KN.astype('i'))
