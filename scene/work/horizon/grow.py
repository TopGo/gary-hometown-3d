#!/usr/bin/env python3
"""长树：空间殖民法长骨架 → 管子网格 + 叶簇位置，存 scene/tex/horizon/tree_<名>.npz（build 时直接读，几毫秒）。
用法：.venv/bin/python scene/work/horizon/grow.py [名字…]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, math, time
from scipy.spatial import cKDTree
OUT = ROOT_DIR + '/scene/tex/horizon'

def lobes(spec, n, rng, hollow=.35):
    """在几团椭球（世界坐标 cx,cy,cz,rx,ry,rz,权重）里撒吸引点，偏外壳；这样树冠是一团一团的，不是一个球。"""
    spec = np.array(spec, float); w = spec[:, 6] / spec[:, 6].sum(); k = rng.choice(len(spec), n, p=w)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); r = (hollow + (1 - hollow) * rng.random(n)) ** .55
    return spec[k, :3] + d * r[:, None] * spec[k, 3:6]

def grow(attr, trunk, step=.22, infl=1.6, kill=.42, up=.10, wander=.25, iters=140, rng=None, maxn=9000):
    """trunk: 起始折线（列表）。返回节点坐标 P、父节点 par。"""
    P = [np.array(trunk[0], float)]; par = [-1]
    for a, b in zip(trunk, trunk[1:]):
        a, b = np.array(a, float), np.array(b, float); m = max(1, int(np.linalg.norm(b - a) / step))
        for i in range(1, m + 1): P.append(a + (b - a) * i / m + rng.normal(size=3) * step * .06); par.append(len(P) - 2)
    P = list(P); A = attr.copy(); alive = np.ones(len(A), bool); dirs = [np.array([0, 0, 1.])] * len(P); fail = np.zeros(20000, int)
    for it in range(iters):
        if not alive.any() or len(P) > maxn: break
        X = np.array(P); t = cKDTree(X); d, j = t.query(A[alive], distance_upper_bound=infl if it > 6 else infl * 3)
        ok = np.isfinite(d); 
        if not ok.any(): break
        v = A[alive][ok] - X[j[ok]]; v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9; acc = np.zeros_like(X); cnt = np.zeros(len(X)); np.add.at(acc, j[ok], v); np.add.at(cnt, j[ok], 1)
        add = 0
        for i in np.nonzero(cnt)[0]:
            if fail[i] > 2: continue
            g = acc[i] / cnt[i] + np.array([0, 0, up]) + rng.normal(size=3) * wander + .35 * dirs[i]; g /= np.linalg.norm(g) + 1e-9; q = X[i] + g * step * rng.uniform(.75, 1.2)
            fail[i] += 1; P.append(q); par.append(i); dirs.append(g); add += 1
        dd, _ = cKDTree(np.array(P)).query(A); alive &= dd > kill
        if not add: break
    return np.array(P), np.array(par)

def radii(P, par, tip=.0035, n=2.35, base=None):
    m = len(P); s = np.zeros(m); ch = np.zeros(m, int); order = np.arange(m)[::-1]
    for i in range(m): 
        if par[i] >= 0: ch[par[i]] += 1
    # 子节点编号一定大于父节点
    for i in order:
        if s[i] == 0: s[i] = tip ** n
        if par[i] >= 0: s[par[i]] += s[i] * 1.0
    r = s ** (1 / n)
    if base: r = tip + (r - tip) * (base - tip) / (r[0] - tip)
    return r, ch

def smooth(P, par, ch, it=2):
    P = P.copy()
    for _ in range(it):
        Q = P.copy(); first = np.full(len(P), -1)
        for i in range(1, len(P)):
            if ch[par[i]] == 1: first[par[i]] = i
        for i in range(1, len(P)):
            if first[i] >= 0 and par[i] >= 0: Q[i] = .5 * P[i] + .25 * (P[par[i]] + P[first[i]])
        P = Q
    return P

def tubes(P, par, r, rmin=.004, flare=1.5, seed=0):
    """把骨架变成管子。每条从分叉口走到末端的链一根管；半径小于 rmin 的不建（远看看不见）。"""
    m = len(P); kids = [[] for _ in range(m)]
    for i in range(1, m): kids[par[i]].append(i)
    V = []; F = []; UV = []; rng = np.random.default_rng(seed); stack = [(0, None)]; nv = 0
    while stack:
        i, pre = stack.pop(); chain = ([pre] if pre is not None else []) + [i]; cur = i
        while kids[cur]:
            ks = sorted(kids[cur], key=lambda k: -r[k])
            for k in ks[1:]: stack.append((k, cur))
            cur = ks[0]; chain.append(cur)
        C = [c for c in chain if r[c] >= rmin]
        if len(C) < 2: continue
        X = P[C]; R = r[C].copy()
        if pre is not None and C[0] == pre: R[0] = min(R[0], R[1] * 1.25)
        if pre is None:
            h = X[:, 2] - X[0, 2]; R = R * (1 + (flare - 1) * np.exp(-h / .35))
        sd = 12 if R[0] > .1 else 8 if R[0] > .04 else 5 if R[0] > .015 else 3
        T = np.gradient(X, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        u = np.cross(T[0], [1, 0, 0]) if abs(T[0][0]) < .9 else np.cross(T[0], [0, 1, 0]); u /= np.linalg.norm(u); L = 0.
        a = np.arange(sd) / sd * 2 * math.pi; ph = rng.random() * 6
        for k in range(len(C)):
            u = u - T[k] * (u @ T[k]); u /= np.linalg.norm(u) + 1e-9; w = np.cross(T[k], u); L += 0 if k == 0 else np.linalg.norm(X[k] - X[k - 1])
            rr = R[k] * (1 + .10 * np.sin(3 * a + ph + L * 1.3) + .06 * np.sin(5 * a - ph)) if sd >= 8 else np.full(sd, R[k])
            V.append(X[k] + (np.cos(a) * rr)[:, None] * u + (np.sin(a) * rr)[:, None] * w); UV.append(np.stack([a / (2 * math.pi) * R[k] * 6.28, np.full(sd, L)], 1))
            if k:
                b0 = nv + (k - 1) * sd; b1 = nv + k * sd; q = np.arange(sd); q2 = (q + 1) % sd; F.append(np.stack([b0 + q, b0 + q2, b1 + q2, b1 + q], 1))
        nv += sd * len(C)
    return np.concatenate(V), np.concatenate(F), np.concatenate(UV)

def clusters(P, par, r, ch, n, rng, thin=.014, up=.45, back=.5):
    """叶簇：末端全放，细枝上随机补到 n 个。返回位置、朝向（单位向量）、大小。"""
    tips = np.nonzero(ch == 0)[0]; cand = np.nonzero((ch > 0) & (r < thin))[0]; tips = tips[tips > 0]
    k = tips if len(tips) >= n else np.concatenate([tips, rng.choice(cand, min(len(cand), n - len(tips)), replace=False)])
    if len(k) > n: k = rng.choice(k, n, replace=False)
    D = P[k] - P[par[k]]; D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9; D = D + rng.normal(size=D.shape) * back + np.array([0, 0, up]); D /= np.linalg.norm(D, axis=1, keepdims=True)
    return P[k] + rng.normal(size=(len(k), 3)) * .03, D, rng.uniform(.75, 1.25, len(k))

def make(name, spec, trunk, n_attr, n_clu, seed, base, hollow=.35, step=.25, infl=1.7, kill=.45, up=.1, wander=.22, tip=.0035, cup=.45, thin=.014, rmin=.0045, flare=1.5):
    t = time.time(); rng = np.random.default_rng(seed); A = lobes(spec, n_attr, rng, hollow); P, par = grow(A, trunk, step, infl, kill, up, wander, rng=rng); ch0 = np.bincount(par[1:], minlength=len(P)); P = smooth(P, par, ch0)
    r, ch = radii(P, par, tip, base=base); V, F, UV = tubes(P, par, r, rmin, flare, seed); C, D, S = clusters(P, par, r, ch, n_clu, rng, thin, cup)
    np.savez_compressed(f'{OUT}/tree_{name}.npz', V=V.astype('f4'), F=F.astype('i4'), UV=UV.astype('f4'), C=C.astype('f4'), D=D.astype('f4'), S=S.astype('f4'))
    print(f'{name}: 节点 {len(P)} 面 {len(F)} 叶簇 {len(C)} 高 {P[:,2].max():.1f} 宽 {np.ptp(P[:,0]):.1f}x{np.ptp(P[:,1]):.1f}  {time.time()-t:.1f}s', flush=True)

def crown(rng, cx, cy, z0, z1, rad, n, flat=.75, spread=.8):
    """随机生成一圈一圈的团：下面大上面小，中间一根主冠。"""
    L = [(cx, cy, z0 + (z1 - z0) * .55, rad * .55, rad * .55, (z1 - z0) * .42, 1.)]
    for i in range(n):
        a = i * 2.4 + rng.uniform(-.5, .5); h = rng.uniform(.12, .92); rr = rad * spread * math.sqrt(max(.05, 1 - (h - .35) ** 2 * 1.9)) * rng.uniform(.65, 1.); s = rad * rng.uniform(.28, .46)
        L.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr, z0 + (z1 - z0) * h, s, s, s * flat, rng.uniform(.4, 1.)))
    return L

def lumpy(rng, cx, cy, z0, z1, rad, n, r0=.22, r1=.40, lean=(0, 0), top=.9, flat=.8):
    """冠由许多小团拼成：团心撒在一个下宽上窄、偏心的大壳上，团与团之间留缝（看得见里面的枝和天）。"""
    L = [(cx, cy, z0 + (z1 - z0) * .5, rad * .5, rad * .5, (z1 - z0) * .36, .8)]
    for i in range(n):
        h = ((i + rng.random()) / n) ** .85; a = i * 2.39996 + rng.uniform(-.35, .35); prof = math.sqrt(max(.04, 1 - ((h - .34) / (.70 if h > .34 else .52)) ** 2)); rr = rad * .74 * prof * rng.uniform(.72, 1.08); s = rad * rng.uniform(r0, r1) * (1 - .25 * h)
        L.append((cx + math.cos(a) * rr + lean[0] * h, cy + math.sin(a) * rr + lean[1] * h, z0 + (z1 - z0) * (.06 + h * top), s * rng.uniform(.9, 1.25), s * rng.uniform(.9, 1.25), s * flat * rng.uniform(.8, 1.15), s ** 2))
    return L

def fir(name, H, seed, rad=2.5, n=1500):
    """水杉/杉木：直干、一轮一轮的枝，越往上越短，尖塔形。"""
    rng = np.random.default_rng(seed); P = [np.zeros(3)]; par = [-1]; nn = int(H / .25); lean = rng.normal(0, .012, 2)
    for i in range(1, nn + 1): P.append(np.array([lean[0] * i * .25 + .02 * math.sin(i * .3), lean[1] * i * .25, i * .25])); par.append(i - 1)
    for i in range(int(nn * .16), nn):
        f = (i / nn - .16) / .84; L = rad * (1 - f) ** .8 * rng.uniform(.7, 1.15) + .15
        for q in range(rng.integers(2, 4)):
            a = i * 2.1 + q * 2.2 + rng.uniform(-.4, .4); el = math.radians(rng.uniform(5, 28) - 14 * (1 - f)); p = P[i].copy(); last = i; m = max(2, int(L / .28)); d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
            for k in range(m): d = d + np.array([0, 0, -.05 + .045 * k]) + rng.normal(0, .05, 3); d /= np.linalg.norm(d); p = p + d * L / m; P.append(p); par.append(last); last = len(P) - 1
    P = np.array(P); par = np.array(par); r, ch = radii(P, par, .004, base=.17); V, F, UV = tubes(P, par, r, .006, 1.3, seed); cand = np.nonzero((np.arange(len(P)) > nn))[0]; k = rng.choice(cand, n, replace=True); D = P[k] - P[par[k]]; D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9; D += rng.normal(0, .25, D.shape) + np.array([0, 0, -.1]); D /= np.linalg.norm(D, axis=1, keepdims=True)
    C = P[k] + rng.normal(0, .05, (len(k), 3)); S = rng.uniform(.7, 1.15, len(k)) * (.6 + .4 * (1 - P[k][:, 2] / H)); tp = np.repeat(np.arange(int(nn * .70), nn + 1), 5); a = rng.uniform(0, 6.283, len(tp)); f = (tp / nn - .70) / .30       # 树梢：直接长在主干上，尖顶才不秃
    C = np.concatenate([C, P[tp] + np.stack([np.cos(a), np.sin(a), 0 * a], 1) * (.30 * (1 - f) + .03)[:, None]]); D = np.concatenate([D, np.stack([np.cos(a), np.sin(a), .5 + 1.6 * f], 1) / np.linalg.norm(np.stack([np.cos(a), np.sin(a), .5 + 1.6 * f], 1), axis=1, keepdims=True)]); S = np.concatenate([S, .85 - .5 * f])
    np.savez_compressed(f'{OUT}/tree_{name}.npz', V=V.astype('f4'), F=F.astype('i4'), UV=UV.astype('f4'), C=C.astype('f4'), D=D.astype('f4'), S=S.astype('f4')); print(name, len(P), len(F), len(C))

R = np.random.default_rng
TREES = {
 # 香樟：密、圆团团的大冠
 'camphor1': lambda: make('camphor1', lumpy(R(11), .3, .2, 2.6, 10.6, 4.7, 46, lean=(.4, -.2)), [(0, 0, -.2), (.1, .05, 1.2), (.05, .15, 2.4), (.3, .2, 3.2)], 9000, 3600, 11, .27, step=.2, infl=1.3, kill=.27, wander=.28, thin=.02, cup=.6, rmin=.006),
 'camphor2': lambda: make('camphor2', lumpy(R(23), -.2, .1, 2.3, 8.6, 3.5, 34, lean=(-.3, .3)), [(0, 0, -.2), (-.12, .05, 1.1), (-.05, .2, 2.0), (-.3, .1, 2.7)], 6200, 2500, 23, .2, step=.18, infl=1.2, kill=.25, wander=.28, thin=.018, cup=.6, rmin=.006),
 'camphor3': lambda: make('camphor3', lumpy(R(71), .2, -.3, 3.4, 13.2, 5.3, 58, .2, .36, lean=(-.8, .4)), [(0, 0, -.2), (.05, -.05, 1.4), (.25, -.1, 2.8), (.1, .1, 4.2)], 11000, 4300, 71, .33, step=.22, infl=1.4, kill=.29, wander=.28, thin=.02, cup=.6, rmin=.007),
 # 朴树/杂树：冠开张、疏一点、能看见枝
 'hackberry': lambda: make('hackberry', lumpy(R(37), .2, 0, 3.0, 10.2, 4.5, 34, .2, .36, lean=(.6, .1), flat=.65), [(0, 0, -.2), (.15, -.1, 1.4), (.0, .1, 2.6), (.35, .1, 3.6)], 5600, 2300, 37, .2, step=.21, infl=1.3, kill=.30, wander=.34, cup=.3, thin=.018, rmin=.006),
 # 泡桐：干高、枝少、叶大
 'paulownia': lambda: make('paulownia', lumpy(R(51), 0, 0, 4.0, 9.6, 3.0, 16, .26, .42, flat=.7), [(0, 0, -.2), (.08, .05, 1.8), (-.05, .1, 3.4), (.1, 0, 4.6)], 1300, 560, 51, .16, step=.3, infl=1.8, kill=.5, wander=.2, tip=.006, thin=.03, cup=.2),
 # 橘子树：矮、密、圆
 'orange': lambda: make('orange', lumpy(R(67), 0, 0, .8, 3.45, 1.5, 24, .22, .38, flat=.85), [(0, 0, -.1), (.05, .02, .5), (.0, .05, .9)], 3600, 1150, 67, .07, step=.11, infl=.7, kill=.14, wander=.28, tip=.0022, thin=.01, rmin=.0028, flare=1.25, cup=.4),
 'fir': lambda: fir('fir', 13.5, 81),
}
if __name__ == '__main__':
    for k in (sys.argv[1:] or TREES): TREES[k]()
