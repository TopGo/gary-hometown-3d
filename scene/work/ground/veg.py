"""菜地和墙边的大株：上海青、小葱、蒜苗、豇豆叶/豆荚、丝瓜叶/花/瓜、鸡冠花、凤仙花、月季、蕨。"""
from plants import *
def _holes(g, k, nx, n, rng, p):
    """虫眼：从第 k 块叶带里抠掉几格"""
    F = g.F[k]; q = np.ones(len(F), bool)
    for _ in range(rng.poisson(p)): r, c = rng.integers(3, n - 2), rng.integers(0, nx); q[(r * nx + c) % len(F)] = False; q[(r * nx + c + rng.choice([1, -1, nx])) % len(F)] &= rng.random() < .5
    g.F[k] = F[q]; g.M[k] = g.M[k][q]
def pakchoi(rng, size=1., holes=1.2):
    """上海青：叶柄宽厚发白，叶面圆、深绿、有光，外圈塌下来"""
    g = G(); nl = rng.integers(8, 13); a0 = rng.uniform(0, TAU)
    for i in range(nl):
        k = i / nl; az = a0 + i * 2.4 + rng.normal(0, .15); s = size * (1.08 - .52 * k) * rng.uniform(.88, 1.1); el = .55 + .75 * k + rng.normal(0, .10); old = i < 2 and rng.random() < .5; pl = .085 * s; P = arc((.012 * math.cos(az), .012 * math.sin(az), 0), az, el, pl, 6, -.15 * (1 - k), rng, .06, floor=None); t = np.linspace(0, 1, 6); pc = lerp(np.array([.42, .46, .27]), np.array([.20, .29, .10]), t) * rng.uniform(.9, 1.1); ribbon(g, P, np.interp(t, [0, .5, 1], [.017, .0125, .0095]) * s, pc, .25, .62, 6, cup=1.6); ribbon(g, P - np.array([0, 0, .0035]), np.interp(t, [0, .5, 1], [.015, .011, .008]) * s, pc * .8, .2, .55, 4, cup=1.6)
        D = nrm(P[-1] - P[-2]); L = .135 * s * rng.uniform(.9, 1.1); W = .105 * s * rng.uniform(.9, 1.1); n = 15; Q = arc(P[-1] - D * .008 * s, math.atan2(D[1], D[0]), math.asin(D[2]), L, n, rng.uniform(.7, 1.35) * (1.15 - .5 * k), rng, .08, 1.2, floor=.003); t = np.linspace(0, 1, n); hw = W / 2 * np.maximum(.04, ss(0, .30, t) * .72 + .28 * ss(.2, .6, t)) * np.sqrt(np.maximum(0, 1 - ss(.62, 1.02, t) ** 1.8)) + .0004; c = np.array([1.25, 1.05, .8]) if old else np.ones(3) * rng.uniform(.82, 1.18); ribbon(g, Q, hw, c, .32, rng.uniform(.10, .45), 8, roll=rng.normal(0, .15) * t, m=1, cell=8 if old or rng.random() < .15 else 7, hmax=W / 2, wave=.10, wf=rng.uniform(1.5, 3), ph=rng.uniform(0, 6), cup=1.5); _holes(g, -1, 8, n, rng, holes)
    return g
def scallion(rng, size=1.):
    """小葱：一丛圆筒叶，叶尖黄"""
    g = G()
    for _ in range(rng.integers(7, 16)):
        a, r = rng.uniform(0, TAU), .014 * math.sqrt(rng.random()); L = rng.uniform(.13, .30) * size; n = 10; P = arc((r * math.cos(a), r * math.sin(a), 0), a + rng.normal(0, .6), rng.uniform(1.05, 1.55), L, n, rng.uniform(.0, .9) ** 1.5, rng, .15, 2.); t = np.linspace(0, 1, n); w = rng.uniform(.0017, .0030) * size; c = lerp(np.array([.46, .50, .34]), np.array([.062, .120, .050]) * rng.uniform(.8, 1.25), ss(0, .22, t)); d = rng.uniform(.75, 1.1); c = lerp(c, STRAW, ss(d, d + .15, t)); tube(g, P, w * (1 - .15 * t) * np.sqrt(np.maximum(.02, 1 - ss(.6, 1.02, t))), c, 6, .22); 
        if rng.random() < .10: k = rng.integers(4, 7); q = P[k:].copy(); q[:, 2] = np.maximum(.004, P[k, 2] - (P[k:, 2] - P[k, 2]) * 1.1); g.V[-1].reshape(n, 6, 3)[k:, :, :] += (q - P[k:])[:, None].astype('f4')      # 折了的
    return g
def garlic(rng, size=1.):
    """蒜苗：扁叶两边分"""
    g = G(); nl = rng.integers(5, 8); az = rng.uniform(0, TAU); S = arc((0, 0, 0), az, 1.5, .055 * size, 5, .05, rng, .05); tube(g, S, np.linspace(.0048, .0042, 5) * size, np.array([.36, .40, .26]), 7, .15)
    for i in range(nl):
        k = i / nl; b = along(S, .35 + .65 * k); L = rng.uniform(.15, .26) * size * (1 - .2 * abs(k - .5)); n = 11; P = arc(b, az + (math.pi if i % 2 else 0) + rng.normal(0, .25), rng.uniform(.8, 1.15) + .3 * k, L, n, rng.uniform(.5, 1.7), rng, .12, 1.5); t = np.linspace(0, 1, n); c = lerp(np.array([.20, .26, .13]), np.array([.056, .110, .036]) * rng.uniform(.85, 1.25), ss(0, .15, t)); d = rng.uniform(.55, 1.05) + .2 * k; c = lerp(c, STRAW * rng.uniform(.8, 1.1), ss(d, d + .2, t)); ribbon(g, P, blade_hw(n, rng.uniform(.0095, .0155) * size, .7), c, .33, .45 * (1 - .6 * t), 4, roll=rng.normal(0, .5) * t, rim=.12)
    return g
def trifol(rng, L=.085, cell=10, old=0., pet=.08, wd=.62):
    """豇豆的三出复叶"""
    g = G(); P = arc((0, 0, 0), 0, rng.uniform(.1, .7), pet, 7, rng.uniform(-.2, .5), rng, .3, floor=None); tube(g, P, .0011, PALE * .75, 4, .1); D = nrm(P[-1] - P[-2]); a = math.atan2(D[1], D[0]); e = math.asin(D[2]); c = lerp(np.ones(3), np.array([2.6, 1.55, .85]), old) * rng.uniform(.85, 1.15); pf = lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** .56) ** .8
    for k, (da, s) in enumerate([(0, 1.08), (1.25, .92), (-1.25, .92)]): p = P[-1] + (D * .016 if k == 0 else 0); leaf(g, rng, p, a + da + rng.normal(0, .15), e * .4 + rng.normal(-.25, .3), L * s, L * s * wd, rng.uniform(.3, 1.1), cell, pf, 12, 6, rng.uniform(.05, .4), .06, 2, c, tr=.42, floor=None)
    return g
def pod(rng, L=None):
    """豇豆：细长一条垂着"""
    g = G(); L = L or rng.uniform(.22, .48); n = 18; P = np.c_[np.cumsum(rng.normal(0, .0016, n)) + .012 * np.sin(np.linspace(0, rng.uniform(1, 4), n)), np.cumsum(rng.normal(0, .0016, n)), -np.linspace(0, L, n)]; t = np.linspace(0, 1, n); c = lerp(np.array([.20, .27, .10]), np.array([.40, .36, .17]), rng.random() ** 2) * rng.uniform(.85, 1.15); tube(g, P, .0036 * (1 + .10 * np.sin(t * L * 520)) * np.sqrt(np.maximum(.05, 1 - ss(.93, 1.02, t))) * np.interp(t, [0, .04, 1], [.4, 1, 1]), c, 7, .12); return g
def luffa_leaf(rng, R=.085):
    """丝瓜叶：掌状五到七裂，叶柄长"""
    g = G(); P = arc((0, 0, 0), 0, rng.uniform(.2, .9), rng.uniform(.06, .11), 7, rng.uniform(-.1, .5), rng, .2, floor=None); tube(g, P, .0017, PALE * .7, 5, .1); k = 57; a = np.linspace(-2.75, 2.75, k); lob = np.zeros(k)
    for c0, h in ((0, 1.), (.92, .86), (-.92, .86), (1.85, .66), (-1.85, .66), (2.5, .42), (-2.5, .42)): lob = np.maximum(lob, h * np.maximum(0, 1 - np.abs(a - c0) / .62) ** .75)
    r = R * (.40 + .62 * lob) * (1 + .045 * np.sin(a * 23 + rng.random() * 6)); rings = np.array([0, .3, .6, .85, 1.]); th = rng.uniform(-.5, .35); x = r * np.cos(a); y = r * np.sin(a); V = np.concatenate([np.c_[x * s, y * s, -(.10 + .25 * rng.random()) * (r * s) ** 2 / R + .05 * R * s * s * np.sin(a * 5 + 1.)] for s in rings]); M = R3(0, -th, 0); V = V @ M.T + P[-1]; F = np.array([(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(4) for j in range(k - 1)]); u = np.concatenate([np.c_[.5 + .47 * y * s / (R * .95), .03 + .94 * (.06 + .94 * np.clip((x * s / R + .40) / 1.42, 0, 1))] for s in rings]); U = (u + [11 % 4, 11 // 4]) / 4; old = rng.random() ** 3; g.add(V, F, U, lerp(np.ones(3), np.array([2.4, 1.5, .8]), old * .8) * rng.uniform(.85, 1.15), .42, 1); return g
def luffa_flower(rng):
    g = G(); tube(g, arc((0, 0, 0), 0, .8, .03, 5, .2, rng, floor=None), .0014, PALE * .7, 4); P0 = arc((0, 0, 0), 0, .8, .03, 5, .2, rng, floor=None)[-1]
    for i in range(5): P = arc(P0, i * TAU / 5, .5, .030, 6, .7, rng, .05, floor=None); ribbon(g, P, np.array([.2, .6, .95, 1., .8, .3]) * .0135, np.array([.70, .47, .03]) * rng.uniform(.85, 1.1), .45, .15, 4, wave=.12, wf=2)
    return g
def luffa_fruit(rng, L=.27):
    """丝瓜：原点在瓜蒂顶端。蒂细、肩圆、下半截略粗，深绿直条纹，底下带一截干花"""
    g = G(); n = 30; k = 20; t = np.linspace(0, 1, n); cu = rng.uniform(.010, .030); az = rng.uniform(0, 6); S = np.c_[.004 * np.sin(np.linspace(0, 3, 6)), 0 * np.arange(6), -np.linspace(0, .045, 6)]; tube(g, S, np.interp(np.linspace(0, 1, 6), [0, .7, 1], [.0024, .0028, .0052]), np.array([.11, .125, .050]), 7, .05); P = S[-1] + np.c_[cu * np.sin(t * 2.6) * math.cos(az), cu * np.sin(t * 2.6) * math.sin(az), -t * L]; R = .0265 * np.interp(t, [0, .04, .12, .35, .8, .93, .98, 1], [.26, .50, .74, .92, 1.06, .86, .50, .14]); tube(g, P, R, np.array([.080, .122, .036]), k, .04); V = g.V[-1].reshape(n, k, 3); V[:, ::2] = P[:, None] + (V[:, ::2] - P[:, None]) * .955; C = g.C[-1].reshape(n, k, 4); C[:, ::2, :3] *= np.array([.52, .60, .55], 'f4'); tb = ss(.82, 1., t)[:, None, None]; C[:, :, :3] = (C[:, :, :3] * (1 + .10 * np.sin(t * 9 + 1)[:, None] * np.sin(np.arange(k) * 2.1)[None])[..., None] * (1 - .45 * tb) + np.array([.075, .066, .020]) * tb).astype('f4')
    for _ in range(4): q = P[-1]; Q = arc(q, rng.uniform(0, TAU), -1.1, .022, 5, .4, rng, .3, floor=None); ribbon(g, Q, np.array([.5, 1, .9, .7, .2]) * .0045, np.array([.17, .105, .045]) * rng.uniform(.7, 1.2), .1, .5, 2)
    return g
def _aim(d, spin):
    """把 +Z 转到方向 d，再绕 d 自转"""
    d = nrm(np.asarray(d, 'f8')); x = np.cross([0, 1, 0], d) if abs(d[1]) < .95 else np.cross([1, 0, 0], d); x = nrm(x); y = np.cross(d, x); return np.stack([x, y, d], 1) @ R3(0, 0, spin)
def crest(rng, W, state):
    """鸡冠花的冠：一条打着褶的绒边。state 0 没开的小尖穗 1 半开的窄冠 2 开足、褶子最深 3 开败了，发褐、缺一块"""
    g = G(); k = {0: 40, 1: 90, 2: 150, 3: 130}[state]; rows = 10; u = np.linspace(-1, 1, k); ph = rng.uniform(0, 6, 5); wd, ht, fo = {0: (.28, 1.25, .10), 1: (.70, 1.05, .34), 2: (1., .80, .50), 3: (.85, .72, .42)}[state]; H = W * ht * (1 - .55 * np.abs(u) ** 2.6) * (1 + .16 * np.sin(u * 5 + ph[0]) + .10 * np.sin(u * 13 + ph[1])) * (1 + rng.uniform(-.35, .35) * u); V = []; C = []; base = lerp(np.array([.205, .014, .030]), np.array([.255, .030, .055]), rng.random())
    for r in range(rows):
        s = r / (rows - 1); w = .14 + .86 * s ** .75; me = fo * W * s ** 1.2 * (np.sin(u * 7.5 + ph[2]) + .55 * np.sin(u * 17 + ph[3] + s) + .28 * np.sin(u * 37 + ph[4])); bend = .25 * W * s * s * np.sin(ph[0]); x = u * W * wd * w + .10 * W * s * np.sin(u * 11 + ph[1]); z = H * s * (1 - .10 * s * np.sin(u * 23 + ph[2]) ** 2); V.append(np.c_[x, me * .75 + bend, z]); t = .45 + .75 * s ** 1.5 + .10 * np.sin(u * 60 + r); c = base * t[:, None]; c = lerp(np.array([.33, .20, .17]) * np.ones(3), c, ss(.05, .45, s) * np.ones(k)); c = lerp(c, np.array([.115, .058, .034]), np.clip((ss(-.2, .8, np.sin(u * 3.3 + ph[3]) + s - .4) if state == 3 else .0 * u) * .85, 0, 1)); C.append(c)
    V = np.concatenate(V) + rng.normal(0, .0007, (rows * k, 3)); F = np.array([(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(rows - 1) for j in range(k - 1)])
    if state == 3: c = V[F].mean(1); x0 = rng.uniform(-.3, .5) * W; F = F[~((np.hypot(c[:, 0] - x0, (c[:, 2] - H.max() * .85) * 1.1) < W * .34 + .006 * np.sin(c[:, 0] * 700)) )]
    g.add(V, F, np.zeros((len(V), 2)), np.concatenate(C), .10); n = {0: 160, 1: 320, 2: 520, 3: 260}[state]; i = rng.integers(k, len(V), n); d = nrm(rng.normal(size=(n, 3)) + [0, 0, .5]); L = rng.uniform(.0018, .0042, (n, 1)); q = V[i]; e = nrm(np.cross(d, rng.normal(size=(n, 3)))) * .0006; T = np.stack([q + e, q - e, q + d * L], 1).reshape(-1, 3); g.add(T, np.arange(n * 3).reshape(-1, 3), np.zeros((n * 3, 2)), np.repeat(np.concatenate(C)[i] * rng.uniform(.9, 1.5, (n, 1)), 3, 0), .2); return g
def cockscomb(rng, size=1., state=2):
    """鸡冠花：红茎歪着长，叶子有黄有虫眼，顶上的冠开合不一，朝哪边的都有"""
    g = G(); H = {0: .17, 1: .25, 2: .33, 3: .27}[state] * rng.uniform(.85, 1.15) * size; az = rng.uniform(0, TAU); P = arc((0, 0, 0), az, rng.uniform(1.30, 1.52), H, 10, rng.uniform(.0, .20) * (1.3 if state >= 2 else .6), rng, .22); sc = np.array([.17, .060, .050]); tube(g, P, np.linspace(.0042, .0030, 10) * size, lerp(np.array([.13, .15, .06]), sc, np.linspace(.1, 1, 10)), 7)
    for j in range({0: 11, 1: 17, 2: 22, 3: 13}[state]):
        t = rng.uniform(.10, .93); old = rng.random() < (.45 if state == 3 else .18); leaf(g, rng, along(P, t), j * 2.4 + rng.normal(0, .4), rng.uniform(-.3, .8), rng.uniform(.055, .110) * size * (1.1 - .4 * t), rng.uniform(.018, .032) * size, rng.uniform(.5, 1.9), 9, lambda q: np.sin(np.pi * np.clip(q, 0, 1) ** .7), 10, 4, rng.uniform(.1, .6), .10, 2, np.array([1.2, .85, .55]) * .8 if old else lerp(np.ones(3) * .72, np.array([1.3, .45, .55]), rng.random() ** 2 * .5), tr=.26, pet=.012 * size, pc=sc, floor=None); _holes(g, -1, 4, 10, rng, .7)
    D = nrm(P[-1] - P[-3]); D = nrm(D + rng.normal(0, .28, 3) * [1, 1, .4]); W = {0: .022, 1: .035, 2: .050, 3: .043}[state] * size * rng.uniform(.9, 1.12); g.put(crest(rng, W, state), P[-1] - D * .004, _aim(D, rng.uniform(0, TAU)))
    if state >= 2:
        for _ in range(rng.integers(1, 3)): t = rng.uniform(.55, .85); Q = arc(along(P, t), rng.uniform(0, TAU), .9, .035 * size, 5, -.3, rng, .1, floor=None); tube(g, Q, .0016 * size, sc, 5); g.put(crest(rng, .012 * size, 0), Q[-1], _aim(Q[-1] - Q[-2] + rng.normal(0, .003, 3), rng.uniform(0, 6)))       # 侧枝上的小穗
    return g
def balsam(rng, size=1.):
    """凤仙花：粗茎多汁，锯齿披针叶，叶腋里粉红花"""
    g = G(); H = rng.uniform(.25, .42) * size; n0 = rng.integers(1, 4); fc = [np.array([.52, .10, .19]), np.array([.55, .045, .06]), np.array([.62, .33, .40])][rng.integers(3)]
    for b in range(n0):
        P = arc((rng.normal(0, .015), rng.normal(0, .015), 0), rng.uniform(0, TAU), rng.uniform(1.0, 1.5), H * rng.uniform(.7, 1.05), 10, rng.uniform(-.2, .2), rng, .15); tube(g, P, np.linspace(.0062, .003, 10) * size, lerp(np.array([.24, .27, .12]), np.array([.22, .10, .08]), rng.random() * .8), 7, .15)
        for j in range(rng.integers(16, 26)): t = rng.uniform(.18, 1.); te = 11; leaf(g, rng, along(P, t), j * 2.4, rng.uniform(.0, .7), rng.uniform(.06, .105) * size, rng.uniform(.017, .026) * size, rng.uniform(.5, 1.5), 9, lambda q: np.sin(np.pi * np.clip(q, 0, 1) ** .8) * (1 - .12 * np.mod(q * te, 1.)), 16, 4, .25, .06, 2, rng.uniform(.9, 1.2), pet=.012 * size, pc=PALE, floor=None)
        for j in range(rng.integers(3, 9)):
            t = rng.uniform(.35, .92); a = rng.uniform(0, TAU); q = arc(along(P, t), a, .5, .022 * size, 4, .4, rng, floor=None)[-1]
            for i in range(5): Q = arc(q, a + (i - 2) * .75, rng.uniform(-.4, .7), .019 * size, 5, .6, rng, .1, floor=None); ribbon(g, Q, np.array([.25, .8, 1, .95, .45]) * .0095 * size, fc * rng.uniform(.8, 1.2), .45, .15, 4, wave=.2)
    return g
def rose(rng, size=1.):
    """月季：绿红枝条带刺，羽状五小叶，两三朵开过头的花"""
    g = G()
    for b in range(rng.integers(4, 7)):
        L = rng.uniform(.45, .85) * size; P = arc((rng.normal(0, .02), rng.normal(0, .02), 0), rng.uniform(0, TAU), rng.uniform(.95, 1.45), L, 14, rng.uniform(-.1, .45), rng, .2); tube(g, P, np.linspace(.0045, .0018, 14) * size, lerp(np.array([.075, .100, .035]), np.array([.15, .055, .04]), rng.random()), 6)
        for j in range(rng.integers(9, 15)):
            t = rng.uniform(.3, 1.); Q = arc(along(P, t), j * 2.4 + rng.normal(0, .3), rng.uniform(.1, .8), .075 * size, 7, .6, rng, .15, floor=None); tube(g, Q, .0008 * size, PALE * .7, 3); a = math.atan2(*(Q[-1] - Q[0])[[1, 0]]); red = max(0, rng.normal(-.1, .4))
            for k, (tt, da) in enumerate([(1, 0), (.62, 1.2), (.62, -1.2), (.95, 1.1), (.95, -1.1)]): leaf(g, rng, along(Q, tt), a + da, rng.uniform(-.3, .3), .036 * size * rng.uniform(.85, 1.15), .022 * size, .7, 9, ov, 8, 4, .25, .04, 2, lerp(np.ones(3), np.array([2.6, .8, .9]), min(red, .8)) * rng.uniform(.7, 1.), floor=None)
        if rng.random() < .55:
            q = P[-1]; fc = np.array([.50, .06, .10]) * rng.uniform(.8, 1.2)
            for r in range(4):
                for i in range(5 + r): Q = arc(q, i * TAU / (5 + r) + r * .5, 1.25 - r * .38, (.018 + .005 * r) * size, 6, .4 + .25 * r, rng, .05, floor=None); ribbon(g, Q, np.array([.3, .75, 1, 1.05, .9, .4]) * (.010 + .003 * r) * size, fc * (1.1 - .08 * r), .4, .35, 4)
    return g
def fern(rng, size=1.):
    """凤尾蕨：墙根常见，羽片细长"""
    g = G(); n = rng.integers(7, 13)
    for i in range(n):
        az = i * TAU / n + rng.normal(0, .25); L = rng.uniform(.14, .30) * size; P = arc((0, 0, 0), az, rng.uniform(.6, 1.25), L, 14, rng.uniform(.7, 1.5), rng, .15); tube(g, P, .0009 * size, np.array([.10, .085, .035]), 4); c = lerp(FRESH, YEL, rng.random() * .8) * rng.uniform(.9, 1.4); T, S, N = frame(P); old = rng.random() < .12
        for j in range(5, 14):
            for sd in (-1, 1): t = j / 13.; Lp = .062 * size * math.sin(math.pi * min(1, .25 + .72 * (1 - t))) * rng.uniform(.8, 1.15); d = S[j] * sd * .85 + T[j] * .55 + N[j] * .05; Q = P[j] + d[None] * np.linspace(0, Lp, 7)[:, None] - np.array([0, 0, 1])[None] * (np.linspace(0, 1, 7) ** 2 * Lp * .35)[:, None]; ribbon(g, Q, np.array([.6, 1, 1, .9, .7, .45, .08]) * .0042 * size, (STRAW * .8 if old else c) * rng.uniform(.9, 1.1), .42, .1, 2)
    return g
def bamboo_pole(g, a, b, r, rng, k=7):
    """竹竿：有节、发灰、微弯"""
    a, b = np.asarray(a, 'f8'), np.asarray(b, 'f8'); L = np.linalg.norm(b - a); n = max(12, int(L / .035)); t = np.linspace(0, 1, n); bow = nrm(np.cross(b - a, rng.normal(size=3))) * rng.uniform(.004, .022) * L; P = a + (b - a) * t[:, None] + bow * (np.sin(np.pi * t))[:, None]; nd = np.mod(t * L / rng.uniform(.17, .24) + rng.random(), 1.); R = r * (1 - .28 * t) * (1 + .16 * np.exp(-(np.minimum(nd, 1 - nd) / .06) ** 2)); c = lerp(np.array([.33, .245, .125]), np.array([.24, .215, .165]), rng.random()) * rng.uniform(.75, 1.1); C = c * (1 - .35 * np.exp(-(nd / .05) ** 2))[:, None] * (1 + .12 * np.sin(t * 40 + rng.random() * 6))[:, None]; tube(g, P, R, C, k, 0., 2); return P
def trellis(rng, y0=-1.34, y1=1.34, H=1.78, hw=.25):
    """豇豆架：一对对竹竿交叉扎起来，顶上横一根；藤绕着往上爬。原点在架子中心地面。返回网格和叶、荚的位置"""
    g = G(); poles = []; ys = np.arange(y0, y1 + .01, .335)
    for i, y in enumerate(ys):
        for s in (-1, 1): h = H + rng.uniform(-.05, .28); f = h / H; a = (s * hw + rng.normal(0, .02), y + rng.normal(0, .03), -.06); b = (s * hw - s * hw * 1.0 * f * 1.02 + rng.normal(0, .015), y + rng.normal(0, .04), h); poles.append(bamboo_pole(g, a, b, rng.uniform(.0085, .0125), rng))
    top = bamboo_pole(g, (.0, y0 - .18, H - .02), (.01, y1 + .22, H + .02), .0125, rng)
    for y in ys:            # 扎的绳
        for q in range(3): a = np.linspace(0, TAU, 9); tube(g, np.c_[.019 * np.cos(a), np.full(9, y + .008 * q), H - .005 + .019 * np.sin(a)], .0022, np.array([.30, .25, .17]) * rng.uniform(.7, 1.1), 4, 0., 2)
    leaf, pods = [], []
    for P in poles + [top[::-1]]:
        n = len(P); L = np.linalg.norm(P[-1] - P[0]); tm = rng.uniform(.75, 1.05) if P is not top else 1.; m = int(70 * L); t = np.linspace(.03, tm, m).clip(0, 1); q = along(P, t); T, S, N = frame(P); ph = rng.uniform(0, 6) + t * L * TAU / rng.uniform(.13, .22); V = q + (along(S, t) * np.cos(ph)[:, None] + along(N, t) * np.sin(ph)[:, None]) * (.013 + .004 * np.sin(t * 50))[:, None]; tube(g, V, .0019 * (1.15 - .5 * t), lerp(np.array([.14, .15, .06]), np.array([.17, .12, .07]), rng.random()), 5, .05); k = int(L / .085)
        for j in range(k):
            tj = min(1., (j + rng.random()) / k * tm)
            if rng.random() < .30 * (1 - tj) + .06: continue
            p = along(V, tj); d = p - along(P, tj); a = math.atan2(d[1], d[0]) + rng.normal(0, .7); leaf.append((*p, a, rng.uniform(-.5, .5), tj))
            if tj > .35 and rng.random() < .13: pods.append((p[0] + .03 * math.cos(a), p[1] + .03 * math.sin(a), p[2], a))
    return g, np.array(leaf), np.array(pods)
def wallvine(rng, W=2.3, z0=.0, z1=2.32):
    """贴墙爬的丝瓜藤：墙面坐标 (沿墙, 高)，返回藤网格、叶位置"""
    g = G(); lf = []
    for i in range(6):
        y = rng.uniform(-W * .28, W * .28); P = [np.array([y, z0])]; a = math.pi / 2 + rng.normal(0, .2)
        while len(P) < 140: 
            a += rng.normal(0, .16) + (.05 * np.sign(math.pi / 2 - a) if P[-1][1] < 1.5 else 0) + (.10 * np.sign((0 if P[-1][0] < rng.normal(0, .6) else math.pi) - a) if P[-1][1] > 1.75 else 0); q = P[-1] + .028 * np.array([math.cos(a), math.sin(a)]); q[1] = min(q[1], z1 + .10 * rng.random()); q[0] = np.clip(q[0], -W / 2, W / 2); P.append(q)
        P = np.array(P); n = len(P); X = np.c_[-.012 - .02 * np.abs(np.sin(np.arange(n) * .23 + i)) - .06 * ss(z1 - .25, z1, P[:, 1]), P]; tube(g, X, np.linspace(.0042, .0016, n), np.array([.15, .16, .075]) * rng.uniform(.8, 1.2), 6, .03)
        for j in range(10, n, 3):
            if rng.random() < ss(.15, 1.3, P[j, 1]) * .95: lf.append((*X[j], rng.normal(0, .5)))
    fr = []
    for y0, zt, out, dip, sp in ((.33, 1.93, .125, .17, .20), (-.24, 1.86, .105, .13, .17), (-.62, 1.98, .09, .10, .15)):         # 三段挂瓜的藤
        t = np.linspace(0, 1, 26); w = (4 * t * (1 - t)); X = np.c_[-.045 - (out - .045) * w ** .8, y0 + sp * (1 - 2 * t) + .012 * np.sin(t * 13), zt - dip * w ** 1.25 + .010 * np.sin(t * 9)]; tube(g, X, np.linspace(.0034, .0026, 26), np.array([.14, .155, .07]), 6, .03); fr.append((*X[13], 0.))
        for j in (1, 4, 7, 9, 16, 19, 22, 24): lf.append((*X[j], rng.normal(0, .5)))
        for q in range(2): j = [8, 18][q]; h = np.linspace(0, 1, 22); c = X[j] + np.c_[-.02 * h - .004 * np.sin(h * 34), .035 * h * (1 - 2 * q) + .004 * np.cos(h * 34), -.02 * h]; tube(g, c, .0007, PALE * .7, 3, .1)          # 卷须
    return g, np.array(lf), np.array(fr)
