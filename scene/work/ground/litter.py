"""地上的碎东西：落叶、枯枝、石子、土疙瘩、碎瓦、水泥渣、瓜子壳、红纸屑、烟头。"""
from plants import *
def _ico(k):
    p = (1 + 5 ** .5) / 2; V = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]; F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v) / np.linalg.norm(v) for v in V]
    for _ in range(k):
        m = {}; Q = []
        def mid(a, b):
            q = (min(a, b), max(a, b))
            if q not in m: v = V[a] + V[b]; V.append(v / np.linalg.norm(v)); m[q] = len(V) - 1
            return m[q]
        for a, b, c in F: x, y, z = mid(a, b), mid(b, c), mid(c, a); Q += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = Q
    return np.array(V), np.array(F)
_I = {k: _ico(k) for k in (1, 2, 3)}
def _wob(V, rng, f, a, n=5):
    """廉价的三维起伏：几个随机方向的正弦叠加"""
    o = np.zeros(len(V))
    for _ in range(n): d = nrm(rng.normal(size=3)); o += np.sin(V @ d * f * rng.uniform(.6, 1.5) + rng.uniform(0, 6)) / n
    return o * a
def rock(rng, r=1., k=2, cuts=7, flat=.75, col=(.2, .19, .17), rough=.06, dirt=(.13, .105, .075), m=2, ang=.55):
    """有棱有角的石头。r 半径（米）；cuts 削几刀；底下半截带泥"""
    V, F = _I[k]; V = V * np.array([1, rng.uniform(.6, .95), flat * rng.uniform(.7, 1.1)])
    for _ in range(cuts): d = nrm(rng.normal(size=3)); h = rng.uniform(ang, .95); s = V @ d; V = V - np.maximum(s - h, 0)[:, None] * d * .93
    V = V * (1 + _wob(V, rng, 5, rough) + _wob(V, rng, 13, rough * .5))[:, None]; c = np.asarray(col) * (1 + _wob(V, rng, 6, .35) + _wob(V, rng, 17, .25))[:, None] * rng.uniform(.8, 1.2); c = lerp(np.asarray(dirt) * np.ones(3), c, ss(-.45, .35, V[:, 2] + _wob(V, rng, 7, .3)).clip(.25, 1)); g = G(); g.add(V * r, F, np.zeros((len(V), 2)), c, 0., m); return g
def pebble(rng):
    j = rng.random(); u = rng.random(); c = np.array([.14 + .15 * j, .13 + .135 * j, .112 + .112 * j]); c = np.array([.235, .115, .078]) if u < .08 else (np.array([.36, .35, .33]) if u > .95 else c); return rock(rng, 1., 2, rng.integers(5, 12), rng.uniform(.42, .72), lerp(c, np.array([.165, .138, .100]), rng.uniform(.15, .55)), .045, ang=.42)
def clod(rng):
    c = lerp(np.array([.110, .090, .064]), np.array([.190, .158, .113]), rng.random()); return rock(rng, 1., 2, rng.integers(6, 11), rng.uniform(.5, .8), c, .20, c * .85, 2, .45)
def rubble(rng):
    """水泥渣：上面是老水泥皮，断面粗、看得见沙石"""
    g = rock(rng, 1., 3, 16, rng.uniform(.35, .6), (.150, .140, .120), .035, (.13, .106, .078), 2, .30); V = g.V[0]; top = np.quantile(V[:, 2], .84); V[:, 2] = np.minimum(V[:, 2], top + .02 * _wob(V, rng, 6, 1.)); V += rng.normal(0, .016, V.shape).astype('f4'); return g
def shard(rng, L=.035, th=.007, col=(.095, .098, .100), bend=.12):
    """碎瓦片、碎砖片"""
    k = rng.integers(4, 8); a = np.sort(rng.uniform(0, TAU, k)); r = rng.uniform(.55, 1., k); P = np.c_[np.cos(a) * r, np.sin(a) * r * rng.uniform(.6, .95)] * L; n = 6; Q = np.concatenate([P[i] + (P[(i + 1) % k] - P[i]) * np.linspace(0, 1, n, endpoint=False)[:, None] for i in range(k)]); Q = Q * (1 + rng.normal(0, .02, len(Q)))[:, None]; m = len(Q); z = lambda q: bend * q[:, 0] ** 2 / L; rings = [(Q * .0, th), (Q * .55, th), (Q * .93, th), (Q, th * .78), (Q * .995, th * .15), (Q * .93, 0)]; V = np.concatenate([np.c_[q, z(q) + h] for q, h in rings]); F = np.array([(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(len(rings) - 1) for j in range(m)]); c = np.asarray(col) * (1 + _wob(V / L, rng, 6, .3) + _wob(V / L, rng, 19, .25))[:, None]; g = G(); g.add(V, F, np.zeros((len(V), 2)), lerp(c, np.array([.14, .115, .083]) * np.ones(3), (.25 + .5 * rng.random()) * ss(-.3, .5, _wob(V / L, rng, 5, 1.))), 0., 2); return g
def kaki_leaf(rng, fresh=None):
    """柿子落叶：椭圆、短尖，干了会卷、会翘"""
    g = G(); L = rng.uniform(.092, .148); W = L * rng.uniform(.52, .66); pk = rng.uniform(.80, .98); pf = lambda t: np.minimum(np.sin(np.pi * np.clip(t, 0, 1) ** pk) ** .72, (1.0 - np.clip(t, 0, 1)) * 2.9 + .02) * .985 + .015; cu = rng.choice([.04, .20, .5, .95], p=[.42, .33, .17, .08]); n = 24; P = arc((-L / 2, 0, .0), 0, rng.uniform(-.03, .09) * (1 + cu), L, n, rng.uniform(-.30, .42) * (.25 + cu), rng, .25, 1., floor=None); t = np.linspace(0, 1, n); cell = int(rng.choice([12, 13, 14], p=[.40, .27, .33])); under = rng.random() < .33; c = np.array([.86, .92, 1.05]) * rng.uniform(.62, 1.05); hw = W / 2 * pf(t) * (1 + .05 * np.sin(t * rng.uniform(9, 22) + rng.uniform(0, 6)) + rng.normal(0, .012, n))
    V = ribbon(g, P, hw, np.broadcast_to(c, (n, 3)), .28 if cell != 14 else .12, (.10 + cu * .8) * np.linspace(.7, 1.25, n) * rng.choice([1, 1, -.6]), 10, roll=np.linspace(0, rng.normal(0, .5 * cu + .1), n), m=1, cell=cell, hmax=W / 2, wave=.10 + .16 * cu, wf=rng.uniform(1.5, 4), ph=rng.uniform(0, 6), cup=1.5 + rng.random()); Q = arc(P[0], math.pi + rng.normal(0, .3), rng.uniform(-.1, .5), .012, 4, .3, rng, .2, floor=None); tube(g, Q, .0011, np.array([.12, .07, .04]), 5)
    v = g.V[0]; 
    if under: v[:, 2] *= -1; v[:, 1] *= -1; g.C[0][:, :3] *= np.array([1.15, 1.18, 1.25], 'f4')
    z = min(a[:, 2].min() for a in g.V)
    for a in g.V: a[:, 2] -= z - .0006
    return g
def dry_leaf(rng, bamboo=True):
    g = G(); L = rng.uniform(.055, .125) if bamboo else rng.uniform(.03, .06); W = rng.uniform(.0075, .013) if bamboo else L * rng.uniform(.35, .5); n = 14; P = arc((-L / 2, 0, 0), 0, rng.uniform(-.1, .3), L, n, rng.uniform(-.5, .9), rng, .4, 1., floor=None); t = np.linspace(0, 1, n); c = lerp(np.array([.85, .84, .85]), np.array([.42, .36, .32]), rng.random() ** 1.6) * rng.uniform(.8, 1.1); ribbon(g, P, W / 2 * np.maximum(.03, np.sin(np.pi * t ** (.62 if bamboo else .8)) ** .8), np.broadcast_to(c, (n, 3)), .25, rng.uniform(-.2, 1.0), 4, roll=np.linspace(0, rng.normal(0, 1.), n), m=1, cell=15, hmax=W / 2, wave=.1, cup=1.3); v = g.V[0]; v[:, 2] -= v[:, 2].min() - .0005; return g
def twig(rng, L=None):
    g = G(); L = L or rng.uniform(.05, .22); c = lerp(np.array([.125, .098, .070]), np.array([.21, .185, .150]), rng.random()); r = rng.uniform(.0011, .0028) * (L / .12) ** .5
    def go(p, a, L, r, d):
        n = max(5, int(L / .012)); P = arc(p, a, rng.normal(0, .06), L, n, rng.normal(0, .12), rng, .6, floor=r); P[1:-1, :2] += rng.normal(0, .0016, (n - 2, 2)); R = np.linspace(r, r * .55, n) * (1 + .18 * (rng.random(n) < .2)); tube(g, P, R, c * rng.uniform(.8, 1.2, (n, 1)), 6, 0., 2)
        for _ in range(rng.integers(0, 3) if d else 0): t = rng.uniform(.25, .85); go(along(P, t), a + rng.choice([-1, 1]) * rng.uniform(.4, 1.), L * rng.uniform(.2, .45), r * .6, d - 1)
    go(np.array([-L / 2, 0, r]), 0, L, r, 1); return g
def calyx(rng):
    """柿蒂：四瓣干萼加一截果柄"""
    g = G(); c = np.array([.17, .115, .062]) * rng.uniform(.8, 1.2)
    for k in range(4): P = arc((0, 0, .003), k * TAU / 4 + rng.normal(0, .1), rng.uniform(-.1, .5), .0165, 7, rng.uniform(-.9, 1.1), rng, .1, floor=None); ribbon(g, P, np.array([.5, .85, 1, .95, .75, .45, .06]) * .0085, c * rng.uniform(.8, 1.2) * np.linspace(1.25, .75, 7)[:, None], .05, .15, 4, wave=.15)
    V, F = _I[1]; g.add(V * [.0062, .0062, .0032] + [0, 0, .0036], F, np.zeros((len(V), 2)), c * .65, 0., 2); tube(g, arc((0, 0, .005), rng.uniform(0, 6), 1.1, .009, 4, .5, rng, floor=None), .0017, c * .7, 6, 0., 2); return g
def seedshell(rng):
    """瓜子壳：半片，黑白条"""
    g = G(); L = rng.uniform(.0095, .0125); W = L * .46; P = np.c_[np.linspace(-L / 2, L / 2, 8), np.zeros(8), np.sin(np.linspace(0, np.pi, 8)) * .0009]; t = np.linspace(0, 1, 8); hw = W / 2 * np.array([.12, .5, .8, .97, 1, .88, .6, .14]); nx = 8; st = np.array([.30, .05, .34, .06, .36, .05, .33, .06, .28]) * rng.uniform(.8, 1.15); C = (st[None, :, None] * np.array([1., .95, .84])[None, None]) * np.ones((8, 1, 1)); up = rng.random() < .5; ribbon(g, P, hw, C, .1, .75 if up else -.75, nx, cup=2.); v = g.V[0]; v[:, 2] -= v[:, 2].min() - .0003; return g
def paperbit(rng):
    """鞭炮红纸屑：晒褪了色，卷边"""
    g = G(); L = rng.uniform(.004, .014); W = rng.uniform(.0025, .007); c = lerp(np.array([.33, .040, .034]), np.array([.46, .20, .17]), rng.random() ** 1.3); P = arc((-L / 2, 0, 0), 0, rng.uniform(-.1, .6), L, 5, rng.uniform(-1.2, 1.5), rng, .3, floor=None); ribbon(g, P, W / 2 * rng.uniform(.6, 1.15, 5), c * rng.uniform(.85, 1.15, (5, 1)), .3, rng.uniform(-.4, .6), 2, roll=np.linspace(0, rng.normal(0, .8), 5)); v = g.V[0]; v[:, 2] -= v[:, 2].min() - .0004; return g
def butt(rng):
    """烟头：黄过滤嘴、一截白纸、烧黑的头，踩扁了"""
    g = G(); n = 16; L = rng.uniform(.026, .033); P = np.c_[np.linspace(-L / 2, L / 2, n), .0012 * np.sin(np.linspace(0, 3, n) + rng.random() * 3), np.full(n, .0026)]; t = np.linspace(0, 1, n); c = np.where((t < .70)[:, None], np.array([.46, .27, .115]), np.array([.60, .58, .52])); c = np.where((t > .93)[:, None], np.array([.03, .028, .026]), c); c = np.where(((t > .66) & (t < .72))[:, None], np.array([.40, .30, .16]), c) * rng.uniform(.82, 1.1, (n, 1)); tube(g, P, .0037 * np.r_[.2, np.ones(n - 3), .92, .25], c, 12, 0., 0, flat=.62); return g
def feather(rng):
    g = G(); L = rng.uniform(.035, .06); P = arc((-L / 2, 0, .001), 0, .08, L, 16, rng.uniform(-.4, .2), rng, .5, floor=.0006); t = np.linspace(0, 1, 16); w = lerp(np.array([.55, .52, .46]), np.array([.24, .15, .08]), rng.random()); ribbon(g, P, .0065 * np.sin(np.pi * np.clip(t * 1.05, 0, 1) ** .7) ** .6 * (1 + rng.normal(0, .08, 16)) + .0004, w * np.linspace(1.1, .8, 16)[:, None], .35, .25, 6); tube(g, P + [0, 0, .0004], .0004, np.array([.5, .46, .38]), 4); return g
def plate(rng, L, W, H, col, corner=7., rag=.012, chips=2, m=88, edge=.010, top=.0022, dish=.003, angular=0, outline=None, mud=.35):
    """石板、砖、大块水泥：不规则外形、磨圆的棱、掉了角。原点在顶面中心，往下厚 H"""
    a = np.arange(m) * TAU / m; ca, sa = np.cos(a), np.sin(a)
    if outline is not None: P = np.asarray(outline, 'f8'); m = len(P); rag = 0.; chips = 0
    elif angular:
        k = angular; b = np.sort((np.arange(k) + rng.uniform(-.32, .32, k)) * TAU / k); r = rng.uniform(.72, 1.05, k); c = np.c_[np.cos(b) * r, np.sin(b) * r]; P = []
        for i in range(k): n = m // k + (i < m % k); P.append(c[i] + (c[(i + 1) % k] - c[i]) * np.linspace(0, 1, n, endpoint=False)[:, None])
        P = np.concatenate(P) * [L / 2, W / 2]
    else: P = np.c_[np.sign(ca) * np.abs(ca) ** (2 / corner) * L / 2, np.sign(sa) * np.abs(sa) ** (2 / corner) * W / 2]
    q = np.c_[P / max(L, W), np.zeros(m)]; P = P * (1 + (_wob(q, rng, 9, rag * 2.2) + _wob(q, rng, 31, rag)))[:, None]
    for _ in range(chips): t = rng.uniform(0, TAU); d = np.array([math.cos(t), math.sin(t)]); s = P @ d; h = s.max() - rng.uniform(.006, .03) * (L / .3) ** .5; P = P - np.maximum(s - h, 0)[:, None] * d * .9
    R = [0, .2, .4, .58, .74, .86, .94, .985, 1., 1.004, 1.0, .985]; dz = np.array([0, 0, 0, 0, 0, 0, 0, -.12, -.55, -1.3, -3., -6.]) * edge; V = []; 
    for k, (s, z) in enumerate(zip(R, dz)):
        e = P * s if s < .9 else P * (1 - (1 - s) * min(1, .10 / min(L, W) * 1.1)); Q = np.c_[e, np.zeros(m)]; w = _wob(Q / .1, rng_fixed(rng, 1), 3.1, top) + _wob(Q / .1, rng_fixed(rng, 2), 8.5, top * .45); zz = w - dish * (1 - s * s) + z + (_wob(np.c_[P / .02, np.zeros(m)], rng_fixed(rng, 3 + k), 1.3, edge * .55) if k >= 7 else 0); V.append(np.c_[e, np.maximum(zz, -H)])
    V.append(np.c_[P * .97, np.full(m, -H)]); V = np.concatenate(V); n = len(R) + 1; F = np.array([(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)]); c = np.asarray(col) * (1 + _wob(V / .05, rng, 2.2, .28) + _wob(V / .05, rng, 7, .2))[:, None]; rim = np.repeat(np.r_[np.zeros(6), .25, .5, .45, .6, .85, 1., 1.], m); dirt = np.clip(rim * (.6 + _wob(V / .05, rng, 4, .8)) + mud * ss(.5 - mud, .9, _wob(V / .05, rng, 1.7, 1.)), 0, 1); c = lerp(c, np.array([.150, .124, .088]) * np.ones(3), dirt * .85); g = G(); g.add(V, F[:, ::-1], np.c_[V[:, 0], V[:, 1]], c, dirt, 0); return g
_RF = {}
def rng_fixed(rng, k): s = _RF.setdefault(id(rng), int(rng.integers(1 << 30))); return np.random.default_rng(s + k)
def splat(rng):
    """摔烂的熟柿子：塌下去的果皮、溅开的果肉、歪在一边的柿蒂、两粒籽"""
    g = G(); m = 72; a = np.arange(m) * TAU / m; ph = rng.uniform(0, 6, 6)
    def blob(R, rag, H, rings, col, col2, off=(0, 0), z0=0., seed=0, prof=None):
        r = R * (1 + rag * (np.sin(a * 2 + ph[0] + seed) * .5 + np.sin(a * 3 + ph[1]) * .6 + np.sin(a * 5 + ph[2]) * .5 + np.sin(a * 9 + ph[3]) * .30 + np.sin(a * 17 + ph[4]) * .16)); V = []; C = []
        for s in np.linspace(0, 1, rings): q = np.c_[r * np.cos(a) * s + off[0], r * np.sin(a) * s + off[1]]; w = np.sin(q[:, 0] * 260 + ph[5]) * np.sin(q[:, 1] * 230 + ph[1]); z = z0 + H * (prof(s) if prof else (1 - s ** 3)) * (1 + .22 * w); V.append(np.c_[q, z]); C.append(lerp(np.asarray(col), np.asarray(col2), np.clip(s ** 2 * .8 + .35 * w * s, 0, 1)))
        F = np.array([(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(rings - 1) for j in range(m)]); g.add(np.concatenate(V), F, np.zeros((m * rings, 2)), np.concatenate(C), .25, 3)
    blob(.056, .34, .0045, 9, (.42, .125, .012), (.20, .060, .014)); blob(.030, .20, .0125, 12, (.50, .165, .014), (.38, .085, .010), (.006, -.004), .002, 1.3, lambda s: (1 - s ** 2.6) * (.62 + .38 * math.sin(s * 5 + .8)))
    for _ in range(9): t = rng.uniform(0, TAU); d = rng.uniform(.055, .095); P = np.c_[np.linspace(d, d + rng.uniform(.004, .016), 4) * math.cos(t), np.linspace(d, d + .012, 4) * math.sin(t), np.full(4, .0012)]; ribbon(g, P, np.array([.4, 1, .8, .2]) * rng.uniform(.0015, .0042), np.array([.40, .115, .012]) * rng.uniform(.6, 1.1), .2, -.3, 2, m=3)
    g.put(calyx(rng), (.012, .004, .0125), R3(.35, -.25, 1.)); V, F = _I[1]
    for q in ((-.018, .013), (.027, .021)): g.add(V * [.0085, .0045, .0024] @ R3(.2, .1, rng.uniform(0, 3)).T + [*q, .0065], F, np.zeros((len(V), 2)), np.array([.085, .042, .020]), 0., 3)
    return g

def leafbit(rng):
    """碎叶片：从枯柿叶上撕下来的一块"""
    g = G(); k = rng.integers(6, 11); a = np.sort(rng.uniform(0, TAU, k)); r = rng.uniform(.45, 1., k); P = np.c_[np.cos(a) * r, np.sin(a) * r * rng.uniform(.5, .95)]; cu = rng.uniform(-.25, .35); ph = rng.uniform(0, 6); V = [np.zeros((1, 2)), P * .55, P]; V = np.concatenate(V); z = cu * (V ** 2).sum(1) * .30 + .06 * np.sin(V[:, 0] * 4 + ph); V = np.c_[V, z - z.min() + .02]; F = [(0, 1 + i, 1 + (i + 1) % k, -1) for i in range(k)] + [(1 + i, 1 + k + i, 1 + k + (i + 1) % k, 1 + (i + 1) % k) for i in range(k)]; cell = int(rng.choice([14, 14, 14, 13, 15])); c0 = rng.uniform(.30, .70, 2); t = rng.uniform(0, TAU); ct, st = math.cos(t), math.sin(t); U = c0 + V[:, :2] @ np.array([[ct, -st], [st, ct]]) * .19; U = (U + [cell % 4, cell // 4]) / 4; c = lerp(np.array([1.0, .95, .95]), np.array([.42, .42, .48]), rng.random()) * rng.uniform(.6, 1.1); g.add(V, np.array(F), U, c, .12, 1); return g
def crumb(rng):
    """渣：碎叶末、草梗、树皮屑，两三毫米"""
    g = G(); c = [np.array([.110, .068, .040]), np.array([.185, .130, .078]), np.array([.055, .038, .027]), np.array([.300, .235, .140]), np.array([.150, .118, .088])][rng.integers(5)] * rng.uniform(.75, 1.2); L, W = 1., rng.uniform(.14, .75); P = np.c_[np.linspace(-L, L, 4), rng.normal(0, .10, 4), .10 + rng.uniform(-.06, .14, 4)]; ribbon(g, P, W * np.array([.35, 1., .85, .25]) * rng.uniform(.8, 1.2, 4), c * rng.uniform(.85, 1.15, (4, 1)), .08, rng.uniform(-.4, .5), 1, m=0); return g
