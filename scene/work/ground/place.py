"""撒点：每个种类 位置/转角/大小/选哪株 → scene/tex/ground/place.npz。只看遮罩和噪声，种子固定。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, time; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0); os.environ.setdefault('GSCAN', '/dev/null')
from surf import *; import layout as Y0
D = ROOT_DIR + '/scene/tex/ground/'; Z = np.load(D + 'geo.npz'); HT = Z['height']; MK = {k: Z[k] for k in Z.files if k.startswith('m_')}; NP = {}
for k in np.load(D + 'protos.npz').files: a, b, _ = k.split('/'); NP[a] = max(NP.get(a, 0), int(b) + 1)
def bl(a, u, v): h, w = a.shape; u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001); i = u.astype(int); j = v.astype(int); fu, fv = u - i, v - j; return a[j, i] * (1 - fu) * (1 - fv) + a[j, i + 1] * fu * (1 - fv) + a[j + 1, i] * (1 - fu) * fv + a[j + 1, i + 1] * fu * fv
def hz(x, y): return bl(HT, (np.asarray(x) + 6.6) / .01, (np.asarray(y) + 9.7) / .01)
def mk(k, x, y): return bl(MK['m_' + k].astype('f4'), (np.asarray(x) + 6.6975) / .02, (-.6025 - np.asarray(y)) / .02)
def fb(x, y, f, o=4, k=0): return fbm(Reg.pts(x, y, .004), f, o, k)[0]
P = {}
def add(nm, x, y, sc, rg, dz=0., tilt=.10, yaw=None, pick=None, flip=False):
    n = len(x); 
    if not n: return
    e = .02; gx = (hz(x + e, y) - hz(x - e, y)) / (2 * e); gy = (hz(x, y + e) - hz(x, y - e)) / (2 * e); gx, gy = np.clip(gx, -.5, .5), np.clip(gy, -.5, .5); yw = rg.uniform(0, 2 * np.pi, n) if yaw is None else np.broadcast_to(yaw, (n,)); c, s = np.cos(yw), np.sin(yw)
    a, b = np.arctan(gx * c + gy * s), np.arctan(-gx * s + gy * c)       # 顺着坡躺
    r = np.stack([b + rg.normal(0, tilt, n), -a + rg.normal(0, tilt, n), yw], -1); p = np.stack([x, y, hz(x, y) + dz], -1); pk = rg.integers(0, NP[nm], n) if pick is None else np.broadcast_to(pick, (n,)); P.setdefault(nm, []).append((p.astype('f4'), r.astype('f4'), np.broadcast_to(sc, (n,)).astype('f4'), pk.astype('i4')))
CW = (-1.75, 2.35, -6.35, -4.3)                 # 特写窗口
def cand(rg, n, x0, x1, y0, y1): return rg.uniform(x0, x1, n), rg.uniform(y0, y1, n)
def soil(x, y, m=.0): return y < Y0.y_edge(x) - m
def garden(x, y): return mk('gard', x, y) > .25
def field(x, y):
    de, dp, tr = mk('de', x, y), mk('path', x, y), mk('tread', x, y); return de, dp, tr
inw = lambda x, y: (x > CW[0]) & (x < CW[1]) & (y > CW[2])
STONE = lambda x, y, m=0.: np.any([np.hypot(((x - sx) * np.cos(a) + (y - sy) * np.sin(a)) / (L / 2 + m), (-(x - sx) * np.sin(a) + (y - sy) * np.cos(a)) / (W / 2 + m)) < 1.05 for sx, sy, a, L, W, _ in Y0.STEPS], 0)
def m2e(M):
    """旋转矩阵 → Blender XYZ 欧拉角"""
    sy = np.hypot(M[:, 0, 0], M[:, 1, 0]); return np.stack([np.arctan2(M[:, 2, 1], M[:, 2, 2]), np.arctan2(-M[:, 2, 0], sy), np.arctan2(M[:, 1, 0], M[:, 0, 0])], -1)
def Rz(a): c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)
def Ry(a): c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
def raw(nm, p, r, s, k): n = len(p); P.setdefault(nm, []).append((np.asarray(p, 'f4'), np.asarray(r, 'f4'), np.broadcast_to(s, (n,)).astype('f4'), np.broadcast_to(k, (n,)).astype('i4')))
def plants_big(rg):
    """菜地、豇豆架、墙边的花草藤"""
    X0, X1 = Y0.BX
    for b, (yc, hw, kd) in enumerate(Y0.BEDS):
        x1 = X1 - .25 * max(0, b - 1); rows = {'scallion': (-.085, .085), 'garlic': (-.15, .0, .15), 'pakchoi': (-.21, .0, .20)}[kd]; st = {'scallion': .105, 'garlic': .088, 'pakchoi': .205}[kd]; xs, ys = [], []
        for r in rows: x = np.arange(X0 + .10 + rg.uniform(0, st), x1 - .08, st); xs.append(x + rg.normal(0, st * .14, len(x))); ys.append(yc + r + .035 * np.sin(x * 1.7 + b) + rg.normal(0, .014, len(x)))
        x, y = np.concatenate(xs), np.concatenate(ys); k = rg.random(len(x)) > {'scallion': .06, 'garlic': .05, 'pakchoi': .10 if b == 2 else .22}[kd]; x, y = x[k], y[k]; s = rg.uniform(.82, 1.15, len(x)) * ({2: 1.0, 3: .74}.get(b, 1.)) * (1 + .15 * fb(x, y, 1.2, 3, 500)); add(kd, x, y, s, rg, -.004, .09)
        n = int((x1 - X0) * 26); x = rg.uniform(X0, x1, n); y = yc + rg.uniform(-hw - .1, hw + .1, n); add('sprout', x, y, rg.uniform(1., 2.2, n), rg, 0.); k = rg.random(n) < .22; add('digitaria', x[k], y[k], rg.uniform(.35, .7, k.sum()), rg, -.002); k = rg.random(n) < .35; add('straw', x[k], y[k], rg.uniform(.7, 1.3, k.sum()), rg, .001)
    E = np.load(D + 'extra.npz'); tx = Y0.TRELLIS[0]; ty = (Y0.TRELLIS[1] + Y0.TRELLIS[2]) / 2; zb = float(np.mean(hz(np.array([tx, tx, tx]), np.array([ty - .8, ty, ty + .8])))); l = E['trellis_leaf']; n = len(l); raw('trellis', [[tx, ty, zb]], [[0, 0, 0]], 1., 0)
    old = np.clip(1.05 - 1.15 * l[:, 5] + rg.normal(0, .28, n), 0, 1); ks = np.array([0, 1, 8, 2, 3, 9, 4, 5, 6, 7]); raw('trifol', l[:, :3] + [tx, ty, zb], np.stack([rg.normal(0, .35, n), -l[:, 4], l[:, 3]], -1), rg.uniform(.75, 1.15, n), ks[np.clip((old ** 1.4 * 9.99).astype(int), 0, 9)]); p = E['trellis_pod']; raw('pod', p[:, :3] + [tx, ty, zb], np.stack([rg.normal(0, .05, len(p)), rg.normal(0, .05, len(p)), p[:, 3]], -1), rg.uniform(.8, 1.1, len(p)), rg.integers(0, NP['pod'], len(p)))
    # 砖头压边：一块块歪着，半埋
    for a, b in (((-5.15, -5.40), (-2.62, -5.47)), ((-2.40, -5.52), (-2.52, -8.15))):
        a, b = np.array(a), np.array(b); L = np.hypot(*(b - a)); s = 0.; yw = np.arctan2(*(b - a)[::-1])
        while s < L - .2:
            q = a + (b - a) * (s + .12) / L + rg.normal(0, .014, 2); k = int(rg.choice(7, p=[.24, .2, .18, .12, .08, .1, .08])); s += (.235 if k < 5 else .13) + rg.exponential(.02) + (.20 if rg.random() < .09 else 0); raw('brick', [[q[0], q[1], float(hz(q[:1], q[1:])[0]) + rg.uniform(.012, .034)]], [[rg.normal(0, .07), rg.normal(0, .05), yw + rg.normal(0, .08)]], 1., k)
    # 东墙上的丝瓜藤
    l = E['wall_leaf']; n = len(l); wx, wy = 6.375, -2.65; raw('wallvine', [[wx, wy, 0.]], [[0, 0, 0]], 1., 0); M = Rz(rg.normal(0, .55, n)) @ Ry(-rg.uniform(.55, 1.35, n)) @ Rz(np.pi + rg.normal(0, .8, n)); raw('luffaleaf', l[:, :3] + [wx - .015, wy, 0], m2e(M), rg.uniform(.75, 1.2, n), rg.integers(0, NP['luffaleaf'], n))
    for i, (fx, fy, fz, _) in enumerate(E['wall_fruit']): raw('luffa', [[wx + fx, wy + fy, fz]], [[rg.normal(0, .05), rg.normal(0, .05), i * 1.7]], 1., i)
    m = 7; j = rg.integers(0, n, m); raw('luffaflower', l[j, :3] + np.array([wx - .10, wy, .03]), np.stack([rg.normal(0, .3, m), -rg.uniform(.6, 1.2, m), np.pi + rg.normal(0, .5, m)], -1), 1.1, rg.integers(0, 2, m))
    # 花：水泥地东南角外一丛鸡冠花和凤仙花，西墙根几棵凤仙，南墙一棵月季
    f = lambda nm, L, s0, s1: add(nm, np.array([a for a, _ in L]), np.array([b for _, b in L]), rg.uniform(s0, s1, len(L)), rg, -.004, .05)
    [add('cockscomb', np.array([a]), np.array([b]), s, rg, -.004, .06, pick=k) for k, (a, b, s) in enumerate([(3.70, -4.99, 1.), (4.16, -5.13, .95), (3.93, -5.30, 1.), (3.80, -4.90, .9)])]; f('balsam', [(3.38, -5.10), (4.52, -5.22), (4.05, -5.34), (-6.14, -4.98), (-5.93, -5.12), (-6.18, -5.28), (6.12, -8.7)], .85, 1.15); f('rose', [(5.35, -9.15), (-3.1, -9.32)], .9, 1.1)
    for w, n in ((0, 46), (1, 30), (2, 46)):        # 墙根的蕨
        t = rg.uniform(0, 1, n * 3); x = {0: 6.27, 1: -6.27}.get(w, 0) + (rg.normal(0, .05, n * 3) if w < 2 else rg.uniform(-6.2, 6.2, n * 3)); y = rg.uniform(-9.3, -4.75, n * 3) if w < 2 else -9.4 + np.abs(rg.normal(0, .06, n * 3)); q = fb(x, y, .8, 3, 520 + w); k = (q + rg.normal(0, .25, n * 3) > .15) & ~((w == 2) & (x < -4.1) & (x > -5.8)) & ~((w == 1) & (y < -5.4) & (y > -8.5) & (rg.random(n * 3) < .5)); add('fern', x[k][:n], y[k][:n], rg.uniform(.7, 1.25, min(n, k.sum())), rg, -.003, .12)
def crack_w(x, y, w):
    """裂缝在这一点实际画出来有多宽（和 compose 里同一条式子）"""
    r = Reg.pts(x, y, .0009); return np.maximum(np.minimum(w, .0065) * np.exp(np.clip(.60 * fbm(r, 31., 3, 55)[0] + .95 * fbm(r, 5.5, 2, 56)[0], -2.6, .55)) - .00045, 0) * 1.12
def new_cracks(rl):
    for pl, w in Y0.CRACKS[Y0.N_OLD:]:
        cw = crack_w(pl[:, 0], pl[:, 1], w); ok = np.where(cw > .0018)[0]
        if len(ok) < 6: continue
        i = rl.choice(ok, 5); add('turf', pl[i, 0], pl[i, 1], rl.uniform(.30, .55, 5), rl, -.004); i = rl.choice(ok, 26); add('crumb', pl[i, 0] + rl.normal(0, .002, 26), pl[i, 1] + rl.normal(0, .002, 26), rl.uniform(.0011, .003, 26), rl, -.001, .4); i = rl.choice(ok, 12); add('clod', pl[i, 0], pl[i, 1], rl.uniform(.0014, .0032, 12), rl, -.0012, .5)
SACKS = ((5.44, -7.50, .33), (6.00, -8.05, .32), (5.52, -8.08, .31))          # yard 的三只蛇皮袋：圆心、半径（总控给的，袋子不再动）
def e2m(r): c, s = np.cos(r), np.sin(r); o, z = np.ones(len(r)), np.zeros(len(r)); X = np.stack([np.stack([o, z, z], -1), np.stack([z, c[:, 0], -s[:, 0]], -1), np.stack([z, s[:, 0], c[:, 0]], -1)], -2); return Rz(r[:, 2]) @ Ry(r[:, 1]) @ X
def tidy():
    """最后收拾：水泥面上的草只留长在看得见的缝里的；三只袋子底下的草清掉，袋脚边留下的往外压倒。不用随机数，别的东西一株不动"""
    CP = np.concatenate([p for p, _ in Y0.CRACKS]); CW_ = np.concatenate([crack_w(p[:, 0], p[:, 1], w) for p, w in Y0.CRACKS]); JP = np.concatenate([p for p, _ in Y0.JOINTS])
    near = lambda x, y, Q: np.sqrt(((x[:, None] - Q[None, :, 0]) ** 2 + (y[:, None] - Q[None, :, 1]) ** 2)); grass = dict.fromkeys('foxtail digitaria eleusine fern plantago fleabane dandelion turf turfdry straw oxalis pennywort spurge sprout runner bamboo dryleaf'.split(), 0.); cut = {}
    for nm in list(P):
        if nm not in grass: continue
        p, r, s, k = [np.concatenate([a[j] for a in P[nm]]) for j in range(4)]; x, y = p[:, 0].astype('f8'), p[:, 1].astype('f8'); keep = np.ones(len(x), bool); i = np.where(y > Y0.y_edge(x) + .010)[0]
        if nm not in ('runner', 'straw', 'bamboo', 'dryleaf') and len(i): d = near(x[i], y[i], CP); j = d.argmin(1); keep[i] = ((d.min(1) < .007) & (CW_[j] > .0014)) | (near(x[i], y[i], JP).min(1) < .009)
        if nm == 'digitaria': keep[i] = False                       # 马唐的秆细得看不见，叶子像凭空立着的 V
        if nm == 'eleusine': keep[i] &= np.isin(k[i], (0, 3, 6))    # 只留没抽穗的
        if nm == 'runner': keep &= ~((x > -1.2) & (x < 1.9))        # 低头镜头里不要匍匐茎爬上水泥面
        for cx, cy, R0 in SACKS:
            d = np.hypot(x - cx, y - cy); keep &= d > R0 + grass[nm]; ring = np.where((d > R0) & (d < R0 + .11) & keep)[0]
            if nm in ('turf', 'turfdry') and len(ring):             # 袋脚压着的：往外倒四十来度
                a = np.arctan2(y[ring] - cy, x[ring] - cx); t = np.radians(28 + 26 * np.mod(x[ring] * 977., 1.)); r[ring] = m2e(Rz(a) @ Ry(t) @ Rz(-a) @ e2m(r[ring].astype('f8'))).astype('f4')
        if nm == 'foxtail':          # 院子组点名的三株：站在粮袋前面，秆细得看不见，只剩穗子像浮在袋子上
            for fx, fy in ((5.29, -7.08), (4.63, -7.04), (4.60, -6.97)): keep &= np.hypot(x - fx, y - fy) > .02
        if (~keep).any(): cut[nm] = int((~keep).sum())
        P[nm] = [(p[keep], r[keep], s[keep], k[keep])]
    SK = []                      # 圆外的高草也可能斜着扎进袋子：拿袋子的真实外形逐株算，有叶子进到肚子里的整株去掉
    for i, a in enumerate((1.35, 1.85, 1.05)):
        f = D + f'../yard/cloth_sack{i}.npz'
        if not os.path.exists(f): continue
        v = np.load(f)['mean'].astype('f8'); cx, cy, _ = SACKS[i]; c, sn = np.cos(a), np.sin(a); X, Y, Z_ = v[:, 0] * c - v[:, 1] * sn, v[:, 0] * sn + v[:, 1] * c, v[:, 2]; T = np.zeros((40, 48)); zi = np.clip((Z_ / .02).astype(int), 0, 39); ai = ((np.arctan2(Y, X) + np.pi) / (2 * np.pi) * 48).astype(int) % 48; np.maximum.at(T, (zi, ai), np.hypot(X, Y)); T = np.maximum(T, np.maximum(np.roll(T, 1, 1), np.roll(T, -1, 1)) * .97); SK.append((cx, cy, T, Z_.max()))
    PR = np.load(D + 'protos.npz'); VV = {}
    for nm in list(P):
        if nm not in grass and nm not in ('balsam', 'rose', 'cockscomb'): continue
        p, r, s, k = P[nm][0] if len(P[nm]) == 1 else [np.concatenate([a[j] for a in P[nm]]) for j in range(4)]; keep = np.ones(len(p), bool)
        for cx, cy, T, zt in SK:
            for i in np.where(np.hypot(p[:, 0] - cx, p[:, 1] - cy) < .85)[0]:
                if (nm, k[i]) not in VV: VV[nm, k[i]] = PR[f'{nm}/{k[i]}/v'].astype('f8')
                w = VV[nm, k[i]] @ e2m(r[i:i + 1].astype('f8'))[0].T * s[i] + p[i]; dx, dy = w[:, 0] - cx, w[:, 1] - cy; d = np.hypot(dx, dy); q = (w[:, 2] > .0) & (w[:, 2] < zt) & (d < .5)
                if q.any() and (d[q] < T[np.clip((w[q, 2] / .02).astype(int), 0, 39), ((np.arctan2(dy[q], dx[q]) + np.pi) / (2 * np.pi) * 48).astype(int) % 48] + .012).any(): keep[i] = False
        if (~keep).any(): cut[nm + '(扎进袋子)'] = int((~keep).sum()); P[nm] = [(p[keep], r[keep], s[keep], k[keep])]
    print('收拾掉', cut)
def main():
    rg = np.random.default_rng(12)
    # ------------------------------------------------ 特写窗口：矮、稀、踩过
    A = (CW[1] - CW[0]) * (CW[3] - CW[2])
    x, y = cand(rg, int(A * 620), *CW); de, dp, tr = field(x, y); t = fb(x, y, 1.15, 4, 401) + .45 * fb(x, y, 4.2, 3, 402) + .55 * ss(.12, .62, dp) - 1.05 * tr + .28 * ss(-.22, -.02, de) - .10; k = soil(x, y) & (rg.random(len(x)) < ss(.02, .62, t)) & ~STONE(x, y); x, y, t = x[k], y[k], t[k]; dry = rg.random(len(x)) < .20 + .25 * ss(.3, -.2, fb(x, y, 1.6, 3, 403)); s = rg.uniform(.55, 1.05, len(x)) * (.7 + .35 * ss(.1, .8, t)); add('turf', x[~dry], y[~dry], s[~dry], rg, -.001); add('turfdry', x[dry], y[dry], s[dry], rg, -.001)
    x, y = cand(rg, int(A * 95), *CW); de, dp, tr = field(x, y); k = soil(x, y) & (rg.random(len(x)) < .16 + .50 * ss(-.1, .7, fb(x, y, 1.4, 4, 404)) * (1 - .6 * tr)) & ~STONE(x, y); add('straw', x[k], y[k], rg.uniform(.6, 1.15, k.sum()), rg, .001)
    def weeds(nm, dens, fk, lo, hi, s0, s1, path=.8, edge=0., dz=-.002, f=1.3, win=True, gap=0.):
        x, y = cand(rg, int(A * dens * 3), *CW); de, dp, tr = field(x, y); q = fb(x, y, f, 3, fk) + .3 * fb(x, y, 5., 2, fk + 50) - path * tr + edge * ss(-.25, -.02, de); k = soil(x, y, gap) & (rg.random(len(x)) < ss(lo, hi, q) / 3 * 1.6) & ~STONE(x, y); add(nm, x[k], y[k], rg.uniform(s0, s1, k.sum()), rg, dz, .08)
    weeds('eleusine', 9., 410, -.15, .7, .45, .95, .55); weeds('digitaria', 9., 411, -.1, .7, .5, 1., .8, .15); weeds('plantago', 3.2, 412, .1, .8, .5, 1.0, .35); weeds('oxalis', 7., 413, .15, .8, .6, 1.05, .7, .35); weeds('spurge', 5., 414, .0, .8, .6, 1.1, -.15, .1); weeds('pennywort', 9., 415, .3, .9, .7, 1.1, .8, .55, f=.9)
    weeds('dandelion', 1.4, 416, .1, .8, .5, .85, .5); weeds('fleabane', 2.0, 417, .1, .8, .5, 1., .6); weeds('sprout', 95., 418, -.5, .6, .6, 1.5, -.1); weeds('foxtail', 1.2, 419, .35, .9, .6, .85, 1.4)
    # ------------------------------------------------ 特写窗口：碎东西
    x, y = cand(rg, int(A * 620), *CW); de, dp, tr = field(x, y); gv = .10 + .9 * ss(.0, .9, fb(x, y, 1.9, 4, 33) + .35 * tr + .45 * ss(-.18, 0, de)); k = (rg.random(len(x)) < gv * .62) & (de < .015) & ~STONE(x, y); x, y = x[k], y[k]; s = np.minimum(.0016 * (1 - rg.random(len(x))) ** -.56, .0125); add('pebble', x, y, s, rg, s * -.22, .45)
    x, y = cand(rg, int(A * 900), *CW); de, dp, tr = field(x, y); k = (rg.random(len(x)) < (.18 + .5 * ss(-.2, .7, fb(x, y, 2.3, 3, 430))) * (1 - .82 * tr)) & (de < -.002) & ~STONE(x, y); x, y = x[k], y[k]; s = np.minimum(.0019 * (1 - rg.random(len(x))) ** -.50, .0095); add('clod', x, y, s, rg, s * -.22, .6)
    x, y = cand(rg, 1500, CW[0], CW[1], -4.95, -4.3); de = mk('de', x, y); k = (rg.random(len(x)) < .34 * np.exp(-np.abs(de + .03) / .055) * np.where(de > 0, .25, 1.) * ss(-.5, .6, fb(x, y, 2.2, 3, 431) + .2)) ; x, y = x[k], y[k]; s = np.minimum(.0035 * (1 - rg.random(len(x))) ** -.75, .038); add('rubble', x, y, s, rg, s * -.12, .35)
    ex = rg.uniform(CW[0], CW[1], 2600); q = ss(-.45, .35, fb(ex, ex * 0 + 1., 2.6, 3, 432)); ex = ex[rg.random(len(ex)) < q]; ey = Y0.y_edge(ex) - rg.exponential(.012, len(ex)) + .007; kd = rg.random(len(ex)); s = np.minimum(.0018 * (1 - rg.random(len(ex))) ** -.55, .013)
    for nm, a, b in (('clod', 0, .55), ('pebble', .55, .80), ('rubble', .80, .92), ('brickbit', .92, .94), ('straw', .94, 1.)): m = (kd >= a) & (kd < b); add(nm, ex[m], ey[m], s[m] if nm != 'straw' else rg.uniform(.4, .8, m.sum()), rg, -s[m] * .25 if nm != 'straw' else .001, .5 if nm != 'straw' else .15)
    ex = rg.uniform(CW[0], CW[1], 420); q = ss(-.1, .6, fb(ex, ex * 0 + 2., 2.2, 3, 433)); ex = ex[rg.random(len(ex)) < q * .7]; ey = Y0.y_edge(ex) - np.abs(rg.normal(0, .012, len(ex))) + .003; d = rg.random(len(ex)) < .4; add('turf', ex[~d], ey[~d], rg.uniform(.45, .9, (~d).sum()), rg, -.002); add('turfdry', ex[d], ey[d], rg.uniform(.45, .9, d.sum()), rg, -.002)
    big = [(-.44, -4.60, .052, 1), (-.30, -4.565, .036, 3), (-.245, -4.625, .024, 2), (.80, -4.545, .060, 0), (.93, -4.495, .043, 4), (1.06, -4.575, .031, 5), (.70, -4.62, .021, 6), (1.17, -4.63, .026, 7), (-1.08, -4.72, .030, 8), (.57, -4.70, .018, 2), (1.55, -4.69, .034, 4)]
    for a, b, s, i in big: add('rubble', np.array([a]), np.array([b]), s, rg, -s * .22, .22, pick=i)
    for nm, n, sd in (('tile', 26, 440), ('brickbit', 22, 441)): x, y = cand(rg, n * 3, *CW); de, dp, tr = field(x, y); k = (de < 0) & (rg.random(len(x)) < .5) & ~STONE(x, y); m = k.sum(); add(nm, x[k], y[k], rg.uniform(.6, 1.2, m) if nm == 'tile' else np.minimum(.005 * (1 - rg.random(m)) ** -.5, .022), rg, -.003, .3)
    for i, (sx, sy, a, L, W, kd) in enumerate(Y0.STEPS): c, sn = np.cos(a), np.sin(a); u = np.linspace(-.5, .5, 7); uu, vv = np.meshgrid(u * L, u * W); zz = hz((sx + uu * c - vv * sn).ravel(), (sy + uu * sn + vv * c).ravel()); P.setdefault('step', []).append((np.array([[sx, sy, np.quantile(zz, .5) + (.0185 if 'slab' in kd else .0175)]], 'f4'), np.array([[rg.choice([-1, 1]) * rg.uniform(.012, .030), rg.choice([-1, 1]) * rg.uniform(.010, .024), 0.]], 'f4'), np.ones(1, 'f4'), np.array([i], 'i4')))
    for i, (x0, y0, yw, dz, tx, ty) in enumerate([(.93, -4.515, .5, .006, -.09, -.05), (-.345, -4.555, 2.3, .004, -.08, .07), (.69, -4.60, 1.2, .001, -.12, .05), (1.62, -4.71, .2, .001, -.05, .07), (-1.02, -4.735, 2.9, .002, -.10, .06), (1.13, -4.60, 4., .000, -.08, .10)]): P.setdefault('chunk', []).append((np.array([[x0, y0, float(hz(np.array([x0]), np.array([y0]))[0]) + dz]], 'f4'), np.array([[tx, ty, yw]], 'f4'), np.ones(1, 'f4'), np.array([i], 'i4')))
    # 柿子落叶：大半是褐的、灰的、半烂的，三五片聚在断口和草根边，贴着地；亮橙的只留两片。镜头里的逐片贴地（mod 里做），这里给 x y 转角 大小 颜色号 第几层 埋多深 卷多少
    LF = []; rl = np.random.default_rng(505)
    for cx, cy, n, sp in ((.90, -4.555, 7, .060), (-.38, -4.640, 5, .050), (-.76, -5.10, 5, .065), (1.42, -5.20, 4, .075), (-1.25, -4.74, 4, .05)):
        for k in range(n): LF.append((cx + rl.normal(0, sp), cy + rl.normal(0, sp * .75), rl.uniform(0, 6.28), rl.uniform(.40, .78), rl.uniform(0, .95), k, rl.uniform(0, 1) ** 1.2, rl.uniform(.45, 1.)))
    for x, y, t, w in ((.57, -5.26, .30, .8), (-.26, -5.42, .62, .9), (1.14, -4.29, .15, .0), (.10, -5.84, .7, .7)): LF.append((x, y, rl.uniform(0, 6.28), rl.uniform(.45, .72), t, 0, w, rl.uniform(.4, .9)))
    LF += [(.955, -4.50, 2.5, .72, 2.2, 7, .15, .55), (-.60, -5.16, .7, .66, 2.7, 5, .2, .6)]          # 两片还亮着的
    P['_leaves'] = np.array(LF, 'f4')
    x, y = cand(rg, 1000, -6.3, 6.3, -9.4, -1.1); dt = np.hypot(x - 1.7, y + 6.3); cl = ss(-.1, .7, fb(x, y, 1.6, 3, 505)); k = (rg.random(1000) < (.85 * np.exp(-(dt / 2.1) ** 2) + .05) * (.25 + 1.3 * cl)) & ~(inw(x, y) & (y > -6.05)) & ~garden(x, y) & ((y < -4.7) | (rg.random(1000) < .40)); m = k.sum(); pk = np.where(rg.random(m) < .13, rg.integers(10, 12, m), rg.integers(0, 10, m)); add('kaki', x[k], y[k], rg.uniform(.65, 1.05, m), rg, -.001 + .004 * rg.random(m) * (y[k] < -4.7), .07, pick=pk)
    # 碎叶片和渣：断口、裂缝、草根、石板边上最多
    x, y = cand(rg, int(A * 1500), CW[0], CW[1], CW[2], -3.9); de, dp, tr = field(x, y); near = np.exp(-np.abs(de + .025) / .05) + .55 * ss(.0, .8, fb(x, y, 2.1, 4, 506)) * (de < 0) * (1 - .55 * tr) + .05; u = rg.random(len(x)); k = (u < near * .30) & ~STONE(x, y, -.02); add('crumb', x[k], y[k], np.minimum(.0011 * (1 - rg.random(k.sum())) ** -.42, .0055), rg, .0004, .25); k = (u > .30) & (u < .30 + near * .055) & ~STONE(x, y, -.02); add('leafbit', x[k], y[k], np.minimum(.0050 * (1 - rg.random(k.sum())) ** -.45, .021), rg, .0002, .12)
    for L, dn in ((Y0.JOINTS, 60), (Y0.CRACKS[:Y0.N_OLD], 40)):
        for pl, w in L: ln = np.hypot(*np.diff(pl, axis=0).T).sum(); n = int(ln * dn); i = rg.integers(0, len(pl), n); q = np.clip(w[i] / .004, .1, 1.5); k = rg.random(n) < ss(.5, 1.4, q) * .45; m = k.sum(); s = np.minimum(.0014 * (1 - rg.random(m)) ** -.5, .0052); z = rg.random(m) < .6; xx, yy = pl[i, 0][k] + rg.normal(0, .0028, m), pl[i, 1][k] + rg.normal(0, .0028, m); add('clod', xx[z], yy[z], s[z], rg, -s[z] * .5, .5); add('pebble', xx[~z], yy[~z], s[~z], rg, -s[~z] * .5, .5); k = rg.random(n) < q * .6; m = k.sum(); add('crumb', pl[i, 0][k] + rg.normal(0, .004, m), pl[i, 1][k] + rg.normal(0, .004, m), np.minimum(.0011 * (1 - rg.random(m)) ** -.42, .005), rg, -.001, .4)
    def lit(nm, n, w, s0, s1, dz=.001, tilt=.1, on=.3): x, y = cand(rg, n, *w); sl = ~soil(x, y); k = (~sl | (rg.random(n) < on)) & ~STONE(x, y) & ~garden(x, y); add(nm, x[k], y[k], rg.uniform(s0, s1, k.sum()), rg, dz + .004 * rg.random(k.sum()) * ~sl[k], tilt)
    lit('bamboo', 62, (CW[0], CW[1], CW[2], -3.6), .7, 1.05); lit('dryleaf', 70, (CW[0], CW[1], CW[2], -3.8), .4, 1.); lit('twig', 40, (CW[0], CW[1], CW[2], -4.1), .5, 1.1, on=.15); lit('calyx', 12, (CW[0], CW[1], CW[2], -4.2), .85, 1.1); lit('bamboo', 260, (-6.3, 6.3, -9.4, -1.2), .8, 1.1, on=.25); lit('twig', 150, (-6.3, 6.3, -9.4, -4.4), .8, 1.7); lit('dryleaf', 260, (-6.3, 6.3, -9.4, -1.2), .8, 1.3, on=.3)
    # 瓜子壳成堆、红纸屑沿缝、烟头
    for cx, cy, n, r in ((-.62, -4.27, 26, .16), (1.18, -4.78, 11, .12), (.30, -3.1, 14, .25)): x = cx + rg.normal(0, r, n); y = cy + rg.normal(0, r * .7, n); add('shell', x, y, rg.uniform(.85, 1.1, n), rg, .0004, .12)
    for cx, cy, n, r in ((.9, -4.52, 16, .17), (-.95, -4.62, 12, .2), (2.6, -4.2, 26, .5), (.0, -3.9, 8, .6), (-3., -3.9, 22, .7)): x = cx + rg.normal(0, r, n); y = np.minimum(cy + rg.normal(0, r * .5, n), -1.3); add('paper', x, y, rg.uniform(.7, 1.15, n), rg, .0006, .2)
    add('butt', np.array([-.235, 1.33, 2.7]), np.array([-4.375, -5.05, -3.4]), np.array([1., 1., 1.]), rg, .0002, .04, yaw=np.array([.7, 2.5, 1.]), pick=np.array([0, 1, 2])); add('feather', np.array([.55, 2.9, -1.2]), np.array([-5.32, -4.9, -5.1]), 1., rg, .003, .1, yaw=np.array([1.1, 3., .3]), pick=np.array([0, 1, 1]))
    # ------------------------------------------------ 水泥地的缝里、断口上
    for L, dn in ((Y0.JOINTS, 26), (Y0.CRACKS[:Y0.N_OLD], 20)):
        for pl, w in L:
            ln = np.hypot(*np.diff(pl, axis=0).T).sum(); n = int(ln * dn * 1.5); i = rg.integers(0, len(pl), n); x, y = pl[i, 0] + rg.normal(0, .003, n), pl[i, 1] + rg.normal(0, .003, n); mo = mk('moss', x, y); q = fb(x, y, 1.7, 3, 450) + .9 * ss(-3.9, -4.6, y) + .5 * ss(-2., -1.2, y) - .55 * np.exp(-((x - .15) / .55) ** 2) * (y > -4.2); k = (rg.random(n) < ss(.15, 1.0, q + .28 * np.clip(w[i] / .004 - 1, -1, 1.5))) & (y < -1.2) & (y > Y0.y_edge(x) + .005); x, y = x[k], y[k]; sp = rg.random(len(x)); s = rg.uniform(.35, .75, len(x))
            for nm, a, b in (('turf', 0, .44), ('turfdry', .44, .60), ('sprout', .60, .76), ('spurge', .76, .86), ('oxalis', .86, .92), ('eleusine', .92, .97), ('digitaria', .97, 1.)): m = (sp >= a) & (sp < b); add(nm, x[m], y[m], s[m] * (.7 if nm in ('eleusine', 'digitaria') else 1.), rg, -.003)
    ex = rg.uniform(-6.3, 6.3, 60); ex = ex[(fb(ex, ex * 0, 1.2, 3, 460) > -.1) & ~((ex > -.9) & (ex < 1.6))]; ex = np.r_[ex, -.86, -.62, 1.31, 1.52, .16]; ey = Y0.y_edge(ex) - .01; add('runner', ex, ey, rg.uniform(.7, 1.1, len(ex)), rg, .001, .03, yaw=np.pi / 2 + rg.normal(0, 1.1, len(ex)))
    # ------------------------------------------------ 其余的院子
    B = (-6.35, 6.35, -9.45, -4.35); AB = 12.7 * 5.1; wall = lambda x, y: np.maximum(ss(.55, .1, 6.4 - np.abs(x)), ss(.5, .1, y + 9.5))
    x, y = cand(rg, int(AB * 210), *B); de, dp, tr = field(x, y); shade = ss(1.8, .5, np.hypot(x - 2.3, y + 6.9)); t = fb(x, y, .7, 4, 401) + .4 * fb(x, y, 2.6, 3, 402) + .5 * ss(.2, .8, dp) - 1. * tr + .25 * ss(-.3, 0, de) + .35 * wall(x, y) - .35 * shade; k = soil(x, y) & ~garden(x, y) & ~inw(x, y) & (rg.random(len(x)) < ss(-.05, .75, t)) & ~STONE(x, y); x, y, t = x[k], y[k], t[k]; dry = rg.random(len(x)) < .28; s = rg.uniform(1., 1.9, len(x)) * (.8 + .5 * wall(x, y)); add('turf', x[~dry], y[~dry], s[~dry], rg, -.002); add('turfdry', x[dry], y[dry], s[dry], rg, -.002)
    def far(nm, dens, fk, lo, hi, s0, s1, path=.9, w=.3, f=.9):
        x, y = cand(rg, int(AB * dens * 2), *B); de, dp, tr = field(x, y); q = fb(x, y, f, 3, fk) - path * tr + w * wall(x, y); k = soil(x, y) & ~garden(x, y) & ~inw(x, y) & (rg.random(len(x)) < ss(lo, hi, q) * .8) & ~STONE(x, y); add(nm, x[k], y[k], rg.uniform(s0, s1, k.sum()) * (1 + .25 * wall(x[k], y[k])), rg, -.003)
    far('eleusine', 9., 410, -.2, .7, .8, 1.35); far('digitaria', 13., 411, -.3, .6, .8, 1.25); far('plantago', 3., 412, .0, .8, .8, 1.3); far('dandelion', 1.6, 416, .1, .8, .8, 1.2); far('fleabane', 4., 417, .0, .7, .9, 1.5); far('oxalis', 6., 413, .1, .7, .9, 1.3); far('pennywort', 7., 415, .3, .9, .9, 1.3); far('foxtail', 6.5, 419, .0, .9, .75, 1.15, 1.2, .7); far('straw', 26., 404, -.4, .7, .9, 1.7, .5); far('sprout', 14., 418, -.2, .7, 1., 1.8, .2)
    x, y = cand(rg, 5200, *B); k = soil(x, y) & ~inw(x, y); x, y = x[k], y[k]; s = np.minimum(.0045 * (1 - rg.random(len(x))) ** -.5, .024); add('pebble', x, y, s, rg, s * -.15, .5); x, y = cand(rg, 5200, *B); g = garden(x, y); k = soil(x, y) & ~inw(x, y) & (g | (rg.random(len(x)) < .4)); x, y = x[k], y[k]; s = np.minimum(.007 * (1 - rg.random(len(x))) ** -.45, .035); add('clod', x, y, s, rg, s * -.1, .6)
    plants_big(rg)
    new_cracks(np.random.default_rng(901)); o = {'leaves': P.pop('_leaves')}; tidy()
    for nm, L in P.items():
        for k, i in (('p', 0), ('r', 1), ('s', 2), ('k', 3)): o[f'{nm}/{k}'] = np.concatenate([a[i] for a in L])
    np.savez_compressed(D + 'place.npz', **o); n = {nm: len(o[nm + '/s']) for nm in P}; w = {nm: int(inw(o[nm + '/p'][:, 0], o[nm + '/p'][:, 1]).sum()) for nm in P}; print('全院', sum(n.values()), n); print('特写窗口', w)
if __name__ == '__main__': t = time.time(); main(); print(round(time.time() - t, 1), 's')
