#!/usr/bin/env python3
"""画 horizon 的独一份大图：马头墙山面 w1、农民楼西山墙 e1w、农民楼南面瓷砖 e1s、远处老墙通用 lime。
每张出 *_a.jpg（颜色，sRGB）和 *_h.png（高度 8 位，灰 128=基准）。只用 numpy/cv2。
用法：.venv/bin/python scene/work/horizon/paint.py [w1 e1w e1s lime]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, sys, math, time
R = ROOT_DIR; OUT = R + '/scene/tex/horizon'; TEX = R + '/assets/ph/tex'

# ---------- 小工具 ----------
def fbm(h, w, px, oc=6, seed=0, gain=.55, sx=1., sy=1.):
    """分形噪声，px=最大斑块的像素尺寸，sx/sy 拉伸。返回大约 0..1，均值 .5"""
    r = np.random.default_rng(seed); o = np.zeros((h, w), 'f4'); a = 1.; s = 0.
    for k in range(oc):
        gx, gy = max(2, int(w / (px * sx)) + 3), max(2, int(h / (px * sy)) + 3); g = r.random((gy, gx), 'f4')
        M = np.float32([[px * sx, 0, -r.random() * px * sx], [0, px * sy, -r.random() * px * sy]]); o += a * cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); s += a; a *= gain; px /= 2.07
        if px * min(sx, sy) < 1: break
    o /= s; return np.clip((o - o.mean()) / (o.std() * 5.2) + .5, 0, 1)
def sst(a, b, x): t = np.clip((x - a) / (b - a + 1e-9), 0, 1); return t * t * (3 - 2 * t)
def lay(img, col, a):
    """把颜色 col（0-1 三元组或图）按遮罩 a 叠上去"""
    c = np.asarray(col, 'f4'); return img * (1 - a[..., None]) + c * a[..., None]
def mul(img, col, a): return img * (1 - a[..., None] * (1 - np.asarray(col, 'f4')))
def scan(name, h, w, mpp, size, seed=0, gray=False, short='diff'):
    """把 Poly Haven 扫描贴图铺成 h×w；mpp 每像素多少米，size 一张贴图铺多少米"""
    import os; p = [f'{TEX}/{name}/{short}.{e}' for e in ('jpg', 'png')]; x = cv2.imread([q for q in p if os.path.exists(q)][0], 0 if gray else 1).astype('f4') / 255
    n = int(size / mpp); x = cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA); r = np.random.default_rng(seed); oy, ox = r.integers(0, n, 2); yy = (np.arange(h) + oy) % n; xx = (np.arange(w) + ox) % n; x = x[yy][:, xx]; return x if gray else x[..., ::-1]
def drips(h, w, src, seed=0, blur=1.):
    """竖着流的水痕。src: (x像素, y像素, 半宽像素, 长度像素, 强度)；每处分成几股，越往下越淡越细。"""
    r = np.random.default_rng(seed); o = np.zeros((h, w), 'f4')
    for (x, y, hw, L, s) in src:
        for _ in range(max(1, int(hw / 3) + 1)):
            cx = x + r.uniform(-hw, hw); l = int(L * r.uniform(.3, 1.) ** 1.3); wd = r.uniform(.6, 2.6);
            if l < 4: continue
            ys = np.arange(int(y), min(h, int(y) + l));
            if len(ys) < 2: continue
            t = (ys - y) / l; xs = cx + np.cumsum(r.normal(0, .16, len(ys))); a = s * r.uniform(.35, 1.) * (1 - t) ** .8
            for k in range(-4, 5):
                xi = np.round(xs + k).astype(int); ok = (xi >= 0) & (xi < w); v = a * np.exp(-(k / (wd * (1 - .4 * t))) ** 2); o[ys[ok], xi[ok]] = np.maximum(o[ys[ok], xi[ok]], v[ok])
    o = cv2.GaussianBlur(o, (0, 0), blur) if blur else o; return np.clip(o, 0, 1)
def n1d(n, px, seed, oc=4):
    r = np.random.default_rng(seed); o = np.zeros(n, 'f4'); a = 1.; s = 0.
    for k in range(oc):
        g = r.random(int(n / px) + 4).astype('f4'); o += a * np.interp(np.arange(n) / px + r.random(), np.arange(len(g)), g); s += a; a *= .6; px = max(1.2, px / 2.6)
    o /= s; return np.clip((o - o.mean()) / (o.std() * 4.4 + 1e-6) + .5, 0, 1)
def curtain(h, w, mpp, Hh, edges, seed=0, thr=.46):
    """edges: (u0, u1, z顶, 平均长度米, 强度)。沿这条边往下流的水痕：宽的糊、细的黑，长短由一维噪声决定。"""
    out = np.zeros((h, w), 'f4'); wob = (fbm(h, w, .8 / mpp, 3, seed + 90, sy=2.5) - .5) * .05 / mpp; grain = fbm(h, w, .05 / mpp, 4, seed + 91, sy=9.)
    for k, (u0, u1, zt, Lm, st) in enumerate(edges):
        x0, x1 = max(0, int(u0 / mpp)), min(w, int(u1 / mpp)); y0 = max(0, int((Hh - zt) / mpp)); y1 = min(h, y0 + int(2.4 * Lm / mpp)); 
        if x1 - x0 < 3 or y1 - y0 < 3: continue
        sd = seed * 131 + k * 17; b, m, f = n1d(w, .55 / mpp, sd), n1d(w, .13 / mpp, sd + 1, 3), n1d(w, .022 / mpp, sd + 2, 2); I = sst(thr, thr + .34, .34 * b + .40 * m + .26 * f); L = Lm * (.18 + 2.0 * sst(.3, .85, .5 * b + .5 * m) * (.55 + .9 * f))
        yy = np.arange(y0, y1)[:, None]; xx = np.clip(np.arange(x0, x1)[None] + wob[y0:y1, x0:x1], 0, w - 1).astype(int); d = (yy - y0) * mpp; a = I[xx] * np.clip(1 - d / np.maximum(L[xx], .02), 0, 1) ** .75 * st * (.55 + .75 * grain[y0:y1, x0:x1])
        e = np.minimum(np.arange(x0, x1) - x0, x1 - 1 - np.arange(x0, x1)) * mpp; a = a * sst(-.005, .03, e)[None]
        if u1 - u0 < .25:          # 窄的一股：中间浓两边淡，断断续续
            q = (np.arange(x0, x1) - (x0 + x1) / 2) / ((x1 - x0) / 2); a = a * (np.exp(-(q / .62) ** 2) * (.35 + .95 * f[x0:x1]))[None] * sst(.18, .62, grain[y0:y1, x0:x1] + .22); out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], a)
    return np.clip(cv2.GaussianBlur(out, (0, 0), .8), 0, 1)
def cracks(h, w, mpp, starts, seed=0):
    """裂缝：从 (u像素,y像素,角度,长度米) 出发随机走，偶尔分叉"""
    r = np.random.default_rng(seed); o = np.zeros((h, w), 'u1'); Q = [(*s, 1.) for s in starts]
    while Q:
        x, y, a, L, wd = Q.pop(); n = int(L / (.035)); P = [(x, y)]; a0 = a
        for i in range(n):
            a = a0 + (a - a0) * .8 + r.normal(0, .42); x += math.cos(a) * .035 / mpp; y += math.sin(a) * .035 / mpp; P.append((x, y))
            if r.random() < .03 and wd > .6: Q.append((x, y, a0 + r.choice([-1, 1]) * r.uniform(.4, 1.1), L * r.uniform(.15, .4), .6))
        cv2.polylines(o, [np.round(np.array(P) * 8).astype(np.int32)], False, int(255 * min(1, wd)), 1, cv2.LINE_AA, 3)
    return cv2.GaussianBlur(o.astype('f4') / 255, (0, 0), .6)
def mold(h, w, mpp, size, seed, lo=.42, hi=.72, hp=1.2):
    """从扫描墙面里取真实的霉斑形状（不用云状噪声）"""
    g = scan('worn_mossy_plasterwall', h, w, mpp, size, seed).mean(2); g = cv2.GaussianBlur(g, (0, 0), 1.2); g = g - cv2.GaussianBlur(g, (0, 0), hp / mpp); g = .5 - g / (g.std() * 5); return sst(lo, hi, g)
def bricks(h, w, mpp, bw, bh, j, seed=0, jit=.12, off=.5, ang=0.):
    """砖缝：返回（缝遮罩 0-1，每块砖随机数图，块内 y 相对位置）"""
    r = np.random.default_rng(seed); Y, X = np.mgrid[0:h, 0:w].astype('f4'); wob = (fbm(h, w, .9 / mpp, 3, seed + 5) - .5) * .05; X = X * mpp + wob; Y = Y * mpp + (fbm(h, w, 1.3 / mpp, 3, seed + 6) - .5) * .05
    row = np.floor(Y / bh).astype(int); ro = r.random(row.max() + 2)[row] * jit * bw + (row % 2) * off * bw; col = np.floor((X + ro) / bw).astype(int); fx = (X + ro) / bw - col; fy = Y / bh - row
    d = np.minimum(np.minimum(fx, 1 - fx) * bw, np.minimum(fy, 1 - fy) * bh); jm = 1 - sst(j * .35, j * .9, d); rid = ((row * 7919 + col * 104729 + seed * 31) % 9973); rnd = np.random.default_rng(seed + 1).random(9973).astype('f4')[rid]; return jm, rnd, fy
def save(name, img, hgt):
    img = np.clip(img, 0, 1); cv2.imwrite(f'{OUT}/{name}_a.jpg', (img[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 93]); cv2.imwrite(f'{OUT}/{name}_h.png', (np.clip(.5 + hgt, 0, 1) * 255 + .5).astype('u1')); print(name, img.shape, '均值', img.mean((0, 1)).round(3), flush=True)

# ---------- 老石灰墙（青砖 + 薄石灰，风化） ----------
def oldwall(h, w, mpp, seed, wear, streak_src, damp_z=None, tint=(.80, .785, .74), brick=(.27, .088, .011)):
    """wear: h×w 0..1 剥落程度（低频，外面算好）。返回颜色、高度"""
    n1 = fbm(h, w, 1.6 / mpp, 7, seed); n2 = fbm(h, w, .35 / mpp, 6, seed + 1); n3 = fbm(h, w, .05 / mpp, 4, seed + 2); jm, rnd, fy = bricks(h, w, mpp, *brick, seed + 3)
    pl = scan('worn_mossy_plasterwall', h, w, mpp, 3.1, seed); pl2 = scan('white_plaster_02', h, w, mpp, 2.3, seed + 1); g = pl.mean(2); g = (g - cv2.GaussianBlur(g, (0, 0), .4 / mpp)) * 1.0
    img = np.ones((h, w, 3), 'f4') * np.array(tint, 'f4'); img *= (.90 + .2 * n1)[..., None]; img += g[..., None] * .55; img += (pl2.mean(2) - pl2.mean())[..., None] * .5
    img = lay(img, (.70, .62, .47), sst(.55, .85, fbm(h, w, .9 / mpp, 6, seed + 9)) * .30); img = lay(img, (.55, .56, .55), sst(.5, .8, n2) * .28)                         # 泛黄、发灰
    # 石灰薄处砖缝透出来
    thin = sst(.40, .62, wear + (n2 - .5) * .55); brk = fbm(h, w, .12 / mpp, 4, seed + 4); jl = jm * thin * sst(.30, .55, brk); img = lay(img, (.30, .29, .27), jl * .72)
    # 露砖
    bare = sst(.60, .66, wear + (n2 - .5) * .55 + (n3 - .5) * .20 + (rnd - .5) * .07); bc = np.stack([.37 + .15 * (rnd - .5), .365 + .14 * (rnd - .5), .35 + .12 * (rnd - .5)], -1) * (.72 + .56 * n2)[..., None]; bc = lay(bc, (.43, .39, .33), sst(.80, .97, rnd) * .4); bc = lay(bc, (.60, .58, .53), jm * .55 * sst(.4, .6, brk)); img = lay(img, bc, bare)
    edge = np.clip(cv2.GaussianBlur(bare, (0, 0), .012 / mpp) - bare, 0, 1); img = lay(img, (.36, .33, .28), np.clip(edge * 1.6, 0, .7))
    # 霉黑：大片 + 颗粒
    mo = sst(.56, .80, fbm(h, w, .7 / mpp, 7, seed + 12, .62)) * sst(.35, .7, wear * .6 + .4 * fbm(h, w, 1.9 / mpp, 3, seed + 13) + .05); img = lay(img, (.20, .20, .185), mo * .55); sp = sst(.66, .74, fbm(h, w, .03 / mpp, 3, seed + 14)) * sst(.45, .7, n1); img = lay(img, (.24, .24, .22), sp * .35)
    st = curtain(h, w, mpp, streak_src[0], streak_src[1], seed + 20) * .95; img = lay(img, (.135, .135, .125), np.clip(st, 0, .88))
    if damp_z is not None:
        z = damp_z; d = sst(1.25, .2, z + (n1 - .5) * 1.1); img = lay(img, (.38, .385, .33), d * .55); img = lay(img, (.27, .30, .17), d * sst(.5, .7, n2) * .55)
    hg = (n3 - .5) * .10 + g * .25 - jl * .16 - bare * (.26 - .10 * (1 - jm)) - bare * jm * .10; return img, hg

def do_w1():
    """马头墙山面：宽 7.6（y=yc-3.8…yc+3.8，左边是南），高 6.4。几何见 mod_horizon.matou 的 TIERS。"""
    W, Hh = 7.6, 6.4; w = 2048; mpp = W / w; h = int(Hh / mpp); Y, X = np.mgrid[0:h, 0:w].astype('f4'); y = X * mpp - W / 2; z = Hh - Y * mpp
    tiers = [(-3.55, -2.25, 4.25), (-2.25, -1.08, 5.02), (-1.08, 1.08, 5.80), (1.08, 2.25, 5.02), (2.25, 3.55, 4.25)]; top = np.zeros((h, w), 'f4')
    for a, b, t in tiers: top = np.where((y >= a) & (y < b), t, top)
    dt = top - z                                                          # 到檐口的距离
    dx = np.full((h, w), 9., 'f4')                                        # 到高一级墙角竖边的水平距离（只在竖边高度以内算）
    for s in (-1, 1):
        for xe, lo, hi in ((2.25, 4.25, 5.02), (1.08, 5.02, 5.80)): q = np.abs(xe - s * y); inside = (s * y < xe) & (z > lo - .28) & (z < hi); dx = np.where(inside, np.minimum(dx, q), dx)
    ring = np.minimum(dt, dx)
    wear = .30 + .62 * (fbm(h, w, 2.1 / mpp, 5, 31) - .5) + .18 * np.exp(-((y + .7) ** 2 / 1.6 + (z - 3.2) ** 2 / .7)) + .20 * np.exp(-((y - 1.9) ** 2 / .7 + (z - 2.6) ** 2 / .8)) + .17 * np.exp(-((y + 2.7) ** 2 / .5 + (z - 3.35) ** 2 / .55)) + .15 * np.exp(-((y - 2.9) ** 2 / .25 + (z - 3.5) ** 2 / .8)) + .14 * sst(1.6, .4, z) + .10 * sst(.6, .0, dt) + .09
    ed = [(a + W / 2, b + W / 2, t - .02, .75, 1.) for a, b, t in tiers] + [(a + W / 2, b + W / 2, t - .02, .28, .8) for a, b, t in tiers] + [(-.40 + W / 2, .38 + W / 2, 3.34, .7, 1.1)]
    for s in (-1, 1): ed += [(min(s * 1.02, s * 1.32) + W / 2, max(s * 1.02, s * 1.32) + W / 2, 5.0, 1.9, 1.35), (min(s * 2.18, s * 2.5) + W / 2, max(s * 2.18, s * 2.5) + W / 2, 4.23, 2.1, 1.35)]        # 台阶内角：上一级滴水直冲下来，最黑
    img, hg = oldwall(h, w, mpp, 41, wear, (Hh, ed), z)
    img = lay(img, (.30, .295, .265), mold(h, w, mpp, 5.0, 33, .50, .82) * sst(.38, .68, fbm(h, w, 1.6 / mpp, 5, 34)) * .50); img = lay(img, (.62, .54, .40), sst(.5, .85, fbm(h, w, 1.2 / mpp, 6, 35, sy=2.)) * .28)
    keep = sst(.60, .42, wear + (fbm(h, w, .25 / mpp, 5, 77) - .5) * .6)     # 墨线边：剥落的地方断开
    for a, b, al in ((.05, .20, .80), (.245, .275, .75)): m = sst(a - .006, a + .006, ring) * sst(b + .006, b - .006, ring); img = lay(img, (.25, .255, .25), m * al * (.12 + .88 * keep) * (.45 + .55 * fbm(h, w, .3 / mpp, 5, 78)))
    m = sst(.0, .01, ring) * sst(.05, .04, ring); img = lay(img, (.66, .65, .61), m * .5); mm = np.clip(1 - np.abs(z - 4.28) / .012, 0, 1) * 0
    save('w1', img, hg)

def do_lime():
    """邻居几栋老平房通用：8×6 米。檐口在 v=.5+ze/6 的地方，见 mod_horizon 的 plaster / plaster_g"""
    W, Hh = 8., 6.; w = 1536; mpp = W / w; h = int(Hh / mpp); Y, X = np.mgrid[0:h, 0:w].astype('f4'); z = Hh - Y * mpp; wear = .41 + .80 * (fbm(h, w, 1.7 / mpp, 5, 131) - .5) + .10 * (fbm(h, w, .5 / mpp, 4, 132) - .5)
    img, hg = oldwall(h, w, mpp, 141, wear, (Hh, [(0, W, zz, L, st) for zz, L, st in ((5.95, .9, 1.), (5.2, .8, .9), (4.55, .5, .8), (2.95, .8, 1.), (2.0, .6, .9), (1.3, .7, .9))]), None)
    img = lay(img, (.29, .285, .255), mold(h, w, mpp, 4.6, 31, .50, .82) * sst(.35, .7, fbm(h, w, 1.5 / mpp, 5, 133)) * .55); img = lay(img, (.60, .52, .38), sst(.5, .85, fbm(h, w, 1.1 / mpp, 6, 134, sy=1.8)) * .30); save('lime', img, hg)

# ---------- 农民楼 ----------
def do_e1w():
    """西山墙：水泥抹面刷过一道白涂料，二十年雨水。宽 9.4（局部 Wt 面：u=0 在北端，u=9.4 在南端墙角），高 10.4。窗的位置跟 mod_horizon 的 WW 对上。"""
    W, Hh = 9.4, 10.4; w = 1856; mpp = W / w; h = int(Hh / mpp); Y, X = np.mgrid[0:h, 0:w].astype('f4'); u = X * mpp; z = Hh - Y * mpp; r = np.random.default_rng(3); F2, F3 = 3.55, 6.85
    n1 = fbm(h, w, 2.4 / mpp, 7, 1); n2 = fbm(h, w, .5 / mpp, 6, 2); n3 = fbm(h, w, .04 / mpp, 4, 3); nv = fbm(h, w, .5 / mpp, 6, 4, sy=3.2)
    a1 = scan('plastered_wall_04', h, w, mpp, 3.7, 4).mean(2); a2 = scan('white_plaster_02', h, w, mpp, 2.6, 5).mean(2); a3 = scan('worn_mossy_plasterwall', h, w, mpp, 4.4, 6).mean(2); g = (a1 - a1.mean()) * .9 + (a2 - a2.mean()) * .9 + (a3 - cv2.GaussianBlur(a3, (0, 0), 1.0 / mpp)) * .33
    paint = np.array((.735, .71, .635), 'f4'); cement = np.array((.565, .545, .495), 'f4'); worn = sst(.40, .60, .40 * n1 + .35 * nv + .25 * mold(h, w, mpp, 5.2, 11) + .12 * sst(4.4, 1.0, z)); img = paint * (1 - worn[..., None] * .62) + cement * worn[..., None] * .62; img = img * (.95 + .10 * n2)[..., None] + g[..., None]
    for i, zz in enumerate((1.75, F2 - .12, 5.3, F3 - .12, 8.6)):                       # 抹灰接茬：一段一段的横缝，颜色略不同
        yy = zz + (n1[:, :1] * 0) + .03 * np.sin(u * 1.7 + i) + (fbm(h, w, .6 / mpp, 3, 60 + i) - .5) * .06; img = lay(img, (.45, .43, .39), np.exp(-((z - yy) / .012) ** 2) * sst(.35, .6, fbm(h, w, 1.1 / mpp, 3, 70 + i)) * .5); img = img * (1 + (.035 * (1 if i % 2 else -1)) * sst(yy - .02, yy + .02, z))[..., None]
    for uu in np.arange(.7, 9.2, 1.45):                                       # 脚手架眼：后补的小方块水泥
        for zz in (1.7, 3.0, 4.75, 6.2, 8.1, 9.3):
            if r.random() < .45: continue
            a, b = uu + r.uniform(-.1, .1), zz + r.uniform(-.06, .06); s = r.uniform(.06, .095); m = sst(s + .02, s - .012, np.maximum(np.abs(u - a), np.abs(z - b)) + (n3 - .5) * .05); img = lay(img, np.array((.50, .485, .445)) * r.uniform(.88, 1.12), m * r.uniform(.3, .75))
    WW = [(1.3, 2.2, F2 + 1.1, F2 + 2.1), (4.4, 5.0, F2 + 1.5, F2 + 2.1), (6.6, 8.1, F2 + .95, F2 + 2.4), (1.3, 2.2, 1.2, 2.2), (6.6, 8.1, 1., 2.4)]
    ed = [(0, W, F3 + .27, 1.15, .95), (0, W, F3 + .27, .35, .9), (0, W, F3 - .30, .5, .45), (0, W, 10.05, .8, .8)]; ed += [(a - .09, b + .09, c - .07, .75, .75) for a, b, c, d in WW] + [(a - .10, a + .03, c - .05, 1.5, 1.2) for a, b, c, d in WW] + [(b - .03, b + .10, c - .05, 1.5, 1.2) for a, b, c, d in WW]
    st = curtain(h, w, mpp, Hh, ed, 7); img = lay(img, (.205, .20, .175), st * .80)
    al = curtain(h, w, mpp, Hh, [(4.45, 4.95, F2 + 1.44, 2.6, 1.3), (5.45, 5.62, F2 + .45, 1.8, 1.2), (2.66, 2.80, F2 + .10, 1.6, 1.1), (.40, .62, F3 + .2, 3.4, 1.1), (8.52, 8.70, 6.2, 3., 1.)], 9, .30); img = lay(img, (.17, .175, .12), np.clip(al, 0, .74))
    ru = curtain(h, w, mpp, Hh, [(x0 - .035, x0 + .035, z0, L, 1.3) for x0, z0, L in ((5.42, F2 + .46, .9), (6.18, F2 + .46, .7), (2.62, F2 + .11, .8), (3.38, F2 + .11, 1.1), (6.55, F2 + .84, 1.0), (7.1, F2 + .84, .6), (7.62, F2 + .84, .9), (8.16, F2 + .84, 1.3), (3.9, 6.0, .8))], 10, .22); img = lay(img, (.43, .29, .175), np.clip(ru, 0, .62))
    img = lay(img, (.27, .265, .225), mold(h, w, mpp, 5.8, 21, .52, .85) * sst(.4, .75, n1) * .36); img = lay(img, (.17, .175, .14), sst(.42, .0, F3 + .28 - z + (n2 - .5) * .5) * (z < F3 + .28) * .75); img = lay(img, (.30, .305, .235), sst(1.7, .1, z + (n1 - .5) * 1.2) * .6)
    c = cracks(h, w, mpp, [((x0) / mpp, (Hh - z0) / mpp, a, L) for x0, z0, a, L in ((8.12, F2 + .93, .8, 1.5), (6.55, F2 + 2.45, -2.3, .9), (2.25, F2 + 1.05, .9, 1.7), (1.25, F2 + 2.15, -2.2, .8), (5.05, F2 + 1.45, 1.1, 1.2), (3.6, F3 + .2, 1.5, 1.9), (0.1, F3 - .35, .05, 2.6), (6.2, F3 - .33, .02, 2.2))], 12); img = lay(img, (.17, .16, .14), np.clip(c * .8, 0, .8))
    save('e1w', img, (n3 - .5) * .12 + g * .5 - c * .3)

def do_e1s():
    """南面条形瓷砖：竖贴 4.5×19.5 砖、缝发黑。宽 10.8（u=0 西端），高 10.4。窗位跟 mod_horizon 的 SW 对上。"""
    W, Hh = 10.8, 10.4; w = 2048; mpp = W / w; h = int(Hh / mpp); Y, X = np.mgrid[0:h, 0:w].astype('f4'); u = X * mpp; z = Hh - Y * mpp; r = np.random.default_rng(13); F2, F3, WB = 3.55, 6.85, 3.7
    bw, bh = .0505, .2005; col = np.floor(u / bw).astype(int); row = np.floor(z / bh).astype(int); fx = u / bw - col; fz = z / bh - row; d = np.minimum(np.minimum(fx, 1 - fx) * bw, np.minimum(fz, 1 - fz) * bh); jm = 1 - sst(.0022, .0072, d); rid = (col * 7919 + row * 104729) % 9973; rnd = r.random(9973).astype('f4')[rid]
    n1 = fbm(h, w, 2.6 / mpp, 7, 21); n2 = fbm(h, w, .45 / mpp, 6, 22); nv = fbm(h, w, .35 / mpp, 6, 27, sy=4.); base = np.array((.80, .775, .70), 'f4'); img = base * (.95 + .10 * (rnd - .5) + .08 * (n1 - .5))[..., None]; img = lay(img, (.745, .69, .565), sst(.62, .97, rnd) * .25); img = lay(img, (.72, .66, .53), sst(.40, .8, nv) * .38)          # 贴了二十年，黄了
    miss = (rnd > .9965).astype('f4'); img = lay(img, (.52, .50, .455), miss * .9); blk = r.random(9973).astype('f4')[(col // 7 * 31 + row // 2 * 17) % 9973]; img = lay(img, (.77, .77, .75), ((blk > .988) & (z < 6)).astype('f4') * .45)                                       # 掉砖、补过的砖
    img = lay(img, (.22, .20, .16), jm * (.55 + .43 * sst(.3, .75, .5 * n2 + .5 * nv)))
    SW = [(.95, 2.75, F2 + .95, F2 + 2.55), (WB + .5, WB + 1.4, F2, F2 + 2.4), (WB + 1.5, WB + 3.1, F2 + .9, F2 + 2.5), (8.3, 10.1, F2 + .95, F2 + 2.55), (WB + .7, WB + 2.5, F3 + .95, F3 + 2.5), (8.3, 10.1, F3 + .95, F3 + 2.5), (.95, 2.75, .95, 2.55), (8.3, 10.1, .95, 2.55)]
    ed = [(0, WB, F3 + .27, .9, .85), (WB, W, 10.05, .9, .85), (0, W, F2 - .30, .7, .75), (0, W, F3 - .30, .8, .75)]; ed += [(a - .09, b + .09, c - .07, .6, .75) for a, b, c, dd in SW] + [(a - .11, a + .03, c - .05, 1.3, 1.3) for a, b, c, dd in SW] + [(b - .03, b + .11, c - .05, 1.3, 1.3) for a, b, c, dd in SW]
    img = lay(img, (.21, .19, .15), np.clip(curtain(h, w, mpp, Hh, ed, 23, .38) * 1.05, 0, .88)); img = lay(img, (.42, .385, .30), sst(.46, .78, fbm(h, w, .5 / mpp, 6, 41, sy=5.)) * .42); ru = curtain(h, w, mpp, Hh, [(x0 - .04, x0 + .04, c - .05, r.uniform(.5, 1.2), 1.2) for a, b, c, dd in SW for x0 in (a - .07, (a + b) / 2 + r.uniform(-.3, .3), b + .07)], 25, .25); img = lay(img, (.46, .29, .155), np.clip(ru, 0, .75))
    img = lay(img, (.40, .37, .30), mold(h, w, mpp, 6.1, 29, .52, .85) * sst(.4, .7, n1) * .38); img = lay(img, (.30, .29, .24), sst(1.3, .1, z + (n1 - .5) * .8) * .5); save('e1s', img, -jm * .28 - miss * .35 + (rnd - .5) * .05)

def do_cloth():
    """晒台上那床旧格子被单和一件碎花布，512 小图"""
    n = 640; Y, X = np.mgrid[0:n, 0:n].astype('f4') / n; f = fbm(n, n, 120, 5, 3); t = fbm(n, n, 4, 2, 4)
    def bands(v, P): o = np.zeros_like(v); [np.maximum(o, a * ((v * k + p) % 1 < w), out=o) for k, p, w, a in P]; return o
    bx = bands(X, ((4, .10, .30, .55), (4, .62, .06, .9), (4, .78, .03, .8), (4, .15, .04, .95))); by = bands(Y, ((5, .10, .30, .55), (5, .62, .06, .9), (5, .78, .03, .8), (5, .15, .04, .95))); img = np.ones((n, n, 3), 'f4') * np.array((.80, .77, .71)); img = mul(img, (.42, .50, .66), bx * .75); img = mul(img, (.62, .40, .42), by * .60); img = img * (.86 + .2 * f + .08 * t)[..., None]; img = lay(img, (.78, .74, .64), sst(.5, .8, f) * .3); save('plaid', img, np.zeros((n, n), 'f4'))
    r = np.random.default_rng(8); img = np.ones((n, n, 3), 'f4') * np.array((.71, .69, .66)); 
    for _ in range(230):
        x, y, s_ = r.uniform(0, n), r.uniform(0, n), r.uniform(7, 15); c = np.array([(.62, .22, .25), (.72, .45, .47), (.30, .36, .52), (.66, .56, .30)][r.integers(0, 4)])
        for k in range(5): a = k * 1.257 + r.uniform(0, .3); cv2.circle(img, (int(x + math.cos(a) * s_ * .6), int(y + math.sin(a) * s_ * .6)), int(s_ * .45), tuple(float(q) for q in c * r.uniform(.85, 1.1)), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(s_ * .25), (.70, .60, .25), -1, cv2.LINE_AA)
        for k in range(2): a = r.uniform(0, 6.28); cv2.ellipse(img, (int(x + math.cos(a) * s_ * 1.5), int(y + math.sin(a) * s_ * 1.5)), (int(s_ * .7), int(s_ * .28)), math.degrees(a), 0, 360, (.30, .42, .30), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.) * (.84 + .22 * f + .08 * t)[..., None]; img = lay(img, (.72, .69, .62), np.full((n, n), .25, 'f4')); save('floral', img, np.zeros((n, n), 'f4'))

if __name__ == '__main__':
    t = time.time()
    for k in (sys.argv[1:] or ['w1', 'e1w', 'e1s', 'lime']): globals()['do_' + k]()
    print(f'{time.time() - t:.0f}s')
