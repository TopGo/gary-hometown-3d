"""合成三面院墙内皮的贴图：每面独一份。颜色 + 高度，按 PPM 像素/米画整面，再切成不超过 2048 的片。
层次（由里到外）：青砖 -> 草筋泥灰底 -> 白灰面（风化发黑、雨痕、返潮、青苔），外加水泥补丁、裂缝、泥点。
跑法：.venv/bin/python scene/work/yard/walls.py [w e s]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, sys, os
R = ROOT_DIR; T = R + '/assets/ph/tex'; O = R + '/scene/tex/yard'; os.makedirs(O, exist_ok=True)
PPM = 360; H = 2.16                       # 像素/米；贴图盖 z=-0.02…2.14
s2l = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
l2s = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.clip(x, 1e-6, None) ** (1 / 2.4) - .055)

def load(tex, kind, mpt, shape, rot=0, seed=0, flip=False):
    """读扫描贴图，按 mpt（一张铺几米）缩到 PPM，随机平移后铺满 shape。颜色返回线性。"""
    f = [f'{T}/{tex}/{kind}.{e}' for e in ('jpg', 'png')]; f = [x for x in f if os.path.exists(x)][0]
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype('f4'); im /= 65535. if im.max() > 255 else 255.
    if im.ndim == 3: im = im[..., :3][..., ::-1]
    if kind != 'diff' and im.ndim == 3: im = im[..., 0]
    n = int(mpt * PPM); im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
    if kind == 'diff': im = s2l(im)
    if rot: im = np.rot90(im, rot)
    if flip: im = im[:, ::-1]
    r = np.random.default_rng(seed); oy, ox = r.integers(0, n, 2); h, w = shape
    iy = (np.arange(h) + oy) % n; ix = (np.arange(w) + ox) % n; return im[np.ix_(iy, ix)].astype('f4')

def noise(shape, cell, octaves=5, gain=.5, seed=0, lac=2.):
    """多倍频噪声，cell=(竖,横) 最大一格的大小（米），返回约 0–1、均值 .5"""
    h, w = shape; rng = np.random.default_rng(seed); cy, cx = (cell, cell) if np.isscalar(cell) else cell
    out = np.zeros(shape, 'f4'); amp = 1.; tot = 0.
    for o in range(octaves):
        gy, gx = max(2, int(np.ceil(h / PPM / cy)) + 3), max(2, int(np.ceil(w / PPM / cx)) + 3)
        if gy > h or gx > w: break
        g = rng.random((gy, gx)).astype('f4'); sy, sx = cy * PPM, cx * PPM
        yy = (np.arange(h, dtype='f4') / sy + rng.random()); xx = (np.arange(w, dtype='f4') / sx + rng.random())
        mx, my = np.meshgrid(xx, yy); out += amp * cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); tot += amp
        amp *= gain; cy /= lac; cx /= lac
    out /= tot; return np.clip((out - .5) * 1.6 + .5, 0, 1)

def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def blur(x, m): k = max(.3, m * PPM); return cv2.GaussianBlur(x, (0, 0), k)
def lerp(a, b, f): f = f[..., None] if a.ndim == 3 and f.ndim == 2 else f; return a * (1 - f) + b * f
def lum(c): return c @ np.array([.2126, .7152, .0722], 'f4')
def tone(c, col, sat=.35, con=1.):
    """把扫描颜色的平均调到 col，保留明暗细节；sat 保留多少原来的彩度"""
    L = lum(c); m = L.mean(); g = (L / m) ** con; ch = c / np.maximum(L[..., None], 1e-4); ch = ch / ch.mean((0, 1)); ch = 1 + (ch - 1) * sat
    return (np.array(col, 'f4') * g[..., None] * ch).astype('f4')

def bricks(shape, seed):
    """空斗墙青砖：两皮立砌（一块 24×11.5 的大面、一块 5.3 的丁头）加一皮眠砖，灰缝泥灰。砖面有灰浆和泥水糊过，反差不大。"""
    h, w = shape; r = np.random.default_rng(seed); y = np.arange(h, dtype='f4')[:, None] / PPM; x = np.arange(w, dtype='f4')[None] / PPM; y = np.broadcast_to(y, shape) + (noise(shape, .6, 3, seed=seed + 1) - .5) * .022; x = np.broadcast_to(x, shape) + (noise(shape, .5, 3, seed=seed + 2) - .5) * .022
    P = .125 * 2 + .063; k = np.floor(y / P); fy = y - k * P; c = np.where(fy < .125, 0, np.where(fy < .25, 1, 2)); yy = np.where(c == 0, fy, np.where(c == 1, fy - .125, fy - .25)); hh = np.where(c == 2, .063, .125); cid = k * 3 + c
    off = r.random(600).astype('f4')[np.clip(cid.astype(int) + 10, 0, 599)]; W2 = np.where(c == 2, .125, .315); xx = x + off * W2; m = np.floor(xx / W2); fx = xx - m * W2; hd = (c < 2) & (fx > .25); bx = np.where(c == 2, fx, np.where(hd, fx - .25, fx)); bw = np.where(c == 2, .125, np.where(hd, .065, .25))
    dx = np.minimum(bx, bw - bx); dy = np.minimum(yy, hh - yy); d = np.minimum(dx, dy) + (noise(shape, .035, 4, seed=seed + 3) - .5) * .014; ms = ss(d, .0035, .0085); idd = cid * 7919 + m * 104729 + hd * 31337; h1 = (idd.astype(np.int64) % 997).astype('f4') / 997.; h2 = ((idd * 3 + 17).astype(np.int64) % 991).astype('f4') / 991.
    base = np.array([.165, .165, .155], 'f4') * (.66 + .62 * h1)[..., None]; base = lerp(base, np.array([.21, .155, .115], 'f4') * (.75 + .5 * h2)[..., None], (h2 > .86).astype('f4') * .6); g = noise(shape, .06, 5, .6, seed=seed + 4); base = base * (.62 + .76 * g)[..., None]
    wash = ss(noise(shape, .28, 5, .62, seed=seed + 6), .46, .66) * .62; mor = np.array([.27, .245, .195], 'f4') * (.62 + .76 * noise(shape, .04, 4, seed=seed + 5))[..., None]; col = lerp(mor, base, ms); col = lerp(col, np.array([.33, .30, .235], 'f4') * (.7 + .6 * g)[..., None], wash)
    return col.astype('f4'), (.25 + .5 * ms + .3 * (g - .5) + wash * .12).astype('f4')

def cracks(shape, n, seed, zmin=0., zmax=1.):
    """手画式裂缝：随机游走折线，粗细变化。返回 0–1 遮罩"""
    h, w = shape; r = np.random.default_rng(seed); out = np.zeros(shape, 'f4')
    for k in range(n):
        p = np.array([r.uniform(0, w), r.uniform(h * zmin, h * zmax)]); a = r.choice([r.normal(np.pi / 2, .35), r.normal(0, .5), r.uniform(0, np.pi)]); L = r.uniform(.25, 1.6) * PPM; pts = [p.copy()]; s = 0
        while s < L:
            st = r.uniform(3, 12); a += r.normal(0, .42); a = a * .97 + .03 * np.pi / 2; p = p + st * np.array([np.cos(a), np.sin(a)]); pts.append(p.copy()); s += st
        pts = np.array(pts); nseg = len(pts) - 1
        for i in range(nseg):
            t = i / nseg; wd = 1 if r.random() < .75 else 2; cv2.line(out, tuple(int(v) for v in pts[i] * 8), tuple(int(v) for v in pts[i + 1] * 8), float(.45 + .55 * np.sin(np.pi * min(1, t * 1.3 + .1))), wd, cv2.LINE_AA, 3)
    return np.clip(out, 0, 1)

def warpn(S, cell, seed, amp=.22, oc=6, gain=.58):
    """先把坐标扭一扭再取噪声：形状碎、不对称，不像圆斑"""
    h, w = S; n = noise(S, cell, oc, gain, seed); ax = (noise(S, .75, 4, .55, seed + 1) - .5) * 2 * amp * PPM; ay = (noise(S, .75, 4, .55, seed + 2) - .5) * 2 * amp * PPM; mx, my = np.meshgrid(np.arange(w, dtype='f4'), np.arange(h, dtype='f4')); return cv2.remap(n, mx + ax, my + ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def make(name, L, seed, damp=1., spall=1., stain=1., green=1., ev=(), chips=.5):
    """L: 墙长（米）。ev: 手工安排的病害。返回 颜色(线性)、高度(0–1，1=最外)、粗糙度"""
    w = int(round(L * PPM)); h = int(round(H * PPM)); S = (h, w); r = np.random.default_rng(seed); z = (h - 1 - np.arange(h, dtype='f4'))[:, None] / PPM - .02; z = np.broadcast_to(z, S); xx = np.broadcast_to(np.arange(w, dtype='f4')[None] / PPM, S)
    n_big = noise(S, 1.6, 6, .55, seed + 10); n_mid = noise(S, .45, 6, .6, seed + 11); n_fine = noise(S, .09, 5, .6, seed + 12); n_wp = warpn(S, .55, seed + 70)
    def blob(u, zc, ru, rz, rot=0., rag=1.1, sd=0):
        """不规则团块的有符号距离（>0 在里面），边缘按扭过的噪声啃进啃出"""
        c, s_ = np.cos(rot), np.sin(rot); a, b = xx - u, z - zc; p, q = (a * c + b * s_) / ru, (-a * s_ + b * c) / rz; nz = warpn(S, .34, seed + 200 + sd, .16); return 1 - np.sqrt(p * p + q * q) + (nz - .5) * rag * 1.5 + (n_fine - .5) * .22
    # --- 里层 ---
    bc, bh = bricks(S, seed + 20); mud = tone(load('white_plaster_rough_01', 'diff', 1.7, S, seed=seed + 1), (.315, .275, .205), .22, 1.15); mudh = load('rough_plaster_brick_02', 'disp', 1.4, S, seed=seed + 2)
    # --- 白灰面：大部分是平静的旧白灰，局部才有碎片状风化 ---
    a = load('worn_mossy_plasterwall', 'diff', 2.6, S, seed=seed + 3, flip=seed % 2 == 1); b = load('white_plaster_02', 'diff', 2.1, S, seed=seed + 4); wa = tone(a, (.585, .575, .53), .40, .85); wb = tone(b, (.64, .625, .575), .3, 1.15); f = ss(warpn(S, 1.1, seed + 72, .3), .50, .68) * chips * np.clip(ss(z, 1.45, 1.95) * .9 + 1 - ss(z, .45, 1.0) + .12, 0, 1); white = lerp(wb, wa, f)
    white = white * (.94 + .12 * n_mid)[..., None]; lowf = noise(S, (1.4, 2.2), 4, .5, seed + 73); white = white * (.94 + .12 * lowf)[..., None]
    ghost = bricks(S, seed + 25)[1]; gm = ss(noise(S, .9, 4, .6, seed + 74), .45, .65); white = white * (1 + (blur(ghost, .006) - .55) * .13 * gm)[..., None]                            # 砖缝的影子从灰面底下透出来
    ha = load('worn_mossy_plasterwall', 'disp', 2.6, S, seed=seed + 3, flip=seed % 2 == 1); hb = load('white_plaster_02', 'disp', 2.1, S, seed=seed + 4); wh = lerp(hb, ha, f); wh = (wh - blur(wh, .12)) * .5 + (blur(ghost, .012) - .55) * .05 * gm
    # --- 只掉了一层粉：露出底下更早那层发黄发灰的旧灰面，边像地图 ---
    old = tone(b, (.455, .425, .345), .35, 1.35) * (.80 + .4 * n_mid)[..., None]; fl = ss(n_wp * .8 + n_fine * .2 - .690 - .04 * ss(z, .9, 1.7), 0, .012) * .85
    for k, (kind, *g) in enumerate(ev):
        if kind == 'flake': fl = np.maximum(fl, ss(blob(*g[:4], *(g[4:5] or [0.]), 1.5, k), 0, .035))
    white = lerp(white, old, fl); wh = wh - fl * .055; lip = np.clip(blur(fl, .004) - fl, 0, 1) * (1 - fl); white = white * (1 + .10 * lip[..., None] * 2)
    # --- 雨痕、霉 ---
    xw = (noise(S, (.5, .25), 4, .6, seed + 40) - .5) * .10 * PPM; mx, my = np.meshgrid(np.arange(w, dtype='f4'), np.arange(h, dtype='f4')); wx_ = lambda im: cv2.remap(im, mx + xw, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    st = wx_(noise(S, (1.5, .16), 5, .60, seed + 14)); st1 = wx_(noise(S, (.8, .03), 3, .6, seed + 41)); st2 = noise(S, (.8, .5), 6, .62, seed + 15); top = ss(z, .35, 1.95); drip = ss(st * .72 + st1 * .28, .46, .80) * ss(st2, .34, .74) * (.18 + .82 * top) * (1 - ss(z, 1.98 - .2 * n_mid, 2.06)) * (.55 + .45 * n_fine); black = np.clip(drip * .22 * stain, 0, .8)
    mold = ss(warpn(S, .30, seed + 16, .10) * .62 + n_big * .38 + .10 * ss(z, 1.0, 2.0), .56, .76) * .62 * stain * np.clip(ss(z, 1.35, 1.95) + .30, 0, 1); black = np.maximum(black, mold * (.30 + .70 * st)); hang = ss(noise(S, .9, 4, .55, seed + 75), .55, .8) * ss(z, 1.2, 1.95) * (1 - ss(z, 2.0, 2.06)) * .72 * stain * (.35 + .65 * st); black = np.maximum(black, hang)
    speck = ss(noise(S, .020, 3, .7, seed + 17), .66, .82) * ss(blur(black, .05), .08, .35) * .6; black = np.maximum(black, speck)
    # 从瓦头滴水的位置往下挂的雨痕：上深下浅，长短、宽窄都不同，越往下越散
    zc = z[:, 0]; fib = .45 + .75 * st1; u_ = .098; black = black.copy()
    while u_ < L:
        if r.random() < .62:
            ln = r.uniform(.22, 1.0) + (r.uniform(.3, .8) if r.random() < .22 else 0); a_ = r.uniform(.25, 1.) ** 1.4 * .85 * stain; w0 = r.uniform(.010, .034); t = np.clip((2.10 - zc) / ln, 0, 1); me = .018 * np.cumsum(r.normal(size=h)) / np.sqrt(h) + .012 * np.sin(zc * r.uniform(2, 5) + r.uniform(0, 6)); cx = u_ + me; ww = w0 * (1 + 1.3 * t); i0, i1 = max(0, int((u_ - .22) * PPM)), min(w, int((u_ + .22) * PPM)); X = xx[:, i0:i1]; g_ = np.exp(-((X - cx[:, None]) / ww[:, None]) ** 2) * ((1 - t) ** 1.25 * (t < 1))[:, None] * a_ * fib[:, i0:i1]; black[:, i0:i1] = np.maximum(black[:, i0:i1], np.clip(g_, 0, .85))
        u_ += .196 + r.normal(0, .012)
    white = lerp(white, white * np.array([.235, .23, .21], 'f4') + .008, black)
    # --- 返潮 ---
    line = .46 + .60 * (n_big - .5) + .25 * (n_mid - .5) + .25 * (noise(S, (3., .7), 3, seed=seed + 18) - .5) * 2; line = line * damp
    for k, (kind, *g) in enumerate(ev):
        if kind == 'damp': line = line + g[2] * ss(xx, g[0] - .35, g[0] + .35) * (1 - ss(xx, g[1] - .35, g[1] + .35))
    wet = 1 - ss(z, line - .24, line + .10); tide = np.exp(-((z - line - .03) / .035) ** 2) * ss(n_mid, .35, .6); white = lerp(white, white * np.array([.54, .50, .415], 'f4'), wet * (.55 + .45 * n_mid)); white = lerp(white, white * np.array([.88, .78, .58], 'f4'), tide * .55); low = 1 - ss(z, .10 + .22 * n_mid, .34 + .34 * n_mid); white = lerp(white, white * np.array([.42, .40, .33], 'f4'), low * .8); dk = wet * ss(warpn(S, .22, seed + 76, .08), .50, .72) * .55; white = lerp(white, white * np.array([.30, .30, .27], 'f4'), dk)
    # --- 剥落：少量随机的（多在墙脚），加手工安排的大块 ---
    sp = n_wp * .62 + n_big * .22 + n_fine * .16; e = sp - (.752 - .165 * (1 - ss(z, .05, .62)) * spall + .05 * (1 - spall)); m1 = ss(e, 0., .010); m2 = ss(e, .040 + .03 * n_fine, .056 + .03 * n_fine); bulge = np.zeros(S, 'f4')
    for k, (kind, *g) in enumerate(ev):
        if kind == 'spall':                                                                       # u, z, 半宽, 半高, 斜, 露砖比例
            d = blob(*g[:5], 1.15, k + 20); m1 = np.maximum(m1, ss(d, 0, .030)); kk = g[5]; m2 = np.maximum(m2, ss(d + (n_mid - .5) * .5, 1 - kk, 1 - kk + .04)) if kk > 0 else m2
        if kind == 'hollow':                                                                      # 空鼓：鼓起来、裂了、掉了一部分
            d = blob(*g[:5], .6, k + 40); bulge = np.maximum(bulge, ss(d, 0, .7)); q = blob(g[0] + g[2] * .35, g[1] - g[3] * .3, g[2] * .62, g[3] * .50, g[4] + .3, 1.5, k + 41); m1 = np.maximum(m1, ss(q, 0, .03)); m2 = np.maximum(m2, ss(q, .55, .60) * g[5])
    m2 = np.minimum(m2, m1); col = lerp(white, mud * (.72 + .56 * n_fine)[..., None], m1); col = lerp(col, bc, m2); hgt = 1. + wh + bulge * .55 * (1 - m1); hgt = lerp(hgt, .62 + (mudh - .5) * .35 + bulge * .2, m1); hgt = lerp(hgt, bh * .55, m2)
    up = np.roll(1 - m1, int(.007 * PPM), 0); up[:4] = 0; ov = np.clip(blur(up, .004) - (1 - m1), 0, 1) * m1 * ss(noise(S, .11, 4, .6, seed + 91), .40, .66); col = col * (1 - .34 * ov)[..., None]; rim = np.clip(blur(m1, .006) - m1, 0, 1) * (1 - m1) * ss(noise(S, .16, 4, .6, seed + 92), .5, .7); hgt = hgt + rim * .07; sf = ss(noise(S, .20, 4, .6, seed + 93), .36, .60); hgt = lerp(blur(hgt, .0085), hgt, sf * (1 - .55 * ss(blur(m1, .02) * (1 - blur(m1, .02)) * 4, .3, .9) * (1 - sf))); col = lerp(col, col * np.array([.74, .73, .62], 'f4'), m1 * (1 - ss(z, .3, .9)) * .6); drool = blur(np.roll(m1, int(.10 * PPM), 0), .03) * (1 - m1) * ss(st, .4, .7); col = lerp(col, col * np.array([.80, .70, .54], 'f4'), np.clip(drool, 0, 1) * .45)                  # 剥落处往下流的泥水印
    # --- 水泥：墙裙、补丁、补裂缝 ---
    cem = tone(load('scuffed_cement', 'diff', 1.5, S, seed=seed + 5), (.275, .272, .255), .15, 1.3); cemh = load('scuffed_cement', 'disp', 1.5, S, seed=seed + 5)
    def cement(m, k, sd, thin=None):
        nonlocal col, hgt, m1, m2
        ang = (noise(S, (.07, .7), 3, .6, seed + sd) * .6 + noise(S, (.5, .06), 3, .6, seed + sd + 1) * .4); cc = cem * (k * (.78 + .38 * ang))[..., None]; cc = lerp(cc, cc * .36, np.clip(black * .9 + dk * .9, 0, 1)); cc = lerp(cc, cc * np.array([.60, .60, .51], 'f4'), wet * .65); wearw = ss(warpn(S, .30, seed + sd + 2, .1), .62, .74) * .55; cc = lerp(cc, np.array([.52, .505, .45], 'f4') * (.8 + .4 * n_mid)[..., None], wearw); mm = m if thin is None else m * thin; col = lerp(col, cc, mm); hgt = lerp(hgt, 1.05 + (cemh - .5) * .16 + (ang - .5) * .12, m); m1 = m1 * (1 - m); m2 = m2 * (1 - m)
    for k, (kind, *g) in enumerate(ev):
        if kind == 'cement': d = blob(*g[:5], .8, k + 60); cement(ss(d, 0, .03), g[5], 100 + k * 5, .35 + .65 * ss(d + (n_fine - .5) * .6, .05, .5))
        if kind == 'skirt':                                                                       # u0,u1,高：老水泥墙裙，上口手工抹的不直，掉了几块
            zt = g[2] + .020 * np.sin(xx * 1.7 + seed) + .030 * (noise(S, (3., .5), 4, .6, seed + 80) - .5); m = (1 - ss(z, zt, zt + .006)) * ss(xx, g[0] + .1 * (n_mid - .5), g[0] + .1 * (n_mid - .5) + .008) * (1 - ss(xx, g[1], g[1] + .008)); gone = ss(warpn(S, .5, seed + 81, .18) + .10 * ss(z, zt - .25, zt) * (n_mid > .5), .66, .672); cement(m * (1 - gone), g[3], 140, None)
        if kind == 'seam':                                                                        # 沿裂缝抹的一道水泥
            P = np.array(g[0], 'f4'); u = np.interp(z[:, 0], P[::-1, 1], P[::-1, 0]) if P[0, 1] > P[-1, 1] else np.interp(z[:, 0], P[:, 1], P[:, 0]); d = np.abs(xx - u[:, None] - .05 * (n_mid - .5)); wd = g[1] * (.55 + .9 * noise(S, (.35, 3.), 3, .6, seed + 90)); inz = ss(z, P[:, 1].min(), P[:, 1].min() + .02) * (1 - ss(z, P[:, 1].max() - .02, P[:, 1].max())); cement(ss(wd + (n_fine - .5) * .03 - d, 0, .010) * inz, g[2], 160)
    # --- 裂缝 ---
    ck = cracks(S, int(L * 1.3), seed + 30) * (1 - m2); col = lerp(col, col * .30, np.clip(ck * .85, 0, 1)); hgt = hgt - ck * .28 * (1 - m1); halo = blur(ck, .012) * 2.2; col = lerp(col, col * .72, np.clip(halo, 0, .8) * .5)
    # --- 青苔：灰绿、发黑，不要鲜绿 ---
    ms = tone(load('concrete_moss', 'diff', 1.3, S, seed=seed + 6), (.060, .062, .034), .35, 1.5); mh = load('concrete_moss', 'disp', 1.3, S, seed=seed + 6); g = ss(noise(S, .30, 6, .66, seed + 19) + .34 * (1 - ss(z, 0., .40)) - .24 * ss(z, .20, .75) + .10 * m1 * (1 - ss(z, .2, .6)) + .12 * ck, .70, .94) * green; g2 = ss(noise(S, .5, 5, .6, seed + 21) + .10 * ss(z, 1.75, 2.1), .72, .86) * .28 * green * ss(z, 1.5, 2.05); g = np.clip(np.maximum(g, g2), 0, .88); col = lerp(col, ms, g * (.55 + .45 * n_fine)); hgt = hgt + g * (mh - .3) * .22
    algae = (1 - ss(z, .12 + .4 * n_mid, .45 + .5 * n_mid)) * ss(n_big, .30, .7) * .45 * green; col = lerp(col, col * np.array([.76, .82, .60], 'f4'), algae)
    # --- 溅上来的泥点、墙脚积土、细颗粒 ---
    mu = ss(noise(S, .012, 2, .6, seed + 22), .60, .75) * (1 - ss(z, .05, .42)) * ss(n_mid, .3, .6); col = lerp(col, np.broadcast_to(np.array([.17, .125, .08], 'f4'), col.shape), mu * .55); foot = 1 - ss(z, .0, .05 + .08 * n_mid); col = lerp(col, np.broadcast_to(np.array([.12, .10, .068], 'f4'), col.shape) * (.6 + .8 * n_fine)[..., None], foot * .75)
    for k, (kind, *g) in enumerate(ev):
        if kind == 'chalk': cm = chalk(S, g[0], g[1], seed + k); col = lerp(col, np.array(g[2], 'f4') * np.ones(3, 'f4') if np.ndim(g[2]) == 0 else np.array(g[2], 'f4'), cm * (1 - m1) * (.35 + .65 * n_fine) * g[3])
    col = col * (1 + (noise(S, .008, 2, .7, seed + 23) - .5) * .16)[..., None]; rough = np.clip(.88 + .06 * (n_fine - .5) - .12 * wet * (1 - m1), 0, 1); return np.clip(col, .004, .80), np.clip(hgt, 0, 1.6) / 1.6, rough

def chalk(S, u, zc, seed):
    """小孩拿粉笔、碎瓦片在墙上画的：太阳、房子、几个数字"""
    r = np.random.default_rng(seed); m = np.zeros(S, 'f4'); h = S[0]; pt = lambda x, y: (int((u + x + r.normal(0, .004)) * PPM * 8), int((h - 1 - (zc + y + r.normal(0, .004) + .02) * PPM) * 8))
    def ln(P, c=False):
        P = [pt(*p) for p in P]; P = P + P[:1] if c else P; [cv2.line(m, a, b, float(r.uniform(.6, 1)), int(r.integers(1, 3)), cv2.LINE_AA, 3) for a, b in zip(P, P[1:])]
    ln([(0, 0), (.30, .01), (.29, .20), (.01, .21)], True); ln([(-.03, .20), (.15, .34), (.33, .205)]); ln([(.11, .0), (.115, .12), (.18, .115), (.18, .01)]); ln([(.215, .10), (.27, .10), (.27, .155), (.215, .155)], True); ln([(.50 + .055 * np.cos(a), .36 + .055 * np.sin(a)) for a in np.linspace(0, 6.6, 14)]); [ln([(.50 + .075 * np.cos(a), .36 + .075 * np.sin(a)), (.50 + .115 * np.cos(a), .36 + .115 * np.sin(a))]) for a in np.linspace(0, 6.28, 9)[:-1]]
    ln([(.46, .02), (.465, .13)]); ln([(.52, .115), (.555, .13), (.575, .10), (.52, .02), (.58, .02)]); ln([(.63, .12), (.675, .125), (.65, .075), (.68, .05), (.64, .015)]); return cv2.GaussianBlur(m, (0, 0), .7)

def save(name, col, hgt, step=1536):
    h, w = hgt.shape; n = int(np.ceil(w / step)); out = []
    ed = np.linspace(0, w, n + 1).round().astype(int)
    for i in range(n):
        a, b = max(0, ed[i] - 2), min(w, ed[i + 1] + 2)
        cv2.imwrite(f'{O}/{name}_{i}_c.jpg', (l2s(col[:, a:b])[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 94]); cv2.imwrite(f'{O}/{name}_{i}_h.png', (hgt[:, a:b] * 65535).astype('u2'))
        out.append((a / w, b / w))
    np.savez_compressed(f'{O}/{name}.npz', spans=np.array(out), hgt=cv2.resize(blur(hgt, .004), (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype('f2'), H=H)
    cv2.imwrite(f'{R}/scene/work/yard/_prev_{name}.jpg', (l2s(cv2.resize(col, (1900, int(1900 * h / w)), interpolation=cv2.INTER_AREA))[..., ::-1] * 255).astype('u1'))
    print(name, n, '片', (w, h), 'mean', col.mean((0, 1)).round(3))

W = {  # u 从左到右 = 站在院子里面对墙的左到右（米）
 # 西墙：u=0 是南头（y=-9.5），u=10.4 是北头。晾衣竿右边看得见的是 u 5.4–7.8；太阳直晒
 'wall_w': dict(L=10.4, seed=101, damp=.95, spall=.8, stain=.85, green=.75, chips=.45, ev=(('skirt', 5.15, 10.4, .60, 1.05), ('flake', 6.75, 1.30, .62, .30, .25), ('flake', 3.3, 1.45, .75, .22, -.2), ('hollow', 4.35, .95, .62, .40, .2, .8), ('spall', 1.55, .42, .85, .30, .05, .62), ('spall', 8.9, 1.62, .34, .13, .5, 0.), ('damp', 1.0, 4.6, .16))),
 # 东墙：u=0 是北头（y=.9），u=10.4 是南头；全在阴影里，下半截被柴堆农具挡住
 'wall_e': dict(L=10.4, seed=202, damp=1.2, spall=.85, stain=1.25, green=1.0, chips=.5, ev=(('flake', 3.1, 1.62, 1.05, .24, .06), ('seam', ((5.05, 2.05), (5.22, 1.55), (5.12, 1.1), (5.35, .6), (5.3, .1)), .055, .95), ('spall', 7.75, .62, .55, .62, -.5, .55), ('cement', 6.55, 1.42, .42, .22, .3, 1.0), ('spall', 1.55, .30, .7, .22, .1, .45), ('hollow', 9.2, 1.30, .50, .36, -.3, .5), ('damp', 5.6, 8.4, .22))),
 # 南墙：u=0 是东头（x=6.4），u=12.8 是西头，院门在 u 10.7–12.0；从门口、檐下看见的主要是 u 4.5–10
 'wall_s': dict(L=12.8, seed=303, damp=1.12, spall=.85, stain=1.1, green=.95, chips=.5, ev=(('spall', 3.55, .34, 1.05, .34, .06, .62), ('flake', 5.35, 1.46, .50, .20, .5), ('cement', 9.75, .42, .62, .40, .1, 1.0), ('flake', 8.55, 1.60, .70, .14, -.08), ('damp', 5.6, 8.0, .20), ('spall', 7.75, .16, .62, .11, .0, .3), ('chalk', 6.30, .86, (.74, .73, .68), 1.), ('hollow', 1.5, 1.35, .40, .28, .5, .4)))}
if __name__ == '__main__':
    for k in sys.argv[1:] or list(W): c, hh, ro = make(k, **W[k]); save(k, c, hh)
