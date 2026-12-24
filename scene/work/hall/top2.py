"""八仙桌桌面（第二版，可按窗口画）：整张 2048 铺全桌；靠镜头的半张另画两块 2048（相当于全桌 4096，0.23 毫米一个像素）。
同一套噪声场，两种分辨率对得上。图的上边=北（靠镜头），左边=西，0.96 米见方。高度图 0.5=基准，满幅 4 毫米。
python top2.py full|L|R"""
import sys; from paint import *
CUTS = [.076, .2885, .4745, .6995, .884]
class T:
    def __init__(s, S, x0, y0, W, H, pad):
        s.S, s.pad, s.sc, s.PX = S, pad, S / 2048., S / .96; s.X, s.Y = np.meshgrid(np.arange(x0 - pad, x0 + W + pad, dtype='f4'), np.arange(y0 - pad, y0 + H + pad, dtype='f4')); s.h, s.w = s.X.shape; s.ox, s.oy = x0 - pad, y0 - pad; s.U, s.V = s.X / S, s.Y / S; s.xm, s.ym = s.X / s.PX, s.Y / s.PX; s.RU, s.RV = (S - 1 - s.Y) / S, s.X / S; s.nst = {}
        q = (np.arange(384, dtype='f4') + .5) / 384; s.u0, s.v0 = np.meshgrid(q, q)
    def _vn(s, cy, cx, seed, U, V):
        cy, cx = max(2, cy), max(2, cx); g = rng(seed).standard_normal((int(cy) + 4, int(cx) + 4)).astype('f4'); f = lambda u, v: cv2.remap(g, (u * cx + (g.shape[1] - cx) / 2 - .5).astype('f4'), (v * cy + (g.shape[0] - cy) / 2 - .5).astype('f4'), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); k = (round(cy, 2), round(cx, 2), seed)
        if k not in s.nst: a = f(s.u0, s.v0); s.nst[k] = (float(a.mean()), float(a.std()) + 1e-6)
        m, d = s.nst[k]; return (f(U, V) - m) / d
    def vn(s, cy, cx, seed): return s._vn(cy, cx, seed, s.U, s.V)
    def fbm(s, cells, seed, oct=5, rough=.55, st=1., rot=False):
        def go(U, V):
            o = np.zeros(U.shape, 'f4'); a = 1.
            for k in range(oct):
                cx = cells * 2 ** k; cy = cx / st
                if cx > s.S / 1.5: break
                o += a * s._vn(cy, cx, seed + 17 * k, U, V); a *= rough
            return o
        k = ('f', cells, seed, oct, rough, st)
        if k not in s.nst: a = go(s.u0, s.v0); s.nst[k] = (float(a.mean()), float(a.std()) + 1e-6)
        m, d = s.nst[k]; return (go(s.RU, s.RV) if rot else go(s.U, s.V)) / d - m / d
    def along(s, cells, seed, st, oct=5, rough=.55): return np.where(s.vert, s.fbm(cells, seed, oct, rough, st), s.fbm(cells, seed + 999, oct, rough, st, True))
    def full(s, c): return np.ones((s.h, s.w, 3), 'f4') * np.array(c, 'f4')
    def bl(s, a, q): return blur(a, q * s.sc)
    def strokes(s, segs, k=1):
        im = np.zeros((s.h, s.w), 'f4')
        for (x0, y0, x1, y1, wd, v) in segs:
            p = [int((a * s.PX - o) * 8) for a, o in ((x0, s.ox), (y0, s.oy), (x1, s.ox), (y1, s.oy))]
            if max(p[0], p[2]) < 0 or max(p[1], p[3]) < 0 or min(p[0], p[2]) > s.w * 8 or min(p[1], p[3]) > s.h * 8: continue
            t = np.zeros((1, 1)); cv2.line(im, (p[0], p[1]), (p[2], p[3]), float(v), max(1, int(round(wd * k))), cv2.LINE_AA, 3)
        return im
    def win(s, x, y, rad):
        x0, x1 = [int(np.clip((a * s.PX) - s.ox, 0, s.w)) for a in (x - rad, x + rad)]; y0, y1 = [int(np.clip((a * s.PX) - s.oy, 0, s.h)) for a in (y - rad, y + rad)]
        return None if x1 - x0 < 5 or y1 - y0 < 5 else (slice(y0, y1), slice(x0, x1))
def paint(S, x0, y0, W, H, pad):
    t = T(S, x0, y0, W, H, pad); X, Y, U, V, xm, ym, PX = t.X, t.Y, t.U, t.V, t.xm, t.ym, t.PX; FR = .076 * PX; cx = [c * PX for c in CUTS]; one = lambda c: t.full(c)
    ced = ph('japanese_cedar_planks'); cedh = ph('japanese_cedar_planks', 'disp'); b0 = [(20, 330), (345, 665), (680, 1000), (1010, 1330), (1350, 1665), (1690, 2020)]
    def plank(k, w, a_, l_, flip, off):
        """a_: 横向像素（0..w），l_: 顺纹像素（0..S）"""
        a, b = b0[k]; a += 12; b -= 12; q = (w - 1 - a_) if flip & 1 else a_; sx = a + (q + .5) / w * (b - a) - .5; sy = (l_ + .5) / S * 2048 - .5; sy = 2047 - sy if flip & 2 else sy; sy = (sy - off) % 2048; mx, my = np.clip(sx, a, b - 1).astype('f4'), sy.astype('f4'); return cv2.remap(ced, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP), cv2.remap(cedh, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    wood = np.zeros((t.h, t.w, 3), 'f4'); dh = np.zeros((t.h, t.w), 'f4'); pid = np.zeros((t.h, t.w), 'i4')
    for i in range(4):
        m = (X >= cx[i] - (99999 if i == 0 else 0)) & (X < cx[i + 1] + (99999 if i == 3 else 0)); s, d = plank([4, 0, 3, 1][i], cx[i + 1] - cx[i], X - cx[i], Y, [1, 2, 0, 3][i], [300, 900, 1500, 200][i]); wood[m] = s[m]; dh[m] = d[m]; pid[m] = i + 1
    mt = np.minimum(np.minimum(X, S - 1 - X), np.minimum(Y, S - 1 - Y)); west, east = (X < FR) & (X <= Y) & (X <= S - 1 - Y), (S - 1 - X < FR) & (S - 1 - X <= Y) & (S - 1 - X <= S - 1 - Y); north, south = (Y < FR) & ~west & ~east, (S - 1 - Y < FR) & ~west & ~east; t.vert = vert = ~(north | south); fw = FR + 2
    for k, (msk, pk, fl, a_, l_) in enumerate([(west, 2, 0, X, Y), (east, 5, 1, X - (S - fw), Y), (north, 4, 2, fw - 1 - Y, X), (south, 0, 1, fw - 1 - (Y - (S - fw)), X)]):
        if msk.any(): s, d = plank(pk, fw, a_, l_, fl, 500 * k + 100); wood[msk] = s[msk]; dh[msk] = d[msk]; pid[msk] = 10 + k
    del s, d; wh = dh - t.bl(dh, 30); g = lum(wood); g = g / (t.bl(g, 60) + 1e-3); del wood, dh; base = np.array([.470, .338, .228], 'f4') * (np.clip(g, .35, 1.4)[..., None] ** np.array([1.35, 1.6, 1.8], 'f4'))
    for k, c in {1: (1.02, 1., .97), 2: (.93, .95, .98), 3: (1.06, 1.02, .96), 4: (.97, .95, .92), 10: (.9, .9, .9), 11: (.95, .93, .9), 12: (1., .97, .93), 13: (.9, .9, .92)}.items(): base[pid == k] *= np.array(c, 'f4')
    wt = lum(ph('wood_table_worn')); sm_ = lambda a, b: cv2.remap(wt, (a % 2048).astype('f4'), (b % 2048).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); wl = np.where(vert, sm_((S - 1 - Y) / S * 3700, U * 3700), sm_(U * 3700, V * 3700)); wl = wl / t.bl(wl, 90)
    base *= np.clip(.45 + .55 * wl, .5, 1.5)[..., None]; oil = t.fbm(5, 11, 6, .6); base = lerp(base, base * np.array([.70, .62, .54], 'f4'), sstep(oil, -.6, 1.5) * .85); dry = sstep(t.fbm(7, 12, 6, .6), .5, 2.) * .6; base = lerp(base, lum(base)[..., None] * np.array([1.10, 1.05, .98], 'f4') + .035, dry); del dry, oil
    # 漆
    lac = one((.258, .112, .082)); n2 = t.along(26, 22, 7.); lac = lerp(lac, one((.172, .090, .072)), sstep(t.fbm(4, 21, 6, .55), -.9, 1.2)); lac = lerp(lac, one((.355, .190, .130)), sstep(n2, .7, 2.6) * .55); lac *= np.clip(.5 + .5 * wl, .55, 1.45)[..., None] * np.clip(.72 + .28 * g, .6, 1.2)[..., None]
    lobe = lambda a, b, rx, ry: np.exp(-(((U - a) / rx) ** 2 + ((V - b) / ry) ** 2)); use = 1.05 * lobe(.50, .0, .33, .20) + .80 * lobe(.47, 1., .30, .17) + .85 * lobe(0., .52, .17, .30) + .72 * lobe(1., .46, .16, .28) + .28 * lobe(.42, .55, .28, .25); edge = np.clip(np.minimum(np.minimum(U, 1 - U), np.minimum(V, 1 - V)), 0, 1) * .96; use += .75 * np.exp(-(edge / .011) ** 1.3); seam = np.min([np.abs(X - c) for c in cx], 0) / PX; ins = mt > FR; use -= .22 * np.exp(-(seam / .006) ** 2) * ins
    st = t.along(40, 31, 14., 6, .6); wn = t.fbm(6, 32, 8, .62); wr = use * 1.45 + .24 * wn + .30 * st + .16 * np.clip((g - 1) * 6, -2, 2) - .72; q = 1 / t.sc ** .6; bare = sstep(wr, .055 - .105 * q, .055 + .105 * q); half = sstep(wr, -.40, .02); fl = sstep(t.along(110, 33, 4., 4, .6), 2.1, 2.5) * (1 - bare) * sstep(wr, -.85, -.2); bare = np.maximum(bare, fl); del fl
    col = lerp(lac, lac * np.array([1.45, 1.42, 1.32], 'f4') + np.array([.03, .022, .016], 'f4'), half * .75); col = lerp(col, base, bare); col *= (1 - .30 * np.clip(np.clip(t.bl(bare, 5) - bare, 0, 1) * 2, 0, 1))[..., None]; del lac, base
    h = wh * .85 * (.35 + .65 * bare) + .055 * t.bl(1 - bare, 1.0) + .010 * t.fbm(90, 41, 4) * (1 - bare) + .05 * t.fbm(9, 42, 4) + .012 * (wl - 1) * 3
    rough = lerp(.355 + .050 * t.fbm(30, 51, 5) + .035 * t.fbm(120, 52, 4), .50 + .07 * st + .03 * t.fbm(150, 53, 4) - .05 * use, bare); rough += .07 * half * (1 - bare) - .05 * (wl - 1); r = rng(7)
    def ring(x, y, rad, wd, arc, seed):
        dx, dy = xm - x, ym - y; d = np.hypot(dx, dy); a = np.arctan2(dy, dx); k = rng(seed); n = sum(np.cos(a * f + k.uniform(0, 6.3)) / f for f in (1, 2, 3, 5)); rr = rad * (1 + .012 * n); br = .65 + .35 * np.clip(t.fbm(60, seed + 9, 3), -1.5, 1.2); return np.exp(-((d - rr) / wd) ** 2) * sstep(n + arc, -.3, .5) * br, sstep(rr - d, 0, wd * 1.5)
    for i, (x, y, rad, wd, arc, dk) in enumerate([(.452, .038, .041, .0021, .9, .70), (.478, .058, .041, .0016, .2, .55), (.30, .052, .037, .0018, .6, .6), (.365, .385, .042, .0021, .9, .70), (.335, .418, .042, .0017, .3, .55), (.415, .300, .036, .0017, .8, .6), (.300, .330, .046, .0022, .2, .55), (.875, .105, .040, .0019, .8, .65), (.900, .245, .038, .0017, .4, .55), (.070, .060, .039, .0019, .7, .65), (.100, .150, .040, .0016, .1, .5),
                                                  (.150, .205, .040, .0019, .9, .55), (.178, .232, .040, .0016, .2, .45), (.52, .085, .043, .0020, .5, .55), (.545, .110, .043, .0015, -.1, .45), (.835, .125, .038, .0018, .7, .5), (.66, .245, .034, .0014, .6, .5), (.42, .19, .036, .0016, .9, .45), (.335, .215, .041, .0019, .8, .6), (.362, .247, .041, .0014, .1, .42), (.70, .345, .036, .0013, .9, .5), (.735, .318, .036, .0011, -.2, .4), (.575, .47, .046, .002, .7, .42), (.18, .455, .039, .0014, .3, .45), (.80, .66, .047, .0018, .5, .4), (.255, .73, .041, .0015, .2, .38), (.60, .80, .036, .0014, .6, .4)]):
        if x + rad * 1.3 < xm.min() or x - rad * 1.3 > xm.max() or y - rad * 1.3 > ym.max() or y + rad * 1.3 < ym.min(): continue
        e, f = ring(x, y, rad, wd * .8, arc, 100 + i); col *= (1 - dk * e)[..., None] * (1 - .05 * f)[..., None]; rough += .17 * e - .05 * f; h += .02 * e
    for i, (x, y, rad, wd, arc, am) in enumerate([(.590, .046, .047, .0075, .9, .62), (.385, .345, .050, .008, .8, .66), (.905, .165, .046, .007, .9, .60), (.135, .045, .050, .008, .6, .5), (.330, .470, .056, .010, .4, .5), (.575, .195, .055, .009, .8, .56), (.285, .125, .049, .008, .5, .5), (.755, .075, .046, .007, .9, .45), (.44, .335, .058, .009, .9, .5), (.655, .60, .066, .011, .5, .38), (.25, .30, .052, .007, .3, .30), (.79, .20, .050, .008, .6, .34), (.42, .70, .060, .010, .2, .3)]):
        if x + rad * 1.4 < xm.min() or x - rad * 1.4 > xm.max() or y - rad * 1.4 > ym.max() or y + rad * 1.4 < ym.min(): continue
        e, f = ring(x, y, rad, wd, arc, 200 + i); m = np.clip(e * am + f * am * .30 * (.6 + .4 * np.clip(wn, -1, 1)), 0, 1) * (.35 + .65 * (1 - bare)); col = lerp(col, one((.60, .53, .47)), m * .62); rough += .28 * m
    e, f = ring(.615, .165, .088, .006, -.1, 301); m = np.clip(e * .75 + f * .12, 0, 1) * np.clip(.7 + .3 * wn, 0, 1); col = lerp(col, one((.085, .058, .048)), m); rough += .12 * m
    for (x, y, a) in [(.905, .30, .3), (.052, .665, 1.4), (.32, .925, .1), (.655, .020, 1.5), (.245, .016, 1.2)]:
        w_ = t.win(x, y, .03)
        if w_ is None: continue
        dx, dy = xm[w_] - x, ym[w_] - y; u = dx * np.cos(a) + dy * np.sin(a); v = -dx * np.sin(a) + dy * np.cos(a); m = np.exp(-((u / .010) ** 2 + (v / .0034) ** 2) ** 1.6); m2 = np.exp(-((u / .015) ** 2 + (v / .006) ** 2)); col[w_] = lerp(col[w_], np.ones(m.shape + (3,), 'f4') * np.array([.05, .036, .03], 'f4'), np.clip(m * .9 + m2 * .35, 0, 1)); h[w_] -= .16 * m; rough[w_] += .2 * m
    for i, (x, y, rad, c, am) in enumerate([(.215, .046, .010, (.07, .08, .14), .7), (.232, .058, .004, (.07, .08, .14), .7), (.520, .030, .013, (.10, .065, .045), .55), (.700, .050, .017, (.10, .065, .045), .45), (.330, .30, .016, (.10, .065, .045), .5), (.420, .43, .021, (.11, .075, .05), .45), (.930, .09, .012, (.10, .065, .045), .5), (.845, .515, .012, (.08, .08, .13), .55), (.862, .53, .0045, (.08, .08, .13), .6), (.21, .60, .026, (.10, .06, .04), .45), (.52, .275, .019, (.10, .06, .04), .38), (.40, .46, .015, (.11, .07, .045), .35), (.69, .73, .03, (.12, .075, .05), .35)]):
        w_ = t.win(x, y, rad * 2)
        if w_ is None: continue
        d = np.hypot(xm[w_] - x, ym[w_] - y) + .0035 * t._vn(60, 60, 400 + i, U[w_], V[w_]) * (rad / .015) ** .5; m = sstep(rad - d, 0, .0012) * (.70 + .30 * sstep(d, rad * .55, rad)); col[w_] = lerp(col[w_], np.ones(m.shape + (3,), 'f4') * np.array(c, 'f4'), m * am); rough[w_] += .05 * m
    seg, seg2, seg3 = [], [], []
    for (mx, my, a0, n, sp) in [(.410, .036, .25, 34, .05), (.360, .335, -.6, 22, .055), (.880, .20, 1.1, 18, .045), (.115, .085, -.3, 16, .04), (.395, .16, .35, 26, .05), (.70, .235, -.5, 15, .045), (.17, .37, 1.35, 12, .035), (.62, .82, .2, 12, .05)]:
        for _ in range(n): x, y = mx + r.normal(0, sp), my + r.normal(0, sp * .6); a = a0 + r.normal(0, .13); L = r.uniform(.012, .06); dx, dy = np.cos(a) * L / 2, np.sin(a) * L / 2; seg.append((x - dx, y - dy, x + dx, y + dy, r.choice([1, 1, 2]), r.uniform(.45, 1)))
    for _ in range(300): x, y = r.uniform(0, .96, 2); a = r.normal(1.57, .5) if r.random() < .6 else r.uniform(0, 3.14); L = r.exponential(.05) + .01; dx, dy = np.cos(a) * L / 2, np.sin(a) * L / 2; seg2.append((x - dx, y - dy, x + dx, y + dy, 1, r.uniform(.2, .9)))
    for _ in range(9000): x, y = r.uniform(0, .96, 2); a = r.uniform(0, 3.14); L = r.exponential(.016) + .003; dx, dy = np.cos(a) * L / 2, np.sin(a) * L / 2; seg3.append((x - dx, y - dy, x + dx, y + dy, 1, r.uniform(.1, .7)))
    s1, s2, s3 = t.strokes(seg), t.strokes(seg2), t.strokes(seg3); light, drk = one((.58, .47, .36)), one((.07, .048, .038)); col = lerp(col, drk, s1 * .72); h += -.22 * s1 + .05 * np.clip(t.bl(s1, 1.6) * 2 - s1, 0, 1); rough += .1 * s1; col = lerp(col, light, s2 * .62 * (1 - .6 * bare)); col = lerp(col, drk, s2 * .50 * bare); h -= .10 * s2; rough += .20 * s2; h -= .02 * s3; rough += .15 * s3; col = lerp(col, light, s3 * .24 * (1 - bare)); col = lerp(col, drk, s3 * .20 * bare); del light, drk, s1, s2, s3
    for _ in range(70):          # 桌沿磕掉的漆
        sd = r.integers(4); q = r.uniform(.0015, .0065); t_ = r.uniform(.02, .94); o_ = r.uniform(0, .004); x, y = ((t_, o_), (t_, .96 - o_), (o_, t_), (.96 - o_, t_))[sd]; dark = r.random() < .35; w_ = t.win(x, y, .016)
        if w_ is None: continue
        d = np.hypot(xm[w_] - x, ym[w_] - y) + q * .4 * t._vn(190, 190, 900 + _, U[w_], V[w_]); m = sstep(q - d, 0, .0008); col[w_] = lerp(col[w_], np.ones(m.shape + (3,), 'f4') * np.array((.11, .072, .055) if dark else (.46, .345, .24), 'f4'), m * .8); h[w_] -= .30 * m; rough[w_] += .12 * m
    for _ in range(150):         # 磕碰坑
        x, y = r.uniform(0, .96, 2); q = r.uniform(.0010, .0046); a = r.uniform(0, 3.14); dp, dk = r.uniform(.12, .38), r.random(); w_ = t.win(x, y, .02)
        if w_ is None: continue
        dx, dy = xm[w_] - x, ym[w_] - y; u = dx * np.cos(a) + dy * np.sin(a); v = -dx * np.sin(a) + dy * np.cos(a); m = np.exp(-((u / q) ** 2 + (v / q / .6) ** 2) ** 1.3); h[w_] -= dp * m; col[w_] *= (1 - .45 * m * dk)[..., None]
    for (x, y0_, L, wd) in [(.225, .0, .15, 1.6), (.545, .70, .27, 2.2), (.665, .02, .10, 1.4), (.375, .83, .13, 1.4), (.815, .10, .12, 1.2), (.365, .05, .34, 1.5), (.610, .075, .22, 1.3)]:
        n = 90; u = np.linspace(0, 1, n); yy = y0_ + u * L; xx = x + .0022 * np.cumsum(r.normal(0, .30, n)) / 3; im = np.zeros((t.h, t.w), 'f4')
        for k in range(n - 1): cv2.line(im, (int((xx[k] * PX - t.ox) * 8), int((yy[k] * PX - t.oy) * 8)), (int((xx[k + 1] * PX - t.ox) * 8), int((yy[k + 1] * PX - t.oy) * 8)), 1., max(1, int(round(wd * t.sc * .8 * np.sin(np.pi * min(1, .12 + u[k] * .9)) * 1.4))), cv2.LINE_AA, 3)
        im *= ins; col = lerp(col, one((.03, .022, .018)), im * .92); h -= .75 * im; rough += .2 * im
    fram = np.abs(mt - FR) / PX; mit = np.minimum(np.abs(X - Y), np.abs(X + Y - S)) / PX / 1.414; mit = np.where(mt < FR, mit, 9); vv = 1 + .35 * np.clip(t.fbm(24, 61, 5), -1.5, 2)
    for d, wd, am in ((seam + (~ins) * 9., .0022, .85), (fram, .0026, .9), (mit, .0009, .85)): m = np.exp(-(d / (wd * vv)) ** 2); col = lerp(col, one((.050, .040, .034)), m * am); rough += .22 * m; h -= .10 * np.exp(-(d / .0013) ** 2)
    rough -= .10 * np.exp(-(edge / .007) ** 1.4) * bare; sm = np.zeros((t.h, t.w), 'f4')
    for i, (x, y, r0, r1, a0, a1, am) in enumerate([(.55, -.18, .15, .62, .5, 2.7, 1.), (.36, -.22, .30, .75, .7, 2.3, .8), (-.15, .5, .12, .55, -1.1, 1.2, .8), (1.1, .55, .15, .5, 2.0, 4.2, .7), (.5, 1.15, .2, .7, -2.6, -.5, .7)]):
        dx, dy = xm - x, ym - y; R = np.hypot(dx, dy); A = np.arctan2(dy, dx); A = np.where(A < a0 - 1.5, A + 6.283, A); mR = (R - r0) / (r1 - r0); src = (vnoise(512, 4096, 6, 420, 500 + i) * .55 + vnoise(512, 4096, 10, 130, 520 + i) * .55 + vnoise(512, 4096, 5, 1100, 540 + i) * .35).astype('f4'); tex = cv2.remap(src, (np.clip(mR, 0, 1) * 4095).astype('f4'), (np.clip((A - a0) / (a1 - a0), 0, 1) * 511).astype('f4'), cv2.INTER_LINEAR); sm += am * sstep(mR, 0, .12) * sstep(1 - mR, 0, .2) * sstep(A - a0, 0, .35) * sstep(a1 - A, 0, .35) * tex
    rough += .030 * sm * (1 - .3 * bare); h += .0016 * sm
    # 一层薄灰，偏冷：抹布擦过的弧里薄，缝边、角落、远处、常年压东西的边上厚
    film = np.clip(.40 + .20 * t.fbm(5, 72, 6, .62) + .16 * t.fbm(34, 73, 6, .65) + .40 * sstep(V, .40, 1.) + .30 * np.exp(-seam / .010) * ins + .35 * np.exp(-np.abs(mt - FR) / PX / .010) - .26 * use, 0, 1) * np.clip(1 - .46 * np.clip(sm, -.6, 1.6), .15, 1.3); film = np.clip(film, 0, 1); gr = t.fbm(420, 75, 2, .7); gd = lerp(one((.415, .405, .395)), one((.265, .245, .225)), sstep(t.fbm(9, 74, 4), -.6, 1.)); col = lerp(col, gd, film * np.clip(.40 + .10 * gr, .1, .7)); rough += .20 * film + .03 * film * gr; h += .006 * film * gr; rough += .055 * sm * (.4 + film); del gd
    for i in range(64):
        x, y = r.uniform(.02, .94, 2); q = r.uniform(.0018, .0085) * (1 if i > 9 else 1.8); el, rg = r.uniform(.7, 1.2), r.uniform(.14, .26); w_ = t.win(x, y, .03)
        if w_ is None: continue
        d = np.hypot((xm[w_] - x) * el, ym[w_] - y) + q * .22 * t._vn(115, 115, 700 + i, U[w_], V[w_]); m = sstep(q - d, 0, .0007); ed_ = np.exp(-((d - q) / .0006) ** 2); rough[w_] = lerp(rough[w_], np.full_like(d, rg), m * .85); col[w_] *= (1 - .26 * m - .40 * ed_)[..., None]; h[w_] += .015 * m + .02 * ed_
    gre = sstep(t.fbm(11, 71, 6, .62), .2, 1.9); rough -= .10 * gre * (1 - film); col *= (1 - .10 * gre)[..., None]
    for _ in range(46):
        x, y = r.uniform(.02, .94, 2); a = r.uniform(0, 3.14); q = r.uniform(.006, .012); am = r.uniform(-.05, .07); w_ = t.win(x, y, .035)
        if w_ is None: continue
        dx, dy = xm[w_] - x, ym[w_] - y; u = dx * np.cos(a) + dy * np.sin(a); v = -dx * np.sin(a) + dy * np.cos(a); m = np.exp(-((u / q / 1.5) ** 2 + (v / q) ** 2) ** 2); rough[w_] -= am * m * (1 + .5 * np.sin(v * 9000 + 2 * np.sin(u * 700)))        # 指纹的细纹
    dust = sstep(t.fbm(14, 81, 6, .65), .3, 2.2) * sstep(edge, .03, .2); rough += .14 * dust; col = lerp(col, one((.42, .40, .375)), dust * .12); spk = rng(9 + x0 + y0).random((t.h, t.w)).astype('f4'); k = t.sc ** 2
    col = lerp(col, one((.05, .038, .03)), np.clip(blur((spk > 1 - .0010 / k * 1.6).astype('f4') * 6, .9), 0, .8)); col = lerp(col, one((.55, .50, .44)), np.clip(blur((spk < .0006 / k * 1.8).astype('f4') * 5, .8), 0, .6))
    p = pad; c = np.clip(col[p:-p, p:-p], 0, 1); mean = np.array([.285, .185, .14], 'f4'); c = np.clip(mean + (c - mean) * 1.08, .015, 1); return c, np.clip(rough[p:-p, p:-p], .13, .92), .5 + h[p:-p, p:-p] / 4.
for k in (sys.argv[1:] or ['full', 'L', 'R']):
    c, ro, h = paint(2048, 0, 0, 2048, 2048, 100) if k == 'full' else paint(4096, 0 if k == 'L' else 2048, 0, 2048, 2048, 200); n = {'full': 'top', 'L': 'topL', 'R': 'topR'}[k]; save(n + '_col.jpg', c, q=94); save(n + '_rough.png', ro); save(n + '_h.png', h, 16); print(k, 'mean', c.reshape(-1, 3).mean(0), 'rough', ro.mean(), 'h', (h.min() - .5) * 4, (h.max() - .5) * 4, flush=True)
