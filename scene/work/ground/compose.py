"""surface(r)：一块区域的 颜色(线性) 粗糙度 高度 和各种遮罩。"""
from surf import *
import layout as Y0
class T3(np.ndarray): pass      # 带来源名字的颜色层，tone 用整张图的均值，分块才不会有接缝
def bomb(r, name, size, k, disp=True, f=.55):
    """同一张扫描图取两遍（不同转角、位置）按噪声拼，免得看出重复。返回 颜色, 归一高度"""
    m = ss(-.22, .22, fbm(r, f / size * 1.7, 3, 300 + k)); g = np.random.default_rng(k * 7 + 1); a, b = g.uniform(0, 6.28, 2); o = g.uniform(0, 1, (2, 2))
    c = mixc(scan(r, name, 'diff', size, a, o[0]), scan(r, name, 'diff', size * 1.07, b, o[1]), m).view(T3); c.ref = avg(name); h = None
    if disp: h = scan(r, name, 'disp', size, a, o[0]); h = h + (scan(r, name, 'disp', size * 1.07, b, o[1]) - h) * m
    return c, h
_tone = tone
def tone(c, mean, sat=1., con=1.): return _tone(np.asarray(c), mean, sat, con, getattr(c, 'ref', None))
def rect_sd(r, c, half, rot, k):
    u = (r.X - c[0]) * math.cos(rot) + (r.Y - c[1]) * math.sin(rot); v = -(r.X - c[0]) * math.sin(rot) + (r.Y - c[1]) * math.cos(rot); w = min(half) * .16
    u = u + w * fbm(r, 2.2 / min(half) * .4, 4, 40 + k); v = v + w * fbm(r, 2.2 / min(half) * .4, 4, 60 + k); q = np.abs(u) - half[0]; p = np.abs(v) - half[1]; return -(np.hypot(np.maximum(q + .05, 0), np.maximum(p + .05, 0)) - .05 + np.minimum(np.maximum(q + .05, p + .05), 0)), u, v     # 里面为正
def poly_sd(r, P):
    """到多边形的有符号距离，里面为正；离得远就返回 None"""
    if P[:, 0].max() < r.x0 - .1 or P[:, 0].min() > r.x1 + .1 or P[:, 1].max() < r.y0 - .1 or P[:, 1].min() > r.y1 + .1: return None
    Q = np.r_[P, P[:1]]; d = dist(r, [Q], .15); ins = np.zeros(r.X.shape, bool)
    for a, b in zip(Q, Q[1:]):
        if a[1] == b[1]: continue
        ins ^= ((a[1] > r.Y) != (b[1] > r.Y)) & (r.X < (b[0] - a[0]) * (r.Y - a[1]) / (b[1] - a[1]) + a[0])
    return np.where(ins, d, -d)
def soil_base(r):
    """泥地的大起伏（不含细节）"""
    X, Y = r.X, r.Y; dp = dist(r, [Y0.PATHS], 1.2); d2 = dist(r, [Y0.PATH2], 1.); z = -.036 + .02 * fbm(r, .8, 3, 20) + .008 * fbm(r, 3.1, 3, 21)
    z = z - .014 * np.exp(-(dp / .24) ** 2) - .006 * np.exp(-(d2 / .2) ** 2); dt = np.hypot(X - Y0.TREE[0], Y - Y0.TREE[1]); z = z + .05 * np.exp(-(dt / .42) ** 2) * (1 + .5 * fbm(r, 2.5, 3, 22))
    z = z + .03 * ss(.45, .0, 6.4 - np.abs(X)) + .035 * ss(.4, 0, Y + 9.5)                              # 墙根堆高
    bed = np.zeros_like(X)
    for i, (yc, hw, _) in enumerate(Y0.BEDS):
        x0, x1 = Y0.BX; x1 = x1 - .25 * max(0, i - 1); yy = Y - yc - .03 * fbm(r, .9, 2, 23 + i); e = ss(0, .16, X - x0 + .05 * fbm(r, 3, 2, 28)) * ss(0, .16, x1 - X + .06 * fbm(r, 3, 2, 29)); d = ss(-.02, .13, hw + .06 - np.abs(yy)); bed = np.maximum(bed, e * d)
    tx, ty0, ty1 = Y0.TRELLIS; bt = ss(0, .12, .26 - np.abs(X - tx) + .02 * fbm(r, 2.5, 2, 31)) * ss(0, .15, Y - ty0 + .1) * ss(0, .15, ty1 + .1 - Y); bed = np.maximum(bed, bt * .75)
    gard = ss(-6.4, -6.2, X) * ss(-2.3, -2.42, X) * ss(-5.3, -5.45, Y) * ss(-8.6, -8.42, Y)
    z = z + bed * .135 - gard * .012; return z, dp, d2, dt, bed, gard
def surface(r):
    X, Y = r.X, r.Y; ye = np.broadcast_to(Y0.y_edge(X[0])[None], X.shape); side = Y > ye; E = np.stack([Y0.EX, Y0.EY], -1)[::3]
    de = dist(r, [E], .6) * np.where(side, 1, -1); o = {'slabmask': side}; n1 = fbm(r, 1.3, 5, 1); n2 = fbm(r, 6., 4, 2); n3 = fbm(r, 28., 4, 3); fine = fbm(r, 160., 3, 4)
    z, dp, d2, dt, bed, gard = soil_base(r); o.update(path=dp, path2=d2, bed=bed, gard=gard, de=de, tree=dt)
    # ================================================================ 泥地
    A, hA = bomb(r, 'forest_ground_04', 2.6, 1); B, hB = bomb(r, 'brown_mud_dry', 1.3, 2); C, hC = bomb(r, 'grass_path_3', 1.0, 3); D, hD = bomb(r, 'dirt', 1.9, 4); G, hG = bomb(r, 'forest_ground_06', 1.7, 5); S, hS = bomb(r, 'farm_soil', 1.5, 6)
    A = tone(A, (.142, .117, .084), .55); B = tone(B, (.158, .129, .091), .45, .85); C = tone(C, (.186, .157, .114), .6, .9); D = tone(D, (.212, .174, .122), .55); G = tone(G, (.078, .063, .045), .55, .9); S = tone(S, (.096, .076, .053), .45)      # 江南的灰黄褐，不要红
    tread = np.clip(np.exp(-(dp / (.27 + .05 * n1)) ** 2) + .55 * np.exp(-(d2 / .22) ** 2) + .4 * ss(-.4, 0, de) * np.exp(-((X - .4) / .9) ** 2), 0, 1); o['tread'] = tread
    m1 = ss(-.35, .35, n1 + .35 * n2); col = mixc(A, B, m1 * .7); h = hA * .0060 * (1 - m1 * .7) + hB * .0050 * m1 * .7
    mt = ss(.25, .8, tread + .22 * n2); pc = mixc(D, C, ss(-.3, .3, fbm(r, 2.4, 3, 6))); ph = hD * .0016 + hC * .0022; col = mixc(col, pc, mt); h = h * (1 - mt * .8) + ph * mt
    org = np.clip(ss(.0, .7, 1 - tread + .3 * fbm(r, 1.7, 4, 7)) * .55 + .3 * ss(1.6, .3, dt), 0, 1) * (1 - gard); col = mixc(col, G, org * .75); h = h + hG * .0025 * org          # 草底下的黑土
    gm = gard * ss(-.3, .1, .4 + n2 * .3); col = mixc(col, mixc(S, G, ss(-.2, .5, n1)), gm); h = h * (1 - gm) + (hS * .0085 + hG * .004) * gm
    damp = ss(-.1, .7, fbm(r, .7, 4, 8) + .25 * n2) * .5 + .25 * ss(-.12, 0, de); col = col * (1 - .32 * damp)[..., None]                                                                   # 露水没干的地方
    alg = .6 * ss(.50, 1.15, fbm(r, 2.2, 5, 9) + .45 * ss(-.35, 0, de) - .6 * tread + .25 * n2) * .42 * (1 - gard); col = mixc(col, col * np.array([.72, .95, .5], 'f4') + np.array([.004, .010, .0], 'f4'), alg)   # 泥皮上的青苔膜
    # 踩实的地方：发硬发亮，干出细裂纹
    q = Reg.pts(X + .016 * n2 + .005 * n3, Y + .016 * fbm(r, 6., 3, 35) + .005 * fbm(r, 28., 2, 36), r.px); g1, g2, _, _, _ = cells(q, 15., 41); g3, g4, _, _, _ = cells(q, 37., 42); hard = ss(.42, .92, tread + .30 * fbm(r, 1.7, 3, 37) + .12 * n2) * (1 - gard); lw = .5 + .5 * ss(-.4, .4, fbm(r, 4., 2, 38))
    crk = np.clip(ss(.045 * lw + .012, .0, g2 - g1) + .55 * ss(.05 * lw, .0, g4 - g3) * ss(.0, .5, fbm(r, 2.8, 3, 39)), 0, 1) * hard * ss(-.6, .1, fbm(r, 1.3, 3, 40)); col = col * (1 - .50 * crk)[..., None]; h = h * (1 - .45 * hard) - .0030 * crk + .0012 * hard * np.sqrt(np.clip(g2 - g1, 0, 1)); col = col * (1 + .07 * hard)[..., None]; o['hard'] = hard
    # 小石子、煤渣、碎瓦粒：嵌在泥里，成片出现，大小悬殊，都蒙着泥
    gc = np.clip(.12 + 1.1 * ss(.15, .95, fbm(r, 1.9, 4, 33) + .35 * tread + .3 * ss(-.25, 0, de)), 0, 1)
    for f, k, pr, hh in ((38., 1, .035, .0070), (75., 2, .055, .0040), (150., 3, .08, .0020), (290., 4, .10, .0010)):
        f1, f2, i, dx, dy = cells(r, f, k); pm = (i < pr * gc * (1 - .8 * gard)); an = np.arctan2(dy, dx); j = np.mod(i * 9770., 1.); u = np.mod(i * 55310., 1.); rad = (.22 + .22 * np.mod(i * 3310., 1.)) * (1 + .16 * np.sin(an * 2 + j * 40) + .10 * np.sin(an * 3 + u * 60) + .06 * np.sin(an * 5 + j * 90)); st = ss(rad + .05, rad - .05, f1) * pm
        pcol = np.stack([.13 + .13 * j, .118 + .118 * j, .10 + .10 * j], -1) * np.where((u < .10)[..., None], np.array([1.25, .66, .46], 'f4'), 1.) * np.where((u > .95)[..., None], 1.5, 1.); pcol = pcol * (1 + .22 * n3 + .1 * fine)[..., None]
        col = mixc(col, mixc(pcol.astype('f4'), col, .38 + .25 * np.clip(n3, 0, 1)), st); h = h * (1 - st * .6) + st * hh * np.sqrt(np.maximum(0, 1 - (f1 / (rad + .06)) ** 2)); ed = ss(rad + .20, rad + .02, f1) * pm * (1 - st); col = col * (1 - .28 * ed)[..., None]; h = h - ed * hh * .18
    zc = z + h; cav = zc - blur(zc, r, .012); col = col * np.clip(1 + cav * 55, .45, 1.25)[..., None]; col = col * (1 + .10 * fine + .06 * n3)[..., None]
    for i, P in enumerate(Y0.STEP_OUT):           # 垫脚的石板和砖：顶面直接画在这张图上，四周的泥拱起来、压黑
        sd = poly_sd(r, P)
        if sd is None: continue
        kd = Y0.STEPS[i][5]; ex = np.exp(-np.maximum(-sd, 0) / .026) * (sd < 0); zc = zc + ex * (.0065 + .005 * n2); col = col * (1 - .30 * np.exp(-np.maximum(-sd, 0) / .010) * (sd < 0))[..., None]
        T0, t0 = bomb(r, 'concrete_floor_worn_02', 1.15, 60 + i); T1, t1 = bomb(r, 'granular_concrete', 1.2, 80 + i); T2, t2 = bomb(r, 'concrete_floor_02', 1.1, 100 + i)
        sa, ca = math.sin(.62 + i), math.cos(.62 + i); su = r.X * ca + r.Y * sa; sv = -r.X * sa + r.Y * ca; fr = np.mod(sv * 68. + .35 * n2 + .5 * fbm(r, 3., 2, 201), 1.); gv = np.exp(-((fr - .5) / .13) ** 2) * ss(-.25, .35, fbm(Reg.pts(su * .35, sv, r.px), 55., 2, 202) + .3 * n3) * ss(.35, -.25, fbm(r, 4.2, 3, 203)); core = ss(.02, .085, sd) * ss(-.5, .4, fbm(r, 4., 3, 204)); gv = gv * (1 - .8 * core)          # 錾痕：斜着一道道，中间踩平了
        if 'slab' in kd: bc = mixc(tone(T0, (.158, .152, .134), .55, .8), tone(T2, (.128, .128, .116), .7, 1.1), ss(-.3, .4, n1 + .4 * n2)); hh = t0 * .00030 + t2 * .00030 + .00016 * fbm(r, 330., 2, 57) - .0022 * ss(.62, .9, fbm(r, 13., 3, 58)) - .0010 * ss(.6, 1., fbm(r, 40., 2, 59)) - .00075 * gv; bc = bc * (1 - .24 * gv + .10 * core)[..., None]
        else: a = [(.225, .112, .078), (.205, .108, .078), (.128, .128, .122)][i % 3]; bc = mixc(tone(T1, a, .5, 1.3), tone(T0, np.array(a) * [.75, .8, .85], .5, 1.2), ss(-.2, .5, n2)); hh = t1 * .0005 + t0 * .00025 + .00025 * fbm(r, 260., 2, 57) - .0020 * ss(.55, .9, fbm(r, 24., 3, 58))
        lich = ss(.62, .92, fbm(r, 26., 3, 120 + i) + .25 * n2); bc = mixc(bc, np.array([.235, .238, .20], 'f4') * np.ones_like(bc), lich * .35); bl = ss(.0, .8, fbm(r, 5., 4, 140 + i)); bc = bc * (1 - .35 * bl)[..., None]
        dr = np.clip(1.25 * np.exp(-np.maximum(sd, 0) / .024) * ss(-.6, .5, n2 + .3 * n3) + ss(-.1, .75, fbm(r, 6., 4, 160 + i) + .25 * n3) * .70, 0, 1); ms = ss(.45, .85, .8 * np.exp(-np.maximum(sd, 0) / .020) + .55 * fbm(r, 8., 4, 180 + i)) * (.9 if i in (0, 3) else .55)
        dr = dr * (1. if 'slab' in kd else .55); bc = mixc(bc, mixc(D, A, .5) * 1.02, dr); mt3 = scan(r, 'concrete_moss', 'diff', .9, 1.1 + i).view(T3); mt3.ref = avg('concrete_moss'); ms = ms * ss(-.55, .35, n3 + .6 * fine + .8 * ms - .25); bc = mixc(bc, tone(mt3, (.050, .062, .020), .7, 1.25) * (1 + .45 * fine + .25 * n3)[..., None], ms * .80); m = ss(-.002, .002, sd); col = mixc(col, bc, m); o['stone_h'] = np.where(sd > 0, hh + dr * .0010 + ms * .0016 * (1 + n3), o.get('stone_h', 0.))
        lap = .003 + .022 * ss(-.2, .9, n2 + .5 * n1 + .3 * n3); zc = np.where(sd > 0, zc + .0035 * ss(0, .006, lap - sd) - .016 * ss(lap, lap + .012, sd), zc)
    # 断口外面：泥有的地方跟水泥齐平，有的地方低一截
    lv = np.clip(-.013 + .031 * fbm(Reg.pts(X[0], X[0] * 0, r.px), 1.9, 3, 11)[0][None], -.052, .004) ; k = ss(-.30, -.02, de); zc = zc * (1 - k) + (lv + h * .8 + .006 * n2) * k
    o['stone_h'] = o.get('stone_h', np.zeros_like(zc)) + np.zeros_like(zc); rs = np.clip(.94 - .20 * damp - .27 * hard * (1 - .5 * np.clip(n3, 0, 1)) + .04 * n2, .5, 1); o['h_soil'] = zc; o['col_soil'] = col; o['damp'] = damp
    # ================================================================ 水泥地
    if de.max() < -.03: o.update(h_slab=zc * 0 - .001, col_slab=col, worn=zc * 0, lobe=zc * 0, mud=zc * 0, moss=zc * 0, ditch=zc * 0, wet=zc * 0, col=np.clip(col, .004, .85), rough=rs, h=zc); return o
    c1, k1 = bomb(r, 'concrete_floor_02', 2.0, 11); c2, k2 = bomb(r, 'scuffed_cement', 1.62, 12); c3, k3 = bomb(r, 'granular_concrete', 2.0, 13); c4, k4 = bomb(r, 'dirty_concrete', 3.0, 14); c5, k5 = bomb(r, 'concrete_floor_worn_02', 1.6, 15)
    c1 = tone(c1, (.222, .206, .174), .8, 1.25); c2 = tone(c2, (.250, .232, .196), .75, 1.15); c3 = tone(c3, (.196, .181, .152), .8, 1.1); c4 = tone(c4, (.238, .222, .190), .8, 1.); c5 = tone(c5, (.200, .180, .146), .75, 1.1)
    q1 = ss(-.3, .3, fbm(r, .62, 5, 12)); q2 = ss(-.25, .3, fbm(r, .9, 5, 13)); cs = mixc(mixc(c1, c2, q1), c4, q2 * .6); sg = fbm(r, 330., 2, 52); sg2 = fbm(r, 120., 3, 53); hs = (k1 * .00022 * (1 - q1) + k2 * .00034 * q1) * (1 - q2 * .5) + k4 * .00014 * q2 + (.00016 * sg + .00020 * sg2) * (.5 + .5 * ss(-.5, .5, n2)); cs = cs * (1 + .085 * sg + .07 * sg2)[..., None]
    walk = np.exp(-((X - .15 - .04 * Y) / .55) ** 2); cr = Y0.CRACKS; dc, wc = dist(r, [c[0] for c in cr], .3, [c[1] for c in cr]); wc = np.minimum(wc, .0065) * np.exp(np.clip(.60 * fbm(r, 31., 3, 55) + .95 * fbm(r, 5.5, 2, 56), -2.6, .55)); jag = .0016 * fbm(r, 85., 3, 78) + .0010 * fbm(r, 230., 2, 79); wc = np.maximum(wc - .00045, 0) * 1.12; sg, ci = side_of(r, [c[0] for c in cr]); dj, wj = dist(r, [c[0] for c in Y0.JOINTS], .3, [c[1] for c in Y0.JOINTS])
    worn = ss(.12, .85, .62 * fbm(r, .85, 5, 14) + .38 * n2 + .46 * walk + .55 * np.exp(-de / .10) * (de > -.03) + .35 * np.exp(-dc / .02) + .25 * np.exp(-dj / .02)); o['worn'] = worn          # 起砂露石子
    cs = mixc(cs, mixc(c5, c3, ss(-.3, .3, n1)), worn * .85); hs = hs * (1 - worn) + (k5 * .0006 + k3 * .0004 - .0007) * worn
    for f, k, pr, hh in ((95., 21, .55, .0016), (190., 22, .5, .0009)):      # 露出来的石子
        f1, f2, i, dx, dy = cells(r, f, k); st = ss(.46, .33, f1 * (1 + .3 * np.sin(i * 70 + np.arctan2(dy, dx) * 2))) * (i < pr) * ss(.25, .8, worn + .25 * n3); j = np.mod(i * 977., 1.); u = np.mod(i * 5531., 1.)
        pc = np.stack([.15 + .22 * j, .14 + .205 * j, .125 + .175 * j], -1); pc = np.where((u < .18)[..., None], np.stack([.26 + 0 * j, .19 + 0 * j, .12 + 0 * j], -1), pc); cs = mixc(cs, pc.astype('f4'), st * .75); hs = hs + st * hh * np.sqrt(np.maximum(0, 1 - (f1 / .47) ** 2))
    pol = ss(.0, .55, fbm(r, .75, 4, 66) + .22 * n2 + .20 * walk - .45 * worn); cs = mixc(cs, tone(c2, (.262, .246, .212), .5, .7), pol * .55); hs = hs * (1 - .55 * pol); fg = min(420., .45 / r.px); am = min(1., (fg / 420.) ** .5) * (1 - .72 * pol);          # pol：磨得发亮的光面
    f1, f2, i, dx, dy = cells(r, fg, 61); gr = ss(.50, .30, f1) * (i < .30 + .38 * worn) * am; j = np.mod(i * 977., 1.); cs = cs * (1 + gr * (j - .46) * 1.25)[..., None]; hs = hs + gr * .00042 * (.5 + worn)
    zone = ss(.15, .75, fbm(r, 1.25, 4, 65) + .35 * worn - .75 * pol)            # 砂眼：成片出现，大小差十来倍，别处没有
    for f, k, pr, dp in ((26., 71, .10, .0034), (62., 72, .16, .0022), (150., 73, .20, .0012)):
        if 1 / f < 3 * r.px: continue
        f1, f2, i, dx, dy = cells(r, f, k); an = np.arctan2(dy, dx); pw = (.10 + .34 * np.mod(i * 4177., 1.) ** 2.2) * (1 + .28 * np.sin(an * 2 + i * 50) + .18 * np.sin(an * 3 + i * 90)); pit = ss(pw, pw * .55, f1 * (1 + .25 * n3)) * (i < pr * zone); cs = cs * (1 - .36 * pit)[..., None]; hs = hs - dp * (.35 + np.mod(i * 911., 1.)) * pit
    cs = cs * (1 + .16 * ss(-.8, .8, fbm(r, 11., 4, 63)) - .08 + .07 * fbm(r, 52., 3, 64))[..., None]
    for i, (c, hf, rot, tc, up, k) in enumerate(Y0.PATCHES):                    # 补疤
        sd, u, v = rect_sd(r, c, hf, rot, k); m = ss(.0, .006, sd); tr = fbm(Reg.pts(u * .16 + .05 * v * v / max(hf[1], .1), v * 1. + .12 * np.sin(u * 5 + k), r.px), 46., 3, 90 + k); t2 = fbm(r, 3., 4, 70 + k)
        pc = _tone(c2 if k % 2 else c3, tc, .5, .8, (.300, .284, .250) if k % 2 else (.225, .212, .186)) * (1 + .030 * tr + .13 * t2)[..., None]; wk = worn * .35; cs = mixc(cs, pc, m * (1 - wk)); hs = hs * (1 - m * .75) + m * (up * ss(0, .03, sd) + .00028 * tr) * (1 - wk) ; rim = np.exp(-np.abs(sd) / .003); cs = cs * (1 - .30 * rim * ss(-.2, .5, n3 + .3))[..., None]
    # 裂缝、分缝
    lift = np.where(ci >= 0, np.sin(ci * 2.4 + 1.) * .0021, 0) * np.exp(-(dc / .040) ** 2) * np.clip(.7 + .8 * fbm(r, 3.2, 2, 74), 0, 1.6); hs = hs + lift * sg + .0007 * np.exp(-dc / .05) * (ci >= 0)          # 错台：一边翘一点
    f1, f2, i, dx, dy = cells(r, 58., 75); an = np.arctan2(dy, dx); dn = np.minimum(dc, dj * 1.25); wn = np.where(dc < dj * 1.25, wc, wj * .6); sp = (f1 < .46 + .12 * np.sin(an * 2 + i * 60) + .07 * np.sin(an * 3 + i * 90)) * (np.mod(i * 77., 1.) < .10 + .50 * ss(.0008, .0035, wn)) * ss(.0135 + .012 * np.mod(i * 31., 1.), .006, dn); sp = blur(sp.astype('f4'), r, .0006)
    cs = mixc(cs, mixc(c5, c3, ss(-.3, .3, n3)) * (.80 + .22 * np.mod(i * 13., 1.))[..., None], sp * .85); hs = hs - sp * (.0010 + .0028 * np.mod(i * 53., 1.) + .0007 * n3)                              # 崩口：一片片掉的，有棱
    chip = ss(.45, .85, fbm(r, 22., 3, 17) * .6 + 1.05 * np.exp(-dn / .0045)); cs = mixc(cs, c3 * .80, chip * .45); hs = hs - .0010 * chip
    dk = cover(np.maximum(dc + jag, 0), wc, r.px); jn = cover(dj, wj * np.exp(.35 * fbm(r, 9., 3, 76)), r.px); fill = ss(-1.0, -.05, fbm(r, 4.5, 4, 18) + .30 * n2 + .25 * n3); soilc = mixc(D, G, .55) * (.80 + .22 * n3 + .20 * fine)[..., None]
    for d_, m_, deep in ((dk, .97, .0065), (jn, .92, .0060)): cs = mixc(cs, mixc(np.array([.028, .024, .018], 'f4') * np.ones_like(cs), soilc, fill), np.clip(d_ * 1.1, 0, 1) * m_); hs = hs - d_ * (deep - (deep - .0016) * fill - .0010 * n3 * fill)
    spill = np.exp(-dn / (.004 + 1.6 * wn)) * ss(.1, .8, fbm(r, 6., 3, 77) + .5 * fill - .1) * (wn > .0008); cs = mixc(cs, soilc * 1.15, spill * .60)          # 缝里漫出来的泥
    # 断口磨圆、碎边
    rim = np.clip(1 - de / (.009 + .020 * ss(-.5, .5, n2)), 0, 1);           # 断口外也延续，不然会在边上挖出一道黑沟
    hs = hs - .015 * rim ** 1.6 - rim * (.0040 * np.abs(n3) + .0022 * np.abs(sg2)); f1, f2, i, dx, dy = cells(r, 62., 54); st = ss(.46, .34, f1 * (1 + .25 * np.sin(np.arctan2(dy, dx) * 2 + i * 60))) * (i < .5) * ss(.12, .5, rim); j = np.mod(i * 977., 1.); cs = mixc(cs, (np.stack([.13 + .17 * j, .125 + .15 * j, .112 + .125 * j], -1) * (1 + .2 * n3)[..., None]).astype('f4'), st * .8); hs = hs + st * .0035 * np.sqrt(np.maximum(0, 1 - (f1 / .47) ** 2))
    f1, f2, i, dx, dy = cells(r, 26., 51); sp = ss(.52, .30, f1 * (1 + .2 * np.sin(np.arctan2(dy, dx) * 3 + i * 40))) * (np.mod(i * 77., 1.) < .42) * ss(.040, .012, de) * (de > -.03); hs = hs - sp * (.0045 + .0035 * i); cs = mixc(cs, c5 * .82 * (1 + .2 * n3)[..., None], sp * .85)         # 棱上崩掉的小片; cs = mixc(cs, c5 * .78, rim * .75)
    # 污渍：黑霉、水痕、锈圈、鸡屎、泥印
    north = ss(-1.95, -1.15, Y + .25 * n1); eastw = ss(4.1, 6.2, X + .5 * n1) * .8; westw = ss(-5.6, -6.3, X + .3 * n1); shade = np.clip(north + eastw + westw, 0, 1)
    blk = ss(.05, .85, .55 * fbm(r, .75, 5, 19) + .35 * n2 + .55 * shade + .28 * np.exp(-dj / .06) + .22 * np.exp(-dc / .05) - .25 * walk); cs = cs * (1 - blk[..., None] * np.array([.46, .46, .50], 'f4')); gm = ss(-.7, .6, n1 + .5 * n2) * np.exp(-np.maximum(de, 0) / .30) * (de > -.03); cs = cs * (1 - gm[..., None] * np.array([.24, .30, .40], 'f4'))
    wash = ss(1.35, .2, np.hypot((X + 5.0) * .8, (Y + 2.0) * 1.1) + .28 * n1 + .1 * n2); wet = np.clip(wash + ss(.045, .0, np.abs(Y + 1.28 + .05 * n1)) * ss(-2.4, -4.6, X) * .7, 0, 1); cs = cs * (1 - .42 * wet)[..., None]
    for x, y, rr in ((-4.05, -2.35, .145), (-4.33, -2.62, .145), (1.72, -3.92, .118), (3.62, -1.52, .15), (-1.42, -2.42, .10)):
        d = np.abs(np.hypot(X - x, Y - y) - rr); a = ss(-.6, .5, fbm(Reg.pts(np.arctan2(Y - y, X - x) * .3, X * 0 + x, r.px), 4., 3, 80)); ring = np.exp(-(d / .0045) ** 2) * a * .75 + np.exp(-(d / .016) ** 2) * a * .30 + .10 * (np.hypot(X - x, Y - y) < rr); cs = mixc(cs, cs * np.array([1.05, .60, .30], 'f4'), np.clip(ring, 0, 1))
    mud = np.clip(ss(.34, .0, de + .10 * n1 + .05 * n2) * ss(-.7, .5, n2 + .3 * n1) + .30 * walk * ss(.1, .9, fbm(r, 3.2, 4, 24)) * ss(-1.6, -4.4, Y) + .16 * ss(.2, 1., fbm(r, 2.1, 5, 25)), 0, 1) * (de > -.03); o['mud'] = mud
    cs = mixc(cs, mixc(D, A, .4) * 1.05, mud * .78); hs = hs + mud * .0011 * (1 + n3)
    lobe = ss(-.10, .55, fbm(r, 1.7, 4, 34) + .28 * n2 + .10 * n3 + .25 * fbm(r, .7, 2, 43) - np.maximum(de, 0) / .075) * (de > -.03); cs = mixc(cs, col, ss(.15, .5, lobe)); hs = hs * (1 - lobe * .6) + lobe * (.0045 + .004 * n2 + h * .5); o['lobe'] = lobe          # 泥漫上断口
    rg = np.random.default_rng(88)                                      # 鸡屎：白边、灰绿心
    for _ in range(58):
        x, y = rg.uniform(-6, 6.2), rg.uniform(-4.5, -1.3); s = rg.uniform(.006, .014) * (1.5 if rg.random() < .2 else 1); 
        if rg.random() > .35 + .65 * ss(-1., 4., np.float32(x)) or x < r.x0 - .1 or x > r.x1 + .1 or y < r.y0 - .1 or y > r.y1 + .1: continue
        a = rg.uniform(0, 6.28); u = (X - x) * math.cos(a) + (Y - y) * math.sin(a); v = (-(X - x) * math.sin(a) + (Y - y) * math.cos(a)) * rg.uniform(1.2, 2.2); d = np.hypot(u, v) / s + .38 * fbm(r, 90., 3, 26); w = ss(1.15, .95, d); ce = ss(.62, .42, d + .2 * n3); cs = mixc(cs, np.array([.50, .49, .44], 'f4'), w * rg.uniform(.45, .85)); cs = mixc(cs, np.array([.085, .085, .055], 'f4'), ce * .9); hs = hs + ce * .0022 * s / .01
    # 青苔：沿缝、沿沟、断口边、阴处
    mv = .62 * np.exp(-dj / .016) + .60 * np.exp(-dc / .013) + .55 * north ** 2 + .40 * np.exp(-np.maximum(de, 0) / .06) + .28 * eastw + .22 * shade - .45 * walk * (Y < -1.6) - .3 * worn; moss = ss(.30, .72, mv + .42 * fbm(r, 2.6, 5, 27) + .20 * n3) * (de > -.03); moss = moss * ss(-.9, .1, n3 + .5 * fine + moss)
    mc = scan(r, 'concrete_moss', 'diff', 1.5, .4, (.2, .6)).view(T3); mc.ref = avg('concrete_moss'); mdry = ss(-.2, .6, fbm(r, 1.4, 3, 28)); mc = mixc(tone(mc, (.046, .062, .016), .75, 1.15), tone(mc, (.088, .086, .036), .55), mdry * .65); cs = mixc(cs, mc * (1 + .35 * fine + .2 * n3)[..., None], moss * .9); hs = hs + moss * (.0016 + .0012 * n3 + .0010 * fine); o['moss'] = moss
    cs = cs * (1 + .045 * fine + .05 * n3)[..., None]; cav = hs - blur(hs, r, .006); cs = cs * np.clip(1 + cav * 110, .55, 1.10)[..., None]
    # 明沟
    und = -.0002 + .0011 * np.clip(fbm(r, .5, 3, 29), -1, 1) - .004 * wash * ss(-.3, .6, n1); gx = .012 * fbm(r, 2.2, 3, 32); a, b = DITCH; tr = ss(a - .02, a + .035, Y + gx) * ss(b + .02, b - .03, Y + gx); hs = hs + und - .048 * tr + .004 * n2 * tr
    dirt = tr * ss(-.4, .5, n1 + .4 * n2); cs = cs * (1 - .45 * tr)[..., None]; cs = mixc(cs, G * 1.1, dirt * .75); hs = hs + dirt * .006 * (1 + .4 * n2); o['ditch'] = tr
    rc = np.clip(.86 - .24 * pol * (1 - mud) - .16 * blk * 0 - .40 * wet + .06 * worn + .05 * n2 - .10 * walk * (1 - worn) + .08 * moss + .06 * mud, .28, 1)
    ft = ss(.30, .16, np.hypot(X - .30, (Y + 4.27) * .85)); hs = hs * (1 - .75 * ft * (np.abs(hs) < .003)); o['h_slab'] = hs; o['col_slab'] = cs; m = side.astype('f4'); m3 = m[..., None]; o['col'] = np.clip(cs * m3 + col * (1 - m3), .004, .85); o['rough'] = np.where(side, rc, rs); o['h'] = np.where(side, hs, zc); o['wet'] = wet; return o
def blocks(r, keys=('col', 'rough', 'h'), b=448, pad=20, nt=1, say=False):
    """大图分块算，省内存；keys 是要留下的层。nt 线程数"""
    import time; from concurrent.futures import ThreadPoolExecutor; out = {}; t = time.time()
    def one(ij):
        i, j = ij; i1, j1 = min(r.w, i + b), min(r.h, j + b); o = surface(r.sub(i - pad, i1 + pad, j - pad, j1 + pad)); return i, j, i1, j1, {k: np.asarray(o[k])[pad:pad + j1 - j, pad:pad + i1 - i].astype('f4') for k in keys}
    with ThreadPoolExecutor(nt) as ex:
        for n, (i, j, i1, j1, o) in enumerate(ex.map(one, [(i, j) for j in range(0, r.h, b) for i in range(0, r.w, b)])):
            for k, a in o.items():
                if k not in out: out[k] = np.zeros((r.h, r.w) + a.shape[2:], 'f4')
                out[k][j:j1, i:i1] = a
            if say and i == 0: print(f'  {j1}/{r.h} {time.time() - t:.0f}s', flush=True)
    return out
def relit(col, h, px, amb=.22, sun=1.):
    gy, gx = np.gradient(h, px); n = np.stack([-gx, gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return col * (amb + sun * np.clip(n @ np.array([.468, -.749, .469], 'f4'), 0, 1)[..., None])
if __name__ == '__main__':       # 看一眼：compose.py x0 x1 y0 y1 宽 out.jpg
    import sys, time; a = [float(k) for k in sys.argv[1:5]]; w = int(sys.argv[5]); t = time.time(); r = Reg(*a, w, int(round(w * (a[3] - a[2]) / (a[1] - a[0])))); o = blocks(r); c = o['col']
    from PIL import Image; Image.fromarray((np.vstack([srgb(c), srgb(relit(c, o['h'], r.px) * 1.5)]) * 255).astype('u1')).save(sys.argv[6], quality=90); print('秒', round(time.time() - t, 1), 'h', o['h'].min(), o['h'].max())
