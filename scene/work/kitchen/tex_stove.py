"""土灶专用贴图：hood（灶壁灶头画）、body（灶身）、top（白瓷砖台面）。独一份，不重复。运行：.venv/bin/python scene/work/kitchen/tex_stove.py [hood body top]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kt_paint import *
which = sys.argv[1:] or ['hood', 'body', 'top']

def lime_base(h, w, ppm, seed, warm=1.):
    """旧白灰面：底色斑、泥刀痕、毛孔、黄斑。返回 线性颜色, 高度(米), 粗糙度"""
    tr = trowel(h, w, ppm, seed); big = spec(h, w, ppm, 1.1, 2.6, seed=seed + 1); mid = spec(h, w, ppm, 6., 2.2, seed=seed + 2); fine = spec(h, w, ppm, 60., 1.6, seed=seed + 3)
    sc = scan('white_plaster_02', 'diff', h, w, ppm, 1.1, .4, .13, .37); sc = sc / sc.mean((0, 1)); sd = scan('white_plaster_02', 'disp', h, w, ppm, 1.1, .4, .13, .37); sd = (sd - sd.mean()) / (sd.std() + 1e-6)
    col = np.ones((h, w, 3), 'f4') * lin((181, 175, 161)); col *= (1 + .075 * big + .05 * mid + .040 * tr + .02 * fine)[..., None]; col *= (sc ** .55)
    y = .55 * ss(spec(h, w, ppm, .9, 2.4, seed=seed + 5) + .5 * spec(h, w, ppm, 2.2, 2., seed=seed + 6, ax=6., ay=.8), .1, 2.1)[..., None]; col = col * (1 - y * (1 - np.array([.92, .85, .72], 'f4')) * warm)
    H = .00035 * tr + .0002 * mid + .00022 * sd + .00005 * fine; R = np.clip(.82 + .05 * mid + .03 * tr, .5, 1.); return col, H, R
def flakes(h, w, ppm, seed, mask, thr=.9):
    """起皮掉块：mask 越大越容易掉。返回 0–1 掉了的区域（边缘毛）"""
    n = spec(h, w, ppm, 5., 2.6, seed=seed) + .35 * spec(h, w, ppm, 40., 1.8, seed=seed + 1); return ss(n + mask * 3.2, thr + 1.9, thr + 2.05)

def under(h, w, ppm, seed):
    """灰皮底下的砖泥底"""
    d = scan('rough_plaster_brick_02', 'diff', h, w, ppm, 1.5, 0, .2, .1); return d * np.array([.62, .62, .6], 'f4') / d.mean() * .13

if 'hood' in which:
    ppm = 1280; w, h = 2048, int(1.04 * ppm); X, Y = np.meshgrid(np.arange(w) / ppm, np.arange(h) / ppm); U = X - .80; Z = 1.82 - Y          # U: -.8..+.8  Z: .78..1.82
    col, H, R = lime_base(h, w, ppm, 11); k = Ink(w, h, ppm, 5); P = lambda u, z: (u + .80, 1.82 - z)
    def rect(u0, u1, z0, z1, wd, notch=0.): k.rect(u0 + .8, 1.82 - z1, u1 + .8, 1.82 - z0, wd, 'ink', notch)
    # 大框：外框粗细不一，内线细，有的格子没画内线
    rect(-.780, -.078, .862, 1.142, .0100); rect(-.760, -.098, .882, 1.122, .0032, .020)
    rect(-.780, -.052, 1.158, 1.392, .0070); rect(-.780, -.052, 1.408, 1.716, .0085); rect(-.318, -.070, 1.428, 1.698, .0030, .013)
    rect(.108, .782, .862, 1.196, .0088); rect(.128, .762, .882, 1.176, .0030, .020)
    # 牡丹枝
    for pts in ([P(-.72, .915), P(-.60, .965), P(-.47, .985), P(-.42, 1.00)], [P(-.42, 1.0), P(-.33, .955), P(-.22, .965), P(-.135, .925)], [P(-.47, .985), P(-.56, 1.045), P(-.66, 1.045), P(-.72, 1.085)], [P(-.40, 1.0), P(-.28, 1.06), P(-.19, 1.05), P(-.13, 1.09)]): k.vine(pts, .0052, 3, 5, .064)
    k.flower(*P(-.425, 1.005), .088, rot=.3); k.flower(*P(-.62, 1.025), .040, 'pink', 'pink', 6); k.flower(*P(-.225, 1.035), .040, 'pink', 'red', 6, .5); k.leaf(*P(-.35, 1.06), .075, -.7); k.leaf(*P(-.505, .955), .08, 2.6, c='dgreen'); k.leaf(*P(-.36, .945), .07, .75)
    # 其余的都磨成影子：福、梅、鲤鱼荷花，另一张墨层，磨损加重
    g2 = Ink(w, h, ppm, 6); g2.text(-.144 + .8, 1.82 - 1.275, '福', 'li', .125, 'ink', rough=.5)
    g2.st([P(-.285, 1.44), P(-.255, 1.52), P(-.215, 1.56), P(-.185, 1.64), P(-.12, 1.675)], .0085, 'ink', (.9, .3)); g2.st([P(-.235, 1.545), P(-.17, 1.545), P(-.105, 1.585)], .0045, 'ink', (.9, .3))
    for (u, z, r) in ((-.165, 1.555, .021), (-.19, 1.655, .020), (-.135, 1.665, .014)):
        for i in range(5): a = i * 1.2566 + u * 40; g2.dot(*[c + r * .55 * f(a) for c, f in zip(P(u, z), (math.cos, math.sin))], r * .46, 'red', 200)
    g2.waves(.20 + .8, .62 + .8, 1.82 - .915, 5, .030); g2.carp(*P(.435, 1.045), .315, -.12, 1); g2.lotus(*P(.665, 1.030), .070); g2.st([P(.665, 1.03), P(.675, .97), P(.66, .90)], .005, 'dgreen')
    # 神龛一圈墨边
    def ar(w0, kk, zb, zt): c = zt - w0 * kk; return [P(-.48 - w0, zb)] + [P(-.48 - w0, c)] + [P(-.48 + w0 * math.cos(a), c + w0 * kk * math.sin(a)) for a in np.linspace(math.pi, 0, 13)] + [P(-.48 + w0, c)] + [P(-.48 + w0, zb)]
    k.st(ar(.134, .55, 1.440, 1.680), .0070, 'ink', (1, 1), 255, .16, n=160)
    # 顶沿云头、分隔带
    for u0, u1, z, n in ((-.79, -.05, 1.742, 15), (.10, .79, 1.216, 0)):
        k.st([P(u0, z + .016), P((u0 + u1) / 2, z + .017), P(u1, z + .016)], .0085, 'ink', (.9, .8))
        if n: k.scallop(*P(u0, z + .008)[:2], *P(u1, z + .008)[:2], n, .0042)
    M = k.masks(); pool = spec(h, w, ppm, 9., 1.8, seed=71); wear = np.clip(ss(spec(h, w, ppm, 3., 2.0, seed=72) + .5 * spec(h, w, ppm, 60., 1.2, seed=73), .7, 1.9) * .85 + .05 + .25 * ss(-spec(h, w, ppm, 140., .8, seed=74), 1.0, 2.0), 0, .97)
    wear = wear + .30 * ss(spec(h, w, ppm, 1.1, 2.6, seed=77) + .35 * spec(h, w, ppm, 14., 1.8, seed=78), .0, 1.5)
    wear = np.clip(wear + .30 * ss(1.02 - Z, 0, .2) * ss(spec(h, w, ppm, 5., 2., seed=75), -.6, 1.2), 0, .97)
    col, ink = lay_ink(col, k, wear, dict(ink=.92, red=.74, pink=.58, green=.68, dgreen=.74, blue=.68, yellow=.70, pale=.4), pool=pool); gw = np.clip(wear + .34 + .30 * ss(spec(h, w, ppm, 4., 2., seed=79), -.6, 1.), 0, 1); col, i2 = lay_ink(col, g2, gw, dict(ink=.62, red=.42, pink=.32, green=.40, dgreen=.45, blue=.40, yellow=.4, pale=.2), pool=pool); R = lerp(R, np.full_like(R, .72), ink * .6)
    # 掉皮、裂缝
    m = np.zeros((h, w), 'f4'); m += .55 * np.exp(-((Z - .80) / .05) ** 2) + .35 * np.exp(-((U + .80) / .03) ** 2) + .3 * np.exp(-((U - .80) / .03) ** 2)
    fl = flakes(h, w, ppm, 81, m, 1.05); un = under(h, w, ppm, 5); col = lerp(col, un, fl); H -= .0014 * blur(fl, .8); R = lerp(R, np.full_like(R, .95), fl)
    cr = cracks(h, w, ppm, 9, 31, (.12, .5), .9); col *= (1 - .72 * cr)[..., None]; H -= .0006 * blur(cr, .7)
    # 油烟：台面往上发黄，墙脚黑线，锅后面最重；龛上面香火熏的一道；整体上头灰
    n1 = spec(h, w, ppm, 3., 2.2, seed=41); n2 = spec(h, w, ppm, 25., 1.6, seed=42); g = np.exp(-(Z - .80) / (.17 + .05 * n1)) * (.55 + .5 * np.exp(-((U + .37) / .33) ** 2) + .45 * np.exp(-((U - .39) / .33) ** 2)) * np.clip(.8 + .22 * n1 + .1 * n2, 0, 1.4); g = np.clip(g * 1.15, 0, 1); sm_ = np.clip((np.exp(-((U + .37) / .24) ** 2) * np.exp(-np.clip(Z - .86, 0, 9) / .20) * .80 + np.exp(-((U - .012) / .10) ** 2) * np.exp(-np.clip(Z - .97, 0, 9) / .22) * .75 + np.exp(-((U - .40) / .26) ** 2) * np.exp(-np.clip(Z - .84, 0, 9) / .13) * .55) * np.clip(1 + .28 * spec(h, w, ppm, 1.8, 1.8, seed=44, ax=8., ay=.7), .2, 1.7), 0, .9)
    col = lerp(col, col * np.array([.50, .39, .25], 'f4'), g * .80); col = lerp(col, col * np.array([.22, .185, .150], 'f4'), sm_ * .80); R = lerp(R, np.full_like(R, .45), g * .7)
    b = ss(.822 + .010 * n1 + .004 * n2 - Z, 0, .022); col = lerp(col, np.ones_like(col) * lin((40, 30, 22)), b * .9); R = lerp(R, np.full_like(R, .5), b)
    s1 = np.exp(-((U + .48 + .02 * n1) / (.05 + .18 * np.clip(Z - 1.62, 0, 1))) ** 2) * ss(Z, 1.60, 1.67) * .75; s2 = np.exp(-((U - .012) / .075) ** 2) * np.exp(-np.clip(Z - .985, 0, 1) / .05) * ss(Z, .95, .99) * .8; sk = spec(h, w, ppm, 1.6, 1.8, seed=43, ax=9., ay=.7); s4 = ss(U, .15, .95) * .40 * np.clip(1 + .22 * sk, 0, 2); s3 = s4 + ss(Z, 1.45, 1.9) * .30 * np.clip(1 + .25 * sk, 0, 2)
    so = np.clip(s1 + s2 * 1.1 + s3, 0, .92); col = lerp(col, col * np.array([.20, .18, .16], 'f4'), so)
    r = np.random.default_rng(6); sp = np.zeros((h, w), 'f4')                                                     # 油点子
    for _ in range(900):
        u = r.normal(-.37, .22) if r.random() < .55 else r.normal(.39, .22); z = .82 + abs(r.exponential(.10)); q = (int((u + .8) * ppm), int((1.82 - z) * ppm)); cv2.circle(sp, q, int(r.choice([1, 1, 1, 2, 2, 3])), float(r.uniform(.3, .9)), -1, cv2.LINE_AA)
    col = lerp(col, col * np.array([.45, .30, .15], 'f4'), blur(sp, .6)); R = lerp(R, np.full_like(R, .3), sp * .6)
    # 几道水痕
    d = drips(h, w, ppm, 9, 3., (.08, .45), (.004, .012)); d = d * ss(U, -.9, -.2); col = lerp(col, col * np.array([.72, .62, .46], 'f4'), d * .5)
    hr = save('hood', col, R, H); print('hood', col.shape, srgb(col.mean((0, 1))) * 255)

if 'body' in which:
    S0, SL = .30, 2.85; w = 2048; ppm = w / SL; h = int(.72 * ppm); X, Y = np.meshgrid(np.arange(w) / ppm, np.arange(h) / ppm); S = X + S0; Z = .72 - Y
    col, H, R = lime_base(h, w, ppm, 21, 1.1); k = Ink(w, h, ppm, 8); P = lambda s, z: (s - S0, .72 - z)
    def rect(s0, s1, z0, z1, wd, notch=0.): k.rect(s0 - S0, .72 - z1, s1 - S0, .72 - z0, wd, 'ink', notch)
    for z, wd in ((.690, .011), (.142, .016)): k.st([P(S0 - .02 + i * .29, z + k.r.normal(0, .0015)) for i in range(11)], wd, 'ink', (1, 1), 255, .16)
    PN = [(.36, .965, 0), (1.245, 2.150, 1), (2.225, 2.52, 0), (2.59, 3.11, 1)]
    for a, b, inn in PN:
        rect(a, b, .178, .658, k.r.uniform(.0085, .0115), .028)
        if inn: rect(a + .022, b - .022, .200, .636, .0030, .022)
    # 只留四个字，圈是细墨线，大小、高低都不一样；单独一层，磨损轻些（六成清楚）
    kt = Ink(w, h, ppm, 18)
    for i, ch in enumerate('丰衣足食'):
        s = 1.362 + i * .222; z = .425 + (.004, -.006, .003, -.002)[i]; q = .094 + (.0, .003, -.002, .002)[i]
        kt.st([(P(s, z)[0] + q * math.cos(t), P(s, z)[1] + q * math.sin(t)) for t in np.linspace(-1.4 + i, 4.95 + i, 18)], .0050, 'ink', (.7, .4), 240); kt.text(s - S0, .72 - z, ch, 'kai', (.146, .150, .142, .152)[i], 'ink', rough=.60, seed=30 + i)
    pool = spec(h, w, ppm, 8., 1.8, seed=171); base = ss(spec(h, w, ppm, 2.4, 2.0, seed=172) + .45 * spec(h, w, ppm, 50., 1.2, seed=173), .75, 2.0) * .95 + .10 + .28 * ss(-spec(h, w, ppm, 110., .8, seed=174), .9, 2.)
    big_ = spec(h, w, ppm, .9, 2.6, seed=191); base = base + .34 * ss(big_ + .35 * spec(h, w, ppm, 12., 1.8, seed=192), -.2, 1.4); wd_ = drips(h, w, ppm, 193, 7., (.15, .60), (.006, .022)); base = base + .45 * wd_
    rub = np.exp(-((Z - .62) / .09) ** 2) * (.50 * np.exp(-((S - 1.25) / .32) ** 2) + .5 * np.exp(-((S - 2.0) / .28) ** 2)); low = ss(.27 - Z, 0, .2) * .35; wear = np.clip(base + rub + low * ss(pool, -.8, .8), 0, .985)
    col, ink = lay_ink(col, k, wear, dict(ink=.88, red=.66, pink=.52, green=.62, dgreen=.68, blue=.64, yellow=.60, pale=.4), pool=pool); tw = np.clip(wear * .36 + .05 + .55 * ss(spec(h, w, ppm, 7., 1.8, seed=196), 1.0, 1.9), 0, .97); col, i3 = lay_ink(col, kt, tw, dict(ink=.96), pool=pool); R = lerp(R, np.full_like(R, .74), ink * .5)
    R = lerp(R, np.full_like(R, .55), np.clip(rub, 0, 1) * .7); col = lerp(col, col * np.array([.86, .78, .64], 'f4'), np.clip(rub, 0, 1) * .8)
    # 脚下：黑踢脚、泥水印；掉皮露砖
    n1 = spec(h, w, ppm, 3., 2.2, seed=141); n2 = spec(h, w, ppm, 22., 1.6, seed=142); kick = ss(.112 + .004 * n1 - Z, 0, .012); col = lerp(col, np.ones_like(col) * lin((58, 54, 50)) * (1 + .25 * n2)[..., None].clip(.4, 1.8), kick * .82)
    m = .95 * np.exp(-(Z / .15)) + .5 * np.exp(-((Z - .715) / .03) ** 2) + .35 * np.exp(-((S - 2.30) / .05) ** 2) * ss(.5 - Z, 0, .3) + .22 * np.exp(-((S - .87) / .04) ** 2); fl = flakes(h, w, ppm, 181, m, 1.12); un = under(h, w, ppm, 9); col = lerp(col, un * 1.15, fl); H -= .0022 * blur(fl, .7); R = lerp(R, np.full_like(R, .95), fl); ed = np.clip(blur(fl, 2.) - fl, 0, 1); col = lerp(col, col * 1.12, ed)
    pt = ss(1 - np.hypot((S - 1.93) / .13, (Z - .235) / .075) + .22 * spec(h, w, ppm, 9., 2.2, seed=150), .0, .06); col = lerp(col, (np.ones_like(col) * lin((128, 124, 116))) * (1 + .06 * n2 + .05 * trowel(h, w, ppm, 155))[..., None], pt * .92); H += .0009 * blur(pt, 1.5)     # 后来补的水泥
    wet = ss(.20 + .035 * n1 + .012 * n2 - Z, 0, .10); col = lerp(col, col * np.array([.55, .47, .36], 'f4'), wet * .62)
    gr = ss(.6 * spec(h, w, ppm, 1.6, 2.4, seed=190) + .5 * spec(h, w, ppm, 3., 1.8, seed=194, ax=7., ay=.8) + 1.7 * (1 - Z / .30), .5, 2.2); col = lerp(col, col * np.array([.70, .60, .46], 'f4'), gr * .75)
    top = ss(Z + .012 * n1, .640, .715); col = lerp(col, col * np.array([.42, .32, .20], 'f4'), top * .75); d = drips(h, w, ppm, 19, 9., (.05, .38), (.0035, .011)); dm = np.clip(.35 + .9 * np.exp(-((S - 1.35) / .30) ** 2) + .7 * np.exp(-((S - 2.05) / .25) ** 2), 0, 1); col = lerp(col, col * np.array([.52, .40, .24], 'f4'), d * dm * .72); R = lerp(R, np.full_like(R, .42), d * dm * .6); H += .00012 * d * dm
    # 烟从窟窿上沿往上爬，熏到台沿；两边只有上半截带一点，粗细不匀；下沿是灰，不黑
    nd = np.maximum(np.abs(S - 1.1125) - .070, np.abs(Z - .455) - .125); up = np.clip(Z - .575, 0, 9); dr = .012 * spec(h, w, ppm, 3., 2.4, seed=152) + .10 * up; wdt = .074 + .46 * up; stk = spec(h, w, ppm, 2.2, 1.8, seed=153, ax=9., ay=.6)
    pl = np.exp(-((S - 1.1125 - dr) / wdt) ** 2) * ss(Z, .560, .590) * np.exp(-up / .100) * np.clip(1. + .18 * stk + .10 * n2, .35, 1.5); col = lerp(col, col * np.array([.105, .088, .074], 'f4'), np.clip(pl * 1.05, 0, .96)); R = lerp(R, np.full_like(R, .70), np.clip(pl, 0, 1))
    side = np.exp(-np.clip(nd, 0, 9) / (.006 + .012 * np.clip(.5 + .8 * n1, 0, 2))) * ss(Z, .43, .57) * (1 - ss(Z, .580, .600)) * np.clip(.45 + .55 * spec(h, w, ppm, 9., 2., seed=154), 0, 1); col = lerp(col, col * np.array([.22, .19, .16], 'f4'), np.clip(side, 0, .85))
    ash = np.exp(-np.clip(.334 - Z, 0, 9) / (.012 + .035 * np.clip(.4 + .5 * stk, 0, 2))) * ss(.340 - Z, 0, .004) * np.exp(-np.clip(np.abs(S - 1.105) - .062, 0, 9) / .008) * np.clip(.7 + .25 * n2, 0, 1); col = lerp(col, np.ones_like(col) * lin((158, 152, 143)), np.clip(ash, 0, .9) * .8)
    wh = ss(spec(h, w, ppm, 11., 2.2, seed=155), .15, .9); ef = ss(1 - nd / (.0015 + .012 * wh) + .7 * spec(h, w, ppm, 45., 1.8, seed=151), .45, .75) * ss(wh, .15, .5); col = lerp(col, under(h, w, ppm, 9) * 1.25, ef * .85); H -= .0012 * ef
    rt = ss(S, 2.25, 3.05) * .55 * np.clip(1 + .22 * spec(h, w, ppm, 1.6, 1.8, seed=195, ax=9., ay=.7), 0, 2); col = lerp(col, col * np.array([.40, .34, .27], 'f4'), np.clip(rt, 0, .8))
    cr = cracks(h, w, ppm, 11, 131, (.1, .45), .8); hc = cracks(h, w, ppm, 5, 137, (.4, 1.0), .9, .15, 0.) * ss(Z, .60, .66); cr = np.maximum(cr, hc); col *= (1 - .75 * cr)[..., None]; H -= .0007 * blur(cr, .7)
    r = np.random.default_rng(16); sp = np.zeros((h, w), 'f4')
    for _ in range(420): q = (int(r.uniform(0, w)), int((.72 - abs(r.exponential(.09))) * ppm) if r.random() < .5 else int(abs(r.exponential(.12)) * ppm)); cv2.circle(sp, q, int(r.choice([1, 1, 2])), float(r.uniform(.3, .8)), -1, cv2.LINE_AA)
    col = lerp(col, col * np.array([.45, .34, .20], 'f4'), blur(sp, .5)); save('body', col, R, H); print('body', col.shape, ppm, srgb(col.mean((0, 1))) * 255)

if 'top' in which:
    HX, HY = .84, .455; w = 2048; ppm = w / (2 * HX); h = int(round(2 * HY * ppm)); X, Y = np.meshgrid(np.arange(w) / ppm - HX, HY - np.arange(h) / ppm); r = np.random.default_rng(3)      # 贴图上边 = 灶后
    T = .1525; ox, oy = -.84 + .043, .455 - .118; wob = .0012; n0 = spec(h, w, ppm, 2., 2.5, seed=1) * wob; gx = (X + n0 - ox) / T; gy = (oy - (Y + np.roll(n0, 99, 0))) / T; ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int); fx, fy = gx - ix, gy - iy
    hsh = lambda s: np.random.default_rng(s).random((40, 40)).astype('f4')[(iy + 20) % 40, (ix + 20) % 40]
    jw = (.0005 + .0007 * hsh(5) + .0004 * np.clip(spec(h, w, ppm, 5., 2., seed=9), -1, 2)) / T; e = np.minimum(np.minimum(fx - (hsh(6) - .5) * .006, 1 - fx), np.minimum(fy - (hsh(7) - .5) * .006, 1 - fy)); ed = e + .004 * spec(h, w, ppm, 60., 1.5, seed=8) * .35; J = 1 - ss(ed, jw, jw + .006)                # 缝
    v = hsh(11); base = lin((214, 211, 200)); col = np.ones((h, w, 3), 'f4') * base * (.86 + .16 * v)[..., None]; warmt = (hsh(12) * .10)[..., None]; col *= 1 - warmt * np.array([.0, .35, 1.0], 'f4')
    odd = (((ix == 2) & (iy == 4)) | ((ix == 7) & (iy == 1))); col[odd] = col[odd] * np.array([.86, .93, .97], 'f4') * .9                                          # 后换的两块，颜色不对
    H = -.0009 * J + ((hsh(13) - .5) * (fx - .5) + (hsh(14) - .5) * (fy - .5)) * .0011 + (hsh(15) - .5) * .0004 + .00005 * spec(h, w, ppm, 12., 2.4, seed=16); R = .11 + .05 * hsh(17) + .015 * spec(h, w, ppm, 30., 1.5, seed=18)
    # 釉面开片（几块）、碰掉的角、一块裂成两半
    cz = cracks(h, w, ppm, 200, 21, (.02, .09), .5, .5); czm = (hsh(22) > .55) * ss(spec(h, w, ppm, 4., 2., seed=23), -.4, .8); col = lerp(col, col * np.array([.62, .50, .34], 'f4'), cz * czm * .8)
    ch = np.zeros((h, w), 'f4')
    for _ in range(26): a, b = r.integers(-1, 11), r.integers(-1, 6); cx, cy = ox + a * T, oy - b * T; ch = np.maximum(ch, ss(1 - np.hypot(X - cx - r.uniform(-.006, .006), Y - cy - r.uniform(-.006, .006)) / r.uniform(.006, .016) + .25 * spec(h, w, ppm, 45., 1.6, seed=24), 0, .1))
    col = lerp(col, np.ones_like(col) * lin((150, 118, 88)), ch * .85); H -= .0011 * ch; R = lerp(R, np.full_like(R, .85), ch)
    big = np.zeros((h, w), 'f4'); 
    for P in ([(-.62, -.455), (-.60, -.36), (-.545, -.27), (-.56, -.18)], [(.62, .455), (.66, .34), (.73, .27), (.84, .24)], [(-.05, -.455), (-.02, -.38), (.05, -.33)]): cv2.polylines(big, [np.array([((x + HX) * ppm, (HY - y) * ppm) for x, y in P], 'i4')], False, 1., 2, cv2.LINE_AA)
    big = warp(big, spec(h, w, ppm, 14., 2., seed=25) * 5, spec(h, w, ppm, 14., 2., seed=26) * 5); col *= (1 - .85 * big)[..., None]; H -= .0007 * big; R = lerp(R, np.full_like(R, .8), big)
    gc = np.ones_like(col) * lin((52, 42, 33)) * (1 + .3 * spec(h, w, ppm, 20., 1.8, seed=27))[..., None].clip(.45, 1.8); lite = ss(spec(h, w, ppm, 3., 2., seed=28), .2, 1.3)[..., None]; gc = gc * (1 - lite) + np.ones_like(col) * lin((128, 116, 98)) * lite; col = lerp(col, gc, J * .95); R = lerp(R, np.full_like(R, .9), J)
    # 油垢：锅圈外一圈焦黄发黑、台沿一圈、灶壁脚下；中间被抹布擦亮；水渍圈
    n1 = spec(h, w, ppm, 4., 2.2, seed=31); n2 = spec(h, w, ppm, 30., 1.7, seed=32); g = np.zeros((h, w), 'f4')
    for u, vv, rr in ((-.37, -.095, .285), (.39, -.10, .275)): d = np.hypot(X - u, Y - vv) - rr; g = np.maximum(g, np.exp(-np.clip(d - .024, 0, 9) / (.028 + .016 * np.clip(n1, -1, 2))) * (.95 + .2 * n2))
    d = np.hypot(X - .012, Y - .135) - .085; g = np.maximum(g, .8 * np.exp(-np.clip(d, 0, 9) / .014)); g = np.maximum(g, .95 * np.exp(-np.clip(.33 - Y, 0, 9) / (.022 + .012 * np.clip(n1, -1, 2)))); g = np.clip(g, 0, 1)
    col = lerp(col, np.minimum(col, 1) * np.array([.20, .125, .06], 'f4'), g * .86); R = lerp(R, np.clip(.38 + .1 * n2, .2, .7), g)
    film = ss(n1 * .7 + spec(h, w, ppm, 1.5, 2.2, seed=33), -.6, 1.6) * .42; sm = spec(h, w, ppm, 9., 1.6, seed=34, ax=.25); col = lerp(col, col * np.array([.80, .68, .46], 'f4'), film); R = np.clip(R + film * .32 + .045 * sm * (1 - J), .06, 1)
    ring = np.zeros((h, w), 'f4')
    for (u, vv, rr) in ((-.735, .10, .042), (.03, -.30, .055), (.735, -.18, .050), (-.74, -.18, .036)): d = np.abs(np.hypot(X - u, Y - vv) - rr * (1 + .02 * n1)); ring = np.maximum(ring, np.exp(-(d / .0022) ** 2) * ss(n1 + .8, -.6, .8))
    col = lerp(col, col * np.array([.46, .32, .17], 'f4'), ring * .6)
    for _ in range(700): q = (int(r.uniform(0, w)), int(r.uniform(0, h))); cv2.circle(ring, q, 1 if r.random() < .8 else 2, 1., -1, cv2.LINE_AA)
    col = lerp(col, col * np.array([.40, .28, .16], 'f4'), (ring > .99) * .7); save('top', col, R, H); print('top', col.shape, srgb(col.mean((0, 1))) * 255)
