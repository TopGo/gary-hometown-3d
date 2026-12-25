"""room 模块的专属贴图（墙、裙、砖、顶、柱、地面脏）。.venv/bin/python scene/cafe/work/room.py [名字 …]   不带名字就全画。海报和货在 room_post.py。"""
import sys, time, math; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
O = 'cafe/tex/room/'; ALL = {}
_noise = Tex.noise
def _fast(s, f=3., oct=5, p=.5, stretch=(1, 1)):
    """同一张图里参数差不多的噪声只算一次，再用就随机错开（FFT 太慢）"""
    c = s.__dict__.setdefault('_nc', {}); f = 2 ** (round(math.log2(f) * 3) / 3); k = (f, oct, p, stretch)
    if k not in c: c[k] = _noise(s, f, oct, p, stretch); return c[k].copy()
    return np.roll(c[k][:, ::int(s.rng.choice([-1, 1]))], (int(s.rng.integers(0, s.H)), int(s.rng.integers(0, s.W))), (0, 1)).copy()
Tex.noise = _fast
def reg(f): ALL[f.__name__] = f; return f
YEL = (.80, .70, .535)      # 暖黄乳胶漆（中性光下的颜色）
DZ = 1.20      # 墙裙高
def line(t, P, w, col, amt, hei=None, blur=.8, mul=False):
    m = t._line(P, max(1, w * t.ppm)); m = cv2.GaussianBlur(m, (0, 0), blur); m = m / max(1e-6, m.max()); return t.mix(m * (.35 + .8 * t.noise(25, 3)), col, amt, hei=hei, mul=mul)
def dots(t, n, r=(.0008, .003), amt=.4, col=(.42, .33, .22)):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n): q = t.px(t.rng.uniform(0, t.w), t.rng.uniform(0, t.h)); cv2.circle(m, (int(q[0] * 16), int(q[1] * 16)), int(max(.5, t.rng.uniform(*r) * t.ppm) * 16), float(t.rng.uniform(.3, 1)), -1, cv2.LINE_AA, 4)
    return t.mix(m, col, amt)
def hand(t, x, y, s=.17, amt=.3):      # 手印：掌 + 五指，油的，边上糊
    m = t.blob(x, y, s * .26, soft=.8) * .8; b = t.rng.normal(0, .3)
    for k in range(5):
        a = 1.57 + b + (k - 2) * .30; L = s * (.42, .52, .56, .50, .36)[k]; p = [(x + s * .2 * np.cos(a), y + s * .2 * np.sin(a)), (x + L * np.cos(a), y + L * np.sin(a))]; m = np.maximum(m, cv2.GaussianBlur(t._line(p, .014 * t.ppm), (0, 0), 1.6))
    return t.mix(m * (.35 + .8 * t.noise(22, 4)), (.62, .50, .36), amt, rough=.45, mul=True)
def shoe(t, x, y, a, s=.27, amt=.4, col=(.30, .27, .24)):      # 鞋底印：一条条花纹，只印上一部分
    c, q = np.cos(a), np.sin(a); u, v = (t.X - x) * c + (t.Y - y) * q, -(t.X - x) * q + (t.Y - y) * c; w = .048 * s / .27 * (1 - .28 * np.exp(-((u + .02) / .045) ** 2)); m = C((1 - (u / (s / 2)) ** 4) * 6) * C((w - np.abs(v)) * 260); tr = C(np.sin(u * 2 * np.pi / .0125 + 5 * np.cos(v * 60)) * 2 + .4); return t.mix(m * tr * C(t.noise(9, 4, .6) * 2.2 - .75), col, amt, mul=True)
def plaster(w, h, ppm, seed, col=YEL):
    """刷过两三遍的暖黄乳胶漆：滚筒纹、批灰不平、烟熏发褐（越高越黄）、贴过东西的印子、胶带印、撕掉的漆"""
    t = Tex(w, h, ppm, col, .62, seed); t.hei += (t.noise(1.3, 3) - .5) * 4 + (t.noise(6, 3, .5, (1, 2)) - .5) * .8 + (t.noise(140, 2, .8) - .5) * .09
    n, y, r = t.noise(.8, 4)[..., None], t.noise(.5, 3)[..., None], t.noise(1.5, 4, .5, (1, 7))[..., None]; t.base = C(t.base * (1 + .11 * (n - .5)) * (1 - y * .06 * np.array([.4, 1., 1.9], 'f4')) * (1 + .035 * (r - .5)))
    t.mix(C((t.Y / h) ** 1.5) * (.5 + .6 * t.noise(1.2, 4)), (.90, .83, .70), .55, mul=True); t.bottom(.22, (.72, .62, .48), .55); t.bottom(.10, (.62, .50, .38), .5, top=True)
    t.mix(C(t.noise(1.1, 5, .55) * 2.1 - 1.05), (.80, .72, .62), .5, mul=True); t.mix(np.exp(-t.Y / .55) * (.3 + .9 * t.noise(2.2, 5)), (.74, .68, .60), .62, mul=True)      # 一片片的烟灰、人靠着的那一截发灰
    t.rough = C(t.rough + (t.noise(3, 4) - .5) * .16); return t
def used(t, seed, n=1., posts=True):
    """人用过的：胶带印、撕掉的皮、钉眼、没晒黄的长方块、手印、鞋印、横着的蹭痕"""
    g = t.rng; w, h = t.w, t.h; k = w * n
    if posts:
        for _ in range(int(k * .9)):      # 揭走的海报：露出一块干净的漆 + 四角双面胶
            x, y = g.uniform(.2, w - .2), g.uniform(.45, h - .45); a, b = g.choice([(.42, .57), (.30, .42), (.57, .84), (.21, .30)]); t.patch(x, y, a, b, (.87, .74, .52), g.uniform(.12, .38))
            for sx in (-1, 1):
                for sy in (-1, 1): t.tape(x + sx * (a / 2 - .02), y + sy * (b / 2 - .012), .045, .018, g.normal(0, .5), g.uniform(.2, .7))
    for _ in range(int(k * 2.4)): t.tape(g.uniform(0, w), g.uniform(.15, h * .95), g.uniform(.03, .07), .018, g.normal(0, .5), g.uniform(.2, .6))
    for _ in range(int(k * 1.7)):      # 胶带连皮撕下来，露白灰
        x, y, r = g.uniform(0, w), g.uniform(.1, h), .004 + .020 * g.random() ** 3; u, v = (t.X - x) * g.uniform(.5, 1.6), t.Y - y; e = np.hypot(u, v) / r; m = C((1.15 - e + (t.noise(60, 4, .75) - .5) * 1.5 + (t.noise(16, 3) - .5) * .9) * 7) * (e < 2.2); t.mix(cv2.GaussianBlur(m, (0, 0), 1.6), (.50, .42, .32), .5, mul=True); t.mix(m, (.79, .755, .69) if g.random() < .7 else (.70, .66, .55), .9, rough=.95, hei=-.35)
    for _ in range(int(k * 2.2)): t.hole(g.uniform(0, w), g.uniform(.2, h), g.uniform(.0018, .0035))
    for _ in range(int(k * 1.3)): hand(t, g.uniform(0, w), g.uniform(.02, .5), g.uniform(.14, .19), g.uniform(.12, .32))
    for _ in range(int(k * .35)): shoe(t, g.uniform(0, w), g.uniform(.05, .4), g.uniform(.4, 2.6), amt=g.uniform(.2, .5))
    t.scuff(int(k * 9), (.02, .7), .22, (.42, .32, .22), .32); t.scuff(int(k * 4), (.1, 1.2), .10, (.90, .80, .62), .30); return dots(t, int(k * 26))
W3 = 12.2 / 3; UH = 2.75 - DZ
def _w(i):
    t = plaster(W3, UH, 480, 30 + i); t.w = W3; used(t, i)
    if i == 1: t.stain(.9, 1.50, .28, (.80, .64, .42), .55); t.drip(1.02, 1.42, .75, .025, (.72, .56, .36), .45); t.drip(.80, 1.40, .45, .018, (.72, .56, .36), .38); t.crack(1.9, 1.55, .7, -1.2, amt=.5)
    if i == 2: t.crack(3.0, 1.5, .5, -1.8, amt=.45); t.stain(3.7, 1.52, .2, (.82, .68, .46), .4)
    t.save(O + f'wall_W{i}')
@reg
def wall_W0(): _w(0)
@reg
def wall_W1(): _w(1)
@reg
def wall_W2(): _w(2)
@reg
def wall_N():
    t = plaster(7., UH, 292, 40); used(t, 40, .8); t.stain(6.4, 1.5, .35, (.80, .65, .42), .5); t.drip(6.3, 1.4, .6, .03, (.74, .58, .38), .4); t.crack(2.6, 1.55, .8, -1.4, amt=.45); t.save(O + 'wall_N')
@reg
def wall_S():
    t = plaster(7., UH, 292, 41); used(t, 41, .8); t.save(O + 'wall_S')
@reg
def wall_E0(): t = plaster(6.1, UH, 335, 42); used(t, 42, .9); t.stain(4.2, 1.52, .3, (.8, .64, .42), .45); t.save(O + 'wall_E0')
@reg
def wall_E1(): t = plaster(6.1, UH, 335, 43); used(t, 43, .9); t.save(O + 'wall_E1')
@reg
def soff():
    """石膏板假顶：刷过一遍的米黄，接缝裂、螺钉帽、烟熏、一片水渍"""
    t = Tex(2.4, 2.4, 427, (.72, .65, .52), .85, 47); t.blotch(.16, 1.2); t.hei += (t.noise(2, 3) - .5) * 3 + (t.noise(120, 2, .8) - .5) * .08; t.mix(C(t.noise(1.3, 5) * 2 - 1), (.80, .73, .62), .6, mul=True)
    for x in (.012, 1.2): line(t, [(x + .004 * np.sin(k), k * .1) for k in range(25)], .0012, (.34, .28, .20), .55, -.3); t.mix(np.exp(-((t.X - x) / .03) ** 2), (.80, .75, .64), .35)
    t.crack(1.2, 1.4, .5, .3, amt=.5); t.stain(1.9, .6, .22, (.80, .66, .46), .5); t.stain(.5, 1.9, .12, (.80, .66, .46), .4)
    for y in np.arange(.15, 2.4, .3):
        for x in (.05, .62, 1.16, 1.24, 1.8, 2.36): t.mix(np.exp(-(np.hypot(t.X - x, t.Y - y) / .007) ** 2), (.58, .48, .34), .45)
    dots(t, 60); t.save(O + 'soff')
@reg
def dado():
    """深红褐木纹贴面墙裙：四块 .61 宽的贴面板。木纹按原比例取，对比压低；看得见的是板缝、钉眼、磕碰、椅背磨亮的一条"""
    t = Tex(2.44, DZ, 839, (.30, .15, .085), .36, 50); g = t.rng; src = cv2.imread(f'{PBR}/wood_table_001_base.jpg')[..., ::-1].astype('f4') / 255; S = int(.62 * t.ppm); src = np.tile(cv2.resize(src, (S, S), interpolation=cv2.INTER_AREA), (3, 2, 1))
    for k in range(4):
        x0, x1 = int(k * .61 * t.ppm), min(t.W, int((k + 1) * .61 * t.ppm)); a, b = g.integers(0, S), g.integers(0, S - 1); q = src[a:a + t.H, b:b + x1 - x0]
        if k % 2: q = q[::-1, ::-1]
        m = q.mean((0, 1), keepdims=True); lo = cv2.GaussianBlur(q, (0, 0), 9); r = (q - lo) / m * .62 + (lo / m - 1) * .60; t.base[:, x0:x1] = C(np.array([.285, .150, .098], 'f4') * (1 + r) * g.uniform(.86, 1.10)); t.rough[:, x0:x1] = .34 - .10 * r.mean(-1)
        e = np.abs(t.X - k * .61); t.mix(np.exp(-(e / .0015) ** 2), (.07, .035, .022), .92, .8, hei=-1.2); t.mix(np.exp(-e / .010) * C(t.noise(9, 4) * 2.4 - .9), (.15, .07, .045), .55); t.mix(np.exp(-((e - .004) / .0025) ** 2) * C(t.noise(11, 4) * 5 - 3.6), (.52, .37, .25), .8, .8)      # 板缝：黑、脏、零星起皮
        for x in (.03, .305, .58):
            for y in (.13, .48, .83, 1.14): X, Y = k * .61 + x + g.normal(0, .004), y + g.normal(0, .006); d = np.hypot(t.X - X, t.Y - Y); t.mix(C(1.3 - d / .0022), (.10, .06, .045), .85, .7, hei=-.4); t.mix(np.exp(-(d / .007) ** 2), (.55, .45, .38), .3, mul=True)      # 钉眼
    t.hei += (t.noise(1.6, 3) - .5) * 1.6; t.rough = C(t.rough + (t.noise(5, 4) - .5) * .10); band = np.exp(-((t.Y - .80) / .09) ** 2) * (.4 + .8 * t.noise(3, 4)); t.rough = C(t.rough - .10 * band); t.mix(band, (.42, .23, .14), .22)      # 椅背蹭的一条：磨亮、颜色浅一点
    t.scuff(60, (.35, 1.0), .16, (.14, .07, .045), .45); t.scuff(46, (.60, .95), .07, (.50, .34, .23), .35); t.bottom(.14, (.45, .38, .32), .7); t.bottom(.04, (.25, .2, .17), .7)
    for _ in range(18):
        x, y, a, l = g.uniform(0, 2.44), g.normal(.80, .08), g.normal(1.45, .5), g.uniform(.006, .035); P = [(x, y), (x + l * .5 * np.cos(a) + .001, y + l * .5 * np.sin(a)), (x + l * np.cos(a), y + l * np.sin(a))]; m = C(cv2.GaussianBlur(t._line(P, g.uniform(.0015, .004) * t.ppm), (0, 0), .8) * 2.4 * C(t.noise(30, 3, .7) * 3 - .9)); t.mix(m, (.48, .32, .21), .75, .85, hei=-.4); t.mix(cv2.GaussianBlur(m, (0, 0), 5), (.10, .05, .03), .5)
    for _ in range(4): t.tape(g.uniform(.2, 2.3), g.uniform(.7, 1.1), .05, .02, g.normal(0, .4), .5)
    for _ in range(5): hand(t, g.uniform(0, 2.4), g.uniform(.6, 1.1), .17, .22)
    t.mix(t.noise(2.2, 5) * np.exp(-((t.Y - 1.18) / .03) ** 2), (.55, .48, .40), .35); t.save(O + 'dado')
@reg
def tiles():
    """灰白瓷砖 25 块一张（5×5，每块 .6 米）。从左下角往右往上数：0–12 干净的，13–19 椅子轮子磨的一簇簇弧线，20–24 口香糖、烟头烫、裂、磕角"""
    t = Tex(3., 3., 682, (.69, .68, .645), .15, 60); g = t.rng; c = .6
    cl, v = t.noise(2.2, 6, .55), t.noise(7, 5, .6); ve = np.exp(-((t.noise(1.7, 5, .5) - .5) / .010) ** 2)
    t.base = C(t.base * (1 + .040 * (cl[..., None] - .5) + .035 * (v[..., None] - .5))); t.mix(ve * C(t.noise(3, 3) * 2 - .8), (.56, .545, .51), .22); sp = C(t.noise(170, 2, .9) * 3 - 2.1); t.mix(sp, (.55, .54, .51), .22)      # 极淡的石纹、釉里的细点
    t.hei += (t.noise(4, 3) - .5) * .08; t.rough = C(.10 + .07 * t.noise(5, 4) + .10 * C(t.noise(24, 4, .6) * 1.7 - .7)); ix, iy = np.floor(t.X / c), np.floor(t.Y / c); u, w = t.X - ix * c, t.Y - iy * c; tone = g.normal(1, .022, (5, 5)); t.base = C(t.base * tone[iy.astype(int), ix.astype(int)][..., None].astype('f4')); d = np.minimum.reduce([u, c - u, w, c - w])
    t.mix(np.exp(-d / .0035) * (.5 + .7 * t.noise(9, 4)), (.40, .34, .28), .8, .6, mul=True); t.mix(np.exp(-d / .016) * C(t.noise(6, 5) * 1.9 - .55), (.62, .55, .46), .65, .45, mul=True)      # 脏都在砖缝边上
    def cell(k): return (k % 5) * c, (k // 5) * c, (ix == k % 5) & (iy == k // 5)
    def curve(m, x, y, r, a0, a1, wd, amp, cy=1.): m[:] = np.maximum(m, t._line([(x + r * np.cos(a), y + r * cy * np.sin(a)) for a in np.linspace(a0, a1, 22)], wd, amp))
    for k in range(13, 20):      # 轮子来回碾：同一个圆心，一簇细弧，有深有浅，中间一团磨花
        x0, y0, on = cell(k); m = np.zeros((t.H, t.W), 'f4')
        for _ in range(g.integers(2, 4)):
            X, Y, r, a = x0 + g.uniform(-.1, .7), y0 + g.uniform(-.1, .7), g.uniform(.16, .42), g.uniform(0, 6.28)
            for _ in range(g.integers(7, 15)): q = a + g.normal(0, .35); curve(m, X + g.normal(0, .012), Y + g.normal(0, .012), r + g.normal(0, .022), q, q + g.uniform(.25, 1.1), g.choice([1, 1, 1, 2]), g.uniform(.12, .75))
        m = cv2.GaussianBlur(m, (0, 0), .8) * on; t.mix(m * C(t.noise(18, 4, .6) * 1.7 - .25), (.33, .31, .29), .62, .4); z = cv2.GaussianBlur(m, (0, 0), 26) * on; t.mix(C(z * 5), (.80, .775, .73), .6, .38, mul=True)
    for k in (3, 7, 10):
        x0, y0, on = cell(k); x, y, a, l = x0 + g.uniform(.12, .48), y0 + g.uniform(.12, .48), g.uniform(0, 3.1), g.uniform(.05, .11); line(t, [(x, y), (x + l * .5 * np.cos(a), y + l * .5 * np.sin(a) + .004), (x + l * np.cos(a), y + l * np.sin(a))], .003, (.36, .34, .32), .4, blur=2.)
    for k in range(20, 25):
        x0, y0, on = cell(k); q = lambda a=.05: (x0 + g.uniform(a, c - a), y0 + g.uniform(a, c - a))
        for _ in range(g.integers(1, 4)): x, y = q(); t.mix(C(t.blob(x, y, g.uniform(.004, .014), soft=.4)), (.23, .21, .19), g.uniform(.45, .8), .55, hei=.15)
        if k in (21, 23): x, y = q(); r = np.hypot(t.X - x, t.Y - y); t.mix(np.exp(-(r / .010) ** 2), (.55, .40, .24), .6, .5, mul=True); t.mix(np.exp(-(r / .0045) ** 4), (.17, .12, .08), .75, .7)
        if k in (20, 24): x, y = x0 + (k == 24) * c, y0 + c; m = C(t.blob(x, y, .03, soft=.12)) * on; t.mix(m, (.50, .43, .35), .9, .9, hei=-.9)
        if k == 22:
            a, P = .7, [(x0 + .003, y0 + .12)]
            while P[-1][0] < x0 + c - .02 and P[-1][1] < y0 + c - .02: a += g.normal(0, .12); P.append((P[-1][0] + .02 * np.cos(a), P[-1][1] + .02 * np.sin(a)))
            line(t, P, .0012, (.26, .22, .18), .85, -.5, .7)
    t.save(O + 'tiles')
@reg
def grime():
    """整块地面一张低清的脏（带透明）：过道踩黑、桌底没拖到、拖把水痕弧、墙根黑边。x 0–7，y −1.6–10.6"""
    w, h = 7., 12.2; t = Tex(w, h, 168, (.20, .165, .13), .62, 70); X, Y = t.X, t.Y - 1.6; a = np.zeros((t.H, t.W), 'f4'); n1, n2 = t.noise(1.2, 5), t.noise(5, 5, .6)
    aisle = np.exp(-((X - 1.95) / .42) ** 2) + np.exp(-((X - 5.15) / .45) ** 2) + .8 * np.exp(-((Y - .6) / .45) ** 2) + .8 * np.exp(-((Y + 1.1) / .4) ** 2) * (X > 4)
    desk = C((.95 - X) * 5) * (Y > .2) + C((.75 - np.abs(X - 3.5)) * 6) * (Y > 1.3) * (Y < 9.3) + C((X - 6.15) * 5) * (Y > 2.3); a += aisle * (.10 + .30 * n1 * n2) + desk * (.22 + .5 * n2 * (.4 + n1))
    wall = np.minimum.reduce([X, 7 - X, Y + 1.6, 10.6 - Y]); a += np.exp(-wall / .05) * (.4 + .6 * n2) * .8; col = np.maximum(np.maximum(3.55 - X, X - 4.10), np.maximum(5.15 - Y, Y - 5.70)); a += np.exp(-np.maximum(col, 0) / .05) * (.4 + .6 * n2) * .8
    for i in range(46):      # 拖把甩的弧：一条条水痕，干了留灰边
        x, y, r = t.rng.choice([1.9, 5.1, 2.1, 4.9]) + t.rng.normal(0, .3), t.rng.uniform(-1.4, 10.4), t.rng.uniform(.4, .8); b = t.rng.uniform(0, 6.28); L = t.rng.uniform(.6, 1.7); m = np.zeros_like(a)
        for k in range(5): m = np.maximum(m, t._line([(x + (r + k * .028) * np.cos(s), y + 1.6 + (r + k * .028) * np.sin(s) * .8) for s in np.linspace(b, b + L, 24)], t.rng.choice([1, 1, 2]), t.rng.uniform(.3, 1)))
        a += cv2.GaussianBlur(m, (0, 0), .9) * .13 * (.3 + n2)
    for x, y, r in ((2.0, 3.1, .16), (5.3, 6.4, .22), (1.75, 6.2, .10), (4.9, 1.2, .18), (1.3, 1.35, .09), (5.7, -1.1, .30)): m = t.blob(x, y + 1.6, r, soft=.3); a += C(m * .3 + C(1 - np.abs(m - .5) * 2.4) * .8) * .42      # 洒过饮料，干了一圈
    t.base = C(t.base * (1 + .5 * (n1[..., None] - .5))); t.rough = C(.26 + .28 * n2); t.save(O + 'grime', alpha=C(a * 1.15) * .66)
@reg
def ceil():
    """矿棉板 16 块一张（4×4，.6 米）：针孔 + 虫蛀纹，烟熏发黄，黄水渍，一块掉角"""
    t = Tex(2.4, 2.4, 853, (.80, .765, .68), .93, 80); g = t.rng; c = .6; m = np.zeros((t.H, t.W), 'f4')
    for _ in range(26000): x, y = g.uniform(0, t.W), g.uniform(0, t.H); cv2.circle(m, (int(x * 16), int(y * 16)), int(g.choice([.5, .7, .9, 1.3]) * 16), 1., -1, cv2.LINE_AA, 4)
    for _ in range(5200): x, y, a, l = g.uniform(0, t.W), g.uniform(0, t.H), g.normal(0, .5), g.uniform(3, 12); cv2.line(m, (int(x * 16), int(y * 16)), (int((x + l * np.cos(a)) * 16), int((y + l * np.sin(a)) * 16)), 1., int(g.choice([1, 1, 2])), cv2.LINE_AA, 4)
    t.mix(m, (.36, .31, .24), .72, hei=-.9); t.hei += (t.noise(60, 3) - .5) * .16; ix, iy = np.floor(t.X / c).astype(int), np.floor(t.Y / c).astype(int); u, w = t.X - ix * c, t.Y - iy * c; d = np.minimum.reduce([u, c - u, w, c - w]); tone = g.uniform(.80, 1.04, (4, 4)); yel = g.uniform(0, 1, (4, 4)); T = tone[iy, ix][..., None].astype('f4'); K = yel[iy, ix][..., None].astype('f4')
    t.base = C(t.base * T * (1 - K * .16 * np.array([.15, .45, 1.2], 'f4'))); t.blotch(.07, 2.5); t.mix(np.exp(-d / .012) * (.5 + .6 * t.noise(8, 4)), (.50, .43, .34), .6, mul=True)
    for k, sts in {1: [(.42, .40, .19)], 6: [(.2, .22, .16), (.36, .14, .10)], 11: [(.1, .5, .24)], 12: [(.3, .3, .27)], 14: [(.5, .08, .12)]}.items():
        x0, y0 = (k % 4) * c, (k // 4) * c; cell = (ix == k % 4) & (iy == k // 4)
        for x, y, r in sts:
            for j, q in enumerate((1., .72, .5)): b = t.blob(x0 + x, y0 + y, r * q, soft=.16) * cell; e = C(1 - np.abs(b - .45) * 2.6) * cell; t.mix(b, (.84, .70, .47), .42, mul=True); t.mix(e, (.60, .42, .22), .62, mul=True)
    for k in (3, 9):      # 出风口旁边：黑灰一道道
        x0, y0 = (k % 4) * c, (k // 4) * c; cell = (ix == k % 4) & (iy == k // 4); t.mix(C((1 - u / .38)) * t.noise(3, 4, .5, (1, 6)) * cell, (.30, .26, .22), .75, mul=True)
    m = C(t.blob(2 * c, 2 * c, .05, soft=.1)); t.mix(m, (.52, .46, .36), .9, hei=-2.); t.save(O + 'ceil')
@reg
def column():
    """方柱一整圈摊开 2.2×2.75：西面、北面灰镜面砖（.275×.55 错缝不错，竖贴），南面、东面橘漆。横向 0–.55 西、.55–1.10 南、1.10–1.65 东、1.65–2.2 北"""
    t = Tex(2.2, 2.75, 745, (.68, .43, .235), .5, 90); g = t.rng; X, Y = t.X, t.Y; tl = (X < .55) | (X > 1.65); u = np.mod(X, .275); v = np.mod(Y, .55)
    t.hei += (t.noise(2, 3) - .5) * 3 * ~tl + (t.noise(130, 2, .8) - .5) * .08 * ~tl; t.blotch(.12, 1.4); n = t.noise(1.1, 4)[..., None]; t.base = C(t.base * (1 - .12 * n * np.array([.4, 1., 1.4], 'f4')))
    k = tl.astype('f4'); cid = (np.floor(X / .275) * 7 + np.floor(Y / .55) * 13).astype(int) % 11; tone = g.uniform(.86, 1.12, 11)[cid]; cl = t.noise(3, 5, .55); t.mix(k, (.345, .355, .350), 1.); t.base = np.where(tl[..., None], C(t.base * (tone * (1 + .25 * (cl - .5)))[..., None]), t.base).astype('f4'); t.rough = np.where(tl, .10 + .13 * t.noise(7, 4), .46 + .14 * t.noise(3, 4)).astype('f4')
    gd = np.minimum.reduce([u, .275 - u, v, .55 - v]); t.mix(C((.0016 - gd) * 1600) * k, (.20, .19, .175), .95, .9, hei=-.8); t.mix(np.exp(-gd / .012) * k * t.noise(8, 4), (.55, .5, .43), .5, .4, mul=True)
    for _ in range(9): hand(t, g.uniform(0, 2.2), g.uniform(.9, 1.6), .17, g.uniform(.15, .35))
    for _ in range(12): t.tape(g.uniform(0, 2.2), g.uniform(.9, 1.9), .05, .02, g.normal(0, .4), g.uniform(.3, .7))
    for _ in range(9): x, y = g.uniform(.6, 1.6), g.uniform(.2, 1.9); t.mix(C(t.blob(x, y, g.uniform(.006, .028), soft=.12)), (.88, .86, .82), .95, .95, hei=-.5)
    t.scuff(70, (.05, 1.1), .16, (.30, .15, .07), .4, (.55, 1.65)); t.bottom(.35, (.55, .45, .36), .7); t.bottom(.08, (.3, .25, .2), .7); t.save(O + 'column')
def _emit(a, n, q=90): cv2.imwrite(f'{R}/scene/{O}{n}.jpg', (C(a) * 255 + .5).astype('u1')[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
def _panel(n, tubes, seed):
    """灯盘的亚克力面：里面三根管子透出来三道亮，四周发黄发暗，底下落了死虫子和灰"""
    S = 512; r = np.random.default_rng(seed); Y, X = np.mgrid[0:S, 0:S].astype('f4') / S; g = np.zeros((S, S), 'f4')
    for x, k in tubes: g += k * (np.exp(-((X - x) / .055) ** 2) * .45 + np.exp(-((X - x) / .17) ** 2) * .55) * C(np.minimum(Y, 1 - Y) * 14 + .25)
    g = C(g / 1.05) * .80 + .16 * max(k for _, k in tubes); d = np.minimum.reduce([X, 1 - X, Y, 1 - Y]); g *= .62 + .38 * C(d / .10); dirt = cv2.GaussianBlur(r.random((S, S)).astype('f4'), (0, 0), 24); dirt = (dirt - dirt.min()) / (dirt.max() - dirt.min()); g *= 1 - .16 * dirt; m = np.zeros((S, S), 'f4')
    for _ in range(90): x, y = r.uniform(.02, .98), 1 - abs(r.normal(0, .3)) % .97; a = r.uniform(0, 3.14); l = r.uniform(1, 5); cv2.line(m, (int(x * S), int(y * S)), (int(x * S + l * np.cos(a)), int(y * S + l * np.sin(a))), float(r.uniform(.3, .9)), int(r.choice([1, 1, 2, 3])), cv2.LINE_AA)
    g *= 1 - .75 * cv2.GaussianBlur(m, (0, 0), .8); t = C(g)[..., None]; _emit(t * (np.array([1., .70, .34]) * (1 - t) + np.array([1., .90, .66]) * t) ** .8, n)
@reg
def panel_a(): _panel('panel_a', [(.22, 1.), (.5, .95), (.78, 1.)], 1)
@reg
def panel_b(): _panel('panel_b', [(.22, .95), (.5, .10), (.78, .85)], 2)      # 中间一根灭了
@reg
def street():
    """门外：夜里的街，失焦。对面一排铺子（灯箱招牌、卷帘、亮着的橱窗）、二楼窗、路灯、停着的车、湿路面反光。一像素 7 毫米"""
    W, H_ = 2048, 1024; r = np.random.default_rng(21); im = np.zeros((H_, W, 3), 'f4'); im[:] = (.012, .012, .020); hz = 560; R1 = lambda X0, Y0, X1, Y1, c: cv2.rectangle(im, (int(X0), int(Y0)), (int(X1), int(Y1)), tuple(float(v) for v in c), -1)
    WM, CL = np.array([1., .70, .36]), np.array([.86, .93, 1.]); x = -40; k = 0
    while x < W:
        w = int(r.uniform(190, 300)); R1(x, 0, x + w, hz, np.array([.034, .030, .030]) * r.uniform(.6, 1.4))
        for i in range(w // 66):
            for j in range(4):
                if r.random() < .34: c = (WM if r.random() < .6 else CL) * r.uniform(.06, .42); X, Y = x + 20 + i * 66, 40 + j * 84; R1(X, Y, X + 36, Y + 46, c); R1(X + 17, Y, X + 19, Y + 46, c * .3)
        kind = (0, 1, 2, 0, 3, 1, 0, 2, 1)[k % 9]; sg = np.array([[.85, .10, .06], [.95, .62, .16], [.10, .42, .20], [.80, .14, .10], [.14, .26, .72]][k % 5]); k += 1
        if kind == 3: R1(x + 8, hz - 190, x + w - 10, hz - 146, sg * .05); [R1(x + 8, hz - 138 + q * 9, x + w - 10, hz - 133 + q * 9, (.07, .068, .07)) for q in range(15)]      # 关了门，卷帘
        else:
            R1(x + 8, hz - 196, x + w - 10, hz - 146, sg * .55); [R1(x + 26 + q * 40, hz - 186, x + 52 + q * 40, hz - 156, np.minimum(sg * .4 + .6, 1.) * .95) for q in range((w - 50) // 40)]; c = WM if kind != 1 else CL; R1(x + 12, hz - 138, x + w - 14, hz - 6, c * .30); R1(x + 12, hz - 138, x + w - 14, hz - 122, c * .85)
            for _ in range(26): X, Y = r.uniform(x + 14, x + w - 40), hz - r.choice([28, 56, 84, 110]); R1(X, Y, X + r.uniform(6, 24), Y + r.uniform(12, 22), c * np.array(r.uniform(.05, .9, 3)))
            X = x + w * r.uniform(.3, .7); R1(X, hz - 80, X + 20, hz - 6, (.02, .02, .025)); cv2.circle(im, (int(X + 10), hz - 90), 11, (.03, .024, .02), -1)
        x += w
    for X in (240, 1180, 1720): R1(X, hz - 46, X + 210, hz + 14, (.018, .02, .028)); R1(X + 40, hz - 80, X + 160, hz - 44, (.024, .028, .036)); R1(X + 200, hz - 24, X + 212, hz - 14, (.9, .05, .03)); R1(X - 2, hz - 24, X + 8, hz - 12, (.8, .7, .5))
    im = cv2.GaussianBlur(im, (0, 0), 7); rf = cv2.GaussianBlur(cv2.resize(im[hz - 330:hz][::-1], (W, H_ - hz)), (0, 0), sigmaX=9, sigmaY=40); n = cv2.GaussianBlur(r.random((H_ - hz, W)).astype('f4'), (0, 0), sigmaX=46, sigmaY=4); n = (n - n.min()) / (n.max() - n.min()); f = np.linspace(1, .25, H_ - hz)[:, None]; im[hz:] = rf * (.12 + .5 * n * f)[..., None] + .008
    B = np.zeros_like(im)
    for _ in range(34): X, Y = r.uniform(0, W), hz - r.uniform(10, 230) if r.random() < .75 else hz + r.uniform(20, 160); q = int(r.uniform(8, 17)); c = (WM, CL, np.array([1., .14, .08]), WM, np.array([.3, .9, .45]))[r.integers(0, 5)] * r.uniform(.10, .5); cv2.circle(B, (int(X), int(Y)), q, tuple(float(v) for v in c), -1, cv2.LINE_AA)
    for X, Y, q in ((420, 236, 26), (1010, 210, 28), (1560, 226, 26)): cv2.circle(B, (X, Y), q, (1., .60, .22), -1, cv2.LINE_AA)
    im = im + cv2.GaussianBlur(B, (0, 0), 1.6) + cv2.GaussianBlur(B, (0, 0), 50) * .5; _emit(C(im) ** (1 / 2.2), 'street')
@reg
def counter():
    """吧台：浅木纹贴面，前脸一张 2×1.2 米；磨白的边、贴过的广告印、脚踢黑"""
    t = Tex(2., 1.2, 1024, (.66, .47, .28), .4, 95).pbr('bamboo_veneer', 1.0, (.64, .44, .25), 1.6, .4); t.blotch(.10, 1.5); t.rough = C(.34 + .2 * t.noise(5, 4)); g = t.rng
    for x in (.5, 1., 1.5): t.mix(np.exp(-((t.X - x) / .0014) ** 2), (.15, .09, .05), .9, hei=-1.)
    t.scuff(60, (.02, .5), .22, (.18, .13, .09), .5); t.scuff(40, (.3, 1.1), .12, (.88, .74, .56), .4); t.bottom(.18, (.40, .32, .25), .8); t.edge(.012, (.9, .8, .66), .5)
    for _ in range(16): t.tape(g.uniform(.05, 1.95), g.uniform(.3, 1.15), .06, .02, g.normal(0, .5), .5)
    for _ in range(5): t.patch(g.uniform(.2, 1.8), g.uniform(.4, .9), .21, .297, (.74, .56, .36), .3)
    for _ in range(10): r = g.uniform(.028, .04); x, y = g.uniform(0, 2), g.uniform(0, 1.2); t.mix(C(1 - np.abs(np.hypot(t.X - x, t.Y - y) - r) / .0025) * t.noise(8, 4), (.36, .25, .16), .5, .25)
    dots(t, 120); t.save(O + 'counter')
@reg
def enamel():
    """冰柜、饮水机、空调的壳：白烤漆铁皮发黄，边角磕掉漆生锈，手摸的地方发灰，底下一截泥水印，撕过的贴纸胶"""
    t = Tex(2., 2., 760, (.80, .785, .73), .36, 97); g = t.rng; t.blotch(.06, 1.2); t.hei += (t.noise(1.2, 3) - .5) * 2.5 + (t.noise(90, 2, .8) - .5) * .05; t.mix(C(t.noise(1.4, 5) * 2 - 1.05), (.86, .80, .66), .55, mul=True); t.rough = C(.26 + .22 * t.noise(5, 4))
    for _ in range(6): x, y, r = g.uniform(.1, 1.9), g.uniform(.4, 1.7), g.uniform(.05, .11); e = np.hypot(t.X - x, t.Y - y) / r; t.hei -= np.exp(-e ** 2) * g.uniform(1., 2.6)      # 瘪坑
    t.bottom(.30, (.60, .53, .43), .7); t.bottom(.07, (.40, .33, .26), .7); t.smudge(.15, 1.1, .18, amt=.35); t.smudge(.8, 1.0, .22, amt=.30); t.smudge(1.5, 1.15, .2, amt=.35)
    for _ in range(18): t.tape(g.uniform(.05, 1.95), g.uniform(.7, 1.8), g.uniform(.03, .09), g.uniform(.015, .05), g.normal(0, .3), g.uniform(.3, .8))
    t.patch(.62, 1.55, .17, .11, (.74, .68, .56), .55, .8); t.scuff(72, (.02, .7), .16, (.38, .34, .30), .45); t.scuff(40, (.5, 1.9), .10, (.55, .50, .44), .35)
    for _ in range(40):
        x, y, r = g.uniform(0, 2), g.uniform(0, 2) * (1 if g.random() < .3 else .22), .0015 + .010 * g.random() ** 3; m = C(t.blob(x, y, r, soft=.3)); t.mix(cv2.GaussianBlur(m, (0, 0), 3), (.72, .52, .32), .6, mul=True); t.mix(m, (.36, .24, .16), .8, .9, hei=-.2)
        if g.random() < .18: t.drip(x, y, g.uniform(.05, .22), .006, (.60, .40, .22), .55)
    dots(t, 90); t.save(O + 'enamel')
@reg
def smear():
    """玻璃门、饮料柜玻璃的脏：只用粗糙度。手印、擦过的弧、底下溅的泥点"""
    t = Tex(2., 2., 760, (.5, .5, .5), .015, 96); g = t.rng; t.rough += .05 * C(t.noise(2.5, 4) * 1.6 - .6)
    for _ in range(14): x, y, r = g.uniform(0, 2), g.uniform(.3, 1.8), g.uniform(.25, .5); b = g.uniform(0, 6); m = np.zeros((t.H, t.W), 'f4'); [np.maximum(m, t._line([(x + (r + k * .012) * np.cos(a), y + (r + k * .012) * np.sin(a)) for a in np.linspace(b, b + 1.2, 20)], g.choice([1, 2, 4]), g.uniform(.3, 1)), out=m) for k in range(9)]; t.rough += cv2.GaussianBlur(m, (0, 0), 2) * .05
    for _ in range(30): q = t.rough.copy(); hand(t, g.uniform(.05, 1.95), g.normal(1.1, .22), .17, .55); t.rough = q + np.abs(t.rough - q) * .75
    t.rough += np.exp(-t.Y / .18) * .22 * t.noise(9, 4); m = np.zeros((t.H, t.W), 'f4'); [cv2.circle(m, (int(g.uniform(0, t.W)), int(t.H - abs(g.normal(0, .25)) * t.ppm)), int(g.choice([1, 1, 2, 3])), 1., -1, cv2.LINE_AA) for _ in range(800)]; t.rough += m * .4; t.rough = C(t.rough); t.save(O + 'smear')
if __name__ == '__main__':
    for n in sys.argv[1:] or ALL: t0 = time.time(); ALL[n](); print(n, f'{time.time() - t0:.1f}s', flush=True)
