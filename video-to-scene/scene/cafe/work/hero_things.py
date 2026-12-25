"""hero 零碎图集 things（2048²）：.venv/bin/python scene/cafe/work/hero_things.py
分区 px（左上 x,y,w,h）见 hero_things.PXR（建模那边同一张表）"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
PXR = dict(tea=(0, 0, 1024, 310), water=(1024, 0, 1024, 240), pad=(0, 312, 1024, 854), card=(1026, 242, 540, 340), cardb=(1568, 242, 480, 302), slip=(1026, 584, 396, 820), nap=(1424, 584, 624, 624), rest=(0, 1168, 1024, 164), can=(0, 1334, 1020, 480), capw=(1424, 1210, 200, 60), capb=(1640, 1210, 200, 60), foam=(1424, 1274, 300, 300))
A = Tex(2.048, 2.048, 1000, (.6, .6, .6), .5)
def put(t, n):
    x, y, w, h = PXR[n]; f = lambda a: cv2.resize(a.astype('f4'), (w, h), interpolation=cv2.INTER_AREA); s = np.s_[y:y + h, x:x + w]; A.base[s] = C(f(t.base)); A.rough[s] = C(f(t.rough)); A.metal[s] = C(f(t.metal)); A.hei[s] = f(t.hei) * (w / t.w) / 1000
def band(t, x0, y0, x1, y1, col, amt=1., soft=9000, **k): t.mix(C((t.X - x0) * soft) * C((x1 - t.X) * soft) * C((t.Y - y0) * soft) * C((y1 - t.Y) * soft), col, amt, **k)
def disc(t, x, y, r, col, amt=1., **k): t.mix(C(1 + (r - np.hypot(t.X - x, t.Y - y)) * 9000), col, amt, **k)
def orange(t, x, y, r):
    """画的一片橙子"""
    disc(t, x, y, r, (.95, .50, .06)); disc(t, x, y, r * .91, (.99, .90, .66)); a = np.arctan2(t.Y - y, t.X - x); d = np.hypot(t.X - x, t.Y - y) / r; s = np.abs(((a / (2 * np.pi) * 9) % 1) - .5) * 2; m = C((.84 - d) * 25) * C((d - .10) * 25) * C((.93 - s * (.35 + .65 * 1)) * 8 * d ** .3 + .3 * (d - .4)); t.mix(m, (.99, .62, .10)); t.mix(m * t.noise(260, 3, stretch=(1, 1)), (1., .78, .25), .55)
def tea():
    t = Tex(.204, .062, 5000, (.955, .755, .085), .28, seed=1); t.mix(C(t.Y / .062), (.985, .86, .30), .55); t.mix(C((.013 + .004 * np.sin(t.X * 62) - t.Y) * 4000), (.62, .16, .04)); t.mix(C(1.4 - np.abs(t.Y - .0142 - .004 * np.sin(t.X * 62)) / .0006), (.99, .95, .85))
    for x in (.035, .137):
        orange(t, x + .031, .030, .0135); orange(t, x + .043, .021, .0085)
        for dx, dy, c in ((.0007, -.0008, (.55, .12, .03)), (0, 0, (.99, .97, .90))): t.text(x - .018 + dx, .0575 + dy, '橙子', 'xing', .0215, c, 0, jitter=0, alpha=1); t.text(x - .010 + dx, .0375 + dy, '红茶', 'xing', .0215, c, 0, jitter=0, alpha=1)
        t.text(x - .024, .0545, '慢\n半\n拍', 'li', .0052, (.60, .12, .04), jitter=0, spacing=1.15); t.text(x - .020, .0095, '净含量 500毫升   果汁型茶饮料', 'hei', .0034, (.99, .95, .85), jitter=0)
    band(t, .086, .017, .110, .058, (.99, .96, .88)); t.text(.0872, .0572, '配料：水、白砂糖、红茶、\n橙汁（浓缩）、柠檬酸、\n食用香精、维生素C\n\n冷藏后味道更好\n开瓶后请尽快喝完', 'hei', .00185, (.30, .10, .04), jitter=0, spacing=1.35); g = np.random.default_rng(4); q = .0885
    while q < .107: b = g.choice([.0003, .0003, .0006]); band(t, q, .0185, q + b, .030, (.06, .05, .05)); q += b + g.choice([.0004, .0006, .0008])
    t.hei += (t.noise(50, 3) - .5) * .12; t.rough += (t.noise(30, 4) - .5) * .12; t.mix(C(1 - np.abs(t.X - .2025) / .0005), (.99, .93, .70), .6); return t
def water():
    t = Tex(.204, .048, 5000, (.90, .94, .97), .28, seed=2); m = .017 + .006 * np.sin(t.X * 62 + 1) + .003 * np.sin(t.X * 123); t.mix(C((m - t.Y) * 3000), (.10, .36, .66)); t.mix(C((m - .006 - t.Y) * 3000), (.05, .22, .50)); t.mix(C(1.3 - np.abs(t.Y - m) / .0007), (1, 1, 1))
    for x in (.02, .122): t.text(x, .043, '北坡', 'li', .0185, (.05, .22, .50), jitter=0, alpha=1); t.text(x + .042, .036, '饮用纯净水', 'hei', .0062, (.05, .22, .50), jitter=0); t.text(x + .042, .0285, 'BEI PO WATER', 'en', .0036, (.10, .36, .66), jitter=0); t.text(x, .008, '净含量 550毫升', 'hei', .0036, (.92, .95, .98), jitter=0)
    t.hei += (t.noise(50, 3) - .5) * .10; return t
def pad():
    """黑布鼠标垫：手腕那一片磨得发亮发灰，边上起毛，落了饼干渣和灰"""
    t = Tex(.240, .200, 4200, (.040, .040, .043), .88, seed=3); wv = np.sin(t.X * 2 * np.pi / .00095) * np.sin(t.Y * 2 * np.pi / .00095); t.base *= (1 + .16 * wv[..., None]); t.hei += wv * .035; n = t.noise(22, 5); m = np.exp(-(((t.X - .135) / .060) ** 2 + ((t.Y - .075) / .048) ** 2)); t.mix(m * (.5 + .6 * n), (.105, .103, .100), .85, rough=.60); t.mix(C((n - .55) * 3), (.13, .125, .115), .38)
    e = np.minimum.reduce([t.X, .24 - t.X, t.Y, .2 - t.Y]); t.mix(np.exp(-e / .0016) * (.4 + n), (.17, .16, .15), .7); t.text(.012, .188, '流星网吧', 'hei', .012, (.42, .42, .41), jitter=0, alpha=.55); g = np.random.default_rng(3)
    for _ in range(420): r = g.uniform(.00012, .0005) * (1 if g.random() < .93 else 2.2); t.mix(C(1.5 - np.hypot(t.X - g.uniform(0, .24), (t.Y - g.uniform(0, .2)) * g.uniform(.6, 1)) / r) if r > .0004 else 0 * n, (.62, .50, .34), .7, hei=.15)
    t.mix(C((t.noise(700, 1) - .86) * 9), (.34, .33, .31), .7); t.stain(.05, .06, .014, (.55, .42, .32), .35); return t
def card(back=False):
    t = Tex(.0856, .054, 6300, (.10, .20, .46), .22, seed=5)
    if not back:
        t.mix(C(t.Y / .054), (.42, .10, .42), .8); g = np.random.default_rng(6); [disc(t, g.uniform(0, .0856), g.uniform(.01, .054), g.uniform(.0001, .0003), (.95, .95, 1.), g.uniform(.3, 1)) for _ in range(60)]; u = (t.X - .058) * .8 + (t.Y - .040) * -.6; v = (t.X - .058) * .6 + (t.Y - .040) * .8; t.mix(np.exp(-np.abs(v) / (.0003 + .0022 * C(u / .03))) * (u > 0) * C(1 - u / .034), (1., .86, .45), .9); disc(t, .058, .040, .0021, (1., .95, .75))
        t.text(.006, .0485, '流星网吧', 'xing', .0125, (.98, .95, .85), jitter=0, alpha=1); t.text(.0065, .0325, '上 网 卡', 'hei', .0068, (.98, .95, .85), jitter=0); t.text(.0065, .0125, 'No. 000733', 'en', .0052, (.98, .85, .45), jitter=0); t.text(.050, .0105, '押金 10 元  凭卡上下机', 'hei', .0028, (.92, .90, .95), jitter=0)
    else: t.base[:] = (.90, .89, .86); band(t, 0, .038, .0856, .048, (.07, .065, .06), rough=.3); t.text(.006, .033, '1. 本卡限本人使用，不得转借\n2. 离开时请到吧台下机退押金\n3. 余额 30 天内有效，遗失不补\n4. 未成年人禁止入内', 'hei', .0030, (.20, .20, .24), jitter=0, spacing=1.45)
    t.scuff(40, y=(.002, .052), lmax=.02, color=(.80, .80, .82), amt=.35); e = np.minimum.reduce([t.X, .0856 - t.X, t.Y, .054 - t.Y]); t.mix(np.exp(-e / .0004) * t.noise(150, 2), (.9, .9, .88), .8); t.rough += (t.noise(70, 4) - .4) * .3; return t
def slip():
    """热敏小票：字发灰，折过一道"""
    t = Tex(.058, .120, 6800, (.925, .915, .885), .55, seed=7); ink = (.23, .22, .26); w = lambda y, s, k=.0036, x=.005: t.text(x, y, s, 'hei', k, ink, jitter=.01, alpha=.82)
    w(.115, '流星网吧', .0072, .0135); w(.1050, '--------------------------------'); w(.1000, '机号：01      区：大厅'); w(.0945, '卡号：000733'); w(.0890, '上机：20:17'); w(.0835, '预付：5.00 元'); w(.0780, '单价：3.00 元/时'); w(.0725, '可用：1 小时 40 分'); w(.0670, '--------------------------------'); w(.0620, '北坡纯净水   x1     1.50'); w(.0565, '--------------------------------'); w(.0515, '合计：6.50 元', .0050); w(.0430, '收：10.00   找：3.50'); w(.0370, '请保管好随身物品\n贵重物品丢失概不负责\n禁止吸烟  请勿大声喧哗'); w(.0170, '收银：小鹿   20:16:52')
    f = np.exp(-np.abs(t.Y - .058) / .0006); t.mix(f, (.80, .78, .74), .5, hei=-.15); t.hei += (t.noise(25, 3) - .5) * .5; t.mix(C((.0012 - t.Y) * 3000 * t.noise(400, 1)), (.75, .73, .70), .6); return t
def nap():
    """餐巾纸：边上一圈压花点，擦过嘴，橙黄油印"""
    t = Tex(.200, .200, 3100, (.935, .930, .915), .92, seed=8); e = np.minimum.reduce([t.X, .2 - t.X, t.Y, .2 - t.Y]); dots = C((np.sin(t.X * 2 * np.pi / .0022) * np.sin(t.Y * 2 * np.pi / .0022) - .3) * 3); t.hei += dots * C(1 - np.abs(e - .010) / .006) * .22; t.hei += (t.noise(900, 2) - .5) * .05; t.base *= 1 + (t.noise(500, 2)[..., None] - .5) * .05
    for x, y, r, a in ((.120, .085, .015, .75), (.135, .100, .008, .6), (.060, .140, .010, .5), (.085, .060, .006, .6)): m = t.blob(x, y, r, 9, .8); t.mix(m, (.93, .70, .30), a, mul=True); t.mix(C(1 - np.abs(m - .35) * 5) * (m > .02), (.88, .62, .28), a * .4, mul=True)
    return t
def rest():
    t = Tex(.440, .070, 2300, (.045, .045, .047), .80, seed=9); t.hei += (t.noise(900, 2) - .5) * .06; n = t.noise(18, 5); t.mix(np.exp(-((t.Y - .040) / .018) ** 2) * (.4 + .8 * n) * C(1.2 - np.abs(t.X - .22) / .19), (.13, .125, .12), .8, rough=.48); t.mix(C((n - .6) * 4), (.16, .15, .14), .4); t.scuff(12, y=(.01, .06), lmax=.03, color=(.30, .28, .26), amt=.35); return t
def can():
    t = Tex(.207, .098, 5000, (.06, .38, .34), .26, seed=10); t.metal[:] = .55; t.mix(C((t.Y - .055 - .010 * np.sin(t.X * 30.35)) * 2500), (.93, .95, .94)); 
    for x in (.012, .115): t.text(x, .046, '冰格子', 'xing', .024, (.97, .98, .97), .08, jitter=0, alpha=1); t.text(x + .004, .082, '青柠味汽水', 'hei', .0080, (.06, .38, .34), jitter=0); t.text(x + .004, .012, '净含量 330毫升', 'hei', .0042, (.93, .95, .94), jitter=0)
    g = np.random.default_rng(5); [disc(t, g.uniform(0, .207), g.uniform(.005, .09), g.uniform(.0004, .0013), (.75, .93, .88), g.uniform(.2, .6)) for _ in range(80)]; return t
def cap(col):
    t = Tex(.100, .030, 2000, col, .42, seed=11); t.hei += (np.sin(t.X * 2 * np.pi / .00105) > 0) * .10 * (t.Y < .024); t.base *= 1 + (t.noise(40, 3)[..., None] - .5) * .06; return t
def foam(): t = Tex(.1, .1, 3000, (.05, .05, .05), .9, seed=12); t.hei += (t.noise(600, 2) - .5) * .3; return t
for n, f in dict(tea=tea, water=water, pad=pad, card=card, cardb=lambda: card(True), slip=slip, nap=nap, rest=rest, can=can, capw=lambda: cap((.93, .93, .91)), capb=lambda: cap((.12, .34, .68)), foam=foam).items(): put(f(), n)
A.save('cafe/tex/hero/things')
