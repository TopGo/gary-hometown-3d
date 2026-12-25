"""hero 的三张桌面贴图：.venv/bin/python scene/cafe/work/hero_desk.py [a b c]。每张 1.0（沿 y）× .78（沿 x）米。
图里 x 朝右 = 世界 +y（北），图的下边 = 桌沿（人坐的那边，世界 x=.80），上边 = 靠墙。"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
W, H = 1.0, .78
def wood(t, seed):
    """蜜色橡木纹贴面：拿真木皮（wood_table_001，CC0）的花纹转 90° 顺着桌子长边，重新配成印刷贴面的颜色。没有真凹凸"""
    rng = np.random.default_rng(seed); g = cv2.imread(f'{PBR}/wood_table_001_base.jpg')[..., 2].astype('f4') / 255; g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE); g = g[::-1] if seed % 2 else g; n = int(1.02 * t.ppm); g = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA); g = np.roll(g, (int(rng.uniform(0, 1) * n), int(rng.uniform(0, 1) * n)), (0, 1))[:t.H, :t.W]
    big = cv2.GaussianBlur(g, (0, 0), .05 * t.ppm); lo, hi = np.percentile(g / big, [2, 98]); v = C((g / big - lo) / (hi - lo)); k = .18 + .82 * v ** .65; tone = 1 + (t.noise(1.2, 3, stretch=(3, 1)) - .5)[..., None] * .10
    base = np.array((.800, .590, .350), 'f4'); mid = np.array((.690, .480, .265), 'f4'); dark = np.array((.50, .315, .160), 'f4'); k = k[..., None]; c = np.where(k > .5, mid + (base - mid) * (k - .5) * 2, dark + (mid - dark) * k * 2)
    t.base = C(c * tone).astype('f4'); t.rough = .33 + .07 * (1 - v) + .06 * t.noise(3, 4); t.hei = (v - .5) * .012
def ring(t, x, y, r, w=.0016, amt=.5, col=(.55, .38, .22), brk=.45, fill=.06):
    """杯底圈：断断续续，一边重一边轻"""
    d = np.hypot(t.X - x, (t.Y - y) * 1.0); a = np.arctan2(t.Y - y, t.X - x); g = np.exp(-((d - r) / w) ** 2) * C(.55 + .7 * np.cos(a - t.rng.uniform(0, 6)) + (t.noise(30, 3) - brk) * 2.2); t.mix(g, col, amt, rough=.22, mul=True); t.mix(C((r - d) * 300) * (.4 + .8 * t.noise(25, 3)), col, fill, rough=.27, mul=True)
def grime(t, arm, seed):
    """手肘和鼠标那块磨哑、磨浅；油光；缝里和靠墙处积灰"""
    n1, n2 = t.noise(7, 5), t.noise(28, 4)
    for x, y, rx, ry, a in arm:
        m = np.exp(-(((t.X - x) / rx) ** 2 + ((t.Y - y) / ry) ** 2)) * (.35 + .9 * n1); t.mix(m, (.93, .80, .62), a * .34); t.rough = t.rough * (1 - .35 * m * a) + .24 * .35 * m * a
    t.mix(C((t.Y - (H - .30)) / .28) * (.35 + .8 * n1), (.66, .60, .52), .42, rough=.72, mul=True)      # 靠墙一片灰
    t.mix(C((n1 - .55) * 3) * (.3 + .7 * n2), (.80, .72, .60), .35, rough=.55, mul=True)
    e = np.minimum(t.X, W - t.X); t.mix(np.exp(-e / .006) * (.5 + .8 * n2), (.35, .26, .18), .75, rough=.7, mul=True)      # 两张桌子的接缝：黑泥
def front_edge(t, bare):
    """桌沿：贴面磨穿露出底下的浅色基材，边上黑一线"""
    y = t.Y; m = C(1.05 - y / .0045) * (.10 + .75 * t.noise(9, 4)); 
    for x, r, dp in bare: m = np.maximum(m, C(1.25 - np.hypot((t.X - x) / r, y / dp)))
    t.wear(m, (.58, .42, .26), .65, .60, 4, 60); t.wear(C(m * 1.25 - .55), (.78, .66, .48), .8, .80, 5, 75)
    t.mix(np.exp(-y / .0030), (.35, .24, .15), .5, rough=.5, mul=True); t.hei -= C(m - .55) * .25
def burn(t, x, y, ang, l=.018, w=.0032):
    """烟头烫的：焦黑芯、黄棕晕"""
    c, s = np.cos(ang), np.sin(ang); u, v = (t.X - x) * c + (t.Y - y) * s, -(t.X - x) * s + (t.Y - y) * c; d = np.hypot(np.maximum(np.abs(u) - l / 2, 0), v); t.mix(np.exp(-(d / w / 1.9) ** 2), (.62, .38, .16), .75, mul=True); t.mix(C(1.35 - d / w) * (.7 + .4 * t.noise(60, 2)), (.075, .05, .035), .93, rough=.75, hei=-.12)
def speck(t, n, rng, rs=(.0004, .0014), col=(.30, .20, .12), amt=.7, box_=(0, 0, W, H)):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n): x, y = t.px(rng.uniform(box_[0], box_[2]), rng.uniform(box_[1], box_[3])); r = rng.uniform(*rs) * t.ppm; cv2.ellipse(m, (int(x * 16), int(y * 16)), (int(r * 16), int(r * rng.uniform(.5, 1) * 16)), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(.4, 1)), -1, cv2.LINE_AA, 4)
    t.mix(m, col, amt, rough=.5)
def scratches(t, n, rng, lmax=.16):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H * .8); a = rng.normal(0, .9); l = rng.uniform(.01, lmax) * rng.uniform(.2, 1); b = rng.normal(0, .25); P = [(x + l * q * np.cos(a + b * q), y + l * q * np.sin(a + b * q)) for q in np.linspace(0, 1, 7)]; m = np.maximum(m, t._line(P, 1, rng.uniform(.15, .8)))
    t.mix(m * (.3 + .8 * t.noise(40, 2)), (.90, .77, .58), .45, rough=.55)
def label(t, x, y, n):
    """桌角的机号贴纸：透明胶压着，磨花了"""
    w, h = .052, .030; m = C((w / 2 - np.abs(t.X - x)) * 1500) * C((h / 2 - np.abs(t.Y - y)) * 1500); t.mix(m, (.90, .88, .80), .92, rough=.30, hei=.06); t.text(x - .021, y + .0125, n, 'hei', .0225, (.72, .10, .08), jitter=0, alpha=.95); t.wear(m * (.42 + .25 * C(1 - (w / 2 - np.abs(t.X - x)) / .006)), (.70, .58, .42), .9, .6, 8, 90); m2 = C((w / 2 + .006 - np.abs(t.X - x)) * 1500) * C((h / 2 + .005 - np.abs(t.Y - y)) * 1500); t.mix(m2, (.93, .87, .72), .35, rough=.16, mul=True)
def make(k):
    ppm = 1500 if k != 'b' else 2048; sd = dict(a=11, b=22, c=33)[k]; t = Tex(W, H, ppm, seed=sd); rng = np.random.default_rng(sd); wood(t, sd)
    if k == 'b':      # B 座：键盘在 x .40–.86（图上 X = y-1.25），离桌沿 .10–.33
        grime(t, [(.36, .06, .16, .09, 1.), (.92, .10, .15, .10, 1.), (.62, .05, .22, .05, .7)], sd); front_edge(t, [(.36, .11, .016), (.60, .07, .009), (.86, .05, .012)]); ring(t, .345, .068, .049, .0017, .62, (.60, .36, .18)); ring(t, .305, .085, .049, .0014, .34, (.62, .42, .24)); ring(t, .80, .30, .032, .0013, .5); ring(t, .22, .42, .033, .0015, .38)
        t.stain(.43, .045, .016, (.78, .40, .16), .55); t.stain(.455, .062, .006, (.78, .40, .16), .6); speck(t, 40, rng, (.0005, .0022), (.70, .30, .08), .62, (.24, .01, .50, .16)); burn(t, .18, .055, 1.2); burn(t, .955, .26, .4, .010); label(t, .075, .735 - .02, '02')
    if k == 'a':
        grime(t, [(.25, .08, .16, .10, 1.), (.75, .10, .16, .10, .8)], sd); front_edge(t, [(.30, .10, .014), (.72, .08, .010)]); ring(t, .17, .28, .033, .0014, .5); ring(t, .82, .20, .033, .0014, .4); burn(t, .50, .035, 1.5, .012); burn(t, .57, .05, .2, .016); label(t, .075, .715, '01'); t.stain(.70, .40, .05, (.74, .56, .38), .4)
    if k == 'c':
        grime(t, [(.30, .08, .17, .10, 1.), (.80, .10, .15, .10, .9)], sd); front_edge(t, [(.24, .09, .012), (.52, .05, .008), (.80, .10, .015)]); [ring(t, x, y, .033, .0014, a) for x, y, a in ((.12, .19, .55), (.15, .21, .4), (.88, .33, .4))]; burn(t, .07, .10, .8, .014); label(t, .075, .715, '03'); t.stain(.64, .33, .04, (.60, .42, .26), .45)
    scratches(t, 210, rng); speck(t, 260, rng); speck(t, 120, rng, (.0002, .0006), (.95, .92, .86), .6); t.scuff(24, y=(.02, .5), lmax=.12, color=(.50, .38, .26), amt=.22); t.hei = t.hei.astype('f4'); t.rough = t.rough.astype('f4'); t.base = C(t.base).astype('f4'); t.save(f'cafe/tex/hero/desk_{k}'); print(k, t.base.shape)
for k in sys.argv[1:] or 'abc': make(k)
