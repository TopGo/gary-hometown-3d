"""耳机专属贴图：耳垫皮、头梁皮、黑亮圆盘"""
import sys, pathlib; _S = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_S), str(_S / 'props'), str(_S / 'props/work')]
from common import *; import hpdata as D
OR = (.885, .400, .165); DK = (.60, .46, .38)      # 橘色皮（sRGB）；压暗用
def leather(t, tile=.030, nor=.55, keep=.6): t.pbr('grunge_leather', tile, OR, keep, nor); t.rough = C(.50 + (t.rough - t.rough.mean()) * .6); t.blotch(.07, 20); return t
def stitch(t, P, l=.0021, gap=.0011, w=.00055, color=(.93, .50, .24)):
    """沿折线 P 缝一道线：针脚鼓起、两头扎下去"""
    P = np.array(P); d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); s = 0; m = np.zeros((t.H, t.W), 'f4'); h = m.copy(); at = lambda q: (np.interp(q, d, P[:, 0]), np.interp(q, d, P[:, 1]))
    h = np.maximum(h, t._line(P, .0016 * t.ppm)); h = cv2.GaussianBlur(h, (0, 0), .0005 * t.ppm); t.mix(h, DK, .28, hei=-.16, mul=True)
    while s < d[-1] - l: m = np.maximum(m, t._line([at(s), at(s + l)], w * t.ppm)); s += l + gap
    e = cv2.GaussianBlur(m, (0, 0), .00012 * t.ppm); return t.mix(e, color, .95, rough=.7, hei=.16)
def peel(t, x, y, r, amt=1.):
    """人造革起皮：露出里头的浅布底，边上翘一点、有裂"""
    n = t.noise(420, 4, .6); d = np.hypot((t.X - x) * .55, (t.Y - y) * 1.3) / r; m = C((1 - d + (n - .5) * 1.5) * 5) * amt; rim = C(1 - np.abs(m - .45) * 2.6); w = .5 + .25 * np.sin(t.X * 6.283 / .0005) + .25 * np.sin(t.Y * 6.283 / .0005); t.mix(m, tuple(np.array((.80, .55, .37))), .8, rough=.92, hei=-.05); t.hei += m * w * .02; return t.mix(rim, (.70, .30, .12), .5, rough=.7, hei=.03)
def cracks(t, x, y, r, amt=.5):
    d = C(1 - np.hypot(t.X - x, t.Y - y) / r); n = t.noise(700, 3, .55); m = C(1 - np.abs(n - .5) * 22) * d; return t.mix(m, (.55, .24, .11), amt, rough=.75, hei=-.03)
# ---- 耳垫：横向绕一圈 264mm，竖向从背面外沿绕到内孔
P = np.array(D.pad_prof(400)); vl = float(np.hypot(np.diff(P[:, 2]), np.diff(P[:, 3])).sum()); U = 2 * np.pi * D.RO
t = leather(Tex(U, vl, 7700, seed=4)); vs = D.v_of(D.SEAM) * vl; vf = D.v_of(-.5) * vl
ma = np.zeros((t.H, t.W), 'f4'); mb = ma.copy(); BL = lambda m, r: cv2.GaussianBlur(m, (0, 0), r * t.ppm)
for a, wd, dp, ln, sk in D.PLEAT:      # 压褶：从缝线往两边发出的细折，越往罩面越浅
    for x0 in (a * U, (a - 1) * U, (a + 1) * U):
        if not -.02 < x0 < U + .02: continue
        L = .0045 + .0085 * ln; y = np.linspace(0, 1, 7)
        for q0, q1 in zip(y, y[1:]): ma = np.maximum(ma, t._line([(x0 + sk * .2 * q0 ** 1.5, vs + .0004 + L * q0), (x0 + sk * .2 * q1 ** 1.5, vs + .0004 + L * q1)], .0005 * t.ppm, dp * (1 - q0) ** .7))
        if (a * 977) % 1 < .8: mb = np.maximum(mb, t._line([(x0 + .001, vs - .0004), (x0 + .001 - sk * .1, vs - .0035)], .0004 * t.ppm, dp))
t.mix(BL(ma, .00025), DK, .34, rough=.60, hei=-.17, mul=True); t.mix(BL(ma, .0011), DK, .5, mul=True); t.hei -= BL(ma, .0012) * .8; t.mix(BL(mb, .00026), DK, .35, hei=-.14, mul=True)
g = np.exp(-((t.Y - vs) / .0007) ** 2); t.mix(g, DK, .75, rough=.8, hei=-.35, mul=True); t.mix(np.exp(-((t.Y - vs - .0016) / .0008) ** 2), (1, .99, .97), .0, rough=.45, hei=.12)
face = np.exp(-((t.Y - vf) / .0085) ** 2); t.mix(face * (.5 + .7 * t.noise(40, 4)), (.90, .84, .78), .45, rough=.36, mul=True); t.mix(grime(t, 40, .4) * face, (.72, .60, .50), .5, mul=True)      # 贴脸那一圈：油亮、发暗
t.mix(np.exp(-t.Y / .004), DK, .6, rough=.75, mul=True); t.mix(np.exp(-(vl - t.Y) / .006), DK, .5, rough=.7, mul=True)
for x, r in ((.071, .0020), (.0745, .0009)): peel(t, x, vf + .004, r); cracks(t, x, vf + .003, .012, .55)
cracks(t, .14, vf + .002, .016, .35); specks(t, 120, (.00005, .00016), (.50, .42, .36), .5); hairs(t, 5, color=(.75, .7, .62)); t.save('props/tex/hp_pad')
# ---- 头梁外壳 / 软垫：横向沿头梁走 .30 米，竖向绕截面一圈
def strip(name, w, h, sd, lines, wrinkle=0., grime=.4):
    t = leather(Tex(w, h, 6800, seed=sd)); mid = h * .75
    if wrinkle:      # 头顶压出来的横褶
        ma = np.zeros((t.H, t.W), 'f4')
        for i in range(46):
            x = w * (i + .5 + t.rng.uniform(-.3, .3)) / 46; L = t.rng.uniform(.010, .024) * (.4 + .6 * np.exp(-((x / w - .5) / .3) ** 2)); y = mid + t.rng.normal(0, .002); q = np.linspace(-1, 1, 9); bd = t.rng.normal(0, .0007)
            for a, b in zip(q, q[1:]): ma = np.maximum(ma, t._line([(x + bd * a * a, y + a * L / 2), (x + bd * b * b, y + b * L / 2)], .0003 * t.ppm, t.rng.uniform(.8, 1) * (1 - a * a) ** .8 * (.35 + .65 * np.exp(-((x / w - .5) / .22) ** 2))))
        t.mix(cv2.GaussianBlur(ma, (0, 0), .00030 * t.ppm), DK, .30, hei=-.06, mul=True); t.hei -= cv2.GaussianBlur(ma, (0, 0), .0011 * t.ppm) * .38
        k = np.exp(-((t.X - w * .5) / .075) ** 2) * np.exp(-((t.Y - mid) / .008) ** 2); t.mix(k * (.5 + .7 * t.noise(40, 4)), (.84, .76, .69), .55, rough=.38, mul=True); peel(t, w * .56, mid + .002, .0026); peel(t, w * .575, mid - .001, .0014); cracks(t, w * .55, mid, .024, .6)
    for y in lines: stitch(t, [(x, y + .00025 * np.sin(x * 90 + sd)) for x in np.linspace(0, w, 60)])
    for x in (0, w): t.mix(np.exp(-np.abs(t.X - x) / .006), DK, .5, rough=.7, mul=True)
    scratches(t, 26, (.003, .016), amt=.16); scratches(t, 14, (.002, .01), True, .25); specks(t, 150, (.00005, .00015), (.45, .38, .33), .5); t.save('props/tex/' + name)
strip('hp_band', .300, .0740, 6, (.0052, .0320), 0.)
strip('hp_cush', .300, .0780, 7, (.0035, .0355), 1.)
# ---- 圆盘：直径 46mm
t = Tex(.046, .046, 22000, (.052, .052, .056), .07, 9); r = np.hypot(t.X - .023, t.Y - .023); a = np.arctan2(t.Y - .023, t.X - .023); g = np.random.default_rng(1).normal(size=4000).astype('f4'); g = cv2.GaussianBlur(g[None], (0, 0), 2.)[0]; g /= np.abs(g).max(); ln = g[np.clip((r / .033 * 3999).astype(int), 0, 3999)]; t.hei += ln * .0011 * (r < .0205); t.rough = C(t.rough + .05 * np.abs(ln))
gold = np.exp(-((r - .0068) / .00016) ** 2) + .7 * np.exp(-((r - .0195) / .00018) ** 2); t.mix(gold, (.15, .15, .16), .8, rough=.3)
for i, L in enumerate((.0020, .0034, .0046, .0030, .0016)): x = .023 + (i - 2) * .0013; t.mix(C((L / 2 - np.abs(t.Y - .023)) * 9000) * C((.00026 - np.abs(t.X - x)) * 16000), (.34, .34, .35), .55, rough=.35)      # 虚构的小标：五根短条
t.mix(C((t.noise(60, 4) - .42) * 2), None, .8, rough=.16); fingerprint(t, .030, .030, .0075, .5, .9, .30); fingerprint(t, .0125, .017, .007, -.3, .8, .27); scratches(t, 60, (.002, .014), amt=.10, rough=.35, hei=-.0015); specks(t, 170, (.00004, .00013), (.55, .53, .50), .7, .003); hairs(t, 7, (.0015, .006), (.6, .58, .54), .5); t.mix(np.exp(-np.abs(r - .0215) / .0006), (.32, .30, .27), .35, rough=.7); t.save('props/tex/hp_disc')
