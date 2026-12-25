"""连帽衫贴图 hoodie（2048²，盖 1.5×1.5 米的裁片；分区见 hero_simhood 的 UV）：.venv/bin/python scene/cafe/work/hero_hoodie.py"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
t = Tex(1.5, 1.5, 1365, (.300, .290, .285), .95, seed=6); X, Y = t.X, t.Y
n1, n2, n3 = t.noise(2.2, 4), t.noise(30, 4, .6), t.noise(420, 2, .8); fib = t.noise(260, 2, .8, stretch=(4, 1)); t.base *= (1 + (n1 - .5) * .10 + (n2 - .5) * .07 + (n3 - .5) * .16 + (fib - .5) * .10)[..., None]; t.mix(C((n3 - .74) * 6), (.46, .45, .44), .22); t.hei += (n2 - .5) * .10 + (n3 - .5) * .07
def line(x0, y0, x1, y1): L = np.hypot(x1 - x0, y1 - y0); u = ((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / L; v = (-(X - x0) * (y1 - y0) + (Y - y0) * (x1 - x0)) / L; return u, v, (u > 0) & (u < L)
def seam(x0, y0, x1, y1, two=True, off=.006):
    """缝份：鼓起一条，压着双明线，线两边洗得发白"""
    u, v, m = line(x0, y0, x1, y1); t.hei += m * (np.exp(-(v / .0055) ** 2) * .9 - np.exp(-(v / .0009) ** 2) * .9); t.mix(m * np.exp(-(np.abs(np.abs(v) - .0050) / .0022) ** 2) * (.4 + .8 * n2), (.40, .39, .385), .32)
    for o in ((-off, off) if two else (off,)): st = m * (np.abs(v - o) < .00065) * ((u / .0032) % 1 < .72); t.mix(st, (.40, .39, .38), .8, hei=.22); t.hei -= m * np.exp(-((v - o) / .0013) ** 2) * .30
def rib(x0, y0, x1, y1, vert=True):
    """罗纹：竖向一棱一棱"""
    m = (X > x0) & (X < x1) & (Y > y0) & (Y < y1); q = X if vert else Y; t.hei += m * np.abs(np.sin(np.pi * q / .0042)) ** .7 * .9; t.base *= (1 - m * .16 * (1 - np.abs(np.sin(np.pi * q / .0042)) ** .6))[..., None]
# 后片 x .003–.577；左前 .60–.885；右前 .90–1.187
rib(0, 0, .58, .058); rib(.60, 0, .886, .058); rib(.90, 0, 1.19, .058)
for a, b in ((0, .58), (.60, .886), (.90, 1.19)): seam(a, .060, b, .060)
seam(.040, .430, .040, .625); seam(.540, .430, .540, .625); seam(.202, .670, .040, .622); seam(.378, .670, .540, .622); seam(.849, .430, .849, .625); seam(.941, .430, .941, .625)
# 袋鼠兜（两前片各半个）：斜口
for ox, s in ((.886, -1), (.90, 1)): x = lambda q: ox + s * q; seam(x(.012), .235, x(.125), .235, False); seam(x(.125), .235, x(.205), .120, True); seam(x(.205), .120, x(.205), .062, False); u, v, m = line(x(.125), .235, x(.205), .120); t.mix(m * np.exp(-(np.abs(v) / .010) ** 2), (.38, .37, .365), .25); t.hei += C((.205 - np.abs(X - ox)) * 200) * C((.235 - Y) * 200) * C((np.abs(X - ox) < .21) * (Y < .235) * (Y > .06)) * .6
# 前襟：拉链旁边一道
for x in (.886 - .012, .90 + .012): seam(x, .0, x, .60, False, 0.)
# 袖子：y .705–1.125，x 0–.56 / .59–1.15；罗口在尽头
for ox in (0, .59): rib(ox + .490, .70, ox + .572, 1.13, False); seam(ox + .489, .70, ox + .489, 1.13); seam(ox, .912, ox + .49, .912, True)
# 帽子两片：x 1.205–1.49，y .003–.338 / .348–.683；x=1.205 是后中缝，x=1.49 是帽口
for y0 in (.003, .348): seam(1.207, y0, 1.207, y0 + .335); seam(1.205, y0 + .333, 1.49, y0 + .333); seam(1.466, y0, 1.466, y0 + .335, True, .003); m = (X > 1.468) & (Y > y0) & (Y < y0 + .336); t.hei += m * .7
# 起球、线头、灰、一点油印
g = np.random.default_rng(2); m = np.zeros((t.H, t.W), 'f4')
for _ in range(1500): x, y = g.uniform(0, 1.5), g.uniform(0, 1.13); r = g.uniform(.4, 1.3); cv2.circle(m, (int(x * t.ppm * 16), int((1.5 - y) * t.ppm * 16)), int(r * 16), float(g.uniform(.3, 1)), -1, cv2.LINE_AA, 4)
t.mix(m * (n2 > .45), (.44, .43, .42), .4, hei=.25)
for _ in range(60): x, y, a = g.uniform(0, 1.5), g.uniform(0, 1.13), g.uniform(0, 6.28); l = g.uniform(.003, .012); t.mix(t._line([(x, y), (x + l * .5 * np.cos(a), y + l * .5 * np.sin(a)), (x + l * np.cos(a + .6), y + l * np.sin(a + .6))], 1, .8), (.62, .60, .57), .6)
t.stain(.70, .33, .012, (.60, .52, .45), .5); t.stain(.31, .20, .02, (.75, .70, .66), .3); t.base = C(t.base).astype('f4'); t.hei = t.hei.astype('f4'); t.rough = t.rough.astype('f4'); t.save('cafe/tex/hero/hoodie')
