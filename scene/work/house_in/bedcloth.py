"""卧室窗帘的花布：老式大花，晒褪了。2.0×1.7 米一张。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
from PIL import Image, ImageDraw, ImageFilter
import numpy as np, random, math
O = ROOT_DIR + '/scene/tex/house_in/'; r = random.Random(8); W, H = 1200, 1020
im = Image.new('RGB', (W, H), (206, 176, 160)); d = ImageDraw.Draw(im)
def petal(x, y, a, L, w, c): P = [(x + math.cos(a) * L * t - math.sin(a) * w * math.sin(math.pi * t ** .8) * s, y + math.sin(a) * L * t + math.cos(a) * w * math.sin(math.pi * t ** .8) * s) for s in (1, -1) for t in ([i / 10 for i in range(11)] if s == 1 else [i / 10 for i in range(10, -1, -1)])]; d.polygon(P, fill=c)
def flower(x, y, R, c):
    for k, (n, q, sh) in enumerate(((9, 1., 0), (7, .74, 14), (6, .50, 28))):
        for i in range(n): petal(x, y, i * 6.283 / n + k * .4 + r.uniform(-.1, .1), R * q * r.uniform(.9, 1.1), R * q * .30, tuple(max(0, min(255, v + sh + r.randint(-6, 6))) for v in c))
    d.ellipse((x - R * .12, y - R * .12, x + R * .12, y + R * .12), fill=(206, 172, 96))
for (fx, fy, R, c) in [(150, 170, 92, (176, 74, 78)), (520, 90, 66, (188, 104, 112)), (860, 210, 98, (172, 70, 76)), (1110, 60, 60, (190, 110, 116)), (330, 420, 104, (174, 72, 74)), (700, 470, 74, (190, 108, 112)), (1030, 520, 96, (176, 76, 80)), (120, 700, 76, (188, 106, 110)), (480, 790, 98, (174, 70, 76)), (860, 830, 88, (178, 78, 80)), (1140, 860, 70, (190, 108, 112)), (260, 980, 60, (186, 100, 106))]:
    for k in range(9): a = r.uniform(0, 6.283); petal(fx + math.cos(a) * R * .75, fy + math.sin(a) * R * .75, a + r.uniform(-.5, .5), R * r.uniform(.6, 1.0), R * .20, r.choice([(96, 118, 88), (110, 130, 96), (84, 106, 84)]))
    flower(fx, fy, R, c)
for k in range(90): x, y = r.uniform(0, W), r.uniform(0, H); c = r.choice([(182, 120, 120), (150, 150, 120), (196, 160, 110)]); [d.ellipse((x + 6 * math.cos(t) - 4, y + 6 * math.sin(t) - 4, x + 6 * math.cos(t) + 4, y + 6 * math.sin(t) + 4), fill=c) for t in (0, 1.256, 2.51, 3.77, 5.03)]
a = np.asarray(im.filter(ImageFilter.GaussianBlur(.9))).astype('f4') / 255; g = np.random.default_rng(2); n = lambda s: np.asarray(Image.fromarray((g.random((s, s)) * 255).astype('u1')).resize((W, H), Image.BICUBIC)).astype('f4')[..., None] / 255
w = np.clip(.18 + .5 * n(4) + .15 * n(11), 0, 1); a = a * (1 - w * .5) + np.array([.80, .73, .66]) * w * .5; a *= .86 + .2 * n(200); Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')).save(O + 'bedcloth.jpg', quality=92)
