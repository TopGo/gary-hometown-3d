"""旧蛛网灰片：u=0 和 v=0 两条边贴墙，丝在两条边之间下垂，挂着灰。只出 alpha。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
from PIL import Image, ImageDraw, ImageFilter
import numpy as np, random, math
r = random.Random(3); n = 1024; im = Image.new('L', (n, n), 0); d = ImageDraw.Draw(im, 'L')
def arc(a, b, sag, w, al): P = []; [P.append((a[0] + (b[0] - a[0]) * t + sag * 4 * t * (1 - t) * .7, a[1] + (b[1] - a[1]) * t + sag * 4 * t * (1 - t) * .7)) for t in [i / 24 for i in range(25)]]; lay = Image.new('L', (n, n), 0); ImageDraw.Draw(lay).line(P, fill=al, width=w, joint='curve'); return lay
acc = np.zeros((n, n), 'f4')
for k in range(120): q = r.uniform(.05, .98) ** .8; e = min(.99, max(.03, q * r.uniform(.6, 1.35))); acc = np.maximum(acc, np.asarray(arc((q * n, 0), (0, e * n), -r.uniform(-20, 90), r.choice((1, 1, 2, 2, 3)), r.randint(50, 190))).astype('f4'))
for k in range(26): a = r.uniform(.05, 1.52); L = r.uniform(.4, 1.0) * n * .9; acc = np.maximum(acc, np.asarray(arc((0, 0), (L * math.cos(a), L * math.sin(a)), r.uniform(-14, 14), 1, r.randint(40, 120))).astype('f4'))
g = np.random.default_rng(1); nz = lambda s: np.asarray(Image.fromarray((g.random((s, s)) * 255).astype('u1')).resize((n, n), Image.BICUBIC)).astype('f4') / 255
yy, xx = np.mgrid[0:n, 0:n] / n; fall = np.clip(1.02 - (xx + yy), 0, 1); film = np.clip((.5 * nz(6) + .3 * nz(17) + .2 * nz(48)) - .40, 0, 1) * 2.0 * np.clip(fall * 1.7, 0, 1); fib = nz(400) * .5 + nz(200) * .5
hole = np.clip((nz(9) * .6 + nz(27) * .4 - .38) * 7, 0, 1); al = np.maximum(acc / 255 * (.35 + 1.0 * nz(40)), film * (.35 + .75 * fib) * .85) * hole * np.clip(fall * 9, 0, 1); al = np.asarray(Image.fromarray((np.clip(al, 0, 1) * 255).astype('u1')).filter(ImageFilter.GaussianBlur(.8)))
# 贴图 v 朝上：图像最下一行是 v=0
o = np.zeros((n, n, 4), 'u1'); o[..., :3] = 60; o[..., 3] = al[::-1]; Image.fromarray(o).save(ROOT_DIR + '/scene/tex/house_in/web.png'); print('web', al.mean() / 255)
