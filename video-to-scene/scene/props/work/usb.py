"""U 盘贴图：电路板、发黄的纸胶布（两个褪色的字）、红编绳、透明壳上的划痕"""
import sys, pathlib; _S = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_S), str(_S / 'props'), str(_S / 'props/work')]
from common import *
# 胶布：绕一圈 .069 米 × 宽 .0124
t = Tex(.0690, .0124, 24000, (.865, .835, .745), .86, 3); cr = t.noise(1500, 2, .5, (.35, 1.6)); t.hei += (cr - .5) * .05; t.base *= (.93 + .10 * cr)[..., None]; t.mix(t.noise(260, 4), (.90, .83, .69), .5, mul=True); t.mix(grime(t, 90, .4, 12), (.72, .61, .46), .42, mul=True)
e = np.minimum(t.Y, t.h - t.Y); t.mix(np.exp(-e / .0009) * (.4 + .8 * t.noise(700, 3)), (.52, .43, .32), .65, mul=True); t.mix(grime(t, 260, .5, 8), (.50, .44, .36), .35, rough=.6, mul=True)
# 字：铅笔写的两个字，磨得差不多没了
from PIL import Image as I2
def scrib(ch, s=520, seed=1):
    r = np.random.default_rng(seed); L = I2.new('L', (s, s), 0); ImageDraw.Draw(L).text((s * .1, s * .02), ch, fill=255, font=ImageFont.truetype(FONT['xing'], int(s * .78))); a = np.asarray(L, 'f4') / 255; a = cv2.erode(a, np.ones((3, 3), 'u1'), iterations=5); X_, Y_ = np.meshgrid(np.arange(s, dtype='f4'), np.arange(s, dtype='f4')); N = lambda k: cv2.resize(r.normal(0, 1, (k, k)).astype('f4'), (s, s), interpolation=cv2.INTER_CUBIC); return cv2.remap(a, X_ + N(5) * 26, Y_ + N(5) * 26, cv2.INTER_LINEAR)
c0 = .0094      # 顶面中心；字头朝绳孔那边（-X），所以整个转 180°
for i, (ch, sd) in enumerate((('存', 1), ('档', 5))):
    a = scrib(ch, seed=sd); sz = .0074; a = a[::-1, ::-1]; k = np.zeros((t.H, t.W), 'f4'); q = cv2.resize(a, (int(sz * t.ppm),) * 2, interpolation=cv2.INTER_AREA); x0, y0 = int((c0 + (.5 - i) * .0072 - sz / 2) * t.ppm), int(.0022 * t.ppm); k[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q[:t.H - y0]; t.mix(cv2.GaussianBlur(k, (0, 0), 1.6) * C(t.noise(420, 4, .6) * 1.7 - .25), (.30, .30, .34), .72, rough=.55, hei=-.01)
scratches(t, 16, (.002, .010), True, .3); specks(t, 60, (.00003, .0001), (.35, .3, .25), .6); t.save('props/tex/usb_tape')
# 电路板 .0342×.0166
t = Tex(.0342, .0166, 28000, (.55, .84, .78), .45, 4); m = np.zeros((t.H, t.W), 'f4')
for _ in range(60):
    x, y = t.rng.uniform(0, t.w), t.rng.uniform(0, t.h); P = [(x, y)]
    for _ in range(4): d = t.rng.integers(0, 4) * np.pi / 4 * t.rng.choice([-1, 1]); l = t.rng.uniform(.0008, .005); x += np.cos(d) * l; y += np.sin(d) * l; P.append((x, y))
    m = np.maximum(m, t._line(P, .00014 * t.ppm))
t.mix(m, (.60, .90, .82), .6)
for _ in range(46): x, y = t.rng.uniform(0, t.w), t.rng.uniform(0, t.h); t.mix(C((.00028 - np.hypot(t.X - x, t.Y - y)) * 20000), (.93, .90, .78), .9, rough=.3)
for _ in range(22): x, y = t.rng.uniform(.001, t.w - .001), t.rng.uniform(.001, t.h - .001); a, b = (.0010, .0005) if t.rng.random() < .5 else (.0005, .0010); t.mix(C((a - np.abs(t.X - x)) * 16000) * C((b - np.abs(t.Y - y)) * 16000), (.34, .29, .24) if t.rng.random() < .5 else (.20, .22, .24), .95); 
t.text(.0030, .0040, 'R04  C11   V1.2', 'en', .0011, (.95, .97, .95), jitter=0); t.save('props/tex/usb_pcb')
# 编绳：绕一圈一张，两股斜着交叉
n = 512; t = Tex(.0066, .0066, n / .0066, (.62, .085, .095), .82, 5); U, V = t.X / .0066, t.Y / .0066; k = 6; a, b = (U * k + V * k) % 1, (U * k - V * k) % 1; ia = np.floor(U * k + V * k) + np.floor(U * k - V * k); h = np.where(ia % 2 == 0, np.sin(np.pi * a) ** .7, np.sin(np.pi * b) ** .7); f = np.where(ia % 2 == 0, np.sin(b * 6.283 * 5), np.sin(a * 6.283 * 5)); t.hei += h * .16 + f * .012; t.base *= (.42 + .62 * h + .05 * f)[..., None]; t.mix(t.noise(900, 3), (1., .80, .74), .35, mul=True); t.base = C(t.base); t.save('props/tex/usb_rope')
# 壳上的划痕和油：只用粗糙度
t = Tex(.06, .06, 17000, (1, 1, 1), .085, 7); t.mix(C((t.noise(60, 4) - .4) * 2), None, .8, rough=.17); scratches(t, 240, (.001, .010), amt=.0, rough=.55); scratches(t, 60, (.003, .02), amt=0., rough=.5, w=2); fingerprint(t, .03, .03, .008, .4, .8, .32); fingerprint(t, .012, .047, .007, 1.4, .8, .32); specks(t, 300, (.00004, .00014), None, 1.); t.save('props/tex/usb_dirt')
