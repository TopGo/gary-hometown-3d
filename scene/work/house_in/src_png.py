"""本机画的小图：身高线、涂鸦、电话号码、福字残片、旧报纸片、布帘。只用 PIL/numpy，很轻。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np, random, math, os
O = ROOT_DIR + '/scene/tex/house_in/'; A = '/System/Library/AssetsV2/com_apple_MobileAsset_Font8/'
HAN = A + '00bfc46ccb002b730e29def5116e0a571fb617d8.asset/AssetData/Hannotate.ttc'; KAI = A + '88d6cc32a907955efa1d014207889413890573be.asset/AssetData/Kaiti.ttc'; XK = A + '13b8ce423f920875b28b551f9406bf1014e0a656.asset/AssetData/Xingkai.ttc'; SONG = '/System/Library/Fonts/Supplemental/Songti.ttc'
r = random.Random(4); g = np.random.default_rng(4)
def grain(im, lo=.35, sc=2, seed=1):
    """铅笔、粉笔的断续：alpha 乘颗粒"""
    a = np.asarray(im).astype('f4'); n = np.random.default_rng(seed).random((a.shape[0] // sc + 1, a.shape[1] // sc + 1)); n = np.kron(n, np.ones((sc, sc)))[:a.shape[0], :a.shape[1]]; a[..., 3] *= np.clip(lo + n * 1.1, 0, 1); return Image.fromarray(a.astype('u1'))
def line(d, p, q, w, c):
    n = 10; P = [(p[0] + (q[0] - p[0]) * i / n + r.gauss(0, .6), p[1] + (q[1] - p[1]) * i / n + r.gauss(0, .8)) for i in range(n + 1)]; d.line(P, fill=c, width=w, joint='curve')
# 身高线：一道一道往上，字小、铅笔
W, H = 340, 1500; im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im); f = ImageFont.truetype(HAN, 40); f2 = ImageFont.truetype(HAN, 33); pc = (44, 41, 40, 245)
for i, (y, t, c) in enumerate(((1430, '3岁', pc), (1318, '95春节', pc), (1190, '96.2', (150, 48, 40, 215)), (1092, '6岁', pc), (955, '98 初二', pc), (842, '99', (40, 60, 120, 215)), (690, '小满9岁', pc), (596, '02', pc), (400, '12岁', pc), (205, '比奶奶高了', (150, 48, 40, 220)))):
    line(d, (r.uniform(4, 14), y + r.uniform(-3, 3)), (r.uniform(118, 170), y + r.uniform(-4, 4)), r.choice((4, 5)), c); t2 = Image.new('RGBA', (300, 64), (0, 0, 0, 0)); ImageDraw.Draw(t2).text((4, 6), t, font=f if len(t) < 5 else f2, fill=c); t2 = t2.rotate(r.uniform(-4, 5), expand=True, resample=Image.BICUBIC); im.alpha_composite(t2, (int(r.uniform(150, 165)), y - 58))
grain(im, .72, 2, 1).save(O + 'src_height.png')
# 小孩涂鸦：太阳、房子、小人，蜡笔
im = Image.new('RGBA', (900, 640), (0, 0, 0, 0)); d = ImageDraw.Draw(im); red, blu, grn = (165, 62, 48, 200), (52, 78, 128, 200), (62, 100, 62, 190)
def sk(P, c, w=7): d.line([(x + r.gauss(0, 2.4), y + r.gauss(0, 2.4)) for x, y in P], fill=c, width=w, joint='curve')
sk([(130 + 62 * math.cos(t), 120 + 58 * math.sin(t)) for t in np.linspace(0, 6.7, 26)], red)
for t in np.linspace(0, 6.28, 10)[:-1]: sk([(130 + 80 * math.cos(t), 120 + 78 * math.sin(t)), (130 + 118 * math.cos(t), 120 + 112 * math.sin(t))], red, 6)
sk([(360, 560), (355, 330), (640, 322), (648, 566), (356, 562)], blu); sk([(325, 340), (500, 195), (682, 330)], blu); sk([(470, 562), (468, 440), (545, 440), (548, 562)], blu, 6); sk([(575, 390), (625, 388), (626, 430), (576, 432), (575, 390)], blu, 5)
for x, h in ((760, 200), (838, 140)): sk([(x + 28 * math.cos(t), 560 - h + 28 * math.sin(t)) for t in np.linspace(0, 6.6, 16)], grn, 6); sk([(x, 588 - h), (x, 560 - h * .33)], grn, 6); sk([(x - 38, 600 - h * .82), (x + 36, 604 - h * .84)], grn, 6); sk([(x - 26, 600), (x, 560 - h * .33), (x + 28, 602)], grn, 6)
grain(im, .1, 3, 2).save(O + 'src_scrawl.png')
# 墙上随手记的号码（虚构，短号）
im = Image.new('RGBA', (520, 330), (0, 0, 0, 0)); d = ImageDraw.Draw(im); f = ImageFont.truetype(HAN, 58)
for i, t in enumerate(('煤气 6218', '村电工 6035', '米 50斤 128')): t2 = Image.new('RGBA', (520, 90), (0, 0, 0, 0)); ImageDraw.Draw(t2).text((6, 4), t, font=f, fill=((52, 50, 52, 220), (40, 58, 118, 215), (58, 54, 50, 200))[i]); im.alpha_composite(t2.rotate(r.uniform(-3, 4), resample=Image.BICUBIC), (int(r.uniform(0, 14)), 8 + i * 98))
grain(im, .4, 2, 3).save(O + 'src_phone.png')
# 福字残片：菱形红纸晒成粉、撕掉一块、剩白茬
def fu(name, seed, tear):
    q = np.random.default_rng(seed); n = 900; im = Image.new('RGB', (n, n), (168, 74, 58)); d = ImageDraw.Draw(im); f = ImageFont.truetype(XK, 620); d.rectangle((40, 40, n - 40, n - 40), outline=(186, 140, 70), width=9); d.text((n / 2, n / 2), '福', font=f, fill=(52, 40, 34), anchor='mm'); a = np.asarray(im).astype('f4') / 255
    def nz(s): m = Image.fromarray((q.random((s, s)) * 255).astype('u1')).resize((n, n), Image.BICUBIC); return np.asarray(m).astype('f4') / 255
    big = .5 * nz(5) + .3 * nz(12) + .2 * nz(34); fine = nz(160); yy, xx = np.mgrid[0:n, 0:n] / n; fade = np.clip(.42 + .55 * big + .25 * (1 - yy), 0, 1)[..., None]; a = a * (1 - fade * .8) + np.array([.74, .60, .52]) * fade * .8; a *= (.9 + .2 * fine)[..., None]
    white = np.array([.70, .65, .56]); k = xx * tear[0] + yy * tear[1] - tear[2] + (big - .5) * .55 + (fine - .5) * .05; al = np.clip(.5 - k * 60, 0, 1); rim = np.exp(-np.clip(-k, 0, 9) / .012) * al; a = a * (1 - rim[..., None] * .85) + white * rim[..., None] * .85       # 撕口露白茬
    left = np.clip((nz(9) * .6 + nz(40) * .4 - .62) * 26, 0, 1) * (1 - al); a = a * (1 - left[..., None]) + white * .86 * left[..., None]; al = np.maximum(al, left * .85); o = np.dstack([np.clip(a, 0, 1), al]); Image.fromarray((o * 255).astype('u1')).rotate(45, expand=True, resample=Image.BICUBIC).save(O + name)
fu('src_fu1.png', 11, (.75, .85, .92)); fu('src_fu2.png', 23, (-.9, .8, .12))
# 糊墙的旧报纸：竖排横排小字，远看是一片灰
im = Image.new('RGB', (1100, 780), (206, 193, 160)); d = ImageDraw.Draw(im); T = '秋收时节各村抓紧晴好天气抢收晚稻田间地头一片忙碌合作社把烘干机开到村口老人说今年雨水匀谷子饱满孩子们放学后也来帮忙晒场上金黄一片'
ink = (112, 105, 92)
for (x0, x1, y0, y1) in ((20, 350, 110, 470), (375, 710, 110, 330), (735, 1080, 20, 250), (20, 350, 500, 760), (375, 710, 600, 760), (735, 1080, 300, 760)):
    f = ImageFont.truetype(SONG, 14); yy = y0
    while yy < y1:
        if r.random() < .93: d.text((x0, yy), ''.join(r.choice(T) for _ in range(int((x1 - x0) / 14) - (r.randint(2, 14) if r.random() < .16 else 0))), font=f, fill=ink)
        yy += 19
d.text((24, 26), '田间一片秋收忙', font=ImageFont.truetype(SONG, 58), fill=(92, 85, 74)); d.text((735, 262), '天气 晴转多云', font=ImageFont.truetype(SONG, 28), fill=(96, 90, 78)); d.line((362, 100, 362, 770), fill=(150, 140, 118), width=2); d.line((722, 20, 722, 770), fill=(150, 140, 118), width=2)
g2 = np.random.default_rng(6); ph = np.zeros((240, 335)); yy_, xx_ = np.mgrid[0:240, 0:335]; ph += .72 - .25 * yy_ / 240; hl = 110 + 26 * np.sin(xx_ / 41.) + 12 * np.sin(xx_ / 13. + 1); ph[yy_ > hl] = .42; ph[yy_ > hl + 46 + 8 * np.sin(xx_ / 9.)] = .30
for k in range(6): cx_, cy_ = r.uniform(40, 300), r.uniform(165, 200); m = ((xx_ - cx_) / 13) ** 2 + ((yy_ - cy_) / 36) ** 2 < 1; ph[m] = r.uniform(.12, .2); ph[((xx_ - cx_) / 8) ** 2 + ((yy_ - cy_ + 40) / 9) ** 2 < 1] = .55
ph = np.clip(ph + g2.normal(0, .07, ph.shape), 0, 1); a_ = np.asarray(im).astype('f4'); pa, dk = np.array([206, 193, 160.]), np.array([84, 78, 68.]); a_[345:585, 375:710] = dk + (pa - dk) * ph[..., None]
st = np.asarray(Image.fromarray((g2.random((7, 10)) * 255).astype('u1')).resize((1100, 780), Image.BICUBIC)).astype('f4')[..., None] / 255; a_ *= .84 + .24 * st; a_[:, 548:551] *= .86; a_[388:391] *= .88; Image.fromarray(np.clip(a_, 0, 255).astype('u1')).save(O + 'src_news.png')
# 布帘：洗白的蓝底小碎花，下摆和手抓的地方脏，一块补丁，0.92×1.26 米
W, H = 1472, 2016; n = lambda s, k: np.asarray(Image.fromarray((np.random.default_rng(k).random((max(2, int(s * H / W)), s)) * 255).astype('u1')).resize((W, H), Image.BICUBIC)).astype('f4') / 255
im = Image.new('RGB', (W, H), (92, 104, 120)); d = ImageDraw.Draw(im); S = 74
for j in range(-1, int(H / S * 1.16) + 2):
    for i in range(-1, W // S + 2):
        x = (i + .5 * (j % 2)) * S + r.gauss(0, 1.2); y = j * S * .86 + r.gauss(0, 1.2); k = (i * 7 + j * 3) % 5
        if k in (0, 3):
            c = (170, 172, 168) if k == 0 else (160, 128, 124); a0 = r.uniform(0, 6)
            for t in range(5): u = a0 + t * 1.2566; d.ellipse((x + 9 * math.cos(u) - 7, y + 9 * math.sin(u) - 7, x + 9 * math.cos(u) + 7, y + 9 * math.sin(u) + 7), fill=c)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(150, 134, 92))
        elif k == 1: d.ellipse((x - 9, y - 4, x + 3, y + 3), fill=(112, 128, 116)); d.ellipse((x - 1, y - 2, x + 11, y + 5), fill=(108, 124, 112))
        else: d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(150, 154, 156))
im = im.filter(ImageFilter.GaussianBlur(1.1)); a = (np.asarray(im).astype('f4') / 255) ** 2.2; big = .5 * n(4, 1) + .3 * n(9, 2) + .2 * n(24, 3); fine = n(260, 4); yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
wash = np.clip(.18 + .6 * big + .18 * (1 - yy), 0, 1)[..., None]; a = a * (1 - wash * .42) + np.array([.36, .37, .37]) * wash * .42; a *= (.86 + .26 * fine)[..., None]
dirt = np.clip((yy - .80) / .2 + (big - .5) * 1.3, 0, 1) ** 1.3 * .55 + .62 * np.exp(-((yy - .50) / .15) ** 2 - ((xx - .80) / .22) ** 2) * (.4 + big); dirt = np.clip(dirt, 0, .8)[..., None]; a = a * (1 - dirt) + a * np.array([.50, .43, .34]) * dirt
px, py, pw, ph = int(W * .52), int(H * .70), 190, 150; pt = np.array([.205, .19, .165]) * (.8 + .4 * fine[py:py + ph, px:px + pw, None]); a[py:py + ph, px:px + pw] = pt
for q in range(0, pw, 9): a[py + 6:py + 8, px + q:px + q + 5] = .42; a[py + ph - 8:py + ph - 6, px + q:px + q + 5] = .42
for q in range(0, ph, 9): a[py + q:py + q + 5, px + 6:px + 8] = .42; a[py + q:py + q + 5, px + pw - 8:px + pw - 6] = .42
a[int(H * .972):int(H * .976)] *= .62; a[int(H * .345):int(H * .349)] *= 1.12; a[int(H * .68):int(H * .684)] *= 1.10; a[:, int(W * .5):int(W * .503)] *= 1.10
Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype('u1')).save(O + 'curtain.jpg', quality=93)
print('ok')
