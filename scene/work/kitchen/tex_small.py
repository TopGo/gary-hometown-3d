"""小件贴图：调料商标、油壶、米袋、纸箱、灶君红纸、福字、围裙花样、竹编（人字纹、柱编）。牌子都是虚构的。"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kt_paint import *
which = sys.argv[1:] or ['labels', 'weave', 'cloth']
def tx(d, xy, t, k, s, fill, vert=False, gap=1.02, anchor='mm', stroke=0, sf=None):
    f = font(k, s)
    if not vert: d.text(xy, t, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=sf); return
    x, y = xy; y0 = y - (len(t) - 1) * s * gap / 2
    for i, c in enumerate(t): d.text((x, y0 + i * s * gap), c, font=f, fill=fill, anchor='mm', stroke_width=stroke, stroke_fill=sf)
def fine(d, x, y, w, n, s, fill, r, k='hei'):
    """一片看不清的小字"""
    W = '配料水小麦粉食用盐白砂糖大豆酵母抽提物保质期十八个月贮存条件请置于阴凉干燥处开启后尽快食用产品标准号生产许可证编号净含量执行标准地址电话见瓶盖喷码'
    for i in range(n): m = int(w / s) - int(r.integers(0, 6)); o = int(r.integers(0, 40)); d.text((x, y + i * s * 1.35), (W * 2)[o:o + m], font=font(k, s), fill=fill)
def bar(d, x, y, w, h, r):
    d.rectangle([x - 8, y - 8, x + w + 8, y + h + 14], fill=(240, 238, 230)); q = x
    while q < x + w: b = int(r.integers(1, 5)); d.rectangle([q, y, q + b - 1, y + h], fill=(25, 25, 25)); q += b + int(r.integers(1, 5))
def age(im, seed, yellow=.35, stain=.5, wear=.35, fade=.18, crease=0, alpha=None, torn=0.):
    """做旧：褪色、发黄、油渍、磨白、折痕、毛边。返回 RGBA"""
    a = lin(np.asarray(im.convert('RGB'), 'f4')); h, w = a.shape[:2]; q = 1000. / 1.; g = a.mean(2, keepdims=True); a = a * (1 - fade * .6) + g * fade * .6; a = a * (1 - fade * .5) + .62 * fade * .5
    n = spec(h, w, w, 3., 2.2, seed=seed); n2 = spec(h, w, w, 30., 1.8, seed=seed + 1); a = lerp(a, a * np.array([.95, .80, .52], 'f4'), ss(n, -.8, 1.4) * yellow); a = lerp(a, a * np.array([.55, .40, .20], 'f4'), ss(spec(h, w, w, 4., 2.6, seed=seed + 2), 1.0, 1.7) * stain)
    m = ss(n2 + .7 * spec(h, w, w, 6., 2., seed=seed + 3), 1.3, 2.2) * wear; a = lerp(a, np.full_like(a, .66), m)
    r = np.random.default_rng(seed)
    for _ in range(crease): c = cracks(h, w, w, 1, int(r.integers(1e6)), (.6, 1.3), 1.4, 0.05); a = lerp(a, np.full_like(a, .7), blur(c, .8) * .8)
    A = np.ones((h, w), 'f4')
    if torn: X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h) * h / w); e = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, h / w - Y)); A = ss(e + n2 * .0022 + n * .004 * torn, .002, .004); A *= 1 - ss(spec(h, w, w, 2.4, 2.2, seed=seed + 7) + 2.2 * np.exp(-e / .03) * torn, 2.6, 2.7)
    return (np.dstack([srgb(a), A if alpha is None else A * alpha]) * 255 + .5).astype('u1')
def out(n, arr): cv2.imwrite(f'{OUT}/{n}.png', arr[..., [2, 1, 0, 3]] if arr.shape[2] == 4 else arr[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 5]); print(n, arr.shape)

if 'labels' in which:
    r = np.random.default_rng(2)
    def lab(w, h, bg): im = Image.new('RGB', (w, h), bg); return im, ImageDraw.Draw(im)
    # 酱油：整圈标，正面在中间
    im, d = lab(900, 420, (236, 224, 190)); d.rectangle([0, 0, 900, 46], fill=(150, 30, 26)); d.rectangle([0, 372, 900, 420], fill=(150, 30, 26)); d.rectangle([0, 50, 900, 56], fill=(190, 150, 60)); d.ellipse([300, 70, 600, 360], fill=(176, 36, 30)); d.ellipse([312, 82, 588, 348], outline=(224, 184, 90), width=5); tx(d, (450, 212), '酱油', 'li', 112, (248, 234, 200), True, .98); tx(d, (450, 24), '桂塘里 · 酿造酱油', 'song', 34, (244, 226, 180)); tx(d, (450, 397), '净含量：500 毫升', 'hei', 28, (244, 226, 180)); tx(d, (240, 214), '晒足百日', 'kai', 44, (90, 30, 20), True); tx(d, (660, 214), '特级鲜', 'kai', 44, (90, 30, 20), True); fine(d, 20, 80, 170, 14, 13, (60, 50, 40), r); bar(d, 735, 90, 130, 80, r); fine(d, 720, 200, 165, 10, 13, (60, 50, 40), r); out('soy', age(im, 3, .5, .8, .5, .15, 1))
    # 米醋
    im, d = lab(900, 380, (238, 214, 120)); d.rectangle([0, 0, 900, 30], fill=(40, 90, 60)); d.rectangle([0, 350, 900, 380], fill=(40, 90, 60)); tx(d, (450, 200), '米醋', 'xing', 190, (40, 50, 40)); tx(d, (450, 66), '阿婆桥', 'kai', 50, (150, 36, 30)); tx(d, (450, 322), '酸香醇和  净含量 420ml', 'hei', 26, (50, 60, 40)); fine(d, 20, 60, 180, 14, 13, (70, 60, 30), r); bar(d, 730, 220, 130, 80, r); fine(d, 700, 60, 180, 9, 13, (70, 60, 30), r); out('vinegar', age(im, 8, .4, .7, .6, .2, 1))
    # 料酒
    im, d = lab(900, 520, (168, 34, 30)); d.rectangle([260, 30, 640, 490], fill=(232, 196, 110)); d.rectangle([272, 42, 628, 478], outline=(150, 30, 26), width=5); tx(d, (450, 250), '料酒', 'li', 160, (120, 20, 18), True, 1.0); tx(d, (330, 200), '樟树湾', 'kai', 46, (120, 20, 18), True); tx(d, (570, 330), '去腥提鲜', 'kai', 38, (120, 20, 18), True); fine(d, 24, 60, 210, 22, 14, (240, 210, 160), r); bar(d, 700, 350, 150, 90, r); fine(d, 670, 60, 210, 18, 14, (240, 210, 160), r); out('wine', age(im, 12, .3, .6, .5, .22, 1))
    # 菜籽油大标
    im, d = lab(1000, 620, (244, 206, 60)); 
    for i in range(90): x = int(r.uniform(0, 1000)); y = int(r.uniform(430, 620)); d.ellipse([x - 22, y - 14, x + 22, y + 14], fill=(250 - int(r.integers(0, 30)), 190 + int(r.integers(0, 40)), 20))
    d.rectangle([0, 0, 1000, 70], fill=(30, 110, 56)); tx(d, (500, 36), '稻田边 · 非转基因压榨', 'hei', 38, (250, 246, 220)); tx(d, (500, 250), '菜籽油', 'hei', 210, (176, 28, 24), stroke=9, sf=(252, 246, 220)); tx(d, (500, 400), '一级  5L  家庭装', 'hei', 54, (24, 84, 44)); bar(d, 40, 480, 150, 90, r); fine(d, 790, 440, 190, 9, 14, (80, 60, 20), r); out('oil', age(im, 21, .2, .5, .35, .12, 2))
    # 味精袋、盐袋
    im, d = lab(420, 600, (238, 240, 236)); d.rectangle([0, 0, 420, 150], fill=(24, 120, 70)); d.rectangle([0, 470, 420, 600], fill=(24, 120, 70)); tx(d, (210, 76), '白塘', 'hei', 90, (250, 250, 240)); tx(d, (210, 300), '味精', 'hei', 150, (190, 30, 28)); tx(d, (210, 420), '99% 含量', 'hei', 40, (24, 120, 70)); tx(d, (210, 535), '净含量 200 克', 'hei', 36, (250, 250, 240)); out('msg', age(im, 31, .15, .4, .6, .1, 5))
    im, d = lab(420, 600, (234, 238, 244)); d.rectangle([0, 60, 420, 210], fill=(28, 74, 150)); tx(d, (210, 136), '加碘精制盐', 'hei', 66, (250, 250, 250)); d.ellipse([90, 250, 330, 490], outline=(28, 74, 150), width=8); tx(d, (210, 370), '盐', 'song', 170, (28, 74, 150)); tx(d, (210, 550), '400 克', 'hei', 40, (28, 74, 150)); out('salt', age(im, 33, .2, .4, .5, .1, 5))
    # 洗洁精
    im, d = lab(700, 420, (246, 232, 70)); d.ellipse([-80, 210, 380, 560], fill=(40, 140, 70)); tx(d, (350, 190), '洗洁精', 'hei', 130, (28, 100, 160), stroke=7, sf=(255, 255, 250)); tx(d, (350, 70), '半山亭', 'hei', 56, (190, 40, 30)); tx(d, (420, 330), '去油 · 不伤手 1.29kg', 'hei', 36, (30, 80, 50)); d.ellipse([560, 280, 640, 360], fill=(250, 200, 40), outline=(230, 120, 20), width=6); out('soap', age(im, 35, .1, .2, .5, .15, 1))
    # 纸箱侧面
    im, d = lab(1024, 700, (182, 142, 96)); tx(d, (512, 230), '水磨年糕', 'hei', 170, (150, 40, 30)); tx(d, (512, 400), '柿湾村粮油加工点', 'song', 62, (60, 44, 30)); tx(d, (300, 560), '净重 10kg', 'hei', 52, (60, 44, 30)); 
    for x in (650, 780, 910): d.rectangle([x - 50, 500, x + 50, 620], outline=(60, 44, 30), width=5)
    d.polygon([(650, 520), (622, 560), (678, 560)], fill=(60, 44, 30)); d.rectangle([640, 560, 660, 602], fill=(60, 44, 30)); d.arc([750, 520, 810, 580], 180, 360, fill=(60, 44, 30), width=6); d.line([780, 550, 780, 602], fill=(60, 44, 30), width=6); d.line([890, 520, 930, 520], fill=(60, 44, 30), width=5); d.polygon([(890, 520), (930, 520), (912, 565), (908, 565)], outline=(60, 44, 30), width=4); d.line([910, 565, 910, 602], fill=(60, 44, 30), width=5)
    a = age(im, 41, .3, .7, .2, .1, 4); out('carton', a)
    # 米袋：编织袋上套印，红绿没对齐
    im, d = lab(900, 1300, (214, 210, 196)); d.rectangle([60, 90, 840, 1190], outline=(190, 44, 34), width=12); tx(d, (450, 230), '柿湾', 'xing', 190, (190, 44, 34)); tx(d, (456, 560), '晚稻', 'hei', 230, (40, 120, 60)); tx(d, (450, 820), '大米', 'hei', 230, (190, 44, 34)); tx(d, (450, 1020), '净含量：25kg', 'hei', 72, (40, 120, 60)); tx(d, (450, 1120), '当年新谷  现碾现卖', 'kai', 62, (190, 44, 34))
    for s in (-1, 1):
        for i in range(11): t = i / 10; x = 450 + s * (120 + 230 * t); y = 430 - 90 * math.sin(t * 2.4); d.ellipse([x - 16, y - 9, x + 16, y + 9], fill=(200, 160, 60))
    a = lin(np.asarray(im, 'f4')); X, Y = np.meshgrid(np.arange(900), np.arange(1300)); wv = .5 + .5 * np.sign(np.sin(X / 900 * .55 / .0028 * math.pi) * np.sin(Y / 1300 * .80 / .0028 * math.pi)); a *= (.90 + .10 * wv)[..., None]; im = Image.fromarray((srgb(a) * 255).astype('u1')); out('rice', age(im, 44, .35, .5, .75, .25, 3))
    # 福、灶君
    im, d = lab(512, 512, (186, 40, 32)); d.rectangle([22, 22, 490, 490], outline=(222, 176, 84), width=6); g = Image.new('RGB', (512, 512), (186, 40, 32)); q = ImageDraw.Draw(im); tx(q, (256, 250), '福', 'xing', 330, (34, 24, 20)); out('fu', age(im, 51, .15, .25, .30, .20, 2, torn=.6))
    im, d = lab(420, 620, (190, 38, 34)); d.rectangle([14, 14, 406, 606], outline=(224, 180, 88), width=5); d.rectangle([130, 100, 290, 560], outline=(224, 180, 88), width=4); tx(d, (210, 330), '灶君之位', 'li', 96, (30, 22, 18), True); tx(d, (72, 330), '下界保平安', 'kai', 62, (30, 22, 18), True); tx(d, (348, 330), '上天言好事', 'kai', 62, (30, 22, 18), True); tx(d, (210, 58), '東厨司命', 'li', 50, (30, 22, 18)); out('zaojun', age(im, 53, .35, .5, .4, .30, 2, torn=.5))
    im, d = lab(700, 300, (222, 214, 196)); d.rectangle([0, 0, 700, 60], fill=(140, 36, 30)); tx(d, (350, 32), '樟树湾', 'hei', 40, (236, 226, 200)); tx(d, (350, 160), '白胡椒粉', 'hei', 96, (60, 50, 40)); tx(d, (350, 262), '净含量 60g', 'hei', 34, (60, 50, 40)); out('pepper', age(im, 57, .45, .7, .4, .2, 1))
    # 火柴盒
    im, d = lab(300, 200, (212, 176, 70)); d.rectangle([12, 12, 288, 188], outline=(170, 40, 30), width=6); tx(d, (150, 80), '安全火柴', 'hei', 54, (170, 40, 30)); tx(d, (150, 146), '柿湾供销', 'song', 34, (60, 40, 30)); out('match', age(im, 61, .4, .3, .6, .15, 1))
    # 涂料桶上的标、垃圾分类宣传单
    im, d = lab(1200, 420, (206, 204, 196)); d.rectangle([330, 40, 870, 380], fill=(36, 92, 150)); d.rectangle([330, 40, 870, 130], fill=(196, 60, 40)); tx(d, (600, 86), '樟树湾', 'hei', 66, (240, 238, 230)); tx(d, (600, 230), '内墙乳胶漆', 'hei', 92, (240, 238, 230)); tx(d, (600, 335), '净重 20kg', 'hei', 44, (240, 238, 230)); fine(d, 930, 70, 230, 15, 15, (90, 90, 90), r); fine(d, 40, 70, 230, 15, 15, (90, 90, 90), r); out('paint', age(im, 81, .35, .5, 1.0, .35, 0))
    im, d = lab(1024, 724, (226, 226, 214)); d.rectangle([0, 0, 1024, 120], fill=(46, 130, 74)); tx(d, (512, 62), '垃圾分类  从我做起', 'hei', 74, (246, 246, 236))
    for i, (nm, c, ex) in enumerate((('易腐垃圾', (52, 140, 70), '菜叶果皮|剩饭剩菜|鱼骨蛋壳'), ('可回收物', (40, 96, 170), '纸板旧书|塑料瓶子|易拉罐'), ('有害垃圾', (186, 50, 40), '废旧电池|过期药品|灯管'), ('其他垃圾', (96, 96, 96), '纸巾尿布|烟头尘土|破碗碎瓦'))):
        x = 30 + i * 245; d.rectangle([x, 150, x + 228, 610], outline=c, width=6); d.rectangle([x, 150, x + 228, 220], fill=c); tx(d, (x + 114, 186), nm, 'hei', 46, (246, 246, 236)); d.polygon([(x + 70, 262), (x + 158, 262), (x + 148, 372), (x + 80, 372)], fill=c); d.rectangle([x + 58, 246, x + 170, 260], fill=c)
        for j, q in enumerate(ex.split('|')): tx(d, (x + 114, 425 + j * 60), q, 'hei', 38, (60, 60, 56))
    tx(d, (512, 668), '柿湾村民委员会 宣', 'song', 44, (60, 60, 56)); out('sort', age(im, 83, .55, .9, .5, .30, 3, torn=.35))
    # 鸡精围裙：深蓝底，胸口一块广告
    im, d = lab(1024, 1280, (32, 52, 96)); d.ellipse([262, 250, 762, 590], fill=(226, 184, 40)); d.ellipse([276, 264, 748, 576], outline=(178, 32, 28), width=12); tx(d, (512, 380), '鸡精', 'hei', 170, (178, 32, 28)); tx(d, (512, 505), '桂塘里', 'kai', 72, (178, 32, 28)); tx(d, (512, 660), '好滋味 一勺就够', 'hei', 56, (226, 184, 40)); d.rectangle([210, 860, 814, 868], fill=(20, 34, 66)); d.rectangle([210, 860, 218, 1130], fill=(20, 34, 66)); d.rectangle([806, 860, 814, 1130], fill=(20, 34, 66)); d.rectangle([210, 1122, 814, 1130], fill=(20, 34, 66)); pass

if 'cloth' in which:
    # 旧毛巾：白底蓝红条，中间印花快没了；抹布同款灰黄
    w, h = 768, 1024; a = np.ones((h, w, 3), 'f4') * lin((196, 186, 166)); Y = np.arange(h)[:, None] / h; X = np.arange(w)[None] / w
    for c, y0, y1 in (((70, 92, 140), .06, .085), ((150, 60, 56), .095, .105), ((70, 92, 140), .115, .14), ((70, 92, 140), .86, .885), ((150, 60, 56), .895, .905), ((70, 92, 140), .915, .94)): m = ss(Y, y0, y0 + .002) * (1 - ss(Y, y1, y1 + .002)) * np.ones_like(X); a = lerp(a, np.broadcast_to(lin(c), a.shape), m.astype('f4') * .75)
    n = spec(h, w, 1000, 3., 2.2, seed=1); n2 = spec(h, w, 1000, 120., .8, seed=2); a *= (1 + .05 * n + .07 * n2)[..., None]; a = lerp(a, a * np.array([.62, .50, .34], 'f4'), ss(spec(h, w, 1000, 5., 2.4, seed=3), .2, 1.6) * .85); cv2.imwrite(f'{OUT}/towel.png', (srgb(a)[..., ::-1] * 255).astype('u1')); print('towel')

if 'bowls' in which or 'labels' in which:
    r = np.random.default_rng(77); im = Image.new('RGB', (1024, 760), (198, 188, 164)); q = ImageDraw.Draw(im); tx(q, (300, 60), '柿湾乡讯', 'song', 78, (40, 38, 36)); tx(q, (760, 60), '秋收冬种不误农时', 'hei', 44, (40, 38, 36)); q.line([20, 112, 1004, 112], fill=(60, 56, 52), width=3)
    for c in range(6): fine(q, 24 + c * 166, 130 + (170 if c in (2, 3) else 0), 150, 34 if c not in (2, 3) else 24, 13, (74, 70, 64), r, 'song')
    q.rectangle([356, 130, 680, 290], fill=(112, 106, 96)); tx(q, (512, 500), '', 'hei', 10, (0, 0, 0)); out('news', age(im, 78, .6, .9, .3, .25, 3)[..., :3])
    # 青花碗边：一圈缠枝；搪瓷花：一枝牡丹；都带透明通道
    def rgba(n, k, w, h, cols, op, seed):
        M = k.masks(); a = np.zeros((h, w), 'f4'); c = np.zeros((h, w, 3), 'f4'); pl = np.clip(.80 + .22 * spec(h, w, w, 12., 1.6, seed=seed), .25, 1); wr = 1 - ss(spec(h, w, w, 40., 1.4, seed=seed + 1), 1.1, 2.0) * .8
        for q in k.order: m = M[q] * op.get(q, .8) * pl * wr; c = c * (1 - m[..., None]) + lin(cols[q]) * m[..., None]; a = a + m * (1 - a)
        c = c / np.maximum(a, 1e-3)[..., None]; out(n, (np.dstack([srgb(c), a]) * 255).clip(0, 255).astype('u1'))
    B = (40, 66, 128); w, h, ppm = 2048, 220, 2048 / .40; k = Ink(w, h, ppm, 3); H_ = h / ppm; L_ = .40
    for z, wd in ((.0022, .0011), (.0048, .0005), (H_ - .0022, .0013), (H_ - .0050, .0005)): k.st([(0 + i * .1, z) for i in range(5)], wd, 'ink', (1, 1), 255, .2)
    for i in range(6):
        x = (i + .5) * L_ / 6; y = H_ / 2; k.flower(x, y, .0098, 'ink', 'ink', 6, i, False)
        for sg in (-1, 1): k.st([(x + sg * .008, y), (x + sg * .016, y - .0075 * sg), (x + sg * .024, y + .0050 * sg), (x + sg * .0325, y)], .0014, 'ink'); [k.leaf(x + sg * q, y + r_ * sg, .0085, a_ + (0 if sg > 0 else math.pi), .55, 'ink', False, 230) for q, r_, a_ in ((.013, -.004, -1.1), (.019, .001, 1.0), (.025, .003, -.6), (.0285, .001, .9))]
    rgba('qinghua', k, w, h, dict(ink=B, yellow=B), dict(ink=.85, yellow=.6), 5)
    w = h = 512; ppm = 512 / .12; k = Ink(w, h, ppm, 9); k.flower(.058, .055, .026, 'pink', 'red', 8, .3); k.flower(.030, .084, .013, 'pink', 'red', 6); k.flower(.090, .083, .011, 'yellow', 'yellow', 6)
    for (x, y, L, a) in ((.040, .040, .024, -2.4), (.078, .038, .026, -.7), (.084, .062, .022, .3), (.034, .066, .022, 2.6), (.060, .086, .024, 1.4), (.048, .092, .016, 2.2)): k.leaf(x, y, L, a, .5, 'green')
    k.order.sort(key=lambda q: q in ('red', 'pink', 'yellow', 'ink')); rgba('decal', k, w, h, dict(PIG, ink=(60, 40, 40)), dict(ink=.5, red=.9, pink=.8, green=.85, yellow=.85), 8)
    # 格子布围裙：蓝白小格，洗旧了，前襟油渍，不要广告
    w, h = 1024, 1280; X, Y = np.meshgrid(np.arange(w) / w * .62, np.arange(h) / h * .80); f = lambda q: (np.mod(q, .018) < .009).astype('f4'); gg = blur((f(X) + f(Y)) / 2, 1.2); a = lerp(np.ones((h, w, 3), 'f4') * lin((176, 174, 164)), np.ones((h, w, 3), 'f4') * lin((46, 60, 92)), gg * .92); n = spec(h, w, w, 3., 2.2, seed=91); a *= (1 + .10 * n)[..., None]; a = lerp(a, a * np.array([.50, .42, .30], 'f4'), ss(spec(h, w, w, 5., 2.4, seed=92) + 1.2 * np.exp(-(((X - .31) / .13) ** 2 + ((Y - .40) / .18) ** 2)), .7, 2.2) * .8); out('apron', (srgb(a) * 255).astype('u1'))

if 'weave' in which:
    def strips(N, px, seed, kind):
        """返回 颜色乘数(线性三通道), 高度0–1。N 根横 × N 根竖"""
        S = N * px; Y, X = np.mgrid[0:S, 0:S].astype('f4') / px; j, i = np.floor(Y).astype(int), np.floor(X).astype(int); fy, fx = Y - j, X - i; r = np.random.default_rng(seed)
        over = ((i + j) % 4 < 2) if kind == 'twill' else ((i + j) % 2 == 0); prof = lambda f: np.clip(1 - np.abs(f * 2 - 1) ** 7, 0, 1); hw = prof(fy); hv = prof(fx); 
        lift = lambda a, k: .5 + .5 * np.cos((a - .5) * 6.283 / k)
        if kind == 'twill': pw = ((X + j) % 4) / 2.; pv = ((Y + i) % 4) / 2.; zw = np.where(over, .62 + .38 * np.sin(np.clip(pw, 0, 1) * 3.1416), .28); zv = np.where(~over, .62 + .38 * np.sin(np.clip(pv - 1, 0, 1) * 3.1416), .28)
        else: zw = np.where(over, .6 + .4 * np.sin(fx * 3.1416), .25); zv = np.where(~over, .6 + .4 * np.sin(fy * 3.1416), .25)
        A = hw > .05; B = hv > .05; H = np.where(over & A, zw * (.6 + .4 * hw), np.where(B, zv * (.6 + .4 * hv), np.where(A, .2, 0.))); w_ = np.where(over & A, 1, np.where(B, 2, np.where(A, 1, 0)))
        ch, cv = r.normal(0, 1, N), r.normal(0, 1, N); t = np.where(w_ == 1, ch[j % N], cv[i % N]); g1 = spec(S, S, px, .5, 1.5, seed=seed + 1, ax=.05, ay=3.); g2 = spec(S, S, px, .5, 1.5, seed=seed + 2, ax=3., ay=.05); g = np.where(w_ == 1, g1, g2)
        base = np.array([.40, .265, .115], 'f4'); c = base * np.exp(t[..., None] * np.array([.16, .19, .24], 'f4')) * (1 + .13 * g)[..., None]; c *= (.35 + .65 * ss(H, .12, .62))[..., None]; c = np.where((w_ == 0)[..., None], .02, c); return c.astype('f4'), H.astype('f4')
    for nm, N, px, kd in (('weave_twill', 24, 42, 'twill'), ('weave_plain', 24, 42, 'plain')):
        c, H = strips(N, px, 5 if kd == 'twill' else 9, kd); cv2.imwrite(f'{OUT}/{nm}_col.png', (srgb(c)[..., ::-1] * 255).astype('u1')); cv2.imwrite(f'{OUT}/{nm}_h.png', (blur(H, .8) * 65535).clip(0, 65535).astype('u2')); print(nm, c.shape, c.mean((0, 1)))
    # 柱编：竖桩 12 根，细篾 44 道一上一下
    NS, NW, pw, ph = 12, 44, 84, 23; W, Hh = NS * pw, NW * ph; Y, X = np.mgrid[0:Hh, 0:W].astype('f4'); i, j = np.floor(X / pw).astype(int), np.floor(Y / ph).astype(int); fx, fy = X / pw - i, Y / ph - j; r = np.random.default_rng(12); ph_ = (X / pw + (j % 2)) * math.pi; z = .5 + .5 * np.cos(ph_ * 1. - math.pi / 2 * 0); prof = np.sqrt(np.clip(1 - (fy * 2 - 1) ** 2, 0, 1)); H = prof * (.35 + .65 * z); stake = np.clip(1 - np.abs(fx - .5) / .22, 0, 1); front = z < .3; H = np.where(stake > 0, np.maximum(H, .55 * np.minimum(1, stake * 3) * (z < .45)), H)
    t = r.normal(0, 1, NW)[j % NW]; ts = r.normal(0, 1, NS)[i % NS]; is_st = (stake > 0) & (.55 * np.minimum(1, stake * 3) * (z < .45) >= prof * (.35 + .65 * z)); g = spec(Hh, W, 84, .6, 1.5, seed=13, ax=.06, ay=3.); c = np.array([.33, .205, .088], 'f4') * np.exp(np.where(is_st, ts, t)[..., None] * np.array([.17, .2, .25], 'f4')) * (1 + .12 * g)[..., None]; c *= (.25 + .75 * ss(H, .08, .6))[..., None]; cv2.imwrite(f'{OUT}/weave_stake_col.png', (srgb(c)[..., ::-1] * 255).clip(0, 255).astype('u1')); cv2.imwrite(f'{OUT}/weave_stake_h.png', (blur(H, .7) * 65535).clip(0, 65535).astype('u2')); print('weave_stake', c.shape, c.mean((0, 1)))
