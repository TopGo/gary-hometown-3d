"""第二批印刷品：不同年代、不同版式的奖状（竖排老奖状泡过水、红纸喜报、蓝边证书、撕了角的、孩子的蜡笔画），纸箱、礼盒、蛇皮袋、账单、作业本、酱菜瓶标。名字厂名都是虚构的。"""
import sys, cv2; from paint import *
def arr(im): return np.asarray(im.convert('RGB')).astype('f4') / 255
def full(H, W, c): return np.ones((H, W, 3), 'f4') * np.array(c, 'f4')
def aged(a, seed, yel=.4, edge=.5, spots=.2):
    H, W = a.shape[:2]; n = fbm(H, W, 4, seed, 6, .6); Y, X = np.mgrid[0:H, 0:W].astype('f4'); ed = np.minimum(np.minimum(X, W - X), np.minimum(Y, H - Y)); a = lerp(a, a * np.array([.94, .85, .66], 'f4'), np.clip(yel * (.55 + .35 * n), 0, 1)); a = lerp(a, a * np.array([.84, .72, .52], 'f4'), np.exp(-ed / (W * .03)) * edge)
    sp = sstep(fbm(H, W, 60, seed + 5, 4, .7), 2.9 - spots * .6, 3.6 - spots * .6); return lerp(a, a * np.array([.78, .60, .40], 'f4'), sp * .7)
def seal(im, x, y, r, txt, col=(190, 36, 30), sq=False, rot=0, al=200, seed=1):
    s = Image.new('RGBA', (int(r * 2.4),) * 2, (0, 0, 0, 0)); d = ImageDraw.Draw(s); c = r * 1.2; cc = (*col, al)
    if sq:
        d.rectangle((c - r, c - r, c + r, c + r), outline=cc, width=max(3, int(r * .09))); n = int(np.ceil(len(txt) ** .5)); f = font('li', int(r * 1.7 / n)); [d.text((c + r * .86 - (i // n + .5) * r * 1.72 / n, c - r * .86 + (i % n + .5) * r * 1.72 / n), t, font=f, fill=cc, anchor='mm') for i, t in enumerate(txt)]
    else:
        d.ellipse((c - r, c - r, c + r, c + r), outline=cc, width=max(3, int(r * .07))); d.regular_polygon((c, c, r * .26), 5, fill=cc)
        for i, t in enumerate(txt): a = np.radians(-205 + 230 * i / max(1, len(txt) - 1)); g = Image.new('RGBA', (int(r * .6),) * 2, (0, 0, 0, 0)); ImageDraw.Draw(g).text((r * .3, r * .3), t, font=font('song', int(r * .30), 1), fill=cc, anchor='mm'); g = g.rotate(-np.degrees(a) - 90, resample=Image.BICUBIC); s.alpha_composite(g, (int(c + r * .73 * np.cos(a) - r * .3), int(c + r * .73 * np.sin(a) - r * .3)))
    s = s.rotate(rot, resample=Image.BICUBIC); m = np.asarray(s).astype('f4'); m[..., 3] *= np.clip(.75 + .35 * fbm(m.shape[0], m.shape[1], 8, seed, 5, .7), .1, 1); s = Image.fromarray(m.clip(0, 255).astype('u1')); im.paste(s, (int(x - c), int(y - c)), s)
def folds(a, seed, xs=(), ys=()):
    H, W = a.shape[:2]; Y, X = np.mgrid[0:H, 0:W].astype('f4')
    for t in xs: q = X - t * W - 2 * vnoise(H, W, 5, 1, seed); a = a * (1 - .16 * np.exp(-(q / 1.8) ** 2) + .05 * np.exp(-((q - 6) / 4) ** 2))[..., None]
    for t in ys: q = Y - t * H - 2 * vnoise(H, W, 1, 5, seed + 1); a = a * (1 - .16 * np.exp(-(q / 1.8) ** 2) + .05 * np.exp(-((q - 6) / 4) ** 2))[..., None]
    return a
def old86():
    """1986 年的竖排老奖状：米白纸、红绿双线框、铅印加毛笔字，泡过水：红墨往下洇"""
    W, H = 1024, 740; im = Image.new('RGB', (W, H), (226, 216, 190)); d = ImageDraw.Draw(im); rd = (176, 46, 38); gr = (74, 116, 84); K = (40, 36, 40); d.rectangle((26, 26, W - 26, H - 26), outline=rd, width=7); d.rectangle((40, 40, W - 40, H - 40), outline=gr, width=3)
    for (x, y) in ((40, 40), (W - 40, 40), (40, H - 40), (W - 40, H - 40)): [d.arc((x - r, y - r, x + r, y + r), 0, 360, fill=gr, width=3) for r in (22, 34, 46)]
    def col(x, y, s, f, sz, c, gap=1.08): [d.text((x, y + i * sz * gap), ch, font=font(f, sz), fill=c, anchor='mm') for i, ch in enumerate(s)]
    col(W - 128, 200, '奖状', 'li', 150, rd, 1.35); col(W - 268, 130, '陈大禾同志', 'kai', 62, K); col(W - 356, 176, '在一九八六年度晚', 'song', 44, K, 1.16); col(W - 420, 124, '稻生产中勤劳肯干成', 'song', 44, K, 1.16); col(W - 484, 124, '绩优良被评为', 'song', 44, K, 1.16); col(W - 566, 200, '先进生产者', 'kai', 74, rd, 1.10); col(W - 654, 124, '特发此状以资鼓励', 'song', 44, K, 1.16); col(170, 300, '柿湾村民委员会', 'song', 40, K, 1.12); col(108, 260, '一九八六年十二月', 'kai', 38, K, 1.12)
    seal(im, 176, 520, 64, '柿湾村民委员会印', rd, True, 3, 190, 2); a = arr(im); a = aged(a, 21, .7, .7, .5); Y, X = np.mgrid[0:H, 0:W].astype('f4'); n = fbm(H, W, 5, 31, 6, .6); lvl = 400 + 60 * np.sin(X / 190.) + 46 * n                       # 水位线：下面都泡过
    wet = sstep(Y - lvl, 0, 16); redm = np.clip((a[..., 0] - a[..., 1]) * 2.4 - .30, 0, 1); drip = redm.copy()
    for k in range(5): drip = np.maximum(drip * .90, np.roll(blur(drip, 5 + k * 3), 12 + 6 * k, 0) * .92)
    a = lerp(a, np.array([.80, .52, .44], 'f4') * np.ones_like(a), np.clip(blur(drip, 4) * .85, 0, .75) * wet); g = lum(a)[..., None]; a = lerp(a, a * .62 + g * .10 + np.array([.19, .165, .12], 'f4'), wet * .55); ln = np.exp(-((Y - lvl) / 5.) ** 2) + .5 * np.exp(-((Y - lvl - 34 - 9 * n) / 5.) ** 2); a = lerp(a, a * np.array([.62, .46, .27], 'f4'), np.clip(ln, 0, 1) * .8); a = folds(a, 3, (.5,), (.52,)); save('aw_old86.jpg', a, q=90)
def xibao():
    """红纸喜报：毛笔黑字，竖幅，晒褪成粉橘，左下撕了一角"""
    W, H = 760, 1024; a = full(H, W, (.74, .16, .13)); f = fbm(H, W, 3, 41, 6, .6); Y, X = np.mgrid[0:H, 0:W].astype('f4'); a = lerp(a, full(H, W, (.86, .50, .40)), np.clip(.42 + .22 * f + .25 * (X / W - .4), 0, .85)); im = Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); K = (34, 26, 26); d.rectangle((34, 34, W - 34, H - 34), outline=(214, 170, 74), width=5); d.text((W / 2, 156), '喜  报', font=font('xing', 170), fill=(230, 186, 78), anchor='mm', stroke_width=3); d.text((78, 290), '陈秋生同志：', font=font('kai', 54), fill=K, anchor='lm')
    for i, t in enumerate(('  您的女儿陈小满在本届升学', '考试中成绩优异，被县第一中', '学录取。特向您报喜，并致以', '热烈的祝贺！')): d.text((78, 380 + i * 84), t, font=font('kai', 50), fill=K, anchor='lm')
    d.text((W - 80, 800), '柿湾镇中心小学', font=font('kai', 46), fill=K, anchor='rm'); d.text((W - 80, 868), '二〇〇九年七月', font=font('kai', 42), fill=K, anchor='rm'); seal(im, W - 210, 838, 78, '柿湾镇中心小学', (150, 20, 24), rot=-14, al=150, seed=5); a = aged(arr(im), 43, .2, .4, .2); a = folds(a, 5, (.5,), (.34, .67)); save('aw_xibao.jpg', a, q=90)
def cert():
    """2011 年的电脑打印证书：白底、蓝紫团花边、小号字，覆膜反光"""
    W, H = 1024, 724; a = full(H, W, (.93, .93, .91)); Y, X = np.mgrid[0:H, 0:W].astype('f4'); m = np.minimum(np.minimum(X, W - X), np.minimum(Y, H - Y)); g = .5 + .25 * np.sin(X * .16) * np.sin(Y * .16) + .25 * np.sin((X + Y) * .12); a = lerp(a, full(H, W, (.36, .50, .74)), sstep(58 - m, 0, 6) * sstep(m, 14, 20) * (.35 + .6 * g)); a = lerp(a, full(H, W, (.70, .58, .28)), np.exp(-((m - 66) / 2.2) ** 2)); r = np.hypot(X - W / 2, Y - H / 2 - 20); a = lerp(a, full(H, W, (.80, .85, .92)), .30 * sstep(190 - r, 0, 60) * (.5 + .5 * np.sin(np.arctan2(Y - H / 2 - 20, X - W / 2) * 24 + r * .12)))
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); K = (44, 44, 52); d.text((W / 2, 150), '荣 誉 证 书', font=font('hei', 78), fill=(172, 40, 40), anchor='mm'); d.text((130, 262), '陈小满 同学：', font=font('song', 40, 1), fill=K, anchor='lm')
    for i, t in enumerate(('    在县第九届中学生读书征文活动中，作品《柿子红了》', '被评为三等奖。', '    特发此证，以资鼓励。')): d.text((130, 330 + i * 62), t, font=font('song', 34, 1), fill=K, anchor='lm')
    d.text((W - 130, 560), '柿湾县图书馆', font=font('song', 34, 1), fill=K, anchor='rm'); d.text((W - 130, 608), '2011 年 5 月 18 日', font=font('song', 32, 1), fill=K, anchor='rm'); seal(im, W - 240, 578, 66, '柿湾县图书馆', rot=9, seed=7); save('aw_cert.jpg', aged(arr(im), 51, .14, .2, .0), q=91)
def pink93():
    """1993 年的：淡粉底、绿叶红花角、烫金大字，撕了右上角"""
    W, H = 1024, 724; a = full(H, W, (.90, .74, .68)); a = lerp(a, full(H, W, (.95, .88, .80)), sstep(fbm(H, W, 3, 61, 4), -1, 1.4) * .7); im = Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); r = rng(6); rd = (178, 38, 48); d.rounded_rectangle((44, 44, W - 44, H - 44), 40, outline=(196, 150, 66), width=6)
    for (cx, cy, sx, sy) in ((90, 90, 1, 1), (W - 90, 90, -1, 1), (90, H - 90, 1, -1), (W - 90, H - 90, -1, -1)):
        for k in range(9): an = k * .22 - .1; L = 60 + 22 * k; x, y = cx + sx * L * np.cos(an) * .8, cy + sy * L * np.sin(an) * .8; d.ellipse((x - 20, y - 9, x + 20, y + 9), fill=(70 + 8 * (k % 3), 126, 78))
        for (ox, oy, s) in ((0, 0, 34), (58, 8, 22), (10, 56, 22)): [d.ellipse((cx + sx * ox + s * .7 * np.cos(q) - s * .6, cy + sy * oy + s * .7 * np.sin(q) - s * .6, cx + sx * ox + s * .7 * np.cos(q) + s * .6, cy + sy * oy + s * .7 * np.sin(q) + s * .6), fill=(int(196 - 14 * (i % 2)), 52 + 16 * (i % 2), 66)) for i, q in enumerate(np.linspace(0, 6.28, 7)[:-1])]; d.ellipse((cx + sx * ox - s * .35, cy + sy * oy - s * .35, cx + sx * ox + s * .35, cy + sy * oy + s * .35), fill=(224, 178, 70))
    d.text((W / 2, 190), '奖 状', font=font('kai', 150), fill=(190, 140, 52), anchor='mm', stroke_width=4, stroke_fill=(150, 96, 30)); d.text((150, 316), '陈秋生', font=font('xing', 66), fill=(30, 34, 66), anchor='lm'); d.text((360, 320), '同志', font=font('song', 42, 1), fill=(60, 44, 40), anchor='lm')
    for i, t in enumerate(('在一九九二年度村办工作中认真负责，', '成绩显著，评为“先进工作者”。')): d.text((210 if i == 0 else 150, 396 + i * 66), t, font=font('song', 42, 1), fill=(60, 44, 40), anchor='lm')
    d.text((W - 150, 556), '柿湾村', font=font('kai', 44), fill=(60, 44, 40), anchor='rm'); d.text((W - 150, 612), '一九九三年一月十六日', font=font('kai', 36), fill=(30, 34, 66), anchor='rm'); seal(im, W - 220, 560, 62, '柿湾村委员会', rot=-6, seed=9); a = aged(arr(im), 63, .5, .6, .5); a = folds(a, 7, (.33, .66), ())
    Y, X = np.mgrid[0:H, 0:W].astype('f4'); t = (X - (W - 190)) * .72 - Y * 1. + 16 * vnoise(H, W, 5, 8, 65) + 7 * vnoise(H, W, 30, 44, 66)      # 撕口：右上角，和 mod_hall.TEAR 一致的斜线
    a = lerp(a, full(H, W, (.93, .90, .84)), np.exp(-(np.clip(-t, 0, 99) / 9.) ** 2) * (t < 2)); al = sstep(-t, -.8, .8); cv2.imwrite(OUT + '/aw_pink93.png', np.dstack([np.clip(a, 0, 1)[..., ::-1] * 255, al * 255]).astype('u1')); print('saved aw_pink93.png')
def drawing():
    """孩子的蜡笔画：房子、太阳、柿子树、奶奶"""
    W, H = 1024, 740; im = Image.new('RGB', (W, H), (236, 233, 222)); d = ImageDraw.Draw(im); r = rng(8)
    def cr(pts, c, w=9, n=3):
        for _ in range(n): d.line([(x + r.normal(0, 3), y + r.normal(0, 3)) for x, y in pts], fill=c, width=w, joint='curve')
    def scrib(x0, y0, x1, y1, c, st=15, w=9): 
        p = []; y = y0; k = 0
        while y < y1: p.append(((x0 if k % 2 else x1) + r.normal(0, 8), y + r.normal(0, 3))); y += st; k += 1
        d.line(p, fill=c, width=w, joint='curve')
    scrib(0, 590, W, 735, (92, 150, 70), 20, 13); cr([(300, 330), (300, 590), (640, 590), (640, 330), (300, 330)], (60, 60, 66)); scrib(306, 340, 634, 580, (236, 222, 170), 18, 12); cr([(260, 340), (470, 200), (690, 340), (260, 340)], (44, 48, 58)); scrib(330, 262, 620, 332, (88, 92, 104), 14); cr([(430, 590), (430, 450), (520, 450), (520, 590)], (128, 74, 42)); scrib(436, 456, 514, 586, (150, 84, 44), 12); cr([(120 + 70 * np.cos(a), 120 + 70 * np.sin(a)) for a in np.linspace(0, 6.4, 24)], (230, 90, 40)); [cr([(120 + 84 * np.cos(a), 120 + 84 * np.sin(a)), (120 + 124 * np.cos(a), 120 + 124 * np.sin(a))], (232, 120, 44), 8, 2) for a in np.linspace(0, 5.9, 11)]
    cr([(820, 600), (826, 420), (816, 330)], (110, 70, 44), 20, 3); [cr([(820 + 105 * np.cos(a) + r.normal(0, 16), 260 + 95 * np.sin(a) + r.normal(0, 16)), (820 + 40 * np.cos(a + 2), 260 + 40 * np.sin(a + 2))], (70, 138, 66), 13, 2) for a in np.linspace(0, 6.2, 20)]; [d.ellipse((x - 17, y - 16, x + 17, y + 16), fill=(238, 120, 36)) for x, y in zip(r.uniform(730, 910, 13), r.uniform(180, 350, 13))]
    x, y = 190, 470; cr([(x + 34 * np.cos(a), y - 60 + 34 * np.sin(a)) for a in np.linspace(0, 6.4, 18)], (60, 50, 48), 6); scrib(x - 38, y - 96, x + 38, y - 74, (150, 150, 152), 8, 8); scrib(x - 42, y - 22, x + 42, y + 72, (60, 92, 170), 12, 11); cr([(x - 20, y + 74), (x - 22, y + 130)], (40, 40, 46)); cr([(x + 20, y + 74), (x + 22, y + 130)], (40, 40, 46)); cr([(x + 42, y), (x + 92, y + 32)], (230, 180, 150)); d.text((560, 86), '我的奶奶家', font=font('hand', 72), fill=(200, 50, 50), anchor='mm'); d.text((880, 700), '小满 7岁', font=font('hand', 40), fill=(60, 60, 120), anchor='mm')
    a = arr(im); tooth = fbm(H, W, 330, 81, 2, .8); ink = np.clip(1 - np.abs(a - np.array([.925, .914, .87], 'f4')).sum(-1) * 0, 0, 1); k = sstep(tooth, .7, 1.4); a = lerp(a, np.array([.925, .914, .87], 'f4') * np.ones_like(a), k * .75); save('aw_draw.jpg', folds(aged(a, 83, .4, .4, .2), 9, (.5,), ()), q=90)
def carton():
    """纸箱：牛皮瓦楞，印箭头雨伞和虚构厂名，胶带。左半=大面 右半=侧面"""
    W, H = 1536, 768; a = full(H, W, (.60, .455, .30)); a *= (1 + .05 * fbm(H, W, 5, 91, 6, .6) + .015 * np.sin(np.arange(W) * .62)[None])[..., None]; im = Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); K = (62, 44, 34); rd = (150, 48, 34); d.text((384, 250), '柿湾挂面', font=font('li', 150), fill=rd, anchor='mm', stroke_width=2); d.text((384, 400), '1kg × 20 把', font=font('hei', 70), fill=K, anchor='mm'); d.text((384, 640), '柿湾镇粮油加工厂', font=font('hei', 50), fill=K, anchor='mm'); d.line((120, 470, 650, 470), fill=rd, width=6)
    for k, x in enumerate((900, 1080)): d.polygon([(x, 300), (x + 50, 360), (x + 24, 360), (x + 24, 480), (x - 24, 480), (x - 24, 360), (x - 50, 360)], fill=K)
    d.line((840, 500, 1140, 500), fill=K, width=8); d.pieslice((1230, 300, 1400, 470), 180, 360, fill=K); d.line((1315, 380, 1315, 480), fill=K, width=8); d.text((1150, 600), '小心轻放   防潮', font=font('hei', 60), fill=K, anchor='mm'); a = arr(im); n = fbm(H, W, 12, 93, 6, .65); a = lerp(a, a * np.array([.72, .66, .58], 'f4'), sstep(n, .3, 2.2) * .7); s = strokes(H, W, [(x, y, x + rng(k).normal(0, 50), y + rng(k + 5).normal(0, 30), 1, .7) for k, (x, y) in enumerate(rng(9).uniform(0, 1, (160, 2)) * [W, H])]); a = lerp(a, a * 1.22, s * .5); save('carton.jpg', a, q=90)
def gift():
    """红金礼盒（保健品那种），虚构牌子"""
    W, H = 1024, 768; a = full(H, W, (.62, .07, .07)); Y, X = np.mgrid[0:H, 0:W].astype('f4'); a = lerp(a, full(H, W, (.80, .20, .12)), sstep(1 - np.hypot((X - W / 2) / W, (Y - H * .4) / H) * 1.8, 0, 1) * .7); im = Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); gd = (224, 178, 84); d.rectangle((24, 24, W - 24, H - 24), outline=gd, width=8); d.text((W / 2, 260), '松鹤牌', font=font('li', 110), fill=gd, anchor='mm'); d.text((W / 2, 420), '桂圆红枣膏', font=font('kai', 130), fill=(240, 214, 150), anchor='mm', stroke_width=2); d.ellipse((W / 2 - 60, 540, W / 2 + 60, 660), outline=gd, width=8); d.text((W / 2, 600), '福', font=font('kai', 84), fill=gd, anchor='mm'); d.text((W / 2, 706), '净含量 500 克 × 2 瓶', font=font('hei', 40), fill=gd, anchor='mm'); save('gift.jpg', aged(arr(im), 97, .1, .2, 0), q=90)
def ysack():
    """黄编织袋：饲料，绿字，磨花"""
    W, H = 1024, 1024; a = full(H, W, (.80, .60, .13)); im = Image.fromarray((a * 255).astype('u1')); d = ImageDraw.Draw(im); g = (30, 96, 58); rd = (168, 44, 34); d.text((W / 2, 300), '小鸡配合饲料', font=font('hei', 130), fill=g, anchor='mm', stroke_width=2); d.ellipse((362, 420, 662, 690), outline=rd, width=12); d.text((W / 2, 556), '丰', font=font('li', 190), fill=rd, anchor='mm'); d.text((W / 2, 790), '净重 40kg', font=font('hei', 92), fill=g, anchor='mm'); d.rectangle((60, 120, W - 60, 160), fill=g); d.rectangle((60, 900, W - 60, 930), fill=g)
    a = arr(im); Y, X = np.mgrid[0:H, 0:W].astype('f4'); a *= (.93 + .09 * (np.sign(np.sin(X * .9) * np.sin(Y * .9)) * .5 + .5))[..., None]; n = fbm(H, W, 6, 98, 6, .6); a = lerp(a, a * np.array([.74, .66, .52], 'f4'), sstep(n, -.2, 2) * .7); a = lerp(a, full(H, W, (.86, .72, .34)), sstep(fbm(H, W, 40, 99, 4, .7), .9, 2.2) * .5); save('ysack.jpg', a, q=89)
def bills():
    """电费单 + 横格本（一张图集：左单子右本子）"""
    W, H = 1536, 768; im = Image.new('RGB', (W, H), (232, 234, 228)); d = ImageDraw.Draw(im); K = (60, 66, 74); g = (44, 110, 84); d.rectangle((0, 0, 760, H), fill=(226, 236, 226)); d.text((380, 70), '柿湾供电所  电费通知单', font=font('hei', 48), fill=g, anchor='mm')
    for i, (a_, b_) in enumerate((('户名', '陈大禾'), ('地址', '柿湾村 17 号'), ('上月表数', '08416'), ('本月表数', '08503'), ('用电量', '87 度'), ('应交', '46.80 元'))): y = 150 + i * 88; d.rectangle((40, y, 720, y + 88), outline=g, width=3); d.line((250, y, 250, y + 88), fill=g, width=3); d.text((145, y + 44), a_, font=font('song', 38, 1), fill=g, anchor='mm'); d.text((280, y + 44), b_, font=font('kai' if i < 2 else 'hei', 42), fill=K, anchor='lm')
    d.text((720, 720), '请于 10 月 15 日前交清', font=font('hei', 34), fill=(170, 40, 36), anchor='rm'); d.rectangle((776, 0, W, H), fill=(238, 234, 220)); [d.line((776, y, W, y), fill=(150, 176, 200), width=2) for y in range(90, H, 62)]; d.line((850, 0, 850, H), fill=(210, 120, 120), width=2)
    for i, t in enumerate(('初八  鸡蛋 30 个', '小满到家  买排骨', '白菜 4 棵  葱 2 块', '修水龙头 25 元', '老陈家喜酒 200', '药 58.6', '电费 46.8')): d.text((880, 122 + i * 62 + 0), t, font=font('hand', 44), fill=(38, 48, 110), anchor='lm')
    save('bills.jpg', aged(arr(im), 103, .25, .3, .1), q=90)
def label():
    """酱菜瓶、白酒瓶标"""
    W, H = 1024, 512; im = Image.new('RGB', (W, H), (226, 214, 176)); d = ImageDraw.Draw(im); g = (40, 96, 60); rd = (170, 40, 32); d.rectangle((0, 0, 508, H), fill=(214, 196, 130)); d.rectangle((14, 14, 494, H - 14), outline=g, width=8); d.text((254, 180), '柿湾', font=font('kai', 100), fill=g, anchor='mm'); d.text((254, 310), '酱瓜', font=font('li', 150), fill=rd, anchor='mm'); d.text((254, 440), '净含量 380g', font=font('hei', 40), fill=g, anchor='mm'); d.rectangle((516, 0, W, H), fill=(182, 34, 30)); d.rectangle((534, 18, W - 18, H - 18), outline=(226, 180, 90), width=7); d.text((770, 200), '柿湾老酒', font=font('xing', 120), fill=(240, 210, 140), anchor='mm'); d.text((770, 340), '五年陈', font=font('kai', 84), fill=(240, 210, 140), anchor='mm'); d.text((770, 440), '500ml   14%vol', font=font('hei', 40), fill=(240, 210, 140), anchor='mm'); save('label.jpg', aged(arr(im), 107, .3, .4, .2), q=90)
def face(kind='e', seed=203, name='yixiang'):
    """单人大照片（老人像，画的）"""
    import prints2 as p2; g, al = p2.figure(620, kind, seed, .15, 1.36); h, w = g.shape; bg = .62 + .04 * fbm(h, w, 3, 9, 4) + .10 * np.exp(-((np.linspace(-1, 1, w)[None] / .9) ** 2 + (np.linspace(-1, 1, h)[:, None] / .9) ** 2)); q = bg * (1 - al) + g * al; q = np.clip(q * .86 + .10, 0, 1)[..., None] * np.array([1.04, .985, .88], 'f4'); m = 30; o = full(h + 2 * m, w + 2 * m, (.90, .86, .76)); o[m:-m, m:-m] = q; save(f'{name}.jpg', aged(o, 205, .3, .5, .3), q=91)
if __name__ == '__main__':
    for f in (sys.argv[1:] or ['old86', 'xibao', 'cert', 'pink93', 'drawing', 'carton', 'gift', 'ysack', 'bills', 'label']): globals()[f]()
