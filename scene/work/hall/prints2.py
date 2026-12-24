"""墙上的印刷品：中堂（克利夫兰美术馆 1999.14《秋山图》杨伯润，CC0，做旧加绫边）、对联、奖状、挂历、日历、老照片、花布、米袋、钟面。人名校名虚构。"""
import sys, cv2; from paint import *
def arr(im): return np.asarray(im.convert('RGB')).astype('f4') / 255
def aged(a, seed, yel=.5, spots=.4, edge=.6):
    """纸张做旧：发黄、水渍、霉点、边上深"""
    H, W = a.shape[:2]; n = fbm(H, W, 4, seed, 6, .6); Y, X = np.mgrid[0:H, 0:W].astype('f4'); ed = np.minimum(np.minimum(X, W - X), np.minimum(Y, H - Y)); a = lerp(a, a * np.array([.93, .83, .62], 'f4'), np.clip(yel * (.55 + .35 * n), 0, 1)); a = lerp(a, a * np.array([.80, .66, .46], 'f4'), np.exp(-ed / (W * .035)) * edge)
    sp = sstep(fbm(H, W, 60, seed + 5, 4, .7), 2.75 - spots * .6, 3.6 - spots * .6); return lerp(a, a * np.array([.80, .64, .44], 'f4'), sp * .7)
def scroll():
    s = cv2.imread('src/cma_1999.14.jpg')[..., ::-1].astype('f4') / 255; s = s[60:3340, 25:1357]; W, H = 1024, 2272; iw = 800; ih = int(s.shape[0] * iw / s.shape[1]); ih = min(ih, 1800); s = cv2.resize(s, (iw, int(s.shape[0] * iw / s.shape[1])), interpolation=cv2.INTER_AREA)[:ih]
    s = s ** 1.05; g = lum(s)[..., None]; s = g + (s - g) * 1.25                                # 印刷品的味道：反差大一点，颜色浓一点
    base = np.ones((H, W, 3), 'f4') * np.array([.62, .66, .60], 'f4'); dam = np.zeros((H, W), 'f4')  # 仿绫边：浅灰绿暗花
    Y, X = np.mgrid[0:H, 0:W].astype('f4'); dam = np.cos(X / 11.) * np.cos(Y / 11.) + .6 * np.cos((X + Y) / 17.); base += (.022 * np.sign(dam) * np.clip(np.abs(dam) * 2, 0, 1))[..., None]; x0 = (W - iw) // 2; y0 = 235; base[y0 - 7:y0 + ih + 7, x0 - 7:x0 + iw + 7] = (.80, .74, .60); base[y0:y0 + ih, x0:x0 + iw] = s
    base[:26] *= .8; base[H - 30:] *= .8; a = aged(base, 3, .55, .5, .5)
    for y, k in ((560, .10), (1130, .13), (1700, .09)): a *= (1 - k * np.exp(-((Y - y - 3 * vnoise(H, W, 2, 5, 9)) / 3.) ** 2))[..., None]; a *= (1 + .05 * np.exp(-((Y - y - 9) / 6.) ** 2))[..., None]
    st = np.exp(-((X - 830 - 26 * vnoise(H, W, 8, 2, 8)) / 46) ** 2) * sstep(Y, 40, 200) * sstep(1500 - Y, 0, 700); a = lerp(a, a * np.array([.78, .66, .48], 'f4'), st * .45); save('scroll.jpg', a, q=92)
def couplets():
    """隶书对联，洒金红纸，褪成砖红；左右两条拼一张"""
    W, H = 1024, 2048; im = np.ones((H, W, 3), 'f4') * np.array([.60, .115, .075], 'f4'); lay = Image.new('L', (W, H), 0); d = ImageDraw.Draw(lay)
    for x, t in ((256, '松龄长岁月'), (768, '鹤语寄春秋')):
        for i, c in enumerate(t): d.text((x, 250 + i * 375), c, font=font('li', 330), fill=255, anchor='mm')
    L = np.asarray(lay).astype('f4') / 255; L = blur(L, 1.) * np.clip(.96 + .08 * fbm(H, W, 30, 4, 5), .6, 1); g = rng(5); gold = np.zeros((H, W), 'f4')
    for _ in range(900): x, y = int(g.uniform(0, W)), int(g.uniform(0, H)); r = int(g.uniform(1, 5)); cv2.ellipse(gold, (x, y), (r, max(1, int(r * g.uniform(.3, 1)))), g.uniform(0, 180), 0, 360, 1., -1)
    im = lerp(im, np.array([.66, .46, .16], 'f4') * np.ones_like(im), gold * .75); im = lerp(im, np.array([.045, .035, .032], 'f4') * np.ones_like(im), L * .95); f = fbm(H, W, 3, 7, 6, .55); yy = np.linspace(0, 1, H)[:, None] * np.ones((1, W)); im = lerp(im, im * .50 + np.array([.36, .235, .175], 'f4'), np.clip(.34 + .24 * f + .30 * yy, 0, .9)); im = aged(im, 8, .25, .5, .6); im[:, W // 2 - 2:W // 2 + 2] *= .3; save('couplet.jpg', im, q=92)
def award(k, name, title, body, sign, date, W=1024, H=724, old=0.):
    """奖状：橙黄底、红金花边、顶上红旗和国徽样的圆花（不画真徽记）"""
    r = rng(40 + k); c0 = [(.93, .72, .30), (.95, .80, .46), (.90, .64, .24), (.96, .84, .55)][k % 4]; a = np.ones((H, W, 3), 'f4') * np.array(c0, 'f4'); Y, X = np.mgrid[0:H, 0:W].astype('f4'); rr = np.hypot((X - W / 2) / W, (Y - H / 2) / H); a = lerp(a, np.array([.985, .93, .74], 'f4') * np.ones_like(a), sstep(.62 - rr, 0, .5) * .85); im = Image.fromarray((a * 255).astype('u1')); d = ImageDraw.Draw(im); red = [(186, 36, 28), (170, 30, 30), (196, 48, 26), (178, 34, 36)][k % 4]; gd = (196, 140, 44)
    for i, (m, w, c) in enumerate(((16, 12, red), (36, 4, gd), (50, 3, red))): d.rectangle((m, m, W - m, H - m), outline=c, width=w)
    for x in range(70, W - 60, 34):              # 花边：连着的小卷云
        for y in (30, H - 30): d.arc((x - 14, y - 9, x + 14, y + 9), 0, 300, fill=gd, width=3)
    for y in range(70, H - 60, 34):
        for x in (30, W - 30): d.arc((x - 9, y - 14, x + 9, y + 14), 0, 300, fill=gd, width=3)
    for sx in (-1, 1):                           # 两边斜着的红旗
        for q in range(3): p = [(W / 2 + sx * (74 + q * 38), 150 - q * 9), (W / 2 + sx * (170 + q * 44), 74 + q * 13), (W / 2 + sx * (268 + q * 40), 92 + q * 22), (W / 2 + sx * (188 + q * 40), 138 + q * 18), (W / 2 + sx * (110 + q * 34), 178 + q * 4)]; d.polygon(p, fill=tuple(int(v * (1 - .13 * q)) for v in red)); d.line(p[:2], fill=gd, width=4)
    cx, cy = W // 2, 116
    for q in range(16): an = q * np.pi / 8; d.ellipse((cx + 46 * np.cos(an) - 15, cy + 46 * np.sin(an) - 15, cx + 46 * np.cos(an) + 15, cy + 46 * np.sin(an) + 15), fill=(214, 60, 40) if q % 2 else (232, 178, 62))
    d.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), fill=(222, 170, 58)); d.regular_polygon((cx, cy, 27), 5, rotation=0, fill=red)
    d.text((cx, 246), title, font=font(['xing', 'li', 'kai', 'xing'][k % 4], 128), fill=red, anchor='mm', stroke_width=2); ink = [(38, 34, 40), (30, 32, 60), (44, 38, 34), (32, 30, 34)][k % 4]; hf = ['kai', 'xing', 'kai', 'hand'][k % 4]
    d.text((110, 352), name, font=font(hf, 54), fill=ink, anchor='lm'); d.line((100, 384, 330, 384), fill=(120, 80, 50), width=2); d.text((350, 352), '同学：', font=font('song', 40, 1), fill=(60, 44, 36), anchor='lm') if '同学' in body[0] else d.text((350, 352), '同志：', font=font('song', 40, 1), fill=(60, 44, 36), anchor='lm')
    for i, t in enumerate(body[1:]): d.text((180 if i == 0 else 110, 420 + i * 62), t, font=font('song', 42, 1), fill=(60, 44, 36), anchor='lm')
    d.text((W - 110, 590), sign, font=font('song', 36, 1), fill=(60, 44, 36), anchor='rm'); d.text((W - 110, 640), date, font=font('kai', 34), fill=ink, anchor='rm'); s = Image.new('RGBA', (220, 220), (0, 0, 0, 0)); e = ImageDraw.Draw(s); e.ellipse((14, 14, 206, 206), outline=(196, 40, 34, 190), width=7); e.regular_polygon((110, 110, 26), 5, fill=(196, 40, 34, 180))
    for i, c in enumerate(sign[:8]): an = np.radians(-150 + 300 * i / max(1, len(sign[:8]) - 1) - 90 + 0); t = Image.new('RGBA', (60, 60), (0, 0, 0, 0)); ImageDraw.Draw(t).text((30, 30), c, font=font('song', 30, 1), fill=(196, 40, 34, 190), anchor='mm'); t = t.rotate(-np.degrees(an) - 90, resample=Image.BICUBIC); s.alpha_composite(t, (int(110 + 72 * np.cos(an)) - 30, int(110 + 72 * np.sin(an)) - 30))
    s = s.rotate(r.uniform(-22, 22), resample=Image.BICUBIC); im.paste(s, (W - 330, 505), s); a = arr(im); L = fbm(H, W, 3, 60 + k, 5); g = lum(a)[..., None]; a = lerp(a, g * np.array([1.04, 1., .86], 'f4') * .96 + .04, np.clip(old * (.7 + .3 * L), 0, .8)); a = aged(a, 70 + k, .22 + .5 * old, .3 + old, .5); f = np.zeros((H, W), 'f4')
    for t, v in ((W * r.uniform(.47, .53), 0), (H * r.uniform(.47, .53), 1)): q = (X if v == 0 else Y) - t; f += .11 * np.exp(-(q / 2.2) ** 2) - .05 * np.exp(-((q - 6) / 4) ** 2)
    a *= (1 - f * (r.random() < .75))[..., None]; w = np.hypot(X - r.uniform(0, W), Y - H) - r.uniform(100, 260) + 30 * fbm(H, W, 6, 90 + k, 5); a = lerp(a, a * np.array([.80, .68, .50], 'f4'), (np.exp(-(w / 6) ** 2) * .6 + .20 * (w < 0)) * (old > .2)); save(f'award{k}.jpg', a, q=90)
def awards():
    st = lambda y, t, n: ['同学', f'在{y}学年{t}中，表现突出，', f'被评为“{n}”。特发此状，', '以资鼓励。']
    award(0, '陈小满', '奖  状', st('2003—2004', '第一学期', '三好学生'), '柿湾镇中心小学', '二〇〇四年一月', old=.30); award(1, '陈小满', '荣誉证书', ['同学', '在全镇少年儿童作文比赛中，', '所写《外婆的灶台》荣获二等奖。', '特发此证，以资鼓励。'], '柿湾镇文化站', '二〇〇六年六月', old=.12)
    award(2, '陈大禾', '奖  状', ['同志', '在一九八六年度晚稻生产中，', '勤劳肯干，被评为“先进生产者”。', '特此表彰。'], '柿湾村', '一九八六年十二月', old=.62); award(3, '陈小满', '奖  状', st('2005—2006', '第二学期', '优秀少先队员'), '柿湾镇中心小学', '二〇〇六年七月', old=.18); award(4, '陈小满', '奖  状', st('2007—2008', '春季运动会', '跳绳第一名'), '柿湾镇中心小学', '二〇〇八年四月', old=.10); award(5, '陈秋生', '奖  状', ['同志', '在一九九二年度村办工作中，', '认真负责，成绩显著，被评为', '“先进工作者”。'], '柿湾村', '一九九三年一月', old=.45); award(6, '陈小满', '奖  状', st('2004—2005', '第一学期', '学习进步奖'), '柿湾镇中心小学', '二〇〇五年一月', old=.26)
def calendar():
    """2026 年 10 月的挂历：上半张风景照（自己合成的水乡），下半张日期格，带农历"""
    W, H = 1024, 1448; im = Image.new('RGB', (W, H), (236, 233, 224)); h0 = 800; r = rng(6); a = pano('xiequ_yuan', -118, 6.5, 66, W, h0); g_ = lum(a)[..., None]; a = np.clip((g_ + (a - g_) * 1.28 - .5) * 1.08 + .52, 0, 1) * np.array([1.03, 1., .95], 'f4'); im.paste(Image.fromarray((np.clip(a, 0, 1) * 255).astype('u1')), (0, 0)); d = ImageDraw.Draw(im); red = (184, 40, 34); K = (48, 48, 52); d.text((56, 874), '10', font=font('hei', 96), fill=red, anchor='lm', stroke_width=2); d.text((196, 846), '2026 年 10 月', font=font('hei', 40), fill=K, anchor='lm'); d.text((196, 890), '农历丙午年  八月廿一 — 九月廿一', font=font('song', 28, 1), fill=K, anchor='lm'); d.text((W - 50, 846), '柿湾镇供销社  敬赠', font=font('kai', 40), fill=(120, 90, 50), anchor='rm'); wk = '日一二三四五六'; cw = (W - 80) / 7
    for i, c in enumerate(wk): d.text((40 + cw * (i + .5), 948), c, font=font('hei', 34), fill=red if i in (0, 6) else K, anchor='mm')
    d.line((40, 972, W - 40, 972), fill=(120, 116, 110), width=2); cn = ['初一', '初二', '初三', '初四', '初五', '初六', '初七', '初八', '初九', '初十', '十一', '十二', '十三', '十四', '十五', '十六', '十七', '十八', '十九', '二十', '廿一', '廿二', '廿三', '廿四', '廿五', '廿六', '廿七', '廿八', '廿九', '三十']; sp = {1: '国庆节', 8: '寒露', 18: '重阳节', 23: '霜降'}
    for day in range(1, 32):             # 2026-10-01 是星期四
        p = day + 3; c, rw = p % 7, p // 7; x, y = 40 + cw * (c + .5), 1016 + rw * 92; l = cn[(20 + day - 1) % 30] if day < 10 else cn[(day - 10) % 30]; l = '九月' if day == 10 else l; col = red if (c in (0, 6) or day <= 7) and day not in (10,) else K; d.text((x, y), str(day), font=font('hei', 52), fill=col, anchor='mm'); d.text((x, y + 38), sp.get(day, l), font=font('song', 22, 1), fill=red if day in sp else (110, 108, 104), anchor='mm')
    a = arr(im); hand = Image.new('L', (W, H), 0); e = ImageDraw.Draw(hand); e.arc((40 + cw * 5 + 8, 970, 40 + cw * 6 - 4, 1062), 10, 372, fill=255, width=4); e.text((40 + cw * 2 + 40, 1236), '收稻', font=font('hand', 40), fill=255); e.text((40 + cw * 0 + 52, 1240), '买药', font=font('hand', 36), fill=255); m = np.asarray(hand).astype('f4') / 255; a = lerp(a, np.array([.12, .16, .42], 'f4') * np.ones_like(a), m * .85); a = aged(a, 33, .16, .1, .25); save('calendar.jpg', a, q=92)
def daycal():
    """撕的日历：今天 10 月 4 日 星期日"""
    W, H = 512, 700; im = Image.new('RGB', (W, H), (238, 232, 214)); d = ImageDraw.Draw(im); gr = (28, 96, 58); rd = (190, 36, 30); d.rectangle((0, 0, W, 64), fill=rd); d.text((W / 2, 32), '二〇二六年  丙午年', font=font('song', 32, 1), fill=(240, 224, 180), anchor='mm'); d.text((W / 2, 112), '十月大', font=font('hei', 48), fill=rd, anchor='mm'); d.text((W / 2, 310), '4', font=font('hei', 330), fill=rd, anchor='mm', stroke_width=6); d.text((W / 2, 510), '星期日', font=font('hei', 60), fill=rd, anchor='mm'); d.line((30, 560, W - 30, 560), fill=rd, width=3); d.text((W / 2, 600), '农历八月廿四', font=font('song', 40, 1), fill=(60, 50, 44), anchor='mm'); d.text((60, 660), '宜 晒谷 会友', font=font('kai', 30), fill=(60, 50, 44), anchor='lm'); d.text((W - 60, 660), '忌 动土', font=font('kai', 30), fill=(60, 50, 44), anchor='rm'); save('daycal.jpg', aged(arr(im), 44, .3, .2, .3), q=90)
def pano(name, yaw, pitch, fov, w, h):
    """从 Poly Haven 全景（CC0）里裁一张透视照片，当挂历画面和合影背景"""
    p = cv2.imread(f'src/{name}.jpg')[..., ::-1].astype('f4') / 255; H, W = p.shape[:2]; f = w / 2 / np.tan(np.radians(fov / 2)); Y, X = np.mgrid[0:h, 0:w].astype('f4'); d = np.stack([(X - w / 2) / f, -(Y - h / 2) / f, np.ones_like(X)], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True); cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch)); y = d[..., 1] * cp + d[..., 2] * sp; z = -d[..., 1] * sp + d[..., 2] * cp; x = d[..., 0]; lon = np.arctan2(x, z) + np.radians(yaw); lat = np.arcsin(np.clip(y, -1, 1)); u = ((lon / (2 * np.pi) + .5) % 1.0) * W; v = (.5 - lat / np.pi) * H; return cv2.remap(p, u.astype('f4'), v.astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def figure(S, kind, seed, coat=.25, hf=1.28):
    """老照片里的人：返回灰度和透明度，S=图宽。kind: m 男 w 女短发 b 两条辫子 e 老人 k 孩子。头小肩宽，五官只给柔的明暗。"""
    r = rng(seed); H = int(S * hf); Y, X = np.mgrid[0:H, 0:S].astype('f4'); cx = .5 + r.uniform(-.012, .012); x = X / S - cx; y = Y / S; g = np.zeros((H, S), 'f4') + .5; al = np.zeros((H, S), 'f4'); cy = .42; K = {'m': .74, 'w': .72, 'b': .72, 'e': .74, 'k': .80}[kind]; tl = r.uniform(-.05, .05)
    xh = (x * np.cos(tl) + (y - cy) * np.sin(tl)) / K; yh = (-x * np.sin(tl) + (y - cy) * np.cos(tl)) / K + cy; hw = {'m': .150, 'w': .143, 'b': .141, 'e': .146, 'k': .152}[kind]; hh = {'m': .208, 'w': .196, 'b': .196, 'e': .204, 'k': .186}[kind]; so = 1.2 / S * 3; sm = lambda d, w=so: sstep(d, -w, w)
    def put(m, v): nonlocal g, al; g = g * (1 - m) + v * m; al = np.maximum(al, m)
    nx = vnoise(H, S, 5 * hf, 6, seed + 3) * .5 + vnoise(H, S, 12 * hf, 9, seed + 4) * .3; top = cy + (hh + .045) * K; sh = {'m': .315, 'w': .270, 'b': .268, 'e': .292, 'k': .225}[kind] + .012 * r.random()
    slope = .30 * np.abs(x) ** 1.25 + .05 * sstep(np.abs(x), sh * .55, sh); body = sm(sh + .30 * np.clip(y - top - .05, 0, .16) - np.abs(x) - .02 * np.exp(-((y - top - .05) / .03) ** 2), .010) * sm(y - top - slope, .010); arm = np.exp(-((np.abs(x) - sh * .70 - .05 * (y - top)) / .010) ** 2) * sstep(y, top + .16, top + .24); put(body, coat * (1 + .13 * nx) + .030 * (x < 0) - .05 * arm - .05 * sstep(y - top, .1, .9) * coat * 2)
    nk = sm(.066 - np.abs(xh) - .10 * np.clip(yh - cy - .16, 0, 1) * -1, .012) * sm(yh - (cy + .10), .02) * sm((top + .040) - y, .016); put(nk, .50 - .12 * sstep(cy + hh + .05 - yh, -.03, .05))
    v0 = top - .004; cl = np.clip(1 - np.abs(np.abs(x) - (.020 + .42 * np.clip(y - v0, 0, .1))) / .017, 0, 1) * sm(y - v0 + .012, .006) * sm(v0 + .072 - y, .010); put(cl * .85, coat * 1.28 + .035); g -= .10 * np.exp(-((np.abs(x) - (.030 + .42 * np.clip(y - v0, 0, .1))) / .004) ** 2) * (y > v0) * (y < v0 + .075) * al; g -= .055 * np.exp(-((x - .006) / .0030) ** 2) * (y > v0 + .05) * al
    for k in range(5): g -= .09 * np.exp(-((x - .014) ** 2 + (y - v0 - .085 - k * .105) ** 2) / .0048 ** 2)
    if kind in 'wb': put(sm(1 - np.hypot(xh / (hw * 1.20), (yh - cy + .03) / (hh * 1.08)), .05) * (1 if kind == 'b' else sm(cy + hh * .74 - yh, .03)), .12)
    if kind == 'w': put(sm(1 - np.hypot((np.abs(xh) - hw * .97) / .040, (yh - cy - .04) / (hh * .70)), .10), .12)
    if kind == 'b': [put(sm(1 - np.hypot((xh - s * (hw * 1.02 + .015 * np.sin(yh * 26))) / .026, (yh - cy - .25) / .23), .14), .13) for s in (-1, 1)]
    t = (yh - cy) / hh; wd = hw * np.where(t < 0, np.sqrt(np.clip(1 - np.abs(t) ** 2.3, 0, 1)), np.clip(1 - np.abs(t) ** 2.0, 0, 1) ** .58 * (1 - .05 * np.exp(-((t - .35) / .25) ** 2))); [put(sm(1 - np.hypot((xh - s * hw * 1.0) / .020, (yh - cy - .015) / .044), .14), .52) for s in (-1, 1) if kind in 'mek']; face = sm(wd - np.abs(xh), .010) * (np.abs(t) < 1); lit = .70 - .17 * (np.abs(xh + .03) / hw) ** 2.2 - .06 * np.clip(t, 0, 1) - .09 * sstep(xh, 0, hw); put(face, lit)
    ex, ey = hw * .42, cy - .008; G = lambda a, b, sx, sy: np.exp(-((xh - a) / sx) ** 2 - ((yh - b) / sy) ** 2); f = np.zeros_like(g)
    for s in (-1, 1): f -= .13 * G(s * ex, ey - .006, .034, .024) + .20 * G(s * ex, ey, .0205, .0085) + .11 * G(s * ex, ey - .038, .032, .0095) - .07 * G(s * hw * .50, cy + .058, .034, .030) + .06 * G(s * .021, cy + .064, .010, .008)
    f += .06 * G(-.005, cy + .015, .011, .05) - .09 * G(.016, cy + .026, .012, .045) - .10 * G(0, cy + .074, .030, .010) - .16 * G(0, cy + .113, .036 + .006 * r.random(), .0085) + .05 * G(0, cy + .130, .026, .012) - .07 * G(0, cy + .150, .032, .010); 
    if kind == 'e': f -= .05 * (np.exp(-((np.abs(xh) - .046 - .25 * (yh - cy - .06)) / .009) ** 2) * (yh > cy + .05) * (yh < cy + .14)) + .03 * np.sin(yh * 170) * G(0, cy - .10, .08, .03)
    g += f * face; hv = .32 if kind == 'e' else .115; edge = .008 * vnoise(H, S, 14 * hf, 16, seed + 9)
    if kind in 'mek': hair = sm(1 - np.hypot(xh / (hw * 1.04), (yh - cy + .042) / (hh * .94)), .05) * sm((cy - hh * (.52 if kind != 'k' else .30) + edge + .34 * np.clip(np.abs(xh) - hw * .66, 0, 1) * 4.6) - yh, .014)
    else: hair = sm(1 - np.hypot(xh / (hw * 1.09), (yh - cy + .038) / (hh * 1.0)), .05) * sm(cy - hh * .44 + edge + .9 * np.clip(np.abs(xh + .035) - .02, 0, .12) - yh, .016)
    put(hair, hv + .055 * np.exp(-((xh + .05) / .05) ** 2 - ((yh - cy + .17) / .05) ** 2) + .012 * np.sin(xh * 230 + nx * 3)); return np.clip(blur(g, S / 120), 0, 1), blur(al, S / 210)
def photos():
    """镜框里的老照片拼贴：黑白合影、单人照、九十年代彩照、上色照。人是画的，背景用 Poly Haven 全景裁的。"""
    W, H = 1536, 1024; a = np.ones((H, W, 3), 'f4') * np.array([.80, .74, .60], 'f4') * (1 + .03 * fbm(H, W, 80, 1, 4))[..., None]; r = rng(15)
    lst = [(40, 50, 560, 380, 'g'), (640, 40, 270, 370, 'pm'), (950, 60, 540, 370, 'c1'), (60, 470, 300, 420, 'hw'), (400, 460, 300, 210, 'c2'), (410, 700, 290, 290, 'pe'), (740, 470, 420, 290, 'g2'), (1200, 480, 290, 400, 'hb'), (750, 800, 400, 190, 'v')]
    def paste(p, cx, cy, S, kind, seed, coat, tint=None):
        g, al = figure(int(S), kind, seed, coat, 2.6); h, w = g.shape; x0, y0 = int(cx - w / 2), int(cy - w * .42); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(p.shape[1], x0 + w), min(p.shape[0], y0 + h)
        if X1 <= X0 or Y1 <= Y0: return
        g, al = g[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], al[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; c = np.repeat(g[..., None], 3, 2)
        if tint is not None: yy = (np.mgrid[Y0 - y0:Y1 - y0, 0:1][0] / w)[..., None] if False else ((np.arange(Y0 - y0, Y1 - y0) / w)[:, None, None]); sk = np.array([1.12, .93, .78], 'f4'); w_ = sstep(yy, .60, .635); c = lerp(np.where(c > .34, c * sk, c * np.array([1.05, .98, .92], 'f4')).astype('f4'), (np.clip(c * 1.25 + .06, 0, 1) * np.array(tint, 'f4') * 1.45).astype('f4'), np.broadcast_to(w_[..., 0] if w_.ndim == 3 else w_, c.shape[:2]).astype('f4'))
        p[Y0:Y1, X0:X1] = lerp(p[Y0:Y1, X0:X1], c.astype('f4'), al)
    for i, (x, y, w, h, k) in enumerate(lst):
        bw = k[0] in 'gpv'; Yy = np.linspace(0, 1, h)[:, None]
        if k == 'g': bg = lum(pano('chinese_garden', 40, 6, 62, w, h)) * .62 + .20; p = np.repeat(bg[..., None], 3, 2)
        elif k in ('c1', 'c2'): p = pano('xiequ_yuan', -62 if k == 'c1' else 96, 4, 58, w, h)
        elif k == 'v': p = np.repeat((lum(pano('xiequ_yuan', -20, 2, 74, w, h)) * .8 + .12)[..., None], 3, 2)
        else: n = fbm(h, w, 3, 20 + i, 4); p = np.repeat((.50 + .05 * n + .16 * np.exp(-((np.linspace(-1, 1, w)[None] / .8) ** 2 + ((Yy - .5) / .5) ** 2)))[..., None], 3, 2) * (np.array([.74, .92, 1.02], 'f4') if k[0] == 'h' else 1)
        p = blur(p.astype('f4'), 1.2)
        if k == 'g':
            for j in range(7): paste(p, w * (.09 + .137 * j) + r.uniform(-4, 4), h * .36 + r.uniform(-7, 7), 112, 'mwmbmem'[j], 60 + j, r.uniform(.14, .42))
            for j in range(6): paste(p, w * (.15 + .14 * j) + r.uniform(-4, 4), h * .62 + r.uniform(-5, 5), 118, 'ewkemw'[j], 70 + j, r.uniform(.14, .5))
        elif k == 'g2': [paste(p, w * (.15 + .235 * j) + r.uniform(-4, 4), h * (.44 + .07 * (j % 2)), 150, 'mbwk'[j], 80 + j, [.18, .42, .3, .5][j]) for j in range(4)]
        elif k[0] == 'p': paste(p, w * .5, h * .46, w * 1.02, k[1], 90 + i, .17 if k[1] == 'm' else .13)
        elif k[0] == 'h': paste(p, w * .5, h * .44, w * 1.02, k[1], 95 + i, .34, (.44, .52, .66) if k[1] == 'w' else (.68, .40, .38))
        elif k == 'c1': [paste(p, w * (.30 + .20 * j), h * (.52 + .06 * (j % 2)), 150 - 26 * (j == 1), 'wkm'[j], 100 + j, .34, [(.70, .36, .34), (.78, .70, .44), (.40, .47, .62)][j]) for j in range(3)]
        elif k == 'c2': [paste(p, w * (.38 + .24 * j), h * .56, 118, 'mb'[j], 104 + j, .34, [(.40, .42, .46), (.82, .50, .58)][j]) for j in range(2)]
        p = p + .022 * rng(i).standard_normal((h, w, 1)); 
        if bw: q = lum(p)[..., None]; p = (np.clip((q - .5) * .98 + .55, 0, 1) * .74 + .19) * np.array([1.05, .985, .86], 'f4')
        else: g_ = lum(p)[..., None]; p = (g_ + (p - g_) * .62) * np.array([1.06, .96, .84], 'f4') * .76 + .18
        f = np.ones((h + 20, w + 20, 3), 'f4') * np.array([.93, .90, .82], 'f4'); f[10:-10, 10:-10] = p; ang = r.uniform(-2.2, 2.2); M = cv2.getRotationMatrix2D(((w + 20) / 2, (h + 20) / 2), ang, 1); M[:, 2] += (x, y); F = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR); m = cv2.warpAffine(np.ones((h + 20, w + 20), 'f4'), M, (W, H)); sh = cv2.warpAffine(np.ones((h + 20, w + 20), 'f4'), M + np.array([[0, 0, 5], [0, 0, 7]]), (W, H)); a *= (1 - .35 * blur(sh, 5) * (1 - m))[..., None]; a = lerp(a, F, m)
    save('photos.jpg', aged(a, 51, .16, -.4, .35), q=93)
def flower(name='flower', seed=2, bg=(.62, .10, .12), W=1024):
    """老花布：大红底牡丹。一朵花=几圈花瓣叠起来，四方连续"""
    H = W; a = np.ones((H, W, 3), 'f4') * np.array(bg, 'f4'); r = rng(seed)
    def blob(x, y, w, h, an, c, soft=1.5):
        for ox in (-W, 0, W):
            for oy in (-H, 0, H):
                if -260 < x + ox < W + 260 and -260 < y + oy < H + 260: cv2.ellipse(a, (int((x + ox) * 8), int((y + oy) * 8)), (int(w * 8), int(h * 8)), np.degrees(an), 0, 360, tuple(float(v) for v in c), -1, cv2.LINE_AA, 3)
    fl = [(230, 260, 150, 0), (740, 700, 160, 1), (760, 190, 100, 2), (250, 780, 110, 3)]
    for (x, y, s, k) in fl:
        for q in range(9): an = r.uniform(0, 6.28); d = s * r.uniform(1.0, 1.35); c = np.array([(.10, .30, .20), (.16, .38, .24), (.08, .22, .20)][q % 3]); blob(x + d * np.cos(an), y + d * np.sin(an), s * .40, s * .16, an + r.uniform(-.3, .3), c); blob(x + d * np.cos(an), y + d * np.sin(an), s * .36, s * .012, an, c * 1.7)
        pal = [((.86, .36, .46), (.96, .74, .78)), ((.95, .82, .80), (.90, .46, .52)), ((.88, .62, .20), (.98, .88, .56)), ((.93, .60, .66), (.99, .90, .90))][k]
        for ring, (dd, pw, n) in enumerate(((.74, .42, 9), (.52, .36, 8), (.30, .28, 6), (.12, .18, 4))):
            for q in range(n): an = q * 6.283 / n + r.uniform(-.2, .2) + ring * .4; t = ring / 3; c = np.array(pal[0]) * (1 - t) + np.array(pal[1]) * t; c = c * r.uniform(.88, 1.06); px, py = x + s * dd * np.cos(an), y + s * dd * np.sin(an); blob(px, py, s * pw, s * pw * .82, an, c * .80); blob(px + 4 * np.cos(an), py + 4 * np.sin(an), s * pw * .90, s * pw * .72, an, c); blob(px + s * .08 * np.cos(an), py + s * .08 * np.sin(an), s * pw * .55, s * pw * .40, an, np.clip(c * 1.10, 0, 1))
        for q in range(14): an = r.uniform(0, 6.28); d = s * r.uniform(0, .12); blob(x + d * np.cos(an), y + d * np.sin(an), 5, 5, 0, (.92, .76, .22))
    for _ in range(26): x, y = r.uniform(0, W, 2); s = r.uniform(12, 20); c = [(.95, .84, .82), (.92, .72, .26), (.88, .48, .54)][int(r.integers(3))]; [blob(x + s * np.cos(q * 1.257), y + s * np.sin(q * 1.257), s * .62, s * .46, q * 1.257, c) for q in range(5)]; blob(x, y, s * .3, s * .3, 0, (.80, .52, .14))
    a = blur(a, .9); g = lum(a)[..., None]; a = lerp(a, g * np.array([1.02, .98, .92], 'f4'), .30 * np.ones((H, W), 'f4')); a = a * .82 + .07; w = np.sin(np.arange(W) * 2.1)[None] * .02 + np.sin(np.arange(H) * 2.1)[:, None] * .02; a *= (1 + w)[..., None]; a *= (1 + .05 * fbm(H, W, 4, 77, 5))[..., None]; save(name + '.jpg', a, q=90)
def sack():
    """编织袋：白底蓝红字，柿湾牌大米（虚构）；左半正面、右半化肥袋改的"""
    W, H = 2048, 1024; im = Image.new('RGB', (W, H), (212, 208, 194)); d = ImageDraw.Draw(im); g = (28, 104, 66); rd = (180, 40, 34); b = (30, 66, 132); d.rectangle((60, 90, 964, 150), fill=g); d.text((512, 330), '柿湾香米', font=font('li', 200), fill=rd, anchor='mm', stroke_width=3); d.ellipse((362, 470, 662, 690), outline=g, width=12); [d.line((512, 670, 512 + 100 * np.sin(q), 670 - 150 * np.cos(q)), fill=(200, 150, 50), width=10) for q in (-.8, -.45, -.1, .25, .6, .9)]; d.text((512, 780), '净含量 25kg', font=font('hei', 72), fill=b, anchor='mm'); d.text((512, 880), '柿湾镇粮油加工厂', font=font('song', 54, 1), fill=b, anchor='mm'); d.rectangle((60, 940, 964, 965), fill=g)
    d.rectangle((1084, 60, 1988, 330), fill=b); d.text((1536, 195), '复合肥料', font=font('hei', 170), fill=(214, 210, 198), anchor='mm', stroke_width=3); d.text((1536, 450), '15 - 15 - 15', font=font('hei', 130), fill=rd, anchor='mm', stroke_width=2); d.text((1536, 600), '总养分 ≥45%', font=font('hei', 82), fill=b, anchor='mm'); d.text((1536, 740), '净重 50kg', font=font('hei', 90), fill=b, anchor='mm'); d.rectangle((1084, 860, 1988, 940), fill=rd); d.text((1536, 900), '柿湾县农资公司经销', font=font('hei', 52), fill=(214, 210, 198), anchor='mm')
    a = arr(im); Y, X = np.mgrid[0:H, 0:W].astype('f4'); wv = .5 + .5 * np.sign(np.sin(X * .52) * np.sin(Y * .52)) * .5; a *= (.93 + .10 * wv)[..., None]; n = fbm(H, W, 6, 4, 6, .6); a = lerp(a, a * np.array([.72, .64, .50], 'f4'), sstep(n, -.2, 2) * .7); a = lerp(a, np.ones_like(a) * np.array([.70, .68, .61], 'f4'), sstep(fbm(H, W, 50, 5, 4, .7), .9, 2.2) * .55); save('sack.jpg', a, q=90)
def clock():
    W = 512; im = Image.new('RGB', (W, W), (226, 216, 186)); d = ImageDraw.Draw(im); K = (36, 30, 28); c = W / 2; d.ellipse((10, 10, W - 10, W - 10), outline=(150, 118, 60), width=10); rom = ['XII', 'I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI']
    for i in range(60): a = np.radians(i * 6); r0, r1 = (214, 226) if i % 5 else (206, 228); d.line((c + r0 * np.sin(a), c - r0 * np.cos(a), c + r1 * np.sin(a), c - r1 * np.cos(a)), fill=K, width=2 if i % 5 else 5)
    for i, s in enumerate(rom): a = np.radians(i * 30); t = Image.new('L', (130, 130), 0); ImageDraw.Draw(t).text((65, 65), s, font=font('song', 54, 1), fill=255, anchor='mm', stroke_width=1); t = t.rotate(-i * 30, resample=Image.BICUBIC); im.paste(K, (int(c + 172 * np.sin(a)) - 65, int(c - 172 * np.cos(a)) - 65), t)
    d.text((c, c - 74), '柿湾钟厂', font=font('kai', 32), fill=K, anchor='mm'); save('clock.jpg', aged(arr(im), 91, .35, .5, .2), q=90)
def tin():
    """铁皮热水瓶花壳：大红渐变底、牡丹，竖着 u 一圈"""
    flower('tin', 9, (.56, .06, .07), 1024)
def fu():
    W = 512; im = Image.new('RGB', (W, W), (188, 34, 26)); d = ImageDraw.Draw(im); d.rectangle((26, 26, W - 26, W - 26), outline=(214, 160, 60), width=6); d.text((W / 2, W / 2 - 6), '福', font=font('li', 360), fill=(26, 20, 18), anchor='mm', stroke_width=3); a = aged(arr(im), 95, .15, .4, .4); a = lerp(a, a * .6 + np.array([.34, .20, .14], 'f4'), np.clip(.35 + .2 * fbm(W, W, 3, 96, 5), 0, 1)); save('fu.jpg', a, q=90)
if __name__ == '__main__':
  for f in (sys.argv[1:] or ['scroll', 'couplets', 'awards', 'calendar', 'daycal', 'photos', 'flower', 'sack', 'clock', 'tin', 'fu']): globals()[f]()
