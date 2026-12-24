"""桌面上的印刷品贴图：搪瓷缸、报纸、药盒、碗的青花边。全部自己画，人名地名厂名都是虚构的。"""
import sys; from paint import *
def shade(a, seed, am=.10, cells=3): return a * (1 + am * .5 * np.clip(fbm(a.shape[0], a.shape[1], cells, seed, 6, .6), -2, 2))[..., None]
def arr(im): return np.asarray(im.convert('RGB')).astype('f4') / 255
# ---------------------------------------------------------------- 搪瓷缸：u 绕一圈（中间=正面），v 从下到上
def mug():
    W, H = 2048, 1024; im = Image.new('RGB', (W, H), (228, 226, 214)); d = ImageDraw.Draw(im); red = (176, 40, 34); cx = W // 2
    f = font('kai', 330, 1 if False else 0); lay = Image.new('L', (W, H), 0); dl = ImageDraw.Draw(lay)
    dl.text((cx, 560), '奖', font=font('kai', 360), fill=255, anchor='mm', stroke_width=5)
    s = '先进生产者'; fs = font('li', 112)
    for i, c in enumerate(s):
        a = (i - 2) * 8.6; x = cx + 1000 * np.sin(np.radians(a)); y = 1212 - 1000 * np.cos(np.radians(a))
        t = Image.new('L', (180, 180), 0); ImageDraw.Draw(t).text((90, 90), c, font=fs, fill=255, anchor='mm', stroke_width=1); t = t.rotate(-a, resample=Image.BICUBIC); lay.paste(255, (int(x) - 90, int(y) - 90), t)
    dl.text((cx, 822), '柿湾公社', font=font('song', 84, 1), fill=255, anchor='mm', stroke_width=1); dl.text((cx, 905), '一九七九年', font=font('song', 58, 1), fill=255, anchor='mm')
    L = np.asarray(lay).astype('f4') / 255; n = fbm(H, W, 10, 3, 6, .65); L = blur(L, 1.1) * np.clip(.93 + .10 * n, .45, 1); L *= 1 - .75 * sstep(fbm(H, W, 90, 4, 4, .6), 1.5, 2.3)
    base = np.ones((H, W, 3), 'f4') * np.array([.890, .876, .815], 'f4'); base = lerp(base, base * np.array([.90, .82, .64], 'f4'), sstep(fbm(H, W, 5, 5, 6, .6), .1, 2.2) * .7)
    a = lerp(base, np.array([.62, .115, .095], 'f4') * np.ones_like(base), L * .93)
    Y, X = np.mgrid[0:H, 0:W].astype('f4'); v = 1 - Y / H; u = X / W
    # 蓝口沿、蓝底边（v>0.955 / v<0.03 由 v 映射决定）
    rim = sstep(v + .0012 * vnoise(H, W, 4, 60, 6), .941, .946); a = lerp(a, np.array([.075, .125, .295], 'f4') * np.ones_like(a), rim)
    # 掉瓷：口沿、底边、把手旁几处磕掉，露黑铁带锈边
    r = rng(12); D = np.full((H, W), 9., 'f4')
    spots = [(.41, .960, .020), (.445, .972, .010), (.63, .955, .024), (.15, .965, .030), (.86, .955, .020), (.565, .975, .008), (.30, .97, .012), (.36, .030, .020), (.52, .012, .034), (.585, .030, .012), (.68, .020, .028), (.21, .020, .034), (.93, .022, .030), (.06, .015, .024), (.80, .030, .014)]
    for (cu, cv, q) in spots:
        dx = (np.abs(u - cu)); dx = np.minimum(dx, 1 - dx) * 2.05; D = np.minimum(D, np.hypot(dx, (v - cv)) / q)
    D += .30 * fbm(H, W, 60, 7, 5, .6); chip = sstep(-D, -1.0, -.9); halo = sstep(-D, -1.75, -1.0) * (1 - chip); grey = sstep(-D, -1.28, -1.12) * (1 - chip)
    a = lerp(a, a * np.array([.80, .58, .38], 'f4'), halo * .75); a = lerp(a, np.array([.40, .42, .47], 'f4') * np.ones_like(a), grey * .8); iron = np.array([.085, .068, .06], 'f4') * np.ones_like(a); iron = lerp(iron, np.array([.26, .125, .06], 'f4') * np.ones_like(a), sstep(fbm(H, W, 40, 8, 5), .1, 1.6) * .8); a = lerp(a, iron, chip)
    # 茶水流下来的印子、磨花
    for (cu, L0, w) in [(.47, .55, .006), (.60, .35, .004), (.345, .7, .008), (.78, .5, .007)]:
        m = np.exp(-((u - cu - .003 * vnoise(H, W, 7, 1, 90)) / w) ** 2) * sstep(v, 1 - L0, 1 - L0 * .5) * (1 - rim); a = lerp(a, a * np.array([.78, .64, .44], 'f4'), m * .5)
    seg = [(r.uniform(0, W), r.uniform(0, H), 0, 0, 1, r.uniform(.2, .8)) for _ in range(260)]; seg = [(x, y, x + r.normal(0, 26), y + r.normal(0, 10), w, q) for x, y, _, _, w, q in seg]; s1 = strokes(H, W, seg); a = lerp(a, a * .72, s1 * .35)
    foot = sstep(.14 - v + .03 * n * .3, 0, .14); a = lerp(a, a * np.array([.74, .66, .54], 'f4'), foot * .5)
    ro = .115 + .05 * np.clip(n, -1, 2) + .55 * chip + .15 * grey + .06 * s1 + .05 * foot; h = -chip * .9 - grey * .35 + .02 * fbm(H, W, 30, 9, 3)
    save('mug_col.jpg', a, q=94); save('mug_rh.png', np.dstack([np.clip(ro, 0, 1), np.clip(.5 + h * .5, 0, 1), chip])[..., :3])
# ---------------------------------------------------------------- 报纸（对折的半张露在上面）
TXT_RAW = '''国庆假期第三天，柿湾镇南门口的小集市比平时热闹了一倍。早上六点不到，卖菱角的老陈就把两只竹筐挑到了桥头，等到太阳照进弄堂，筐底已经见了底。他说今年雨水匀，菱角壮，城里回来的孩子爱吃，一买就是三五斤。
镇上的公交车从二十分钟一班加密到十二分钟一班，司机小周笑着说，车上的行李箱轮子声就没有停过。车站旁边临时搭了两顶蓝棚子，志愿者烧了热水，给等车的老人歇脚。
记者在后塘村看到，家家门口晒着辣椒和萝卜干，新修的水泥路一直通到晒谷场。村里的老会计翻开账本说，今年晚稻长势不错，再有半个月就能开镰，收割机已经排好了日子，先东畈后西畈。
市气象台预计，未来三天以晴到多云为主，早晚温差较大，最低气温十四度，最高二十五度。提醒回乡的朋友早晚添件外套，清早有薄雾，开车慢一点。
柿子红了。沿溪的十几棵老柿树挂满了果，树龄最长的一棵据说有一百二十年。村里商量好，低处的留给孩子摘，高处的留给鸟吃，谁家也不许拿竹竿乱打。
老年活动室重新刷了墙，添了四张棋桌和一台血压计。每周二、周五上午，镇卫生院的医生会过来坐诊，量血压、配常用药都不用再往镇上跑。
小学的操场放了假也没有锁门，打球的、放风筝的、学骑车的，各占一角。体育老师说，门开着，孩子就不用到公路边去玩。
供电所的师傅们把老街的线路检查了一遍，换下来的旧瓷瓶堆了半车。带队的师傅说，过节用电多，宁可多跑一趟，也不能让哪一家黑着灯吃团圆饭。
图书室新到的六百册书上架了，借得最勤的是菜谱和孩子的连环画。管理员说，书卷了角不要紧，看的人多才会卷角。
渡口的老木船退休以后，被搬到了文化礼堂门口，船舱里种上了太阳花。撑了四十年船的阿根伯每天都要来浇一遍水。
'''
TXT = TXT_RAW.replace('\n', '')
PARA = [q for q in TXT_RAW.split('\n') if q]
def at(key): j = next(k for k, q in enumerate(PARA) if q.startswith(key)); return sum(len(q) for q in PARA[:j])
def flow(d, x, y, w, h, fs, fnt, lead, start, col=(52, 50, 48), indent=True):
    """竖直方向往下排横排字"""
    f = font(*fnt[:1], fs, fnt[1]) if isinstance(fnt, tuple) else font(fnt, fs); cw = fs * 1.03; n = int(w // cw); i = start; yy = y; r = rng(start); left = 10 ** 6; line = 2 if indent else 0; brk = {sum(len(q) for q in PARA[:j + 1]) for j in range(len(PARA))}
    while yy + fs < y + h:
        k = n - line; s = ''
        while len(s) < k: s += TXT[i % len(TXT)]; i += 1
        if TXT[i % len(TXT)] in '，。、；：！？）》”': s += TXT[i % len(TXT)]; i += 1
        i0 = i - len(s); cut = [b - i0 for b in brk if 0 < b - i0 <= len(s)] + [b + len(TXT) - i0 for b in brk if 0 < b + len(TXT) - i0 <= len(s)]; nl = 0
        if cut: s = s[:cut[0]]; i = i0 + cut[0]; nl = 2
        d.text((x + line * cw, yy), s, font=f, fill=col); line = nl; yy += lead
    return i
def photo(w, h, seed):
    """新闻照片：晒谷的田（Poly Haven 全景裁切）/ 老街的楼（自己渲的院墙外），压成黑白网点"""
    import prints2 as p2
    if seed == 5: a = lum(p2.pano('ludwikowice_farmland', 150, 2, 52, w, h))
    else: q = cv2.imread('src/own/f00845.jpg')[0:470, 90:1010, ::-1].astype('f4') / 255; a = lum(cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA))
    lo, hi = np.percentile(a, (2, 98)); a = np.clip((a - lo) / (hi - lo), 0, 1) * .80 + .10; Y, X = np.mgrid[0:h, 0:w].astype('f4'); u, v = (X + Y) * .7071, (X - Y) * .7071; s = .5 + .25 * (np.cos(u * 2 * np.pi / 4.6) + np.cos(v * 2 * np.pi / 4.6)); dot = sstep(a - s, -.22, .22); return np.clip(a * .42 + dot * .50 + .05, .10, .93)
def news():
    W, H = 2048, 1448; im = Image.new('RGB', (W, H), (214, 207, 189)); d = ImageDraw.Draw(im); K = (44, 42, 41); rd = (150, 38, 32)
    # 左半版：二版；右半版：报头
    def rule(x0, y0, x1, y1, w=2): d.line((x0, y0, x1, y1), fill=(70, 68, 66), width=w)
    X0 = 1066; d.rectangle((X0, 44, X0 + 470, 190), fill=rd); d.text((X0 + 235, 117), '柿湾晚报', font=font('xing', 112), fill=(222, 214, 196), anchor='mm')
    d.text((X0 + 500, 54), '二〇二六年十月三日  星期六', font=font('song', 30, 1), fill=K); d.text((X0 + 500, 96), '农历丙午年八月廿三', font=font('song', 28, 1), fill=K); d.text((X0 + 500, 138), '今日八版  第6218期', font=font('song', 28, 1), fill=K); d.text((W - 50, 158), '晴到多云 14–25℃', font=font('hei', 22), fill=K, anchor='rm'); rule(X0, 204, W - 48, 204, 4)
    d.text((X0, 224), '假日返乡客流创新高', font=font('hei', 100), fill=K, stroke_width=1); d.text((X0 + 4, 346), '镇上公交加密到十二分钟一班  南门集市天不亮就开张', font=font('song', 36, 1), fill=K); rule(X0, 402, W - 48, 402)
    p = photo(560, 380, 5); im.paste(Image.fromarray((np.dstack([p, p * .985, p * .95]) * 225).astype('u1')), (X0, 420)); d.text((X0, 806), '图：后塘村的晒谷场，晚稻再有半个月开镰。', font=font('kai', 24), fill=K)
    i = 0; cw = 288
    i = flow(d, X0 + 584, 422, 326, 380, 23, ('song', 1), 33, at('国庆假期')); 
    for k in range(3): i = flow(d, X0 + k * 312, 858, 280, 250, 23, ('song', 1), 33, i)
    rule(X0, 1122, W - 48, 1122, 3); d.text((X0, 1136), '柿子红了，低处的留给孩子', font=font('song', 54, 1), fill=K, stroke_width=1)
    i = at('柿子红了')
    for k in range(3): i = flow(d, X0 + k * 312, 1212, 280, 200, 23, ('song', 1), 33, i)
    X1 = 44; d.text((X1, 40), '2', font=font('hei', 60), fill=K); d.text((X1 + 60, 54), '本地  ·  民生', font=font('hei', 34), fill=rd); d.text((X1 + 600, 60), '2026.10.3  星期六', font=font('song', 26, 1), fill=K); rule(X1, 112, 1000, 112, 4)
    d.text((X1, 126), '老街线路赶在节前换新', font=font('song', 78, 1), fill=K, stroke_width=2)
    i = at('供电所的师傅')
    for k in range(3): i = flow(d, X1 + k * 322, 232, 288, 330, 23, ('song', 1), 33, i)
    p = photo(630, 350, 8); im.paste(Image.fromarray((np.dstack([p, p * .985, p * .95]) * 225).astype('u1')), (X1 + 322, 580)); i = flow(d, X1, 580, 288, 390, 23, ('song', 1), 33, i); rule(X1, 988, 1000, 988, 3)
    d.text((X1, 1002), '老人看病不用再跑镇上', font=font('hei', 56), fill=K)
    i = at('老年活动室')
    for k in range(2): i = flow(d, X1 + k * 322, 1082, 288, 330, 23, ('song', 1), 33, i)
    d.rectangle((X1 + 650, 1006, 1000, 1412), outline=(60, 58, 56), width=4); d.text((X1 + 825, 1060), '便民信息', font=font('hei', 46), fill=rd, anchor='mm'); [d.text((X1 + 676, 1112 + k_ * 48), s_, font=font('hei', 26), fill=K) for k_, s_ in enumerate(('卫生院 周二周五坐诊', '公交末班 晚八点半', '停电 五日上午八至十点', '农技站 晚稻病虫预报', '图书室 假日照常开放', '修锁配钥匙 南门桥头'))]
    a = arr(im); n = fbm(H, W, 200, 1, 3, .7); a = lerp(a, a * .97 + .03, .5 * np.ones((H, W), 'f4')); a *= (1 + .018 * n)[..., None]; a *= (1 + .05 * fbm(H, W, 3, 2, 5))[..., None]
    back = blur(1 - lum(a[:, ::-1]) / .82, 1.6); a *= (1 - .10 * np.clip(back, 0, 1))[..., None]                       # 背面透过来的字
    Y, X = np.mgrid[0:H, 0:W].astype('f4'); ed = np.minimum(np.minimum(X, W - X), np.minimum(Y, H - Y)); a = lerp(a, a * np.array([.90, .82, .66], 'f4'), np.exp(-ed / 60) * .8)
    for (cx, w) in ((W / 2, 2.2),): f = np.exp(-((X - cx) / w) ** 2); a *= (1 - .22 * f)[..., None]
    f = np.exp(-((Y - H * .5) / 2.) ** 2); a *= (1 - .16 * f)[..., None]
    d2 = np.hypot((X - 1560) / 1., (Y - 760)); e = np.exp(-((d2 - 118 - 3 * fbm(H, W, 12, 6, 3)) / 5) ** 2) * sstep(fbm(H, W, 4, 7, 3), -1., .3); a = lerp(a, a * np.array([.74, .58, .38], 'f4'), e * .7 + .16 * (d2 < 116))                       # 杯底茶渍
    save('news.jpg', a, q=93)
# ---------------------------------------------------------------- 药盒（一张 2048×1024 的图集，9 块）
def boxes():
    W, H = 2048, 1024; im = Image.new('RGB', (W, H), (232, 232, 226)); d = ImageDraw.Draw(im); K = (50, 52, 58)
    def pane(x, y, w, h, c0, c1, name, sub, big, kind=0, tcol=(255, 255, 255)):
        d.rectangle((x, y, x + w, y + h), fill=(236, 236, 230))
        if kind == 0: d.rectangle((x, y, x + w, y + int(h * .56)), fill=c0); d.rectangle((x, y + int(h * .56), x + w, y + int(h * .62)), fill=c1); ty = y + int(h * .29)
        elif kind == 1: d.polygon([(x, y), (x + int(w * .62), y), (x + int(w * .40), y + h), (x, y + h)], fill=c0); d.polygon([(x + int(w * .62), y), (x + int(w * .67), y), (x + int(w * .45), y + h), (x + int(w * .40), y + h)], fill=c1); ty = y + int(h * .32)
        else: d.rectangle((x, y, x + w, y + int(h * .16)), fill=c0); d.rectangle((x, y + int(h * .9), x + w, y + h), fill=c0); ty = y + int(h * .40); tcol = c0
        d.text((x + int(w * .06), ty), name, font=font('hei', big), fill=tcol, anchor='lm', stroke_width=1); d.text((x + int(w * .06), y + int(h * .74)), sub, font=font('hei', int(big * .34)), fill=K, anchor='lm'); d.text((x + int(w * .94), y + int(h * .74)), '24片/盒', font=font('hei', int(big * .30)), fill=K, anchor='rm'); d.text((x + int(w * .06), y + int(h * .88)), '柿湾制药厂', font=font('song', int(big * .30), 1), fill=K, anchor='lm'); d.ellipse((x + w * .87, y + h * .07, x + w * .87 + big * .5, y + h * .07 + big * .5), outline=(240, 240, 236), width=3)
    pane(0, 0, 1000, 460, (28, 92, 142), (214, 168, 60), '感冒清片', '清热解毒  口服', 128); pane(1024, 0, 1024, 460, (150, 38, 40), (226, 190, 96), '钙加锌咀嚼片', '每日一次  每次一片', 104, 1); pane(0, 480, 760, 360, (34, 118, 82), (190, 206, 92), '降压片', '遵医嘱  饭后服用', 112, 2); pane(784, 480, 760, 360, (196, 104, 30), (240, 214, 150), '胃舒宁', '每日三次  每次两片', 112, 0)
    d.rectangle((1568, 480, 2048, 840), fill=(228, 230, 226)); d.rectangle((1568, 480, 2048, 560), fill=(36, 70, 128)); d.text((1808, 520), '维生素 B 片', font=font('hei', 54), fill=(240, 240, 236), anchor='mm'); flow(d, 1590, 580, 440, 240, 26, ('hei', 0), 36, 77, K)
    for i, (x, w, c) in enumerate(((0, 480, (28, 92, 142)), (500, 480, (150, 38, 40)), (1000, 480, (34, 118, 82)), (1500, 540, (196, 104, 30)))):
        d.rectangle((x, 860, x + w, 1024), fill=(232, 232, 226)); d.rectangle((x, 860, x + 12, 1024), fill=c)
        for k in range(26): 
            if (k * 7 + i) % 3: d.rectangle((x + w - 150 + k * 5, 890, x + w - 150 + k * 5 + (2 if k % 4 else 3), 960), fill=(30, 30, 30))
        flow(d, x + 30, 880, w - 210, 130, 20, ('hei', 0), 26, 99 + i * 31, K)
    a = arr(im); a = a * .90 + .02; a = shade(a, 21, .06); s = strokes(H, W, [(x, y, x + rng(k).normal(0, 60), y + rng(k + 1).normal(0, 60), 1, .6) for k, (x, y) in enumerate(rng(4).uniform(0, 1, (120, 2)) * [W, H])]); a = lerp(a, np.ones_like(a) * .86, s * .4); save('boxes.jpg', a, q=92)
# ---------------------------------------------------------------- 青花碗边：u 绕圈平铺，v 0–1 从底到沿
def bowl():
    W, H = 2048, 512; im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im); r = rng(3)
    for y, w in ((24, 9), (46, 4), (330, 5), (470, 7)): 
        pts = [(x, y + 2.5 * np.sin(x * .011 + y) + r.normal(0, .5)) for x in range(-10, W + 20, 20)]; d.line(pts, fill=230, width=w)
    n = 14
    for k in range(n):
        x0 = (k + .5) * W / n + r.normal(0, 5); y0 = 190 + r.normal(0, 6)
        for q in range(6): a = q * np.pi / 3 + r.normal(0, .12); ex, ey = x0 + 40 * np.cos(a), y0 + 40 * np.sin(a); d.ellipse((ex - 19, ey - 15, ex + 19, ey + 15), fill=int(r.uniform(120, 215)))
        d.ellipse((x0 - 12, y0 - 12, x0 + 12, y0 + 12), fill=250); x1 = x0 + W / n / 2
        d.line([(x0 + 52, y0 + 14), ((x0 + x1) / 2, y0 + 44), (x1, y0 - 10), (x1 + 24, y0 - 52)], fill=200, width=7, joint='curve')
        for (lx, ly, a) in ((x1 - 22, y0 + 34, .5), (x1 + 8, y0 - 46, -.7), (x1 + 26, y0 + 8, .1)):
            p = [(lx + 26 * np.cos(t) * np.cos(a) - 9 * np.sin(t) * np.sin(a), ly + 26 * np.cos(t) * np.sin(a) + 9 * np.sin(t) * np.cos(a)) for t in np.linspace(0, 6.28, 16)]; d.polygon(p, fill=int(r.uniform(140, 225)))
    L = blur(np.asarray(im).astype('f4') / 255, 2.) * np.clip(.86 + .16 * fbm(H, W, 40, 5, 4), .4, 1.1); a = lerp(np.ones((H, W, 3), 'f4') * np.array([.86, .87, .86], 'f4'), np.array([.13, .20, .42], 'f4') * np.ones((H, W, 3), 'f4'), np.clip(L * .92, 0, 1)); save('bowl.jpg', a, q=92)
# ---------------------------------------------------------------- 缸子把手：u 沿把手（0 上接口 … 1 下接口），v 绕扁条一圈；掉瓷只在上拐角、下拐角的外棱和接口
def handle():
    W, H = 1024, 256; Y, X = np.mgrid[0:H, 0:W].astype('f4'); u, v = X / W, Y / H; a = np.ones((H, W, 3), 'f4') * np.array([.885, .868, .800], 'f4'); a = lerp(a, a * np.array([.92, .85, .70], 'f4'), sstep(fbm(H, W, 4, 5, 5, .6), .2, 2.2) * .6); D = np.full((H, W), 9., 'f4')
    for (cu, cv, ru, rv) in ((.285, .085, .052, .085), (.262, .425, .024, .055), (.335, .09, .016, .04), (.725, .425, .062, .080), (.690, .09, .026, .050), (.760, .08, .012, .03), (.012, .25, .015, .26), (.988, .25, .018, .26)): dv = np.abs(v - cv); dv = np.minimum(dv, 1 - dv); D = np.minimum(D, np.hypot((u - cu) / ru, dv / rv))
    D += .24 * fbm(H, W, 26, 7, 5, .6) + .08 * fbm(H, W, 110, 8, 3); chip = sstep(-D, -1.0, -.93); grey = sstep(-D, -1.22, -1.10) * (1 - chip); halo = sstep(-D, -1.9, -1.1) * (1 - chip); a = lerp(a, a * np.array([.86, .68, .46], 'f4'), halo * .55); a = lerp(a, np.array([.33, .36, .43], 'f4') * np.ones_like(a), grey * .85)
    iron = np.array([.080, .066, .060], 'f4') * np.ones_like(a); iron = lerp(iron, np.array([.30, .145, .070], 'f4') * np.ones_like(a), np.clip(sstep(fbm(H, W, 16, 9, 5), 0, 1.4) * .7 + sstep(D, .62, .98) * .6, 0, 1)); a = lerp(a, iron, chip); n = fbm(H, W, 12, 3, 5); ro = .125 + .03 * np.clip(n, -1, 2) + .55 * chip + .12 * grey; h = -chip * .9 - grey * .35
    save('mughandle_col.jpg', a, q=94); save('mughandle_rh.png', np.dstack([np.clip(ro, 0, 1), np.clip(.5 + h * .5, 0, 1), chip])[..., :3])
# ---------------------------------------------------------------- 遥控器正面（俯视平铺，8 像素=1 毫米；按键坐标和 mod_hall.REMOTE 一致）
KEYS = [(-74, -15, 8.4, 8.4, 4.2, 'r', ''), (-74, 15, 8., 8., 4., 'g', '静音')] + [(-57 + 10.4 * (i // 3), -13 + 13 * (i % 3), 8.8, 5.8, 1.6, 'k', '123456789'[i] if i < 9 else ('-/--', '0', '回看')[i - 9]) for i in range(12)] + [(-11, -15, 19, 8., 3.2, 'k', '音量'), (-11, 15, 19, 8., 3.2, 'k', '频道'), (-14, 0, 6.5, 6.5, 3.2, 'g', '菜单'), (13, 0, 10, 10, 5., 'g', '确认'), (13, -14.5, 6, 12, 2.6, 'k', ''), (13, 14.5, 6, 12, 2.6, 'k', ''), (1.5, 0, 6, 11, 2.6, 'k', ''), (24.5, 0, 6, 11, 2.6, 'k', '')] + [(39 + 9.6 * (i // 3), -13 + 13 * (i % 3), 7.6, 4.8, 1.5, 'gkbkwk'[(i * 5) % 6], ('画面', '声音', '睡眠', '制式', '游戏', '日历', '时间', '亮度', '屏显', '信源', '智能', '退出')[i]) for i in range(12)]
def remote():
    W, H = 1408, 384; P = 8; im = Image.new('RGB', (W, H), (38, 38, 41)); d = ImageDraw.Draw(im); C_ = dict(k=(58, 58, 62), g=(118, 118, 114), r=(158, 30, 26), b=(38, 70, 124), w=(170, 168, 158))
    for (x, y, w, h, r_, c, s) in KEYS:
        X, Y = W / 2 + x * P, H / 2 - y * P; d.rounded_rectangle((X - w * P / 2, Y - h * P / 2, X + w * P / 2, Y + h * P / 2), radius=r_ * P, fill=C_[c])
        if s in '0123456789' and s: t = Image.new('L', (60, 60), 0); ImageDraw.Draw(t).text((30, 30), s, font=font('hei', 38), fill=255, anchor='mm'); t = t.rotate(90); im.paste((214, 214, 208), (int(X) - 30, int(Y) - 30), t)
        elif s: t = Image.new('L', (90, 90), 0); ImageDraw.Draw(t).text((45, 45), s, font=font('hei', 19), fill=230, anchor='mm'); t = t.rotate(90); im.paste((196, 196, 190), (int(X + (w * P / 2 + 11)) - 45, int(Y) - 45), t)
    a = arr(im); n = fbm(H, W, 9, 5, 6, .65); a = lerp(a, a * .7 + .10, sstep(n, .3, 2) * .5); cx = np.zeros((H, W), 'f4')
    save('remote.jpg', a, q=93)
for f in (sys.argv[1:] or ['mug', 'handle', 'news', 'boxes', 'bowl', 'remote']): globals()[f]()
