"""老电脑、键盘、屏幕的贴图：old（发黄旧塑料底纹，近白，拿去染色）、kb_old / kb_blk（整盘键盘俯视图，含字）、scr_*（默认屏幕画面，虚构）"""
import sys, pathlib; _S = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_S), str(_S / 'props'), str(_S / 'props/work')]
from common import *; import keylay as KL
want = sys.argv[1:] or ['old', 'kb_old', 'kb_blk', 'scr']
def F(n, px): return ImageFont.truetype(FONT[n], max(5, int(px)))
def aged(t):
    """老 ABS：整片均匀发黄（几乎没有花纹），细颗粒，少量划痕和黑点"""
    g = t.noise(1500, 1, .3); t.hei += (g - .5) * .028 + (t.noise(500, 2) - .5) * .012; t.mix(t.noise(1.6, 2, .35), (1., .982, .935), .6, mul=True); t.mix(C((t.noise(14, 4, .5) - .5) * 2) ** 1.5, None, .5, rough=.40); t.mix(t.noise(180, 3, .5), (.975, .965, .95), .5, rough=.55, mul=True)
if 'old' in want:
    t = Tex(.5, .5, 4096, (.965, .955, .930), .50, 11); aged(t); scratches(t, 60, (.004, .035), amt=.12, rough=.6, hei=-.01); scratches(t, 60, (.003, .02), True, .20, rough=.6, hei=-.012); specks(t, 600, (.0001, .0003), (.45, .38, .28), .4); t.save('props/tex/old')
    # CRT 前框：.372×.352，脏在四边、开口的角、电源键附近
    w, h = .372, .352; t = Tex(w, h, 1536 / w, (.965, .955, .930), .50, 12); aged(t); fine = .6 + .5 * t.noise(150, 4, .55); big = .4 + .8 * t.noise(18, 3, .5); X_, Y_ = t.X - w / 2, t.Y - (h / 2 + .006); ox, oy = np.abs(X_) - .157, np.abs(Y_) - .141; d = np.maximum(ox, oy); eo = np.minimum.reduce([t.X, w - t.X, t.Y, h - t.Y]); DIRT = (.52, .43, .31)
    t.mix(np.exp(-np.abs(d) / .0022) * fine * big, DIRT, .32, rough=.66, mul=True); cr = np.exp(-(np.hypot(np.minimum(ox, 0) * (ox < 0), np.minimum(oy, 0) * (oy < 0)) / .016)) * np.exp(-np.abs(d) / .006); t.mix(cr * fine, DIRT, .34, rough=.7, mul=True); t.mix(C(-d / .004), (.80, .74, .64), .35, mul=True)      # 开口一圈的灰，四个角最厚
    t.mix(np.exp(-eo / .0035) * fine * big, DIRT, .34, rough=.62, mul=True); t.mix(np.exp(-t.Y / .010) * fine, (.70, .61, .47), .35, mul=True); t.mix(np.exp(-(np.hypot((t.X - .29) / .035, (t.Y - .006) / .018)) ** 2) * fine, (.62, .52, .40), .45, rough=.38, mul=True)
    scratches(t, 26, (.004, .03), amt=.14, rough=.6, hei=-.01); scratches(t, 24, (.003, .016), True, .25, rough=.6, hei=-.012); specks(t, 260, (.0001, .0003), (.42, .35, .26), .45); t.tape(.055, .318, .034, .016, .04, .30); t.save('props/tex/crt_front')
def kb(name, w, h, dy, base, alnum, mod, ink, seed, old):
    t = Tex(w, h, 2048 / w, base, .5, seed); g = t.noise(1400, 1, .3); t.hei += (g - .5) * .02; r = np.random.default_rng(seed); U = KL.U; kw, kh = KL.W * U, KL.H * U; cx = lambda x: x + w / 2 - kw / 2; cy = lambda y: y + h / 2 - kh / 2 - dy; S = 3; lay = Image.new('L', (t.W * S, t.H * S), 0); d = ImageDraw.Draw(lay); hot = set('WASD EATIONSR') | {'Enter', 'Back', 'Shift', 'Ctrl', '←', '↓', '→', '↑'}
    if old: t.mix(t.noise(5, 2, .4), (1., .95, .82), .5, mul=True)
    for (x, y, kww, khh, row, a, b) in KL.layout():
        x0, y0, x1, y1 = cx(x * U), cy(y * U), cx((x + kww) * U), cy((y + khh) * U); al = (len(b) == 1 and row < 5 and x < 15) or b == '' or x > 18.4 or row == 5 and b[:1] == 'F'; col = np.array(alnum if al else mod) * (1 + r.normal(0, .012)) * (1 + r.normal(0, .004, 3)); X0, Y1 = t.px(x0, y0); X1, Y0 = t.px(x1, y1); q = np.s_[int(max(0, Y0)):int(Y1), int(max(0, X0)):int(X1)]; t.base[q] = col; u = (t.X[q] - x0) / (x1 - x0); v = (t.Y[q] - y0) / (y1 - y0); e = np.minimum.reduce([u * kww, (1 - u) * kww, v * khh, (1 - v) * khh])
        t.base[q] *= (1 - (.42 if old else .2) * np.exp(-e / .075))[..., None]; hotk = 1. if b in hot or b == '' else .35; rad = np.exp(-(((u - .5) * min(kww, 2.2)) ** 2 + (v - .5) ** 2) / .10); t.rough[q] = t.rough[q] * (1 - rad * hotk * .62) + .20 * rad * hotk * .62
        px = t.ppm * S; tx = X0 * S + U * (.262 if old else .222) * px; top = Y0 * S + U * (.225 if old else .195) * px; txt = lambda s, X_, Y_, sz: d.text((X_, Y_), s, fill=int(255 * r.uniform(.75, 1) * (.55 if b in 'WASDE' and old else 1)), font=F('en' if s.isascii() else 'hei', sz * px))
        if a: txt(a, tx, top, .0030 if len(a) == 1 else .0017); txt(b, tx, top + .0040 * px, .0032 if len(b) == 1 else .0017)
        elif len(b) == 1 and b.isalpha(): txt(b, tx, top, .0044 if old else .0040)
        elif len(b) == 1: txt(b, tx, top, .0042)
        elif b: txt({'Back': '← Backspace', 'Tab': 'Tab', 'Caps': 'Caps Lock', 'PrtSc': 'Print\nScreen', 'ScrLk': 'Scroll\nLock', 'Pause': 'Pause\nBreak', 'Num': 'Num\nLock', 'Ins': 'Insert', 'Del': 'Delete', 'PgUp': 'Page\nUp', 'PgDn': 'Page\nDown', 'Win': '⊞'if 0 else 'Start'}.get(b, b), tx, top + .0004 * px, .0020 if len(b) > 3 or b in ('Ins', 'Del') else .0024)
    for i, s in enumerate(('Num Lock', 'Caps Lock', 'Scroll Lock')): X_, Y_ = t.px(w / 2 + kw / 2 - (.068 if old else .066) + i * .021, h - (.0095 if old else .0052)); old and d.text((X_ * S, Y_ * S), s, fill=200, font=F('en', .0017 * t.ppm * S))
    m = np.asarray(lay.resize((t.W, t.H), Image.LANCZOS), 'f4') / 255; wear = C(t.noise(260, 4, .6) * 2.2 - .15) if old else C(t.noise(260, 4, .6) * 2.6 + .1); t.mix(m * wear, ink, .9, rough=.45)
    t.mix(grime(t, 22, .42), (.74, .66, .55) if old else (1.9, 1.85, 1.75), .38, rough=.62, mul=True); specks(t, 500 if old else 900, (.00008, .0003), (.36, .29, .2) if old else (.42, .40, .37), .5); hairs(t, 14 if old else 26, (.003, .010), (.40, .33, .27) if old else (.55, .53, .5), .5); t.save('props/tex/' + name)
if 'kb_old' in want: kb('kb_old', .468, .178, .006, (.735, .668, .530), (.775, .722, .600), (.640, .600, .512), (.17, .15, .14), 21, True)
if 'kb_blk' in want: kb('kb_blk', KL.W * KL.U + .016, KL.H * KL.U + .022, 0., (.135, .135, .140), (.140, .140, .146), (.140, .140, .146), (.74, .74, .73), 22, False)
if 'scr' in want:      # 关着的屏幕：.34×.27，擦过的弧印、灰、两三个指印
    t = Tex(.34, .27, 1024 / .34, (.235, .245, .240), .26, 31); m = np.zeros((t.H, t.W), 'f4')
    for _ in range(26):
        cx_, cy_, r_ = t.rng.uniform(-.1, .44), t.rng.uniform(-.15, .1), t.rng.uniform(.12, .32); a0 = t.rng.uniform(.5, 1.6); A_ = np.linspace(a0, a0 + t.rng.uniform(.3, .9), 24); m = np.maximum(m, t._line([(cx_ + r_ * np.cos(a), cy_ + r_ * np.sin(a)) for a in A_], t.rng.uniform(8, 34), t.rng.uniform(.2, .7)))
    t.mix(cv2.GaussianBlur(m, (0, 0), 7) * t.noise(30, 3), None, .55, rough=.38); [fingerprint(t, x, y, .0075, a, .35, .42) for x, y, a in ((.292, .035, .4), (.301, .058, .9), (.06, .22, 2.2))]
    eo = np.minimum.reduce([t.X, t.w - t.X, t.Y, t.h - t.Y]); t.mix(np.exp(-eo / .003) * t.noise(200, 3), (.56, .52, .46), .5, rough=.7); t.mix(np.exp(-t.Y / .012) * t.noise(150, 4) * .7, (.56, .52, .46), .3, rough=.6); specks(t, 900, (.0001, .00028), (.66, .63, .58), .7, 0); t.base = C(t.base); t.save('props/tex/scr')
if 'scr' in want:      # 默认画面：老系统桌面（虚构）、宽屏桌面
    for nm, W, H, bg in (('scr_crt', 1024, 768, (.03, .42, .44)), ('scr_lcd', 1280, 776, (.10, .20, .34))):
        im = Image.new('RGB', (W, H), tuple(int(c * 255) for c in bg)); d = ImageDraw.Draw(im); r = np.random.default_rng(4); o = nm == 'scr_crt'
        for i in range(7): y = 24 + i * 92; d.rectangle([30, y, 70, y + 38], fill=tuple(r.integers(120, 240, 3)), outline=(30, 30, 30)); d.text((22, y + 44), ('我的文件', '画图', '回收', '扫雷', '照片', '作业', '音乐')[i], fill=(255, 255, 255), font=F('hei', 16))
        x0, y0, x1, y1 = W * .24, H * .12, W * .86, H * .78; d.rectangle([x0, y0, x1, y1], fill=(212, 208, 200) if o else (240, 241, 243), outline=(40, 40, 40)); d.rectangle([x0 + 3, y0 + 3, x1 - 3, y0 + 30], fill=(16, 42, 120) if o else (58, 74, 104)); d.text((x0 + 12, y0 + 6), '未命名 - 记事本', fill=(255, 255, 255), font=F('hei', 18)); d.rectangle([x0 + 6, y0 + 56, x1 - 6, y1 - 6], fill=(255, 255, 255)); d.text((x0 + 10, y0 + 33), '文件  编辑  查看  帮助', fill=(20, 20, 20), font=F('hei', 16))
        for i in range(9): d.rectangle([x0 + 20, y0 + 80 + i * 36, x0 + 20 + r.uniform(.3, .92) * (x1 - x0 - 50), y0 + 92 + i * 36], fill=(110, 110, 115))
        d.rectangle([0, H - 34, W, H], fill=(196, 192, 184) if o else (28, 34, 46)); d.rectangle([4, H - 30, 90, H - 4], fill=(220, 216, 208) if o else (60, 90, 130), outline=(90, 90, 90)); d.text((22, H - 27), '开始', fill=(10, 10, 10) if o else (240, 240, 240), font=F('hei', 18)); a = np.asarray(im, 'f4') / 255
        if o: a = cv2.GaussianBlur(a, (0, 0), .9); yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]; a *= (1 - .28 * (xx ** 2 + yy ** 2) ** 1.3)[..., None] * (.93 + .07 * np.sin(np.arange(H) * np.pi))[:, None, None]; k = np.maximum(np.abs(xx) ** 1, np.abs(yy)); a *= C((.985 - k) * 60)[..., None]
        cv2.imwrite(f'{R}/scene/props/tex/{nm}.jpg', (C(a) * 255).astype('u1')[..., ::-1], Q)
