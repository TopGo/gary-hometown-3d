"""第三批：不带人脸的老照片（远景合影、老屋、院子、船、湖、树、城楼），每张只用一次；撕剩半截的奖状；对联加折痕和墨色不匀；压低不该艳的。
照片底子：Poly Haven 全景裁切（CC0）+ 我们自己这个场景渲的老屋、院子、柿子树。"""
import sys, cv2; from paint import *; import prints2 as p2, prints3 as p3
def full(H, W, c): return np.ones((H, W, 3), 'f4') * np.array(c, 'f4')
def own(f, x, y, w, h, W, H):
    a = cv2.imread(f'src/own/{f}.jpg')[y:y + h, x:x + w, ::-1].astype('f4') / 255; return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
def crowd(p, rows, y0, hgt, n, seed, x0=.08, x1=.92):
    """远处一群人：脸只有几个像素，靠衣服深浅和高低错落"""
    H, W = p.shape[:2]; r = rng(seed); im = Image.fromarray((np.clip(p, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im)
    for k in range(rows):
        base = y0 + k * hgt * .42; hh = hgt * (1.0 if k < rows - 1 else .80); m = n - (k % 2)
        for i in range(m):
            x = W * (x0 + (x1 - x0) * (i + .5 + .18 * r.normal()) / m); h = hh * r.uniform(.90, 1.06); top = base - h; g = int(r.choice([46, 58, 70, 92, 150, 196], p=[.24, .24, .2, .14, .1, .08]) * r.uniform(.85, 1.1)); w = h * .155; sk = int(r.uniform(168, 196)); sh = top + h * .185; d.polygon([(x - w * 1.18, base), (x - w * 1.3, sh + h * .10), (x - w * .92, sh), (x + w * .92, sh), (x + w * 1.3, sh + h * .10), (x + w * 1.18, base)], fill=(g, g, g)); hx = x + r.normal(0, h * .012); d.ellipse((hx - h * .062, top + h * .020, hx + h * .062, top + h * .185), fill=(sk, sk, sk)); d.pieslice((hx - h * .070, top - h * .004, hx + h * .070, top + h * .150), 178, 362, fill=(34, 33, 33)); 
            if r.random() < .4: d.ellipse((hx - h * .074, top + h * .03, hx - h * .03, top + h * .17), fill=(36, 35, 35)); d.ellipse((hx + h * .03, top + h * .03, hx + h * .074, top + h * .17), fill=(36, 35, 35))
    return blur(np.asarray(im).astype('f4') / 255, .9)
def kin(w, h, seed, rows, out=False):
    """照相馆或屋门口的小合影：人小、发虚，脸只剩一团浅色"""
    r = rng(seed); Y, X = np.mgrid[0:h, 0:w].astype('f4')
    if out: p = np.repeat((lum(p2.pano('near_the_river_01', 20, 3, 60, w, h)) * .8 + .12)[..., None], 3, 2)
    else: b = .60 + .10 * fbm(h, w, 3, seed, 4, .5) - .16 * sstep(Y, h * .70, h * .74); p = np.repeat(b[..., None], 3, 2)
    im = Image.fromarray((np.clip(p, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im)
    for (n, base, hh, seat, x0, x1) in rows:
        for i in range(n):
            x = w * (x0 + (x1 - x0) * (i + .5) / n) + r.normal(0, hh * .02); H_ = hh * r.uniform(.90, 1.05); top = base - H_; g = int(r.choice([52, 66, 84, 120, 178])); wd = H_ * (.155 if not seat else .20); sh = top + H_ * .19; k = int(r.uniform(172, 192)); d.polygon([(x - wd * (1.05 if not seat else 1.35), base), (x - wd * 1.12, sh + H_ * .13), (x - wd * .80, sh), (x + wd * .80, sh), (x + wd * 1.12, sh + H_ * .13), (x + wd * (1.05 if not seat else 1.35), base)], fill=(g,) * 3); d.ellipse((x - H_ * .064, top + H_ * .02, x + H_ * .064, top + H_ * .19), fill=(k,) * 3); d.pieslice((x - H_ * .072, top, x + H_ * .072, top + H_ * .15), 176, 364, fill=(38,) * 3)
            if r.random() < .5: [d.ellipse((x + s * H_ * .055 - H_ * .018, top + H_ * .04, x + s * H_ * .055 + H_ * .018, top + H_ * .17), fill=(40,) * 3) for s in (-1, 1)]
    return blur(np.asarray(im).astype('f4') / 255, 2.3)
def back(p, x, y, h, c, seed=0):
    """背影：站在远处看风景"""
    im = Image.fromarray((np.clip(p, 0, 1) * 255).astype('u1')); d = ImageDraw.Draw(im); q = tuple(int(v * 255) for v in c); w = h * .13; d.rectangle((x - w * .72, y - h * .47, x - w * .08, y), fill=(44, 46, 56)); d.rectangle((x + w * .08, y - h * .47, x + w * .72, y), fill=(40, 42, 52)); d.polygon([(x - w * .95, y - h * .42), (x - w * 1.15, y - h * .80), (x - w * .4, y - h * .86), (x + w * .4, y - h * .86), (x + w * 1.15, y - h * .80), (x + w * .95, y - h * .42)], fill=q); d.ellipse((x - h * .058, y - h * 1.0, x + h * .058, y - h * .845), fill=(28, 26, 26)); return blur(np.asarray(im).astype('f4') / 255, .8)
def oldphoto(p, kind, seed, ex=1., lift=.17, bord=12, deckle=False, stamp=None):
    """褪色、发黄、暗角、漏光、划痕、白边（老黑白照片是花边）"""
    r = rng(seed); h, w = p.shape[:2]; p = blur(p, .9) * ex; n = fbm(h, w, 4, seed, 5, .55); Y, X = np.mgrid[0:h, 0:w].astype('f4'); vg = 1 - .30 * np.clip(np.hypot((X / w - .5) * 1.25, (Y / h - .5) * 1.25), 0, 1) ** 2.2; p = p * vg[..., None] * (1 + .07 * n)[..., None]
    if stamp: im = Image.fromarray((np.clip(p, 0, 1) * 255).astype('u1')); ImageDraw.Draw(im).text((w - 10, h - 8), stamp, font=font('hei', max(12, int(h * .062))), fill=(236, 128, 44), anchor='rs'); p = np.asarray(im).astype('f4') / 255
    g = lum(p)[..., None]
    if kind == 'bw': g = np.clip((g - .5) * .92 + .5, 0, 1); p = (g * (.78 - lift * .6) + lift) * np.array([1.03, .965, .83], 'f4')
    elif kind == 'tint': p = (g * .72 + p * np.array([.95, 1.02, 1.03], 'f4') * .28) * (.80 - lift * .5) + lift; p *= np.array([1.02, .98, .88], 'f4')
    else: s = r.uniform(.42, .60); p = g + (p - g) * s; p = p * np.array([.80, .74, .66], 'f4') + np.array([lift + .05, lift, lift * .86], 'f4')
    lk = np.exp(-(X if r.random() < .5 else w - X) / (w * .10)) * r.uniform(0, .30); p = lerp(p, np.array([.93, .80, .60], 'f4') * np.ones_like(p), lk); sp = sstep(fbm(h, w, 26, seed + 3, 4, .7), 1.9, 2.8); p = lerp(p, np.array([.80, .70, .52], 'f4') * np.ones_like(p), sp * .55); L = [(r.uniform(0, w), r.uniform(0, h), 0, 0, 1, r.uniform(.2, .7)) for _ in range(12)]; s_ = strokes(h, w, [(x, y, x + r.normal(0, 30), y + r.normal(0, 60), 1, v) for x, y, _, _, _, v in L]); p = lerp(p, np.array([.86, .82, .72], 'f4') * np.ones_like(p), s_ * .4); p = p + .016 * r.standard_normal((h, w, 1))
    b = bord; f = np.ones((h + 2 * b, w + 2 * b, 3), 'f4') * np.array([.90, .865, .77], 'f4') * (1 + .03 * fbm(h + 2 * b, w + 2 * b, 6, seed + 7, 4))[..., None]; f[b:-b, b:-b] = p; al = np.ones(f.shape[:2], 'f4')
    if deckle: YY, XX = np.mgrid[0:f.shape[0], 0:f.shape[1]].astype('f4'); m = np.minimum(np.minimum(XX, f.shape[1] - 1 - XX) - 3.2 * np.abs(np.sin(YY * np.pi / 9)), np.minimum(YY, f.shape[0] - 1 - YY) - 3.2 * np.abs(np.sin(XX * np.pi / 9))); al = sstep(m, 0, 1.2)
    return np.clip(f, 0, 1), al
def photos():
    W, H = 1536, 1024; a = full(H, W, (.70, .665, .55)) * (1 + .04 * fbm(H, W, 80, 1, 4) + .05 * fbm(H, W, 3, 2, 5))[..., None]; r = rng(15)
    p1 = crowd(p2.pano('xiequ_yuan', 132, 7, 58, 560, 360), 4, 236, 78, 13, 4, .10, .90); c5 = back(back(p2.pano('xiequ_yuan', -40, 1, 64, 300, 206), 118, 190, 62, (.74, .72, .66)), 152, 188, 56, (.62, .26, .28))
    L = [(34, 44, p1, 'bw', 1, .98, .16, 13, True, None), (650, 34, kin(256, 350, 71, ((3, 292, 188, False, .08, .92), (2, 318, 150, True, .16, .84), (1, 326, 96, False, .40, .60))), 'bw', 2, 1.0, .17, 12, True, None), (946, 62, own('f00970', 330, 60, 1400, 960, 530, 362), 'c', 3, 1.02, .16, 9, False, "'97  5  2"), (52, 470, p2.pano('shudu_lake', 20, 3, 52, 292, 410), 'tint', 4, 1.08, .18, 13, True, None), (392, 446, c5, 'c', 5, 1.12, .20, 8, False, "'99 10  4"),
         (404, 704, p2.pano('small_harbor_01', -84, -3, 19, 280, 270), 'bw', 6, 1.05, .20, 12, True, None), (724, 452, own('f00412', 0, 170, 1500, 860, 440, 252), 'bw', 7, .94, .13, 12, True, None), (1206, 474, own('f00345', 330, 0, 900, 1080, 292, 388), 'c', 8, .84, .19, 9, False, None), (742, 772, kin(412, 204, 73, ((9, 150, 92, False, .10, .90), (7, 176, 74, True, .18, .82)), True), 'bw', 9, 1.10, .22, 9, False, None)]
    for i, (x, y, p, k, sd, ex, lf, b, dk, st) in enumerate(L):
        f, al = oldphoto(p.astype('f4'), k, sd, ex, lf, b, dk, st); h, w = al.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), r.uniform(-3.2, 3.2), 1); M[:, 2] += (x, y); F = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); m = cv2.warpAffine(al, M, (W, H)); sh = cv2.warpAffine(al, M + np.array([[0, 0, 4], [0, 0, 6]]), (W, H)); a *= (1 - .38 * blur(sh, 4) * (1 - m))[..., None]; a = lerp(a, F, m)
    # 有一张滑下来斜着卡在框底，底板上留着它原来的浅印
    a = p3.aged(a, 51, .30, .35, .1); save('photos.jpg', a, q=93)
def singles():
    f, _ = oldphoto(crowd(p2.pano('chinese_garden', 28, 5, 60, 480, 330), 3, 232, 74, 11, 21, .14, .86).astype('f4'), 'bw', 31, 1.0, .18, 26); save('ph_group2.jpg', f, q=91)
    f, _ = oldphoto(p2.pano('mutianyu', 44, 4, 62, 460, 350).astype('f4'), 'c', 32, 1.08, .17, 12, False, "'01  4 30"); save('ph_wall.jpg', f, q=91); f, _ = oldphoto(p2.pano('shanghai_riverside', -138, 6, 34, 200, 280).astype('f4'), 'c', 33, 1.0, .2, 8); save('ph_small.jpg', f, q=90)
    s = cv2.imread('src/cma_1953.629.jpg')[..., ::-1].astype('f4') / 255; h, w = s.shape[:2]; s = s[int(h * .30):int(h * .97), int(w * .05):int(w * .95)]; s = cv2.resize(s, (560, int(560 * s.shape[0] / s.shape[1])), interpolation=cv2.INTER_AREA); m = 46; o = full(s.shape[0] + 2 * m + 20, 560 + 2 * m, (.80, .775, .70)); o[m:m + s.shape[0], m:-m] = s * .92; save('ph_bamboo.jpg', p3.aged(o, 34, .5, .5, .4), q=91)
def half():
    """只剩下半截的奖状：上半边让人揭掉了，胶带还在"""
    a = cv2.imread(OUT + '/award6.jpg')[..., ::-1].astype('f4') / 255; H, W = a.shape[:2]; Y, X = np.mgrid[0:H, 0:W].astype('f4'); g = lum(a)[..., None]; a = lerp(a, g * np.array([1.03, .98, .84], 'f4') * .92 + .06, np.full((H, W), .55, 'f4')); t = Y - (H * .47 + (X - W / 2) * .16 + 26 * vnoise(H, W, 3, 7, 61) + 9 * vnoise(H, W, 20, 40, 62) + 3 * vnoise(H, W, 60, 120, 63)); a = lerp(a, full(H, W, (.90, .87, .80)), np.exp(-(np.clip(t, 0, 99) / (9 + 5 * np.clip(vnoise(H, W, 6, 16, 64), -1, 2))) ** 2) * (t > -2)); al = sstep(t, -.8, .8); cv2.imwrite(OUT + '/aw_half.png', np.dstack([np.clip(a, 0, 1)[..., ::-1] * 255, al * 255]).astype('u1')); print('saved aw_half.png')
def couplet():
    """对联：折过几折的红纸，墨有浓淡枯笔，下半截晒褪，边上磨白"""
    p2.couplets(); a = cv2.imread(OUT + '/couplet.jpg')[..., ::-1].astype('f4') / 255; H, W = a.shape[:2]; Y, X = np.mgrid[0:H, 0:W].astype('f4'); ink = sstep(.30 - lum(a), 0, .10); dry_ = sstep(fbm(H, W, 90, 7, 3, .7, 5.), .7, 1.8) * sstep(fbm(H, W, 7, 8, 4), -.2, 1.2); red = blur(a, 24); a = lerp(a, red * 1.02, ink * np.clip(dry_ * .75 + .10 * (1 + fbm(H, W, 5, 9, 4)), 0, .85))
    for i, (y, k) in enumerate(((255, .20), (512, .28), (770, .20), (1026, .30), (1282, .19), (1538, .26), (1794, .20))): q = Y - y - 5 * vnoise(H, W, 2, 3, 200 + i) - (X - W / 2) * .004 * (-1) ** i; a = a * (1 - k * np.exp(-(q / 2.0) ** 2) + .55 * k * np.exp(-((q - 7) / 5) ** 2) - .06 * np.exp(-((q + 16) / 14) ** 2))[..., None]; a = lerp(a, full(H, W, (.80, .60, .50)), np.exp(-(q / 1.6) ** 2) * sstep(fbm(H, W, 40, 210 + i, 4), .4, 1.6) * .7)
    for x in (128, 640, 896): q = X - x - 3 * vnoise(H, W, 5, 2, x); a = a * (1 - .10 * np.exp(-(q / 2.) ** 2))[..., None]
    e = np.minimum(np.minimum(X % 512, 511 - X % 512), np.minimum(Y, H - 1 - Y)); a = lerp(a, full(H, W, (.84, .66, .56)), np.exp(-(e / 3.0) ** 1.3) * sstep(fbm(H, W, 34, 220, 5), -.2, 1.4) * .85); g = lum(a)[..., None]; a = g + (a - g) * .86; save('couplet.jpg', a, q=92)
def tame():
    """不该艳的压下来：奖状金黄、大红花布、礼盒、花壳"""
    p2.awards(); p2.flower(); p2.tin(); p3.gift(); half()
    for n, k, l in (('award0', .58, .03), ('award4', .66, .02), ('flower', .56, .05), ('tin', .60, .03), ('gift', .62, .0)): a = cv2.imread(f'{OUT}/{n}.jpg')[..., ::-1].astype('f4') / 255; g = lum(a)[..., None]; a = g + (a - g) * k; a = a * (1 - l) + l * .8; H, W = a.shape[:2]; a = lerp(a, a * .86 + np.array([.10, .09, .07], 'f4'), sstep(fbm(H, W, 4, 71, 6), -.4, 1.6) * .6); save(f'{n}.jpg', a, q=91)
def coin():
    """硬币面：一圈点、一朵花，磨花了（不照真币）；高度图"""
    S = 512; im = Image.new('L', (S, S), 96); d = ImageDraw.Draw(im); c = S / 2; d.ellipse((8, 8, S - 8, S - 8), outline=210, width=20); [d.ellipse((c + 206 * np.cos(a) - 5, c + 206 * np.sin(a) - 5, c + 206 * np.cos(a) + 5, c + 206 * np.sin(a) + 5), fill=190) for a in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
    for ring, (R, n, w, h, v) in enumerate(((104, 13, 30, 60, 150), (74, 10, 26, 48, 175), (40, 7, 20, 34, 200))):
        for i in range(n): a = i * 2 * np.pi / n + ring * .3; e = Image.new('L', (140, 140), 0); ImageDraw.Draw(e).ellipse((70 - w / 2, 70 - h / 2, 70 + w / 2, 70 + h / 2), fill=v, outline=v - 60, width=3); e = e.rotate(-np.degrees(a) + 90, resample=Image.BICUBIC); im.paste(e, (int(c + R * np.cos(a)) - 70, int(c + R * np.sin(a)) - 70), e)
    d.ellipse((c - 14, c - 14, c + 14, c + 14), fill=220); h = blur(np.asarray(im).astype('f4') / 255, 2.4); n = fbm(S, S, 6, 3, 5); h = lerp(h, np.full_like(h, .42), np.clip(.30 + .25 * n, 0, .8)); s = strokes(S, S, [(x, y, x + rng(k).normal(0, 40), y + rng(k + 9).normal(0, 40), 1, .6) for k, (x, y) in enumerate(rng(2).uniform(0, S, (120, 2)))]); h -= s * .05; save('coin_h.png', h)
if __name__ == '__main__':
    for f in (sys.argv[1:] or ['photos', 'singles', 'tame', 'couplet', 'coin']): globals()[f]()
