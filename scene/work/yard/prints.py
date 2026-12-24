"""自己画的织物图：旧花被单（牡丹、色边）、毛巾、罩衫、汗衫。颜色图 *_c.jpg、皱纹高度 *_w.png、透光系数 *_t.png（缝边和双层处更不透）。
画法照丝网套色：每片花瓣分四个色阶、硬边、带筋丝；再做褪色、洗痕、套印错位。
跑法：.venv/bin/python scene/work/yard/prints.py sheet|towel|shirt|vest"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, sys, os
R = ROOT_DIR; O = R + '/scene/tex/yard'
ss = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def hexc(h): h = h.lstrip('#'); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], 'f4') / 255
def n1(x, seed, k):
    """一维平滑噪声（花瓣边缘、筋丝用），周期无所谓"""
    r = np.random.default_rng(seed).random(4096).astype('f4'); x = x * k + 50; i = np.floor(x).astype(int); f = x - i; f = f * f * (3 - 2 * f); return r[i % 4096] * (1 - f) + r[(i + 1) % 4096] * f
def noise2(sh, cell, oc=4, gain=.5, seed=0):
    out = np.zeros(sh, 'f4'); a = 1.; tot = 0.; r = np.random.default_rng(seed); c = cell if np.ndim(cell) else (cell, cell); cy, cx = float(c[0]), float(c[1])
    for o in range(oc):
        gy, gx = int(sh[0] / cy) + 4, int(sh[1] / cx) + 4; g = r.random((gy, gx)).astype('f4'); mx, my = np.meshgrid(np.arange(sh[1], dtype='f4') / cx + r.random(), np.arange(sh[0], dtype='f4') / cy + r.random()); out += a * cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); tot += a; a *= gain; cy = max(1.01, cy / 2); cx = max(1.01, cx / 2)
    return np.clip((out / tot - .5) * 1.6 + .5, 0, 1)

class Canvas:
    def __init__(s, w, h, bg): s.w, s.h = w, h; s.im = np.empty((h, w, 3), 'f4'); s.im[:] = bg
    def paste(s, x, y, rad, fn):
        """在 (x,y) 周围 rad 的方块里跑 fn(dx,dy)->(颜色, 覆盖)"""
        x0, x1, y0, y1 = int(max(0, x - rad)), int(min(s.w, x + rad + 1)), int(max(0, y - rad)), int(min(s.h, y + rad + 1))
        if x1 <= x0 or y1 <= y0: return
        dx, dy = np.meshgrid(np.arange(x0, x1, dtype='f4') - x, np.arange(y0, y1, dtype='f4') - y); c, a = fn(dx, dy); a = a[..., None]; s.im[y0:y1, x0:x1] = s.im[y0:y1, x0:x1] * (1 - a) + c * a

def petal(cv, x, y, ang, L, W, pal, seed, notch=.10, flip=0., line=None, base=.0, fold=0.):
    """一片花瓣：根在 (x,y)，朝 ang，长 L、半宽 W。pal=[深,中,浅,最浅]"""
    r = np.random.default_rng(seed); ca, sa = np.cos(ang), np.sin(ang); pal = np.array(pal, 'f4'); rad = int(max(L, W) * 1.25) + 3
    def fn(dx, dy):
        u = (dx * ca + dy * sa) / L; v = (-dx * sa + dy * ca) / W; v = v + fold * u * u
        prof = np.sqrt(np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** .78 * .93), 0, 1)) * (.60 + .40 * np.clip(u * 1.4, 0, 1)); prof = np.maximum(prof, 1e-3); s_ = v / prof
        top = 1 - notch * (n1(v + 2, seed, 2.6) + .5 * n1(v + 2, seed + 1, 6.)) - .10 * v * v * 1.6; d = np.minimum((1 - np.abs(s_)) * W * prof, (top - u) * L); d = np.minimum(d, (u + .01) * L); a = np.clip(d + .5, 0, 1)
        st = n1(s_ * 1.2 + 3, seed + 2, 9.) * .6 + n1(s_ * 1.2 + 3, seed + 3, 21.) * .4; t = u / np.maximum(top, .2) + (st - .5) * .42 - .20 * np.abs(s_) + flip * s_ * .35 - base; idx = np.zeros_like(t); e = .035
        c = pal[0][None, None] * np.ones((*t.shape, 1), 'f4')
        for k, th in enumerate((.26, .50, .76)): c = c + (pal[k + 1] - c) * ss(t, th - e, th + e)[..., None]
        rim = np.clip(1.6 - d, 0, 1) * a; lc = pal[0] * .8 if line is None else line; c = c + (lc - c) * (rim * .75)[..., None]; return c, a
    cv.paste(x, y, rad, fn)

def leaf(cv, x, y, ang, L, W, pal, seed, bend=.0):
    ca, sa = np.cos(ang), np.sin(ang); pal = np.array(pal, 'f4')
    def fn(dx, dy):
        u = (dx * ca + dy * sa) / L; v = (-dx * sa + dy * ca) / W - bend * np.sin(np.pi * np.clip(u, 0, 1)); p = np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** .72), 0, 1) ** .85 * (1 - .10 * n1(u, seed, 9.)); d = np.minimum((p - np.abs(v)) * W, np.minimum(u, 1 - u) * L * 1.5); a = np.clip(d + .5, 0, 1)
        side = (np.abs((u * 9 - np.abs(v) * 2.6) % 1 - .5) < .10) & (np.abs(v) < p * .86); c = np.where((v > 0)[..., None], pal[1], pal[0]); c = np.where((v > p * .45)[..., None], pal[2], c); c = np.where(side[..., None], c * .55 + pal[3] * .45, c); m = np.clip(1.3 - np.abs(v) * W * .8, 0, 1) * (u < .93); c = c + (pal[3] - c) * m[..., None]; return c.astype('f4'), a
    cv.paste(x, y, int(max(L, W) * 1.15) + 3, fn)

def stem(cv, pts, w, col):
    P = np.array(pts, 'f4'); t = np.linspace(0, 1, 40)[:, None]; Q = (1 - t) ** 2 * P[0] + 2 * t * (1 - t) * P[1] + t ** 2 * P[2]; x0, y0 = np.maximum(0, Q.min(0) - w - 2).astype(int); x1, y1 = np.minimum((cv.w, cv.h), Q.max(0) + w + 3).astype(int)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), 'f4'); cv2.polylines(m, [np.round((Q - (x0, y0)) * 8).astype('i4')], False, 1., max(1, int(w)), cv2.LINE_AA, 3); cv.im[y0:y1, x0:x1] = cv.im[y0:y1, x0:x1] * (1 - m[..., None]) + np.array(col, 'f4') * m[..., None]

def peony(cv, x, y, S, pal, seed, tilt=.25, dirn=np.pi / 2, center=True):
    """牡丹：外圈大瓣、中圈、里圈一层层叠，花心偏一边，带黄蕊。S 是半径（像素）"""
    r = np.random.default_rng(seed); ox, oy = np.cos(dirn) * tilt * S, np.sin(dirn) * tilt * S
    rings = ((.0, 1.0, .46, 9, .02), (.16, .88, .42, 8, -.04), (.30, .72, .38, 8, -.02), (.46, .56, .32, 7, .02), (.62, .42, .26, 6, .10), (.76, .30, .20, 5, .20))
    for k, (sh, ln, wd, n, bs) in enumerate(rings):
        a0 = r.uniform(0, 6.28); order = r.permutation(n)
        for i in order:
            a = a0 + (i + r.uniform(-.22, .22)) * 2 * np.pi / n; persp = 1 + .30 * np.cos(a - dirn + np.pi) * (1 if k < 3 else .4); l = S * ln * persp * r.uniform(.88, 1.08); bx, by = x - ox * sh * .9 + np.cos(a) * S * .05, y - oy * sh * .9 + np.sin(a) * S * .05
            petal(cv, bx, by, a, l, S * wd * r.uniform(.88, 1.12), pal, seed * 97 + k * 31 + i, .13, r.uniform(-.5, .5), base=bs, fold=r.uniform(-.25, .25))
    cx, cy = x - ox * .78, y - oy * .78
    if center:
        for i in range(46):
            a = r.uniform(0, 6.28); d = S * .17 * np.sqrt(r.random()); q = S * r.uniform(.016, .028); col = hexc('#d9a93a') if r.random() < .7 else hexc('#f0d98a'); cv.paste(cx + np.cos(a) * d, cy + np.sin(a) * d, q + 2, lambda dx, dy: (np.broadcast_to(col, (*dx.shape, 3)), np.clip(q - np.hypot(dx, dy) + .5, 0, 1)))

def small(cv, x, y, S, pal, seed):
    r = np.random.default_rng(seed); a0 = r.uniform(0, 6.28)
    for i in range(5): petal(cv, x, y, a0 + i * 1.2566, S, S * .48, pal, seed * 13 + i, .16)
    cv.paste(x, y, S * .2 + 2, lambda dx, dy: (np.broadcast_to(hexc('#e2b64c'), (*dx.shape, 3)), np.clip(S * .16 - np.hypot(dx, dy) + .5, 0, 1)))

def bud(cv, x, y, a, S, pal, lp, seed):
    for i, d in enumerate((-.35, .35, 0)): petal(cv, x, y, a + d, S, S * .42, pal, seed * 7 + i, .06)
    for d in (-.75, .75, 0.): leaf(cv, x - np.cos(a) * S * .10, y - np.sin(a) * S * .10, a + d, S * (.62 if d else .42), S * .15, lp, seed + 3)

ROSE = [hexc(c) for c in ('#8f1f3c', '#c23a58', '#e2788c', '#f6cbd0')]; PINK = [hexc(c) for c in ('#c4506e', '#e48a9c', '#f3bcc4', '#fbe6e4')]; YEL = [hexc(c) for c in ('#c98a3c', '#e6b865', '#f3d99c', '#fbf0cf')]
GRN = [hexc(c) for c in ('#2f6a4c', '#4f8c5c', '#86b07a', '#d6e2b4')]; TEAL = [hexc(c) for c in ('#2c5f6c', '#4c8790', '#8db7b4', '#dbe9dc')]; BLUE = [hexc(c) for c in ('#4a5f94', '#7a8fbe', '#b0bfdc', '#e6eaf3')]

def bouquet(cv, x, y, S, seed, main=ROSE, sec=PINK, n=3, rot=0.):
    """一丛花：两三朵大牡丹、花苞、叶子铺底、细枝小花"""
    r = np.random.default_rng(seed)
    for i in range(22):
        a = rot + i * 2.399 + r.uniform(-.2, .2); d = S * r.uniform(.55, 1.05); lx, ly = x + np.cos(a) * d * 1.05, y + np.sin(a) * d * .85; p = GRN if r.random() < .62 else TEAL
        for da in (-.62, .62, 0.): leaf(cv, lx, ly, a + da + r.uniform(-.15, .15), S * r.uniform(.42, .60) * (1.15 if da == 0 else .85), S * .13, p, seed * 11 + i, r.uniform(-.3, .3))
    for i in range(5):
        a = rot + i * 1.2566 + r.uniform(-.25, .25) + .5; ex, ey = x + np.cos(a) * S * 1.72, y + np.sin(a) * S * 1.42; stem(cv, [(x + np.cos(a) * S * .7, y + np.sin(a) * S * .6), (x + np.cos(a + .2) * S * 1.3, y + np.sin(a + .2) * S * 1.05), (ex, ey)], S * .028, GRN[0])
        if i % 2: bud(cv, ex, ey, a, S * .30, main if r.random() < .5 else sec, GRN, seed * 5 + i)
        else:
            for k in range(3): small(cv, ex + r.normal(0, S * .13), ey + r.normal(0, S * .13), S * r.uniform(.12, .17), [YEL, BLUE, PINK][(i + k) % 3], seed * 17 + i * 3 + k)
        for k in range(2): q = .4 + .3 * k; leaf(cv, x + np.cos(a) * S * (1. + .35 * k), y + np.sin(a) * S * (.85 + .3 * k), a + (.9 if k else -.9), S * .30, S * .075, GRN if k else TEAL, seed + k)
    pos = ((0, 0, 1.0, main), (-.86, .36, .70, sec), (.80, .46, .62, main if n > 3 else sec), (.36, -.74, .55, YEL))[:n + 1]
    for i, (dx, dy, k, pl) in reversed(list(enumerate(pos))): c, s = np.cos(rot), np.sin(rot); peony(cv, x + S * (dx * c - dy * s), y + S * (dx * s + dy * c), S * .70 * k, pl, seed * 3 + i, .24, r.uniform(1.1, 2.1))

def crumple(sh, ppm, seed, folds=((.62, 1.),), n=240, amp=1.):
    """拧过、抖开、晾着的棉布的细皱：许多短折痕（局部的 |距离| 折面）+ 细波。返回 0–1 高度"""
    h, w = sh; k = 2; H = np.zeros((h // k, w // k), 'f4'); r = np.random.default_rng(seed); yy, xx = np.mgrid[0:h // k, 0:w // k].astype('f4') * k / ppm
    for i in range(n):
        cx, cy = r.uniform(0, w / ppm), r.uniform(0, h / ppm); a = r.normal(np.pi / 2, .55) if r.random() < .6 else r.uniform(0, np.pi); L, W = r.uniform(.05, .32), r.uniform(.008, .045); nx, ny = -np.sin(a), np.cos(a); rad = L * 1.6
        x0, x1 = max(0, int((cx - rad) * ppm / k)), min(w // k, int((cx + rad) * ppm / k) + 1); y0, y1 = max(0, int((cy - rad) * ppm / k)), min(h // k, int((cy + rad) * ppm / k) + 1)
        if x1 <= x0 or y1 <= y0: continue
        X, Y = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy; t = X * np.cos(a) + Y * np.sin(a); d = X * nx + Y * ny + .15 * t * t / L * r.choice([-1, 1]); H[y0:y1, x0:x1] += r.choice([-1, 1]) * W * .16 * np.exp(-np.abs(d) / (W * .45)) * np.exp(-(t / L) ** 2 * 2.)
    H = cv2.resize(H, (w, h), interpolation=cv2.INTER_CUBIC); H += (noise2(sh, (.10 * ppm, .035 * ppm), 4, .55, seed + 1) - .5) * .0042 + (noise2(sh, .016 * ppm, 3, .55, seed + 2) - .5) * .0011; lo, hi = np.percentile(H, .2), np.percentile(H, 99.8); return np.clip((H - lo) / (hi - lo), 0, 1), hi - lo

def save(name, im, wr=None, th=None):
    cv2.imwrite(f'{O}/{name}_c.jpg', (np.clip(im, 0, 1)[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if wr is not None: cv2.imwrite(f'{O}/{name}_w.png', (wr * 65535).astype('u2'))
    if th is not None: cv2.imwrite(f'{O}/{name}_t.png', (np.clip(th, 0, 1) * 255).astype('u1'))
    print(name, im.shape, im.mean((0, 1)).round(3))

def sheet():
    W, H = 1.62, 2.00; ppm = 1000; w, h = int(W * ppm), int(H * ppm); cv = Canvas(w, h, hexc('#f2e2d6')); r = np.random.default_rng(12); yy, xx = np.mgrid[0:h, 0:w].astype('f4')
    # 底纹：浅粉宽条里压细条
    s = (xx / ppm) % .086; m = ((s > .010) & (s < .052)).astype('f4'); cv.im += (hexc('#f0cfcb') - cv.im) * (cv2.GaussianBlur(m, (0, 0), .8) * .75)[..., None]; m = ((np.abs(s - .064) < .0016) | (np.abs(s - .072) < .0010)).astype('f4'); cv.im += (hexc('#d98f98') - cv.im) * (cv2.GaussianBlur(m, (0, 0), .7) * .7)[..., None]
    # 散花
    for i in range(70):
        x, y = r.uniform(0, w), r.uniform(0, h); k = r.uniform(18, 28); q = [PINK, BLUE, YEL][i % 3]; a = r.uniform(0, 6.28); [leaf(cv, x, y, a + d, k * 1.7, k * .36, GRN, i, .1) for d in (0, 2.2, 4.2)]; small(cv, x, y, k, q, 300 + i)
    # 大花丛：正面中间一丛、两角各半丛；背面同样
    for (x, y, S, sd, a, b, n, rot) in ((.80, .60, .245, 21, ROSE, PINK, 4, .1), (.15, .22, .165, 22, PINK, ROSE, 3, 2.), (1.50, .24, .17, 23, ROSE, YEL, 3, 4.), (.17, 1.02, .165, 24, ROSE, PINK, 3, 1.), (1.46, 1.00, .175, 25, PINK, ROSE, 3, 5.), (.80, 1.48, .235, 26, ROSE, PINK, 4, 3.0), (.20, 1.80, .16, 27, PINK, ROSE, 3, .4), (1.48, 1.78, .165, 28, ROSE, PINK, 3, 2.2)): bouquet(cv, x * ppm, y * ppm, S * ppm, sd, a, b, n, rot)
    # 四周色边：宽玫红带压小白花，里外细线
    im = cv.im; d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / ppm
    band = lambda a, b: np.clip((d - a) * ppm + .5, 0, 1) * np.clip((b - d) * ppm + .5, 0, 1)
    for a, b, c in ((0, .072, '#c4506a'), (.072, .080, '#f4e4d8'), (.080, .088, '#4f8c5c'), (.088, .094, '#f4e4d8'), (.094, .098, '#c4506a')): im += (hexc(c) - im) * band(a, b)[..., None]
    c2 = Canvas(w, h, 0); c2.im = im; k = 0
    for t in np.arange(.05, W - .03, .058):
        for y in (.036, H - .036): small(c2, t * ppm, y * ppm, 15, [hexc('#e9a9b2'), hexc('#f3d3d3'), hexc('#f8e8e2'), hexc('#fbf3ec')], 900 + k); k += 1
    for t in np.arange(.09, H - .06, .058):
        for x in (.036, W - .036): small(c2, x * ppm, t * ppm, 15, [hexc('#e9a9b2'), hexc('#f3d3d3'), hexc('#f8e8e2'), hexc('#fbf3ec')], 900 + k); k += 1
    im = c2.im
    # 套印错位、洗旧：整体褪、不匀褪、折痕发白、棉结、黄渍
    im = np.dstack([im[..., 0], np.roll(im[..., 1], 1, 1), np.roll(im[..., 2], (1, -1), (0, 1))]); lum = im @ np.array([.3, .59, .11], 'f4'); im = lum[..., None] + (im - lum[..., None]) * 1.10
    fade = .05 + .17 * noise2((h, w), .45 * ppm, 5, .55, 31) + .06 * noise2((h, w), .02 * ppm, 3, .6, 32); im = im + (hexc('#efe6da') - im) * fade[..., None]
    for x in (.405, .81, 1.215): q = np.exp(-((xx / ppm - x + .004 * (noise2((h, w), .3 * ppm, 2, seed=int(x * 100)) - .5)) / .0022) ** 2); im = im + (hexc('#f6efe6') - im) * (q * .22)[..., None]
    lint = noise2((h, w), 3., 2, .6, 33); im = im * (.972 + .05 * lint)[..., None]; st = ss(noise2((h, w), .13 * ppm, 6, .66, 34), .60, .95) * .055; im = im * (1 - st[..., None] * np.array([.3, .6, 1.4], 'f4'))
    # 印花边缘洗得化开，浓淡再不匀一层；两头下摆还没干透，颜色深一圈
    im = im * .45 + cv2.GaussianBlur(im, (0, 0), 1.5) * .55; bleed = noise2((h, w), .012 * ppm, 3, .6, 35); im = im + (cv2.GaussianBlur(im, (0, 0), 5) - im) * (ss(bleed, .45, .8) * .45)[..., None]; f2 = ss(noise2((h, w), (.9 * ppm, .16 * ppm), 5, .6, 36), .35, .75) * .13; im = im + (hexc('#ece2d8') - im) * f2[..., None]
    ey = np.minimum(yy, h - 1 - yy) / ppm; damp = 1 - ss(ey - .16 * noise2((h, w), .30 * ppm, 5, .62, 37), .0, .075); im = im * (1 - damp[..., None] * np.array([.22, .25, .25], 'f4'))
    wr, amp = crumple((h, w), ppm, 41, n=420); print('皱幅', amp)
    cr = np.zeros((h, w), 'f4')                                                # 叠过留下的十字折痕：一条棱、两边略塌，断断续续
    for ax, pos, sg in ((0, .405, 1), (0, .81, -1), (0, 1.215, 1), (1, .50, 1), (1, 1.00, -1), (1, 1.50, 1)):
        c = xx if ax == 0 else yy; dd = c / ppm - pos + .006 * (noise2((h, w), .35 * ppm, 3, .5, 700 + int(pos * 100) + ax) - .5); k_ = .35 + .65 * ss(noise2((h, w), .16 * ppm, 4, .6, 800 + int(pos * 100) + ax), .35, .6); cr += sg * k_ * np.exp(-np.abs(dd) / .0045)
    wr = np.clip(wr * .80 + .10 + cr * .20, 0, 1)
    th = np.ones((h, w), 'f4'); hem = d < .016; th[hem] = .52; e = np.abs(d - .0148) < .0008; stitch = ((xx + yy) % 4.2 < 2.6) & e; im[stitch] = im[stitch] * .80 + .05; th *= (.86 + .14 * lum) * (1 + .10 * damp); save('sheet', im, wr, th)


# ---------------------------------------------------------------- 衣服（裁片坐标：x 右、y 向下，米；领口在 y=0）
class Panel:
    """左半张前片、右半张后片（镜像），跟 laundry.garment 的 luv 对应"""
    def __init__(s, w, h, mn, mx, bg): s.w, s.h, s.mn, s.mx = w, h, np.array(mn), np.array(mx); s.im = np.empty((h, w, 3), 'f4'); s.im[:] = bg; s.th = np.ones((h, w), 'f4'); s.dark = np.zeros((h, w), 'f4')
    def px(s, x, y, back=False):
        u = (x - s.mn[0]) / (s.mx[0] - s.mn[0]); v = (-y - s.mn[1]) / (s.mx[1] - s.mn[1]); U = .99 - u * .48 if back else .01 + u * .48; return U * s.w, (1 - (.01 + v * .98)) * s.h
    def line(s, P, col=None, wd=1, a=.6, dash=0, back=False, th=None, off=0):
        P = np.array([s.px(x, y, back) for x, y in P]); L_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = int(L_[-1] * 1.0) + 2; t = np.linspace(0, L_[-1], n); X = np.interp(t, L_, P[:, 0]); Y = np.interp(t, L_, P[:, 1]); m = np.zeros((s.h, s.w), 'f4')
        if dash:
            for k in range(0, int(L_[-1] / dash)): i, j = np.searchsorted(t, k * dash), min(n - 1, np.searchsorted(t, k * dash + dash * .58)); cv2.line(m, (int(X[i] * 8), int(Y[i] * 8)), (int(X[j] * 8), int(Y[j] * 8)), 1., wd, cv2.LINE_AA, 3)
        else: cv2.polylines(m, [np.stack([X * 8, Y * 8], 1).round().astype('i4')], False, 1., wd, cv2.LINE_AA, 3)
        if col is not None: s.im = s.im + (np.array(col, 'f4') - s.im) * (m * a)[..., None]
        if th is not None: s.th = np.minimum(s.th, 1 - m * (1 - th))
        return m
    def poly(s, P, back=False):
        m = np.zeros((s.h, s.w), 'f4'); cv2.fillPoly(m, [(np.array([s.px(x, y, back) for x, y in P]) * 8).round().astype('i4')], 1., cv2.LINE_AA, 3); return m

def shirt():
    """蓝布罩衫：洗得发白的蓝，门襟、五粒扣、两个贴袋、双明线；肘上一块补丁。两臂平伸的裁片。"""
    w, h = 2048, 760; P = Panel(w, h, (-.600, -.565), (.600, 0.), hexc('#566f93')); ppm = w * .48 / 1.2; r = np.random.default_rng(3); dk, lt = hexc('#364d72'), hexc('#93a6bf')
    for bk in (0, 1):
        for sx in (-1, 1):
            arm = [(.318, .030), (.312, .10), (.318, .18), (.330, .252)]; A_ = [(sx * x, y) for x, y in arm]; P.line(A_, dk, 5, .35, back=bk, th=.55); P.line([(x - sx * .008, y) for x, y in A_], lt, 1, .55, 5, bk); P.line([(sx * .08, .004), (sx * .34, .033), (sx * .60, .081)], dk, 6, .3, back=bk, th=.5); P.line([(sx * .08, .013), (sx * .34, .042)], lt, 1, .55, 5, bk)
            P.line([(sx * .328, .25), (sx * .320, .37), (sx * .348, .565)], dk, 7, .35, back=bk, th=.5); P.line([(sx * .572, .082), (sx * .562, .216)], lt, 1, .6, 5, bk); P.line([(sx * .588, .080), (sx * .577, .218)], dk, 13, .22, back=bk, th=.55)
        P.line([(-.35, .545), (.35, .545)], lt, 1, .6, 5, bk); P.line([(-.35, .557), (.35, .557)], dk, 13, .22, back=bk, th=.5)
    m = P.poly([(-.004, .062), (.030, .062), (.030, .565), (-.004, .565)]); P.im *= (1 - .06 * m)[..., None]; P.th *= 1 - .42 * m; P.line([(.030, .06), (.030, .565)], dk, 2, .6); P.line([(.025, .06), (.025, .56)], lt, 1, .55, 5); P.line([(.000, .066), (.000, .56)], lt, 1, .5, 5)
    for sx in (-1, 1):                                                        # 贴袋
        x0, x1 = sx * .085, sx * .225; q = [(x0, .325), (x1, .325), (x1, .462), ((x0 + x1) / 2, .485), (x0, .462)]; m = P.poly(q); P.im *= (1 + .035 * m)[..., None]; P.th *= 1 - .40 * m; P.line(q[1:] + [q[0]], dk, 2, .55); c = np.array([(x0 + x1) / 2, .395]); P.line([tuple(c + (np.array(p) - c) * .955) for p in q[1:] + [q[0]]], lt, 1, .55, 5); P.line([(x0, .327), (x1, .327)], dk, 3, .5); P.line([(x0, .350), (x1, .350)], lt, 1, .55, 5)
    yy, xx = np.mgrid[0:h, 0:w].astype('f4'); sc = (ppm, h * .98 / .565)
    for y in (.084, .180, .276, .372, .468):                                  # 扣子
        X, Y = P.px(.013, y); d = np.hypot((xx - X) / sc[0], (yy - Y) / sc[1]); m = np.clip((.0072 - d) / .0008, 0, 1); sh = np.clip((.0095 - np.hypot((xx - X) / sc[0] - .001, (yy - Y) / sc[1] - .002)) / .003, 0, 1); P.im *= (1 - .35 * sh * (1 - m))[..., None]; bc = hexc('#26395c') * (1 + .5 * np.clip(1 - np.abs(d - .0058) / .0012, 0, 1))[..., None]; P.im = P.im * (1 - m[..., None]) + bc * m[..., None]; P.th *= 1 - .9 * m; P.line([(.004, y), (.022, y)], dk, 1, .5)
    q = [(-.475, .075), (-.395, .062), (-.385, .128), (-.462, .142)]; m = P.poly(q); P.im = P.im * (1 - m[..., None] * .8) + hexc('#41587f') * m[..., None] * .8; P.th *= 1 - .4 * m; P.line(q + q[:1], hexc('#c9cfd8'), 1, .6, 6)     # 补丁
    n = noise2((h, w), 150, 5, .55, 5); n2 = noise2((h, w), 26, 4, .6, 6); fade = .22 * n + .10 * n2; seam = cv2.GaussianBlur(1 - P.th, (0, 0), 7); im = P.im + (hexc('#aab5c2') - P.im) * np.clip(fade + seam * .30, 0, .6)[..., None]; weave = noise2((h, w), (2.2, 1.6), 1, .5, 7); im *= (.95 + .10 * weave)[..., None]; st = ss(noise2((h, w), 70, 5, .65, 8), .70, .84) * .16; im *= 1 - st[..., None] * np.array([.6, .7, 1.0], 'f4')
    c = int(.055 * h); im[:c] = hexc('#5c7497') + (hexc('#aab5c2') - hexc('#5c7497')) * (.25 * n[:c])[..., None]; P.th[:c] = .55      # 领子用的那一条
    lum = im @ np.array([.3, .59, .11], 'f4'); im = lum[..., None] + (im - lum[..., None]) * .72; wr, amp = crumple((h, w), ppm, 51, n=340); save('shirt', im, wr, P.th)

def vest():
    """白汗衫（短袖）：针织竖纹、罗口、洗薄的地方、浅黄渍、几个小洞；胸口一个褪了色的红「奖」字"""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1500, 560; P = Panel(w, h, (-.358, -.50), (.358, 0.), hexc('#e6e6e1')); ppm = w * .48 / .716; yy, xx = np.mgrid[0:h, 0:w].astype('f4'); r = np.random.default_rng(4); sc = (ppm, h * .98 / .50)
    for bk in (0, 1):
        for sx in (-1, 1): P.line([(sx * x, y) for x, y in ((.225, .055), (.238, .12), (.249, .19))], hexc('#cfcdc4'), 4, .5, back=bk, th=.55); P.line([(sx * .249, .19), (sx * .248, .34), (sx * .266, .50)], hexc('#cbc8bd'), 5, .4, back=bk, th=.55); P.line([(sx * .346, .143), (sx * .310, .220)], hexc('#cfcdc4'), 1, .8, 5, bk); P.line([(sx * .352, .147), (sx * .316, .224)], hexc('#d8d6cd'), 9, .4, back=bk, th=.5)
        P.line([(.088, .0), (.070, .045), (0, .075), (-.070, .045), (-.088, .0)], hexc('#d3d1c8'), 12, .5, back=bk, th=.45); P.line([(-.27, .487), (.27, .487)], hexc('#c8c5ba'), 1, .8, 5, bk); P.line([(-.27, .494), (.27, .494)], hexc('#dbd9d0'), 9, .4, back=bk, th=.5)
    rib = .5 + .5 * np.sin(xx * 6.283 / 3.4); im = P.im * (.955 + .055 * rib)[..., None]; n = noise2((h, w), 130, 5, .6, 9)
    ch = Image.new('L', (300, 300), 0); d_ = ImageDraw.Draw(ch); d_.ellipse((12, 12, 288, 288), outline=255, width=15); d_.text((150, 150), '奖', font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 190), fill=255, anchor='mm'); X, Y = P.px(.0, .185); aw, ah = int(.135 * sc[0]), int(.135 * sc[1]); a = cv2.resize(np.array(ch).astype('f4') / 255, (aw, ah), interpolation=cv2.INTER_AREA); m = np.zeros((h, w), 'f4'); x0, y0 = int(X - aw / 2), int(Y - ah / 2); m[y0:y0 + ah, x0:x0 + aw] = a; m *= ss(noise2((h, w), 22, 4, .65, 61), .25, .62) * .62; im = im + (hexc('#b0564e') - im) * m[..., None]
    for sx in (-1, 1):
        for bk in (0, 1): X, Y = P.px(sx * .232, .215, bk); d = np.hypot((xx - X) / sc[0] / .050, (yy - Y) / sc[1] / .075) + (n - .5) * .7; m = np.clip(1.1 - d, 0, 1) * .4; im *= 1 - m[..., None] * np.array([.06, .13, .30], 'f4')
    im *= 1 - (ss(n, .5, .8) * .09)[..., None] * np.array([.6, .7, 1.0], 'f4'); th = P.th * (.88 + .12 * noise2((h, w), 60, 4, .6, 10))
    for i in range(6): X, Y = P.px(r.uniform(-.17, .17), r.uniform(.28, .46), i % 2); d = np.hypot(xx - X, yy - Y) + (noise2((h, w), 8, 2, .5, 60 + i) - .5) * 4; m = np.clip(r.uniform(2.2, 4.0) - d, 0, 1); im = im * (1 - m[..., None] * .55); th = th * (1 - m) + 1. * m
    wr, amp = crumple((h, w), ppm, 52, n=300); save('vest', im, wr, th)

def towel():
    """旧毛巾：白底发灰，两头红蓝条，当中一枝洗淡了的牡丹；毛圈起球"""
    w, h = 700, 1500; ppm = w / .33; cv = Canvas(w, h, hexc('#e8e2d4')); bouquet(cv, w * .50, h * .28, 105, 71, ROSE, PINK, 3, .6); bouquet(cv, w * .50, h * .74, 105, 72, ROSE, PINK, 3, 3.4); im = cv.im; yy, xx = np.mgrid[0:h, 0:w].astype('f4'); d = np.minimum(yy, h - 1 - yy) / ppm; band = lambda a, b: np.clip((d - a) * ppm + .5, 0, 1) * np.clip((b - d) * ppm + .5, 0, 1)
    for a, b, c in ((.022, .034, '#b5485a'), (.040, .044, '#46659a'), (.050, .056, '#b5485a'), (.062, .064, '#46659a')): im = im + (hexc(c) - im) * (band(a, b) * .85)[..., None]
    lum = im @ np.array([.3, .59, .11], 'f4'); im = lum[..., None] + (im - lum[..., None]) * .72; fade = .30 + .25 * noise2((h, w), 160, 5, .6, 11); im = im + (hexc('#d9d3c4') - im) * fade[..., None]; loop = noise2((h, w), 3.2, 2, .5, 12); im *= (.86 + .22 * loop)[..., None]; st = ss(noise2((h, w), 120, 5, .65, 13), .58, .85) * .22; im *= 1 - st[..., None] * np.array([.5, .6, .9], 'f4')
    wr, amp = crumple((h, w), ppm, 53, n=70); th = np.ones((h, w), 'f4') * .8; th[d < .012] = .4; th[np.minimum(xx, w - 1 - xx) / ppm < .007] = .4; save('towel', im, np.clip(wr * .6 + loop * .4, 0, 1), th)

if __name__ == '__main__':
    for k in sys.argv[1:]: globals()[k]()
