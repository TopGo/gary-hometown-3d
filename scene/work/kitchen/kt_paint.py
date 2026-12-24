"""灶间贴图公共工具：谱噪声、抹灰底、裂缝、毛笔笔触、灶头画的花样（牡丹、叶、藤、鲤鱼、荷、回纹、边框）、合成输出。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, math, os
from PIL import Image, ImageDraw, ImageFont
ROOT = ROOT_DIR; OUT = ROOT + '/scene/tex/kitchen'; PH = ROOT + '/assets/ph/tex'; os.makedirs(OUT, exist_ok=True)
FA = '/System/Library/AssetsV2/com_apple_MobileAsset_Font8/'
FONT = dict(kai=FA + '88d6cc32a907955efa1d014207889413890573be.asset/AssetData/Kaiti.ttc', xing=FA + '13b8ce423f920875b28b551f9406bf1014e0a656.asset/AssetData/Xingkai.ttc',
            li=FA + 'a304e3396d019087ab67af77f5e398977529007d.asset/AssetData/Libian.ttc', bao=FA + '70875a1270987c17cfd6f40cd3d755ec04d03b33.asset/AssetData/Baoli.ttc',
            shou=FA + '00bfc46ccb002b730e29def5116e0a571fb617d8.asset/AssetData/Hannotate.ttc', song='/System/Library/Fonts/Supplemental/Songti.ttc', hei='/System/Library/Fonts/STHeiti Medium.ttc')
font = lambda k, s: ImageFont.truetype(FONT[k], int(s))

# ---------- 噪声 ----------
def spec(h, w, ppm, f0, beta=2., f1=1e9, seed=0, ax=1., ay=1.):
    """带物理尺度的谱噪声：f0（圈/米）以下平，往上按 f^-beta 衰减。ax/ay>1 表示那个方向更细碎。返回均值 0 方差 1"""
    r = np.random.default_rng(seed); fy = np.fft.fftfreq(h, 1 / ppm)[:, None] / ay; fx = np.fft.rfftfreq(w, 1 / ppm)[None] / ax; f = np.sqrt(fx * fx + fy * fy)
    a = (1 + (f / f0) ** 2) ** (-beta / 2); a[f > f1] = 0; a[0, 0] = 0
    x = np.fft.irfft2(a * np.exp(2j * np.pi * r.random((h, w // 2 + 1))), (h, w)); return ((x - x.mean()) / (x.std() + 1e-9)).astype('f4')
def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lerp(a, b, t): t = t[..., None] if a.ndim == 3 and t.ndim == 2 else t; return a * (1 - t) + b * t
def lin(c): c = np.asarray(c, 'f4') / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
def blur(x, s): return cv2.GaussianBlur(x.astype('f4'), (0, 0), s) if s > .3 else x
def warp(img, dx, dy, mode=cv2.BORDER_REFLECT):
    h, w = img.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype='f4'), np.arange(h, dtype='f4')); return cv2.remap(img.astype('f4'), X + dx.astype('f4'), Y + dy.astype('f4'), cv2.INTER_LINEAR, borderMode=mode)
_ph = {}
def scan(tex, kind, h, w, ppm, size=1.5, rot=0., ox=0., oy=0., seed=None):
    """从 Poly Haven 扫描贴图上取一块，按物理尺寸 size（米/张）铺，可旋转、平移。返回 float（diff 是线性）"""
    k = (tex, kind)
    if k not in _ph:
        p = [f'{PH}/{tex}/{kind}.{e}' for e in ('jpg', 'png')]; im = cv2.imread([q for q in p if os.path.exists(q)][0], cv2.IMREAD_UNCHANGED)
        if kind == 'diff': im = lin(im[..., 2::-1])
        else: im = (im if im.ndim == 2 else im[..., 0]).astype('f4') / (65535. if im.dtype == np.uint16 else 255.)
        _ph[k] = im.astype('f4')
    im = _ph[k]; H, W = im.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype='f4') / ppm, np.arange(h, dtype='f4') / ppm); c, s = math.cos(rot), math.sin(rot)
    u = ((X * c - Y * s) / size + ox) * W; v = ((X * s + Y * c) / size + oy) * H; return cv2.remap(im, np.mod(u, W).astype('f4'), np.mod(v, H).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
def cracks(h, w, ppm, n, seed, L=(.1, .5), wid=1.2, branch=.3, ang=None):
    """细裂缝：随机游走折线。返回 0–1"""
    r = np.random.default_rng(seed); m = Image.new('L', (w * 2, h * 2), 0); d = ImageDraw.Draw(m)
    def go(x, y, a, l, wd, dep=0):
        P = [(x, y)]; k = int(l * ppm * 2 / 9)
        for i in range(k):
            a += r.normal(0, .22); a += (.0 if ang is None else (ang - a) * .02); x += math.cos(a) * 9; y += math.sin(a) * 9; P.append((x, y))
            if dep < 2 and r.random() < branch / 16: go(x, y, a + r.choice([-1, 1]) * r.uniform(.5, 1.2), l * r.uniform(.2, .5), wd * .7, dep + 1)
        for i in range(len(P) - 1): d.line([P[i], P[i + 1]], fill=int(255 * (1 - .6 * i / len(P)) * r.uniform(.7, 1)), width=max(1, int(round(wd * 2 * r.uniform(.6, 1.3)))))
    for _ in range(n): go(r.uniform(0, w * 2), r.uniform(0, h * 2), r.uniform(0, 6.28) if ang is None else ang + r.normal(0, .4), r.uniform(*L), wid)
    return np.asarray(m.resize((w, h), Image.LANCZOS), 'f4') / 255
def trowel(h, w, ppm, seed, angs=(0., .25, -.35)):
    """泥刀抹出来的弧形细道：几层拉长的噪声，各自转角、弯曲，再分片拼起来"""
    out = np.zeros((h, w), 'f4'); wt = np.zeros((h, w), 'f4')
    for i, a in enumerate(angs):
        P = int(math.hypot(h, w)) + 8; n = spec(P, P, ppm, 26., 1.35, seed=seed + i * 7, ax=.055, ay=1.); by = spec(P, P, ppm, 1.6, 3., seed=seed + 50 + i) * .035 * ppm; n = warp(n, by * .3, by)
        M = cv2.getRotationMatrix2D((P / 2, P / 2), math.degrees(a), 1.); n = cv2.warpAffine(n, M, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); y0, x0 = (P - h) // 2, (P - w) // 2; n = n[y0:y0 + h, x0:x0 + w]
        m = ss(spec(h, w, ppm, 2.2, 3., seed=seed + 90 + i), -.4 + .25 * i, .5 + .25 * i) + (.15 if i == 0 else 0); out += n * m; wt += m
    return out / np.maximum(wt, .15)
def drips(h, w, ppm, seed, dens=9., Lm=(.05, .35), wid=(.004, .014)):
    """从上沿往下流的痕：返回 0–1"""
    r = np.random.default_rng(seed); m = np.zeros((h, w), 'f4'); yy = np.arange(h, dtype='f4')[:, None] / ppm
    for _ in range(int(dens * w / ppm)):
        x = r.uniform(0, w); L = r.uniform(*Lm); s = r.uniform(*wid) * ppm; x0, x1 = int(max(0, x - 4 * s)), int(min(w, x + 4 * s + 1))
        if x1 <= x0: continue
        xs = np.arange(x0, x1, dtype='f4')[None]; wob = np.cumsum(r.normal(0, .25, h)).astype('f4')[:, None] * .4; wob -= wob[0]; g = np.exp(-((xs - x - wob) / s) ** 2) * np.clip(1 - yy / L, 0, 1) ** .7 * r.uniform(.3, 1); m[:, x0:x1] = np.maximum(m[:, x0:x1], g)
    return m

# ---------- 毛笔 ----------
class Ink:
    """分颜色的墨层，超采样 2 倍。坐标用米（左上角原点，x 右 y 下），ppm 是成图像素密度"""
    def __init__(s, w, h, ppm, seed=0):
        s.w, s.h, s.ppm, s.S = w, h, ppm, 2; s.L = {}; s.r = np.random.default_rng(seed); s.order = []
    def lay(s, c):
        if c not in s.L: s.L[c] = Image.new('L', (s.w * s.S, s.h * s.S), 0); s.order.append(c)
        return ImageDraw.Draw(s.L[c])
    def curve(s, P, n=None):
        P = np.asarray(P, float)
        if len(P) < 3: t = np.linspace(0, 1, n or 24)[:, None]; return P[0] * (1 - t) + P[-1] * t
        Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []; k = max(4, (n or 60) // (len(P) - 1))
        for i in range(1, len(Q) - 2):
            t = np.linspace(0, 1, k, endpoint=False)[:, None]; a, b, c, d = Q[i - 1:i + 3]; out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
        return np.vstack(out + [P[-1:]])
    def st(s, P, w, c='ink', taper=(.35, .15), val=255, wob=.18, smooth=True, n=None):
        """一笔：P 控制点（米），w 笔宽（米），两头收尖的比例"""
        C = s.curve(P, n) if smooth else np.asarray(P, float); m = len(C); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; N = np.stack([-T[:, 1], T[:, 0]], 1); t = np.linspace(0, 1, m)
        nz = np.interp(t, np.linspace(0, 1, 9), s.r.normal(0, wob, 9)) + .30 * np.interp(t, np.linspace(0, 1, 4), s.r.uniform(-1, 1, 4)); ww = w * .5 * np.clip(1 + nz, .28, 2.); ww *= np.minimum(1, taper[0] + (1 - taper[0]) * np.minimum(1, t / .18)); ww *= np.minimum(1, taper[1] + (1 - taper[1]) * np.minimum(1, (1 - t) / .22)); j = np.interp(t, np.linspace(0, 1, 7), s.r.normal(0, w * .16, 7))
        A = C + N * (ww + j)[:, None]; B = C - N * (ww - j)[:, None]; k = s.ppm * s.S; s.lay(c).polygon([tuple(p * k) for p in np.vstack([A, B[::-1]])], fill=int(val))
    def fill(s, P, c, val=255, smooth=True):
        C = s.curve(np.vstack([P, P[:1]]), 80) if smooth else np.asarray(P, float); s.lay(c).polygon([tuple(p * s.ppm * s.S) for p in C], fill=int(val)); return C
    def dot(s, x, y, r, c='ink', val=255):
        a = np.linspace(0, 6.283, 14, endpoint=False); s.fill([(x + r * math.cos(t) * s.r.uniform(.85, 1.15), y + r * math.sin(t) * s.r.uniform(.85, 1.15)) for t in a], c, val)
    def rect(s, x0, y0, x1, y1, w, c='ink', notch=0., val=255):
        """框线，角上可带委角（往里凹的小弧）"""
        if notch <= 0: 
            for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))): s.st([a, ((a[0] + b[0]) / 2 + s.r.normal(0, w * .25), (a[1] + b[1]) / 2 + s.r.normal(0, w * .25)), b], w, c, (.9, .8), val, .12)
            return
        q = notch; P = [((x0 + q, y0), (x1 - q, y0)), ((x1, y0 + q), (x1, y1 - q)), ((x1 - q, y1), (x0 + q, y1)), ((x0, y1 - q), (x0, y0 + q))]
        for a, b in P: s.st([a, ((a[0] + b[0]) / 2 + s.r.normal(0, w * .3), (a[1] + b[1]) / 2 + s.r.normal(0, w * .3)), b], w, c, (.8, .7), val, .14)
        for cx, cy, a0 in ((x0, y0, 0), (x1, y0, 90), (x1, y1, 180), (x0, y1, 270)): s.st([(cx + q * math.cos(math.radians(a0 + 90 * t)), cy + q * math.sin(math.radians(a0 + 90 * t))) for t in (0, .33, .66, 1)], w, c, (.8, .7), val, .14)
    def spiral(s, x, y, r, a0, turns=1.4, d=1, w=.003, c='ink'):
        t = np.linspace(0, 1, 16); s.st([(x + r * (1 - .82 * k) * math.cos(a0 + d * k * turns * 6.283), y + r * (1 - .82 * k) * math.sin(a0 + d * k * turns * 6.283)) for k in t], w, c, (.6, .5))
    def leaf(s, x, y, L, a, w=.36, c='green', vein=True, val=210, bend=.12):
        ca, sa = math.cos(a), math.sin(a); f = lambda t, q: (x + (t * ca - (q + bend * math.sin(t / L * 3.14) * L * .6) * sa), y + (t * sa + (q + bend * math.sin(t / L * 3.14) * L * .6) * ca)); T = np.linspace(0, 1, 9); W = [L * w * .5 * math.sin(math.pi * min(1, t ** .75)) for t in T]
        s.fill([f(t * L, k) for t, k in zip(T, W)] + [f(t * L, -k) for t, k in zip(T[::-1][1:-1], W[::-1][1:-1])], c, val * s.r.uniform(.75, 1.05))
        if vein:
            s.st([f(0, 0), f(L * .5, 0), f(L * .97, 0)], L * .035, 'ink', (.9, .2))
            for t in (.28, .45, .62): 
                for k in (-1, 1): s.st([f(L * t, 0), f(L * (t + .16), k * L * w * .34)], L * .018, 'ink', (.9, .2), 220)
    def flower(s, x, y, R, c1='pink', c2='red', n=8, rot=0., outline=True):
        """民间画法的牡丹：三圈花瓣，外淡里浓，勾墨线，黄蕊"""
        for ring, (rr, k, val) in enumerate(((1., n, 150), (.72, n - 2, 190), (.44, n - 3, 235))):
            for i in range(k):
                a = rot + 6.283 * (i + .5 * (ring % 2)) / k + s.r.normal(0, .07); L = R * rr * s.r.uniform(.9, 1.08); W = 6.283 / k * .62; P = []
                for t in np.linspace(-1, 1, 11): q = a + t * W; rad = L * (1 - .20 * abs(t) ** 2.4 + .055 * math.cos(t * 11 + i)); P.append((x + rad * math.cos(q), y + rad * math.sin(q)))
                P = [(x + .12 * R * math.cos(a), y + .12 * R * math.sin(a))] + P; s.fill(P, c1 if ring == 0 else c2, val if ring else 170, False)
                if outline: s.st(P[1:], R * .035, 'ink', (.4, .3), 230)
        for i in range(9): q = s.r.uniform(0, 6.28); s.dot(x + R * .15 * s.r.random() * math.cos(q), y + R * .15 * s.r.random() * math.sin(q), R * .035, 'yellow')
    def vine(s, P, w=.004, curls=5, leaves=6, L=.05, seed=0):
        C = s.curve(P, 80); s.st(P, w, 'ink', (.8, .3)); n = len(C)
        for i in range(leaves): k = int(n * (i + .6) / (leaves + .6)); d = C[min(n - 1, k + 1)] - C[max(0, k - 1)]; a = math.atan2(d[1], d[0]) + (1 if i % 2 else -1) * s.r.uniform(.5, 1.); s.leaf(*C[k], L * s.r.uniform(.75, 1.2), a, c='green' if s.r.random() < .75 else 'dgreen')
        for i in range(curls): k = int(n * (i + .3) / (curls + .2)); d = C[min(n - 1, k + 1)] - C[max(0, k - 1)]; sd = 1 if i % 2 == 0 else -1; a = math.atan2(d[1], d[0]) + sd * 1.1; r = L * s.r.uniform(.2, .34); cx, cy = C[k][0] + math.cos(a) * L * .7, C[k][1] + math.sin(a) * L * .7; s.st([tuple(C[k]), (C[k][0] + math.cos(a - sd * .5) * L * .4, C[k][1] + math.sin(a - sd * .5) * L * .4), (cx + r * math.cos(a + 3.14), cy + r * math.sin(a + 3.14))], w * .6, 'ink'); s.spiral(cx, cy, r, a + 3.14, 1.2, sd, w * .55)
    def carp(s, x, y, L, a=0., flip=1, c='red'):
        """鲤鱼：弯身子、鳞、鳍、尾。x,y 身体中点，头朝 +x（flip=-1 朝左）"""
        ca, sa = math.cos(a), math.sin(a)
        def f(t, q): sx = (t - .5) * L; sy = -.13 * L * math.sin(t * 3.0 - .2) + .05 * L; ta = -.13 * 3.0 * math.cos(t * 3.0 - .2); nx, ny = -ta / math.hypot(1, ta), 1 / math.hypot(1, ta); X, Y = sx + nx * q, sy + ny * q; X *= flip; return (x + X * ca - Y * sa, y + X * sa + Y * ca)
        hw = lambda t: L * float(np.interp(t, (0, .06, .15, .3, .45, .6, .74, .86, .94, .985, 1.), (.036, .05, .085, .128, .150, .152, .135, .104, .072, .040, .018)))
        T = np.linspace(0., 1., 34); up = [f(t, -hw(t) * 1.05) for t in T]; dn = [f(t, hw(t) * .95) for t in T]
        s.fill(up + dn[::-1], c, 175, False); s.fill([f(t, hw(t) * .15) for t in T] + dn[::-1], 'pale', 200, False)          # 肚皮浅
        for row in range(6):                                                                                             # 鳞
            q = -1 + (row + .8) * 2 / 6.4
            for i in range(19):
                t = .10 + (i + .5 * (row % 2)) * .0325
                if t > .71: continue
                w = hw(t); r = L * .021; s.st([f(t + .004, q * w - r), f(t + .030, q * w), f(t + .004, q * w + r)], L * .0052, 'ink', (.6, .5), 225)
        s.st(up, L * .013, 'ink', (.6, .6)); s.st(dn, L * .011, 'ink', (.6, .6))
        s.st([f(.735, -hw(.735) * .92), f(.785, 0), f(.735, hw(.735) * .85)], L * .011, 'ink'); s.dot(*f(.87, -hw(.87) * .30), L * .021, 'pale'); s.dot(*f(.872, -hw(.87) * .30), L * .012, 'ink'); s.st([f(.965, hw(.97) * .3), f(1.01, hw(.97) * .1)], L * .009); s.st([f(.955, hw(.95) * .6), f(1.0, hw(.95) * 1.5), f(1.05, hw(.95) * 1.7)], L * .006)
        def fan(t0, q0, t1, q1, sp, n, ln, col):
            A = [f(t0 + (t1 - t0) * k, q0 + (q1 - q0) * k) for k in (0, 1)]; tips = [f(t0 + (t1 - t0) * k - sp * .5 * (1 - k * .3), (q0 + (q1 - q0) * k) + ln * (.55 + .45 * math.sin(k * 3.0 + .3))) for k in np.linspace(0, 1, n)]
            s.fill([A[0]] + tips + [A[1]], col, 150, False); s.st(tips, L * .008, 'ink', (.6, .6))
            for k, p in zip(np.linspace(0, 1, n), tips): b = (A[0][0] + (A[1][0] - A[0][0]) * k, A[0][1] + (A[1][1] - A[0][1]) * k); s.st([b, p], L * .0045, 'ink', (.9, .3), 210)
        fan(.34, -hw(.34) * 1.0, .62, -hw(.62) * 1.0, .12, 9, -L * .115, c); fan(.60, hw(.6) * .9, .68, hw(.68) * .9, .12, 6, L * .10, c); fan(.28, hw(.28) * .9, .35, hw(.35) * .9, .09, 5, L * .075, c)
        for sg in (-1, 1):                                                                                                  # 尾
            tip = [f(-.20 - .02 * k, sg * L * (.035 + .125 * (k / 5) ** .8)) for k in range(6)]; b0, b1 = f(.02, 0), f(.03, sg * hw(.03) * .9); s.fill([b0] + tip + [b1], c, 160, False); s.st([b1, f(-.09, sg * L * .085), tip[-1]], L * .010); s.st(tip, L * .008)
            for p in tip: s.st([b0, p], L * .0045, 'ink', (.9, .3), 210)
    def lotus(s, x, y, R):
        for k, (n, rr, val, sp) in enumerate(((7, 1., 130, 1.25), (5, .82, 175, .85), (3, .66, 220, .45))):
            for i in np.linspace(-1, 1, n): a = -1.571 + i * sp; b = (x, y); tip = (x + R * rr * math.cos(a), y + R * rr * math.sin(a) * (1 - .1 * abs(i))); m = R * .20; px, py = -math.sin(a) * m, math.cos(a) * m; mid = ((b[0] + tip[0]) / 2, (b[1] + tip[1]) / 2); P = [b, (mid[0] + px, mid[1] + py), tip, (mid[0] - px, mid[1] - py)]; s.fill(P, 'pink', val); s.st([b, P[1], tip], R * .035); s.st([b, P[3], tip], R * .03)
    def pad(s, x, y, R, ry=.34, a=0.):
        P = [(x + R * math.cos(t) * (1 + .07 * math.sin(5 * t)), y + R * ry * math.sin(t) * (1 + .1 * math.sin(4 * t + 1)) + math.cos(t) * R * a) for t in np.linspace(0, 6.283, 22, endpoint=False)]; s.fill(P, 'green', 185); s.st(P + P[:1], R * .035)
        for t in np.linspace(.3, 6.1, 9): s.st([(x, y), (x + R * .82 * math.cos(t), y + R * .82 * ry * math.sin(t) + math.cos(t) * R * a * .8)], R * .018, 'ink', (.8, .2), 210)
    def waves(s, x0, x1, y, n=6, r=.03, c='blue'):
        for j in range(2):
            for i in range(n):
                cx = x0 + (x1 - x0) * (i + .5 * j + .3) / n + s.r.normal(0, r * .15); cy = y + j * r * .75 + s.r.normal(0, r * .08)
                for k in (1., .66, .34): s.st([(cx - r * k * 1.3, cy), (cx - r * k * .7, cy - r * k * .75), (cx, cy - r * k), (cx + r * k * .7, cy - r * k * .75), (cx + r * k * 1.3, cy)], r * .10, c, (.4, .3), 220)
    def meander(s, x0, y0, x1, y1, w):
        """回纹块（照周庄那座灶）"""
        W, H = x1 - x0, y1 - y0; g = lambda a, b: (x0 + W * a, y0 + H * b)
        for b in (0., .16, .84, 1.): s.st([g(0, b), g(1, b)], w, 'ink', (.9, .8))
        for P in ([(.0, .5), (.28, .5)], [(.28, .30), (.28, .70)], [(.28, .30), (.72, .30)], [(.28, .70), (.45, .70)], [(.72, .30), (.72, .70)], [(.55, .70), (.72, .70)], [(.72, .5), (1., .5)], [(.40, .5), (.60, .5)]): s.st([g(*p) for p in P], w, 'ink', (.9, .8), smooth=False)
    def scallop(s, x0, y0, x1, y1, n, w=.004, inner=True):
        """手画的水波/云头边：一条黑带里留白弧"""
        L = math.hypot(x1 - x0, y1 - y0); dx, dy = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -dy, dx; st = L / n
        for i in range(n): c = (i + .5) * st; r = st * .5 * s.r.uniform(.9, 1.06); P = [(x0 + dx * (c + r * q) + nx * r * h, y0 + dy * (c + r * q) + ny * r * h) for q, h in ((-1, 0), (-.6, .55), (0, .78), (.6, .55), (1, 0))]; s.st(P, w, 'ink', (.6, .6))
    def text(s, x, y, t, k, size, c='ink', val=255, rough=.6, seed=1):
        """写字：字体打底，再用噪声把边啃毛"""
        q = s.ppm * s.S; f = font(k, size * q); s.lay(c); im = s.L[c]; W = int(size * q * 1.3); g = Image.new('L', (W, W), 0); d = ImageDraw.Draw(g); b = d.textbbox((0, 0), t, font=f); d.text(((W - b[2] + b[0]) / 2 - b[0], (W - b[3] + b[1]) / 2 - b[1]), t, font=f, fill=255); a = np.asarray(g, 'f4') / 255
        n = spec(W, W, 1, .06, 1.6, seed=seed) * rough * 2.2 * (size * q / 200); a = warp(a, n, np.roll(n, 37, 0)); a = ss(blur(a, size * q * .006) + spec(W, W, 1, .12, 1.4, seed=seed + 9) * .06, .38, .62); g = Image.fromarray((a * val).astype('u1')); im.paste(255, (int(x * q - W / 2), int(y * q - W / 2)), Image.fromarray((a * val).astype('u1')))
    def masks(s): return {k: np.asarray(v.resize((s.w, s.h), Image.LANCZOS), 'f4') / 255 for k, v in s.L.items()}
PIG = dict(ink=(27, 25, 26), red=(150, 44, 32), pink=(196, 116, 100), green=(56, 98, 62), dgreen=(36, 70, 54), blue=(44, 72, 114), yellow=(206, 158, 72), pale=(222, 208, 180))
def lay_ink(col, ink, wear, op=dict(ink=.97, red=.86, pink=.70, green=.80, dgreen=.84, blue=.80, yellow=.82, pale=.45), order=('pink', 'green', 'dgreen', 'red', 'pale', 'yellow', 'blue', 'ink'), pool=None):
    """按次序把颜料叠到底色上。wear: 0–1 的磨损（1=没了）；颜料浓淡随 pool 噪声变"""
    M = ink.masks(); tot = np.zeros(col.shape[:2], 'f4')
    for k in order:
        if k not in M: continue
        m_ = M[k]; m_ = np.maximum(m_, .30 * blur(m_, 5.) + .16 * blur(m_, 11.)) if k == 'ink' else m_; a = m_ * op[k] * (1 - wear); a = a * (np.clip(.86 + .16 * pool, .35, 1.) if pool is not None else 1); col = lerp(col, np.broadcast_to(lin(PIG[k]), col.shape), a) if k != 'pale' else lerp(col, col * .35 + lin(PIG[k]) * .65, a); tot = np.maximum(tot, a)
    return col, tot
def save(name, col=None, rough=None, height=None):
    if col is not None: cv2.imwrite(f'{OUT}/{name}_col.png', (srgb(col)[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if rough is not None: cv2.imwrite(f'{OUT}/{name}_rough.png', (np.clip(rough, 0, 1) * 255 + .5).astype('u1'))
    if height is not None:                                  # 高度单位：米 → 0–1 映射，最大幅度写在返回值里
        lo, hi = float(height.min()), float(height.max()); cv2.imwrite(f'{OUT}/{name}_h.png', ((height - lo) / (hi - lo + 1e-9) * 65535).astype('u2')); print(name, 'height range', round(hi - lo, 6), 'm'); return hi - lo
