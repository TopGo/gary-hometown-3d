"""画专属贴图（在 .venv/bin/python 里用，不在 Blender 里用）。一张图对应现实里 w×h 米的一块面，左下角是 (0,0)，单位都是米。
from lib.paint import *      # 先把 scene/ 加进 sys.path
t = Tex(3.7, 2.7, 480).pbr('white_plaster_02', tile=2.0, tint=(.93,.92,.88), keep=.5)
t.bottom(.35, (.55,.50,.43), .5); t.stain(1.2, .4, .3, (.6,.52,.4), .3); t.crack(.5, 2.6, 1.1, 1.4); t.save('apt/tex/shell/wall_n')
颜色都按 sRGB 0–1 写。粗糙度 0–1，高度 hei 单位毫米（save 时自动算法线）。"""
import os, sys, time, tempfile, fcntl, multiprocessing, numpy as np, cv2
cv2.setNumThreads(2)
def _slot(n=3):
    """画图很吃内存：全部画图脚本加起来同时最多 n 个，多的排队"""
    if multiprocessing.parent_process() is not None: return
    t = 0
    while True:
        for i in range(n):
            f = open(os.path.join(tempfile.gettempdir(), f'v2s_paint_{i}.lock'), 'w')
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
            except OSError: f.close()
        time.sleep(1); t += 1
        if t % 30 == 0: print(f'排队等画图名额 {t}s…', file=sys.stderr, flush=True)
_SLOT = _slot()
from PIL import Image, ImageDraw, ImageFont
R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[2]); PBR = f'{R}/assets/pbr'
def _font(*names):
    """找字体：先看 assets/fonts/（自己放），再看 macOS 自带的（要在「字体册」里点过下载），都没有就用能写中文的顶上，只是样子不同"""
    import glob, pathlib
    for n in names:
        for d in (f'{R}/assets/fonts', '/System/Library/AssetsV2/com_apple_MobileAsset_Font8/*/AssetData', '/System/Library/Fonts', '/System/Library/Fonts/Supplemental', '/usr/share/fonts/**', 'C:/Windows/Fonts'):
            q = sorted(glob.glob(f'{d}/{n}', recursive=True))
            if q: return q[0]
    return None
_ANY = _font('STHeiti Medium.ttc', 'PingFang.ttc', 'NotoSansCJK*.ttc', 'NotoSansSC*.?tf', 'msyh.ttc', 'wqy*.ttc') or 'Arial.ttf'
FONT = {k: _font(*v) or _ANY for k, v in dict(shouzha=('Hannotate.ttc',), kai=('Kaiti.ttc', 'simkai.ttf'), xing=('Xingkai.ttc', 'STXINGKA.TTF'), li=('Libian.ttc', 'STLITI.TTF'), bao=('Baoli.ttc',), song=('Songti.ttc', 'simsun.ttc'), hei=('STHeiti Medium.ttc', 'msyh.ttc'), en=('Helvetica.ttc', 'arial.ttf', 'DejaVuSans.ttf')).items()}
Q = [cv2.IMWRITE_JPEG_QUALITY, 92]; C = lambda x: np.clip(x, 0, 1)
class Tex:
    def __init__(s, w, h, ppm=480, color=(.8, .8, .8), rough=.7, seed=0):
        """ppm：每米多少像素；超过 2048 会自动降"""
        s.w, s.h = w, h; s.ppm = min(ppm, 2048 / max(w, h)); s.W, s.H = int(round(w * s.ppm)), int(round(h * s.ppm)); s.rng = np.random.default_rng(seed); s.base = np.ones((s.H, s.W, 3), 'f4') * np.array(color, 'f4'); s.rough = np.full((s.H, s.W), rough, 'f4'); s.hei = np.zeros((s.H, s.W), 'f4'); s.metal = np.zeros((s.H, s.W), 'f4'); s.nor = None; s.a = None
    # 坐标：y 朝上
    def px(s, x, y): return x * s.ppm, (s.h - y) * s.ppm
    @property
    def X(s): return np.broadcast_to((np.arange(s.W) + .5) / s.ppm, (s.H, s.W))
    @property
    def Y(s): return np.broadcast_to(s.h - (np.arange(s.H)[:, None] + .5) / s.ppm, (s.H, s.W))
    def noise(s, f=3., oct=5, p=.5, stretch=(1, 1)):
        """分形噪声 0–1，没有方格感；f 是每米几个起伏，oct 越大细节越多，p 越大越毛糙；stretch=(1,6) 竖向拉长"""
        h, w = s.H, s.W; F = np.fft.rfft2(s.rng.normal(size=(h, w)).astype('f4')); fy = np.fft.fftfreq(h)[:, None] * s.ppm * stretch[1]; fx = np.fft.rfftfreq(w)[None] * s.ppm * stretch[0]; r = np.hypot(fx, fy) / f
        k = np.where(r < 1, r ** 1.5, np.maximum(r, 1e-6) ** (np.log2(max(p, .05)) - 1.)) * np.exp(-(r / 2 ** oct) ** 2); k[0, 0] = 0; o = np.fft.irfft2(F * k, s=(h, w)).astype('f4'); lo, hi = np.percentile(o[::4, ::4], [1.5, 98.5]); return C((o - lo) / (hi - lo + 1e-9))
    def pbr(s, name, tile=1., tint=None, keep=1., nor=1., off=(0, 0)):
        """用现成贴图打底，一张铺 tile 米。keep：保留多少原贴图的明暗花纹（0 只剩 tint 的颜色）；tint：想要的平均颜色"""
        n = int(tile * s.ppm)
        def rep(k):
            im = cv2.resize(cv2.imread(f'{PBR}/{name}_{k}.jpg'), (n, n), interpolation=cv2.INTER_AREA)[..., ::-1].astype('f4') / 255; iy = (np.arange(s.H) + int(off[1] * s.ppm)) % n; ix = (np.arange(s.W) + int(off[0] * s.ppm)) % n; return im[np.ix_(iy, ix)]
        b = rep('base'); m = b.mean((0, 1), keepdims=True); s.base = b if tint is None else C(np.array(tint, 'f4') * (1 + keep * (b / m - 1))); o = rep('orm'); s.rough = o[..., 1].copy(); s.metal = o[..., 2].copy(); s.nor = (rep('nor') * 2 - 1) * np.array([nor, nor, 1.], 'f4'); return s
    def mix(s, mask, color=None, amt=1., rough=None, hei=None, mul=False):
        """按 mask（0–1）盖一层颜色 / 改粗糙度 / 加高度（毫米）。mul=True 用正片叠底（脏、水渍更自然）"""
        k = C(mask * amt)[..., None]
        if color is not None: c = np.array(color, 'f4'); s.base = s.base * (1 - k) + (s.base * c if mul else c) * k
        if rough is not None: s.rough = s.rough * (1 - k[..., 0]) + rough * k[..., 0]
        if hei is not None: s.hei += mask * hei
        return s
    def blotch(s, amt=.06, f=1.2):      # 大片深浅不匀
        s.base = C(s.base * (1 + amt * (s.noise(f, 4)[..., None] * 2 - 1))); s.rough = C(s.rough * (1 + .5 * amt * (s.noise(f * 1.7, 4) * 2 - 1))); return s
    def bottom(s, height=.3, color=(.6, .54, .46), amt=.5, top=False):      # 墙根、顶角的脏
        y = (s.h - s.Y) if top else s.Y; m = np.exp(-y / height * 2.2) * (.35 + .9 * s.noise(5, 5)); return s.mix(m, color, amt, mul=True)
    def edge(s, width=.03, color=(.5, .45, .4), amt=.5, rough=None):      # 四边（柜门边、桌边）
        d = np.minimum.reduce([s.X, s.w - s.X, s.Y, s.h - s.Y]); return s.mix(np.exp(-d / width) * (.4 + .8 * s.noise(12, 4)), color, amt, rough, mul=True)
    def blob(s, x, y, r, f=8., soft=.5):
        d = np.hypot(s.X - x, s.Y - y) / r + (s.noise(f / max(r, .03) * .1, 4, .4) - .5) * .8; return C((1 - d) / soft)
    def stain(s, x, y, r, color=(.72, .62, .46), amt=.4, ring=True):      # 水渍：边缘深一圈
        m = s.blob(x, y, r, soft=.25); e = C(1 - np.abs(m - .5) * 2.2) if ring else 0; return s.mix(C(m * .5 + e * .7), color, amt, mul=True)
    def drip(s, x, y, l, w=.02, color=(.6, .52, .42), amt=.5):      # 往下流的痕迹
        m = np.exp(-((s.X - x - .01 * (s.noise(4, 3) - .5)) / w) ** 2) * (s.Y < y) * C(1 - (y - s.Y) / l) * (.5 + .7 * s.noise(9, 3, stretch=(1, 6))); return s.mix(m, color, amt, mul=True)
    def smudge(s, x, y, r=.12, color=(.62, .56, .48), amt=.35): return s.mix(s.blob(x, y, r, soft=1.) * (.4 + .8 * s.noise(18, 4)), color, amt, rough=.5, mul=True)      # 手摸黑的地方（开关边、门把手边）
    def _line(s, P, wpx, amp=1.): m = np.zeros((s.H, s.W), 'f4'); q = np.array([s.px(*p) for p in P]); cv2.polylines(m, [np.round(q * 16).astype('i4')], False, float(amp), max(1, int(round(wpx))), cv2.LINE_AA, 4); return m
    def crack(s, x, y, l=1., ang=-1.4, width=.0012, amt=.75, wander=.35, color=(.32, .28, .24)):      # 裂缝（带分叉）；ang 弧度，-1.57 朝下
        P = [(x, y)]; a = ang; n = int(l / .02)
        for i in range(n):
            a += s.rng.normal(0, wander); a += (ang - a) * .15; x += .02 * np.cos(a); y += .02 * np.sin(a); P.append((x, y))
            if i > 6 and s.rng.random() < .03 and l > .3: s.crack(x, y, l * .3, a + s.rng.choice([-.8, .8]), width * .7, amt * .8, wander, color)
        m = s._line(P, width * s.ppm); return s.mix(np.maximum(m, cv2.GaussianBlur(m, (0, 0), 1.2) * .6), color, amt, hei=-.4)
    def scuff(s, n=20, y=(.05, .9), lmax=.25, color=(.45, .42, .4), amt=.35, x=None):      # 蹭痕：搬东西刮的，多数横着
        m = np.zeros((s.H, s.W), 'f4'); x = x or (0, s.w)
        for _ in range(n): a = s.rng.normal(0, .35); l = s.rng.uniform(.02, lmax); x0, y0 = s.rng.uniform(*x), s.rng.uniform(*y); m = np.maximum(m, s._line([(x0, y0), (x0 + l * .5 * np.cos(a), y0 + l * .5 * np.sin(a) + .004), (x0 + l * np.cos(a), y0 + l * np.sin(a))], s.rng.choice([1, 1, 2, 3]), s.rng.uniform(.3, 1)))
        return s.mix(m * (.3 + .9 * s.noise(40, 2)), color, amt, rough=.6)
    def tape(s, x, y, w=.05, h=.02, ang=0., amt=.5):      # 撕掉胶带留的印：发黄一块，边上带撕掉的漆
        c, q = np.cos(ang), np.sin(ang); u, v = (s.X - x) * c + (s.Y - y) * q, -(s.X - x) * q + (s.Y - y) * c; m = C((w / 2 - np.abs(u)) * 400) * C((h / 2 - np.abs(v)) * 400); return s.mix(m * (.6 + .5 * s.noise(30, 3)), (.86, .78, .58), amt, rough=.35, mul=True)
    def hole(s, x, y, r=.003): m = C(1.3 - np.hypot(s.X - x, s.Y - y) / r); s.mix(m, (.25, .22, .2), .9, hei=-1.5); return s.mix(np.exp(-(np.hypot(s.X - x, s.Y - y) / r / 3) ** 2), (.75, .68, .6), .35, mul=True)      # 钉子眼
    def patch(s, x, y, w, h, color, amt=.6, rough=None):      # 补过的漆、贴过东西没晒黄的一块
        m = C((w / 2 - np.abs(s.X - x) + (s.noise(6, 4) - .5) * .02) * 60) * C((h / 2 - np.abs(s.Y - y) + (s.noise(6, 4) - .5) * .02) * 60); return s.mix(m, color, amt, rough)
    def wear(s, mask, color, amt=1., rough=.4, sharp=6., f=14.): return s.mix(C((mask - s.noise(f, 5, .6)) * sharp), color, amt, rough)      # 磨损：mask 越大越容易露底色，边缘参差
    def text(s, x, y, txt, font='shouzha', size=.02, color=(.15, .15, .2), ang=0., spacing=1.3, jitter=.06, alpha=.9, width=None):
        """写字；(x,y) 左上角，size 字高（米），\\n 换行；jitter 让每个字大小、位置有点抖，像手写"""
        k = 2; P = int(size * s.ppm * k); L = Image.new('L', (s.W * k, s.H * k), 0); d = ImageDraw.Draw(L); cx, cy = [q * k for q in s.px(x, y)]; x0 = cx
        for ln in txt.split('\n'):
            cx = x0 + s.rng.normal(0, jitter) * P
            for ch in ln:
                if width and cx - x0 > width * s.ppm * k: cx = x0; cy += P * spacing
                f = ImageFont.truetype(FONT[font], max(4, int(P * (1 + s.rng.normal(0, jitter * .7))))); d.text((cx, cy + s.rng.normal(0, jitter) * P * .7), ch, fill=int(255 * min(1, alpha * s.rng.uniform(.85, 1.05))), font=f); cx += f.getlength(ch) * (1 + s.rng.normal(0, jitter * .3))
            cy += P * spacing
        if ang: L = L.rotate(np.degrees(ang), center=[q * k for q in s.px(x, y)], resample=Image.BICUBIC)
        return s.mix(np.asarray(L.resize((s.W, s.H), Image.LANCZOS), 'f4') / 255, color)
    def image(s, im, x, y, w, h, amt=1., rough=None):
        """贴一张图（路径或 HxWx3/4 的 0–1 数组），(x,y) 左下角"""
        a = np.asarray(Image.open(im).convert('RGBA'), 'f4') / 255 if isinstance(im, str) else np.asarray(im, 'f4'); x0, y1 = [int(round(q)) for q in s.px(x, y)]; ww, hh = int(round(w * s.ppm)), int(round(h * s.ppm)); a = cv2.resize(a, (ww, hh), interpolation=cv2.INTER_AREA); y0 = y1 - hh; k = (a[..., 3:4] if a.shape[2] == 4 else np.ones((hh, ww, 1), 'f4')) * amt
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(s.W, x0 + ww), min(s.H, y1); q = np.s_[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; r = np.s_[Y0:Y1, X0:X1]; s.base[r] = s.base[r] * (1 - k[q]) + a[q][..., :3] * k[q]
        if rough is not None: s.rough[r] = s.rough[r] * (1 - k[q][..., 0]) + rough * k[q][..., 0]
        return s
    def save(s, prefix, strength=1., alpha=None, orm=True):
        """存到 scene/<prefix>_{base,orm,nor}；alpha 传 0–1 的图就存 png 带镂空"""
        p = f'{R}/scene/{prefix}'; os.makedirs(os.path.dirname(p), exist_ok=True); u8 = lambda x: (C(x) * 255 + .5).astype('u1'); b = u8(s.base)[..., ::-1]
        if alpha is not None: cv2.imwrite(p + '_base.png', np.dstack([b, u8(alpha)]))
        else: cv2.imwrite(p + '_base.jpg', b, Q)
        if orm: ao = C(1 + cv2.blur(np.minimum(s.hei, 0), (5, 5)) * .3); cv2.imwrite(p + '_orm.jpg', cv2.merge([u8(s.metal), u8(s.rough), u8(ao)]), Q)
        k = s.ppm / 1000 * strength; gx = cv2.Sobel(s.hei, cv2.CV_32F, 1, 0, ksize=3) / 8 * k; gy = cv2.Sobel(s.hei, cv2.CV_32F, 0, 1, ksize=3) / 8 * k; v = np.dstack([-gx, gy, np.ones_like(gx)])
        if s.nor is not None: v = np.dstack([v[..., 0] + s.nor[..., 0] / np.maximum(s.nor[..., 2], .2), v[..., 1] + s.nor[..., 1] / np.maximum(s.nor[..., 2], .2), v[..., 2]])
        v /= np.linalg.norm(v, axis=2, keepdims=True); cv2.imwrite(p + '_nor.jpg', u8(v * .5 + .5)[..., ::-1], Q); return p
