"""画贴图用的公共小工具：分形噪声、按木纹方向拉长的噪声、线条、圆环。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
ROOT = ROOT_DIR; PH = ROOT + '/assets/ph/tex'; OUT = ROOT + '/scene/tex/hall'; os.makedirs(OUT, exist_ok=True)
A8 = '/System/Library/AssetsV2/com_apple_MobileAsset_Font8/'
FONT = dict(kai=A8 + '88d6cc32a907955efa1d014207889413890573be.asset/AssetData/Kaiti.ttc', xing=A8 + '13b8ce423f920875b28b551f9406bf1014e0a656.asset/AssetData/Xingkai.ttc',
            li=A8 + 'a304e3396d019087ab67af77f5e398977529007d.asset/AssetData/Libian.ttc', bao=A8 + '70875a1270987c17cfd6f40cd3d755ec04d03b33.asset/AssetData/Baoli.ttc',
            hand=A8 + '00bfc46ccb002b730e29def5116e0a571fb617d8.asset/AssetData/Hannotate.ttc', song='/System/Library/Fonts/Supplemental/Songti.ttc', hei='/System/Library/Fonts/STHeiti Medium.ttc')
def font(k, s, idx=0): return ImageFont.truetype(FONT[k], s, index=idx)
def rng(s): return np.random.default_rng(s)
def vnoise(h, w, cy, cx, seed, interp=cv2.INTER_CUBIC):
    """平滑噪声：整幅图里竖向 cy 个格、横向 cx 个格。均值 0，标准差约 1"""
    g = rng(seed).standard_normal((int(max(2, cy)) + 4, int(max(2, cx)) + 4)).astype('f4')
    a = cv2.resize(g, (int(w * g.shape[1] / max(2, cx)) + 1, int(h * g.shape[0] / max(2, cy)) + 1), interpolation=interp)
    oy, ox = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2; a = a[oy:oy + h, ox:ox + w]; return (a - a.mean()) / (a.std() + 1e-6)
def fbm(h, w, cells, seed, oct=5, rough=.55, stretch=1.):
    """分形噪声；cells=最粗一层横向格数；stretch>1 沿竖向拉长"""
    o = np.zeros((h, w), 'f4'); a = 1.
    for k in range(oct):
        cx = cells * 2 ** k; cy = cells * 2 ** k * h / w / stretch
        if cx > w / 1.5: break
        o += a * vnoise(h, w, cy, cx, seed + 17 * k); a *= rough
    return (o - o.mean()) / (o.std() + 1e-6)
def sstep(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def blur(a, s): return cv2.GaussianBlur(a, (0, 0), s) if s > .3 else a
def lerp(a, b, t): return a + (b - a) * (t[..., None] if a.ndim == 3 and np.ndim(t) == 2 else t)
def ph(name, kind='diff'):
    for e in ('jpg', 'png'):
        p = f'{PH}/{name}/{kind}.{e}'
        if os.path.exists(p):
            a = cv2.imread(p, cv2.IMREAD_UNCHANGED); m = 65535. if a.dtype == np.uint16 else 255.
            return (a[..., ::-1] if a.ndim == 3 else a).astype('f4') / m
    raise FileNotFoundError(name + kind)
def lum(a): return a @ np.array([.3, .59, .11], 'f4')
def save(name, a, bits=8, q=93):
    a = np.clip(a, 0, 1); p = f'{OUT}/{name}'
    if bits == 16: cv2.imwrite(p, (a * 65535 + .5).astype('u2'))
    else:
        b = (a * 255 + rng(1).random(a.shape[:2] + ((1,) if a.ndim == 3 else ()))).clip(0, 255).astype('u1'); b = b[..., ::-1] if b.ndim == 3 and b.shape[2] == 3 else (cv2.cvtColor(b, cv2.COLOR_RGBA2BGRA) if b.ndim == 3 else b)
        cv2.imwrite(p, b, [cv2.IMWRITE_JPEG_QUALITY, q] if p.endswith('jpg') else [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print('saved', p, a.shape, round(os.path.getsize(p) / 1e6, 2), 'MB')
def strokes(h, w, segs, ss=1):
    """画一组抗锯齿线段 (x0,y0,x1,y1,宽,值)，取最大"""
    im = np.zeros((h * ss, w * ss), 'f4')
    for (x0, y0, x1, y1, wd, v) in segs:
        t = np.zeros_like(im) if False else im; cv2.line(t, (int(x0 * ss * 8), int(y0 * ss * 8)), (int(x1 * ss * 8), int(y1 * ss * 8)), float(v), max(1, int(round(wd * ss))), cv2.LINE_AA, 3)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else im
def curve(im, pts, v, wd):
    p = (np.asarray(pts) * 8).astype('i4').reshape(-1, 1, 2); cv2.polylines(im, [p], False, float(v), max(1, int(round(wd))), cv2.LINE_AA, 3); return im
