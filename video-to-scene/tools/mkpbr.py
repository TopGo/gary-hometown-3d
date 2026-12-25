#!/usr/bin/env python3
"""把 Poly Haven 贴图整理成标准三张：assets/pbr/<名>_{base,orm,nor}.jpg。先在仓库根目录下好：python tools/ph.py tex 2k 名字
orm：R=AO G=粗糙度 B=金属度。mkpbr.py [名字…]（不写就全部，已有的跳过）；--size 2048
另外生成几套通用磨损底纹 grunge_*（自己算的，不是素材）。"""
import sys, os, glob, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[1]); S = f'{R}/../assets/ph/tex'; D = f'{R}/assets/pbr'; os.makedirs(D, exist_ok=True)
Q = [cv2.IMWRITE_JPEG_QUALITY, 90]
def rd(n, k, size, gray=False):
    f = [x for x in glob.glob(f'{S}/{n}/{k}.*') if x.endswith(('.jpg', '.png'))]
    if not f: return None
    im = cv2.imread(f[0], cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR); h, w = im.shape[:2]
    return im if w <= size else cv2.resize(im, (size, size * h // w), interpolation=cv2.INTER_AREA)
def one(n, size=2048):
    if os.path.exists(f'{D}/{n}_orm.jpg'): return n, 'skip'
    b = rd(n, 'diff', size)
    if b is None: return n, 'no diff'
    cv2.imwrite(f'{D}/{n}_base.jpg', b, Q); h, w = b.shape[:2]; f = lambda x, v: np.full((h, w), v, 'u1') if x is None else cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    ao, ro, me = f(rd(n, 'ao', size, True), 255), f(rd(n, 'rough', size, True), 180), f(rd(n, 'metal', size, True), 0)
    cv2.imwrite(f'{D}/{n}_orm.jpg', cv2.merge([me, ro, ao]), Q)
    nr = rd(n, 'nor', size); cv2.imwrite(f'{D}/{n}_nor.jpg', nr if nr is not None else np.full((8, 8, 3), (255, 128, 128), 'u1'), Q); return n, 'ok'
# ---------- 自己算的通用磨损底纹（可平铺） ----------
def tnoise(n, f, rng, oct=5, p=.5):
    """可平铺分形噪声 0-1"""
    out = np.zeros((n, n), 'f4'); a = 1; t = 0
    for o in range(oct):
        k = min(n, int(f * 2 ** o)); g = rng.random((k, k)).astype('f4'); g = np.pad(g, 2, mode='wrap'); z = n / k; m = cv2.resize(g, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); c = int(2 * z); out += a * m[c:c + n, c:c + n]; t += a; a *= p
    out /= t; return (out - out.min()) / (out.max() - out.min())
def nrm(h, k):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    v = np.dstack([-gx, gy, np.ones_like(h)]); v /= np.linalg.norm(v, axis=2, keepdims=True); return ((v * .5 + .5) * 255 + .5).astype('u1')[..., ::-1]
def grunge(name, base, rough, hei, k, metal=0.):
    if os.path.exists(f'{D}/{name}_orm.jpg'): return
    c = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype('u1'); b = c(base); b = cv2.merge([b] * 3) if b.ndim == 2 else b
    cv2.imwrite(f'{D}/{name}_base.jpg', b, Q); cv2.imwrite(f'{D}/{name}_orm.jpg', cv2.merge([c(np.full_like(rough, metal)), c(rough), np.full(rough.shape, 255, 'u1')]), Q); cv2.imwrite(f'{D}/{name}_nor.jpg', nrm(hei, k), Q)
def strokes(n, cnt, rng, lo, hi, amp=1., th=1, curve=.3):
    m = np.zeros((n, n), 'f4')
    for _ in range(cnt):
        l = rng.uniform(lo, hi); a = rng.uniform(0, np.pi * 2); x, y = rng.uniform(0, n, 2); P = []
        for t in np.linspace(0, 1, 9): P.append((x, y)); a += rng.normal(0, curve) / 3; x += np.cos(a) * l / 8; y += np.sin(a) * l / 8
        P = np.array(P); v = float(rng.uniform(.2, 1) * amp)
        for dx in (-n, 0, n):
            for dy in (-n, 0, n):
                q = P + (dx, dy)
                if q.max() < 0 or q.min() > n: continue
                cv2.polylines(m, [np.round(q * 8).astype('i4')], False, v, th, cv2.LINE_AA, 3)
    return m
def grunges(n=1024):
    r = np.random.default_rng(7); N = lambda f, o=5, p=.5: tnoise(n, f, r, o, p); fine = N(256, 2)
    sm = cv2.GaussianBlur(strokes(n, 260, r, 30, 160, .8, 14, .9), (0, 0), 7); sm /= sm.max()
    a, b = N(4), N(24)
    grunge('grunge_plastic', .93 + .07 * a - .05 * (b > .72) * (b - .72) * 4, .40 + .16 * a + .16 * sm + .05 * (fine - .5), fine, 1.2)      # 哑光塑料：细颗粒、手摸出来的油光
    sc = strokes(n, 420, r, 20, 260, 1, 1, .12)
    grunge('grunge_scratch', .95 + .05 * a - .10 * sc, .30 + .22 * b + .25 * sc + .1 * sm, -sc * .5 + fine * .1, 1.5)      # 亮面塑料、烤漆：细划痕
    du = np.clip(N(6) * 1.2 - .2, 0, 1); sp = (N(300, 1) > .86).astype('f4')
    grunge('grunge_dust', .86 + .10 * a + .06 * sp, np.clip(.55 + .3 * du + .1 * sp, 0, 1), fine * .5 + sp * .5, 1.)      # 落灰
    br = cv2.blur(r.random((n, n)).astype('f4'), (161, 1), borderType=cv2.BORDER_REFLECT); br = (br - br.min()) / (br.max() - br.min())
    grunge('grunge_brushed', .90 + .08 * br - .05 * sc, .24 + .18 * br + .14 * sm, br, 1.2, 1.)      # 拉丝金属
    ru = np.clip((N(10, 6, .6) - .56) * 5, 0, 1)
    grunge('grunge_metal', .93 + .06 * a - .3 * ru * b, .26 + .2 * a + .35 * ru + .1 * sm, -ru * .6 + fine * .1, 2., 1.)      # 旧钢、镀铬件
    yy, xx = np.mgrid[0:n, 0:n] / n * 2 * np.pi; w = np.maximum(np.sin(xx * 128) * (np.sin(yy * 128) > 0), -np.sin(yy * 128) * .9 * (np.sin(xx * 128) < 0)) * .5 + .5
    grunge('grunge_weave', .78 + .16 * w + .08 * a, .86 + .1 * a, w + fine * .3, 2.5)      # 平纹布（一格 1/128）
    kx = 48; ky = 64; u = (xx * kx / (2 * np.pi)) % 1; v = (yy * ky / (2 * np.pi)); vv = (v + np.abs(u - .5) * .9) % 1; kn = np.sin(np.pi * u * 2) ** 2 * (.35 + .65 * np.sin(np.pi * vv)); kn = np.abs(np.sin(np.pi * 2 * u)) ** .6 * (.4 + .6 * np.sin(np.pi * vv) ** .8)
    grunge('grunge_knit', .62 + .34 * kn + .06 * a, .92 + .06 * a, kn + fine * .25, 5.)      # 针织（一张 48 针 x 64 行）
    le = N(90, 3, .6); ce = 1 - np.clip(np.abs(le - .5) * 9, 0, 1)
    grunge('grunge_leather', .90 + .08 * a - .12 * ce, .42 + .14 * a + .2 * ce + .1 * sm, -ce, 1.6)      # 皮革、人造革
    fb = strokes(n, 2600, r, 12, 60, .6, 1, .8)
    grunge('grunge_paper', .95 + .04 * a - .035 * fb + .02 * b, .82 + .08 * a, fb * .4 + N(60, 3) * .8, .9)      # 纸
if __name__ == '__main__':
    a = sys.argv[1:]; sz = 2048
    if '--size' in a: i = a.index('--size'); sz = int(a[i + 1]); del a[i:i + 2]
    grunges(); ns = a or (sorted(os.listdir(S)) if os.path.isdir(S) else [])
    with ThreadPoolExecutor(4) as ex:
        for n, s in ex.map(lambda x: one(x, sz), ns):
            if s != 'skip': print(n, s)
