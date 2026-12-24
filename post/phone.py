#!/usr/bin/env python3
"""把渲染出来的干净线性 EXR 变成像手机录出来的 1080p30 视频。

  phone.py meter  <exr目录> ae.json [--plot ae.png]         测光：写 ae.json（每帧曝光、白平衡、ISO、快门）和同目录的 shutter.json。低清、隔几帧一张都行，缺的插值
  phone.py frames <exr目录> <png目录> [--ae ae.json] [-j 6]  逐帧手机化，多进程，断了能续（png 已在就跳过；参数变了自动重做）
  phone.py focus  post                                      只按机位算每帧对焦距离，写 post/focus.json（meter 也会顺带写）
  phone.py still  in.exr out.jpg [--ev +0.5] [--ae ae.json --frame 120]      单张
  phone.py encode <png目录> out.mp4 [--audio a.wav]          按手机码率压一份 + 20 MB 以内的发送版
  phone.py grab   out.mp4 <目录> --frames 30 410 960         从压好的视频里抽帧（看成片要看这个）
  phone.py look   <exr目录> out.jpg [--ae ae.json] [--every 30]              小图拼一张，看曝光和色调

每一步都在 params.json 里单独开关（on）和调强度，临时改动用 --set nr.luma=3 ae.key=0.2。只依赖 numpy、opencv、OpenEXR，python 3.10 以上。
顺序照真手机：（时域降噪）→ 镜头 → 眩光 → 曝光 → 传感器噪声 → 白平衡和色彩矩阵 → 降噪 → 局部色调 → 总曲线 → 锐化 → 8 位。帧号从 1 开始。"""
import os, sys, json, math, time, glob, re, argparse, hashlib, subprocess, shutil
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np, cv2, OpenEXR
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
F4 = np.float32
LUM = np.array([[.2126, .7152, .0722]], F4)      # 线性亮度
SW = np.array([[.25, .6, .15]], F4)              # 开方域里的“亮度”，降噪用

# ───────────────────────── 读写 ─────────────────────────
def read_exr(p):
    """HxWx3 float32，线性 Rec.709。能读 RGB / RGBA / 带层名的 Combined。"""
    with OpenEXR.File(str(p)) as f:
        ch = f.channels(); k = next((k for k in ('RGB', 'RGBA') if k in ch), None) or next((k for k in ch if k.endswith(('.RGB', '.RGBA', 'Combined'))), None)
        if k: a = np.asarray(ch[k].pixels)
        else: m = {q.split('.')[-1]: q for q in ch}; a = np.stack([np.asarray(ch[m[c]].pixels) for c in 'RGB'], -1)
        a = np.ascontiguousarray(a[..., :3], F4)
    if not np.isfinite(float(a.sum())): a = np.nan_to_num(a, nan=0., posinf=65504., neginf=0.)
    return np.maximum(a, 0, out=a)

def frame_no(p): m = re.findall(r'\d+', os.path.basename(p)); return int(m[-1]) if m else 0
def exr_list(d): return sorted((x for x in glob.glob(os.path.join(d, '*.exr')) if '.tmp' not in x), key=frame_no)
def load_json(p): return json.load(open(p, encoding='utf8'))
def load_params(p=None): return load_json(p or os.path.join(HERE, 'params.json'))
def merge(P, kv):
    """--set nr.luma=3 这样的临时改动"""
    for s in kv or []:
        k, v = s.split('=', 1); d = P; ks = k.split('.')
        for q in ks[:-1]: d = d[int(q)] if isinstance(d, list) else d[q]
        d[ks[-1]] = json.loads(v) if re.match(r'^([-\d\[{"]|true$|false$|null$)', v) else v
    return P
def atomic_json(p, o):
    with open(p + '.part', 'w', encoding='utf8') as f: json.dump(o, f, ensure_ascii=False, separators=(',', ':'))
    os.replace(p + '.part', p)

# ───────────────────────── 小工具 ─────────────────────────
def lum(x): return cv2.transform(x, LUM)
def box(x, r): return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)
def gau(x, s, b=cv2.BORDER_REFLECT_101): return cv2.GaussianBlur(x, (0, 0), s, borderType=b)
def small(x, w, h): return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
def big(x, w, h): return cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
def smooth(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def strips(h, n=90): return [slice(a, min(a + n, h)) for a in range(0, h, n)]

def self_guided(I, r, eps):
    """自引导滤波：平处抹平、边上放过。手机的亮度降噪大致就是这个脾气——边缘附近会留一圈没降掉的噪点。"""
    m = box(I, r); v = box(I * I, r); v -= m * m; np.maximum(v, 0, out=v); a = v / (v + eps); m -= a * m; o = box(a, r); o *= I; o += box(m, r); return o
def guided(G, C, r, eps):
    mg = box(G, r); vg = box(G * G, r) - mg * mg + eps; out = []
    for c in cv2.split(C): mc = box(c, r); a = (box(G * c, r) - mg * mc) / vg; out.append(box(a, r) * G + box(mc - a * mg, r))
    return cv2.merge(out)

def pchip(x, y, q):
    x, y = np.asarray(x, float), np.asarray(y, float); h = np.diff(x); d = np.diff(y) / h; m = np.zeros_like(x); w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; s = (d[1:] * d[:-1]) > 0
    m[1:-1][s] = (w1 + w2)[s] / (w1[s] / d[:-1][s] + w2[s] / d[1:][s]); m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1); t = (q - x[i]) / h[i]; t2, t3 = t * t, t * t * t
    return (2 * t3 - 3 * t2 + 1) * y[i] + (t3 - 2 * t2 + t) * h[i] * m[i] + (-2 * t3 + 3 * t2) * y[i + 1] + (t3 - t2) * h[i] * m[i + 1]

def srgb(x): return np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - .055)
def unsrgb(v): return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
def curve(x, P):
    """总曲线：线性（中灰 0.18）→ 码值 0..1。控制点是相对中灰的档数。"""
    T = P['tone']; ev = np.log2(np.maximum(x, 1e-7) / .18); e, c = np.array(T['ev']), np.array(T['code']); v = pchip(e, c, np.clip(ev, e[0], e[-1])); return np.clip(np.where(ev < e[0], c[0] * x / (.18 * 2. ** e[0]), v), 0, 1)
def ltm_ev(b, ls, P):
    """局部色调：底图在第 b 档的地方提或压几档。暗处的斜率 ls 由测光按画面反差给，提到一定深度就不提了，黑还是黑。"""
    M = P['ltm']; hi = math.log2(P['sensor']['clip'] / .18)
    if not M['on']: return b * 0
    up = ls * np.minimum(np.maximum(-b - M['pivot_lo'], 0), M['max_from']) * (1 - M['black_keep'] * smooth(-b, M['black_from'], M['black_to'])); return up - M['highlight'] * np.maximum(b - M['pivot_hi'], 0) * (1 - smooth(b, hi - M['white_from'], hi))

class Bank:
    """一大块预先算好的高斯噪声（已带去马赛克后的轻微相关），按种子取不同偏移和翻转，比每帧现算快得多。int8 存，1σ=32。"""
    def __init__(s, w, h, corr, seed=11):
        r = np.random.default_rng(seed); a = r.standard_normal((h + 509, w + 997, 3), dtype=F4); s.w, s.h = w, h
        if corr > .05: a = gau(a, corr)
        a *= 32 / a.std(); s.a = np.clip(np.rint(a), -127, 127).astype(np.int8)
    def get(s, seed):
        r = np.random.default_rng([seed, 77]); y, x = int(r.integers(0, 509)), int(r.integers(0, 997)); a = s.a[y:y + s.h, x:x + s.w]; f = r.random(2)
        if f[0] < .5: a = a[::-1]
        return a[:, ::-1] if f[1] < .5 else a

# ───────────────────────── 太阳在画面哪里 ─────────────────────────
class Cam:
    """scene/camera.json：每帧机位。用来知道太阳在画面的什么位置（被树叶挡掉多少另外从 EXR 里量）。"""
    def __init__(s, path, P):
        s.F = load_json(path)['frames']; a, e = math.radians(P['sun']['az']), math.radians(P['sun']['el']); s.S = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)]); s.n = len(s.F)
    def R(s, f): w, x, y, z = s.F[f - 1]['q']; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    def turn(s, a, b): return math.degrees(math.acos(max(-1., min(1., (float(np.trace(s.R(a).T @ s.R(b))) - 1) / 2)))) if 1 <= min(a, b) and max(a, b) <= s.n else 0.
    def sun(s, f, asp=9 / 16):
        if not 1 <= f <= s.n: return None
        v = s.R(f).T @ s.S
        if v[2] > -.05: return None
        k = .5 / math.tan(math.radians(s.F[f - 1]['fov'] / 2)); return .5 - k * v[0] / v[2], .5 + k * v[1] / v[2] / asp

def sun_measure(I, P, hint=None):
    """画面里太阳露出来多少。返回 [x, y, 露出比例]（坐标 0..1），没有就 None。hint 是按机位算的位置，只在它附近找，免得把灯、反光当太阳。"""
    G = P['glare']; h, w = I.shape[:2]; k = w / 1920.; x0, y0, x1, y1 = 0, 0, w, h
    if hint:
        r = int(90 * k) + 4; cx, cy = int(hint[0] * w), int(hint[1] * h); x0, x1, y0, y1 = max(0, cx - r), min(w, cx + r), max(0, cy - r), min(h, cy + r)
        if x1 - x0 < 2 or y1 - y0 < 2: return None
    Y = lum(np.ascontiguousarray(I[y0:y1, x0:x1])); m = Y > G['sun_min'] * (1. if hint else 25.)
    if not m.any(): return None
    f = np.where(m, Y, 0); t = float(f.sum()); ys, xs = np.nonzero(m); wt = f[ys, xs]; x = float((xs * wt).sum() / t + .5 + x0) / w; y = float((ys * wt).sum() / t + .5 + y0) / h
    c = (1 + ((x - .5) * 2 * .7536) ** 2 + ((y - .5) * 1.125 * .7536) ** 2) ** 1.5; return [x, y, min(t / k / k / (G['sun_flux'] * c), 1.)]

# ───────────────────────── 时域降噪 ─────────────────────────
_low = {}
def indoor(fr, P): return float(smooth(fr['ev'], *P['indoor_ev']))      # 曝光提到多少档算在屋里：黑位抬高、时域降噪、暗部颗粒都看它
def low_log(path, I=None):
    """1/4 尺寸的对数图，按路径缓存（一个进程连着做一段，邻帧只读一次）"""
    if path not in _low:
        if I is None: I = read_exr(path)
        while len(_low) > 14: _low.pop(next(iter(_low)))
        _low[path] = cv2.log(small(I, I.shape[1] // 4, I.shape[0] // 4) + F4(1e-4))
    return _low[path]
def calm(I, src, near, P, dark=0.):
    """渲染在暗墙、暗角上会一帧亮一帧暗（采样不够加降噪冒泡）。手机有时域降噪，不会这样。前后各取几帧，用光流对齐，只处理低频亮度，细节和真的运动不碰。
    dark=0（室外）：只在变化很小的地方拉到平均值，影子和叶子在动的地方不管。dark=1（屋里）：以前后几帧的中位数为准，单独一帧跳出去的整块拉回来。镜头转得快的时候不做（看不出闪，对齐也不可靠）。"""
    T = P['calm']
    if not T['on'] or not near or (dark <= 0 and not T['outdoor']): return I
    L0 = low_log(src, I); h, w = L0.shape[:2]; k = w / 480.; hp = lambda L: (lambda y: np.clip((y - gau(y, 10 * k)) * 60 + 128, 0, 255).astype(np.uint8))(gau(lum(L), .8)); g0 = hp(L0); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); yy, xx = np.mgrid[0:h, 0:w].astype(F4); D = [np.zeros_like(L0)]
    for q in near:
        L = low_log(q)
        if L.shape != L0.shape: continue
        f = dis.calc(g0, hp(L), None)
        if float(np.median(np.abs(f))) > T['max_px'] * k: continue
        f = gau(f, 2.5 * k); X, Y = xx + f[..., 0], yy + f[..., 1]; d = cv2.remap(L, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - L0; d[(X < 0) | (Y < 0) | (X > w - 1) | (Y > h - 1)] = 0
        e = gau(np.abs(lum(d) - gau(lum(d), T['sigma'] * k)), T['sigma'] * k); d = gau(d, T['sigma'] * k); d *= np.exp(-(e / T['edge']) ** 2)[..., None]; D.append(d)      # e 大 = 这里有对不齐的边，不信它
    if len(D) < 3: return I
    D = np.stack(D); y = np.stack([lum(d) for d in D]); c = np.median(y, 0) * F4(dark); wt = np.exp(-((y - c) / T['tau']) ** 2); o = (D * wt[..., None]).sum(0) / wt.sum(0)[..., None]; o = np.clip(gau(o.astype(F4), k), -T['limit'], T['limit']); return I * cv2.exp(big(o, I.shape[1], I.shape[0]))

# ───────────────────────── 一台手机 ─────────────────────────
class Phone:
    def __init__(s, P, w=1920, h=1080):
        s.P, s.w, s.h = P, w, h; s.k = w / 1920.; L, S = P['lens'], P['sensor']; s.bank = Bank(w, h, S['corr_px'] * s.k)
        y, x = np.mgrid[0:h, 0:w].astype(F4); cx, cy = (w - 1) / 2, (h - 1) / 2; R = math.hypot(cx, cy); dx, dy = (x - cx) / R, (y - cy) / R; r2 = dx * dx + dy * dy
        if L['on']:      # 畸变 + 横向色差：三个通道各一张映射表（定点，快一倍）
            k = L['distort']; ca = L['ca_px'] * s.k / R; g = (1 + k * r2) / (1 + max(k, 0) + abs(ca) + .0003)
            s.maps = [cv2.convertMaps((dx * g * (1 + c) * R + cx).astype(F4), (dy * g * (1 + c) * R + cy).astype(F4), cv2.CV_16SC2) for c in (ca, 0., -ca * .8)]
            s.soft = (L['soft_center'] + (L['soft_corner'] - L['soft_center']) * smooth(r2, .2, 1.05)).astype(F4)[..., None]
        s.vig = np.exp2(-(L['vignette_ev'] if L['on'] else 0) * r2 ** 1.15).astype(F4)[..., None]; s.lsc = (1 + S['corner'] * r2 ** 1.5).astype(F4)[..., None] / 32      # 四角被阴影校正抬过，噪点更多；1/32 是 Bank 的刻度
        C = np.array(S['ccm'], float); C /= C.sum(1, keepdims=True); s.ccm = C; s.icm = np.linalg.inv(C)
        # 总曲线：下标是 sqrt(x/x_max) 的 14 位，值是码值
        s.n = 16383; s.lut = curve(np.linspace(0, 1, s.n + 1) ** 2 * P['tone']['x_max'], P).astype(F4)

    def lens(s, I):
        if not s.P['lens']['on']: return I
        I = cv2.merge([cv2.remap(c, a, b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for c, (a, b) in zip(cv2.split(I), s.maps)]); np.maximum(I, 0, out=I); b = gau(I, 1. * s.k); b -= I; b *= s.soft; I += b; return I

    def refocus(s, I, fr):
        """渲染没开景深时的替代：对焦没跟上的那几帧，整个画面虚一下，视角跟着呼吸一点点。渲染里已经按 focus.json 开了景深就关掉它。"""
        F = s.P['focus']; r = min(fr.get('blur', 0.), F['max_px']) / 2 * s.k
        if not F['post'] or r < .35: return I
        n = int(math.ceil(r)) * 2 + 1; y, x = np.mgrid[0:n, 0:n] - n // 2; K = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(F4); z = 1 + F['breath'] * r / s.k; I = cv2.warpAffine(I, np.array([[z, 0, s.w / 2 * (1 - z)], [0, z, s.h / 2 * (1 - z)]]), (s.w, s.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101); return cv2.filter2D(I, -1, K / K.sum(), borderType=cv2.BORDER_REFLECT_101)

    def handblur(s, I, fr):
        """防抖稳住了画面，稳不住曝光那一刻的手抖：屋里快门长，画面会一阵一阵地发虚。"""
        B = s.P['shake']; L = B['px'] * fr['shutter'] * 50 * s.k
        if not B['on'] or L < .25: return I
        r = np.random.default_rng([fr['f'] // 3, 5]); r2 = np.random.default_rng([fr['f'] // 3 + 1, 5]); t = (fr['f'] % 3) / 3; a = r.normal(size=2) * (1 - t) + r2.normal(size=2) * t; v = a * L * .75; n = 9; K = np.zeros((n, n), F4)
        for u in np.linspace(-.5, .5, 25):
            x, y = np.clip(v * u, -3.9, 3.9) + n // 2; i, j = int(x), int(y); fx, fy = x - i, y - j
            for a_, b_, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): K[j + b_, i + a_] += wt
        return cv2.filter2D(I, -1, K / K.sum(), borderType=cv2.BORDER_REFLECT_101)

    def glare(s, I, fr):
        """每个亮处都往外漏一点光（门口发亮就靠它）；太阳露出来时再加周围一团晕，局部发灰。"""
        G = s.P['glare']
        if not G['on']: return I
        w4, h4 = s.w // 4, s.h // 4; q = small(I, w4, h4); np.minimum(q, G['cap'], out=q); lost = 0.; add = np.zeros_like(q)
        for sig, wt in zip(G['bloom_px'], G['bloom_w']):
            wt *= G['strength']; f = max(1, int(sig * s.k / 12)); t = small(q, max(8, w4 // f), max(5, h4 // f)) if f > 1 else q; t = gau(t, sig * s.k / 4 / f, cv2.BORDER_CONSTANT if sig > 150 else cv2.BORDER_REPLICATE); add += wt * (big(t, w4, h4) if f > 1 else t); lost += wt
        sun = fr.get('sun')
        if sun and G['sun_on'] and sun[2] > .002: add += s.sunflare(sun, w4, h4)
        I = I * F4(1 - lost); I += big(add, s.w, s.h); return I

    def sunflare(s, sun, w, h):
        G = s.P['glare']; sx, sy, v = sun[0] * w, sun[1] * h, float(sun[2]) ** G['sun_gamma'] * G['sun_strength']; u = w / 1920.; y, x = np.mgrid[0:h, 0:w].astype(F4); X, Y = (x + .5 - sx) / u, (y + .5 - sy) / u; r2 = X * X + Y * Y; o = np.zeros((h, w, 3), F4); tint = np.array(G['sun_tint'], F4)
        o += (sum(a / (1 + r2 / (r0 * r0)) ** p for a, r0, p in G['halo']) + G['veil'])[..., None] * tint; r = np.sqrt(r2)
        for ang, a, wid, ln in G['streaks']:      # 镜头上抹开的指纹油：很短很淡的几根光芒
            c, si = math.cos(math.radians(ang)), math.sin(math.radians(ang)); o += (a * np.exp(-(np.abs(Y * c - X * si) / (wid * (1 + r / 300))) ** 1.3) / (1 + (X * c + Y * si) ** 2 / (ln * ln)))[..., None] * tint
        for k, rad, a, col, soft in G['ghosts']:     # 鬼影：太阳关于画面中心的对称点，淡绿小点
            gx, gy = (.5 - k * (sun[0] - .5)) * w, (.5 - k * (sun[1] - .5)) * h; o += (a * (1 - smooth(np.hypot(x + .5 - gx, y + .5 - gy) / u, rad * (1 - soft), rad * (1 + soft)))).astype(F4)[..., None] * np.array(col, F4)
        return o * F4(v)

    def sensor(s, x, fr):
        """曝光 → 散粒噪声和读出噪声（线性域，相机自己的色彩空间）→ 白平衡 → 三个通道裁到同一高度（顶掉的地方才是纯白，不带色）→ 色彩矩阵 → 开方域的亮度 Y（全尺寸）和色度 C（半尺寸）。按条带算，省缓存。"""
        S = s.P['sensor']; iso = fr['iso']; g2 = S['gain'] ** 2; a = S['shot'] * iso / 50. * g2; kc = np.array(S['chan'], F4); A = (a * kc).astype(F4); B = ((S['read_e'] * S['shot'] * iso / 50.) ** 2 * g2 * kc * kc).astype(F4); M1 = (s.icm * 2. ** fr['ev']).astype(F4); M2 = s.ccm.astype(F4); wb = np.array(fr['wb'], F4)
        n = fr['f']; z0, z1 = s.bank.get(n * 131), s.bank.get((n - 1) * 131); rho = S['temporal']; w0 = 1 / math.sqrt(1 + rho * rho); w1 = rho * w0; h2, w2 = s.h // 2, s.w // 2; Y = np.empty((s.h, s.w), F4); C = np.empty((h2, w2, 3), F4); c0 = F4(s.C0); clip = F4(S['clip'] * min(1., float(wb.min())))
        for q in strips(s.h):
            v = cv2.transform(x[q] * s.vig[q], M1); np.maximum(v, 0, out=v)
            if S['on']: z = z0[q].astype(F4); z *= F4(w0); z += z1[q] * F4(w1); z *= s.lsc[q]; t = v * A; t += B; z *= cv2.sqrt(t); v += z
            v *= wb; np.minimum(v, clip, out=v); v = cv2.transform(v, M2); v += c0; np.maximum(v, 0, out=v); v = cv2.sqrt(v); Y[q] = cv2.transform(v, SW); a_ = slice(q.start // 2, q.stop // 2); C[a_] = small(v, w2, a_.stop - a_.start)
        C -= small(Y, w2, h2)[..., None]; return Y, C
    C0 = 2e-4

    def denoise(s, Y, C, fr):
        """散粒噪声在开方域是常数，所以阈值只跟 ISO 走：光够的时候几乎不抹，ISO 上去了才抹（暗处细纹理跟着糊掉），色度在 1/8 尺寸上糊得更狠，再留一点慢慢爬的低频色斑。"""
        N, S = s.P['nr'], s.P['sensor']; sg = math.sqrt(S['shot'] * fr['iso'] / 50.) * S['gain'] / 2; h2, w2 = C.shape[:2]
        if N['on']:
            e = (N['luma'] * sg + N['floor']) * (N['bright'] + (1 - N['bright']) * float(smooth(math.log2(fr['iso']), math.log2(N['iso'][0]), math.log2(N['iso'][1])))); Y1 = self_guided(Y, 2, e * e); Y1 = self_guided(Y1, 5, (e * N['wide']) ** 2); Y1 += (Y - Y1) * F4(N['keep']); Y = Y1
            w4, h4 = w2 // 2, h2 // 2; q = guided(small(Y, w4, h4), small(C, w4, h4), 3, N['chroma_eps']); q = big(q, w2, h2); k = float(np.clip(N['chroma'] * (fr['iso'] / 200.) ** .3, 0, 1)); q -= C; q *= F4(k); C = C + q
        if N['blotch'] > 0:      # 降噪压不掉的低频色斑：隔几帧一个关键场，中间插值
            for gw, gh, T, a in ((60, 34, 9, .8), (120, 68, 6, .6)):
                j, t = divmod(fr['f'], T); f = [np.random.default_rng([gw, k]).standard_normal((gh, gw, 3), dtype=F4) for k in (j, j + 1)]; t = t / T * math.pi / 2; g = (f[0] * math.cos(t) + f[1] * math.sin(t)) * np.array([1., .4, 1.15], F4) * F4(a * N['blotch'] * sg)
                g -= cv2.transform(g, SW)[..., None]      # 只留颜色，不许带亮度，不然墙会跟着一闪一闪
                C = C + cv2.resize(g, (w2, h2), interpolation=cv2.INTER_CUBIC)
        return Y, C

    def tone(s, Y, C, fr):
        """局部色调（1/8 尺寸上算底图，边上留一点点光晕）+ 总曲线。返回 0..1 的码值图。
        黑位（floor）：真手机的暗角是一片暗但不是死黑，屋里落在 6–14/255，室外 3 左右。"""
        M, T = s.P['ltm'], s.P['tone']; f0 = T['floor'][0] + (T['floor'][1] - T['floor'][0]) * indoor(fr, s.P); lut = s.lut; bp = fr.get('bp', 0.)
        if bp > 1e-4: lut = srgb(np.minimum(np.maximum(unsrgb(lut) - bp, 0) * .26 / (.26 - bp), 1)).astype(F4)      # 自动黑场：整幅没有暗部时压一点灰
        lut = np.sqrt(lut * lut + (F4(f0) * (1 - lut)) ** 2); L = cv2.log(np.maximum(Y * Y - F4(s.C0), F4(2e-6))); L *= F4(1.442695); L += F4(2.473931); w, h = s.w // 8, s.h // 8; g = small(L, w, h); r = max(3, int(M['radius'] * w)); m = box(g, r); va = np.maximum(box(g * g, r) - m * m, 0); a = va / (va + M['eps']); b = m - a * m
        A, B = big(box(a, r), s.w, s.h), big(box(b, r), s.w, s.h); L *= A; L += B; L += 16; L *= F4(4095 / 24.); np.clip(L, 0, 4095, out=L); G = np.exp2(ltm_ev(np.linspace(-16, 8, 4096), fr.get('ls', s.P['ltm']['shadow']), s.P) / 2).astype(F4)[L.astype(np.uint16)]; K = s.P['color']
        if K['on']: k = np.clip((C[..., 2] - C[..., 0]) * F4(8.), 0, 1); k *= C[..., 2] > 0; k *= F4(K['blue'] - 1); k += 1; k *= F4(K['sat']); C = C * k[..., None]      # 整体提一点饱和，蓝天多提一点
        C = big(C, s.w, s.h); hp = F4(T['hue_keep']); sc = F4(s.n / math.sqrt(T['x_max'])); o = np.empty((s.h, s.w, 3), F4); c0 = F4(s.C0)
        for q in strips(s.h):
            y = np.maximum(Y[q], F4(.004)); v = y[..., None] + C[q]; np.maximum(v, 0, out=v); ge = (G[q] * sc * (1 - c0 / (2 * y * y + c0)))[..., None]; v *= ge; np.minimum(v, s.n, out=v); c = lut[v.astype(np.uint16)]
            if hp > 0:       # 一部分按亮度走，免得高光和饱和色偏得太狠
                yy = y * ge[..., 0]; k = lut[np.minimum(yy, s.n).astype(np.uint16)] / np.maximum(yy, 1); t = v * k[..., None]; t -= c; t *= hp; c += t
            o[q] = c
        return o

    def finish(s, v, fr):
        """锐化：只动亮度，暗处收着，上下冲都限幅，出一道细白边。然后落到 8 位。"""
        H = s.P['sharpen']
        if H['on']:
            Y = cv2.transform(v, np.array([[.299, .587, .114]], F4)); b1 = gau(Y, H['r1'] * s.k); d = Y - b1; c = H['core'] * (1 + H['core_iso'] * math.log2(max(fr['iso'], 50) / 50)); q = d * d; q /= q + F4(c * c); d *= q; d *= F4(H['a1'])
            if H['a2'] > 0: t = big(gau(small(Y, s.w // 2, s.h // 2), H['r2'] * s.k / 2), s.w, s.h); np.subtract(Y, t, out=t); t *= F4(H['a2']); d += t
            if H['grain'] > 0:      # 降噪抹完剩下的颗粒，暗处最明显，比像素粗一点
                g = gau(s.bank.get(fr['f'] * 977 + 5)[..., 1].astype(F4), .75 * s.k); g *= (1.25 - np.clip(Y, .25, 1.)) * F4(H['grain'] / 255 / 32 * 1.9 * math.sqrt(min(fr['iso'], 800) / 240)); v += g[..., None]
            k = np.clip((Y - F4(.05)) * F4(1 / .27), 0, 1); k *= F4(1 - H['dark']); k += F4(H['dark']); d *= k; u, n = F4(H['lim_up']), F4(H['lim_dn']); d = np.where(d > 0, d / (1 + d / u), d / (1 - d / n)); v += d[..., None]
        v *= 255; return cv2.convertScaleAbs(np.maximum(v, 0, out=v))

    def run(s, I, fr):
        fr = dict(fr, iso=fr['iso'] * s.P['sensor']['iso_k'])      # 噪点按这个倍数后的 ISO 算（照真机暗部校过），写在 ae.json 里的是物理值
        if I.shape[:2] != (s.h, s.w): I = cv2.resize(I, (s.w, s.h), interpolation=cv2.INTER_AREA if I.shape[1] > s.w else cv2.INTER_CUBIC); np.maximum(I, 0, out=I)
        x = s.glare(s.handblur(s.refocus(s.lens(I), fr), fr), fr); Y, C = s.sensor(x, fr); del x; Y, C = s.denoise(Y, C, fr); return s.finish(s.tone(Y, C, fr), fr)

# ───────────────────────── 测光 ─────────────────────────
GW, GH = 32, 18
def stats(job):
    """一帧的测光数据：32×18 格的线性平均色、太阳露出多少、最暗 5% 的亮度"""
    p, P, hint = job; I = read_exr(p); q = np.percentile(small(lum(I), 480, 270), 5); return frame_no(p), small(np.minimum(I, 40.), GW, GH), sun_measure(I, P, hint), float(q)

def center_weight(A):
    """三张权重：中央加权平均测光；只看正中的高光保护；全画面平均"""
    y, x = np.mgrid[0:GH, 0:GW]; x = (x + .5) / GW - .5; y = (y + .5) / GH - .5 - A['center_y']; f = lambda sx, sy, p: (lambda w: w / w.sum())(p + np.exp(-.5 * ((x / sx) ** 2 + (y / sy) ** 2))); return f(*A['sigma'], A['pedestal']), f(*A['hot_sigma'], 0), np.full((GH, GW), 1. / GH / GW)

def scene_log(g, W): return float((np.log2(g @ LUM[0] + 1e-5) * W[0]).sum())
def meter_err(g, ev, A, W):
    """按当前曝光看这一帧，离目标差几档。跟真机一样量的是伽马后的平均码值，过曝的格子只知道“满了”，所以很亮时要分几步才压得下来。
    正中间要是一大块过曝（对着门、窗），再额外往下压；过曝的只在边上就不管——低头看桌子时门口就让它白着。
    到了室外，天空顶掉的面积大了也往下收一点。"""
    X = g @ LUM[0] * 2. ** ev; key = A['key'] * 2. ** (A['key_slope'] * min(scene_log(g, W) - A['key_ref'], 0.)); m = float((np.minimum(X, 1.) ** .45 * W[0]).sum()); e = math.log2(key ** .45 / max(m, 1e-3)) / .45
    hot = float((W[1] * smooth(X, *A['hot'])).sum()); e -= A['hot_pull'] * float(smooth(hot, *A['hot_area']))
    sky = float((W[2] * smooth(X, 2., 5.)).sum()); e -= A['sky_pull'] * float(smooth(sky, *A['sky_area'])) * float(smooth(scene_log(g, W), -6.5, -4.5)); return float(np.clip(e, -A['err_max'], A['err_max']))
def ceiling(g, A, W):
    """屋里最多提到几档。整间都暗（看堂屋、灶间）就停在 ev_max，让角落和屋顶黑着；画面里还有一块门窗的亮光时放宽一点，不然逆光的桌面看不清。"""
    Y = g @ LUM[0]; b = float((W[0] * (Y > A['bright_from'])).sum()); return A['ev_max'] + A['ev_more'] * float(smooth(b, *A['bright_area']))
def settle(g, A, W, ev=3.):
    top = ceiling(g, A, W)
    for _ in range(60): ev += .5 * meter_err(g, ev, A, W)
    return float(np.clip(ev, A['ev_min'], top))

def program(ev, A):
    """曝光量 → 快门和 ISO：先放长快门到 1/100，再到 1/50，然后抬 ISO，最后放到 1/30（50 Hz 地区防频闪）。"""
    need = A['fnum'] ** 2 * 12.5 / (.18 * A['nits_per_unit'] / 2. ** ev); pts = A['program']; q = [math.log2(t * i) for t, i in pts]; z = float(np.clip(math.log2(need), q[0], q[-1])); j = int(np.clip(np.searchsorted(q, z) - 1, 0, len(q) - 2)); u = (z - q[j]) / (q[j + 1] - q[j]); t = 2 ** (math.log2(pts[j][0]) * (1 - u) + math.log2(pts[j + 1][0]) * u); return t, 2. ** z / t

def awb(g, ev, A, W):
    """白平衡（log2 增益 r,g,b）：找画面里亮而没顶掉、近灰的面（白粉墙、水泥地）往中性拉，只拉一部分；对着门口时主要听外面的光。"""
    Y = g @ LUM[0]; X = Y * 2. ** ev; lin = math.log2(float((np.minimum(Y, 1.) * W[0]).sum()) + 1e-6); k = float(smooth(lin, A['wb_dark'], A['wb_bright'])); c = np.array(A['wb_in']) * (1 - k) + np.array(A['wb_out']) * k
    w = (W[0] * np.sqrt(np.minimum(X, 1.)) * (1 - smooth(X, 2., 5.)))[..., None] + 1e-9; q = np.zeros(3)
    for _ in range(4): x = g * 2. ** -q; mx = x.max(-1, keepdims=True) + 1e-9; v = w * np.exp(-((mx - x.min(-1, keepdims=True)) / mx / A['wb_near']) ** 2); m = (g / (Y[..., None] + 1e-7) * v).sum((0, 1)) + 1e-9; q = np.log2(m / m[1])
    return c - (A['wb_gray_in'] * (1 - k) + A['wb_gray_out'] * k) * np.clip(q, -1.2, 1.2)
def shadow_lift(g, ev, P, W):
    """局部色调的暗部提亮斜率。平时小；又有大片暗又有一块很亮（屋里对着门、正面看门洞）时多提一些；树下仰头、叶子缝里全是顶掉的天时提得最多，不然叶子一团黑。真手机多帧合成就是这个效果。"""
    M = P['ltm']; b = np.log2(g @ LUM[0] * 2. ** ev / .18 + 1e-6); s = lambda w, x, lo, hi: float((w * smooth(x, lo, hi)).sum()); h = float(smooth(min(s(W[0], -b, 2., 4.5) * M['hdr_dark'], s(W[0], b, .6, 2.) * M['hdr_bright']), .08, .45))
    leaf = float(smooth(min(s(W[0], -b, .3, 2.) * 1.5, s(W[1], b, 3.3, 4.3) * 4), .1, .6)) * float(smooth(scene_log(g, W), -6.5, -4.5)); return M['shadow'] + (M['shadow_hdr'] - M['shadow']) * h + (M['shadow_leaf'] - M['shadow']) * leaf
def black_point(p5, g, ev, ls, P):
    """最暗 5% 的地方在成片里大概是多少码值，比目标亮出来的部分减掉一部分（低头看地、满幅都有天光时画面会发灰，手机会自动压黑场）。返回在显示线性域里减多少。"""
    B = P['black']; x = p5 * 2. ** ev + B['veil'] * float(np.minimum(g @ LUM[0] * 2. ** ev, 12.).mean()); b = math.log2(max(x, 1e-6) / .18); c = float(curve(np.array([x * 2. ** float(ltm_ev(np.array([b + B['base']]), ls, P)[0])]), P)[0]); return min(max(float(unsrgb(np.array(c)) - unsrgb(np.array(B['target'] / 255.))), 0.) * B['amount'], B['max']) if B['on'] else 0.
def wb_gain(c): w = 2. ** np.asarray(c, float); return w / (w @ LUM[0])

def ae_solve(R, P, total=0):
    """R 是 stats 的结果列表，按帧号排好。闭环自动曝光：看到的是几帧前的画面，隔几帧算一次，有死区，二阶跟随，会轻微过冲。缺帧按对数插值，头尾不够就保持。"""
    nums, grids, suns = [r[0] for r in R], [r[1] for r in R], [r[2] for r in R]; A = P['ae']; fps = P['fps']; W = center_weight(A); N = max(total, nums[-1]); P5 = np.exp(np.interp(np.arange(1, N + 1), nums, np.log(np.maximum([r[3] for r in R], 1e-6)))); idx = np.array(nums); lg = np.log2(np.maximum(np.stack(grids), 1e-6)).reshape(len(nums), -1); G = np.empty((N, lg.shape[1]), F4)
    for c in range(lg.shape[1]): G[:, c] = np.interp(np.arange(1, N + 1), idx, lg[:, c])
    G = (2. ** G).reshape(N, GH, GW, 3); dt = 1. / fps; sm = max(1, A['stat_smooth']); ev = settle(G[0], A, W); top = ceiling(G[0], A, W); lat = A['latency']; vel = 0.; tgt = ev; hist = [ev] * (lat + 2); act = False; hold = 0; wb = awb(G[0], ev, A, W); ls = shadow_lift(G[0], ev, P, W); bp = black_point(P5[0], G[0], ev, ls, P); out = []; S = {n: s for n, s in zip(nums, suns)}
    for i in range(N):
        j = max(0, i - lat); g = G[max(0, j - sm + 1):j + 1].mean(0)
        if i % A['tick'] == 0:
            used = hist[-1 - lat]; top += (ceiling(g, A, W) - top) * .12; want = float(np.clip(used + A['gain'] * meter_err(g, used, A, W), A['ev_min'], top)); far = abs(want - ev)
            if not act: hold = hold + 1 if far > A['dead'] else 0; act = hold >= A['confirm'] or far > A['jump']
            if act:
                tgt = want
                if far < A['done'] and abs(vel) < .2: act = False; hold = 0; tgt = ev
        w0 = 2 * math.pi * (A['freq_down'] if tgt < ev else A['freq_up'])
        for _ in range(4): vel += (w0 * w0 * (tgt - ev) - 2 * A['damping'] * w0 * vel) * dt / 4; vel = float(np.clip(vel, -A['rate_down'], A['rate_up'])); ev += vel * dt / 4
        hist.append(ev); wb = wb + (awb(G[max(0, i - A['wb_delay'])], ev, A, W) - wb) * (1 - math.exp(-dt / A['wb_tau'])); t, iso = program(ev, A); s = S.get(i + 1); ls += (shadow_lift(G[i], ev, P, W) - ls) * (1 - math.exp(-dt / .4)); bp += (black_point(P5[i], G[i], ev, ls, P) - bp) * (1 - math.exp(-dt / .5))
        out.append({'f': i + 1, 'ev': round(ev, 4), 'wb': [round(float(v), 4) for v in wb_gain(wb)], 'iso': round(iso, 1), 'shutter': round(t, 6), 'ls': round(ls, 4), 'bp': round(bp, 5), 'sun': [round(v, 4) for v in s] if s else None})
    return out

def frame_ae(g, sun, p5, P, add=0., f=1):
    A = P['ae']; W = center_weight(A); ev = settle(g, A, W) + add; t, iso = program(ev, A); ls = shadow_lift(g, ev, P, W); return {'f': f, 'ev': ev, 'wb': [float(v) for v in wb_gain(awb(g, ev, A, W))], 'iso': iso, 'shutter': t, 'ls': ls, 'bp': black_point(p5, g, ev, ls, P), 'sun': sun}

# ───────────────────────── 对焦 ─────────────────────────
def scene_dist(o, d):
    """画面中央那一小块离镜头多远：按 DESIGN.md 的墙、地、桌子、院墙、树冠粗略求交，够自动对焦用。"""
    best = np.full(len(d), 40.); near = lambda t, m: np.where(m & (t > .05) & (t < best), t, best); door = lambda p: (np.abs(p[:, 0]) < .75) & (p[:, 2] < 2.4); win = lambda p: (p[:, 0] > -4.7) & (p[:, 0] < -3.4) & (p[:, 2] > 1.05) & (p[:, 2] < 2.15); gap = lambda p: (p[:, 1] > 1.25) & (p[:, 1] < 2.15) & (p[:, 2] < 2.15); no = lambda p: np.zeros(len(p), bool)
    for ax, c, lo, hi, hole in ((2, .15, (-6, .1), (6, 6.4), no), (0, 2.1, (.2, 0), (6.4, 4), no), (0, -2.19, (.2, 0), (6.4, 4), gap), (1, 6.36, (-6, 0), (6, 4), no), (1, .12, (-6, .1), (6, 3), lambda p: door(p) | win(p)), (0, -5.76, (.2, 0), (6.4, 4), no), (1, 2.9, (-5.4, .1), (-3.5, 1.), no), (2, .97, (-.53, 3.27), (.43, 4.23), no),
                              (2, 0., (-6.4, -9.5), (6.4, 0), no), (1, -9.5, (-6.4, 0), (6.4, 2.2), no), (0, 6.4, (-9.5, 0), (0, 2.2), no), (0, -6.4, (-9.5, 0), (0, 2.2), no), (1, -3.5, (-4.4, .4), (-2.6, 1.7), no)):
        with np.errstate(all='ignore'): t = (c - o[ax]) / d[:, ax]; p = o + d * t[:, None]
        u, v = [i for i in range(3) if i != ax]; best = near(t, np.isfinite(t) & (p[:, u] > lo[0]) & (p[:, u] < hi[0]) & (p[:, v] > lo[1]) & (p[:, v] < hi[1]) & ~hole(p))
    q = o - np.array([2.1, -6.7, 3.6]); b = d @ q; h = b * b - (q @ q - 2.1 ** 2); t = -b - np.sqrt(np.maximum(h, 0)) + .35; return near(np.maximum(t, .8), (h > 0) & (-b + np.sqrt(np.maximum(h, 0)) > 0))

def focus_solve(cam, P):
    """自动对焦：在屈光度（1/米）上跟，慢半拍，远近差得多时拉过头再回来一次。返回逐帧 [对焦距离 m, 画面中央失焦的弥散圆直径 px@1080p]。"""
    A, dt = P['focus'], 1. / P['fps']; g = np.array([(x, y) for x in (-.09, -.045, 0, .045, .09) for y in (-.06, -.02, .02, .06)]); V = np.column_stack([g[:, 0] * 2, g[:, 1] * 2, -np.ones(len(g))]); V /= np.linalg.norm(V, axis=1, keepdims=True); T = []
    for f in range(1, cam.n + 1): T.append(1 / np.percentile(scene_dist(np.array(cam.F[f - 1]['p']), V @ cam.R(f).T), A['pct']))
    T = np.array(T); T = np.array([np.median(T[max(0, i - 4):i + 1]) for i in range(len(T))]); D = T[0]; tgt = D; vel = 0.; hold = 0; out = []; w = 2 * math.pi * A['freq']
    for i in range(len(T)):
        want = T[max(0, i - A['latency'])]; off = abs(want - tgt); hold = hold + 1 if off > A['dead'] else 0
        if hold >= A['confirm']: tgt = want; hold = 0 if off < .02 else hold
        for _ in range(4): vel += (w * w * (tgt - D) - 2 * A['damping'] * w * vel) * dt / 4; D += vel * dt / 4
        out.append((1 / min(max(D, .03), 6.), abs(D - T[i]) * A['px_per_dpt']))
    return out

# ───────────────────────── 命令 ─────────────────────────
def pool(n): import multiprocessing as mp; return mp.get_context('spawn').Pool(n)
def get_cam(P, path=None):
    p = path or os.path.join(HERE, P.get('camera') or ''); return Cam(p, P) if os.path.isfile(p) else None

def cmd_meter(a):
    P = merge(load_params(a.params), a.set); L = exr_list(a.exr); t0 = time.time(); cam = get_cam(P, a.cam); total = a.total or (cam.n if cam else 0)
    if not L: raise SystemExit('没有 exr：' + a.exr)
    J = [(p, P, cam.sun(frame_no(p)) if cam else None) for p in L]
    if a.jobs > 1:
        with pool(a.jobs) as p: R = p.map(stats, J, chunksize=8)
    else: R = [stats(j) for j in J]
    R.sort(key=lambda r: r[0]); fr = ae_solve(R, P, total); fc = focus_solve(cam, P) if cam else []; [f.update(foc=round(q[0], 4), blur=round(q[1], 3)) for f, q in zip(fr, fc)]; save_ae(a.out, fr, P, a.exr); fc and save_focus(os.path.dirname(os.path.abspath(a.out)), fc, P); e = [f['ev'] for f in fr]; print(f'{len(L)} 张测光，写出 {len(fr)} 帧，{time.time() - t0:.1f}s -> {a.out}  EV {min(e):.2f}..{max(e):.2f}')
    if a.plot: plot_ae(fr, a.plot, P['fps'], R)

def save_focus(d, fc, P): atomic_json(os.path.join(d, 'focus.json'), {'note': 'focus[k]=第 k+1 帧对焦距离（米），给 cam.data.dof.focus_distance；fstop 给 cam.data.dof.aperture_fstop（按 36mm 传感器折算）', 'fstop': P['focus']['fstop'], 'focus': [round(q[0], 4) for q in fc]})
def cmd_focus(a):
    P = merge(load_params(a.params), a.set); cam = get_cam(P, a.cam)
    if not cam: raise SystemExit('找不到 camera.json')
    fc = focus_solve(cam, P); os.makedirs(a.out, exist_ok=True); save_focus(a.out, fc, P); print(f'{len(fc)} 帧 -> {a.out}/focus.json'); print(' '.join(f'{i / P["fps"]:.0f}s:{fc[i][0]:.1f}m' for i in range(0, len(fc), P['fps'])))

def save_ae(out, fr, P, src):
    atomic_json(out, {'fps': P['fps'], 'src': os.path.abspath(src), 'frames': fr}); s = [f['shutter'] for f in fr]
    atomic_json(os.path.join(os.path.dirname(os.path.abspath(out)), 'shutter.json'), {'fps': P['fps'], 'note': 'shutter[k]=第 k+1 帧快门占一帧时长的比例（直接给 Blender motion_blur_shutter）；sec=秒；angle=快门角度', 'shutter': [round(t * P['fps'], 5) for t in s], 'sec': s, 'angle': [round(360 * t * P['fps'], 2) for t in s]})

def plot_ae(fr, p, fps, R=None):
    W, H = 1600, 640; im = np.full((H, W, 3), 24, np.uint8); n = len(fr); X = lambda i: int(60 + i * (W - 80) / max(n - 1, 1)); ev = np.array([f['ev'] for f in fr]); lo, hi = math.floor(ev.min()) - .5, math.ceil(ev.max()) + .5
    def line(v, y0, y1, a, b, col): cv2.polylines(im, [np.array([(X(i), int(np.clip(y1 - (x - a) / (b - a) * (y1 - y0), y0, y1))) for i, x in enumerate(v)])], False, col, 1, cv2.LINE_AA)
    for k in range(int(math.ceil(lo)), int(hi) + 1): y = int(320 - (k - lo) / (hi - lo) * 300); cv2.line(im, (60, y), (W - 20, y), (50, 50, 50), 1); cv2.putText(im, f'{k:+d}EV', (6, y + 4), 0, .4, (160, 160, 160), 1)
    for s in range(0, int(n / fps) + 1): x = X(min(s * fps, n - 1)); cv2.line(im, (x, 20), (x, H - 20), (44, 44, 44), 1); cv2.putText(im, f'{s}', (x + 2, H - 6), 0, .4, (160, 160, 160), 1)
    line(ev, 20, 320, lo, hi, (80, 220, 255)); line([math.log2(f['iso']) for f in fr], 340, 460, 5, 12, (120, 255, 120)); line([math.log2(f['shutter']) for f in fr], 340, 460, -13, -4, (255, 160, 90))
    for c, col in ((0, (90, 90, 255)), (2, (255, 120, 80))): line([f['wb'][c] / f['wb'][1] for f in fr], 480, 620, .7, 1.3, col)
    for t, y in (('EV', 34), ('ISO 32..4096 (green)  shutter 1/8192..1/16 s (blue)', 354), ('WB r/g (red)  b/g (blue)  0.7..1.3', 494)): cv2.putText(im, t, (70, y), 0, .45, (230, 230, 230), 1)
    cv2.imwrite(p, im)

PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE]
if hasattr(cv2, 'IMWRITE_PNG_FILTER'): PNG += [cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_UP]
_ph = {}
def work(job):
    P, src, dst, fr, hint, near = job; t = time.time(); I = read_exr(src); I = calm(I, src, near, P, indoor(fr, P)); key = json.dumps(P, sort_keys=True)
    if key not in _ph: _ph.clear(); _ph[key] = Phone(P, *P['size'])
    fr = dict(fr, sun=sun_measure(I, P, hint) or (fr.get('sun') if hint is None else None)); o = _ph[key].run(I, fr); tmp = dst[:-4] + '.part.png'; cv2.imwrite(tmp, o[..., ::-1], PNG); os.replace(tmp, dst); return os.path.basename(dst), time.time() - t

def cmd_frames(a):
    P = merge(load_params(a.params), a.set); L = exr_list(a.exr); os.makedirs(a.out, exist_ok=True); cam = get_cam(P, a.cam); ae = a.ae
    if not L: raise SystemExit('没有 exr：' + a.exr)
    if not ae:
        ae = os.path.join(a.out, 'ae.json')
        if not os.path.exists(ae): cmd_meter(argparse.Namespace(params=a.params, set=a.set, exr=a.exr, out=ae, jobs=a.jobs, cam=a.cam, total=0, plot=os.path.join(a.out, 'ae.png')))
    F = {f['f']: f for f in load_json(ae)['frames']}; tag = hashlib.md5((json.dumps(P, sort_keys=True) + open(ae, encoding='utf8').read()).encode()).hexdigest()[:12]; tp = os.path.join(a.out, '.phone_tag'); old = open(tp).read() if os.path.exists(tp) else ''; redo = bool(old) and old != tag and not a.keep
    if redo: print('参数或曝光变了，已有的 png 全部重做（--keep 可保留）')
    lo, hi = min(F), max(F); jobs = []; byn = {frame_no(p): p for p in L}; K = P['calm']['frames']
    for p in L:
        n = frame_no(p); d = os.path.join(a.out, f'f{n:05d}.png')
        if redo and os.path.exists(d): os.remove(d)
        if (a.start and n < a.start) or (a.end and n > a.end) or (os.path.exists(d) and os.path.getsize(d) > 0 and not a.force): continue
        jobs.append((P, p, d, dict(F[min(max(n, lo), hi)], f=n), cam.sun(n) if cam else None, [byn[n + q] for q in range(-K, K + 1) if q and n + q in byn and (not cam or cam.turn(n, n + q) < P['calm']['max_deg'])]))
    open(tp, 'w').write(tag); print(f'{len(L)} 帧，要做 {len(jobs)}，{a.jobs} 进程', flush=True); t0 = time.time(); ts = []
    if not jobs: return
    def tell(i, t):
        ts.append(t)
        if (i + 1) % 50 == 0 or i + 1 == len(jobs): print(f'  {i + 1}/{len(jobs)}  每帧 {np.median(ts):.2f}s  已用 {time.time() - t0:.0f}s', flush=True)
    if a.jobs == 1: [tell(i, work(j)[1]) for i, j in enumerate(jobs)]
    else:
        with pool(min(a.jobs, len(jobs))) as p: [tell(i, t) for i, (_, t) in enumerate(p.imap_unordered(work, jobs, chunksize=max(1, min(24, len(jobs) // (a.jobs * 3) or 1))))]

def cmd_still(a):
    P = merge(load_params(a.params), a.set); I = read_exr(a.exr); cam = get_cam(P, a.cam) if a.frame else None; hint = cam.sun(a.frame) if cam else None; n, g, sun, p5 = stats((a.exr, P, hint))
    if a.ae: fr = dict({f['f']: f for f in load_json(a.ae)['frames']}[a.frame or n]); fr['ev'] += a.ev; fr['sun'] = sun
    else: fr = frame_ae(g, sun, p5, P, a.ev, a.frame or 1)
    w, h = (I.shape[1], I.shape[0]) if a.native else P['size']; ph = Phone(P, w, h); t = time.time(); o = ph.run(I, fr); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); cv2.imwrite(a.out, o[..., ::-1], PNG if a.out.endswith('.png') else [cv2.IMWRITE_JPEG_QUALITY, a.q])
    print('IMG', a.out, f"ev {fr['ev']:+.2f} iso {fr['iso']:.0f} 1/{1 / fr['shutter']:.0f}s wb {np.round(fr['wb'], 3).tolist()} sun {np.round(fr['sun'], 3).tolist() if fr['sun'] else None} {time.time() - t:.2f}s")

def look1(job):
    P, e, fr, hint, (w, h) = job; cv2.setNumThreads(1); I = read_exr(e); n = frame_no(e); _, g, sun, p5 = stats((e, P, hint)); fr = dict(fr, sun=sun) if fr else frame_ae(g, sun, p5, P, 0, n); key = json.dumps(P, sort_keys=True) + str(w)
    if key not in _ph: _ph.clear(); _ph[key] = Phone(P, w, h)
    b = _ph[key].run(I, fr)[..., ::-1].copy(); Y = b @ np.array([.114, .587, .299]); q = np.percentile(Y, [1, 5, 50, 95, 99]).astype(int); t = f"{(n - 1) / P['fps']:.1f}s f{n} EV{fr['ev']:+.1f} iso{fr['iso']:.0f} 1/{1 / fr['shutter']:.0f} m{Y.mean():.0f} p{'/'.join(map(str, q))} clip{(Y > 250).mean() * 100:.0f}%"; cv2.rectangle(b, (0, 0), (w, 14), (0, 0, 0), -1); cv2.putText(b, t, (3, 11), 0, .36, (0, 255, 255), 1, cv2.LINE_AA); return b, t
def cmd_look(a):
    """小尺寸拼图：看曝光和色调，每格写时间、EV、ISO、快门、码值分位"""
    P = merge(load_params(a.params), a.set); L = exr_list(a.exr)[::a.every]; cam = get_cam(P, a.cam); F = {f['f']: f for f in load_json(a.ae)['frames']} if a.ae else {}; L = [x for x in L if not a.frames or frame_no(x) in a.frames]; J = [(P, e, F.get(frame_no(e)), cam.sun(frame_no(e)) if cam else None, (a.width, a.width * 9 // 16)) for e in L]
    if a.jobs > 1:
        with pool(a.jobs) as p: R = p.map(look1, J, chunksize=2)
    else: R = [look1(j) for j in J]
    B = [r[0] for r in R]; B += [B[0] * 0] * (-len(B) % a.cols); cv2.imwrite(a.out, np.vstack([np.hstack(B[i:i + a.cols]) for i in range(0, len(B), a.cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print('\n'.join(r[1] for r in R)); print('IMG', a.out)

# ───────────────────────── 压缩 ─────────────────────────
def ffmpeg():
    for p in (os.environ.get('FFMPEG'), shutil.which('ffmpeg')):
        if p and os.path.exists(p): return p
    raise SystemExit('找不到 ffmpeg，设环境变量 FFMPEG')

def feed(L, args, fps, size):
    """png → 原始帧走管道给 ffmpeg（本机这份 ffmpeg 没有 png 解码器）"""
    c = [ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}', '-r', str(fps), '-i', '-'] + args; p = subprocess.Popen(c, stdin=subprocess.PIPE)
    for f in L: p.stdin.write(cv2.imread(f).tobytes())
    p.stdin.close()
    if p.wait(): raise SystemExit('ffmpeg 失败：' + ' '.join(c))

def cmd_encode(a):
    P = merge(load_params(a.params), a.set); E = P['encode']; L = sorted(glob.glob(os.path.join(a.png, 'f*.png')), key=frame_no); L = [x for x in L if '.part' not in x]; fps = a.fps or P['fps']
    if not L: raise SystemExit('没有 png：' + a.png)
    h, w = cv2.imread(L[0]).shape[:2]; col = ['-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']; t0 = time.time(); aud = a.audio and os.path.exists(a.audio); dur = len(L) / fps; base = a.out[:-4] if a.out.endswith('.mp4') else a.out; cam = base + '_cam.mp4'
    gap = [frame_no(y) for x, y in zip(L, L[1:]) if frame_no(y) != frame_no(x) + 1]
    if gap: print(f'注意：帧号不连续，{len(gap)} 处，第一处在 {gap[0]}')
    # 第一遍：手机硬件编码器的脾气——码率给够，但没有心理视觉优化、参考帧少、GOP 固定一秒
    feed(L, (['-i', a.audio] if aud else []) + col + ['-c:v', 'libx264', '-profile:v', 'high', '-preset', 'fast', '-b:v', f"{E['cam_mbps']}M", '-maxrate', f"{E['cam_mbps'] * 1.25}M", '-bufsize', f"{E['cam_mbps']}M", '-g', str(round(fps)), '-bf', '1', '-refs', '1', '-x264-params', 'psy=0:aq-mode=0:trellis=0:me=hex:subme=4:weightp=0:mbtree=0'] + (['-c:a', 'aac', '-b:a', '192k', '-shortest'] if aud else []) + ['-movflags', '+faststart', cam], fps, (w, h)); print(f'手机码率版 {cam} {os.path.getsize(cam) / 1e6:.1f} MB {os.path.getsize(cam) * 8e-6 / dur:.1f} Mbps {time.time() - t0:.0f}s', flush=True)
    # 第二遍：发出去要转一手，从上面那份再压，两遍码率控制
    ab = 128 if aud else 0; vb = (a.max_mb * .965 * 8000 / dur) - ab; log = base + '_2pass'; ff = ffmpeg(); vb = min(vb, E['send_max_kbps']); sc = ['-vf', f"scale=-2:{E['send_height']}:flags=lanczos"] if E.get('send_height') and E['send_height'] != h else []
    com = sc + ['-c:v', 'libx264', '-profile:v', 'high', '-preset', E['send_preset'], '-b:v', f'{vb:.0f}k', '-maxrate', f'{vb * 1.9:.0f}k', '-bufsize', f'{vb * 3:.0f}k', '-g', '60', '-pix_fmt', 'yuv420p', '-passlogfile', log]
    subprocess.check_call([ff, '-v', 'error', '-y', '-i', cam] + com + ['-pass', '1', '-an', '-f', 'null', os.devnull]); subprocess.check_call([ff, '-v', 'error', '-y', '-i', cam] + com + ['-pass', '2'] + (['-c:a', 'aac', '-b:a', f'{ab}k'] if aud else ['-an']) + ['-movflags', '+faststart', base + '.mp4'])
    for x in glob.glob(log + '*'): os.remove(x)
    print(f'发送版 {base}.mp4 {os.path.getsize(base + ".mp4") / 1e6:.1f} MB {vb / 1000:.2f} Mbps  共 {time.time() - t0:.0f}s')

def cmd_grab(a):
    """从压好的视频里抽帧看：手机码率压过以后还像不像，要看这个，别看 png"""
    c = cv2.VideoCapture(a.mp4); os.makedirs(a.out, exist_ok=True); want = set(a.frames); n = 0
    while want:
        ok, b = c.read(); n += 1
        if not ok: break
        if n in want: cv2.imwrite(os.path.join(a.out, f'f{n:05d}.jpg'), b, [cv2.IMWRITE_JPEG_QUALITY, 95]); want.discard(n)
    print('抽了', len(a.frames) - len(want), '帧 ->', a.out)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest='cmd', required=True)
    def add(n, *pos):
        p = sp.add_parser(n); [p.add_argument(x) for x in pos]; p.add_argument('--params'); p.add_argument('--set', nargs='*', default=[]); p.add_argument('--cam', help='camera.json，默认 params 里的 camera'); p.add_argument('-j', '--jobs', type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2))); return p
    p = add('meter', 'exr', 'out'); p.add_argument('--plot'); p.add_argument('--total', type=int, default=0, help='写出多少帧，默认跟 camera.json 一样')
    p = add('frames', 'exr', 'out'); p.add_argument('--ae'); p.add_argument('--start', type=int); p.add_argument('--end', type=int); p.add_argument('--force', action='store_true'); p.add_argument('--keep', action='store_true')
    p = add('focus', 'out')
    p = add('still', 'exr', 'out'); p.add_argument('--ev', type=float, default=0.); p.add_argument('--ae'); p.add_argument('--frame', type=int, default=0); p.add_argument('--native', action='store_true'); p.add_argument('-q', type=int, default=93)
    p = add('encode', 'png', 'out'); p.add_argument('--audio'); p.add_argument('--max-mb', type=float, default=19.5); p.add_argument('--fps', type=float, default=0, help='隔帧预览时用，比如每 2 帧一张就写 15')
    p = add('look', 'exr', 'out'); p.add_argument('--ae'); p.add_argument('--every', type=int, default=1); p.add_argument('--frames', type=int, nargs='*'); p.add_argument('--cols', type=int, default=4); p.add_argument('--width', type=int, default=640)
    p = add('grab', 'mp4', 'out'); p.add_argument('--frames', type=int, nargs='+', required=True, help='第几帧，从 1 数')
    a = ap.parse_args(); globals()['cmd_' + a.cmd](a)
if __name__ == '__main__': main()
