"""面条：一根根弯曲的细管按先后落下、互相压住（高度图堆叠），看不见的删掉。单位毫米，原点=桶底中心。→ tex/hero/noodle.npz（V, F, UV）"""
import numpy as np, sys
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
rng = np.random.default_rng(7); R0 = 1.28; SOUP = 74.; N = 260; C = N // 2; cell = .5      # 高度图 130mm，0.5mm 一格
H = np.full((N, N), SOUP - 1.9); yy, xx = np.mgrid[:N, :N]; gx, gy = (xx - C) * cell, (yy - C) * cell
CX, CY = -3., 3.      # 面堆偏一边，另一边露汤
wall = lambda z: 52.5 + .185 * z - 1.2
k = int(3.2 / cell); oy, ox = np.mgrid[-k:k + 1, -k:k + 1]; od = np.hypot(ox, oy) * cell; FT = od < R0 * 1.15
def curve(L, om, wl, p, th, lim, steer=.10):
    """正弦生成曲线：波纹面。方向慢慢乱走，出圈就拐回来"""
    ds = .5; n = int(L / ds); P = np.zeros((n, 2)); q = np.array(p, float); g = th; ph = rng.uniform(0, 6.28); dr = 0; w1 = wl
    for i in range(n):
        dr = dr * .985 + rng.normal(0, .010); g += dr * .5; d = q - (CX, CY); r = np.hypot(*d)
        if r > lim * .72: t = np.arctan2(-d[1], -d[0]); g += steer * ((t - g + np.pi) % (2 * np.pi) - np.pi) * min(1, (r / lim - .72) * 4) * .6
        w1 += (wl * (1 + .35 * np.sin(i * ds / 31 + ph)) - w1) * .05; ph += 2 * np.pi * ds / w1; a = g + om * (1 + .22 * np.sin(i * ds / 47 + 2 * ph / 9)) * np.sin(ph); q = q + ds * np.array((np.cos(a), np.sin(a))); P[i] = q
    return P
def drop(P, stiff=2.6):
    """落到高度图上，返回 z；边落边更新，自己压自己也算"""
    n = len(P); Z = np.zeros(n); CH = 10; lag = 60; ix = np.clip((P[:, 0] / cell + C).round().astype(int), k, N - k - 1); iy = np.clip((P[:, 1] / cell + C).round().astype(int), k, N - k - 1); raw = np.zeros(n)
    def upd(a, b):
        for i in range(a, b): s = np.s_[iy[i] - k:iy[i] + k + 1, ix[i] - k:ix[i] + k + 1]; q = np.where(od < R0, Z[i] + np.sqrt(np.maximum(R0 ** 2 - od ** 2, 0)), -1e9); H[s] = np.maximum(H[s], q)
    done = 0
    for a in range(0, n, CH):
        b = min(n, a + CH)
        for i in range(a, min(n, b + 12)): raw[i] = (H[iy[i] - k:iy[i] + k + 1, ix[i] - k:ix[i] + k + 1][FT]).max()
        lo = max(0, a - 24); seg = raw[lo:min(n, b + 12)]; m = gaussian_filter1d(maximum_filter1d(seg, 7), stiff * 2); m = np.maximum(m, seg - .9); Z[a:b] = (m + R0 * .12)[a - lo:b - lo]
        if a: Z[a - 4:a + 4] = gaussian_filter1d(Z[max(0, a - 12):a + 12], 2.5)[(a - 4) - max(0, a - 12):(a + 4) - max(0, a - 12)][:len(Z[a - 4:a + 4])]
        if a - lag > done: upd(done, a - lag); done = a - lag
    upd(done, n); return Z
S = []
def add(P):
    z = drop(P); z = gaussian_filter1d(z, 2.); r = np.hypot(P[:, 0], P[:, 1]); lim = wall(z) - R0; f = np.minimum(1, lim / np.maximum(r, 1e-6)); S.append(np.column_stack([P * f[:, None], z]))
for i in range(28):      # 底下几层铺满，上面往中间收
    t = i / 27; lim = 57 - 15 * t ** 1.3; a = rng.uniform(0, 6.28); r = lim * np.sqrt(rng.random()) * .85; add(curve(rng.uniform(200, 380), rng.uniform(1.15, 1.75), rng.uniform(20, 30), (CX + r * np.cos(a), CY + r * np.sin(a)), rng.uniform(0, 6.28), lim))
for i in range(4): a = rng.uniform(0, 6.28); r = 30 * np.sqrt(rng.random()); add(curve(rng.uniform(70, 150), rng.uniform(1.6, 1.95), rng.uniform(17, 23), (CX + r * np.cos(a), CY + r * np.sin(a)), rng.uniform(0, 6.28), 34))
# 裁：看不见的段（上面盖了一层半以上）去掉，再抽稀到 ~2.2mm 一节
V, F, UV, NR = [], [], [], []; NS = 7; tot = 0; step = 4
for q in S:
    ix = np.clip((q[:, 0] / cell + C).round().astype(int), 3, N - 4); iy = np.clip((q[:, 1] / cell + C).round().astype(int), 3, N - 4); top = np.min([H[iy + a, ix + b] for a, b in ((0, 0), (0, 2), (0, -2), (2, 0), (-2, 0))], 0); vis = (q[:, 2] + R0 > top - .25) & (q[:, 2] + R0 > SOUP - .1); vis = maximum_filter1d(vis.astype(int), 33) > 0; i = 0; n = len(q)
    while i < n:
        if not vis[i]: i += 1; continue
        j = i
        while j < n and vis[j]: j += 1
        p = q[i:j:step]; i = j; m = len(p)
        if m < 4: continue
        T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); Nn = np.cross(T, (0, 0, 1.)); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True); B = np.cross(T, Nn); b0 = len(V); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) + rng.uniform(0, 100); ww = np.interp(L, np.arange(0, 700, 9.), rng.uniform(.88, 1.14, 78))
        for a in range(m):
            for c in range(NS): an = 2 * np.pi * (c + .5) / NS; NR.append(Nn[a] * np.cos(an) + B[a] * np.sin(an)); V.append(p[a] + (Nn[a] * np.cos(an) * 1.10 + B[a] * np.sin(an) * .92) * R0 * ww[a] * (.75 if a in (0, m - 1) else 1))
        hv = lambda v: np.clip((V[v][2] - (SOUP - 1.)) / 15., .02, .98)
        for a in range(m - 1):
            for c in range(NS): c2 = (c + 1) % NS; f = (b0 + a * NS + c, b0 + a * NS + c2, b0 + (a + 1) * NS + c2, b0 + (a + 1) * NS + c); F.append(f); UV += [((L[a] + 1.4 * c) / 62, hv(f[0])), ((L[a] + 1.4 * (c + 1)) / 62, hv(f[1])), ((L[a + 1] + 1.4 * (c + 1)) / 62, hv(f[2])), ((L[a + 1] + 1.4 * c) / 62, hv(f[3]))]
        tot += m
V = np.array(V, 'f8'); sq = lambda z: np.where(z - SOUP < 7, z, SOUP + 7 + 10 * (1 - np.exp(-(z - SOUP - 7) / 10))); V[:, 2] = sq(V[:, 2]); H = sq(H); print('段', tot, '三角', len(F) * 2, 'z', V[:, 2].min(), V[:, 2].max()); np.savez_compressed(__import__('pathlib').Path(__file__).resolve().parents[1] / 'tex/hero/noodle.npz', V=(V / 1000).astype('f4'), NR=np.array(NR, 'f4'), F=np.array(F, 'i4'), UV=np.array(UV, 'f4'), H=(H[::4, ::4] / 1000).astype('f4'))
