#!/usr/bin/env python3
"""镜头路线生成器（总控的文件）。输出 camera.json（每帧手机位置、朝向、视角、身体位置）和 steps.json（落脚表）。
手机的动法：位置跟着人走（步子带来的起伏和左右晃），朝向是手在转（先慢后快再慢、到位略过头再回来），
防抖之后剩下的是低频漂移和一点点高频颤，不加剧烈抖动。只用 numpy。坐标见 DESIGN.md。"""
import json, math, numpy as np, os, sys
H = os.path.dirname(os.path.abspath(__file__)); FPS = 30; T = 46.0; N = int(T * FPS); SUB = 8      # 内部 240 Hz
dt = 1 / (FPS * SUB); t = np.arange(-1.0, T + 1.0, dt)
# ---- 走位（手机的水平位置）：秒, x, y ----
P = [(-1, 0, 4.52), (0, 0, 4.52), (2.6, .0, 4.53), (3.4, .03, 4.60), (4.3, .30, 4.74), (5.1, .84, 4.62), (5.9, 1.10, 4.02), (6.8, 1.04, 3.18), (7.7, .66, 2.30), (8.6, .30, 1.42), (9.4, .11, .66), (10.1, .05, .02),
     (10.8, .04, -.50), (11.5, .05, -.68), (12.5, .06, -.72), (13.2, .07, -1.05), (14.2, .13, -1.95), (15.2, .20, -2.95), (16.0, .26, -3.70), (16.8, .30, -4.22), (17.4, .31, -4.32), (18.6, .33, -4.38),
     (19.4, .40, -4.62), (20.4, .47, -4.86), (21.6, .55, -5.00), (22.8, .78, -5.26), (23.8, .86, -5.36), (24.9, .82, -5.32), (26.2, .74, -5.22), (27.6, .66, -5.20), (29.2, .55, -5.22), (30.6, .50, -5.24), (32.6, .48, -5.18),
     (33.6, .42, -4.62), (34.6, .32, -3.62), (35.6, .19, -2.55), (36.5, .09, -1.55), (37.2, .04, -.86), (37.9, .02, -.22), (38.5, .00, .32), (39.3, -.10, .95), (40.1, -.36, 1.36), (41.0, -.86, 1.60),
     (41.9, -1.42, 1.70), (42.8, -1.86, 1.75), (44.1, -2.05, 1.76), (46, -2.11, 1.762), (47, -2.11, 1.762)]
# ---- 看哪里：开始转, 转到位, 目标点 ----
G = [(-1, -1, ('a', 181, -21)), (1.6, 2.6, (.0, .1, 1.22)), (5.25, 6.05, (-2.15, 1.9, 1.22)), (7.05, 7.95, (.05, -.9, 1.0)), (8.3, 9.1, ('a', 179, -44)), (9.6, 10.6, (1.75, -7.0, 2.35)),
     (12.0, 13.2, (-3.35, -4.3, 1.25)), (13.95, 14.9, (.75, -7.4, 1.25)), (15.25, 16.45, ('a', 177, -70)), (18.5, 19.85, (1.85, -6.8, 3.0)), (21.9, 23.2, ('a', 128, 46)), (24.3, 25.3, ('a', 150, 33)),
     (26.2, 27.5, (6.2, -4.9, 1.35)), (27.75, 28.95, (4.9, .0, 1.65)), (29.15, 30.65, (-.45, .0, 1.78)), (33.3, 34.3, (.0, .1, 1.35)), (36.1, 36.95, ('a', 359, -36)), (37.85, 38.7, (-.25, 5.6, 1.25)),
     (40.15, 41.55, (-2.75, 1.80, 1.22)), (42.2, 43.3, (-4.45, 3.10, 1.02)), (44.5, 45.5, (-4.30, 2.85, 1.10))]
def minjerk(u): u = np.clip(u, 0, 1); return u ** 3 * (10 - 15 * u + 6 * u * u)
def pchip(tx, y, tq):
    tx = np.asarray(tx, float); y = np.asarray(y, float); h = np.diff(tx); d = np.diff(y) / h; m = np.zeros_like(y)
    for i in range(1, len(y) - 1):
        if d[i - 1] * d[i] > 0: w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    k = np.clip(np.searchsorted(tx, tq) - 1, 0, len(h) - 1); s = (tq - tx[k]) / h[k]
    return ((1 + 2 * s) * (1 - s) ** 2) * y[k] + s * (1 - s) ** 2 * h[k] * m[k] + s * s * (3 - 2 * s) * y[k + 1] + s * s * (s - 1) * h[k] * m[k + 1]
def smooth(x, sec):
    n = max(3, int(sec / dt) | 1); w = np.hanning(n + 2)[1:-1]; w /= w.sum(); return np.convolve(np.pad(x, n // 2, mode='edge'), w, 'valid')
def band(seed, f0, f1, slope, rms, n=60):
    r = np.random.default_rng(seed); f = np.exp(r.uniform(math.log(f0), math.log(f1), n)); a = f ** slope; ph = r.uniform(0, 2 * math.pi, n); x = (a[:, None] * np.sin(2 * math.pi * f[:, None] * t[None] + ph[:, None])).sum(0); return x / x.std() * rms
x = smooth(pchip([p[0] for p in P], [p[1] for p in P], t), .55); y = smooth(pchip([p[0] for p in P], [p[2] for p in P], t), .55)
floor = np.where(y > .1, .15, np.where(y > -.9, .12, 0.))       # 脚下的地面高度（屋里、阶沿、院子）
fl = smooth(floor, .42)
sit = 1 - minjerk((t - 3.25) / 1.25); lean = np.exp(-((t - 3.75) / .32) ** 2) * .035       # 坐着 1.07 高，站起来手机约 1.52
z = fl + 1.52 - sit * .45 - lean
# ---- 朝向 ----
def ang(tp):
    if tp[0] == 'a': return np.full_like(t, math.radians(90 - tp[1])), np.full_like(t, math.radians(tp[2]))
    dx, dy, dz = tp[0] - x, tp[1] - y, tp[2] - z; return np.arctan2(dy, dx), np.arctan2(dz, np.hypot(dx, dy))
yaw, pit = ang(G[0][2]); yaw = np.unwrap(yaw)
for a, b, tp in G[1:]:
    y2, p2 = ang(tp); y2 = np.unwrap(y2); d = np.angle(np.exp(1j * (y2 - yaw)))
    if a == 26.2 or a == 27.75 or a == 29.15: d = np.where(d < 0, d + 2 * math.pi, d)           # 从东边转（逆时针）
    w = minjerk((t - a) / (b - a)); over = .035 * np.where(t > b, np.exp(-(t - b) / .22) * np.sin((t - b) * 7.), 0) * (t > b)   # 到位后轻微过头再回
    yaw = np.unwrap(yaw + d * (w + over)); pit = pit + (p2 - pit) * (w + over)
yaw = smooth(yaw, .16); pit = smooth(pit, .16)
# ---- 步子 ----
off = .27 - .19 * minjerk((t - 15.2) / 1.0) * (1 - minjerk((t - 18.6) / 1.1)) + .07 * sit      # 手机比身体往前伸多少；低头拍脚时收回来
# 身体朝向单独给（眼睛和手会瞟，身子不跟着甩）：秒, 方位角
B = [(-1, 180), (3.3, 180), (4.4, 128), (5.2, 150), (6.0, 190), (7.0, 206), (8.2, 194), (9.4, 184), (14.0, 180), (15.5, 176), (18.6, 172), (20.0, 146), (25.8, 142), (27.3, 98), (28.6, 58), (30.4, 4), (32.5, -4), (38.4, -4), (39.6, -24), (40.6, -56), (41.8, -78), (43.0, -74), (47, -73)]
hy = smooth(np.radians(90 - pchip([b[0] for b in B], [b[1] for b in B], t)), .5); bx, by = smooth(x - np.cos(hy) * off, .4), smooth(y - np.sin(hy) * off, .4)
v = np.hypot(np.gradient(bx, dt), np.gradient(by, dt)); vs = smooth(v, .3); s = np.cumsum(v) * dt
steps = []; idx = lambda q: int(np.clip(round((q - t[0]) / dt), 0, len(t) - 1))
feet = {'L': None, 'R': None}
def footpos(i, side): a = hy[i]; k = .092 if side == 'L' else -.092; return [bx[i] - math.sin(a) * k, by[i] + math.cos(a) * k]
def put(side, t0, t1, i, yw=None): 
    p = footpos(i, side); g = .15 if p[1] > .1 else (.12 if p[1] > -.9 else 0.); a = (hy[i] if yw is None else yw) - math.pi / 2 + (.12 if side == 'L' else -.12)
    steps.append(dict(foot=side, t0=round(t0, 3), t1=round(t1, 3), p=[round(p[0], 4), round(p[1], 4), g], yaw=round(float(np.angle(np.exp(1j * a))), 4))); feet[side] = p
for sd in 'LR': i0 = idx(0); p = footpos(i0, sd); feet[sd] = p; steps.append(dict(foot=sd, t0=-1., t1=-.9, p=[round(p[0], 4), round(4.62, 4), .15], yaw=round(math.pi + (.12 if sd == 'L' else -.12), 4)))
side = 'R'; last = s[idx(3.6)]; tl = 3.6; q = 3.7
while q < T - .2:
    i = idx(q); sp = vs[i]; L = .30 + .30 * min(sp, 1.1)            # 步长随速度
    stray = max(math.dist(feet[a], footpos(i, a)) for a in 'LR'); turned = abs(np.angle(np.exp(1j * (hy[i] - hy[idx(tl)]))))
    if s[i] - last >= L and q - tl > .34 or (q - tl > .55 and (stray > .24 or turned > .5)):
        if math.dist(feet[side], footpos(i, side)) < math.dist(feet['L' if side == 'R' else 'R'], footpos(i, 'L' if side == 'R' else 'R')) - .05: side = 'L' if side == 'R' else 'R'
        ahead = idx(q + min(.18, .11 + .05 * sp)); d = .36 + .06 * (1 - min(sp, 1)); put(side, max(tl + .02, q - d), q, ahead); side = 'L' if side == 'R' else 'R'; last = s[i]; tl = q
    q += dt * 4
# ---- 步子带来的起伏 ----
td = np.array([k['t1'] for k in steps if k['t1'] > 0]); ph = np.interp(t, td, np.arange(len(td)), left=0, right=len(td) - 1.); amp = smooth(np.clip(vs / .95, 0, 1.15), .35)
sg = np.array([1 if k['foot'] == 'L' else -1 for k in steps if k['t1'] > 0]); s0 = sg[0]
bob = -np.cos(2 * math.pi * (ph - .10)) * .0135 * amp; sway = s0 * np.cos(math.pi * (ph - .12)) * .0125 * amp
jolt = np.zeros_like(t)
for k in td: u = t - k; jolt += np.where(u > 0, np.exp(-u / .075) * np.sin(2 * math.pi * 7.5 * u), 0) * np.interp(k, t, amp)
fx, fy = np.cos(yaw), np.sin(yaw); X = x - fy * sway + band(1, .08, .7, -1.2, .0045); Y = y + fx * sway + band(2, .08, .7, -1.2, .0045); Z = z + bob - jolt * .0016 + band(3, .15, .5, -.8, .003)
calm = .75 + .5 * amp; q1 = math.radians(1)
yaw_n = yaw + q1 * (band(4, .07, 1.1, -1.0, .42) * calm + s0 * np.sin(math.pi * (ph - .3)) * .34 * amp + band(5, 2., 9., -.9, .035))
pit_n = pit + q1 * (band(6, .07, 1.1, -1.0, .34) * calm + np.sin(2 * math.pi * (ph - .2)) * .22 * amp + jolt * .16 + band(7, 2., 9., -.9, .035))
rate = smooth(np.gradient(yaw, dt), .25); roll = q1 * (.7 + band(8, .05, .8, -1.1, .75) + s0 * np.cos(math.pi * (ph - .15)) * .38 * amp + band(9, 2., 8., -1., .03)) + np.clip(rate * .028, -.05, .05)
# ---- 输出 ----
def quat(yw, pt, rl):
    cy, sy, cp, sp = math.cos(yw), math.sin(yw), math.cos(pt), math.sin(pt); f = np.array([cy * cp, sy * cp, sp]); r = np.array([sy, -cy, 0.]); u = np.cross(r, f)
    c, s_ = math.cos(rl), math.sin(rl); r2 = c * r + s_ * u; u2 = -s_ * r + c * u; M = np.stack([r2, u2, -f], 1); w = math.sqrt(max(0, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
    if w > 1e-3: return [w, (M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w)]
    k = int(np.argmax(np.diag(M))); i, j, l = k, (k + 1) % 3, (k + 2) % 3; e = math.sqrt(max(1e-12, 1 + M[i, i] - M[j, j] - M[l, l])) * 2; o = [0.] * 4; o[0] = (M[l, j] - M[j, l]) / e; o[1 + i] = e / 4; o[1 + j] = (M[j, i] + M[i, j]) / e; o[1 + l] = (M[l, i] + M[i, l]) / e; return o
F = []; pq = None
for f in range(N):
    i = idx(f / FPS); Q = quat(yaw_n[i], pit_n[i], roll[i])
    if pq and sum(a * b for a, b in zip(pq, Q)) < 0: Q = [-a for a in Q]
    pq = Q; F.append(dict(p=[round(float(k), 5) for k in (X[i], Y[i], Z[i])], q=[round(float(k), 7) for k in Q], fov=74.0, b=[round(float(k), 4) for k in (bx[i], by[i], fl[i])], byaw=round(float(np.angle(np.exp(1j * (hy[i] - math.pi / 2)))), 4), sit=round(float(sit[i]), 4)))
def out(n, d): json.dump(d, open(f'{H}/{n}.tmp', 'w')); os.replace(f'{H}/{n}.tmp', f'{H}/{n}')
out('camera.json', dict(fps=FPS, frames=F, note='p 手机位置 q 世界四元数(w,x,y,z) fov 水平视角 b 身体(骨盆投影)位置 byaw 身体朝向(0=朝北,逆时针为正) sit 坐姿程度')); out('steps.json', steps)
if __name__ == '__main__':
    w = np.degrees(np.hypot(np.gradient(yaw_n, dt) * np.cos(pit_n), np.gradient(pit_n, dt))); k = (t >= 0) & (t < T); print('帧数', N, '步数', len(steps), '最快走速 %.2f m/s' % vs[k].max(), '转速 中位 %.0f 95%% %.0f 最大 %.0f 度/秒' % (np.median(w[k]), np.percentile(w[k], 95), w[k].max()))
    for q in range(0, int(T), 2): i = idx(q); print(f'{q:2d}s p=({X[i]:.2f},{Y[i]:.2f},{Z[i]:.2f}) yaw(方位角)={(90 - math.degrees(yaw[i])) % 360:.0f} pitch={math.degrees(pit[i]):.0f} v={vs[i]:.2f}')
    jj = np.where(w * k > 150)[0]; print('转得快的时刻', sorted({round(float(t[j]), 1) for j in jj}))
    print([(q_['foot'], q_['t1'], q_['p'][:2]) for q_ in steps if 15 < q_['t1'] < 21])
