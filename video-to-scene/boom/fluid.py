"""烟火解算（Warp，显卡上跑）。交错网格、MacCormack 平流、带固体面的多重网格预条件共轭梯度压力解。
标量打包成 vec4：x 温度(0–1)、y 燃料（只为画面，没有单位）、z 黑烟、w 灰土。长度单位米，格子坐标 = (世界 − 原点)/dx。"""
import warp as wp, numpy as np, math
wp.config.quiet = True
F3 = wp.array3d(dtype=float); V4 = wp.array3d(dtype=wp.vec4); V3 = wp.array3d(dtype=wp.vec3)
@wp.func
def s1(f: wp.array3d(dtype=float), x: float, y: float, z: float):
    nx = f.shape[0] - 1; ny = f.shape[1] - 1; nz = f.shape[2] - 1
    x = wp.clamp(x, 0., float(nx) - .001); y = wp.clamp(y, 0., float(ny) - .001); z = wp.clamp(z, 0., float(nz) - .001); i = int(x); j = int(y); k = int(z); a = x - float(i); b = y - float(j); c = z - float(k)
    return ((f[i, j, k] * (1. - a) + f[i + 1, j, k] * a) * (1. - b) + (f[i, j + 1, k] * (1. - a) + f[i + 1, j + 1, k] * a) * b) * (1. - c) + ((f[i, j, k + 1] * (1. - a) + f[i + 1, j, k + 1] * a) * (1. - b) + (f[i, j + 1, k + 1] * (1. - a) + f[i + 1, j + 1, k + 1] * a) * b) * c
@wp.func
def s4(f: wp.array3d(dtype=wp.vec4), x: float, y: float, z: float):
    nx = f.shape[0] - 1; ny = f.shape[1] - 1; nz = f.shape[2] - 1
    x = wp.clamp(x, 0., float(nx) - .001); y = wp.clamp(y, 0., float(ny) - .001); z = wp.clamp(z, 0., float(nz) - .001); i = int(x); j = int(y); k = int(z); a = x - float(i); b = y - float(j); c = z - float(k)
    return ((f[i, j, k] * (1. - a) + f[i + 1, j, k] * a) * (1. - b) + (f[i, j + 1, k] * (1. - a) + f[i + 1, j + 1, k] * a) * b) * (1. - c) + ((f[i, j, k + 1] * (1. - a) + f[i + 1, j, k + 1] * a) * (1. - b) + (f[i, j + 1, k + 1] * (1. - a) + f[i + 1, j + 1, k + 1] * a) * b) * c
@wp.func
def vel(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float), p: wp.vec3): return wp.vec3(s1(u, p[0], p[1] - .5, p[2] - .5), s1(v, p[0] - .5, p[1], p[2] - .5), s1(w, p[0] - .5, p[1] - .5, p[2]))
@wp.func
def back(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float), p: wp.vec3, h: float): m = p - vel(u, v, w, p) * (.5 * h); return p - vel(u, v, w, m) * h
@wp.func
def lim1(f: wp.array3d(dtype=float), x: float, y: float, z: float, val: float):
    i = wp.clamp(int(wp.floor(x)), 0, f.shape[0] - 2); j = wp.clamp(int(wp.floor(y)), 0, f.shape[1] - 2); k = wp.clamp(int(wp.floor(z)), 0, f.shape[2] - 2); lo = f[i, j, k]; hi = lo
    for n in range(1, 8): q = f[i + (n & 1), j + ((n >> 1) & 1), k + ((n >> 2) & 1)]; lo = wp.min(lo, q); hi = wp.max(hi, q)
    return wp.clamp(val, lo, hi)
@wp.kernel
def adv_face(u: F3, v: F3, w: F3, f: F3, g: F3, h: float, ax: int, out: F3):
    i, j, k = wp.tid(); o = wp.vec3(0., .5, .5)
    if ax == 1: o = wp.vec3(.5, 0., .5)
    if ax == 2: o = wp.vec3(.5, .5, 0.)
    q = back(u, v, w, wp.vec3(float(i), float(j), float(k)) + o, h) - o; out[i, j, k] = s1(g, q[0], q[1], q[2])
@wp.kernel
def mac_face(u: F3, v: F3, w: F3, f: F3, f1: F3, f2: F3, h: float, ax: int, out: F3):
    i, j, k = wp.tid(); o = wp.vec3(0., .5, .5)
    if ax == 1: o = wp.vec3(.5, 0., .5)
    if ax == 2: o = wp.vec3(.5, .5, 0.)
    q = back(u, v, w, wp.vec3(float(i), float(j), float(k)) + o, h) - o; out[i, j, k] = lim1(f, q[0], q[1], q[2], f1[i, j, k] + .5 * (f[i, j, k] - f2[i, j, k]))
@wp.kernel
def adv_q(u: F3, v: F3, w: F3, g: V4, h: float, out: V4):
    i, j, k = wp.tid(); q = back(u, v, w, wp.vec3(float(i) + .5, float(j) + .5, float(k) + .5), h); out[i, j, k] = s4(g, q[0] - .5, q[1] - .5, q[2] - .5)
@wp.kernel
def mac_q(u: F3, v: F3, w: F3, f: V4, f1: V4, f2: V4, h: float, out: V4):
    i, j, k = wp.tid(); q = back(u, v, w, wp.vec3(float(i) + .5, float(j) + .5, float(k) + .5), h) - wp.vec3(.5, .5, .5); a = wp.clamp(int(wp.floor(q[0])), 0, f.shape[0] - 2); b = wp.clamp(int(wp.floor(q[1])), 0, f.shape[1] - 2); c = wp.clamp(int(wp.floor(q[2])), 0, f.shape[2] - 2); lo = f[a, b, c]; hi = lo
    for n in range(1, 8): z = f[a + (n & 1), b + ((n >> 1) & 1), c + ((n >> 2) & 1)]; lo = wp.min(lo, z); hi = wp.max(hi, z)
    out[i, j, k] = wp.max(wp.min(f1[i, j, k] + .5 * (f[i, j, k] - f2[i, j, k]), hi), lo)
# ---- 固体和压力
@wp.kernel
def faces(rel: F3, t: float, ax: int, out: F3):      # 面两边都空才通；rel 是这一格几秒后变空，-1 一直空
    i, j, k = wp.tid(); a = wp.vec3i(i, j, k); n = wp.vec3i(rel.shape[0], rel.shape[1], rel.shape[2]); b = a; b[ax] = a[ax] - 1; o = 1.
    if a[ax] < n[ax]:
        if rel[a[0], a[1], a[2]] > t: o = 0.
    if b[ax] >= 0:
        if rel[b[0], b[1], b[2]] > t: o = 0.
    out[i, j, k] = o
@wp.kernel
def coarse_w(f: F3, ax: int, out: F3):
    i, j, k = wp.tid(); a = 2 * i; b = 2 * j; c = 2 * k; s = 0.
    if ax == 0: s = f[a, b, c] + f[a, b + 1, c] + f[a, b, c + 1] + f[a, b + 1, c + 1]
    if ax == 1: s = f[a, b, c] + f[a + 1, b, c] + f[a, b, c + 1] + f[a + 1, b, c + 1]
    if ax == 2: s = f[a, b, c] + f[a + 1, b, c] + f[a, b + 1, c] + f[a + 1, b + 1, c]
    out[i, j, k] = s * .5
@wp.func
def at(p: wp.array3d(dtype=float), i: int, j: int, k: int):
    if i < 0 or j < 0 or k < 0 or i >= p.shape[0] or j >= p.shape[1] or k >= p.shape[2]: return 0.
    return p[i, j, k]
@wp.func
def nbr(p: wp.array3d(dtype=float), a: wp.array3d(dtype=float), b: wp.array3d(dtype=float), c: wp.array3d(dtype=float), i: int, j: int, k: int): return a[i, j, k] * at(p, i - 1, j, k) + a[i + 1, j, k] * at(p, i + 1, j, k) + b[i, j, k] * at(p, i, j - 1, k) + b[i, j + 1, k] * at(p, i, j + 1, k) + c[i, j, k] * at(p, i, j, k - 1) + c[i, j, k + 1] * at(p, i, j, k + 1)
@wp.func
def dia(a: wp.array3d(dtype=float), b: wp.array3d(dtype=float), c: wp.array3d(dtype=float), i: int, j: int, k: int): return a[i, j, k] + a[i + 1, j, k] + b[i, j, k] + b[i, j + 1, k] + c[i, j, k] + c[i, j, k + 1]
@wp.kernel
def jac0(r: F3, a: F3, b: F3, c: F3, om: float, out: F3):
    i, j, k = wp.tid(); d = dia(a, b, c, i, j, k); out[i, j, k] = wp.where(d > .01, om * r[i, j, k] / wp.max(d, .01), 0.)
@wp.kernel
def jac(x: F3, r: F3, a: F3, b: F3, c: F3, om: float, out: F3):
    i, j, k = wp.tid(); d = dia(a, b, c, i, j, k); y = x[i, j, k]; out[i, j, k] = wp.where(d > .01, y + om * (r[i, j, k] - d * y + nbr(x, a, b, c, i, j, k)) / wp.max(d, .01), 0.)
@wp.kernel
def resid(x: F3, r: F3, a: F3, b: F3, c: F3, out: F3): i, j, k = wp.tid(); out[i, j, k] = r[i, j, k] - dia(a, b, c, i, j, k) * x[i, j, k] + nbr(x, a, b, c, i, j, k)
@wp.kernel
def applyA(x: F3, a: F3, b: F3, c: F3, out: F3): i, j, k = wp.tid(); out[i, j, k] = dia(a, b, c, i, j, k) * x[i, j, k] - nbr(x, a, b, c, i, j, k)
@wp.kernel
def restrict(f: F3, out: F3): i, j, k = wp.tid(); a = 2 * i; b = 2 * j; c = 2 * k; out[i, j, k] = f[a, b, c] + f[a + 1, b, c] + f[a, b + 1, c] + f[a + 1, b + 1, c] + f[a, b, c + 1] + f[a + 1, b, c + 1] + f[a, b + 1, c + 1] + f[a + 1, b + 1, c + 1]
@wp.kernel
def prolong(cx: F3, x: F3): i, j, k = wp.tid(); x[i, j, k] = x[i, j, k] + cx[i // 2, j // 2, k // 2]
@wp.kernel
def axpy(a: float, x: F3, y: F3): i, j, k = wp.tid(); y[i, j, k] = y[i, j, k] + a * x[i, j, k]
@wp.kernel
def xpby(x: F3, b: float, y: F3): i, j, k = wp.tid(); y[i, j, k] = x[i, j, k] + b * y[i, j, k]
@wp.kernel
def rhs(u: F3, v: F3, w: F3, dv: F3, dx: float, wx: F3, wy: F3, wz: F3, out: F3):      # A p = −(∇·u − 目标膨胀)·dx（p 已含 dt/dx）
    i, j, k = wp.tid(); d = wx[i + 1, j, k] * u[i + 1, j, k] - wx[i, j, k] * u[i, j, k] + wy[i, j + 1, k] * v[i, j + 1, k] - wy[i, j, k] * v[i, j, k] + wz[i, j, k + 1] * w[i, j, k + 1] - wz[i, j, k] * w[i, j, k]; out[i, j, k] = wp.where(dia(wx, wy, wz, i, j, k) > .01, dv[i, j, k] * dx - d, 0.)
@wp.kernel
def proj(p: F3, wt: F3, ax: int, f: F3):
    i, j, k = wp.tid(); a = wp.vec3i(i, j, k); b = a; b[ax] = a[ax] - 1; f[i, j, k] = wp.where(wt[i, j, k] > .5, f[i, j, k] - (at(p, a[0], a[1], a[2]) - at(p, b[0], b[1], b[2])), 0.)
@wp.kernel
def spd(u: F3, v: F3, w: F3, m: wp.array(dtype=float)): i, j, k = wp.tid(); wp.atomic_max(m, 0, wp.max(wp.abs(u[i, j, k]), wp.max(wp.abs(v[i, j, k]), wp.abs(w[i, j, k]))))
# ---- 受力、燃烧、扬灰
@wp.kernel
def turb(q: V4, org: wp.vec3, dx: float, t: float, am: float, f1: float, seed: int, out: V3):      # 热气里的乱流：两层旋度噪声，只推热的和没烧完的
    i, j, k = wp.tid(); c = q[i, j, k]; m = wp.min(1., c[0] * 2.5 + c[1] * 5. + c[2] * .25)
    if m > .02:
        p = org + wp.vec3(float(i), float(j), float(k)) * dx; s = wp.rand_init(seed); a = wp.curlnoise(s, wp.vec4(p[0] * f1, p[1] * f1, p[2] * f1, t * 5.)); g = f1 * 2.7; b = wp.curlnoise(s, wp.vec4(p[0] * g + 9., p[1] * g, p[2] * g, t * 11.)); out[i, j, k] = out[i, j, k] + (a + b * .7) * (am * m)
@wp.kernel
def curl(u: F3, v: F3, w: F3, dx: float, out: V3):
    i, j, k = wp.tid(); p = wp.vec3(float(i) + .5, float(j) + .5, float(k) + .5); X = wp.vec3(1., 0., 0.); Y = wp.vec3(0., 1., 0.); Z = wp.vec3(0., 0., 1.); a = vel(u, v, w, p + X) - vel(u, v, w, p - X); b = vel(u, v, w, p + Y) - vel(u, v, w, p - Y); c = vel(u, v, w, p + Z) - vel(u, v, w, p - Z); s = .5 / dx; out[i, j, k] = wp.vec3(b[2] - c[1], c[0] - a[2], a[1] - b[0]) * s
@wp.func
def cm(c: wp.array3d(dtype=wp.vec3), i: int, j: int, k: int): return wp.length(c[wp.clamp(i, 0, c.shape[0] - 1), wp.clamp(j, 0, c.shape[1] - 1), wp.clamp(k, 0, c.shape[2] - 1)])
@wp.kernel
def confine(c: V3, eps: float, dx: float, cap: float, out: V3):
    i, j, k = wp.tid(); g = wp.vec3(cm(c, i + 1, j, k) - cm(c, i - 1, j, k), cm(c, i, j + 1, k) - cm(c, i, j - 1, k), cm(c, i, j, k + 1) - cm(c, i, j, k - 1)); n = g / (wp.length(g) + 1e-4); f = wp.cross(n, c[i, j, k]) * (eps * dx); l = wp.length(f); out[i, j, k] = f * wp.min(1., cap / (l + 1e-6))
@wp.kernel
def force(q: V4, f: V3, dt: float, bu: float, wd: float, ws: float, wind: wp.vec3, ax: int, drag: float, x: F3):
    i, j, k = wp.tid(); a = wp.vec3i(i, j, k); b = a; b[ax] = a[ax] - 1; A = wp.vec4(0., 0., 0., 0.); G = 0.; n = 0.
    if a[ax] < q.shape[ax]: A += q[a[0], a[1], a[2]]; G += f[a[0], a[1], a[2]][ax]; n += 1.
    if b[ax] >= 0: A += q[b[0], b[1], b[2]]; G += f[b[0], b[1], b[2]][ax]; n += 1.
    A = A / n; G = G / n
    if ax == 2: G += bu * A[0] - wd * wp.min(A[3], 1.2) - ws * wp.min(A[2], 1.)
    ed = wp.min(wp.min(i, q.shape[0] - i), wp.min(wp.min(j, q.shape[1] - j), q.shape[2] - k)); y = x[i, j, k] + dt * (G + wind[ax]); y = y / (1. + dt * drag * wp.abs(y))
    if ed < 8: y = y * wp.exp(-dt * 5. * float(8 - ed)); y = wp.clamp(y, -25., 25.)
    x[i, j, k] = y
@wp.kernel
def burn(q: V4, tarr: F3, rel: F3, t: float, dt: float, tau: float, ex: float, soot: float, kr: float, kc: float, y0: float, decS: float, decD: float, dv: F3, fl: F3):
    i, j, k = wp.tid(); c = q[i, j, k]; T = c[0]; Y = c[1]; b = 0.
    if rel[i, j, k] > t: q[i, j, k] = wp.vec4(0., Y * 0., c[2] * .5, c[3] * .5); dv[i, j, k] = 0.; return
    if Y > .002 and (T > .18 or t > tarr[i, j, k]): b = wp.min(Y, (Y * .85 + .12 * y0) * dt / tau)
    Y -= b; T = wp.min(1., T + b / y0 * 1.15); dv[i, j, k] = b * ex / dt; fl[i, j, k] = wp.max(fl[i, j, k] * wp.exp(-dt / .012), b / dt * tau / y0)
    T0 = T; T = T / wp.pow(1. + 3. * kr * T * T * T * dt, .33333); T = wp.max(0., T - kc * dt * (.25 + T)); s = c[2] + b / y0 * soot * .25 + (T0 - T) * soot; q[i, j, k] = wp.vec4(T, Y, s * wp.exp(-dt * decS), c[3] * wp.exp(-dt * decD))
@wp.kernel
def splat(P0: wp.array(dtype=wp.vec3), P1: wp.array(dtype=wp.vec3), am: wp.array(dtype=float), rad: wp.array(dtype=float), typ: wp.array(dtype=wp.vec4), org: wp.vec3, dx: float, seed: int, rel: F3, t: float, q: V4):      # 沿一小段路撒：砖带的灰、砸地扬的灰、持续的火
    n = wp.tid()
    if am[n] <= 0.: return
    r = rad[n] / dx; s = wp.rand_init(seed, n); a = am[n] / 6.
    for m in range(6):
        g = wp.vec3(wp.randn(s), wp.randn(s), wp.randn(s)) * r; p = (P0[n] + (P1[n] - P0[n]) * wp.randf(s) - org) / dx + g - wp.vec3(.5, .5, .5); i = int(wp.floor(p[0])); j = int(wp.floor(p[1])); k = int(wp.floor(p[2]))
        if i < 0 or j < 0 or k < 0 or i >= q.shape[0] - 1 or j >= q.shape[1] - 1 or k >= q.shape[2] - 1: continue
        f = p - wp.vec3(float(i), float(j), float(k))
        for c in range(8):
            e = wp.vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1); wt = 1.
            for d in range(3): wt = wt * wp.where(e[d] == 1, f[d], 1. - f[d])
            if rel[i + e[0], j + e[1], k + e[2]] <= t: wp.atomic_add(q, i + e[0], j + e[1], k + e[2], typ[n] * (a * wt))
@wp.kernel
def capq(q: V4): i, j, k = wp.tid(); c = q[i, j, k]; q[i, j, k] = wp.vec4(wp.min(c[0], 1.), wp.min(c[1], 1.), wp.min(c[2], 4.), wp.min(c[3], 6.))
@wp.kernel
def push(P0: wp.array(dtype=wp.vec3), P1: wp.array(dtype=wp.vec3), k_: wp.array(dtype=float), org: wp.vec3, dx: float, dt: float, u: F3, v: F3, w: F3):      # 飞着的砖拖着空气走一点
    n = wp.tid()
    if k_[n] <= 0.: return
    p = (P1[n] - org) / dx; s = (P1[n] - P0[n]) / dt; i = int(p[0]); j = int(p[1]); k = int(p[2])
    if i < 1 or j < 1 or k < 1 or i >= u.shape[0] - 2 or j >= v.shape[1] - 2 or k >= w.shape[2] - 2: return
    a = k_[n]; u[i, j, k] = u[i, j, k] * (1. - a) + s[0] * a; v[i, j, k] = v[i, j, k] * (1. - a) + s[1] * a; w[i, j, k] = w[i, j, k] * (1. - a) + s[2] * a
# ---- 小颗粒：碎碴、玻璃、火星、纸片
@wp.kernel
def parts(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), pr: wp.array(dtype=wp.vec4), t: float, dt: float, org: wp.vec3, dx: float, u: F3, vv: F3, w: F3, rel: F3, seed: int):      # pr: 出生时刻、阻力时间、弹性、飘动
    n = wp.tid(); a = pr[n]
    if t < a[0]: return
    p = (x[n] - org) / dx; g = vel(u, vv, w, p); inb = p[0] > 1. and p[1] > 1. and p[2] > 1. and p[0] < float(rel.shape[0]) - 1. and p[1] < float(rel.shape[1]) - 1. and p[2] < float(rel.shape[2]) - 1.
    if not inb: g = wp.vec3(0., 0., 0.)
    s = wp.rand_init(seed, n); e = wp.exp(-dt / a[1]); q = v[n] * e + g * (1. - e) + wp.vec3(0., 0., -9.81) * (a[1] * (1. - e)) + wp.vec3(wp.randn(s), wp.randn(s), wp.randn(s) * .5) * (a[3] * wp.sqrt(dt)); y = x[n] + q * dt; b = (y - org) / dx
    if inb:
        i = int(b[0]); j = int(b[1]); k = int(b[2])
        if i >= 0 and j >= 0 and k >= 0 and i < rel.shape[0] and j < rel.shape[1] and k < rel.shape[2]:
            if rel[i, j, k] > t:
                i0 = int(p[0]); j0 = int(p[1]); k0 = int(p[2])
                if rel[i0, j0, k0] > t: q = wp.vec3(q[0] * .5, -wp.abs(q[1]) - .5, q[2])
                else:
                    if i != i0: q = wp.vec3(-q[0] * a[2], q[1] * .7, q[2] * .7)
                    if j != j0: q = wp.vec3(q[0] * .7, -q[1] * a[2], q[2] * .7)
                    if k != k0: q = wp.vec3(q[0] * .55, q[1] * .55, -q[2] * a[2])
                    y = x[n]
    if y[2] < .006: y = wp.vec3(y[0], y[1], .006); q = wp.vec3(q[0] * .55, q[1] * .55, wp.abs(q[2]) * a[2])
    if y[2] < .012 and wp.length(q) < .25: q = wp.vec3(0., 0., 0.)
    x[n] = y; v[n] = q
class Fluid:
    def __init__(s, lo, hi, dx, dev=None, levels=5):
        s.dx = dx; s.dev = dev or ('cuda:0' if wp.is_cuda_available() else 'cpu'); m = 2 ** (levels - 1); s.n = tuple(int(math.ceil((b - a) / dx / m) * m) for a, b in zip(lo, hi)); s.lo = np.array(lo, 'f8'); s.org = wp.vec3(*map(float, lo)); X, Y, Z = s.n; z = lambda sh, t=float: wp.zeros(sh, dtype=t, device=s.dev)
        s.fs = ((X + 1, Y, Z), (X, Y + 1, Z), (X, Y, Z + 1)); s.U = [z(f) for f in s.fs]; s.A = [z(f) for f in s.fs]; s.Bf = [z(f) for f in s.fs]; s.C = [z(f) for f in s.fs]; s.q, s.q1, s.q2, s.q3 = (z(s.n, wp.vec4) for _ in range(4)); s.dv, s.fl, s.p, s.r, s.zz, s.d, s.Ad = (z(s.n) for _ in range(7)); s.om, s.cf = z(s.n, wp.vec3), z(s.n, wp.vec3); s.L = []
        n = s.n
        for l in range(levels):
            f = ((n[0] + 1, n[1], n[2]), (n[0], n[1] + 1, n[2]), (n[0], n[1], n[2] + 1)); s.L.append(dict(n=n, w=[z(a) for a in f], x=z(n), y=z(n), b=z(n) if l else None, r=z(n)))
            if any(a % 2 for a in n) or min(n) < 8: break
            n = tuple(a // 2 for a in n)
        s.mx = z(1); s.t = 0.; s.wk = -1; s.stat = {}
    def go(s, k, dim, a): wp.launch(k, dim=dim, inputs=a, device=s.dev)
    def centers(s): return [s.lo[i] + (np.arange(s.n[i]) + .5) * s.dx for i in range(3)]
    def set_solid(s, rel): s.rel = wp.array(rel.astype('f4'), dtype=float, device=s.dev); s.relev = np.unique(rel[(rel > 0) & (rel < 1e6)])
    def weights(s):
        k = int(np.searchsorted(s.relev, s.t, side='right'))
        if k == s.wk: return
        s.wk = k
        for a in range(3): s.go(faces, s.fs[a], [s.rel, s.t, a, s.L[0]['w'][a]])
        for l in range(1, len(s.L)):
            for a in range(3): s.go(coarse_w, s.L[l]['w'][a].shape, [s.L[l - 1]['w'][a], a, s.L[l]['w'][a]])
    def vcyc(s, r, out):
        L = s.L; b = r
        for l, g in enumerate(L):
            n = g['n']; w = g['w']; g['bb'] = b; s.go(jac0, n, [b, *w, .8, g['x']])
            if l == len(L) - 1:
                for _ in range(16): s.go(jac, n, [g['x'], b, *w, .8, g['y']]); s.go(jac, n, [g['y'], b, *w, .8, g['x']])
                break
            s.go(jac, n, [g['x'], b, *w, .8, g['y']]); g['x'], g['y'] = g['y'], g['x']; s.go(resid, n, [g['x'], b, *w, g['r']]); s.go(restrict, L[l + 1]['n'], [g['r'], L[l + 1]['b']]); b = L[l + 1]['b']
        for l in range(len(L) - 2, -1, -1):
            g = L[l]; s.go(prolong, g['n'], [L[l + 1]['x'], g['x']])
            for _ in range(2): s.go(jac, g['n'], [g['x'], g['bb'], *g['w'], .8, g['y']]); g['x'], g['y'] = g['y'], g['x']
        wp.copy(out, L[0]['x'])
    def dot(s, a, b): return float(wp.utils.array_inner(a.flatten(), b.flatten()))
    def solve(s, tol=2e-3, mx=14):
        w = s.L[0]['w']; n = s.n; s.go(rhs, n, [*s.U, s.dv, s.dx, *w, s.L[0]['r']]); rr0 = s.dot(s.L[0]['r'], s.L[0]['r'])
        if rr0 < 1e-14: s.p.zero_(); return 0
        s.go(resid, n, [s.p, s.L[0]['r'], *w, s.r]); rr = s.dot(s.r, s.r)
        if rr > rr0: s.p.zero_(); wp.copy(s.r, s.L[0]['r']); rr = rr0
        rz = 0.
        for it in range(mx):
            s.vcyc(s.r, s.zz); rzn = s.dot(s.r, s.zz); s.go(xpby, n, [s.zz, rzn / rz if it else 0., s.d]); rz = rzn; s.go(applyA, n, [s.d, *w, s.Ad]); da = s.dot(s.d, s.Ad)
            if da <= 0: break
            a = rz / da; s.go(axpy, n, [a, s.d, s.p]); s.go(axpy, n, [-a, s.Ad, s.r]); rr = s.dot(s.r, s.r)
            if rr < tol * tol * rr0: break
        s.stat['it'] = it + 1; s.stat['res'] = math.sqrt(rr / rr0); return it + 1
    def where(s): return [(ax, round(float(np.abs(a).max()), 1), [round(float(s.lo[i] + k * s.dx), 2) for i, k in enumerate(np.unravel_index(np.abs(a).argmax(), a.shape))]) for ax, a in enumerate(u.numpy() for u in s.U)]
    def umax(s): s.mx.zero_(); s.go(spd, s.n, [*s.U, s.mx]); return float(s.mx.numpy()[0])
    def step(s, dt, src=None, buoy=9., wd=1.6, ws=.4, eps=.22, cap=60., wind=(0, 0, 0), tarr=None, tau=.04, ex=4., soot=.9, kr=1.1, kc=.05, y0=.32, decS=.05, decD=.03, drag=.03, tb=0., tf=1.6):
        h = dt / s.dx; U = s.U; n = s.n; s.t += dt; s.weights()
        for a in range(3): s.go(adv_face, s.fs[a], [*U, U[a], U[a], h, a, s.A[a]])
        for a in range(3): s.go(adv_face, s.fs[a], [*U, U[a], s.A[a], -h, a, s.Bf[a]]); s.go(mac_face, s.fs[a], [*U, U[a], s.A[a], s.Bf[a], h, a, s.C[a]])
        s.go(adv_q, n, [*U, s.q, h, s.q1]); s.go(adv_q, n, [*U, s.q1, -h, s.q2]); s.go(mac_q, n, [*U, s.q, s.q1, s.q2, h, s.q3]); s.q, s.q3 = s.q3, s.q; s.U, s.C = s.C, s.U
        if src is not None: src(s, dt)
        s.go(capq, n, [s.q]); s.go(burn, n, [s.q, tarr, s.rel, s.t, dt, tau, ex, soot, kr, kc, y0, decS, decD, s.dv, s.fl])
        if getattr(s, 'post', None): s.post(s, dt)
        s.go(curl, n, [*s.U, s.dx, s.om]); s.go(confine, n, [s.om, eps, s.dx, cap, s.cf])
        if tb > .01: s.go(turb, n, [s.q, s.org, s.dx, s.t, tb, tf, 77, s.cf])
        for a in range(3): s.go(force, s.fs[a], [s.q, s.cf, dt, buoy, wd, ws, wp.vec3(*wind), a, drag, s.U[a]])
        s.solve()
        for a in range(3): s.go(proj, s.fs[a], [s.p, s.L[0]['w'][a], a, s.U[a]])
# ---- 从底下挤出去的风：楼板往下压的时候用
@wp.kernel
def squeeze(gx: wp.array(dtype=float), gy: wp.array(dtype=float), gz: wp.array(dtype=float), am: float, dus: float, dt: float, rel: F3, t: float, dv: F3, q: V4):
    i, j, k = wp.tid(); g = gx[i] * gy[j] * gz[k] * am
    if g > 1e-5 and rel[i, j, k] <= t: dv[i, j, k] = dv[i, j, k] + g; c = q[i, j, k]; q[i, j, k] = wp.vec4(c[0], c[1], c[2], wp.min(c[3] + g * dus * dt, 3.))
