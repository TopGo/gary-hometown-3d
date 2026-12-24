"""裤腿布料模拟（XPBD，小步长，numba 单线程）。每条腿一根筒：行 i=0 裤脚 … nr-1 大腿根（钉住），列 j 绕圈（j=0 外侧缝，j=nc/4 前面）。
碰撞体：大腿/小腿圆锥胶囊、鞋的距离场、地面、另一条腿；带摩擦；布自己跟自己也不穿。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, numba as nb, math, time, sys, os, json
sys.path.insert(0, ROOT_DIR + '/scene'); import mod_body as B
jit = nb.njit(cache=True, fastmath=True)
@jit
def _con(x, w, nr, nc, Lv, Lh, Ls, av, ah, as_, kbv, kbh, dt2, stiff):
    # 竖向（从钉住的上端往下扫，悬挂不拉长）
    for i in range(nr - 2, -1, -1):
        for j in range(nc):
            a = (i + 1) * nc + j; b = i * nc + j; dx = x[b, 0] - x[a, 0]; dy = x[b, 1] - x[a, 1]; dz = x[b, 2] - x[a, 2]; l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12; C = l - Lv[i, j]; al = av if C > 0 else av * 40.; s = w[a] + w[b] + al / dt2
            if s <= 0: continue
            k = C / s / l; f = w[a] * k; g = w[b] * k; x[a, 0] += f * dx; x[a, 1] += f * dy; x[a, 2] += f * dz; x[b, 0] -= g * dx; x[b, 1] -= g * dy; x[b, 2] -= g * dz
    for i in range(nr):
        for j in range(nc):
            a = i * nc + j; b = i * nc + (j + 1) % nc; dx = x[b, 0] - x[a, 0]; dy = x[b, 1] - x[a, 1]; dz = x[b, 2] - x[a, 2]; l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12; C = l - Lh[i, j]; al = ah if C > 0 else ah * 40.; s = w[a] + w[b] + al / dt2
            if s <= 0: continue
            k = C / s / l; f = w[a] * k; g = w[b] * k; x[a, 0] += f * dx; x[a, 1] += f * dy; x[a, 2] += f * dz; x[b, 0] -= g * dx; x[b, 1] -= g * dy; x[b, 2] -= g * dz
    for i in range(nr - 2, -1, -1):
        for j in range(nc):
            for q in range(2):
                a = (i + 1) * nc + (j + q) % nc; b = i * nc + (j + 1 - q) % nc; dx = x[b, 0] - x[a, 0]; dy = x[b, 1] - x[a, 1]; dz = x[b, 2] - x[a, 2]; l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12; C = l - Ls[i, j]; s = w[a] + w[b] + as_ / dt2
                if s <= 0: continue
                k = C / s / l; f = w[a] * k; g = w[b] * k; x[a, 0] += f * dx; x[a, 1] += f * dy; x[a, 2] += f * dz; x[b, 0] -= g * dx; x[b, 1] -= g * dy; x[b, 2] -= g * dz
    # 抗弯：|x1-2x2+x3|
    for i in range(1, nr - 1):
        for j in range(nc):
            a = (i - 1) * nc + j; b = i * nc + j; c = (i + 1) * nc + j; k_ = kbv[i] * stiff[j]; al = 1. / (k_ * dt2); s = w[a] + 4 * w[b] + w[c] + al
            for d in range(3): e = (x[a, d] - 2 * x[b, d] + x[c, d]) / s; x[a, d] -= w[a] * e; x[b, d] += 2 * w[b] * e; x[c, d] -= w[c] * e
    for i in range(nr):
        al = 1. / (kbh[i] * dt2)
        for j in range(nc):
            a = i * nc + j; b = i * nc + (j + 1) % nc; c = i * nc + (j + 2) % nc; s = w[a] + 4 * w[b] + w[c] + al
            for d in range(3): e = (x[a, d] - 2 * x[b, d] + x[c, d]) / s; x[a, d] -= w[a] * e; x[b, d] += 2 * w[b] * e; x[c, d] -= w[c] * e
@jit
def _fric(x, xp, k, nx, ny, nz, pen, mu, ox, oy, oz):
    """推出 pen，再按库仑摩擦抹掉相对碰撞体的切向位移；(ox,oy,oz)=碰撞体在这点这一步的位移"""
    x[k, 0] += nx * pen; x[k, 1] += ny * pen; x[k, 2] += nz * pen; tx = x[k, 0] - xp[k, 0] - ox; ty = x[k, 1] - xp[k, 1] - oy; tz = x[k, 2] - xp[k, 2] - oz; dn = tx * nx + ty * ny + tz * nz; tx -= dn * nx; ty -= dn * ny; tz -= dn * nz; l = math.sqrt(tx * tx + ty * ty + tz * tz)
    if l > 1e-12: f = min(1., mu * pen / l + .0); x[k, 0] -= f * tx; x[k, 1] -= f * ty; x[k, 2] -= f * tz
@jit
def _col(x, xp, w, M, M0, Mi, cones, nco, sdf, so, sh, foot, th, mu, mus, gz):
    """M: 各碰撞体 局部→世界（现在），M0: 上一步，Mi: 世界→局部。cones: [骨, ax,ay,az,ra, bx,by,bz,rb, 厚度]"""
    N = x.shape[0]; nx_, ny_, nz_ = sdf.shape
    for k in range(N):
        if w[k] == 0: continue
        for c in range(nco):
            b = int(cones[c, 0]); m = Mi[b]; px = m[0, 0] * x[k, 0] + m[0, 1] * x[k, 1] + m[0, 2] * x[k, 2] + m[0, 3]; py = m[1, 0] * x[k, 0] + m[1, 1] * x[k, 1] + m[1, 2] * x[k, 2] + m[1, 3]; pz = m[2, 0] * x[k, 0] + m[2, 1] * x[k, 1] + m[2, 2] * x[k, 2] + m[2, 3]
            ax, ay, az, ra, bx, by, bz, rb, tk = cones[c, 1], cones[c, 2], cones[c, 3], cones[c, 4], cones[c, 5], cones[c, 6], cones[c, 7], cones[c, 8], cones[c, 9]; ux, uy, uz = bx - ax, by - ay, bz - az; L = ux * ux + uy * uy + uz * uz; t = ((px - ax) * ux + (py - ay) * uy + (pz - az) * uz) / L; t = min(1., max(0., t)); qx, qy, qz = px - ax - t * ux, py - ay - t * uy, pz - az - t * uz; l = math.sqrt(qx * qx + qy * qy + qz * qz) + 1e-9; d = l - (ra + t * (rb - ra)) - tk
            if d < 0:
                n0, n1, n2 = qx / l, qy / l, qz / l; A = M[b]; A0 = M0[b]; nx = A[0, 0] * n0 + A[0, 1] * n1 + A[0, 2] * n2; ny = A[1, 0] * n0 + A[1, 1] * n1 + A[1, 2] * n2; nz = A[2, 0] * n0 + A[2, 1] * n1 + A[2, 2] * n2
                ox = (A[0, 0] - A0[0, 0]) * px + (A[0, 1] - A0[0, 1]) * py + (A[0, 2] - A0[0, 2]) * pz + A[0, 3] - A0[0, 3]; oy = (A[1, 0] - A0[1, 0]) * px + (A[1, 1] - A0[1, 1]) * py + (A[1, 2] - A0[1, 2]) * pz + A[1, 3] - A0[1, 3]; oz = (A[2, 0] - A0[2, 0]) * px + (A[2, 1] - A0[2, 1]) * py + (A[2, 2] - A0[2, 2]) * pz + A[2, 3] - A0[2, 3]
                _fric(x, xp, k, nx, ny, nz, -d, mu, ox, oy, oz)
        m = Mi[foot]; px = m[0, 0] * x[k, 0] + m[0, 1] * x[k, 1] + m[0, 2] * x[k, 2] + m[0, 3]; py = m[1, 0] * x[k, 0] + m[1, 1] * x[k, 1] + m[1, 2] * x[k, 2] + m[1, 3]; pz = m[2, 0] * x[k, 0] + m[2, 1] * x[k, 1] + m[2, 2] * x[k, 2] + m[2, 3]
        fx, fy, fz = (px - so[0]) / sh, (py - so[1]) / sh, (pz - so[2]) / sh; ix, iy, iz = int(math.floor(fx)), int(math.floor(fy)), int(math.floor(fz))
        if ix >= 1 and iy >= 1 and iz >= 1 and ix < nx_ - 2 and iy < ny_ - 2 and iz < nz_ - 2:
            fx -= ix; fy -= iy; fz -= iz
            c000 = sdf[ix, iy, iz]; c100 = sdf[ix + 1, iy, iz]; c010 = sdf[ix, iy + 1, iz]; c110 = sdf[ix + 1, iy + 1, iz]; c001 = sdf[ix, iy, iz + 1]; c101 = sdf[ix + 1, iy, iz + 1]; c011 = sdf[ix, iy + 1, iz + 1]; c111 = sdf[ix + 1, iy + 1, iz + 1]
            d = ((c000 * (1 - fx) + c100 * fx) * (1 - fy) + (c010 * (1 - fx) + c110 * fx) * fy) * (1 - fz) + ((c001 * (1 - fx) + c101 * fx) * (1 - fy) + (c011 * (1 - fx) + c111 * fx) * fy) * fz - th
            if d < 0:
                n0 = ((c100 - c000) * (1 - fy) + (c110 - c010) * fy) * (1 - fz) + ((c101 - c001) * (1 - fy) + (c111 - c011) * fy) * fz; n1 = ((c010 - c000) * (1 - fx) + (c110 - c100) * fx) * (1 - fz) + ((c011 - c001) * (1 - fx) + (c111 - c101) * fx) * fz; n2 = ((c001 - c000) * (1 - fx) + (c101 - c100) * fx) * (1 - fy) + ((c011 - c010) * (1 - fx) + (c111 - c110) * fx) * fy
                l = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-12; n0 /= l; n1 /= l; n2 /= l; A = M[foot]; A0 = M0[foot]; nx = A[0, 0] * n0 + A[0, 1] * n1 + A[0, 2] * n2; ny = A[1, 0] * n0 + A[1, 1] * n1 + A[1, 2] * n2; nz = A[2, 0] * n0 + A[2, 1] * n1 + A[2, 2] * n2
                ox = (A[0, 0] - A0[0, 0]) * px + (A[0, 1] - A0[0, 1]) * py + (A[0, 2] - A0[0, 2]) * pz + A[0, 3] - A0[0, 3]; oy = (A[1, 0] - A0[1, 0]) * px + (A[1, 1] - A0[1, 1]) * py + (A[1, 2] - A0[1, 2]) * pz + A[1, 3] - A0[1, 3]; oz = (A[2, 0] - A0[2, 0]) * px + (A[2, 1] - A0[2, 1]) * py + (A[2, 2] - A0[2, 2]) * pz + A[2, 3] - A0[2, 3]
                _fric(x, xp, k, nx, ny, nz, min(-d, .004), mus, ox, oy, oz)
        if x[k, 2] < gz + .0015: _fric(x, xp, k, 0., 0., 1., gz + .0015 - x[k, 2], .5, 0., 0., 0.)
@jit
def _pairs(x, nr, nc, cut, out, head, nxt, hs):
    """空间哈希找靠近的点对（跳过网格上本来就相邻的）"""
    N = x.shape[0]; n = 0; head[:] = -1; inv = 1. / cut
    for k in range(N):
        a, b, c = int(math.floor(x[k, 0] * inv)), int(math.floor(x[k, 1] * inv)), int(math.floor(x[k, 2] * inv)); i0, j0 = k // nc, k % nc
        for da in range(-1, 2):
            for db in range(-1, 2):
                for dc in range(-1, 2):
                    h = ((a + da) * 73856093 ^ (b + db) * 19349663 ^ (c + dc) * 83492791) % hs; q = head[h]
                    while q >= 0:
                        i1, j1 = q // nc, q % nc; dj = abs(j1 - j0); dj = min(dj, nc - dj)
                        if abs(i1 - i0) > 2 or dj > 2:
                            dx, dy, dz = x[k, 0] - x[q, 0], x[k, 1] - x[q, 1], x[k, 2] - x[q, 2]
                            if dx * dx + dy * dy + dz * dz < cut * cut and n < out.shape[0]: out[n, 0] = k; out[n, 1] = q; n += 1
                        q = nxt[q]
        h = (a * 73856093 ^ b * 19349663 ^ c * 83492791) % hs; nxt[k] = head[h]; head[h] = k
    return n
@jit
def _self(x, xp, w, P, n, dm, mu):
    for r in range(n):
        a, b = P[r, 0], P[r, 1]; dx, dy, dz = x[a, 0] - x[b, 0], x[a, 1] - x[b, 1], x[a, 2] - x[b, 2]; l2 = dx * dx + dy * dy + dz * dz
        if l2 >= dm * dm or l2 < 1e-14: continue
        l = math.sqrt(l2); s = w[a] + w[b]
        if s == 0: continue
        c = (dm - l) / l / s * .6; wa, wb = w[a] * c, w[b] * c; x[a, 0] += wa * dx; x[a, 1] += wa * dy; x[a, 2] += wa * dz; x[b, 0] -= wb * dx; x[b, 1] -= wb * dy; x[b, 2] -= wb * dz
        # 层间摩擦
        nx, ny, nz = dx / l, dy / l, dz / l; tx = (x[a, 0] - xp[a, 0]) - (x[b, 0] - xp[b, 0]); ty = (x[a, 1] - xp[a, 1]) - (x[b, 1] - xp[b, 1]); tz = (x[a, 2] - xp[a, 2]) - (x[b, 2] - xp[b, 2]); dn = tx * nx + ty * ny + tz * nz; tx -= dn * nx; ty -= dn * ny; tz -= dn * nz; tl = math.sqrt(tx * tx + ty * ty + tz * tz)
        if tl > 1e-12: f = min(1., mu * (dm - l) / tl) * .5; fa, fb = f * w[a] / s, f * w[b] / s; x[a, 0] -= fa * tx; x[a, 1] -= fa * ty; x[a, 2] -= fa * tz; x[b, 0] += fb * tx; x[b, 1] += fb * ty; x[b, 2] += fb * tz
@jit
def run(x, v, w, nr, nc, Lv, Lh, Ls, av, ah, as_, kbv, kbh, stiff, Ma, Mb, pinA, pinB, cones, nco, sdf, so, sh, foot, th, mu, mus, gz, dt, ns, damp, P, head, nxt, hs, dm, every, Pn, Lscale0, Lscale1):
    """走 ns 小步，碰撞体从 Ma 线性走到 Mb"""
    nb_ = Ma.shape[0]; M = np.empty_like(Ma); M0 = np.empty_like(Ma); Mi = np.empty_like(Ma); N = x.shape[0]; xp = np.empty_like(x); np_ = pinA.shape[0]; dt2 = dt * dt; Lv2 = np.empty_like(Lv); Ls2 = np.empty_like(Ls)
    for s in range(ns):
        f1, f0 = (s + 1.) / ns, s / ns; ls = Lscale0 + (Lscale1 - Lscale0) * f1
        for i in range(nr - 1):
            for j in range(nc): Lv2[i, j] = Lv[i, j] * ls; Ls2[i, j] = Ls[i, j] * (1 + (ls - 1) * .5)
        for b in range(nb_):
            for i in range(3):
                for j in range(4): M[b, i, j] = Ma[b, i, j] * (1 - f1) + Mb[b, i, j] * f1; M0[b, i, j] = Ma[b, i, j] * (1 - f0) + Mb[b, i, j] * f0
            for i in range(3):
                for j in range(3): Mi[b, i, j] = M[b, j, i]
                Mi[b, i, 3] = -(M[b, 0, i] * M[b, 0, 3] + M[b, 1, i] * M[b, 1, 3] + M[b, 2, i] * M[b, 2, 3])
        kd = 1. - damp * dt
        for k in range(N):
            for d in range(3): xp[k, d] = x[k, d]
            if w[k] > 0: v[k, 2] -= 9.81 * dt; x[k, 0] += v[k, 0] * kd * dt; x[k, 1] += v[k, 1] * kd * dt; x[k, 2] += v[k, 2] * kd * dt
        for q in range(np_):
            k = N - np_ + q
            for d in range(3): x[k, d] = pinA[q, d] * (1 - f1) + pinB[q, d] * f1
        _con(x, w, nr, nc, Lv2, Lh, Ls2, av, ah, as_, kbv, kbh, dt2, stiff)
        if s % every == 0: Pn = _pairs(x, nr, nc, dm * 1.7, P, head, nxt, hs)
        _self(x, xp, w, P, Pn, dm, .35)
        _col(x, xp, w, M, M0, Mi, cones, nco, sdf, so, sh, foot, th, mu, mus, gz)
        vm = 9.
        for k in range(N):
            for d in range(3): q_ = (x[k, d] - xp[k, d]) / dt; v[k, d] = min(vm, max(-vm, q_))
    return Pn
# ---------- 鞋的距离场（鞋坐标系） ----------
def shoe_sdf(h=.004):
    p = os.path.dirname(os.path.abspath(__file__)) + '/shoe_sdf.npz'
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(os.path.dirname(os.path.abspath(__file__)) + '/shoe.py'): d = np.load(p); return d['s'], d['o'], float(d['h'])
    import shoe as S; o = np.array([-.09, -.05, -.03]); n = np.array([46, 96, 46]); g = np.stack(np.meshgrid(*[o[k] + h * np.arange(n[k]) for k in range(3)], indexing='ij'), -1); s, t = S.proj(g); c = np.stack([0 * g[..., 0], np.clip(g[..., 1], S.YB, S.YF), np.full(g.shape[:3], S.ZP)], -1); r = np.linalg.norm(g - c, axis=-1); R = S.rad(s, t); top = np.clip((np.cos(t) - .55) / .3, 0, 1); R = R + .0022 + .0035 * top * np.clip((.178 - g[..., 1]) / .015, 0, 1) * np.clip((g[..., 1] - .085) / .02, 0, 1)
    d = (r - R) * .92; ol = S.outline(np.linspace(0, 1, 400, endpoint=False)); from scipy.spatial import cKDTree; dd, ii = cKDTree(ol).query(g[:, :, 0, :2].reshape(-1, 2)); tn = np.roll(ol, -1, 0) - np.roll(ol, 1, 0); no = np.stack([tn[:, 1], -tn[:, 0]], 1); no *= np.sign(((ol - ol.mean(0)) * no).sum(1, keepdims=True)); sg = np.sign(((g[:, :, 0, :2].reshape(-1, 2) - ol[ii]) * no[ii]).sum(1)); d2 = (dd * sg).reshape(n[0], n[1])[:, :, None] - .0035; dz = np.maximum(g[..., 2] - .023, -.06 - g[..., 2]); q = np.maximum(d2, dz); q = np.where((d2 > 0) & (dz > 0), np.hypot(np.maximum(d2, 0), np.maximum(dz, 0)), q); d = np.minimum(np.where(g[..., 2] < .010, np.maximum(d, d2), d), q); np.savez(p, s=d.astype('f8'), o=o, h=h); return d, o, h
