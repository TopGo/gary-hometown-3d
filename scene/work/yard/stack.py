"""预先算好的堆放：柴堆（y-z 平面里一根根往下落、滚到两点支撑）、辣椒和萝卜干（高度场堆叠）。存 npz，build 时直接摆。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys
O = ROOT_DIR + '/scene/tex/yard/'
def wood():
    r_ = np.random.default_rng(31); Y0, Y1 = 0., 2.55; C = []; kinds = []
    def top(y): return 1.03 + .09 * np.sin(y * 1.9 + .6) - .26 * np.exp(-((y - .92) / .24) ** 2) - .22 * np.clip((y - 2.15) / .4, 0, 1) - .10 * np.clip((.25 - y) / .25, 0, 1)
    fails = 0
    while fails < 60 and len(C) < 420:
        k = r_.choice(3, p=(.50, .43, .07)); big = max(0., 1 - len(C) / 150.); r = (np.clip(r_.lognormal(np.log(.050), .27), .030, .088 + .012 * big) if k == 0 else np.clip(r_.lognormal(np.log(.021), .42), .009, .050) if k == 1 else r_.uniform(.028, .045)); P = np.array([c[:2] for c in C]).reshape(-1, 2); Rr = np.array([c[2] for c in C]); cand = []
        ys = r_.uniform(Y0 + r, Y1 - r, 24); cand += [(y, r) for y in ys]
        if len(C):
            D = np.linalg.norm(P[:, None] - P[None], axis=2); I, J = np.where(np.triu(D < (Rr[:, None] + Rr[None] + 2 * r), 1)); a = P[I]; b = P[J]; ra = Rr[I] + r; rb = Rr[J] + r; d = D[I, J]; t = (d * d + ra * ra - rb * rb) / (2 * d); h2 = ra * ra - t * t; ok = h2 > 0; e = (b - a) / d[:, None]; nrm = np.stack([-e[:, 1], e[:, 0]], 1); nrm[nrm[:, 1] < 0] *= -1; Q = a + e * t[:, None] + nrm * np.sqrt(np.maximum(h2, 0))[:, None]; cand += [tuple(q) for q in Q[ok]]
            h = np.sqrt(np.maximum((Rr + r) ** 2 - (r - P[:, 1]) ** 2, 0)); near = P[:, 1] < Rr + 2 * r; cand += [(p[0] + s * hh, r) for p, hh, nn in zip(P, h, near) if nn for s in (-1, 1)]
            for wx in (Y0 + r, Y1 - r): dx = wx - P[:, 0]; g = (Rr + r) ** 2 - dx ** 2; cand += [(wx, p[1] + np.sqrt(gg)) for p, gg in zip(P, g) if gg > 0]
        Q = np.array(cand); Q = Q[(Q[:, 0] >= Y0 + r - 1e-6) & (Q[:, 0] <= Y1 - r + 1e-6) & (Q[:, 1] >= r - 1e-6)]
        if len(C): Q = Q[(np.linalg.norm(Q[:, None] - P[None], axis=2) > (Rr + r)[None] - 1e-4).all(1)]
        Q = Q[Q[:, 1] + r * .4 < top(Q[:, 0])]
        if not len(Q): fails += 1; continue
        s = Q[:, 1] + r_.uniform(0, .10, len(Q)); q = Q[np.argmin(s)]; C.append((q[0], q[1], r)); kinds.append(k)
    B_ = []                                                                    # 后一层：退进去十几厘米，位置跟前层错开
    for _ in range(4000):
        r = np.clip(r_.lognormal(np.log(.044), .3), .024, .075); y, h = r_.uniform(Y0 + r, Y1 - r), r_.uniform(r, 1.1); Q = np.array(B_).reshape(-1, 4)
        if h + r * .3 < top(y) and (not len(Q) or (np.hypot(Q[:, 0] - y, Q[:, 1] - h) > (Q[:, 2] + r) * .86).all()): B_.append((y, h, r, r_.choice(2, p=(.6, .4))))
        if len(B_) > 330: break
    P = np.array(C); F_ = []
    for _ in range(6000):
        y, h, r = r_.uniform(Y0, Y1), r_.uniform(.02, 1.0), r_.uniform(.004, .011); Q = np.array(F_).reshape(-1, 3)
        if h < top(y) - .06 and (np.hypot(P[:, 0] - y, P[:, 1] - h) > P[:, 2] * .97 + r).all() and (not len(Q) or (np.hypot(Q[:, 0] - y, Q[:, 1] - h) > Q[:, 2] + r).all()): F_.append((y, h, r))
        if len(F_) > 170: break
    np.savez(O + 'stack_wood.npz', c=np.array(C, 'f4'), k=np.array(kinds, 'i4'), f=np.array(F_, 'f4'), b=np.array(B_, 'f4')); print('wood', len(C), 'fill', len(F_), 'back', len(B_))
def heap(name, n, L, W, H, R, seed, thick, spread, rim, radial=0., ncand=7):
    """在圆匾里一件件放：每件试几个位置，落在最低的那个（会往低处滑），查高度场取支撑和倾角，再把自己的厚度写回高度场"""
    r_ = np.random.default_rng(seed); G = 300; S = R * 2.3; px = G / S; yy, xx = np.mgrid[0:G, 0:G].astype('f4'); wx = xx / px - S / 2; wy = yy / px - S / 2; rr = np.hypot(wx, wy); hf = np.where(rr > R, rim, .004 * (rr / R) ** 2 - .004).astype('f4'); out = []; T = np.linspace(-.5, .5, 9); Vv = np.linspace(-.5, .5, 3)
    for i in range(n):
        best = None
        for c_ in range(ncand):
            a = r_.uniform(0, 6.283); d = R * np.sqrt(r_.random()) * spread; x, y = d * np.cos(a), d * np.sin(a); l = L * r_.uniform(.72, 1.22); w = W * r_.uniform(.8, 1.2); yaw = a + r_.normal(0, .35) if r_.random() < radial * (d / R) ** 2 else r_.uniform(0, 6.283); c, s = np.cos(yaw), np.sin(yaw); ts = T * l; vs = Vv * w
            ix = np.clip(((x + ts[:, None] * c - vs[None] * s + S / 2) * px).astype(int), 0, G - 1); iy = np.clip(((y + ts[:, None] * s + vs[None] * c + S / 2) * px).astype(int), 0, G - 1); h = hf[iy, ix].max(1); i0 = int(np.argmax(h[:5])); i1 = 4 + int(np.argmax(h[4:])); sl = (h[i1] - h[i0]) / max(ts[i1] - ts[i0], .02) if i1 != i0 else 0.; sl = float(np.clip(sl, -.40, .40)); z0 = (h - sl * ts).max(); sc = z0 + r_.uniform(0, .004) + .010 * (np.sin(x * 9 + seed) * np.sin(y * 8 + 1.3))
            if best is None or sc < best[0]: best = (sc, x, y, z0, yaw, sl, l, w, c, s)
        _, x, y, z0, yaw, sl, l, w, c, s = best; out.append((x, y, z0 + H * .5, yaw, sl, l / L, w / W, r_.uniform(-.5, .5))); q = int(l * px) + 3; cx, cy = int((x + S / 2) * px), int((y + S / 2) * px); sy, sx = slice(max(0, cy - q), cy + q), slice(max(0, cx - q), cx + q)
        lx = (wx[sy, sx] - x) * c + (wy[sy, sx] - y) * s; ly = -(wx[sy, sx] - x) * s + (wy[sy, sx] - y) * c; m = (np.abs(lx) < l / 2) & (np.abs(ly) < w / 2); sub = hf[sy, sx]; sub[m] = np.maximum(sub[m], (z0 + sl * lx + H * np.sqrt(np.clip(1 - (ly / (w / 2)) ** 2, 0, 1)) * thick)[m])
    np.savez(O + f'stack_{name}.npz', p=np.array(out, 'f4')); z = np.array([o[2] for o in out]); print(name, len(out), 'z', np.percentile(z, [5, 50, 95, 100]).round(3))
if __name__ == '__main__':
    a = sys.argv[1:] or ['wood', 'chili', 'radish']
    if 'wood' in a: wood()
    if 'chili' in a: heap('chili', 760, .074, .0125, .010, .425, 3, .75, .97, .026)
    if 'radish' in a: heap('radish', 270, .115, .0165, .008, .425, 8, .75, 1.02, .026, .75)
