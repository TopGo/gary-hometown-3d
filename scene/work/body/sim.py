"""跑一段裤腿模拟：sim.py L|R 开始秒 结束秒 输出.npz [--quick]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, time, math, os
import ctypes as ct, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT_DIR + '/scene'); import mod_body as B
_L = ct.CDLL(HERE + ('/libcloth.dylib' if sys.platform == 'darwin' else '/libcloth.so')); _L.run.restype = ct.c_longlong
def crun(*a):
    v = []
    for q in a:
        if isinstance(q, np.ndarray): v.append(q.ctypes.data_as(ct.c_void_p))
        elif isinstance(q, (int, np.integer)): v.append(ct.c_longlong(int(q)))
        else: v.append(ct.c_double(float(q)))
    return _L.run(*v)
def shoe_sdf():
    d = np.load(HERE + '/shoe_sdf.npz'); return np.ascontiguousarray(d['s'], float), np.array(d['o'], float), float(d['h'])
def build_cloth(nc=132, cell=.0037, length=1.0):
    h = [0.]
    while h[-1] < length: h.append(h[-1] + (cell if h[-1] < .58 else min(.010, cell + (h[-1] - .58) * .03)))
    h = np.array(h) * length / h[-1]; nr = len(h); C = np.interp(h, [0, .02, .10, .25, .45, .60, 1.0], [.400, .404, .420, .440, .468, .500, .600]); return h, C, nr
def tapered(G, side):
    o = 'L' if side == 'R' else 'R'; bones = ['thigh' + side, 'shin' + side, 'foot' + side, 'thigh' + o, 'shin' + o]
    # 骨, a, ra, b, rb, 厚  —— 大腿局部原点在膝、z 朝胯；小腿局部原点在踝、z 朝膝，y 朝前
    c = [[0, 0, 0, B.LT, .086, 0, .004, 0, .058, .002], [0, 0, .010, .012, .056, 0, .010, -.012, .054, .002], [1, 0, .004, B.LS, .054, 0, -.018, .285, .055, .002], [1, 0, -.018, .285, .055, 0, .000, .015, .037, .002], [1, 0, .012, B.LS - .03, .047, 0, .010, .06, .031, .002], [3, 0, 0, B.LT, .086, 0, 0, 0, .062, .014], [4, 0, 0, B.LS, .058, 0, -.01, .04, .046, .014]]
    return bones, np.array(c, float)
PRM = dict(length=1.0, hem=.40, B=3e-5, na=1.0, knee=.05, mu=.35, mus=.75, rho=.33, cell=.0037, nc=132, ky=45., pr=.06, sub=20)
def sim(side, t0, t1, quick=False, sub=2, ns=20, seed=1, verbose=True, settle=1.3, log=print, gz=0.):
    tw = int(round(dict(L=.095, R=.070)[side] * PRM['nc']))
    nc = int(PRM['nc']); ns = int(PRM['sub']); h, C, nr = build_cloth(nc, PRM['cell'], PRM['length']); C = C + (PRM['hem'] - .400) * np.interp(h, [0, .05, .12, .25], [1, 1, .6, 0]); G = B.gait(sub=sub); fps = G['fps']; i0, i1 = int(round(t0 * fps)), int(round(t1 * fps)); bones, cones = tapered(G, side); sg = 1 if side == 'R' else -1
    MM = np.stack([G[b] for b in bones], 1)[:, :, :3]; a = 2 * np.pi * np.arange(nc) / nc; ring = np.stack([np.cos(a) * sg, np.sin(a)], -1)          # j=0 外侧
    top = B.LS + .372; H0 = h[-1]; rho = PRM['rho']; dAv = np.gradient(h); area = dAv[:, None] * (C / nc)[:, None]; m = np.repeat(rho * area, nc, 1).ravel(); hem = h < .019; m = m * np.repeat(np.where(hem, 2.2, 1.), nc); w = 1 / m; w[-nc * 2:] = 0
    # 起始：套在腿外面、竖向压扁的筒，再放回真实长度
    r = C / (2 * np.pi); z_tot = top + .040; sc = z_tot / H0; zl = h * sc - .040; Lz = lambda zl: zl
    def world(i, zl, rr, off=0.):       # 腿局部：小腿段、大腿段
        P = np.empty((len(zl), nc, 3)); 
        for q, z in enumerate(zl):
            if z < B.LS: k = 1; p = np.c_[ring * rr[q], np.full(nc, z)]; p[:, 1] += np.interp(z, [-.06, .05, .2, B.LS], [.030, .012, -.004, .002])
            else: k = 0; p = np.c_[ring * rr[q], np.full(nc, z - B.LS)]
            P[q] = p @ MM[i, k, :, :3].T + MM[i, k, :, 3]
        return P
    rng = np.random.default_rng(seed + (7 if side == 'L' else 0)); x = world(i0, zl, r * np.interp(zl, [-.06, 0, .1, .9], [1.16, 1.10, 1., 1.])); x += rng.normal(0, .0008, x.shape); x = x.reshape(-1, 3); v = np.zeros_like(x)
    Lh = C / nc; Lv = np.diff(h); Bd = PRM['B']; Q = np.stack(np.broadcast_arrays(np.cos(a)[None] * .08, np.sin(a)[None] * .08, h[:, None]), -1)
    def fn(f, sd, n=40): r_ = np.random.default_rng(sd); k = r_.normal(size=(n, 3)); k = k / np.linalg.norm(k, axis=1, keepdims=True) * f * r_.uniform(.6, 1.6, (n, 1)); return np.sin(Q @ k.T * 2 * np.pi + r_.uniform(0, 6.28, n)).sum(-1) / math.sqrt(n / 2)
    s0 = seed * 10 + (5 if side == 'L' else 0); na = PRM['na']; nzh = na * (.016 * fn(8., s0) + .020 * fn(19., s0 + 1) + .012 * fn(38., s0 + 4)); nzv = na * (.014 * fn(8., s0 + 2) + .020 * fn(18., s0 + 3) + .014 * fn(36., s0 + 5)); kz = h - (h[-1] - .372 - .02); kn = PRM['knee'] * np.exp(-(kz / .085) ** 2)[:, None] * np.clip(np.sin(a), 0, 1)[None] ** .7; nzh = nzh + kn * .8; nzv = nzv + kn; jj = (np.arange(nc) - tw) % (nc // 2); seam = np.minimum(jj, (nc // 2) - jj); nzv = nzv - .022 * np.exp(-(seam / 1.4) ** 2)[None] * (1 + .8 * np.sin(h * 2 * np.pi / .034))[:, None]      # 侧缝线抽紧一点
    pk = 1 + .035 * np.exp(-(h / .004) ** 2) - .030 * np.exp(-((h - .016) / .003) ** 2); Lh2 = Lh[:, None] * pk[:, None] * (1 + np.where(hem[:, None], .3, 1) * nzh); Lv2 = Lv[:, None] * (1 + nzv[1:]); Ls = np.hypot(Lv2, (Lh2[1:] + Lh2[:-1]) / 2); hh = np.gradient(h); kbv = Bd * Lh / hh ** 3 * np.where(hem, 9., 1.); kbh = Bd * hh / Lh ** 3 * np.where(hem, 5., 1.); stiff = np.ones(nc); 
    for j0 in (tw, tw + nc // 2): stiff[(j0 + np.array([-1, 0, 1])) % nc] = [2.5, 6., 2.5]
    sdf, so, sh = shoe_sdf(); sdf = np.ascontiguousarray(sdf if side == 'R' else sdf[::-1]); sn = np.array(sdf.shape, np.int64); so = so if side == 'R' else np.array([-(so[0] + sh * (sdf.shape[0] - 1)), so[1], so[2]])
    pin = lambda i: np.ascontiguousarray(world(i, zl[-2:], r[-2:]).reshape(-1, 3)); hs = 1 << 16; P = np.empty((600000, 2), np.int64); head = np.empty(hs, np.int64); nxt = np.empty(len(x), np.int64); dm = PRM['cell'] * 1.05; rv = np.zeros(nr * nc); rh = np.zeros(nr * nc); nrm = np.zeros((nr * nc, 3)); hvv = np.ascontiguousarray(hh, float); hhv = np.ascontiguousarray(Lh, float); pr = [0.]; dt = 1 / fps / ns; out = []; g0 = float(gz); T = time.time(); MMc = np.ascontiguousarray(MM); st = [0]
    Lvf, Lhf, Lsf = [np.ascontiguousarray(q, float) for q in (Lv2, Lh2, Ls)]; cones = np.ascontiguousarray(cones, float); kbv, kbh = np.ascontiguousarray(kbv), np.ascontiguousarray(kbh); x = np.ascontiguousarray(x); 
    def step(i, i2, damp, l0, l1):
        pa, pb = pin(i), pin(i2); st[0] = crun(x, v, w, nr, nc, Lvf, Lhf, Lsf, 1 / 400., 1 / 250., 1 / 25., kbv, kbh, stiff, MMc[i].copy(), MMc[i2].copy(), len(bones), pa, pb, len(pa), cones, len(cones), sdf, sn, so, sh, 2, .0016, PRM['mu'], PRM['mus'], g0, dt, ns, damp, P, len(P), head, nxt, hs, dm, 8, st[0], l0, l1, 0., 9.81, rv, rh, nrm, PRM['ky'], pr[0], hvv, hhv)
    settle = PRM.get('settle', settle); n = int(settle * fps); l0 = z_tot / H0
    for k in range(n):
        l1 = min(1., (z_tot / H0) + (1 - z_tot / H0) * (k + 1) / (n * .45)); step(i0, i0, 6., l0, l1); l0 = l1
        if k in (0, 5, n // 2, n - 1): q_ = np.linalg.norm(v, axis=1); iw = np.argsort(-q_)[:400]; log(f'settle {k}/{n} {time.time() - T:.1f}s pairs {st[0]} z {x[:, 2].min():.3f} vmax {q_.max():.2f} p99 {np.percentile(q_, 99):.2f} 行 {np.percentile(iw // nc, [5, 50, 95])} 列 {np.percentile(iw % nc, [5, 50, 95])}', flush=True)
    pr[0] = PRM['pr']; out.append(x.astype('f4').copy())
    for i in range(i0, i1):
        step(i, i + 1, 1.6, 1., 1.)
        if (i + 1 - i0) % sub == 0: out.append(x.astype('f4').copy())
        if (i - i0) % 60 == 0: log(f't={i / fps:.2f} {time.time() - T:.1f}s pairs {st[0]} vmax {np.abs(v).max():.2f}', flush=True)
    return dict(X=np.array(out), h=h, C=C, nc=nc, nr=nr, t0=i0 / fps, fps=fps / sub)
if __name__ == '__main__':
    av = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    if '--exr' in av: i = av.index('--exr'); av = av[:i] + av[i + 2:]
    for q in list(av):
        if '=' in q: k_, v_ = q.split('='); PRM[k_] = float(v_); av.remove(q)
    print(PRM, flush=True); side, t0, t1, o = av[0], float(av[1]), float(av[2]), av[3]
    if '--' in sys.argv: os.makedirs(ROOT_DIR + '/save', exist_ok=True); o = ROOT_DIR + '/save/' + o
    r = sim(side, t0, t1); r['X'] = r['X'].astype('f4'); np.savez(o, **r); print('saved', o, r['X'].shape, flush=True)
