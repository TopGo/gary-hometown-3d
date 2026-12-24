"""正式出图：--job far0|far1|close0|close1|door|geo。颜色 jpg、粗糙度 jpg、细节高度 16 位 png（±10 毫米）；geo 出网格高度和各种遮罩。"""
from surf import *; from compose import *; import layout as Y0, io
# 贴图分块（世界范围, 像素）。网格分区的边界和这里一致
TILES = {'far0': (-6.6, 0., -9.7, -.7, 2048, 2792), 'far1': (0., 6.6, -9.7, -.7, 2048, 2792), 'close0': (-1.5, .35, -6., -4.15, 2048, 2048), 'close1': (.35, 2.2, -6., -4.15, 2048, 2048), 'door': (-1.5, 2.2, -4.15, -.85, 2048, 1828)}
STEP = {'far0': .013, 'far1': .013, 'close0': .0020, 'close1': .0020, 'door': .006}      # 细节高度 = 高度 - 按这个尺度模糊的高度
def tile(z, save, u8, nt, nm):
    r = Reg(*TILES[nm]); o = blocks(r, ('col', 'rough', 'h_slab', 'h_soil', 'slabmask', 'stone_h'), nt=nt, say=True); sm = o['slabmask'] > .5
    d = np.where(sm, o['h_slab'] - blur(o['h_slab'], r, STEP[nm]), np.where(o['stone_h'] != 0, o['stone_h'], o['h_soil'] - blur(o['h_soil'], r, STEP[nm]))); print(nm, '细节', d.std(), np.abs(d).max())
    q = (np.clip(d / .02 + .5, 0, 1) * 65535 + .5).astype('u2'); c = u8(srgb(o['col'])); k = 1396 if nm.startswith('far') else None
    for i, s in enumerate([np.s_[:]] if k is None else [np.s_[:k], np.s_[k:]]):
        n = nm if k is None else f'{nm}{"ns"[i]}'; save(z, n + '_col.jpg', c[s], 94); save(z, n + '_rough.jpg', u8(o['rough'])[s], 90); save(z, n + '_disp.png', q[s])
def bil(a, r, X, Y):
    """在 r 的图上双线性取值"""
    u = np.clip((X - r.x0) / r.px - .5, 0, r.w - 1.001); v = np.clip((r.y1 - Y) / r.py - .5, 0, r.h - 1.001); i = u.astype('i4'); j = v.astype('i4'); fu = u - i; fv = v - j; return a[j, i] * (1 - fu) * (1 - fv) + a[j, i + 1] * fu * (1 - fv) + a[j + 1, i] * (1 - fu) * fv + a[j + 1, i + 1] * fu * fv
def geo(z, save, u8, nt):
    """网格：远处 2.5 厘米一格，特写 3.5 毫米一格"""
    keys = ('h_slab', 'h_soil', 'tread', 'moss', 'gard', 'bed', 'de', 'path', 'worn', 'wet', 'ditch', 'damp', 'mud', 'hard', 'lobe'); R0 = Reg(-6.7, 6.7, -9.8, -.6, 2680, 1840); F = blocks(R0, keys, nt=nt, say=True); print('远处高度好了', flush=True)
    Rc = Reg(-1.56, 2.26, -6.06, -4.05, 1910 + 0, 1005); C = blocks(Rc, ('h_slab', 'h_soil'), nt=nt); print('特写高度好了', flush=True)
    fs, fo = blur(F['h_slab'], R0, .010), blur(F['h_soil'], R0, .010); cs, co = blur(C['h_slab'], Rc, .0011), blur(C['h_soil'], Rc, .0016); ds = blur(F['h_slab'], R0, .005); out = {}
    ye = lambda x: np.interp(x, Y0.EX, Y0.EY); under = lambda x, y: .055 * ss(.010, .034, y - ye(x))          # 泥到了水泥底下就往下钻，不顶破水泥面
    def put(nm, X, Y, Z): out[nm] = np.stack([X, Y, Z], -1).astype('f4'); print(nm, X.shape, X.size)
    # 泥：远处规则格，特写格的边对上远处格的线性插值
    gx = np.linspace(-6.6, 6.6, 529); gy = np.r_[np.arange(-9.7, -4.2 + 1e-6, .025)]; X, Y = np.meshgrid(gx, gy); Zf = bil(fo, R0, X, Y) - under(X, Y); put('soil_far', X, Y, Zf)
    def far(x, y): u = (x + 6.6) / .025; v = (y + 9.7) / .025; i = np.clip(u.astype(int), 0, 527); j = np.clip(v.astype(int), 0, len(gy) - 2); a = u - i; b = v - j; return Zf[j, i] * (1 - a) * (1 - b) + Zf[j, i + 1] * a * (1 - b) + Zf[j + 1, i] * (1 - a) * b + Zf[j + 1, i + 1] * a * b
    X, Y = np.meshgrid(np.linspace(-1.5, 2.2, 1057 + 0), np.linspace(-6., -4.325, 480)); w = ss(0, .06, np.minimum(np.minimum(X + 1.5, 2.2 - X), Y + 6.)); put('soil_close', X, Y, far(X, Y) * (1 - w) + (bil(co, Rc, X, Y) - under(X, Y)) * w)
    # 水泥：列跟着断口走
    def slab(nm, x0, x1, nx, y1, ny, img, RR, y0=None, pw=1.):
        x = np.linspace(x0, x1, nx); a = ye(x) if y0 is None else np.full(nx, y0); t = np.linspace(0, 1, ny)[:, None] ** pw; Y = a + (y1 - a) * t; X = np.broadcast_to(x, Y.shape); Z = bil(img, RR, X, Y); return nm, X, Y, Z
    A = slab('slab_farw', -6.5, -1.5, 801, -.85, 190, fs, R0, None, 1.15); B = slab('slab_fare', 2.2, 6.5, 689, -.85, 190, fs, R0, None, 1.15); D = slab('slab_door', -1.5, 2.2, 463, -.85, 413, ds, R0, -4.15); E = slab('slab_close', -1.5, 2.2, 1585, -4.15, 240, cs, Rc)
    zl = lambda y: bil(ds, R0, np.full_like(y, -1.5), y); 
    nm, X, Y, Z = D; w = ss(0, .05, np.minimum(np.minimum(X + 1.5, 2.2 - X), Y + 4.15)); xi = np.round(np.interp(X, [-1.5, 2.2], [0, 1]) * 0) ; Z = Z * w + bil(fs, R0, X, Y) * (1 - w); put(nm, X, Y, Z)
    nm, X, Y, Z = E; w = ss(0, .05, np.minimum(np.minimum(X + 1.5, 2.2 - X), -4.15 - Y)); Z = Z * w + bil(fs, R0, X, Y) * (1 - w); put(nm, X, Y, Z)
    for nm, X, Y, Z in (A, B): put(nm, X, Y, Z)
    # 断口立面：往下 7 厘米，凹凸不平
    x = np.linspace(-6.5, 6.5, 3251); q = np.linspace(0, 1, 9)[:, None]; r1 = Reg.pts(np.broadcast_to(x, (9, len(x))), q * .075 + .0, .003); of = (-.006 * np.sin(q * 3.1) + .012 * q + .0075 * fbm(r1, 24., 4, 201) * ss(0, .25, q)); Yq = ye(x) + of; Zt = np.where((x > -1.5) & (x < 2.2), bil(cs, Rc, x, ye(x)), bil(fs, R0, x, ye(x))); put('cliff', np.broadcast_to(x, Yq.shape), Yq, Zt - q * .075)
    # 给别人用的高度表：1 厘米一格
    gx = np.linspace(-6.6, 6.6, 1321); gy = np.linspace(-9.7, -.7, 901); X, Y = np.meshgrid(gx, gy); sl = Y > ye(X); H = np.where(sl, bil(ds, R0, X, Y), bil(fo, R0, X, Y)); cl = (X > -1.44) & (X < 2.14) & (Y > -5.94) & (Y < -4.2); H = np.where(cl, np.where(sl, bil(cs, Rc, X, Y), bil(blur(co, Rc, .003), Rc, X, Y)), H); out['height'] = H.astype('f4'); out['edge'] = np.stack([Y0.EX, Y0.EY], -1)[::4].astype('f4')
    for k in keys[2:]: out['m_' + k] = np.clip(F[k][::4, ::4], -2, 2).astype('f2')        # 2 厘米一格的遮罩，第 0 行是北边；范围 x -6.7…6.7 y -9.8…-0.6
    b = io.BytesIO(); np.savez_compressed(b, **out); z.writestr('geo.npz', b.getvalue())
def run(z, save, u8, nt, job): geo(z, save, u8, nt) if job == 'geo' else tile(z, save, u8, nt, job)
