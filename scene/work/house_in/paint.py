"""house_in 贴图合成（云端跑，本机内存紧）。build() 是入口：装 cv2/scipy，按 HI_JOBS 并行画，结果写 {root}/save/hi__*.，由 work/house_in/fetch.py 取回放进 scene/tex/house_in/。不参与总装。
墙：展开图，x=从屋里正对墙看的左→右（米），z=离地高度。地：x −2.2…2.2，y 0…6.4。高度图单位毫米，统一映射 [-7,+3] → [0,1]。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import os, sys, subprocess, time, math, json
R = ROOT_DIR; L = '/tmp/w/pylib'
def build():
    t = time.time(); py = sys.prefix + '/bin/python3.13'
    if not os.path.isdir(L + '/cv2'):
        subprocess.run([py, '-m', 'ensurepip'], capture_output=True); r = subprocess.run([py, '-m', 'pip', 'install', '-q', '--target', L, 'opencv-python-headless', 'scipy', 'pillow'], capture_output=True, text=True); print('NOTE pip', r.returncode, flush=True)
    os.makedirs(R + '/save', exist_ok=True); jobs = open(R + '/scene/tex/house_in/_jobs.txt').read().split(); from concurrent.futures import ThreadPoolExecutor
    def one(j): p = subprocess.run([py, os.path.abspath(__file__), j], capture_output=True, text=True, env={**os.environ, 'HOMETOWN_ROOT': R, 'OMP_NUM_THREADS': '4'}); return j, p.returncode, p.stdout + p.stderr
    with ThreadPoolExecutor(4) as ex:
        for j, rc, o in ex.map(one, jobs): print('NOTE', j, 'rc', rc, ('Error ' + o[-900:].replace('\n', ' | ')) if rc else o[-200:].replace('\n', ' | '), flush=True)
    print('NOTE paint', round(time.time() - t, 1), 's', flush=True)
if __name__ != '__main__': raise_ = None
else:
    sys.path.insert(0, L)
if __name__ == '__main__':
    import numpy as np, cv2
    from scipy.special import erf
    from scipy.spatial import cKDTree
    PH = R + '/assets/ph/tex'; OUT = R + '/save'; SRC = R + '/scene/tex/house_in'; f4 = np.float32; H0, H1 = -7., 3.
    lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4).astype(f4)
    enc = lambda l: np.where(l <= .0031308, 12.92 * l, 1.055 * np.power(np.clip(l, 1e-6, 1), 1 / 2.4) - .055).astype(f4)
    def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
    def u01(x): return (.5 * (1 + erf((x - x.mean()) / (x.std() * 1.41421 + 1e-9)))).astype(f4)
    def c3(*v): return np.array(v, f4)[None, None]
    def mix(a, b, m): m = m[..., None] if getattr(m, 'ndim', 0) == 2 and (getattr(a, 'ndim', 0) == 3 or getattr(b, 'ndim', 0) == 3) else m; return a * (1 - m) + b * m
    class Cv:
        """一张画布：米制坐标 + 噪声、扫描贴图取样、裂纹"""
        def __init__(s, w, h, ppm, seed): s.w, s.h, s.ppm = w, h, ppm; s.W, s.H = int(round(w * ppm)), int(round(h * ppm)); s.seed = seed; s.X = ((np.arange(s.W) + .5) / ppm).astype(f4)[None, :]; s.Z = ((s.H - .5 - np.arange(s.H)) / ppm).astype(f4)[:, None]
        def r(s, k): return np.random.default_rng(s.seed * 1009 + k)
        def val(s, sx, sy, k):
            r = s.r(k); px, py = sx * s.ppm, sy * s.ppm; nx, ny = int(s.W / px) + 4, int(s.H / py) + 4; g = r.random((ny, nx), f4); up = cv2.resize(g, (max(nx, int(nx * px)), max(ny, int(ny * py))), interpolation=cv2.INTER_CUBIC); ox, oy = int((1 + r.random()) * px), int((1 + r.random()) * py); return up[oy:oy + s.H, ox:ox + s.W]
        def fbm(s, sx, k, oct=6, gain=.5, sy=None, raw=False):
            sy = sy or sx; o = np.zeros((s.H, s.W), f4)
            for i in range(oct):
                if min(sx, sy) / 2 ** i * s.ppm < 1.6: break
                o += gain ** i * s.val(sx / 2 ** i, sy / 2 ** i, k * 31 + i)
            return o if raw else u01(o)
        def blur(s, x, m): sg = m * s.ppm; return x if sg < .3 else cv2.GaussianBlur(x, (0, 0), sg) if sg < 30 else cv2.resize(cv2.GaussianBlur(cv2.resize(x, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), (0, 0), sg / 8), (s.W, s.H), interpolation=cv2.INTER_CUBIC)
        def hp(s, x, m): return x - s.blur(x, m)
        def scan(s, tex, kind, size, k, gray=True, rot=True, two=True):
            p = [f'{PH}/{tex}/{kind}.{e}' for e in ('jpg', 'png')]; im = cv2.imread([q for q in p if os.path.exists(q)][0], cv2.IMREAD_UNCHANGED); im = im.astype(f4) / (65535. if im.dtype == np.uint16 else 255.)
            if im.ndim == 3: im = im[..., :3][..., ::-1]
            if kind == 'diff': im = lin(im)
            if im.ndim == 3 and gray: im = im @ np.array([.2126, .7152, .0722], f4)
            n = int(size * s.ppm); im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA if n < im.shape[0] else cv2.INTER_CUBIC)
            def lay(q): r = s.r(q); a = np.rot90(im, int(r.integers(4))) if rot else im; a = a[:, ::-1] if r.random() < .5 else a; ox, oy = r.integers(n, size=2); return a[np.ix_((np.arange(s.H) + oy) % n, (np.arange(s.W) + ox) % n)]
            a = lay(k * 77 + 1)
            return a if not two else mix(a, lay(k * 77 + 2), ss(s.fbm(size * .3, k * 77 + 3, 4), .42, .58))
        def cells(s, size, k, warp=.35):
            """抖动格点的 Voronoi：返回 (格号, 每格随机数, 离边界的距离米, 格心x, 格心z)"""
            r = s.r(k); nx, nz = int(s.w / size) + 3, int(s.h / size) + 3; gx, gz = np.meshgrid(np.arange(nx) - 1, np.arange(nz) - 1); P = np.stack([(gx + r.random(gx.shape)) * size, (gz + r.random(gx.shape)) * size], -1).reshape(-1, 2)
            wx, wz = (s.fbm(size * 1.4, k + 1, 4, raw=True) - 1.) * size * warp * 2, (s.fbm(size * 1.4, k + 2, 4, raw=True) - 1.) * size * warp * 2; Q = np.stack([s.X + wx, s.Z + wz], -1).reshape(-1, 2); d, i = cKDTree(P).query(Q, k=2, workers=-1); rn = r.random(len(P)).astype(f4); i0 = i[:, 0]
            sh = (s.H, s.W); return i0.reshape(sh), rn[i0].reshape(sh), ((d[:, 1] - d[:, 0]) / 2).reshape(sh).astype(f4), P[i0, 0].reshape(sh).astype(f4), P[i0, 1].reshape(sh).astype(f4)
        def dist(s, m): return cv2.distanceTransform((m > .5).astype('u1'), cv2.DIST_L2, 5).astype(f4) / s.ppm      # m 内部每点到边界的距离
        def path(s, r, p, ang, Ln, wander=.32, pull=.12, step=.011, lim=9.):
            P = [p]; a = ang
            for i in range(int(Ln / step)): a += r.normal(0, wander) + (ang - a) * pull; a = min(max(a, ang - lim), ang + lim); q = step * r.uniform(.5, 1.6); p = (p[0] + math.cos(a) * q, p[1] + math.sin(a) * q); P.append(p)
            return P
        def draw(s, m, P, w, taper=True, r=None):
            """在 uint8 蒙版上画一条宽 w 米的线（不足一像素就变淡）"""
            q = [(int(x * s.ppm * 16), int((s.h - z) * s.ppm * 16)) for x, z in P]; n = len(q)
            j = np.convolve(r.uniform(.35, 1.45, n + 12), np.ones(7) / 7, 'same')[6:6 + n] if r is not None and n > 1 else np.ones(max(n, 1))        # 粗细慢慢变，不要一节一节
            for i in range(n - 1): k = (1 - (i / n) ** 2 * .75) if taper else 1.; k *= float(j[i]); t = w * k * s.ppm; cv2.line(m, q[i], q[i + 1], int(min(255, 255 * min(1, t))), max(1, int(round(t))), cv2.LINE_AA, 4)
        def crack(s, m, r, p, ang, Ln, w, br=.10, depth=0, **kw):
            P = s.path(r, p, ang, Ln, **kw); s.draw(m, P, w, r=r)
            if depth < 3:
                for i in range(6, len(P), 7):
                    if r.random() < br: s.crack(m, r, P[i], ang + r.choice([-1, 1]) * r.uniform(.5, 1.25), Ln * r.uniform(.12, .42), w * .6, br * .7, depth + 1, **kw)
        def crackline(s, M, r, p, ang, Ln, w, one=False, depth=0, wander=.17, pull=.030):
            """一条真裂缝：M=(暗缝, 塞灰, 崩边) 三张 uint8；两头渐细（one=True 只有尾巴渐细），宽窄慢慢变，边上掉渣"""
            P = s.path(r, p, ang, Ln, wander, pull, .0055, .80); n = len(P); kx = 0.; ky = 0.
            for i in range(1, n):                 # 隔一段折一下，不打圈
                if r.random() < .05: a_ = r.choice([-1, 1]) * r.uniform(.004, .014); kx += -math.sin(ang) * a_; ky += math.cos(ang) * a_
                P[i] = (P[i][0] + kx, P[i][1] + ky)
            t = np.linspace(0, 1, n); pr = np.clip(1 - t, 0, 1) ** .7 if one else np.clip(np.sin(np.pi * t), 0, 1) ** .75; sm = lambda k, a, b: np.interp(np.arange(n), np.linspace(0, n - 1, max(3, int(n / k) + 2)), r.uniform(a, b, max(3, int(n / k) + 2))); wi = w * .98 * pr * sm(13, .12, 1.5) * sm(3, .6, 1.4); fl = np.clip((sm(20, 0., 1.) - .30) / .42, 0, 1)
            q = [(int(x * s.ppm * 16), int((s.h - z) * s.ppm * 16)) for x, z in P]
            for i in range(n - 1):
                tk = wi[i] * s.ppm
                if tk < .10: continue
                a = int(255 * min(1, tk)); cv2.line(M[0], q[i], q[i + 1], a, max(1, int(round(tk))), cv2.LINE_AA, 4)
                if fl[i] > .05: cv2.line(M[1], q[i], q[i + 1], int(255 * fl[i]), max(1, int(round(tk))) + 1, cv2.LINE_AA, 4)
                if r.random() < .085 * pr[i] + .01:
                    g = r.uniform(.0018, .0085) * (.4 + pr[i]); sd = r.choice([-1, 1]); th = math.atan2(P[i + 1][1] - P[i][1], P[i + 1][0] - P[i][0]); cx, cz = P[i][0] - math.sin(th) * sd * g * .55, P[i][1] + math.cos(th) * sd * g * .55; m = int(r.integers(5, 9)); V = [(int((cx + g * r.uniform(.45, 1.25) * math.cos(th + 6.283 * j / m) * 1.5) * s.ppm * 16), int((s.h - cz - g * r.uniform(.4, 1.1) * math.sin(th + 6.283 * j / m)) * s.ppm * 16)) for j in range(m)]; cv2.fillPoly(M[2], [np.array(V, 'i4')], int(r.uniform(120, 255)), cv2.LINE_AA, 4)
                if depth < 2 and i > 8 and r.random() < .010: s.crackline(M, r, P[i], ang + r.choice([-1, 1]) * r.uniform(.5, 1.3), Ln * r.uniform(.10, .38), max(wi[i] * .8, w * .25), True, depth + 1, wander, pull)
        def png(s, name, x, z, w, rot=0.):
            """把一张自己画的 RGBA 小图放到 (x,z)=中心、宽 w 米；返回 (rgb线性, alpha)"""
            im = cv2.imread(f'{SRC}/{name}', cv2.IMREAD_UNCHANGED).astype(f4) / 255.; im = np.dstack([im, np.ones(im.shape[:2], f4)]) if im.shape[2] == 3 else im; k = w * s.ppm / im.shape[1]; M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), rot, k); M[0, 2] += x * s.ppm - im.shape[1] / 2; M[1, 2] += (s.h - z) * s.ppm - im.shape[0] / 2
            pre = im.copy(); pre[..., :3] *= pre[..., 3:]
            if k < .7: pre = cv2.GaussianBlur(pre, (0, 0), .4 / k)
            o = cv2.warpAffine(pre, M, (s.W, s.H), flags=cv2.INTER_LINEAR); a = o[..., 3]; return lin(np.clip(o[..., 2::-1] / np.maximum(a, 1e-3)[..., None], 0, 1)), a
        def rect(s, x, z, w, h, rot=0., soft=.002, wob=.0):
            c, q = math.cos(rot), math.sin(rot); dx, dz = s.X - x, s.Z - z; a, b = dx * c + dz * q, -dx * q + dz * c
            if wob: a = a + (s.fbm(.16, int(x * 91 + z * 37), 6, .62) - .5) * wob; b = b + (s.fbm(.16, int(x * 53 + z * 11) + 5, 6, .62) - .5) * wob
            return ss(np.minimum(w / 2 - np.abs(a), h / 2 - np.abs(b)), -soft, soft)
        def save(s, tag, col, ro, h, cuts=((0, 1, 1.),), rows=(0, 1.)):
            """cuts: (x0,x1 占比, 缩放)"""
            r0, r1 = int(rows[0] * s.H), int(rows[1] * s.H)
            for i, (a, b, k) in enumerate(cuts):
                sl = (slice(r0, r1), slice(int(a * s.W), int(b * s.W))); t = tag + (chr(97 + i) if len(cuts) > 1 else ''); f = (lambda im: cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)) if k != 1 else (lambda im: im)
                rg = np.random.default_rng(5); C = enc(np.clip(f(np.ascontiguousarray(col[sl])), 0, 1)); C = C + (rg.random(C.shape, f4) - .5) / 255.
                cv2.imwrite(f'{OUT}/hi__{t}_c.jpg', (np.clip(C, 0, 1)[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 94, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111]); cv2.imwrite(f'{OUT}/hi__{t}_r.jpg', (np.clip(f(np.ascontiguousarray(ro[sl])), 0, 1) * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(f'{OUT}/hi__{t}_h.png', (np.clip((f(np.ascontiguousarray(h[sl])) - H0) / (H1 - H0), 0, 1) * 65535 + .5).astype('u2')); print(t, C.shape, 'mean', [round(float(v), 3) for v in col[sl].mean((0, 1))])

    # ------------------------------------------------------------ 墙
    LIME, YEL, DIRT, UNDER, MUD = c3(.590, .580, .545), c3(.485, .466, .418), c3(.205, .195, .175), c3(.405, .388, .345), c3(.200, .162, .118)
    def wall(tag, w, ppm, seed, holes=(), damp=.55, damp_x=None, peel=1., leaks=(), ghosts=(), cement=(), soot=None, cracks=(), extra=None, cuts=((0, 1, 1.),), grime=(), yellow=.5, rub=.9, spots=(), pscale=.30, papers=(), hands=(), spalls=(), lx=1., thin=.5, runs=1., geo=None, edge=1., rim=0.):
        t0 = time.time(); c = Cv(w, 2.8, ppm, seed); X, Z = c.X, c.Z; r = c.r(1)
        # 白灰底：刷痕、发黄、积灰
        big = u01(c.fbm(1.35, 10, 3, .40) + .95 * c.fbm(.42, 17, 4, .45, sy=2.1)); mid = u01(c.fbm(.32, 11, 5) + 1.1 * c.fbm(.12, 16, 4, .5, sy=.8)); bh_, bv_ = c.fbm(.34, 12, 4, .6, sy=.035), c.fbm(.035, 13, 4, .6, sy=.42); sel = ss(c.fbm(.55, 9, 4), .35, .65); br = u01(bh_ * sel + bv_ * (1 - sel) + .5 * c.fbm(.07, 8, 4)); br2 = c.fbm(.016, 7, 4, .6, sy=.12)
        col = mix(LIME, YEL, np.clip(yellow * .42 + yellow * .70 * (big - .4), 0, 1)); col = col * (1 + .046 * (mid - .5) + .038 * (br - .5) + .022 * (br2 - .5))[..., None]
        g = c.scan('white_plaster_02', 'diff', 1.5, 20); g = c.hp(g, .05) / g.mean(); col = col * np.clip(1 + .55 * g, .6, 1.25)[..., None]; wp = c.scan('plastered_wall_04', 'diff', 2.1, 21); col = col * np.clip(c.blur(wp, .004) / wp.mean(), .85, 1.15)[..., None]
        ro = np.full((c.H, c.W), .9, f4); d1 = c.scan('white_plaster_02', 'disp', 1.5, 20); d1 = c.hp(d1, .02); h = .45 * d1 / (d1.std() + 1e-6) * .35 + .8 * (c.fbm(.13, 14, 4) - .5) + .25 * (br - .5)
        # 离洞口边的距离（内外都算），洞口竖边和上边
        dh = np.full((c.H, c.W), 9., f4)
        for (a, b, z0, z1) in holes: dx = np.abs(np.minimum(X - a, b - X)); inz = (Z < z1 + .3) & (Z > z0 - .3); dv = np.where(Z < z1, np.minimum(np.abs(X - a), np.abs(X - b)), np.hypot(np.minimum(np.abs(X - a), np.abs(X - b)), Z - z1)); dt = np.where((X > a) & (X < b), np.abs(Z - z1), 9.); ds = np.where((X > a) & (X < b), np.abs(Z - z0), 9.) if z0 > .1 else 9.; dh = np.minimum(dh, np.where(Z > z0 - .02, np.minimum(np.minimum(dv, dt), ds), 9.))
        # 剥落分四种：① 整片空鼓掉到砖（big）② 顺着缝的细长条，只掉到底灰（slim）③ 只掉表层白灰（thin，淡，没有边线）④ 洞口棱角磕掉
        dk = damp * (damp_x(X) if damp_x else 1.); T1 = dk * (.55 + .95 * c.fbm(.9, 30, 5, .55, sy=9.)[c.H // 2][None, :]); tn = (c.fbm(.16, 31, 5) - .5) * .22; zz = Z / np.maximum(T1, .05) + tn
        N2 = c.fbm(.05, 34, 5, .6); N1 = c.fbm(.30, 32, 6, .55); ci, cr, ce, cx, cz = c.cells(.062, 33, .55); _, cr2, ce2, cx2, cz2 = c.cells(.017, 36, .5)
        ixy = lambda ax, az: (np.clip(((c.h - az) * ppm).astype(int), 0, c.H - 1), np.clip((ax * ppm).astype(int), 0, c.W - 1)); I1, I2 = ixy(cx, cz), ixy(cx2, cz2); lump, rag = c.fbm(.42, 37, 5, .5), c.fbm(.11, 38, 6, .58)
        K = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(mm / 1000 * ppm)) * 2 + 1,) * 2); clean = lambda m, a, b: cv2.morphologyEx(cv2.morphologyEx(m.astype('u1'), cv2.MORPH_OPEN, K(a)), cv2.MORPH_CLOSE, K(b)).astype(f4)
        def crisp(m): return ss(c.blur(m, .0010), .3, .7)
        big_, slim_ = np.zeros((c.H, c.W), f4), np.zeros((c.H, c.W), f4)
        for (x, z, rx, rz, kind, amp) in spalls:
            f = 1 - np.sqrt(((X - x) / rx) ** 2 + ((Z - z) / rz) ** 2) + amp * (lump - .5) * 1.5 + .42 * amp * (rag - .5)
            if kind == 'big': fc = .30 * f + .45 * f[I1] + .25 * f[I2] + .05 * (cr - .5) + .03 * (cr2 - .5); big_ = np.maximum(big_, fc > 0)          # 断口按碎块走，有折角
            else:                                   # rx=半宽，rz=半长，amp=倾斜（弧度）
                rr = np.random.default_rng(int(x * 977 + z * 131)); lm = np.zeros((c.H, c.W), 'u1'); pa = c.path(rr, (x - math.sin(amp) * rz, z + math.cos(amp) * rz), -1.571 + amp, rz * 2, .42, .10); c.draw(lm, pa, rx * .9, False, rr)
                for q in range(3): j = int(rr.integers(4, len(pa) - 4)); c.draw(lm, c.path(rr, pa[j], -1.571 + amp + rr.choice([-1, 1]) * rr.uniform(.6, 1.3), rr.uniform(.05, .16), .4, .1), rx * .5, True, rr)
                fl_ = c.blur(lm.astype(f4) / 255., rx * .55) * 2.0; fl_ = fl_ / max(fl_.max(), 1e-3) + 1.05 * (rag - .5) + .55 * (N2 - .5) + .5 * (c.fbm(.13, 170 + int(x * 10), 4) - .5); fl_ = .5 * fl_ + .5 * fl_[I2]; slim_ = np.maximum(slim_, (fl_ > .62) & (c.blur(lm.astype(f4) / 255., rx * 1.2) > .04))
        jag = .006 + .020 * ss(c.fbm(.20, 39, 5), .55, .95) + .010 * ss(c.fbm(.035, 29, 4), .6, .9); edgechip = (dh < jag * .9) & (c.fbm(.33, 28, 5) > .46); slim_ = np.maximum(slim_, edgechip)
        big_ = cv2.morphologyEx((big_ > .5).astype('u1'), cv2.MORPH_OPEN, K(17.)); nl_, lb_, st__, _ = cv2.connectedComponentsWithStats(big_, connectivity=8); big_ = np.isin(lb_, [q for q in range(1, nl_) if st__[q, cv2.CC_STAT_AREA] > .012 * ppm * ppm]).astype(f4); big_ = (.62 * big_[I2] + .38 * c.blur(big_, .006) + .10 * (rag - .5) > .5).astype(f4)
        do_ = c.dist(1 - big_); rg_ = np.clip((c.fbm(.19, 154, 5, .55) - .46) * 2.1, 0, 1) * .060 if big_.any() else np.zeros_like(big_); lime_ = ((do_[I2] < rg_[I2] + .004 * (cr2 - .5)) & (do_ < .075) & (big_ < .5) & (rg_ > .004)).astype(f4); ring_ = crisp(lime_) if big_.any() else lime_
        slim_ = np.maximum(np.maximum(clean(slim_, 2.5, 2.5), big_), lime_); m2, m1 = crisp(big_), crisp(slim_)
        # ③ 表层白灰：竖向一片片的小碎皮，和底色只差一成
        zone = ss(c.fbm(.62, 27, 5), 1 - .52 * thin, 1.02 - .20 * thin) * (.35 + .65 * (1 - ss(zz, .9, 2.4))); fl = .62 * c.fbm(.060, 26, 6, .62, sy=.13) + .38 * c.fbm(.42, 25, 4, .5); fq = .5 * fl + .5 * fl[I2]; m0 = clean((fq < .17 + .36 * zone) & (zone > .06), 1.2, 1.2); m0 = ss(c.blur(m0, .0009), .3, .7) * ss(zone, .05, .35); tone0 = np.where(c.fbm(.8, 24, 4) > .5, .885, 1.085); col = col * (1 + m0 * (tone0 - 1))[..., None]; h -= .30 * m0
        def sh_(m, dx, dz): return cv2.warpAffine(m, np.float32([[1, 0, dx * ppm], [0, 1, -dz * ppm]]), (c.W, c.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # 底灰、泥、砖
        und = UNDER * (1 + .30 * (c.fbm(.09, 40, 6, .6) - .5) + .5 * c.hp(c.scan('scuffed_cement', 'diff', 1.7, 41), .06) / .2)[..., None]; und = mix(und, und * c3(.80, .76, .69), ss(c.fbm(.25, 42, 5), .4, .9))
        cp = c.scan('clay_plaster', 'disp', 1.2, 43); cp = (cp - cp.mean()) / cp.std(); dirt = c.scan('dirt', 'diff', 1.1, 44); dq = np.clip(dirt / dirt.mean(), .5, 1.8); mud = MUD * (np.clip(1 + .16 * cp, .55, 1.5) * dq * (.8 + .4 * c.fbm(.2, 45, 5)))[..., None]
        gr0 = c.fbm(.0095, 150, 4, .7); sm_ = np.zeros((c.H, c.W), 'u1')
        for k in range(int(w * 900)): p_ = (r.uniform(0, w), r.uniform(0, 1.0)); a_ = r.normal(0, .7); Ls = r.uniform(.006, .024); c.draw(sm_, [p_, (p_[0] + math.cos(a_) * Ls, p_[1] + math.sin(a_) * Ls)], r.uniform(.0006, .0014), False)
        sm_ = sm_.astype(f4) / 255.; bh, bw = .062, .232; wv = (c.fbm(.5, 23, 3) - .5) * .010; zb_ = Z + wv; row = np.floor(zb_ / bh); hsh = lambda q: (np.sin(q * 12.9898) * 43758.5453) % 1; off = hsh(row * 3.17) * .16; hd = (row % 4 == 3); bw_ = np.where(hd, bw * .5, bw); bx = X / bw_ + (row % 2) * .5 + off; fx = np.minimum(bx % 1, 1 - bx % 1) * bw_; fz_ = np.minimum(zb_ % bh, bh - zb_ % bh); jd = np.minimum(fx, fz_) + (N2 - .5) * .007 - .0006 / np.maximum(.2 + hsh(np.floor(bx) * 1.7 + row * 5.1), .2); bk = ss(jd, .0025, .0070); bid = np.floor(bx) * 13.7 + row * 7.3; bt, bt2 = hsh(bid), hsh(bid + 4.4)
        brick = mix(c3(.168, .170, .162), c3(.205, .176, .142), ss(bt2, .55, .95)) * (.70 + .62 * bt)[..., None] * np.clip(.72 + .56 * c.fbm(.028, 46, 5, .65), .5, 1.4)[..., None] * (dq ** .4)[..., None]; mort = c3(.355, .335, .285) * (.78 + .44 * c.fbm(.05, 22, 5))[..., None]
        rf_ = .46 * c.fbm(.17, 47, 6, .60) + .54 * c.fbm(.52, 48, 4); resid = crisp(clean((.5 * rf_ + .5 * rf_[I2] + .04 * (cr2 - .5)) > .60, 6., 4.)); resid = np.maximum(resid, crisp(((c.dist(m2) < rim * (.30 + 1.15 * c.fbm(.12, 153, 5))) & (m2 > .5)).astype(f4))) if rim else resid; smear = ss(.7 * c.fbm(.06, 49, 6, .66, sy=.028) + .3 * gr0, .66, .74) * .62       # 砖面上残留的灰浆、泥
        inner = mix(mix(mort, brick, bk), mort * .92, smear * bk); inner = mix(inner, mix(mud, und * .9, ss(c.fbm(.33, 21, 4), .3, .7)), resid); gr_ = gr0; gr2 = c.fbm(.045, 151, 5, .62); inner = inner * (1 + (.44 * (gr_ - .5) + .30 * (gr2 - .5)) * (.45 + .55 * resid))[..., None]; pit_ = ss(gr_ * .6 + gr2 * .4, .20, .06) * resid; inner = inner * (1 - .5 * pit_)[..., None]; h = h + m2 * (1.5 * (gr2 - .5) + .7 * (gr_ - .5)) * resid; rs_ = np.clip(resid - sh_(resid, .0045 * (lx if lx else .35), -.0035), 0, 1); rl_ = np.clip(sh_(resid, .0045 * (lx if lx else .35), -.0035) - resid, 0, 1); inner = inner * (1 + .20 * c.blur(rs_, .0012) - .42 * c.blur(rl_, .0016))[..., None]; depth = 12. + 2.4 * (1 - bk) * (1 - resid) - 6.0 * resid - .5 * cp * .4 + 1.3 * (bt - .5) * bk
        # 断口：受光的一侧露出灰层断面（浅），背光的一侧压一道影子；宽窄随形状变，不描边
        LX = lx if lx else .35; wob_ = .55 + .9 * c.fbm(.045, 20, 4)
        shd = np.clip(m2 - sh_(m2, .0085 * LX, -.0065), 0, 1); shd = c.blur(shd, .0034); lit = np.clip(m2 - sh_(m2, -.0045 * LX, .0040), 0, 1); shd1 = c.blur(np.clip(m1 - sh_(m1, .0026 * LX, -.0022), 0, 1), .0008)
        col = mix(col, und, m1); ymud = c3(.290, .238, .172) * (np.clip(1 + .20 * cp, .5, 1.6) * (.74 + .52 * gr0) * (dq ** .5))[..., None]; ymud = mix(ymud, c3(.40, .335, .225), sm_ * .7); col = mix(col, ymud, np.clip(ring_ - m2, 0, 1)); col = mix(col, inner, m2); col = mix(col, c3(.50, .475, .42) * (.8 + .4 * N2)[..., None], np.clip(lit * wob_, 0, 1) * .8); col = col * (1 - np.clip(shd * .80 * wob_, 0, .60) * edge)[..., None] * (1 - .34 * shd1 * (1 - m2))[..., None]; ao_ = np.exp(-c.dist(m2) / .020) * m2; col = col * (1 - .20 * ao_)[..., None]
        ro = ro + .05 * m1 + .04 * m2; macro = -depth * c.blur(m2, .0007) - (3.6 + .6 * cp) * np.clip(ring_ - m2, 0, 1); h = h * (1 - .5 * m1) - 1.5 * m1 * (1 - m2); hol = np.exp(-c.dist(1 - m2) / .026) * (1 - m2) * ss(c.fbm(.24, 19, 4), .30, .85); macro = macro + 4.6 * hol       # 没掉下来的边鼓起来一点
        pk = zone
        # 返潮：一条上下起伏的水渍带沿墙走，几道干湿印叠着；墙根发黑
        wet = np.clip(np.clip(1.12 - zz, 0, 1) ** .75 * (.62 + .55 * big), 0, 1); n5 = c.fbm(.05, 50, 5) - .5; col = col * (1 - wet[..., None] * c3(.27, .31, .37))
        for k, (f, a_, wd_) in enumerate(((1.02, .52, .030), (1.34, .30, .045), (.70, .30, .035), (1.75, .14, .06))): ln = zz - f - .05 * n5 - .16 * (c.fbm(.6, 51 + k, 4) - .5); al = a_ * ss(c.fbm(.45, 54 + k, 4), .15, .75); col = col * (1 - (np.exp(-np.abs(ln) / np.where(ln > 0, .012, wd_)) * al)[..., None] * c3(.42, .48, .56))
        eff = ss(c.fbm(.045, 57, 5, .65), .62, .95) * np.exp(-((zz - 1.12) / .28) ** 2) * ss(c.fbm(.5, 58, 4), .4, .8); col = mix(col, c3(.68, .675, .65), eff * .38); h += .2 * eff
        mold = c.blur(ss(c.fbm(.012, 60, 4, .7), .86, 1.0), .0008) * ss(c.fbm(.45, 61, 5), .72, 1.0) * (1 - ss(zz, .3, 1.0)); col = mix(col, c3(.13, .128, .11), mold * .45); foot = np.exp(-Z / (.045 + .06 * c.fbm(.25, 62, 4))) * (.55 + .5 * mid); col = mix(col, c3(.13, .115, .09), np.clip(foot, 0, .85))
        spl = np.zeros((c.H, c.W), 'u1')
        for k in range(int(w * 260)): cv2.circle(spl, (int(r.uniform(0, c.W) * 8), int((c.h - abs(r.normal(0, .16))) * ppm * 8)), int(r.uniform(.0006, .0026) * ppm * 8) + 1, int(r.uniform(60, 220)), -1, cv2.LINE_AA, 3)
        col = mix(col, c3(.15, .125, .09), spl.astype(f4) / 255. * .5)                                 # 扫地溅上的泥点
        # 顶上积灰、墙角灰
        sm1 = u01(c.fbm(1.5, 63, 3, .4) + 1.2 * c.fbm(.36, 18, 4, .45, sy=2.4)); top = ss(Z + .75 * (sm1 - .5) + .10 * (mid - .5), 1.35, 3.05); dust = np.clip(top * .62 + np.exp(-np.minimum(X, w - X) / .14) * .24 * (.4 + mid) + .10 * ss(c.fbm(.5, 64, 4, .4, sy=2.2), .5, 1.0), 0, .85); col = mix(col, DIRT * (.9 + .3 * mid)[..., None], dust * .66)
        # 从墙顶淌下来的水痕：一道道竖的，冲淡了烟灰，所以比四周浅；少数带黄边
        xw = X + (c.fbm(.8, 65, 3, sy=.5) - .5) * .014; xi = np.clip((xw * ppm).astype(int), 0, c.W - 1); l1 = u01(c.val(.011, 9., 66)[0] + .8 * c.val(.030, 9., 67)[0]); l2 = u01(c.val(.05, 9., 68)[0] + .5 * c.val(.012, 9., 69)[0]); grp = np.zeros(c.W, f4)
        for (x0_, wd_, _, _) in list(leaks)[:2]: grp = np.maximum(grp, np.exp(-(((np.arange(c.W) + .5) / ppm - x0_) / (wd_ * 1.25)) ** 2))
        st_ = ss(l1[xi], .70, .97) * grp[xi]; Ln_ = .10 + 1.05 * l2[xi] ** 1.7; fd = ss(Z - (2.85 - Ln_), 0, .30) * ss(top, .05, .5); runm = st_ * fd * (.55 + .7 * c.fbm(.09, 5, 4, sy=.35)) * runs; col = mix(col, LIME * .93, np.clip(runm, 0, 1) * .42)
        # 屋漏痕
        for (x0, wd, Ln, a) in leaks:
            sx = x0 + (c.fbm(.5, 70 + int(x0 * 10), 4, sy=.35) - .5) * .05; u = (X - sx) / (wd * (.5 + .5 * c.fbm(.6, 71 + int(x0 * 10), 3, sy=.5))); body = ss(1 - np.abs(u), 0, .25); fall = ss(Z, 2.8 - Ln * (.7 + .5 * c.fbm(.03, 72 + int(x0 * 10), 4, sy=9.)), 2.85); edge = np.exp(-((np.abs(u) - .85) / .16) ** 2)
            col = col * (1 - (a * fall * (.45 * body + .75 * edge) * (.6 + .6 * mid))[..., None] * c3(.42, .55, .72))
        # 裂缝
        m = np.zeros((c.H, c.W), 'u1')
        for (x, z, ang, Ln, wd) in cracks: c.crack(m, r, (x, z), ang, Ln, wd)
        for k in range(int(w * 2.2)): c.crack(m, r, (r.uniform(0, w), r.uniform(.3, 2.8)), r.uniform(0, 6.28), r.uniform(.12, .6), r.uniform(.0002, .0006), br=.06)
        m = m.astype(f4) / 255.; col = col * (1 - .72 * m * (1 - .5 * m1))[..., None]; h -= 1.6 * m
        # 后补的水泥
        for (x, z, wd, ht, rot, tone) in cement:
            a = c.rect(x, z, wd, ht, rot, .003, .055); tr = c.fbm(.35, 80 + int(x * 9), 4, sy=.03); cc = c3(.30, .285, .25) * tone * (.86 + .22 * tr + .1 * mid)[..., None] * np.clip(1 + .5 * c.hp(c.scan('scuffed_cement', 'diff', 1.9, 81), .05) / .2, .6, 1.3)[..., None]
            cc = cc * (1 - (wet * .5)[..., None] * c3(.4, .42, .45)); cc = mix(cc, c3(.13, .115, .09), np.clip(foot, 0, .8)); eg = np.exp(-(c.dist(a) + c.dist(1 - a)) / .004); col = mix(col, cc, a) * (1 - .28 * eg * (N2 > .35))[..., None]; h = h * (1 - .6 * a) + a * (.9 + .5 * (tr - .5)) ; ro = mix(ro, .78, a)
        # 撕掉画、奖状以后的浅印和浆糊
        for (x, z, wd, ht, rot, a, kind) in ghosts:
            q = c.rect(x, z, wd, ht, rot, .004, .006); clean = LIME * c3(1.0, .99, .965) * (1 + .06 * (mid - .5) + .03 * (br - .5))[..., None]; col = mix(col, clean, q * a * (1 - m1) * (.65 + .5 * mid)); ed = np.exp(-np.abs(c.dist(q) + c.dist(1 - q)) / .0025); col = col * (1 - (.20 * a * ed)[..., None] * c3(.8, 1., 1.15))
            if kind:                                                    # 四角浆糊、胶带和撕剩的纸
                for sx in (-1, 1):
                    for sz in (-1, 1):
                        if r.random() < .3: continue
                        gx, gz = x + sx * (wd / 2 - .03) * 1., z + sz * (ht / 2 - .025); b = ss(np.exp(-(((X - gx) / r.uniform(.018, .035)) ** 2 + ((Z - gz) / r.uniform(.012, .025)) ** 2)) + (N2 - .5) * .7, .45, .6); col = mix(col, c3(.50, .38, .20) if r.random() < .6 else c3(.60, .50, .38), b * (.55 if r.random() < .6 else .85)); h += .15 * b
        # 蹭脏：洞口手摸、椅背桌沿
        gr = np.zeros((c.H, c.W), f4)
        for (x, z, sx, sz, a) in grime: gr = np.maximum(gr, a * np.exp(-((X - x) / sx) ** 2 - ((Z - z) / sz) ** 2))
        gr = np.clip(gr * (.45 + .9 * c.fbm(.09, 90, 5)), 0, .9); col = mix(col, col * c3(.52, .44, .33), gr); ro = ro - .30 * gr
        sc = np.zeros((c.H, c.W), 'u1')
        for k in range(int(w * 26 * rub)): z = r.normal(.62, .22); x = r.uniform(0, w); Ls = r.exponential(.07) + .015; c.draw(sc, [(x, z), (x + Ls * .5, z + r.normal(0, .004)), (x + Ls, z + r.normal(0, .01))], r.uniform(.0006, .003), True, r)
        sc = c.blur(sc.astype(f4) / 255., .0005); col = col * (1 - .38 * sc[..., None] * (c.fbm(.01, 91, 3) > .35)[..., None])
        # 旧钉眼：一个小黑洞，外面崩掉一小圈白灰；手印：一只手掌五个指头，油灰印子，很淡
        nh = np.zeros((c.H, c.W), 'u1'); nr = nh.copy()
        for k in range(int(w * 2.4)):
            x, z = r.uniform(.1, w - .1), r.normal(1.75, .28); q = r.uniform(.0009, .0020); cv2.circle(nh, (int(x * ppm * 8), int((c.h - z) * ppm * 8)), int(q * ppm * 8) + 1, 255, -1, cv2.LINE_AA, 3)
            if r.random() < .6: cv2.ellipse(nr, (int((x + r.normal(0, .002)) * ppm * 8), int((c.h - z + r.normal(0, .002)) * ppm * 8)), (int(q * r.uniform(2, 4.5) * ppm * 8) + 2, int(q * r.uniform(1.6, 3.6) * ppm * 8) + 2), r.uniform(0, 180), 0, 360, 235, -1, cv2.LINE_AA, 3)
        nh, nr = nh.astype(f4) / 255., nr.astype(f4) / 255. * (N2 > .25); col = mix(col, und, nr * .8 * (1 - m1)); h -= .8 * nr; col = col * (1 - .88 * nh[..., None]); h -= 3. * nh
        for (x, z, sc_, rot, a) in hands:
            hm = np.zeros((c.H, c.W), 'u1'); co, si = math.cos(math.radians(rot)), math.sin(math.radians(rot)); PT = lambda u, v: (int((x + (u * co - v * si) * sc_) * ppm * 8), int((c.h - z - (u * si + v * co) * sc_) * ppm * 8)); EL = lambda u, v, a1, b1, an: cv2.ellipse(hm, PT(u, v), (max(2, int(a1 * sc_ * ppm * 8)), max(2, int(b1 * sc_ * ppm * 8))), -(an + rot), 0, 360, 255, -1, cv2.LINE_AA, 3)
            EL(0, 0, .040, .043, 0); [EL(u, v, .0080, .040, an) for u, v, an in ((-.031, .070, 11), (-.010, .082, 3), (.012, .080, -4), (.033, .066, -14))]; EL(-.050, .010, .0095, .032, 46); hm = hm.astype(f4) / 255.; dn = sum(np.roll(hm, int(q * .006 * ppm), 0) * (1 - q / 7) for q in range(7)) / 4.; hm = c.blur(np.maximum(hm * .8, dn * .75), .0035 * sc_) * np.clip(.05 + 1.15 * c.fbm(.030, 120 + int(x * 100), 5), 0, 1); hm = .75 * hm + .45 * c.blur(hm, .016); col = mix(col, col * c3(.56, .50, .42), np.clip(hm * a * .75, 0, .6) * (1 - m1)); ro = ro - .18 * hm * a
        for (nm, x, z, wd, rot, a) in papers:                          # 糊在墙上的旧报纸：边撕得不齐，发黄，跟墙一起挨油烟
            if os.path.exists(f'{SRC}/{nm}'): rgb, al = c.png(nm, x, z, wd, rot); tear = ss(c.dist(al) - .012 * c.fbm(.05, 97, 5, .6) - .05 * ss(c.fbm(.16, 98, 4), .72, .95), 0, .0012); al = al * tear * a; col = mix(col, rgb * (.86 + .34 * mid)[..., None] * c3(1., .95, .83), al * (1 - m2)); eg_ = np.exp(-c.dist(tear) / .0015) * al; col = col * (1 + .22 * eg_)[..., None]; h = h * (1 - .4 * al) + .22 * al + .3 * eg_ * (cr > .5)
        if soot is not None:
            S, G = soot(c, X, Z, big, mid, N2); col = mix(col, col * c3(.72, .585, .40), np.clip(G, 0, 1)); col = mix(col, c3(.045, .038, .03) * (.8 + .5 * mid)[..., None], np.clip(S, 0, .96)); ro = ro - .35 * np.clip(G * .8 + S * .5, 0, 1)
        if extra is not None: col, ro, h = extra(c, col, ro, h, dict(mid=mid, big=big, N2=N2, m1=m1, r=r))
        # geo=(x0,x1,z0,z1)：这一块在 Blender 里做真凹进去，高度图里只留三成给断口的细节
        g_ = ss(np.minimum(np.minimum(X - geo[0], geo[1] - X), geo[3] - Z), 0, .03) if geo else 0.; h = h + macro * (1 - .68 * g_)
        if geo: col = np.asarray(col)
        if geo: np.savez_compressed(f'{OUT}/hi__{tag}_m.npz', m=cv2.resize(macro * g_, (int(w * 200), 560), interpolation=cv2.INTER_AREA).astype('f2'), geo=np.array(geo))
        c.save(tag, np.clip(col, .012, .82), np.clip(ro, .3, 1), h, cuts); print(tag, round(time.time() - t0, 1), 's')

    # ------------------------------------------------------------ 堂屋水泥地
    def floor(tag, w, hh, ppm, seed, x0, y0, wear, damps, patches, joints, cracks, extra=None, cuts=None, tone=1., grease=0.):
        t0 = time.time(); c = Cv(w, hh, ppm, seed); X, Y = c.X + x0, c.Z + y0; r = c.r(1); big = c.fbm(1.1, 10, 6); mid = c.fbm(.25, 11, 6); fine = c.fbm(.05, 12, 5, .6)
        A = c.scan('smooth_concrete_floor', 'diff', 2.3, 20); B = c.scan('scuffed_cement', 'diff', 2.4, 21); D = c.scan('concrete_floor_worn_001', 'diff', 1.5, 22); base = (A / A.mean()) ** .38 * (B / B.mean()) ** .9 * (D / D.mean()) ** .8
        hue = ss(c.fbm(.8, 13, 5), .2, .9); col = mix(c3(.235, .222, .196), c3(.215, .212, .200), hue) * tone * base[..., None]; col = col * (.90 + .20 * big)[..., None] * (.95 + .10 * mid)[..., None]
        ro = .58 + .10 * (fine - .5) + .12 * (mid - .5); dh = c.scan('concrete_floor_worn_001', 'disp', 1.5, 22); dh = c.hp(dh, .03); h = .10 * dh / dh.std() + .5 * (c.fbm(.18, 14, 5) - .5) + .25 * (c.fbm(.03, 15, 4) - .5)
        # 分仓：每一块颜色略不同
        bay = np.zeros((c.H, c.W), f4); jm = np.zeros((c.H, c.W), 'u1')
        for (x1, y1, x2, y2, k) in joints:
            n = 60; P = [(x1 + (x2 - x1) * i / n - x0 + .006 * math.sin(i * .7 + k) * r.uniform(.2, 1), y1 + (y2 - y1) * i / n - y0 + .006 * math.sin(i * .9 + k) * r.uniform(.2, 1)) for i in range(n + 1)]; c.draw(jm, P, .0032, False, r)
            if x1 == x2: bay += k * .022 * (X > x1)
            else: bay += k * .02 * (Y > y1)
        jm = c.blur(jm.astype(f4) / 255., .0007) * (.25 + .95 * c.fbm(.28, 28, 5)); chip = ss(c.blur(jm, .004) * 3 * c.fbm(.02, 16, 4), .55, .8); col = col * (1 + bay)[..., None]
        # 走出来的亮路：表皮磨光发暗；磨穿的地方露砂
        W_ = np.zeros((c.H, c.W), f4)
        for (P, wd, a) in wear:
            d = np.full((c.H, c.W), 9., f4)
            for (p, q) in zip(P, P[1:]): vx, vy = q[0] - p[0], q[1] - p[1]; L2 = vx * vx + vy * vy + 1e-9; t = np.clip(((X - p[0]) * vx + (Y - p[1]) * vy) / L2, 0, 1); d = np.minimum(d, np.hypot(X - p[0] - t * vx, Y - p[1] - t * vy))
            W_ = np.maximum(W_, a * np.exp(-(d / wd) ** 2))
        W_ = np.clip(W_ * (.65 + .7 * c.fbm(.45, 17, 6)), 0, 1); wm = c.scan('worn_concrete_floor', 'diff', 2.6, 23, gray=False); skin = u01(c.blur(wm[..., 1] - wm[..., 0] * .75, .010)); lost = ss(.45 * skin + .55 * c.fbm(.75, 18, 5) + .55 * W_, .78, 1.42)
        pol = np.clip(W_ * (1 - .7 * lost), 0, 1); col = col * (1 - pol[..., None] * c3(.21, .215, .225)); ro = ro - pol * (.36 + .05 * fine); sand = c.r(3).random((c.H, c.W)).astype(f4); sand = u01(c.blur(sand, .0007)); col = mix(col, c3(.232, .218, .190) * tone * (.80 + .40 * sand)[..., None] * base[..., None], lost * .55); ro = ro + .16 * lost; h = h * (1 - .72 * pol) - .25 * lost + lost * .18 * (sand - .5)
        # 灰：墙根、角落、没人走的地方
        ed = np.minimum(np.minimum(X - x0 - wear_edge[0], x0 + w - wear_edge[1] - X), np.minimum(Y - .24, 6.36 - Y)); du = np.clip(np.exp(-np.maximum(ed, 0) / (.05 + .09 * c.fbm(.3, 19, 5))) * .9 + .30 * (1 - W_) * ss(c.fbm(.5, 24, 6), .35, .9), 0, .92); col = mix(col, c3(.315, .285, .235) * (.85 + .3 * fine)[..., None], du * .42); ro = ro + .28 * du
        # 返潮深色印
        for (x, y, sx, sy, a) in damps:
            q = 1 - np.sqrt(((X - x) / sx) ** 2 + ((Y - y) / sy) ** 2) + (c.fbm(.42, 100 + int(abs(x) * 10 + y * 7), 6, .55) - .5) * 1.3; b = ss(q, -.12, .62) * a; rim = np.exp(-((q + .05) / .10) ** 2) * a; col = col * (1 - b[..., None] * c3(.25, .255, .265)); col = mix(col, c3(.33, .32, .295), rim * .07); ro = ro - .14 * b + .04 * rim
        # 修补
        for (x, y, wd, ht, rot, tn, rg) in patches:
            a = c.rect(x - x0, y - y0, wd, ht, rot, .002, .07 if rg else .022); arc = .5 + .5 * np.sin(np.hypot(X - x + .3, Y - y + .5) * 260 + 5 * mid); pc = c3(.232, .224, .204) * tn * (.86 + .10 * arc * (fine > .45) + .24 * mid)[..., None] * ((B / B.mean()) ** .7)[..., None]; pc = pc * (1 - .5 * pol[..., None] * c3(.26, .27, .29))
            eg = c.dist(a) + c.dist(1 - a); col = mix(col, pc, a); col = col * (1 - (.62 * np.exp(-eg / .0018) * (fine > .25))[..., None]); ro = mix(ro, .56 + .1 * (mid - .5) - .15 * pol, a); h = h * (1 - .5 * a) + a * (.7 + .25 * arc * .4) - 1.3 * np.exp(-eg / .002)
        # 裂缝和缺口
        M3 = [np.zeros((c.H, c.W), 'u1') for _ in range(3)]
        for (x, y, ang, Ln, wd) in cracks: c.crackline(M3, r, (x - x0, y - y0), ang, Ln, wd * 1.35)
        for k in range(int(w * hh * 1.0)): c.crackline(M3, r, (r.uniform(0, w), r.uniform(0, hh)), r.uniform(0, 6.28), r.uniform(.12, .6), r.uniform(.0004, .0012), depth=1)
        gx_, gy_ = np.meshgrid(np.arange(c.W, dtype=f4), np.arange(c.H, dtype=f4)); wx_ = (c.fbm(.010, 160, 3, .7) - .5) * .0030 * ppm; wy_ = (c.fbm(.010, 161, 3, .7) - .5) * .0030 * ppm; M3 = [cv2.remap(q, gx_ + wx_, gy_ + wy_, cv2.INTER_LINEAR) for q in M3]          # 边缘抖碎
        m, fill_, chp = [q.astype(f4) / 255. for q in M3]; chp = c.blur(chp, .0006); chp = np.maximum(chp, chip * .7); near = np.clip(c.blur(np.maximum(m, .6 * jm), .007) * 5, 0, 1); rag_ = ss(near * c.fbm(.012, 25, 4, .66), .55, .80); chp = np.clip(np.maximum(chp, rag_ * .55), 0, 1)
        gr1 = c.fbm(.006, 29, 3, .7); col = col * (1 + .07 * near * (1 - m))[..., None]; col = mix(col, c3(.232, .212, .176) * (.62 + .80 * gr1)[..., None], chp * .70); h -= (1.5 + .8 * gr1) * chp; ro += .22 * chp                 # 崩边：露砂、浅坑
        dk_ = np.maximum(m * (1 - .72 * fill_), .7 * jm * (1 - .5 * c.fbm(.12, 30, 4))); col = mix(col, c3(.165, .152, .127) * (.7 + .6 * gr1)[..., None], np.clip(m * fill_, 0, 1) * .70); col = col * (1 - .80 * dk_)[..., None]; h -= 3.4 * dk_ + 1.1 * m * fill_; ro += .2 * np.clip(m + jm, 0, 1)
        # 浮土：门口带进来的，扫帚扫过一道一道；走道上的被踩掉了
        ca, sa = math.cos(.5), math.sin(.5); U_, V_ = X * ca + Y * sa, -X * sa + Y * ca; sw = c.fbm(.20, 31, 5, .55, sy=.075); dm = np.exp(-((Y - .25) / 1.1) ** 2) * .55 + .30 * np.exp(-np.maximum(ed, 0) / .30) + .16; dm = np.clip(dm * (1 - .85 * W_) * ss(.55 * c.fbm(.6, 32, 5) + .45 * sw, .38, .85), 0, .8); col = mix(col, c3(.300, .272, .222) * (.82 + .36 * gr1)[..., None], dm * .55); ro = ro + .30 * dm; h += .10 * dm * gr1
        # 点、滴、划痕、白灰溅点、锈圈
        s1 = np.zeros((c.H, c.W), 'u1'); s2 = s1.copy(); s3 = s1.copy()
        for k in range(int(w * hh * 95)):
            p = (int(r.uniform(0, c.W) * 8), int(r.uniform(0, c.H) * 8)); q = r.exponential(.0022) + .0006; cv2.ellipse(s1, p, (int(q * ppm * 8) + 2, int(q * ppm * 8 * r.uniform(.6, 1)) + 2), r.uniform(0, 180), 0, 360, int(r.uniform(40, 190)), -1, cv2.LINE_AA, 3)
        for k in range(int(w * hh * 60)):
            sd = r.integers(4); e = abs(r.normal(0, .16)); p = [(e + wear_edge[0], r.uniform(0, hh)), (w - e - wear_edge[1], r.uniform(0, hh)), (r.uniform(0, w), hh - e - .04), (r.uniform(0, w), e + .24)][sd]; q = r.exponential(.0016) + .0005; cv2.circle(s2, (int(p[0] * ppm * 8), int((hh - p[1]) * ppm * 8)), int(q * ppm * 8) + 2, int(r.uniform(90, 255)), -1, cv2.LINE_AA, 3)
        for k in range(int(w * hh * 34)): p = (r.uniform(0, w), r.uniform(0, hh)); a = r.normal(1.57, .7) if r.random() < .6 else r.uniform(0, 3.14); Ls = r.exponential(.10) + .02; c.draw(s3, c.path(r, p, a, Ls, .05, .3), r.uniform(.0004, .0014), True, r)
        s1, s2, s3 = [q.astype(f4) / 255. for q in (s1, s2, s3)]; col = col * (1 - .34 * s1[..., None]); ro = ro + .06 * s1; col = mix(col, c3(.55, .53, .47), s2 * .5 * (fine > .3)); up = ss(c.fbm(.4, 27, 4), .3, .7); col = col * (1 + (s3 * np.where(up > .5, .28, -.30))[..., None]); ro = ro + .12 * s3; h -= .12 * s3
        if extra is not None: col, ro, h = extra(c, X, Y, col, ro, h, dict(mid=mid, big=big, fine=fine, W=W_, r=r, x0=x0, y0=y0))
        if grease: q = grease * ss(big + .4 * mid, .5, 1.1); col = col * (1 - q[..., None] * c3(.42, .46, .52)); ro -= .18 * q
        for (tg, rw, k) in cuts: c.save(tg, np.clip(col, .012, .7), np.clip(ro, .12, 1), h, ((0, 1, k),), rw)
        print(tag, round(time.time() - t0, 1), 's')
    wear_edge = (.1, .1)
    pi = math.pi

    def J_floor():
        def ex(c, X, Y, col, ro, h, q):
            r = q['r']; m = np.zeros((c.H, c.W), 'u1')                       # 门扇底蹭出来的两道弧、长凳脚拖痕
            for sx in (-1, 1):
                for k, rad in enumerate((.735, .742, .69, .60)):
                    P = [(sx * (.785 - rad * math.cos(a)) - q['x0'], .168 + rad * math.sin(a) - q['y0']) for a in np.linspace(.05 + r.uniform(0, .3), 1.62 - r.uniform(0, .2), 60)]; c.draw(m, P, (.004, .002, .0015, .001)[k], False, r)
            for k in range(26): x, y = r.normal(0, .75), r.choice([2.95, 4.75]) + r.normal(0, .16); a = r.normal(1.57, .25); Ls = r.uniform(.05, .35); P = c.path(r, (x - q['x0'], y - q['y0']), a, Ls, .03, .3); c.draw(m, P, r.uniform(.0015, .005), True, r)
            m = c.blur(m.astype(f4) / 255., .0007) * (.35 + .8 * q['fine']); col = mix(col, c3(.31, .295, .26), np.clip(m, 0, 1) * .42); ro = ro + .14 * m; h = h - .25 * m
            for (x, y, rd, a) in ((-1.55, 5.35, .15, .5), (-1.50, 5.42, .15, .3), (1.62, 4.1, .12, .4), (1.35, 1.9, .165, .22)):        # 铁桶、火炉的圈印
                d = np.hypot(X - x, Y - y) - rd; b = np.exp(-(d / .006) ** 2) * a * (.3 + q['mid']); col = mix(col, c3(.13, .075, .04), np.clip(b, 0, .8))
            for (x, y, s, a) in ((-.35, 3.0, .11, .45), (.55, 4.6, .16, .35), (.2, 4.85, .07, .5), (-.75, 3.9, .09, .4)):               # 茶水、油渍
                d = np.hypot((X - x), (Y - y) * r.uniform(.8, 1.3)) / s + (q['mid'] - .5) * 1.1; b = ss(1 - d, 0, .25) * a; col = col * (1 - .55 * b[..., None]); ro = ro - .15 * b
            for (x, y, sx, sy, a) in ((-2.08, 2.75, .16, .52, .75), (2.08, 5.1, .14, .62, .6), (1.9, 6.30, .40, .10, .5), (-1.35, .30, .30, .10, .5)): q = a * np.exp(-((X - x) / sx) ** 2 - ((Y - y) / sy) ** 2) * ss(.6 * q_n(c, 33) + .4 * q_n(c, 34, .012), .30, .80); col = mix(col, c3(.50, .485, .44), q * .62); ro = ro + .25 * q
            return col, ro, h
        q_n = lambda c, k, sz=.09: c.fbm(sz, k, 5, .62)
        floor('floor', 4.4, 6.4, 640, 41, -2.2, 0., wear=[([(0., .1), (-.02, .9), (-.35, 1.8), (-.95, 2.7), (-1.0, 3.9), (-.75, 4.9)], .34, 1.), ([(0., .1), (.05, 1.), (.45, 2.1), (.98, 3.0), (1.0, 4.4), (.4, 5.1), (-.5, 5.1)], .32, 1.), ([(-.05, .6), (-.8, 1.45), (-1.6, 1.7), (-2.3, 1.7)], .30, 1.), ([(-1.0, 3.0), (-1.7, 1.9), (-2.3, 1.72)], .24, .8), ([(0, .0), (0, .6)], .5, 1.)],
              damps=[(-1.75, 2.75, .55, .62, .85), (-1.95, 4.6, .45, .9, .7), (1.75, 5.9, .75, .6, .8), (1.9, .75, .5, .55, .75), (-.4, 6.2, .9, .3, .5), (-1.6, .5, .5, .3, .55), (.9, 1.35, .22, .16, .4)], patches=[(.50, 1.06, .56, .37, .07, 1.0, 1), (-1.86, 1.72, .30, .86, .02, .94, 1), (-.62, 2.28, .30, .20, -.3, 1.04, 1), (1.72, 3.9, .42, .30, .2, .96, 1), (.15, 5.55, .5, .33, .1, 1.05, 1)],
              joints=[(-.73, .2, -.73, 6.4, -1.), (.71, .2, .71, 6.4, 1.6), (-2.2, 3.12, 2.2, 3.12, 1.)], cracks=[(-.74, .26, 1.82, 2.5, .0036), (.80, .3, 1.30, 2.0, .0026), (-2.1, 2.32, -.16, 2.3, .0034), (2.1, 2.75, 2.80, 2.1, .0030), (.3, 6.3, -1.75, 1.8, .0024), (.02, .26, 1.62, 1.3, .0016), (-1.5, 1.2, .35, 1.0, .0018), (-.4, 4.4, .25, 1.8, .0020)],
              extra=ex, cuts=[('floor_a', (.5, 1.), 1.), ('floor_b', (0., .5), .5)])
    def J_floorkit():
        floor('floorkit', 3.6, 6.4, 400, 47, -5.8, 0., wear=[([(-2.2, 1.7), (-3.0, 1.9), (-3.3, 2.3), (-4.4, 2.35), (-5.2, 2.2)], .35, 1.), ([(-3.0, 1.9), (-2.95, 3.4), (-3.3, 4.8)], .3, .9), ([(-3.2, 2.0), (-4.0, .9)], .35, .9)], damps=[(-5.4, .8, .8, .6, .9), (-4.0, .4, .9, .35, .7), (-5.5, 5.4, .5, .8, .7), (-2.5, 5.6, .4, .7, .7)], patches=[(-3.4, 1.2, .5, .34, .1, 1.0, 1)], joints=[(-4.0, .2, -4.0, 6.4, 1.), (-5.8, 3.0, -2.2, 3.0, -1.)], cracks=[(-2.4, 2.1, 2.9, 2.8, .0030), (-3.4, .3, 1.2, 2.4, .0026), (-5.6, 1.2, .4, 1.8, .0022), (-3.2, 2.6, 1.9, 1.2, .0018), (-4.6, 1.6, -.4, 1.2, .0016)], cuts=[('floorkit', (0., 1.), 1.)], tone=.86, grease=.7)

    KDW, KDE = (1.01, 1.91, 0., 2.0), (4.21, 5.11, 0., 2.0)           # 灶间门洞：堂屋西墙（x=y−.24）、灶间东墙（x=6.36−y）
    def J_whall():
        def ex(c, col, ro, h, q):
            for nm, x, z, w, rot, a in (('src_height.png', 1.818, 1.264, .160, .8, 1.15), ('src_scrawl.png', 3.15, .70, .46, -2., .55), ('src_phone.png', 2.36, 1.22, .20, -3., .7)):
                if os.path.exists(f'{SRC}/{nm}'): rgb, al = c.png(nm, x, z, w, rot); col = mix(col, rgb * .8, np.clip(al * a * (1 - .8 * q['m1']) * (.62 + .45 * q['N2']), 0, 1))
            return col, ro, h
        wall('whall', 6.12, 700, 3, [KDW], damp=.78, damp_x=lambda X: .75 + .55 * np.exp(-((X - 2.7) / .7) ** 2) + .35 * np.exp(-((X - 5.6) / .6) ** 2), leaks=[(3.95, .10, 1.1, .55), (.55, .07, .8, .5), (5.3, .12, .7, .4)], ghosts=[(2.62, 1.62, .39, .27, .01, .75, 1), (3.62, 1.95, .53, .39, -.012, .6, 1), (4.55, 1.45, .42, .60, .008, .7, 1), (5.35, 1.75, .30, .42, 0., .5, 0), (.42, 1.55, .38, .52, .01, .6, 1)],
             cement=[(3.86, .11, 1.5, .34, .004, 1.05)], cracks=[(1.91, 2.02, 1.1, 1.0, .0011), (1.01, 2.0, 2.2, .7, .0009), (4.9, 2.8, -1.5, 1.6, .0009), (3.0, 2.8, -1.7, .8, .0006)], grime=[(1.90, 1.24, .085, .46, 1.0), (1.80, 1.18, .09, .30, .55), (1.01, 1.25, .07, .4, .9), (1.46, 2.0, .3, .03, .5), (2.12, 1.42, .075, .11, .85), (3.0, .95, .5, .10, .35), (4.4, 1.0, .7, .12, .35)], extra=ex, hands=[(2.02, 1.06, .72, 14, .55), (.93, 1.18, 1., -22, .45), (1.835, .80, .66, 6, .55), (2.74, .98, .62, -30, .35)], cuts=((0, .4346, 1.), (.4346, 1., .8)), spalls=[(2.50, .02, .60, .58, 'big', .66), (2.00, .36, .13, .34, 'big', .5), (5.74, .0, .66, .28, 'big', .7), (.30, .0, .44, .22, 'big', .6), (4.86, 1.62, .016, .34, 'slim', .10), (.17, 2.34, .022, .26, 'slim', -.06)], geo=(1.95, 3.25, 0., .90), thin=.52)
    def J_shall(): wall('shall', 4.2, 487, 5, [(1.28, 2.92, 0., 2.31)], hands=[(3.10, 1.30, 1., 18, .5), (1.07, 1.22, .95, -12, .45), (3.22, .92, .66, -20, .4)], damp=.52, leaks=[(3.6, .09, 1.2, .6), (.7, .08, .7, .4)], ghosts=[(3.55, 1.55, .36, .50, .01, .65, 1), (.62, 1.6, .28, .4, -.01, .5, 0)], cement=[(3.02, .30, .20, .66, .01, 1.35), (1.20, 1.95, .16, .62, -.01, 1.5)], cracks=[(2.92, 2.33, .9, .8, .0011), (1.28, 2.33, 2.3, .8, .0010)], grime=[(3.1, 1.2, .12, .4, .6), (1.1, 1.2, .12, .4, .5)], spalls=[(.55, .0, .60, .27, 'big', .7), (3.08, .0, .13, .13, 'big', .45), (3.40, .0, .30, .075, 'big', .5), (3.86, .0, .34, .05, 'big', .5), (1.17, 1.60, .013, .30, 'slim', .05)], rim=.035, edge=.7, lx=0., thin=.42)
    def J_nhall():
        def sm(c, X, Z, big, mid, N2): d = np.abs(X - 2.0 - .05 * np.sin(Z * 3)) / (.12 + .34 * np.clip(Z - 1.0, 0, 9)); S = ss(1.1 - d + .5 * (mid - .5), 0, 1) * ss(Z, .95, 1.25) * .16; return S, S * 1.6 + .12 * ss(Z, 1.6, 2.8)
        wall('nhall', 4.2, 487, 7, [], damp=.50, leaks=[(.55, .10, 1.3, .6), (3.85, .09, .9, .5), (2.9, .05, .5, .35)], ghosts=[(.75, 1.75, .53, .76, .006, .6, 1), (3.5, 1.7, .40, .55, -.01, .55, 1)], soot=sm, cracks=[(1.1, 2.8, -1.4, 1.3, .0010), (3.3, 2.8, -1.75, .9, .0008)], grime=[(2.1, 1.1, 1.2, .08, .35)], spalls=[(3.98, .04, .44, .50, 'big', .66), (.95, .0, .34, .11, 'big', .6), (3.30, 2.42, .016, .30, 'slim', .12)], lx=0., thin=.40, runs=1.25)
    def J_ehall(): wall('ehall', 6.12, 335, 11, [], damp=.82, damp_x=lambda X: .55 + .75 * np.exp(-((X - 1.1) / 1.2) ** 2) + .2 * np.sin(X * 1.7), leaks=[(1.6, .1, 1.0, .5), (4.6, .09, 1.2, .5)], ghosts=[(1.7, 1.6, .38, .53, .01, .65, 1), (3.3, 1.72, .53, .39, -.01, .55, 1), (4.9, 1.55, .42, .58, .01, .6, 0)], cement=[(5.2, .12, 1.1, .3, .003, 1.05)], cracks=[(2.4, 2.8, -1.5, 1.4, .001)], grime=[(2.2, .95, .8, .12, .4), (4.6, .9, .6, .12, .4)], spalls=[(1.62, .0, .62, .17, 'big', .95), (.72, .0, .50, .30, 'big', .9), (4.62, 1.35, .018, .40, 'slim', -.14), (5.78, .0, .30, .20, 'big', .6)], rim=.055, edge=.45, lx=-1., thin=.50)
    def sootkit(px, pz, k=1.):
        """油烟：灶口正上方一大片黑，往上越来越宽，顶上全黑；中段油黄"""
        def f(c, X, Z, big, mid, N2):
            d = np.abs(X - px) / (.45 + .55 * np.clip(Z - pz, 0, 9)); pl = ss(1.25 - d + .8 * (big - .5) + .3 * (mid - .5), 0, .9) * ss(Z, pz, pz + .8); up = ss(Z + .5 * (big - .5) + .12 * (mid - .5), 1.5, 2.75); run = c.blur(c.fbm(.07, 95, 4, .55, sy=1.1), .006); mot = c.fbm(.55, 96, 5, .45); S = np.clip(pl * .55 + up * .74, 0, 1) * (.76 + .12 * run + .22 * mot) * k; G = np.clip(ss(Z + .4 * (big - .5), .7, 1.9) * .70 + pl * .6 + .14, 0, 1) * (.75 + .4 * mot) * k; return S, G
        return f
    def J_wkit(): wall('wkit', 6.12, 669, 13, [], papers=[('src_news.png', 2.56, 1.50, .43, 2.2, .95)], damp=.74, damp_x=lambda X: .8 + .5 * np.exp(-((X - 1.4) / .8) ** 2), leaks=[(.8, .12, 1.4, .5), (4.9, .1, 1.1, .4)], ghosts=[(1.15, 1.62, .39, .53, .015, .6, 1), (5.2, 1.6, .3, .42, 0., .5, 1)], cement=[(2.25, .30, 1.25, .75, .002, .92)], soot=sootkit(3.15, .9), cracks=[(2.1, 2.8, -1.6, 1.6, .0012), (4.4, 2.6, -1.3, 1.3, .001)], grime=[(1.4, 1.1, .5, .3, .4), (4.6, 1.2, .5, .3, .4)], yellow=.8, cuts=((0, .5, 1.), (.5, 1., 1.)), spalls=[(.85, .22, .42, .40, 'big', .66), (5.15, .0, .52, .28, 'big', .7), (2.02, 1.50, .013, .28, 'slim', .16)], lx=1., thin=.45, runs=.8)
    def J_nkit(): wall('nkit', 3.48, 400, 17, [], damp=.55, leaks=[(2.7, .1, 1.2, .5)], ghosts=[(2.4, 1.6, .38, .5, .01, .5, 1)], soot=sootkit(1.1, 1.0, .92), cracks=[(1.8, 2.8, -1.5, 1.2, .001)], grime=[(2.2, 1.0, .8, .25, .5)], yellow=.85, spalls=[(2.92, .04, .46, .40, 'big', .66)], lx=0., thin=.40, runs=.8)
    def J_skit(): wall('skit', 3.48, 400, 19, [(1.12, 2.42, .9, 2.0)], hands=[(2.58, 1.12, 1., 10, .6)], damp=.6, leaks=[(.4, .1, .9, .5)], ghosts=[(.62, 1.6, .3, .42, .01, .5, 1)], soot=sootkit(1.8, 1.6, .78), cracks=[(1.12, .9, -2.2, .8, .0011), (2.42, .9, -.9, .7, .001), (2.42, 2.0, .9, .7, .001)], grime=[(1.77, .82, .8, .08, .6)], yellow=.8, spalls=[(2.95, .0, .42, .32, 'big', .6), (2.50, .86, .018, .16, 'slim', .5)], lx=0., thin=.40, runs=.8)
    def J_ekit(): wall('ekit', 6.12, 210, 23, [KDE], damp=.6, soot=sootkit(3.0, 1.3, .85), grime=[(4.21, 1.22, .08, .4, .9), (5.11, 1.25, .08, .4, .9)], yellow=.8, spalls=[(2.4, .0, .62, .36, 'big', .66)], lx=-1., thin=.35, runs=.6)
    # ------------------------------------------------------------ 大门图集 2.4×2.4 米
    def J_door():
        c = Cv(2.4, 2.4, 853.3333, 31); X, Z = c.X, c.Z; r = c.r(1); FX = np.broadcast_to(X, (c.H, c.W)); FZ = np.broadcast_to(Z, (c.H, c.W)); mid = c.fbm(.20, 10, 5); fine = c.fbm(.03, 11, 4); streak = c.fbm(.010, 12, 4, .6, sy=.5); streak2 = c.fbm(.0035, 13, 3, .6, sy=.22)
        def load(tex, kind): p = [f'{PH}/{tex}/{kind}.{e}' for e in ('jpg', 'png')]; im = cv2.imread([q for q in p if os.path.exists(q)][0], cv2.IMREAD_UNCHANGED).astype(f4); im = im / (65535. if im.max() > 256 else 255.); return im[..., :3][..., ::-1] if im.ndim == 3 else im
        W1c, W1h = lin(load('weathered_planks', 'diff')), load('weathered_planks', 'disp'); W1h = W1h if W1h.ndim == 2 else W1h[..., 0]; W2c, W2h = lin(load('old_planks_02', 'diff')), load('old_planks_02', 'disp'); W2h = W2h if W2h.ndim == 2 else W2h[..., 0]; RWc, RWh = lin(load('rough_wood', 'diff')), load('rough_wood', 'disp'); RWh = RWh if RWh.ndim == 2 else RWh[..., 0]
        B1 = [130, 352, 580, 811, 1038, 1265, 1497, 1726]; col = np.zeros((c.H, c.W, 3), f4) + .05; h = np.zeros((c.H, c.W), f4); ro = np.full((c.H, c.W), .78, f4)
        def put(x0, w, z0, z1, src, sh, sx0, sw, sz, k, flip=False, vflip=False):
            """扫描木板的一条贴到 [x0,x0+w]×[z0,z1]，sz：扫描图整高合多少米"""
            i0, i1 = int(x0 * c.ppm), int((x0 + w) * c.ppm); j0, j1 = int((c.h - z1) * c.ppm), int((c.h - z0) * c.ppm); u = np.linspace(sx0 + 4, sx0 + sw - 4, i1 - i0); u = u[::-1] if flip else u; v = ((np.arange(j1 - j0) / c.ppm / sz + k) % 1) * 2047; v = v[::-1] if vflip else v; mx, my = np.meshgrid(u.astype(f4), v.astype(f4)); a = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); b = cv2.remap(sh, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); return (slice(j0, j1), slice(i0, i1)), a, b
        edges = []; bi = [2, 0, 5, 3, 6, 1, 7, 4]; n = 0
        for lf, ws in ((0, [.235, .155, .225, .185]), (1, [.165, .240, .180, .215])):
            x = lf * .8
            for w in ws:
                sl, a, b = put(x, w, 0., 2.4, W1c, W1h, B1[bi[n]], 214, 2.0, .10, flip=n % 3 == 1); a = a / a.mean((0, 1)) ; a = np.clip(a, 0, 4) ** 1.12; tone = (.92, 1.34, .74, 1.12, .84, 1.22, .66, 1.05)[n]; hue = (.10, -.05, .16, .02, -.08, .12, .05, .18)[n]
                col[sl] = a * np.array([.124 * (1 + hue), .080, .051 * (1 - hue * 1.3)], f4) * tone; h[sl] = (b - b.mean()) * 5.5; edges.append(x + w); n += 1; x += w
        # 旧漆残迹（土红，凹处和上半截多）、日晒发灰
        door = (X < 1.6).astype(f4); paint = ss(.55 * mid + .45 * streak + .10 * (FZ - 1.2) - .25 * ss(.5 - FZ, 0, .5), .56, .74) * .42 * door; col = mix(col, c3(.105, .040, .026) * (.7 + .6 * fine)[..., None], paint); g = col.mean(-1, keepdims=True); col = mix(col, g * c3(1.26, 1.0, .78), .22)
        # 下半截受潮：发灰发白、纹理凸出、泥点；最底下糟了
        wz = FZ + .22 * (mid - .5) + .16 * (streak - .5); dam = (1 - ss(wz, .08, .50)) * door; low_ = (1 - ss(FZ + .10 * (streak - .5) + .08 * (mid - .5), .12, .30)) * door; col = mix(col, (g * 1.45 + .035) * c3(1.10, 1.0, .84) * (.72 + .60 * streak2)[..., None], dam * .66); h += dam * 1.3 * (streak2 - .5); col = mix(col, c3(.255, .232, .190) * (.70 + .55 * streak2)[..., None], low_ * .58); md_ = ss(c.fbm(.035, 14, 5, .6) - .9 * ss(FZ, .0, .26), .22, .5) * door; col = mix(col, c3(.225, .180, .122) * (.8 + .4 * fine)[..., None], md_ * .7); h += .5 * md_; ro = ro + .14 * dam; line = np.exp(-((wz - .60) / .018) ** 2) * door; col = mix(col, c3(.19, .175, .15), line * .30)
        rot = (1 - ss(FZ + .06 * (streak - .5) + .03 * (fine - .5), .008, .055)) * door; col = mix(col, c3(.028, .023, .018), rot * .85); h -= 2. * rot
        sp = np.zeros((c.H, c.W), 'u1')
        for k in range(1500): cv2.circle(sp, (int(r.uniform(0, 1.6) * c.ppm * 8), int((c.h - abs(r.normal(0, .17))) * c.ppm * 8)), int(r.uniform(.0006, .0032) * c.ppm * 8) + 1, int(r.uniform(70, 220)), -1, cv2.LINE_AA, 3)
        sp = sp.astype(f4) / 255.; col = mix(col, c3(.20, .165, .115), sp * .6); h += .3 * sp
        # 手摸亮的地方：门环周围一大片、门缝边一条
        for (x, z, sx, sz, a) in ((.70, 1.09, .11, .20, .95), (.90, 1.09, .11, .20, .95), (.765, 1.12, .035, .50, .8), (.835, 1.12, .035, .50, .8), (.70, .62, .10, .15, .35), (.86, 1.45, .08, .15, .4)): q = np.clip(a * np.exp(-((X - x) / sx) ** 2 - ((Z - z) / sz) ** 2) * (.55 + .75 * mid), 0, 1); col = mix(col, col * c3(.62, .55, .48), q); ro = ro - .44 * q; h = h * (1 - .55 * q)
        # 顺纹裂口、板缝、钉锈
        m = np.zeros((c.H, c.W), 'u1')
        for k in range(74): x = r.uniform(0, 1.6); z = r.choice([r.uniform(0, .4), r.uniform(0, 2.2), r.uniform(1.8, 2.3)]); c.draw(m, c.path(r, (x, z), 1.571, r.exponential(.30) + .06, .05, .5), r.choice([r.uniform(.0004, .0014), r.uniform(.0012, .0030)], p=[.72, .28]), True, r)
        m = m.astype(f4) / 255.; col = col * (1 - .82 * m[..., None]); h -= 3. * m
        for x in edges: d = np.abs(X - x); q = np.exp(-d / .0035); col = col * (1 - .55 * q[..., None]); h -= 1.2 * np.exp(-d / .0022)
        for lf in (0, .8):
            for z in (.40, 1.19, 1.98):
                for dx in (.09, .31, .50, .705): x = lf + (dx if lf == 0 else .8 - dx); dd = np.hypot(X - x, Z - z); run = np.exp(-((X - x) / .006) ** 2) * ss(z - Z, 0, .01) * np.exp(-np.maximum(z - Z, 0) / .07); col = mix(col, c3(.075, .032, .014), np.clip(np.exp(-dd / .009) * .8 + run * .5 * (.4 + mid), 0, .85))
        # 钉眼、贴过纸的残胶和白纸茬
        nh = np.zeros((c.H, c.W), 'u1'); [cv2.circle(nh, (int(r.uniform(0, 1.6) * c.ppm * 8), int((c.h - r.uniform(.3, 2.2)) * c.ppm * 8)), int(r.uniform(.0009, .0022) * c.ppm * 8) + 1, 255, -1, cv2.LINE_AA, 3) for _ in range(70)]; nh = nh.astype(f4) / 255.; col = col * (1 - .85 * nh[..., None]); h -= 2.5 * nh
        for (x, z, w_, h_, rt, th_) in ((.40, 1.52, .30, .40, .02, .60), (1.20, 1.50, .32, .44, -.02, .58), (.17, 1.86, .12, .16, .05, .52), (1.46, 1.12, .10, .14, -.04, .55), (.52, 1.02, .16, .09, .03, .66)): q = c.rect(x, z, w_, h_, rt, .002, .01); pa_ = q * ss(.78 * c.fbm(.05, 200 + int(x * 100), 6, .62) + .22 * streak2, th_ + .02, th_ + .07); gl_ = q * ss(c.fbm(.09, 220 + int(x * 100), 5), .35, .8); col = mix(col, col * c3(.74, .66, .52) + .012, gl_ * .45); col = mix(col, c3(.335, .305, .240) * (.7 + .5 * fine)[..., None], pa_ * .78); h += .15 * pa_; ro = mix(ro, .88, pa_ * .8)
        # 福字残片、糊过的旧纸茬
        for nm, x, z, w, rt, a in (('src_fu1.png', .40, 1.545, .37, 2.5, .96), ('src_fu2.png', 1.205, 1.555, .37, -3., .96)):
            if os.path.exists(f'{SRC}/{nm}'): rgb, al = c.png(nm, x, z, w, rt); al = al * a * (.90 + .1 * fine); al = al * (1 - .75 * ss(streak2, .86, .97)); col = mix(col, rgb * (.72 + .36 * mid)[..., None], al); ro = mix(ro, .92, al); h = h * (1 - .55 * al) + .28 * al
        # 其余木料：门槛 1.6–1.94、门框 1.94–2.14、连楹 2.14–2.28、穿带门闩 2.28–2.4
        for (x, w, src, sh, sx0, sw, sz, k, tn, sat) in ((1.6, .34, RWc, RWh, 700, 560, 2.2, .1, (.170, .148, .115), 1), (1.94, .10, W2c, W2h, 350, 250, 2.0, .3, (.115, .082, .055), 1), (2.04, .10, W2c, W2h, 950, 250, 2.0, .7, (.105, .075, .05), 1), (2.14, .14, W2c, W2h, 1525, 260, 2.0, .2, (.075, .052, .036), 1), (2.28, .12, RWc, RWh, 1500, 330, 1.4, .5, (.10, .07, .046), 1)):
            sl, a, b = put(x, w, 0., 2.4, src, sh, sx0, sw, sz, k); a = np.clip(a / a.mean((0, 1)), 0, 3.2); a = mix(a, a.mean(-1, keepdims=True), .45); col[sl] = a * np.array(tn, f4) * (.78 + .44 * mid[sl])[..., None]; h[sl] = (b - b.mean()) * 6.; ro[sl] = .74 + .1 * (streak[sl] - .5)
        for x0 in (1.94, 2.04): q = np.exp(-((X - x0 - .05) / .05) ** 4) * np.exp(-((Z - 1.15) / .35) ** 2) * (.5 + .7 * mid); col = mix(col, col * .66, np.clip(q, 0, 1)); ro = ro - .34 * np.clip(q, 0, 1); lo = (X > x0) * (X < x0 + .10) * (1 - ss(FZ + .2 * (mid - .5), .06, .42)); col = mix(col, (col.mean(-1, keepdims=True) * 1.4 + .03) * c3(1.1, 1., .85), lo * .65)
        # 门槛：顶面 1.735–1.815 中段踩得发亮露木，两头黑，外立面有泥
        T = ((X > 1.6) & (X < 1.94)).astype(f4); L_ = np.exp(-((Z - .72) / .42) ** 2); top = np.exp(-(np.abs(X - 1.77) / .062) ** 3); q = np.clip(T * top * L_ * (.55 + .8 * mid), 0, 1); col = mix(col, (col * 1.35 + .05) * c3(1.06, 1.0, .88), q * .85); ro = ro - .46 * q; h = h * (1 - .72 * q)
        gm = T * (1 - ss(np.minimum(X - 1.6, 1.94 - X) + .02 * (mid - .5), .012, .07)); col = mix(col, c3(.10, .085, .062) * (.6 + .8 * fine)[..., None], np.clip(gm, 0, 1) * .75); ro = ro + .15 * gm
        gz = c.hp(fine, .01); col = col * (1 + .25 * gz)[..., None]; c.save('door', np.clip(col, .008, .75), np.clip(ro, .24, 1), h + .15 * (streak2 - .5)); print('door ok')
    globals()['J_' + sys.argv[1]]()
