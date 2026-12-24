"""house_out：老屋外皮。外墙皮、小青瓦屋面、檐口、阶沿、门脸、墙上和墙根的零碎。坐标见 DESIGN.md。
别的模块可以用：roof_z(y) 瓦底面高度；ROW 垄距；EAVE 檐口。"""
from lib.core import *
from lib import mats
from lib.mats import M, NT, pbr, plain, picture, cloth, leaf, img

T = OWN + '/house_out/'
SL = 1.93 / 4.2; TH = math.atan(SL); ST, CT = math.sin(TH), math.cos(TH)      # 屋面坡度 24.7°
EAVE_Y, RIDGE_Y = -.9, 3.3
ROW = .214                                   # 一垄瓦的中心距
def roof_z(y): return 2.59 + (min(y, 6.6 - y) + .9) * SL          # 瓦的垫底面（椽子和望板都在它下面 3 厘米）
HOLES = [(-.75, .75, .0, 2.40), (-4.7, -3.4, 1.05, 2.15), (3.3, 4.9, 1.05, 2.25)]     # 大门、灶间窗、卧室窗
WALL_H = 3.0625
_m = {}
def own(key, fn):
    m = _m.get(key)
    try:
        if m is not None: m.name; return m
    except ReferenceError: pass
    m = _m[key] = fn(); return m

# ------------------------------------------------------------------ 材质
def mat_wall(i):
    """独一份的大图（scene/work/house_out/wall.py 合成），东西切三张；近看再叠一层抹灰的细颗粒。"""
    if not os.path.exists(f'{T}wall_{i}_col.jpg'): return M('wall_out')
    t = NT(f'ho_wall_{i}'); uv = t.coord('UV'); pos = t.coord('World')
    col = t.tex(f'{T}wall_{i}_col.jpg', uv, box=False, ext='EXTEND'); ro = t.tex(f'{T}wall_{i}_rgh.jpg', uv, True, box=False, ext='EXTEND'); h = t.tex(f'{T}wall_{i}_hgt.png', uv, True, box=False, ext='EXTEND')
    fine = t.tex(mats._find('white_plaster_02', 'disp'), t.map(pos, 1 / 1.3), True); gr = t.noise(pos, 420., 3., .6)
    col = t.mix(1., col, t.ramp(gr, (.25, .9), (.75, 1.06)), 'MULTIPLY'); col = t.mix(1., col, (.88, .87, .85), 'MULTIPLY'); z_ = t.sep(pos)[2]; col = t.mix(t.math('MULTIPLY', t.rng(z_, 1.82, 1.96, 0., 1.), t.rng(z_, 2.45, 2.75, 1., .5)), col, t.mix(1., col, (.985, 1., 1.12), 'MULTIPLY'))          # 檐下一段去掉一点黄
    b = t.bump(fine, .0022, .7); b = t.bump(gr, .0005, .5, b); b = t.bump(h, .012, 1., b)
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.25, Normal=b); return t.mat

def mat_lime(name='ho_lime', dirt=.6, k=1.):
    t = NT(name); pos = t.coord('World'); n = t.noise(pos, 7., 7., .62); n2 = t.noise(pos, 38., 5., .6)
    col = t.mix(t.rng(n, .35, .7, 0., dirt), tuple(c * k for c in (.50, .48, .43)), tuple(c * k for c in (.17, .165, .15))); col = t.mix(t.rng(n2, .55, .7, 0., .5), col, (.09, .09, .08))
    t.set(Base_Color=col, Roughness=.93, Specular_IOR_Level=.2, Normal=t.bump(n2, .004, .8)); return t.mat

# ------------------------------------------------------------------ 小网格器
class Buf:
    """很多小件攒进一个网格：带 UV、每件一个随机数 tone（面属性，材质按它变深浅）、多材质。"""
    def __init__(s): s.V = []; s.F = []; s.UV = []; s.mi = []; s.tone = []; s.n = 0
    def add(s, V, F, UV=None, mi=0, tone=.5, M4=None):
        V = np.asarray(V, float).reshape(-1, 3)
        if M4 is not None: A = np.array(M4); V = V @ A[:3, :3].T + A[:3, 3]
        s.V.append(V); s.F += [tuple(int(i) + s.n for i in f) for f in F]; nl = sum(len(f) for f in F)
        s.UV.append(np.asarray(UV, 'f4').reshape(-1, 2) if UV is not None else np.zeros((nl, 2), 'f4')); s.mi += [mi] * len(F); s.tone += [tone] * len(F); s.n += len(V); return s
    def obj(s, name, mats_, c, angle=40, smooth=True):
        me = bpy.data.meshes.new(name); me.from_pydata(np.concatenate(s.V).tolist(), [], s.F); me.polygons.foreach_set('material_index', np.array(s.mi, 'i4')); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.concatenate(s.UV).astype('f4').ravel())
        a = me.attributes.new('tone', 'FLOAT', 'FACE'); a.data.foreach_set('value', np.array(s.tone, 'f4'))
        for m in (mats_ if isinstance(mats_, (list, tuple)) else [mats_]): me.materials.append(m)
        me.update()
        if smooth: me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(angle))
        ob = bpy.data.objects.new(name, me); return link(ob, c)

def rod(P, r, seg=8, cap=True, prof=None):
    """沿折线走的管子（平行移动标架，不打扭）。r 可每点一个；prof(角)->半径系数。返回 V,F,UV（u 绕圈，v 米）"""
    P = np.asarray(P, float); n = len(P); r = np.full(n, float(r)) if np.ndim(r) == 0 else np.asarray(r, float); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    a = np.cross([0, 0, 1.] if abs(d[0, 2]) < .9 else [1., 0, 0], d[0]); a /= np.linalg.norm(a) + 1e-12; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; th = np.arange(seg) / seg * 2 * np.pi; k = np.array([prof(t) for t in th]) if prof else np.ones(seg); V = []
    for i in range(n): a = a - d[i] * (a @ d[i]); a /= np.linalg.norm(a) + 1e-12; b = np.cross(d[i], a); V.append(P[i] + (np.cos(th) * k * r[i])[:, None] * a + (np.sin(th) * k * r[i])[:, None] * b)
    F = []; UV = []
    for i in range(n - 1):
        for j in range(seg): q = (j + 1) % seg; F.append((i * seg + j, i * seg + q, (i + 1) * seg + q, (i + 1) * seg + j)); u0, u1 = j / seg, (j + 1) / seg; UV += [(u0, L[i]), (u1, L[i]), (u1, L[i + 1]), (u0, L[i + 1])]
    if cap: F += [tuple(range(seg - 1, -1, -1)), tuple((n - 1) * seg + j for j in range(seg))]; UV += [(.5 + .4 * math.cos(-t), .5 + .4 * math.sin(-t)) for t in th] + [(.5 + .4 * math.cos(t), .5 + .4 * math.sin(t)) for t in th]
    return np.concatenate(V), F, UV

def cbox(size, ch=.003):
    """倒角长方体的 V,F（中心在原点），拼小零件用"""
    h = np.array(size) / 2.; ch = min(ch, h.min() * .45); V = []; ix = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                for ax in range(3): p = np.array([sx, sy, sz]) * (h - ch); p[ax] = (sx, sy, sz)[ax] * h[ax]; ix[(sx, sy, sz, ax)] = len(V); V.append(p)
    F = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for s in (-1, 1):
            q = []
            for t, u in ((-1, -1), (1, -1), (1, 1), (-1, 1)): k = [0, 0, 0]; k[ax] = s; k[b] = t; k[c] = u; q.append(ix[(*k, ax)])
            F.append(tuple(q) if s > 0 else tuple(q[::-1]))
        for t in (-1, 1):
            for u in (-1, 1):          # 平行于 ax 的棱
                k0 = [0, 0, 0]; k1 = [0, 0, 0]; k0[ax] = -1; k1[ax] = 1; k0[b] = k1[b] = t; k0[c] = k1[c] = u; q = (ix[(*k0, b)], ix[(*k1, b)], ix[(*k1, c)], ix[(*k0, c)]); F.append(q if t * u > 0 else q[::-1])
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1): q = tuple(ix[(sx, sy, sz, a)] for a in range(3)); F.append(q if sx * sy * sz > 0 else q[::-1])
    return np.array(V), F

def boxuv(V, F):
    """给盒子类零件按主法线投影出米制 UV"""
    UV = []
    for f in F:
        p = np.array([V[i] for i in f]); n = np.abs(np.cross(p[1] - p[0], p[2] - p[0])); a = int(n.argmax()); b, c = [(1, 2), (0, 2), (0, 1)][a]; UV += [(q[b], q[c]) for q in p]
    return UV
def T4(loc=(0, 0, 0), rot=(0, 0, 0), s=1.): return Matrix.Translation(Vector(loc)) @ Euler(rot).to_matrix().to_4x4() @ Matrix.Scale(s, 4)
def aim(loc, d, roll=0., s=1.):
    """局部 +Z 指向 d 的变换"""
    return Matrix.Translation(Vector(loc)) @ Vector(d).to_track_quat('Z', 'Y').to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, 'Z') @ Matrix.Scale(s, 4)
def tone(t): return t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']
def n1(x, y=0., z=0.): return noise.noise(Vector((x, y, z)))

# ------------------------------------------------------------------ 墙
def _cuts(a, b, step, must):
    s = sorted(set([a, b] + [m for m in must if a < m < b])); out = []
    for p, q in zip(s, s[1:]): n = max(1, int(round((q - p) / step))); out += [p + (q - p) * k / n for k in range(n)]
    return out + [b]

def south_wall(C):
    """南墙：底格 24 毫米，掉皮边口处细分到 6 毫米的真起伏（断口有厚度，影子是太阳自己打的）；开三个洞。再细的交给高度图。"""
    mac = np.load(T + 'macro.npz')['h'].astype('f4') if os.path.exists(T + 'macro.npz') else np.zeros((124, 481), 'f4'); mh, mw = mac.shape
    def off(x, z):
        u = np.clip((x + 6) / 12 * mw - .5, 0, mw - 1.001); v = np.clip((1 - z / WALL_H) * mh - .5, 0, mh - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; return (mac[j, i] * (1 - a) + mac[j, i + 1] * a) * (1 - b) + (mac[j + 1, i] * (1 - a) + mac[j + 1, i + 1] * a) * b
    R = 4; zs = np.array(_cuts(0., 2.985, .024, [h[2] for h in HOLES] + [h[3] for h in HOLES]))
    fine = lambda c: np.r_[(c[:-1, None] + np.diff(c)[:, None] * np.arange(R) / R).ravel(), c[-1]]
    for k in range(3):
        x0, x1 = -6 + 4 * k, -2 + 4 * k; xs = np.array(_cuts(x0, x1, .024, [h[0] for h in HOLES] + [h[1] for h in HOLES])); fx, fz = fine(xs), fine(zs); nx, nz_ = len(fx), len(fz); FX, FZ = np.meshgrid(fx, fz); Hh = off(FX, FZ); nI, nJ = len(xs) - 1, len(zs) - 1
        cx, cz = (xs[1:] + xs[:-1]) / 2, (zs[1:] + zs[:-1]) / 2; CX, CZ = np.meshgrid(cx, cz); keep = np.ones(CX.shape, bool)
        for a, b, c, d in HOLES: keep &= ~((CX > a) & (CX < b) & (CZ > c) & (CZ < d))
        J, I = np.mgrid[0:nJ, 0:nI]; st = np.stack([Hh[J * R + a, I * R + b] for a in range(R + 1) for b in range(R + 1)]); plane = (st[0] + st[R] + st[-1 - R] + st[-1]) / 4; ref = (np.abs(st - plane).max(0) > .0011) & keep      # 起伏大的格子细分
        q = J * R * nx + I * R; m = keep & ~ref; F = [np.stack([q[m], q[m] + R, q[m] + R * nx + R, q[m] + R * nx], -1)]; qr = q[ref]
        for a in range(R):
            for b in range(R): t = qr + a * nx + b; F.append(np.stack([t, t + 1, t + nx + 1, t + nx], -1))
        F = np.concatenate(F); us, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 4); X, Z = FX.ravel()[us], FZ.ravel()[us]; V = np.stack([X, -Hh.ravel()[us], Z], -1); UVv = np.stack([(X - x0) / 4, Z / WALL_H], -1)
        me = bpy.data.meshes.new(f'ho_wall_s{k}'); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f4').ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype('i4').ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 4, 'i4')); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', UVv[F.ravel()].astype('f4').ravel()); me.materials.append(mat_wall(k)); me.update(calc_edges=True); me.validate(); me.shade_smooth(); link(bpy.data.objects.new(f'ho_wall_s{k}', me), C)
    lr = own('lime_ret', lambda: mat_lime('ho_lime_ret', .35))          # 洞口墙皮往里翻一点，跟 house_in 的侧壁接上
    for a, b, c, d in HOLES[1:]:
        for x in (a, b): mesh_obj('ho_ret', [(x, -.016, c), (x, .014, c), (x, .014, d), (x, -.016, d)], [(0, 1, 2, 3)], lr, C)
        mesh_obj('ho_ret', [(a, -.016, d), (b, -.016, d), (b, .014, d), (a, .014, d)], [(0, 1, 2, 3)], lr, C)

def other_walls(C):
    w = M('wall_out')
    for sx in (-1, 1):
        x = 6. * sx; mesh_obj('ho_gable', [(x, 0, 0), (x, 6.6, 0), (x, 6.6, roof_z(6.6) - .02), (x, 3.3, roof_z(3.3) - .02), (x, 0, roof_z(0) - .02)], [(0, 1, 2, 3, 4)] if sx > 0 else [(4, 3, 2, 1, 0)], w, C)
    mesh_obj('ho_back', [(-6, 6.6, 0), (6, 6.6, 0), (6, 6.6, 3.), (-6, 6.6, 3.)], [(1, 0, 3, 2)], w, C)

# ------------------------------------------------------------------ 瓦
def tile_proto(name, sign=1, w0=.186, w1=.172, L=.19, rise=.034, th=.011, nx=8, ny=3, chip=0, seed=0, mat=None):
    """一片小青瓦。+Y 朝坡上，瓦头在 y=0；sign=1 合瓦（拱朝上，z=0 是两边的底），-1 仰瓦（z=0 是最低点）。chip: 瓦头缺角程度"""
    r = random.Random(seed); top = []; bot = []; tw = r.uniform(-.004, .004)
    for j in range(ny + 1):
        v = j / ny; w = w0 + (w1 - w0) * v; R_ = (w * w / 4 + rise * rise) / (2 * rise); a0 = math.asin(min(1, w / 2 / R_))
        for i in range(nx + 1):
            u = i / nx * 2 - 1; a = a0 * u; x = R_ * math.sin(a); z = R_ * math.cos(a) - (R_ - rise); nrm = Vector((math.sin(a), 0, math.cos(a)))
            y = v * L + (r.uniform(-.0025, .0025) if j in (0, ny) else 0) + (.004 * noise.noise(Vector((u * 2, v, seed * 3.1))) if j in (0, ny) else 0); z += tw * u * (v - .5) + .0015 * noise.noise(Vector((u * 1.5, v * 1.5, seed * 7.7)))
            if chip and j == 0:
                side = 1 if seed % 2 else -1; c = max(0, (u * side - (1 - chip * 1.1)) / (chip * 1.1)); y += c * L * .42 * chip ** .3 + (abs(noise.noise(Vector((u * 6, seed, 0)))) * .012 if c > 0 else 0)
            p = Vector((x, y, z));
            if sign < 0: p.z = rise - p.z; nrm.z = -nrm.z
            up = nrm if sign > 0 else -nrm
            top.append(p + up * th if sign > 0 else p + up * th); bot.append(p)
    n = (nx + 1) * (ny + 1); V = top + bot; F = []; q = lambda i, j: j * (nx + 1) + i
    for j in range(ny):
        for i in range(nx):
            F.append((q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1))); F.append((n + q(i, j + 1), n + q(i + 1, j + 1), n + q(i + 1, j), n + q(i, j)))
    for i in range(nx): F.append((n + q(i, 0), n + q(i + 1, 0), q(i + 1, 0), q(i, 0))); F.append((q(i, ny), q(i + 1, ny), n + q(i + 1, ny), n + q(i, ny)))
    for j in range(ny): F.append((q(0, j), q(0, j + 1), n + q(0, j + 1), n + q(0, j))); F.append((n + q(nx, j), n + q(nx, j + 1), q(nx, j + 1), q(nx, j)))
    bm = bmesh.new(); vs = [bm.verts.new(v) for v in V]
    for f in F: bm.faces.new([vs[k] for k in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); ob = from_bm(name, bm, mat, None, True); ob.data.set_sharp_from_angle(angle=math.radians(40)); return ob

def set_attr(ob, name, arr): a = ob.data.attributes.new(name, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(arr, 'f'))

# ------------------------------------------------------------------ 檐口
# ------------------------------------------------------------------ 阶沿、明沟
# ------------------------------------------------------------------ 门脸
# ------------------------------------------------------------------ 窗外、墙上
def windows(C):
    cem = M('concrete_out')
    for a, b, c, d in HOLES[1:]: box('ho_sill', (b - a + .18, .1, .07), ((a + b) / 2, -.035, c - .035), (.03, 0, .002), cem, C, bev=.008, cuts=6, wobble=.004, seed=int(a * 10))

def mat_tile(name='ho_tile', red=0.):
    """小青瓦：每片深浅不同（实例属性 tone）。从院子里平看过去，看见的大半是一层层瓦头的断面，所以瓦头单独压暗、长苔；面上有地衣白斑、积灰。"""
    t = NT(name); pos = t.coord('World'); A = lambda n: t.n('ShaderNodeAttribute', {'attribute_type': 'INSTANCER', 'attribute_name': n}).outputs['Fac']; geo = t.n('ShaderNodeNewGeometry')
    tone_, moss = A('tone'), A('moss'); n1_ = t.noise(pos, 24., 6., .62); n2 = t.noise(pos, 95., 5., .6); n3 = t.noise(pos, 1.25, 5., .62); n4 = t.noise(pos, 11., 6., .65)
    base = (.22, .085, .048) if red else (.050, .052, .053); lite = (.34, .16, .10) if red else (.172, .172, .162)
    col = t.mix(t.rng(t.math('ADD', tone_, t.rng(n1_, .3, .7, -.30, .30)), 0., 1., 0., 1.), base, lite)
    lichen = t.math('MULTIPLY', t.rng(n2, .55, .64, 0., 1.), t.rng(n1_, .44, .64, 0., 1.)); col = t.mix(t.math('MULTIPLY', lichen, .1 if red else .55), col, (.33, .335, .30))
    col = t.mix(t.rng(n4, .36, .58, .75, 0.), col, (.022, .023, .021) if not red else (.09, .04, .025))
    ny = t.sep(geo.outputs['Normal'])[1]; fr = t.rng(ny, -.45, -.85, 0., 1.); col = t.mix(t.math('MULTIPLY', fr, t.rng(n1_, .35, .65, .72, .18)), col, (.020, .021, .017))        # 瓦头断面
    mf = t.math('MULTIPLY', t.rng(t.math('ADD', n3, t.math('MULTIPLY', n1_, .5)), .76, 1.0, 0., 1.), t.rng(moss, 0., 1., .10, .95)); col = t.mix(mf, col, t.mix(n2, (.040, .050, .012), (.095, .105, .030)))
    t.set(Base_Color=col, Roughness=t.rng(n1_, .3, .7, .74, .97), Specular_IOR_Level=.32, Normal=t.bump(n2, .0014, .8)); return t.mat

def roof(C):
    rng = np.random.default_rng(5); tm = own('tile', mat_tile); tr = own('tile_red', lambda: mat_tile('ho_tile_red', red=1.)); D = dict(w0=.172, w1=.158, L=.176, rise=.034, th=.0105)
    pan = [tile_proto(f'ho_pan{k}', -1, seed=k, chip=(0, 0, 0, 0, .25, .45)[k], mat=tm, **D) for k in range(6)]; D['w0'], D['w1'] = .166, .152; cov = [tile_proto(f'ho_cov{k}', 1, seed=20 + k, chip=(0, 0, 0, .22, .34, .55)[k], mat=tm, **D) for k in range(6)]; red = [tile_proto(f'ho_redt{k}', 1, seed=40 + k, chip=(0, .3)[k], mat=tr, **D) for k in range(2)]
    slope = 4.2 / CT; n_row = int(12.24 / ROW); x0 = -n_row * ROW / 2
    sag = lambda x, s: -.030 * math.exp(-((x + 1.1) / 1.6) ** 2 - ((s - 2.5) / 1.3) ** 2) - .020 * math.exp(-((x - 3.6) / 1.2) ** 2 - ((s - 1.6) / 1.) ** 2) + .014 * n1(x * .55, s * .7, 1.7)        # 屋面塌陷、起伏
    fixed = [(-3.35, 1.0, .33, .42), (3.05, 1.9, .30, .5), (.62, 3.3, .26, .4)]          # 后来补过的几块：新一点的瓦、两三片红瓦
    def course(row_x, kind, i):
        P, Ro, At, Rd = [], [], [], []; s = -.052 + rng.normal(0, .013) + (.016 if kind else 0); r1 = n1(i * .37, kind * 9.) * .013; first = True
        while s < slope - .02:
            y = EAVE_Y + s * CT; bx = row_x + .008 * n1(row_x * 2, s * .8, kind) + rng.normal(0, .0030) + r1; gap = abs(rng.normal(0, .0034)) + (.006 if rng.random() < .05 else 0); h = (0. if not kind else .0455) + sag(row_x, s) + gap; lift = .0265 + rng.normal(.002, .003); tilt = TH - math.atan(lift / .176)
            slip = rng.uniform(.02, .07) if rng.random() < .013 else 0.; yj = rng.normal(0, .0045); z = roof_z(y) + h * CT + lift / CT; y2 = y - h * ST
            tn = np.clip(.42 + .60 * n1(row_x * .6, s * .6, 4.) + rng.normal(0, .20), 0, 1); rd = 0
            if rng.random() < .06: tn = rng.uniform(.78, 1.)
            for (fx, fs, rx, rs) in fixed:
                if abs(row_x - fx) < rx and abs(s - fs) < rs: tn = rng.uniform(.62, .95); rd = 1 if kind and rng.random() < .16 else 0
            P.append((bx, y2 - (slip - yj) * CT, z - (slip - yj) * ST + .004 * (slip > 0))); Ro.append((tilt, rng.normal(0, .028), rng.normal(0, .026) + (rng.normal(0, .1) if slip else 0))); At.append((tn, np.clip(.22 + 1.1 * n1(row_x * .5, s * .8, 11.) + (.22 if s < .5 else 0), 0, 1))); Rd.append(rd)
            if first:             # 瓦头垫了两三片，看着厚
                for q in range(2 if kind else 1): P.append((bx + rng.normal(0, .005), y2 + rng.normal(.004, .008) * CT, z - (q + 1) * .0118)); Ro.append((tilt + rng.normal(0, .02), rng.normal(0, .035), rng.normal(0, .03))); At.append((np.clip(tn + rng.normal(-.1, .2), 0, 1), .5)); Rd.append(0)
                first = False
            s += .076 + rng.normal(0, .0065)
        return P, Ro, At, Rd
    RP, RR = [], []
    for kind, src in ((0, pan), (1, cov)):
        P, Ro, At, Rd = [], [], [], []
        for i in range(n_row + 2):
            x = x0 + (i + (.5 if kind == 0 else 0)) * ROW
            if abs(x) > 6.17: continue
            a, b, c_, d = course(x, kind, i); P += a; Ro += b; At += c_; Rd += d
        P, Ro, At, Rd = np.array(P), np.array(Ro), np.array(At), np.array(Rd); RP += list(P[Rd == 1]); RR += list(Ro[Rd == 1]); k = Rd == 0; P, Ro, At = P[k], Ro[k], At[k]
        o = scatter('ho_roof_' + ('pan', 'cov')[kind], src, P, C, Ro, None, seed=3 + kind); set_attr(o, 'tone', At[:, 0]); set_attr(o, 'moss', At[:, 1]); o.data.attributes['pick'].data.foreach_set('value', rng.choice(6, len(P), p=[.25, .24, .23, .17, .07, .04]).astype('i'))
    o = scatter('ho_roof_red', red, np.array(RP), C, np.array(RR), None, seed=9); set_attr(o, 'tone', rng.uniform(.2, .9, len(RP))); set_attr(o, 'moss', np.zeros(len(RP)))
    zz = lambda y, d: roof_z(y) + d           # 后坡看不见：一整块板；前坡瓦下再垫一层挡光
    mesh_obj('ho_roof_back', [(-6.12, 3.3, zz(3.3, .07)), (6.12, 3.3, zz(3.3, .07)), (6.12, 7.5, zz(7.5, .07)), (-6.12, 7.5, zz(7.5, .07))], [(0, 1, 2, 3)], M('wood_beam'), C)
    mesh_obj('ho_roof_block', [(-6.1, -.86, zz(-.86, -.012)), (6.1, -.86, zz(-.86, -.012)), (6.1, 3.3, zz(3.3, -.012)), (-6.1, 3.3, zz(3.3, -.012))], [(0, 1, 2, 3)], M('wood_beam'), C); ridge(C, tm)


# ------------------------------------------------------------------ 石门框、门灯、门牌
def mat_stone(name='ho_stone', tint=(1., 1., 1.), low=.75, size=2.):
    """凿面石（scene/work/house_out/stone.py）：盒式投影，每块石头错开；近地返潮发暗，常摸的棱发亮。"""
    if not os.path.exists(T + 'stone_col.jpg'): return pbr(name, 'scuffed_cement', 1.4, rough=(.6, 1.), bump=.003, coord='World')
    t = NT(name); pos = t.coord('World'); r = t.objrand(); off = t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', r, 7.3), Y=t.math('MULTIPLY', r, 3.1), Z=t.math('MULTIPLY', r, 5.7)).outputs[0]
    p2 = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}).outputs[0]; nd = p2.node; t.l(pos, nd.inputs[0]); t.l(off, nd.inputs[1]); v = t.map(p2, 1 / size)
    col = t.tex(T + 'stone_col.jpg', v); h = t.tex(T + 'stone_hgt.png', v, True); col = t.mix(1., col, tint, 'MULTIPLY'); k = t.rng(r, 0, 1, .86, 1.10); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
    n = t.noise(pos, 4.2, 6., .62); z = t.sep(pos)[2]; g = t.rng(t.math('ADD', z, t.rng(n, .3, .7, -.35, .35)), .10, .95, low, 0.); col = t.mix(g, col, t.mix(1., col, (.44, .41, .33), 'MULTIPLY'))
    s2 = t.noise(t.map(pos, (9., 9., 1.6)), 1., 6., .65); col = t.mix(t.rng(s2, .56, .74, 0., .55), col, t.mix(1., col, (.36, .35, .30), 'MULTIPLY'))
    pt = t.n('ShaderNodeNewGeometry').outputs['Pointiness']; col = t.mix(t.rng(pt, .52, .60, 0., .35), col, t.mix(1., col, (1.25, 1.22, 1.16), 'MULTIPLY')); col = t.mix(t.rng(z, 1.82, 1.96, 0., 1.), col, t.mix(1., col, (.985, 1., 1.12), 'MULTIPLY'))
    f = t.noise(pos, 240., 3., .6); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .74, .93), Specular_IOR_Level=.35, Normal=t.bump(f, .0007, .5, t.bump(h, .010, 1.))); return t.mat

def slab2d(name, outline, y0, y1, bev, mat, C, seed=0, step=.014, jit=.0016, chip=.010, chipn=.30):
    """正面轮廓 (x,z) 沿 y 拉出厚度的石料：边线按 step 加密、不直、有磕碰，再倒圆角。"""
    pts = []; n = len(outline)
    for i in range(n):
        a, b = Vector(outline[i]), Vector(outline[(i + 1) % n]); m = max(1, int((b - a).length / step))
        for k in range(m): pts.append(a.lerp(b, k / m))
    m = len(pts); cx = sum(p.x for p in pts) / m; cz = sum(p.y for p in pts) / m; out = []
    for i in range(m):
        t = (pts[(i + 1) % m] - pts[i - 1]).normalized(); nr = Vector((t.y, -t.x)); 
        if nr.dot(pts[i] - Vector((cx, cz))) < 0 and False: nr = -nr
        p = pts[i]; q = n1(p.x * 9 + seed * 3.1, p.y * 9, seed); c = max(0, n1(p.x * 17 + seed, p.y * 17, 7.7 + seed) - chipn) * chip * 5; w = jit * n1(p.x * 60, p.y * 60, seed) + .0022 * n1(p.x * 3, p.y * 3, seed + 4) + .001 * q; out.append(p + nr * (w - c))
    area = sum(out[i].x * out[(i + 1) % m].y - out[(i + 1) % m].x * out[i].y for i in range(m)); out = out if area > 0 else out[::-1]
    bm = bmesh.new(); f = [bm.verts.new((p.x, y0 + .0025 * n1(p.x * 5, p.y * 5, seed + 9), p.y)) for p in out]; bk = [bm.verts.new((p.x, y1, p.y)) for p in out]; bm.faces.new(f); bm.faces.new(bk[::-1])
    for i in range(m): j = (i + 1) % m; bm.faces.new((f[j], f[i], bk[i], bk[j]))
    bm.normal_update(); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); ob = from_bm(name, bm, mat, C); md = ob.modifiers.new('bevel', 'BEVEL'); md.width = bev; md.segments = 4; md.limit_method = 'ANGLE'; md.angle_limit = math.radians(50); md.harden_normals = False; ob.data.shade_smooth(); ob.data.set_sharp_from_angle(angle=math.radians(50)); return ob

def door(C):
    r = random.Random(3); st = own('stone_door', lambda: mat_stone('ho_stone_door', (1.0, .985, .95)))
    # 石门框：左右两根立石，上面一整条过梁石，门洞上角带小雀替（照绍兴冯氏民居）
    slab2d('ho_jamb', [(-.955, .10), (-.752, .10), (-.752, 2.262), (-.958, 2.258)], -.045, .034, .016, st, C, seed=3); slab2d('ho_jamb', [(.752, .10), (.962, .10), (.957, 2.256), (.752, 2.262)], -.049, .034, .016, st, C, seed=5)
    cor = lambda s: [(s * .752, 2.266), (s * .752, 2.284), (s * .738, 2.290), (s * .722, 2.296), (s * .716, 2.310), (s * .714, 2.330), (s * .704, 2.352), (s * .682, 2.368), (s * .660, 2.372), (s * .648, 2.380), (s * .640, 2.394)]
    slab2d('ho_lintel', [(-.985, 2.266)] + cor(-1) + cor(1)[::-1] + [(.99, 2.268), (.985, 2.652), (-.98, 2.655)], -.052, .033, .014, st, C, seed=8, chip=.012)
    o = box('ho_transom', (1.482, .036, .130), (0, .055, 2.337), (0, .0008, 0), own('ow_b', lambda: m_objwood('ho_ow_b')), C, bev=.005, cuts=16, wobble=.0022, seed=21)          # 雀替后面通长的旧木门楣板：屋里往外看是一条平直的木头底边，看不见雀替
    o = box('ho_doorsill', (1.90, .085, .062), (.004, -.0385, .110), (.02, 0, .001), st, C, bev=.014, seg=4, cuts=9, wobble=.005, seed=12); warp(o, .003, 1.4, 5)          # 门槛前的一道旧石条
    # 对联、横批：纸边翘起来，压着更早一年的残边
    for s, nm, z in ((-1, 'couplet_l', 1.405), (1, 'couplet_r', 1.39)): paper(C, nm, .27, 1.56, (s * 1.148, -.013, z), (.007, -.010)[s > 0])
    paper(C, 'couplet_h', .92, .215, (.012, -.057, 2.532), .008)
    for nm, w, h, x, y, z, a in (('scrap_a', .30, .30, -1.165, -.0070, 2.13, .02), ('scrap_b', .30, .34, 1.16, -.0070, .74, -.03), ('scrap_c', .24, .10, -.36, -.0540, 2.585, .03), ('scrap_d', .16, .22, .872, -.0510, 1.52, -.05)): paper(C, nm, w, h, (x, y, z), a, curl=.12)
    # 门牌
    p = T + 'plate.png'
    if os.path.exists(p):
        o = grid('ho_plate', .16, .105, 12, 8, own('plate', lambda: picture('ho_plate', p, rough=.38, alpha=True, spec=.5, bump=.0004)), C, fn=lambda u, v: ((u - .5) * .16, -.0045 - .003 * ((u - .5) ** 2) * 4 + (.010 * max(0, u - .82) / .18 * max(0, v - .7) / .3), (v - .5) * .105)); place(o, (-1.43, -.012, 2.115), (0, .035, 0)); solidify(o, .0009, 1.)
    lamp(C); nest(C)

def paper(C, nm, w, h, loc, roll, curl=1.):
    p = f'{T}{nm}.png'
    if not os.path.exists(p): return
    def mk():
        t = NT('ho_' + nm); uv = t.coord('UV'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(p); x.extension = 'CLIP'; t.l(uv, x.inputs[0]); o = t.coord('Object'); n = t.noise(o, 16., 5., .6); n2 = t.noise(o, 70., 4., .6)
        bk = t.n('ShaderNodeNewGeometry').outputs['Backfacing']; col = t.mix(t.math('MULTIPLY', bk, .75), x.outputs[0], (.55, .40, .33)); t.set(Base_Color=col, Roughness=.86, Specular_IOR_Level=.22, Alpha=x.outputs['Alpha'], Normal=t.bump(n2, .0008, .6, t.bump(n, .004, .55))); return t.translucent(col, .12).mat
    sd = len(nm) * 3.7 + w * 31 + loc[0]; LIFT = {'couplet_l': ((1., 0., .20, .085), (0., 0., .10, .030), (0., 1., .06, .016)), 'couplet_r': ((0., .05, .22, .090), (.6, 0., .13, .050), (1., .70, .08, .022)), 'couplet_h': ((1., 0., .12, .036), (0., 1., .07, .020)), 'scrap_a': ((1., 1., .10, .03),), 'scrap_b': ((1., 0., .12, .04),)}.get(nm, ())      # (u, v, 半径米, 翘多高)
    def fn(u, v):
        ex = min(u, 1 - u) * w; ez = min(v, 1 - v) * h; b = .0016 + .0032 * max(0, n1(u * 2.2, v * h * 5, sd)) + .0015 * max(0, n1(u * 6, v * h * 14, sd + 3))      # 糊得不平的鼓包
        side = max(0, 1 - ex / .045) ** 1.6 * max(0, .15 + 1.5 * n1((u > .5) * 9., v * h * 2.6, sd + 5)) * .030; end = max(0, 1 - ez / .11) ** 1.8 * (max(0, .25 + 1.6 * n1(u * 1.7, (v > .5) * 9., sd + 8)) * .050 + (.012 if v < .5 else .004))
        cor = max(0, 1 - math.hypot(ex, ez) / .10) ** 1.5 * max(0, .3 + 1.8 * n1((u > .5) * 5. + 2, (v > .5) * 5., sd + 11)) * .055; q = (side + end + cor) * curl * .6
        for (lu, lv, lr, lh) in LIFT: q += lh * max(0, 1 - math.hypot((u - lu) * w, (v - lv) * h) / lr) ** 1.35 * (1 + .25 * n1(u * 5, v * 7, sd))
        return ((u - .5) * w * (1 - q * 1.6), -b - q, (v - .5) * h * (1 - (q * .25 if ez < .2 else 0)))
    o = grid('ho_' + nm, w, h, max(8, int(w / .012)), max(8, int(h / .012)), own(nm, mk), C, fn=fn); return place(o, loc, (0, roll, 0))

def lamp(C):
    """门楣右上角的老门灯：弯管、搪瓷罩（外绿里白、掉瓷生锈）、白炽灯泡"""
    x = .70; en = own('lamp_en', lambda: m_tone('ho_lamp_en', (.60, .58, .50), (.55, .53, .46), .28, .5, 26., .35, (.16, .09, .045), coat=.3, dust=.3)); gr = own('lamp_gr', lambda: m_tone('ho_lamp_gr', (.045, .10, .075), (.05, .11, .08), .36, .5, 24., .55, (.12, .065, .035), coat=.2, dust=.55)); b = Buf()
    b.add(*rod([(x, .0, 2.735), (x, -.05, 2.742), (x + .002, -.14, 2.752), (x + .004, -.225, 2.745), (x + .005, -.262, 2.715), (x + .005, -.268, 2.665)], .0085, 10), mi=0)
    V, F = cbox((.075, .018, .10), .003); b.add(V + np.array([x, -.008, 2.735]), F, boxuv(V, F), 1); b.obj('ho_lamp_arm', [M('iron_rust'), M('wood_grey')], C)
    lathe('ho_lamp_shade', [(.018, .052), (.020, .046), (.024, .034), (.040, .026), (.075, .010), (.112, -.012), (.121, -.021), (.1225, -.024), (.120, -.0245), (.110, -.0145), (.074, .0065), (.040, .022), (.022, .028)], 48, gr, C, wobble=.012, seed=2, loc=(x + .005, -.268, 2.632), rot=(.05, -.03, 0)); lathe('ho_lamp_in', [(.1195, -.0250), (.1095, -.0155), (.0735, .0055), (.0395, .0210), (.012, .024)], 48, en, C, wobble=.012, seed=2, loc=(x + .005, -.268, 2.632), rot=(.05, -.03, 0))
    lathe('ho_lamp_sock', [(.0, .05), (.017, .05), (.018, .02), (.019, -.012), (.016, -.016), (0, -.016)], 24, own('bakelite', lambda: plain('ho_bakelite', (.035, .022, .016), .4, dust=.3)), C, loc=(x + .005, -.268, 2.64), rot=(.05, -.03, 0))
    lathe('ho_lamp_bulb', [(.0, -.095), (.012, -.093), (.024, -.083), (.0295, -.066), (.0275, -.048), (.018, -.024), (.0135, -.008), (.0135, .0)], 32, own('bulbg', lambda: mats.glass('ho_bulbg', dirt=.45)), C, loc=(x + .005, -.268, 2.628), rot=(.05, -.03, 0))

def nest(C):
    """燕子窝：贴着墙和椽子的半碗泥丸"""
    m = own('mud', lambda: m_tone('ho_mud', (.17, .125, .085), (.26, .20, .145), .95, .2, 50., .5, (.10, .075, .05), .004, 90.)); r = random.Random(9); V = []; F = []; nu, nv = 40, 16; x0, z0 = -.47, 2.80
    for j in range(nv + 1):
        for i in range(nu + 1): a = math.pi * i / nu; b = math.pi / 2 * j / nv; k = 1 + .10 * n1(i * .55, j * .9, 1) + .05 * n1(i * 1.3, j * 1.7, 5); V.append((x0 + math.cos(a) * math.sin(b) * .088 * k, -.004 - math.sin(a) * math.sin(b) * .078 * k, z0 - math.cos(b) * .085 * k))
    for j in range(nv):
        for i in range(nu): q = j * (nu + 1) + i; F.append((q, q + 1, q + nu + 2, q + nu + 1))
    b = Buf(); b.add(V, F, tone=.4)
    for k in range(150):
        a = r.uniform(.05, 3.09); c = r.uniform(.25, 1.5); p = Vector((x0 + math.cos(a) * math.sin(c) * .087, -.004 - math.sin(a) * math.sin(c) * .077, z0 - math.cos(c) * .084)); s = r.uniform(.006, .010); W = [Vector(v) for v in ((0, 0, -1), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1))]; b.add([tuple(p + w * s * r.uniform(.75, 1.2)) for w in W], [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4), (5, 1, 2), (5, 2, 3), (5, 3, 4), (5, 4, 1)], tone=r.random())
    for k in range(16): a = r.uniform(.2, 2.9); p = Vector((x0 + math.cos(a) * .085, -.004 - math.sin(a) * .075, z0 - r.uniform(0, .03))); b.add(*rod([tuple(p), tuple(p + Vector((math.cos(a) * .03, -math.sin(a) * .03, -r.uniform(-.005, .05))))], [.0009, .0004], 3), tone=1.)
    b.obj('ho_nest', m, C, 60)

# ------------------------------------------------------------------ 墙上：奶箱、电表箱、空调、电线、水管
def m_paint(name, path, base, rough=.5, rust=.5):
    """旧铁皮漆：正面一张自己画的图（字、贴纸、掉漆），侧面同色；锈从边上和底下长出来"""
    t = NT(name); uv = t.coord('UV'); pos = t.coord('World'); n = t.noise(pos, 34., 6., .65); n2 = t.noise(pos, 7., 6., .6)
    col = t.mix(1., base, t.ramp(n2, (.3, .72), (.7, 1.08)), 'MULTIPLY')
    if path and os.path.exists(path): x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(path); x.extension = 'CLIP'; t.l(uv, x.inputs[0]); col = t.mix(x.outputs['Alpha'], col, x.outputs[0])
    pt = t.n('ShaderNodeNewGeometry').outputs['Pointiness']; e = t.math('MULTIPLY', t.rng(t.math('ADD', t.rng(pt, .50, .62, 0., .55), t.rng(n, .35, .75, 0., .75)), .72, .92, 0., 1.), rust); col = t.mix(e, col, t.mix(t.rng(n, .4, .7, 0., 1.), (.10, .038, .016), (.20, .085, .035)))
    z = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]; col, ro = mats._dust(t, col, t.math('ADD', t.rng(n2, .3, .7, rough - .1, rough + .15), t.math('MULTIPLY', e, .3), True), .55); t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.45, Normal=t.bump(n, .0009, .7)); return t.mat

def _face(b, x0, x1, z0, z1, y, mi, uv=((0, 0), (1, 1)), tone=.5): (u0, v0), (u1, v1) = uv; b.add([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], mi, tone)
def _box(b, size, loc, mi=0, ch=.002, rot=(0, 0, 0), tone=.5): V, F = cbox(size, ch); b.add(V, F, boxuv(V, F), mi, tone, T4(loc, rot))

def milkbox(C):
    x, z = -1.66, 1.40; w, h, d = .235, .275, .115; grn = own('milk_side', lambda: m_paint('ho_milk_side', None, (.115, .165, .125), .52, .75)); fr = own('milk_front', lambda: m_paint('ho_milk_front', T + 'milk.png', (.115, .165, .125), .5, .6)); ir = M('iron_rust'); b = Buf()
    _box(b, (w, d - .012, h), (0, -d / 2 + .004, 0), 0, .004)                                                  # 箱体
    b.add([(-w / 2 - .008, .0, h / 2 + .034), (w / 2 + .008, .0, h / 2 + .034), (w / 2 + .008, -d - .020, h / 2 + .004), (-w / 2 - .008, -d - .020, h / 2 + .004), (-w / 2 - .008, .0, h / 2 + .0), (w / 2 + .008, .0, h / 2 + .0), (w / 2 + .008, -d - .020, h / 2 - .010), (-w / 2 - .008, -d - .020, h / 2 - .010)], [(0, 3, 2, 1), (4, 5, 6, 7), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)], mi=0)      # 斜盖
    dw, dh = w - .022, h - .040; dz = -.010; V, F = cbox((dw, .006, dh), .0018); b.add(V, F, [((p[0] / dw + .5), (p[2] / dh + .5)) for f in F for p in [V[i] for i in f]], 1, .5, T4((.0, -d - .0005, dz), (.012, .0, .010)))      # 小门，关不严
    for s in (-1, 1): b.add(*rod([(s * .06 - .016, -d - .003, dz - dh / 2 - .002), (s * .06 + .016, -d - .003, dz - dh / 2 - .002)], .0038, 8), mi=2)
    _box(b, (.022, .003, .044), (.0, -d - .006, dz + dh / 2 - .012), 2, .001); _box(b, (.026, .012, .024), (.002, -d - .013, dz + dh / 2 - .048), 3, .003, (.0, .16, .0)); b.add(*rod([(.002 + .009 * math.cos(a), -d - .012, dz + dh / 2 - .036 + .016 * math.sin(a)) for a in np.linspace(0, math.pi, 9)], .0017, 6), mi=2)      # 搭扣、挂锁
    o = b.obj('ho_milkbox', [grn, fr, ir, own('brass_old', lambda: m_tone('ho_brass', (.24, .17, .07), (.24, .17, .07), .42, .5, 60., .6, (.05, .035, .02), metal=.8))], C, 30); place(o, (x, -.004, z), (0, -.028, .012))

def meter(C):
    x, z = 2.42, 1.80; w, h, d = .30, .40, .135; side = own('meter_side', lambda: m_paint('ho_meter_side', None, (.27, .265, .235), .5, .8)); fr = own('meter_front', lambda: m_paint('ho_meter_front', T + 'meter.png', (.27, .265, .235), .5, .7)); pv = own('pvc', lambda: m_tone('ho_pvc', (.56, .54, .47), (.50, .47, .40), .42, .5, 18., .45, (.20, .17, .12), dust=.4)); b = Buf()
    _box(b, (w, d, h), (0, -d / 2, 0), 0, .003); _box(b, (w + .03, d + .035, .006), (0, -d / 2 - .012, h / 2 + .006), 0, .001, (.09, 0, 0))                  # 箱体、雨檐
    dw, dh = w - .020, h - .022; y = -d - .006; wx0, wx1, wz0, wz1 = -.075, .075, .045, .150           # 箱门：带观察窗的一圈铁皮
    for (a0, a1, c0, c1) in ((-dw / 2, wx0, -dh / 2, dh / 2), (wx1, dw / 2, -dh / 2, dh / 2), (wx0, wx1, -dh / 2, wz0), (wx0, wx1, wz1, dh / 2)): _face(b, a0, a1, c0, c1, y, 1, (((a0 / dw + .5), (c0 / dh + .5)), ((a1 / dw + .5), (c1 / dh + .5))))
    for (p, q) in (((-dw / 2, -dh / 2), (dw / 2, -dh / 2)), ((dw / 2, -dh / 2), (dw / 2, dh / 2)), ((dw / 2, dh / 2), (-dw / 2, dh / 2)), ((-dw / 2, dh / 2), (-dw / 2, -dh / 2))): b.add([(p[0], y, p[1]), (p[0], -d + .001, p[1]), (q[0], -d + .001, q[1]), (q[0], y, q[1])], [(0, 1, 2, 3)], mi=0)
    for s in ((wx0 - .004, wx1 + .004, wz0, wz0), (wx0 - .004, wx1 + .004, wz1, wz1)): b.add(*rod([(s[0], y - .001, s[2]), (s[1], y - .001, s[3])], .0035, 6), mi=0)
    for xx in (wx0, wx1): b.add(*rod([(xx, y - .001, wz0), (xx, y - .001, wz1)], .0035, 6), mi=0)
    _face(b, wx0, wx1, wz0, wz1, y + .030, 2); _face(b, wx0, wx1, wz0, wz1, y + .002, 3)               # 表盘、玻璃
    b.add(*rod([(dw / 2 - .022, y, -.01), (dw / 2 - .022, y - .010, -.01)], .009, 14), mi=4); _box(b, (.022, .004, .006), (dw / 2 - .022, y - .012, -.01), 4, .001, (0, .5, 0))
    o = b.obj('ho_meter', [side, fr, own('meter_dial', lambda: picture('ho_dial', T + 'dial.png', rough=.4) if os.path.exists(T + 'dial.png') else M('enamel_white')), own('meter_glass', lambda: mats.glass('ho_meter_glass', dirt=.16)), M('iron_rust')], C, 30); place(o, (x, -.003, z), (0, .014, 0))
    b = Buf(); R = .0105                                                                             # PVC 线管、管卡
    P = [[(x - .06, -.03, z + .20), (x - .06, -.022, z + .30), (x - .061, -.020, 2.60), (x - .058, -.020, 2.655), (x - .03, -.020, 2.685), (x + .02, -.020, 2.690), (3.05, -.022, 2.684), (3.13, -.021, 2.679), (3.165, -.020, 2.650), (3.170, -.020, 2.60), (3.172, -.021, 2.33), (3.18, -.010, 2.29), (3.20, .03, 2.28)], [(x + .07, -.03, z + .20), (x + .07, -.021, z + .28), (x + .071, -.020, 2.80)], [(x - .05, -.03, z - .20), (x - .05, -.022, z - .27), (x - .052, -.020, 1.22), (x - .05, -.010, 1.18), (x - .05, .02, 1.17)]]
    for p in P: b.add(*rod(np.array(p) + np.array([0, -.004, 0]), R, 12), tone=random.Random(len(p)).random())
    for (px, pz, vert) in ((x - .061, 2.36, 1), (x + .0705, 2.32, 1), (2.62, 2.688, 0), (2.95, 2.685, 0), (3.171, 2.46, 1), (x - .052, 1.35, 1)): V, F = cbox((.040, .010, .012) if vert else (.012, .010, .040), .002); b.add(V + np.array([px, -.030, pz]), F, tone=.2)
    b.obj('ho_pvc', pv, C, 50)

def aircon(C):
    """空调外机：Poly Haven exterior_aircon_unit 里生锈的那台；支架、包白布带的铜管、排水管、补过水泥的墙洞自己建"""
    x0, z0 = 3.60, .372; import_model('exterior_aircon_unit', (0, 0, -50), c=C); src = bpy.data.collections['PH_exterior_aircon_unit']; ob = [o for o in src.objects if 'rusted' in o.name][0]
    for e in [o for o in C.objects if o.instance_collection == src]: bpy.data.objects.remove(e)
    o = bpy.data.objects.new('ho_ac', ob.data); link(o, C); bpy.context.view_layer.update(); o.matrix_world = Matrix.Translation((x0, -.216, z0)) @ Matrix.Rotation(.012, 4, 'Y') @ ob.matrix_world
    ob_z = ob.matrix_world.translation.z
    for q in list(src.objects):
        d = q.data; bpy.data.objects.remove(q)
        if d and d.users == 0: bpy.data.meshes.remove(d)
    zoff = ob_z
    for v in o.data.vertices:
        if v.co.z + zoff < -.12: v.co.z = -.12 - zoff + (v.co.z + zoff + .12) * .45
    tape = own('tape', m_tape); b = Buf(); P = catmull([(x0 + .74, -.215, .66), (x0 + .86, -.215, .635), (x0 + .95, -.205, .575), (x0 + 1.05, -.175, .50), (x0 + 1.17, -.115, .50), (x0 + 1.30, -.062, .62), (x0 + 1.385, -.048, .86), (x0 + 1.40, -.046, 1.30), (x0 + 1.392, -.046, 1.75), (x0 + 1.402, -.047, 2.00), (x0 + 1.405, -.030, 2.10), (x0 + 1.405, .03, 2.14)], 9)
    b.add(*rod([(p[0] + .004 * n1(i * .3), p[1], p[2]) for i, p in enumerate(P)], [.027 + .0025 * n1(i * .7, 3) for i in range(len(P))], 16)); b.obj('ho_ac_pipe', tape, C, 60)
    b = Buf(); b.add(*rod(catmull([(x0 + .70, -.18, .47), (x0 + .84, -.17, .41), (x0 + .93, -.16, .33), (x0 + 1.0, -.17, .22), (x0 + 1.03, -.26, .150), (x0 + 1.10, -.42, .134), (x0 + 1.06, -.70, .134), (x0 + 1.08, -.93, .125), (x0 + 1.09, -1.0, .04)], 8), .0085, 10), mi=0); b.add(*rod(catmull([(x0 + .76, -.15, .84), (x0 + .88, -.12, .80), (x0 + 1.0, -.08, .72), (x0 + 1.2, -.03, .80), (x0 + 1.33, -.018, 1.1), (x0 + 1.34, -.016, 1.8), (x0 + 1.36, -.012, 2.08), (x0 + 1.39, .02, 2.13)], 8), .0045, 8), mi=1)
    b.obj('ho_ac_hose', [own('hosew', lambda: m_tone('ho_hosew', (.42, .41, .36), (.42, .41, .36), .5, .4, 24., .5, (.14, .13, .09), dust=.4)), M('wire_black')], C, 60)
    hole_patch(C, x0 + 1.40, 2.12, .10, 3)

def hole_patch(C, x, z, r0, seed):
    """墙洞周围抹的一坨水泥"""
    V = [(x, -.020, z)]; F = []; n = 26; rr = 7
    for j in range(1, rr + 1):
        for i in range(n): a = 6.283 * i / n; R = r0 * j / rr * (1 + .28 * n1(math.cos(a) * 1.3 + seed, math.sin(a) * 1.3, 2.)); V.append((x + math.cos(a) * R * 1.15, -.004 - .020 * (1 - (j / rr) ** 2.2) + .004 * n1(math.cos(a) * j, math.sin(a) * j, seed) + (.012 if j == rr else 0), z + math.sin(a) * R))
    for i in range(n): F.append((0, 1 + (i + 1) % n, 1 + i))
    for j in range(rr - 1):
        for i in range(n): a, b_ = 1 + j * n + i, 1 + j * n + (i + 1) % n; F.append((a, b_, b_ + n, a + n))
    b = Buf(); b.add(V, F); o = b.obj('ho_holepatch', own('cemdark', lambda: pbr('ho_cemdark', 'scuffed_cement', .8, tint=(.72, .74, .74), sat=.25, rough=(.8, 1.), bump=.004, coord='World', var=0)), C, 60)
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); return o

def catmull(P, m=8):
    P = [np.array(p, float) for p in P]; Q = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]
        for k in range(m): t = k / m; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return [tuple(p) for p in out + [P[-1]]]

def m_tape():
    """空调管上缠的白布带：一圈压一圈的斜纹，发黄、挂灰、有几处松脱"""
    t = NT('ho_tape'); uv = t.sep(t.coord('UV')); s = t.math('FRACT', t.math('ADD', t.math('MULTIPLY', uv[1], 27.), uv[0])); pos = t.coord('World'); n = t.noise(pos, 9., 6., .62); n2 = t.noise(pos, 60., 4., .6)
    col = t.mix(t.rng(n, .3, .7, 0., 1.), (.50, .46, .36), (.33, .29, .21)); col = t.mix(t.rng(s, 0., .10, .55, 0.), col, (.10, .085, .06)); col = t.mix(t.rng(n2, .5, .72, 0., .45), col, (.12, .11, .08))
    t.set(Base_Color=col, Roughness=.72, Specular_IOR_Level=.3, Normal=t.bump(n2, .0012, .5, t.bump(t.rng(s, 0., .12, 0., 1.), .004, 1.))); return t.mat

def wires(C):
    r = random.Random(21); blk = M('wire_black'); wh = own('wire_old', lambda: m_tone('ho_wireold', (.36, .33, .27), (.30, .27, .22), .6, .4, 14., .5, (.09, .08, .06), dust=.4)); pc = own('porc', lambda: m_tone('ho_porc', (.55, .53, .47), (.50, .48, .42), .25, .5, 40., .4, (.16, .13, .09), coat=.3)); b = Buf()
    knob = [(-3.22, 2.560), (-2.42, 2.585), (-1.55, 2.600), (-.98, 2.700), (.60, 2.738), (1.42, 2.665), (2.20, 2.675)]           # 檐下明线：瓷珠上绷着两根旧花线，中间耷拉
    for x, z in knob:
        for k in (0, 1): m4 = aim((x + .034 * k, 0, z - .004 * k), (0, -1, 0)); prf = [(.0, .0), (.011, .0), (.0115, .008), (.0075, .012), (.0075, .018), (.0115, .022), (.010, .030), (.0, .031)]; V = []; F = []; sg = 12
        for k in (0, 1):
            m4 = aim((x, 0, z - .036 * k), (0, -1, 0)); V = []; F = []; sg = 12; prf = [(.0005, .0), (.011, .0), (.0115, .008), (.0075, .012), (.0075, .018), (.0115, .022), (.010, .030), (.0005, .031)]
            for (pr, h) in prf: V += [(pr * math.cos(6.283 * j / sg), pr * math.sin(6.283 * j / sg), h) for j in range(sg)]
            for i in range(len(prf) - 1): F += [(i * sg + j, i * sg + (j + 1) % sg, (i + 1) * sg + (j + 1) % sg, (i + 1) * sg + j) for j in range(sg)]
            b.add(V, F, mi=2, tone=r.random(), M4=m4)
    for k in (0, 1):
        P = []
        for (xa, za), (xb, zb) in zip(knob, knob[1:]): sg = r.uniform(.012, .040); P += [(xa + (xb - xa) * t, -.015 - .004 * n1(t * 3, xa), za + (zb - za) * t - .036 * k - 4 * sg * t * (1 - t)) for t in np.linspace(0, 1, 12)[:-1]]
        P.append((knob[-1][0], -.015, knob[-1][1] - .036 * k)); P += [(2.27, -.02, 2.62), (2.33, -.024, 2.40), (2.352, -.03, 2.20), (2.36, -.03, 2.02)]; b.add(*rod(P, .0027, 6), mi=1, tone=r.random())
    b.add(*rod(catmull([(.60, -.016, 2.705), (.64, -.02, 2.700), (.685, -.014, 2.712), (.70, -.02, 2.73)], 6), .0024, 6), mi=1); b.add(*rod(catmull([(-3.22, -.016, 2.53), (-3.27, -.012, 2.44), (-3.30, -.010, 2.30), (-3.345, -.008, 2.19), (-3.36, .03, 2.165)], 6), .0025, 6), mi=1)
    b.add(*rod([(-3.30 + 5.62 * q, -.040 - .010 * math.sin(q * 9), 2.70 + .045 * q - 4 * .115 * q * (1 - q) + .006 * n1(q * 14, 2.)) for q in np.linspace(0, 1, 60)], .0034, 6), mi=1, tone=.75); b.add(*rod([(-1.60 + 4.10 * q, -.060, 2.735 + .010 * q - 4 * .070 * q * (1 - q) + .005 * n1(q * 11, 5.)) for q in np.linspace(0, 1, 46)], .0042, 6), mi=0)
    # 进户线：墙上角铁横担、两只瓷瓶、两根黑线拉到东边电杆
    _box(b, (.30, .035, .005), (2.66, -.105, 2.765), 3, .001); _box(b, (.30, .005, .035), (2.66, -.122, 2.747), 3, .001); _box(b, (.03, .13, .006), (2.66, -.06, 2.758), 3, .001)
    for k, xx in enumerate((2.56, 2.76)):
        V = []; F = []; sg = 16; prf = [(.0005, .0), (.017, .0), (.022, .010), (.022, .018), (.013, .026), (.013, .034), (.020, .042), (.019, .056), (.0005, .060)]
        for (pr, h) in prf: V += [(pr * math.cos(6.283 * j / sg), pr * math.sin(6.283 * j / sg), h) for j in range(sg)]
        for i in range(len(prf) - 1): F += [(i * sg + j, i * sg + (j + 1) % sg, (i + 1) * sg + (j + 1) % sg, (i + 1) * sg + j) for j in range(sg)]
        b.add(V, F, mi=2, tone=.6, M4=Matrix.Translation((xx, -.105, 2.690)) ); a = Vector((xx, -.118, 2.720)); e = Vector((12.50 + .05 * k, -13.28, 6.05 - .14 * k)); b.add(*rod([tuple(a.lerp(e, t) - Vector((0, 0, 4 * (.62 + .05 * k) * t * (1 - t)))) for t in np.linspace(0, 1, 40)], .0055, 6), mi=0); b.add(*rod(catmull([tuple(a), (xx - .03, -.10, 2.66), (2.50 + .01 * k, -.05, 2.66), (2.493 + .004 * k, -.030, 2.72), (2.492, -.024, 2.795)], 6), .005, 6), mi=0)
    # 西南檐角：接住 horizon 从 P1 电杆拉来的进户线（w6、w6b 的端点），再贴着檐下走到第一颗瓷珠
    _box(b, (.032, .005, .46), (-5.918, -.742, 2.640), 3, .001); _box(b, (.005, .032, .46), (-5.933, -.728, 2.640), 3, .001); _box(b, (.17, .028, .005), (-5.905, -.775, 2.765), 3, .001, (0, .1, 0)); _box(b, (.10, .03, .03), (-5.918, -.70, 2.47), 3, .002)
    for k, (xx, zz) in enumerate(((-5.95, 2.80), (-5.88, 2.78))):
        prf = [(.0005, -.040), (.012, -.040), (.017, -.032), (.017, -.024), (.010, -.014), (.010, .002), (.016, .010), (.015, .020), (.0005, .024)]; V = []; F = []; sg = 14
        for (pr, h) in prf: V += [(pr * math.cos(6.283 * j / sg), pr * math.sin(6.283 * j / sg), h) for j in range(sg)]
        for i in range(len(prf) - 1): F += [(i * sg + j, i * sg + (j + 1) % sg, (i + 1) * sg + (j + 1) % sg, (i + 1) * sg + j) for j in range(sg)]
        b.add(V, F, mi=2, tone=.5, M4=Matrix.Translation((xx, -.788, zz - .004))); b.add(*rod(catmull([(xx, -.80, zz), (xx + .012, -.785, zz - .02), (xx + .02, -.70, 2.60), (-5.86 + .03 * k, -.36, 2.575 - .02 * k), (-5.58, -.03, 2.585 - .03 * k), (-4.60, -.015, 2.535 - .036 * k), (-3.22, -.015, 2.560 - .036 * k)], 8), .0038, 6), mi=0)
    b.add(*rod(catmull([(-5.70, -.82, 2.76), (-5.685, -.80, 2.70), (-5.68, -.60, 2.55), (-5.40, -.04, 2.50), (-5.22, -.014, 2.30), (-5.20, -.012, 1.95), (-5.19, .02, 1.90)], 8), .0036, 6), mi=1, tone=.3)
    # 广电、宽带黑线：从东边沿檐下过来，多出来的一圈圈挂在钉子上，接一只小白盒
    x, z = 2.86, 1.62; P = [(6.05, -.03, 2.66)] + [(6 - i * .5 + r.uniform(-.05, .05), -.012, 2.60 + r.uniform(-.02, .02) - (.05 if i % 2 else 0)) for i in range(1, 6)] + [(3.27, -.012, 2.52), (3.06, -.012, 2.38), (2.93, -.012, 2.05), (x + .02, -.014, z + .20)]
    b.add(*rod(catmull(P, 6), .0034, 6), mi=0)
    for k in range(6): R = .085 + r.uniform(-.012, .012); cx, cz = x + r.uniform(-.008, .008), z - .085 + r.uniform(-.012, .012); ph = r.uniform(0, 6.28); b.add(*rod([(cx + R * .92 * math.cos(a + ph), -.012 - .0035 * k - .004 * math.sin(3 * a + ph), cz + R * 1.10 * math.sin(a + ph)) for a in np.linspace(0, 6.283, 40)], .0033, 6, cap=False), mi=0)
    _box(b, (.105, .032, .085), (x + .01, -.017, z + .235), 4, .006, (0, .03, 0)); b.add(*rod(catmull([(x + .02, -.02, z + .195), (x + .035, -.03, z + .12), (x + .015, -.026, z + .02)], 6), .0028, 6), mi=0); b.add(*rod([(x, .0, z), (x, -.045, z + .006)], .0022, 6), mi=3)
    b.obj('ho_wires', [blk, wh, pc, M('iron_rust'), own('pvc', lambda: m_tone('ho_pvc', (.56, .54, .47), (.50, .47, .40), .42, .5, 18., .45, (.20, .17, .12), dust=.4))], C, 50)

def hose(C): import_model('garden_hose_wall_mounted_01', (-3.10, -.012, 1.06), (0, .05, 0), 1., C)

# ------------------------------------------------------------------ 屋脊、烟囱、檐口（木料旧灰，椽头开裂）
def ridge(C, tm):
    rng = np.random.default_rng(8); zt = roof_z(RIDGE_Y); lime = own('lime_dark', lambda: mat_ridge('ho_lime_dark'))
    rz = lambda x: .020 * n1(x * .5, 2.) - .022 * math.exp(-((x + 1.1) / 1.6) ** 2) + .028 * max(0, abs(x) - 5.1) ** 1.6      # 中间塌一点，两头微微翘
    n = 240; prof = [(-.165, -.01), (-.150, .030), (-.118, .058), (-.100, .078), (-.095, .100), (.095, .100), (.100, .078), (.118, .058), (.150, .030), (.165, -.01)]; m = len(prof); V = []; F = []
    for i in range(n + 1):
        x = -6.15 + 12.3 * i / n
        for k, (a, b) in enumerate(prof): V.append((x, RIDGE_Y + a * (1 + .10 * n1(x * 3.1, k * .7, 1)) + .010 * n1(x * 7, k, 2), zt + .02 + b + rz(x) + .009 * n1(x * 5, k * 1.3, 5) + .005 * n1(x * 17, k * 2.3, 6)))
    for i in range(n):
        for k in range(m - 1): F.append((i * m + k, (i + 1) * m + k, (i + 1) * m + k + 1, i * m + k + 1))
    F += [tuple(range(m - 1, -1, -1)), tuple(n * m + k for k in range(m))]; o = mesh_obj('ho_ridge_lime', V, F, lime, C, True); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
    src = [tile_proto(f'ho_rt{k}', 1, seed=50 + k, chip=(0, 0, .28, 0)[k], mat=tm) for k in range(4)]; P, Ro, At = [], [], []; x = -6.10
    while x < 6.10:                    # 立瓦一片挨一片，从中间往两头斜
        s = 1 if x > .02 else -1; lean = .30 + .05 * n1(x * 1.7) + rng.normal(0, .022)
        if abs(x - .02) < .055: x += .012; continue
        miss = n1(x * .9, 7.) > .62; dz = rng.normal(0, .004) - (.03 if miss and rng.random() < .5 else 0); P.append((x, RIDGE_Y - .095 + rng.normal(0, .005), zt + .118 + .078 + rz(x) + dz)); Ro.append((0., math.pi / 2 - s * lean, rng.normal(0, .02))); At.append((np.clip(.30 + .35 * n1(x * .8, 3.) + rng.normal(0, .16), 0, 1), np.clip(.3 + .6 * n1(x * .7, 9.), 0, 1))); x += .0128 + abs(rng.normal(0, .0016)) + (.012 if rng.random() < .02 else 0)
    o = scatter('ho_ridge_tiles', src, np.array(P), C, np.array(Ro), None, seed=2); At = np.array(At); set_attr(o, 'tone', At[:, 0]); set_attr(o, 'moss', At[:, 1])
    box('ho_ridge_mid', (.085, .17, .16), (.02, RIDGE_Y, zt + .18), (0, .03, 0), lime, C, bev=.02, cuts=5, wobble=.016, seed=4)

def chimney(C):
    """灶间烟囱：细高的砖囱抹白灰，灰掉了露砖，口上一圈挑砖，顶上人字搭两片大瓦挡雨，熏得漆黑"""
    x, y = -5.0, 3.62; z0 = roof_z(y) - .10; lime = own('lime_soot', lambda: mat_soot('ho_lime_soot', z0 + .55, z0 + .98)); br = own('brick_soot', lambda: plain('ho_brick_soot', (.045, .040, .036), .95, spots=.5, scale=14., bump=.003, bump_scale=60.)); tm = own('tile', mat_tile)
    box('ho_chim', (.40, .34, 1.0), (x, y, z0 + .50), (.012, -.016, .03), lime, C, bev=.012, cuts=14, wobble=.016, seed=7)
    box('ho_chim_cap', (.47, .41, .055), (x - .012, y, z0 + .985), (.012, -.012, .02), lime, C, bev=.008, cuts=5, wobble=.008, seed=9); box('ho_chim_cap', (.43, .37, .05), (x - .014, y, z0 + 1.035), (.012, -.02, .045), br, C, bev=.008, cuts=5, wobble=.008, seed=10)
    for dx in (-.15, .15):
        for dy in (-.12, .12): box('ho_chim_leg', (.10, .085, .115), (x - .014 + dx, y + dy, z0 + 1.115), (0, 0, .04 * dx), br, C, bev=.006, cuts=2, wobble=.004, seed=int(dx * 50 + dy * 90))
    src = [tile_proto(f'ho_ct{k}', 1, w0=.24, w1=.22, L=.27, rise=.045, seed=90 + k, mat=tm) for k in range(2)]; P, Ro = [], []
    for s in (-1, 1):
        for k in range(3): P.append((x - .014 + (k - 1) * .165, y + s * .235, z0 + 1.170 + .004 * k)); Ro.append((.62, 0, 0 if s < 0 else math.pi))
    o = scatter('ho_chim_tiles', src, np.array(P), C, np.array(Ro), None, seed=1); set_attr(o, 'tone', [.05, .1, .0, .1, .05, .0]); set_attr(o, 'moss', [0.] * 6)

def mat_ridge(name):
    """屋脊的灰座：几十年雨水淋黑了，只剩几块还看得出白；缝里长苔"""
    t = NT(name); pos = t.coord('World'); n = t.noise(pos, 5., 7., .66); n2 = t.noise(pos, 34., 5., .62); v = t.noise(t.map(pos, (16., 16., 2.)), 1., 5., .6); col = t.mix(t.rng(n, .42, .66, 0., 1.), (.23, .22, .195), (.060, .060, .053)); col = t.mix(t.rng(v, .50, .70, 0., .75), col, (.030, .031, .026)); col = t.mix(t.rng(n2, .56, .70, 0., .55), col, (.30, .29, .26))
    m = t.rng(t.math('ADD', t.noise(pos, 2.1, 5., .6), t.math('MULTIPLY', n2, .3)), .68, .80, 0., .8); col = t.mix(m, col, (.055, .066, .018)); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.2, Normal=t.bump(n2, .005, .9, t.bump(n, .012, .7))); return t.mat

def mat_soot(name, z0, z1):
    t = NT(name); pos = t.coord('World'); n = t.noise(pos, 7., 7., .62); n2 = t.noise(pos, 38., 5., .6); col = t.mix(t.rng(n, .35, .7, 0., .8), (.47, .45, .40), (.20, .19, .165)); z = t.sep(pos)[2]
    f = t.rng(t.math('ADD', z, t.rng(n, .3, .7, -.22, .22)), z0, z1, 0., 1.); col = t.mix(f, col, (.030, .026, .022)); st = t.noise(t.map(pos, (13., 13., 1.2)), 1., 6., .65); col = t.mix(t.rng(st, .52, .70, 0., .7), col, t.mix(1., col, (.22, .20, .17), 'MULTIPLY'))
    bk = t.rng(t.math('ADD', n, t.math('MULTIPLY', n2, .3)), .82, .84, 0., 1.); col = t.mix(bk, col, (.115, .108, .098)); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.2, Normal=t.bump(n2, .004, .8, t.bump(bk, -.010, 1.))); return t.mat

def shifted(t, vec, rnd, k=(13.7, 7.3, 0.)):
    """同一张贴图铺在很多根长条上：每根按自己的随机数挪一段，免得锈斑、木纹一模一样"""
    a = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(vec, a.inputs[0]); t.l(t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', rnd, k[0]), Y=t.math('MULTIPLY', rnd, k[1]), Z=t.math('MULTIPLY', rnd, k[2])).outputs[0], a.inputs[1]); return a.outputs[0]

def m_oldwood(name, a, b, size=1.9, dark=.6):
    """檐口的老木料：日晒发灰，开裂，雨线以下发黑"""
    t = NT(name); uv = shifted(t, t.coord('UV'), tone(t)); pos = t.coord('World'); f = lambda s: mats._find('rough_wood', s); v = t.map(uv, (1.1, 1 / size, 1)); v2 = t.map(uv, (.83, .61 / size, 1), loc=(.37, .53, 0)); bw = lambda c: t.n('ShaderNodeRGBToBW', Color=c).outputs[0]; mk = t.rng(t.noise(pos, 1.7, 3., .5), .44, .56, 0., 1.); g = t.math('ADD', t.math('MULTIPLY', bw(t.tex(f('diff'), v, box=False)), t.math('SUBTRACT', 1., mk)), t.math('MULTIPLY', bw(t.tex(f('diff'), v2, box=False)), mk)); col = t.mix(tone(t), a, b); k = t.rng(g, .08, .34, .45, 1.35); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY'); n = t.noise(pos, 6., 6., .65); col = t.mix(t.rng(n, .40, .68, 0., dark), col, (.028, .024, .020))
    t.set(Base_Color=col, Roughness=.88, Specular_IOR_Level=.25, Normal=t.bump(t.tex(f('disp'), v, True, box=False), .004, 1.)); return t.mat
def m_endgrain():
    t = NT('ho_endgrain'); uv = t.sep(t.n('ShaderNodeVectorMath', {'operation': 'SUBTRACT'}).outputs[0]); vm = uv[0].node.inputs[0].links[0].from_node; t.l(t.coord('UV'), vm.inputs[0]); vm.inputs[1].default_value = (.5, .5, 0); pos = t.coord('World'); r = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', uv[0], uv[0]), t.math('MULTIPLY', uv[1], uv[1]))); n = t.noise(pos, 30., 5., .6); ring = t.math('SINE', t.math('ADD', t.math('MULTIPLY', r, 85.), t.math('MULTIPLY', n, 5.)))
    col = t.mix(tone(t), (.010, .0088, .0074), (.022, .019, .0155)); col = t.mix(t.rng(ring, -1., 1., 0., .4), col, (.045, .036, .027)); ck = t.noise(t.map(pos, (60., 60., 9.)), 1., 3., .6); col = t.mix(t.rng(ck, .60, .66, 0., .85), col, (.012, .010, .008)); col = t.mix(t.rng(n, .5, .7, 0., .5), col, (.020, .0185, .016)); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.15, Normal=t.bump(t.rng(ck, .58, .66, 1., 0.), .003, .8)); return t.mat

def eaves(C):
    r = random.Random(4); w1 = own('ow_a', lambda: m_oldwood('ho_ow_a', (.050, .042, .034), (.135, .117, .094))); eg = own('eg', m_endgrain); n_row = int(12.24 / ROW); x0 = -n_row * ROW / 2; b = Buf()
    for i in range(n_row + 1):          # 椽子：粗细、长短、歪斜都不一样，头上开裂
        x = x0 + i * ROW + r.uniform(-.014, .014)
        if abs(x) > 6.1: continue
        y0 = -.745 + r.uniform(-.015, .025) if r.random() < .36 else -.800 + r.uniform(-.034, .022); rad = r.uniform(.028, .038); fl = r.uniform(.80, 1.); ph = r.uniform(0, 3.14); sk = r.uniform(-.012, .012); P = [(x + sk * (y / .9) + .004 * n1(y * 3, i), y, roof_z(y) - .028 - rad / CT * fl) for y in np.linspace(y0, .16, 8)]
        V, F, UV = rod(P, [rad * (1 + .06 * n1(k * .8, i)) for k in range(8)], 12, prof=lambda th, ph=ph: 1 + .055 * math.sin(2 * th + ph) + .03 * math.sin(3 * th + ph * 2)); V = V.copy(); sl = r.uniform(-.25, .15); V[:12, 1] += (V[:12, 2] - P[0][2]) * sl; tn = r.random(); q = len(F); b.add(V, F[:q - 2], UV[:4 * (q - 2)], 0, tn); b.add(V[:12], [tuple(range(11, -1, -1))], UV[4 * (q - 2):4 * (q - 2) + 12], 1, np.clip(tn + r.uniform(-.3, .3), 0, 1))
    b.obj('ho_rafters', [w1, eg], C, 55)
    b = Buf(); y = -.835                                    # 望板：旧木板顺着檐口铺，长短拼的
    while y < .02:
        w = r.uniform(.10, .17); x = -6.12
        while x < 6.10: L = min(r.uniform(1.1, 2.6), 6.12 - x); V, F = cbox((L - .005, w - r.uniform(.003, .010), .013), .0015); m4 = T4((x + L / 2, y + w / 2, roof_z(y + w / 2) - .0215), (TH, 0, 0)); b.add(V, F, [(q[1], q[0]) for q in boxuv(V, F)], 0, r.random() * .6, m4); x += L
        y += w * CT
    b.obj('ho_eaveboards', w1, C, 40)
    b = Buf()
    for a, c, k in ((-6.13, -2.13, 0), (-2.27, 2.25, 1), (2.13, 6.13, 2)):      # 挑檐檩三段，搭在挑梁上
        zc = roof_z(-.52) - .028 - .070 - .074; P = [(x, -.52 + .010 * n1(x * .7, k), zc + (k % 2) * .004 + .008 * n1(x * .6, k + 5)) for x in np.linspace(a, c, 26)]; b.add(*rod(P, [.070 + .007 * n1(x * 1.1, k, 3) for x in np.linspace(a, c, 26)], 18, prof=lambda th: 1 + .03 * math.sin(2 * th + k)), mi=0, tone=r.uniform(.3, .7))
    b.obj('ho_purlins', w1, C, 55); zt_ = roof_z(-.52) - .028 - .070 - .148
    for x in (-5.92, -2.2, 2.2, 5.92):          # 挑梁（头上削成弧）和斜撑
        o = slab2d('ho_bracket', [(-.775, -.055), (-.735, -.100), (-.66, -.122), (-.52, -.130), (.10, -.138), (.10, .0), (-.77, .004), (-.785, -.02)], -.046, .046, .010, own('ow_b', lambda: m_objwood('ho_ow_b')), C, seed=int(x * 3), step=.03, jit=.003, chip=.008); place(o, (x + r.uniform(-.01, .01), 0, zt_), (0, r.uniform(-.006, .012), math.pi / 2 + r.uniform(-.015, .015)))
        o = box('ho_strut', (.058, .070, .58), (x + r.uniform(-.008, .008), -.225, zt_ - .285), (.82 + r.uniform(-.03, .03), r.uniform(-.02, .02), 0), own('ow_b', lambda: m_objwood('ho_ow_b')), C, bev=.008, cuts=6, wobble=.005, seed=int(x * 7))
    lm = own('lime_dark', lambda: mat_ridge('ho_lime_dark')); src = []                                # 瓦头里塞的白灰，一半掉了
    for k in range(4):
        b = Buf(); nu, nv = 12, 5; V = []
        for j in range(nv + 1):
            for i in range(nu + 1): a = math.pi * i / nu; q = j / nv; R = .074 * (1 + .10 * n1(i * .5, k * 3.)); V.append((math.cos(a) * R * (1 - q * .55), -.016 * math.sin(q * math.pi / 2) * (1 + .5 * n1(i * .6, j, k)), math.sin(a) * .036 * (1 - q * .55) * (1 + .15 * n1(i * .7, j * .8, k + 9))))
        b.add(V, [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]); o = b.obj(f'ho_plug{k}', lm, C, 70); src.append(o)
    P, Ro = [], []
    for i in range(n_row + 2):
        x = x0 + (i) * ROW
        if abs(x) > 6.12 or n1(x * .8, 4.4) + r.uniform(-.35, .35) < -.42: continue
        y = -.925 + r.uniform(-.006, .02); P.append((x, y, roof_z(y) + .060)); Ro.append((.0, r.uniform(-.08, .08), r.uniform(-.1, .1)))
    scatter('ho_plugs', src, np.array(P), C, np.array(Ro), None, seed=5)

def m_objwood(name):
    """没有 UV 的木构件：物体坐标，木纹沿长边"""
    t = NT(name); o = shifted(t, t.coord('Object'), t.objrand(), (3.7, 5.3, 7.9)); pos = t.coord('World'); f = lambda s: mats._find('rough_wood', s); v = t.map(o, (1.6, 1.6, 1.6), (0, 0, 0)); d = t.tex(f('diff'), t.map(o, (.95, .95, .95), (0, math.pi / 2, 0)), box=True); g = t.n('ShaderNodeRGBToBW', Color=d).outputs[0]; col = t.mix(t.objrand(), (.085, .071, .057), (.140, .120, .097)); k = t.rng(g, .08, .34, .45, 1.35); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY'); n = t.noise(pos, 6., 6., .65); col = t.mix(t.rng(n, .42, .70, 0., .6), col, (.028, .024, .020))
    t.set(Base_Color=col, Roughness=.9, Specular_IOR_Level=.25, Normal=t.bump(t.tex(f('disp'), t.map(o, (.95, .95, .95), (0, math.pi / 2, 0)), True), .006, 1.)); return t.mat

# ------------------------------------------------------------------ 阶沿：青石条包边、旧水泥面，一张高低起伏的网格；檐下明沟里的苔、落叶、积水
STEP_S = 1.07; STEP_P = [(-6.02, -2.), (-2., 0.), (0., 2.), (2., 6.02)]
def mat_step(i):
    if not os.path.exists(f'{T}step_{i}_col.jpg'): return M('concrete_out')
    t = NT(f'ho_step_{i}'); uv = t.coord('UV'); pos = t.coord('World'); col = t.tex(f'{T}step_{i}_col.jpg', uv, box=False, ext='EXTEND'); ro = t.tex(f'{T}step_{i}_rgh.jpg', uv, True, box=False, ext='EXTEND'); h = t.tex(f'{T}step_{i}_hgt.png', uv, True, box=False, ext='EXTEND')
    f = t.noise(pos, 260., 4., .62); col = t.mix(1., col, t.ramp(f, (.28, .84), (.72, 1.10)), 'MULTIPLY'); ro = t.math('ADD', ro, t.rng(t.noise(pos, 40., 5., .6), .3, .7, -.07, .07), True)
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.42, Normal=t.bump(f, .0005, .5, t.bump(h, .022, 1.))); return t.mat

def step(C):
    J = np.load(T + 'step.npz')['J'] if os.path.exists(T + 'step.npz') else np.arange(-6.02, 6.1, 1.2); r = np.random.default_rng(3); dz = r.uniform(-.0045, .0030, len(J)); tl = r.uniform(-.004, .004, len(J)); back = .585
    rad = .026; prof = [(s, -s, 0.) for s in np.r_[np.linspace(-.012, .54, 20), .560, .574, .582, .587, .593, .605, np.linspace(.63, .9 - rad, 10)]]
    for a in np.linspace(0, math.pi / 2, 7)[1:]: prof.append((.9 - rad + rad * a, -(.9 - rad + rad * math.sin(a)), -rad * (1 - math.cos(a))))
    s0 = prof[-1][0]; prof += [(s0 + d, -.9, -rad - d) for d in np.linspace(.018, .165, 7)]
    for i, (x0, x1) in enumerate(STEP_P):
        xs = set(np.round(np.linspace(x0, x1, int((x1 - x0) / .0165) + 1), 4))
        for j in J[1:-1]:
            if x0 + .02 < j < x1 - .02: xs = {x for x in xs if abs(x - j) > .012} | {round(j + d, 4) for d in (-.011, -.0045, 0, .0045, .011)}
        xs = np.array(sorted(xs)); V = []; UV = []; nx = len(xs); k = np.clip(np.searchsorted(J, xs) - 1, 0, len(J) - 2); jd = np.minimum(np.abs(xs - J[k]), np.abs(J[k + 1] - xs)); mid = (J[k] + J[k + 1]) / 2
        for (s, y, z) in prof:
            stone = s > back; w = np.exp(-(xs / .55) ** 2); zz = np.full(nx, .1200 + z); yy = np.full(nx, y)
            zz += np.array([.0035 * n1(x * 1.1, s * 2.) + .0016 * n1(x * 5, s * 6, 3) for x in xs])
            if stone: g = np.clip(1 - jd / .010, 0, 1); zz += dz[k] + tl[k] * (xs - mid) - .010 * g; yy += .007 * g + np.array([.0045 * n1(x * 2.3, 7.) + .0022 * n1(x * 11, s * 9, 5) for x in xs]) - .003 * (k % 3 - 1); zz -= .009 * w * min(1, (s - back) / .25); ch = np.array([max(0, n1(x * 7.5, 3.3) - .42) for x in xs]); e = math.exp(-((s - .895) / .03) ** 2); zz -= ch * .055 * e; yy += ch * .045 * e
            else: zz -= .004 * w; zz -= .006 * math.exp(-((s - back) / .008) ** 2)
            V += list(zip(xs, yy, zz)); UV.append(np.stack([(xs - x0) / (x1 - x0), np.full(nx, 1 - max(0, s) / STEP_S)], -1))
        UV = np.concatenate(UV); F = [(j * nx + a, (j + 1) * nx + a, (j + 1) * nx + a + 1, j * nx + a + 1) for j in range(len(prof) - 1) for a in range(nx - 1)]
        mesh_obj(f'ho_step{i}', V, F, mat_step(i), C, True, UV[np.array(F).ravel()])
    box('ho_step_end', (.01, .9, .16), (-6.02, -.45, .037), mat=M('concrete_out'), c=C, bev=0); box('ho_step_end', (.01, .9, .16), (6.02, -.45, .037), mat=M('concrete_out'), c=C, bev=0); gutter(C); debris(C)

def dry_leaf(name, seed, L=.09, W=.055, mat=None):
    """一片干卷的落叶"""
    r = random.Random(seed); nx, ny = 6, 8; V = []; cu, tw, cl = r.uniform(.5, 2.2), r.uniform(-1., 1.), r.uniform(.3, 1.4)
    for j in range(ny + 1):
        v = j / ny; w = W * .5 * math.sin(math.pi * min(1, v * 1.02 + .02) ** .85) ** .8 * (1 + .10 * n1(v * 7, seed))
        for i in range(nx + 1): u = i / nx * 2 - 1; V.append((u * w * math.cos(cl * abs(u) * .8), (v - .5) * L, abs(u) ** 1.6 * w * math.sin(cl) * .8 + math.sin(v * cu) * .016 + u * tw * .010 * v + .003 * n1(u * 3, v * 5, seed)))
    F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]; b = Buf(); b.add(V, F, [(k % 7 / 6, 0) for f in F for k in f]); b.add(*rod([(0, -L * .5, .001), (.002, -L * .62, .004), (.006, -L * .74, .002)], [.0011, .0009, .0007], 4)); o = b.obj(name, mat, None, 80); return o

def m_leaf(name='ho_dryleaf', stops=((0., (.055, .032, .016)), (.35, (.14, .070, .026)), (.6, (.26, .12, .030)), (.8, (.32, .20, .055)), (1., (.16, .15, .045)))):
    t = NT(name); r = t.n('ShaderNodeAttribute', {'attribute_type': 'INSTANCER', 'attribute_name': 'tone'}).outputs['Fac']; pos = t.coord('World'); n = t.noise(pos, 60., 5., .6); col = t.ramp(r, *stops); col = t.mix(t.rng(n, .45, .7, 0., .75), col, (.045, .028, .016)); t.set(Base_Color=col, Roughness=.7, Specular_IOR_Level=.35, Normal=t.bump(n, .001, .6)); return t.translucent(col, .25).mat

def leaves_on(C, name, pts, rots, scl, tones, seed=0, bamboo=False):
    """柿叶（宽、橙褐）或枯竹叶（细长、草黄）"""
    lm = own('bamleaf', lambda: m_leaf('ho_bamleaf', ((0., (.115, .085, .045)), (.4, (.26, .20, .105)), (.75, (.36, .30, .17)), (1., (.20, .19, .07))))) if bamboo else own('dryleaf', m_leaf); sz = ((.115, .0135), (.092, .0115), (.130, .0150), (.075, .0100)) if bamboo else ((.108, .064), (.084, .053), (.124, .072), (.096, .048), (.070, .046)); src = [dry_leaf(f'{name}_l{k}', seed * 10 + k, *sz[k], mat=lm) for k in range(len(sz))]; o = scatter(name, src, np.array(pts), C, np.array(rots), np.array(scl), seed=seed); set_attr(o, 'tone', tones); return o

def gutter(C):
    r = random.Random(41); P, Ro, Sc, To = [], [], [], []
    for k in range(150):                 # 沟里的落叶：聚成几堆，阶沿上零星几片
        x = r.choice((-4.6, -3.4, -1.9, -1.2, 1.5, 2.6, 4.4, 5.3)) + r.gauss(0, .38); y = -1.05 + r.gauss(0, .045)
        if abs(x) > 6.2 or abs(y + 1.05) > .10: continue
        P.append((x, y, -.036 + r.uniform(0, .018))); Ro.append((r.gauss(0, .35), r.gauss(0, .35), r.uniform(0, 6.28))); Sc.append(r.uniform(.6, 1.05)); To.append(r.random())
    for (x, y) in ((-1.62, -.12), (-2.95, -.10), (-3.3, -.62), (1.18, -.70), (1.95, -.68), (3.45, -.48), (-.92, -.14), (4.7, -.55), (-5.0, -.2), (2.62, -.80), (.98, -.10), (-4.2, -.16), (-4.05, -.12), (3.62, -.09), (1.62, -.09), (.52, -.70)): P.append((x, y, .128 + r.uniform(0, .004))); Ro.append((r.gauss(0, .12), r.gauss(0, .12), r.uniform(0, 6.28))); Sc.append(r.uniform(.6, .95)); To.append(r.random())
    leaves_on(C, 'ho_gutterleaves', P, Ro, Sc, To, 3); P, Ro, Sc, To = [], [], [], []
    for k in range(120):                 # 枯竹叶：沟里多，阶沿上几根
        x = r.uniform(-6., 6.) if k % 3 else r.choice((-4.1, -2.2, 1.9, 3.3)) + r.gauss(0, .3); y = -1.05 + r.gauss(0, .05) if k < 96 else -r.uniform(.03, .86)
        if abs(x) > 6.1 or (k < 96 and abs(y + 1.05) > .10) or (k >= 96 and abs(x) < .8): continue
        P.append((x, y, -.035 + r.uniform(0, .02) if k < 96 else .1225)); Ro.append((r.gauss(0, .25), r.gauss(0, .3), r.uniform(0, 6.28))); Sc.append(r.uniform(.6, 1.1)); To.append(r.random())
    leaves_on(C, 'ho_gutterbam', P, Ro, Sc, To, 4, True)
    P, Ro, Sc = [], [], []; nm = 0                      # 沟边、石缝、墙根的苔：Poly Haven moss_01 的小苔簇
    import_model('moss_01', (0, 0, -50), c=C); col = bpy.data.collections['PH_moss_01']
    for e in [o for o in C.objects if o.instance_collection == col]: bpy.data.objects.remove(e)
    src = []
    for o in [o for o in col.objects if o.type == 'MESH' and 'LOD0' in o.name][:10]:
        me = o.data.copy(); me.transform(o.matrix_world); c = np.array([v.co for v in me.vertices]); me.transform(Matrix.Translation((-c[:, 0].mean(), -c[:, 1].mean(), -c[:, 2].min()))); q = bpy.data.objects.new('ho_mosssrc', me); src.append(q)
    for o in list(col.objects): bpy.data.objects.remove(o)
    rr = np.random.default_rng(8)
    def clump(x, y, z, rx, ry, n):
        for _ in range(n): a, b_ = rr.normal(0, rx), rr.normal(0, ry); P.append((x + a, y + b_, z)); Ro.append((rr.normal(0, .3), rr.normal(0, .3), rr.uniform(0, 6.28))); Sc.append(rr.uniform(.45, 1.0) * math.exp(-.5 * ((a / rx) ** 2 + (b_ / ry) ** 2) * .5))
    for k in range(46): x = rr.uniform(-6., 6.); s = rr.choice((-1, 1)); clump(x, -1.05 + s * .092, -.050 + .004, rr.uniform(.03, .16), .012, int(rr.integers(18, 70)))
    for k in range(64): x = rr.uniform(-6., 6.); t_ = rr.uniform(.1, .95); clump(x, -.94 + .034 * t_, -.050 + .047 * t_, rr.uniform(.03, .14), .004, int(rr.integers(14, 46)))
    for k in range(22): x = rr.choice((-1, 1)) * rr.uniform(1.0, 6.0); clump(x, -.012, .118, rr.uniform(.02, .10), .006, int(rr.integers(8, 30)))
    P = np.array(P); P[:, 1] = np.where(P[:, 2] > 0, np.minimum(P[:, 1], -.006), np.clip(P[:, 1], -1.155, -.903)); scatter('ho_moss', src, P, C, np.array(Ro), np.array(Sc), seed=9)
    wt = own('water', m_water); V = []; F = []; UV = []; nx = 160
    for i in range(nx + 1): x = -2.6 + 4.6 * i / nx; V += [(x, -1.157, -.0385), (x, -.943, -.0385)]
    mesh_obj('ho_water', V, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(nx)], wt, C)

def debris(C):
    """阶沿上扫不干净的碎屑：小石子、草梗、碎叶、灰皮，靠墙根和石缝多"""
    rng = np.random.default_rng(77); mt = own('grit', lambda: m_inst('ho_grit', ((0., (.045, .036, .026)), (.35, (.13, .105, .075)), (.6, (.24, .20, .145)), (.8, (.42, .39, .33)), (1., (.17, .085, .035))))); src = []
    for k in range(5):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.)
        for v in bm.verts: v.co = Vector((v.co.x * (1, 1.6, .9, 3.8, 1.5)[k], v.co.y * (.8, 1., 1.3, .35, 1.1)[k], v.co.z * (.7, .5, .8, .3, .10)[k])) * (1 + .35 * n1(v.co.x * 2 + k * 5, v.co.y * 2, v.co.z * 2))
        src.append(from_bm(f'ho_gritsrc{k}', bm, mt, None, True))
    P, Ro, Sc = [], [], []
    for k in range(1500):
        q = rng.random(); x = rng.uniform(-6, 6) if q < .6 else rng.normal(0, 1.8); s = abs(rng.normal(0, .045)) + .008 if q < .45 else (.585 + rng.normal(0, .012) if q < .62 else rng.uniform(.02, .88))
        if abs(x) < .75 and s < .1: continue
        P.append((x, -s, .1205)); Ro.append((rng.normal(0, .3), rng.normal(0, .3), rng.uniform(0, 6.28))); Sc.append(rng.choice((.0011, .0016, .0024, .0034), p=(.45, .33, .17, .05)) * rng.uniform(.7, 1.3))
    o = scatter('ho_debris', src, np.array(P), C, np.array(Ro), np.array(Sc), seed=4); set_attr(o, 'tone', rng.random(len(P)))

def m_inst(name, stops):
    t = NT(name); r = t.n('ShaderNodeAttribute', {'attribute_type': 'INSTANCER', 'attribute_name': 'tone'}).outputs['Fac']; t.set(Base_Color=t.ramp(r, *stops), Roughness=.9, Specular_IOR_Level=.25); return t.mat

def m_water():
    """明沟里浅浅一层脏水：边缘收干，露出底泥"""
    t = NT('ho_water'); pos = t.coord('World'); n = t.noise(pos, 3.2, 5., .6); x = t.sep(pos)[0]; e = t.math('MULTIPLY', t.rng(x, -2.5, -2.0, 0., 1.), t.rng(x, 1.3, 1.9, 1., 0.)); a = t.rng(t.math('ADD', t.math('MULTIPLY', n, e), t.math('MULTIPLY', e, .12)), .50, .56, 0., .86)
    t.set(Base_Color=(.030, .028, .018, 1), Roughness=.04, Specular_IOR_Level=.5, Alpha=a, Normal=t.bump(t.noise(pos, 16., 2., .5), .0006, .4)); return t.mat

def roof_litter(C):
    """瓦沟里的枯草、苔、落叶"""
    rng = np.random.default_rng(12); n_row = int(12.24 / ROW); x0 = -n_row * ROW / 2; P, Ro, Sc, To = [], [], [], []
    def on(x, s, h): y = EAVE_Y + s * CT; return (x, y - h * ST, roof_z(y) + h * CT)
    for bam_, n in ((False, 130), (True, 210)):       # 柿叶靠东头（树在那边）多一点，竹叶到处都有；大多卡在瓦沟里，少数挂在瓦背上
        P, Ro, Sc, To = [], [], [], []
        for k in range(n):
            i = rng.integers(0, n_row) if bam_ or rng.random() < .5 else int(np.clip(rng.normal(n_row * .68, n_row * .16), 0, n_row - 1)); s = rng.beta(1.0, 2.0) * 4.5; top = rng.random() < (.30 if not bam_ else .18); x = x0 + (i + (0. if top else .5)) * ROW + rng.normal(0, .018)
            if abs(x) < 6.: P.append(on(x, s, .108 if top else .056)); Ro.append((TH + rng.normal(0, .22), rng.normal(0, .30), rng.uniform(0, 6.28) if not bam_ or rng.random() < .4 else rng.normal(1.57, .5))); Sc.append(rng.uniform(.65, 1.1)); To.append(rng.random())
        leaves_on(C, 'ho_roofbam' if bam_ else 'ho_roofleaves', P, Ro, Sc, To, 6 if bam_ else 5, bam_)
    g = own('drygrass', lambda: m_plant('ho_drygrass', (.30, .235, .095), (.20, .19, .055), .3, .7, (.12, .08, .035))); r = random.Random(5); src = []
    for k in range(4):
        b = Buf()
        for q in range(26): blade(b, (r.gauss(0, .012), r.gauss(0, .012), 0), r.uniform(0, 6.283), r.uniform(.05, .17) * (1.25 if k == 3 else 1), .0032, r.uniform(.7, 1.5), r.uniform(.2, 1.9), 0, r.random(), 5, .2)
        src.append(b.obj(f'ho_tuftsrc{k}', g, None, 80))
    P, Ro, Sc = [], [], []
    for k in range(64):
        i = rng.integers(0, n_row); s = float(rng.choice((rng.uniform(.0, .5), rng.uniform(.3, 4.4), rng.uniform(3.9, 4.55)))); x = x0 + (i + .5) * ROW + rng.normal(0, .018)
        if abs(x) < 6.: P.append(on(x, s, .036)); Ro.append((rng.normal(-.15, .2), rng.normal(0, .2), rng.uniform(0, 6.28))); Sc.append(rng.uniform(.5, 1.15))
    scatter('ho_rooftufts', src, np.array(P), C, np.array(Ro), np.array(Sc), seed=6)

# ------------------------------------------------------------------ 檐口挂的、墙上的、墙根的零碎（全部自己建）
def m_tone(name, a, b, rough=.5, spec=.5, nscale=30., dirt=.35, dirtc=(.06, .05, .04), bump=0., bscale=80., metal=0., coat=0., dust=0., sss=0.):
    """通用小物材质：每件按 tone 在 a、b 之间取色，再叠脏斑和粗糙度起伏"""
    t = NT(name); pos = t.coord('World'); n = t.noise(pos, nscale, 5., .6); col = t.mix(tone(t), a, b); col = t.mix(t.rng(n, .42, .72, 0., dirt), col, dirtc); col = t.mix(1., col, t.ramp(t.noise(pos, nscale * 3.1, 3., .5), (.3, .88), (.7, 1.06)), 'MULTIPLY')
    ro = t.rng(n, .3, .7, max(.05, rough - .12), min(1, rough + .15))
    if dust: col, ro = mats._dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=spec, Metallic=metal)
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.2)
    if bump: t.set(Normal=t.bump(t.noise(pos, bscale, 4., .6), bump, .8))
    return t.mat

def chili_strings(C):
    r = random.Random(31); red = own('chili', lambda: m_tone('ho_chili', (.095, .0045, .0035), (.205, .011, .0055), .36, .6, 60., .35, (.045, .006, .004), .0012, 160.)); stem = own('stemdry', lambda: m_tone('ho_stem', (.16, .14, .045), (.28, .20, .08), .8)); rope = M('rope')
    b = Buf()
    for x, y, zt, L, n in ((-2.075, -.495, 2.45, .46, 84), (1.545, -.495, 2.44, .58, 118)):
        sway = r.uniform(-.02, .02); b.add(*rod([(x + sway * t * t + .004 * n1(t * 7, x), y + .01 * t * t, zt + .10 - (L + .10) * t) for t in np.linspace(0, 1, 14)], .0022, 5), mi=2)
        for k in range(n):
            t = (k + r.random()) / n; z = zt - .015 - L * t; a = r.uniform(0, 6.283); dn = r.uniform(1.0, 3.2) if t < .93 else r.uniform(2.5, 6.); d = Vector((math.cos(a), math.sin(a), -dn)).normalized(); l = r.uniform(.055, .088); rad = r.uniform(.0050, .0074); q = Vector((x + sway * t * t, y + .01 * t * t, z)) + Vector((math.cos(a), math.sin(a), 0)) * .003; side = d.cross(Vector((0, 0, 1))).normalized(); cv = r.uniform(-.25, .35); up = side.cross(d); P = []; R_ = []
            for s in (0, .1, .28, .5, .72, .88, 1.): P.append(q + d * (.012 + l * s) + (up * cv + side * r.uniform(-.03, .03)) * l * s * s); R_.append(rad * (.55, .95, 1., .9, .66, .36, .06)[len(P) - 1] * r.uniform(.88, 1.08))
            ph = r.uniform(0, 6.28); b.add(*rod([tuple(p) for p in P], R_, 7, prof=lambda th, ph=ph: 1 + .16 * math.sin(2 * th + ph)), mi=0, tone=r.random()); b.add(*rod([tuple(q - d * .004), tuple(q + d * .006), tuple(q + d * .014)], [.0012, .0015, .0030], 5), mi=1, tone=r.random())
    b.obj('ho_chili', [red, stem, rope], C, 60)

def m_corn():
    """玉米：一粒一粒的。每行错位、行数 12/14/16 不等，每粒颜色不同，缺几粒露出玉米芯，粒缝发黑"""
    t = NT('ho_corn'); uv = t.sep(t.coord('UV')); tn = tone(t); M_ = t.math; pos = t.coord('World')
    def wn(x, y, z): v = t.n('ShaderNodeCombineXYZ', X=x, Y=y, Z=z).outputs[0]; return t.n('ShaderNodeTexWhiteNoise', {'noise_dimensions': '3D'}, Vector=v).outputs['Value']
    R = M_('ADD', 12., M_('MULTIPLY', M_('FLOOR', M_('MULTIPLY', tn, 2.99)), 2.)); wob = M_('MULTIPLY', M_('SUBTRACT', t.noise(pos, 26., 2., .5), .5), .035); ru = M_('MULTIPLY', M_('ADD', uv[0], wob), R); i = M_('FLOOR', ru); fu = M_('FRACT', ru); tz = M_('MULTIPLY', tn, 57.); ir = M_('MODULO', M_('ADD', i, 64.), R)
    rv = M_('ADD', M_('DIVIDE', uv[1], .0084), M_('MULTIPLY', wn(ir, tz, 3.), .9)); rv = M_('ADD', rv, M_('MULTIPLY', M_('SUBTRACT', t.noise(pos, 60., 1., .5), .5), .9)); j = M_('FLOOR', rv); fv = M_('FRACT', rv); r1, r2 = wn(ir, j, tz), wn(j, ir, M_('ADD', tz, 9.))
    pw = lambda f, k: M_('SUBTRACT', 1., M_('POWER', M_('ABSOLUTE', M_('SUBTRACT', M_('MULTIPLY', f, 2.), 1.)), k)); h = M_('MULTIPLY', pw(fu, 3.), pw(fv, 2.6)); miss = t.rng(r2, .945, .950, 0., 1.); h2 = M_('MULTIPLY', h, t.rng(miss, 0., 1., 1., .05)); h2 = M_('MULTIPLY', h2, t.rng(r1, 0., 1., .75, 1.))
    col = t.ramp(r1, (0., (.30, .085, .010)), (.30, (.38, .140, .016)), (.62, (.46, .205, .028)), (.84, (.50, .300, .075)), (.94, (.20, .030, .012)), (1., (.44, .34, .17))); col = t.mix(t.rng(t.noise(pos, 9., 4., .6), .35, .70, 0., .55), col, t.mix(1., col, (.62, .45, .34), 'MULTIPLY')); col = t.mix(miss, col, (.27, .17, .085)); col = t.mix(t.rng(h, .10, .62, .92, 0.), col, (.060, .020, .006))
    t.set(Base_Color=col, Roughness=t.rng(r1, 0., 1., .32, .55), Specular_IOR_Level=.5, Normal=t.bump(h2, .0045, 1.)); return t.mat

def m_husk():
    """干苞叶：顺长的筋、边上发褐撕裂"""
    t = NT('ho_huskf'); uv = t.coord('UV'); pos = t.coord('World'); u = t.sep(uv)[0]; f = t.noise(t.map(uv, (26., 9., 1.)), 1., 5., .65); n = t.noise(pos, 24., 5., .6); col = t.mix(tone(t), (.27, .205, .115), (.42, .345, .215)); col = t.mix(1., col, t.ramp(f, (.28, .55), (.70, 1.12)), 'MULTIPLY'); e = t.math('ABSOLUTE', t.math('SUBTRACT', t.math('MULTIPLY', u, 2.), 1.)); col = t.mix(t.math('MULTIPLY', t.rng(e, .6, 1., 0., .7), t.rng(n, .3, .6, .3, 1.)), col, (.13, .080, .038)); col = t.mix(t.rng(n, .54, .74, 0., .6), col, (.10, .065, .035))
    t.set(Base_Color=col, Roughness=.85, Specular_IOR_Level=.25, Normal=t.bump(f, .0014, .8)); return t.translucent(col, .18).mat

def _strip(b, o, d, side, L, w, r, mi, flare=.4, seg=8, sag=.5):
    """一条干苞叶：先顺着 d 走，再打卷、下垂，边缘撕得不齐"""
    p = Vector(o); d = Vector(d).normalized(); s = Vector(side).normalized(); nrm = d.cross(s); V = []; UV = []; F = []; tw = r.uniform(-1.4, 1.4); cu = r.uniform(-.9, .9); ph = r.uniform(0, 9); split = r.random() < .4
    for j in range(seg + 1):
        q = j / seg; ww = w * (.55 + .8 * q if q < .5 else max(.05, 1.35 * (1 - q) + .10)) * (1 + .35 * n1(q * 6, ph)); st = s * math.cos(tw * q) + nrm * math.sin(tw * q); c = p + nrm * .006 * math.sin(q * 5 + ph)
        for k in (-1, -.35, .35, 1): g = (.0045 * (1 if k > 0 else -1) * max(0, q - .55) * 2.5) if split else 0; V.append(tuple(c + st * (ww * .5 * k + g) + nrm.cross(st) * 0 + d.cross(st) * ww * .22 * (abs(k) ** 1.5) * math.cos(ph + q * 3)))
        d = (d + nrm * cu * flare / seg + Vector((0, 0, -1)) * sag * q / seg * 2.2).normalized(); nrm = d.cross(s); p = p + d * L / seg
    for j in range(seg):
        for k in range(3):
            if split and k == 1 and j >= seg * .55: continue
            F.append((4 * j + k, 4 * j + k + 1, 4 * j + k + 5, 4 * j + k + 4)); UV += [(k / 3, j / seg * L * 9), ((k + 1) / 3, j / seg * L * 9), ((k + 1) / 3, (j + 1) / seg * L * 9), (k / 3, (j + 1) / seg * L * 9)]
    b.add(V, F, UV, mi, r.random())

def corn_bunches(C):
    """苞叶翻上去编成辫，玉米挂在辫子上；掰走了一半，长短不齐，剩下的苞叶干枯撕裂"""
    r = random.Random(77); corn = own('corn', m_corn); husk = own('huskf', m_husk); b = Buf()
    for x, y, zt, tiers in ((-1.985, -.55, 2.45, 5), (-1.835, -.50, 2.46, 3)):
        L = .10 * tiers + .04
        for k in range(3): b.add(*rod([(x + .013 * math.sin(s * L / .030 + k * 2.094) + .012 * n1(s * 3, x), y + .009 * math.cos(2 * (s * L / .030 + k * 2.094)), zt + .11 - (L + .10) * s) for s in np.linspace(0, 1, 60)], [.0105 * (1.05 - .35 * s) * (1 + .18 * n1(s * 22, k)) for s in np.linspace(0, 1, 60)], 7, prof=lambda th: 1 + .16 * math.sin(3 * th)), mi=1, tone=r.random())
        for k in range(16 * tiers): s = r.random(); a = r.uniform(0, 6.283); o = Vector((x + .010 * math.cos(a), y + .010 * math.sin(a), zt + .09 - (L + .08) * s)); d = Vector((math.cos(a), math.sin(a), r.uniform(-1.4, .6))); _strip(b, o, d, (-math.sin(a), math.cos(a), 0), r.uniform(.05, .15), r.uniform(.008, .020), r, 1, r.uniform(.4, 1.6))
        for q in range(tiers):
            m = 5 if q else 4
            for k in range(m):
                if r.random() < (.16 + .17 * q if tiers == 5 else .55): continue        # 掰走吃掉的
                a = (k + .5 * (q % 2)) / m * 6.283 + r.uniform(-.25, .25); z = zt - .03 - .092 * q + r.uniform(-.014, .014); lean = r.uniform(.20, .50) + .05 * (tiers - q); d = Vector((math.cos(a) * lean, math.sin(a) * lean, -1)).normalized(); o = Vector((x + math.cos(a) * .014, y + math.sin(a) * .014, z)); L_ = r.uniform(.120, .200); rad = r.uniform(.0215, .0275); P = []; R_ = []; bow = r.uniform(-.010, .010); sd = d.cross(Vector((0, 0, 1))).normalized(); ph = r.uniform(0, 6.28)
                for s in np.linspace(0, 1, 16): P.append(o + d * (.040 + L_ * s) + sd * bow * math.sin(math.pi * s)); R_.append(rad * min(1, .66 + 2.6 * s) * (1 - max(0, s - .66) ** 1.6 * 3.6) * (1 + .035 * n1(s * 7, ph)))
                b.add(*rod([tuple(p) for p in P], np.clip(R_, .0045, 1), 22, prof=lambda th, ph=ph: 1 + .030 * math.sin(3 * th + ph)), mi=0, tone=r.random())
                e0 = d.orthogonal().normalized()
                for h in range(9): a2 = 6.283 * h / 9 + r.uniform(-.3, .3); e = Matrix.Rotation(a2, 3, d) @ e0; up = (-d + e * r.uniform(.15, .75)).normalized() if h < 6 else (d * .8 + e * .35).normalized(); _strip(b, o + d * .046 + e * rad * .82, up, d.cross(e), r.uniform(.06, .15), r.uniform(.012, .026), r, 1, r.uniform(.3, 1.3), 8, r.uniform(.2, .8))
    b.obj('ho_corn', [corn, husk], C, 60)

def m_garlic():
    """蒜皮：象牙白底，顺着瓣有紫褐条纹，皮半脱的地方露出发紫的瓣，根盘发黄"""
    t = NT('ho_garlic'); uv = t.coord('UV'); pos = t.coord('World'); u = t.sep(uv); st = t.noise(t.map(uv, (34., 1.6, 1.)), 1., 5., .62); n = t.noise(pos, 48., 5., .62); n2 = t.noise(pos, 16., 4., .6); col = t.mix(tone(t), (.50, .455, .37), (.43, .36, .30)); col = t.mix(t.rng(st, .46, .66, 0., .85), col, (.235, .135, .150)); pe = t.rng(t.math('ADD', n2, t.math('MULTIPLY', st, .25)), .72, .74, 0., 1.); col = t.mix(pe, col, (.33, .19, .185)); col = t.mix(t.rng(n, .50, .74, 0., .65), col, (.17, .115, .075)); col = t.mix(t.rng(u[1], .90, .97, 0., .9), col, (.20, .145, .085))
    t.set(Base_Color=col, Roughness=t.rng(pe, 0., 1., .62, .34), Specular_IOR_Level=.4, Normal=t.bump(st, .0009, .7, t.bump(pe, -.0016, .9))); return t.translucent(col, .08).mat

def garlic(C):
    """蒜辫：干梗三股编，蒜头鼓着瓣、大小不一、半脱皮，根须朝外；下半截摘走几头，露出辫子"""
    r = random.Random(52); skin = own('garlicm', m_garlic); stem = own('huskf', m_husk); root = own('stemg', lambda: m_tone('ho_stemg', (.20, .145, .080), (.30, .235, .135), .85, .3, 30., .3)); b = Buf()
    prof = [(.16, .0), (.20, .008), (.34, .018), (.62, .027), (.90, .042), (1.0, .060), (.97, .076), (.82, .090), (.56, .099), (.36, .101), (.30, .097), (.10, .095)]
    for x, y, zt, n in ((1.615, -.560, 2.45, 34), (1.700, -.505, 2.44, 11)):
        L = .0165 * n
        for k in range(3): b.add(*rod([(x + .0135 * math.sin(s * (L + .12) / .030 + k * 2.094) + .010 * n1(s * 2.5, x), y + .009 * math.cos(2 * (s * (L + .12) / .030 + k * 2.094)), zt + .13 - (L + .15) * s) for s in np.linspace(0, 1, 84)], [.0082 * (1 + .22 * n1(s * 26, k)) * (1.1 - .4 * s) for s in np.linspace(0, 1, 84)], 7, prof=lambda th: 1 + .18 * math.sin(2 * th)), mi=1, tone=r.random())
        for k in range(26): s = r.random(); a = r.uniform(0, 6.283); _strip(b, (x + .008 * math.cos(a), y + .008 * math.sin(a), zt + .12 - (L + .14) * s), (math.cos(a), math.sin(a), r.uniform(-1.5, .7)), (-math.sin(a), math.cos(a), 0), r.uniform(.03, .10), r.uniform(.003, .008), r, 1, r.uniform(.5, 1.8), 6)
        for k in range(n):
            if k > n * .55 and r.random() < .42: continue
            z = zt - .01 - .0165 * k + r.uniform(-.006, .006); a = (k % 3) * 2.094 + r.uniform(-.75, .75) - 1.57; d = Vector((math.cos(a), math.sin(a) * .9, r.uniform(-.85, .05))).normalized(); big = r.choice((.70, .85, 1., 1., 1.15, 1.30)); rad = .0245 * big * r.uniform(.94, 1.06); lob = r.choice((8, 9, 10, 11)); ph = r.uniform(0, 6); am = r.uniform(.10, .19); sq = r.uniform(.84, 1.); M4 = aim(Vector((x, y, z)) + d * .004, d, ph) @ Matrix.Diagonal((1., sq, r.uniform(.72, .92), 1.)); V = []; F = []; UV = []; sg = 44; lb = [r.uniform(.70, 1.25) for _ in range(lob)]
            for (pp, h) in prof:
                for j in range(sg): th = 6.283 * j / sg; q = th * lob / 6.283; f_ = abs(math.sin(math.pi * q)); w_ = max(0, min(1, (pp - .28) / .5)); k2 = 1 - am * w_ * (1 - f_ ** .55) + .06 * w_ * (lb[int(q) % lob] - 1); V.append((pp * rad * k2 * math.cos(th), pp * rad * k2 * math.sin(th), h * rad / .062 * (1 + .05 * n1(math.cos(th) * 2, math.sin(th) * 2, k))))
            for i in range(len(prof) - 1):
                for j in range(sg): q = (j + 1) % sg; F.append((i * sg + j, i * sg + q, (i + 1) * sg + q, (i + 1) * sg + j)); v0, v1 = i / (len(prof) - 1), (i + 1) / (len(prof) - 1); UV += [(j / sg, v0), ((j + 1) / sg, v0), ((j + 1) / sg, v1), (j / sg, v1)]
            b.add(V, F, UV, 0, r.random(), M4); R3 = M4.to_3x3()
            for h in range(13): a3 = r.uniform(0, 6.283); q0 = Vector((math.cos(a3) * .22 * rad, math.sin(a3) * .22 * rad, 1.58 * rad)); e = Vector((math.cos(a3) * .9, math.sin(a3) * .9, .7)); l_ = r.uniform(.005, .015); b.add(*rod([tuple(M4 @ q0), tuple(M4 @ q0 + R3 @ e * l_ * .6), tuple(M4 @ q0 + R3 @ (e + Vector((r.uniform(-.8, .8), r.uniform(-.8, .8), -.3))) * l_)], [.0009, .0007, .0003], 4, cap=False), mi=2, tone=r.random())
            if r.random() < .55:          # 翘起来的一片皮
                a3 = r.uniform(0, 6.283); q0 = M4 @ Vector((math.cos(a3) * rad * .98, math.sin(a3) * rad * .98 * sq, rad * .95)); e = (R3 @ Vector((math.cos(a3), math.sin(a3), r.uniform(-.6, .6)))).normalized(); _strip(b, q0, e, R3 @ Vector((-math.sin(a3), math.cos(a3), 0)), r.uniform(.012, .026), r.uniform(.010, .018), r, 1, 1.6, 4, .4)
    b.obj('ho_garlic', [skin, stem, root], C, 50)

def hooks(C):
    ir = M('iron_rust'); b = Buf()
    for x, y in ((-2.62, -.55), (-2.075, -.495), (-1.98, -.55), (-1.835, -.50), (1.545, -.495), (1.615, -.560), (1.700, -.505), (.42, -.53)): z = 2.545; b.add(*rod([(x, -.52 + .0, z - .08 + .03), (x, y - .02, z - .05), (x, y - .025, z - .085), (x, y - .01, z - .105), (x, y + .012, z - .085)], .0022, 6))
    b.obj('ho_hooks', ir, C)

# ------------------------------------------------------------------ 墙根：竹椅、凳子、扫帚、拖把、盆栽、雨靴、拖鞋
def m_bamboo(name, a, b, rough=.45):
    t = NT(name); r = tone(t); uv = shifted(t, t.coord('UV'), r); pos = t.coord('World'); n = t.noise(pos, 9., 6., .62); fib = t.noise(t.map(uv, (30., 4., 1.)), 1., 5., .65); col = t.mix(r, a, b); col = t.mix(1., col, t.ramp(fib, (.28, .62), (.68, 1.12)), 'MULTIPLY'); col = t.mix(t.rng(n, .48, .72, 0., .6), col, (.075, .055, .035))
    pt = t.n('ShaderNodeNewGeometry').outputs['Pointiness']; col = t.mix(t.rng(pt, .52, .60, 0., .30), col, (.215, .138, .066)); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, rough - .1, rough + .2), Specular_IOR_Level=.5, Normal=t.bump(fib, .0007, .6)); return t.mat
def bam(b, p, q, r0, node=.17, seed=0, mi=0, bow=.004, tn=None, seg=10):
    """一段竹竿：节处鼓、两头略粗细不一、不直"""
    rr = random.Random(seed); p, q = Vector(p), Vector(q); L = (q - p).length; d = (q - p) / L; e = d.orthogonal().normalized(); s = [0.]; x = rr.uniform(.03, node); 
    while x < L - .012: s += [x - .007, x - .002, x + .002, x + .008]; x += node * rr.uniform(.8, 1.2)
    s.append(L); s = sorted(set(max(0, min(L, k)) for k in s)); P = [tuple(p + d * k + e * bow * math.sin(math.pi * k / L)) for k in s]; R = [r0 * (1.09 if (i - 1) % 4 in (1, 2) and 0 < i < len(s) - 1 else 1.) for i in range(len(s))]
    b.add(*rod(P, R, seg), mi=mi, tone=rr.random() if tn is None else tn)

def bamboo_chair(C, loc=(-2.27, -.525, .118), rz=.20):
    m = own('bam_old', lambda: m_bamboo('ho_bam_old', (.092, .050, .021), (.160, .092, .040), .34)); b = Buf(); r = random.Random(14); W = .205; hs = .335
    for s in (-1, 1): bam(b, (s * W, -.180, 0), (s * W * .97, -.172, hs), .0155, seed=3 + s, bow=.003); bam(b, (s * W * 1.02, .185, 0), (s * W * .96, .165, hs), .0155, seed=8 + s, bow=-.003); bam(b, (s * W * .96, .165, hs), (s * W * .90, .235, .74), .0145, seed=18 + s, bow=.006); bam(b, (s * W, -.186, hs), (s * W * .97, .180, hs), .0135, seed=28 + s); bam(b, (s * W, -.17, .125), (s * W, .17, .13), .010, seed=38 + s); bam(b, (s * W, -.17, .21), (s * W, .17, .20), .010, seed=48 + s)
    for k, (y, z, rr) in enumerate(((-.186, hs - .002, .0145), (.178, hs, .0135), (-.182, .11, .0105), (.186, .115, .0105))): bam(b, (-W - .018, y, z), (W + .018, y, z), rr, seed=60 + k)
    bam(b, (-W * .93, .238, .725), (W * .93, .238, .728), .0135, seed=71); bam(b, (-W * .95, .186, .455), (W * .95, .186, .452), .0095, seed=72)
    for k in range(7): x = -W * .78 + k * W * 1.56 / 6 + r.uniform(-.004, .004); _box(b, (.017, .005, .285), (x, .211, .590), 0, .0012, (-.185, 0, r.uniform(-.02, .02)), r.random())
    for k in range(14): y = -.165 + k * .0245; _box(b, (2 * W + .012 * r.random(), .0205, .005), (r.uniform(-.004, .004), y, hs + .0145 + r.uniform(-.0012, .0012)), 0, .0014, (r.uniform(-.04, .04), 0, r.uniform(-.012, .012)), r.random())
    for (x, y, z) in ((-W, -.172, hs - .012), (W, -.172, hs - .012), (-W * .96, .165, hs - .01), (W * .96, .165, hs - .01)): b.add(*rod([(x + .0185 * math.cos(a), y + .0185 * math.sin(a), z - .010 + .0028 * a / 6.283) for a in np.linspace(0, 6 * 6.283, 60)], .0016, 4), mi=1, tone=.4)
    o = b.obj('ho_bamboo_chair', [m, M('iron_rust')], C, 35); return place(o, loc, (0, .012, rz))

def plastic_stool(C, loc, rz, col=((.060, .098, .135), (.060, .098, .135)), key='stool_blue'):
    m = own(key, lambda: m_tone('ho_' + key, *col, .5, .45, 16., .5, (.13, .11, .08), dust=.5, bump=.0004)); b = Buf(); H = .43; n = 40; sup = lambda a, r: (r * math.copysign(abs(math.cos(a)) ** .42, math.cos(a)), r * math.copysign(abs(math.sin(a)) ** .42, math.sin(a))); V = []; F = []
    prof = [(.030, H - .010), (.030, H - .003), (.085, H - .0015), (.118, H - .001), (.128, H - .004), (.132, H - .012), (.137, H - .048), (.134, H - .048), (.127, H - .012), (.030, H - .010)]
    for (R, z) in prof: V += [(*sup(6.283 * k / n + .3927 * 0, R), z) for k in range(n)]
    for i in range(len(prof) - 1): F += [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for k in range(n)]
    b.add(V, F)
    for sx in (-1, 1):
        for sy in (-1, 1):
            t0, t1 = .128, .158; w0, w1 = .072, .040; th = .0032
            for ax in (0, 1):
                V = []
                for (z, t, w) in ((H - .03, t0 + .004, w0), (.24, (t0 + t1) / 2 + .002, (w0 + w1) / 2), (0., t1, w1)):
                    for (dd, inw) in ((0, 0), (w, 0), (w, th), (0, th)): p = [sx * (t - dd), sy * (t - inw)] if ax == 0 else [sx * (t - inw), sy * (t - dd)]; V.append((p[0], p[1], z))
                F = [(i * 4 + k, i * 4 + (k + 1) % 4, i * 4 + 4 + (k + 1) % 4, i * 4 + 4 + k) for i in (0, 1) for k in range(4)] + [(11, 10, 9, 8)]; b.add(V, F, tone=.5)
    for s in (-1, 1): _box(b, (.27, .004, .020), (0, s * .146, .155)); _box(b, (.004, .27, .020), (s * .146, 0, .155))
    o = b.obj('ho_stool', m, C, 32); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); return place(o, loc, (0, 0, rz))

def broom(C, foot=(1.300, -.395, .118), top=(2.245, -.035, .845)):
    """高粱穗扎的扫帚：扇形，用久了往一边歪，尖上脏"""
    st = own('broomst', lambda: m_tone('ho_broomst', (.165, .092, .042), (.27, .170, .078), .9, .25, 40., .5, (.08, .055, .035))); bd = own('broombd', lambda: m_tone('ho_broombd', (.30, .035, .035), (.05, .13, .10), .6, .4, 60., .4)); wd = own('bam_old', lambda: m_bamboo('ho_bam_old', (.092, .050, .021), (.160, .092, .040), .34)); b = Buf(); r = random.Random(8); f, t = Vector(foot), Vector(top); d = (t - f).normalized(); sd = d.cross(Vector((0, 1, 0))).normalized(); fr = sd.cross(d)
    neck = f + d * .40; bam(b, tuple(neck - d * .10), tuple(t), .0125, node=.21, seed=5, mi=2, bow=.008)
    for k in range(300):
        u = r.uniform(-1, 1); v = r.uniform(-1, 1); a = neck + d * r.uniform(-.02, .05) + sd * u * .022 + fr * v * .014; L = r.uniform(.33, .435) * (1 - .10 * abs(u)); e = a - d * L + sd * (u * .150 + .022 + r.uniform(-.012, .012)) + fr * (v * .022 + r.uniform(-.006, .006)); m1 = a.lerp(e, .5) + sd * u * .018; e.z = max(foot[2] + .002, e.z); e2 = e + sd * r.uniform(.0, .03) + fr * r.uniform(-.012, .012); e2.z = foot[2] + r.uniform(.001, .004); P = [tuple(a), tuple(m1), tuple(e)] + ([tuple(e2)] if e.z < foot[2] + .02 else []); b.add(*rod(P, [.0016, .0013, .0008, .0005][:len(P)], 4, cap=False), mi=0, tone=r.random())
    for z0, R, c in ((.03, .021, .1), (.00, .024, .9), (-.035, .030, .1), (-.075, .042, .9)): 
        for q in range(4): c0 = neck + d * (z0 + q * .0032); b.add(*rod([tuple(c0 + sd * R * 1.05 * math.cos(a) + fr * R * .72 * math.sin(a)) for a in np.linspace(0, 6.283, 22)], .0018, 5, cap=False), mi=1, tone=c)
    b.obj('ho_broom', [st, bd, wd], C, 60)

def mop(C, foot=(-1.250, -.300, .118), top=(-1.600, -.075, 1.30)):
    """布条拖把倒过来靠墙晾着"""
    cl = own('mopcl', lambda: m_tone('ho_mopcl', (.24, .225, .19), (.115, .118, .125), .95, .2, 26., .55, (.085, .075, .06), .0012, 160.)); wd = M('wood_grey'); b = Buf(); r = random.Random(12); f, t = Vector(foot), Vector(top); d = (t - f).normalized(); P = [f.lerp(t, k / 8) + Vector((.004 * n1(k * .7), 0, 0)) for k in range(9)]; b.add(*rod([tuple(p) for p in P], .0125, 10), mi=1); b.add(*rod([tuple(t - d * .02), tuple(t + d * .035)], [.019, .017], 12), mi=2)
    for k in range(64):
        a = r.uniform(0, 6.283); o = Vector((math.cos(a), math.sin(a) * .8, 0)); L = r.uniform(.20, .30); w = r.uniform(.010, .017); s0 = t + d * r.uniform(.0, .03); P = []; R0 = r.uniform(.020, .052)
        for j in range(9):
            q = j / 8; out = R0 * (1 - math.exp(-q * 5)) + .012 * q * n1(k * 1.7, q * 2.); p = s0 + Vector((0, 0, .030 * math.sin(min(1, q * 4) * math.pi) - L * max(0, q - .08) ** 1.02)) + o * out; p.y = min(p.y, -.008 - .004 * r.random()); P.append(p)
        V = []; tw = r.uniform(-.8, .8)
        for j, p in enumerate(P): sdv = Vector((-o.y, o.x, 0)); sdv = (sdv * math.cos(tw * j / 8) + o * math.sin(tw * j / 8)) * w * .5; V += [tuple(p - sdv), tuple(p + o * .0022), tuple(p + sdv)]
        b.add(V, [(3 * j + q, 3 * j + q + 1, 3 * j + q + 4, 3 * j + q + 3) for j in range(8) for q in (0, 1)], mi=0, tone=r.random())
    b.obj('ho_mop', [cl, wd, M('iron_rust')], C, 60)

def m_plant(name, a, b, trans=.35, rough=.45, spots=(.20, .15, .04)):
    t = NT(name); pos = t.coord('World'); n = t.noise(pos, 28., 5., .6); col = t.mix(tone(t), a, b); col = t.mix(t.rng(n, .58, .74, 0., .7), col, spots); col = t.mix(1., col, t.ramp(t.noise(pos, 90., 3., .5), (.3, .82), (.7, 1.08)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=.45); return t.translucent(t.hsv(col, .49, 1.15, 1.7), trans).mat
def blade(b, o, az, L, w, up, droop, mi=0, tn=.5, seg=7, fold=.35, twist=0.):
    """一片长条叶：从 o 出，先往上再垂"""
    d = Vector((math.cos(az), math.sin(az), 0)); s = Vector((-d.y, d.x, 0)); V = []; p = Vector(o); e = up
    for j in range(seg + 1):
        q = j / seg; ww = w * (.55 + 1.2 * q) if q < .35 else w * max(.03, (1 - (q - .35) / .65) ** .8) * .97; st = s * math.cos(twist * q) + Vector((0, 0, 1)) * math.sin(twist * q); V += [tuple(p - st * ww / 2 + Vector((0, 0, 1)) * ww * fold * .5), tuple(p), tuple(p + st * ww / 2 + Vector((0, 0, 1)) * ww * fold * .5)]; e -= droop / seg; p = p + (d * math.cos(e) + Vector((0, 0, 1)) * math.sin(e)) * L / seg
    b.add(V, [(3 * j + k, 3 * j + k + 1, 3 * j + k + 4, 3 * j + k + 3) for j in range(seg) for k in (0, 1)], mi=mi, tone=tn)

def soil_disc(b, r0, z, mi, seed): 
    V = [(0, 0, z)]; n = 22
    for j in (1, 2, 3, 4): V += [(r0 * j / 4 * math.cos(6.283 * i / n), r0 * j / 4 * math.sin(6.283 * i / n), z + .010 * n1(j * 1.1, i * .8, seed) - (.006 if j == 4 else 0)) for i in range(n)]
    b.add(V, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [(1 + j * n + i, 1 + j * n + n + i, 1 + j * n + n + (i + 1) % n, 1 + j * n + (i + 1) % n) for j in range(3) for i in range(n)], mi=mi)

def pots(C):
    r = random.Random(66); soil = own('potsoil', lambda: pbr('ho_potsoil', 'farm_soil', .8, tint=(.40, .41, .42), sat=.62, rough=(.8, 1.), bump=.008, coord='World', var=0)); gal = own('pl_aloe', lambda: m_plant('ho_pl_aloe', (.058, .100, .040), (.100, .140, .055), .12, .38)); gsc = own('pl_scal', lambda: m_plant('ho_pl_scal', (.036, .090, .024), (.090, .150, .036), .25, .4, (.36, .30, .10))); gbu = own('pl_bush', lambda: m_plant('ho_pl_bush', (.034, .078, .020), (.085, .135, .030), .35, .5, (.26, .17, .04))); dry = own('husk', lambda: m_tone('ho_husk', (.50, .41, .25), (.62, .55, .38), .8, .3, 22., .3, (.22, .17, .10), .0008, 120.)); fl = own('pl_flower', lambda: m_plant('ho_pl_flower', (.33, .018, .028), (.42, .045, .06), .3, .5, (.25, .03, .03)))
    zf = .118
    for (x, y, s, rz) in ((3.03, -.235, .98, .4), (2.215, -.215, .80, 2.1)): import_model('planter_pot_clay', (x, y, zf), (.01 * r.uniform(-1, 1), .02 * r.uniform(-1, 1), rz), s, C)
    b = Buf()                                              # 芦荟，边上生了几棵小的
    soil_disc(b, .118, .185, 1, 1)
    for (ox, oy, sc, n) in ((0, 0, 1., 15), (.06, -.05, .45, 7), (-.07, -.03, .38, 6)):
        for k in range(n):
            az = k * 2.4 + r.uniform(-.2, .2); L = r.uniform(.17, .30) * sc * (1 if k > 4 else .8); w = .032 * sc; up = 1.35 - .055 * (n - k) - r.uniform(0, .25); d = Vector((math.cos(az), math.sin(az), 0)); s_ = Vector((-d.y, d.x, 0)); V = []; p = Vector((ox, oy, .185)); e = up; m_ = 8; cu = r.uniform(-.5, .5)
            for j in range(m_ + 1):
                q = j / m_; ww = w * max(.02, (1 - q) ** .75) * (.8 + .5 * min(1, q * 4)); th = ww * .42; n_ = -d * math.sin(e) + Vector((0, 0, 1)) * math.cos(e); V += [tuple(p + s_ * ww * .5 * a + n_ * (th * c)) for (a, c) in ((-1, .35), (-.5, -.05), (0, -.12), (.5, -.05), (1, .35), (.55, -.55), (0, -.8), (-.55, -.55))]; p = p + (d * math.cos(e) + Vector((0, 0, 1)) * math.sin(e)) * L / m_; e += cu / m_
            b.add(V, [(8 * j + i, 8 * j + (i + 1) % 8, 8 * j + 8 + (i + 1) % 8, 8 * j + 8 + i) for j in range(m_) for i in range(8)], mi=0, tone=r.random())
    place(b.obj('ho_aloe', [gal, soil], C, 70), (3.03, -.235, zf))
    b = Buf(); soil_disc(b, .098, .148, 1, 2)                     # 一盆天竺葵样子的小灌丛，开着几朵红花
    for k in range(17):
        az = r.uniform(0, 6.283); L = r.uniform(.10, .25); up = r.uniform(.75, 1.45); P = [Vector((r.uniform(-.03, .03), r.uniform(-.03, .03), .145))]; e = up
        for j in range(5): P.append(P[-1] + (Vector((math.cos(az), math.sin(az), 0)) * math.cos(e) + Vector((0, 0, 1)) * math.sin(e)) * L / 5); e += r.uniform(-.12, .16)
        b.add(*rod([tuple(p) for p in P], np.linspace(.0030, .0016, 6), 5), mi=2, tone=.2)
        for j in range(1, 6):
            for q in range(3 if j > 2 else 1):
                a2 = r.uniform(0, 6.283); c = P[j] + Vector((math.cos(a2), math.sin(a2), .55)) * r.uniform(.015, .040); R = r.uniform(.014, .029); nr = (Vector((math.cos(a2) * .5, math.sin(a2) * .5, 1)) + Vector((r.uniform(-.4, .4), r.uniform(-.4, .4), 0))).normalized(); u = nr.orthogonal().normalized(); v = nr.cross(u); m_ = 9; b.add([tuple(c)] + [tuple(c + (u * math.cos(6.283 * i / m_ + .3) + v * math.sin(6.283 * i / m_ + .3)) * R * (.55 if i == 0 else r.uniform(.88, 1.08)) + nr * R * (.22 + .10 * math.sin(i * 2.))) for i in range(m_)], [(0, 1 + i, 1 + (i + 1) % m_) for i in range(m_)], mi=0, tone=r.random())
        if k % 4 == 0:
            c = P[-1] + Vector((0, 0, .05)); b.add(*rod([tuple(P[-1]), tuple(c)], .0014, 4), mi=2, tone=.4)
            for q in range(12): dv = Vector((r.gauss(0, 1), r.gauss(0, 1), r.gauss(.4, .8))).normalized(); p = c + dv * .014; u = dv.orthogonal().normalized(); v = dv.cross(u); b.add([tuple(p)] + [tuple(p + (u * math.cos(1.2566 * i) + v * math.sin(1.2566 * i)) * .009 + dv * .003) for i in range(5)], [(0, 1 + i, 1 + (i + 1) % 5) for i in range(5)], mi=3, tone=r.random())
    place(b.obj('ho_bush', [gbu, soil, own('pl_stem', lambda: m_plant('ho_pl_stem', (.10, .10, .04), (.09, .13, .04), .05)), fl], C, 70), (2.215, -.215, zf))
    en = own('basin', lambda: m_tone('ho_basin', (.42, .405, .355), (.40, .385, .335), .3, .5, 15., .6, (.11, .062, .034), coat=.2, dust=.3)); rb = own('basin_rim', lambda: m_tone('ho_basin_rim', (.03, .055, .13), (.03, .05, .12), .35, .5, 40., .7, (.10, .05, .03)))
    bx, by = 2.50, -.475                                       # 掉瓷的旧脸盆，种着葱
    lathe('ho_basin', [(.0, .004), (.105, .004), (.115, .010), (.165, .098), (.180, .104), (.182, .101), (.168, .092), (.118, .008), (.108, .0), (.0, .0)], 56, en, C, wobble=.010, seed=4, loc=(bx, by, zf), rot=(.012, -.018, 0)); lathe('ho_basin_rim', [(.166, .1005), (.179, .1062), (.1838, .1035), (.183, .0995)], 56, rb, C, wobble=.010, seed=4, loc=(bx, by, zf), rot=(.012, -.018, 0))
    b = Buf(); soil_disc(b, .155, .082, 1, 3)
    for k in range(23):
        cx, cy = (r.gauss(0, .055), r.gauss(0, .055)); 
        for q in range(r.choice((2, 3, 3, 4))):
            az = r.uniform(0, 6.283); L = r.uniform(.14, .30); e = r.uniform(1.15, 1.52); P = [Vector((cx, cy, .078))]; bend = r.choice((0, 0, 0, 1)) * r.uniform(.5, 1.); m_ = 7
            for j in range(m_): e -= (r.uniform(.02, .14) + (bend * 1.3 if j == 4 else 0)); P.append(P[-1] + (Vector((math.cos(az), math.sin(az), 0)) * math.cos(e) + Vector((0, 0, 1)) * math.sin(e)) * L / m_)
            b.add(*rod([tuple(p) for p in P], [.0034, .0036, .0036, .0034, .0030, .0024, .0015, .0005], 6), mi=0 if r.random() < .93 else 2, tone=r.random())
    place(b.obj('ho_scallion', [gsc, soil, dry], C, 70), (bx, by, zf))
    foam = own('foam', lambda: m_tone('ho_foam', (.43, .41, .355), (.43, .41, .355), .85, .3, 10., .65, (.17, .14, .095), .0012, 190., dust=.35)); b = Buf(); L_, W_, H_, th = .47, .29, .235, .024     # 泡沫箱种蒜苗
    for (sz, lc) in (((L_, th, H_), (0, -W_ / 2 + th / 2, H_ / 2)), ((L_, th, H_), (0, W_ / 2 - th / 2, H_ / 2)), ((th, W_, H_), (-L_ / 2 + th / 2, 0, H_ / 2)), ((th, W_, H_), (L_ / 2 - th / 2, 0, H_ / 2)), ((L_, W_, th), (0, 0, th / 2))): _box(b, sz, lc, 0, .005)
    V = []; nx, ny = 14, 9
    for j in range(ny + 1): V += [((i / nx - .5) * (L_ - 2 * th), (j / ny - .5) * (W_ - 2 * th), H_ - .045 + .014 * n1(i * .6, j * .6, 9)) for i in range(nx + 1)]
    b.add(V, [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)], mi=1)
    for i in range(6):
        for j in range(3):
            if r.random() < .13: continue
            cx, cy = (i - 2.5) * .068 + r.uniform(-.012, .012), (j - 1) * .075 + r.uniform(-.01, .01); b.add(*rod([(cx, cy, H_ - .055), (cx + r.uniform(-.004, .004), cy, H_ + .025)], [.0045, .0036], 6), mi=2, tone=.9)
            for q in range(r.choice((3, 4, 5))): blade(b, (cx, cy, H_ + .02 - .012 * (q % 2)), q * math.pi + r.uniform(-.5, .5) + i, r.uniform(.13, .27), .0125, r.uniform(1.15, 1.5), r.uniform(.5, 1.9), 2 if r.random() < .9 else 3, r.random())
    o = b.obj('ho_foambox', [foam, soil, gsc, dry], C, 50); place(o, (2.645, -.190, zf), (0, 0, -.06))

def boots(C):
    import_model('rubber_boots', (0, 0, -50), c=C); src = bpy.data.collections['PH_rubber_boots']; ob = {o.name: o for o in src.objects if o.type == 'MESH'}
    for e in [o for o in C.objects if o.instance_collection == src]: bpy.data.objects.remove(e)
    L = [o for n, o in ob.items() if 'dirt' in n]
    for i, (s, (x, y, rz, rx)) in enumerate(zip(L, ((1.455, -.160, .26, 0.), (1.592, -.150, -.20, .02)))):
        me = s.data; cx = sum(v.co.x for v in me.vertices) / len(me.vertices)
        if i == 1:           # 穿软了的那只：筒身起褶，筒口往一边塌
            up = [v.co.y for v in me.vertices if v.co.z > .25]; cy = sum(up) / len(up)
            for v in me.vertices:
                t = max(0., min(1., (v.co.z - .185) / .188)); s_ = t * t * (3 - 2 * t); a, c, z = v.co.x - cx, v.co.y - cy, v.co.z; cr = .0075 * math.exp(-((z - .232) / .013) ** 2) - .0060 * math.exp(-((z - .268) / .012) ** 2)
                v.co.x = cx + a * (1 - .40 * s_) * (1 - cr / .05) + .052 * s_; v.co.y = cy + c * (1 + .10 * s_) - .012 * s_ if z > .12 else v.co.y; v.co.z = z - s_ * (.034 + .55 * a + .10 * c)
        o = bpy.data.objects.new('ho_boot', me); link(o, C); o.matrix_world = Matrix.Translation((x, y, .118 + (.052 if rx > 1 else 0))) @ (Matrix.Rotation(rz, 4, 'Z') @ Matrix.Rotation(rx, 4, 'Y') if rx > 1 else Euler((rx, 0, rz)).to_matrix().to_4x4()) @ Matrix.Translation((-cx, 0, 0))
    for s in list(src.objects):
        d = s.data; bpy.data.objects.remove(s)
        if d and d.users == 0: bpy.data.meshes.remove(d)

def shoe(b, M4, L=.245, W=.088, mi=(0, 1), slip=False, tn=.5):
    """布鞋（slip=True 是塑料拖鞋）：鞋底 + 鞋面放样"""
    n = 44
    def out(a, k=1.): y = math.cos(a); x = math.sin(a); w = W / 2 * (1 - .16 * math.exp(-((y + .15) / .35) ** 2)) * (1.0 if y > 0 else .86) * k; return (x * abs(1 - .12 * (y > 0) * (x > 0) * y) * w + .006 * max(0, y), (y * .5 + .5) * L)
    c = L / 2; zs = lambda y: .010 * max(0, (y / L - .72) / .28) ** 2 + .004 * max(0, .15 - y / L)
    V = []; hh = .022 if slip else .013
    for (k, z) in ((.95, .0), (1.0, .003), (1.0, hh - .003), (.965, hh)): V += [(x_ * k, (y_ - c) * k + c, z + zs(y_)) for (x_, y_) in (out(6.283 * i / n) for i in range(n))]
    F = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)] + [tuple(range(3 * n, 4 * n)), tuple(range(n - 1, -1, -1))]; b.add(V, F, mi=mi[1], tone=tn, M4=M4)
    if slip:
        V = []; m_, q_ = 14, 5
        for j in range(q_ + 1):
            y = L * (.52 + .28 * j / q_)
            for i in range(m_ + 1): t = math.pi * i / m_; wx = abs(out(math.acos(max(-1, min(1, 2 * y / L - 1))))[0]) * 1.02; V.append((-math.cos(t) * wx, y + .010 * math.sin(t), hh * .4 + zs(y) + math.sin(t) ** .8 * (.052 - .018 * j / q_)))
        b.add(V, [(j * (m_ + 1) + i, j * (m_ + 1) + i + 1, (j + 1) * (m_ + 1) + i + 1, (j + 1) * (m_ + 1) + i) for j in range(q_) for i in range(m_)], mi=mi[0], tone=tn, M4=M4); return
    V = []; m_ = 7
    for j in range(m_ + 1):
        t = j / m_
        for i in range(n):
            a = 6.283 * i / n; x0, y0 = out(a, 1.); fr = max(0, math.cos(a)); px, py = x0 * .60, L * .36 + (y0 - c) * .60; zt_ = .052 - .012 * fr ** 2 - .008 * abs(math.sin(a)); e = t ** 1.25; bl = math.sin(math.pi * t) * .006 * (1 - fr); V.append((x0 + (px - x0) * e + (bl if x0 > 0 else -bl), y0 + (py - y0) * e, hh * .8 + zs(y0) + (zt_ - hh * .8) * math.sin(t * math.pi / 2) ** (.75 + .3 * fr)))
    b.add(V, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m_) for i in range(n)], mi=mi[0], tone=tn, M4=M4)

def footwear(C):
    b = Buf(); 
    for (x, y, z, rz, rx) in ((3.70, -.030, 1.052, 2.95, 0.), (3.815, -.026, 1.052, 3.25, 0.)): shoe(b, T4((x, y + .02, z), (rx, 0, rz)) @ Matrix.Translation((0, -.122, 0)))
    o = b.obj('ho_clothshoes', [own('shoecloth', lambda: m_tone('ho_shoecloth', (.020, .020, .023), (.025, .024, .026), .95, .15, 40., .35, (.10, .085, .065), .0006, 300., dust=.35)), own('shoesole', lambda: m_tone('ho_shoesole', (.50, .47, .40), (.46, .43, .36), .85, .3, 40., .5, (.16, .13, .09)))], C, 45); solidify(o, .0022, -1.)

def tray(C, x=-2.72, z=.425, R=.30):
    """挂在墙上的竹匾：人字纹真编，篾条一根根压着"""
    m = own('mie', lambda: m_bamboo('ho_mie', (.115, .070, .032), (.185, .117, .055), .6)); b = Buf(); p = .0098; n = int(R / p); r = random.Random(3); dep = lambda x_, z_: -.012 - .030 * (1 - min(1, (x_ * x_ + z_ * z_) / (R * R)))
    for ax in (0, 1):
        for i in range(-n + 1, n):
            c = i * p; h = math.sqrt(max(0, R * R - c * c)); k = int(h / p); V = []; tn = r.random()
            for j in range(-k, k + 1):
                a = j * p; ov = ((i + j) % 4 < 2) if ax == 0 else ((i + j) % 4 >= 2); off = .0011 if ov else -.0011
                for s in (-1, 1): X, Z = (a, c + s * p * .46) if ax == 0 else (c + s * p * .46, a); V.append((X, dep(X, Z) - off, Z))
            if len(V) >= 4: b.add(V, [(2 * q, 2 * q + 2, 2 * q + 3, 2 * q + 1) for q in range(len(V) // 2 - 1)], [(0, q * p) if e == 0 else (.2, q * p) for q in range(len(V) // 2 - 1) for e in (0, 0, 1, 1)], tone=tn)
    for (rr, y, w) in ((R + .003, -.006, .0062), (R + .003, -.020, .0058), (R - .006, -.030, .0045)): b.add(*rod([(rr * math.cos(a) * (1 + .006 * n1(a * 2)), y, rr * math.sin(a)) for a in np.linspace(0, 6.283, 72)], w, 8, cap=False), tone=r.random())
    for k in range(30): a = 6.283 * k / 30 + r.uniform(-.03, .03); c = Vector(((R + .001) * math.cos(a), -.016, (R + .001) * math.sin(a))); u = Vector((math.cos(a), 0, math.sin(a))); b.add(*rod([tuple(c + u * .0125 * math.cos(q) + Vector((0, 1, 0)) * .018 * math.sin(q)) for q in np.linspace(0, 6.283, 14)], .0021, 5, cap=False), tone=r.random())
    o = b.obj('ho_tray', m, C, 50); place(o, (x, -.115, z), (-.27, .3, .04))

def corner_stuff(C):
    """西头墙角：一摞换下来的旧瓦、几块砖；东头：装空瓶子的编织袋"""
    r = random.Random(19); tm = own('tile', mat_tile); src = [tile_proto(f'ho_st{k}', 1, seed=80 + k, chip=(0, .25, 0)[k], mat=tm) for k in range(3)]; P, Ro, At = [], [], []
    for row, (x0, y0, n) in enumerate(((-5.72, -.13, 27), (-5.70, -.33, 19))):
        for k in range(n): P.append((x0 + k * .0165 + r.uniform(-.001, .001), y0 + r.uniform(-.006, .006), .118 + .092)); Ro.append((0, math.pi / 2 - .26 + r.uniform(-.03, .03), r.uniform(-.03, .03))); At.append((r.uniform(.2, .8), r.uniform(.1, .6)))
    o = scatter('ho_tilestack', src, np.array(P), C, np.array(Ro), None, seed=6); At = np.array(At); set_attr(o, 'tone', At[:, 0]); set_attr(o, 'moss', At[:, 1])
    bag = own('bagm', m_bag); b = Buf(); nu, nv = 48, 26; V = []; x0, y0 = 5.42, -.30
    for j in range(nv + 1):
        v = j / nv; R = (.205 * min(1, (v / .10) ** .5) * (1 - .10 * v) if v < .80 else .235 * .92 * max(.10, 1 - ((v - .80) / .20) ** .8 * 1.05) + (.055 if v > .97 else 0)); 
        for i in range(nu): a = 6.283 * i / nu; k = 1 + .20 * n1(math.cos(a) * 2.4, math.sin(a) * 2.4, v * 4.5) + .17 * n1(math.cos(a) * 5, math.sin(a) * 5, v * 8) + .05 * n1(math.cos(a) * 13, math.sin(a) * 13, v * 20) + (.05 * math.sin(a * 11 + v * 4) if v > .74 else 0); V.append((math.cos(a) * R * k * 1.08, math.sin(a) * R * k * .82, .44 * v + .030 * n1(math.cos(a) * 2, math.sin(a) * 2, 9 + v) * v))
    b.add(V, [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i) for j in range(nv) for i in range(nu)], [(u, w) for j in range(nv) for i in range(nu) for (u, w) in ((i / nu, j / nv), ((i + 1) / nu, j / nv), ((i + 1) / nu, (j + 1) / nv), (i / nu, (j + 1) / nv))]); b.add(*rod([(math.cos(a) * .040, math.sin(a) * .034, .416 + .004 * a / 6.28) for a in np.linspace(0, 12.566, 50)], .004, 5), mi=1, tone=.2); place(b.obj('ho_bag', [bag, own('broombd', lambda: m_tone('ho_broombd', (.30, .035, .035), (.05, .13, .10), .6, .4, 60., .4))], C, 70), (x0, y0, .118), (.05, .03, .4))

def m_bag():
    t = NT('ho_bag'); uv = t.sep(t.coord('UV')); pos = t.coord('World'); n = t.noise(pos, 6., 6., .62); wv = t.math('MULTIPLY', t.math('ABSOLUTE', t.math('SINE', t.math('MULTIPLY', uv[0], 900.))), t.math('ABSOLUTE', t.math('SINE', t.math('MULTIPLY', uv[1], 520.)))); s = t.math('FRACT', t.math('MULTIPLY', uv[0], 5.)); st = t.math('MULTIPLY', t.rng(s, .40, .405, 0., 1.), t.rng(s, .52, .525, 1., 0.)); col = t.mix(st, (.265, .245, .20), (.050, .078, .120)); col = t.mix(t.rng(n, .36, .64, 0., .85), col, (.120, .098, .068)); col = t.mix(t.rng(t.noise(pos, 26., 5., .6), .5, .7, 0., .5), col, (.09, .075, .055)); t.set(Base_Color=col, Roughness=.55, Specular_IOR_Level=.4, Normal=t.bump(wv, .0008, .6)); return t.translucent(col, .15).mat

# ------------------------------------------------------------------ 有人刚走开的样子：椅背上的毛巾、择了一半的豇豆、塑料袋、扁担锄头、畚箕、可乐瓶
def ph_tone(matname, sat=.6, val=.6, tint=(1, 1, 1), rough=0.):
    """把 Poly Haven 材质压旧：饱和度、明度、色偏"""
    for m in bpy.data.materials:
        if not m.name.startswith(matname) or not m.use_nodes or m.get('ho_done'): continue
        nt = m.node_tree; b = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if not b or not b.inputs['Base Color'].links: continue
        s = b.inputs['Base Color'].links[0].from_socket; h = nt.nodes.new('ShaderNodeHueSaturation'); h.inputs['Saturation'].default_value = sat; h.inputs['Value'].default_value = val; nt.links.new(s, h.inputs['Color']); x = nt.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; x.inputs[0].default_value = 1.; x.inputs[7].default_value = (*tint, 1)
        nt.links.new(h.outputs[0], x.inputs[6]); nt.links.new(x.outputs[2], b.inputs['Base Color']); m['ho_done'] = 1
        if rough and b.inputs['Roughness'].links: r = b.inputs['Roughness'].links[0].from_socket; a = nt.nodes.new('ShaderNodeMath'); a.operation = 'ADD'; a.use_clamp = True; a.inputs[1].default_value = rough; nt.links.new(r, a.inputs[0]); nt.links.new(a.outputs[0], b.inputs['Roughness'])

def m_check(name, a, b, c, n=9.):
    """旧格子毛巾"""
    t = NT(name); uv = t.sep(t.coord('UV')); f = lambda s, k: t.rng(t.math('SINE', t.math('MULTIPLY', s, k)), -.05, .05, 0., 1.); u, v = f(uv[0], n * 6.283 * .5), f(uv[1], n * 6.283); col = t.mix(u, a, b); col = t.mix(t.math('MULTIPLY', v, .5), col, c); pos = t.coord('World'); nn = t.noise(pos, 9., 6., .6); col = t.mix(t.rng(nn, .42, .72, 0., .5), col, (.16, .13, .095)); w = t.noise(pos, 420., 2., .5); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.12, Sheen_Weight=.15, Normal=t.bump(w, .0012, .6)); return t.translucent(col, .18).mat

def resting(C):
    r = random.Random(23); zf = .118
    # 椅背右半边搭一件旧蓝布衫（跟着竹椅的位姿走），下摆垂到凳子前面，挡住半只盆
    ch = next((o for o in C.objects if o.name.startswith('ho_bamboo_chair')), None)
    if ch:
        W_ = .315; Lf = lambda u: .285 + .045 * math.sin(u * 4.1 + .6) + .020 * n1(u * 5, 3.); Lb = .30
        def fn(u, v):
            lf = Lf(u); tot = lf + .046 + Lb; s = v * tot; x0_ = (u - .5) * W_ + .085; amp = lambda d: min(1., d * 5.5); fd = lambda d, k: .017 * math.sin(u * 11 + 5.5 * n1(u * 2.3, k) + 1.3 * math.sin(d * 6 + k) + k) * amp(d) + .008 * math.sin(u * 29 + 7 * n1(u * 3, k, 4.) + d * 9 + k * 3) * amp(d) + .014 * n1(u * 4, d * 6, k) * amp(d)
            if s < lf: d = lf - s; return (x0_ * (1 + .10 * d) + .022 * n1(d * 4, u * 2, 5.) + .05 * d * (u - .4), .222 - .021 - d * .115 - .9 * abs(fd(d, 1.)), top - d * .985 + .005 * n1(u * 6, 1.))
            if s < lf + .046: a_ = (s - lf) / .046 * math.pi; return (x0_, .238 - .021 * math.cos(a_), top + .019 * math.sin(a_) + .0055 * n1(u * 5, 2.) + .0030 * n1(u * 17, 6.))
            d = s - lf - .046; return (x0_ + .04 * d, .238 + .022 + d * .05 + .8 * abs(fd(d, 4.)), top - d * .985)
        top = .742; o = grid('ho_shirt', 1, 1, 56, 72, own('jacket', m_jacket), C, fn=fn); o.location = ch.location; o.rotation_euler = ch.rotation_euler; solidify(o, .0032, 0.)
    # 凳上一只搪瓷盆，豇豆择了一半；地上掐下来的豆头
    sx, sy = -2.125, -.225; plastic_stool(C, (sx, sy, zf), .62); en = own('basin', lambda: m_tone('ho_basin', (.42, .405, .355), (.40, .385, .335), .3, .5, 15., .6, (.11, .062, .034), coat=.2, dust=.3)); rb = own('rim2', lambda: m_tone('ho_basin_rim2', (.16, .022, .018), (.15, .02, .018), .35, .5, 40., .7, (.08, .04, .025)))
    lathe('ho_bowl', [(.0, .004), (.085, .004), (.095, .010), (.138, .074), (.148, .079), (.150, .076), (.140, .070), (.098, .007), (.088, .0), (.0, .0)], 48, en, C, wobble=.008, seed=6, loc=(sx + .01, sy - .01, zf + .431), rot=(.01, .015, 0)); lathe('ho_bowl_rim', [(.139, .0755), (.147, .0805), (.1515, .0782), (.151, .0745)], 48, rb, C, wobble=.008, seed=6, loc=(sx + .01, sy - .01, zf + .431), rot=(.01, .015, 0))
    bn = own('bean', lambda: m_plant('ho_bean', (.060, .130, .030), (.115, .185, .060), .08, .5, (.17, .13, .045))); b = Buf()
    for k in range(46):
        a = r.uniform(0, 6.283); L = r.uniform(.05, .11) if k < 34 else r.uniform(.22, .34); c = Vector((r.gauss(0, .040), r.gauss(0, .040), .022 + .0011 * k)); d = Vector((math.cos(a), math.sin(a), r.uniform(-.1, .15))); P = []
        for j in range(8):
            s = (j / 7 - .5) * L; p = c + d * s + Vector((-d.y, d.x, 0)) * .02 * math.sin(s * 14 + k) * (L > .15); R_ = math.hypot(p.x, p.y); lim = .012 + max(0, R_ - .088) * 1.42; p.z = max(p.z, lim + .004)
            if R_ > .150: p.z = max(.040, .086 - (R_ - .150) * 1.6)
            P.append(tuple(p))
        b.add(*rod(P, [.0032 + .0008 * math.sin(j * 2.2 + k) for j in range(8)], 6), tone=r.random())
    o = b.obj('ho_beans', bn, C, 70); o.location = (sx + .01, sy - .01, zf + .431); b = Buf()
    for k in range(26): x, y = -1.93 + r.gauss(0, .13), -.62 + r.gauss(0, .10); y = max(-.86, min(-.05, y)); a = r.uniform(0, 6.28); L = r.uniform(.010, .030); b.add(*rod([(x, y, zf + .004), (x + math.cos(a) * L * .5, y + math.sin(a) * L * .5, zf + .0055), (x + math.cos(a) * L, y + math.sin(a) * L, zf + .004)], [.0022, .0026, .0012], 5), tone=r.random())
    b.obj('ho_beanbits', bn, C, 70)
    # 扁担、旧锄头、一根竹竿，交错着靠在奶箱右边
    wd = own('ow_pole', lambda: m_oldwood('ho_ow_pole', (.115, .078, .048), (.20, .145, .095), .5, .55)); ir = M('iron_rust'); bm_ = own('bam_old', lambda: m_bamboo('ho_bam_old', (.092, .050, .021), (.160, .092, .040), .34)); b = Buf(); f, t = Vector((-1.285, -.345, zf)), Vector((-1.690, -.150, 1.56)); d = t - f; e = d.normalized()
    b.add(*rod([tuple(f + d * q + Vector((.010 * n1(q * 3), .006 * n1(q * 2, 4), 0))) for q in np.linspace(0, 1, 14)], [.0150 + .0022 * n1(q * 4, 2) + (.004 if q > .94 else 0) for q in np.linspace(0, 1, 14)], 10), mi=0, tone=.35)
    f2, t2 = Vector((-1.330, -.265, zf)), Vector((-1.560, -.135, 1.42)); b.add(*rod([tuple(f2.lerp(t2, q) + Vector((.010 * math.sin(q * 3.14), -.014 * math.sin(q * 3.14), 0))) for q in np.linspace(0, 1, 16)], [.029 - .013 * abs(q - .5) * 2 for q in np.linspace(0, 1, 16)], 12, prof=lambda th: 1. - .46 * abs(math.sin(th)) ** 1.5), mi=0, tone=.95)
    bam(b, (-1.215, -.385, zf), (-1.835, -.140, 1.80), .0125, .26, 77, 2, .012)
    o_ = f + d * .955; n_ = Vector((0, -1, 0)); n_ = (n_ - e * n_.dot(e)).normalized(); s_ = e.cross(n_); fall = (n_ * .55 - e * .84).normalized(); V = []; rows = ((0., .026), (.03, .040), (.09, .058), (.15, .066), (.185, .068), (.19, .067))          # 锄头板：从銎口往下、往外折
    for (q, hw) in rows:
        for k in range(5): u = k / 4 * 2 - 1; V.append(tuple(o_ + n_ * .020 + fall * q + s_ * u * hw + n_ * (.006 * (1 - u * u) - (.004 * abs(u) if q > .18 else 0))))
    m_ = len(V); V += [tuple(Vector(p) - n_ * .0045 * (1 - .8 * (i // 5) / 5)) for i, p in enumerate(V)]; F = [(5 * j + k, 5 * j + k + 1, 5 * j + k + 6, 5 * j + k + 5) for j in range(5) for k in range(4)]; F += [tuple(m_ + i for i in q[::-1]) for q in F] + [(5 * j + 4 * s2, 5 * j + 5 + 4 * s2, m_ + 5 * j + 5 + 4 * s2, m_ + 5 * j + 4 * s2) for j in range(5) for s2 in (0, 1)] + [(25 + k, 26 + k, m_ + 26 + k, m_ + 25 + k) for k in range(4)]
    b.add(V, F, mi=1); b.add(*rod([tuple(o_ - e * .030), tuple(o_ + e * .036)], [.0225, .0215], 14), mi=1); b.obj('ho_poles', [wd, ir, bm_], C, 45)
    # 铁皮畚箕平放着，里面还有扫进去的土和碎叶；木柄搭在墙上
    tin = own('tin', lambda: m_tone('ho_tin', (.23, .232, .225), (.23, .232, .225), .52, .5, 11., .85, (.120, .085, .055), .0006, 60., metal=.5, dust=.6)); b = Buf(); W, L, hh = .27, .235, .095; e_ = .0012; sd = lambda x, y, z: (x * (1 + .10 * y / L), -y, z)
    nx, ny = 8, 8; V = [sd((i / nx - .5) * W, j / ny * L, .004 + .010 * (1 - j / ny) + .002 * n1(i * .8, j * .8, 3)) for j in range(ny + 1) for i in range(nx + 1)]; b.add(V, [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)])
    for s_ in (-1, 1): V = [sd(s_ * W / 2 * (1 + .04 * h), y, (.014 - .010 * y / L) + hh * (1 - (y / L) ** 1.6) * h) for h in (0, .5, 1) for y in np.linspace(0, L, 7)]; b.add(V, [(7 * j + i, 7 * j + i + 1, 7 * j + i + 8, 7 * j + i + 7) for j in range(2) for i in range(6)])
    b.add([sd(x_ * W / 2 * (1 + .04 * h), 0, .014 + hh * h) for h in (0, 1) for x_ in (-1, -.5, 0, .5, 1)], [(i, i + 1, i + 6, i + 5) for i in range(4)]); b.add(*rod([sd(-W / 2 * 1.04, 0, .014 + hh), sd(W / 2 * 1.04, 0, .014 + hh)], .0032, 6)); o = b.obj('ho_dustpan', tin, C, 40); solidify(o, .0013, 0.); m4 = T4((1.185, -.330, zf), (0, 0, .62)); o.matrix_world = m4
    b = Buf(); h0, h1 = m4 @ Vector((.0, .004, .075)), Vector((1.350, -.022, zf + .56)); b.add(*rod([tuple(h0.lerp(h1, q) + Vector((.004 * n1(q * 4), 0, 0))) for q in np.linspace(-.03, 1, 9)], [.0125 + .0012 * n1(q * 5, 2) for q in range(9)], 10), mi=0, tone=.5); b.add(*rod([tuple(h0 + (h1 - h0) * q) for q in (-.02, .10)], .0155, 10), mi=1); b.obj('ho_dustpan_h', [wd, ir], C, 45)
    P, Ro, Sc, To = [], [], [], []
    for k in range(220): u_, v_ = r.gauss(0, .055), abs(r.gauss(.035, .045)); P.append(tuple(m4 @ Vector((max(-.115, min(.115, u_)), -max(.012, min(.20, v_)), .019 - .045 * v_ + r.uniform(0, .006))))); Ro.append((r.gauss(0, .5), r.gauss(0, .5), r.uniform(0, 6.28))); Sc.append(r.uniform(.0015, .0052)); To.append(r.random())
    src = []
    for k in range(3):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.)
        for v in bm.verts: v.co = Vector((v.co.x * (1.2, .9, 3.2)[k], v.co.y * (1., 1.3, .5)[k], v.co.z * (.6, .8, .12)[k])) * (1 + .35 * n1(v.co.x * 2 + k * 7, v.co.y * 2, v.co.z * 2))
        src.append(from_bm(f'ho_swept{k}', bm, own('grit', lambda: m_inst('ho_grit', ((0., (.045, .036, .026)), (.35, (.13, .105, .075)), (.6, (.24, .20, .145)), (.8, (.42, .39, .33)), (1., (.17, .085, .035))))), None, True))
    o = scatter('ho_sweepings', src, np.array(P), C, np.array(Ro), np.array(Sc), seed=8); set_attr(o, 'tone', To); lp = [tuple(m4 @ Vector((x_, -y_, .030))) for (x_, y_) in ((-.05, .06), (.04, .05), (.01, .11), (.07, .09))]; leaves_on(C, 'ho_sweptleaves', lp, [(.2, -.1, 1.), (-.3, .2, 2.6), (.1, .1, 4.), (-.1, -.3, .3)], [.75, .6, .7, .55], [.2, .55, .7, .35], 9)

def m_jacket():
    """洗褪了的蓝工装：斜纹布、接缝发白、肘部和下摆沾泥"""
    t = NT('ho_jacket'); pos = t.coord('World'); n = t.noise(pos, 5.5, 6., .62); n2 = t.noise(pos, 38., 5., .6); w = t.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'DIAGONAL'}, Vector=t.coord('Object'), Scale=330., Distortion=.6).outputs[1]
    col = t.mix(t.rng(n, .3, .7, 0., 1.), (.030, .036, .048), (.056, .064, .078)); col = t.mix(t.rng(n2, .52, .72, 0., .5), col, (.080, .088, .100)); col = t.mix(t.rng(t.noise(pos, 11., 6., .65), .58, .74, 0., .6), col, (.105, .085, .060)); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.12, Sheen_Weight=.10, Normal=t.bump(w, .0008, .7, t.bump(n2, .003, .5))); return t.mat

def m_plasticbag():
    t = NT('ho_plasticbag'); pos = t.coord('World'); n = t.noise(pos, 30., 5., .6); col = t.mix(t.rng(n, .45, .7, 0., .4), (.46, .44, .40), (.30, .27, .21)); dk = t.rng(t.noise(pos, 11., 3., .5), .46, .66, 0., .55); col = t.mix(dk, col, (.19, .155, .105)); t.set(Base_Color=col, Roughness=.35, Specular_IOR_Level=.5, Normal=t.bump(t.noise(pos, 55., 4., .55), .004, .8)); return t.translucent(col, .45).mat

def m_print(name, base, a=.35):
    """回收的硬纸板、旧报纸捆：米黄底、折痕、潮印"""
    t = NT(name); pos = t.coord('World'); o = t.coord('Object'); n = t.noise(pos, 11., 6., .62); col = t.mix(tone(t), tuple(c * .8 for c in base), tuple(c * 1.15 for c in base)); col = t.mix(t.rng(n, .42, .7, 0., .6), col, (.13, .10, .065)); fl = t.math('SINE', t.math('MULTIPLY', t.sep(o)[0], 900.)); t.set(Base_Color=col, Roughness=.9, Specular_IOR_Level=.2, Normal=t.bump(fl, .0006, .4, t.bump(n, .002, .5))); return t.mat

def junk(C):
    """窗下和墙角不起眼的杂物：塑料桶、捆着的纸板、破搪瓷杯、竹篮里几棵青菜、墙根长出来的草"""
    r = random.Random(91); zf = .118
    cb = own('cardb', lambda: m_print('ho_cardb', (.24, .165, .092))); np_ = own('newsp', lambda: m_print('ho_newsp', (.33, .31, .26))); b = Buf(); th = 0.
    for k in range(13):                     # 靠墙立着的一捆纸板
        w, h, t = r.uniform(.34, .46), r.uniform(.40, .56), r.uniform(.004, .007); V, F = cbox((w, t, h), .001); b.add(V, F, boxuv(V, F), 0 if k % 4 else 1, r.random(), T4((5.02 + r.uniform(-.03, .03) - 1.28, -.075 - th, zf + h / 2 + .002), (-.16 + r.uniform(-.015, .015), r.uniform(-.03, .03), r.uniform(-.03, .03)))); th += t + .0015
    x0 = 3.74
    for zq in (.17, .33): b.add(*rod([(x0 - .245, -.02, zf + zq), (x0 - .24, -.10 - zq * -.02, zf + zq), (x0 - .10, -.175 + zq * .14, zf + zq - .006), (x0 + .12, -.176 + zq * .14, zf + zq), (x0 + .235, -.12, zf + zq + .004), (x0 + .24, -.02, zf + zq)], .0028, 5), mi=2, tone=.6)
    b.obj('ho_cardboard', [cb, np_, own('strap', lambda: m_tone('ho_strap', (.30, .30, .27), (.26, .08, .07), .5))], C, 40)
    # 墙根和石缝里长出来的草、小蕨
    gg = own('weed', lambda: m_plant('ho_weed', (.045, .090, .022), (.120, .150, .040), .35, .5, (.20, .15, .05))); b = Buf()
    for (x, y, z, n, L) in ((-4.72, -.018, zf, 24, .15), (-3.98, -.014, zf, 9, .08), (-3.30, -.016, zf, 12, .10), (-.905, -.055, zf, 9, .075), (1.02, -.052, zf, 7, .06), (3.42, -.016, zf, 14, .11), (4.86, -.018, zf, 30, .17), (5.86, -.03, zf, 26, .20), (-5.9, -.03, zf, 22, .18), (-2.12, -.592, zf, 8, .05), (4.05, -.590, zf, 10, .07), (-4.9, -.920, .02, 20, .13), (-2.6, -.925, .0, 16, .11), (1.75, -.925, .0, 18, .12), (3.6, -.922, .0, 22, .14), (5.1, -.925, .0, 18, .13), (-.75, -.925, -.01, 10, .07)):
        for k in range(n): az = r.uniform(3.4, 6.0) if y > -.5 else r.uniform(0, 6.283); blade(b, (x + r.gauss(0, .035), y + r.uniform(-.006, .004), z), az, L * r.uniform(.45, 1.2), r.uniform(.0025, .0060), r.uniform(.8, 1.5), r.uniform(.3, 1.8), 0, r.random(), 5, .3)
    b.obj('ho_wallweeds', gg, C, 80)

def m_dirtywater(): t = NT('ho_dirtywater'); t.set(Base_Color=(.10, .095, .075, 1), Roughness=.06, Specular_IOR_Level=.5, Normal=t.bump(t.noise(t.coord('World'), 9., 2., .5), .0008, .3)); return t.mat

# ------------------------------------------------------------------ 窗栅：house_in 建的铁条，这里只做两件事——每根错开取样（免得锈斑一样）、焊点和落脚处加先烂的锈
def grille_rust(C):
    for k, o in enumerate(sorted((o for o in bpy.data.objects if o.name.startswith('hi_bar_')), key=lambda o: o.name)):
        if o.get('ho_shift') or o.data.users > 1: continue
        v = Vector((1.37 * k + .31, .73 * k, 2.11 * k)); o.data.transform(Matrix.Translation(v)); o.matrix_basis = o.matrix_basis @ Matrix.Translation(-v); o['ho_shift'] = 1
    r = random.Random(61); rs = own('rustlump', lambda: m_tone('ho_rustlump', (.060, .026, .013), (.155, .066, .028), .95, .15, 70., .5, (.030, .017, .011), .0014, 240.)); b = Buf()
    def lump(p, s, sq=(1, 1, 1)):
        W = [(0, 0, -1), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1)]; V = [tuple(Vector(p) + Vector([w[i] * s * sq[i] * r.uniform(.7, 1.35) for i in range(3)])) for w in W]; b.add(V, [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4), (5, 1, 2), (5, 2, 3), (5, 3, 4), (5, 4, 1)], tone=r.random())
    for (x0, x1, z0, z1), n in (((-4.7, -3.4, 1.05, 2.15), 11), ((3.3, 4.9, 1.05, 2.25), 13)):
        for i in range(n):
            xx = x0 + (i + .5) * (x1 - x0) / n
            for zz in (.27, .74):
                for _ in range(r.choice((0, 1, 2, 3))): lump((xx + r.uniform(-.010, .010), .040 + r.uniform(-.002, .003), z0 + (z1 - z0) * zz + r.uniform(-.014, .010)), r.uniform(.0028, .0062), (1.3, .5, .9))
            for _ in range(r.choice((1, 2, 4))): lump((xx + r.uniform(-.007, .007), .046 + r.uniform(-.007, .004), z0 + r.uniform(.0, .030)), r.uniform(.0025, .0055), (1.1, .9, 1.3))
        for zz in (.27, .74):          # 横条下沿积水，隔一段烂一片
            for _ in range(9): cx = r.uniform(x0, x1); [lump((cx + r.gauss(0, .022), .041, z0 + (z1 - z0) * zz - .013 + r.uniform(-.003, .004)), r.uniform(.0016, .0040), (1.8, .5, .7)) for _ in range(r.randint(3, 10))]
    b.obj('ho_grille_rust', rs, C, 70)

def window_grain(C):
    """house_in 的窗框：盒式投影只有长向落在局部 Y 轴时，正面和侧面的漆纹才都顺着木条；每根再错开一段，不会两根一样"""
    L = sorted((o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('hi_win_')), key=lambda o: o.name)
    for k, o in enumerate(L):
        if o.get('ho_grain') or o.data.users > 1 or not any(m and m.name.startswith('hi_winpaint') for m in o.data.materials): continue
        c = np.array([v.co for v in o.data.vertices]); d = c.max(0) - c.min(0); A = Matrix.Translation((.37 * k + .11, .53 * k + .07, .29 * k)) @ (Matrix.Rotation(-math.pi / 2, 4, 'X') if d[2] > max(d[0], d[1]) else Matrix.Rotation(math.pi / 2, 4, 'Z') if d[0] > d[1] else Matrix.Identity(4))
        o.data.transform(A); o.matrix_basis = o.matrix_basis @ A.inverted(); o['ho_grain'] = 1


PARTS = [south_wall, other_walls, roof, roof_litter, chimney, eaves, step, door, windows, milkbox, meter, aircon, wires, chili_strings, corn_bunches, garlic, hooks, bamboo_chair, broom, mop, pots, boots, footwear, tray, corner_stuff, resting, junk, grille_rust, window_grain]
def build(only=None):
    C = coll('house_out')
    for f in PARTS:
        if only and f.__name__ not in only: continue
        f(C)
    ph_tone('rubber_boots', .45, .34, (1., .93, .80), .12); ph_tone('exterior_aircon', .8, .70, (1., .97, .90)); ph_tone('planter_pot', .75, .72); ph_tone('moss_01', .85, .8)
