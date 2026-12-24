"""house_in：老屋内壳。地面、内墙、隔墙、门洞、露明屋顶、大门两扇、门槛、布帘、灶间窗和卧室窗、电线灯泡、光门户。
世界坐标，见 DESIGN.md。贴图由 scene/work/house_in/ 里的脚本合成，放在 scene/tex/house_in/。"""
from lib.core import *
from lib import mats, light
from lib.mats import M, NT, pbr, plain, picture, cloth
OWNT = OWN + '/house_in'
Z0 = .15                                   # 屋里地面
RY, RZ, SL = 3.3, 4.55, (4.55 - 2.62) / 4.2   # 屋脊 y、z、坡度
def zt(y): return RZ - SL * abs(y - RY)    # 瓦面高度
def nz(x, y=0., z=0., s=1., k=0): return noise.noise(Vector((x * s + k * 17.3, y * s + k * 5.1, z * s + k * 9.7)))

# ---------- 小网格器：很多小件合成一个网格，带 UV（米）和每件的随机色调 ----------
class MB:
    def __init__(s): s.v = []; s.f = []; s.uv = []; s.tone = []; s.mi = []
    def add(s, V, F, UV, tone=.5, mi=0):
        b = len(s.v); s.v += [tuple(p) for p in V]; s.f += [tuple(b + i for i in f) for f in F]; s.uv += list(UV); s.tone += [tone] * len(F); s.mi += [mi] * len(F)
    def pole(s, a, b, ra, rb=None, seg=10, n=12, rz=None, bend=.0, knots=.06, seed=0, tone=.5, mi=0, cap=True, flat_top=None):
        """圆木/椽子：a→b，半径 ra→rb（rz 给竖向半径时是椭圆），带弯、粗细起伏和节疤；UV 单位米（v 沿长）"""
        a, b = Vector(a), Vector(b); rb = ra if rb is None else rb; d = (b - a); L = d.length; d.normalize()
        up = Vector((0, 0, 1)); sd = d.cross(up); sd = sd.normalized() if sd.length > .01 else Vector((1, 0, 0)); up = sd.cross(d).normalized()
        V = []; F = []; UV = []; uo = random.Random(seed).random() * 7
        for i in range(n + 1):
            t = i / n; c = a.lerp(b, t) + sd * bend * nz(t * 2.2, k=seed) + up * bend * .6 * nz(t * 1.9, 3, k=seed + 5); r = ra + (rb - ra) * t; q = (rz or r) if rz is None else rz
            for j in range(seg):
                an = 2 * math.pi * j / seg; w = 1 + knots * nz(math.cos(an) * 1.1, math.sin(an) * 1.1, t * L * 2.6, k=seed) * 1.6; x = math.cos(an) * r * w; y = math.sin(an) * q * w
                if flat_top is not None: y = min(y, flat_top)
                V.append(c + sd * x + up * y)
        P = 2 * math.pi * (ra + (rz or ra)) / 2
        for i in range(n):
            for j in range(seg):
                k = (j + 1) % seg; F.append((i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j)); u0, u1 = j / seg * P + uo, (j + 1) / seg * P + uo; v0, v1 = i / n * L + uo, (i + 1) / n * L + uo
                UV += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        if cap: F += [tuple(range(seg - 1, -1, -1)), tuple(n * seg + j for j in range(seg))]; UV += [(.05 * math.cos(6.28 * j / seg) + uo, .05 * math.sin(6.28 * j / seg)) for j in range(seg)] * 2
        s.add(V, F, UV, tone, mi)
    def plank(s, c, ax, ay, az, sx, sy, sz, tone=.5, mi=0, seed=0, n=1, wob=0., ch=.0015):
        """板：中心 c，三个单位轴，尺寸 sx（顺纹长）sy sz；棱有小倒角。UV：v 顺纹"""
        c = Vector(c); ax, ay, az = Vector(ax), Vector(ay), Vector(az); r = random.Random(seed); uo, vo = r.random() * 5, r.random() * 5; hx, hy, hz = sx / 2, sy / 2, sz / 2; ch = min(ch, sz * .3, sy * .3)
        prof = [(-hy + ch, -hz), (hy - ch, -hz), (hy, -hz + ch), (hy, hz - ch), (hy - ch, hz), (-hy + ch, hz), (-hy, hz - ch), (-hy, -hz + ch)]; m = len(prof); V = []; F = []; UV = []; pl = [0.]
        for i in range(m): pl.append(pl[-1] + math.hypot(prof[(i + 1) % m][0] - prof[i][0], prof[(i + 1) % m][1] - prof[i][1]))
        for i in range(n + 1):
            x = -hx + sx * i / n; wy = wob * nz(x * 1.3, k=seed) if wob else 0; wz = wob * nz(x * 1.1, 7, k=seed) if wob else 0
            for (y, z) in prof: V.append(c + ax * x + ay * (y + wy) + az * (z + wz))
        for i in range(n):
            for j in range(m):
                k = (j + 1) % m; F.append((i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j)); v0, v1 = i / n * sx + vo, (i + 1) / n * sx + vo; UV += [(pl[j] + uo, v0), (pl[j + 1] + uo, v0), (pl[j + 1] + uo, v1), (pl[j] + uo, v1)]
        F += [tuple(range(m - 1, -1, -1)), tuple(n * m + j for j in range(m))]; UV += [(prof[j][0] + uo, prof[j][1] + vo) for j in range(m - 1, -1, -1)] + [(prof[j][0] + uo, prof[j][1] + vo) for j in range(m)]
        s.add(V, F, UV, tone, mi)
    def obj(s, name, mats_, c, smooth=True):
        ob = mesh_obj(name, s.v, s.f, None, c, smooth, s.uv); me = ob.data
        for m in (mats_ if isinstance(mats_, (list, tuple)) else [mats_]): me.materials.append(m)
        me.polygons.foreach_set('material_index', s.mi); a = me.attributes.new('tone', 'FLOAT', 'FACE'); a.data.foreach_set('value', np.asarray(s.tone, 'f'))
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        if smooth: me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(38))
        return ob

def m_wood(name, tex, size=1.2, tint=(.6, .5, .42), sat=.8, rough=(.5, 1.), bump=.002, tone=.35, rot=0., dark=.4):
    """UV（米）走纹理的木料，每件按 tone 深浅不一"""
    t = NT(name); v = t.map(t.coord('UV'), 1 / size, (0, 0, rot)); f = lambda s: mats._find(tex, s); a = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']
    col = t.hsv(t.tex(f('diff'), v, box=False), .5, sat, 1.); col = t.mix(1., col, tint, 'MULTIPLY'); k = t.rng(a, 0, 1, 1 - tone, 1 + tone); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
    n = t.noise(t.coord('World'), 1.7, 6., .6); col = t.mix(t.rng(n, .35, .7, 0., dark), col, t.mix(1., col, (.35, .3, .27), 'MULTIPLY'))
    ro = t.rng(t.tex(f('rough'), v, True, False), 0, 1, *rough); t.set(Base_Color=col, Roughness=ro); t.set(Normal=t.bump(t.tex(f('disp'), v, True, False), bump, 1.)); return t.mat

# ---------- 墙 ----------
def m_map(name, tag, bump=.010, box_=(0., 1.), detail=1., spec=.4, ext='MIRROR', dark=1., soot=0., corner=0.):
    """一张独立合成的大图：tag_c 颜色、tag_r 粗糙度、tag_h 高度（0–1 对应 −7…+3 毫米）。近看再叠一层毫米以下的细颗粒。"""
    t = NT(name); v = t.map(t.coord('UV'), (1 / (box_[1] - box_[0]), 1, 1), loc=(-box_[0] / (box_[1] - box_[0]), 0, 0)); q = f'{OWNT}/{tag}_'; col = t.tex(q + 'c.jpg', v, box=False, ext=ext); col = t.mix(1., col, (.985, 1., 1.05), 'MULTIPLY') if soot else col;          # 白灰墙往灰里压一点（b* 8–12）
    ro = t.tex(q + 'r.jpg', v, True, False, ext=ext); pos = t.coord('World')
    n1 = t.noise(pos, 210., 5., .72); n2 = t.noise(pos, 38., 4., .65); k = t.math('ADD', t.rng(n1, .25, .75, .91 * dark, 1.06 * dark), t.rng(n2, .3, .7, -.04, .04)); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
    if soot:                                   # 烟熏：按离屋面的垂直距离渐退，一米以内，竖着一缕一缕
        xyz = t.sep(pos); d = t.math('SUBTRACT', t.math('SUBTRACT', RZ - .13, t.math('MULTIPLY', t.math('ABSOLUTE', t.math('SUBTRACT', xyz[1], RY)), SL)), xyz[2])
        if corner:                              # 堂屋四面：大团不匀的烟，墙角（u 的两头，corner=墙宽）最黑、往下拖得最长；没有等间距的竖条
            u_ = t.sep(t.coord('UV'))[0]; cd = t.math('MULTIPLY', t.math('MINIMUM', u_, t.math('SUBTRACT', 1., u_)), corner); ck = t.math('POWER', t.rng(cd, 0., .95, 1., 0.), 1.6); nb = t.noise(t.map(pos, (.85, .85, .62)), 1., 3., .5); nm = t.noise(t.map(pos, (2.6, 2.6, 1.5), loc=(3.7, 1.9, .4)), 1., 5., .6)
            e_ = t.math('ADD', t.math('ADD', d, t.rng(nb, .30, .70, -.42, .50)), t.rng(nm, .3, .7, -.13, .13)); e_ = t.math('SUBTRACT', e_, t.math('MULTIPLY', ck, .62)); s_ = t.math('MULTIPLY', t.math('POWER', t.rng(e_, -.15, .98, 1., 0.), 1.35), soot); s_ = t.math('MULTIPLY', s_, t.math('ADD', .62, t.math('MULTIPLY', ck, .45)), True)
        else:
            nv = t.noise(t.map(pos, (3.1, 3.1, .55)), 1., 5., .55); nw = t.noise(t.map(pos, (17., 17., 1.1)), 1., 3., .5); s_ = t.rng(t.math('ADD', t.math('ADD', d, t.rng(nv, .28, .72, -.42, .42)), t.rng(nw, .3, .7, -.10, .10)), .02, 1.12, 1., 0.); s_ = t.math('MULTIPLY', t.math('POWER', s_, 1.45), soot)
        col = t.mix(s_, col, t.mix(1., col, (.085, .074, .062), 'MULTIPLY'))
    ro = t.math('ADD', ro, t.rng(n2, .3, .7, -.05, .05), True); b = t.bump(t.tex(q + 'h.png', v, True, False, ext=ext), bump, 1.); t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=spec, Normal=t.bump(t.math('ADD', t.math('MULTIPLY', n1, .35), t.math('MULTIPLY', n2, .65)), .0009 * detail, .8, b) if detail else b); return t.mat
def walltex(tag, cuts=None, **k):
    """有贴图就用贴图，没有就退回公共墙材质。返回 [(材质, 从哪个 u 比例开始)]"""
    ps = [(tag, 0., 1.)] if not cuts else [(tag + chr(97 + i), a, b) for i, (a, b) in enumerate(zip([0.] + cuts, cuts + [1.]))]
    if not all(os.path.exists(f'{OWNT}/{t}_{e}') for t, _, _ in ps for e in ('c.jpg', 'r.jpg', 'h.png')): return [(M('wall_in'), 0.)]
    return [(m_map('hi_' + t, t, box_=(a, b), **{'soot': .95, **k}), a) for t, a, b in ps]
TH = 2.8                                   # 墙贴图高 2.8 米，再往上镜像（都在梁架的暗处）
def wall(name, o, ud, nd, W, top, holes, mats_, C, step=.05, amp=.006, seed=0, r=.018, zb=None, split=2.6, geo=None):
    """o: 墙左下角（u=0, 地面高），ud: u 方向，nd: 朝屋里的法线；top(u)->顶高；holes: [(u0,u1,z0,z1,深)]，洞的侧壁按展开图贴在洞口空出来的贴图区里。UV = (u/tw, (z-Z0)/th)"""
    o, ud, nd = Vector(o), Vector(ud), Vector(nd); zb = Z0 - .03 if zb is None else zb
    mac = None                                 # 大块剥落做成真的凹进去：geo 是作业名，读合成时存下的凹深（毫米，每米 200 格）
    if geo and os.path.exists(f'{OWNT}/{geo}_m.npz'): d_ = np.load(f'{OWNT}/{geo}_m.npz'); mac = d_['m'].astype('f4'); gb = [float(x) for x in d_['geo']]
    def dent(u, z):
        if mac is None or not (gb[0] < u < gb[1] and gb[2] - .1 < z - Z0 < gb[3]): return 0.
        y = min(mac.shape[0] - 1.001, max(0., (TH - (z - Z0)) * 200 - .5)); x = min(mac.shape[1] - 1.001, max(0., u * 200 - .5)); i, j = int(y), int(x); a, b = y - i, x - j; return float((mac[i, j] * (1 - b) + mac[i, j + 1] * b) * (1 - a) + (mac[i + 1, j] * (1 - b) + mac[i + 1, j + 1] * b) * a) / 1000.
    def lines(a, b, cuts, fine=None):
        c = sorted({a, b, *[x for x in cuts if a < x < b], *([x for x in fine if a < x < b] if fine else [])}); L = []
        for p, q in zip(c, c[1:]): st = .0065 if fine and p > fine[0] - 1e-6 and q < fine[1] + 1e-6 else step; k = max(1, int(round((q - p) / st))); L += [p + (q - p) * i / k for i in range(k)]
        return L + [b]
    tw, th = W, TH; mcut = [a * W for _, a in mats_][1:]; us = lines(-.05, W + .05, [x for h in holes for x in (h[0] - r, h[1] + r)] + mcut, gb[:2] if mac is not None else None);      # 两头各多伸 5 厘米，和邻墙咬住，墙角不漏光
    zs = lines(zb, split, [x for h in holes for x in (h[2] - r, h[3] + r)], (zb, gb[3] + Z0) if mac is not None else None); nup = max(3, int((max(top(u) for u in us) - split) / (step * 1.6)))
    def edge(u, z):
        d = 9.
        for h in holes:
            dx = max(h[0] - r - u, 0, u - h[1] - r); dz = max(h[2] - r - z, 0, z - h[3] - r); d = min(d, math.hypot(dx, dz))
        return min(1., d / .12)
    def P(u, z, dep=0.): return o + ud * u + nd * (dep + (amp * (nz(u, z, s=.9, k=seed) + .45 * nz(u, z, s=3.1, k=seed + 2)) * edge(u, z) + (dent(u, z) * min(1., edge(u, z) * 8) if mac is not None else 0.) if dep == 0 else 0)) + Vector((0, 0, z - o.z))
    V = []; F = []; UV = []; idx = {}
    rows = [[(u, z) for u in us] for z in zs] + [[(u, split + (top(u) - split) * k / nup) for u in us] for k in range(1, nup + 1)]
    for R_ in rows:
        for (u, z) in R_: V.append(P(u, z))
    n = len(us)
    def uvf(u, z): return (u / tw, (z - Z0) / th)
    for j in range(len(rows) - 1):
        for i in range(n - 1):
            uc = (us[i] + us[i + 1]) / 2; zc = (rows[j][i][1] + rows[j + 1][i][1]) / 2
            if any(h[0] - r < uc < h[1] + r and h[2] - r < zc < h[3] + r for h in holes): continue
            F.append((j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)); UV += [uvf(*rows[j][i]), uvf(*rows[j][i + 1]), uvf(*rows[j + 1][i + 1]), uvf(*rows[j + 1][i])]
    for (u0, u1, z0, z1, dep) in holes:          # 洞口：圆角 + 侧壁
        prof = [(r * (1 - math.sin(a)), -r * (1 - math.cos(a))) for a in (0, .4, .8, 1.2, math.pi / 2)] + [(0, -d) for d in np.linspace(r, dep, 5)[1:]]
        full = z0 > Z0 + .02; zz0 = z0 if full else zb
        for side in range(4 if full else 3):
            m = 110; rowsR = []
            for (of, d) in prof:
                L = []
                for k in range(m + 1):
                    t = k / m
                    if side == 0: u, z = u0 - of, (zz0 - (of if full else 0)) + t * (z1 + of - zz0 + (of if full else 0))
                    elif side == 1: u, z = u0 - of + t * (u1 - u0 + 2 * of), z1 + of
                    elif side == 2: u, z = u1 + of, z1 + of - t * (z1 + of - zz0 + (of if full else 0))
                    else: u, z = u1 + of - t * (u1 - u0 + 2 * of), z0 - of
                    e = -d; uu, zz = (u + e, z) if side == 0 else (u, z - e) if side == 1 else (u - e, z) if side == 2 else (u, z + e)
                    q = (u if side in (1, 3) else z); near = math.exp(-((-d - .004) / .016) ** 2) if of < r * .99 else 0.; w = (.004 * nz(u + d * 2, z, s=5., k=seed + 9) if of < r * .99 and d > -dep + .001 else 0.) - near * (.013 * max(0., nz(q * 3.1, side * 3.3, k=seed + 11) - .12) / .4 + .006 * max(0., nz(q * 17., side * 1.7, k=seed + 12) - .15) / .4) * (1 if d > -dep + .001 else 0); wu = (w, 0) if side == 0 else (0, w) if side == 1 else (-w, 0) if side == 2 else (0, -w)
                    L.append((o + ud * (u + wu[0]) + nd * d + Vector((0, 0, z + wu[1] - o.z)), uvf(uu, zz)))
                rowsR.append(L)
            b = len(V)
            for L in rowsR: V += [x[0] for x in L]
            for j in range(len(rowsR) - 1):
                for k in range(m): F.append((b + j * (m + 1) + k, b + j * (m + 1) + k + 1, b + (j + 1) * (m + 1) + k + 1, b + (j + 1) * (m + 1) + k)); UV += [rowsR[j][k][1], rowsR[j][k + 1][1], rowsR[j + 1][k + 1][1], rowsR[j + 1][k][1]]
    ob = mesh_obj(name, V, F, None, C, True, UV); [ob.data.materials.append(x) for x, _ in mats_]
    if mcut:
        k = 0; mi = []
        for f in F: uc = sum(UV[k + j][0] for j in range(len(f))) / len(f) * tw; k += len(f); mi.append(sum(uc > c for c in mcut))
        ob.data.polygons.foreach_set('material_index', mi)
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    for f in bm.faces:                         # 法线统一朝屋里（洞侧壁朝洞心）
        pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update(); s = sum(f.normal.dot(nd) * f.calc_area() for f in bm.faces)
    if s < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(ob.data); bm.free(); ob.data.shade_smooth(); return ob

DOOR = (-.75, .75, Z0, 2.40); KD = (1.25, 2.15, Z0, 2.15); KW = (-4.7, -3.4, 1.05, 2.15); BW = (3.3, 4.9, 1.05, 2.25)
def _tp(y): return zt(y) - .07

def _walls(C):
    """每面墙一张独立的图；o 是正对着墙看的左下角，ud 往右。W 堂屋墙的 x=y−.24，灶间东墙的 x=6.36−y。"""
    st = _tp(.24); nt = _tp(6.36); fs = lambda u: _tp(.24 + u); fn = lambda u: _tp(6.36 - u)
    wall('hi_wall_S_hall', (2.10, .24, Z0), (-1, 0, 0), (0, 1, 0), 4.2, lambda u: st, [(1.28, 2.92, Z0, 2.46, .10)], walltex('shall', corner=4.2), C, seed=1)
    wall('hi_wall_N_hall', (-2.10, 6.36, Z0), (1, 0, 0), (0, -1, 0), 4.2, lambda u: nt, [], walltex('nhall', soot=.70, corner=4.2), C, seed=2)
    wall('hi_wall_W_hall', (-2.10, .24, Z0), (0, 1, 0), (1, 0, 0), 6.12, fs, [(KD[0] - .24, KD[1] - .24, Z0, KD[3], .18)], walltex('whall', [.4346], corner=6.12), C, seed=3, geo='whall')
    wall('hi_wall_E_hall', (2.10, 6.36, Z0), (0, -1, 0), (-1, 0, 0), 6.12, fn, [], walltex('ehall', corner=6.12), C, seed=4)
    wall('hi_wall_S_kit', (-2.28, .24, Z0), (-1, 0, 0), (0, 1, 0), 3.48, lambda u: st, [(-2.28 - KW[1], -2.28 - KW[0], KW[2], KW[3], .235)], walltex('skit'), C, seed=5)
    wall('hi_wall_W_kit', (-5.76, .24, Z0), (0, 1, 0), (1, 0, 0), 6.12, fs, [], walltex('wkit', [.5]), C, seed=6)
    wall('hi_wall_N_kit', (-5.76, 6.36, Z0), (1, 0, 0), (0, -1, 0), 3.48, lambda u: nt, [], walltex('nkit'), C, seed=7, step=.08)
    wall('hi_wall_E_kit', (-2.28, 6.36, Z0), (0, -1, 0), (-1, 0, 0), 6.12, fn, [(6.36 - KD[1], 6.36 - KD[0], Z0, KD[3], .002)], walltex('ekit'), C, seed=8, step=.08)
    # 卧室：暗盒子
    dk = plain('hi_bed_dark', (.30, .27, .22), .9)
    wall('hi_wall_S_bed', (5.76, .24, Z0), (-1, 0, 0), (0, 1, 0), 3.48, lambda u: st, [(5.76 - BW[1], 5.76 - BW[0], BW[2], BW[3], .235)], [(dk, 0.)], C, seed=9, step=.12)
    mesh_obj('hi_bed_box', [(2.28, .24, Z0), (5.76, .24, Z0), (5.76, 6.36, Z0), (2.28, 6.36, Z0), (2.28, .24, 3.2), (5.76, .24, 3.2), (5.76, 6.36, 3.2), (2.28, 6.36, 3.2)], [(0, 1, 2, 3), (4, 5, 6, 7), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], dk, C)

def floor_z(x, y): return Z0 + .005 * nz(x, y, s=.8, k=1) + .0025 * nz(x, y, s=2.6, k=2)
def _floors(C):
    def fl(name, tag, x0, x1, y0, y1, u0=0., u1=1., v0=0., v1=1.):
        m = m_map('hi_' + tag, tag, ext='EXTEND', spec=.5, detail=.22) if os.path.exists(f'{OWNT}/{tag}_h.png') else M('concrete')
        return grid(name, 1, 1, int((x1 - x0) / .05), int((y1 - y0) / .05), m, C, lambda u, v: (x0 + u * (x1 - x0), y0 + v * (y1 - y0), floor_z(x0 + u * (x1 - x0), y0 + v * (y1 - y0))))
    fl('hi_floor_hall_s', 'floor_a', -2.2, 2.2, 0., 3.2); fl('hi_floor_hall_n', 'floor_b', -2.2, 2.2, 3.2, 6.4); fl('hi_floor_kit', 'floorkit', -5.8, -2.2, 0., 6.4)
    box('hi_floor_nose', (1.6, .05, .14), (0, .026, Z0 - .0745), mat=M('concrete'), c=C, bev=.012, seg=3)

def _roof(C):
    rnd = random.Random(11); wb = m_wood('hi_beam', 'rough_wood', .9, tint=(.115, .088, .070), sat=1.1, rough=(.55, 1.), bump=.004, tone=.35, dark=.7); wr = m_wood('hi_rafter', 'rough_wood', .7, tint=(.130, .097, .075), sat=1.1, rough=(.6, 1.), bump=.003, tone=.45, dark=.65); wp = m_wood('hi_board', 'rough_wood', .8, tint=(.105, .080, .064), sat=1.1, rough=(.7, 1.), bump=.003, tone=.5, dark=.7)
    for tag, x0, x1 in (('hall', -2.2, 2.2), ('kit', -5.95, -2.18)):
        b = MB()
        for i, y in enumerate((.42, 1.36, 2.31, 3.3, 4.27, 5.24, 6.2)):
            r = (.066, .078, .072, .094, .08, .07, .068)[i] + rnd.uniform(-.005, .005); z = zt(y) - .163 - r / math.cos(math.atan(SL)) + (0 if i != 3 else -.02); yy = y + rnd.uniform(-.03, .03); f = rnd.random() < .5; ra, rb = (r * 1.08, r * .9) if f else (r * .9, r * 1.08)
            b.pole((x0, yy, z), (x1, yy + rnd.uniform(-.03, .03), z + rnd.uniform(-.015, .01)), ra, rb, 14, 26, bend=.035, seed=i * 7 + int(x0 * 10) % 5, tone=rnd.uniform(.3, .75))
        b.obj('hi_purlin_' + tag, wb, C); b = MB(); x = x0 + .04; k = 0
        while x < x1:
            for sgn in (-1, 1):
                w = rnd.uniform(.028, .038); h = rnd.uniform(.022, .028); ye = .02 if sgn < 0 else 6.58; dx = rnd.uniform(-.03, .03); off = .128 / 1.
                b.pole((x + dx, ye, zt(ye) - off), (x + rnd.uniform(-.02, .02), RY + sgn * .01, zt(RY) - off), w, w * rnd.uniform(.82, 1.), 8, 10, rz=h, bend=.018, seed=k, tone=rnd.uniform(.1, .95), flat_top=h * .75); k += 1
            x += rnd.uniform(.195, .25)
        b.obj('hi_rafter_' + tag, wr, C); b = MB(); cs = math.cos(math.atan(SL)); sn = math.sin(math.atan(SL)); q = 0
        for sgn in (-1, 1):
            s = .0
            while s < 3.62:
                w = rnd.uniform(.1, .19); x = x0 - rnd.uniform(0, 1.2)
                while x < x1:
                    L = rnd.uniform(1., 2.3); ym = RY + sgn * (s + w / 2) * cs; ay = (0, sgn * cs, -sn); az = (0, sgn * sn, cs)
                    b.plank((x + L / 2, ym, zt(ym) - .098 + rnd.uniform(-.002, .002)), (1, 0, 0), ay, az, L - .004, w - rnd.uniform(.001, .006), .013, tone=rnd.uniform(0, 1), seed=q); q += 1; x += L
                s += w
        b.obj('hi_board_' + tag, wp, C)
    blk = plain('hi_black', (.01, .01, .01), 1., spots=0, var=0)
    e = .075; mesh_obj('hi_lightblock', [(-6., 0., zt(0.) - e), (6., 0., zt(0.) - e), (6., RY, RZ - e), (-6., RY, RZ - e), (6., 6.6, zt(6.6) - e), (-6., 6.6, zt(6.6) - e)], [(0, 1, 2, 3), (3, 2, 4, 5)], blk, C)

DW, DH, AT = .80, 2.28, 2.4        # 门扇宽高；door_*.jpg 是 2.4×2.4 米的图集：x 0–.8 西扇外面，.8–1.6 东扇外面，1.6–1.94 门槛展开，1.94/2.04 门框，2.14 连楹，2.28–2.4 穿带门闩
def m_atlas(name, tag, bump=.010, dark=1., rough=(0., 1.), sat=1., spec=.16):
    p = f'{OWNT}/{tag}_c.jpg'
    if not os.path.exists(p): return m_wood(name, 'weathered_planks', 2., tint=(.75 * dark, .66 * dark, .6 * dark), sat=.8, rough=(.45, .9), bump=.003, tone=.15, dark=.5)
    t = NT(name); v = t.coord('UV'); col = t.tex(p, v, box=False, ext='EXTEND'); ro = t.tex(f'{OWNT}/{tag}_r.jpg', v, True, False, ext='EXTEND')
    if dark != 1. or sat != 1.: col = t.hsv(col, .5, sat, dark)
    t.set(Base_Color=col, Roughness=t.rng(ro, 0, 1, *rough), Specular_IOR_Level=t.rng(ro, .32, .62, .48, spec)); t.set(Normal=t.bump(t.tex(f'{OWNT}/{tag}_h.png', v, True, False, ext='EXTEND'), bump, 1.)); return t.mat
def _door(C):
    mo, mi = m_atlas('hi_door_out', 'door', dark=.30, sat=.64, spec=.03), m_atlas('hi_door_in', 'door', dark=.20, sat=.60); ir = m_iron(); mf = m_atlas('hi_door_frame_m', 'door', dark=.32, sat=.75)
    def strip(b, c, ax, ay, az, sx, sy, sz, u0, v0=.05, seed=0, mi=0, wob=.0):          # 一根木料：四个面都取图集里 u0 起的竖条，纹理顺长
        n0, f0 = len(b.uv), len(b.f); b.plank(c, ax, ay, az, sx, sy, sz, seed=seed, n=max(1, int(sx / .12)), wob=wob, ch=.004, mi=mi); r = random.Random(seed); uo, vo = r.random() * 5, r.random() * 5; q = b.uv[n0:]; o = []; k = 0
        for f in b.f[f0:]:
            g = q[k:k + len(f)]; k += len(f); mn = min(u for u, _ in g); o += [((u0 + (u - mn)) / AT, (v0 + (v - vo)) / AT) for u, v in g] if len(f) == 4 else [((u0 + .02 + (u - uo) * .3) / AT, (v0 + .02 + (v - vo) * .3) / AT) for u, v in g]
        b.uv[n0:] = o
    b = MB(); strip(b, (0, .283, 2.525), (1, 0, 0), (0, 1, 0), (0, 0, 1), 2.06, .125, .135, 2.145, seed=1, wob=.012)       # 连楹
    for sx in (-1, 1): strip(b, (sx * .785, .0845, Z0 + 1.143), (0, 0, 1), (1, 0, 0), (0, 1, 0), 2.29, .086, .107, 1.945 if sx < 0 else 2.045, seed=2 + sx, wob=.006)
    strip(b, (0, .0845, 2.434), (1, 0, 0), (0, 0, 1), (0, 1, 0), 1.66, .080, .107, 2.145, .3, seed=5, wob=.006); b.obj('hi_door_frame', [mf], C)
    for sx in (-1, 1):
        W_ = sx < 0; b = MB(); ws = [.235, .155, .225, .185] if W_ else [.215, .180, .240, .165]; x = 0.; r = random.Random(3 + sx)
        for i, w in enumerate(ws):                    # 从门轴往外数第几块板。局部 +x 朝门缝，−y 是外面
            gp = (.0012, .0028, .0008, 0)[i]; n = 14; nx = 4; V = []; F = []; UV = []; tilt = r.uniform(-.006, .006); off = r.uniform(-.0022, .0022); cup = r.uniform(-.0022, .0022); T = .037; ncol = nx + 1
            bot = [.0 if k else 0 for k in range(ncol)]
            for face in (0, 1):
                for j in range(n + 1):
                    for k in range(ncol):
                        a = k / nx; px = x + a * (w - gp); pz = DH * j / n; ch = .003 if k in (0, nx) else 0; e = off + tilt * (a - .5) + cup * (1 - (2 * a - 1) ** 2) + .0025 * nz(pz * 1.1, i, k=sx + 3); y = (-T / 2 + ch if face == 0 else T / 2 - ch) + e
                        zz = pz + (.006 * nz(px * 14, 3., k=i) - .004 if j == 0 else 0); V.append((sx * -1 * px if not W_ else px, y, zz)); 
            m = (n + 1) * ncol; uvx = lambda k: (x + k / nx * (w - gp))
            def uv(face, j, k): ux = uvx(k); ux = ux if W_ else DW - ux; return ((ux + (0 if W_ else DW)) / AT, (DH * j / n) / AT)
            for face in (0, 1):
                for j in range(n):
                    for k in range(nx): F.append((face * m + j * ncol + k, face * m + j * ncol + k + 1, face * m + (j + 1) * ncol + k + 1, face * m + (j + 1) * ncol + k)); UV += [uv(face, j, k), uv(face, j, k + 1), uv(face, j + 1, k + 1), uv(face, j + 1, k)]
            nf = n * nx; mis = [0] * nf + [1] * nf
            for k in (0, nx):
                for j in range(n): F.append((j * ncol + k, m + j * ncol + k, m + (j + 1) * ncol + k, (j + 1) * ncol + k)); q = uv(0, j, k); q2 = uv(0, j + 1, k); d = .012 / AT * (1 if k == 0 else -1); UV += [q, (q[0] + d, q[1]), (q2[0] + d, q2[1]), q2]; mis.append(0)
            for j in (0, n):
                for k in range(nx): F.append((j * ncol + k, j * ncol + k + 1, m + j * ncol + k + 1, m + j * ncol + k)); UV += [uv(0, j, k), uv(0, j, k + 1), uv(0, j, k + 1), uv(0, j, k)]; mis.append(1)
            bb = len(b.v); b.v += V; b.f += [tuple(bb + q for q in f) for f in F]; b.uv += UV; b.tone += [.5] * len(F); b.mi += mis; x += w
        for i, z in enumerate((.40, 1.19, 1.98)): strip(b, (sx * -.395, .031, z), (1, 0, 0), (0, 0, 1), (0, 1, 0), .765 - .02 * (i % 2), .068, .026, 2.28, .2 + .7 * i, seed=20 + i, mi=1, wob=.004)       # 穿带
        lf = b.obj(f'hi_leaf_{"W" if W_ else "E"}', [mo, mi], C)
        piv = empty(f'hi_piv{sx}', (sx * .787, .170, Z0 + .022), (0, 0, 0), C); parent(lf, piv); ex = sx * -1; X_ = lambda q: ex * q                                                                   # 局部 x：离门轴 q 米
        # 门轴木、铺首、门环
        H = [tube(f'hi_axle{sx}', [(0, .0, -.018), (0, 0, DH + .05)], .019, mi, C, 10, smooth=False)]
        px, pz = X_(.715), 1.10; H.append(lathe(f'hi_plate{sx}', [(0, .0), (.046, .0), (.0475, .0012), (.045, .0026), (.03, .0034), (.021, .0075), (.012, .0125), (0, .0145)], 28, ir, C, loc=(px, -.0195, pz), rot=(math.pi / 2, 0, 0), wobble=.02, seed=sx + 2)); H.append(tube(f'hi_staple{sx}', [(px - .006, -.018, pz + .001), (px - .006, -.042, pz + .002), (px + .006, -.042, pz + .002), (px + .006, -.018, pz + .001)], .0032, ir, C, 8))
        R_ = .040; H.append(tube(f'hi_ring{sx}', [(px + R_ * math.sin(t), -.0375 + .013 * (1 - math.cos(t)) / 2, pz + .004 - R_ + R_ * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 25)[:-1]], [.0036 + .0006 * math.sin(3 * t) for t in np.linspace(0, 6.28, 24)], plain('hi_ringiron', (.060, .050, .043), .40, .75, spots=.5, scale=40., bump=.0003, bump_scale=140.), C, 8, cyclic=True))
        for nz_, nx_ in ((.40, .08), (.40, .30), (.40, .52), (.40, .70), (1.98, .09), (1.98, .33), (1.98, .50), (1.98, .71)): H.append(lathe(f'hi_nail{sx}', [(0, 0), (.0062, 0), (.0068, .0012), (.004, .0034), (0, .0042)], 10, ir, C, loc=(X_(nx_) + r.uniform(-.008, .008), -.0188, nz_ + r.uniform(-.008, .008)), rot=(math.pi / 2, 0, 0)))
        if sx > 0:                                   # 门闩：留在东扇里侧
            bb = MB(); strip(bb, (X_(.52), .063, 1.16), (1, 0, 0), (0, 0, 1), (0, 1, 0), .62, .048, .030, 2.29, .4, seed=31, wob=.003)
            for q in (.34, .66): strip(bb, (X_(q), .062, 1.16), (0, 0, 1), (1, 0, 0), (0, 1, 0), .155, .07, .058, 2.285, 1.2, seed=int(q * 100), wob=.002)
            H.append(bb.obj('hi_bolt', [mi], C))
        for o in H: parent(o, piv)
        piv.rotation_euler = (0, .0015 * sx, math.radians(95.5) if W_ else math.radians(-93))
    # 门槛：中间踩凹、棱踩圆。贴图是图集里 1.6–1.94 那一条的展开（外立面、顶、内立面）
    def th(u, v):
        x = (u - .5) * 1.504; k = math.exp(-((x + .05) / .40) ** 2); w = .031 * k + .010 * math.exp(-((x - .34) / .16) ** 2) + .003 * nz(x, s=5.) + .002 * nz(x, 2., s=16.); h = .131 - w; rd = .011 + .017 * k; L = [(0., 0.), (0., h - rd)]
        L += [(rd * (1 - math.cos(a)), h - rd + rd * math.sin(a)) for a in (.4, .8, 1.2, 1.57)] + [(.04, h - .0015 * k)] + [(.08 - rd * (1 - math.cos(a)) * .8, h - rd + rd * math.sin(a)) for a in (1.57, 1.2, .8, .4)] + [(.08, h - rd), (.08, 0.)]
        d = [0.]
        for p, q in zip(L, L[1:]): d.append(d[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
        t = v * d[-1]; i = min(len(L) - 2, max(0, int(np.searchsorted(d, t, side='right')) - 1)); e = (t - d[i]) / (d[i + 1] - d[i] + 1e-9); return (x, .04 + L[i][0] + (L[i + 1][0] - L[i][0]) * e, Z0 + L[i][1] + (L[i + 1][1] - L[i][1]) * e - .001)
    ob = grid('hi_threshold', 1, 1, 90, 44, m_atlas('hi_thr', 'door', bump=.010, dark=1., spec=.3), C, th); l = ob.data.uv_layers[0].data; uv = np.empty(len(l) * 2, 'f'); l.foreach_get('uv', uv); uv = uv.reshape(-1, 2); l.foreach_set('uv', np.stack([(1.6 + uv[:, 1] * .34) / AT, (.02 + uv[:, 0] * 1.504) / AT], -1).astype('f').ravel())

def m_iron():
    return bpy.data.materials.get('hi_iron') or plain('hi_iron', (.016, .011, .009), .86, .0, spots=.6, scale=34., bump=.0008, bump_scale=170., spec=.10)

def m_pane():
    """旧玻璃：灰、油膜，四边和下半截更脏；薄片近似，不挡阳光"""
    t = NT('hi_pane'); uv = t.sep(t.coord('UV')); n = t.noise(t.coord('World'), 9., 7., .68); n2 = t.noise(t.coord('World'), 55., 4., .6); e = t.math('MINIMUM', t.math('MINIMUM', uv[0], t.math('SUBTRACT', 1., uv[0])), t.math('MINIMUM', uv[1], t.math('SUBTRACT', 1., uv[1]))); d = t.math('ADD', t.math('MULTIPLY', t.rng(e, 0., .16, .34, .0), t.rng(n, .3, .7, .3, 1.4)), t.math('ADD', t.rng(n, .38, .78, .025, .16), t.rng(uv[1], 0., .5, .08, 0.)), True); d = t.math('MULTIPLY', d, t.rng(n2, .3, .7, .7, 1.2), True); t.t.nodes.remove(t.bsdf)
    def mx(f, x, y): m = t.t.nodes.new('ShaderNodeMixShader'); t.l(f, m.inputs[0]); t.l(x, m.inputs[1]); t.l(y, m.inputs[2]); return m.outputs[0]
    b = t.bump(t.noise(t.coord('World'), 5., 2.), .0015, .35); fr = t.n('ShaderNodeFresnel', IOR=1.5); t.l(b, fr.inputs['Normal']); gl = t.n('ShaderNodeBsdfGlossy', Roughness=.03); t.l(b, gl.inputs['Normal']); tl = t.n('ShaderNodeBsdfTranslucent', Color=(.42, .39, .32, 1)); df = t.n('ShaderNodeBsdfDiffuse', Color=(.34, .31, .25, 1)); md = t.t.nodes.new('ShaderNodeMixShader'); md.inputs[0].default_value = .55; t.l(df.outputs[0], md.inputs[1]); t.l(tl.outputs[0], md.inputs[2])
    t.l(mx(d, mx(t.math('MULTIPLY', fr.outputs[0], 1.6, True), t.n('ShaderNodeBsdfTransparent', Color=(.90, .94, .91, 1)).outputs[0], gl.outputs[0]), md.outputs[0]), t.out.inputs['Surface']); return t.mat
def _windows(C):
    """两樘木窗：樘子、两扇窗、每扇上下两格玻璃，漆皮剥落；插销、风钩；铁栏杆在外侧。灶间东边那扇没关严。"""
    wp = pbr('hi_winpaint', 'wood_peeling_paint_weathered', .85, tint=(1.35, 1.42, 1.18), sat=.42, val=1., rough=(.45, .95), bump=.0016, var=.12, dust=.25, ao=.7); ir = M('iron_rust'); ik = m_iron(); gl = m_pane(); cem = pbr('hi_sill', 'scuffed_cement', 1.1, tint=(.82, .80, .74), sat=.4, rough=(.5, .95), bump=.003, spots=.4, dust=.3)
    for tag, (x0, x1, z0, z1), n in (('kit', KW, 11), ('bed', BW, 13)):
        y = .128; f = .046; xm = (x0 + x1) / 2; H = z1 - z0; B = lambda nm, sz, loc, rot=(0, 0, 0), m=wp, par=None, **k: (lambda o: (parent(o, par) if par else None, o)[1])(box(f'hi_win_{tag}_{nm}', sz, loc, rot, mat=m, c=C, bev=k.get('bev', .003), cuts=k.get('cuts', 2), wobble=k.get('wob', .0015), seed=len(nm) * 7 + ord(nm[0])))
        B('ht', (x1 - x0, .082, f), (xm, y, z1 - f / 2)); B('hb', (x1 - x0, .082, f), (xm, y, z0 + f / 2)); B('jl', (f, .080, H), (x0 + f / 2, y, z0 + H / 2)); B('jr', (f, .080, H), (x1 - f / 2, y, z0 + H / 2))
        iw = (x1 - x0 - 2 * f) / 2; ih = H - 2 * f
        for sg in (-1, 1):                     # 窗扇，合页在外边
            hx = xm + sg * iw; ang = {('kit', 1): -.085, ('kit', -1): .006}.get((tag, sg), .004 * sg); e = empty(f'hi_sash_{tag}{sg}', (hx, y + .012, z0 + f), (0, 0, ang), C); S = lambda nm, sz, loc: B(f'{nm}{sg}', sz, loc, par=e); cx = -sg * iw / 2; st = .040; zm = ih * .60
            S('sa', (st, .032, ih - .004), (-sg * st / 2, 0, ih / 2)); S('sb', (st, .032, ih - .004), (-sg * (iw - st / 2 - .001), 0, ih / 2)); S('st', (iw - .002, .031, st), (cx, 0, ih - st / 2 - .002)); S('sd', (iw - .002, .031, st + .012), (cx, 0, st / 2 + .008)); S('sm', (iw - 2 * st, .026, .024), (cx, 0, zm))
            for k, (a, b_) in enumerate(((st + .014, zm - .012), (zm + .012, ih - st - .002))):
                g = grid(f'hi_glass_{tag}{sg}{k}', iw - 2 * st + .004, b_ - a + .004, 2, 2, gl, C, plane='XZ'); parent(g, e); g.location = (cx, -.004 + .002 * k, (a + b_) / 2); g.rotation_euler = (.004 * sg * (1 - 2 * k), 0, .005 * (k - .5))
                if (tag, sg, k) == ('kit', -1, 0): q = random.Random(3); P = [(cx + .12, -.0065, a + .02), (cx + .05, -.0065, a + .15), (cx - .03, -.0065, a + .24), (cx - .16, -.0065, a + .33)]; ck = plain('hi_crackln', (.55, .56, .54), .3, spots=0); parent(tube('hi_glasscrack', P, .0007, ck, C, 4), e); parent(tube('hi_glasscrack2', [P[1], (cx + .16, -.0065, a + .27), (cx + .20, -.0065, a + .36)], .0006, ck, C, 4), e); tp = plain('hi_oldtape', (.34, .23, .09), .35, spots=.4, var=.1); [parent(box('hi_paneltape', (.055, .0008, .016), (px, .0065, a + pz), (0, ro, 0), mat=tp, c=C, bev=0), e) for px, pz, ro in ((cx + .065, .115, .6), (cx - .01, .225, .7), (cx - .10, .29, .5))]
            # 插销和拉手
            for zz, up in ((.10, 1), (ih - .11, -1)): parent(box(f'hi_bolt_{tag}', (.022, .003, .085), (-sg * (iw - .021), .0175, zz), mat=ik, c=C, bev=.0008), e); parent(tube(f'hi_boltrod_{tag}', [(-sg * (iw - .021), .0235, zz - .06), (-sg * (iw - .021), .0235, zz + .05)], .0036, ik, C, 8, smooth=False), e)
        B('sill_', (x1 - x0 - .004, .118, .022), (xm, .223, z0 - .0095), m=cem, bev=.006, cuts=5, wob=.003)
        for i in range(n):
            xx = x0 + (i + .5) * (x1 - x0) / n + .004 * nz(i * 3.1, 2.); tube(f'hi_bar_{tag}{i}', [(xx, .046, z0 - .03), (xx + .003 * nz(i, 5.), .046 + .003 * nz(i, 7.), (z0 + z1) / 2), (xx, .046, z1 + .03)], .0062, ir, C, 8, smooth=False)
        for zz in (.27, .74): box(f'hi_bar_{tag}_h', (x1 - x0 + .02, .006, .026), (xm, .046, z0 + H * zz), (0, .002, 0), mat=ir, c=C, bev=.0012)
    # 卧室窗帘：花布，拉得不严，中间留一道缝
    m = cloth('hi_bedcloth', path=f'{OWNT}/bedcloth.jpg', trans=.38, weave=900) if os.path.exists(f'{OWNT}/bedcloth.jpg') else cloth('hi_bedcloth', (.62, .42, .38), trans=.4)
    for sg in (-1, 1):
        def cu(u, v, sg=sg): w = .86; s = 1 - v; q = u * w; return ((BW[0] + BW[1]) / 2 + sg * (.045 + .02 * s) + sg * (q + .012 * math.sin(u * 31 + s)) * (.985 + .02 * s), .325 + (.020 + .012 * s) * math.sin(u * 44 + .9 * math.sin(u * 7) + s * .7) + .010 * math.sin(u * 17 + 2) + .006 * nz(u * 6, s * 3, k=sg), 2.36 - s * 1.72)
        grid(f'hi_bed_curtain{sg}', 1, 1, 150, 24, m, C, cu)
    tube('hi_bed_rod', [(BW[0] - .16, .325, 2.372), (BW[1] + .16, .325, 2.366)], .008, M('bamboo'), C, 8)

def _curtain(C):
    """半截旧布帘：拨到门洞南侧，中段被布条勒出一道腰。形状是布料模拟的结果（curtain.npz，work/house_in/cloth_sim.py 算的），贴图 curtain.jpg。"""
    rod = [(-2.062, 1.10, 2.205), (-2.058, 1.45, 2.196), (-2.060, 1.8, 2.193), (-2.064, 2.26, 2.21)]; tube('hi_curtain_rod', rod, .0072, plain('hi_oldbamboo', (.215, .150, .082), .5, spots=.5, scale=14., dust=.3), C, 8)
    for y in (1.105, 2.25): tube('hi_curtain_nail', [(-2.112, y, 2.215), (-2.07, y, 2.196), (-2.052, y, 2.19), (-2.045, y, 2.206)], .0022, M('iron_rust'), C, 6)
    D_ = np.load(f'{OWNT}/curtain.npz'); P = D_['P'].astype('f8'); jt = int(D_['jt']); NV, NU = P.shape[:2]; m = cloth('hi_curtain_m', path=f'{OWNT}/curtain.jpg', trans=.20, weave=1400, sheen=.05)
    nt = m.node_tree; bs = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]; old = bs.inputs['Normal'].links[0].from_socket; uvn = nt.nodes.new('ShaderNodeTexCoord'); n1, n2, ad, bp = nt.nodes.new('ShaderNodeTexNoise'), nt.nodes.new('ShaderNodeTexNoise'), nt.nodes.new('ShaderNodeMath'), nt.nodes.new('ShaderNodeBump')          # 细皱
    for n_, sc, dt in ((n1, 11., 4.), (n2, 34., 5.)): n_.inputs['Scale'].default_value = sc; n_.inputs['Detail'].default_value = dt; n_.inputs['Distortion'].default_value = .8; nt.links.new(uvn.outputs['UV'], n_.inputs['Vector'])
    nt.links.new(n1.outputs[0], ad.inputs[0]); nt.links.new(n2.outputs[0], ad.inputs[1]); nt.links.new(ad.outputs[0], bp.inputs['Height']); nt.links.new(old, bp.inputs['Normal']); bp.inputs['Distance'].default_value = .0030; bp.inputs['Strength'].default_value = .55; nt.links.new(bp.outputs[0], bs.inputs['Normal'])
    ob = grid('hi_curtain', 1, 1, NU - 1, NV - 1, m, C, lambda u, v: tuple(P[int(round((1 - v) * (NV - 1))), int(round(u * (NU - 1)))])); me = ob.data; zt_ = float(P[jt, :, 2].mean()); ob.shape_key_add(name='Basis'); k = ob.shape_key_add(name='sway'); co = np.empty(len(me.vertices) * 3, 'f'); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); q = np.clip((zt_ - .03 - co[:, 2]) / .55, 0, 1) ** 1.6; co[:, 0] += .008 * q; co[:, 1] += .006 * q; k.data.foreach_set('co', co.ravel()); k.slider_min = -1
    d = k.driver_add('value').driver; d.type = 'SCRIPTED'; d.expression = '.55*sin(frame*.047)+.45*sin(frame*.021+1.3)'
    solidify(ob, .0013); subsurf(ob, 1)
    # 布条：贴着腰的外轮廓绕两道，比上下的布都凹进去；朝屋里打个结，留两截头
    B_ = P[jt - 1:jt + 2].reshape(-1, 3); c0 = np.array([B_[:, 0].min() + np.ptp(B_[:, 0]) / 2, B_[:, 1].min() + np.ptp(B_[:, 1]) / 2]); an = np.linspace(0, 2 * math.pi, 73)[:-1]; dr = np.stack([np.cos(an), np.sin(an)], 1); rad = ((B_[:, None, :2] - c0) * dr[None]).sum(-1).max(0); hull = np.stack([(rad * np.cos(an)), (rad * np.sin(an))], 1)
    sp = np.array([(np.roll(rad, i) * np.maximum(0, np.cos(an - np.roll(an, i)))).max() for i in (0,)]); r_ = np.array([min((rad[j] / max(1e-3, math.cos(an[j] - t_)) for j in range(72) if math.cos(an[j] - t_) > .25)) for t_ in an]); r_ = np.convolve(np.r_[r_[-3:], r_, r_[:3]], np.ones(5) / 5, 'same')[3:-3]
    mt = cloth('hi_tie', (.120, .046, .038), trans=.06, weave=900., sheen=.03)
    def band_(nm, dz, tl, ph, wd, off):
        V, F, UV = [], [], []; R5 = (-1, -.5, 0, .5, 1)
        for i in range(73):
            j = i % 72; t_ = an[j]; w_ = wd * (1 + .16 * nz(math.cos(t_) * 1.7, math.sin(t_) * 1.7, k=int(ph * 9)))
            for e in R5: rr = r_[j] + off + .0014 * (1 - e * e) + .0010 * nz(math.cos(t_) * 4, math.sin(t_) * 4, e, k=3); V.append((c0[0] + rr * math.cos(t_), c0[1] + rr * math.sin(t_), zt_ + dz + tl * math.sin(t_ + ph) + e * w_ / 2 + .0016 * nz(t_ * 2.2, e * 2, k=int(ph * 5))))
        for i in range(72):
            for e in range(4): F.append((i * 5 + e, (i + 1) * 5 + e, (i + 1) * 5 + e + 1, i * 5 + e + 1)); UV += [(i / 72, e / 4), ((i + 1) / 72, e / 4), ((i + 1) / 72, (e + 1) / 4), (i / 72, (e + 1) / 4)]
        o = mesh_obj(nm, V, F, mt, C, True, UV); solidify(o, .0011); subsurf(o, 1)
    band_('hi_tie1', .001, .004, .4, .0150, .0006); band_('hi_tie2', .004, -.007, 1.3, .0125, .0021)
    ka = .62; kj = int(ka / (2 * math.pi) * 72); kr = r_[kj] + .006; K_ = Vector((c0[0] + kr * math.cos(ka), c0[1] + kr * math.sin(ka), zt_ + .002)); T_ = Vector((-math.sin(ka), math.cos(ka), 0)); N_ = Vector((math.cos(ka), math.sin(ka), 0))
    for i, (u_, w_, n_, sx, sy, sz) in enumerate(((0, 0, .001, .0085, .0068, .0098), (-.0085, .0045, -.001, .0085, .0052, .0062), (.0085, .0030, -.001, .0080, .0050, .0058))):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.)
        for v in bm.verts: c_ = v.co.copy(); g_ = 1 + .30 * nz(c_.x * 1.9, c_.y * 1.9, c_.z * 1.9, k=i + 2) + .10 * math.sin(c_.z * 7 + c_.x * 5); v.co = T_ * (c_.x * sx * g_) + N_ * (c_.y * sy * g_) + Vector((0, 0, c_.z * sz * g_))
        o = from_bm(f'hi_knot{i}', bm, mt, C, True); o.location = K_ + T_ * u_ + N_ * n_ + Vector((0, 0, w_))
    for i, (sg, L_, tw_) in enumerate(((-1, .082, .9), (1, .060, -1.2))):
        def tail(u, v, sg=sg, L_=L_, tw_=tw_): s_ = 1 - v; a_ = ka + tw_ * s_ + .5 * sg; wv = Vector((-math.sin(a_), math.cos(a_), 0)); c_ = K_ + T_ * (sg * (.004 + .016 * s_ + .006 * math.sin(s_ * 4))) + N_ * (.004 + .007 * math.sin(s_ * 2.6)) + Vector((0, 0, -.004 - L_ * s_)); return tuple(c_ + wv * ((u - .5) * (.0135 + .003 * nz(s_ * 3, k=i))) + N_ * (.0022 * math.sin(u * 5 + s_ * 6)) + Vector((0, 0, .004 * (u - .5) * (1 if s_ > .9 else 0) * sg)))
        o = grid(f'hi_tail{i}', 1, 1, 5, 14, mt, C, tail); solidify(o, .0011); subsurf(o, 1)
    yb = B_[:, 1].min(); xb = float(B_[B_[:, 1].argmin(), 0]); o = grid('hi_tienail_strip', 1, 1, 10, 3, mt, C, lambda u, v: (xb + (-2.092 - xb) * u, yb + .004 - .030 * u, zt_ + .004 + .016 * u + (v - .5) * .013 * (1 - .5 * u))); solidify(o, .0011); tube('hi_tienail', [(-2.112, yb - .026, zt_ + .021), (-2.078, yb - .026, zt_ + .026)], .0019, M('iron_rust'), C, 6, smooth=False)

WALLP = {'W': lambda u, z, o: (-2.10 + o, u, z), 'S': lambda u, z, o: (u, .24 + o, z), 'E': lambda u, z, o: (2.10 - o, u, z), 'N': lambda u, z, o: (u, 6.36 - o, z), 'kW': lambda u, z, o: (-5.76 + o, u, z), 'kE': lambda u, z, o: (-2.28 - o, u, z)}
WROT = {'W': math.pi / 2, 'S': math.pi, 'E': -math.pi / 2, 'N': 0., 'kW': math.pi / 2, 'kE': -math.pi / 2}       # 局部 −y 朝屋里、x 向右、z 向上
def onw(ob, w, u, z, o=.0, tilt=0.): ob.location = WALLP[w](u, z, o); ob.rotation_euler = (Matrix.Rotation(WROT[w], 3, 'Z') @ Matrix.Rotation(tilt, 3, 'Y')).to_euler(); return ob
def wire(C, w, pts, mat, seed=0, clip=.19, r=.0019, off=.0045):
    """贴墙走的双芯线：两股并着，略有起伏，隔十几厘米一个铝片卡；pts=[(沿墙坐标, 高)]"""
    q = random.Random(seed); P = []; D = []
    for (a, b) in zip(pts, pts[1:]):
        L = math.dist(a, b); n = max(2, int(L / .035)); dx, dz = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        for i in range(n + (b is pts[-1])): t = i / n; k = .0032 * nz(a[0] + t * L * 2.3, a[1], k=seed) + .0045 * math.sin(math.pi * ((t * L / clip) % 1)) * nz(t * L * 5., 1., k=seed + 1); P.append((a[0] + (b[0] - a[0]) * t - dz * k, a[1] + (b[1] - a[1]) * t + dx * k)); D.append((-dz, dx))
    for sg in (-1, 1): tube('hi_wire', [WALLP[w](u + sg * r * .95 * d[0], z + sg * r * .95 * d[1], off + .003 * abs(nz(u * 3, z * 3, k=seed + 4))) for (u, z), d in zip(P, D)], r, mat, C, 6)
    b = MB(); acc = q.uniform(.03, .12)
    for (p0, p1), d in zip(zip(P, P[1:]), D):
        acc += math.dist(p0, p1)
        if acc > clip * q.uniform(.8, 1.25): acc = 0; c = WALLP[w](p0[0], p0[1], off + .0012); n = Vector(WALLP[w](0, 0, 1)) - Vector(WALLP[w](0, 0, 0)); ax = Vector(WALLP[w](d[0], d[1], 0)) - Vector(WALLP[w](0, 0, 0)); b.plank(c, ax, n.cross(ax), n, .0125, .0045, .0050, ch=.0008)
    if b.v: b.obj('hi_clip', [M('alu')], C)
def m_ivory(name, col, rough=.42, dirt=.5):
    """发黄的老塑料、胶木：边角和缝里积黑"""
    t = NT(name); o = t.coord('Object'); n = t.noise(o, 60., 6., .65); c = t.mix(t.rng(n, .35, .75, 0., dirt), col, tuple(k * .42 for k in col)); c = mats._ao(t, c, .8, .012); t.set(Base_Color=c, Roughness=t.rng(t.noise(o, 25.), .3, .7, rough - .1, rough + .12)); return t.mat
def _elec(C):
    ww = plain('hi_wire_w', (.40, .375, .31), .55, spots=.35, scale=40., dust=.25); wk = plain('hi_wire_k', (.16, .125, .08), .5, spots=.5, scale=40., dust=.3); iv, bk = m_ivory('hi_ivory', (.50, .43, .29)), m_ivory('hi_bakelite', (.050, .030, .020), .32, .3); por = plain('hi_porcelain', (.60, .575, .50), .22, spots=.25, scale=30., ao=.5); wd = m_wood('hi_eboard', 'old_planks_02', 1.1, tint=(.55, .42, .32), rough=(.5, .9), bump=.001)
    # 堂屋：东头进线 → 闸刀 → 门楣上方往西 → 西墙 → 拉线开关、插座；另一路上梁接灯
    wire(C, 'S', [(1.56, 2.74), (1.60, 2.10)], ww, 1); wire(C, 'S', [(1.66, 2.10), (1.67, 2.705), (.2, 2.690), (-1.2, 2.716), (-2.092, 2.704)], ww, 2, .24); wire(C, 'W', [(.246, 2.704), (1.2, 2.690), (2.195, 2.712), (2.200, 2.03)], ww, 3, .21); wire(C, 'W', [(2.21, 2.712), (3.272, 2.700), (3.284, 4.20)], ww, 4, .25); wire(C, 'W', [(2.232, 1.988), (2.612, 1.980), (2.620, 1.385)], ww, 5, .15)
    b = MB(); b.plank((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), .25, .17, .018, seed=3, ch=.003); o = b.obj('hi_fuseboard', [wd], C); onw(o, 'S', 1.62, 1.965, .010, .02)
    for nm, sz, lc, mt, bv in (('base', (.062, .020, .150), (-.030, -.019, 0), por, .006), ('cap1', (.056, .024, .062), (-.030, -.038, .034), bk, .010), ('cap2', (.056, .024, .050), (-.030, -.038, -.036), bk, .010), ('knob', (.010, .040, .014), (-.030, -.062, .036), bk, .004), ('fuse', (.040, .030, .075), (.045, -.024, .02), por, .008)): q = box('hi_knife_' + nm, sz, (0, 0, 0), mat=mt, c=C, bev=bv, seg=3); parent(q, o); q.location = lc
    def lath(nm, prof, mt, w, u, z, o0=0.): x = lathe(nm, prof, 40, mt, C); x.rotation_euler = (Matrix.Rotation(WROT[w], 3, 'Z') @ Matrix.Rotation(math.pi / 2, 3, 'X')).to_euler(); x.location = WALLP[w](u, z, o0); return x
    lath('hi_sw_base', [(0, 0), (.040, 0), (.041, .004), (.039, .013), (.034, .016), (0, .016)], wd, 'W', 2.205, 1.990); lath('hi_sw', [(0, .016), (.0265, .016), (.0275, .019), (.0272, .030), (.0235, .037), (.014, .041), (.012, .0405), (0, .0405)], iv, 'W', 2.205, 1.990)
    st = [(-2.10 + .034, 2.200, 1.966)] + [(-2.10 + .034 - .020 * min(1, k / 5) + .003 * nz(k * .4), 2.196 + .008 * nz(k * .3, 2.) - .002 * k * .3, 1.966 - k * .052) for k in range(1, 14)]; tube('hi_sw_string', st, .0011, plain('hi_string', (.33, .28, .20), .95, spots=.4), C, 5); e = st[-1]; lathe('hi_sw_bead', [(0, -.012), (.0045, -.010), (.0062, -.003), (.0050, .006), (.0015, .010), (0, .010)], 14, bk, C, loc=(e[0], e[1], e[2] - .008))
    def sock(w, u, z, mt, tilt=0., k=0):
        b = box(f'hi_sock{k}', (.086, .034, .086), (0, 0, 0), mat=mt, c=C, bev=.005, seg=3); onw(b, w, u, z, .017, tilt); f = box(f'hi_sockf{k}', (.082, .006, .082), (0, 0, 0), mat=mt, c=C, bev=.003, seg=3); parent(f, b); f.location = (0, -.019, 0); dk = plain('hi_hole', (.012, .011, .010), .8)
        for (x, zz, sx, sz, r_) in ((-.0085, .017, .0022, .0075, .0), (.0085, .017, .0022, .0075, .0), (-.0095, -.020, .0024, .0085, .5), (.0095, -.020, .0024, .0085, -.5), (0, -.006, .0024, .0085, 0)): h = box(f'hi_sockh{k}', (sx, .0016, sz), (0, 0, 0), mat=dk, c=C, bev=0); parent(h, b); h.location = (x, -.0216, zz); h.rotation_euler = (0, r_, 0)
        for x in (-.030, .030): h = lathe(f'hi_socks{k}', [(0, 0), (.0022, 0), (.0018, .0012), (0, .0014)], 10, M('iron_rust'), C); parent(h, b); h.location = (x, -.0215, 0); h.rotation_euler = (math.pi / 2, 0, 0)
        return b
    sock('W', 2.620, 1.335, iv, .035, 0); ik = m_ivory('hi_ivory_k', (.33, .25, .13), .35, .7); wire(C, 'kW', [(.30, 2.32), (1.96, 2.300), (1.965, 1.47)], wk, 7, .2); wire(C, 'kW', [(1.99, 2.302), (3.1, 2.33), (3.22, 3.4)], wk, 8, .26); sock('kW', 1.965, 1.42, ik, -.02, 1)
    # 灯泡：花线绞着垂下来，胶木灯头，泡上一层灰
    for tag, x, y, zb, bw in (('hall', -.06, 3.34, 2.36, .013), ('kit', -3.86, 2.93, 1.955, .02)):
        zz = zt(y) - .33
        for k in (0, 1): tube(f'hi_cord_{tag}{k}', [(x + .0026 * math.cos(i * .85 + k * math.pi) + bw * math.sin(i * .021) + .004 * nz(i * .05), y + .0026 * math.sin(i * .85 + k * math.pi), zz + (zb + .058 - zz) * i / 200) for i in range(201)], .0019, plain('hi_cord_m', (.30, .22, .13), .85, spots=.4) if tag == 'hall' else wk, C, 5)
        tube(f'hi_cordtie_{tag}', [(x + .02 * math.cos(t), y + .012 * math.sin(t * 1.3), zz + .02 + .006 * t) for t in np.linspace(0, 14, 40)], .0019, wk, C, 5)
        lathe(f'hi_lampholder_{tag}', [(.0030, .074), (.0085, .072), (.0125, .064), (.0150, .050), (.0185, .046), (.0195, .030), (.0190, .012), (.0205, .010), (.0205, .000), (.0185, -.002), (.0150, -.002), (0, -.002)], 28, bk, C, loc=(x, y, zb), rot=(.02, .03, 0))
        t = NT(f'hi_bulb_{tag}'); n = t.noise(t.coord('Object'), 40., 6., .65); up = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]; du = t.math('ADD', t.rng(n, .3, .7, .20 if tag == 'hall' else .09, .50 if tag == 'hall' else .30), t.rng(up, -.1, .9, 0., .45 if tag == 'hall' else .22), True); t.t.nodes.remove(t.bsdf); mx = lambda f, a, b_: (lambda m: (t.l(f, m.inputs[0]) if hasattr(f, 'node') else setattr(m.inputs[0], 'default_value', f), t.l(a, m.inputs[1]), t.l(b_, m.inputs[2]), m.outputs[0])[-1])(t.t.nodes.new('ShaderNodeMixShader'))
        fr = t.n('ShaderNodeFresnel', IOR=1.5).outputs[0]; g = mx(t.math('MULTIPLY', fr, 1.5, True), t.n('ShaderNodeBsdfTransparent', Color=(.93, .92, .88, 1)).outputs[0], t.n('ShaderNodeBsdfGlossy', Roughness=.03).outputs[0]); t.l(mx(du, g, t.n('ShaderNodeBsdfDiffuse', Color=(.42, .39, .33, 1) if tag == 'hall' else (.30, .23, .14, 1)).outputs[0]), t.out.inputs['Surface'])
        lathe(f'hi_bulb_{tag}', [(0, -.104), (.012, -.102), (.022, -.095), (.0285, -.083), (.0302, -.070), (.0280, -.055), (.0215, -.038), (.0155, -.022), (.0135, -.008), (.0135, 0)], 36, t.mat, C, loc=(x, y, zb), rot=(.02, .03, 0)); f = plain('hi_filament', (.25, .24, .22), .4, .8); lathe(f'hi_stem_{tag}', [(.004, 0), (.004, -.02), (.0022, -.038), (0, -.040)], 10, por, C, loc=(x, y, zb)); tube(f'hi_fil_{tag}', [(x - .011, y, zb - .062), (x - .006, y + .002, zb - .058), (x, y, zb - .063), (x + .006, y - .002, zb - .058), (x + .011, y, zb - .062)], .0005, f, C, 4)
        for sx in (-1, 1): tube(f'hi_filw_{tag}', [(x + sx * .002, y, zb - .036), (x + sx * .008, y, zb - .05), (x + sx * .011, y, zb - .062)], .0004, f, C, 4)

def _nails(C):
    """旧钉子、挂钩：墙上零星几颗，有的挂着一截绳子"""
    r = random.Random(9); ir = M('iron_rust'); rp = M('rope')
    for w, u, z in (('W', 2.98, 1.52), ('W', 4.35, 1.88), ('W', 5.3, 1.70), ('W', 4.9, 2.18), ('S', -1.35, 1.78), ('S', -1.72, 1.66), ('S', 1.18, 1.72), ('S', 1.95, 1.60), ('E', 2.2, 1.85), ('E', 3.9, 1.72), ('E', 1.5, 1.60), ('N', 1.85, 2.10), ('N', -1.95, 1.72), ('kW', 1.75, 1.95), ('kW', 3.3, 1.88), ('kW', 4.9, 1.7), ('kE', 1.0, 1.7)):
        L = r.uniform(.016, .034); a = WALLP[w](u, z, -.004); b_ = WALLP[w](u + r.uniform(-.004, .004), z + r.uniform(.002, .010), L); tube('hi_nail', [a, b_], .0013, ir, C, 6, smooth=False); h = lathe('hi_nailhd', [(0, 0), (.0036, .0002), (.0034, .0010), (0, .0013)], 9, ir, C, loc=b_); h.rotation_euler = (Matrix.Rotation(WROT[w], 3, 'Z') @ Matrix.Rotation(math.pi / 2, 3, 'X')).to_euler()
        if r.random() < .3: Lr = r.uniform(.05, .22); p0 = Vector(WALLP[w](u, z, L * .7)); q0 = Vector(WALLP[w](u, z, .004)); tube('hi_nailrope', [p0 + Vector((0, 0, .003)), p0 - Vector((0, 0, .01)), q0 + Vector((0, 0, -Lr * .5)), q0 + Vector((.004, .006, -Lr))], .0015, rp, C, 5)

def _webs(C):
    """塌灰和蛛网：梁下挂的灰条、墙角几片半透明的网"""
    r = random.Random(21); m = plain('hi_dustline', (.20, .19, .165), 1., spots=.3); V = []; cu = bpy.data.curves.new('hi_dustlines', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 1.; cu.bevel_resolution = 1
    def ln(P, rd):
        s_ = cu.splines.new('POLY'); s_.points.add(len(P) - 1)
        for i, p in enumerate(P): s_.points[i].co = (*p, 1); s_.points[i].radius = rd * (1 + .8 * abs(nz(i * .7, rd * 900.)))
    for k in range(150):
        kit = r.random() < .45; x = r.uniform(-5.6, -2.4) if kit else r.uniform(-2.05, 2.05); y = r.choice([r.uniform(.26, .9), r.uniform(5.6, 6.32), r.uniform(.3, 6.2)]); z = zt(y) - r.choice([.16, .30]); L = r.expovariate(1 / .07) + .02; dr = r.uniform(-.01, .01); ln([(x + dr * t * t + .004 * nz(t * 3, k), y + .003 * nz(t * 3, k + 50), z - L * t) for t in np.linspace(0, 1, 7)], r.uniform(.0004, .0011))
    for (cx, cy, sx, sy) in ((-2.10, .24, 1, 1), (2.10, .24, -1, 1), (-2.10, 6.36, 1, -1), (2.10, 6.36, -1, -1), (-5.76, .24, 1, 1), (-5.76, 6.36, 1, -1)):
        z0 = zt(cy) - .14
        for k in range(9): a, b_ = r.uniform(.03, .36) * r.choice([1, .4]), r.uniform(.03, .32); zz = z0 - r.uniform(0, .26); zd = r.uniform(-.12, .12); sg_ = r.uniform(.0, .05); ln([tuple(Vector((cx + sx * a * (1 - t), cy + sy * b_ * t, zz + zd * t - sg_ * 4 * t * (1 - t)))) for t in np.linspace(0, 1, 9)], r.uniform(.00018, .00042))
    ob = bpy.data.objects.new('hi_dustlines', cu); cu.materials.append(m); link(ob, C)

def _webcards(C):
    """角落和檩条下的旧蛛网：几张下垂的半透明灰片，贴图 web.png（u、v 两条边贴着两面墙）"""
    p = f'{OWNT}/web.png'
    if not os.path.exists(p): return
    t = NT('hi_web'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = mats.img(p); x.extension = 'CLIP'; t.l(t.coord('UV'), x.inputs[0]); t.set(Base_Color=(.155, .145, .125, 1), Roughness=1., Specular_IOR_Level=0., Alpha=t.math('MULTIPLY', x.outputs['Alpha'], .85)); r = random.Random(4)
    def card(P0, e1, e2, dn, sd):
        P0, e1, e2, dn = map(Vector, (P0, e1, e2, dn)); f = r.random() < .5
        def fn(u, v): a, b = u, v; return tuple(P0 + e1 * a + e2 * b + dn * (4 * a * b * (.7 + .5 * nz(a * 3, b * 3, k=sd))) + Vector((nz(a * 5, b * 5, k=sd), nz(a * 5, b * 5, k=sd + 1), nz(a * 5, b * 5, k=sd + 2))) * .010)
        o = grid(f'hi_webcard{sd}', 1, 1, 12, 12, t.mat, C, fn)
        if f:
            l = o.data.uv_layers[0].data
            for q in l: q.uv = (q.uv.y, q.uv.x)
    k = 0
    for cx, cy, sx, sy in ((-2.10, .24, 1, 1), (2.10, .24, -1, 1), (-2.10, 6.36, 1, -1), (2.10, 6.36, -1, -1), (-5.76, .24, 1, 1), (-5.76, 6.36, 1, -1)):
        zt_ = zt(cy) - .13
        for q in range(3): a, b = r.uniform(.18, .46), r.uniform(.16, .42); z = zt_ - r.uniform(.05, .42); card((cx + sx * .004, cy + sy * .004, z), (sx * a, 0, r.uniform(-.05, .08)), (0, sy * b, r.uniform(-.05, .08)), (0, 0, -r.uniform(.05, .13)), k); k += 1
        card((cx + sx * .004, cy + sy * .012, zt_ - .02), (sx * r.uniform(.4, .8), sy * .02, 0), (0, sy * .03, -r.uniform(.10, .22)), (0, sy * .05, 0), k); k += 1
    for x, y in ((-1.1, .42), (.7, .42), (1.5, 6.2), (-.6, 6.2), (-4.6, .42), (-3.1, 6.2)): z = zt(y) - .30; card((x, y, z), (r.uniform(.25, .5), 0, .01), (0, (-1 if y > 3 else 1) * -.14, r.uniform(-.06, .02)), (0, 0, -.06), k); k += 1

def _debris(C):
    """地上的碎屑：土粒、草屑、枯叶渣、瓜子壳；墙根、门口、桌边多。阳光斜照时一粒一条影子。"""
    r = np.random.default_rng(12); P = []; K = []
    def zone(n, x0, x1, y0, y1, k): P.extend(np.stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n)], 1).tolist()); K.extend([k] * n)
    def edge(n, a, b, nrm, k, sg=.05):
        t = r.random(n); d = np.abs(r.normal(0, sg, n)) + .006; P.extend([(a[0] + (b[0] - a[0]) * q + nrm[0] * e, a[1] + (b[1] - a[1]) * q + nrm[1] * e) for q, e in zip(t, d)]); K.extend([k] * n)
    zone(210, -1.6, .9, .28, 3.0, 0); zone(26, -1.4, .9, .3, 2.8, 1); zone(9, -.9, .8, .26, 1.6, 2); zone(70, -1.2, 1.2, 2.9, 5.0, 0); zone(34, -.9, .8, 4.2, 5.1, 3); zone(120, -5.0, -2.5, .5, 2.9, 0); zone(44, -4.6, -2.6, 1.0, 2.9, 1); zone(14, -4.4, -2.7, 1.2, 2.8, 2)
    for a, b, n in (((-2.1, .3), (-2.1, 1.2), (1, 0)), ((-2.1, 2.2), (-2.1, 6.3), (1, 0)), ((2.1, .3), (2.1, 6.3), (-1, 0)), ((-2.0, .24), (-.9, .24), (0, 1)), ((.9, .24), (2.0, .24), (0, 1)), ((-2, 6.36), (2, 6.36), (0, -1)), ((-5.76, .3), (-5.76, 6.3), (1, 0)), ((-.74, .135), (.74, .135), (0, 1))): L = math.dist(a, b); edge(int(60 * L), a, b, n, 0); edge(int(8 * L), a, b, n, 1); edge(int(2 * L) + 1, a, b, n, 2)
    mats4 = [plain('hi_crumb', (.21, .18, .135), .95, var=.5, spots=.4), plain('hi_straw', (.36, .27, .13), .7, var=.4), plain('hi_leafbit', (.15, .085, .045), .75, var=.5, spots=.5, scale=90.), plain('hi_shell', (.42, .38, .30), .6, var=.35)]; src = [[], [], [], []]
    for k in range(5):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=.0015 * (1 + .38 * k)); jitter(bm, .0016, 420., k); [setattr(v.co, 'z', max(v.co.z * .75, -.0009)) for v in bm.verts]; src[0].append(from_bm(f'hi_crumb{k}', bm, mats4[0], C, True))
    for k in range(3): src[1].append(tube(f'hi_straw{k}', [(-.011 - .004 * k, 0, .0006), (0, .0012 * (k - 1), .0016), (.012 + .003 * k, .001, .0007)], .00055, mats4[1], C, 4))
    for k in range(3): src[2].append(grid(f'hi_lbit{k}', 1, 1, 7, 6, mats4[2], C, lambda u, v, k=k: ((u - .5) * (.016 + .005 * k) * (1 + 1.1 * nz(v * 3.1, u * .8, k=k + 3)) + .003 * nz(v * 9, k=k), (v - .5) * (.011 + .004 * k) * (1 + 1.2 * nz(u * 2.7, v * .6, k=k + 8)) + .0025 * nz(u * 8, 2., k=k), .0010 + .0055 * abs(v - .5 + .3 * nz(u * 2, k=k)) + .0022 * abs(nz(u * 5, v * 5, k=k)))))
    for k in range(2): src[3].append(grid(f'hi_shell{k}', 1, 1, 6, 4, mats4[3], C, lambda u, v, k=k: ((u - .5) * .0125, (v - .5) * .0062 * math.sin(math.pi * min(.97, max(.05, u))) ** .6, .0008 + (.0018 if k else .0004) + (1 if k else -1) * .0022 * ((v - .5) ** 2 * 4 - .5) * math.sin(math.pi * u))))
    P = np.array(P); K = np.array(K)
    for k in range(4): q = P[K == k]; n = len(q); pts = np.array([(x, y, floor_z(x, y) + .0008) for x, y in q]); scatter(f'hi_debris{k}', src[k], pts, C, np.stack([r.normal(0, .12, n), r.normal(0, .12, n), r.uniform(0, 6.28, n)], 1), np.clip(r.lognormal(-.12 if k else -.25, .45, n), .35, 2.6), seed=k)
    # 剥落底下的墙脚：掉下来的灰皮碎片和渣
    fm = NT('hi_flake'); fo = fm.coord('World'); fc = fm.mix(fm.rng(fm.noise(fo, 60., 5., .65), .3, .7, 0, 1), (.36, .34, .295), (.56, .54, .49)); fm.set(Base_Color=fc, Roughness=.95, Specular_IOR_Level=.15, Normal=fm.bump(fm.noise(fo, 420., 3.), .0008, .8)); fl = []
    for k in range(7):
        q = random.Random(60 + k); m_ = q.randint(5, 8); R_ = .0055 + .0021 * k; an = sorted(q.uniform(0, 6.283) for _ in range(m_)); ring = [(R_ * q.uniform(.55, 1.25) * math.cos(a), R_ * q.uniform(.45, 1.1) * math.sin(a)) for a in an]; h_ = q.uniform(.0016, .0042); V = [(x, y, 0) for x, y in ring] + [(x * q.uniform(.80, .97), y * q.uniform(.80, .97), h_ * q.uniform(.7, 1.2)) for x, y in ring]
        fl.append(mesh_obj(f'hi_flk{k}', V, [tuple(range(m_ - 1, -1, -1)), tuple(range(m_, 2 * m_))] + [(i, (i + 1) % m_, m_ + (i + 1) % m_, m_ + i) for i in range(m_)], fm.mat, C))
    gr = []
    for k in range(4): bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=.0017 * (1 + .45 * k)); jitter(bm, .0019, 380., k + 9); [setattr(v.co, 'z', max(v.co.z * .8, -.0007)) for v in bm.verts]; gr.append(from_bm(f'hi_grit{k}', bm, fm.mat, C, False))
    PF, PG = [], []
    for (x0, y0, nx, ny, half, n) in ((-2.10, 2.72, 1, 0, .52, 1.), (2.10, 5.05, -1, 0, .85, .9), (1.85, 6.36, 0, -1, .34, .6), (-1.36, .24, 0, 1, .32, .7), (1.5, .24, 0, 1, .5, .6), (-5.76, 1.10, 1, 0, .4, .5), (-5.76, 5.4, 1, 0, .45, .4), (-2.10, 5.95, 1, 0, .35, .4)):
        for lst, cnt, sp in ((PF, int(46 * n), .050), (PG, int(210 * n), .062)):
            t = np.clip(r.normal(0, .5, cnt), -1.15, 1.15) * half; d = np.abs(r.normal(0, sp, cnt)) + .006; lst += [(x0 + nx * e - ny * q, y0 + ny * e + nx * q) for q, e in zip(t, d)]
    for nm, src_, PP, sz in (('hi_flakes', fl, PF, .30), ('hi_grits', gr, PG, .42)): n = len(PP); scatter(nm, src_, np.array([(x, y, floor_z(x, y) + .0006) for x, y in PP]), C, np.stack([r.normal(0, .16, n), r.normal(0, .16, n), r.uniform(0, 6.28, n)], 1), np.clip(r.lognormal(-.15, sz, n), .4, 2.2), seed=3)
    # 抵门的半块砖：断口参差、缺两个角、棱上磕缺、有砂眼，沾着水泥和泥
    t = NT('hi_brick_m'); o = t.coord('Object'); n = t.noise(o, 22., 7., .68); n2 = t.noise(o, 150., 5., .72); vo = t.n('ShaderNodeTexVoronoi', Vector=o, Scale=210.).outputs['Distance']; vp = t.n('ShaderNodeTexVoronoi', Vector=o, Scale=74.).outputs['Distance']; pit = t.math('MULTIPLY', t.rng(vp, .10, .22, 1., 0.), t.rng(t.noise(o, 31., 3.), .48, .60, 0., 1.))
    c = t.mix(t.rng(n, .3, .7, 0, 1), (.150, .068, .043), (.215, .118, .080)); c = t.mix(t.rng(n2, .5, .75, 0, .6), c, (.095, .058, .042)); c = t.mix(t.rng(t.noise(o, 9., 5.), .53, .62, 0, .8), c, (.26, .245, .215)); c = t.mix(t.math('MULTIPLY', pit, .75), c, (.035, .024, .018)); c, ro = mats._dust(t, c, t.rng(n2, .3, .7, .85, 1.), .4)
    hh = t.math('SUBTRACT', t.math('ADD', t.math('MULTIPLY', n2, .8), t.math('ADD', t.math('MULTIPLY', n, .6), t.math('MULTIPLY', vo, .5))), t.math('MULTIPLY', pit, 1.3)); t.set(Base_Color=c, Roughness=ro, Specular_IOR_Level=.15, Normal=t.bump(hh, .0032, 1.))
    for x, y, a, sd in ((.80, 1.045, .35, 1), (-.93, 1.02, -.2, 2)):
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=25, use_grid_fill=True); q = random.Random(sd * 5); D_ = Vector((.126, .108, .051))
        cuts_ = [(Vector((sx_ * q.uniform(.6, 1), sy_ * q.uniform(.6, 1), q.uniform(.5, 1.2) * sz_)).normalized(), q.uniform(.0070, .0125)) for sx_, sy_, sz_ in ((-1, 1, 1), (-1, -1, 1), (1, -1, 1))]; dents = []
        for _ in range(26): ax = q.randrange(3); P_ = [q.choice((-.5, .5)) if k != ax else q.uniform(-.5, .5) for k in range(3)]; dents.append((Vector((P_[0] * D_.x, P_[1] * D_.y, P_[2] * D_.z)), q.uniform(.004, .013), q.uniform(.2, .6)))
        for v in bm.verts:
            p = Vector((v.co.x * D_.x, v.co.y * D_.y, v.co.z * D_.z)); u0 = v.co.x
            for nn_, off in cuts_: e = sum(abs(nn_[k]) * D_[k] / 2 for k in range(3)) - off + .0022 * nz(p.x * 90, p.y * 90, p.z * 90, k=sd); w_ = p.dot(nn_) - e; p = p - nn_ * w_ if w_ > 0 else p
            for c0, rd, dp in dents:
                L = (p - c0).length
                if L < rd: p = p * (1 - (1 - L / rd) * dp * .16)
            if u0 > .15: p.x += (u0 - .15) / .35 * (.019 * nz(v.co.y * 2.3, v.co.z * 1.7, k=sd) + .009 * nz(v.co.y * 7, v.co.z * 6, k=sd + 3) + .004 * nz(v.co.y * 21, v.co.z * 17, k=sd + 4))
            p += Vector((nz(p.x * 70, p.y * 70, p.z * 70, k=sd), nz(p.x * 70, p.y * 70, p.z * 70, k=sd + 1), nz(p.x * 70, p.y * 70, p.z * 70, k=sd + 2))) * .0013; v.co = p
        ob = from_bm(f'hi_brick{sd}', bm, t.mat, C, True); ob.data.set_sharp_from_angle(angle=math.radians(42)); place(ob, (x, y, floor_z(x, y) + .0250), (0, .01, a))

def _portals(C):
    light.portal('portal_door', (0, .0, Z0 + 1.125), (math.pi / 2, 0, 0), 1.5, 2.25)
    light.portal('portal_kit', ((KW[0] + KW[1]) / 2, .02, (KW[2] + KW[3]) / 2), (math.pi / 2, 0, 0), KW[1] - KW[0], KW[3] - KW[2])
    light.portal('portal_bed', ((BW[0] + BW[1]) / 2, .02, (BW[2] + BW[3]) / 2), (math.pi / 2, 0, 0), BW[1] - BW[0], BW[3] - BW[2])

def build():
    random.seed(7); C = coll('house_in')
    for f in (_floors, _walls, _roof, _door, _windows, _curtain, _elec, _nails, _webs, _webcards, _debris, _portals): f(C)
