"""hall：堂屋里的家具和东西。八仙桌（桌面是全片第一个特写）、长凳、桌上的东西、北墙条案和中堂、西墙奖状镜框、东墙杂物、门口零碎。
约定：木件都用 rbox/sweep 自己带 UV（米），u 顺木纹；桌面单独一张 2048 贴图。"""
from lib.core import *
from lib import mats
from lib.mats import M, NT, pbr, plain, picture, cloth
T = OWN + '/hall'
FZ = .15                                            # 屋里地面
TX, TY, TZ = -.05, 3.75, .97                        # 八仙桌中心、桌面高
C = None
rad = math.radians
_mc = {}
def mm(key, fn):
    m = _mc.get(key)
    if m is not None:
        try: m.name; return m
        except ReferenceError: pass
    m = fn(); _mc[key] = m; return m
R = random.Random(20)

# ====================================================== 网格小件 ======================================================
def rbox(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, r=.004, step=.05, wob=.0012, seed=0, edge_w=.006, c=None, fn=None, skip=()):
    """圆角木料：长边放 x（木纹方向）。真圆角几何，带 UV（米）和顶点属性 edge（离棱多近，0–1），用来磨掉漆。fn(co Nx3)->co 自定变形。"""
    h = np.array(size) / 2.; r = min(r, h.min() * .8)
    def ax(a):
        n = max(1, int(round(2 * (a - r) / step))); t = np.linspace(-(a - r), a - r, n + 1); e = np.array([.38, .75, 1.]) * r
        near = np.array([.6 * r + .003]) if a - r > .02 else np.array([]); inn = (a - r) - near
        return np.unique(np.round(np.concatenate([-(a - r) - e, t, a - r + e, inn, -inn]), 6))
    A = [ax(a) for a in h]; off = [random.Random(seed * 31 + 7).uniform(0, 9), random.Random(seed * 17 + 3).uniform(0, 9)]; nn = [len(a) for a in A]; g3 = np.indices(nn); sf = np.zeros(nn, bool)
    for d in range(3): sf |= (g3[d] == 0) | (g3[d] == nn[d] - 1)
    ids = -np.ones(nn, 'i8'); ids[sf] = np.arange(int(sf.sum())); V = np.stack([A[d][g3[d][sf]] for d in range(3)], 1); Fs = []; Us = []
    for d in range(3):
        a1, a2 = [(1, 2), (0, 2), (0, 1)][d]; I, J = [x.ravel() for x in np.meshgrid(np.arange(nn[a1] - 1), np.arange(nn[a2] - 1), indexing='ij')]
        for sg in (-1, 1):
            if (d, sg) in skip: continue
            q = []; w_ = []
            for (di, dj) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                ix = [None] * 3; ix[d] = np.full(len(I), 0 if sg < 0 else nn[d] - 1); ix[a1] = I + di; ix[a2] = J + dj; q.append(ids[ix[0], ix[1], ix[2]]); P_ = [A[k][ix[k]] for k in range(3)]
                w_.append(np.stack([P_[1] * .5 + off[0], P_[2] + off[1] + 2.3], 1) if d == 0 else np.stack([P_[0] + off[0], P_[a2 if d == 1 else 1] + off[1] + (d * .37 + sg * .19)], 1))
            q = np.stack(q, 1); w_ = np.stack(w_, 1)
            if not ((sg > 0) ^ (d == 1)): q = q[:, ::-1]; w_ = w_[:, ::-1]
            Fs.append(q); Us.append(w_)
    F = np.concatenate(Fs); UV = np.concatenate(Us).reshape(-1, 2)
    inner = np.clip(V, -(h - r), h - r); dd = V - inner; L = np.linalg.norm(dd, axis=1); L[L < 1e-9] = 1
    dist = np.sort(h - np.abs(V), axis=1)[:, 1]; edge = np.exp(-dist / edge_w)
    P = inner + dd / L[:, None] * r
    if wob:
        o = Vector((seed * 5.1, seed * 2.3, seed * 8.7))
        for i in range(len(P)):
            p = Vector(P[i]) * 2.6 + o; P[i] += np.array([0, noise.noise(p), noise.noise(p + Vector((0, 57, 0)))]) * wob
    if fn: P = fn(P)
    ob = fastmesh(name, P, F, mat, UV, c, False); at = ob.data.attributes.new('edge', 'FLOAT', 'POINT'); at.data.foreach_set('value', edge.astype('f')); return place(ob, loc, rot)

def nicks(ob, n, q=(.004, .012), dep=(.30, .75), seed=0):
    """磕坑缺角：棱上随便挑几处往里啃，啃出来的地方露木（edge 属性顶高）。网格要够密"""
    me = ob.data; r = random.Random(seed); at = me.attributes['edge'].data; E = [i for i in range(len(me.vertices)) if at[i].value > .55]
    if not E: return ob
    co = np.array([v.co for v in me.vertices]); nr = np.array([v.normal for v in me.vertices])
    for k in range(n):
        c = r.choice(E); R_ = r.uniform(*q) * (1.7 if r.random() < .15 else 1); d = np.linalg.norm((co - co[c]) * np.array([r.uniform(.45, 1.), 1, 1]), axis=1); idx = np.where(d < R_)[0]; ax = nr[c] / (np.linalg.norm(nr[c]) + 1e-9); f = (1 - d[idx] / R_) ** .7 * R_ * r.uniform(*dep); co[idx] -= ax * f[:, None]
        for i in idx: at[int(i)].value = max(at[int(i)].value, 1.15 + .5 * (1 - d[i] / R_))
    me.vertices.foreach_set('co', co.astype('f').ravel()); me.update(); return ob
def cwedge(ob, pts):
    """在指定位置（局部坐标, 半径, 深度）磨损加重：手常摸、脚常踩的几处"""
    me = ob.data; at = me.attributes['edge'].data; co = np.array([v.co for v in me.vertices])
    for (p, R_, a) in pts:
        d = np.linalg.norm(co - np.array(p), axis=1)
        for i in np.where(d < R_)[0]: at[int(i)].value += a * (1 - d[i] / R_)
    return ob
def sweep(name, path, prof, mat=None, up=(0, 0, 1), closed=False, c=None, edge=None, smooth=True, cap=True, scale=None, seed=0):
    """沿 path（Nx3）扫一个截面 prof（Mx2：横向, 竖向，闭合）。UV 米：u 沿路径，v 沿截面。scale: 每点的截面缩放。"""
    P = [Vector(p) for p in path]; n = len(P); m = len(prof); V = []; F = []; UV = []; upv = Vector(up); s = 0; ss = [0.]
    for i in range(n - 1): s += (P[i + 1] - P[i]).length; ss.append(s)
    pl = [0.]
    for a, b in zip(prof, list(prof[1:]) + [prof[0]]): pl.append(pl[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    for i in range(n):
        if closed: t = (P[(i + 1) % n] - P[i - 1]).normalized()
        else: t = (P[min(n - 1, i + 1)] - P[max(0, i - 1)]).normalized()
        sd = t.cross(upv).normalized(); u2 = sd.cross(t).normalized(); k = 1. if scale is None else scale[i]
        for (a, b) in prof: V.append(P[i] + sd * a * k + u2 * b * k)
    N = n if closed else n - 1; o1, o2 = (seed * 1.37) % 9, (seed * 2.11) % 9
    for i in range(N):
        i2 = (i + 1) % n
        for j in range(m):
            j2 = (j + 1) % m; F.append((i * m + j, i * m + j2, i2 * m + j2, i2 * m + j)); u0, u1 = ss[i] + o1, (ss[i + 1] if i + 1 < n else s + .05) + o1
            UV += [(u0, pl[j] + o2), (u0, pl[j + 1] + o2), (u1, pl[j + 1] + o2), (u1, pl[j] + o2)]
    if cap and not closed: F.append(tuple(range(m))[::-1]); UV += [(o1, o2)] * m; F.append(tuple((n - 1) * m + j for j in range(m))); UV += [(o1, o2)] * m
    ob = mesh_obj(name, V, F, mat, c or C, smooth, UV); bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
    if edge is not None:
        at = ob.data.attributes.new('edge', 'FLOAT', 'POINT'); at.data.foreach_set('value', np.tile(np.asarray(edge, 'f'), n))
    if smooth: ob.data.shade_smooth()
    return ob
def rrect(w, h, r=.004, k=3):
    """圆角矩形截面点列和 edge 值"""
    p = []; e = []
    for (cx, cy, a0) in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(k + 1): a = rad(a0 + 90 * i / k); p.append((cx + r * math.cos(a), cy + r * math.sin(a))); e.append(1.)
        b0 = p[-1]
    q = []; qe = []
    for i in range(len(p)):                       # 直边中间补点，磨损才能从棱往里退
        a, b = p[i], p[(i + 1) % len(p)]; q.append(a); qe.append(e[i]); L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L > .012: 
            for t in (.18, .5, .82): q.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); qe.append(.25 if t != .5 else 0.)
    return q, qe

# ====================================================== 材质 ======================================================
def lacq(name, lac=(.068, .0175, .0105), lac2=(.027, .0095, .0065), wood=(.150, .080, .038), wear=.50, rough=.40, dust=.30, scan='wood_table_worn', size=.55, dirt=.7, gloss=0.):
    """旧漆木头：底下是木头，上面一层暗红漆，棱和蹭得到的地方露木。用 rbox/sweep 的 UV 和 edge 属性。颜色是线性值。"""
    t = NT(name); uv = t.coord('UV'); rnd = t.objrand(); off = t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', rnd, 7.7), Y=t.math('MULTIPLY', rnd, 3.1)).outputs[0]
    v = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(uv, v.inputs[0]); t.l(off, v.inputs[1]); uv = v.outputs[0]; m = t.map(uv, 1. / size)
    s = t.tex(mats._find(scan, 'diff'), m, box=False); L = t.n('ShaderNodeRGBToBW', Color=s).outputs[0]; det = t.math('MULTIPLY', t.rng(L, .02, .15, .42, 1.50), t.rng(t.noise(t.map(uv, (1.6, 58., 1.)), 1., 6., .68), .30, .70, .66, 1.24))
    pos = t.coord('World'); e = t.n('ShaderNodeAttribute', {'attribute_name': 'edge'}).outputs['Fac']
    n1 = t.noise(pos, 7., 7., .62); n2 = t.noise(t.map(uv, (3., 26., 1.)), 1., 6., .6); n3 = t.noise(pos, 1.7, 4.)
    touch = t.math('MULTIPLY', t.rng(t.noise(pos, 5.5, 3., .5), .40, .60, .22, 1.10), t.rng(t.noise(pos, 34., 4., .6), .30, .62, .55, 1.10)); w = t.math('ADD', t.math('MULTIPLY', e, t.math('MULTIPLY', touch, .98)), t.rng(n1, .3, .7, -.34, .34)); w = t.math('ADD', w, t.rng(n2, .3, .7, -.26, .26)); w = t.math('ADD', w, t.rng(L, .02, .13, -.10, .10))
    bare = t.rng(w, 1.02 - wear * .75, 1.12 - wear * .75, 0., 1.); half = t.rng(w, .55 - wear * .7, 1.05 - wear * .75, 0., 1.)
    c1 = t.mix(t.math('ADD', t.math('MULTIPLY', t.rng(n3, .38, .62, 0., 1.), .6), t.math('MULTIPLY', t.rng(n2, .35, .62, 0., 1.), .4)), lac, lac2); c1 = t.mix(t.math('MULTIPLY', half, .55), c1, tuple(x * 1.7 + .006 for x in lac))
    dv = t.n('ShaderNodeCombineColor', Red=det, Green=det, Blue=det).outputs[0]
    c1 = t.mix(1., c1, dv, 'MULTIPLY'); c2 = t.mix(1., t.mix(t.rng(n1, .35, .7, 0., .7), wood, tuple(x * .55 for x in wood)), dv, 'MULTIPLY'); col = t.mix(bare, c1, c2)
    scr = t.math('MULTIPLY', t.rng(t.noise(t.map(uv, (5., 210., 1.), (0, 0, rad(7))), 1., 3., .5), .655, .70, 0, 1), t.rng(n1, .4, .6, .1, .9)); col = t.mix(t.math('MULTIPLY', scr, .55), col, tuple(x * 1.25 + .03 for x in wood)); blot = t.rng(t.noise(pos, 17., 6., .66), .54, .72, 0., .55); col = t.mix(blot, col, tuple(x * .55 + .004 for x in lac2))
    ro = t.math('ADD', t.mix(bare, rough, .52), t.rng(t.noise(pos, 23., 5.), .3, .7, -.12, .14), True); ro = t.math('ADD', ro, t.math('MULTIPLY', scr, .25), True)
    if dirt: col = mats._ao(t, col, dirt, .035)
    # 贴地一截：鞋踢、拖把水、返潮，漆发灰
    zz = t.sep(pos)[2]; low = t.math('MULTIPLY', t.rng(t.math('ADD', zz, t.rng(n1, .3, .7, -.07, .07)), FZ, FZ + .20, .62, 0.), t.rng(t.noise(pos, 31., 5., .65), .35, .62, .35, 1.)); col = t.mix(low, col, (.150, .128, .100)); ro = t.math('ADD', ro, t.math('MULTIPLY', low, .35), True)
    if dust: col, ro = mats._dust(t, col, ro, dust, (.30, .26, .21))
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.36); d = mats._find(scan, 'disp')
    hgt = t.math('ADD', t.math('MULTIPLY', t.tex(d, m, True, box=False), .5), t.math('MULTIPLY', bare, -.12)); t.set(Normal=t.bump(hgt, .0009, .8)); return t.mat
def top_mat():
    """桌面：整张 2048；北半张（靠镜头）左右各一块 2048，按 UV 切换，中间一条渐变接上"""
    t = NT('tabletop'); uv = t.coord('UV'); q = t.sep(uv); u, v = q[0], q[1]; hi = os.path.exists(T + '/topL_col.jpg') and os.path.exists(T + '/topR_h.png'); near = t.rng(v, .505, .545, 0, 1); left = t.math('LESS_THAN', u, .5)
    def m3(kind, data):
        full = t.tex(f'{T}/top_{kind}', uv, data, box=False)
        if not hi: return full
        L = t.tex(f'{T}/topL_{kind}', t.map(uv, (2, 2, 1), loc=(0, -1, 0)), data, box=False, ext='EXTEND'); R_ = t.tex(f'{T}/topR_{kind}', t.map(uv, (2, 2, 1), loc=(-1, -1, 0)), data, box=False, ext='EXTEND'); return t.mix(near, full, t.mix(left, R_, L))
    h = m3('h.png', True); fine = t.tex(mats._find('wood_table_worn', 'disp'), t.map(t.coord('Object'), 1 / .55, (0, 0, rad(90))), True, box=False); n = t.bump(fine, .00030, .5); t.set(Base_Color=m3('col.jpg', False), Roughness=m3('rough.png', True), Specular_IOR_Level=.5, Normal=t.bump(h, .004, 1., n)); return t.mat
LAC = lambda: mm('lac', lambda: lacq('hall_lac'))
LAC_BENCH = lambda: mm('lac_bench', lambda: lacq('hall_bench', lac=(.058, .021, .012), lac2=(.026, .011, .0075), wood=(.170, .096, .048), wear=.68, rough=.42, dust=.10))

# ====================================================== 八仙桌 ======================================================
TOP_CUTS = [.076, .2885, .4745, .6995, .884]        # 桌面贴图里的板缝（米，西→东），见 work/hall/tabletop.py
def table():
    a = .48; t = .030; mt, ms = mm('top', top_mat), LAC()
    def topuv(x, y): return ((x + a) / (2 * a), (y + a) / (2 * a))
    # 边框：沿四边扫冰盘沿截面（离外边多远, 高度, 磨损）；顶面到 0.076
    prof = [(.0765, -.0045, 0), (.0755, -.0008, .3), (.0740, .0, .1), (.050, .0, 0), (.028, .0003, 0), (.012, .0, .1), (.0065, -.0004, .5), (.0032, -.0018, 1), (.0012, -.0042, 1), (.0002, -.0080, .7), (0, -.0125, .4), (.0010, -.0165, .3), (.0036, -.0192, .2), (.0070, -.0206, .4), (.0078, -.0224, .1), (.0105, -.0262, .1), (.0165, -.0295, .2), (.0205, -.0305, .1), (.050, -.0305, 0)]
    nseg = 40; V = []; F = []; UV = []; mi = []; E = []; m = len(prof); cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for k in range(4):
        (x0, y0), (x1, y1) = cs[k], cs[(k + 1) % 4]; base = len(V)
        for i in range(nseg + 1):
            q = i / nseg
            for (d, z, e) in prof:
                s = a - d; x, y = (x0 + (x1 - x0) * q) * s, (y0 + (y1 - y0) * q) * s; p = Vector((x * 2.2, y * 2.2, k * 3.)); w = noise.noise(p) * .0011 + noise.noise(p * 5) * .00035
                nx, ny = (y1 - y0) / 2, -(x1 - x0) / 2; dz = noise.noise(p + Vector((9, 4, 1))) * .0008; ew = 1. if d < .02 else 0.
                V.append((x + nx * w * ew, y + ny * w * ew, z + dz)); E.append(e)
        for i in range(nseg):
            for j in range(m - 1):
                q4 = (base + i * m + j, base + i * m + j + 1, base + (i + 1) * m + j + 1, base + (i + 1) * m + j); F.append(q4); top = j < 9; mi.append(0 if top else 1)
                for vi in q4:
                    vx, vy, vz = V[vi]
                    if top: UV.append(topuv(vx, vy))
                    else: UV.append(((vx if abs(y1 - y0) < 1 else vy) + k * 1.7, vz * 1.5 + prof[vi % m if False else (vi - base) % m][0] + k * .31))
    fr = mesh_obj('hall_tabletop_frame', V, F, mt, C, True, UV); fr.data.materials.append(ms); fr.data.polygons.foreach_set('material_index', mi); at = fr.data.attributes.new('edge', 'FLOAT', 'POINT'); at.data.foreach_set('value', np.array(E, 'f')); place(fr, (TX, TY, TZ))
    # 四块心板：各有各的瓦形（干缩翘起），之间留缝
    y0, y1 = -a + .0775, a - .0772
    for i in range(4):
        g0, g1 = [.0011, .0006, .0013, .0005, .0010][i], [.0011, .0006, .0013, .0005, .0010][i + 1]; x0, x1 = -a + TOP_CUTS[i] + g0, -a + TOP_CUTS[i + 1] - g1; cup = [.0006, -.0004, .0007, -.0003][i]; tl = [.0001, -.0002, .0002, -.0001][i]; nx, ny = 14, 44; V = []; UV = []; F = []
        us = np.concatenate([[0, .006, .02], np.linspace(.07, .93, nx - 5), [.98, .994, 1]])
        for j in range(ny + 1):
            for u in us:
                x = x0 + (x1 - x0) * u; y = y0 + (y1 - y0) * j / ny; e = min(u, 1 - u) * (x1 - x0); ey = min(j, ny - j) / ny * (y1 - y0)
                z = -.0002 + tl + cup * (1 - (2 * u - 1) ** 2) + noise.noise(Vector((x * 9, y * 3, i * 5))) * .0004 - .0014 * math.exp(-e / .0013) - .0014 * math.exp(-ey / .0016); V.append((x, y, z)); UV.append(topuv(x, y))
        nn = len(us); Fuv = []
        for j in range(ny):
            for k in range(nn - 1): q = (j * nn + k, j * nn + k + 1, (j + 1) * nn + k + 1, (j + 1) * nn + k); F.append(q); Fuv += [UV[z] for z in q]
        place(mesh_obj(f'hall_top_board{i}', V, F, mt, C, True, Fuv), (TX, TY, TZ))
    rbox('hall_top_under', (.86, .86, .012), (TX, TY, TZ - .0155), mat=ms, seed=3)                        # 缝底下的黑
    # 束腰、牙条
    z = TZ - .0305
    for k in range(4):
        q = rad(90 * k); d = Vector((math.cos(q), math.sin(q), 0)); 
        rbox('hall_waist', (.84, .018, .024), Vector((TX, TY, z - .012)) + d * .4285, (0, 0, q + rad(90)), ms, .002, seed=10 + k)
        def arc(P, k=k):             # 牙条：下缘中段抬高，两头卷下来
            b = P[:, 2] < 0; u = np.abs(P[:, 0]) / .40; P[b, 2] += (.020 * np.clip((1 - u ** 6), 0, 1))[b]; return P
        rbox('hall_apron', (.80, .022, .078), Vector((TX, TY, z - .024 - .039)) + d * .437, (0, 0, q + rad(90)), ms, .005, .03, seed=20 + k, fn=arc)
        # 罗锅枨：中间拱起；上面两根矮老
        zz = z - .024 - .078 - .062; pts = []
        for i in range(33):
            u = -1 + 2 * i / 32; lift = .034 * (1 - float(np.clip((abs(u) - .60) / .17, 0, 1)) ** 2 * (3 - 2 * float(np.clip((abs(u) - .60) / .17, 0, 1)))); pts.append(Vector((TX, TY, zz + lift + .0012 * noise.noise(Vector((u * 2, k, 0))))) + d * .418 + Vector((-d.y, d.x, 0)) * u * .405)
        pr, ed = rrect(.026, .030, .006); sweep('hall_luoguo', pts, pr, ms, edge=ed, seed=k + 40)
        for sx in (-.13, .135): rbox('hall_ailao', (.052, .021, .022), Vector((TX, TY, zz + .034 + .015 + .022)) + d * .420 + Vector((-d.y, d.x, 0)) * sx, (0, rad(90), q), ms, .004, seed=60 + k)
    # 腿：方料，下端往里收一点再翻出马蹄
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        L = TZ - .0305 - FZ
        def leg(P, sx=sx, sy=sy):    # 局部 x 从上(-)到下(+)
            u = (P[:, 0] + L / 2) / L; k = 1 - .10 * np.clip(u / .8, 0, 1) + .22 * np.exp(-((1.0 - u) / .055) ** 2); P[:, 1] *= k; P[:, 2] *= k; return P
        rbox('hall_leg', (L, .058, .058), (TX + sx * .421, TY + sy * .421, FZ + L / 2), (0, rad(90), rad(90 * (i % 2)) + R.uniform(-.01, .01)), ms, .0065, .045, seed=80 + i, fn=leg, edge_w=.008)

def bench(name, L=1.02, H=.465, W=.135, seed=0):
    """长凳：厚板面、四条往外撇的腿、榫头露在凳面上、腿间横枨。整条合成一个网格。"""
    ms = LAC_BENCH(); obs = []; t = .034; r = random.Random(seed); lx, ly = L / 2 - .155, W / 2 - .034
    def sag(P): P[:, 2] -= .0025 * (1 - (2 * P[:, 0] / L) ** 2) + .0016 * np.cos(P[:, 1] / W * 3.) * (P[:, 2] > 0); return P
    obs.append(nicks(rbox(name + '_seat', (L, W, t), (0, 0, H - t / 2), (0, 0, 0), ms, .006, .018, .0015, seed, edge_w=.012, fn=sag), 34, (.005, .016), seed=3)); cwedge(obs[-1], [((-.18, 0, t / 2), .20, .30), ((.22, .03, t / 2), .17, .30), ((L / 2, -.05, t / 2), .06, .7)])
    sxl, syl = math.tan(rad(7.5)), math.tan(rad(9.5)); LL = (H - .004) / math.cos(rad(11))
    for sx in (-1, 1):
        for sy in (-1, 1):
            top = Vector((sx * lx, sy * ly * .55, H - t * .6)); bot = Vector((sx * (lx + sxl * H), sy * (ly * .55 + syl * H), 0)); d = bot - top; q = d.to_track_quat('X', 'Z').to_euler()
            obs.append(rbox(name + '_leg', (d.length, .036, .044), (top + bot) / 2, q, ms, .005, .05, seed=seed + 5 * sx + sy + 9)); obs.append(rbox(name + '_ten', (.031, .025, .010), (sx * (lx - .004), sy * ly * .55, H - .0046 - .0018), (0, 0, rad(r.uniform(-2, 2))), mm('tenon', lambda: plain('hall_tenon', (.045, .024, .014), .5, spots=.5, scale=70., var=.1, dust=.25)), .0012, .02, .0002, seed + 3)); obs.append(rbox(name + '_gap', (.0320, .0260, .004), (sx * (lx - .004), sy * ly * .55, H - .0026 - .0015), (0, 0, 0), mm('gapdk', lambda: plain('hall_gapdk', (.006, .004, .003), .9)), .0008, .03, 0, 0))
        zc = H * .47; w = 2 * (ly * .55 + syl * (H - zc)) + .02; obs.append(rbox(name + '_rung', (w, .020, .030), (sx * (lx + sxl * (H - zc)), 0, zc), (0, 0, rad(90)), ms, .004, seed=seed + 30 + sx))
        obs.append(rbox(name + '_ya', (.17, .016, .046), (sx * (lx - .0), 0, H - t - .021), (0, 0, rad(90)), ms, .003, seed=seed + 40 + sx)) if False else None
    for sy in (-1, 1): zc = H - t - .030; obs.append(rbox(name + '_yatiao', (2 * lx + .16, .013, .052), (0, sy * (ly * .55 + syl * (H - zc) + .002), zc), (rad(-9.5) * sy, 0, 0), ms, .003, seed=seed + 50 + sy))
    o = join(obs, name); return o
def benches():
    b = bench('hall_bench', seed=3); place(b, (.03, 4.855, FZ), (0, 0, rad(-1.5)))                         # 坐着的这条
    # 东边这条推到桌腿跟前（人起身往东绕，x 0.80–1.45 是走道，必须空着）；西边那条拉出来歪着；南边那条偏东
    dup(b, (.075, 2.985, FZ), (0, 0, rad(187))); dup(b, (-.905, 3.62, FZ), (0, 0, rad(98)), (1, 1.04, 1)); dup(b, (.520, 3.835, FZ), (0, 0, rad(97.5)), (.97, 1, 1.01))
TROT = rad(4.2)
def turned(fn, ang=TROT, cx=TX, cy=TY):
    """先按正的摆，再绕桌心整桌转"""
    old = set(o.name for o in C.objects); fn(); M = Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((-cx, -cy, 0))
    for o in list(C.objects):
        if o.name not in old and o.parent is None: o.matrix_basis = M @ o.matrix_basis

# ====================================================== 桌面上的东西 ======================================================
Z = TZ - .0001                                     # 放东西的高度（贴着桌面）
def P2(x, y): return Vector((x, y, Z))
def pbr_uvtex(name, col, rh=None, rough=.3, bump=.0004, coat=0., spec=.5, metal_from_b=False, trans=0., scale=(1, 1, 1), loc=(0, 0, 0)):
    """自己画的贴图（UV）：col 颜色图；rh 图 R=粗糙度 G=高度(0.5 基准) B=遮罩"""
    t = NT(name); uv = t.map(t.coord('UV'), scale, loc=loc); c = t.tex(col, uv, box=False); t.set(Base_Color=c, Specular_IOR_Level=spec)
    if rh:
        s = t.n('ShaderNodeSeparateColor', Color=t.tex(rh, uv, True, box=False)).outputs; n = t.noise(t.coord('Object'), 60., 5.); t.set(Roughness=t.math('ADD', s[0], t.rng(n, .3, .7, -.03, .05), True), Normal=t.bump(s[1], bump, 1.))
    else: n = t.noise(t.coord('Object'), 30., 5.); t.set(Roughness=t.rng(n, .3, .7, rough - .07, rough + .09))
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.08)
    if trans: t.translucent(c, trans)
    return t.mat
def ring_uv_v(ob, z0, z1, prof_max=None):
    """把 lathe 的 v 改成按高度走（z0→0, z1→1），贴花纹用"""
    me = ob.data; uv = me.uv_layers[0].data
    for l in me.loops: uv[l.index].uv.y = (me.vertices[l.vertex_index].co.z - z0) / (z1 - z0)
    return ob

def mug(loc, rz=0.):
    """搪瓷缸：9 厘米口、8.8 高，卷边，扁把手，里面半缸茶"""
    m = mm('mug', lambda: pbr_uvtex('mug_enamel', T + '/mug_col.jpg', T + '/mug_rh.png', bump=.0007, coat=.25)); inn = mm('mug_in', lambda: plain('mug_in', (.60, .52, .38), .16, spots=.45, scale=16., coat=.3, var=0)); blue = mm('mug_blue', lambda: plain('mug_blue', (.012, .022, .085), .16, spots=.25, scale=30., coat=.3, var=0))
    H = .088; ro = .0452
    prof = [(.001, .0022), (.030, .0022), (.036, .0010), (.0385, .0014), (.0408, .0036), (.0424, .0072), (.0434, .012), (.0440, .020)] + [(.0440 + .0010 * k / 8, .020 + (H - .024) * k / 8) for k in range(1, 9)]
    o = lathe('hall_mug', prof, 96, m, C, True, wobble=.010, seed=3); ring_uv_v(o, 0, H); uv = o.data.uv_layers[0].data
    for l in uv: l.uv.x -= .25                    # 字在把手左边 90 度：右手端着时字朝外
    rimp = [(ro - .0002 + .0021 * math.cos(a), H - .0036 + .0021 * math.sin(a)) for a in np.linspace(-2.4, 3.2, 12)]; rm = lathe('hall_mug_rim', rimp, 96, m, C, True, wobble=.010, seed=3); ring_uv_v(rm, 0, H * 1.0)
    ip = [(.0436, H - .004), (.0430, .03), (.0425, .012), (.040, .005), (.034, .0032), (.001, .0030)]; ii = lathe('hall_mug_in', ip, 72, inn, C, True, wobble=.010, seed=3)
    tea = mm('tea', lambda: _tea()); te = lathe('hall_mug_tea', [(.0436, .0545), (.0428, .0538), (.030, .0537), (.0005, .0537)], 64, tea, C, True, wobble=.010, seed=3)
    pts = [(.0428, 0, .0668), (.0458, 0, .0712), (.0505, 0, .0745), (.0575, 0, .0756), (.0660, 0, .0730), (.0722, 0, .0650), (.0738, 0, .0530), (.0712, 0, .0400), (.0650, 0, .0290), (.0570, 0, .0228), (.0500, 0, .0226), (.0455, 0, .0252), (.0424, 0, .0292)]; cw = .0142 / 2; ctr = [(-.0021, -cw + .0028), (-.0027, -cw + .0015), (-.0021, -cw + .0004), (-.0009, -cw), (.0002, -cw + .0008)] + [(.0005 + .0007 * (1 - (b_ / cw) ** 2), b_) for b_ in np.linspace(-cw + .0022, cw - .0022, 7)] + [(.0002, cw - .0008), (-.0009, cw), (-.0021, cw - .0004), (-.0027, cw - .0015), (-.0021, cw - .0028)]; o1, o2 = [], []
    for i_, (a_, b_) in enumerate(ctr): p0, p1 = ctr[max(0, i_ - 1)], ctr[min(len(ctr) - 1, i_ + 1)]; tx, ty = p1[0] - p0[0], p1[1] - p0[1]; q_ = math.hypot(tx, ty); nx_, ny_ = ty / q_, -tx / q_; o1.append((a_ + nx_ * .00062, b_ + ny_ * .00062)); o2.append((a_ - nx_ * .00062, b_ - ny_ * .00062))
    pr = o1 + o2[::-1]; ed = [0.] * len(pr); path = [Vector(p) for p in bez(pts, 34)]; h = sweep('hall_mug_handle', path, pr, mm('mug_handle', lambda: pbr_uvtex('mug_handle', T + '/mughandle_col.jpg', T + '/mughandle_rh.png', bump=.0006, coat=.25)), up=(0, 1, 0), edge=ed, scale=[1 + .20 * math.exp(-min(i_, 34 - i_) / 2.2) for i_ in range(35)]); uv = h.data.uv_layers[0].data; us = [l.uv.x for l in uv]; vs = [l.uv.y for l in uv]; u1, v1 = max(us), max(vs)
    for l in uv: l.uv = (l.uv.x / u1, l.uv.y / v1)
    root = empty('hall_mug_root', loc, (0, 0, rz), C)
    wl_ = mm('mug_weld', lambda: plain('mug_weld', (.60, .575, .49), .16, spots=.35, scale=90., coat=.25, var=0)); wd = []
    for z_ in (.0700, .0262): b_ = lathe('hall_mug_weld', [(.0004, -.0030), (.0045, -.0026), (.0068, -.0008), (.0072, .0006), (.0052, .0019), (.0004, .0024)], 22, wl_, C, True, wobble=.12, seed=int(z_ * 1e4)); b_.location = (.0446 if z_ > .05 else .0441, 0, z_); b_.rotation_euler = (0, rad(90), 0); b_.scale = (.95, 1.20, 1.0); wd.append(b_)
    for q in [o, rm, ii, te, h] + wd: parent(q, root)
    return root
def bez(pts, n):
    """过点的光滑曲线（Catmull-Rom）"""
    P = [np.array(p, float) for p in pts]; P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; out = []; m = len(P) - 3
    for k in range(n + 1):
        t = k / n * m; i = min(int(t), m - 1); u = t - i; a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]; out.append(.5 * ((2 * b) + (-a + c) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (-a + 3 * b - 3 * c + d) * u ** 3))
    return out
def _handle():
    t = NT('mug_handle'); e = t.n('ShaderNodeAttribute', {'attribute_name': 'edge'}).outputs['Fac']; n = t.noise(t.coord('Object'), 58., 5., .6); w = t.rng(t.math('ADD', t.math('MULTIPLY', e, .45), t.rng(n, .3, .75, -.45, .75)), .86, .90, 0, 1)
    c = t.mix(t.rng(t.noise(t.coord('Object'), 25., 5.), .35, .75, 0, .7), (.70, .67, .58), (.52, .42, .27)); c = t.mix(w, c, (.03, .02, .016)); t.set(Base_Color=c, Roughness=t.mix(w, .13, .62), Coat_Weight=.2); return t.mat
def _tea():
    t = NT('tea'); t.set(Base_Color=(.075, .026, .006, 1), Roughness=.02, IOR=1.33); n = t.noise(t.coord('Object'), 40., 2.); t.set(Normal=t.bump(n, .00025, .5)); return t.mat

def fres(t, nm=None, f0=.04):
    """正反面一样的菲涅尔（ShaderNodeFresnel 碰到背面会全反射，把玻璃后面闷黑）"""
    lw = t.n('ShaderNodeLayerWeight', Blend=.5); 
    if nm is not None: t.l(nm, lw.inputs['Normal'])
    return t.math('ADD', f0, t.math('MULTIPLY', t.math('POWER', lw.outputs['Facing'], 5.), 1 - f0), True)
def pane(name, tint=(1, 1, 1), dirt=.08, wave=0.):
    """薄玻璃片：相框、镜片、钟面"""
    t = NT(name); t.t.nodes.remove(t.bsdf); o = t.coord('Object'); nm = t.bump(t.noise(o, 5., 3.), wave, 1.) if wave else None; g = t.n('ShaderNodeBsdfGlossy', Roughness=.03); tr = t.n('ShaderNodeBsdfTransparent', Color=(*tint, 1)).outputs[0]; d = t.n('ShaderNodeBsdfDiffuse', Color=(.5, .47, .42, 1)).outputs[0]
    if nm is not None: t.l(nm, g.inputs['Normal'])
    a = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.math('MULTIPLY', fres(t, nm), 1.7, True), a.inputs[0]); t.l(tr, a.inputs[1]); t.l(g.outputs[0], a.inputs[2]); b = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.rng(t.noise(o, 6., 8., .7), .35, .8, dirt * .25, dirt), b.inputs[0]); t.l(a.outputs[0], b.inputs[1]); t.l(d, b.inputs[2]); t.l(b.outputs[0], t.out.inputs['Surface']); return t.mat
def oldpane(name):
    """老相框的玻璃：蒙灰、擦过的斜道、往下淌过的水痕、下沿积灰，斜着一块门口的反光。UV 用整块玻璃的 0–1"""
    t = NT(name); t.t.nodes.remove(t.bsdf); o = t.coord('Object'); uv = t.coord('UV'); q = t.sep(uv); u, v = q[0], q[1]; nm = t.bump(t.noise(o, 4.5, 3.), .0022, 1.); n1 = t.noise(o, 7., 8., .7); wipe = t.noise(t.map(o, (9., 1., 60.), (0, .5, 0)), 1., 5., .6); drip = t.noise(t.map(o, (75., 1., 3.2)), 1., 5., .65)
    d = t.math('ADD', t.rng(n1, .35, .75, .02, .16), t.rng(wipe, .45, .75, 0, .10)); d = t.math('ADD', d, t.rng(drip, .60, .72, 0, .16)); d = t.math('ADD', d, t.rng(v, .0, .10, .34, 0)); d = t.math('ADD', d, t.rng(u, .97, 1., 0, .15))
    sk = t.math('ADD', u, t.math('MULTIPLY', v, .22)); band = t.math('MULTIPLY', t.rng(sk, .66, .70, 0, 1), t.rng(sk, .91, .95, 1, 0)); band = t.math('MULTIPLY', band, t.rng(v, .18, .26, 0, 1)); band = t.math('MULTIPLY', band, t.rng(n1, .3, .7, .7, 1.)); d = t.math('ADD', d, t.math('MULTIPLY', band, .17), True)
    g = t.n('ShaderNodeBsdfGlossy', Roughness=.04); t.l(nm, g.inputs['Normal']); tr = t.n('ShaderNodeBsdfTransparent', Color=(.97, .97, .95, 1)).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=(.60, .585, .55, 1)).outputs[0]; a = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.math('MULTIPLY', fres(t, nm), 1.8, True), a.inputs[0]); t.l(tr, a.inputs[1]); t.l(g.outputs[0], a.inputs[2]); b = t.t.nodes.new('ShaderNodeMixShader'); t.l(d, b.inputs[0]); t.l(a.outputs[0], b.inputs[1]); t.l(df, b.inputs[2]); t.l(b.outputs[0], t.out.inputs['Surface']); return t.mat
def fake_glass(name, tint=(1, 1, 1), ior=1.5, rough=.0, smudge=.12, shadow=(.80, .82, .80)):
    """真折射玻璃，但对阴影光线和漫射光线当透明——焦散关着也不会把杯子里的东西闷黑。"""
    t = NT(name); n = t.noise(t.coord('Object'), 45., 6., .65); ro = t.rng(n, .45, .75, rough, rough + smudge); t.set(Base_Color=(*tint, 1), Transmission_Weight=1., IOR=ior, Roughness=ro)
    lp = t.n('ShaderNodeLightPath').outputs; tr = t.n('ShaderNodeBsdfTransparent', Color=(*shadow, 1)).outputs[0]; mx = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']), mx.inputs[0]); t.l(t.bsdf.outputs[0], mx.inputs[1]); t.l(tr, mx.inputs[2]); t.l(mx.outputs[0], t.out.inputs['Surface']); return t.mat
def tea_glass(loc):
    """直筒玻璃杯泡绿茶：厚底、水位八分、叶子沉底和竖着几根"""
    g = mm('gl', lambda: fake_glass('hall_glass', (.985, .995, .985))); H = .118; r = .0355
    o = lathe('hall_tumbler', [(.0005, .0004), (r - .006, .0002), (r - .0025, .0008), (r - .0006, .003), (r, .008), (r + .0004, .05), (r + .0012, H - .002), (r + .0006, H - .0002), (r - .0004, H), (r - .0013, H - .0006), (r - .0019, H - .004), (r - .0026, .05), (r - .0030, .0135), (r - .0050, .0105), (r - .012, .0092), (.0005, .0088)], 72, g, C, True, wobble=.003, seed=2)
    w = mm('gt_water', lambda: fake_glass('hall_gtwater', (.80, .78, .36), 1.333, 0., 0., (.86, .82, .46))); lv = .088
    wa = lathe('hall_gt_water', [(.0005, .0090), (r - .012, .0094), (r - .0049, .0108), (r - .0028, .0138), (r - .0024, .05), (r - .0019, lv + .0008), (r - .0032, lv - .0006), (.0005, lv - .0008)], 64, w, C, True, wobble=.003, seed=2)
    lf = mm('gt_leaf', lambda: _tealeaf()); rr = random.Random(5); obs = [o, wa]; src = []
    for k in range(5):
        L = rr.uniform(.011, .021); W = L * rr.uniform(.22, .34); cv = rr.uniform(-1.1, 1.3); tw = rr.uniform(-1.2, 1.2)
        def f(u, v, L=L, W=W, cv=cv, tw=tw):
            x = (u - .5) * L; ww = W * math.sin(math.pi * min(1, u * .96 + .03)) ** .7; y = (v - .5) * ww; z = -cv * x * x * 26 + abs(v - .5) * ww * .7; a = tw * (u - .5); return (x, y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a))
        src.append(grid(f'gt_leaf{k}', 0, 0, 8, 3, lf, C, f))
    for i in range(120):
        q = src[i % 5]; a = rr.uniform(0, 6.28); d = (r - .007) * math.sqrt(rr.random()); layer = rr.random(); z = .0115 + .017 * layer * (1 - .25 * (d / r) ** 2)
        if i > 98: z = rr.uniform(.03, .075)                                   # 竖着的
        if i > 112: z = lv - .0016; 
        rot = (rr.uniform(-.7, .7), rr.uniform(-.6, .6), rr.uniform(0, 6.28)) if i <= 98 or i > 112 else (rr.uniform(-.4, .4), rr.uniform(1.1, 1.9), rr.uniform(0, 6.28)); obs.append(dup(q, (d * math.cos(a), d * math.sin(a), z), rot))
    for q in src: bpy.data.objects.remove(q)
    root = empty('hall_glass_root', loc, (0, 0, .4), C); [parent(q, root) for q in obs]; return root
def _tealeaf():
    t = NT('gt_leaf'); r = t.objrand(); c = t.mix(r, (.075, .095, .016), (.17, .17, .035)); c = t.mix(t.rng(t.noise(t.coord('Object'), 200., 4.), .4, .7, 0, .6), c, (.05, .045, .010)); t.set(Base_Color=c, Roughness=.35); t.translucent((.35, .38, .06), .35); return t.mat

def newspaper(loc, rz, layers=3, calm=1.):
    """报纸对折：上层翘边，下面露一点错开的另一叠；压眼镜的地方贴着桌面"""
    m = mm('news', lambda: _paper('hall_news', T + '/news.jpg')); W, H = .39, .276; obs = []
    def crease(x, w, a): return a * math.exp(-abs(x) / w)
    for k in range(3 - layers, 3):
        def f(u, v, k=k):
            x, y = (u - .5) * W, (v - .5) * H; n = noise.noise(Vector((x * 7 + k * 3, y * 7, k * 2.))); n2 = noise.noise(Vector((x * 26 + k * 3, y * 22, 4 + k * 2.)))
            z = .0006 + .0011 * k + .0022 * max(0, n + .2) + .0005 * n2 + crease(x, .016, .0030) + crease(y, .012, .0016 if k == 2 else .0004)
            z = .0006 + (z - .0006 - .0011 * (3 - layers)) * calm if layers < 3 else z; e = max(0, u - .80) / .2; e2 = max(0, .14 - v) / .14; e3 = max(0, .10 - u) / .1; z += (.0125 * e ** 2 * (.4 + .6 * v) + .009 * e2 ** 2 * (1 - u) * (.35 + noise.noise(Vector((u * 5, 3, 1)))) + .004 * e3 ** 2) * (1 if k == 2 else .45) * calm
            
            if layers == 3 and k < 2:        # 下层贴着上层的形状往下让，最少差 0.7 毫米
                n = noise.noise(Vector((x * 7 + 6, y * 7, 4.))); n2 = noise.noise(Vector((x * 26 + 6, y * 22, 8.))); zt = .0006 + .0022 + .0022 * max(0, n + .2) + .0005 * n2 + crease(x, .016, .0030) + crease(y, .012, .0016) + (.0125 * e ** 2 * (.4 + .6 * v) + .009 * e2 ** 2 * (1 - u) * (.35 + noise.noise(Vector((u * 5, 3, 1)))) + .004 * e3 ** 2); z = max(.0003 + .0004 * k, min(zt - (.0009 if k else .0017), z))
            return (x + (.004 * (k - 1.3) if k < 2 else 0), y + (-.0045 * (2 - k)), z)
        o = grid(f'hall_news{k}', W, H, 72, 52, m, C, f); obs.append(o)
        if k < 2:
            for l in o.data.uv_layers[0].data: l.uv = (l.uv.x, 1 - l.uv.y)
    xe = TX + .478; M = Matrix.Translation(loc) @ Matrix.Rotation(rz, 4, 'Z'); Mi = M.inverted()
    for o in obs:
        for v in o.data.vertices:
            w = M @ v.co; q = w.x - xe
            if q > -.012: q += .012; R_ = .034; a = min(q / R_, 1.32); x_ = R_ * math.sin(a) + max(0, q - 1.32 * R_) * math.cos(1.32); z_ = R_ * (1 - math.cos(a)) + max(0, q - 1.32 * R_) * math.sin(1.32); w.x = xe - .012 + x_ + .0008 * noise.noise(w * 40); w.z -= z_; v.co = Mi @ w
        o.data.update()
    root = empty('hall_news_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def _paper(name, path, trans=.22, rough=.78, bump=.00012, alpha=False):
    t = NT(name); c = t.tex(path, t.coord('UV'), box=False); pos = t.coord('Object'); n = t.noise(pos, 260., 3.); n2 = t.noise(pos, 28., 5., .6); t.set(Base_Color=c, Roughness=rough, Specular_IOR_Level=.25, Normal=t.bump(t.math('ADD', t.math('MULTIPLY', n, .25), n2), bump * 8, .55)); t.translucent(c, trans)
    if alpha: x = [n for n in t.t.nodes if n.type == 'TEX_IMAGE'][0]; t.set(Alpha=x.outputs['Alpha']); mx = t.t.nodes.new('ShaderNodeMixShader'); tr = t.n('ShaderNodeBsdfTransparent').outputs[0]; src = t.out.inputs['Surface'].links[0].from_socket; t.l(x.outputs['Alpha'], mx.inputs[0]); t.l(tr, mx.inputs[1]); t.l(src, mx.inputs[2]); t.l(mx.outputs[0], t.out.inputs['Surface'])
    return t.mat

def glasses(loc, rz):
    """老花镜：褐色塑料方圆框，腿半张着，镜片朝上搁着"""
    fr = mm('gls_fr', lambda: _tort()); ln = mm('gls_ln', lambda: pane('hall_lens', (.95, .965, .95), .07)); me = mm('gls_me', lambda: plain('gls_hinge', (.42, .34, .20), .3, 1.)); obs = []
    tilt = rad(9)
    def oval(cx, n=56, w=.0258, h=.0158, p=3.3): return [(cx + w * math.copysign(abs(math.cos(a)) ** (2 / p), math.cos(a)) * (1 - .05 * (1 - math.sin(a)) / 2), 0, h * math.copysign(abs(math.sin(a)) ** (2 / p), math.sin(a)) * (1 if math.sin(a) > 0 else 1.06) + (.0014 * math.cos(a) * (1 if cx > 0 else -1))) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    pr, ed = rrect(.0026, .0024, .0008, 2); face = []
    for s in (-1, 1):
        q = oval(s * .0335); o = sweep('hall_gls_rim', q, pr, fr, up=(0, 1, 0), closed=True, edge=ed); face.append(o); L = [Vector(p) for p in oval(s * .0335, w=.0250, h=.0151)]; V = [Vector((s * .0335, -.0014, 0))] + [Vector((p.x, .0002, p.z)) for p in L]; n = len(L); face.append(mesh_obj('hall_gls_lens', V, [(0, i + 1, (i + 1) % n + 1) for i in range(n)], ln, C, True))
        face.append(tube('hall_gls_pad', [(s * .0100, -.0015, .002), (s * .0082, -.0050, -.002), (s * .0092, -.0065, -.007)], [.0011, .0019, .0014], mm('gls_pad', lambda: plain('gls_pad', (.50, .46, .36), .25)), C, 8)); face.append(rbox('hall_gls_end', (.0075, .0042, .0048), (s * .0605, -.0008, .0050), mat=fr, r=.0012, step=.01, wob=0)); face.append(rbox('hall_gls_hinge', (.0045, .0030, .0032), (s * .0625, -.0045, .0050), mat=me, r=.0006, step=.01, wob=0))
    face.append(sweep('hall_gls_bridge', [Vector(p) for p in bez([(-.0112, 0, .0065), (-.006, .0004, .0092), (0, .0006, .0100), (.006, .0004, .0092), (.0112, 0, .0065)], 14)], pr, fr, up=(0, 1, 0), edge=ed))
    for s, a in ((-1, rad(4)), (1, rad(-2))):       # 眼镜腿
        L = .137; pts = [(0, 0, 0), (0, -.03, .0), (0, -.075, -.0005), (0, -.098, -.0022), (0, -.118, -.0105), (0, -.134, -.0215)]; p2, e2 = rrect(.0024, .0056, .0011, 2); path = [Matrix.Rotation(a, 3, 'Z') @ Vector(p) + Vector((s * .0632, -.0050, .0050)) for p in bez(pts, 26)]; face.append(sweep('hall_gls_temple', path, p2, fr, up=(0, 0, 1), edge=e2, scale=[1 - .25 * math.exp(-((i / 26 - .45) / .3) ** 2) for i in range(27)]))
    root = empty('hall_gls_root', loc, (rad(3.), 0, rz), C); [parent(q, root) for q in face]; return root     # 直立放：镜框下缘着纸，腿伸向人
def _tort():
    t = NT('tortoise'); n = t.noise(t.coord('Object'), 90., 3., .5, 1.2); c = t.mix(t.rng(n, .42, .58, 0, 1), (.16, .058, .014), (.022, .010, .005)); t.set(Base_Color=c, Roughness=.2, Coat_Weight=.4, Coat_Roughness=.05, Transmission_Weight=.12); return t.mat

def dish(name, r, h, loc, tex=None, c=None, th=.0032, seed=0, flat=.55, inv=False, rz=0.):
    """碟子/碗：平底带圈足，外撇的沿"""
    m = mm(name + '_m', lambda: pbr_uvtex(name + '_m', tex, rough=.12, coat=.25) if tex else plain(name + '_m', c, .13, spots=.10, scale=9., coat=.25, var=0)); ft = r * flat
    pts = bez([(ft, .0045), (ft + (r - ft) * .42, .0045 + h * .16), (r * .90, h * .62), (r, h)], 14); outer = [(p[0], p[1]) for p in pts]; inn = [(p[0] - th * .75, p[1] + th * .75) for p in pts]; inn[-1] = (r - th * .55, h + .0002)
    prof = [(.0005, .0032), (ft - .005, .0032), (ft - .0042, .0003), (ft - .0008, .0), (ft, .0012)] + outer + [(r + .0004, h + .0009), (r - .0008, h + .0014)] + inn[::-1] + [(ft * .6, .0045 + th * .6), (.0005, .0045 + th * .5)]
    o = lathe('hall_' + name, prof, 80, m, C, True, wobble=.006, seed=seed); 
    if tex:
        me = o.data; uv = me.uv_layers[0].data
        for l in me.loops:
            z = me.vertices[l.vertex_index].co.z; uv[l.index].uv.y = .02 + .96 * z / (h + .0015)
    return place(o, loc, (math.pi if inv else 0, 0, rz))

def seed_src():
    """瓜子、花生、花生米、碎壳的原型网格"""
    st = mm('seed', lambda: _seedm()); pn = mm('peanut', lambda: _peanutm()); kn = mm('kernel', lambda: plain('kernel', (.20, .055, .028), .5, spots=.4, scale=200., var=.25)); inn = mm('shell_in', lambda: plain('shell_in', (.50, .38, .24), .8, spots=.3, scale=60., var=.2)); S = []
    for k in range(3):
        L, W, H = [(.0145, .0070, .0036), (.0130, .0066, .0034), (.0150, .0062, .0033)][k]; V = []; n, m = 9, 10
        for i in range(n):
            u = i / (n - 1); w = (math.sin(math.pi * u ** .72) ** .8) * (1 - .15 * u) if 0 < i < n - 1 else .06
            for j in range(m): a = 2 * math.pi * j / m; V.append(((u - .5) * L, W / 2 * w * math.cos(a), H / 2 * w ** .8 * math.sin(a) * (1 - .25 * abs(math.cos(a)))))
        F = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)] + [tuple(range(m))[::-1], tuple((n - 1) * m + j for j in range(m))]; UV = []
        for f in F: UV += [(V[q][0] / L + .5, V[q][1] / W + .5) for q in f]
        S.append(mesh_obj(f'src_seed{k}', V, F, st, C, True, UV))
    Pn = []
    for k in range(4):
        L = [.034, .030, .037, .024][k]; R0 = [.0072, .0070, .0068, .0074][k]; V = []; n, m = 26, 22; bend = [.10, -.16, .2, .05][k]
        for i in range(n):
            u = i / (n - 1); x = (u - .5) * L; e = max(0., 1 - abs(2 * u - 1) ** 3.2) ** .5; wa = (1 - (.24 if k < 3 else 0) * math.exp(-((u - .5) / .13) ** 2)) * e
            for j in range(m):
                a = 2 * math.pi * j / m; rr = R0 * wa * (1 + .035 * math.cos(a * 10) * e + .03 * math.sin(u * 40) * abs(math.sin(a * 5)) + .06 * noise.noise(Vector((u * 5 + k * 3, math.cos(a), math.sin(a))))); V.append((x, rr * math.cos(a) + bend * (x * x * 14 - .0015), rr * math.sin(a) * .93))
        F = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)]; UV = []
        for f in F: UV += [(V[q][0] / .035 + .5, (q % m) / m) for q in f]
        Pn.append(mesh_obj(f'src_peanut{k}', V, F, pn, C, True, UV))
    Sh = []
    for k in range(3):           # 剥开的半个壳
        L = [.030, .018, .023][k]; V = []; n, m = 16, 10
        for i in range(n):
            u = i / (n - 1); e = max(0., 1 - abs(2 * u - 1) ** 3) ** .5 if k == 0 else max(.0, 1 - max(0, (1 - 2 * u)) ** 3) ** .5 * (1 + .12 * math.sin(u * 9))
            for j in range(m): a = math.pi * (j / (m - 1)) * (1.0 + .12 * math.sin(u * 7 + k)); q = .0072 * e * (1 - .2 * math.exp(-((u - .5) / .14) ** 2)); V.append(((u - .5) * L, q * math.cos(a), -q * math.sin(a) + .0040))
        F = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(n - 1) for j in range(m - 1)]; UV = []
        for f in F: UV += [(V[q][0] / .035 + .5, (q % m) / m * .5) for q in f]
        o = mesh_obj(f'src_shell{k}', V, F, pn, C, True, UV); o.data.materials.append(inn); so = o.modifiers.new('s', 'SOLIDIFY'); so.thickness = .0009; so.offset = 1; so.material_offset = 1; Sh.append(o)
    hs = grid('src_husk', 0, 0, 6, 3, st, C, lambda u, v: ((u - .5) * .0135, (v - .5) * .0062 * math.sin(math.pi * min(1, u * .85 + .08)) ** .8, .0011 * (1 - (2 * v - 1) ** 2) * math.sin(math.pi * u) + .0002)); solidify(hs, .0004)
    kr = lathe('src_kernel', [(.0002, 0), (.0026, .0010), (.0040, .0036), (.0043, .0065), (.0037, .0096), (.0020, .0120), (.0002, .0128)], 14, kn, C)
    return S, Pn, Sh, hs, kr
def _seedm():
    t = NT('seed'); uv = t.sep(t.coord('UV')); s = t.math('ABSOLUTE', t.math('SINE', t.math('ADD', t.math('MULTIPLY', uv[1], 15.5), t.math('MULTIPLY', t.math('SUBTRACT', uv[0], .5), t.math('MULTIPLY', t.math('SUBTRACT', uv[1], .5), 6.))))); n = t.noise(t.coord('Object'), 400., 3.); k = t.rng(t.math('ADD', s, t.rng(n, .3, .7, -.25, .25)), .30, .52, 0, 1); c = t.mix(k, (.40, .34, .26), (.020, .017, .016)); t.set(Base_Color=c, Roughness=.42); return t.mat
def _peanutm():
    t = NT('peanut'); o = t.coord('Object'); u = t.sep(t.coord('UV')); g = t.math('ADD', t.math('ABSOLUTE', t.math('SINE', t.math('MULTIPLY', u[1], 31.4))), t.math('MULTIPLY', t.math('ABSOLUTE', t.math('SINE', t.math('ADD', t.math('MULTIPLY', u[0], 42.), t.math('MULTIPLY', t.math('SINE', t.math('MULTIPLY', u[1], 31.4)), .6)))), .8)); n = t.noise(o, 220., 5., .6); h = t.math('ADD', t.rng(g, 0, .9, 0, 1), t.math('MULTIPLY', n, .8)); c = t.mix(t.rng(h, .3, 1.3, 0, 1), (.26, .145, .060), (.52, .36, .19)); c = t.mix(t.rng(t.noise(o, 70., 4.), .5, .75, 0, .6), c, (.20, .12, .055)); v = t.objrand(); c = t.hsv(c, .5, .92, t.rng(v, 0, 1, .82, 1.12)); t.set(Base_Color=c, Roughness=.75, Normal=t.bump(h, .0008, .9)); return t.mat

def bvh(roots):
    """给几件垫底的东西（报纸、单子）建一棵树，drop(x, y) 就能问出那里的面有多高"""
    from mathutils.bvhtree import BVHTree
    V = []; F = []
    for r in roots:
        for o in [r] + list(r.children):
            if o.type != 'MESH': continue
            m = r.matrix_basis @ (o.matrix_basis if o is not r else Matrix.Identity(4)); b0 = len(V); V += [m @ v.co for v in o.data.vertices]; F += [tuple(b0 + i for i in p.vertices) for p in o.data.polygons]
    t = BVHTree.FromPolygons(V, F) if F else None
    def drop(x, y):
        h = t.ray_cast(Vector((x, y, TZ + .3)), Vector((0, 0, -1)))[0] if t else None; return max(Z, h.z + .0004) if h is not None else Z
    return drop
def pile(loc, r, rr, M=None, drop=lambda x, y: Z):
    """碟子里的瓜子花生堆（刚体模拟烘好的位置）+ 桌上散的壳"""
    S, Pn, Sh, hs, kr = seed_src(); x0, y0, z0 = loc; M = M or Matrix.Translation(loc); d = np.load(T + '/pile.npz')
    for kind, src in (('seed', S), ('pea', Pn), ('ker', [kr])):
        for i, (p, q) in enumerate(zip(d[kind + '_p'], d[kind + '_q'])):
            if p[2] < -1: continue
            o = dup(src[i % len(src)], name='hall_' + kind); o.matrix_basis = M @ Matrix.Translation(Vector(p)) @ Quaternion(q).to_matrix().to_4x4()
    for i in range(150):         # 离碟子近处密，往人这边拨了一小堆，报纸上也落了些
        if i < 84: a = rr.gauss(1.35, .75); e = r + .014 + abs(rr.gauss(0, .040)); x, y = x0 + e * math.cos(a), y0 + e * math.sin(a)
        else: x, y = x0 + rr.gauss(.03, .125), y0 + rr.gauss(.06, .085)
        if math.hypot(x - x0, y - y0) < r + .006 or abs(x - TX) > .465 or abs(y - TY) > .465: continue
        k = i % 12; z = drop(x, y)
        if k < 8: dup(hs, (x, y, z + .0010), (rr.choice([0, math.pi]) + rr.uniform(-.2, .2), rr.uniform(-.15, .15), rr.uniform(0, 6.28)), rr.uniform(.85, 1.1), name='hall_husk')
        elif k < 10: dup(Sh[i % 3], (x, y, z + .0034), (rr.choice([0, 0, 2.6]), rr.uniform(-.2, .2), rr.uniform(0, 6.28)), rr.uniform(.9, 1.1), name='hall_shell')
        elif k == 10: dup(S[i % 3], (x, y, z + .0018), (0, 0, rr.uniform(0, 6.28)), name='hall_seed')
        else: dup(kr, (x, y, z + .0043), (rad(88), 0, rr.uniform(0, 6.28)), name='hall_kernel')
    # 碎屑：壳渣、红皮、灰粒
    cm = [mm('cr1', lambda: plain('hall_crumb1', (.36, .25, .14), .85, var=.3)), mm('cr2', lambda: plain('hall_crumb2', (.055, .040, .032), .8, var=.3)), mm('cr3', lambda: plain('hall_crumb3', (.17, .045, .025), .7, var=.3))]; src = []
    for k in range(6):
        q = random.Random(k); src.append(mesh_obj('src_crumb', [Vector((q.uniform(-1, 1), q.uniform(-1, 1), z_)) * .001 for z_ in (0, 0, 0, 0, .8, .5)], [(0, 1, 4), (1, 2, 4), (2, 3, 5), (3, 0, 5), (0, 4, 5), (2, 5, 4)], cm[k % 3], C))
    for i in range(520):
        if i < 300: a = rr.uniform(0, 6.28); e = r + abs(rr.gauss(0, .075)); x, y = x0 + .02 + e * math.cos(a), y0 + .02 + e * math.sin(a)
        else: x, y = TX + rr.uniform(-.46, .46), TY + rr.uniform(-.46, .46)
        if abs(x - TX) < .47 and abs(y - TY) < .47 and math.hypot(x - x0, y - y0) > r * .70: dup(src[i % 6], (x, y, drop(x, y) - .0001), (0, 0, rr.uniform(0, 6.28)), rr.uniform(.35, 1.35) * (1 + (i % 23 == 0)), name='hall_crumb')
    for q in S + Pn + Sh + [hs, kr] + src: q.location = (0, 0, -50); q.hide_render = True

def _orange(name, green=.35):
    t = NT(name); o = t.coord('Object'); r = t.objrand(); n = t.noise(o, 14., 5., .6); g = t.rng(t.math('ADD', n, t.rng(r, 0, 1, -.12, .12)), .52 - green * .3, .72 - green * .2, 0, 1); c = t.mix(g, (.54, .215, .026), (.25, .215, .028)); c = t.mix(t.rng(t.noise(o, 160., 4.), .55, .75, 0, .35), c, (.20, .10, .02)); v = t.n('ShaderNodeTexVoronoi', Vector=o, Scale=390.).outputs[0]; pit = t.rng(v, .10, .42, 1., 0.); c = t.mix(t.math('MULTIPLY', pit, .15), c, tuple(x * .5 for x in (.50, .16, .015)))
    t.set(Base_Color=c, Roughness=t.rng(n, .3, .7, .30, .46), Normal=t.bump(t.rng(v, 0, .5, 0, 1), .0009, .85), Subsurface_Weight=.12, Subsurface_Radius=(.006, .002, .0008), Subsurface_Scale=.5); return t.mat
def settle(ob, z=None, sink=.0014):
    """把东西落实：转好以后最低的顶点贴到 z（默认桌面），再压下去一点"""
    m = ob.matrix_basis; lo = min((m @ v.co).z for v in ob.data.vertices); ob.location.z += (Z if z is None else z) - lo - sink; return ob
def orange(name, loc, r=.031, rot=(0, 0, 0), seed=0):
    """橘子：扁圆、顶上凹、带小蒂"""
    m = mm('orange', lambda: _orange('hall_orange')); pr = [(max(.0003, r * math.sin(a) * (1 + .03 * math.sin(a * 3))), -r * .86 * math.cos(a) + r * (.10 * math.exp(-((a) / .30) ** 2) - .13 * math.exp(-((math.pi - a) / .26) ** 2))) for a in np.linspace(.01, math.pi - .01, 30)]
    o = lathe(name, pr, 40, m, C, True, wobble=.035, seed=seed); st = lathe(name + '_stem', [(.0002, .0002), (.0052, .0002), (.0046, .0012), (.0020, .0018), (.0016, .0046), (.0002, .0048)], 7, mm('stem', lambda: plain('stem', (.085, .095, .03), .7, spots=.4, scale=200.)), C); parent(st, o); st.location = (0, 0, r * .86 - r * .135); return place(o, loc, rot)
def oleaf(o, r):
    """橘子蒂上带的一片叶"""
    m = mm('oleaf', lambda: mats.leaf('hall_oleaf', color=(.040, .085, .022), trans_color=(.20, .34, .05), trans=.35, rough=.38)); q = grid('hall_oleaf', 0, 0, 10, 4, m, C, lambda u, v: (.003 + u * .036, (v - .5) * .019 * math.sin(math.pi * min(1, u * .93 + .04)) ** .8, .010 * math.sin(u * 2.6) + .004 * abs(2 * v - 1) - .012 * u * u)); parent(q, o); q.location = (0, 0, r * .74); q.rotation_euler = (0, 0, r * 700); return q
def peel(loc, rz, lobes=5, seed=0, size=.030, spread=1., keep=None):
    """剥开的橘子皮：从底部撕成几瓣，瓣中线松开、横向还留着原来的弧，边撕得不齐，瓤朝上"""
    a = mm('orange', lambda: _orange('hall_orange')); b = mm('pith', lambda: _pith()); rr = random.Random(seed); V = []; F = []; n, m = 24, 10; cut = [2 * math.pi * k / lobes + rr.uniform(-.34, .34) for k in range(lobes)]; cut.append(cut[0] + 2 * math.pi); R1 = size
    for k in range(lobes):
        if keep and k not in keep: continue
        c = (cut[k] + cut[k + 1]) / 2; hw = (cut[k + 1] - cut[k]) / 2; tm = rr.uniform(1.55, 2.60); c0 = rr.uniform(.05, .26) * spread; c1 = rr.uniform(-.10, .30) * spread; c2 = rr.choice([.25, .5, .9, 1.25]); psi = .06; r_, z_ = 0., 0.; ds = tm * R1 / n; P = [(0., 0., psi)]; o = Vector((seed * 3.1, k * 5.3, 0))
        for i in range(n): u = (i + 1) / n; kap = (c0 if u < .3 else c1 if u < .62 else c2) / R1; psi += kap * ds; r_ += math.cos(psi) * ds; z_ += math.sin(psi) * ds; P.append((r_, z_, psi))
        base = len(V)
        for i in range(n + 1):
            u = i / n; th = tm * u; wid = math.sin(max(.02, min(th, 3.0))); q = P[i]; jag = lambda sd: 1 + .20 * noise.noise(Vector((u * 4.5, sd * 3, 1)) + o) + .11 * noise.noise(Vector((u * 14, sd * 5, 2)) + o); tip = (1 - max(0, (u - .86) / .14) ** 2.2 * .75)
            for j in range(m + 1):
                v = 2 * j / m - 1; ph = hw * v * jag(1 if v > 0 else -1) * tip * (1 if u > .02 else 1); lat = R1 * wid * math.sin(ph * .92); up = R1 * wid * (1 - math.cos(ph)) * .80 + .0010 * noise.noise(Vector((u * 7, v * 3, 9)) + o); R_ = q[0] - math.sin(q[2]) * up; V.append((R_ * math.cos(c) - lat * math.sin(c), R_ * math.sin(c) + lat * math.cos(c), q[1] + math.cos(q[2]) * up))
        for i in range(n):
            for j in range(m): F.append((base + i * (m + 1) + j, base + i * (m + 1) + j + 1, base + (i + 1) * (m + 1) + j + 1, base + (i + 1) * (m + 1) + j)[::-1])
    o = mesh_obj('hall_peel', V, F, b, C, True); o.data.materials.append(a); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.0005); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
    if sum(p.normal.z for p in o.data.polygons) < 0: o.data.flip_normals()
    zmin = min(v.co.z for v in o.data.vertices)
    s = o.modifiers.new('s', 'SOLIDIFY'); s.thickness = .0024; s.offset = -1; s.material_offset = 1; s.material_offset_rim = 0; s2 = o.modifiers.new('sub', 'SUBSURF'); s2.levels = s2.render_levels = 1; o.data.shade_smooth(); return place(o, (loc[0], loc[1], loc[2] - zmin + .0024), (0, 0, rz))
def _pith():
    t = NT('pith'); o = t.coord('Object'); n = t.noise(o, 130., 6., .65, 1.5); c = t.mix(t.rng(n, .35, .7, 0, 1), (.80, .66, .42), (.72, .47, .20)); t.set(Base_Color=c, Roughness=.7, Normal=t.bump(n, .0012, .8), Subsurface_Weight=.15, Subsurface_Radius=(.006, .003, .001), Subsurface_Scale=.4); t.translucent((.78, .40, .09), .30); return t.mat

def bag(loc, rz):
    """敞着口塌下去的白塑料袋，里面一堆青黄橘子，滚出来两只"""
    sz = [.031, .032, .030, .029, .030, .031, .029, .030]; rr = random.Random(4); c, s_ = math.cos(rz), math.sin(rz); d = np.load(T + '/bag.npz')
    for i, p in enumerate(d['op']): r = float(d['r'][i]) if 'r' in d.files else sz[i % 8]; x, y = p[0] * c - p[1] * s_, p[0] * s_ + p[1] * c; k_ = [.99, .86, .95, .80, 1., .90, .84, .97][i % 8]; o_ = orange('hall_orange', (loc[0] + x, loc[1] + y, loc[2] + p[2] + .0012 - r * (1 - k_) * .8), r * k_, (rr.uniform(-.75, .75), rr.uniform(-.75, .75), rr.uniform(0, 6)), i); (oleaf(o_, r * k_) if i in (5, 7) else None)
    m = mm('bagm', lambda: _film('hall_bag', (.80, .82, .83), .30, .62, .10)); o = fastmesh('hall_bag', d['v'], d['f'], m); place(o, loc, (0, 0, rz)); subsurf(o, 1); q = Matrix.Rotation(rz, 3, 'Z')
    for k, (pts, w0) in enumerate((([(.040, -.098, .052), (.058, -.128, .040), (.062, -.165, .008), (.040, -.205, .0035), (.004, -.212, .0050), (-.026, -.186, .0032), (-.030, -.146, .012), (-.022, -.108, .050)], .024), ([(-.045, .098, .050), (-.060, .122, .046), (-.050, .140, .020), (-.018, .150, .0055), (.022, .146, .0040), (.044, .126, .018), (.040, .100, .052)], .022))):
        P_ = [Vector(p) for p in bez(pts, 44)]; V = []; F = []; W_ = 9            # 提手：一条压出细褶的带子，两头接在袋口上
        for i, p in enumerate(P_):
            tg = (P_[min(44, i + 1)] - P_[max(0, i - 1)]).normalized(); sd = tg.cross(Vector((0, 0, 1))); sd = sd.normalized() if sd.length > .1 else Vector((1, 0, 0)); fl = 1 - .45 * math.sin(math.pi * i / 44)
            for j in range(W_ + 1): u = j / W_ - .5; V.append(p + sd * u * w0 * fl + Vector((0, 0, .0030 * abs(math.sin(j * 1.9 + i * .22)) + .0016 * noise.noise(Vector((i * .5, j * .9, k * 5.))))))
        for i in range(44):
            for j in range(W_): F.append((i * (W_ + 1) + j, i * (W_ + 1) + j + 1, (i + 1) * (W_ + 1) + j + 1, (i + 1) * (W_ + 1) + j))
        h_ = fastmesh('hall_bag_h', np.array([tuple(v) for v in V]), np.array(F), m); place(h_, loc, (0, 0, rz))
    return o
def _film(name, col, trans, clear, rough=.24):
    """薄塑料袋：大半直接透过去，只在尖折痕上亮、在叠了几层的地方发白"""
    t = NT(name); t.t.nodes.remove(t.bsdf); o = t.coord('Object'); wv = t.n('ShaderNodeVectorMath', {'operation': 'SCALE'}, Vector=t.n('ShaderNodeTexNoise', Vector=o, Scale=22., Detail=3.).outputs[1], Scale=.030).outputs[0]; ow = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(o, ow.inputs[0]); t.l(wv, ow.inputs[1]); ow = ow.outputs[0]; v1 = t.n('ShaderNodeTexVoronoi', Vector=ow, Scale=46.).outputs[0]; v2 = t.n('ShaderNodeTexVoronoi', Vector=ow, Scale=150.).outputs[0]; ed = t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}, Vector=ow, Scale=46.).outputs[0]; nm = t.bump(t.math('ADD', v1, t.math('MULTIPLY', v2, .32)), .0060, .9)
    lw = t.n('ShaderNodeLayerWeight', Blend=.5, Normal=nm).outputs['Facing']; g = t.n('ShaderNodeBsdfGlossy', Roughness=.07); t.l(nm, g.inputs['Normal']); tr = t.n('ShaderNodeBsdfTransparent', Color=(.955, .96, .96, 1)).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=(*col, 1)); t.l(nm, df.inputs['Normal']); tl = t.n('ShaderNodeBsdfTranslucent', Color=(*col, 1)); t.l(nm, tl.inputs['Normal'])
    def mx(f, a_, b_):
        m = t.t.nodes.new('ShaderNodeMixShader')
        if hasattr(f, 'node'): t.l(f, m.inputs[0])
        else: m.inputs[0].default_value = f
        t.l(a_, m.inputs[1]); t.l(b_, m.inputs[2]); return m.outputs[0]
    milk = t.math('ADD', t.math('MULTIPLY', t.rng(lw, .25, 1., 0, 1), .42 * (1 - clear) + .10), t.rng(ed, 0, .020, .30, .055 + .10 * (1 - clear)), True); t.l(mx(t.math('MULTIPLY', fres(t, nm), 1.5, True), mx(milk, tr, mx(.62, df.outputs[0], tl.outputs[0])), g.outputs[0]), t.out.inputs['Surface']); return t.mat

def thermos_bamboo(loc, rz):
    """竹壳热水瓶：经纬竹篾编的壳，上下箍，铝肩，软木塞外扣铝盖，竹提把"""
    w = mm('wk1', lambda: _bamboo('hall_thermos_weft')); w2 = mm('wk2', lambda: _bamboo('hall_thermos_warp', (.30, .185, .075), (.17, .095, .036))); al = mm('al', lambda: plain('hall_alu', (.52, .52, .50), .33, 1., spots=.25, scale=40., bump=.0002, bump_scale=70., dust=.1)); H = .285; R0 = .066; obs = []
    def rad_at(z): u = z / H; return R0 * (1 - .10 * max(0, .14 - u) / .14 - .20 * max(0, (u - .86) / .14) ** 1.6 + .015 * math.sin(u * 3.1))
    nw = 28; nr = 40; V = []; F = []; UV = []; seg = nw * 4
    for i in range(nr):                             # 纬：一圈圈压一挑一
        z0 = .012 + (H - .022) * i / nr; hh = (H - .022) / nr * .94; tw = .0011
        base = len(V)
        for k in range(seg):
            a = 2 * math.pi * k / seg; wv = math.cos(a * nw / 2 + math.pi * i) * .0011; j = .0004 * noise.noise(Vector((k * .15, i * 3., 1)))
            for (dr, dz) in ((-tw / 2, .0002), (tw / 2, .0004), (tw * .62, hh * .5), (tw / 2, hh - .0004), (-tw / 2, hh - .0002)): z = z0 + dz + j; r = rad_at(z) + wv + dr; V.append((r * math.cos(a), r * math.sin(a), z))
        for k in range(seg):
            k2 = (k + 1) % seg
            for q in range(4): F.append((base + k * 5 + q, base + k2 * 5 + q, base + k2 * 5 + q + 1, base + k * 5 + q + 1)); u0, u1 = k / seg * .42 + i * .37, (k + 1) / seg * .42 + i * .37; UV += [(u0, q * .002 + i * .05), (u1, q * .002 + i * .05), (u1, q * .002 + .002 + i * .05), (u0, q * .002 + .002 + i * .05)]
    obs.append(mesh_obj('hall_th_weft', V, F, w, C, True, UV)); V = []; F = []; UV = []
    for k in range(nw):                             # 经：竖篾
        a = 2 * math.pi * (k + .0) / nw + rad(1.2) * math.sin(k * 7); base = len(V); wd = .0034; ns = nr * 2
        for i in range(ns + 1):
            z = .004 + (H - .006) * i / ns; r = rad_at(z) - math.cos(math.pi * i / 2 * 1. + math.pi * k) * .0009
            for s_ in (-1, 1): V.append((r * math.cos(a) - s_ * wd * math.sin(a), r * math.sin(a) + s_ * wd * math.cos(a), z))
        for i in range(ns): F.append((base + 2 * i, base + 2 * i + 1, base + 2 * i + 3, base + 2 * i + 2)); UV += [(i / ns * .28 + k * .7, k * .03), (i / ns * .28 + k * .7, k * .03 + .007), ((i + 1) / ns * .28 + k * .7, k * .03 + .007), ((i + 1) / ns * .28 + k * .7, k * .03)]
    q = mesh_obj('hall_th_warp', V, F, w2, C, True, UV); solidify(q, .0008); obs.append(q)
    for z, h in ((.0, .013), (.150, .008), (H - .010, .012)):     # 箍
        r = rad_at(z + h / 2) + .0022; obs.append(lathe('hall_th_band', [(r - .003, z), (r + .0004, z + .0004), (r + .0010, z + h / 2), (r + .0004, z + h - .0004), (r - .003, z + h)], 72, w2, C, True))
    obs.append(lathe('hall_th_liner', [(.055, .01), (.0585, .02), (.0590, .22), (.052, .262), (.040, .284)], 48, mm('liner', lambda: plain('hall_liner', (.55, .55, .56), .12, 1., dust=.2)), C, True))
    ts = H - .003; obs.append(lathe('hall_th_shoulder', [(.0535, ts), (.0530, ts + .003), (.0465, ts + .012), (.0350, ts + .021), (.0305, ts + .027), (.0300, ts + .034), (.0318, ts + .0355), (.0318, ts + .0385), (.0270, ts + .0395)], 64, mm('thsh', lambda: plain('hall_thshoulder', (.055, .125, .105), .42, .15, spots=.45, scale=45., dust=.35)), C, True, wobble=.006))
    cz = ts + .043; obs.append(lathe('hall_th_cork', [(.0255, ts + .034), (.0250, cz + .006), (.0005, cz + .006)], 32, mm('dkgap', lambda: plain('hall_dkgap', (.012, .011, .010), .8)), C)); obs.append(lathe('hall_th_cap', [(.0310, cz + .0012), (.0338, cz), (.0350, cz + .0014), (.0338, cz + .0030), (.0316, cz + .0040), (.0304, cz + .022), (.0300, cz + .023), (.0304, cz + .024), (.0290, cz + .050), (.0262, cz + .0565), (.0180, cz + .0592), (.0005, cz + .0598)], 64, mm('alcup', lambda: plain('hall_alcup', (.66, .66, .65), .24, 1., spots=.22, scale=55., bump=.0002, bump_scale=60., dust=.08)), C, True, wobble=.012, seed=4)); obs[-1].rotation_euler = (rad(1.8), rad(-1.2), 0)
    hz = [(.066, .232), (.082, .240), (.099, .226), (.104, .190), (.103, .140), (.098, .096), (.083, .074), (.065, .078)]; pr, ed = rrect(.0170, .0042, .0018, 2); obs.append(sweep('hall_th_handle', [Vector((p[0], 0, p[1])) for p in bez(hz, 34)], pr, w2, up=(0, 1, 0), edge=ed))
    for z in (.236, .080):
        for k in range(3): obs.append(tube('hall_th_tie', [Vector(((.0668 + .0016) * math.cos(b), (.0668 + .0016) * math.sin(b), z + .004 * (k - 1))) if abs(b) > .01 else Vector((.0705, 0, z + .004 * (k - 1))) for b in np.linspace(-.30, .30, 9)], .0010, w2, C, 5))
    root = empty('hall_th_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def _ragm():
    """旧格子抹布"""
    t = NT('hall_ragm'); uv = t.coord('UV'); v = t.sep(uv); g = lambda q: t.rng(t.math('SINE', t.math('MULTIPLY', q, 62.)), .1, .3, 0, 1); a, b = g(v[0]), g(v[1]); c = t.mix(t.math('MULTIPLY', t.math('ADD', a, b), .5), (.44, .43, .39), (.075, .115, .17)); c = t.mix(t.rng(t.noise(uv, 5., 6., .6), .4, .75, 0, .7), c, (.17, .145, .11)); w = t.noise(t.map(uv, (260., 260., 1)), 1., 2.); t.set(Base_Color=c, Roughness=.95, Sheen_Weight=.2, Normal=t.bump(w, .0006, .7)); t.translucent(c, .18); return t.mat
def _bamboo(name, c1=(.36, .235, .10), c2=(.21, .125, .050), rough=.38):
    """老竹篾：黄褐发亮，顺丝，UV 米"""
    t = NT(name); uv = t.coord('UV'); f = t.noise(t.map(uv, (9., 900., 1)), 1., 5., .6); g = t.noise(t.map(uv, (26., 40., 1)), 1., 4., .6); c = t.mix(t.rng(f, .3, .7, 0, 1), c1, c2); c = t.mix(t.rng(g, .45, .75, 0, .75), c, tuple(x * .45 for x in c2)); r = t.objrand(); c = t.hsv(c, .5, .95, t.rng(r, 0, 1, .85, 1.12)); c = mats._ao(t, c, .75, .012); t.set(Base_Color=c, Roughness=t.rng(g, .3, .7, rough - .08, rough + .16), Normal=t.bump(f, .0003, .7)); return t.mat

def medbox(name, size, loc, rot, front, side, seed=0, c=None, open_=False):
    """纸盒：front/side 是图集里的 (x0,y0,x1,y1)（像素，2048×1024，y 向下）。size=(宽,厚,高)，立着放。"""
    m = mm('boxes', lambda: pbr_uvtex('hall_boxes', T + '/boxes.jpg', rough=.42)); w, d, h = [k / 2 for k in size]; bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.); L = bm.loops.layers.uv.new('UVMap'); fu = lambda q, u, v: ((q[0] + (q[2] - q[0]) * u) / 2048, 1 - (q[3] - (q[3] - q[1]) * v) / 1024)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
    for f in bm.faces:
        n = f.normal
        for l in f.loops:
            p = l.vert.co; l[L].uv = fu(front, (p.x + 1) / 2 if n.y < 0 else (1 - p.x) / 2, (p.z + 1) / 2) if abs(n.y) > .5 else (fu(side, (p.z + 1) / 2, (p.y + 1) / 2) if abs(n.x) > .5 else fu(side, (p.x + 1) / 2, (p.y + 1) / 2))
    for v in bm.verts: v.co = Vector((v.co.x * w, v.co.y * d, v.co.z * h)); q = v.co * 30 + Vector((seed * 3, 0, 0)); v.co += Vector((noise.noise(q), noise.noise(q + Vector((9, 0, 0))) * 1.3, noise.noise(q + Vector((0, 9, 0))) * .6)) * .0011
    o = from_bm(name, bm, m, C); bevel(o, .0007, 2, angle=50); return place(o, loc, rot)
def pillbottle(loc):
    b = mm('pb', lambda: plain('hall_pb', (.66, .66, .62), .34, spots=.06, var=0)); o = lathe('hall_pb', [(.0005, 0), (.0195, 0), (.0210, .0014), (.0212, .052), (.0200, .056), (.0165, .058), (.0165, .061), (.0195, .0612), (.0198, .073), (.0185, .0748), (.0005, .0750)], 48, b, C); lb = lathe('hall_pb_label', [(.02135, .008), (.02135, .046)], 48, mm('boxes', lambda: 0), C); uv = lb.data.uv_layers[0].data
    for l in uv: u, v = l.uv; l.uv = ((1568 + 480 * ((u * 1.0) % 1.0001)) / 2048, 1 - (840 - 360 * v) / 1024)
    parent(lb, o); return place(o, loc, (0, 0, 2.2))

REMOTE = [(-74, -15, 8.4, 8.4, 4.2), (-74, 15, 8., 8., 4.)] + [(-57 + 10.4 * (i // 3), -13 + 13 * (i % 3), 8.8, 5.8, 1.6) for i in range(12)] + [(-11, -15, 19, 8., 3.2), (-11, 15, 19, 8., 3.2), (-14, 0, 6.5, 6.5, 3.2), (13, 0, 10, 10, 5.), (13, -14.5, 6, 12, 2.6), (13, 14.5, 6, 12, 2.6), (1.5, 0, 6, 11, 2.6), (24.5, 0, 6, 11, 2.6)] + [(39 + 9.6 * (i // 3), -13 + 13 * (i % 3), 7.6, 4.8, 1.5) for i in range(12)]
def remote(loc, rz):
    """遥控器裹着保鲜膜：橡胶按键一颗颗圆角凸起，正面整张印字；膜两头拧着"""
    m = mm('rmt', lambda: pbr_uvtex('hall_remote', T + '/remote.jpg', rough=.46, bump=.0002)); L, W, Hh = .176, .048, .0195; obs = []; rr = random.Random(8)
    def f(P): P[:, 2] += .0016 * np.cos(P[:, 0] / L * math.pi) * (P[:, 2] > 0) + .0035 * (P[:, 2] < 0) * np.abs(P[:, 0] / L * 2) ** 3; P[:, 1] *= 1 - .05 * np.cos(P[:, 0] / L * 2 * math.pi + 1); return P
    def topz(x): return Hh / 2 + .0016 * math.cos(x / L * math.pi)
    bd = rbox('hall_remote', (L, W, Hh), (0, 0, 0), mat=m, r=.0065, step=.010, wob=0, fn=f); obs.append(bd); V = []; F = []; n = 20
    for (x, y, w, h, r_) in REMOTE:           # 按键：圆角轮廓往上收两圈
        x, y, w, h, r_ = x / 1000, y / 1000, w / 1000 * .94, h / 1000 * .94, r_ / 1000 * .94; hz = rr.uniform(.0013, .0019); O = []
        for (cx, cy, a0) in ((w / 2 - r_, h / 2 - r_, 0), (-w / 2 + r_, h / 2 - r_, 90), (-w / 2 + r_, -h / 2 + r_, 180), (w / 2 - r_, -h / 2 + r_, 270)): O += [(cx + r_ * math.cos(rad(a0 + 30 * k)), cy + r_ * math.sin(rad(a0 + 30 * k))) for k in range(4)]
        base = len(V); k0 = len(O); z0 = topz(x) - .0004
        for (sc, z) in ((1., 0), (1., hz * .72), (.90, hz * .97), (.55, hz * 1.04)): V += [(x + px * sc, y + py * sc, z0 + z) for (px, py) in O]
        for j in range(3): F += [(base + j * k0 + i, base + j * k0 + (i + 1) % k0, base + (j + 1) * k0 + (i + 1) % k0, base + (j + 1) * k0 + i) for i in range(k0)]
        F.append(tuple(base + 3 * k0 + i for i in range(k0)))
    obs.append(mesh_obj('hall_rmkeys', V, F, m, C, True, [(0, 0)] * sum(len(q) for q in F)))
    for o in obs:                              # 俯视平铺 UV
        uv = o.data.uv_layers[0].data
        for l in o.data.loops: c = o.data.vertices[l.vertex_index].co; uv[l.index].uv = (c.x / .176 + .5, c.y / .048 + .5) if c.z > -.002 else (.02, .5)
    fl = mm('film', lambda: _cling()); n, k_ = 110, 56; V = []; F = []; Z0 = Hh / 2 + .0008
    for i in range(n + 1):
        u = i / n; x = (u - .5) * (L + .046); en = max(0, (abs(x) - L / 2) / .023); k = 1 / (1 + (en * 1.6) ** 2)
        for j in range(k_):
            a = 2 * math.pi * j / k_; ca, sa = math.cos(a), math.sin(a); p = 4.6; ry = (W / 2 + .0008) * math.copysign(abs(ca) ** (2 / p), ca); z_ = (Hh / 2 + (.0030 if sa > 0 else .0006)) * math.copysign(abs(sa) ** (2 / p), sa); q = Vector((x * 46, ry * 60, z_ * 60)); w = noise.noise(q) * .0010 + (.5 - abs(noise.noise(Vector((x * 22 + ry * 60, ry * 70 - x * 30, z_ * 50 + 3))))) ** 4 * .012
            tw = en * 1.2 * (1 if x > 0 else -1); s_ = 1 + .45 * en * noise.noise(Vector((a * 2.6, x * 70, 7))); Y = (ry + w * ca) * k * s_; Z1 = (z_ + w * sa) * (.22 + .78 * k) * s_; V.append((x, Y * math.cos(tw) - Z1 * math.sin(tw), max(-Hh / 2 - .0002, Y * math.sin(tw) + Z1 * math.cos(tw) - .0045 * en * (1 - k))))
        if i: b0 = (i - 1) * k_; F += [(b0 + j, b0 + (j + 1) % k_, b0 + k_ + (j + 1) % k_, b0 + k_ + j) for j in range(k_)]
    fo = mesh_obj('hall_remote_film', V, F, fl, C, True); obs.append(fo); root = empty('hall_remote_root', (loc[0], loc[1], loc[2] + Hh / 2 + .0004), (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def _cling():
    t = NT('cling'); t.t.nodes.remove(t.bsdf); o = t.coord('Object'); n = t.noise(t.map(o, (60., 160., 160.)), 1., 6., .62, 1.6); nm = t.bump(n, .0030, .8); lw = fres(t, nm); g = t.n('ShaderNodeBsdfGlossy', Roughness=.10, Normal=nm).outputs[0]; tr = t.n('ShaderNodeBsdfTransparent', Color=(.95, .95, .94, 1)).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=(.6, .6, .58, 1)).outputs[0]; m1 = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.math('ADD', t.math('MULTIPLY', lw, .85), .01, True), m1.inputs[0]); t.l(tr, m1.inputs[1]); t.l(g, m1.inputs[2]); m2 = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.rng(n, .5, .8, .01, .10), m2.inputs[0]); t.l(m1.outputs[0], m2.inputs[1]); t.l(df, m2.inputs[2]); t.l(m2.outputs[0], t.out.inputs['Surface']); return t.mat

def _coin(name, c):
    t = NT(name); uv = t.coord('UV'); h = t.tex(T + '/coin_h.png', uv, True, box=False); n = t.noise(t.coord('Object'), 260., 5., .6); r = t.objrand(); k = t.mix(t.rng(h, .25, .75, .75, 0), c, tuple(x * .22 for x in c)); k = t.mix(t.rng(n, .45, .75, 0, .55), k, tuple(x * .40 for x in c)); k = t.hsv(k, .5, 1., t.rng(r, 0, 1, .7, 1.05)); t.set(Base_Color=k, Metallic=1., Roughness=t.rng(n, .3, .7, .26, .52), Normal=t.bump(h, .0006, 1.)); return t.mat
def coins(pts):
    """一把零钱：钢色一元、黄铜色五角、几个小的。只做边齿和内圈，不刻真币图案。"""
    st = mm('coin1', lambda: _coin('hall_coin_st', (.42, .41, .39))); br = mm('coin2', lambda: _coin('hall_coin_br', (.38, .26, .115))); S = []
    for (r, h, m) in ((.0125, .00185, st), (.01025, .00165, br), (.0095, .0018, st)):
        q = lathe('src_coin', [(.0004, .0002), (r * .80, .0002), (r * .84, .0), (r - .0003, 0), (r, .0003), (r, h - .0003), (r - .0003, h), (r * .84, h), (r * .80, h - .00022), (r * .52, h - .00022), (r * .50, h - .00020), (r * .30, h - .00020), (.0004, h - .00020)], 44, m, C); S.append(q); uv = q.data.uv_layers[0].data
        for l_ in q.data.loops: c_ = q.data.vertices[l_.vertex_index].co; uv[l_.index].uv = (c_.x / 2 / r + .5, c_.y / 2 / r + .5)
    for (k, x, y, z, tx, ty) in pts: dup(S[k], (x, y, Z + z), (tx, ty, R.uniform(0, 6)), name='hall_coin')
    for q in S: bpy.data.objects.remove(q)

def fan(loc, rot, s=1.):
    """蒲扇：棕榈叶放射状折棱，桃形，包边缝线，叶柄劈开当把"""
    m = mm('fan', lambda: _fan()); ed = mm('fan_e', lambda: _bamboo('hall_fan_edge', (.46, .33, .16), (.28, .18, .075), .6)); n, k = 150, 26; V = []; F = []; UV = []; obs = []
    def rim(a):          # a: 从把手反方向起的角度 -pi..pi
        t = abs(a) / math.pi; return .150 * (1 - .06 * math.cos(2 * a)) * (1 - .42 * max(0, (t - .70) / .30) ** 1.5) * (1 + .012 * math.sin(a * 5 + 1))
    for i in range(n + 1):
        a = -rad(163) + 2 * rad(163) * i / n; R1 = rim(a)
        for j in range(k + 1): v = j / k; r = R1 * (.035 + .965 * v); z = ((i % 2) - .5) * .0042 * min(1, v * 3) * (1 - .3 * v) + .010 * v * v * math.cos(a * 1.5) + .004 * noise.noise(Vector((a * 2, v * 3, 1))); V.append((r * math.cos(a), r * math.sin(a), z)); 
    for i in range(n):
        for j in range(k): q = (i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j + 1, (i + 1) * (k + 1) + j); F.append(q); UV += [(i / n, j / k), (i / n, (j + 1) / k), ((i + 1) / n, (j + 1) / k), ((i + 1) / n, j / k)]
    o = mesh_obj('hall_fan', V, F, m, C, False, UV); obs.append(o); rp = [Vector(V[i * (k + 1) + k]) for i in range(n + 1)]; rp = [Vector((p.x, p.y, .010 * math.cos(a * 1.5) + .002)) for p, a in zip(rp, [-rad(163) + 2 * rad(163) * i / n for i in range(n + 1)])]; pr, e = rrect(.0050, .0056, .0018, 2); obs.append(sweep('hall_fan_edge', rp, pr, ed, edge=e))
    obs.append(sweep('hall_fan_handle', [Vector(p) for p in bez([(.055, 0, .006), (0, 0, .005), (-.05, .002, .004), (-.12, .003, .004), (-.19, .002, .005)], 24)], rrect(.013, .0085, .003, 2)[0], ed, edge=rrect(.013, .0085, .003, 2)[1], scale=[.35 + .65 * min(1, i / 9) for i in range(25)]))
    root = empty('hall_fan_root', loc, rot, C); root.scale = (s,) * 3; [parent(q, root) for q in obs]; return root
def _fan():
    t = NT('hall_fan'); uv = t.coord('UV'); f = t.noise(t.map(uv, (420., 3., 1)), 1., 5., .6); g = t.noise(t.map(uv, (75., 2.5, 1)), 1., 4.); c = t.mix(t.rng(f, .3, .7, 0, 1), (.60, .49, .29), (.43, .31, .145)); c = t.mix(t.rng(g, .48, .72, 0, .7), c, (.34, .23, .10)); v = t.sep(uv)[1]; c = t.mix(t.rng(v, .0, .25, .55, 0), c, (.27, .17, .07)); t.set(Base_Color=c, Roughness=.55, Normal=t.bump(f, .0004, .6)); t.translucent(t.hsv(c, .5, 1.1, 1.1), .28); return t.mat

def pen(loc, rz):
    """圆珠笔：透明杆看得见芯，蓝帽"""
    cl = mm('pen_c', lambda: fake_glass('hall_pen', (.92, .95, .96), 1.45, .08, .1)); bl = mm('pen_b', lambda: plain('hall_penb', (.020, .055, .22), .35, spots=.1)); L = [lathe('hall_pen_b', [(.0004, 0), (.0008, .002), (.0026, .011), (.0040, .017), (.0041, .128), (.0004, .1285)], 10, cl, C), lathe('hall_pen_r', [(.0004, .001), (.0013, .012), (.0013, .118), (.0004, .1185)], 8, bl, C), lathe('hall_pen_c', [(.0004, .147), (.0046, .1465), (.0050, .140), (.0051, .098), (.0046, .097), (.0004, .097)], 16, bl, C)]; L.append(rbox('hall_pen_clip', (.036, .0030, .0011), (.0066, 0, .124), (0, rad(90), 0), bl, .0004, .02, 0))
    root = empty('hall_pen_root', (loc[0], loc[1], loc[2] + .0051), (rad(90), 0, rz), C); [parent(q, root) for q in L]; return root
def toothpicks(loc):
    """牙签筒：小玻璃瓶里插着半筒牙签"""
    g = mm('gl', lambda: 0); w = mm('tp', lambda: plain('hall_tpick', (.52, .38, .20), .7, var=.2)); lathe('hall_tpjar', [(.0004, .0005), (.0170, .0004), (.0185, .003), (.0186, .044), (.0178, .047), (.0186, .050), (.0176, .0505), (.0166, .047), (.0170, .044), (.0170, .005), (.0004, .0035)], 36, g, C, True, loc, wobble=.004); rr = random.Random(12)
    for i in range(38): a, b = rr.uniform(0, 6.28), rr.uniform(0, 6.28); r0, r1 = .012 * math.sqrt(rr.random()), .0155 * math.sqrt(rr.random()); tube('hall_tpick', [Vector(loc) + Vector((r0 * math.cos(a), r0 * math.sin(a), .004)), Vector(loc) + Vector((r1 * math.cos(b), r1 * math.sin(b), .064 + rr.uniform(-.003, .004)))], .0009, w, C, 4, smooth=False)
def powerbank(loc, rz):
    """回家的人带来的充电宝和线：线绕一圈从桌边垂下去"""
    bk = mm('pbk', lambda: plain('hall_pbank', (.030, .032, .036), .42, spots=.12, bump=.00015, bump_scale=1200.)); wh = mm('cab', lambda: plain('hall_cable', (.58, .57, .53), .45, spots=.12, scale=30.)); q = Matrix.Rotation(rz, 3, 'Z'); rbox('hall_pbank', (.136, .066, .0145), Vector(loc) + Vector((0, 0, .0073)), (0, 0, rz), bk, .0045, .02, 0); rbox('hall_usb', (.020, .0125, .0062), Vector(loc) + q @ Vector((.077, .012, 0)) + Vector((0, 0, .0076)), (0, 0, rz), wh, .0016, .01, 0)
    for k in range(4): rbox('hall_pb_led', (.0022, .0022, .0004), Vector(loc) + q @ Vector((.045 - k * .006, -.022, 0)) + Vector((0, 0, .0146)), (0, 0, rz), mm('led', lambda: plain('hall_led', (.35, .42, .46), .3)), .0004, .01, 0)
    z = TZ + .0022; tube('hall_cable', [Vector(loc) + q @ Vector((.087, .012, 0)) + Vector((0, 0, .0070)), Vector(loc) + q @ Vector((.105, .014, 0)) + Vector((0, 0, .003)), (-.468, 3.760, z), (-.430, 3.725, z), (-.395, 3.755, z), (-.405, 3.800, z + .003), (-.455, 3.815, z), (-.505, 3.790, z), (-.531, 3.778, z + .0005), (-.542, 3.774, z - .020), (-.543, 3.776, z - .12), (-.538, 3.790, z - .25), (-.545, 3.800, z - .45), (-.550, 3.806, FZ + .12), (-.556, 3.814, FZ + .022), (-.582, 3.828, FZ + .0026), (-.632, 3.800, FZ + .0022), (-.618, 3.742, FZ + .0022), (-.566, 3.722, FZ + .0024), (-.530, 3.726, FZ + .0036)], .0018, wh, C, 8); rbox('hall_usb2', (.021, .0125, .0062), (-.518, 3.727, FZ + .0035), (0, 0, rad(6)), wh, .0016, .01, 0)
def tbox(name, size, loc, rot, mat, front, side, top=None, seed=0, dent=.0011, bev=.0007, lid=True, cuts=3, dims=(1, 1)):
    """印刷纸盒/纸箱：front、side、top 是贴图里的 (u0,v0,u1,v1)（v 向上）。lid=False 去掉顶面"""
    w, d, h = [k / 2 for k in size]; top = top or side; bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True); L = bm.loops.layers.uv.new('UVMap'); fu = lambda q, u, v: (q[0] + (q[2] - q[0]) * u, q[1] + (q[3] - q[1]) * v)
    for f in bm.faces:
        n = f.normal
        for l in f.loops: p = l.vert.co; l[L].uv = fu(front, (p.x + 1) / 2 if n.y < 0 else (1 - p.x) / 2, (p.z + 1) / 2) if abs(n.y) > .5 else (fu(side, (p.y + 1) / 2 if n.x > 0 else (1 - p.y) / 2, (p.z + 1) / 2) if abs(n.x) > .5 else fu(top, (p.x + 1) / 2, (p.y + 1) / 2))
    if not lid: bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z > .5], context='FACES')
    k = 1.2 / max(size)
    for v in bm.verts: v.co = Vector((v.co.x * w, v.co.y * d, v.co.z * h)); q = v.co * k * 1.6 + Vector((seed * 3.7, 0, 0)); v.co += Vector((noise.noise(q), noise.noise(q + Vector((9, 0, 0))) * 1.3, noise.noise(q + Vector((0, 9, 0))) * .6)) * dent
    o = from_bm(name, bm, mat, C); bevel(o, bev, 2, angle=50); return place(o, loc, rot)
def med(name, size, loc, rot, front, side, seed=0): fu = lambda q: (q[0] / 2048, 1 - q[3] / 1024, q[2] / 2048, 1 - q[1] / 1024); return tbox(name, size, loc, rot, mm('boxes', lambda: pbr_uvtex('hall_boxes', T + '/boxes.jpg', rough=.42)), fu(front), fu(side), None, seed)
def jar(loc, rz=0., fill=(.050, .038, .012), lid=(.30, .028, .022)):
    """酱瓜瓶：玻璃、里面半瓶东西、标签、红铁皮盖"""
    g = mm('gl', lambda: 0); lb = mm('lbl', lambda: pbr_uvtex('hall_label', T + '/label.jpg', rough=.45)); r, H = .0335, .098; obs = [lathe('hall_jar_g', [(.0005, .0006), (r - .003, .0004), (r, .004), (r + .0004, .012), (r + .0004, .072), (r - .004, .083), (r - .0065, .088), (r - .0065, .096), (r - .0085, .096), (r - .0090, .088), (r - .0065, .081), (r - .0024, .071), (r - .0024, .010), (r - .006, .006), (.0005, .0055)], 48, g, C, True, wobble=.003), lathe('hall_jar_f', [(.0005, .0060), (r - .0066, .0064), (r - .0022, .0106), (r - .0022, .058), (r - .008, .0595), (.0005, .058)], 40, mm('pick', lambda: plain('hall_pickle', fill, .25, spots=.6, scale=90., bump=.002, bump_scale=120., var=0)), C, True, wobble=.01, seed=2), lathe('hall_jar_lid', [(.0005, .1035), (r - .009, .1035), (r - .0045, .1025), (r - .0035, .100), (r - .0035, .091), (r - .0042, .0895), (r - .006, .0895)], 48, mm('jlid', lambda: plain('hall_jlid', lid, .35, .3, spots=.35, scale=40., dust=.15)), C)]
    l_ = lathe('hall_jar_lb', [(r + .0009, .018), (r + .0009, .064)], 48, lb, C); uv = l_.data.uv_layers[0].data; bm = bmesh.new(); bm.from_mesh(l_.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().y > .010], context='FACES'); bm.to_mesh(l_.data); bm.free(); me = l_.data
    for l in me.loops: v = me.vertices[l.vertex_index].co; a = (math.atan2(v.y, v.x) + math.pi) / math.pi; a = 0 if a > 1.7 else min(1, a); me.uv_layers[0].data[l.index].uv = (.5 * a, (v.z - .018) / .046)
    root = empty('hall_jar_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs + [l_]]; return root
def roll(loc, rot):
    """卷纸：端面一圈圈纸边，外面松了一圈，纸头撕得不齐、耷拉着；整卷有点压扁"""
    m = mm('tissue', lambda: _tissue()); e = mm('tissue_e', lambda: _tissue_end()); k = mm('kraft', lambda: plain('hall_kraft', (.28, .20, .115), .85, spots=.25)); R1, H = .049, .098; sq = lambda a: 1 + .030 * math.cos(2 * a + .6) + .012 * math.cos(3 * a)
    V = []; F = []; mi = []; n = 72; lay = [(.0208, .0), (.026, .0004), (.032, -.0003), (.038, .0005), (.0435, .0001), (R1 - .0012, .0006), (R1, -.0004)]
    for (r_, dz) in lay: V += [(r_ * sq(a) * math.cos(a), r_ * sq(a) * math.sin(a), H + dz + .0008 * noise.noise(Vector((r_ * 260, a * 1.5, 2)))) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    for j in range(len(lay) - 1): F += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for i in range(n)]
    mi = [0] * len(F); b0 = len(V)
    for z in (H - .0010, H * .7, H * .35, .0012, 0): V += [(R1 * sq(a) * (1 + .010 * noise.noise(Vector((a * 1.2, z * 30, 4)))) * math.cos(a), R1 * sq(a) * (1 + .010 * noise.noise(Vector((a * 1.2, z * 30, 4)))) * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    p0 = (len(lay) - 1) * n
    for i in range(n): F.append((p0 + i, p0 + (i + 1) % n, b0 + (i + 1) % n, b0 + i)); mi.append(1)
    for j in range(4): F += [(b0 + j * n + i, b0 + j * n + (i + 1) % n, b0 + (j + 1) * n + (i + 1) % n, b0 + (j + 1) * n + i) for i in range(n)]; mi += [1] * n
    o = mesh_obj('hall_roll', V, F, e, C, True); o.data.materials.append(m); o.data.polygons.foreach_set('material_index', mi); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); c = lathe('hall_roll_c', [(.0209, -.0002), (.0209, H - .001), (.0198, H - .001), (.0198, 0), (.0209, -.0002)], 40, k, C)
    def tail(u, v):            # 外面松开的一圈半，越到头离得越远
        a = 1.9 - u * 2 * math.pi * 1.28; g = .0004 + .0030 * u ** 2 + (.040 * max(0, u - .80) / .20 * max(0, u - .80) / .20 if u > .8 else 0); rr_ = R1 * sq(a) + g + .0009 * noise.noise(Vector((u * 14, v * 3, 7))) * (.3 + u); jag = .004 * noise.noise(Vector((v * 22, 5, 1))) * (u > .985); a -= jag / R1; return (rr_ * math.cos(a), rr_ * math.sin(a), .0006 + v * (H - .001) + .0022 * math.sin(u * 9) * u - .006 * max(0, u - .86) / .14 * (1 - v))
    q = grid('hall_roll_t', 0, 0, 90, 16, m, C, tail); root = empty('hall_roll_root', loc, rot, C); [parent(x, root) for x in (o, c, q)]; return root
def _tissue():
    t = NT('hall_tissue'); o = t.coord('Object'); v = t.n('ShaderNodeTexVoronoi', Vector=o, Scale=420.).outputs[0]; n = t.noise(o, 60., 4.); t.set(Base_Color=t.mix(n, (.70, .69, .66), (.60, .58, .54)), Roughness=.95, Normal=t.bump(t.math('ADD', v, n), .0007, .7)); t.translucent((.72, .71, .67), .35); return t.mat
def _tissue_end():
    """卷纸端面：密密的纸边，深浅不匀的同心圈"""
    t = NT('hall_tissue_end'); o = t.coord('Object'); s_ = t.sep(o); rr = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', s_[0], s_[0]), t.math('MULTIPLY', s_[1], s_[1]))); w = t.n('ShaderNodeTexNoise', {'noise_dimensions': '1D'}, W=t.math('MULTIPLY', rr, 900.), Scale=1., Detail=5., Roughness=.7).outputs[0]; n = t.noise(o, 40., 4.); c = t.mix(t.rng(w, .30, .70, 0, 1), (.40, .375, .335), (.74, .72, .68)); c = t.mix(t.rng(n, .4, .75, 0, .3), c, (.50, .46, .40)); t.set(Base_Color=c, Roughness=.95, Normal=t.bump(w, .0016, .9)); return t.mat
def scissors(loc, rz, op=.16):
    """黑把旧剪刀"""
    st = mm('scst', lambda: plain('hall_scst', (.30, .30, .295), .30, 1., spots=.45, scale=60., bump=.0002, bump_scale=300.)); bk = mm('scbk', lambda: plain('hall_scbk', (.022, .021, .021), .45, spots=.3, scale=60.)); obs = []
    for s_ in (-1, 1):
        V = [(-.004, -.0060, 0), (.012, -.0068, 0), (.098, -.0004, 0), (.099, .0006, 0), (.012, .0044, 0), (-.004, .0050, 0)]; V = V + [(x, y, .0017) for x, y, z in V]; n = 6; F = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]; b = mesh_obj('hall_sc_bl', [(x, y * s_, z + (.0017 if s_ > 0 else 0)) for x, y, z in V], F, st, C); bevel(b, .0004, 1); L = [(-.004, 0, .0017), (-.022, .004 * s_, .0025), (-.040, .012 * s_, .0035)]; ring = [(-.066 + .027 * math.cos(a), (.020 + .0155 * math.sin(a)) * s_, .0042) for a in np.linspace(0, 2 * math.pi, 26, endpoint=False)]
        g = [b, tube('hall_sc_arm', L, [.0040, .0036, .0034], bk, C, 8), tube('hall_sc_ring', ring, .0036, bk, C, 8, cyclic=True)]; e = empty('hall_sc_half', (0, 0, 0), (0, 0, op / 2 * s_), C); [parent(q, e) for q in g]; obs.append(e)
    obs.append(lathe('hall_sc_pin', [(.0005, .0046), (.0024, .0044), (.0032, .0036), (.0032, .0)], 14, st, C)); root = empty('hall_sc_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def flat(name, w, h, loc, rz, tex, uv, seed=0, wave=.0012, curl=.004, n=14):
    """平放的单张纸"""
    o = sheet(name, w, h, mm('fl_' + tex, lambda: _paper('hall_fl_' + tex, f'{T}/{tex}.jpg', .15, .7)), seed, curl, wave, (.4, 1.6, .2, .9), n, n, uv); o.matrix_basis = Matrix.Translation(loc) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Rotation(rad(-90), 4, 'X'); return o
def book(name, size, loc, rz, col, seed=0):
    """本子：软封面、纸芯"""
    w, d, h = size; c = mm(name + 'c', lambda: plain(name + '_c', col, .5, spots=.3, scale=12., bump=.0003, bump_scale=200.)); pg = mm('oldp', lambda: plain('hall_oldpaper', (.40, .34, .24), .9, spots=.25, var=.2)); obs = [rbox(name + '_p', (w - .004, d - .003, h - .0010), (0, 0, h / 2), mat=pg, r=.0006, step=.04, wob=.0005, seed=seed), grid(name + '_t', 0, 0, 10, 10, c, C, lambda u, v: ((u - .5) * w, (v - .5) * d, h + .0002 + .006 * max(0, u - .7) ** 2 * (1 + v) / .09)), grid(name + '_b', w, d, 2, 2, c, C)]
    root = empty(name + '_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def tabletop():
    """东西互相压着：报纸一角压在碟子底下、单子垫着缸子、药盒摞着、橘子袋敞口塌着挤到碗碟边上。坐标按桌子正的时候写，最后整桌转。"""
    rr = random.Random(11); oldn = newspaper(P2(.262, 3.838), rad(158), 1, .35); news = newspaper(P2(.158, 4.010) + Vector((0, 0, .0016)), rad(192)); bk = book('hall_nb', (.185, .132, .0052), P2(-.335, 4.045), rad(204), (.045, .085, .14), 5); bill = flat('hall_bill', .205, .150, P2(-.262, 4.088) + Vector((0, 0, .0066)), rad(171), 'bills', (0, 0, .49, 1), 4, .0010, .006)
    drop = bvh([oldn, news, bk]); glasses((.098, 4.012, drop(.098, 4.012) + .0145), rad(203)); pen((.262, 4.050, drop(.262, 4.050) + .0008), rad(58)); mug(P2(-.318, 4.062) + Vector((0, 0, .0066)), rad(131)); tea_glass(P2(.040, 3.652))
    tilt = Vector((.063, .030, 0)).normalized() * .026; M = Matrix.Translation(P2(-.060, 3.806) + Vector((0, 0, .0030))) @ Euler((tilt.y, -tilt.x, .3)).to_matrix().to_4x4(); dh = dish('dish', .083, .021, (0, 0, 0), c=(.63, .63, .60), seed=5); dh.matrix_basis = M; pile((-.060, 3.806, Z), .083, rr, M, drop)
    peel((-.108, 3.945, Z), .9, 4, 2, .0275); peel((.010, 3.905, drop(.010, 3.905) + .0006), 2.2, 4, 7, .0275, 1., (1, 2)); peel((-.195, 3.990, Z), 4.1, 5, 12, .028, 1.2, (3,))
    bag(P2(-.352, 3.690), rad(35)); settle(orange('hall_orange', P2(-.205, 3.655) + Vector((0, 0, .0245)), .0285, (2.5, .35, 1), 11)); settle(orange('hall_orange', P2(-.455, 3.845) + Vector((0, 0, .0255)), .0295, (1.9, .3, 1), 12)); roll(P2(-.448, 3.925), (0, 0, rad(150)))
    thermos_bamboo(P2(.318, 3.488), rad(8)); med('hall_box2', (.105, .058, .024), P2(.205, 3.572) + Vector((0, 0, .012)), (0, 0, rad(196)), (1024, 0, 2048, 460), (500, 860, 980, 1024), 2); med('hall_box1', (.092, .062, .022), P2(.198, 3.566) + Vector((0, 0, .0355)), (0, 0, rad(171)), (0, 0, 1000, 460), (0, 860, 480, 1024), 1); med('hall_box3', (.100, .021, .056), P2(.170, 3.470) + Vector((0, 0, .0285)), (rad(-13), 0, rad(187)), (0, 480, 760, 840), (1000, 860, 1480, 1024), 3); med('hall_box4', (.088, .020, .052), P2(.205, 3.438) + Vector((0, 0, .026)), (0, 0, rad(176)), (784, 480, 1544, 840), (1500, 860, 2040, 1024), 4); pillbottle(P2(.120, 3.545)); jar(P2(.103, 3.470), 2.9)
    dish('plate', .098, .019, P2(-.150, 3.470), c=(.66, .66, .62), seed=9); o = dish('bowl', .074, .062, P2(-.148, 3.467) + Vector((0, 0, .062 + .0085)), T + '/bowl.jpg', seed=10, flat=.42, inv=True, rz=.7)
    ck = mm('chop', lambda: _bamboo('hall_chop', (.26, .125, .045), (.13, .060, .022), .4))
    for k, (x0, y0, x1, y1) in enumerate(((-.262, 3.452, -.030, 3.418), (-.258, 3.440, -.028, 3.431))): tube('hall_chop', [(x0, y0, TZ + .0232), (x1, y1, TZ + .0222)], [.0036, .0022], ck, C, 8, smooth=False)
    remote(P2(-.168, 4.092) + Vector((0, 0, .0078)), rad(158)); fan(P2(.298, 3.722) + Vector((0, 0, .0160)), (rad(-6.5), rad(1.5), rad(186)), .92); scissors((-.018, 4.158, drop(.02, 4.150) - .0030), rad(17)); toothpicks(P2(-.268, 3.508)); powerbank(P2(-.455, 4.075), rad(-97))
    coins([(0, -.142, 4.170, 0, 0, 0), (1, -.120, 4.182, 0, 0, 0), (0, -.158, 4.186, 0, 0, 0), (1, -.151, 4.177, .0017, .05, -.07), (2, -.098, 4.166, 0, 0, 0)])
    npzcloth('rag', 'hall_rag', mm('ragm', lambda: _ragm()), P2(-.020, 3.345) + Vector((0, 0, .0008)), rad(30), 1, .0014, .82); npzcloth('crump', 'hall_crump', mm('bagm2', lambda: _film('hall_bag2', (.82, .83, .84), .30, .74, .10)), P2(.395, 3.625) + Vector((0, 0, .001)), rad(70), 1, 0, .80)

# ====================================================== 墙上和条案 ======================================================
WALL = {'N': (lambda u, off: (u, 6.36 - off), 0.), 'W': (lambda u, off: (-2.10 + off, u), 90.), 'E': (lambda u, off: (2.10 - off, u), -90.), 'S': (lambda u, off: (u, .24 + off), 180.)}
def onwall(ob, w, u, z, off=.004, tilt=0., lean=0.):
    """挂到墙上：w=N/W/E/S，u=沿墙的世界坐标，z=中心高。tilt=歪几度，lean=上沿往外倾几度"""
    f, a = WALL[w]; x, y = f(u, off); ob.location = (x, y, z); ob.rotation_euler = (Matrix.Rotation(rad(a), 3, 'Z') @ Matrix.Rotation(rad(tilt), 3, 'Y') @ Matrix.Rotation(rad(lean), 3, 'X')).to_euler(); return ob
def sheet(name, w, h, mat, seed=0, curl=.012, wave=.003, corners=(1, 1, 1, 1), nx=22, ny=22, uv=(0, 0, 1, 1), hang=False, bulge=0.):
    """贴墙的纸：正面朝 -y，局部 x 向右 z 向上。corners=左下右下左上右上四个角翘多少；hang=上边固定下边松"""
    o = Vector((seed * 3.1, seed * 1.7, 0))
    def f(u, v):
        x, z = (u - .5) * w, (v - .5) * h; y = -wave * (.6 + noise.noise(Vector((u * 2.2, v * 2.2, 0)) + o)) - bulge * math.sin(math.pi * u) * math.sin(math.pi * v)
        for k, (cu, cv) in zip(corners, ((0, 0), (1, 0), (0, 1), (1, 1))): d = math.hypot((u - cu) * w, (v - cv) * h); y -= k * curl * max(0., 1 - d / (.23 * min(w, h) + .03)) ** 2
        if hang: y -= wave * 2.2 * (1 - v) * (1 + noise.noise(Vector((u * 1.5, v * 3, 5)) + o)) + curl * .8 * max(0, .12 - v) / .12 * (.4 + .6 * abs(2 * u - 1))
        return (x, y, z)
    b = grid(name, w, h, nx, ny, mat, C, f)
    for l in b.data.uv_layers[0].data: l.uv = (uv[0] + (uv[2] - uv[0]) * l.uv.x, uv[1] + (uv[3] - uv[1]) * l.uv.y)
    return b
def tape(w, u, z, L=.05, W=.018, rot=0., off=.0062):
    m = mm('tape', lambda: _tape()); o = sheet('hall_tape', L, W, m, int(u * 100), .002, .0004, nx=4, ny=2); onwall(o, w, u, z, off, rot); return o
def _tape():
    t = NT('hall_tape'); n = t.noise(t.coord('Object'), 60., 5.); t.set(Base_Color=t.mix(n, (.36, .235, .085), (.50, .37, .17)), Roughness=.25); tr = t.n('ShaderNodeBsdfTransparent', Color=(.92, .80, .55, 1)).outputs[0]; mx = t.t.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .62; t.l(t.bsdf.outputs[0], mx.inputs[1]); t.l(tr, mx.inputs[2]); t.l(mx.outputs[0], t.out.inputs['Surface']); return t.mat
def pmat(k, rough=.55, trans=.0, spec=.3, bump=.00010): return mm('p_' + k, lambda: _paper('hall_' + k, f'{T}/{k}.jpg', trans, rough, bump))
def nail(w, u, z, off=.0, L=.03):
    o = tube('hall_nail', [(0, 0, 0), (0, -L, .003)], .0014, M('iron_rust'), C, 5, smooth=False); hd = lathe('hall_nailhd', [(.0002, 0), (.0034, .0002), (.0034, .0009), (.0002, .0014)], 8, M('iron_rust'), C, rot=(rad(90), 0, 0), loc=(0, -L, .003)); parent(hd, o); return onwall(o, w, u, z, off)

def altar():
    """条案：翘头、牙子、两头带托泥的板腿，底下塞着东西"""
    ms = LAC(); L, D, H = 2.40, .40, 1.05; cx, cy = -.02, 6.36 - .022 - D / 2; z1 = FZ + H
    def flat(P): P[:, 2] -= .0045 * (1 - (2 * P[:, 0] / L) ** 2); return P
    rbox('hall_altar_top', (L, D, .046), (cx, cy, z1 - .023), (0, 0, rad(.35)), ms, .007, .06, .0018, 201, fn=flat, edge_w=.014)
    for sx in (-1, 1):
        def horn(P, sx=sx): u = np.clip((P[:, 0] * sx + .06) / .12, 0, 1); P[:, 2] += .030 * u ** 2; return P
        rbox('hall_altar_horn', (.12, D - .006, .030), (cx + sx * (L / 2 - .050), cy, z1 + .012), (0, 0, 0), ms, .006, .02, .0006, 203 + sx, fn=horn)
    rbox('hall_altar_apron', (L - .30, .022, .085), (cx, cy - D / 2 + .050, z1 - .046 - .0425), (0, 0, 0), ms, .004, .05, .001, 206, fn=lambda P: np.column_stack([P[:, 0], P[:, 1], P[:, 2] + (P[:, 2] < 0) * .030 * np.clip(1 - (np.abs(P[:, 0]) / 1.02) ** 8, 0, 1)]))
    rbox('hall_altar_apron', (L - .30, .022, .060), (cx, cy + D / 2 - .050, z1 - .046 - .03), (0, 0, 0), ms, .004, .06, .001, 207)
    for sx in (-1, 1):
        x = cx + sx * (L / 2 - .235)
        for sy in (-1, 1): rbox('hall_altar_leg', (H - .046, .058, .044), (x + sx * .008, cy + sy * (D / 2 - .050), FZ + (H - .046) / 2), (0, rad(90 - sx * .9), 0), ms, .006, .05, .0012, 210 + sx * 2 + sy, edge_w=.008)
        rbox('hall_altar_foot', (D - .02, .066, .045), (x + sx * .016, cy, FZ + .0225), (0, 0, rad(90)), ms, .008, .05, .001, 220 + sx); rbox('hall_altar_side', (H - .30, D - .15, .014), (x + sx * .006, cy, FZ + .12 + (H - .30) / 2), (0, rad(90), 0), ms, .003, .06, .001, 224 + sx)
        for zz in (.13, H - .20): rbox('hall_altar_rail', (D - .10, .030, .034), (x + sx * .006, cy, FZ + zz), (0, 0, rad(90)), ms, .004, .05, .001, 228 + sx)
    return cx, cy, z1

def scroll_set():
    """中堂 + 对联"""
    W, H = .640, 1.42; zt = 2.735; u = -.012; o = sheet('hall_scroll', W, H, pmat('scroll', .62), 1, .006, .0035, (0, 0, 0, 0), 18, 40, hang=True); onwall(o, 'N', u, zt - H / 2, .012, .9)
    wd = mm('roller', lambda: plain('hall_roller', (.035, .014, .009), .35, spots=.4, scale=20.)); r = tube('hall_scroll_roller', [(-W / 2 - .026, 0, 0), (W / 2 + .026, 0, 0)], .0125, wd, C, 12, smooth=False); onwall(r, 'N', u - .011, zt - H - .006, .028, .9); t = rbox('hall_scroll_batten', (W + .012, .012, .016), mat=wd, r=.003, seed=5); onwall(t, 'N', u + .011, zt + .004, .010, .9)
    c = tube('hall_scroll_cord', [(-.17, 0, 0), (0, -.002, .082), (.17, 0, 0)], .0013, M('rope'), C, 5, smooth=False); onwall(c, 'N', u + .012, zt + .012, .010, .9); nail('N', u + .014, zt + .088, .0, .022)
    m = pmat('couplet', .60); hh = 1.27; w = .285
    a = sheet('hall_couplet', w, hh, m, 2, .010, .003, (.6, 1.6, .2, .1), 10, 34, uv=(0, 0, .499, 1)); onwall(a, 'N', .575, 2.028, .005, -1.3); b = sheet('hall_couplet', w, hh, m, 3, .010, .003, (2.2, .3, .1, .9), 10, 34, uv=(.501, 0, 1, 1)); onwall(b, 'N', -.560, 2.052, .005, .9)

def clock(loc, rz):
    """老座钟：木壳、圆玻璃面、下面一扇玻璃小门看得见摆"""
    ms = LAC(); obs = []; W, D, H = .25, .125, .33; add = lambda o: (obs.append(o), o)[1]
    add(rbox('hall_clock_base', (W + .05, D + .03, .034), (0, 0, .017), mat=ms, r=.007, step=.03, seed=301)); add(rbox('hall_clock_step', (W + .02, D + .012, .016), (0, 0, .042), mat=ms, r=.005, step=.03, seed=302)); add(rbox('hall_clock_body', (W, D, H), (0, 0, .05 + H / 2), mat=ms, r=.004, step=.03, seed=303)); add(rbox('hall_clock_cor', (W + .036, D + .026, .020), (0, 0, .05 + H + .010), mat=ms, r=.006, step=.03, seed=304))
    V = []; F = []; UV = []; n = 26; d2 = D / 2       # 顶上的拱
    pts = [((W + .012) / 2 * math.cos(a), .070 * math.sin(a) ** .8) for a in np.linspace(0, math.pi, n)]
    for (x, z) in pts: V += [(x, -d2, .07 + H + z), (x, d2, .07 + H + z)]
    for i in range(n - 1): F.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)); UV += [(pts[i][0], 0), (pts[i][0], D), (pts[i + 1][0], D), (pts[i + 1][0], 0)]
    F.append(tuple(2 * i for i in range(n))[::-1]); UV += [(p[0], p[1]) for p in pts][::-1]; F.append(tuple(2 * i + 1 for i in range(n))); UV += [(p[0], p[1]) for p in pts]; o = mesh_obj('hall_clock_arch', V, F, ms, C, False, UV); bevel(o, .003, 2); add(o)
    bz = mm('brass', lambda: plain('hall_brass', (.42, .28, .10), .30, 1., spots=.5, scale=30., dust=.25)); zc = .05 + H - .118; y = -D / 2; f = mesh_obj('hall_clock_face', [(0, y - .003, zc)] + [(.092 * math.cos(a), y - .003, zc + .092 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)], [(0, i + 1, (i + 1) % 48 + 1) for i in range(48)], pmat('clock', .5), C, False, sum([[(.5, .5), (.5 + .5 * math.cos(2 * math.pi * i / 48), .5 + .5 * math.sin(2 * math.pi * i / 48)), (.5 + .5 * math.cos(2 * math.pi * (i + 1) / 48), .5 + .5 * math.sin(2 * math.pi * (i + 1) / 48))] for i in range(48)], [])); add(f)
    add(lathe('hall_clock_bezel', [(.091, 0), (.0935, .006), (.098, .0095), (.1035, .006), (.106, 0)], 56, bz, C, True, (0, y, zc), (rad(90), 0, 0))); add(lathe('hall_clock_glass', [(.0002, .0125), (.05, .0105), (.092, .0045)], 40, mm('cg', lambda: pane('hall_clockglass', dirt=.10)), C, True, (0, y, zc), (rad(90), 0, 0)))
    bl = M('iron_black')
    for a, L, w in ((rad(90 - 262), .050, .0042), (rad(90 - 246), .076, .0030)): h = rbox('hall_clock_hand', (L, w, .001), (L / 2 * .8 * math.cos(a), y - .0052, zc + L / 2 * .8 * math.sin(a)), (rad(90), -a, 0), bl, .0004, .02, 0); add(h)
    dz = .05 + .052; add(rbox('hall_clock_door', (.135, .004, .075), (0, y - .001, dz), mat=mm('ckdoor', lambda: plain('hall_ckdoor', (.012, .010, .010), .10, spots=.2)), r=.002, seed=9)); 
    for (sx, sz, a, b) in ((0, .041, .15, .009), (0, -.041, .15, .009), (.072, 0, .009, .09), (-.072, 0, .009, .09)): add(rbox('hall_clock_trim', (a, .008, b), (sx, y - .003, dz + sz), mat=bz, r=.002, step=.03, wob=0))
    add(lathe('hall_clock_bob', [(.0002, 0), (.017, .001), (.0185, .003), (.017, .005), (.0002, .006)], 28, bz, C, True, (.006, y - .0035, dz - .008), (rad(90), 0, 0)))
    root = empty('hall_clock_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root

def vase(loc, h=.34, tex=None, seed=0, rz=0.):
    m = mm('vase', lambda: pbr_uvtex('hall_vase', T + '/bowl.jpg', rough=.12, coat=.3, scale=(1, 1.0, 1))); k = h / .34; pr = [(p[0] * k, p[1] * k) for p in ([(.0005, .004), (.040, .004), (.042, 0), (.046, 0), (.047, .004)] + [(q[0], q[1]) for q in bez([(.047, .006, 0), (.052, .04, 0), (.068, .13, 0), (.074, .19, 0), (.060, .245, 0), (.032, .275, 0), (.030, .300, 0), (.040, .328, 0), (.052, .338, 0)], 30)] + [(.0525, .340), (.050, .3395), (.037, .327), (.026, .300), (.026, .270)])]
    o = lathe('hall_vase', pr, 56, m, C, True, wobble=.006, seed=seed); me = o.data; uv = me.uv_layers[0].data
    for l in me.loops: z = me.vertices[l.vertex_index].co.z / h; uv[l.index].uv = (uv[l.index].uv.x * 1., (z * 2.0) % 1.0 if False else (.10 + .82 * z))
    return place(o, loc, (0, 0, rz))
def plastic_flowers(loc, seed=1):
    """塑料牡丹：花瓣一圈圈，颜色晒淡了，叶子硬硬的"""
    rr = random.Random(seed); cols = [mm(f'pf{k}', lambda k=k: _petal(f'hall_petal{k}', [(.55, .055, .06), (.58, .22, .28), (.62, .42, .10), (.60, .52, .48)][k])) for k in range(4)]; gm = mm('pfl', lambda: _petal('hall_pfleaf', (.045, .13, .05))); st = mm('pfs', lambda: plain('hall_pfstem', (.05, .12, .045), .5)); L = Vector(loc)
    def pet(n, w, l, c, m): return grid(n, 0, 0, 5, 5, m, C, lambda u, v: ((u - .5) * w * (.35 + 1.1 * math.sin(math.pi * min(1, .12 + v * .80))), v * l, c * l * v * v * 1.6 + .25 * w * abs(2 * u - 1) ** 2 * v + .05 * l * math.sin(u * 9) * v * v))
    src = [[pet('src_pet', .040, .036, k, m) for k in (.2, .55, .95)] for m in cols]; lf = grid('src_leaf', 0, 0, 6, 4, gm, C, lambda u, v: (u * .062, (v - .5) * .032 * math.sin(math.pi * min(1, u * .92 + .05)), .010 * math.sin(u * 3) + .008 * abs(2 * v - 1)))
    for k in range(7):
        a = k * 2.4 + rr.uniform(-.3, .3); el = rr.uniform(.5, 1.25); ln = rr.uniform(.12, .20); d = Vector((math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el))); p1 = L + d * ln + Vector((0, 0, -.015)); tube('hall_pf_stem', [L - Vector((0, 0, .10)), L + Vector((0, 0, .01)) + d * .03, p1], .0016, st, C, 5); q = d.to_track_quat('Z', 'Y'); c = src[k % 4]
        for ring, (n, tl) in enumerate(((7, 0), (6, 1), (4, 2))):
            for j in range(n): dup(c[ring], p1 + d * .003 * ring, (q.to_matrix() @ Matrix.Rotation(j * 2 * math.pi / n + ring * .5 + rr.uniform(-.15, .15), 3, 'Z') @ Matrix.Rotation(rad((-6, 32, 58)[ring]), 3, 'X')).to_euler(), rr.uniform(.85, 1.1) * (1, .85, .62)[ring], name='hall_petal')
        for j in range(3): t = rr.uniform(.35, .85); dup(lf, L + d * ln * t, (rr.uniform(-.5, .5), rr.uniform(-.9, .1), a + rr.uniform(-1.4, 1.4)), rr.uniform(.8, 1.15), name='hall_pfl')
    for q in [x for c in src for x in c] + [lf]: bpy.data.objects.remove(q)
def _petal(n, c):
    t = NT(n); r = t.objrand(); f = t.noise(t.coord('Object'), 90., 4.); k = t.mix(t.rng(f, .3, .7, 0, .5), c, tuple(min(1, x * 1.5 + .05) for x in c)); k = t.mix(t.rng(r, 0, 1, 0, .35), k, (.45, .40, .34)); t.set(Base_Color=k, Roughness=.5); t.translucent(k, .3); return t.mat
def duster(loc, lean, rz):
    """鸡毛掸子：藤杆，一圈圈棕黑鸡毛"""
    root = empty('hall_duster', loc, (lean, 0, rz), C); parent(tube('hall_dust_rod', [(0, 0, -.22), (0, .002, .06), (0, 0, .34)], .0042, M('bamboo'), C, 8), root); m = mm('feather', lambda: _feather()); fe = grid('src_feather', 0, 0, 3, 7, m, C, lambda u, v: ((u - .5) * .030 * math.sin(math.pi * min(1, .15 + v * .85)) ** .6, .010 + .055 * v - .012 * v * v, .030 * v ** 1.7 - .010 * v)); rr = random.Random(3)
    for i in range(330): z = .335 - .30 * (i / 330); parent(dup(fe, (0, 0, z), (rr.uniform(-.25, .25) + .15, rr.uniform(-.4, .4), i * 2.4), rr.uniform(.75, 1.15) * (1 - .35 * abs(i / 330 - .45)), name='hall_feather'), root)
    bpy.data.objects.remove(fe); return root
def _feather():
    t = NT('hall_feather'); r = t.objrand(); c = t.mix(t.rng(r, .25, .75, 0, 1), (.012, .010, .010), (.17, .062, .018)); f = t.n('ShaderNodeTexWave', Vector=t.coord('UV'), Scale=26., Distortion=2.).outputs[1]; c = t.mix(t.rng(f, .2, .8, 0, .35), c, (.02, .015, .012)); t.set(Base_Color=c, Roughness=.5, Sheen_Weight=.4); t.translucent(c, .2); return t.mat
def frame(name, w, h, wd, img, mat=None, depth=.016, glass=True, seed=0, tilt=(0, 0)):
    """相框/镜框：正面朝 -y，返回根。img 是材质"""
    fm = mat or LAC(); obs = [rbox(name + '_rail', (w, depth, wd), (0, 0, s * (h / 2 - wd / 2)), mat=fm, r=.003, seed=seed + s) for s in (-1, 1)] + [rbox(name + '_stile', (h - 2 * wd + .002, depth, wd), (s * (w / 2 - wd / 2), 0, 0), (0, rad(90), 0), fm, .003, seed=seed + 5 + s) for s in (-1, 1)]
    obs.append(sheet(name + '_img', w - 1.6 * wd, h - 1.6 * wd, img, seed, 0, .0006 if glass else 0, (0, 0, 0, 0), 4, 4)); obs[-1].location.y = depth * .15
    if glass: g = sheet(name + '_glass', w - 1.6 * wd, h - 1.6 * wd, mm('pg', lambda: oldpane('hall_picglass')), seed, 0, 0, (0, 0, 0, 0), 1, 1); g.location.y = -depth * .22; obs.append(g)
    obs.append(rbox(name + '_back', (w - wd, .004, h - wd), (0, depth * .42, 0), mat=M('wood_raw'), r=.001, wob=0)); root = empty(name + '_root', c=C); [parent(q, root) for q in obs]; return root
def thermos_tin(loc, rz, mk='tin'):
    """铁皮花壳热水瓶"""
    m = mm('tin_' + mk, lambda: pbr_uvtex('hall_tin_' + mk, f'{T}/{mk}.jpg', rough=.24, coat=.2)); al = mm('al', lambda: plain('hall_alu', (.52, .52, .50), .33, 1., spots=.25, scale=40., bump=.0002, bump_scale=70., dust=.1)); obs = [lathe('hall_tin_body', [(.0005, .001), (.058, .001), (.0605, .004), (.0610, .012), (.0585, .016), (.0585, .140), (.0600, .143), (.0585, .146), (.0585, .262), (.0600, .266), (.0560, .280), (.043, .300), (.033, .308)], 56, m, C, True, wobble=.006), lathe('hall_tin_cap', [(.0325, .300), (.0330, .312), (.0345, .313), (.0335, .356), (.0300, .364), (.0180, .367), (.0004, .3675)], 48, al, C, True, wobble=.01)]
    uv = obs[0].data.uv_layers[0].data; me = obs[0].data
    for l in me.loops: uv[l.index].uv = (uv[l.index].uv.x * 1.3, me.vertices[l.vertex_index].co.z / .30)
    pr, ed = rrect(.015, .004, .0015, 2); obs.append(sweep('hall_tin_h', [Vector((p[0], 0, p[1])) for p in bez([(.057, .245), (.075, .252), (.090, .235), (.093, .19), (.090, .12), (.076, .098), (.058, .104)], 26)], pr, al, up=(0, 1, 0), edge=ed)); root = empty('hall_tin_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root

def carton(name, loc, rz, size, open_=False, seed=0, tilt=(0, 0), gk='carton'):
    """旧纸箱：压得有点塌，印字，胶带；open_ 四片盖子往外翻"""
    m = mm('ct_' + gk, lambda: pbr_uvtex('hall_ct_' + gk, f'{T}/{gk}.jpg', rough=.8 if gk == 'carton' else .32, coat=0 if gk == 'carton' else .2)); w, d, h = size; F = (0, 0, .5, 1) if gk == 'carton' else (0, 0, 1, 1); S_ = (.5, 0, 1, 1) if gk == 'carton' else (.02, .1, .12, .9); o = tbox(name, size, (0, 0, h / 2), (0, 0, 0), m, F, S_, (.51, .04, .54, .30) if gk == 'carton' else S_, seed, .011 * max(size) / .4 if gk == 'carton' else .0015, .003, not open_, 5); obs = [o]
    if open_:
        solidify(o, .004, -1); rr = random.Random(seed)
        for k, (x, y, a, L, D) in enumerate(((0, -d / 2, 0, w, d * .5), (0, d / 2, 180, w, d * .5), (w / 2, 0, 90, d, d * .5), (-w / 2, 0, -90, d, d * .5))):
            fl = grid(name + '_flap', 0, 0, 8, 6, m, C, lambda u, v: ((u - .5) * L * (1 - .05 * v), -v * D, .010 * math.sin(v * 2.4) + .006 * math.sin(u * 5 + seed))); 
            for l in fl.data.uv_layers[0].data: l.uv = (.51 + .03 * l.uv.x, .04 + .2 * l.uv.y)
            solidify(fl, .004); fl.location = (x, y, h - .002); fl.rotation_euler = (Matrix.Rotation(rad(a), 3, 'Z') @ Matrix.Rotation(rad(rr.uniform(-42, 58)), 3, 'X')).to_euler(); obs.append(fl)
    root = empty(name + '_root', loc, (tilt[0], tilt[1], rz), C); [parent(q, root) for q in obs]; return root
def liquor(loc, rz=0., g=(.028, .013, .005), h=.245):
    """老酒瓶：深褐玻璃、红标、塑料盖，落灰"""
    m = mm('liq' + str(g[0]), lambda: plain('hall_liq', g, .10, spots=.3, scale=20., coat=.5, dust=.45)); r = .036; k = h / .245; obs = [lathe('hall_liq', [(.0005, .002), (r - .004, .001), (r, .005), (r, .135 * k), (r - .006, .160 * k), (.0150, .186 * k), (.0135, .222 * k), (.0150, .224 * k), (.0150, .230 * k), (.0005, .230 * k)], 40, m, C), lathe('hall_liq_c', [(.0155, .205 * k), (.0160, .240 * k), (.0145, .245 * k), (.0005, .2455 * k)], 24, mm('lqc', lambda: plain('hall_lqcap', (.30, .025, .02), .4, spots=.3, dust=.4)), C)]; l_ = lathe('hall_liq_l', [(r + .0006, .030 * k), (r + .0006, .115 * k)], 40, mm('lbl', lambda: pbr_uvtex('hall_label', T + '/label.jpg', rough=.45)), C); bm = bmesh.new(); bm.from_mesh(l_.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().y > .004], context='FACES'); bm.to_mesh(l_.data); bm.free(); me = l_.data
    for l in me.loops: v = me.vertices[l.vertex_index].co; a = (math.atan2(v.y, v.x) + math.pi) / math.pi; a = 0 if a > 1.7 else min(1, a); me.uv_layers[0].data[l.index].uv = (.505 + .49 * a, (v.z - .030 * k) / (.085 * k))
    root = empty('hall_liq_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs + [l_]]; return root
def flashlight(loc, rz):
    """铁皮手电筒，躺着"""
    m = mm('flt', lambda: plain('hall_flash', (.42, .42, .40), .28, 1., spots=.5, scale=60., dust=.35)); o = lathe('hall_flash', [(.0005, 0), (.014, 0), (.0165, .003), (.0168, .012), (.0155, .014), (.0155, .112), (.0170, .120), (.0245, .140), (.0262, .146), (.0262, .160), (.0235, .163), (.0225, .160), (.0005, .158)], 36, m, C); return place(o, (loc[0], loc[1], loc[2] + .0258), (rad(94), 0, rz))
def altar_things():
    """后排高、前排矮，挤着放，不对称；左头摞着礼盒，右头堆着酒瓶、药和纸盒"""
    cx, cy, z = altar(); z += .0012; B = lambda x, y=0.: Vector((x, 6.225 + y, z)); A = lambda x, y=0.: Vector((x, 6.045 + y, z)); rr = random.Random(6)
    # 后排
    carton('hall_giftA', B(-1.045, .005), rad(4), (.300, .095, .225), seed=1, gk='gift'); carton('hall_giftB', B(-1.030, .000) + Vector((0, 0, .2255)), rad(-9), (.300, .095, .225), seed=2, tilt=(rad(90), 0), gk='gift').location += Vector((.01, .115, .047))
    pt = frame('hall_portrait', .245, .345, .020, mm('yx', lambda: _crop('hall_yx', 'ph_bamboo', (0, 0, 1, 1))), seed=37); pt.location = B(-.735, .055) + Vector((0, 0, .158)); pt.rotation_euler = (rad(-11), rad(2.2), rad(3))
    vase(B(-.485, .015), .335, seed=1, rz=.5); plastic_flowers(B(-.485, .015) + Vector((0, 0, .335)), 2)
    rd = mm('radio', lambda: plain('hall_radio', (.045, .042, .040), .4, spots=.2, dust=.35)); q = B(-.292, .045); rbox('hall_radio', (.19, .060, .118), q + Vector((0, 0, .0600)), (0, 0, rad(-8)), rd, .007, .03, 0); rbox('hall_radio_g', (.095, .004, .078), q + Vector((-.040, -.0275, .058)), (0, 0, rad(-8)), M('steel'), .002, .02, 0); tube('hall_radio_ant', [q + Vector((.08, .02, .115)), q + Vector((.21, .055, .395))], .0014, M('steel'), C, 5, smooth=False)
    clock(B(-.015, .010), rad(3.5)); vase(B(.292, .030), .342, seed=2, rz=2.1); duster(B(.292, .030) + Vector((0, 0, .345)), rad(17), rad(-62))
    fl = mm('tinbox', lambda: pbr_uvtex('hall_tinbox', T + '/flower.jpg', rough=.3, coat=.15, scale=(1.5, .5, 1))); lathe('hall_tinbox', [(.0005, 0), (.094, 0), (.0955, .002), (.0955, .062), (.0975, .063), (.0975, .082), (.0955, .084), (.0005, .0855)], 56, fl, C, True, B(.475, .000)); tbox('hall_teabox', (.088, .088, .125), B(.470, .004) + Vector((0, 0, .1485)), (0, 0, rad(17)), mm('teab', lambda: plain('hall_teabox', (.020, .060, .038), .38, .4, spots=.4, scale=14., dust=.35)), (0, 0, 1, 1), (0, 0, 1, 1), seed=6, bev=.003)
    pl = dish('eplate', .150, .024, (0, 0, 0), T + '/tin.jpg', seed=21, flat=.62, th=.0022); pl.location = B(.690, .080) + Vector((0, 0, .1475)); pl.rotation_euler = (rad(80), rad(8), rad(-4)); liquor(B(.655, -.030), .3); liquor(B(.735, -.020), -.5); liquor(B(.700, -.105), 2.6, (.030, .040, .022), .215); thermos_tin(B(.862, .010), rad(-105)); carton('hall_shoebox', B(1.045, .000), rad(-5), (.200, .300, .110), seed=5, gk='carton'); npzcloth('crump', 'hall_crump', mm('bagm2', lambda: _film('hall_bag2', (.82, .83, .84), .30, .74, .10)), B(1.040, -.02) + Vector((0, 0, .112)), rad(20), 0, 0, 1.15); carton('hall_smallbox', B(1.060, .070) + Vector((0, 0, .110)), rad(24), (.130, .090, .075), seed=8, gk='gift')
    # 前排
    for k in range(11): rbox('hall_oldnews', (.265, .185, .0036), A(-1.030, -.012) + Vector((rr.uniform(-.012, .012), rr.uniform(-.012, .010), .0018 + k * .0036)), (0, 0, rad(-7) + rr.uniform(-.09, .09)), mm('oldp', lambda: plain('hall_oldpaper', (.40, .34, .24), .9, spots=.25, var=.2)), .0012, .05, .0006, 50 + k)
    flashlight(A(-1.000, -.045) + Vector((0, 0, .0398)), rad(62)); ph = frame('hall_pframe', .235, .175, .020, mm('ph1', lambda: _crop('hall_ph1', 'ph_group2', (0, 0, 1, 1))), seed=31); ph.location = A(-.640, .035) + Vector((0, 0, .0855)); ph.rotation_euler = (rad(-14), 0, rad(13))
    _ = mm('ph2', lambda: _crop('hall_ph2', 'ph_small', (0, 0, 1, 1))); jar(A(-.815, .020), .4, (.12, .10, .055), (.10, .13, .22)); pillbottle(A(-.420, -.020)); med('hall_box_b', (.105, .058, .024), A(-.395, .055) + Vector((0, 0, .012)), (0, 0, rad(-24)), (1024, 0, 2048, 460), (500, 860, 980, 1024), 7)
    # 香炉：铜的，三足，插着香脚，一对烛台只剩一只
    bz = mm('bronze', lambda: plain('hall_bronze', (.11, .070, .032), .42, .9, spots=.5, scale=18., dust=.4, ao=.4)); q = A(-.060, -.010); lathe('hall_censer', [(.0005, .018), (.036, .018), (.052, .030), (.058, .050), (.054, .066), (.047, .072), (.050, .080), (.053, .083), (.049, .083), (.044, .074), (.0005, .070)], 48, bz, C, True, q); ash = mm('ash', lambda: plain('hall_ash', (.30, .28, .25), .95, spots=.3, scale=60., bump=.002, bump_scale=90.)); lathe('hall_censer_ash', [(.0005, .076), (.03, .0745), (.045, .073)], 32, ash, C, True, q)
    for k in range(3): a = rad(90 + 120 * k); lathe('hall_censer_leg', [(.0005, 0), (.006, .001), (.008, .010), (.010, .024), (.0005, .026)], 12, bz, C, True, q + Vector((.036 * math.cos(a), .036 * math.sin(a), 0)))
    for k in range(13): a = rr.uniform(0, 6.28); d = rr.uniform(0, .030); tube('hall_joss', [q + Vector((d * math.cos(a), d * math.sin(a), .072)), q + Vector((d * math.cos(a) * 1.4, d * math.sin(a) * 1.4, .072 + rr.uniform(.030, .090)))], .0011, mm('joss', lambda: plain('hall_joss', (.40, .07, .06), .8)), C, 4, smooth=False)
    cd = A(.055, .030); lathe('hall_candle_st', [(.0005, 0), (.034, .001), (.036, .004), (.012, .012), (.008, .045), (.013, .052), (.022, .056), (.0005, .057)], 28, bz, C, True, cd); lathe('hall_candle', [(.0005, .057), (.0105, .057), (.0108, .105), (.0090, .109), (.0005, .106)], 20, mm('candle', lambda: plain('hall_candle', (.42, .035, .028), .35, spots=.2)), C, True, cd, wobble=.03)
    sheet_ = sheet('hall_deskcal_p', .118, .150, mm('daycalm', lambda: _paper('hall_daycal2', T + '/daycal.jpg', 0., .7)), 4, .004, .001, nx=6, ny=6); sheet_.location = A(.165, .005) + Vector((0, 0, .072)); sheet_.rotation_euler = (rad(-24), 0, rad(-14)); rbox('hall_deskcal_b', (.125, .012, .152), A(.1668, .0135) + Vector((0, 0, .0695)), (rad(-24), 0, rad(-14)), mm('kraft', lambda: plain('hall_kraft', (.28, .20, .115), .85, spots=.25)), .002, wob=0)
    book('hall_nb2', (.19, .26, .012), A(.355, -.005), rad(84), (.20, .055, .045), 3); book('hall_nb3', (.15, .21, .009), A(.340, .000) + Vector((0, 0, .0125)), rad(71), (.055, .11, .075), 4); mug_ = dish('cup', .040, .072, A(.330, .000) + Vector((0, 0, .022)), c=(.60, .60, .57), seed=31, flat=.62); medpile = [((.092, .062, .022), (0, 0, 1000, 460), (0, 860, 480, 1024), .505, .010, .011, 12), ((.100, .058, .021), (0, 480, 760, 840), (1000, 860, 1480, 1024), .512, .006, .0328, -16), ((.088, .052, .020), (784, 480, 1544, 840), (1500, 860, 2040, 1024), .500, .014, .0535, 31)]
    for sz, f_, s_, x, y, h, a in medpile: med('hall_box_c', sz, A(x, y) + Vector((0, 0, h)), (0, 0, rad(a)), f_, s_, int(h * 1e4))
    pillbottle(A(.585, -.025)); pillbottle(A(.560, .040)); roll(A(.985, -.010), (0, 0, rad(-60))); rbox('hall_soap', (.085, .055, .030), A(.800, -.030) + Vector((0, 0, .015)), (0, 0, rad(20)), mm('soap', lambda: plain('hall_soap', (.46, .33, .14), .45, spots=.2)), .009, .02, .002, 9)
    npzcloth('rag', 'hall_ragb', mm('ragb', lambda: cloth('hall_ragb', (.32, .33, .34), trans=.1)), A(1.125, -.045), rad(80), 0, .0014, .80)
def _crop(name, k, q):
    """从拼贴图里裁一块当照片，q=(u0,v0,u1,v1)"""
    t = NT(name); c = t.tex(f'{T}/{k}.jpg', t.map(t.coord('UV'), (q[2] - q[0], q[3] - q[1], 1), loc=(q[0], q[1], 0)), box=False); t.set(Base_Color=c, Roughness=.35); return t.mat
def under_altar():
    """条案底下塞的：酱釉坛子、脸盆、摞着的纸箱、卷起来的凉席、破藤篮、塑料桶"""
    y = 6.36 - .22; jar_ = [(.0005, .002), (.085, .002), (.092, .008), (.125, .10), (.150, .20), (.142, .29), (.105, .345), (.088, .352), (.092, .372), (.099, .378), (.090, .379), (.080, .366), (.078, .34)]; j = lathe('hall_jar', jar_, 56, M('glaze_brown'), C, True, (-.80, y - .02, FZ), wobble=.012, seed=4); dup(j, (-.505, y - .05, FZ), (0, 0, 2), .86); cl = grid('hall_jar_cloth', .3, .3, 26, 26, mm('jcl', lambda: cloth('hall_jarcloth', (.30, .045, .04), trans=.1)), C, lambda u, v: _capcloth(u, v, .098, .165)); cl.location = (-.80, y - .02, FZ + .383); dup(M_brick(), (-.505, y - .05, FZ + .345), (0, 0, .4))
    carton('hall_ctE', (-.120, y + .010, FZ), rad(-3), (.50, .34, .36), False, 21); carton('hall_ctF', (-.145, y + .020, FZ + .358), rad(7), (.42, .30, .28), True, 22); b_ = lathe('hall_basin', [(.0005, .004), (.13, .004), (.135, .001), (.142, .004), (.185, .088), (.200, .112), (.206, .114), (.204, .117), (.196, .1155), (.180, .088), (.137, .009), (.0005, .0085)], 64, mm('basin', lambda: pbr_uvtex('hall_basin', T + '/tin.jpg', rough=.18, coat=.2, scale=(2, 1, 1))), C, True, (.305, y - .055, FZ + .2065), (rad(74), 0, rad(6)), wobble=.01)
    mt = mm('mat', lambda: _bamboo('hall_mat', (.40, .29, .13), (.24, .155, .06), .5)); V = []; F = []; UV = []; n = 150            # 卷着的凉席，立着靠墙
    for i in range(n + 1): a = i / n * 2 * math.pi * 4.2; r_ = .034 + .0088 * a / 2 / math.pi + .0016 * math.sin(a * 3); V += [(r_ * math.cos(a), r_ * math.sin(a), 0), (r_ * math.cos(a), r_ * math.sin(a), .92)]
    for i in range(n): F.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1)); UV += [(0 + i * .31, i * .01), (0 + i * .31, i * .01 + .01), (.92 + i * .31, i * .01 + .01), (.92 + i * .31, i * .01)]
    m_ = mesh_obj('hall_mat', V, F, mt, C, True, UV); solidify(m_, .0018); place(m_, (.560, y + .02, FZ + .004), (rad(-7), rad(6), 0)); tube('hall_mat_tie', [(.560 + .075 * math.cos(a) + .058, y + .02 + .075 * math.sin(a) + .066, FZ + .55 + .006 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 22, endpoint=False)], .0024, M('rope'), C, 5, cyclic=True)
    bk = lathe('hall_bucket', [(.0005, .004), (.098, .004), (.102, .0), (.106, .004), (.128, .210), (.136, .235), (.139, .237), (.137, .240), (.131, .2385), (.124, .212), (.102, .010), (.0005, .009)], 56, mm('bkt', lambda: _oldplastic('hall_bucket', (.035, .10, .19))), C, True, (.780, y - .02, FZ), wobble=.008); fullsack('hall_sackC', (.985, y - .015, FZ + .004), (rad(-3), rad(4), rad(12)), mm('sack', lambda: _sack()), 0., .5, .50, .34, .24, 9)
def M_brick():
    b = rbox('hall_brick', (.215, .105, .050), (0, 0, -40), mat=M('clay_pot'), r=.004, step=.03, wob=.003, seed=77); return b
def _capcloth(u, v, r, R1):
    a, b = (u - .5) * 2, (v - .5) * 2; d = max(abs(a), abs(b)); t = math.atan2(b, a) if d else 0; q = d * R1; 
    if q < r: return (q * math.cos(t), q * math.sin(t), .002 * math.cos(q / r * 1.5))
    e = q - r; f = .010 * math.sin(t * 9) * min(1, e / .03) + .004 * math.sin(t * 17 + 1) * min(1, e / .03); rr = r + .004 + f + e * .25; return (rr * math.cos(t), rr * math.sin(t), -e * .92)

def paperhang(key, w, u, z, t, W, H, seed=0, tapes=(1, 1, 1, 1), wave=.0032, curl=.020, corners=None, rough=.5, alpha=False, off=.004):
    """贴墙的一张：key=贴图名，tapes=左上右上左下右下哪几个角还粘着；没粘的角自己翘"""
    r = random.Random(seed * 7 + 3); f = f'{T}/{key}.' + ('png' if alpha else 'jpg'); m = mm('p_' + key, lambda: _paper('hall_' + key, f, 0., rough, .00012, alpha)); c = corners or [(r.uniform(0, .4) if tapes[k] else r.uniform(1.3, 2.4)) for k in (2, 3, 0, 1)]; o = sheet('hall_' + key, W, H, m, seed, curl, wave, c, 26, 20); onwall(o, w, u, z, off, t); sg = {'N': 1, 'W': 1, 'E': -1, 'S': -1}[w]; ct, st = math.cos(rad(t)), math.sin(rad(t))
    for k, (a, b) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        if tapes[k]: x, y = a * (W / 2 - .010), b * (H / 2 - .005); tape(w, u + sg * (x * ct + y * st), z - x * st + y * ct, r.uniform(.034, .060), r.choice([.012, .018, .018]), a * b * 45 + r.uniform(-22, 22), off + .0024)
    return o
def north():
    scroll_set(); altar_things(); under_altar(); C.objects['hall_brick'].hide_render = True; c = sheet('hall_calendar', .50, .707, pmat('calendar', .38, 0., .5), 6, .016, .006, (1.6, .8, 0, 0), 20, 26, hang=True); onwall(c, 'N', 1.375, 1.905, .008, -2.4); b = rbox('hall_cal_bar', (.502, .010, .016), mat=M('steel'), r=.002, wob=0); onwall(b, 'N', 1.375 - .0148, 1.905 + .353, .010, -2.4); nail('N', 1.362, 1.905 + .374, 0, .02)
    paperhang('aw_xibao', 'N', -1.715, 2.080, -2.6, .330, .445, 1, (1, 1, 1, 0), .005, .030); paperhang('aw_old86', 'N', -1.275, 2.240, 1.9, .390, .282, 2, (1, 0, 1, 1), .010, .030, rough=.8); paperhang('aw_draw', 'N', -1.235, 1.935, -3.4, .297, .210, 3, (1, 1, 0, 0), .004, .026, off=.0065)
    # 右上角一只歪了的旧相框
    f = frame('hall_nframe', .30, .24, .018, mm('ph3', lambda: _crop('hall_ph3', 'ph_wall', (0, 0, 1, 1))), seed=91); onwall(f, 'N', 1.885, 2.205, .016, 7.5, -5); nail('N', 1.90, 2.35, 0, .03)
def west():
    """西墙：门洞北边奖状、歪镜框、镜子；门洞南边草帽雨披日历"""
    paperhang('award0', 'W', 2.700, 2.235, -1.6, .385, .272, 4, (1, 1, 1, 1)); paperhang('aw_pink93', 'W', 3.140, 2.262, 2.3, .372, .263, 5, (1, 0, 1, 1), .004, .030, alpha=True); paperhang('aw_cert', 'W', 3.505, 2.170, -.8, .297, .210, 6, (1, 1, 1, 1), .0018, .008, rough=.28); paperhang('award4', 'W', 2.905, 1.938, 1.1, .345, .244, 7, (1, 1, 0, 1), .004, .028, off=.0066)
    paperhang('aw_half', 'W', 3.120, 1.946, -2.4, .372, .263, 9, (0, 0, 1, 1), .0016, .010, (.5, .0, .2, .0), alpha=True, off=.003); [tape('W', u_, z_, .042, .018, r_, .0045) for u_, z_, r_ in ((2.952, 2.066, 38), (3.292, 2.079, -47))]
    f = frame('hall_photof', .74, .50, .028, mm('photosm', lambda: _crop('hall_photosm', 'photos', (0, 0, 1, 1))), seed=61, depth=.022); onwall(f, 'W', 3.585, 1.760, .020, 4.2, -5); nail('W', 3.60, 2.035, 0, .03); tube('hall_photof_str', [(-2.095, 3.38, 2.005), (-2.062, 3.60, 2.036), (-2.095, 3.80, 1.975)], .0011, M('rope'), C, 4, smooth=False)
    mr = frame('hall_mirror', .30, .40, .013, mm('mir', lambda: _mirror()), mat=mm('mirf', lambda: _oldplastic('hall_mirframe', (.20, .022, .020))), glass=False, seed=66, depth=.016); idp = sheet('hall_idphoto', .036, .050, mm('ph2', lambda: 0), 3, .004, .001, nx=4, ny=4); parent(idp, mr); idp.location = (-.118, -.0085, -.155); idp.rotation_euler = (0, rad(8), 0); onwall(mr, 'W', 2.365, 1.640, .014, -3.1, -1.5); nail('W', 2.38, 1.865, 0, .03)
    d = sheet('hall_daycal', .130, .178, mm('daycalm', lambda: 0), 8, .006, .001, (1, 1.5, 0, 0), 8, 10); onwall(d, 'W', 1.060, 1.665, .020, 2.); b = rbox('hall_daycal_blk', (.128, .017, .172), mat=mm('oldp', lambda: 0), r=.0015, wob=0); onwall(b, 'W', 1.060, 1.667, .010, 2.); bb = sheet('hall_daycal_bd', .19, .33, mm('fum', lambda: _paper('hall_fu', T + '/fu.jpg', 0., .5)), 9, .004, .001, uv=(0, 0, 1, 1), nx=4, ny=4); onwall(bb, 'W', 1.062, 1.715, .003, 2.)
    strawhat(); jacket(); umbrella()
def umbrella(u=.915, z=1.40):
    """收着的旧布伞，弯把挂在钉子上"""
    m = mm('umb', lambda: cloth('hall_umb', (.030, .038, .085), trans=.05, rough=.7)); V = []; F = []; n, k = 64, 22; H = .62
    for i in range(k + 1):
        t = i / k; r0 = .010 + .034 * math.sin(math.pi * min(1, t * .62 + .06)) * (1 - .15 * t); 
        for j in range(n): a = 2 * math.pi * j / n; r_ = r0 * (1 + .34 * math.cos(a * 8 + 1.6 * t)) + .003 * noise.noise(Vector((a * 2, t * 6, 3))); V.append((r_ * math.cos(a + t * .9), r_ * math.sin(a + t * .9), -t * H))
    for i in range(k): F += [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for j in range(n)]
    o = mesh_obj('hall_umb', V, F, m, C, True); st = M('steel'); a = tube('hall_umb_rod', [(0, 0, .16), (0, 0, -H - .035)], .0045, st, C, 8, smooth=False); h = tube('hall_umb_h', [Vector(q) for q in bez([(0, 0, .02), (0, 0, .13), (.002, 0, .175), (.022, 0, .200), (.046, 0, .182), (.050, 0, .150)], 20)], .0085, mm('umbh', lambda: plain('hall_umbh', (.05, .022, .012), .3, spots=.4)), C, 10); b = tube('hall_umb_s', [(.034 * math.cos(q), .034 * math.sin(q), -.24) for q in np.linspace(0, 2 * math.pi, 16, endpoint=False)], .0030, m, C, 6, cyclic=True); root = empty('hall_umb_root', c=C); [parent(q, root) for q in (o, a, h, b)]; onwall(root, 'W', u, z, .052, 2.5); nail('W', u + .024, z + .193, 0, .06); return root
def _mirror():
    t = NT('hall_mirror'); n = t.noise(t.coord('Object'), 9., 7., .65); s = t.rng(n, .60, .74, 0, 1); t.set(Base_Color=t.mix(s, (.80, .82, .80), (.06, .05, .04)), Metallic=1., Roughness=t.rng(n, .45, .75, .02, .25)); return t.mat
def strawhat(u=.735, z=1.66):
    """草帽：一圈圈草辫，帽檐有点塌"""
    m = mm('straw', lambda: _straw()); pr = [(.0005, .105), (.035, .1045), (.062, .098), (.080, .080), (.088, .052), (.092, .022), (.096, .004)] + [(.096 + .092 * k / 12, .003 - .010 * (k / 12) ** 1.6) for k in range(1, 13)] + [(.187, -.0095), (.184, -.0112)]; o = lathe('hall_strawhat', pr, 90, m, C, True, wobble=.02, seed=3)
    for v in o.data.vertices: a = math.atan2(v.co.y, v.co.x); d = math.hypot(v.co.x, v.co.y); k = max(0, (d - .09) / .1); v.co.z += k * (.020 * math.sin(a * 2 + .6) + .008 * math.sin(a * 5)); 
    onwall(o, 'W', u, z, .020, 0, 0); o.rotation_euler = (rad(4), rad(78), rad(8)); nail('W', u, z + .095, 0, .05)
def _straw():
    t = NT('hall_straw'); o = t.coord('Object'); s = t.sep(o); r = t.n('ShaderNodeVectorMath', {'operation': 'LENGTH'}); t.l(o, r.inputs[0]); rr = r.outputs['Value']; w = t.math('SINE', t.math('MULTIPLY', rr, 1100.)); n = t.noise(o, 130., 5., .7); c = t.mix(t.rng(n, .3, .7, 0, 1), (.50, .37, .17), (.32, .20, .075)); c = t.mix(t.rng(w, -.9, -.2, .55, 0), c, (.10, .055, .02)); t.set(Base_Color=c, Roughness=.6, Normal=t.bump(t.math('ADD', w, n), .0009, .7)); t.translucent(c, .15); return t.mat
def jacket(u=.445, z=1.835):
    """钉子上挂的旧蓝布褂：布料模拟的垂坠，翻领、前襟扣子、两只贴袋、袖口下摆不齐"""
    f = T + '/jacket2.npz'; new = os.path.exists(f); f = f if new else T + '/jacket.npz'
    if not os.path.exists(f): return
    d = np.load(f); m = mm('denim', lambda: _bluecloth()); Vn = d['v']; o = fastmesh('hall_jacket', Vn, d['f'], m, d['uv']); solidify(o, .0016, 0); subsurf(o, 1); root = empty('hall_jacket_root', c=C); parent(o, root); me = o.data; nrm = [v.normal.copy() for v in me.vertices]; bt = mm('btn', lambda: plain('hall_button', (.030, .028, .030), .28, spots=.3, scale=200.))
    for k in d['but']:
        p = Vector(Vn[k]); n = nrm[int(k)]; n = n if n.y < 0 else -n; q = lathe('hall_button', [(.0004, .0006), (.0048, .0004), (.0066, .0012), (.0072, .0024), (.0062, .0030), (.0045, .0020), (.0004, .0018)], 20, bt, C, True, p + n * .0016, n.to_track_quat('Z', 'X').to_euler()); parent(q, root)
    for K in d['pocket']:                      # 贴袋：沿着衣片的褶走，浮起两毫米
        ny, nx = K.shape; V = []; F = []; UV = []
        for j in range(ny):
            for i in range(nx): k = int(K[j, i]); n = nrm[k]; n = n if n.y < 0 else -n; V.append(Vector(Vn[k]) + n * (.0030 + .0016 * (j == 0)))
        for j in range(ny - 1):
            for i in range(nx - 1): F.append((j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)); UV += [(3 + i * .014, -j * .014), (3 + (i + 1) * .014, -j * .014), (3 + (i + 1) * .014, -(j + 1) * .014), (3 + i * .014, -(j + 1) * .014)]
        q = mesh_obj('hall_jacket_pk', V, F, m, C, True, UV); solidify(q, .0020, 0); subsurf(q, 1); parent(q, root)
    onwall(root, 'W', u, z, 0.)
    if new:
        wd_ = M('wood_raw'); hk = tube('hall_hanger', [Vector(p) for p in ((-.207, -.040, -.056), (-.12, -.043, -.034), (-.045, -.044, -.013), (0, -.044, -.004), (.045, -.044, -.013), (.12, -.043, -.034), (.207, -.040, -.056))], [.006, .008, .0085, .009, .0085, .008, .006], wd_, C, 8); hw_ = tube('hall_hanger_w', [Vector(p) for p in bez([(0, -.044, -.002), (0, -.044, .040), (.012, -.044, .062), (.002, -.044, .078), (-.014, -.044, .066)], 18)], .0018, M('steel'), C, 6); parent(hk, root); parent(hw_, root); root.rotation_euler = (0, 0, rad(90 + 17)); root.location.x += .052; nail('W', u, z + .070, 0, .115)
    else: nail('W', u, z + .003, 0, .055)
    return root
def _bluecloth():
    """洗褪了的蓝布：棱上发白，斜纹，几处油渍"""
    t = NT('hall_bluecloth'); uv = t.coord('UV'); o = t.coord('Object'); n = t.noise(o, 5., 6., .62); f = t.noise(t.map(uv, (240., 60., 1)), 1., 4., .7); c = t.mix(t.rng(n, .3, .7, 0, 1), (.030, .046, .088), (.060, .082, .135)); c = t.mix(t.rng(f, .45, .75, 0, .55), c, (.115, .140, .190)); p = t.n('ShaderNodeNewGeometry').outputs['Pointiness']; c = t.mix(t.rng(p, .515, .58, 0, .55), c, (.19, .21, .255)); c = t.mix(t.rng(t.noise(o, 13., 5., .6), .62, .74, 0, .6), c, (.022, .022, .026)); tw = t.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'DIAGONAL'}, Vector=uv, Scale=260.).outputs[1]; c, ro = mats._dust(t, c, .92, .18); t.set(Base_Color=c, Roughness=ro, Sheen_Weight=.3, Normal=t.bump(t.math('ADD', tw, t.math('MULTIPLY', f, 1.2)), .0005, .6)); t.translucent(c, .08); return t.mat
def _rubber():
    t = NT('hall_rubber'); o = t.coord('Object'); n = t.noise(o, 7., 6., .6); c = t.mix(t.rng(n, .3, .7, 0, 1), (.040, .055, .034), (.075, .085, .055)); c, ro = mats._dust(t, c, t.rng(n, .3, .7, .38, .60), .35); t.set(Base_Color=c, Roughness=ro, Normal=t.bump(t.noise(o, 34., 5., .6), .0035, .6)); return t.mat

# ====================================================== 东墙和门口 ======================================================
def fastmesh(name, V, F, mat, uv=None, c=None, check=True):
    """大网格：数组直接灌进去。F 是 Nx4，三角形的第 4 个号等于第 3 个"""
    V = np.asarray(V, 'f'); F = np.asarray(F, 'i'); tri = F[:, 2] == F[:, 3]; n = np.where(tri, 3, 4); st = np.concatenate([[0], np.cumsum(n)[:-1]]).astype('i'); keep = np.ones(F.shape, bool); keep[tri, 3] = False; me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(int(n.sum())); me.loops.foreach_set('vertex_index', F[keep]); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', st)
    if uv is not None and len(uv) == int(n.sum()): l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uv, 'f').ravel())
    me.update(calc_edges=True); me.shade_smooth()
    if check: me.validate()
    if mat: me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), c or C)
def npzcloth(key, name, mat, loc, rz=0., sub=0, thick=.0012, scale=1.):
    """读烘好的布料网格"""
    f = f'{T}/{key}.npz'
    if not os.path.exists(f): return None
    d = np.load(f); o = fastmesh(name, d['v'] * scale, d['f'], mat, d['uv'] if 'uv' in d.files else None); place(o, loc, (0, 0, rz))
    if thick: solidify(o, thick)
    if sub: subsurf(o, sub)
    return o
def cabinet(name, loc, rz, W, D, H, seed=0, doors=2, drawers=2):
    """矮柜：面板、抽屉、对开门、铜拉手；正面朝局部 -y"""
    ms = LAC(); obs = [rbox(name + '_top', (W + .03, D + .02, .024), (0, 0, H - .012), mat=ms, r=.005, seed=seed), rbox(name + '_body', (W, D - .01, H - .10), (0, .005, .07 + (H - .10) / 2), mat=ms, r=.003, seed=seed + 1)]; y = -D / 2 - .002; br = mm('brass', lambda: 0)
    for sx in (-1, 1):
        for sy in (-1, 1): obs.append(rbox(name + '_foot', (.09, .045, .045), (sx * (W / 2 - .03), sy * (D / 2 - .03), .045), (0, rad(90), 0), ms, .004, seed=seed + 7 + sx + sy))
    zt = H - .03; hd = .13 if drawers else 0
    for k in range(drawers): w = W / drawers; x = -W / 2 + w * (k + .5); obs.append(rbox(name + '_drw', (w - .022, .014, hd - .016), (x, y, zt - hd / 2), mat=ms, r=.004, seed=seed + 20 + k)); obs.append(tube(name + '_pull', [(x - .030, y - .006, zt - hd / 2), (x - .026, y - .020, zt - hd / 2 - .010), (x + .026, y - .020, zt - hd / 2 - .010), (x + .030, y - .006, zt - hd / 2)], .0026, br, C, 6))
    zb = .08; hh = zt - hd - zb
    for k in range(doors):
        w = W / doors; x = -W / 2 + w * (k + .5); obs.append(rbox(name + '_door', (hh - .012, .013, w - .016), (x, y, zb + hh / 2), (0, rad(90), 0), ms, .003, seed=seed + 30 + k)); obs.append(rbox(name + '_panel', (hh - .10, .008, w - .10), (x, y - .006, zb + hh / 2), (0, rad(90), 0), ms, .003, seed=seed + 40 + k)); o = lathe(name + '_knob', [(.0005, 0), (.006, .001), (.004, .008), (.009, .014), (.006, .020), (.0005, .021)], 14, br, C, True, (x + (w / 2 - .035) * (1 if k == 0 else -1), y - .007, zb + hh * .55), (rad(90), 0, 0)); obs.append(o)
    root = empty(name + '_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def tv(loc, rz):
    """老显像管电视：前框和后壳两截、接缝、鼓面屏、右边一条旋钮和喇叭格、侧面散热孔、羊角天线、钩花盖布"""
    sh = mm('tvsh', lambda: plain('hall_tv', (.055, .053, .052), .48, spots=.25, dust=.5, bump=.00025, bump_scale=700., ao=.4)); fr = mm('tvfr', lambda: plain('hall_tvfr', (.115, .108, .100), .42, spots=.25, dust=.4, bump=.0002, bump_scale=700., ao=.5)); dk = mm('tvdk', lambda: plain('hall_tvdk', (.010, .010, .011), .45, spots=.2, dust=.25)); sc = mm('tvsc', lambda: _tvglass()); kn = mm('tvkn', lambda: plain('hall_tvkn', (.30, .29, .27), .30, .8, spots=.4, scale=60., dust=.3)); W, D, H = .52, .40, .42; obs = []; yf = -D / 2; add = obs.append
    def back(P): k = np.clip((P[:, 1] + .06) / .20, 0, 1); k = k * k * (3 - 2 * k); P[:, 0] *= 1 - .36 * k; P[:, 2] = P[:, 2] * (1 - .30 * k) - .012 * k; return P
    add(rbox('hall_tv_back', (W - .012, D - .075, H - .012), (0, .0375, H / 2 + .012), mat=sh, r=.010, step=.03, wob=0, fn=back)); add(rbox('hall_tv_seam', (W - .022, .012, H - .022), (0, yf + .076, H / 2 + .012), mat=dk, r=.004, step=.06, wob=0))
    x0, x1, z0, z1 = -W / 2 + .028, W / 2 - .118, .052, H - .012      # 屏口
    for (sx, sz, px, pz) in ((W, .040, 0, .032), (W, .024, 0, H), (.028, H, -W / 2 + .014, H / 2 + .012), (.118, H, W / 2 - .059, H / 2 + .012)): add(rbox('hall_tv_front', (sx, .070, sz), (px, yf + .035, pz), mat=fr, r=.006, step=.05, wob=0))
    cx, cz, sw, sh_ = (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0; add(rbox('hall_tv_mask', (sw + .01, .008, sh_ + .01), (cx, yf + .028, cz), mat=dk, r=.002, step=.06, wob=0))
    def scr(u, v): a, b_ = 2 * u - 1, 2 * v - 1; p = 1 - .035 * b_ * b_; q = 1 - .035 * a * a; return (cx + a * (sw / 2 - .012) * p, yf + .022 - .020 * (1 - a * a) * (1 - .3 * b_ * b_) - .010 * (1 - b_ * b_), cz + b_ * (sh_ / 2 - .012) * q)
    add(grid('hall_tv_screen', 0, 0, 24, 18, sc, C, scr)); px = W / 2 - .059; add(rbox('hall_tv_panel', (.088, .004, H - .07), (px, yf - .001, H / 2 + .018), mat=dk, r=.002, step=.06, wob=0))
    for z, r_ in ((H - .060, .026), (H - .128, .022)): add(lathe('hall_tv_knob', [(.0005, .022), (r_ * .62, .022), (r_ * .70, .020), (r_ * .74, .006), (r_, .005), (r_, 0), (.0005, 0)], 32, kn, C, True, (px, yf - .003, z), (rad(90), 0, 0))); add(rbox('hall_tv_grip', (r_ * 1.3, .008, .006), (px, yf - .027, z), (0, rad(38 if z > .3 else -70), 0), kn, .0015, .02, 0))
    for k in range(4): add(lathe('hall_tv_pot', [(.0005, .010), (.0055, .010), (.0065, .008), (.0065, 0), (.0005, 0)], 16, kn, C, True, (px - .030 + .020 * k, yf - .003, H - .172), (rad(90), 0, 0)))
    for k in range(17): add(rbox('hall_tv_slot', (.070, .005, .0042), (px, yf - .0025, .058 + k * .0098), (0, 0, 0), fr, .0015, .06, 0))
    for sx in (-1, 1):
        for k in range(9): add(rbox('hall_tv_vent', (.075, .004, .0045), (sx * (W / 2 - .0075), yf + .128, .10 + k * .017), (0, 0, rad(90)), dk, .001, .06, 0))
    base = Vector((.02, .02, H + .016)); add(rbox('hall_tv_antb', (.075, .05, .022), base, (0, 0, .2), dk, .006, .02, 0))
    for a, L in ((rad(52), .42), (rad(118), .36)): d = Vector((math.cos(a), .12, math.sin(a))); add(tube('hall_tv_ant', [base + Vector((0, 0, .008)), base + d * L * .55], .0024, M('steel'), C, 6, smooth=False)); add(tube('hall_tv_ant', [base + d * L * .55, base + d * L], .0015, M('steel'), C, 6, smooth=False)); add(lathe('hall_tv_tip', [(.0004, -.003), (.003, -.002), (.003, .002), (.0004, .003)], 10, M('steel'), C, True, base + d * L))
    root = empty('hall_tv_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; return root
def _tvglass():
    t = NT('hall_tvglass'); o = t.coord('Object'); n = t.noise(o, 9., 6., .6); c, ro = mats._dust(t, (.020, .024, .023), t.rng(n, .35, .75, .035, .16), .0); t.set(Base_Color=t.mix(t.rng(n, .4, .8, 0, .10), (.020, .024, .023), (.25, .22, .18)), Roughness=ro, Coat_Weight=.6, Coat_Roughness=.03); return t.mat
def _lace():
    """白线钩花盖布：用格子和圆花镂空"""
    t = NT('hall_lace'); uv = t.coord('UV'); m = t.map(uv, (16., 12., 1.)); fr = t.n('ShaderNodeVectorMath', {'operation': 'FRACTION'}); t.l(m, fr.inputs[0]); p = t.sep(fr.outputs[0]); x = t.math('SUBTRACT', p[0], .5); y = t.math('SUBTRACT', p[1], .5); r = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', x, x), t.math('MULTIPLY', y, y))); a = t.math('ARCTAN2', y, x); pet = t.math('ADD', .27, t.math('MULTIPLY', t.math('COSINE', t.math('MULTIPLY', a, 8.)), .07)); ring = t.math('ABSOLUTE', t.math('SUBTRACT', r, pet)); g = t.math('MINIMUM', t.math('SUBTRACT', .5, t.math('ABSOLUTE', x)), t.math('SUBTRACT', .5, t.math('ABSOLUTE', y))); hole = t.math('MULTIPLY', t.math('GREATER_THAN', ring, .055), t.math('MULTIPLY', t.math('GREATER_THAN', g, .045), t.math('GREATER_THAN', r, .10)))
    n = t.noise(uv, 9., 5.); c = t.mix(t.rng(n, .3, .7, 0, 1), (.62, .58, .48), (.50, .44, .32)); t.set(Base_Color=c, Roughness=.9, Alpha=t.math('SUBTRACT', 1., hole)); w = t.n('ShaderNodeTexWave', Vector=uv, Scale=60., Distortion=1.).outputs[1]; t.set(Normal=t.bump(w, .0006, .5)); return t.mat
def sewing(loc, rz):
    """盖着花布的缝纫机：铸铁脚架、踏板、木台面"""
    ir = M('iron_black'); obs = [rbox('hall_sew_top', (.86, .42, .028), (0, 0, .745), mat=LAC(), r=.006, seed=71)]
    for sx in (-1, 1):
        x = sx * .27
        for a, b in (((x, -.17, .02), (x, -.12, .73)), ((x, .17, .02), (x, .12, .73)), ((x, -.15, .25), (x, .15, .25)), ((x, -.13, .62), (x, .13, .62)), ((x, -.15, .27), (x, .125, .60)), ((x, .15, .27), (x, -.125, .60))): obs.append(tube('hall_sew_leg', [Vector(a), (Vector(a) + Vector(b)) / 2 + Vector((0, .012, 0)), Vector(b)], .011, ir, C, 8))
        obs.append(tube('hall_sew_foot', [(x, -.21, .012), (x, 0, .035), (x, .21, .012)], .014, ir, C, 8))
    obs.append(tube('hall_sew_bar', [(-.27, .10, .30), (.27, .10, .30)], .009, ir, C, 8)); obs.append(rbox('hall_sew_pedal', (.30, .22, .014), (0, -.01, .085), (rad(8), 0, 0), ir, .004)); obs.append(lathe('hall_sew_wheel', [(.150, 0), (.158, .004), (.160, .012), (.150, .014), (.148, .008), (.150, 0)], 48, ir, C, True, (.235, .03, .40), (0, rad(90), 0)))
    root = empty('hall_sew_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]; o = npzcloth('sewcloth', 'hall_sewcloth', mm('flowercl', lambda: cloth('hall_flowercl', path=T + '/flower.jpg', trans=.12, weave=900.)), loc + Vector((0, 0, .760)), rz)
    if o is None: o = grid('hall_sewcloth', 0, 0, 30, 24, mm('flowercl', lambda: cloth('hall_flowercl', path=T + '/flower.jpg', trans=.12, weave=900.)), C, lambda u, v: ((u - .5) * .9, (v - .5) * .46, .775 + .20 * math.exp(-(((u - .5) / .22) ** 2 + ((v - .5) / .3) ** 2) ** 2))); parent(o, root)
    return root
def floorfan(loc, rz):
    """落地扇：圆盘底座、杆、网罩、三片叶，套着塑料袋"""
    w = mm('fanw', lambda: plain('hall_fanw', (.50, .53, .50), .38, spots=.15, dust=.35)); bl = mm('fanb', lambda: plain('hall_fanb', (.08, .16, .24), .35, spots=.1, dust=.3)); wr = M('steel'); obs = [lathe('hall_fan_base', [(.0005, .040), (.03, .040), (.05, .034), (.17, .022), (.192, .012), (.195, 0), (.0005, 0)], 56, w, C), lathe('hall_fan_pole', [(.021, .03), (.021, .52), (.0245, .52), (.0245, .56), (.0145, .565), (.0145, .93), (.0005, .93)], 24, w, C), rbox('hall_fan_ctl', (.075, .055, .13), (0, -.02, .72), mat=w, r=.008, step=.03, wob=0)]
    zc = 1.02; hd = [lathe('hall_fan_motor', [(.0005, -.10), (.035, -.098), (.052, -.075), (.055, -.01), (.045, .0), (.0005, .0)], 32, w, C)]
    for q in (-.022, .055):       # 前后网
        for rr_ in (.065, .115, .165, .205): z = q + (.028 if q > 0 else -.010) * (1 - (rr_ / .205) ** 2); hd.append(tube('hall_fan_ring', [(rr_ * math.cos(a), rr_ * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)], .0016, wr, C, 4, cyclic=True))
        V = []; 
        for k in range(48): a = 2 * math.pi * k / 48 + (.06 if q > 0 else 0); hd.append(tube('hall_fan_wire', [((.03 + .175 * t_) * math.cos(a + .25 * t_), (.03 + .175 * t_) * math.sin(a + .25 * t_), q + (.028 if q > 0 else -.010) * (1 - t_ ** 2)) for t_ in (0, .5, 1)], .0009, wr, C, 4))
    hd.append(tube('hall_fan_rim', [(.207 * math.cos(a), .207 * math.sin(a), .018) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], .006, w, C, 6, cyclic=True))
    for k in range(3):
        a0 = k * 2.0944; hd.append(grid('hall_fan_blade', 0, 0, 10, 8, bl, C, lambda u, v, a0=a0: (((.030 + .150 * v) * math.cos(a0 + (u - .5) * (1.35 - .15 * v))), (.030 + .150 * v) * math.sin(a0 + (u - .5) * (1.35 - .15 * v)), .015 + (u - .5) * .045)))
    h = join(hd, 'hall_fan_head'); h.location = (0, -.05, zc); h.rotation_euler = (rad(90 - 8), 0, 0); obs.append(h); root = empty('hall_fan_root', loc, (0, 0, rz), C); [parent(q, root) for q in obs]
    b = npzcloth('fanbag2' if os.path.exists(T + '/fanbag2.npz') else 'fanbag', 'hall_fanbag', mm('clearbag', lambda: _clearbag()), loc + Vector((0, 0, zc)) + Matrix.Rotation(rz, 3, 'Z') @ Vector((0, -.05, 0)), rz, 1, 0)
    if b: tube('hall_fanbag_tie', [Vector(loc) + Matrix.Rotation(rz, 3, 'Z') @ Vector((.026 * math.cos(a), -.004 + .028 * math.sin(a), zc - .372 + .004 * math.sin(a * 2))) for a in np.linspace(0, 6, 14)], .0022, mm('tie', lambda: plain('hall_tie', (.45, .05, .06), .7)), C, 5)
    return root
def _clearbag():
    t = NT('hall_clearbag'); t.t.nodes.remove(t.bsdf); o = t.coord('Object'); n = t.noise(o, 13., 6., .62, .8); ow = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(o, ow.inputs[0]); t.l(t.n('ShaderNodeVectorMath', {'operation': 'SCALE'}, Vector=t.n('ShaderNodeTexNoise', Vector=o, Scale=9., Detail=3.).outputs[1], Scale=.09).outputs[0], ow.inputs[1]); ov = t.map(ow.outputs[0], (1., 1., .55)); v1 = t.n('ShaderNodeTexVoronoi', Vector=ov, Scale=17.).outputs[0]; v2 = t.n('ShaderNodeTexVoronoi', Vector=ov, Scale=52.).outputs[0]; crease = t.math('ADD', t.math('ADD', v1, t.math('MULTIPLY', v2, .30)), t.math('MULTIPLY', n, .5)); nm = t.bump(crease, .016, .85); fr = fres(t, nm); g = t.n('ShaderNodeBsdfGlossy', Roughness=.085, Normal=nm).outputs[0]; tr = t.n('ShaderNodeBsdfTransparent', Color=(.93, .93, .91, 1)).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=(.62, .61, .57, 1)).outputs[0]; tl = t.n('ShaderNodeBsdfTranslucent', Color=(.62, .61, .57, 1)).outputs[0]
    def mx(f, a, b):
        m = t.t.nodes.new('ShaderNodeMixShader'); 
        if hasattr(f, 'node'): t.l(f, m.inputs[0])
        else: m.inputs[0].default_value = f
        t.l(a, m.inputs[1]); t.l(b, m.inputs[2]); return m.outputs[0]
    t.l(mx(t.rng(n, .35, .75, .10, .30), mx(t.math('ADD', t.math('MULTIPLY', fr, 1.5), .02, True), tr, g), mx(.5, df, tl)), t.out.inputs['Surface']); return t.mat
def culm(name, path, r, seed=0, burn=(), polish=()):
    """一根竹竿：节上一圈棱、节下一道白粉线、节间微微收腰、整根不直。burn/polish: (沿程 0–1, 宽) 烤弯处发黑 / 手磨亮处"""
    P = [Vector(p) for p in path]; L = [0.]
    for a_, b_ in zip(P, P[1:]): L.append(L[-1] + (b_ - a_).length)
    tot = L[-1]; rr = random.Random(seed); nodes = []; x = rr.uniform(.03, .13)
    while x < tot: nodes.append(x); x += rr.uniform(.115, .205)
    st = sorted(set([0., tot] + [tot * i / max(6, int(tot / .03)) for i in range(max(6, int(tot / .03)) + 1)] + [min(tot, max(0, n_ + d)) for n_ in nodes for d in (-.012, -.0055, -.0028, -.0008, .0012, .0034, .0075, .016)])); st = [q for i, q in enumerate(st) if i == 0 or q - st[i - 1] > .0006]
    def at(q): i = max(1, min(len(L) - 1, next((k for k, v in enumerate(L) if v >= q), len(L) - 1))); f = (q - L[i - 1]) / max(1e-9, L[i] - L[i - 1]); return P[i - 1].lerp(P[i], f)
    m = 14; V = []; F = []; UV = []; nd = []; bn = []; o = Vector((seed * 3.1, seed * 1.3, 2)); up0 = None
    for q in st:
        p = at(q); t_ = (at(min(tot, q + .004)) - at(max(0, q - .004))).normalized(); up = up0 if up0 is not None else (Vector((0, 0, 1)) if abs(t_.z) < .8 else Vector((1, 0, 0))); sd = t_.cross(up).normalized(); up0 = sd.cross(t_).normalized(); k = 1.; z_ = 0.
        for n_ in nodes: e = q - n_; k += .085 * math.exp(-(e / .0024) ** 2) - .045 * math.exp(-((e - .0052) / .0024) ** 2) + .035 * math.exp(-((e + .0075) / .005) ** 2); z_ = max(z_, math.exp(-(e / .0040) ** 2)); 
        i_ = min(range(len(nodes)), key=lambda j: abs(nodes[j] - q)) if nodes else 0; wob = Vector((noise.noise(Vector((q * 2.2, 1, 0)) + o), noise.noise(Vector((q * 2.2, 5, 0)) + o), noise.noise(Vector((q * 2.2, 9, 0)) + o))) * .0055; bv = max([math.exp(-(((q / tot) - a_) / w_) ** 2) for a_, w_ in burn] + [0]); pv = max([math.exp(-(((q / tot) - a_) / w_) ** 2) for a_, w_ in polish] + [0])
        for j in range(m): a_ = 2 * math.pi * j / m; V.append(p + wob + (sd * math.cos(a_) + up0 * math.sin(a_)) * r * k * (1 + .03 * math.cos(2 * a_ + seed))); nd.append(z_); bn.append(bv - pv)
    for i in range(len(st) - 1):
        for j in range(m): j2 = (j + 1) % m; F.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j)); u0, u1 = st[i] + seed * .37, st[i + 1] + seed * .37; UV += [(u0, j / m * .1), (u0, (j + 1) / m * .1), (u1, (j + 1) / m * .1), (u1, j / m * .1)]
    F.append(tuple(range(m))[::-1]); UV += [(0, 0)] * m; F.append(tuple((len(st) - 1) * m + j for j in range(m))); UV += [(0, 0)] * m; ob = mesh_obj(name, V, F, mm('culm2', lambda: _culm2()), C, True, UV); 
    for nm_, d in (('edge', nd), ('burn', bn)): at_ = ob.data.attributes.new(nm_, 'FLOAT', 'POINT'); at_.data.foreach_set('value', np.array(d, 'f'))
    return ob
def _culm():
    t = NT('hall_culm'); o = t.coord('Object'); n = t.noise(t.map(o, (60., 60., 8.)), 1., 6., .6); g = t.noise(o, 9., 5.); c = t.mix(t.rng(n, .3, .7, 0, 1), (.33, .185, .070), (.20, .098, .034)); c = t.mix(t.rng(g, .5, .75, 0, .65), c, (.075, .036, .016)); c = mats._ao(t, c, .7, .03); c, ro = mats._dust(t, c, t.rng(g, .3, .7, .26, .44), .15); t.set(Base_Color=c, Roughness=ro); return t.mat
def _culm2():
    """老竹：黄褐、竖向细丝、节上深一圈浅一圈，烤弯处焦黑，扶手磨得油亮"""
    t = NT('hall_culm2'); uv = t.coord('UV'); e = t.n('ShaderNodeAttribute', {'attribute_name': 'edge'}).outputs['Fac']; b = t.n('ShaderNodeAttribute', {'attribute_name': 'burn'}).outputs['Fac']; f = t.noise(t.map(uv, (7., 620., 1)), 1., 5., .65); g = t.noise(t.map(uv, (9., 26., 1)), 1., 5., .6); c = t.mix(t.rng(f, .3, .7, 0, 1), (.36, .205, .080), (.225, .115, .042)); c = t.mix(t.rng(g, .52, .74, 0, .75), c, (.085, .042, .019)); c = t.mix(t.rng(e, .15, .8, 0, .72), c, (.070, .034, .016)); c = t.mix(t.rng(b, .15, .9, 0, .85), c, (.028, .016, .010)); c = t.mix(t.rng(b, -.2, -.9, 0, .45), c, (.46, .27, .105)); ro = t.math('ADD', t.rng(g, .3, .7, .34, .52), t.rng(b, -.9, 0, -.20, 0)); c = mats._ao(t, c, .7, .025); c, ro = mats._dust(t, c, ro, .20); t.set(Base_Color=c, Roughness=ro, Normal=t.bump(f, .0005, .6)); return t.mat
def binding(p, ax, r, n=7, w=.0032, seed=0):
    """篾条缠的绑扎：绕着 ax 方向一圈挨一圈，外加两道斜的"""
    m = mm('wk2', lambda: _bamboo('hall_thermos_warp', (.30, .185, .075), (.17, .095, .036))); ax = Vector(ax).normalized(); s_ = ax.cross(Vector((0, 0, 1)) if abs(ax.z) < .9 else Vector((1, 0, 0))).normalized(); u_ = s_.cross(ax); obs = []; rr = random.Random(seed); N = n * 14; pts = [Vector(p) + ax * ((i / N - .5) * n * w * 1.02) + (s_ * math.cos(i / 14 * 2 * math.pi) + u_ * math.sin(i / 14 * 2 * math.pi)) * (r + .0012 + .0006 * rr.random()) for i in range(N + 1)]; pr, ed = rrect(w, .0013, .0005, 1); o = sweep('hall_bind', pts, [(b_, a_) for a_, b_ in pr][::-1], m, up=tuple(ax), edge=ed[::-1]); return o
def bamboo_chair(loc, rz, s=1.):
    """旧竹椅：前腿烤弯了翻上来当扶手，后腿往后仰，竹片座面靠背，接头用篾条缠死"""
    w = mm('wk2', lambda: _bamboo('hall_thermos_warp', (.30, .185, .075), (.17, .095, .036))); obs = []; W, D, SH, BH = .46, .44, .40, .86; add = obs.append
    for k, sx in enumerate((-1, 1)):
        x = sx * W / 2; arm = bez([(x, -D / 2 + .01, 0), (x * 1.01, -D / 2 - .004, .22), (x * 1.02, -D / 2 - .010, SH + .11), (x * 1.02, -D / 2 + .030, SH + .195), (x * 1.0, -D / 2 + .110, SH + .222), (x * .99, .06, SH + .222), (x * .97, D / 2 + .035, SH + .205)], 40); add(culm('hall_bc', arm, .0155, 11 + k, ((.565, .035), (.655, .035)), ((.80, .12),))); add(culm('hall_bc', [(x * .98, D / 2, 0), (x * .97, D / 2 + .012, SH), (x * .95, D / 2 + .092, BH)], .0168, 21 + k)); add(culm('hall_bc', [(x, -D / 2, .125), (x, D / 2 + .008, .118)], .0105, 31 + k)); add(culm('hall_bc', [(x, -D / 2, SH - .032), (x, D / 2 + .012, SH - .030)], .0118, 35 + k))
        for (p, ax, r_) in (((x, -D / 2 - .002, SH - .032), (0, 0, 1), .0162), ((x, D / 2 + .010, SH - .030), (0, .12, 1), .0172), ((x * .97, D / 2 + .034, SH + .204), (0, .17, 1), .0172), ((x, -D / 2 + .002, .125), (0, 0, 1), .0160), ((x, D / 2 + .004, .118), (0, 0, 1), .0170)): add(binding(p, ax, r_, 6 + (k + int(p[2] * 9)) % 3, seed=int(p[2] * 100) + k))
    for j, (y, z, r_) in enumerate(((-D / 2 - .002, .165, .0110), (-D / 2 - .004, SH - .012, .0120), (D / 2 + .004, .16, .0110), (D / 2 + .012, SH - .010, .0120), (D / 2 + .046, SH + .165, .0110), (D / 2 + .090, BH - .022, .0150))): add(culm('hall_bc', [(-W / 2 - .016, y, z + .002), (W / 2 + .014, y, z - .002)], r_, 41 + j, (), ((.5, .3),) if j == 5 else ()))
    r = random.Random(3)
    for i in range(16): x = -W / 2 + .018 + (W - .036) * i / 15 + r.uniform(-.002, .002); add(rbox('hall_bc_slat', (D + .03 + r.uniform(-.01, .01), .023 + r.uniform(-.003, .002), .0055), (x, r.uniform(-.004, .004), SH + .002 + .002 * math.sin(i * 2.1) - .006 * math.sin(math.pi * i / 15)), (0, rad(r.uniform(-.6, .6)), rad(90) + rad(1.4) * math.sin(i * 5)), w, .0018, .05, .0022, i))
    for i in range(11):
        if i == 7: continue               # 靠背断过一根
        x = -W / 2 + .035 + (W - .07) * i / 10; q = rbox('hall_bc_back', (BH - SH - .16, .020, .005), (x, D / 2 + .066, (BH + SH + .14) / 2), (0, 0, 0), w, .0018, .05, .002, 30 + i); q.rotation_euler = (Matrix.Rotation(rad(-9.5), 3, 'X') @ Matrix.Rotation(rad(90), 3, 'Y') @ Matrix.Rotation(rad(90), 3, 'X')).to_euler(); add(q)
    o = join(obs, 'hall_bamboo_chair'); place(o, loc, (0, 0, rz), s); return o
def sacks():
    """东南角两袋米一袋化肥"""
    m = mm('sack', lambda: _sack()); fullsack('hall_sack', (1.845, .515, FZ + .012), (rad(-7), 0, rad(24)), m, 0., .5, seed=1); fullsack('hall_sack', (1.470, .425, FZ + .008), (rad(7), rad(5), rad(172)), m, .5, .5, .52, .42, .23, 2); fullsack('hall_sack', (1.84, .98, FZ + .125), (rad(-90), rad(4), rad(-83)), m, 0., .5, .56, .40, .21, 3)
def _sack():
    t = NT('hall_sack'); uv = t.coord('UV'); c = t.tex(T + '/sack.jpg', uv, box=False); w = t.n('ShaderNodeTexBrick', {'offset': .5}, Vector=t.map(uv, (190., 130., 1)), Mortar_Size=.06).outputs[1]; c, ro = mats._dust(t, c, .46, .3); t.set(Base_Color=c, Roughness=ro, Normal=t.bump(t.math('ADD', w, t.math('MULTIPLY', t.noise(t.coord('Object'), 30., 4.), 1.6)), .0016, .6)); t.translucent(c, .12); return t.mat
def stools():
    """塑料方凳摞四只：四条直角腿往外撇，凳面有提手孔和防滑圈，颜色晒旧了"""
    mk = lambda n, c: mm(n, lambda: _oldplastic('hall_' + n, c)); cs = [mk('st_r', (.185, .030, .026)), mk('st_r2', (.20, .042, .034)), mk('st_b', (.050, .085, .155)), mk('st_r', (.185, .030, .026))]; src = {}
    def one(m, k0):
        a, H, t = .143, .290, .0030; V = []; F = []; nu, nv = 40, 22
        def skirt(u, v):           # u 绕一圈 0..4，v 0 顶 .. 1 地
            q = int(u) % 4; x = (u - int(u) - .5) * 2; k = a * (1 + .235 * v); c = 1 - .10 * abs(x) ** 9; bow = .0030 * math.sin(math.pi * v) * (1 - abs(x)); p = Vector((x * k * c, -(k * (1 - .055 * abs(x) ** 9) - bow), H - .008 - (H - .008) * v)); return Matrix.Rotation(q * math.pi / 2, 3, 'Z') @ p
        for j in range(nv + 1):
            for i in range(nu * 4): V.append(skirt(i / nu, j / nv))
        def keep(i, j): x = abs(((i % nu) + .5) / nu - .5) * 2; v = (j + .5) / nv; return v < .20 or x > .50 + .16 * v or (v - .20) < .10 * max(0, (x - .30) / .25) ** 2
        for j in range(nv):
            for i in range(nu * 4):
                if keep(i, j): i2 = (i + 1) % (nu * 4); F.append((j * nu * 4 + i, j * nu * 4 + i2, (j + 1) * nu * 4 + i2, (j + 1) * nu * 4 + i))
        sk = mesh_obj('st_sk', V, F, m, C, True); 
        def top(u, v):
            x, y = (u - .5) * 2, (v - .5) * 2; e = max(abs(x), abs(y)); rr = math.hypot(x, y); z = H - .0080 * max(0, (e - .90) / .10) ** 2 - .0030 * math.exp(-(rr / .50) ** 2) + .0010 * (abs(rr - .62) < .035) + .0010 * (abs(rr - .74) < .03); c = 1 - .055 * (abs(x) * abs(y)) ** 5; return (x * a * c, y * a * c, z)
        tp = grid('st_tp', 0, 0, 36, 36, m, C, top); bm = bmesh.new(); bm.from_mesh(tp.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if abs(f.calc_center_median().x) < .034 and abs(f.calc_center_median().y) < .011], context='FACES'); bm.to_mesh(tp.data); bm.free()
        for o in (sk, tp): solidify(o, t, -1)
        o = join([sk, tp], 'hall_pstool'); bevel(o, .0012, 1, angle=60); return o
    r = random.Random(2)
    for k in range(4): key = cs[k].name; o = one(cs[k], k) if key not in src else dup(src[key]); src[key] = o; place(o, (1.775 + r.uniform(-.005, .005), 1.500 + r.uniform(-.005, .005), FZ + .036 * k), (rad(r.uniform(-.9, .9)) * (k > 0), rad(r.uniform(-.9, .9)) * (k > 0), rad(14 + r.uniform(-3, 3))))
def _oldplastic(name, c):
    """晒旧的注塑塑料：发白、划花、积灰"""
    t = NT(name); o = t.coord('Object'); n = t.noise(o, 6., 6., .6); g = t.noise(o, 70., 5., .65); k = t.mix(t.rng(n, .3, .7, .05, .45), c, tuple(x * .75 + .075 for x in c)); k = t.mix(t.rng(g, .58, .72, 0, .35), k, tuple(x * .4 + .16 for x in c)); k = mats._ao(t, k, .55, .03); ro = t.rng(g, .3, .7, .36, .56); k, ro = mats._dust(t, k, ro, .5); t.set(Base_Color=k, Roughness=ro, Subsurface_Weight=.05, Subsurface_Radius=(.004, .002, .001), Subsurface_Scale=.5); return t.mat
def shoe(name, L, W, kind, mats_, seed=0, side=1):
    """一只鞋：底的轮廓线 + 鞋面。kind=slip 拖鞋 / cloth 黑布鞋 / army 解放鞋"""
    def outline(t):       # t: 0..1 绕一圈，从脚跟起；返回 (x 前后, y 左右)
        a = 2 * math.pi * t; x = -math.cos(a) * L / 2; u = x / L + .5; w = W / 2 * (.74 + .30 * sstep_(u, .30, .72) - .10 * math.exp(-((u - .42) / .13) ** 2)) * max(.0, 1 - abs(2 * u - 1) ** 3.2) ** .5; return x, (1 if math.sin(a) > 0 else -1) * w * 1.03 + side * .010 * math.exp(-((u - .85) / .3) ** 2) - side * .004
    n = 48; O = [outline(i / n) for i in range(n)]; up, so, inn = mats_; V = []; F = []; h = .018 if kind != 'slip' else .022
    prof = [(.90, 0), (1., .003), (1.02, h * .5), (1.0, h), (.93, h + .001)]
    for (k, z) in prof: V += [(x * (1 - (1 - k) * .4), y * k, z + .010 * max(0, x / L * 2 - .45) ** 2 * 2) for (x, y) in O]
    for j in range(len(prof) - 1): F += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for i in range(n)]
    F.append(tuple(range(n))[::-1]); F.append(tuple((len(prof) - 1) * n + i for i in range(n))); obs = [mesh_obj(name + '_sole', V, F, so, C, True)]
    if kind == 'slip':
        def strap(u, v): a = math.pi * u; x = L * (.06 + .26 * v) + .012 * math.sin(a); w = W / 2 * 1.03; return (x, math.cos(a) * w * (1 - .06 * v), .012 + math.sin(a) ** .8 * (.052 - .012 * v))
        o = grid(name + '_strap', 0, 0, 26, 10, up, C, strap); solidify(o, .0045); obs.append(o)
    else:                 # 鞋面：从底边往上收到鞋口
        rows = 14; V = []; F = []; op = .60 if kind == 'cloth' else .52
        for j in range(rows + 1):
            v = j / rows
            for i in range(n):
                x, y = O[i]; u = x / L + .5; ty = y; ht = (.052 + .022 * math.exp(-((u - 0) / .25) ** 2)) if kind == 'cloth' else (.068 + .012 * math.exp(-(u / .25) ** 2)); topx = -L * .06 + (x + L * .06) * op * (1. if x < 0 else .55) - (L * .10 if x > 0 else 0) * 0; k = v ** 1.25
                X = x * (1 - k) + (max(x * .93, -L * .455) if x < -L * .1 else topx + (0)) * k; Y = y * (1 - k) + y * op * k; Z_ = h + ht * (1 - (1 - v) ** 2.2) * (1 - .30 * max(0, u - .5) * (1 - v)); q = Vector((X * 30, Y * 30, Z_ * 40 + seed)); nn = noise.noise(q) * .0022 * math.sin(math.pi * min(1, v * 1.1)); V.append((X, Y + math.copysign(nn, y), Z_ + nn))
        for j in range(rows): F += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for i in range(n)]
        o = mesh_obj(name + '_up', V, F, up, C, True); solidify(o, .0028, -1); obs.append(o); obs.append(tube(name + '_bind', [Vector(V[rows * n + i]) for i in range(n)], .0022, inn, C, 6, cyclic=True))
        obs.append(mesh_obj(name + '_inso', [(0, 0, h + .004)] + [(x * .93, y * .90, h + .004) for (x, y) in O], [(0, i + 1, (i + 1) % n + 1) for i in range(n)], inn, C, True))
    root = empty(name + '_root', c=C); [parent(q, root) for q in obs]; return root
def sstep_(x, a, b): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)
def shoes():
    bk = mm('shbk', lambda: plain('hall_shcloth', (.020, .020, .023), .9, spots=.35, scale=30., bump=.0003, bump_scale=900., dust=.5)); gs = mm('shsole', lambda: plain('hall_shsole', (.36, .33, .27), .75, spots=.4, scale=40., dust=.3)); wh = mm('shin', lambda: plain('hall_shin', (.34, .29, .21), .9, spots=.4, scale=40.)); gr = mm('sharmy', lambda: plain('hall_sharmy', (.085, .095, .045), .9, spots=.4, scale=30., bump=.0004, bump_scale=800., dust=.45)); blk = M('rubber_black'); pk = mm('shpk', lambda: plain('hall_shpk', (.42, .10, .13), .45, spots=.2, dust=.3)); bl = mm('shbl', lambda: plain('hall_shbl', (.045, .10, .24), .45, spots=.2, dust=.3))
    def put(kind, m, x, y, a, L=.235, W=.088, d=.115, sp=0., seed=0): 
        for sd in (-1, 1): r = shoe('hall_shoe_' + kind, L, W, kind, m, seed + sd, sd); q = Matrix.Rotation(a, 3, 'Z') @ Vector((sp * sd, sd * d / 2, 0)); place(r, (x + q.x, y + q.y, FZ + .0005), (0, 0, a + rad(6) * sd * (1 + .5 * math.sin(seed))))
    put('cloth', (bk, gs, wh), -1.90, .925, rad(4), seed=1); put('army', (gr, blk, wh), -1.235, .420, rad(97), .262, .096, .125, .018, 2); put('slip', (pk, pk, pk), 1.60, 2.22, rad(158), .245, .090, .13, .02, 3); put('slip', (bl, bl, bl), -1.86, .640, rad(-10), .268, .100, .118, -.03, 4)
def dustpan(loc, rot):
    """竹编畚箕：U 形口，篾编，藤边"""
    w = mm('wk1', lambda: 0); w2 = mm('wk2', lambda: 0); V = []; F = []; UV = []; nx, ny = 34, 26; W, D, Hh = .40, .40, .15
    def sf(u, v): x = (u - .5) * 2; k = v; wd = W / 2 * (1 - .12 * k); bk = Hh * sstep_(k, .45, 1.) ; sd = Hh * abs(x) ** 3.2 * (.25 + .75 * k); return Vector((x * wd, (k - .5) * D, max(bk, sd) + .03 * bk * abs(x)))
    obs = []
    for i in range(nx): obs.append(('v', i))
    G = []
    for i in range(nx):       # 纵篾
        u = (i + .5) / nx; b = len(V)
        for j in range(ny * 2 + 1):
            v = j / (ny * 2); p = sf(u, v); dz = .0014 * math.cos(math.pi * (j / 2 * 1. + i)); 
            for s_ in (-1, 1): q = sf(min(1, max(0, u + s_ * .40 / nx)), v); V.append((q.x, q.y, q.z + dz))
        for j in range(ny * 2): F.append((b + 2 * j, b + 2 * j + 1, b + 2 * j + 3, b + 2 * j + 2)); UV += [(j * .008 + i * .3, i * .05), (j * .008 + i * .3, i * .05 + .008), (j * .008 + .008 + i * .3, i * .05 + .008), (j * .008 + .008 + i * .3, i * .05)]
    a = mesh_obj('hall_pan_v', V, F, w, C, True, UV); solidify(a, .0009); V = []; F = []; UV = []
    for j in range(ny):
        v = (j + .5) / ny; b = len(V)
        for i in range(nx * 2 + 1):
            u = i / (nx * 2); dz = -.0014 * math.cos(math.pi * (i / 2 + j)); 
            for s_ in (-1, 1): q = sf(u, min(1, max(0, v + s_ * .42 / ny))); V.append((q.x, q.y, q.z + dz))
        for i in range(nx * 2): F.append((b + 2 * i, b + 2 * i + 1, b + 2 * i + 3, b + 2 * i + 2)); UV += [(i * .006 + j * .3, j * .05), (i * .006 + j * .3, j * .05 + .008), (i * .006 + .006 + j * .3, j * .05 + .008), (i * .006 + .006 + j * .3, j * .05)]
    b = mesh_obj('hall_pan_h', V, F, w, C, True, UV); solidify(b, .0009); rim = [sf(0, k / 12) for k in range(13)] + [sf(k / 16, 1.) for k in range(1, 17)] + [sf(1, 1 - k / 12) for k in range(1, 13)]; c = sweep('hall_pan_rim', [p + Vector((0, 0, .003)) for p in rim], rrect(.012, .010, .003, 2)[0], w2, edge=rrect(.012, .010, .003, 2)[1]); d = tube('hall_pan_lip', [sf(k / 10, 0) for k in range(11)], .0035, w2, C, 6); h = tube('hall_pan_handle', [sf(.28, 1.) + Vector((0, 0, 0)), sf(.34, 1.) + Vector((0, .03, .085)), sf(.66, 1.) + Vector((0, .03, .085)), sf(.72, 1.)], .0075, w2, C, 8)
    root = empty('hall_pan_root', loc, rot, C); [parent(q, root) for q in (a, b, c, d, h)]; return root
def broom(loc, rot):
    """高粱苗扫帚：竹把，三道铁丝，粗梗分出细苗，苗尖散开、磨斜、有几根折出去"""
    b = mm('bamt', lambda: _culm()); st = mm('brst', lambda: _bamboo('hall_brst', (.33, .20, .085), (.17, .085, .034), .7)); obs = [tube('hall_brm_h', [(0, 0, .30 + k * .07) for k in range(14)], [.0125 * (1.08 if k % 4 == 1 else 1) for k in range(14)], b, C, 10, smooth=False)]; r = random.Random(9); V = []; F = []; UV = []
    def strand(P, r0, r1, uo):
        n = len(P); b0 = len(V)
        for i, p in enumerate(P):
            q = P[min(n - 1, i + 1)] - P[max(0, i - 1)]; q.normalize(); e1 = q.cross(Vector((0, 1, .1))).normalized(); e2 = q.cross(e1); rr = r0 + (r1 - r0) * i / (n - 1)
            for k in range(3): a = 2.094 * k; V.append(p + e1 * rr * math.cos(a) + e2 * rr * math.sin(a))
        for i in range(n - 1):
            for k in range(3): k2 = (k + 1) % 3; F.append((b0 + 3 * i + k, b0 + 3 * i + k2, b0 + 3 * i + 3 + k2, b0 + 3 * i + 3 + k)); u0, u1 = uo + i * .05, uo + (i + 1) * .05; UV.extend([(u0, uo * .13 + k * .001), (u0, uo * .13 + k * .001 + .001), (u1, uo * .13 + k * .001 + .001), (u1, uo * .13 + k * .001)])
    for i in range(74):          # 梗
        a = r.uniform(-1, 1); y = r.uniform(-1, 1) * math.sqrt(max(0, 1 - a * a * .8)); p0 = Vector((a * .021, y * .015, .470 + r.uniform(-.01, .02))); p1 = Vector((a * .040, y * .021, .345)); p2 = Vector((a * .078 + r.gauss(0, .004), y * .030, .215 + r.uniform(-.03, .03))); strand([p0, p0.lerp(p1, .5), p1, p1.lerp(p2, .5) + Vector((a * .004, 0, 0)), p2], .0021, .0014, r.uniform(0, 9)); d0 = (p2 - p1).normalized()
        for k in range(r.randint(8, 12)):        # 每根梗散出的细苗
            L = r.uniform(.145, .225) - .055 * max(0, a) * r.random(); sp = Vector((r.gauss(a * .16, .13), r.gauss(0, .10), 0)); s0 = p1.lerp(p2, r.uniform(.45, 1)); d = (d0 + sp * .55).normalized(); P = [s0]; bend = Vector((r.gauss(0, .5), r.gauss(0, .4), r.gauss(0, .2)))
            for j in range(5): d = (d + (sp * .10 + bend * .055 * (j > 1))).normalized(); q = P[-1] + d * L / 5; q.z = max(q.z, .019 + abs(a) * .004 + r.uniform(0, .004)); P.append(q)
            strand(P, r.uniform(.0005, .0009), .00018, r.uniform(0, 9))
    obs.append(mesh_obj('hall_brm_s', V, F, st, C, True, UV))
    for z, w, y in ((.452, .025, .018), (.392, .033, .021), (.342, .043, .024)): obs.append(tube('hall_brm_w', [(w * math.cos(a), y * math.sin(a), z + .003 * math.sin(a * 2)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)], .0016, M('iron_rust'), C, 5, cyclic=True)); obs.append(tube('hall_brm_w', [(w * 1.01 * math.cos(a), y * 1.01 * math.sin(a), z + .004 + .003 * math.sin(a * 2 + 1)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)], .0016, M('iron_rust'), C, 5, cyclic=True))
    root = empty('hall_brm_root', loc, rot, C); [parent(q, root) for q in obs]; return root
def lowstool(loc, rz):
    ms = LAC_BENCH(); obs = [nicks(rbox('ls_top', (.30, .165, .026), (0, 0, .213), (rad(1.2), 0, 0), ms, .0055, .010, .0022, 81, edge_w=.010), 26, (.004, .013), seed=5)]; cwedge(obs[0], [((0, 0, .013), .11, .55), ((.13, -.07, .013), .05, .8)])
    for sx in (-1, 1):
        for sy in (-1, 1): t = Vector((sx * .105, sy * .050, .205)); b = Vector((sx * .128, sy * .072, 0)); d = b - t; obs.append(rbox('ls_leg', (d.length, .026, .030), (t + b) / 2, d.to_track_quat('X', 'Z').to_euler(), ms, .004, .014, seed=82 + sx * 2 + sy)); nicks(obs[-1], 7, (.004, .010), seed=20 + sx * 2 + sy)
        obs.append(rbox('ls_r', (.115, .014, .022), (sx * .117, 0, .095), (0, 0, rad(90)), ms, .003, seed=88 + sx))
    o = join(obs, 'hall_lowstool'); return place(o, loc, (0, 0, rz))
def east():
    cabinet('hall_tvcab', Vector((1.840, 5.700, FZ)), rad(-90) + rad(1), .66, .43, .54, 401); tv(Vector((1.800, 5.720, FZ + .540)), rad(-66)); sewing(Vector((1.862, 4.800, FZ)), rad(-90) + rad(.6)); floorfan(Vector((1.800, 4.060, FZ)), rad(-90) + rad(24)); bamboo_chair((1.790, 2.980, FZ), rad(-90) + rad(9))
def door():
    sacks(); stools(); shoes(); dustpan((-1.640, .500, FZ + .002), (0, 0, rad(205))); broom((-1.99, 1.080, FZ - .018), (rad(2), rad(-7.5), rad(80))); lowstool((-1.300, .800, FZ), rad(24))

def fullsack(name, loc, rot, mat, u0, uw, H=.60, W=.40, D=.20, seed=0, tie=True):
    """装满的编织袋：下面坠、上面扎口"""
    nx, ny = 44, 40; V = []; F = []; UV = []; o = Vector((seed * 3.3, 1, 2))
    for i in range(ny + 1):
        v = i / ny; z = v * H; pinch = max(0, (v - .84) / .16) if tie else 0; wb = (1 - .66 * pinch ** 1.2) * (.86 + .14 * min(1, v / .10) ** .6); dp = D / 2 * (math.sin(math.pi * min(1, .10 + v * .86)) ** .55) * (1 - .55 * pinch)
        for k in range(nx):
            a = 2 * math.pi * k / nx; ca, sa = math.cos(a), math.sin(a); x = W / 2 * wb * math.copysign(abs(ca) ** .72, ca); y = dp * math.copysign(abs(sa) ** .85, sa); q = Vector((x * 7, y * 7, z * 6)) + o; n = noise.noise(q) * .020 + noise.noise(q * 2.7) * .009 + pinch * .014 * math.sin(a * 11 + seed); d = Vector((ca, sa * 1.4, 0)).normalized(); V.append((x + d.x * n, y + d.y * n, z + .012 * noise.noise(q * .7 + Vector((5, 5, 5)))))
    for i in range(ny):
        for k in range(nx):
            k2 = (k + 1) % nx; F.append((i * nx + k, i * nx + k2, (i + 1) * nx + k2, (i + 1) * nx + k)); back = k < nx // 2
            for (kk, ii) in ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1)): a = kk / nx; uu = a * 2 if back else (a - .5) * 2; UV.append((u0 + uw * min(1., max(0., uu)), ii / ny))
    F.append(tuple(range(nx))[::-1]); UV += [(u0 + .1 * uw, .02)] * nx; F.append(tuple(ny * nx + k for k in range(nx))); UV += [(u0 + .1 * uw, .98)] * nx; b = mesh_obj(name, V, F, mat, C, True, UV); place(b, loc, rot); return b
def poles(pts, r=.016, kind='bamboo', seed=0):
    """靠墙的竹竿、木棍：两头点，粗细不匀，有节"""
    m = mm('bamt', lambda: _culm()) if kind == 'bamboo' else (M('wood_grey') if kind == 'grey' else mm('pipe', lambda: plain('hall_pipe', (.52, .51, .47), .4, spots=.25, scale=9., dust=.3))); rr = random.Random(seed)
    for a, b in pts: a, b = Vector(a), Vector(b); n = max(6, int((b - a).length / .05)); sd = Vector((rr.uniform(-1, 1), rr.uniform(-1, 1), 0)) * .012; tube('hall_pole', [a.lerp(b, i / n) + sd * math.sin(math.pi * i / n) for i in range(n + 1)], [r * (1 - .25 * i / n) * (1.10 if kind == 'bamboo' and i % 6 == 3 else 1) * (1 + .05 * rr.uniform(-1, 1)) for i in range(n + 1)], m, C, 10, smooth=False)
def squarestool(loc, rz, col, seed=0, tilt=(0, 0), s_=1.):
    """油漆方凳：漆磨掉露木头，横档落灰"""
    m = mm('sq' + str(col[0]), lambda: lacq('hall_sq' + str(col[0]), lac=col, lac2=tuple(x * .7 for x in col), wood=(.22, .15, .085), wear=.62, rough=.5, dust=.35)); H, W = .44, .30; obs = [nicks(rbox('sq_top', (W, W, .022), (0, 0, H - .011), (0, 0, 0), m, .0035, .012, .0018, seed, edge_w=.008), 22, (.004, .014), seed=seed + 1)]; cwedge(obs[0], [((-.13, -.13, .011), .06, .9), ((.05, -.15, .011), .07, .5), ((0, 0, .011), .10, .45)])
    for sx in (-1, 1):
        for sy in (-1, 1): obs.append(nicks(rbox('sq_leg', (H - .022, .034, .034), (sx * (W / 2 - .026), sy * (W / 2 - .026), (H - .022) / 2), (0, rad(90), 0), m, .0028, .016, .0012, seed + 3 * sx + sy + 9), 6, (.004, .011), seed=seed * 3 + sx * 2 + sy)); cwedge(obs[-1], [((.20, 0, 0), .07, .5)])
        for z in (.13, H - .05): obs.append(rbox('sq_r', (W - .07, .020, .030), (0, sx * (W / 2 - .026), z), (0, 0, 0), m, .003, seed=seed + 20 + sx)); obs.append(rbox('sq_r', (W - .07, .020, .030), (sx * (W / 2 - .026), 0, z + .02), (0, 0, rad(90)), m, .003, seed=seed + 24 + sx))
    o = join(obs, 'hall_sqstool'); return place(o, loc, (tilt[0], tilt[1], rz), s_)
def undertable():
    """八仙桌底下：敞口纸箱里塞着报纸，旁边一只冬瓜"""
    carton('hall_ctG', (.020, 3.780, FZ), rad(14), (.40, .30, .25), True, 25); m = mm('melon', lambda: _melon()); pr = [(max(.0004, .088 * math.sin(a) ** .62 * (1 + .05 * math.cos(a))), -.215 * math.cos(a)) for a in np.linspace(.012, math.pi - .012, 34)]; o = lathe('hall_melon', pr, 44, m, C, True, (-.255, 3.560, FZ + .086), (rad(90), 0, rad(62)), wobble=.05, seed=6)
    npzcloth('crump', 'hall_crump', mm('bagm2', lambda: _film('hall_bag2', (.82, .83, .84), .30, .74, .10)), (.05, 3.76, FZ + .19), rad(200), 0, 0, 1.5)
def _melon():
    t = NT('hall_melon'); o = t.coord('Object'); n = t.noise(o, 9., 6., .65); f = t.noise(o, 70., 4., .6); c = t.mix(t.rng(n, .35, .7, 0, 1), (.030, .046, .026), (.056, .076, .044)); c = t.mix(t.math('MULTIPLY', t.rng(n, .42, .66, 0, .75), t.rng(f, .3, .6, .5, 1.)), c, (.40, .43, .38)); t.set(Base_Color=c, Roughness=.62, Normal=t.bump(f, .0008, .6)); return t.mat
def corners():
    """墙角堆的东西"""
    ys = mm('ysack', lambda: _wovensack('hall_ysack', T + '/ysack.jpg')); sk = mm('sack', lambda: _sack()); lil = (.150, .125, .235)
    # 西北角：两只纸箱摞着、上面敞口的一只，黄饲料袋挤在前面，竹竿和断棍子靠在角上，破凳子倒扣
    carton('hall_ctA', (-1.800, 6.085, FZ), rad(3), (.52, .36, .33), seed=11); carton('hall_ctB', (-1.835, 6.075, FZ + .328), rad(-8), (.42, .32, .27), True, 12); fullsack('hall_ysack', (-1.560, 5.690, FZ + .006), (rad(-9), rad(3), rad(28)), ys, 0, 1, .56, .44, .27, 5); squarestool((-1.795, 5.300, FZ), rad(17), lil, 3); npzcloth('ybag', 'hall_ybag', ys, (-1.795, 5.300, FZ + .443), rad(190), 0, .0009)
    poles([((-1.985, 5.780, FZ), (-2.060, 6.290, 2.28)), ((-1.900, 5.700, FZ), (-2.035, 6.310, 2.02)), ((-2.020, 5.560, FZ), (-2.070, 6.160, 1.74))], .017, 'bamboo', 3); poles([((-1.930, 5.600, FZ), (-2.070, 6.020, 1.42))], .020, 'grey', 4)
    # 条案右头到电视柜之间：泡沫箱、扁纸板靠墙
    rbox('hall_foam', (.42, .29, .27), (1.395, 6.180, FZ + .135), (0, 0, rad(-6)), mm('foam', lambda: plain('hall_foam', (.62, .62, .59), .85, spots=.15, scale=30., bump=.0008, bump_scale=260., dust=.35, ao=.3)), .010, .05, .004, 15); squarestool((1.380, 6.170, FZ + .272), rad(9), (.16, .030, .022), 6, (0, 0), .82)
    for k, (x, a, L, H_) in enumerate(((1.585, 14, .46, .78), (1.560, 19, .52, .66))): o = tbox('hall_cardflat', (L, .007, H_), (x, 6.300 - .020 * k, FZ + H_ / 2 * .97), (rad(-a), 0, rad(-2 + 5 * k)), mm('ct_carton', lambda: 0), (0, 0, .5, 1), (.51, .04, .54, .3), seed=30 + k, dent=.008, bev=.001)
    # 东墙中段：缝纫机底下的塑料筐、竹椅边上靠的伞把和棍子
    fullsack('hall_sackB', (1.905, 2.330, FZ + .004), (rad(4), rad(-5), rad(96)), sk, .5, .5, .50, .38, .21, 6); poles([((1.965, 2.560, FZ), (2.070, 2.640, 1.62))], .015, 'grey', 7); poles([((1.880, 3.560, FZ), (2.075, 3.470, 1.88))], .0125, 'pvc', 8)
    # 东南角：拆开的纸箱靠墙、敞口纸箱
    carton('hall_ctC', (1.180, .505, FZ), rad(-11), (.38, .30, .24), True, 14)
    # 西墙中段：方凳上搭一件，旧脸盆，矮纸箱
    squarestool((-1.850, 4.080, FZ), rad(-9), (.040, .085, .060), 8); b = lathe('hall_basin2', [(.0005, .004), (.12, .004), (.125, .001), (.132, .004), (.172, .080), (.186, .102), (.192, .104), (.190, .107), (.182, .1055), (.167, .080), (.127, .009), (.0005, .0085)], 60, mm('pbasin', lambda: _oldplastic('hall_pbasin', (.115, .135, .125))), C, True, (-1.845, 4.085, FZ + .441), wobble=.012, seed=9); npzcloth('rag', 'hall_ragc', mm('ragm', lambda: _ragm()), (-1.850, 4.080, FZ + .452), 1.2, 0, .0014, .95)
    carton('hall_ctD', (-1.800, 4.620, FZ), rad(93), (.44, .33, .25), False, 17); book('hall_nb4', (.19, .26, .010), (-1.790, 4.600, FZ + .252), rad(40), (.10, .10, .12), 8)
def _wovensack(name, path):
    t = NT(name); uv = t.coord('UV'); c = t.tex(path, uv, box=False); w = t.n('ShaderNodeTexBrick', {'offset': .5}, Vector=t.map(uv, (110., 150., 1)), Mortar_Size=.06).outputs[1]; c, ro = mats._dust(t, c, .42, .28); t.set(Base_Color=c, Roughness=ro, Normal=t.bump(t.math('ADD', w, t.math('MULTIPLY', t.noise(t.coord('Object'), 30., 4.), 1.6)), .0016, .6)); t.translucent(c, .2); return t.mat
def extras():
    """西边长凳上搭着一件旧格子外套"""
    npzcloth('coat', 'hall_coat', mm('coatm', lambda: _coatm()), (-.8615, 3.310, FZ + .467), rad(98), 1, .0022); corners(); undertable()
def _coatm():
    t = NT('hall_coatm'); uv = t.coord('UV'); v = t.sep(uv); ln = lambda q, f, a, b: t.rng(t.math('SINE', t.math('MULTIPLY', q, f)), a, b, 0, 1); c = t.mix(t.math('MULTIPLY', t.math('ADD', ln(v[0], 55., .2, .4), ln(v[1], 84., .2, .4)), .5), (.030, .038, .065), (.105, .095, .085)); c = t.mix(t.math('MULTIPLY', t.math('MAXIMUM', ln(v[0], 110., .93, .97), ln(v[1], 168., .93, .97)), .7), c, (.24, .055, .045)); c = t.mix(t.rng(t.noise(uv, 6., 6.), .35, .75, 0, .4), c, (.085, .080, .075)); t.set(Base_Color=c, Roughness=.95, Sheen_Weight=.35, Normal=t.bump(t.noise(t.map(uv, (300., 460., 1)), 1., 3.), .0008, .7)); return t.mat

def build():
    """一段出错只丢那一段，不拖垮整屋"""
    global C
    import traceback; C = coll('hall')
    for nm, fn in (('table', lambda: turned(table)), ('benches', benches), ('tabletop', lambda: turned(tabletop)), ('north', north), ('west', west), ('east', east), ('door', door), ('extras', extras)):
        try: fn()
        except Exception: print('BUILD hall 局部 Error', nm, flush=True); traceback.print_exc()
