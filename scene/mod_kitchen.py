"""kitchen：灶间。双眼土灶（灶头画、铁锅、木锅盖、蒸笼、烟柜烟囱、灶神龛）、碗橱、水缸、窗下条桌、煤气灶、墙上挂的、地上堆的、灶背后的柴。
世界坐标见 DESIGN.md。土灶用自己的局部坐标：原点在灶心地面，+u 沿灶长（站在灶前看是往右），+v 从灶前往灶后，整体转 22°。
贴图脚本在 scene/work/kitchen/：tex_stove.py（灶壁、灶身、台面）、tex_small.py（商标、竹编）、sim_cloth.py（抹布、围裙、塑料袋，存 npz）。"""
from lib.core import *
from lib import mats
from lib.mats import M, NT, pbr, plain, picture, cloth
from mathutils import geometry
T_ = OWN + '/kitchen'
Z0 = .15
SC, STH = Vector((-4.45, 3.40, Z0)), math.radians(22)      # 灶心、转角
CT = .80                                                   # 灶台面高（离地）
PI = math.pi
def fz(x, y):
    """地面高度：跟 house_in 的地走（它有几毫米起伏），拿不到就用平地"""
    try: from mod_house_in import floor_z; return floor_z(x, y)
    except Exception: return Z0
def nz(x, y=0., z=0., s=1., k=0): return noise.noise(Vector((x * s + k * 17.3, y * s + k * 5.1, z * s + k * 9.7)))
def has(p): return os.path.exists(p)
def st2w(u, v, z=0.): c, s = math.cos(STH), math.sin(STH); return Vector((SC.x + u * c - v * s, SC.y + u * s + v * c, SC.z + z))     # 灶局部 → 世界

# ============ 网格小工具 ============
def loft(name, rings, mat=None, c=None, uvs=None, closed=True, cap0=False, cap1=False, smooth=True):
    """一圈圈点连成面。uvs 同形状的 (u,v)（每圈 n+1 个），不给就按周长/累计高（米）"""
    n = len(rings[0]); V = [p for r in rings for p in r]; F = []; UV = []
    if uvs is None:
        uvs = []; vv = 0.
        for i, r in enumerate(rings):
            if i: vv += sum((Vector(r[k]) - Vector(rings[i - 1][k])).length for k in (0, n // 3, 2 * n // 3)) / 3
            u = 0.; L = []
            for j in range(n + 1): L.append((u, vv)); u += (Vector(r[(j + 1) % n]) - Vector(r[j % n])).length
            uvs.append(L)
    m = n if closed else n - 1
    for i in range(len(rings) - 1):
        for j in range(m):
            k = (j + 1) % n; F.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j)); UV += [uvs[i][j], uvs[i][j + 1], uvs[i + 1][j + 1], uvs[i + 1][j]]
    pl = lambda r: [(p[0], p[1]) for p in r]
    if cap0: F.append(tuple(range(n - 1, -1, -1))); UV += pl(rings[0])[::-1]
    if cap1: F.append(tuple((len(rings) - 1) * n + j for j in range(n))); UV += pl(rings[-1])
    return mesh_obj(name, V, F, mat, c, smooth, UV)

def board(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, c=None, grain=None, bev=.003, seg=2, edge_mat=None, cuts=0, wobble=0., seed=0, taper=0.):
    """木料：UV 以米计、U 顺着木纹（默认最长那边），所以腿、横档、板各自的纹理方向都对。taper: 沿长一头收细"""
    g = int(np.argmax(size)) if grain is None else grain; bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.)
    if cuts:
        L = max(size); es = [e for e in bm.edges if abs((e.verts[0].co - e.verts[1].co)[g]) > .5]; bmesh.ops.subdivide_edges(bm, edges=es, cuts=cuts, use_grid_fill=True)
    uv = bm.loops.layers.uv.new('UVMap'); S = Vector(size); r = random.Random(seed * 7 + 1); o = (r.random() * 3, r.random() * 3)
    for v in bm.verts:
        v.co = Vector((v.co.x * S.x, v.co.y * S.y, v.co.z * S.z))
        if taper: k = 1 - taper * (v.co[g] / S[g] + .5); v.co = Vector([v.co[i] * (1 if i == g else k) for i in range(3)])
    bm.normal_update()
    for f in bm.faces:
        n = max(range(3), key=lambda i: abs(f.normal[i])); ax = [i for i in range(3) if i != n]
        if g in ax: a = g; b = [i for i in ax if i != g][0]
        else: a, b = ax
        for l in f.loops: p = l.vert.co; l[uv].uv = (p[a] + o[0], p[b] + (.37 * n) + S[n] * (.5 if f.normal[n] > 0 else -.5) * .3 + o[1])
    if wobble:
        off = Vector((seed * 5.1, seed * 2.3, seed * 8.7))
        for v in bm.verts: p = v.co * 2.2 + off; d = Vector((noise.noise(p), noise.noise(p + Vector((31, 0, 0))), noise.noise(p + Vector((0, 57, 0))))) * wobble; d[g] *= .3; v.co += d
    ob = from_bm(name, bm, mat, c); place(ob, loc, rot)
    if bev: bevel(ob, min(bev, min(size) * .4), seg, edge_mat)
    return ob

def rrect(hx, hy, rs, seg=10, step=.03, ref=None):
    """圆角矩形外轮廓，逆时针，从左后角开始：左后→左前→右前→右后。ref=各直边分几段（多圈放样时点数要一致）"""
    P = []; C4 = [(-hx, hy, 90), (-hx, -hy, 180), (hx, -hy, 270), (hx, hy, 0)]
    for (cx, cy, a0), r in zip(C4, rs):
        sx, sy = (1 if cx < 0 else -1), (1 if cy < 0 else -1)
        for k in range(seg + 1): a = math.radians(a0 + 90 * k / seg); P.append((cx + sx * r + r * math.cos(a), cy + sy * r + r * math.sin(a)))
    Q = []; cn = []
    for j, (a, b) in enumerate(zip(P, P[1:] + P[:1])): L = math.dist(a, b); k = ref[j] if ref else max(1, int(L / step)); cn.append(k); Q += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(k)]
    return cn if ref == 0 else Q
def inset(P, d):
    """多边形往里收 d（按两边法线）"""
    n = len(P); Q = []
    for i in range(n):
        a, b, c_ = Vector(P[i - 1][:2]), Vector(P[i][:2]), Vector(P[(i + 1) % n][:2]); t = ((b - a).normalized() + (c_ - b).normalized()); t = t.normalized() if t.length > 1e-6 else Vector((1, 0)); Q.append((b.x - t.y * d, b.y + t.x * d))
    return Q
def inside(p, poly):
    c = False; j = len(poly) - 1
    for i in range(len(poly)):
        if (poly[i][1] > p[1]) != (poly[j][1] > p[1]) and p[0] < (poly[j][0] - poly[i][0]) * (p[1] - poly[i][1]) / (poly[j][1] - poly[i][1]) + poly[i][0]: c = not c
        j = i
    return c
def fill2d(outer, holes, z=0., step=.05, zf=None):
    """平面带洞，三角化，中间撒点好让面有起伏。返回 V, F"""
    pts = [Vector(p[:2]) for p in outer]; edges = [(i, (i + 1) % len(outer)) for i in range(len(outer))]
    for h in holes: b = len(pts); pts += [Vector(p[:2]) for p in h]; edges += [(b + i, b + (i + 1) % len(h)) for i in range(len(h))]
    B = np.array([(p.x, p.y) for p in pts]); x0, y0 = B.min(0); x1, y1 = B.max(0); x = x0 + step * .5; k = 0
    while x < x1:
        y = y0 + step * (.5 if k % 2 else .25)
        while y < y1:
            if ((B - (x, y)) ** 2).sum(1).min() > (step * .45) ** 2 and inside((x, y), outer) and not any(inside((x, y), h) for h in holes): pts.append(Vector((x, y)))
            y += step
        x += step; k += 1
    v, e, f, *_ = geometry.delaunay_2d_cdt(pts, edges, [], 1, 1e-6); F = []
    for t in f:
        c = [sum(v[i][k] for i in t) / len(t) for k in (0, 1)]
        if not any(inside(c, h) for h in holes): F.append(tuple(t))
    return [(p[0], p[1], z + (zf(p[0], p[1]) if zf else 0)) for p in v], F
def slab(name, poly, t, mat, c, uvs=1., bev=.002, seg=2, edge_mat=None, z=0., smooth=True, grain=0):
    """平板：轮廓 poly 挤出厚度 t，UV 按米平铺"""
    n = len(poly); V = [(p[0], p[1], z) for p in poly] + [(p[0], p[1], z + t) for p in poly]; F = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    g = (lambda x, y: (x, y)) if grain == 0 else (lambda x, y: (y, x)); UV = [g(*V[i][:2]) for f in F[:2] for i in f]
    for i in range(n): j = (i + 1) % n; UV += [g(*poly[i][:2]), g(*poly[j][:2]), tuple(q + t * k for q, k in zip(g(*poly[j][:2]), (0, 1))), tuple(q + t * k for q, k in zip(g(*poly[i][:2]), (0, 1)))]
    ob = mesh_obj(name, V, F, mat, c, smooth, UV)
    if bev: bevel(ob, bev, seg, edge_mat)
    return ob
def circ(u, v, r, n=48, a0=0.): return [(u + r * math.cos(a0 + 2 * PI * k / n), v + r * math.sin(a0 + 2 * PI * k / n)) for k in range(n)]
def npz(name, file, mat, c, loc=(0, 0, 0), rot=(0, 0, 0), scale=1., sub=0, thick=0., center=False):
    """读模拟好的布"""
    p = f'{T_}/{file}.npz'
    if not has(p): return None
    d = np.load(p); v_ = d['v'].copy(); v_[:, :2] -= (np.median(v_[:, :2], 0) if center else 0); me = bpy.data.meshes.new(name); me.from_pydata(v_.tolist(), [], d['f'].tolist()); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', d['uv'].ravel()); me.shade_smooth(); me.materials.append(mat); ob = bpy.data.objects.new(name, me); link(ob, c); place(ob, loc, rot, scale)
    if thick: solidify(ob, thick, 0.)
    if sub: subsurf(ob, sub)
    return ob
class KNT(NT):
    def rng(s, v, a0, a1, b0=0., b1=1.): return NT.rng(s, v, a0, a1, b0, b1)
class Piv:
    """局部坐标系：里面的东西按局部坐标建，再挂到空物体下。P.sub(...) 再套一层"""
    def __init__(s, name, loc, rot, C, par=None):
        s.e = empty(name, loc, (0, 0, rot) if isinstance(rot, (int, float)) else rot, C); s.C = C
        if par: parent(s.e, par.e)
    def __call__(s, ob): return parent(ob, s.e) if ob else None
    def sub(s, name, loc, rot=0.): return Piv(name, loc, rot, s.C, s)

# ============ 材质 ============
_mc = {}
def memo(f):
    def g(*a):
        k = (f.__name__,) + a; m = _mc.get(k)
        try:
            if m is not None: m.name; return m
        except ReferenceError: pass
        _mc[k] = f(*a); return _mc[k]
    return g
def objoff(t, uv, size):
    """UV 除以铺贴尺寸，再按物体随机挪开：每块木头纹理不重样"""
    r = t.objrand(); o = t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', r, 7.31), Y=t.math('MULTIPLY', r, 13.77)).outputs[0]; s = t.n('ShaderNodeVectorMath', {'operation': 'SCALE'}); t.l(uv, s.inputs[0]); s.inputs['Scale'].default_value = 1 / size; a = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}); t.l(s.outputs[0], a.inputs[0]); t.l(o, a.inputs[1]); return a.outputs[0]
def rgbk(t, k): return t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0]
def kwood(name, tex, size=1., tint=(1, 1, 1), sat=1., val=1., rough=(.4, .8), bump=.001, vert=False, tone=.2, blot=.35, ao=.55, radial=None, dust=0., dark=(.42, .34, .27), wet=None):
    """木头（走 board/slab 的米制 UV）。tone: 每块深浅；blot: 大块暗渍；radial=(r0,r1,量): 圆盖子边上发黑；wet=(z0,z1,量): 物体局部高度下部的潮黑"""
    t = KNT(name); v = objoff(t, t.coord('UV'), size); v = t.map(v, 1., (0, 0, PI / 2)) if vert else v; f = lambda s: mats._find(tex, s); W = t.coord('World')
    col = t.hsv(t.tex(f('diff'), v, box=False), .5, sat, val); col = t.mix(1., col, tint, 'MULTIPLY'); col = t.mix(1., col, rgbk(t, t.rng(t.objrand(), 0, 1, 1 - tone, 1 + tone)), 'MULTIPLY')
    n = t.noise(W, 5.5, 7., .62); n2 = t.noise(W, 38., 5., .6); col = t.mix(t.math('MULTIPLY', t.rng(n, .42, .72, 0., blot), t.rng(n2, .25, .6, .55, 1.)), col, t.mix(1., col, dark, 'MULTIPLY'))
    ro = t.rng(t.tex(f('rough'), v, True, False), 0, 1, *rough); ro = t.math('ADD', ro, t.rng(n, .3, .7, .07, -.10), True)
    if radial: o = t.sep(t.coord('Object')); d = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', o[0], o[0]), t.math('MULTIPLY', o[1], o[1]))); q = t.math('ADD', d, t.rng(n, .3, .7, -.03, .03)); col = t.mix(t.rng(q, radial[0], radial[1], 0., radial[2]), col, t.mix(1., col, (.30, .24, .19), 'MULTIPLY'))
    if wet: q = t.math('ADD', t.sep(t.coord('Object'))[2], t.rng(n, .3, .7, -.05, .05)); col = t.mix(t.rng(q, wet[0], wet[1], wet[2], 0.), col, t.mix(1., col, (.32, .27, .22), 'MULTIPLY'))
    if ao: col = mats._ao(t, col, ao, .05)
    if dust: col, ro = mats._dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro)
    d = f('disp')
    if d and bump: t.set(Normal=t.bump(t.tex(d, v, True, False), bump * 1., 1.))
    return t.mat
def ktex(name, base, bump, uv=True, spec=.4, coat=0., rough_add=0., ext='EXTEND', val=1.):
    """自己合成的独一份贴图：<base>_col/_rough/_h"""
    t = KNT(name); v = t.coord('UV'); col = t.tex(f'{T_}/{base}_col.png', v, box=False, ext=ext); ro = t.tex(f'{T_}/{base}_rough.png', v, True, False, ext=ext)
    if rough_add: ro = t.math('ADD', ro, rough_add, True)
    if val != 1.: col = t.mix(1., col, (val, val, val), 'MULTIPLY')
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=spec, Normal=t.bump(t.tex(f'{T_}/{base}_h.png', v, True, False, ext=ext), bump, 1.))
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.1)
    return t.mat
def kweave(name, base, tile, tint=(1, 1, 1), xy=False, rough=(.42, .75), bump=.0012, grime=.4, dust=.0, soot=None):
    """竹编。tile=(u 方向一张多少, v 方向一张多少)，单位跟 UV 一致；xy=True 用物体坐标平铺（圆盖、匾底）。soot=(z0,z1,量) 局部高度下部的烟黑"""
    t = KNT(name); v = t.map(t.coord('Object' if xy else 'UV'), (1 / tile[0], 1 / tile[1], 1.)); col = t.mix(1., t.tex(f'{T_}/{base}_col.png', v, box=False), tint, 'MULTIPLY'); W = t.coord('World'); n = t.noise(W, 7., 7., .62)
    col = t.mix(t.rng(n, .4, .72, 0., grime), col, t.mix(1., col, (.42, .35, .28), 'MULTIPLY')); col = t.mix(1., col, rgbk(t, t.rng(t.objrand(), 0, 1, .85, 1.12)), 'MULTIPLY'); ro = t.rng(n, .3, .7, rough[1], rough[0])
    if soot: q = t.math('ADD', t.sep(t.coord('Object'))[2], t.rng(n, .3, .7, -.02, .02)); col = t.mix(t.rng(q, soot[0], soot[1], soot[2], 0.), col, t.mix(1., col, (.28, .22, .17), 'MULTIPLY'))
    if dust: col, ro = mats._dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro, Normal=t.bump(t.tex(f'{T_}/{base}_h.png', v, True, False), bump, 1.)); return t.mat
def kplain(name, color, rough=.5, metal=0., spots=.15, scale=6., bump=0., bscale=60., dust=0., ao=.4, spec=.5, coat=0., grime=0., gcol=(.35, .26, .16), zdark=None, scratch=0., var=.05, ior=1.45, trans=0., sss=0.):
    """单色底，加手垢、油膜、划痕、下部熏黑。zdark=(z0,z1,(r,g,b),量) 局部高度"""
    t = KNT(name); p = t.coord('Object'); W = t.coord('World'); n = t.noise(p, scale, 7., .62); n2 = t.noise(W, 26., 6., .65); col = t.mix(1., color, t.ramp(n, (.3, 1 - spots), (.7, 1.)), 'MULTIPLY')
    if var: col = t.mix(1., col, rgbk(t, t.rng(t.objrand(), 0, 1, 1 - var, 1 + var)), 'MULTIPLY')
    ro = t.rng(t.noise(p, scale * 2.7, 6., .6), .3, .7, max(.02, rough - .1), min(1, rough + .12))
    if grime: g = t.math('MULTIPLY', t.rng(n, .42, .74, 0., 1.), t.rng(n2, .3, .62, .25, 1.)); col = t.mix(t.math('MULTIPLY', g, grime), col, t.mix(1., col, gcol, 'MULTIPLY')); ro = t.math('ADD', ro, t.math('MULTIPLY', g, .22), True)
    if zdark: q = t.math('ADD', t.sep(p)[2], t.rng(n, .3, .7, -.25 * (zdark[1] - zdark[0]), .25 * (zdark[1] - zdark[0]))); col = t.mix(t.rng(q, zdark[0], zdark[1], zdark[3], 0.), col, t.mix(1., col, zdark[2], 'MULTIPLY')); ro = t.math('ADD', ro, t.rng(q, zdark[0], zdark[1], .3 * zdark[3], 0.), True)
    if ao: col = mats._ao(t, col, ao, .035)
    if dust: col, ro = mats._dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro, Metallic=metal, Specular_IOR_Level=spec, IOR=ior)
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.08)
    if trans: t.set(Transmission_Weight=trans)
    h = None
    if scratch: s = t.n('ShaderNodeTexNoise', Vector=t.map(p, (9., 160., 160.)), Scale=1., Detail=3.).outputs[0]; h = t.math('MULTIPLY', s, scratch)
    if bump: b = t.math('MULTIPLY', t.noise(p, bscale, 4.), 1.); h = t.math('ADD', h, b) if h is not None else b
    if h is not None: t.set(Normal=t.bump(h, bump or .0002, 1.))
    return t.mat
@memo
def m_lime(): return pbr('kt_lime', 'white_plaster_02', 1.4, tint=(.88, .80, .67), sat=.8, rough=(.7, 1.), bump=.004, var=0, spots=.35, ao=.6)
@memo
def m_smoke():
    """烟囱：白灰面，越往上越灰，接缝处渗出烟油"""
    t = KNT('kt_smoke'); p = t.coord('Object'); f = lambda s: mats._find('white_plaster_02', s); v = t.map(p, 1 / 1.3); col = t.mix(1., t.tex(f('diff'), v), (.84, .75, .62), 'MULTIPLY'); n = t.noise(p, 3.2, 7., .65); s = t.noise(t.map(p, (22., 22., 1.6)), 1., 5., .6); z = t.sep(p)[2]
    col = t.mix(t.rng(n, .4, .7, 0., .5), col, t.mix(1., col, (.62, .50, .34), 'MULTIPLY')); col = t.mix(t.math('MULTIPLY', t.rng(s, .52, .72, 0., .8), t.rng(z, 1.7, 2.4, .25, 1.)), col, t.mix(1., col, (.30, .21, .13), 'MULTIPLY')); col = t.mix(t.rng(z, 2., 3.8, .1, .82), col, t.mix(1., col, (.22, .18, .14), 'MULTIPLY')); t.set(Base_Color=col, Roughness=.9, Normal=t.bump(t.tex(f('disp'), v, True), .0011, 1.)); return t.mat
@memo
def m_body(): return ktex('kt_body', 'body', .0057, spec=.3, ext='REPEAT', val=.86)
@memo
def m_hood(): return ktex('kt_hood', 'hood', .0040, spec=.25, val=.88)
@memo
def m_tiles(): return ktex('kt_tiles', 'top', .0036, spec=.5)
@memo
def m_edge(brick=0):
    """台沿：青砖镶的边、水泥勾缝，几十年油手和抹布磨下来——上口和当中油黑发亮，下口和角上还是灰的，磕掉的地方露砂。brick=0 是锅圈的水泥"""
    t = KNT(f'kt_edge{brick}'); p = t.coord('Object'); q = t.sep(p); f = lambda s: mats._find('concrete_floor_worn_001', s); v = t.map(p, 1 / .45); n = t.noise(p, 5.5, 8., .66); n2 = t.noise(p, 60., 6., .7); n3 = t.noise(t.map(p, (3., 3., 11.)), 2.2, 6., .6); n4 = t.noise(t.map(p, (90., 90., 14.)), 1., 4., .6)
    cem = t.mix(1., t.tex(f('diff'), v), (1.08, .95, .78), 'MULTIPLY'); jt = None
    if brick:
        u = t.math('ADD', t.math('DIVIDE', t.sep(t.coord('UV'))[0], .236), t.rng(n2, .3, .7, -.006, .006)); cell = t.math('FLOOR', u); fr = t.math('FRACT', u); e = t.math('MINIMUM', fr, t.math('SUBTRACT', 1., fr)); jt = t.rng(e, .008, .018, 1., 0.); w = t.n('ShaderNodeTexWhiteNoise', {'noise_dimensions': '1D'}, W=cell).outputs[0]; cem = t.mix(1., cem, rgbk(t, t.rng(w, 0, 1, .66, 1.18)), 'MULTIPLY')
    cem = t.mix(t.rng(n3, .4, .7, 0., .5), cem, t.mix(1., cem, (.62, .52, .40), 'MULTIPLY')); 
    if brick: cem = t.mix(t.math('MULTIPLY', jt, .85), cem, (.25, .22, .175))
    g = t.math('ADD', t.rng(n, .36, .62, 0., .75), t.rng(q[2], .745, .797, -.12, .36)); g = t.math('ADD', g, t.rng(n2, .3, .7, -.28, .28), True); g = t.rng(g, .05, .52); 
    if brick: g = t.math('MULTIPLY', g, t.rng(jt, 0, 1, 1., .50))
    col = t.mix(g, cem, (.020, .0140, .0092)); film = t.rng(n3, .45, .75, 0., .35); col = t.mix(t.math('MULTIPLY', film, g), col, (.055, .036, .021)); ch = t.math('MULTIPLY', t.rng(n2, .64, .70), t.rng(n, .30, .55, .15, 1.)); col = t.mix(ch, col, (.23, .205, .17)); ro = t.math('ADD', t.math('SUBTRACT', .80, t.math('MULTIPLY', g, .58)), t.rng(n2, .3, .7, -.12, .16)); ro = t.math('ADD', ro, t.rng(n4, .35, .65, -.07, .09)); ro = t.math('ADD', ro, t.math('MULTIPLY', ch, .35), True)
    if brick: cp = t.n('ShaderNodeAttribute', {'attribute_name': 'chip'}).outputs['Fac']; cq = t.rng(t.math('ADD', cp, t.rng(n2, .3, .7, -.18, .18)), .30, .48); col = t.mix(cq, col, t.mix(n2, (.105, .090, .070), (.175, .155, .125))); ro = t.math('ADD', ro, t.math('MULTIPLY', cq, .4), True)
    h = t.math('ADD', t.math('MULTIPLY', t.tex(f('disp'), v, True), .7), t.math('ADD', t.math('MULTIPLY', n2, 1.2), t.math('MULTIPLY', n4, .5)))
    if brick: h = t.math('SUBTRACT', h, t.math('MULTIPLY', jt, .9))
    t.set(Base_Color=col, Roughness=ro, Normal=t.bump(h, .0019, 1.)); return t.mat
@memo
def m_cap():
    """灶山压顶：白灰线脚，顶上积油灰，边沿一道墨"""
    t = KNT('kt_cap'); p = t.coord('Object'); f = lambda s: mats._find('white_plaster_02', s); v = t.map(p, 1 / .8); n = t.noise(p, 7., 7., .65); n2 = t.noise(p, 50., 5., .6); col = t.mix(1., t.tex(f('diff'), v), (.80, .70, .56), 'MULTIPLY'); col = t.mix(t.rng(n, .38, .68, .15, .9), col, t.mix(1., col, (.36, .27, .18), 'MULTIPLY')); nr = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]; ink = t.math('MULTIPLY', t.rng(nr, .25, -.05), t.rng(n2, .34, .52, .15, .9)); col = t.mix(ink, col, (.030, .026, .024)); col = t.mix(t.math('MULTIPLY', t.rng(nr, .4, .95), t.rng(n2, .3, .6, .5, 1.)), col, (.085, .066, .048)); t.set(Base_Color=col, Roughness=.88, Normal=t.bump(t.math('ADD', n2, t.tex(f('disp'), v, True)), .0016, 1.)); return t.mat
@memo
def m_wok(): return kplain('kt_wok', (.020, .0175, .0155), .30, .45, .5, 9., .0004, 50., ao=.2, grime=.5, gcol=(1.8, 1.2, .8), coat=.15)
@memo
def m_wokrim(): return kplain('kt_wokrim', (.10, .092, .085), .38, .85, .5, 12., .0004, 60., ao=.2, grime=.7, gcol=(.18, .13, .09))
@memo
def m_lidw(): return kwood('kt_lidw', 'weathered_brown_planks', 1.5, (1.42, 1.14, .92), .78, 1.15, (.38, .76), .0015, tone=.20, blot=.60, radial=(.215, .31, .80), dark=(.40, .27, .20))
@memo
def m_lidh(): return kwood('kt_lidh', 'wood_table_worn', .55, (1.50, 1.22, .88), .62, 1., (.22, .46), .0008, tone=.1, blot=.55, ao=.6)
@memo
def m_paint(): return kwood('kt_paintw', 'wood_table_worn', .8, (.42, .275, .205), .64, 1., (.20, .52), .0009, tone=.10, blot=.55, ao=.7, dust=.25)
@memo
def m_paint_e():
    """碗橱棱角：只在手常摸的地方（拉手一带）和下角磨掉漆露木，别处还是漆，深浅断断续续"""
    t = KNT('kt_painte'); f = lambda s: mats._find('wood_table_worn', s); v = objoff(t, t.coord('UV'), .8); W = t.coord('World'); q = t.sep(W); n = t.noise(W, 16., 6., .65); n2 = t.noise(W, 60., 4., .6); base = t.hsv(t.tex(f('diff'), v, box=False), .5, .64, 1.); pc = t.mix(1., base, (.44, .29, .215), 'MULTIPLY'); wc = t.mix(1., base, (.95, .74, .54), 'MULTIPLY')
    low = t.rng(q[2], .20, .46, 1., 0.); hy = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', q[1], 1.43)), .03, .13, 1., 0.); hz = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', q[2], .92)), .30, .60, 1., 0.); m = t.math('MAXIMUM', t.math('MULTIPLY', low, .9), t.math('MULTIPLY', hy, hz)); m = t.math('MULTIPLY', t.rng(t.math('ADD', m, t.rng(n, .3, .7, -.55, .35)), .35, .62), t.rng(n2, .3, .55, .5, 1.)); col = t.mix(m, pc, wc); t.set(Base_Color=mats._ao(t, col, .4, .03), Roughness=t.math('ADD', .36, t.math('MULTIPLY', m, .28))); return t.mat
@memo
def m_raww(): return kwood('kt_raww', 'weathered_brown_planks', 1.3, (1.15, .98, .80), .7, 1.05, (.5, .9), .0018, tone=.22, blot=.6)
@memo
def m_grayw(): return kwood('kt_grayw', 'rough_wood', .9, (.98, .88, .76), .9, 1., (.55, .95), .003, vert=True, tone=.25, blot=.6)
@memo
def m_bark(): return pbr('kt_bark', 'japanese_hackberry_bark', .45, tint=(.5, .42, .34), sat=.6, rough=(.75, 1.), bump=.006, var=.2, ao=.5)
@memo
def m_split(): return kwood('kt_split', 'raw_plank_wall', 1.9, (.74, .60, .46), .62, 1., (.6, .95), .002, tone=.30, blot=.5)
@memo
def m_logs(): return kwood('kt_logs', 'raw_plank_wall', 1.9, (.355, .315, .270), .31, 1., (.7, .98), .002, tone=.62, blot=.75, dark=(.40, .37, .34))       # 柴的劈面和断面：旧柴发灰，根根深浅不同
@memo
def m_bamb(): return kplain('kt_bamb', (.205, .125, .055), .40, 0., .38, 11., .0004, 90., ao=.5, grime=.6, gcol=(.38, .28, .19), var=.2)
@memo
def m_bambl(): return kplain('kt_bambl', (.31, .215, .105), .38, 0., .3, 11., .0003, 90., ao=.4, grime=.45, gcol=(.45, .33, .22), var=.22)
@memo
def m_alu(): return kplain('kt_alu', (.56, .555, .545), .30, 1., .25, 8., .0006, 22., ao=.25, grime=.55, gcol=(.42, .36, .29), zdark=(0., .05, (.16, .13, .10), .85), scratch=.6)
@memo
def m_alu2(): return kplain('kt_alu2', (.58, .575, .56), .33, 1., .2, 9., .0004, 30., ao=.25, grime=.5, gcol=(.45, .38, .30), scratch=.5)
@memo
def m_enam():
    t = KNT('kt_enam'); p = t.coord('Object'); W = t.coord('World'); n = t.noise(p, 5., 7., .62); n2 = t.noise(W, 26., 6., .65); c = t.noise(W, 34., 3., .5); col = t.mix(t.math('MULTIPLY', t.rng(n, .42, .74), t.rng(n2, .3, .62, .25, .5)), (.60, .585, .53), (.38, .28, .17)); ch = t.rng(c, .725, .740); hl = t.rng(c, .690, .735); col = t.mix(t.math('MULTIPLY', hl, .8), col, (.16, .075, .035)); col = t.mix(ch, col, (.012, .011, .011)); t.set(Base_Color=mats._ao(t, col, .45, .035), Roughness=t.math('ADD', t.rng(n2, .3, .7, .10, .24), t.math('MULTIPLY', ch, .5), True), Coat_Weight=.2, Coat_Roughness=.08, Normal=t.bump(t.math('SUBTRACT', 1., ch), .0006, 1.)); return t.mat
@memo
def m_blue(): return kplain('kt_blue', (.035, .07, .20), .18, 0., .15, 5., ao=.3, coat=.3)
@memo
def m_glaze():
    """酱釉缸：上部釉厚发亮、流淌的深浅道，近底露胎，肩上落灰，缸沿磨亮"""
    t = KNT('kt_glaze'); p = t.coord('Object'); n = t.noise(p, 4., 7., .62); run = t.noise(t.map(p, (17., 17., 2.2)), 1., 6., .62); sp = t.noise(p, 90., 3., .7); z = t.sep(p)[2]
    col = t.ramp(run, (.30, (.0085, .0042, .0026)), (.52, (.024, .0100, .0048)), (.72, (.058, .025, .0105))); col = t.mix(t.rng(n, .45, .75, 0., .6), col, (.011, .0065, .0042)); col = t.mix(t.rng(sp, .66, .74, 0., .55), col, (.012, .008, .006)); raw = t.rng(t.math('ADD', z, t.rng(run, .3, .7, -.05, .05)), .045, .075, 1., 0.); col = t.mix(raw, col, t.mix(t.rng(n, .3, .7), (.135, .078, .048), (.075, .047, .032))); ro = t.rng(n, .3, .7, .10, .26); ro = t.math('ADD', ro, t.math('MULTIPLY', raw, .7), True)
    alk = t.math('MULTIPLY', t.rng(t.math('ADD', z, t.rng(n, .3, .7, -.12, .12)), .10, .30, .55, 0.), t.rng(sp, .3, .6, .2, 1.)); col = t.mix(alk, col, (.19, .165, .13)); ro = t.math('ADD', ro, t.math('MULTIPLY', alk, .5), True); col, ro = mats._dust(t, col, ro, .40, (.26, .22, .17)); t.set(Base_Color=col, Roughness=ro, Coat_Weight=.35, Coat_Roughness=.08, Normal=t.bump(t.math('ADD', run, t.math('MULTIPLY', n, .6)), .0016, 1.)); return t.mat
@memo
def m_jar(): return kplain('kt_jar', (.075, .034, .016), .16, 0., .55, 7., .0006, 40., coat=.4, dust=.3, grime=.4)
@memo
def m_porc(): return kplain('kt_porc', (.66, .655, .62), .10, 0., .06, 5., ao=.35, coat=.3, grime=.18, gcol=(.6, .46, .3))
def m_plas(name, col, rough=.38, dust=.15, grime=.45): return kplain('kt_pl_' + name, col, rough, 0., .16, 5., .0002, 40., dust, .4, grime=grime, gcol=(.45, .36, .26), scratch=.25)
@memo
def m_rust(): return pbr('kt_rust', 'rusty_metal_04', .5, tint=(.42, .30, .24), rough=(.5, .95), bump=.001, var=.1)
@memo
def m_iron(): return kplain('kt_iron', (.060, .054, .050), .42, .8, .45, 14., .0005, 60., ao=.3, grime=.6, gcol=(1.2, .62, .36))
@memo
def m_soot(): return kplain('kt_soot', (.022, .019, .017), .92, 0., .5, 8., .002, 40., ao=0., spec=.2)
@memo
def m_black(): return kplain('kt_blk', (.018, .018, .019), .42, 0., .2, 6., dust=.25, grime=.3, gcol=(1.6, 1.3, 1.))
def label(name, file, rough=.45, alpha=False, spec=.45, bump=.0, k=1.): 
    p = f'{T_}/{file}.png'; key = ('lab', name); m = _mc.get(key)
    try:
        if m is not None: m.name; return m
    except ReferenceError: pass
    t = KNT('kt_lb_' + name); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = mats.img(p); x.extension = 'EXTEND'; t.l(t.coord('UV'), x.inputs[0]); col = x.outputs[0] if k == 1. else t.mix(1., x.outputs[0], (k, k, k), 'MULTIPLY'); n = t.noise(t.coord('World'), 30., 6., .65); col = t.mix(t.rng(n, .5, .8, 0., .45), col, t.mix(1., col, (.6, .47, .3), 'MULTIPLY')); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, rough - .08, rough + .15), Specular_IOR_Level=spec)
    if alpha: t.set(Alpha=x.outputs['Alpha'])
    if bump: t.set(Normal=t.bump(t.noise(t.coord('Object'), 16., 3.), bump, 1.))
    _mc[key] = t.mat; return t.mat
@memo
def m_clear(): return mats.glass('kt_clear', tint=(.94, .96, .94), dirt=.22)
def m_liq(name, col, rough=.03, trans=.85): 
    k = ('liq', name); m = _mc.get(k)
    try:
        if m is not None: m.name; return m
    except ReferenceError: pass
    t = KNT('kt_lq_' + name); t.set(Base_Color=(*col, 1), Roughness=rough, Transmission_Weight=trans, IOR=1.33); _mc[k] = t.mat; return t.mat
def m_cloth(name, file=None, color=(.5, .5, .5), trans=.12, rough=.95, dirt=.5, weave=.0006, wscale=420.):
    k = ('cloth', name); m = _mc.get(k)
    try:
        if m is not None: m.name; return m
    except ReferenceError: pass
    t = KNT('kt_cl_' + name); uv = t.coord('UV'); W = t.coord('World'); n = t.noise(W, 9., 7., .62)
    if file and has(f'{T_}/{file}.png'): x = t.t.nodes.new('ShaderNodeTexImage'); x.image = mats.img(f'{T_}/{file}.png'); x.extension = 'EXTEND'; t.l(uv, x.inputs[0]); col = x.outputs[0]
    else: col = t.mix(1., color, t.ramp(t.noise(uv, 7., 6.), (.3, .8), (.7, 1.)), 'MULTIPLY')
    col = t.mix(t.rng(n, .42, .72, 0., dirt), col, t.mix(1., col, (.45, .36, .25), 'MULTIPLY')); wv = t.n('ShaderNodeTexNoise', Vector=uv, Scale=wscale, Detail=2.).outputs[0]; nn = t.bump(wv, weave, .7); t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=.15, Sheen_Weight=.12, Normal=nn)
    if trans: t.translucent(col, trans)
    _mc[k] = t.mat; return t.mat

# ============ 土灶 ============
HX, HY = .84, .455
RS = (.03, .24, .20, .05)
WOK = [(-.37, -.095, .285), (.39, -.10, .275)]             # 两口大锅 (u, v, 半径)
POT = (.012, .135, .085)                                   # 当中的汤罐
HB, HT = .33, .16                                          # 灶壁正面的 v、厚
NS0, NS1, NZ0, NZ1 = 1.045, 1.180, .333, .578                # 灶身左边放火柴、引火纸的窟窿：周长位置、高低
S0_, SL_ = .30, 2.85                                       # 灶身贴图覆盖的周长区间（跟 tex_stove.py 一致）
_cn = {}
def st_out(d=0., step=.03):
    sg_ = 10 if step > .02 else 26
    if step not in _cn: _cn[step] = rrect(HX, HY, RS, sg_, step, ref=0)
    P = rrect(HX - d, HY - d, [max(.012, r - d * .8) for r in RS], sg_, ref=_cn[step]); Q = []
    for (u, v) in P:
        if v < 0: v += .030 * math.cos(PI * u / (2 * HX)) * min(1, -v / .2)               # 灶前微微往里收
        Q.append((u, v))
    return Q
def bumpy(u, v, z, a=1.): return a * (.0050 * nz(u, v, z, 2.2, 3) + .0022 * nz(u, v, z, 7., 5) + .0009 * nz(u, v, z, 19., 6))
def ctop(u, v): return .0026 * nz(u, v, 0, 2.4, 4)

def stove(C):
    S = Piv('kt_stove', SC, STH, C)
    # 灶身：脚下往里收一截（放脚），束腰上一道线脚，顶上压台沿
    prof = [(0, .088), (.03, .086), (.085, .083), (.104, .074), (.116, .050), (.124, .036), (.134, .030), (.150, .030)] + [(z, .028 - .004 * math.sin((z - .15) / .52 * PI)) for z in (.19, .23, .27, .305, NZ0, .362, .394, .426, .458, .490, .522, .552, NZ1, .605, .635, .660)] + [(.680, .026), (.700, .022), (.722, .016), (.741, .014)]
    rings = []; uvs = []
    for z, d in prof:
        o = st_out(d); n = len(o); r = []; q = []; s = 0.; per = sum(math.dist(o[i], o[(i + 1) % n]) for i in range(n)); ref = 4.757
        for i, (u, v) in enumerate(o):
            a = o[i - 1]; b = o[(i + 1) % n]; t = Vector((b[0] - a[0], b[1] - a[1])).normalized(); w = bumpy(u, v, z, 1.) * (.5 if z < .12 else 1); r.append((u + t.y * w, v - t.x * w, z))
        for i in range(n + 1): q.append(((s * ref / per - S0_) / SL_, z / .72)); s += math.dist(o[i % n], o[(i + 1) % n])
        rings.append(r); uvs.append(q)
    zi = [k for k, (z, _) in enumerate(prof)]; k0 = next(k for k, (z, _) in enumerate(prof) if abs(z - NZ0) < 1e-6); k1 = next(k for k, (z, _) in enumerate(prof) if abs(z - NZ1) < 1e-6); us = [q[0] * SL_ + S0_ for q in uvs[k0]]; i0 = min(range(len(us) - 1), key=lambda i: abs(us[i] - NS0)); i1 = min(range(len(us) - 1), key=lambda i: abs(us[i] - NS1)); n = len(rings[0])
    V = [p for r in rings for p in r]; F = []; UV = []
    for a in range(len(rings) - 1):
        for j in range(n):
            if k0 <= a < k1 and i0 <= j < i1: continue
            b_ = (j + 1) % n; F.append((a * n + j, a * n + b_, (a + 1) * n + b_, (a + 1) * n + j)); UV += [uvs[a][j], uvs[a][j + 1], uvs[a + 1][j + 1], uvs[a + 1][j]]
    S(mesh_obj('kt_st_body', V, F, m_body(), C, True, UV)); lp = [rings[k0][j] for j in range(i0, i1 + 1)] + [rings[k][i1] for k in range(k0 + 1, k1)] + [rings[k1][j] for j in range(i1, i0 - 1, -1)] + [rings[k][i0] for k in range(k1 - 1, k0, -1)]; cx = sum(p[0] for p in lp) / len(lp); cz = sum(p[2] for p in lp) / len(lp)
    sh = lambda p, k, dv: (cx + (p[0] - cx) * k + .004 * nz(p[0] * 9, p[2] * 9, dv * 7), p[1] + dv, cz + (p[2] - cz) * k + .004 * nz(p[0] * 9, p[2] * 9, dv * 7 + 3)); S(loft('kt_st_nichew', [lp, [sh(p, .985, .006) for p in lp], [sh(p, .96, .05) for p in lp], [sh(p, .93, .17) for p in lp]], m_soot2(), C, cap1=False)); lo = [sh(p, .93, .169) for p in lp]; S(mesh_obj('kt_st_nicheb', lo, [tuple(range(len(lo)))], m_soot2(), C, False)); zf = NZ0 + .006
    # 窟窿里塞着引火的旧报纸卷、几根细柴、一盒火柴
    r_ = random.Random(3); y0 = min(p[1] for p in lp); S(tube('kt_ni_np', [(cx - .035, y0 + .010, zf + .030), (cx - .028, y0 + .08, zf + .026), (cx - .020, y0 + .15, zf + .030)], .021, m_news(), C, 14))
    for q in range(6): S(tube('kt_ni_st', [(cx + .012 + .011 * (q % 3), y0 - .012 - .02 * r_.random(), zf + .010 + .016 * (q // 3)), (cx + .010 + .010 * (q % 3), y0 + .14, zf + .012 + .017 * (q // 3))], r_.uniform(.0045, .0075), m_bark() if q % 2 else m_split(), C, 7))
    S(match_box(C, (cx - .030, y0 + .040, zf + .060), .5))
    # 台沿：水泥抹的圆边，油得发黑；几处磕掉
    pr = [(.738, .030), (.7395, .008), (.7425, .0025), (.750, .000), (.758, -.0005), (.767, -.0005), (.776, .0000), (.784, .0010), (.7900, .0025), (.7955, .0065), (.7990, .0125), (.8002, .022), (.8004, .036)]; rings = []; at = []; CH = [(1.13, .034, .013), (1.58, .024, .010), (1.985, .046, .019), (2.31, .030, .013), (2.50, .022, .011), (1.36, .016, .008), (2.115, .015, .008), (2.86, .030, .014)]
    ref = st_out(0., .011); us = [0.]; [us.append(us[-1] + math.dist(ref[k], ref[(k + 1) % len(ref)])) for k in range(len(ref))]
    for z, d in pr:
        o = st_out(d, .011); L = []; n = len(o)
        for i, (u, v) in enumerate(o):
            a = o[i - 1]; b_ = o[(i + 1) % n]; t = Vector((b_[0] - a[0], b_[1] - a[1])).normalized(); c = 0.
            for (s0, r0, dp) in CH: q = math.hypot(us[i] - s0, (z - .797) * 1.15) / r0 + .30 * nz(us[i] * 40, z * 40, s0) + .16 * nz(us[i] * 110, z * 110, s0); c = max(c, ssx(1.0 - q, 0., .32) * dp)
            kd = 1. if d < .015 else (.40 if d < .03 else 0.)
            L.append((u - t.y * c * kd + .004 * nz(u, v, z, 3., 8) + .0012 * nz(u, v, z, 24., 8), v + t.x * c * kd + .004 * nz(u, v, z, 3., 9) + .0012 * nz(u, v, z, 24., 9), z + ctop(u, v) - c * kd * (.70 if z > .77 else .1))); at.append(min(1., c / .008) * (1. if d < .03 else .55))
        rings.append(L)
    vs = [0.]; [vs.append(vs[-1] + math.dist(rings[k][0], rings[k + 1][0])) for k in range(len(rings) - 1)]
    ob = S(loft('kt_st_edge', rings, m_edge(1), C, [[(u, v) for u in us] for v in vs])); a_ = ob.data.attributes.new('chip', 'FLOAT', 'POINT'); a_.data.foreach_set('value', np.asarray(at, 'f'))
    # 台面：白瓷砖
    V, F = fill2d(st_out(.034), [circ(*w[:2], w[2] - .012) for w in WOK] + [circ(POT[0], POT[1], POT[2] - .006, 32)], CT, .05, ctop)
    UV = [((V[i][0] + HX) / (2 * HX), (V[i][1] + HY) / (2 * HY)) for f in F for i in f]; S(mesh_obj('kt_st_top', V, F, m_tiles(), C, True, UV))
    # 锅圈：水泥抹起来的一圈，高低不匀；锅沿坐在上面
    for i, (u, v, r) in enumerate(WOK):
        S(lathe(f'kt_st_collar{i}', [(r + .034, -.003), (r + .031, .006), (r + .025, .013), (r + .014, .0175), (r + .002, .018), (r - .010, .014), (r - .018, .002), (r - .02, -.05)], 96, m_edge(), C, loc=(u, v, CT), wobble=.030, seed=i * 3 + 1))
        R = (r * r + .18 ** 2) / (2 * .18); a0 = math.asin(r / R); pf = [(R * math.sin(a), -(R * math.cos(a) - R * math.cos(a0)) + .017) for a in np.linspace(0, a0, 26)]
        S(lathe(f'kt_wok{i}', pf + [(r + .003, .0195)], 96, m_wok(), C, loc=(u, v, CT))); S(lathe(f'kt_wokrim{i}', [(r - .006, .0135), (r + .001, .0190), (r + .006, .0215), (r + .0085, .0200), (r + .008, .0165), (r + .002, .0130)], 96, m_wokrim(), C, loc=(u, v, CT)))
    u, v, r = WOK[0]; S(lathe('kt_wokwater', [(0, 0), (.222, 0)], 64, m_water(), C, loc=(u, v, CT - .092)))
    # 汤罐：铝盖
    u, v, r = POT; S(lathe('kt_tg_ring', [(r + .016, -.002), (r + .013, .004), (r + .006, .007), (r - .004, .006), (r - .008, -.02)], 48, m_edge(), C, loc=(u, v, CT), wobble=.03, seed=6)); P = S.sub('kt_tg', (u + .002, v - .001, CT + .006), .7); P.e.rotation_euler = (.022, -.015, .7)
    P(lathe('kt_tangguan', [(r + .001, -.004), (r + .008, .001), (r + .008, .005), (r - .001, .007), (r * .82, .014), (r * .45, .023), (r * .18, .026), (.0, .0265)], 56, m_alu2(), C)); P(lathe('kt_tg_kn', [(.007, .025), (.0065, .034), (.013, .040), (.0155, .046), (.012, .052), (0, .054)], 24, m_black(), C))
    hood(S, C); lid(S, C); steamer(S, C); on_stove(S, C); on_hood(S, C); return S
@memo
def m_soot2(): return kplain('kt_soot2', (.105, .088, .070), .94, 0., .55, 9., .0025, 45., ao=.8, grime=.9, gcol=(.30, .24, .18), spec=.2)
@memo
def m_water(): t = KNT('kt_water'); t.set(Base_Color=(.045, .040, .032, 1), Roughness=.03, IOR=1.33); return t.mat

S1 = (-.72, -.24, 1.17, 1.37, .112)                        # 壁龛搁板：u0 u1 z0 z1 深
def arch(u, w, z0, z1, n=14, k=1.): r = w; zc = z1 - w * k; return [(u - w, z0), (u + w, z0), (u + w, zc)] + [(u + w * math.cos(a), zc + w * k * math.sin(a)) for a in np.linspace(0, PI, n)[1:-1]] + [(u - w, zc)]
def rnd4(u0, u1, z0, z1, r=.012, n=4):
    P = []
    for cx, cy, a0 in ((u1 - r, z0 + r, -90), (u1 - r, z1 - r, 0), (u0 + r, z1 - r, 90), (u0 + r, z0 + r, 180)): P += [(cx + r * math.cos(math.radians(a0 + 90 * k / n)), cy + r * math.sin(math.radians(a0 + 90 * k / n))) for k in range(n + 1)]
    return P
def dens(P, st=.035):
    Q = []
    for a, b in zip(P, P[1:] + P[:1]): L = math.dist(a, b); k = max(1, int(round(L / st))); Q += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(k)]
    return Q
ZA, ZB = 1.755, 1.245                                      # 灶山左高右低的两个顶
def hood(S, C):
    """灶山：台面后沿立起来的一堵墙，左边高、右边低，中间弧线过渡；里头挖了搁板、灶神龛、灶门洞；左上收成烟囱"""
    b = m_hood(); lm = m_lime(); ed = m_edge()
    top = [(.80, ZB), (.115, ZB)] + [(.115 - .135 * math.sin(a), ZB + .135 * (1 - math.cos(a))) for a in np.linspace(0, PI / 2, 9)[1:]] + [(-.02, ZA), (-.80, ZA)]; out = dens([(-.80, .782), (.80, .782)] + top, .04)
    holes = [dens(rnd4(*S1[:4]), .04), dens(arch(-.48, .118, 1.44, 1.662, 14, .55), .03), dens(arch(.012, .072, .787, .985, 14), .03)]; dep = [S1[4], .10, .125]
    front = inset(out, .010); hb = [inset(h, -.010) for h in holes]; P3 = lambda p, v: (p[0], v + bumpy(p[0], HB, p[1], .9), p[1]); uv = lambda p: ((p[0] + .80) / 1.60, (p[1] - .78) / 1.04)
    V, F = fill2d(front, hb, 0, .045); S(mesh_obj('kt_hood_f', [P3(p, HB) for p in V], F, b, C, True, [uv(V[i]) for f in F for i in f]))
    # 外沿倒圆 + 厚度 + 背面
    rg = [[P3(p, HB) for p in front], [P3(p, HB + .003) for p in inset(out, .004)], [P3(p, HB + .010) for p in out], [P3(p, HB + HT * .5) for p in out], [P3(p, HB + HT) for p in out]]; S(loft('kt_hood_side', rg, lm, C)); V, F = fill2d(out, [], 0, .12); S(mesh_obj('kt_hood_back', [(p[0], HB + HT, p[1]) for p in V], [f[::-1] for f in F], lm, C, True))
    # 三个洞：圆口往里
    for i, (h, d) in enumerate(zip(holes, dep)):
        q = [inset(h, -.010), inset(h, -.003), h, h, inset(h, .004)]; vv = [HB, HB + .003, HB + .012, HB + d * .55, HB + d]; m = m_soot() if i == 2 else m_niche(); rg = [[P3(p, v) for p in a][::-1] for a, v in zip(q, vv)]; S(loft(f'kt_hood_n{i}', rg, m, C)); V, F = fill2d(inset(h, .004), [], 0, .05); S(mesh_obj(f'kt_hood_nb{i}', [(p[0], HB + d + .003 * nz(p[0], p[1], 0, 8.), p[1]) for p in V], F, m, C, True, [(p[0], p[1]) for f in F for p in [V[k] for k in f]]))
    # 压顶：两道薄檐，角上微微翘
    def cap(nm, u0, u1, z, lift, ov=.045, th=.026):
        rg = []; n = 34
        for i in range(n + 1):
            u = u0 + (u1 - u0) * i / n; t = 2 * i / n - 1; zz = z + lift * abs(t) ** 5 + .003 * nz(u, 1, 0, 5.); w = .003 * nz(u, 2, 0, 7.); rg.append([(u, HB - ov + w, zz + .006), (u, HB - ov - .006 + w, zz + .014), (u, HB - ov + .002 + w, zz + th - .002), (u, HB - ov * .4, zz + th + .004), (u, HB + HT + ov * .3, zz + th + .004), (u, HB + HT + ov * .4, zz + .004), (u, HB + HT * .5, zz - .004), (u, HB - ov * .5, zz)])
        S(loft(nm, rg, m_cap(), C, cap0=True, cap1=True))
    cap('kt_hood_capA', -.826, .006, ZA, .012, .026, .015); cap('kt_hood_capB', .10, .832, ZB, .010, .026, .018)
    S(board('kt_shrine_sill', (.28, .040, .013), (-.48, HB - .010, 1.4335), (0, 0, .01), m_cap(), C, bev=.005, cuts=4, wobble=.003, seed=2)); S(board('kt_s1_sill', (.505, .036, .015), (-.48, HB - .008, 1.1625), (0, .004, 0), m_cap(), C, bev=.006, cuts=6, wobble=.003, seed=5))
    # 烟柜往上收成烟囱，穿到望板；顶随屋面斜切
    cu, cv = -.435, .455; lv = [(ZA + .02, .345, .125, -.42, .43), (ZA + .05, .345, .130, -.42, .43), (ZA + .13, .315, .135, -.425, .44), (2.10, .205, .142, cu, cv), (2.17, .180, .143, cu, cv), (2.22, .172, .143, cu, cv)] + [(z, .170, .142, cu, cv) for z in (2.5, 2.9, 3.4, 3.9, 4.24)]; rings = []
    for z, hx, hy, x0, y0 in lv:
        ring = []
        for p in rrect(hx, hy, (.018,) * 4, 3, .045 if hx > .3 else .05): pass
        N = 56
        for k in range(N):
            t = k / N * 4; s = int(t); f = t - s; c4 = [(-1, 1), (-1, -1), (1, -1), (1, 1)]; a = c4[s]; q = c4[(s + 1) % 4]; f = min(max(f, .02), .98); x = (a[0] + (q[0] - a[0]) * f) * hx; y = (a[1] + (q[1] - a[1]) * f) * hy; w = st2w(x0 + x, y0 + y); zz = min(z, 4.55 - .4595 * abs(w.y - 3.3) - .088 - Z0); ring.append((x0 + x + .006 * nz(x, z, y, 3., 2), y0 + y + .006 * nz(x, z, y, 3., 7), zz))
        rings.append(ring)
    ob = S(loft('kt_chimney', rings, m_smoke(), C, cap0=True)); bevel(ob, .012, 3, angle=50)
@memo
def m_niche(): return kplain('kt_niche', (.36, .325, .265), .92, 0., .35, 9., .0012, 30., dust=.2, ao=.9, grime=.95, gcol=(.30, .23, .16), spec=.25)

def lid(S, C):
    """右边那口锅盖着杉木锅盖：六七块板拼的圆盖，桥形把手，边上受潮发黑磨毛"""
    u, v, r = WOK[1]; R = r + .020; P = S.sub('kt_lid', (u + .006, v - .004, CT + .0225), 0.); P.e.rotation_euler = (.012, -.010, math.radians(-19)); rnd = random.Random(4); x = -R; i = 0
    while x < R - .004:
        x1 = min(R, x + rnd.uniform(.080, .125)); x1 = R if R - x1 < .035 else x1; a0, a1 = x + rnd.uniform(.0006, .0016), x1 - rnd.uniform(.0004, .0012); n = 16; o = []
        for sg in (1, -1):
            pts = []
            for k in range(n + 1): a = a0 + (a1 - a0) * (.5 - .5 * math.cos(PI * k / n)); y = math.sqrt(max(0., R * R - a * a)); y = max(y, .012); pts.append((a, sg * (y + .0022 * nz(a, sg, i, 60.) + .0012 * nz(a, sg, i, 190.))))
            o += pts if sg > 0 else pts[::-1]
        ob = P(slab(f'kt_lid_b{i}', o[::-1], .021, m_lidw(), C, bev=.0045, seg=3, z=rnd.uniform(-.0008, .0010), grain=1)); ob.rotation_euler.y = rnd.uniform(-.006, .006); i += 1; x = x1
    # 把手：一根横木，当中拱起一座桥，手摸得发亮
    w = m_lidh(); L = .245; G = P.sub('kt_lid_h', (.004, .006, .0207), .035); sec = [(-1, .25), (-.80, .02), (.80, .02), (1, .25), (1, .66), (.62, 1.), (-.62, 1.), (-1, .66)]; rg = []
    for t in np.linspace(-1, 1, 41): e = min(1., (1.0 - abs(t)) / .035 + .55); wd = .0185 * (1 - .28 * abs(t) ** 2.4) * e + .0012 * nz(t * 5, 1, 0); hh = (.0175 - .0065 * abs(t) ** 1.6) * (.75 + .25 * e) + .0008 * nz(t * 7, 2, 0); rg.append([(a * wd, t * L, b_ * hh) for a, b_ in sec])
    G(loft('kt_lid_hb', rg, w, C, cap0=True, cap1=True)); rg = []; N = 28
    for i in range(N + 1):
        s_ = i / N; x = -.082 + .164 * s_; z = .012 + .043 * math.sin(PI * s_) ** .62; e = .004; f = lambda q: Vector((0, -.082 + .164 * q, .012 + .043 * max(0, math.sin(PI * min(1, max(0, q)))) ** .62)); T = (f(min(1, s_ + .02)) - f(max(0, s_ - .02))).normalized(); Nn = Vector((0, -T.z, T.y)); th = .0095 + .0025 * abs(2 * s_ - 1) ** 2; wd = .0165 + .0015 * abs(2 * s_ - 1) ** 3
        rg.append([tuple(Vector((a * wd, 0, 0)) + f(s_) + Nn * ((b_ - .5) * 2 * th)) for a, b_ in sec])
    G(loft('kt_lid_ha', rg, w, C, cap0=True, cap1=True))

def steamer(S, C):
    """左边那口锅敞着，架两层竹蒸笼，盖子没盖正"""
    u, v, r = WOK[0]; P = S.sub('kt_steamer', (u + .004, v - .003, CT - .066), .4); P.e.rotation_euler = (.010, .014, .4); R = .218; z = 0.; bw = m_stmwall()
    for k in range(2):
        q = P.sub(f'kt_stm{k}p', (.002 * k, -.003 * k, z), k * 1.9)
        q(lathe(f'kt_stm{k}', [(R - .008, .002), (R, 0), (R + .0015, .004), (R + .0015, .080), (R - .002, .0835), (R - .008, .082), (R - .0095, .076), (R - .0095, .006), (R - .008, .002)], 96, bw, C, wobble=.004, seed=k + 2))
        for h, hh in ((.011, .011), (.070, .012)): q(lathe(f'kt_stm{k}h', [(R + .0010, h - hh), (R + .0050, h - hh + .0015), (R + .0056, h), (R + .0050, h + hh - .0015), (R + .0010, h + hh)], 96, bw, C, wobble=.004, seed=k + 5))
        # 接头：叠一段竹片，藤条缝三针
        for h in (.011, .070): 
            for a in (-1.30, -1.245, -1.19): q(tube(f'kt_stm_st', [((R + .003) * math.cos(a), (R + .003) * math.sin(a), h - .013), ((R + .0085) * math.cos(a + .008), (R + .0085) * math.sin(a + .008), h), ((R + .003) * math.cos(a + .016), (R + .003) * math.sin(a + .016), h + .013)], .0013, m_bambl(), C, 5))
        q(lathe(f'kt_stm{k}b', [(0, .012), (R - .010, .012)], 48, m_twill(), C)); z += .0845
    L = P.sub('kt_stm_lp', (.006, .004, z + .001), 2.2); L.e.rotation_euler = (.016, -.012, 2.2)
    L(lathe('kt_stm_lidr', [(R - .010, -.012), (R - .003, -.010), (R + .0065, .000), (R + .0070, .022), (R + .0030, .0265), (R - .010, .024), (R - .012, .010)], 96, bw, C, wobble=.004, seed=11)); L(lathe('kt_stm_lid', [(R - .008, .0215), (R * .93, .0255), (R * .75, .034), (R * .5, .0415), (R * .25, .0455), (0, .047)], 72, m_twill(), C, wobble=.006, seed=3))
    for s in (-1, 1): L(tube('kt_stm_hd', [(s * .006 - .045, 0, .040), (s * .006 - .040, 0, .062), (s * .003, .001 * s, .072), (s * .006 + .040, 0, .062), (s * .006 + .045, 0, .040)], .0038, m_bamb(), C, 8))
@memo
def m_twill(): return kweave('kt_twill', 'weave_twill', (.150, .150), (.98, .88, .73), True, grime=.70)
@memo
def m_stmwall():
    """蒸笼圈：宽竹片，横丝，用久了发褐、有水印"""
    t = KNT('kt_stmwall'); p = t.coord('Object'); uv = t.coord('UV'); g = t.noise(t.map(uv, (3., 90., 1.)), 1., 5., .6); n = t.noise(p, 9., 7., .62); col = t.ramp(g, (.3, (.170, .100, .046)), (.55, (.300, .192, .094)), (.75, (.390, .265, .140))); col = t.mix(t.rng(n, .42, .7, 0., .8), col, t.mix(1., col, (.42, .33, .26), 'MULTIPLY')); col = t.mix(1., col, rgbk(t, t.rng(t.objrand(), 0, 1, .68, 1.12)), 'MULTIPLY'); st = t.noise(t.map(uv, (9., 1.2, 1.)), 1., 5., .6); col = t.mix(t.rng(st, .50, .70, 0., .7), col, t.mix(1., col, (.38, .30, .23), 'MULTIPLY')); u = t.math('FRACT', t.math('ADD', t.math('MULTIPLY', t.sep(uv)[0], 3.), t.math('MULTIPLY', t.objrand(), 7.))); nd = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', u, .5)), .002, .007, 1., 0.); col = t.mix(t.math('MULTIPLY', nd, .75), col, (.055, .032, .015))
    t.set(Base_Color=mats._ao(t, col, .8, .014), Roughness=t.rng(n, .3, .7, .55, .34), Normal=t.bump(g, .0006, 1.)); return t.mat

# ---------- 瓶瓶罐罐 ----------
def bottle(P, name, prof, mat, C, loc, rot=0., lab=None, lr=None, lz=None, cap=None, capm=None, liq=None, liqm=None, tilt=(0, 0), seg=40):
    """瓶子：prof 外轮廓；lab 商标贴图名，lr 半径 lz=(下,上)；cap 盖子轮廓；liq 液面高"""
    q = P.sub(name, loc, 0.); q.e.rotation_euler = (tilt[0], tilt[1], rot); C_ = C; q(lathe(name + '_g', prof, seg, mat, C_))
    if liq: r_in = [(max(0, r - .0022), z) for r, z in prof if z <= liq]; k = next(i for i, (r, z) in enumerate(prof) if z > liq); r0, z0 = prof[k - 1]; r1, z1 = prof[k]; rr = r0 + (r1 - r0) * (liq - z0) / max(1e-6, z1 - z0); q(lathe(name + '_l', [(0, .003)] + r_in[1:] + [(rr - .0022, liq), (0, liq)], seg, liqm, C_))
    if lab: q(lathe(name + '_lb', [(lr + .0004, lz[0]), (lr + .0005, lz[1])], seg, lab, C_))
    if cap: q(lathe(name + '_c', cap, 28, capm, C_))
    return q
def screwcap(r, z, h): return [(r, z), (r + .0006, z + .001), (r + .0006, z + h - .002), (r - .0015, z + h), (0, z + h + .0004)]
SOY = [(0, 0), (.030, 0), (.0345, .004), (.035, .012), (.035, .160), (.033, .178), (.022, .206), (.0145, .228), (.0135, .262), (.0150, .264), (.0150, .270), (.013, .272)]
VIN = [(0, 0), (.027, 0), (.031, .004), (.0315, .012), (.0315, .150), (.029, .168), (.016, .196), (.0125, .214), (.0122, .238), (.0138, .240), (.0138, .246), (.012, .248)]
WINE = [(0, .004), (.012, .002), (.026, 0), (.031, .005), (.0318, .016), (.0305, .030), (.0318, .044), (.0318, .060), (.0305, .075), (.0318, .090), (.0318, .170), (.029, .190), (.018, .214), (.0135, .222), (.0135, .236)]
JAR = [(0, 0), (.034, 0), (.0385, .004), (.0395, .012), (.0395, .078), (.036, .090), (.0325, .094), (.0325, .108)]
def chops(P, C, loc, h=.135, r=.036, n=13, seed=5, mat=None):
    """筷子筒：筷子、调羹、一把小刮刀，歪着靠"""
    q = P.sub('kt_chop', loc, .3); q(lathe('kt_chop_t', [(0, .003), (r - .004, .002), (r - .001, 0), (r, .004), (r + .001, h * .5), (r, h - .003), (r - .002, h), (r - .004, h - .003), (r - .004, .01), (0, .008)], 40, mat or m_bamb(), C)); rnd = random.Random(seed)
    for i in range(n):
        a = rnd.uniform(0, 6.28); b = a + PI + rnd.uniform(-.9, .9); r0, r1 = rnd.uniform(.2, .75) * r, rnd.uniform(.55, .82) * r; L = rnd.uniform(.235, .262); p0 = Vector((r0 * math.cos(a), r0 * math.sin(a), .012)); p1 = Vector((r1 * math.cos(b), r1 * math.sin(b), h)); d = (p1 - p0).normalized(); e = p0 + d * L; m = [m_bambl(), m_bamb(), m_redlac()][rnd.choices((0, 1, 2), (5, 4, 3))[0]]
        q(tube(f'kt_cs{i}', [p0, p0 + d * L * .5, e], [.0019, .0027, .0034], m, C, 6))
    for i, (a, L) in enumerate(((.6, .20), (2.9, .19))):
        d = Vector((math.cos(a) * .16, math.sin(a) * .16, 1)).normalized(); p = Vector((math.cos(a) * r * .5, math.sin(a) * r * .5, .02)); q(tube(f'kt_spn{i}', [p, p + d * L * .6, p + d * L], [.0018, .0022, .0034], m_steel(), C, 6)); o = q(lathe(f'kt_spb{i}', [(0, -.0022), (.010, -.0015), (.017, .0012), (.0205, .004), (.0195, .0045), (.010, .0), (0, -.001)], 24, m_steel(), C)); o.location = p + d * (L + .022); o.rotation_euler = (PI / 2 + .15, 0, a + .5); o.scale = (.85, 1.25, 1)
    return q
@memo
def m_redlac(): return kplain('kt_redlac', (.085, .016, .010), .28, 0., .25, 8., coat=.2, grime=.4)
@memo
def m_steel(): return kplain('kt_steel', (.55, .55, .54), .20, 1., .15, 9., ao=.2, grime=.35, gcol=(.5, .42, .32), scratch=.35)
@memo
def m_dglass(): return kplain('kt_dglass', (.016, .0075, .004), .045, 0., .2, 6., ao=.1, dust=.12, grime=.35, gcol=(4., 3., 2.), spec=.6)
def kettle(P, C, loc, rot):
    """铝壶：敲打过的旧铝，底熏黑，电木提把，壶嘴歪一点"""
    q = P.sub('kt_kettle', loc, rot); m = m_alu(); q(lathe('kt_kt_b', [(0, 0), (.086, 0), (.094, .004), (.1045, .030), (.107, .058), (.101, .088), (.084, .113), (.062, .128), (.0555, .131), (.0555, .136), (.052, .137), (.050, .128)], 72, m, C, wobble=.010, seed=2)); q(lathe('kt_kt_l', [(.0585, .1355), (.0590, .1385), (.050, .1435), (.030, .152), (.010, .156), (0, .1565)], 48, m, C)); q(lathe('kt_kt_k', [(.006, .155), (.0055, .163), (.0115, .169), (.0135, .176), (.010, .182), (0, .184)], 24, m_black(), C))
    q(tube('kt_kt_s', [(.088, 0, .040), (.120, 0, .052), (.140, .001, .088), (.158, .002, .122), (.176, .003, .136)], [.021, .0175, .013, .0105, .0095], m, C, 14))
    q(tube('kt_kt_h', [(0, -.066, .122), (0, -.090, .150), (0, -.084, .212), (0, -.045, .243), (0, .045, .243), (0, .084, .212), (0, .090, .150), (0, .066, .122)], .0036, m, C, 8)); q(tube('kt_kt_g', [(0, -.046, .2425), (0, 0, .2435), (0, .046, .2425)], [.0085, .0105, .0085], m_black(), C, 10)); return q
def spatula(P, C, loc, rot, L=.36, kind='spat'):
    """锅铲 / 漏勺 / 汤勺：铁头木把，把上有挂绳眼。沿 +x 放，铲头在 -x 一头"""
    q = P.sub('kt_' + kind, loc, 0.); q.e.rotation_euler = rot; m = m_iron()
    if kind == 'spat':
        o = [(-.115, -.046), (-.110, -.050), (-.010, -.040), (.004, -.012), (.004, .012), (-.010, .040), (-.110, .050), (-.115, .046)]; b = q(slab('kt_sp_b', o, .0016, m, C, bev=.0004, seg=1)); 
        for vtx in b.data.vertices: x, y, z = vtx.co; vtx.co.z += .9 * y * y * 2.2 + .045 * max(0, x + .02) ** 1.2
    else:
        rr = .052 if kind == 'ladle' else .062; prof = [(rr * math.sin(a), -rr * .62 * math.cos(a)) for a in np.linspace(0, 1.45, 12)]; b = q(lathe('kt_ld_b', prof + [(rr + .001, -rr * .62 * math.cos(1.45) + .001)] + [(x * .965, z + .0016) for x, z in prof[::-1]], 40, m, C)); b.location = (-.062, 0, .012)
    q(tube('kt_sp_s', [(-.012, 0, .003), (.03, 0, .010), (.10, 0, .022), (L * .52, 0, .030)], [.0058, .0050, .0046, .0050], m, C, 8)); q(tube('kt_sp_h', [(L * .47, 0, .029), (L * .56, 0, .031), (L * .80, 0, .034), (L, 0, .036)], [.0080, .0100, .0112, .0092], m_lidh(), C, 10)); return q

# ---------- 碗盏里的菜 ----------
FOOD = dict(pea=((.120, .200, .032), .34), veg=((.050, .078, .018), .42), chili=((.27, .018, .007), .24), chilig=((.075, .150, .020), .28), tofu=((.58, .53, .41), .45), braise=((.120, .046, .018), .18), slice=((.170, .045, .025), .25), scal=((.150, .270, .045), .35), ginger=((.46, .34, .13), .45), radish=((.56, .53, .38), .3), bean2=((.20, .075, .018), .3), egg=((.40, .215, .115), .42), eggw=((.60, .52, .42), .42))
def m_food(k): return kplain('kt_fd_' + k, FOOD[k][0], FOOD[k][1], 0., .45, 60., .0008, 220., ao=.45, var=.30, spec=.5, coat=.12)
m_food = memo(m_food)
def fproto(C, kind, i):
    r = random.Random(i * 7 + 1); m = m_food({'pea': 'pea', 'veg': 'veg', 'chili': 'chili', 'chilig': 'chilig', 'tofu': 'tofu', 'braise': 'braise', 'slice': 'slice', 'scal': 'scal', 'ginger': 'ginger', 'radish': 'radish', 'bean2': 'bean2'}[kind]); nm = f'kt_fp_{kind}{i}'
    if kind in ('pea', 'bean2'): return blob(C, nm, (.0052, .0042, .0040), m, (0, 0, 0), (0, 0, 0), i, .12, 10)
    if kind == 'tofu': return box(nm, (r.uniform(.013, .017), r.uniform(.013, .016), r.uniform(.011, .014)), mat=m, c=C, bev=.0018)
    if kind == 'braise': return blob(C, nm, (r.uniform(.013, .018), r.uniform(.010, .013), r.uniform(.008, .011)), m, (0, 0, 0), (0, 0, 0), i, .35, 14)
    if kind == 'slice': o = lathe(nm, [(0, 0), (.0125, 0), (.0132, .0008), (.0132, .0022), (.0125, .0030), (0, .0030)], 18, m_saus(), C); o.data.transform(Matrix.Diagonal((1.35, 1., 1., 1.))); return o
    if kind == 'scal': return tube(nm, [(0, 0, 0), (.004, 0, .0006)], .0032, m, C, 8)
    L = dict(veg=.016, chili=.017, chilig=.017, ginger=.020, radish=.030)[kind] * r.uniform(.8, 1.2); w = dict(veg=.0045, chili=.0050, chilig=.0050, ginger=.0026, radish=.0030)[kind]; return grid(nm, L, w, 5, 1, m, C, lambda a, b, L=L, w=w, i=i: ((a - .5) * L, (b - .5) * w * (1 - .5 * abs(a - .5)), .0030 * math.sin(a * 3.1 + i) + .0012 * (b - .5)))
_fp = {}
def heap(P, C, name, loc, R, base, dome, kinds, n, seed=1, fill=None, bw=None):
    """碗里一堆菜：底下一个深色小丘垫着，上面撒实例"""
    r = random.Random(seed); Rf = R
    if bw: rin = lambda z: float(np.interp(z / bw[1], (.0, .16, .40, .80, 1.), (.30, .33, .68, .92, .947))) * bw[0]; Rf = rin(base - .004) - .0008; R = rin(base) - .0085
    P(lathe(name + '_f', [(0, dome * .85), (Rf * .5, dome * .60), (Rf * .85, dome * .15), (Rf, -.004)], 28, m_food(fill or kinds[0]), C, wobble=0. if bw else .10, seed=seed)).location = (loc[0], loc[1], loc[2] + base)
    src = [fproto(C, k, i + seed * 10) for k in kinds for i in range(3)]; pts = []; rots = []
    for _ in range(n): a = r.uniform(0, 6.28); q = math.sqrt(r.random()) * .97; z = base + dome * (1 - q ** 2) * .92 + r.uniform(.0, .004); pts.append((loc[0] + q * R * math.cos(a), loc[1] + q * R * math.sin(a), loc[2] + z)); rots.append((r.uniform(-.7, .7) + .5 * q * math.sin(a), r.uniform(-.7, .7) - .5 * q * math.cos(a), r.uniform(0, 6.28)))
    ob = scatter(name + '_h', src, pts, C, rots, [r.uniform(.8, 1.2) for _ in pts], seed)
    for o in src: o.location = (0, 0, 0)
    P(ob); return ob
@memo
def m_qing(): return label('qinghua', 'qinghua', .10, True, .5)
@memo
def m_decal(): return label('decal', 'decal', .16, True, .5)
def cbowl(P, C, name, loc, r=.060, h=.054, pat=None, rot=(0, 0, 0), seed=0, tilt=None):
    """一只碗：pat None 白碗蓝边 / 'q' 青花边"""
    bowl(P, C, name, loc, r, h, 1, seed=seed, rim=pat != 'q', rot=tilt or (0, 0, 0))
    if pat == 'q': pr = [(.0265, .006), (r * .72, h * .40), (r * .95, h * .82), (r, h)]; f = lambda t: (float(np.interp(t, [q[1] for q in pr], [q[0] for q in pr])) + .0005, t); e = P(lathe(name + '_q', [f(h * k) for k in np.linspace(.46, .93, 8)], 48, m_qing(), C)); place(e, loc, (*(tilt or (0, 0)), seed * 1.3)[:3] if tilt else (0, 0, seed * 1.3))
def tongs(P, C, a, b, name='kt_tgs'):
    """火钳：两根铁条，头上弯，另一头两个圈"""
    a, b = Vector(a), Vector(b); m = m_iron(); d = (b - a).normalized(); sd = d.cross(Vector((0, 0, 1))).normalized(); L = (b - a).length
    for s in (-1, 1): P(tube(f'{name}{s}', [a + sd * .006 * s, a + d * L * .3 + sd * .013 * s, a + d * L * .74 + sd * .003 * s, a + d * L * .86 + sd * .020 * s, b + sd * .030 * s], [.0030, .0038, .0042, .0044, .0044], m, C, 8)); ce = b + sd * .030 * s + d * .022; P(tube(f'{name}r{s}', [ce + d * .024 * math.cos(q) + sd * .019 * math.sin(q) for q in np.linspace(0, 2 * PI, 17)[:-1]], .0042, m, C, 7, cyclic=True))
    P(lathe(name + 'p', [(0, 0), (.0055, .001), (.0055, .004), (0, .005)], 14, m, C)).location = a + d * L * .74 + Vector((0, 0, .003))

def on_stove(S, C):
    """台面上：早饭收拾到一半、中午的菜已经备上。碗碟往中间和右前角挤，互相挡；抹布团在锅盖上，火钳横压着；调料挤在左后角蒸笼背后"""
    bottle(S, 'kt_soy', SOY, m_dglass(), C, (-.742, .262, CT), 2.45, label('soy', 'soy'), .035, (.030, .140), screwcap(.0165, .262, .022), m_plas('redcap', (.42, .03, .022), .35), tilt=(.006, -.004)); bottle(S, 'kt_vin', VIN, m_clear(), C, (-.672, .270, CT), 1.8, label('vin', 'vinegar'), .0315, (.036, .128), screwcap(.0150, .238, .020), m_plas('ycap', (.50, .36, .06), .4), .088, m_dglass(), (-.004, .01)); bottle(S, 'kt_wine', WINE, m_clear(), C, (-.776, .180, CT), 1.1, label('wine', 'wine'), .0320, (.088, .172), screwcap(.0150, .232, .016), m_plas('redcap', (.42, .03, .022), .35), .142, m_liq('wine', (.62, .22, .05)), (.008, .006))
    oiljug(S, C, (-.560, .258, CT), .12)
    q = S.sub('kt_lard', (.168, .262, CT), .4); q(lathe('kt_lard_b', [(0, 0), (.040, 0), (.046, .006), (.058, .038), (.058, .066), (.047, .088), (.045, .094), (.050, .099), (.049, .104), (.044, .102), (.042, .09)], 48, m_jar(), C, wobble=.01)); q(lathe('kt_lard_l', [(.052, .103), (.053, .107), (.046, .111), (.018, .115), (.0135, .1155), (.0135, .1225), (.011, .126), (0, .1265)], 40, m_porc(), C)).rotation_euler = (.03, .05, 0)
    q = S.sub('kt_salt', (.262, .290, CT), 0.); q(lathe('kt_salt_g', JAR, 40, m_clear(), C)); q(lathe('kt_salt_s', [(0, .003), (.036, .003), (.0372, .010), (.0372, .046), (.030, .056), (.012, .048), (0, .050)], 32, m_salt(), C, wobble=.05, seed=3)); q(lathe('kt_salt_c', screwcap(.0350, .092, .017), 36, m_plas('bluecap', (.05, .12, .30), .4), C)).rotation_euler = (.05, .02, 0)
    P = S.sub('kt_saltp', (.352, .300, CT + .050), 0.); P.e.rotation_euler = (-1.0, .30, -.35); P(pouch('kt_saltbag', 'salt', .088, .125, .024, C, 4)); P = S.sub('kt_msgp', (-.470, .300, CT + .056), 0.); P.e.rotation_euler = (-.20, .16, .12); P(pouch('kt_msg', 'msg', .080, .112, .016, C))
    # 搪瓷大茶缸（牡丹花），里头插着铜勺
    q = S.sub('kt_bmug', (.478, .262, CT), 2.0); q(lathe('kt_bmug_b', [(0, .002), (.050, .001), (.054, .004), (.056, .012), (.0565, .108), (.0580, .112), (.0572, .114), (.0545, .111), (.0540, .012), (0, .006)], 56, m_enam(), C)); q(lathe('kt_bmug_r', [(.0570, .1085), (.0588, .1115), (.0580, .1150), (.0547, .1125)], 56, m_blue(), C)); q(tube('kt_bmug_h', [(.055, 0, .092), (.080, 0, .095), (.090, 0, .064), (.078, 0, .032), (.055, 0, .030)], .0052, m_enam(), C, 10)); wrapdecal(q, C, .0568, .016, .102, 1.75, PI + .3)
    kettle(S, C, (.722, .122, CT + .001), 2.35)
    # 中间一溜碗
    LD = CT + .0445
    cbowl(S, C, 'kt_c1', (-.098, -.352, CT + .002), .061, .055, 'q', seed=1); heap(S, C, 'kt_c1', (-.098, -.352, CT + .002), .053, .034, .020, ['pea'], 150, 1, bw=(0.061, 0.055))
    cbowl(S, C, 'kt_c2', (.036, -.358, CT + .002), .070, .062, None, seed=2); heap(S, C, 'kt_c2', (.036, -.358, CT + .002), .061, .040, .022, ['veg', 'veg', 'chili'], 230, 2, 'veg', bw=(0.07, 0.062))
    cbowl(S, C, 'kt_c3', (.012, -.232, CT + .002), .060, .054, 'q', seed=3); heap(S, C, 'kt_c3', (.012, -.232, CT + .002), .052, .036, .014, ['tofu'], 34, 3, bw=(0.06, 0.054))
    cbowl(S, C, 'kt_c4', (.016, -.106, CT + .002), .058, .052, None, seed=4); heap(S, C, 'kt_c4', (.016, -.106, CT + .002), .050, .032, .016, ['ginger', 'ginger', 'scal'], 120, 4, 'ginger', bw=(0.058, 0.052))
    cbowl(S, C, 'kt_c5', (.150, -.392, CT + .002), .048, .044, None, seed=5); heap(S, C, 'kt_c5', (.150, -.392, CT + .002), .041, .028, .012, ['scal'], 120, 5, bw=(0.048, 0.044))
    # 右前角三只，最近镜头
    cbowl(S, C, 'kt_c6', (.704, -.300, CT + .002), .062, .056, None, seed=6); S(lathe('kt_c6e', [(0, 0), (.0525, .0004), (.0530, .0012)], 40, m_egg(), C)).location = (.704, -.300, CT + .040); q = S.sub('kt_stcs', (.704, -.300, CT + .061), .95); q.e.rotation_euler = (.0, .07, .95)
    for i, (dy, a) in enumerate(((-.006, .02), (.007, -.05))): q(tube(f'kt_stc{i}', [(-.090, dy - a * .1, .0005), (0, dy, .0015), (.155, dy + a * .1, .001)], [.0019, .0027, .0034], m_bamb(), C, 6))
    cbowl(S, C, 'kt_c7', (.772, -.176, CT + .002), .058, .052, 'q', seed=7); heap(S, C, 'kt_c7', (.772, -.176, CT + .002), .050, .034, .018, ['chili', 'chilig', 'chili'], 110, 7, 'chili', bw=(0.058, 0.052))
    plate(S, C, 'kt_c8', (.600, -.392, CT + .004), .078, seed=8); heap(S, C, 'kt_c8', (.600, -.392, CT + .004), .052, .009, .020, ['braise'], 30, 8)
    # 锅盖上：一碟香肠片、一只扣着的碗、团着的抹布、横压着的火钳
    plate(S, C, 'kt_c9', (.533, -.170, LD), .098, seed=9)
    r = random.Random(4); sp = [fproto(C, 'slice', i) for i in range(4)]; pts = []; rots = []
    for ring, (n, R) in enumerate(((13, .062), (8, .034), (3, .010))):
        for i in range(n): a = 6.283 * i / n + ring * .4; pts.append((.533 + R * math.cos(a), -.170 + R * math.sin(a), LD + .0105 + .0030 * ring + r.uniform(0, .001))); rots.append((r.uniform(-.05, .05), .26 + r.uniform(-.07, .07), a + 1.57))
    S(scatter('kt_c9h', sp, pts, C, rots, [r.uniform(.95, 1.15) for _ in pts], 9))
    cbowl(S, C, 'kt_c10', (.500, .055, LD + .056), .062, .056, 'q', seed=10, tilt=(PI, .02))
    S(npz('kt_rag', 'cl_rag', m_cloth('rag', 'towel', dirt=.9), C, (.205, -.085, LD - .001), (0, 0, .5), .95, 1, .0018, center=True)); tongs(S, C, (.300, .235, LD + .012), (.085, -.560, LD + .030))
    # 左头：倒扣一摞碗、锅刷、蒜头和姜
    bowl(S, C, 'kt_stk', (-.757, -.010, CT + .0560), .058, .052, 1, seed=11, rot=(PI, 0, 0)); bowl(S, C, 'kt_stk2', (-.756, -.008, CT + .0700), .058, .052, 1, seed=12, rot=(PI + .02, .02, 0)); bowl(S, C, 'kt_stk3', (-.757, -.011, CT + .0845), .058, .052, 1, seed=13, rot=(PI - .02, .03, 0))
    gp = [(0, -.002), (.008, -.001), (.019, .004), (.0235, .013), (.0215, .022), (.013, .031), (.006, .038), (.0035, .050)]
    for i, (u, v, a, b_) in enumerate(((-.655, .180, .2, 0.), (-.622, .205, 1.7, 1.2), (.120, .185, .1, .5), (.560, .205, .3, 2.))): o = S(lathe(f'kt_gst{i}', gp, 26, m_garlic(), C, wobble=.17, seed=i + 70)); place(o, (u, v, CT + (.004 if a < .5 else .020)), (a, .1 * i, b_))
    q = S.sub('kt_brush', (-.710, -.290, CT + .024), 0.); q.e.rotation_euler = (0, -.02, .95); rnd = random.Random(8); th = []
    for i in range(64):
        a = rnd.uniform(0, 6.28); rr = .020 * math.sqrt(rnd.random()); y, z = rr * math.cos(a), rr * math.sin(a); f = rnd.uniform(1.15, 1.75); th.append(([(-.115, y * .92, z * .92), (-.02, y, z), (.05, y * 1.12, z * 1.1), (rnd.uniform(.105, .125), y * f, max(-.022, z * f))], [.0016, .0016, .0014, .0010]))
    q(mtube('kt_br_a', th[::2], m_bamb(), C, 4)); q(mtube('kt_br_b', th[1::2], m_bambl(), C, 4))
    for x in (-.085, -.06, -.012): o = q(lathe('kt_br_t', [(.0205, -.004), (.0218, -.002), (.0218, .002), (.0205, .004)], 24, m_rust(), C)); o.rotation_euler = (0, PI / 2, 0); o.location = (x, 0, 0)
@memo
def m_egg(): return kplain('kt_eggl', (.52, .26, .022), .07, 0., .25, 30., .0004, 60., ao=.1, coat=.4)
def wrapdecal(P, C, R, z0, z1, span, a0):
    """搪瓷上的印花：贴着圆柱外皮的一片"""
    P(grid('kt_decal', 1, 1, 18, 4, m_decal(), C, lambda a, b: ((R + .0006) * math.cos(a0 + (a - .5) * span), (R + .0006) * math.sin(a0 + (a - .5) * span), z0 + (z1 - z0) * b)))
def oiljug(P, C, loc, rot):
    """五升菜籽油桶，剩小半桶，提手"""
    q = P.sub('kt_oil', loc, rot); W, D = .078, .056; pr = [(0, .80), (.004, .95), (.012, 1.), (.055, 1.), (.060, .965), (.066, 1.), (.110, 1.), (.115, .965), (.121, 1.), (.185, 1.), (.205, .93), (.232, .60), (.248, .30), (.258, .235), (.270, .235)]; mk = lambda k, z: [(a * k, b * k, z) for a, b in rrect(W, D, (.026,) * 4, 6, .02)]
    n = len(rrect(W, D, (.026,) * 4, 6, .02)); lv = .098; q(loft('kt_oil_g', [mk(k, z) for z, k in pr], m_clear(), C, cap0=True)); q(loft('kt_oil_l', [mk(min(.985, k * .985), z) for z, k in pr if z < lv] + [mk(.985, lv)], m_liq('oil', (.80, .42, .035), .04, .7), C, cap0=True, cap1=True)); q(lathe('kt_oil_c', screwcap(.0225, .262, .024), 32, m_plas('redcap', (.42, .03, .022), .35), C)); q(tube('kt_oil_h', [(-.030, 0, .262), (-.060, 0, .280), (-.082, 0, .250), (-.074, 0, .212)], .0085, m_plas('redcap', (.42, .03, .022), .35), C, 10)); lb = label('oil', 'oil', .35, spec=.4, k=.46); P3 = [(-W * .92, z, D) for z in (0,)]
    q(grid('kt_oil_lb', 1, 1, 16, 4, lb, C, lambda a, b: ((a - .5) * W * 1.90, -(D + .0008) * (1 - .0) + .010 * max(0, abs(a - .5) * 2 - .72) ** 1.3 * 2.2, .070 + .112 * b)))
@memo
def m_salt(): t = KNT('kt_saltm'); t.set(Base_Color=(.70, .69, .66, 1), Roughness=.9); return t.mat
def pouch(name, lab, w, h, t, C, seed=1):
    """软塑料小袋：两面鼓、封口压平、揉皱。竖着，正面朝 -y"""
    nx, ny = 18, 24; V = []; F = []; UV = []
    for side in (-1, 1):
        b = len(V)
        for j in range(ny + 1):
            for i in range(nx + 1): a, c_ = 2 * i / nx - 1, 2 * j / ny - 1; puff = max(0, (1 - abs(a) ** 3) * (1 - abs(c_) ** 4 if c_ < 0 else (1 - c_ ** 2) ** .8)); y = side * t * .5 * puff + .004 * nz(a * 2, c_ * 2.6, side, 1.6, seed) + .0016 * nz(a * 5, c_ * 6, side, 1.4, seed + 3); V.append((a * w / 2 * (1 - .06 * puff), y, (c_ + 1) * h / 2 - h / 2))
        for j in range(ny):
            for i in range(nx): q = [b + j * (nx + 1) + i, b + j * (nx + 1) + i + 1, b + (j + 1) * (nx + 1) + i + 1, b + (j + 1) * (nx + 1) + i]; uv = [(i / nx, j / ny), ((i + 1) / nx, j / ny), ((i + 1) / nx, (j + 1) / ny), (i / nx, (j + 1) / ny)]; F.append(tuple(q if side < 0 else q[::-1])); UV += uv if side < 0 else uv[::-1]
    return mesh_obj(name, V, F, label(lab, lab, .28, spec=.5), C, True, UV)

def on_hood(S, C):
    """灶山搁板和顶上：搁板里挤着小罐、火柴、半截蜡烛；神龛贴红纸、一只小香炉；矮的那截上放搪瓷缸、罐头瓶、筷子筒、手电"""
    z = S1[2] + .001; v = HB + .052
    q = S.sub('kt_h1', (-.668, v + .004, z), .3); q(lathe('kt_h1b', [(0, 0), (.030, 0), (.035, .005), (.041, .035), (.038, .060), (.027, .074), (.026, .082), (.030, .086), (.028, .089), (.024, .086)], 36, m_jar(), C, wobble=.01)); q(lathe('kt_h1c', [(.030, .088), (.030, .093), (.012, .098), (0, .099)], 28, m_raww(), C))
    q = S.sub('kt_h2', (-.590, v - .012, z), 1.2); q(lathe('kt_h2g', [(r * .82, h * .80) for r, h in JAR], 36, m_clear(), C)); q(lathe('kt_h2s', [(0, .002), (.0285, .003), (.0290, .034), (0, .036)], 28, m_chili(), C)); q(lathe('kt_h2c', screwcap(.0285, .074, .014), 32, m_rust(), C))
    q = S.sub('kt_h3', (-.522, v + .010, z), 0.); q(lathe('kt_h3b', [(0, 0), (.026, 0), (.028, .003), (.028, .105), (.026, .110), (.012, .118), (.011, .128), (.0125, .129), (.0125, .136), (0, .137)], 32, m_plas('white', (.60, .58, .52), .4), C)); q(lathe('kt_h3l', [(.0284, .022), (.0285, .088)], 32, label('pepper', 'pepper'), C)).rotation_euler = (0, 0, 2.6)
    for i, (u, r_, a) in enumerate(((-.448, 0., .25), (-.440, .0215, -.3))): S(match_box(C, (u, v - .010, z + .011 + r_), a))
    q = S.sub('kt_h5', (-.372, v + .006, z), .5); q(lathe('kt_h5b', [(0, .002), (.018, .001), (.024, 0), (.026, .004), (.045, .034), (.0465, .042), (.0450, .0425), (.0430, .036), (.022, .007), (0, .006)], 44, m_porc(), C)); q(lathe('kt_h5r', [(.0438, .0335), (.0462, .0385)], 44, m_blue(), C)); q.e.rotation_euler = (0, 0, .5)
    q = S.sub('kt_h6', (-.293, v + .012, z), 0.); q(tube('kt_h6c', [(0, 0, .0), (.001, .001, .045), (.0, .002, .072)], .0105, m_plas('candle', (.50, .055, .04), .55), C, 12)); q(tube('kt_h6w', [(0, .002, .070), (.002, .002, .080)], .0009, m_black(), C, 4)); q(lathe('kt_h6d', [(0, .001), (.028, .001), (.031, .005), (.029, .006), (0, .004)], 28, m_rust(), C))
    # 灶神龛
    p = S(grid('kt_zaojun', .125, .176, 10, 14, label('zaojun', 'zaojun', .8, True, .2), C, lambda a, b: (-.48 + (a - .5) * .125 + .001 * nz(a * 3, b * 3), HB + .088 - .010 * max(0, b - .82) * 5 * (a > .5) * (a - .5) * 2 + .0015 * nz(a * 4, b * 5, 3), 1.452 + b * .176))); q = S.sub('kt_xiang', (-.48, HB + .030, 1.4395), 0.); q(lathe('kt_xl', [(0, .002), (.016, 0), (.019, .003), (.029, .020), (.031, .032), (.029, .034), (.027, .030), (0, .026)], 32, m_jar(), C)); rnd = random.Random(2)
    for i in range(7): a = rnd.uniform(0, 6.28); d = rnd.uniform(0, .014); L = rnd.uniform(.03, .085); q(tube(f'kt_xj{i}', [(d * math.cos(a), d * math.sin(a), .024), (d * math.cos(a) * 1.5 + .004 * rnd.uniform(-1, 1), d * math.sin(a) * 1.4, .024 + L)], .0011, m_redlac(), C, 4))
    # 矮灶山顶上
    zt = ZB + .0265; v = HB + .062
    q = S.sub('kt_mug', (.205, v, zt), 2.2); q(lathe('kt_mug_b', [(0, .002), (.036, .001), (.040, .004), (.0415, .010), (.0420, .076), (.0435, .079), (.0428, .081), (.0400, .078), (.0395, .010), (0, .006)], 48, m_enam(), C)); q(lathe('kt_mug_r', [(.0425, .0765), (.0442, .0790), (.0436, .0818), (.0402, .0800)], 48, m_blue(), C)); q(tube('kt_mug_h', [(.041, 0, .064), (.060, 0, .066), (.068, 0, .044), (.058, 0, .022), (.041, 0, .020)], .0042, m_enam(), C, 8))
    for i, (a, L, col) in enumerate(((.4, .165, 'tb1'), (2.2, .15, 'tb2'))): d = Vector((math.cos(a) * .18, math.sin(a) * .18, 1)).normalized(); p = Vector((-math.cos(a) * .02, -math.sin(a) * .02, .01)); q(tube('kt_tb', [p, p + d * L * .6, p + d * L], [.0032, .0036, .0028], m_plas(col, (.05, .26, .30) if i else (.52, .14, .16), .35), C, 6))
    chops(S, C, (.345, v + .008, zt), .128, .036, 14, 5)
    q = S.sub('kt_pk', (.452, v - .012, zt), .8); q(lathe('kt_pk_g', JAR, 40, m_clear(), C)); q(lathe('kt_pk_s', [(0, .003), (.0365, .004), (.0372, .062), (0, .066)], 32, m_pickle(), C)); q(lathe('kt_pk_c', screwcap(.0350, .092, .016), 36, m_plas('goldcap', (.42, .28, .08), .35), C))
    q = S.sub('kt_pk2', (.545, v + .010, zt), .8); q(lathe('kt_pk2_g', [(r * .9, h * 1.25) for r, h in JAR], 40, m_clear(), C)); q(lathe('kt_pk2_s', [(0, .003), (.032, .004), (.033, .045), (0, .050)], 32, m_bean(), C, wobble=.04)); q(lathe('kt_pk2_c', screwcap(.0320, .115, .015), 36, m_plas('redcap', (.42, .03, .022), .35), C))
    q = S.sub('kt_torch', (.690, v - .004, zt + .0205), 0.); q.e.rotation_euler = (0, PI / 2, .22); q(lathe('kt_torch_b', [(0, -.090), (.017, -.089), (.0185, -.084), (.0185, .035), (.021, .042), (.0265, .060), (.0265, .076), (.0245, .078), (.022, .074), (0, .068)], 32, m_steel(), C))
@memo
def m_chili(): return kplain('kt_chilip', (.20, .030, .010), .7, 0., .6, 60., .002, 200., ao=.2)
@memo
def m_pickle(): return kplain('kt_pick', (.15, .085, .022), .35, 0., .75, 45., .003, 90., ao=.2)
@memo
def m_bean(): return kplain('kt_bean', (.34, .22, .10), .55, 0., .75, 70., .004, 120., ao=.2)
def match_box(C, loc, a): return textured_box('kt_match', (.052, .036, .0155), loc, (0, 0, a), label('match', 'match', .7), C)
def textured_box(name, size, loc, rot, mat, C, bev=.0012, faces='top'):
    """六面都贴同一张图的小盒"""
    ob = box(name, size, loc, rot, mat, C, bev=0); me = ob.data; l = me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        n = max(range(3), key=lambda i: abs(p.normal[i])); a, b = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[n]; s = -1 if (n == 0 and p.normal[0] < 0) or (n == 1 and p.normal[1] > 0) else 1
        for li in p.loop_indices: c = me.vertices[me.loops[li].vertex_index].co; l.data[li].uv = (.5 + s * c[a] / size[a], .5 + c[b] / size[b])
    if bev: bevel(ob, bev, 2)
    return ob

# ============ 菜 ============
def mtube(name, paths, mat, c, res=4):
    """一次建很多根细管（稻草、竹丝、须子），合成一个曲线物体。paths: [(点列, 半径或半径列)...]"""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 1.; cu.bevel_resolution = max(0, res // 2 - 1); cu.use_fill_caps = True; cu.resolution_u = 3
    for pts, r in paths:
        s = cu.splines.new('NURBS' if len(pts) > 2 else 'POLY'); s.points.add(len(pts) - 1)
        for i, p in enumerate(pts): s.points[i].co = (*p, 1.); s.points[i].radius = r[i] if hasattr(r, '__len__') else r
        if len(pts) > 2: s.use_endpoint_u = True; s.order_u = 3
    cu.materials.append(mat); return link(bpy.data.objects.new(name, cu), c)
def leafmesh(name, leaves, mat, c):
    """leaves: [(fn(a,b)->点, tone, na, nb)]，a∈[-1,1] 横、b∈[0,1] 纵。UV=(a,b)，tone 存面属性"""
    V = []; F = []; UV = []; tn = []
    for fn, tone, na, nb in leaves:
        b0 = len(V)
        for j in range(nb + 1):
            for i in range(na + 1): V.append(fn(2 * i / na - 1, j / nb))
        for j in range(nb):
            for i in range(na): F.append((b0 + j * (na + 1) + i, b0 + j * (na + 1) + i + 1, b0 + (j + 1) * (na + 1) + i + 1, b0 + (j + 1) * (na + 1) + i)); UV += [(i / na, j / nb), ((i + 1) / na, j / nb), ((i + 1) / na, (j + 1) / nb), (i / na, (j + 1) / nb)]; tn.append(tone)
    ob = mesh_obj(name, V, F, mat, c, True, UV); a = ob.data.attributes.new('tone', 'FLOAT', 'FACE'); a.data.foreach_set('value', np.asarray(tn, 'f')); return ob
@memo
def m_napa():
    """大白菜：中间白帮顺着细筋，往叶缘黄绿到绿，侧脉斜着上去，叶面起泡皱"""
    t = KNT('kt_napa'); uv = t.coord('UV'); s = t.sep(uv); u, v = s[0], s[1]; a = t.math('ABSOLUTE', t.math('SUBTRACT', t.math('MULTIPLY', u, 2.), 1.)); tone = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']; n = t.noise(t.coord('Object'), 24., 6., .6); fi = t.noise(t.map(uv, (70., 2.5, 1.)), 1., 3., .6)
    w = t.rng(v, .10, .92, .95, .06); rib = t.rng(t.math('ADD', t.math('DIVIDE', a, w), t.rng(n, .3, .7, -.12, .12)), .62, 1.22, 1., 0.); sv = t.math('ADD', t.math('SUBTRACT', t.math('MULTIPLY', v, 10.), t.math('MULTIPLY', a, 3.4)), t.rng(n, .3, .7, -.45, .45)); ve = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', t.math('FRACT', sv), .5)), .0, .13, 1., 0.); ve = t.math('MULTIPLY', ve, t.math('SUBTRACT', 1., rib))
    pk = t.n('ShaderNodeTexVoronoi', {'feature': 'SMOOTH_F1'}, Vector=t.map(uv, (13., 19., 1.)), Scale=1., Smoothness=.7).outputs['Distance']; g = t.mix(tone, (.42, .41, .18), (.165, .225, .062)); g = t.mix(t.rng(n, .35, .7), g, t.mix(1., g, (.70, .78, .60), 'MULTIPLY')); g = t.mix(t.math('MULTIPLY', ve, .42), g, (.42, .46, .22)); g = t.mix(t.rng(v, .86, 1., 0., .4), g, (.21, .19, .065)); r_ = t.mix(t.rng(fi, .35, .65), (.60, .60, .48), (.52, .53, .39)); col = t.mix(rib, g, t.mix(t.math('MULTIPLY', t.rng(v, .0, .22, .85, 0.), t.rng(n, .36, .62)), r_, (.15, .11, .065))); hh = t.math('ADD', t.math('MULTIPLY', pk, t.math('SUBTRACT', 1., rib)), t.math('ADD', t.math('MULTIPLY', ve, -.35), t.math('MULTIPLY', fi, .25)))
    t.set(Base_Color=mats._ao(t, col, .45, .02), Roughness=t.rng(n, .3, .7, .34, .55), Specular_IOR_Level=.4, Normal=t.bump(hh, .0034, 1.)); t.translucent(t.mix(.35, col, (.45, .52, .12)), t.math('MULTIPLY', t.math('SUBTRACT', 1., rib), .30)); return t.mat
def napa(C, name, loc, rot, seed=1, k=1.):
    """大白菜：长圆的一棵，下半截宽白帮一层包一层，上头黄绿叶子起皱外翻"""
    r = random.Random(seed); L = .33 * k; leaves = []; n = 19
    for i in range(n):
        t = i / (n - 1); az = i * 2.399 + r.uniform(-.2, .2); rb = (.032 + .030 * t) * k; rm = (.040 + .046 * t) * k * r.uniform(.95, 1.05); lz = L * (.86 + .14 * t) * (1 - .22 * max(0, t - .86) / .14 * r.random()); fl = .075 * max(0, t - .45) / .55 * k * r.uniform(.5, 1.25); wd = r.uniform(.92, 1.1) * (1.05 + .20 * t); sd = seed * 31 + i; lean = r.uniform(-.06, .06)
        def fn(a, b, az=az, rb=rb, rm=rm, lz=lz, fl=fl, wd=wd, sd=sd, t=t, lean=lean):
            body = rb + (rm - rb) * math.sin(min(1., b * 1.5) * PI / 2); clo = (rm * .62 * (1 - t) ** .7) * ssx(b, .60, 1.) ; rr = body - clo + fl * ssx(b, .58, 1.) ** 1.3; phi = wd * (.62 + .50 * ssx(b, .05, .75)); e = abs(a) ** 1.8 * ssx(b, .35, .8)
            rf = (.013 * math.sin(a * 13 + b * 9 + sd) + .012 * nz(a * 4, b * 9, 0, 1.5, sd) + .006 * nz(a * 9, b * 18, 0, 1.4, sd + 3)); rr += e * rf + ssx(b, .75, 1.) * .010 * nz(a * 5, 1, 0, 1.5, sd + 5) + .0055 * math.exp(-(a / .33) ** 2) * (1 - ssx(b, .45, .9)) + .0018 * nz(a * 6, b * 10, 0, 1.6, sd + 7); th = az + a * phi + .06 * nz(a, b * 3, 0, 1., sd + 9) + lean * b
            return (rr * math.cos(th), rr * math.sin(th), b * lz - .045 * k * abs(a) ** 2.2 * ssx(b, .5, 1.) + .014 * e * nz(a * 5, b * 6, 2, 1.6, sd) + .010 * ssx(b, .85, 1.) * math.sin(a * 9 + sd))
        leaves.append((fn, min(1., t * r.uniform(.8, 1.1)), 50, 30))
    o = leafmesh(name, leaves, m_napa(), C); place(o, loc, rot); c = lathe(name + '_st', [(0, -.005), (.014, -.0055), (.024, -.003), (.029, .005), (.026, .02)], 24, kplainm_cut(), C); parent(c, o); return o
@memo
def kplainm_cut(): return kplain('kt_cut', (.55, .50, .36), .7, 0., .4, 30., .001, 60., grime=.7)
@memo
def m_choy():
    """青菜：白绿的梗，深绿的叶"""
    t = KNT('kt_choy'); uv = t.coord('UV'); s = t.sep(uv); u, v = s[0], s[1]; a = t.math('ABSOLUTE', t.math('SUBTRACT', t.math('MULTIPLY', u, 2.), 1.)); n = t.noise(t.coord('Object'), 30., 6., .6); tone = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']
    ve = t.rng(t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}, Vector=t.map(uv, (6., 12., 1.)), Scale=1.).outputs['Distance'], 0., .09, 1., 0.); ve = t.math('MULTIPLY', ve, t.rng(v, .50, .62)); mid = t.rng(a, .04, .13, 1., 0.); fl = t.noise(t.map(uv, (40., 2., 1.)), 1., 3., .6); g = t.mix(tone, (.055, .125, .022), (.090, .170, .030)); g = t.mix(t.math('MULTIPLY', ve, .45), g, (.20, .29, .10)); g = t.mix(mid, g, (.38, .46, .24)); pet = t.mix(t.rng(fl, .3, .7), (.56, .60, .44), (.42, .50, .27)); pet = t.mix(t.math('MULTIPLY', t.rng(v, .0, .14, .75, 0.), t.rng(n, .35, .6)), pet, (.17, .125, .075)); col = t.mix(t.rng(t.math('ADD', v, t.rng(n, .3, .7, -.05, .05)), .40, .56), pet, g); col = t.mix(t.rng(n, .62, .74, 0., .4), col, (.30, .28, .07))
    t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .28, .46), Normal=t.bump(t.math('ADD', ve, t.math('ADD', t.math('MULTIPLY', n, t.rng(v, .45, .6)), t.math('MULTIPLY', fl, .4))), .0014, 1.)); t.translucent(t.mix(.5, col, (.35, .50, .06)), .18); return t.mat
@memo
def m_leaf():
    """青菜叶：画出来的叶脉贴图（tex_leaf.py），带虫洞缺边；叶面起泡，背光微透"""
    t = KNT('kt_leaf'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = mats.img(T_ + '/leaf_col.png'); x.extension = 'EXTEND'; uv = t.coord('UV'); t.l(uv, x.inputs[0]); n = t.noise(t.coord('World'), 16., 5., .6); col = t.mix(t.rng(n, .35, .7, 0., .5), x.outputs[0], t.mix(1., x.outputs[0], (.62, .66, .55), 'MULTIPLY')); tone = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']; col = t.mix(1., col, rgbk(t, t.rng(tone, 0, 1, .70, 1.12)), 'MULTIPLY'); hh = t.tex(T_ + '/leaf_h.png', uv, True, False, ext='EXTEND')
    t.set(Base_Color=mats._ao(t, col, .45, .02), Roughness=t.rng(n, .3, .7, .36, .56), Specular_IOR_Level=.4, Alpha=x.outputs['Alpha'], Normal=t.bump(hh, .0030, 1.)); v = t.sep(uv)[1]; t.translucent(t.mix(.4, col, (.30, .42, .06)), t.rng(v, .40, .55, 0., .20))
    tr = t.n('ShaderNodeBsdfTransparent').outputs[0]; mx = t.t.nodes.new('ShaderNodeMixShader'); src = [l for l in t.t.links if l.to_node == t.out][0].from_socket; t.l(x.outputs['Alpha'], mx.inputs[0]); t.l(tr, mx.inputs[1]); t.l(src, mx.inputs[2]); t.set(Alpha=1.); [t.t.links.remove(l) for l in list(t.t.links) if l.to_socket == t.bsdf.inputs['Alpha']]; t.l(mx.outputs[0], t.out.inputs['Surface']); return t.mat
def choy(C, name, loc, rot, seed=1, k=1.):
    """一棵青菜：九到十二片，梗肥、叶片圆，外层的蔫了往下耷；根上带泥和须"""
    r = random.Random(seed); n = r.randint(9, 12); V = []; F = []; UV = []; tn = []; na, nb = 14, 34
    for i in range(n):
        az = i * 2.399 + r.uniform(-.25, .25); t = i / (n - 1); L = r.uniform(.150, .235) * k * (.72 + .28 * min(1, t * 1.6)); op = .06 + .40 * t + r.uniform(-.05, .08); w = r.uniform(.034, .052) * k * (.65 + .35 * min(1, t * 1.5)); sd = seed * 17 + i; dr = r.uniform(.2, 1.) * (.25 + t ** 2 * 1.3); tw = r.uniform(-.5, .5); vr = r.choices((0, 1, 2), (6, 4, 1.2 if t > .5 else .1))[0]; b0 = len(V); fold = r.uniform(-.25, .55)
        for j in range(nb + 1):
            b = j / nb; q = min(1, max(0, (b - .36) / .64)); hw = ((.0135 + .0110 * (1 - b)) * k * (1 - ssx(b, .42, .56)) + w * (q ** .62 * max(0, 1 - q ** 5) ** .5) * 1.12) * (.40 + .60 * ssx(b, 0., .12))
            for ii in range(na + 1):
                a = 2 * ii / na - 1; y = a * hw; bl = ssx(b, .46, .66); rf = bl * ((.0075 * math.sin(a * 7.5 + b * 15 + sd) + .010 * nz(a * 3, b * 8, 0, 1.4, sd)) * abs(a) ** 1.5 + .0045 * nz(a * 5, b * 13, 0, 1.4, sd + 2)); cup = (.62 * (1 - ssx(b, .35, .6)) + (.10 + .35 * fold) * bl) * y * y / max(hw, 1e-4); rr = .011 + b * L * math.sin(op) + dr * L * .55 * max(0, b - .52) ** 2 * 2.2 - cup + rf; z = b * L * math.cos(op) - dr * L * .95 * max(0, b - .52) ** 2 + rf * .8; y2 = y * math.cos(tw * bl * b) + (.010 * nz(b * 4, sd, 0) * bl); rr += y * math.sin(tw * bl * b); V.append((rr * math.cos(az) - y2 * math.sin(az), rr * math.sin(az) + y2 * math.cos(az), z))
        for j in range(nb):
            for ii in range(na): F.append((b0 + j * (na + 1) + ii, b0 + j * (na + 1) + ii + 1, b0 + (j + 1) * (na + 1) + ii + 1, b0 + (j + 1) * (na + 1) + ii)); UV += [((vr + .004 + .992 * u_) / 3, v_) for u_, v_ in ((ii / na, j / nb), ((ii + 1) / na, j / nb), ((ii + 1) / na, (j + 1) / nb), (ii / na, (j + 1) / nb))]; tn.append(r.random() if ii == 0 and j == 0 else tn[-1])
    o = mesh_obj(name, V, F, m_leaf(), C, True, UV); at = o.data.attributes.new('tone', 'FLOAT', 'FACE'); at.data.foreach_set('value', np.asarray(tn, 'f'))
    parent(blob(C, name + '_rt', (.0135 * k, .0125 * k, .017 * k), m_mudroot(), (0, 0, .002), (0, 0, r.random() * 6), seed + 90, .45, 16), o); ps = []
    for q in range(26): a = r.uniform(0, 6.28); l_ = r.uniform(.018, .055) * k; e = Vector((math.cos(a) * r.uniform(.2, .9), math.sin(a) * r.uniform(.2, .9), -1.)).normalized() * l_; ps.append(([Vector((0, 0, -.006)), e * .5 + Vector((r.gauss(0, .004), r.gauss(0, .004), -.006)), e + Vector((r.gauss(0, .006), r.gauss(0, .006), -.004))], [.0014, .0008, .0004]))
    parent(mtube(name + '_rh', ps, m_mudroot(), C, 3), o); return place(o, loc, rot)
@memo
def m_mudroot(): return kplain('kt_mudroot', (.115, .080, .050), .95, 0., .55, 70., .0022, 120., ao=.5, grime=.8, gcol=(.55, .45, .36), spec=.2)
@memo
def m_root(): return kplain('kt_root', (.33, .29, .17), .8, 0., .5, 60., .0012, 120., ao=.4, grime=.95, gcol=(.30, .22, .13))
def ssx(x, a, b): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)
def blob(C, name, R, mat, loc, rot=(0, 0, 0), seed=1, amp=.08, seg=28, f=2.2):
    """土豆之类：带疙瘩的椭球"""
    V = []; F = []; UV = []; m = seg // 2
    for j in range(m + 1):
        for i in range(seg): a = 2 * PI * i / seg; b = PI * j / m; d = Vector((math.sin(b) * math.cos(a), math.sin(b) * math.sin(a), math.cos(b))); k = 1 + amp * nz(*d, f, seed) + amp * .35 * nz(*d, f * 3, seed + 4); V.append((d.x * R[0] * k, d.y * R[1] * k, d.z * R[2] * k))
    for j in range(m):
        for i in range(seg): q = (i + 1) % seg; F.append((j * seg + i, (j + 1) * seg + i, (j + 1) * seg + q, j * seg + q)); UV += [(i / seg, j / m), (i / seg, (j + 1) / m), ((i + 1) / seg, (j + 1) / m), ((i + 1) / seg, j / m)]
    return place(mesh_obj(name, V, F, mat, C, True, UV), loc, rot)
@memo
def m_spud(): return kplain('kt_spud', (.30, .205, .11), .72, 0., .35, 26., .0012, 70., ao=.5, grime=.9, gcol=(.45, .34, .22), var=.15)
@memo
def m_pump():
    t = KNT('kt_pump'); p = t.coord('Object'); n = t.noise(p, 5., 7., .6); n2 = t.noise(p, 45., 4., .6); at = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']; col = t.mix(t.rng(n, .35, .65), (.235, .092, .020), (.175, .098, .034)); col = t.mix(t.rng(at, .0, .55, .8, 0.), col, (.060, .056, .018)); col = t.mix(t.rng(n2, .55, .72, 0., .30), col, (.30, .23, .14)); t.set(Base_Color=mats._ao(t, col, .5, .03), Roughness=t.rng(n, .3, .7, .55, .38), Normal=t.bump(n2, .0010, 1.)); return t.mat
def pumpkin(C, name, loc, rot, R=.15, h=.115, ribs=13, seed=1):
    V = []; F = []; tn = []; m = 26; seg = ribs * 8
    for j in range(m + 1):
        b = PI * j / m
        for i in range(seg): a = 2 * PI * i / seg; g = abs(math.sin(a * ribs / 2 + .15 * nz(b, a, 0, 1., seed))); k = (.86 + .14 * g ** .55) if .02 < b < 3.12 else .9; rr = R * max(0., math.sin(b)) ** .78 * k * (1 + .06 * nz(math.cos(a), math.sin(a), 0, 1., seed)); z = h * math.cos(b) - .030 * math.exp(-(rr / .040) ** 2) * (1 if b < 1.57 else -1); V.append((rr * math.cos(a), rr * math.sin(a), z)); tn.append(g)
    for j in range(m):
        for i in range(seg): q = (i + 1) % seg; F.append((j * seg + i, (j + 1) * seg + i, (j + 1) * seg + q, j * seg + q))
    o = mesh_obj(name, V, F, m_pump(), C, True); a = o.data.attributes.new('tone', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(tn, 'f')); place(o, loc, rot); s = tube(name + '_s', [(0, 0, h - .036), (.003, 0, h - .008), (.012, .004, h + .022), (.024, .010, h + .034)], [.016, .0105, .0085, .0100], kplainm_cut(), C, 10); parent(s, o); return o
def garlic(C, name, loc, L=.42, n=17, seed=1, rot=0.):
    """一挂大蒜：枯秆编的辫子，蒜头左右错开"""
    r = random.Random(seed); P = Piv(name, loc, rot, C); st = m_straw(); paths = [([(0, 0, .06), (.004, 0, 0), (-.003, 0, -L * .5), (.002, 0, -L)], [.004, .008, .009, .004])]
    for k in range(3): paths.append(([(.011 * math.sin(i * 1.05 + k * 2.09), .008 * math.cos(i * 2.1 + k * 2.09), -L * i / 26) for i in range(27)], .0052))
    pr = [(0, -.002), (.007, -.001), (.018, .004), (.0225, .013), (.0205, .023), (.012, .033), (.0055, .042), (.004, .055)]; protos = []
    for i in range(n):
        z = -.03 - (L - .05) * i / n + r.uniform(-.008, .008); a = (0 if i % 2 else PI) + r.uniform(-.8, .8); k = r.uniform(.8, 1.12); d = Vector((math.cos(a) * .030, math.sin(a) * .022, 0)); o = lathe(f'{name}_b{i}', [(q * k, h * k) for q, h in pr], 26, m_garlic(), C, wobble=.16, seed=i + seed * 40); P(o); o.location = d + Vector((0, 0, z)); o.rotation_euler = (Vector((-d.x, -d.y, .022))).to_track_quat('Z', 'Y').to_euler(); paths.append(([d + Vector((-d.x * .4, -d.y * .4, z + .030)), Vector((d.x * .15, d.y * .15, z + .05)), Vector((0, 0, z + .085))], [.0042, .004, .003]))
    P(mtube(name + '_st', paths, st, C, 6)); return P
@memo
def m_garlic():
    t = KNT('kt_garlic'); p = t.coord('Object'); n = t.noise(t.map(p, (60., 60., 9.)), 1., 5., .6); n2 = t.noise(t.coord('World'), 24., 5., .6); col = t.mix(t.rng(n, .35, .65), (.60, .555, .47), (.45, .36, .29)); col = t.mix(t.rng(n, .60, .72, 0., .55), col, (.30, .16, .17)); col = t.mix(t.rng(n2, .45, .7, 0., .6), col, (.40, .31, .20)); t.set(Base_Color=mats._ao(t, col, .5, .02), Roughness=.55, Normal=t.bump(n, .0008, 1.)); return t.mat
@memo
def m_straw(): return kplain('kt_straw', (.40, .30, .145), .68, 0., .45, 30., .0004, 200., ao=.55, grime=.7, gcol=(.5, .4, .28), var=.2)
@memo
def m_chil(): return kplain('kt_chil', (.23, .020, .010), .24, 0., .55, 22., .0016, 60., ao=.45, grime=.55, gcol=(.42, .35, .30), var=.35, coat=.2)
def chili(C, name, loc, L=.55, n=74, seed=1):
    """一串干辣椒：几个原型，绕着绳子朝下外撇"""
    r = random.Random(seed); pro = []
    for k in range(5):
        c = r.uniform(.25, .6); l = r.uniform(.060, .085); pts = [(0, 0, 0)]; 
        for i in range(1, 8): t = i / 7; pts.append((c * l * t * t * .6, .004 * nz(t * 3, k, 0), -l * t * (1 - .10 * t)))
        R = .0062; o = tube(f'{name}_p{k}', pts, [R * .55, R, R * 1.05, R * .95, R * .85, R * .62, R * .4, R * .1], m_chil(), C, 10); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); bpy.data.objects.remove(o); me.shade_smooth(); q = bpy.data.objects.new(f'{name}_p{k}', me); link(q, C); pro.append(q)
    pts = []; rots = []; sc = []
    for i in range(n): z = -L * (i + r.random()) / n; a = i * 2.399 + r.uniform(-.4, .4); pts.append((.007 * math.cos(a), .007 * math.sin(a), z)); rots.append((0, -r.uniform(.35, 1.0), a)); sc.append(r.uniform(.8, 1.2))
    s = scatter(name, pro, pts, C, rots, sc, seed); s.location = loc; tube(name + '_r', [(loc[0], loc[1], loc[2] + .07), (loc[0] + .002, loc[1], loc[2]), (loc[0], loc[1], loc[2] - L)], .0022, m_straw(), C, 6); return s

# ============ 篮、匾 ============
@memo
def m_stake(): return kweave('kt_stake', 'weave_stake', (.25, .5), (.80, .72, .62), False, grime=.7)
def bw(name, tile, tint=(.88, .78, .66), base='weave_stake', **k): return kweave('kt_bw_' + name, base, tile, tint, **k)
def rimwrap(P, C, name, R, z, r=.0075, n=70, k=1., mat=None):
    """篮口：两圈竹片夹住，外头藤条一道道缠"""
    m = mat or m_bamb(); P(lathe(name + '_o', [(R + .001, z - .010), (R + .006, z - .009), (R + .0065, z + .006), (R + .001, z + .008)], 72, m, C, wobble=.008, seed=3)); P(lathe(name + '_i', [(R - .001, z + .008), (R - .006, z + .006), (R - .0055, z - .009), (R - .001, z - .010)], 72, m, C, wobble=.008, seed=3)); pts = [((R + r * 1.05 * math.cos(a * n)) * math.cos(a), (R + r * 1.05 * math.cos(a * n)) * math.sin(a), z - .001 + r * 1.35 * math.sin(a * n)) for a in np.linspace(0, 2 * PI, n * 8 + 1)]; P(tube(name + '_w', pts, .0013, m_bambl(), C, 4, smooth=False))
def weave(P, C, name, pf, h, seed=1, ns=30, rh=.0098):
    """篮壁真编：竖篾 ns 根，横篾一道道一上一下，宽窄深浅不一，偶尔一根翘头"""
    r = random.Random(seed * 13); rows = max(6, int(round(h * 1.12 / rh))); V = []; F = []; tn = []; m = ns * 5; sec = [(-1, 0), (-.62, .9), (.62, .9), (1, 0), (.62, -.9), (-.62, -.9)]; ks = len(sec); wob = lambda a: 1 + .014 * nz(math.cos(a) * 1.3 + seed, math.sin(a) * 1.3, 0)
    for i in range(rows):
        q = (i + .5) / rows; R_, z = pf(q); R2, z2 = pf(min(1, q + .02)); up = Vector((R2 - R_, z2 - z)).normalized(); hh = rh * .5 * r.uniform(.80, 1.10); th = .0011; tone = r.random(); b0 = len(V); ph = (i % 2) * PI
        for j in range(m):
            a = 2 * PI * j / m; off = .0036 * math.cos(ns * a / 2 + ph); dz = .0016 * nz(math.cos(a) * 2, math.sin(a) * 2, i * .7, 1., seed)
            for (sz, sr) in sec: rr = (R_ + off) * wob(a) + up.x * sz * hh + up.y * sr * th; zz = z + dz + up.y * sz * hh - up.x * sr * th; V.append((rr * math.cos(a), rr * math.sin(a), zz))
        for j in range(m):
            for k in range(ks): k2 = (k + 1) % ks; j2 = (j + 1) % m; F.append((b0 + j * ks + k, b0 + j2 * ks + k, b0 + j2 * ks + k2, b0 + j * ks + k2)); tn.append(min(1, max(0, tone + .18 * nz(j * .05, i, 3))))
    for s_ in range(ns):
        a = 2 * PI * s_ / ns + r.uniform(-.012, .012); w = r.uniform(.0040, .0055); tone = r.random(); b0 = len(V); nn = 22
        for i in range(nn + 1):
            q = i / nn; R_, z = pf(q); rr = R_ * wob(a)
            for (sa, sr) in ((-1, -.0007), (-1, .0007), (1, .0007), (1, -.0007)): aa = a + sa * w / rr; V.append(((rr + sr) * math.cos(aa), (rr + sr) * math.sin(aa), z))
        for i in range(nn):
            for k in range(4): k2 = (k + 1) % 4; F.append((b0 + i * 4 + k, b0 + i * 4 + k2, b0 + (i + 1) * 4 + k2, b0 + (i + 1) * 4 + k)); tn.append(tone)
    o = mesh_obj(name, V, F, m_mie(), C, True); at = o.data.attributes.new('tone', 'FLOAT', 'FACE'); at.data.foreach_set('value', np.asarray(tn, 'f')); return P(o)
@memo
def m_mie():
    """竹篾：每根深浅不同，凹处黑，磨过的发亮"""
    t = KNT('kt_mie'); tone = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']; W = t.coord('World'); n = t.noise(W, 11., 6., .62); n2 = t.noise(W, 130., 4., .6); col = t.ramp(tone, (.0, (.115, .066, .026)), (.45, (.225, .140, .062)), (1., (.36, .245, .118))); col = t.mix(t.rng(n, .42, .72, 0., .7), col, t.mix(1., col, (.45, .38, .31), 'MULTIPLY')); t.set(Base_Color=mats._ao(t, col, .92, .010), Roughness=t.rng(n, .3, .7, .62, .40), Normal=t.bump(n2, .0005, 1.)); return t.mat
def basket(C, name, loc, rot, R=.19, h=.15, r0=.12, mat=None, handle=.26, seed=1):
    """菜篮：圆底，柱编，拱形提梁"""
    P = Piv(name, loc, rot, C); t = np.linspace(0, 1, 12); pf = lambda q: (r0 + (R - r0) * q ** .62, .006 + h * q ** 1.15); wall = [pf(q) for q in t]; pr = [(0, .010), (r0 * .6, .008), (r0 * .92, .004)] + wall + [(R - .006, h + .004)] + [(q - .007, z + .001) for q, z in wall[::-1]] + [(r0 * .85, .012), (0, .016)]; P(lathe(name + '_b', [(0, .010), (r0 * .6, .008), (r0 * .96, .004), (r0 * 1.0, .010), (r0 * .85, .013), (0, .016)], 48, m_twill2(), C, wobble=.014, seed=seed)); weave(P, C, name + '_wv', pf, h, seed); rimwrap(P, C, name + '_r', R, h + .008, n=64)
    if handle:
        for s in (-1, 1): P(tube(f'{name}_h{s}', [(-R * .98, s * .010, h * .45), (-R * 1.02, s * .010, h), (-R * .82, s * .007, h + handle * .66), (-R * .30, s * .006, h + handle), (R * .30, s * .006, h + handle), (R * .82, s * .007, h + handle * .66), (R * 1.02, s * .010, h), (R * .98, s * .010, h * .45)], .0062, m_bamb(), C, 8))
        n = 60; P(tube(name + '_hw', [(R * .55 * (2 * i / n - 1), .0155 * math.cos(i * 1.05), h + handle * (1 - .16 * (2 * i / n - 1) ** 2) + .0085 * math.sin(i * 1.05) - .002) for i in range(n + 1)], .0014, m_bambl(), C, 4))
    return P
def bian(C, name, loc, rot, R=.28, d=.045, mat=None):
    """竹匾：浅底人字编，粗边"""
    P = Piv(name, loc, rot, C); P(lathe(name + '_b', [(0, .004), (R * .86, .002), (R * .95, .010), (R, d)] + [(R - .004, d), (R * .94, .015), (R * .85, .007), (0, .009)], 96, mat or m_twill2(), C, wobble=.010, seed=5)); rimwrap(P, C, name + '_r', R, d, .0085, 90); return P
@memo
def m_twill2(): return kweave('kt_twill2', 'weave_twill', (.19, .19), (.56, .49, .41), True, grime=.95, dust=.12)

# ============ 碗橱 ============
@memo
def m_mesh():
    """纱门：绿铁纱。远看看不出网眼，按半透明做：正看透、斜看不透，积了油灰"""
    t = KNT('kt_mesh'); n = t.noise(t.coord('World'), 7., 7., .65); n2 = t.noise(t.coord('Object'), 60., 4., .6); lw = t.n('ShaderNodeLayerWeight', Blend=.35).outputs['Facing']; col = t.mix(t.rng(n, .35, .7), (.017, .036, .028), (.050, .046, .033)); t.set(Base_Color=col, Roughness=.65); a = t.math('ADD', t.rng(n, .3, .75, .36, .62), t.math('MULTIPLY', lw, .38), True); a = t.math('ADD', a, t.rng(n2, .35, .65, -.07, .07), True); t.set(Alpha=a); return t.mat
def bowl(P, C, name, loc, r=.060, h=.056, n=1, mat=None, rim=True, rot=(0, 0, 0), seed=0):
    """一摞碗"""
    rnd = random.Random(seed + 3); pr = [(0, .004), (.0215, .004), (.0225, 0), (.0260, 0), (.0265, .006), (r * .72, h * .40), (r * .95, h * .82), (r, h), (r - .0014, h + .0008), (r - .0032, h), (r * .92, h * .80), (r * .68, h * .40), (.020, .0095), (0, .0085)]; b = None
    for i in range(n):
        q = (loc[0] + rnd.uniform(-.002, .002), loc[1] + rnd.uniform(-.002, .002), loc[2] + i * .0135); rt = (rot[0] + rnd.uniform(-.012, .012), rot[1] + rnd.uniform(-.012, .012), rnd.uniform(0, 6))
        if b is None: b = P(lathe(name, pr, 44, mat or m_porc(), C)); place(b, q, rt); e = P(lathe(name + '_e', [(r * .988, h * .93), (r + .0004, h + .0002), (r - .0010, h + .0012), (r - .0036, h * .97)], 44, m_blue(), C)) if rim else None; e and place(e, q, rt)
        else:
            P(dup(b, q, rt)); rim and P(dup(e, q, rt))
def plate(P, C, name, loc, r=.095, rot=(0, 0, 0), n=1, mat=None, seed=0):
    rnd = random.Random(seed); pr = [(0, .003), (r * .52, .003), (r * .54, 0), (r * .58, 0), (r * .60, .005), (r * .86, .013), (r, .020), (r - .001, .0215), (r * .85, .0165), (r * .58, .0080), (0, .0065)]; b = P(lathe(name, pr, 48, mat or m_porc(), C)); place(b, loc, rot); e = P(lathe(name + '_e', [(r * .90, .0163), (r * .94, .0185)], 48, m_blue(), C)); place(e, loc, rot)
    for i in range(1, n): q = (loc[0], loc[1], loc[2] + i * .007); a = (rot[0] + rnd.uniform(-.01, .01), rot[1] + rnd.uniform(-.01, .01), rnd.uniform(0, 6)); P(dup(b, q, a)); P(dup(e, q, a))
def cupboard(C):
    """老碗橱：四条腿，下面两扇板门、中间两只抽屉、上面两扇纱门。漆磨秃了，一扇纱门没关严"""
    P = Piv('kt_cup', (-5.538, 1.43, Z0), (0, .006, math.radians(90 - 1.4)), C); w = m_paint(); e = m_paint_e(); W, D, H = .90, .42, 1.70; k = [0]
    def b(n, s, l, r=(0, 0, 0), g=None, q=P, mat=None, bev=.0035, cuts=3, wob=.0016): k[0] += 1; return q(board('kt_cup_' + n, s, l, r, mat or w, C, g, bev, 2, e, cuts, wob, k[0]))
    for sx in (-1, 1):
        for sy in (-1, 1): b(f'leg{sx}{sy}', (.044, .044, H), (sx * (W / 2 - .022), sy * (D / 2 - .022), H / 2))
        b(f'side{sx}', (.012, D - .07, H - .24), (sx * (W / 2 - .024), 0, H / 2 + .06), g=2, bev=.001); 
        for z in (.15, .62, .83, H - .03): b(f'sr{sx}', (.026, D - .08, .040), (sx * (W / 2 - .020), 0, z), g=1)
    b('top', (W + .060, D + .045, .022), (0, -.004, H + .011), cuts=6, wob=.0025, bev=.006); b('topm', (W + .030, .018, .030), (0, -D / 2 - .006, H - .015), cuts=6)
    b('back', (W - .07, .010, H - .2), (0, D / 2 - .018, H / 2 + .05), g=2, bev=.001, mat=m_dimw()); b('bot', (W - .05, D - .05, .016), (0, 0, .150), bev=.001)
    for z in (.62, .83): b('shf', (W - .05, D - .05, .016), (0, .005, z), bev=.001, mat=m_dimw())
    b('shf2', (W - .06, D - .10, .016), (0, .025, 1.235), bev=.002, mat=m_dimw())
    for z, h in ((.150, .050), (.625, .034), (.825, .036), (H - .045, .046)): b('rail', (W - .088, .030, h), (0, -D / 2 + .021, z))
    b('mid1', (.036, .026, .44), (0, -D / 2 + .021, .39), g=2); b('mid2', (.036, .026, .17), (0, -D / 2 + .021, .725), g=2)
    # 抽屉
    dw = W / 2 - .066
    for sx in (-1, 1):
        pull = .016 if sx > 0 else .002; x0 = sx * (dw / 2 + .021); b('drw', (dw, .018, .158), (x0, -D / 2 + .012 - pull, .725), (.0, .004 * sx, .008 * (sx > 0)), bev=.005, cuts=2); knob(P, C, (x0 + .004, -D / 2 + .002 - pull, .727))
    # 下面板门：框 + 凹进去的芯板
    for sx in (-1, 1):
        G = P.sub('kt_cup_dl', (sx * (W / 2 - .046), -D / 2 + .018, .390), sx * -.018 if sx < 0 else .008); w2 = dw + .002; o = lambda x: -sx * x; hh = .432
        for x in (.024, w2 - .024): b('dls', (.046, .020, hh), (o(x), 0, 0), q=G, g=2)
        for z in (-hh / 2 + .026, hh / 2 - .026): b('dlt', (w2 - .09, .020, .050), (o(w2 / 2), .0006, z), q=G)
        b('dlp', (w2 - .084, .008, hh - .092), (o(w2 / 2), .003, 0), q=G, g=2, bev=.0015, cuts=4, wob=.002); knob(G, C, (o(w2 - .024), -.012, .05))
        if sx > 0: G(slab_pic('kt_cup_fu', .150, .150, label('fu', 'fu', .75, True, .2, k=.42), C, (o(w2 / 2) + .004, -.0022, .012), (PI / 2, math.radians(45 + 180 + 3), 0)))
    # 上面纱门
    for sx in (-1, 1):
        G = P.sub('kt_cup_du', (sx * (W / 2 - .046), -D / 2 + .018, 1.243), sx * (.115 if sx > 0 else .006)); o = lambda x: -sx * x; w2 = dw + .002; hh = .776
        for x in (.022, w2 - .022): b('dus', (.040, .020, hh), (o(x), 0, 0), q=G, g=2)
        for z, h in ((-hh / 2 + .024, .046), (hh / 2 - .022, .042), (-.05, .026)): b('dut', (w2 - .08, .018, h), (o(w2 / 2), .0006, z), q=G)
        g = G(grid('kt_cup_net', w2 - .070, hh - .080, 14, 24, m_mesh(), C, lambda a, b_: ((a - .5) * (w2 - .070), .004 * nz(a * 2, b_ * 3, sx, 1.4) + .006 * math.exp(-((a - .55) / .2) ** 2 - ((b_ - .25) / .12) ** 2), (b_ - .5) * (hh - .080)))); g.location = (o(w2 / 2), .006, 0); knob(G, C, (o(w2 - .022), -.012, -.05), .8)
    # 里头的碗盏
    z = .8395; bowl(P, C, 'kt_bw1', (-.33, -.05, z), .074, .066, 4, seed=1); bowl(P, C, 'kt_bw2', (-.17, .04, z), .060, .055, 6, seed=2); plate(P, C, 'kt_pl1', (.17, .02, z), .100, n=5, seed=4); bowl(P, C, 'kt_bw3', (.17, .02, z + .055), .056, .050, 2, seed=5); q = P.sub('kt_cj', (.345, -.02, z), .2); q(lathe('kt_cjb', [(0, 0), (.045, 0), (.052, .008), (.066, .05), (.062, .09), (.048, .115), (.047, .122), (.052, .126), (.050, .131), (.044, .128)], 40, m_jar(), C)); q(lathe('kt_cjl', [(.053, .130), (.054, .134), (.02, .146), (.012, .147), (.014, .158), (0, .162)], 32, m_jar(), C)); q = P.sub('kt_cg', (-.02, -.07, z), 0.); q(lathe('kt_cgb', [(0, .002), (.040, .001), (.042, .004), (.042, .080), (.0440, .083), (.0405, .080), (.040, .01), (0, .008)], 40, m_enam(), C))
    z = 1.2445; bowl(P, C, 'kt_bw4', (-.31, .03, z), .058, .052, 5, seed=7); bowl(P, C, 'kt_bw5', (-.18, .05, z), .058, .052, 3, seed=8); plate(P, C, 'kt_pl2', (.02, .135, z + .098), .104, (-1.32, 0, .1), 1, seed=9); plate(P, C, 'kt_pl3', (.10, .120, z + .092), .098, (-1.28, 0, -.1), 1, seed=9); q = P.sub('kt_gl', (.0, 0, z), 0.)
    for i, (x, y) in enumerate(((.02, -.01), (.10, .02), (.055, -.075))): q(lathe(f'kt_gls{i}', [(0, .004), (.026, 0), (.029, .002), (.033, .092), (.0318, .092), (.028, .008), (0, .009)], 32, m_clear(), C)).location = (x, y, 0)
    q = P.sub('kt_cn', (.30, .02, z), .4); q(lathe('kt_cnb', [(0, 0), (.053, 0), (.054, .004), (.054, .118), (.055, .120), (.055, .124), (.050, .126), (0, .126)], 40, m_rust(), C)); q = P.sub('kt_cn2', (.385, -.06, z), .4); q(lathe('kt_cn2b', [(r * .9, h) for r, h in JAR], 32, m_clear(), C)); q(lathe('kt_cn2s', [(0, .003), (.032, .003), (.033, .066), (0, .07)], 28, m_bean(), C))
    # 橱顶：年糕纸箱、搪瓷盆扣着、旧报纸
    z = H + .0235; q = P.sub('kt_ctn', (-.180, .012, z), .055); textured_carton(q, C, (.40, .27, .205)); q = P.sub('kt_ctb', (.262, -.010, z), .3); q(lathe('kt_basin', BASIN, 72, m_enam(), C, wobble=.004)); q(lathe('kt_basin_r', BASINR, 72, m_blue(), C, wobble=.004)); q.e.rotation_euler = (PI - .02, .03, .3); q.e.location.z = z + .086
    for i in range(6): P(board(f'kt_np{i}', (.27, .19, .0035), (.255, .0, z + .0885 + .0036 * i), (0, 0, .2 + .05 * nz(i, 3)), m_news(), C, bev=0, cuts=4, wobble=.004, seed=i))
BASIN = [(0, .003), (.100, .002), (.108, 0), (.112, .004), (.145, .070), (.160, .084), (.166, .0845), (.1665, .0870), (.158, .0872), (.143, .072), (.108, .008), (0, .007)]; BASINR = [(.1595, .0832), (.1670, .0838), (.1676, .0872), (.1590, .0880)]
@memo
def m_news(): return kplain('kt_news', (.42, .385, .30), .85, 0., .3, 40., ao=.6, dust=.3, grime=.5)
@memo
def m_dimw(): return kwood('kt_dimw', 'wood_table_worn', .8, (.80, .58, .45), .7, 1., (.5, .85), .0008, tone=.1, blot=.5)
def knob(P, C, loc, k=1.): o = P(lathe('kt_knob', [(0, -.001), (.0060 * k, 0), (.0052 * k, .008), (.0095 * k, .014), (.0115 * k, .019), (.0095 * k, .0235), (0, .025)], 24, m_iron(), C)); o.location = loc; o.rotation_euler = (PI / 2, 0, 0); return o
def slab_pic(name, w, h, mat, C, loc, rot, curl=.006):
    """贴在板上的一张纸，角上翘一点"""
    o = grid(name, w, h, 12, 12, mat, C, lambda a, b: ((a - .5) * w, (b - .5) * h, .0008 + curl * max(0, (a + b) - 1.72) ** 1.5 * 8 + .0009 * nz(a * 3, b * 3, 1))); return place(o, loc, rot)
def textured_carton(P, C, s):
    """旧纸箱：盖子虚掩，边角压皱"""
    m = label('carton', 'carton', .85, spec=.15); o = P(textured_box('kt_carton', s, (0, 0, s[2] / 2), (0, 0, 0), m, C, .003)); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=6, use_grid_fill=True)
    for v in bm.verts: p = v.co * 5; v.co += Vector((nz(*p, 1., 1), nz(*p, 1., 2), nz(*p, 1., 3) * .5)) * .006
    bm.to_mesh(o.data); bm.free(); o.data.shade_smooth(); cb = kplain('kt_card', (.33, .235, .14), .88, 0., .2, 12., ao=.4, grime=.5, dust=.35)
    for sg in (-1, 1): P(board('kt_cfl', (s[0] - .006, s[1] * .49, .0035), (0, sg * (s[1] * .25 + .001), s[2] + .010 + .006 * (sg > 0)), (sg * .055, .006 * sg, 0), cb, C, bev=0, cuts=3, wobble=.004, seed=sg + 2))

# ============ 水缸一带 ============
def vat(C):
    P = Piv('kt_vat', (-5.37, 2.275, Z0), .5, C); P(lathe('kt_vat_b', [(.0, .004), (.180, .002), (.190, .006), (.196, .02), (.222, .10), (.252, .22), (.276, .34), (.288, .44), (.286, .52), (.274, .575), (.264, .592), (.268, .602), (.282, .608), (.291, .618), (.294, .632), (.288, .645), (.274, .650), (.256, .646), (.250, .63), (.252, .60), (.264, .5), (.262, .42), (.22, .16), (.0, .05)], 96, m_glaze(), C, wobble=.018, seed=4))
    for z, r in ((.548, .2815), (.562, .2785)): P(lathe('kt_vat_rd', [(r - .001, z - .005), (r + .0035, z), (r - .001, z + .005)], 96, m_glaze(), C, wobble=.018, seed=4))
    P(lathe('kt_vat_w', [(0, .50), (.262, .50)], 48, m_water(), C)); w = m_raww(); R = .305
    for s in (-1, 1):
        o = [(s * (.0015 + R * math.sin(a)), R * math.cos(a)) for a in np.linspace(0, PI, 30)]; o = o[::-1] if s > 0 else o
        G = P.sub(f'kt_vat_l{s}', (s * .004 + (.040 if s > 0 else 0), .012 * s, .6505 + (.0 if s < 0 else .002)), .05 if s > 0 else 0.); G.e.rotation_euler = (.0, .012 * s, .06 if s > 0 else 0.)
        G(slab(f'kt_vat_lb{s}', o, .017, w, C, bev=.0035, seg=3, grain=1)); G(board(f'kt_vat_lh{s}', (.034, .46, .022), (s * .135, .0, .028), (0, 0, .012 * s), w, C, bev=.005, cuts=3, wobble=.003, seed=s + 5))
    # 盖子上扣着葫芦瓢；旁边一只旧涂料桶当水桶
    q = P.sub('kt_gourd', (-.165, -.020, .6895), 1.05); q.e.rotation_euler = (.0, .03, 1.05); xs = (-.088, -.080, -.062, -.036, 0, .042, .080, .108, .130, .156, .182, .200, .211); rs = (.004, .030, .056, .077, .086, .076, .050, .037, .0385, .0435, .036, .017, .004); V = []; F = []; UV = []; nx, na = 44, 18
    for i_ in range(nx + 1):
        x = -.088 + .299 * i_ / nx; R = float(np.interp(x, xs, rs))
        for j_ in range(na + 1): a = PI * j_ / na; k = 1 + .02 * nz(x * 9, a, 0); V.append((x, R * math.cos(a) * k, R * math.sin(a) * k * .92))
    for i_ in range(nx):
        for j_ in range(na): F.append((i_ * (na + 1) + j_, i_ * (na + 1) + j_ + 1, (i_ + 1) * (na + 1) + j_ + 1, (i_ + 1) * (na + 1) + j_)); UV += [(i_ / nx, j_ / na), (i_ / nx, (j_ + 1) / na), ((i_ + 1) / nx, (j_ + 1) / na), ((i_ + 1) / nx, j_ / na)]
    o = q(mesh_obj('kt_gourd_b', V, F, kplain('kt_gourdm', (.150, .080, .032), .42, 0., .55, 14., .0005, 60., dust=.2, ao=.5, grime=.8, gcol=(.40, .29, .20), coat=.12), C, True, UV)); solidify(o, .0045, 1.)
    q = P.sub('kt_basinv', (.085, -.075, .6900), .6); q(lathe('kt_basinv_b', BASIN, 72, m_enam(), C, wobble=.004)); q(lathe('kt_basinv_r', BASINR, 72, m_blue(), C, wobble=.004)); q(lathe('kt_basinv_w', [(0, .046), (.133, .046)], 48, m_water(), C)); rr = random.Random(9)
    for i_ in range(4): q(choy(C, f'kt_choyv{i_}', (rr.uniform(-.05, .05), rr.uniform(-.05, .05), .040 + .010 * i_), (PI / 2 + rr.uniform(-.25, .05), rr.uniform(-.3, .3), i_ * 1.7 + rr.random()), i_ + 40, .82))
    q = Piv('kt_bucket', (-5.020, 2.640, Z0), 2.7, C); m = kplain('kt_pailm', (.48, .465, .42), .46, 0., .2, 5., .0003, 40., dust=.25, ao=.5, grime=.85, gcol=(.52, .42, .30), zdark=(0., .10, (.50, .40, .29), .7), scratch=.5); q(lathe('kt_bk_b', [(0, .005), (.112, .004), (.117, 0), (.1195, .004), (.1300, .215), (.1345, .217), (.1350, .228), (.1310, .231), (.1318, .244), (.1360, .246), (.1366, .262), (.1330, .266), (.1290, .264), (.1165, .012), (0, .010)], 72, m, C, wobble=.005)); q(lathe('kt_bk_lb', [(.1222, .040), (.1300, .200)], 72, label('paint', 'paint', .5, spec=.35), C, wobble=.005)); q(lathe('kt_bk_w', [(0, .175), (.1245, .175)], 48, m_water(), C)); q(tube('kt_bk_h', [(.133, 0, .236), (.140, -.012, .222), (.105, -.100, .150), (.045, -.142, .118), (-.045, -.142, .118), (-.105, -.100, .150), (-.140, -.012, .222), (-.133, 0, .236)], .0021, m_iron(), C, 6)); q(tube('kt_bk_g', [(.050, -.1405, .119), (0, -.146, .112), (-.050, -.1405, .119)], .0085, m, C, 10))
    # 晚稻米袋，靠墙
    sack(C, (-5.505, 2.875, Z0), 1.36)
def sack(C, loc, rot):
    P = Piv('kt_sack', loc, rot, C); W, D, H = .205, .125, .50; n = 72; rings = []; uvs = []; L = 40
    for j in range(L + 1):
        t = j / L; z = H * t; k = min(1, (t / .10) ** .45) if t < .10 else 1.; sag = 1 + .10 * math.exp(-((t - .22) / .18) ** 2); neck = 1 - .74 * ssx(t, .78, .93); fl = .16 * ssx(t, .93, 1.); r = []; q = []
        for i in range(n):
            a = 2 * PI * i / n; ca, sa = math.cos(a), math.sin(a); e = 2 / 2.7; x = W * abs(ca) ** e * (1 if ca > 0 else -1); y = D * abs(sa) ** e * (1 if sa > 0 else -1); f = k * sag * neck + fl; pl = 1 + (.09 * math.sin(a * 13 + 2 * nz(a, t * 3)) * ssx(t, .66, .90)); w = .010 * nz(ca * 2, sa * 2, t * 4, 1.5, 3) + .0045 * nz(ca * 5, sa * 5, t * 11, 1.4, 5); r.append((x * f * pl + ca * w + .02 * t, y * f * pl + sa * w - .015 * t * t, z + .010 * nz(a * 1.5, t, 0, 1., 9) * t))
        for i in range(n + 1): q.append(((i / n * 2 + .5) % 1.0001 if False else i / n * 2, t * 1.02))
        rings.append(r); uvs.append(q)
    m = label('rice', 'rice', .55, spec=.35, bump=.0015); o = P(loft('kt_sack_b', rings, m, C, uvs, cap0=True)); im = [x for x in m.node_tree.nodes if x.type == 'TEX_IMAGE'][0]; im.extension = 'REPEAT'; P(tube('kt_sack_t', [((W * .29) * math.cos(a) + .018, D * .32 * math.sin(a) - .012, H * .925) for a in np.linspace(0, 6.283, 20)], .0042, m_plas('tie', (.42, .03, .022), .5), C, 8, cyclic=True)); return P

def floor_things(C):
    """地上：几棵大白菜堆在碗橱脚边（晒得到太阳）、南瓜、菜篮、剥毛豆的小板凳"""
    F = lambda x, y, z=0.: (x, y, fz(x, y) + z)
    napa(C, 'kt_np_a', F(-5.160, 1.135, .012), (-.06, -.19, .4), 1, 1.); napa(C, 'kt_np_b', F(-5.150, 1.325, .012), (.05, -.22, 1.9), 2, .93); napa(C, 'kt_np_c', F(-4.925, 1.235, .088), (PI / 2 - .10, .25, 1.05), 3, .97)
    pumpkin(C, 'kt_pumpA', F(-5.095, 1.600, .098), (.05, -.04, .6), .150, .104, 13, 1)
    # 一小堆青菜，根朝外，底下垫张旧报纸
    r = random.Random(21); g = grid('kt_npf', .46, .34, 16, 12, label('news', 'news', .9, spec=.12, k=.62), C, lambda a, b: ((a - .5) * .46, (b - .5) * .34, .004 + .006 * nz(a * 4, b * 4, 0) + .012 * max(0, abs(a - .5) * 2 - .8) * 3 * max(0, nz(a * 2, b * 3, 5) + .3))); place(g, F(-4.740, 1.480, .004), (0, 0, .35))
    for i, (dx, dy, dz, a, tl, k_) in enumerate(((-.085, .020, .034, .05, -.02, 1.20), (.035, -.010, .030, -.20, .02, .92), (.125, .045, .034, .42, -.04, 1.08), (.020, .030, .082, .16, .10, .78))): choy(C, f'kt_choyf{i}', F(-4.760 + dx, 1.395 + dy + dx * .32, dz), (-PI / 2 + tl, r.uniform(-.8, .8), a + .36), i + 60, k_)
    for i in range(16): a = r.uniform(0, 6.28); q_ = .05 + abs(r.gauss(0, .07)); blob(C, f'kt_clod{i}', (r.uniform(.003, .008),) * 3, m_mudroot(), F(-4.80 + q_ * math.cos(a), 1.365 + q_ * .8 * math.sin(a), .008), (0, 0, a), i + 5, .5, 8)
    # 菜篮：青菜、土豆、生姜
    P = basket(C, 'kt_bskA', F(-4.270, 1.905), .5, .195, .125, .125, handle=.25, seed=2); r = random.Random(3)
    for i, (x, y, z, a) in enumerate(((-.05, .05, .055, .3), (.02, .075, .060, .55), (-.02, .0, .090, .1), (.045, .02, .098, -.35))): o = choy(C, f'kt_choy{i}', (x, y, z), (PI / 2 + r.uniform(-.25, .1), r.uniform(-.3, .3), a + PI * .5), i + 1, r.uniform(.9, 1.1)); P(o)
    for i in range(9): x, y = r.uniform(-.02, .10), r.uniform(-.115, -.02); P(blob(C, f'kt_sp{i}', (r.uniform(.026, .036), r.uniform(.022, .030), r.uniform(.020, .027)), m_spud(), (x, y, .036 + .018 * (i > 5) + r.uniform(0, .012)), (r.random() * 3, r.random() * 3, r.random() * 6), i))
    # 小板凳 + 搪瓷盆毛豆
    stool(C, (-3.80, 1.00, Z0), .5); q = Piv('kt_mdb', (-4.18, 1.135, Z0), .3, C); q(lathe('kt_basin2', BASIN, 72, m_enam(), C, wobble=.004)); q(lathe('kt_basin2_r', BASINR, 72, m_blue(), C, wobble=.004)); pods(q, C)
def stool(C, loc, rot, mat=None, k=1.):
    P = Piv('kt_stool', loc, rot, C); w = mat or m_grayw(); L, W, H = .34 * k, .175 * k, .235 * k; P(board('kt_stl_t', (L, W, .026), (0, 0, H), (0, .006, 0), w, C, bev=.006, seg=3, edge_mat=m_raww(), cuts=6, wobble=.004, seed=3))
    for sx in (-1, 1):
        for sy in (-1, 1): P(board('kt_stl_l', (.030, .026, H + .004), (sx * (L / 2 - .045 + .018), sy * (W / 2 - .030 + .014), H / 2 - .008), (sy * .13, -sx * .17, 0), w, C, bev=.004, cuts=2, wobble=.002, seed=sx * 2 + sy))
        P(board('kt_stl_r', (.018, W - .05, .022), (sx * (L / 2 - .030), 0, H * .42), (0, 0, 0), w, C, bev=.003, seed=sx + 9))
    P(board('kt_stl_m', (L - .06, .018, .022), (0, 0, H * .44), (0, 0, .01), w, C, bev=.003, seed=12)); return P
@memo
def m_pod(): return kplain('kt_pod', (.115, .150, .035), .55, 0., .45, 40., .0012, 200., ao=.5, grime=.5, gcol=(1.1, .72, .5), var=.25)
def podmesh(C, nm, L, seed):
    r = random.Random(seed); rings = []
    for j in range(15):
        t = j / 14; x = (t - .5) * L; k = math.sin(PI * min(1, max(.02, t))) ** .45; bm_ = 1 + .28 * abs(math.sin(PI * 2.6 * t + .3)); y0 = .006 * math.sin(t * PI) * r.uniform(.6, 1.4); rings.append([(x, y0 + .0062 * k * math.cos(a), .0044 * k * bm_ * math.sin(a)) for a in np.linspace(0, 2 * PI, 9)[:-1]])
    return loft(nm, rings, m_pod(), C, cap0=True, cap1=True)
def pods(P, C):
    r = random.Random(5); pr = [podmesh(C, f'kt_podp{i}', r.uniform(.045, .062), i) for i in range(5)]; pts = []; rots = []
    for i in range(230): a = r.uniform(0, 6.28); d = .118 * math.sqrt(r.random()); z = .018 + r.random() * .052 * (1 - (d / .14) ** 2) + d * .10; pts.append((d * math.cos(a), d * math.sin(a), z)); rots.append((r.uniform(-.5, .5), r.uniform(-.5, .5), r.uniform(0, 6.28)))
    P(scatter('kt_pods', pr, pts, C, rots, [r.uniform(.8, 1.15) for _ in pts], 3)); w = P.e.location; pts = []; rots = []; pr2 = [podmesh(C, f'kt_podq{i}', r.uniform(.045, .062), i + 9) for i in range(3)]
    for i in range(26): a = r.uniform(-1.3, 2.2); d = .19 + abs(r.gauss(0, .10)); pts.append((w.x + d * math.cos(a), w.y + d * math.sin(a), Z0 + .0052)); rots.append((r.uniform(-.2, .2), r.uniform(-.1, .1), r.uniform(0, 6.28)))
    scatter('kt_podfl', pr2, pts, C, rots, [r.uniform(.8, 1.1) for _ in pts], 4)

# ============ 窗下条桌、窗台 ============
def table(C):
    """窗下旧条桌：砧板菜刀、淘箩、电饭煲；桌下塞着塑料盆、南瓜、空坛子"""
    w = m_paint(); e = m_paint_e(); x0, x1, y0, y1, zt = -4.76, -3.46, .265, .640, .830; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i, (a, b_) in enumerate(((y0, y0 + .18), (y0 + .183, y1))): board(f'kt_tb_top{i}', (x1 - x0, b_ - a, .030), (cx, (a + b_) / 2, zt - .015 - .001 * i), (0, 0, .004), w, C, edge_mat=m_raww(), bev=.005, cuts=8, wobble=.004, seed=i + 2)
    for x in (x0 + .05, x1 - .05):
        for y in (y0 + .045, y1 - .045): board('kt_tb_leg', (.046, .046, zt - Z0 - .03), (x, y, (zt + Z0) / 2 - .015), (0, 0, 0), w, C, edge_mat=e, cuts=2, wobble=.002, seed=int(x * 10 + y * 9))
    for y in (y0 + .04, y1 - .04): board('kt_tb_ap', (x1 - x0 - .14, .020, .070), (cx, y, zt - .068), (0, 0, 0), w, C, edge_mat=e, cuts=4, wobble=.002, seed=4)
    for x in (x0 + .05, x1 - .05): board('kt_tb_st', (.022, y1 - y0 - .12, .034), (x, cy, Z0 + .16), (0, 0, 0), w, C, edge_mat=e, seed=5)
    # 砧板：一截树桩，中间剁得凹下去；菜刀斜放
    P = Piv('kt_block', (-4.20, .500, zt), .4, C); R = .158; P(lathe('kt_blk_b', [(0, 0), (R * .97, 0), (R, .004), (R * 1.01, .040), (R, .060), (R * .975, .0655), (R * .80, .064), (R * .4, .0605), (0, .0595)], 72, m_block(), C, wobble=.03, seed=2)); K = P.sub('kt_knife', (.02, -.01, .0645), .9); knife(K, C)
    # 砧板上三个土豆；左头叠着两只铝盆；右头电饭煲
    r = random.Random(4)
    for i, (x, y, k) in enumerate(((-.085, -.055, 1.), (-.105, .035, .9), (-.030, -.090, .85))): P(blob(C, f'kt_bspud{i}', (.040 * k, .031 * k, .028 * k), m_spud(), (x, y, .060 + .026 * k), (r.random() * .5, r.random() * .5, r.random() * 6), i + 80))
    q = Piv('kt_alb', (-4.600, .455, zt), .6, C); q(lathe('kt_alb_b', [(0, .003), (.085, .002), (.092, .004), (.118, .052), (.126, .055), (.1265, .058), (.118, .0575), (.090, .008), (0, .007)], 64, m_alu2(), C, wobble=.008)); q(lathe('kt_alb_c', [(0, .013), (.080, .012), (.087, .014), (.111, .064), (.119, .067), (.1195, .070), (.111, .0695), (.085, .018), (0, .017)], 64, m_alu2(), C, wobble=.010, seed=2))
    ricecooker(C, (-3.625, .455, zt), PI - .5)
    # 桌下
    q = Piv('kt_basinr', (-4.10, .50, Z0), 0., C); q.e.rotation_euler = (1.22, 0, .15); q.e.location.z = Z0 + .185; m = m_plas('basinred', (.235, .026, .034), .42, .4, .7); q(lathe('kt_bsr', [(0, .0), (.150, -.002), (.158, .002), (.205, .120), (.222, .128), (.224, .134), (.216, .136), (.200, .126), (.153, .008), (0, .006)], 72, m, C, wobble=.006)); pumpkin(C, 'kt_pumpB', (-4.49, .52, Z0 + .122), (.03, .05, 2.), .185, .128, 14, 5); q = Piv('kt_tan', (-3.74, .48, Z0), .3, C); q(lathe('kt_tan_b', [(0, 0), (.085, 0), (.095, .01), (.145, .13), (.150, .20), (.120, .275), (.075, .305), (.070, .318), (.080, .328), (.074, .334), (.060, .322)], 64, m_glaze(), C, wobble=.015)); q(lathe('kt_tan_c', [(.0, .352), (.060, .349), (.086, .336), (.090, .318), (.088, .317), (.083, .333), (.058, .345), (0, .348)], 44, m_jar(), C))
    sill(C)
@memo
def m_block():
    t = KNT('kt_block'); p = t.coord('Object'); s = t.sep(p); d = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', s[0], s[0]), t.math('MULTIPLY', s[1], s[1]))); n = t.noise(p, 9., 6., .6); rg = t.math('SINE', t.math('ADD', t.math('MULTIPLY', d, 420.), t.math('MULTIPLY', n, 9.))); cut = t.noise(t.map(p, (14., 260., 1.), (0, 0, .5)), 1., 3., .6); cut2 = t.noise(t.map(p, (260., 16., 1.), (0, 0, .3)), 1., 3., .6); col = t.mix(t.rng(rg, -1, 1, 0., .35), (.31, .20, .105), (.20, .125, .065)); c = t.math('MAXIMUM', t.rng(cut, .60, .70), t.rng(cut2, .62, .72)); col = t.mix(t.math('MULTIPLY', c, .6), col, (.10, .065, .035)); col = t.mix(t.rng(d, .12, .165, 0., .7), col, (.07, .045, .028)); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .5, .75), Normal=t.bump(t.math('SUBTRACT', 1., c), .0012, 1.)); return t.mat
@memo
def m_radish(): return kplain('kt_radish', (.62, .62, .52), .35, 0., .15, 14., ao=.3, grime=.4, gcol=(.6, .55, .3))
def knife(P, C):
    o = [(-.100, -.048), (.085, -.050), (.100, -.040), (.100, .044), (.092, .050), (-.100, .050)]; P(slab('kt_knf', o, .0022, m_iron(), C, bev=.0006, seg=1)); P(tube('kt_knfh', [(-.098, .030, .001), (-.125, .030, .001), (-.170, .029, .0015), (-.212, .028, .001)], [.0085, .0115, .0135, .0115], m_lidh(), C, 12))
def ricecooker(C, loc, rot):
    P = Piv('kt_rc', loc, rot, C); m = kplain('kt_rcw', (.60, .575, .52), .30, 0., .1, 5., dust=.3, ao=.4, grime=.5, gcol=(.62, .45, .26), coat=.15); P(lathe('kt_rc_b', [(0, 0), (.095, 0), (.100, .010), (.122, .030), (.130, .070), (.130, .150), (.126, .168), (.128, .172), (.128, .180), (.118, .200), (.085, .224), (.040, .236), (0, .238)], 72, m, C)); P(lathe('kt_rc_l', [(.1302, .164), (.1318, .167), (.1318, .172), (.1302, .175)], 72, m_steel(), C)); P(tube('kt_rc_h', [(0, -.118, .185), (0, -.095, .252), (0, 0, .268), (0, .095, .252), (0, .118, .185)], [.009, .011, .012, .011, .009], m, C, 12)); P(box('kt_rc_p', (.012, .070, .085), (.128, 0, .085), (0, 0, 0), m_plas('rcp', (.09, .09, .09), .3), C, bev=.004)); P(tube('kt_rc_w', [(-.12, .02, .03), (-.16, .03, .005), (-.24, .10, .004), (-.30, .02, .004)], .0035, m_black(), C, 6))
def sill(C):
    """窗台：洗洁精、丝瓜络、一盆葱、玻璃瓶；窗边挂蒜和辣椒"""
    z = 1.052; q = Piv('kt_soap', (-4.52, .215, z), -1.4, C); prof = [(0, 0), (.036, 0), (.041, .006), (.042, .12), (.038, .150), (.020, .172), (.0165, .180), (.0165, .190)]; o = q(lathe('kt_soap_b', prof, 40, m_liq('soap', (.62, .60, .06), .12, .55), C)); q(lathe('kt_soap_l', [(.0424, .028), (.0425, .115)], 40, label('soap', 'soap'), C)); q(lathe('kt_soap_c', [(.0185, .186), (.0185, .206), (.010, .210), (.0065, .228), (0, .229)], 28, m_plas('soapc', (.50, .10, .04), .35), C))
    blob(C, 'kt_luffa', (.030, .036, .078), m_luffa(), (-4.205, .215, z + .030), (PI / 2, .1, 1.2), 5, .16, 32, 3.); q = Piv('kt_scal', (-4.355, .195, z), 0., C); q(lathe('kt_scp', [(0, 0), (.052, 0), (.056, .004), (.072, .095), (.0785, .097), (.0785, .108), (.070, .109), (.066, .094), (0, .090)], 48, M('clay_pot'), C, wobble=.01)); r = random.Random(7); P = []
    for i in range(54): a = r.uniform(0, 6.28); d = .056 * math.sqrt(r.random()); L = r.uniform(.14, .27); b = r.uniform(0, 6.28); k = r.uniform(.02, .11); x, y = d * math.cos(a), d * math.sin(a); P.append(([(x, y, .088), (x + k * .2 * math.cos(b), y + k * .2 * math.sin(b), .088 + L * .45), (x + k * math.cos(b), y + k * math.sin(b), .088 + L * (.96 - k))], [.0032, .0028, .0008]))
    q(mtube('kt_sc', P, m_scal(), C, 6)); q = Piv('kt_gb', (-3.66, .205, z), 0., C); q(lathe('kt_gb_b', [(r_, z_) for r_, z_ in VIN], 32, m_clear(), C)); q = Piv('kt_gb2', (-3.93, .185, z), 0., C); q(lathe('kt_gb2_b', JAR, 32, m_clear(), C)); 
    for i in range(3): a = i * 2.1; q(tube('kt_gb2_t', [(.01 * math.cos(a), .01 * math.sin(a), .006), (.045 * math.cos(a), .045 * math.sin(a), .19)], .0036, m_plas(('tb1', 'tb2', 'tb3')[i], ((.52, .14, .16), (.05, .26, .30), (.5, .45, .1))[i], .35), C, 6))
    garlic(C, 'kt_garA', (-4.815, .285, 1.98), .46, 18, 1, 1.2); chili(C, 'kt_chiA', (-4.905, .275, 1.92), .52, 76, 2)
    for x, zz in ((-4.815, 2.045), (-4.905, 1.99)): tube('kt_nail', [(x, .235, zz + .004), (x, .275, zz), (x, .300, zz - .004), (x, .302, zz + .010)], .0022, m_rust(), C, 6)
@memo
def m_luffa(): return kplain('kt_luffa', (.36, .27, .13), .95, 0., .7, 55., .005, 80., ao=.6, grime=.6)
@memo
def m_scal():
    t = KNT('kt_scal'); n = t.noise(t.coord('Object'), 20., 4.); z = t.sep(t.coord('Object'))[2]; col = t.mix(t.rng(z, .09, .15), (.52, .56, .40), t.mix(n, (.05, .14, .02), (.12, .22, .04))); t.set(Base_Color=col, Roughness=.4); return t.mat

def gascorner(C):
    """西南角：砖墩架水泥板当灶台，双眼煤气灶，液化气罐和橡皮管"""
    x0, x1, y0, y1, zt = -5.74, -5.10, .262, .760, .83; m = M('concrete'); board('kt_gc_top', (x1 - x0, y1 - y0, .055), ((x0 + x1) / 2, (y0 + y1) / 2, zt - .0275), (0, 0, .005), m_edge(), C, bev=.008, seg=3, cuts=5, wobble=.004, seed=1)
    for x in (x0 + .075, x1 - .075): board('kt_gc_leg', (.12, y1 - y0 - .06, zt - Z0 - .055), (x, (y0 + y1) / 2, (zt + Z0 - .055) / 2), (0, 0, 0), m_lime(), C, bev=.01, cuts=4, wobble=.006, seed=2)
    P = Piv('kt_gas', (-5.42, .505, zt), .02, C); st = m_steel(); P(box('kt_gs_b', (.58, .34, .060), (0, 0, .042), mat=m_plas('gsb', (.055, .055, .055), .35), c=C, bev=.006)); P(box('kt_gs_t', (.60, .36, .010), (0, 0, .076), mat=st, c=C, bev=.004, seg=3))
    for sx in (-1, 1):
        P(lathe('kt_gs_r', [(.075, .080), (.078, .084), (.066, .0835), (.050, .078), (.030, .080), (.030, .094), (.014, .096), (0, .094)], 40, m_iron(), C)).location = (sx * .15, .02, 0); P(lathe('kt_gs_k', [(.020, 0), (.020, .010), (.013, .014), (.012, .024), (0, .025)], 24, m_black(), C)); k = P.e.children[-1]; k.location = (sx * .15, -.170, .042); k.rotation_euler = (PI / 2, 0, 0)
        for a in range(4): P(board('kt_gs_f', (.075, .006, .016), (sx * .15 + .075 * math.cos(a * PI / 2 + .78), .02 + .075 * math.sin(a * PI / 2 + .78), .098), (0, 0, a * PI / 2 + .78), m_iron(), C, bev=.002))
    # 小铝锅坐在右灶眼
    q = P.sub('kt_pan', (.15, .02, .106), .8); q(lathe('kt_pan_b', [(0, .002), (.082, .001), (.090, .005), (.094, .016), (.096, .092), (.099, .096), (.095, .097), (.092, .090), (.088, .012), (0, .008)], 60, m_alu(), C, wobble=.006)); q(lathe('kt_pan_l', [(.0985, .097), (.0995, .100), (.090, .106), (.040, .117), (0, .119)], 48, m_alu2(), C)); q(lathe('kt_pan_k', [(.006, .118), (.006, .126), (.013, .131), (.013, .137), (0, .140)], 20, m_black(), C))
    for s in (-1, 1): q(tube('kt_pan_h', [(s * .094, -.026, .072), (s * .122, -.022, .076), (s * .122, .022, .076), (s * .094, .026, .072)], .0045, m_black(), C, 8))
    # 液化气罐
    q = Piv('kt_lpg', (-4.905, .520, Z0), .9, C); g = kplain('kt_lpgm', (.235, .245, .245), .48, .25, .35, 6., .0006, 30., dust=.35, ao=.5, grime=.8, gcol=(.55, .36, .22), zdark=(0., .12, (.45, .30, .20), .8)); q(lathe('kt_lpg_b', [(.118, 0), (.123, .004), (.123, .045), (.110, .050), (.140, .080), (.155, .120), (.1575, .16), (.1580, .290), (.1595, .292), (.1595, .300), (.1580, .302), (.1575, .420), (.150, .475), (.120, .520), (.070, .545), (.030, .552), (.026, .560), (.026, .575), (0, .576)], 64, g, C)); pts = [(.092 * math.cos(a), .092 * math.sin(a), .612) for a in np.linspace(.6, 5.7, 26)]; rg = [[(k * p[0], k * p[1], z) for k, z in ((1., .528), (1., .640), (1.03, .648), (1.045, .640), (1.045, .528))] for p in pts]; q(loft('kt_lpg_c', rg, g, C, cap0=True, cap1=True)); q(lathe('kt_lpg_v', [(0, .57), (.013, .572), (.013, .60), (.020, .604), (.020, .618), (.026, .620), (.026, .634), (0, .636)], 24, kplain('kt_brass', (.45, .30, .10), .35, 1., .3, 12., grime=.6), C)); tube('kt_hose', [(-4.905, .520, Z0 + .61), (-4.95, .46, Z0 + .64), (-5.02, .42, Z0 + .58), (-5.07, .40, Z0 + .66), (-5.13, .47, zt + .045)], .0075, m_plas('hose', (.30, .10, .035), .5), C, 8)
    # 灶后立着的锅盖
    q = Piv('kt_bklid', (-5.665, .60, zt + .175), 0., C); q.e.rotation_euler = (0, PI / 2 - .13, 0); q(lathe('kt_bklid_b', [(0, 0), (.150, 0), (.158, .003), (.160, .008), (.150, .012), (.08, .026), (0, .032)], 56, m_alu2(), C))

# ============ 墙上、梁上挂的 ============
def nail(C, p, n=(1, 0, 0), L=.05): 
    d = Vector(n); p = Vector(p); tube('kt_nail', [p - d * .02, p + d * L * .6, p + d * L, p + d * (L + .004) + Vector((0, 0, .010))], .0023, m_rust(), C, 6)
def wall_w(C):
    """西墙，碗橱和灶之间：木条钉子上挂锅铲漏勺，竹匾，小箩，塑料袋装土豆，一串辣椒"""
    X = -5.752; board('kt_peg', (.020, .62, .045), (X + .010, 2.275, 1.665), (.012, 0, 0), m_grayw(), C, bev=.004, cuts=4, wobble=.003, seed=2)
    for i, (y, kind) in enumerate(((2.045, 'ladle'), (2.165, None), (2.300, 'skim'), (2.430, 'spat'), (2.525, None))):
        nail(C, (X + .018, y, 1.672), L=.038)
        if kind: P = Piv(f'kt_hk{i}', (X + .050, y, 1.668), 0., C); L = .36 if kind != 'skim' else .40; P.e.rotation_euler = (.03 * (-1) ** i, -PI / 2 + .035, 0); q = spatula(P, C, (-L - .012, 0, .0), (0, 0, 0), L, kind); P(tube('kt_hkl', [(-.016, .004, .034), (.002, .002, .0), (-.016, -.004, .034)], .0015, m_straw(), C, 4))
    npz('kt_hangrag', 'cl_hangrag', m_cloth('hrag', None, (.235, .30, .33), dirt=.8), C, (X + .030, 2.168, 1.672), (0, 0, 0), .84, 1, .0016)
    # 插座上插着的插头，电线贴墙垂下去绕到碗橱后头
    w = m_black(); board('kt_plug', (.030, .030, .036), (X + .030, 1.948, 1.392), (0, 0, .06), w, C, bev=.006, seg=3); tube('kt_plugw', [(X + .034, 1.948, 1.376), (X + .036, 1.950, 1.34), (X + .020, 1.958, 1.20), (X + .014, 1.952, 1.02), (X + .016, 1.935, .84), (X + .030, 1.905, .70), (X + .020, 1.870, .60)], .0031, w, C, 8)
    # 竹匾、小箩
    bian(C, 'kt_bianA', (X + .012, 2.905, 1.945), (0, PI / 2 - .05, 0), .285); nail(C, (X, 2.905, 2.205)); bian(C, 'kt_bianB', (X + .062, 2.62, 2.110), (0, PI / 2 - .09, .5), .185, .035); nail(C, (X, 2.62, 2.275), L=.08)
    # 塑料袋
    npz('kt_bag', 'cl_bag', m_bag(), C, (X + .13, 2.545, 1.665), (0, 0, .4), 1., 1); r = random.Random(1)
    for sg in (-1, 1):       # 两只提手：薄带子，拧着套在钉子上
        h0 = Vector((X + .13, 2.545, 1.625)); ax = Vector((math.cos(.4) * .10, math.sin(.4) * .10, 0)); sd = Vector((-math.sin(.4), math.cos(.4), 0)); top = Vector((X + .050, 2.526, 1.676)); V = []; F = []; m_ = 16
        for q in range(m_ + 1): t = q / m_; c = (h0 + sd * sg * .040 * (1 - t) ** .7).lerp(top + sd * sg * .004, t) + Vector((0, 0, -.012 * math.sin(PI * t))); w = .017 * (1 - .72 * t) + .002; tw = t * 2.4 * sg; e = (sd * math.cos(tw) + ax.normalized() * math.sin(tw)) * w; V += [tuple(c - e), tuple(c + e * .1 + Vector((0, 0, .002))), tuple(c + e)]
        F = [(q * 3 + k, q * 3 + k + 1, (q + 1) * 3 + k + 1, (q + 1) * 3 + k) for q in range(m_) for k in (0, 1)]; mesh_obj('kt_bagh', V, F, m_bag(), C, True)
    if has(T_ + '/cl_bag.npz'):
        for i, (p, rr) in enumerate((((.01, .02, -.355), .046), ((-.02, -.035, -.350), .042), ((.005, -.005, -.295), .040))): c, s = math.cos(.4), math.sin(.4); blob(C, f'kt_bgp{i}', (rr * 1.02, rr * .95, rr * .9), m_spud(), (X + .13 + p[0] * c - p[1] * s, 2.545 + p[0] * s + p[1] * c, 1.665 + p[2]), (i, i * 2, i), i + 40)
    # 灶左上方：香肠、一条酱肉，从梁上垂下来
    sausages(C, (-5.30, 3.06, 2.115), 1); sausages(C, (-5.36, 2.950, 2.06), 2); sausages(C, (-5.25, 3.185, 2.085), 3)
    # 村里发的垃圾分类宣传单，胶带贴着，边角卷了
    slab_pic('kt_sort', .455, .322, label('sort', 'sort', .55, True, .35), C, (X + .008, 3.305, 1.475), (PI / 2, .018, PI / 2), .010)
    for dy, dz, a in ((-.215, .150, .7), (.213, .148, -.75), (.216, -.150, .8)): place(grid('kt_tape', .052, .018, 4, 2, m_tape(), C, lambda u, v, a=a: ((u - .5) * .052 * math.cos(a) - (v - .5) * .018 * math.sin(a), (u - .5) * .052 * math.sin(a) + (v - .5) * .018 * math.cos(a), .0006 + .001 * (u - .5) ** 2)), (X + .0098, 3.305 + dy, 1.475 + dz), (PI / 2, 0, PI / 2))
    # 梁上吊的篮子：露个底
    P = basket(C, 'kt_hang', (-4.62, 2.33, 1.975), .7, .175, .135, .12, handle=.22, seed=6); tube('kt_hang_r', [(-4.62, 2.33, 2.325), (-4.618, 2.328, 2.9), (-4.62, 2.32, 3.80)], .0035, M('rope'), C)
@memo
def m_bag():
    """薄塑料袋：半透明红，皱处发白反光"""
    t = KNT('kt_bag'); t.t.nodes.remove(t.bsdf); df = t.n('ShaderNodeBsdfDiffuse', Color=(.46, .47, .46, 1)).outputs[0]; tl = t.n('ShaderNodeBsdfTranslucent', Color=(.60, .61, .59, 1)).outputs[0]; tr = t.n('ShaderNodeBsdfTransparent', Color=(.90, .91, .90, 1)).outputs[0]; wr = t.math('ADD', t.noise(t.map(t.coord('Object'), (22., 22., 9.)), 1., 5., .62, 1.4), t.math('MULTIPLY', t.noise(t.coord('Object'), 85., 4., .6), .35)); gl = t.n('ShaderNodeBsdfGlossy', Roughness=.16, Normal=t.bump(wr, .0065, 1.)).outputs[0]
    def mx(f, a, b):
        m = t.t.nodes.new('ShaderNodeMixShader')
        if hasattr(f, 'node'): t.l(f, m.inputs[0])
        else: m.inputs[0].default_value = f
        t.l(a, m.inputs[1]); t.l(b, m.inputs[2]); return m.outputs[0]
    lw = t.n('ShaderNodeLayerWeight', Blend=.45).outputs['Facing']; fr = t.n('ShaderNodeFresnel', IOR=1.5).outputs[0]; t.l(mx(t.math('MULTIPLY', fr, 1.3, True), mx(t.rng(lw, 0, 1, .20, .80), tr, mx(.5, df, tl)), gl), t.out.inputs['Surface']); return t.mat
@memo
def m_meat():
    t = KNT('kt_meat'); p = t.coord('Object'); n = t.noise(t.map(p, (3., 28., 5.)), 1., 6., .6); n2 = t.noise(p, 40., 4., .6); col = t.ramp(n, (.32, (.040, .011, .006)), (.55, (.078, .023, .011)), (.66, (.17, .085, .040)), (.76, (.052, .015, .008))); t.set(Base_Color=mats._ao(t, col, .4, .02), Roughness=t.rng(n2, .3, .7, .22, .45), Coat_Weight=.25, Normal=t.bump(t.math('ADD', n, n2), .0022, 1.)); return t.mat
@memo
def m_tape(): return kplain('kt_tape', (.40, .32, .16), .28, 0., .3, 60., grime=.6, spec=.5)
@memo
def m_saus():
    """土腊肠：风干起皱，暗红里夹着发黄的肥丁，皮上一层白霜"""
    t = KNT('kt_saus'); p = t.coord('Object'); n = t.noise(p, 34., 5., .65); v = t.n('ShaderNodeTexVoronoi', Vector=t.mix(.10, p, t.n('ShaderNodeTexNoise', Vector=p, Scale=60.).outputs[1]), Scale=135.); fat = t.math('MULTIPLY', t.rng(v.outputs['Distance'], .30, .46, 1., 0.), t.rng(t.sep(v.outputs['Color'])[0], .52, .60)); big = t.rng(t.noise(p, 75., 4., .6), .57, .64); fat = t.math('MAXIMUM', fat, big); lean = t.ramp(n, (.3, (.026, .0070, .0050)), (.55, (.070, .0170, .0105)), (.75, (.115, .034, .020))); col = t.mix(t.math('MULTIPLY', fat, .85), lean, (.33, .205, .115)); fr = t.rng(t.noise(t.coord('World'), 48., 6., .7), .55, .75, 0., .32); col = t.mix(fr, col, (.30, .25, .20)); t.set(Base_Color=mats._ao(t, col, .7, .008), Roughness=t.rng(n, .3, .7, .42, .66), Specular_IOR_Level=.4, Normal=t.bump(t.math('ADD', t.math('MULTIPLY', n, .8), t.math('MULTIPLY', fat, .4)), .0022, 1.)); return t.mat
def link_s(C, path, R, seed):
    """一节腊肠：沿 path（t→点）走；皮顺着长起棱起皱，粗细不匀，两头扎紧"""
    r = random.Random(seed); N = 48; K = 26; rings = []; fk = [(r.randint(4, 9), r.uniform(0, 6.28), r.uniform(.03, .085)) for _ in range(4)]; ax = Vector((1, .13, 0)).normalized(); jit = lambda t: Vector((.0030 * nz(t * 3.2, seed, 0, 1., 3), .0030 * nz(t * 3.2, seed, 5, 1., 3), 0)) * math.sin(PI * t)
    f = lambda t: Vector(path(min(1, max(0, t)))) + jit(min(1, max(0, t)))
    for j in range(N + 1):
        t = j / N; e = min(1, (t / .10)) ** .55 * min(1, ((1 - t) / .10)) ** .55 if 0 < t < 1 else .12; rr = R * max(.16, e) * (1 + .15 * nz(t * 4.5, seed, 0) + .06 * nz(t * 13, seed, 4)); T = (f(t + .012) - f(t - .012)).normalized(); sd = T.cross(ax).normalized(); up = sd.cross(T).normalized(); tw = 1.4 * nz(t * 2, seed, 8); ring = []; c = f(t)
        for k in range(K): a = 2 * PI * k / K; w = sum(am * -abs(math.sin(q * .5 * (a + tw) + ph + 1.8 * nz(t * 5, q, seed))) ** .6 for q, ph, am in fk) + .035 * nz(math.cos(a) * 3, t * 22, math.sin(a) * 3, 1., seed); ring.append(tuple(c + (sd * math.cos(a) + up * math.sin(a) * .90) * rr * (1.10 + w)))
        rings.append(ring)
    loft('kt_saus', rings, m_saus(), C, cap0=True, cap1=True)
def sausages(C, loc, seed):
    """三挂都不一样：1 左边一长一短、右边一根粗的；2 一整根对折成马蹄；3 左边三小节、右边一根细长的。都顺着重力垂，各自弯一点"""
    x0, y0, z0 = loc; rp = M('rope'); top = Vector((x0, y0, z0 + .14)); knot = lambda c: lathe('kt_saust', [(0, -.004), (.0030, -.003), (.0036, 0), (.0030, .003), (0, .004)], 10, rp, C, loc=tuple(c)); cord = lambda c, q=.0014: tube('kt_sausr', [c, Vector(c).lerp(top, .5), top], q, rp, C, 4)
    def side(y, z, links):
        cord((x0, y, z)); c = Vector((x0, y, z))
        for i, (L, R, bow, bx) in enumerate(links): knot(c); a = c.copy(); link_s(C, lambda t, a=a, L=L, bow=bow, bx=bx: a + Vector((bx * math.sin(PI * t), bow * math.sin(PI * t ** (1.25 if bow > 0 else .8)), -.003 - L * t)), R, seed * 100 + i + int(y * 1e4) % 37); c = a - Vector((0, 0, L + .006))
        knot(c); tube('kt_sausr', [c, c + Vector((.003, .004, -.016)), c + Vector((-.002, .008, -.028))], .0010, rp, C, 4)
    if seed == 1: side(y0 - .021, z0 - .012, [(.200, .0148, -.020, .006), (.112, .0136, .013, -.004)]); side(y0 + .019, z0 + .018, [(.158, .0168, .016, .004)])
    elif seed == 2:
        a, b, zb = y0 - .027, y0 + .030, z0 - .150; w = (b - a) / 2; cy = (a + b) / 2; l1, l2 = z0 + .004 - zb, z0 - .030 - zb; arc = PI * w; tot = l1 + arc + l2
        def u(t):
            q = t * tot
            if q < l1: return (x0 + .004 * math.sin(q * 30), a - .006 * math.sin(PI * q / l1), z0 + .004 - q)
            if q < l1 + arc: g = (q - l1) / w; return (x0, cy - w * math.cos(g), zb - w * .82 * math.sin(g))
            q -= l1 + arc; return (x0 - .003, b + .008 * math.sin(PI * q / l2), zb + q)
        link_s(C, u, .0146, 21); [(cord(c), knot(c)) for c in ((x0, a, z0 + .006), (x0 - .003, b, z0 - .028))]
    else: side(y0 - .017, z0 + .010, [(.098, .0156, -.010, .003), (.128, .0142, .014, -.003), (.082, .0150, -.012, .004)]); side(y0 + .016, z0 - .034, [(.176, .0128, .020, .003)])
    tube('kt_sausr2', [top, (x0 + .03, y0 + .08, 3.0), (x0 + .03, 3.31, 4.10)], .0018, rp, C, 5)
def meat(C, loc, L, i):
    r = random.Random(i + 4); rings = []
    for j in range(17):
        t = j / 16; w = (.034 + .010 * math.sin(t * 3.1)) * min(1, (t * 7) ** .5 if t < .14 else 1) * (1 if t < .93 else (1 - (t - .93) * 6)); d = .017 * min(1, .4 + t * 3); tw = .5 * t * (-1) ** i + i; ring = []
        for a in np.linspace(0, 2 * PI, 19)[:-1]: x, y = w * math.copysign(abs(math.cos(a)) ** .7, math.cos(a)), d * math.copysign(abs(math.sin(a)) ** .7, math.sin(a)); k = 1 + .12 * nz(x * 30, t * 5, y * 30, 1., i); ring.append(((x * math.cos(tw) - y * math.sin(tw)) * k, (x * math.sin(tw) + y * math.cos(tw)) * k, -t * L))
        rings.append(ring)
    o = loft('kt_meat', rings, m_meat(), C, cap0=True, cap1=True); place(o, loc); tube('kt_meatr', [(loc[0], loc[1], loc[2] - .015), (loc[0], loc[1], loc[2] + .12), (loc[0] + .02, loc[1] - .1, 2.9), (loc[0] + .02, 2.36 + .97 * (loc[1] > 2.8), 3.86)], .0018, M('rope'), C, 5)

# ============ 灶背后：柴、稻草、火钳、小凳、灰 ============
def splitlog(name, C, seed):
    """劈开的柴：弧面带皮，两三个劈面，两头不齐"""
    r = random.Random(seed); L = r.uniform(.34, .46); R = r.uniform(.035, .060); half = r.uniform(.8, 1.9); arc = [(R * math.cos(a), R * math.sin(a)) for a in np.linspace(-half / 2 - .2, half / 2 + .2, 7)]; cen = (R * r.uniform(-.05, .30), R * r.uniform(-.15, .15)); poly = arc + [((arc[-1][0] + cen[0]) / 2, (arc[-1][1] + cen[1]) / 2 + .002), cen, ((arc[0][0] + cen[0]) / 2, (arc[0][1] + cen[1]) / 2)]; n = len(poly); V = []; F = []; UV = []; mi = []; m = 9; cx = sum(p[0] for p in poly) / n; cy = sum(p[1] for p in poly) / n
    for j in range(m + 1):
        t = j / m; bx, by = .010 * nz(t * 1.6, seed, 0), .010 * nz(t * 1.6, seed, 5)
        for i, (x, y) in enumerate(poly): k = 1 + .10 * nz(t * 3, i * 1.3, seed); V.append(((t - .5) * L + (.006 * nz(i, seed, 7) if j in (0, m) else 0), (x - cx) * k + bx, (y - cy) * k + by))
    for j in range(m):
        for i in range(n): q = (i + 1) % n; F.append((j * n + i, j * n + q, (j + 1) * n + q, (j + 1) * n + i)); s = i * .02; UV += [(j / m * L, s), (j / m * L, s + .02), ((j + 1) / m * L, s + .02), ((j + 1) / m * L, s)]; mi.append(1 if i < 6 else 0)
    F += [tuple(range(n - 1, -1, -1)), tuple(m * n + i for i in range(n))]; UV += [(V[i][1], V[i][2]) for i in range(n - 1, -1, -1)] + [(V[m * n + i][1], V[m * n + i][2]) for i in range(n)]; mi += [0, 0]
    o = mesh_obj(name, V, F, None, C, True, UV); o.data.materials.append(m_logs()); o.data.materials.append(m_bark()); o.data.polygons.foreach_set('material_index', mi); bevel(o, .0022, 1, angle=40); return o
@memo
def m_stalk(): return kplain('kt_stalk', (.235, .165, .085), .8, 0., .55, 25., .0005, 150., ao=.6, grime=.7, gcol=(.45, .36, .26), var=.2)
def fireside(C):
    r = random.Random(9); pro = [splitlog(f'kt_logp{i}', C, i) for i in range(12)]; pts = []; rots = []
    # 靠北墙码一垛，再散几根
    for lay in range(9):
        for k in range(15 - lay // 3): pts.append((-5.42 + .078 * k + r.uniform(-.012, .012), 6.13 + r.uniform(-.03, .03), Z0 + .045 + .066 * lay + r.uniform(-.008, .008))); rots.append((r.uniform(0, 6.28), r.uniform(-.06, .06), PI / 2 + r.uniform(-.10, .10)))
    for (x, y, z, a) in ((-4.32, 5.62, .04, .4), (-4.12, 5.48, .045, 1.2), (-4.26, 5.40, .04, 2.3), (-4.05, 5.70, .04, .1), (-4.20, 5.52, .115, .8), (-3.98, 5.28, .04, 1.7), (-4.55, 5.35, .04, .9), (-4.62, 5.10, .04, .3)): pts.append((x, y, Z0 + z)); rots.append((r.uniform(0, 6.28), r.uniform(-.05, .05), a))
    scatter('kt_logs', pro, pts, C, rots, [r.uniform(.9, 1.1) for _ in pts], 2)
    # 豆秸、细枝堆成一堆，压在柴垛右脚
    ps = []; pb = []
    for k in range(620):
        a = r.uniform(0, 6.28); q = math.sqrt(r.random()); cx, cy = -4.16 + .50 * q * math.cos(a), 5.60 + .42 * q * math.sin(a); hz = .40 * (1 - q * q) ** 1.1 * r.random() ** .6 + .01; d = r.uniform(0, 6.28); L = r.uniform(.10, .34); up = r.gauss(0, .16); p0 = Vector((cx, cy, Z0 + hz)); dv = Vector((math.cos(d), math.sin(d), up)) * L; m_ = p0 + dv * .5 + Vector((r.gauss(0, .02), r.gauss(0, .02), r.gauss(0, .015))); e = p0 + dv; m_.z = max(m_.z, Z0 + .006); e.z = max(e.z, Z0 + .006); (pb if k % 5 == 0 else ps).append(([p0, m_, e], r.uniform(.0028, .0052) if k % 5 == 0 else r.uniform(.0011, .0024)))
    mtube('kt_brush_h', ps, m_stalk(), C, 3); mtube('kt_brush_b', pb, m_bark(), C, 4)
    # 稻草把两捆、散稻草
    for i, (x, y, a) in enumerate(((-3.72, 5.95, .3), (-3.52, 5.62, 1.1))):
        P = Piv(f'kt_strw{i}', (x, y, Z0 + .10), (0, PI / 2 - .05, a), C); ps = []
        for k in range(170): b = r.uniform(0, 6.28); d = math.sqrt(r.random()); q = lambda t, w: (w * d * math.cos(b) + r.gauss(0, .006), w * d * math.sin(b) + r.gauss(0, .006), t); ps.append(([q(-.36 + r.uniform(-.05, .05), .105), q(-.05, .050), q(.10, .055), q(.36 + r.uniform(-.06, .06), .125)], .0016))
        P(mtube('kt_strb', ps, m_straw(), C, 3)); P(tube('kt_strt', [(.056 * math.cos(b), .056 * math.sin(b), .02 + .002 * b) for b in np.linspace(0, 12.6, 40)], .004, m_straw(), C, 5))
    ps = []
    for k in range(120): x, y = r.gauss(-3.95, .28), r.gauss(5.35, .35); a = r.uniform(0, 6.28); L = r.uniform(.05, .16); ps.append(([(x, y, Z0 + .003 + r.random() * .006), (x + L * .5 * math.cos(a), y + L * .5 * math.sin(a), Z0 + .005 + r.random() * .008), (x + L * math.cos(a + .2), y + L * math.sin(a + .2), Z0 + .003)], .0013))
    mtube('kt_strf', ps, m_straw(), C, 3); stool(C, (-4.02, 4.80, Z0), 1.25)
    # 灶膛口：两个黑洞、铁门、灰堆；火钳靠在灶后角
    S = Piv('kt_st_back', SC, STH, C)
    for u in (WOK[0][0], WOK[1][0]): P = arch(u, .105, .20, .46, 12); V, F = fill2d(P, [], 0, .05); S(mesh_obj('kt_fmouth', [(p[0], HY + .012, p[1]) for p in V], [f[::-1] for f in F], m_soot(), C, True)); 
    V = []; F = []; N = 30
    for j in range(N + 1):
        for i in range(N + 1): a, b = 2 * i / N - 1, j / N; V.append((a * .62, HY + .02 + b * .42, .105 * max(0, (1 - a * a)) * max(0, 1 - b) ** 1.3 * (.7 + .6 * nz(a * 2.2, b * 2.2, 0, 1., 8)) + .010 * nz(a * 7, b * 7, 0) - .004))
    F = [(j * (N + 1) + i, j * (N + 1) + i + 1, (j + 1) * (N + 1) + i + 1, (j + 1) * (N + 1) + i) for j in range(N) for i in range(N)]; S(mesh_obj('kt_ash', V, F, kplain('kt_ashm', (.21, .20, .185), .95, 0., .5, 30., .003, 90.), C, True))
    P = Piv('kt_tongs', (-3.955, 4.44, Z0), (0, 0, 0), C); m = m_iron(); a, b = Vector((0, 0, .004)), Vector((-.02, -.285, .78))
    for s in (-1, 1): P(tube('kt_tg', [a + Vector((.012 * s, .010 * s, 0)), a.lerp(b, .35) + Vector((.012 * s, .010 * s, 0)), a.lerp(b, .72) + Vector((-.002 * s, 0, 0)), b + Vector((-.030 * s, -.02 * s, 0)), b + Vector((-.036 * s, -.03 * s, .05)), b + Vector((-.012 * s, -.01 * s, .062))], .0042, m, C, 8))
    # 北墙：筛子、旧草帽、蓑衣钩
    bian(C, 'kt_bianN', (-4.72, 6.345, 1.78), (PI / 2 - .05, 0, 0), .33, .05); nail(C, (-4.72, 6.36, 2.08), (0, -1, 0)); bian(C, 'kt_bianN2', (-5.28, 6.34, 1.62), (PI / 2 - .06, 0, .1), .24, .06, m_stake()); nail(C, (-5.28, 6.36, 1.85), (0, -1, 0))

def doorway(C):
    """门洞边：里侧墙上钉子挂围裙、草编拖把头……镜头右沿虚一点的前景"""
    P = Piv('kt_apr', (-2.292, 2.392, 1.86), 0., C); P.e.rotation_euler = (0, 0, PI); o = npz('kt_apron', 'cl_apron', m_cloth('apron', 'apron', dirt=.55, trans=.10), C, (0, 0, 0), (0, 0, 0), 1., 1, .0014); P(o); nail(C, (-2.28, 2.392, 1.865), (-1, 0, 0), .04)
def scrap(C, name, w, h, mat, seed, curl=.004):
    """一小片碎料：边不齐、卷一点"""
    r = random.Random(seed); n = 9; P = [(w * .5 * math.cos(a) * r.uniform(.65, 1.1), h * .5 * math.sin(a) * r.uniform(.65, 1.1)) for a in np.linspace(0, 6.283, n + 1)[:-1]]; V = [(0, 0, curl * .4)] + [(x, y, curl * ((x / w * 2) ** 2) * r.uniform(.5, 1.2)) for x, y in P]
    return mesh_obj(name, V, [(0, i + 1, (i + 1) % n + 1) for i in range(n)], mat, C, True, [(p[0] / w + .5, p[1] / h + .5) for i in range(n) for p in (V[0], V[i + 1], V[(i + 1) % n + 1])])
def crumbs(C):
    """地上：柴屑树皮从灶后一路带到灶前，菜叶碎在菜堆边上，草茎零散，灶后一片灰"""
    r = random.Random(12); lf = m_wilt(); bk = m_bark(); sp = m_split()
    def put(nm, pro, zones, n, sc, tilt=.18):
        pts = []; rots = []
        for _ in range(n):
            x, y, sx, sy = r.choices([z[:4] for z in zones], [z[4] for z in zones])[0]; q = (r.gauss(x, sx), r.gauss(y, sy))
            if not (-5.70 < q[0] < -2.34 and .30 < q[1] < 6.28): continue
            pts.append((q[0], q[1], fz(*q) + .0015)); rots.append((r.uniform(-tilt, tilt), r.uniform(-tilt, tilt), r.uniform(0, 6.28)))
        scatter(nm, pro, pts, C, rots, [r.uniform(*sc) for _ in pts], 7)
    put('kt_cr_bark', [scrap(C, f'kt_crb{i}', r.uniform(.014, .034), r.uniform(.006, .014), bk if i % 2 else sp, i, .004) for i in range(6)], [(-3.72, 4.15, .30, .40, 5), (-3.55, 3.45, .28, .30, 2.4), (-4.00, 2.62, .55, .18, 1.6), (-4.05, 5.0, .5, .6, 6), (-3.2, 2.6, .5, .6, .8)], 420, (.5, 1.5))
    put('kt_cr_leaf', [scrap(C, f'kt_crl{i}', r.uniform(.022, .050), r.uniform(.016, .030), lf, i + 20, .012) for i in range(6)], [(-4.70, 1.60, .25, .16, 5), (-4.25, 1.95, .22, .20, 3), (-4.15, 2.45, .5, .2, 1.4), (-4.6, 1.0, .5, .3, 1)], 46, (.6, 1.4), .35)
    ps = []
    for k in range(210):
        x, y, s_ = r.choice(((-3.75, 4.25, .45), (-3.60, 3.55, .35), (-4.2, 2.55, .55), (-4.0, 5.0, .6), (-4.1, 5.2, .5))); x, y = r.gauss(x, s_), r.gauss(y, s_ * .7); a = r.uniform(0, 6.28); L = r.uniform(.025, .13)
        if not (-5.7 < x < -2.36 and .4 < y < 6.2): continue
        z = fz(x, y) + .003; ps.append(([(x, y, z), (x + L * .5 * math.cos(a), y + L * .5 * math.sin(a), z + r.uniform(0, .008)), (x + L * math.cos(a + r.uniform(-.3, .3)), y + L * math.sin(a + r.uniform(-.3, .3)), z)], r.uniform(.0009, .0017)))
    mtube('kt_cr_straw', ps, m_straw(), C, 3)
    # 灰：灶后角漫出来一片，灶前踩出几块淡的
    for i, (x, y, w, h, a, k) in enumerate(((-3.78, 4.30, 1.3, 1.1, .4, .62), (-4.55, 4.55, 1.6, .9, .4, .75), (-4.0, 2.72, 1.5, .55, .38, .26))): place(grid(f'kt_ashd{i}', w, h, 26, 20, m_ashd(k, i), C, lambda u, v, x=x, y=y, w=w, h=h, a=a: ((u - .5) * w, (v - .5) * h, fz(x + (u - .5) * w * math.cos(a) - (v - .5) * h * math.sin(a), y + (u - .5) * w * math.sin(a) + (v - .5) * h * math.cos(a)) - Z0 + .0011)), (x, y, Z0), (0, 0, a))
    c_, s_ = math.cos(STH), math.sin(STH); pc = st2w(-.02, -.86, 0)
    place(grid('kt_path', 2.5, .74, 46, 18, m_path(), C, lambda u, v: ((u - .5) * 2.5, (v - .5) * .74, fz(pc.x + (u - .5) * 2.5 * c_ - (v - .5) * .74 * s_, pc.y + (u - .5) * 2.5 * s_ + (v - .5) * .74 * c_) - Z0 + .0008)), (pc.x, pc.y, Z0), (0, 0, STH))
@memo
def m_path():
    """灶前站人的地方：油水踩进水泥，发深、磨得有点亮，边上散开"""
    t = KNT('kt_path'); s = t.sep(t.coord('UV')); W = t.coord('World'); n = t.noise(W, 3.6, 8., .66); n2 = t.noise(W, 26., 6., .7); fx = t.math('MULTIPLY', t.rng(s[0], .0, .28), t.rng(s[0], 1., .74)); fy = t.math('MULTIPLY', t.rng(s[1], .0, .42), t.rng(s[1], 1., .62)); a = t.math('MULTIPLY', t.rng(t.math('ADD', t.math('MULTIPLY', fx, fy), t.rng(n, .3, .7, -.40, .40)), .18, .85), t.rng(n2, .28, .62, .55, 1.)); t.set(Base_Color=(.030, .025, .021, 1), Roughness=t.rng(n, .3, .7, .50, .34), Alpha=t.math('MULTIPLY', a, .56)); return t.mat
@memo
def m_wilt():
    t = KNT('kt_wilt'); r = t.objrand(); n = t.noise(t.coord('World'), 60., 4.); col = t.mix(t.rng(n, .35, .65), (.105, .150, .032), (.230, .215, .060)); t.set(Base_Color=col, Roughness=.6); t.translucent(col, .2); return t.mat
@memo
def m_ashd(k, i):
    t = KNT(f'kt_ashd{i}'); s = t.sep(t.coord('UV')); W = t.coord('World'); n = t.noise(W, 4.5, 8., .66); n2 = t.noise(W, 42., 5., .7); q = t.math('SQRT', t.math('ADD', t.math('POWER', t.math('SUBTRACT', t.math('MULTIPLY', s[0], 2.), 1.), 2.), t.math('POWER', t.math('SUBTRACT', t.math('MULTIPLY', s[1], 2.), 1.), 2.))); a = t.math('MULTIPLY', t.rng(t.math('ADD', q, t.rng(n, .3, .7, -.42, .42)), .25, .95, 1., 0.), t.rng(n2, .32, .66, .15, 1.)); t.set(Base_Color=t.mix(n2, (.20, .185, .165), (.34, .325, .30)), Roughness=.95, Specular_IOR_Level=.15, Alpha=t.math('MULTIPLY', a, k)); return t.mat
def steam(C):
    """蒸笼缝里冒的一点热气：朝镜头的软片，只随帧号往上飘"""
    base = st2w(WOK[0][0] + .02, WOK[0][1], 0); n = (Vector((-2.116, 1.762, 0)) - Vector((base.x, base.y, 0))).normalized(); sd = Vector((-n.y, n.x, 0))
    def mat(k, amt, seed):
        t = KNT(f'kt_steam{k}'); t.t.nodes.remove(t.bsdf); s = t.sep(t.coord('UV')); u, v = s[0], s[1]; T = t.t.nodes.new('ShaderNodeValue'); fc = T.outputs[0].driver_add('default_value'); fc.driver.expression = 'frame'; T = T.outputs[0]
        vec = lambda su, sv, vy, vz, o: t.n('ShaderNodeCombineXYZ', X=t.math('ADD', t.math('MULTIPLY', u, su), o), Y=t.math('SUBTRACT', t.math('MULTIPLY', v, sv), t.math('MULTIPLY', T, vy)), Z=t.math('ADD', t.math('MULTIPLY', T, vz), o)).outputs[0]
        n0 = t.noise(vec(.6, 1.1, .0040, .0016, seed), 1.6, 2., .5); c = t.math('ADD', .5, t.math('MULTIPLY', t.math('SUBTRACT', n0, .5), t.math('MULTIPLY', v, 1.5))); hw = t.math('ADD', .085, t.math('MULTIPLY', v, .26)); x = t.math('DIVIDE', t.math('SUBTRACT', u, c), hw); env = t.math('EXPONENT', t.math('MULTIPLY', t.math('MULTIPLY', x, x), -1.)); n1 = t.noise(vec(2.6, 2.4, .0088, .0030, seed + 3), 1.7, 4., .52, 1.3); n2 = t.noise(vec(5.5, 3.2, .0115, .0048, seed + 9), 1.7, 3., .5, .8)
        d = t.math('MULTIPLY', t.rng(n1, .36, .70), t.rng(n2, .25, .65, .45, 1.)); fd = t.math('MULTIPLY', t.rng(v, .0, .10), t.math('POWER', t.math('SUBTRACT', 1., v), 1.35)); eg = t.math('MULTIPLY', t.rng(u, 0., .12), t.rng(u, 1., .88)); al = t.math('MULTIPLY', t.math('MULTIPLY', t.math('MULTIPLY', d, env), t.math('MULTIPLY', fd, eg)), amt, True)
        df = t.n('ShaderNodeBsdfDiffuse', Color=(.86, .87, .88, 1)).outputs[0]; tl = t.n('ShaderNodeBsdfTranslucent', Color=(.86, .87, .88, 1)).outputs[0]; tr = t.n('ShaderNodeBsdfTransparent').outputs[0]
        def mx(f, a, b):
            m = t.t.nodes.new('ShaderNodeMixShader')
            if hasattr(f, 'node'): t.l(f, m.inputs[0])
            else: m.inputs[0].default_value = f
            t.l(a, m.inputs[1]); t.l(b, m.inputs[2]); return m.outputs[0]
        t.l(mx(al, tr, mx(.5, df, tl)), t.out.inputs['Surface']); return t.mat
    for k, (du, dn, w, h, z0, amt, sd_) in enumerate(((.07, .10, .52, .95, 1.085, .34, 0.), (-.12, -.02, .44, .78, 1.095, .26, 5.), (.02, -.14, .60, 1.05, 1.10, .20, 11.))):
        o = Vector((base.x, base.y, 0)) + sd * du + n * dn; ob = grid(f'kt_steam{k}', 1, 1, 8, 10, mat(k, amt, sd_), C, lambda a, b, o=o, w=w, h=h, z0=z0: tuple(o + sd * ((a - .5) * w) + n * (.03 * math.sin(b * 4) + .04 * (a - .5) ** 2) + Vector((0, 0, z0 + b * h)))); ob.visible_shadow = False
def embers(C):
    """左灶膛里剩点炭火：朝下照的小面光，只暖到灶口前一米内的地面、灰堆和近处的柴；强弱只随帧号轻轻晃"""
    p = st2w(WOK[0][0], HY + .060, .40); l = bpy.data.lights.new('kt_ember', 'AREA'); l.shape = 'RECTANGLE'; l.size = .16; l.size_y = .10; l.color = (1., .70, .40); l.spread = math.radians(95); l.energy = .065; fc = l.driver_add('energy'); fc.driver.expression = '.065*(1+.10*sin(frame*.31)*sin(frame*.13+1)+.05*sin(frame*.83+.5))'; o = bpy.data.objects.new('kt_ember', l); link(o, C); d = Vector((-math.sin(STH), math.cos(STH), -1.15)); o.location = p; o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False
def build():
    random.seed(23); C = coll('kitchen'); import time, traceback
    for f in (stove, cupboard, vat, floor_things, wall_w, table, gascorner, fireside, doorway, crumbs, steam, embers):
        t = time.time()
        try: f(C)
        except Exception: print('BUILD kitchen 局部 Error', f.__name__, flush=True); traceback.print_exc()
        print(f'NOTE kitchen.{f.__name__} {time.time() - t:.1f}s', flush=True)
