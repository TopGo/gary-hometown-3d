"""手柄。gamepad(color='bw' 白壳黑边 | 'black' 全黑, c)：平放在桌上，原点在正下方桌面，+Y 是朝着玩家的那边（两只握把朝 +Y）。无品牌，自己设计的外形和键位。"""
from props.kit import *
from mathutils.bvhtree import BVHTree
def mats(color):
    bw = color == 'bw'; return dict(top=PL('gp_wh', lin(218, 215, 206), .46, .14) if bw else PL('gp_bk', (.017, .017, .019), .44, .14), low=PL('gp_lo', (.018, .018, .020), .60, .08, 1.5), btn=PL('gp_btn', (.022, .022, .024), .36, .10), rub=pbr.solid('PR_gp_rub', (.014, .014, .015), .78, 'leather', .012, nor=.8), ring=PLg('gp_ring', (.02, .02, .022), .22), mark=PL('gp_mk', (.50, .045, .035) if bw else (.20, .21, .22), .4, .1), bar=PLg('gp_bar', (.42, .45, .50), .25), hole=M_black())
def body(name):
    d = np.load(f'{ROOT}/scene/props/tex/{name}.npz'); return d['V'], d['F'], d['N']
def raw(name, f, mat):
    V, F, N = body(f); b = bmesh.new(); nl = b.verts.layers.float_vector.new('nrm'); vs = [b.verts.new(v) for v in V]
    for v, q in zip(vs, N): v[nl] = q
    [b.faces.new([vs[i] for i in f]) for f in F]; bmesh.ops.recalc_face_normals(b, faces=b.faces); o = from_bm(name, b, mat, tmp(), True); o['sm'] = 1; return o
def cutz(name, V, F, N, z, ny, up, mat, floor=None):
    """拿一个略斜的平面切开，留一半，切口封上"""
    b = bmesh.new(); nl = b.verts.layers.float_vector.new('nrm'); vs = [b.verts.new(v) for v in V];
    for v, q in zip(vs, N): v[nl] = q
    [b.faces.new([vs[i] for i in f]) for f in F]; bmesh.ops.recalc_face_normals(b, faces=b.faces); n = Vector((0, ny, 1)).normalized(); r = bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=(0, 0, z), plane_no=n, clear_inner=up, clear_outer=not up); ed = [e for e in r['geom_cut'] if isinstance(e, bmesh.types.BMEdge)]; nf = set(b.faces); bmesh.ops.holes_fill(b, edges=ed, sides=0); bmesh.ops.split(b, geom=[f for f in b.faces if f not in nf])
    if floor is not None: r = bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=(0, 0, floor), plane_no=(0, 0, 1), clear_inner=True); nf = set(b.faces); bmesh.ops.holes_fill(b, edges=[e for e in r['geom_cut'] if isinstance(e, bmesh.types.BMEdge)], sides=0); bmesh.ops.split(b, geom=[f for f in b.faces if f not in nf])
    o = from_bm(name, b, mat, tmp(), True); o['sm'] = 1; return o
def make(color):
    m = mats(color); k = Kit(); V, F, N = body('gamepad_body'); T = BVHTree.FromPolygons([Vector(v) for v in V], [tuple(f) for f in F]); k.add(cutz('gp_top', V, F, N, .02310, -.05, True, m['top'])); k.add(cutz('gp_low', V, F, N, .02290, -.05, False, m['low'])); W = V - N * .0008; b = cutz('gp_gap', W, F, N, .0248, -.05, False, m['hole'], .0190); k.add(b)
    def on(x, y, dz=0., tilt=1.):
        """贴在机身顶面 (x,y) 处，法向立着"""
        h = T.ray_cast(Vector((x, y, .1)), Vector((0, 0, -1))); n = Vector((0, 0, 1)).lerp(h[1] if h[1].z > 0 else -h[1], tilt).normalized(); return Matrix.Translation(h[0] + n * dz) @ n.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    # 两根摇杆：凹窝、球座、杆、带滚花边的帽
    well = lathe('gp_well', [(.0150, -.0040), (.0150, .0009), (.0143, .0015), (.0134, .0013), (.0126, .0006), (.0100, .0003), (0, .0003)], 48, m['ring'], tmp()); dome = lathe('gp_dome', [(.0110, .0002), (.0098, .0009), (.0072, .0022), (.0040, .0028), (.0034, .0050), (.0034, .0075)], 32, m['rub'], tmp())
    cap = lathe('gp_cap', [(.0030, .0056), (.0068, .0060), (.0086, .0066), (.0093, .0074), (.0095, .0084), (.0092, .0094), (.0085, .0099), (.0076, .0097), (.0066, .0089), (.0040, .0083), (0, .0081)], 40, m['rub'], tmp()); kn = bx('gp_kn', (.0004, .0012, .0022), (0, 0, 0), mat=m['rub'], bev=0)
    for x, y, tl in ((-.0440, .0260, (.03, .05)), (.0225, .0045, (-.06, .02))): B = on(x, y, 0, .5); k.add(well, B); k.add(dome, B); C_ = B @ X((0, 0, 0), (tl[0], tl[1], 0)); k.add(cap, C_); k.add(kn, *[C_ @ X((.0095 * math.cos(a), .0095 * math.sin(a), .0084), (0, 0, a)) for a in np.linspace(0, 2 * PI, 30, endpoint=False)])
    # 四个面键：记号是一到四个点
    fb = lathe('gp_fb', [(.0046, -.002), (.0046, .0012), (.0043, .0019), (.0036, .0023), (0, .0025)], 28, m['btn'], tmp()); rg = lathe('gp_fr', [(.0056, -.001), (.0056, .0002), (.0052, .0004), (.0049, .0002), (.0048, -.001)], 28, m['hole'], tmp()); dt = cyl('gp_dt', .00062, .0002, mat=m['mark'], bev=0, seg=10)
    for i, a in enumerate((-PI / 2, 0, PI / 2, PI)):
        B = on(.0440 + .0108 * math.cos(a), .0265 + .0108 * math.sin(a), 0, .6); k.add(fb, B); k.add(rg, B); k.add(dt, *[B @ X((x, y, .00235)) for x, y in ([(0, 0)], [(-.001, 0), (.001, 0)], [(-.0011, -.0008), (.0011, -.0008), (0, .0011)], [(-.001, -.001), (.001, -.001), (-.001, .001), (.001, .001)])[i]])
    # 十字键：一整块带斜面
    B = on(-.0225, .0045, 0, .5); k.add(lathe('gp_dw', [(.0142, -.0030), (.0142, .0008), (.0134, .0012), (.0126, .0008), (.0112, .0003), (0, .0003)], 44, m['ring'], tmp()), B); ww, ll = .0036, .0108; cr = np.array([(ww, ww), (ww, ll), (-ww, ll), (-ww, ww), (-ll, ww), (-ll, -ww), (-ww, -ww), (-ww, -ll), (ww, -ll), (ww, -ww), (ll, -ww), (ll, ww)]); o = slab('gp_dp', cr, -.001, .0034, m['btn'], (0, .0007), 3); k.add(o, B); k.add(lathe('gp_dc', [(.0026, .0035), (.0022, .0033), (0, .0031)], 20, m['btn'], tmp()), B)
    # 中间：两颗小键、一颗圆键、状态灯
    for s in (-1, 1): k.add(slab('gp_sb', rr(.0068, .0036, .0017, 5), -.001, .0011, m['btn'], (0, .0005), 3), on(s * .0125, .0300, 0, .6) @ X((0, 0, 0), (0, 0, -s * .25)))
    k.add(lathe('gp_hm', [(.0060, -.001), (.0060, .0004), (.0055, .0008), (.0050, .0007), (.0048, .0004), (0, .0006)], 32, m['ring'], tmp()), on(0, .0195, 0, .6)); k.add(slab('gp_hs', rr(.0040, .0040, .0008, 3), .0004, .0008, m['mark'], 0), on(0, .0195, 0, .6) @ X((0, 0, 0), (0, 0, PI / 4))); ld = cyl('gp_ld', .0006, .0003, mat=m['bar'], bev=0, seg=10); k.add(ld, *[on(-.0045 + i * .003, .0105, 0, .6) for i in range(4)])
    # 肩键、扳机
    LB, LT = raw('gp_lb', 'gamepad_lb', m['btn']), raw('gp_lt', 'gamepad_lt', m['btn'])
    for s in (-1, 1):
        MR = X(s=(s, 1, 1)); k.add(LB, MR); k.add(LT, MR); k.add(screw('gp_sc', .0024, M_screw()), X((s * .0660, -.0350, .0048), (PI, 0, 0)))
    k.add(slab('gp_pt', rr(.0125, .0062, .0020, 5), 0, .0010, m['ring'], (0, .0004)), X((0, .0428, .0275), (-PI / 2, 0, 0))); k.add(slab('gp_ph', rr(.0092, .0033, .0012, 5), .0008, .0012, m['hole'], 0), X((0, .0428, .0275), (-PI / 2, 0, 0)))
    if color == 'black': k.add(slab('gp_br', rr(.030, .0036, .0016, 5), 0, .0008, m['bar'], (0, .0003)), X((0, .0428, .0205), (-PI / 2, 0, 0)))
    z = float(cloud(k)[:, 2].min()); k.L = [(o, X((0, 0, -z)) @ M) for o, M in k.L]; return k
def gamepad(color='bw', c=None): return inst('gamepad_' + color, lambda: make(color), c)
