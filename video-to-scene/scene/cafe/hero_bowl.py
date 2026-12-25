"""一桶吃了一半的泡面：bowl(c) 空物体，原点在桶底正中。+X 是镜头右手，+Y 是往里；盖子掀在左后方，叉子靠在右后沿。"""
from cafe.hero_kit import *
HB, RB_, RT = .1000, .0525, .0710      # 高、底半径、口半径
Rz = lambda z: RB_ + (RT - RB_) * z / HB
SOUP = .0740; PXA = lambda x, y: (x / 2048, 1 - y / 2048)
def M(): return pbr.own('hero_bowl', T_ + 'bowl', 1.) if has('bowl') else pbr.solid('hero_bowl0', (.8, .8, .78), .4, 'paper')
def M_nd():
    m = pbr.own('SH_hero_noodle', T_ + 'bits', 1., spec=.5) if has('bits') else pbr.solid('SH_hero_noodle0', (.85, .62, .30), .3); m['through'] = .20; return m
def M_fork():
    m = pbr.own('SH_hero_fork', T_ + 'bits', 1., spec=.5) if has('bits') else pbr.solid('SH_hero_fork0', (.82, .76, .36), .35); m['through'] = .30; return m
def M_bit(): return pbr.own('hero_bits', T_ + 'bits', 1.) if has('bits') else pbr.solid('hero_bits0', (.2, .3, .05), .4)
def oval(r, z, a):
    """纸桶不是正圆：手捏过一下，口沿有点椭；泡软的一侧鼓一点"""
    k = z / HB; return r * (1 + .010 * k * math.cos(2 * (a - .5)) + .004 * k * math.cos(3 * a + 1)) - .0014 * k * math.exp(-((a - 5.6) / .16) ** 2) - .0010 * k * math.exp(-((a - 3.5) / .12) ** 2) + .0006 * math.exp(-((z - .03) / .02) ** 2) * math.cos(a * 2 + 2)
def shell(k):
    m = M(); th = .0009; n = 14; Z = np.linspace(0, .0975, n)
    k.add(rev('bw_out', [(Rz(z), z) for z in Z], lambda i, u: PXA(2 + 2044 * u, 478 - 476 * i / (n - 1)), m, 112, oval, a0=math.radians(75)))
    # 卷边：从外壁往外翻一圈再收到内壁
    c, r = (RT + .00085, HB - .0008), .00185; ring = [(c[0] + r * math.cos(a), c[1] + r * .92 * math.sin(a)) for a in np.linspace(math.radians(-150), math.radians(195), 14)]; ring[0] = (Rz(.0975), .0975)
    k.add(rev('bw_rim', ring, lambda i, u: PXA(2 + 2044 * u, 484 + 9 * i / 13), m, 112, oval))
    zi = np.linspace(.0990, .0065, 15); k.add(rev('bw_in', [ring[-1]] + [(Rz(z) - th, z) for z in zi[1:]] + [(Rz(.0065) - .003, .0060), (.020, .0058), (.0, .0058)], lambda i, u: PXA(2 + 2044 * u, 482 + 392 * min(1, (HB - (zi[i] if i < 15 else .0065)) / .0935)), m, 112, oval, flip=False))
    k.add(rev('bw_foot', [(Rz(0), 0), (Rz(0) - .0010, .0), (Rz(.006) - .0012, .0058), (0, .0062)], lambda i, u: PXA(2 + 2044 * u, 486), m, 64))
def soup(k):
    r1 = Rz(SOUP) - .0009; R_ = [(0, 0)] + [(r1 * q, 0) for q in (.3, .6, .85, .95, .985)] + [(r1, .0009)]; P = np.zeros((len(R_), 97, 3)); U = np.zeros((len(R_), 97, 2))
    for i, (r, dz) in enumerate(R_):
        for j in range(97): a = 2 * PI * j / 96; q = oval(r, SOUP, a) if r else 0; x, y = q * math.cos(a), q * math.sin(a); P[i, j] = (x, y, SOUP + dz + .00025 * nz(x * 60, y * 60)); U[i, j] = PXA(1010 + 640 * (.5 + x / .1335), 888 + 640 * (.5 - y / .1335))
    P[:, -1] = P[:, 0]; o = weld(gridmesh('bw_soup', P, U, M())); k.add(o)
def noodles():
    d = np.load(f'{ROOT}/scene/{T_}noodle.npz'); U = d['UV'].astype('f8'); U = np.column_stack([U[:, 0], .5 + .5 * np.clip(U[:, 1], .01, .99)]); k = Kit(); o = mesh_obj('bw_nd', d['V'].astype('f8'), d['F'], M_nd(), tmp(), True, U); o['keep'] = 1; round_n(o, d['NR']); k.add(o); return k, d['H']
def cell(i, u=.5, v=.5): return PXB(512 + (i % 4) * 128 + 14 + 100 * u, 256 + (i // 4) * 128 + 14 + 100 * v)
def PXB(x, y): return x / 1024, 1 - y / 512
def tint(o, i, rg, w=.35):
    """把一个小块的 UV 压进第 i 个色块里"""
    l = o.data.uv_layers['UVMap']; q = np.empty(len(l.data) * 2, 'f'); l.data.foreach_get('uv', q); q = q.reshape(-1, 2); q = (q - q.min(0)) / (np.ptp(q, 0) + 1e-6) * w; a, b = rg.uniform(0, 1 - w, 2); c = np.array([cell(i, a + p[0], b + p[1]) for p in q]); l.data.foreach_set('uv', c.astype('f').ravel()); return o
def ringlet(rg, i, r, h, w=.0007):
    """一截葱：小圈，切口有点扁"""
    o = lathe('bw_sc', [(r - w, 0), (r - w * .3, -.0001), (r, .0002), (r, h - .0002), (r - w * .3, h + .0001), (r - w, h), (r - w, 0)], 12, M_bit(), tmp()); return tint(o, i, rg)
def chunk(rg, i, s):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    for v in bm.verts: v.co = Vector((v.co.x * s[0], v.co.y * s[1], v.co.z * s[2])) * (1 - .22 * (v.co.length > .6)) + Vector(rg.normal(0, .07, 3) * min(s))
    return tint(from_bm('bw_ch', bm, M_bit(), tmp(), True), i, rg)
def garnish(k, H):
    rg = np.random.default_rng(21); n = H.shape[0]; hz = lambda x, y: float(H[int(np.clip(round(y / .002 + n / 2), 0, n - 1)), int(np.clip(round(x / .002 + n / 2), 0, n - 1))]); top = lambda x, y: max(SOUP, hz(x, y))
    for q in range(46):
        a, r = rg.uniform(0, 6.28), .060 * math.sqrt(rg.random()); x, y = r * math.cos(a) - .002, r * math.sin(a) - .002; z = top(x, y); R_ = Euler((rg.normal(0, .5), rg.normal(0, .5), rg.uniform(0, 6.28))); t = rg.random()
        if t < .52: o = ringlet(rg, 0 if rg.random() < .72 else 5, rg.uniform(.0014, .0027), rg.uniform(.0010, .0032)); z += -.0002; k.add(o, Matrix.Translation((x, y, z)) @ R_.to_matrix().to_4x4() @ X(s=(1, rg.uniform(.55, 1), 1)))
        elif t < .70: k.add(chunk(rg, 2, (.0030, .0026, .0022)), Matrix.Translation((x, y, z + .0005)) @ R_.to_matrix().to_4x4())
        elif t < .84: k.add(chunk(rg, 1, (.0065, .0040, .0006)), Matrix.Translation((x, y, z + .0004)) @ R_.to_matrix().to_4x4())
        elif t < .92: k.add(chunk(rg, 3, (.0058, .0050, .0042)), Matrix.Translation((x, y, z + .0008)) @ R_.to_matrix().to_4x4())
        else: k.add(chunk(rg, 4, (.0026, .0016, .0005)), Matrix.Translation((x, y, z + .0004)) @ R_.to_matrix().to_4x4())
    # 贴在内壁上的几片
    for a, z, i, s in ((1.95, .0885, 1, (.0036, .0026, .0005)), (1.72, .0850, 1, (.0030, .0022, .0005)), (1.80, .0820, 0, (.0024, .0019, .0005)), (.62, .0885, 4, (.0022, .0010, .0004)), (.35, .083, 4, (.0024, .0009, .0004)), (2.9, .0835, 0, (.0030, .0020, .0005)), (3.6, .086, 2, (.0024, .0016, .0008)), (5.2, .0835, 0, (.0030, .0024, .0005))):
        r = oval(Rz(z) - .0011, z, a); k.add(chunk(rg, i, s), basis((r * math.cos(a), r * math.sin(a), z), (-math.sin(a), math.cos(a), rg.uniform(-.8, .8)), (-math.cos(a), -math.sin(a), .18)))
def fork(k):
    """淡黄色塑料叉：四齿、窄脖子、宽柄圆头，柄中间有折叠扣的台阶"""
    m = M_fork(); uv = lambda a, b: (a / 2, .02, b / 2, .48); L = np.concatenate([np.linspace(0, .100, 32), .112 - .0115 * np.cos(np.linspace(0, PI / 2, 12)[1:]) ** 1.3])      # 0 = 叉头根部（齿缝处），.112 = 柄尾
    w = np.interp(L, [0, .006, .013, .021, .030, .048, .0505, .0515, .075, .100, .104, .107, .1095, .1112, .112], [.0235, .0240, .0215, .0125, .0078, .0072, .0072, .0098, .0106, .0116, .0111, .0098, .0076, .0046, .0008]); th = np.interp(L, [0, .02, .05, .052, .1, .112], [.0013, .0021, .0026, .0032, .0028, .0016]); cb = np.interp(L, [0, .012, .026, .05], [.0022, .0024, .0006, 0]); z = np.interp(L, [0, .010, .022, .034, .055, .112], [-.0058, -.0056, -.0030, -.0004, .0010, .0002])
    P = np.column_stack([L, 0 * L, z]); P[:, 2] = np.convolve(np.pad(P[:, 2], 3, 'edge'), np.ones(7) / 7, 'valid'); k2 = Kit(); k2.add(strip('fk_h', P, w, th, m, uv(.22, 1.), camber=cb, n=14, pw=3.4))
    k2.add(strip('fk_rib', P[8:26] - np.array([0, 0, .0016]), np.full(18, .0022), np.full(18, .0014), m, uv(.45, .8), n=8))
    for i in range(4):      # 齿：根宽尖窄，往前微微上翘
        y0 = (i - 1.5) * .0063; t = np.linspace(0, 1, 9); p = np.column_stack([.004 - .029 * t, y0 * (1 + .03 * t), -.0050 + .0014 * (abs(i - 1.5) > 1) * (1 - t * .4) + .0044 * t ** 2.2]); k2.add(strip('fk_t', p, np.interp(t, [0, .15, .9, 1], [.0052, .0040, .0026, .0010]), np.interp(t, [0, .9, 1], [.0016, .0013, .0007]), m, uv(.20, 0.), n=8))
    a = math.radians(37); lean = Vector((oval(RT, HB, a) * math.cos(a), oval(RT, HB, a) * math.sin(a), HB + .0034)); tip = Vector((-.0080, -.0080, .0800)); d = (lean - tip).normalized(); k.merge(k2, basis(tip + d * .0140, d, (-.42, -.62, .70)))
RL = .0722; HN = math.radians(133); HH = .046      # 盖子半径、折痕朝向、折痕离中心多远
def lid(k):
    """掀开的铝箔纸盖：折痕那边还粘着，往外翻卷，角上有撕的小舌头。先在平的盖子上取点 (s,t)，再弯"""
    m = M(); n_ = np.array([math.cos(HN), math.sin(HN)]); e_ = np.array([-n_[1], n_[0]]); tabA = .50      # 舌头在掀开那边的方位（相对折痕反方向，弧度）
    def Rb(a): return RL + .0145 * math.exp(-(abs((a - tabA + PI) % (2 * PI) - PI) / .125) ** 6) + .0004 * nz(a * 9, 3.)      # a：离掀开方向（-n）的角
    T = HH + RL + .004; NT, NS = 34, 40; Pt = np.zeros((NT + 1, NS + 1, 2)); TT = np.zeros(NT + 1)
    inside = lambda s, t: math.hypot(s, t - HH) <= Rb(math.atan2(s, t - HH))
    tmax = max(t for t in np.linspace(HH, T + .02, 400) if any(inside(s, t) for s in np.linspace(-.05, .05, 81)))
    for i in range(NT + 1):
        t = tmax * math.sin(PI / 2 * (i / NT) ** .92) - (1e-5 if i == NT else 0); ss = np.linspace(-.09, .09, 1441); ok = [s for s in ss if inside(s, t)]; ok = ok or [0.]; a, b = min(ok), max(ok); TT[i] = t
        for j in range(NS + 1): Pt[i, j] = (a + (b - a) * j / NS, t)
    # 弯：离折痕越远越往外翻，舌头那角卷得更厉害
    SQ = .74; KT, KA = np.array([0, .006, .022, .045, .070, .095, .125]), np.radians([52, 80, 102, 126, 148, 164, 174])      # SQ：盖子掀起来那截略短
    ph = lambda s, t: float(np.interp(t, KT, KA)) + math.radians(12) * (t / .118) * (-s / .06) + math.radians(14) * math.exp(-((s + .050) / .018) ** 2 - ((t - .085) / .025) ** 2) - math.radians(9) * math.exp(-((s - .045) / .02) ** 2 - ((t - .05) / .03) ** 2)
    Q = np.zeros((NT + 1, NS + 1, 3)); N_ = np.zeros_like(Q); fine = 6
    for j in range(NS + 1):
        x, z = HH, 0.; tp = 0.
        for i in range(NT + 1):
            s, t = Pt[i, j]
            for q in range(fine): tq = tp + (t - tp) * (q + .5) / fine; a = ph(s, tq); dt = (t - tp) / fine * SQ; x -= math.cos(a) * dt; z += math.sin(a) * dt
            tp = t; a = ph(s, t); fade = min(1, t / .012); cr = .0010 * fade * (1 - 2 * abs(nz(s * 45 + 9, t * 30, 2.))) + .0005 * fade * nz(s * 120, t * 85, 5.) + .0026 * fade * nz(s * 17, t * 15, 8.); sag = -.007 * (s / .07) ** 2 * smooth(.01, .07, t); nn = math.sin(a), math.cos(a)      # 朝里的法线（n 方向, z）
            x2, z2 = x - nn[0] * (cr - sag), z - nn[1] * (cr - sag) * 1.; Q[i, j] = (*(n_ * x2 + e_ * s), z2 + HB + .0012)
    uvL = lambda box_, s, t: PXA(box_[0] + box_[2] * (.5 + s / .150), box_[1] + box_[2] * (.5 + (t - HH) / .150)); Bi, Bo = (4, 888, 1000), (1656, 888, 388)
    Ui = np.array([[uvL(Bi, *Pt[i, j]) for j in range(NS + 1)] for i in range(NT + 1)]); Uo = np.array([[uvL(Bo, -Pt[i, j][0], 2 * HH - Pt[i, j][1]) for j in range(NS + 1)] for i in range(NT + 1)])
    g = lambda A, ax: np.gradient(A, axis=ax); nn = np.cross(g(Q, 1), g(Q, 0)); nn /= np.linalg.norm(nn, axis=2, keepdims=True) + 1e-12
    a = gridmesh('ld_in', Q, Ui, m); b = gridmesh('ld_out', Q + nn * .00022, Uo, m, True); c2 = gridmesh('ld_out2', Q - nn * .00022, Uo, m, True)
    # 判断哪边是外面：外面朝 -法线(离桶心远)
    out = n_ @ nn[NT // 2, NS // 2][:2]; use, drop = (b, c2) if out > 0 else (c2, b); bpy.data.objects.remove(drop); a['keep'] = use['keep'] = 1
    if out > 0: a.data.flip_normals()
    else: use.data.flip_normals()
    k.add(a); k.add(use)
    # 还粘在桶沿上的那一弯
    NA = 40; am = math.acos(HH / RL); P = np.zeros((4, NA + 1, 3)); U = np.zeros((4, NA + 1, 2))
    for j in range(NA + 1):
        q = (j / NA * 2 - 1) * am; e = np.array([RL * 1.028 * math.cos(q), RL * 1.028 * math.sin(q)]); h0 = np.array([HH, HH * math.tan(am) * (j / NA * 2 - 1)])
        for i in range(4): f = (0, .4, .93, 1.)[i]; p = h0 + (e - h0) * f; P[i, j] = (*(n_ * p[0] + e_ * p[1]), HB + .0012 + (-.0014 if i == 3 else .0004 * nz(p[1] * 60, p[0] * 60) * (i == 1))); U[i, j] = uvL(Bo, -p[1], 2 * HH - (HH - (p[0] - HH)) if 0 else HH + p[0])
    o = gridmesh('ld_seal', P, U, m); k.add(o)
def bowl(c=None, plain=False):
    """plain=True 不带盖子和叉子（拿来给包装拍照片用）"""
    def make():
        a = Kit(); shell(a); soup(a); plain or lid(a); n, H = noodles(); b = Kit(); garnish(b, H); f = Kit(); fork(f); return dict(cup=a, noodle=n, bits=b) if plain else dict(cup=a, noodle=n, bits=b, fork=f)
    return inst('hero_bowl' + 'p' * plain, make, c, I4)
