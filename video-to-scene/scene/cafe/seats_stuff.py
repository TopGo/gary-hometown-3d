"""桌上的零碎（全部共享网格）。每个函数返回空物体，原点在接触桌面的中心。局部 +Y 朝人。贴图都在 tex/seats/stuff 图集里。"""
from cafe.seats_kit import *
from props import lcd
R_ = SL.ST_
def M(n='stuff', **k): return pbr.own('CF_' + n, T_ + 'stuff', 1., **k) if has('stuff') else pbr.solid('CF_' + n, (.5, .4, .3), .5, 'paper')
def uvr(ob, f, rect):
    """f(co)->(u,v) 0–1，落到图集的 rect"""
    u0, v0, u1, v1 = SL.uvrect(rect); me = ob.data; l = me.uv_layers['UVMap']; co = [f(v.co) for v in me.vertices]
    for lp in me.loops: u, v = co[lp.vertex_index]; l.data[lp.index].uv = (u0 + (u1 - u0) * min(1, max(0, u)), v0 + (v1 - v0) * min(1, max(0, v)))
    return ob
def flat(name, w, h, rect, mat=None, z=.0008, fn=None, nx=1, ny=1, back=None):
    """一张薄片（纸、贴纸、鼠标垫）：双面"""
    m = mat or M(); u0, v0, u1, v1 = SL.uvrect(rect); V = []; U = []; F = []
    for j in range(ny + 1):
        for i in range(nx + 1): a, b = i / nx, j / ny; x, y = (a - .5) * w, (b - .5) * h; V.append(fn(x, y) if fn else (x, y, z)); U.append((u0 + (u1 - u0) * a, v0 + (v1 - v0) * b))
    q = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]; return keep(mesh_obj(name, V, q, m, tmp(), True, [U[t] for f in q for t in f]))
def band(name, prof, rect, seg=28, mat=None, turns=1.):
    """绕一圈的标签：prof=[(r,z)…] 从下到上"""
    u0, v0, u1, v1 = SL.uvrect(rect); L = np.concatenate([[0], np.cumsum([math.dist(a, b) for a, b in zip(prof, prof[1:])])]); L /= L[-1]; V = [(r * math.cos(2 * PI * k / seg), r * math.sin(2 * PI * k / seg), z) for r, z in prof for k in range(seg)]; F = []; U = []
    for i in range(len(prof) - 1):
        for k in range(seg): k2 = (k + 1) % seg; F.append((i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k)); U += [(u0 + (u1 - u0) * a / seg, v0 + (v1 - v0) * L[b]) for a, b in ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))]
    return keep(mesh_obj(name, V, F, mat or M(), tmp(), True, U))
def pet(): return pbr.glass('GL_pet', (.80, .84, .83), .08, 1.18)
def _bottle(kind):
    fill, liq, cap = dict(tea=(.62, (.62, .20, .035), (.80, .78, .74)), orange=(.93, (.46, .42, .10), (.05, .25, .08)), water=(.30, None, (.05, .16, .45)), low=(.12, (.55, .16, .03), (.80, .30, .05)))[kind]; k = Kit(); g = pet()
    P = [(.004, .006), (.018, .004), (.0265, .0), (.0305, .003), (.0318, .009), (.0318, .030), (.0305, .034), (.0305, .037), (.0318, .041), (.0318, .046), (.0305, .050), (.0305, .118), (.0318, .122), (.0318, .134), (.0300, .150), (.0225, .172), (.0150, .186), (.0128, .192), (.0128, .197), (.0150, .198), (.0150, .200), (.0126, .201), (.0126, .212)]; I = [(max(.002, r - .0007), z + (.0008 if z < .01 else 0)) for r, z in (P[::-3] if (len(P) - 1) % 3 == 0 else P[::-3] + P[:1])]; S = lathe('bt', P + I, 20, g, tmp()); k.add(S)
    zt = .010 + .175 * fill
    if liq:
        Q = [(r - .0010, z + .0012) for r, z in P if z < zt - .004]; rt = float(np.interp(zt, [z for r, z in P[3:]], [r for r, z in P[3:]])) - .0010; k.add(lathe('bt_l', [(0, .0072)] + Q + [(rt, zt), (0, zt)], 24, pbr.glass('GL_liq_' + kind, liq, .0, 1.30), tmp()))
    elif kind == 'water': k.add(lathe('bt_l', [(0, .0072)] + [(r - .0010, z + .0012) for r, z in P if z < zt - .004] + [(.0295, zt), (0, zt)], 24, pbr.glass('GL_liq_w', (.96, .98, .985), .0, 1.30), tmp()))
    k.add(band('bt_lb', [(.0312, .051), (.0312, .084), (.0312, .117)], R_['tea' if kind == 'low' else kind], 28)); c = PL('cap_' + kind, cap, .45, .1); k.add(lathe('bt_c', [(.0148, .200), (.0148, .213), (.0140, .2165), (.0100, .2172), (0, .2172)], 28, c, tmp())); r = bx('bt_r', (.0010, .0011, .011), (0, 0, 0), mat=c, bev=0); k.add(r, *[X((.0150 * math.cos(a), .0150 * math.sin(a), .2068), (0, 0, a)) for a in np.linspace(0, 2 * PI, 18, endpoint=False)]); return k
def bottle(kind, c): return inst('cf_bottle_' + kind, lambda: _bottle(kind), c, I4)
def _can():
    k = Kit(); al = pbr.solid('CF_al', (.62, .62, .62), .32, 'brushed', .1, metal=1.); k.add(band('cn', [(.0262, .010), (.0262, .070), (.0262, .124)], R_['can'], 28, M('stuffm', metal=1.))); k.add(lathe('cn_b', [(0, .006), (.018, .004), (.021, .0), (.0235, .0015), (.0262, .010)], 28, al, tmp()), I4); k.add(lathe('cn_t', [(.0262, .124), (.0240, .131), (.0248, .1325), (.0244, .1335), (.0228, .1325), (.0225, .1295), (0, .1295)], 28, al, tmp())); k.add(slab('cn_tb', rr(.012, .020, .005, 4, 0, .002), .1302, .1310, al, .0002), I4); k.add(cyl('cn_h', .0075, .0006, (0, -.012, .1298), mat=M_black(), seg=16)); return k
def can(c): return inst('cf_can', _can, c, I4)
def _cup(i, open_):
    k = Kit(); prof = [(.0555, .001), (.0580, .010), (.0680, .060), (.0765, .104)]; w = pbr.solid('CF_wpap', (.78, .76, .71), .7, 'paper', .2)
    k.add(band('cp', prof, R_['cup%d' % i], 40)); k.add(lathe('cp_r', [(.0550, .0), (.0555, .001)], 40, w, tmp())); k.add(lathe('cp_rim', [(.0765, .104), (.0785, .1045), (.0792, .1062), (.0785, .1080), (.0765, .1084), (.0752, .1070), (.0744, .100)] + ([(.0665, .058), (.0600, .026), (0, .024)] if open_ else [(.0740, .098)]), 40, w, tmp()))
    if not open_:
        fn = lambda x, y: (x, y, .1086 + .0022 * (1 - min(1, math.hypot(x, y) / .078) ** 2) + .0010 * noise.noise(Vector((x * 40, y * 40, i)))); N = 40; V = [fn(0, 0)]; F = []; u0, v0, u1, v1 = SL.uvrect(R_['lid%d' % i]); U = []; rs = (.02, .04, .06, .0772, .0800)
        for r in rs: V += [(*fn(r * math.cos(2 * PI * q / N), r * math.sin(2 * PI * q / N))[:2], fn(r * math.cos(2 * PI * q / N), r * math.sin(2 * PI * q / N))[2] - (.0030 if r > .079 else 0)) for q in range(N)]
        for q in range(N): F.append((0, 1 + q, 1 + (q + 1) % N))
        for a in range(len(rs) - 1):
            for q in range(N): F.append((1 + a * N + q, 1 + (a + 1) * N + q, 1 + (a + 1) * N + (q + 1) % N, 1 + a * N + (q + 1) % N))
        o = mesh_obj('cp_lid', V, F, M('stuffl', spec=.6), tmp(), True); uvr(o, lambda p: (.5 + p.x / .162, .5 + p.y / .162), R_['lid%d' % i]); k.add(keep(o)); f = PL('fork', (.72, .66, .42), .35, .1, nor=.5); k.add(loft('cp_f', [(-.010, -.050, .1135), (.0, -.010, .1145), (.012, .035, .1140), (.016, .055, .1120)], [(.006, .0022), (.006, .0022), (.011, .0020), (.016, .0014)], f, 8))
    else:
        k.add(lathe('cp_s', [(0, .043), (.0635, .043)], 40, pbr.solid('CF_soup', (.23, .055, .012), .10, 'scratch', .3, nor=.2, coat=.6), tmp())); nd = PL('noodle', (.62, .42, .16), .35, .06); rg = random.Random(5)
        for j in range(16): a = rg.random() * 6.28; r = rg.uniform(.01, .045); P = [(r * math.cos(a) + .010 * math.sin(t * 5 + j), r * math.sin(a) + (t - .5) * .05, .0425 + .004 * math.sin(t * 7 + a)) for t in np.linspace(0, 1, 7)]; k.add(tube('nd', [q for q in P if math.hypot(q[0], q[1]) < .060] or P[:3], .0011, nd, tmp(), 4, sub=2))
        k.add(loft('cp_f', spline([(.030, .010, .046), (.048, .028, .080), (.066, .044, .112), (.092, .066, .155)], 2), [(.016, .0014), (.014, .0018), (.009, .002), (.0065, .0024), (.006, .0024), (.007, .0024), (.007, .002)], PL('fork', (.72, .66, .42), .35, .1, nor=.5), 8))
        N, m_ = 36, 11; L_ = []; fo = pbr.solid('CF_foilw', (.74, .74, .72), .34, 'scratch', .12, metal=.35, nor=.8, spec=.6)      # 撕开的盖子：后沿连着桶口，往上翻、边上卷；里面铝箔，外面印花
        for sd in (0, 1):
            V = []; F = []
            for a in range(m_):
                r = .077 * a / (m_ - 1)
                for q in range(N):
                    t = 2 * PI * q / N; x, y = r * math.cos(t), r * math.sin(t); h = (y + .077) / .154; b = 1.95 * h ** .8 + .55 * max(0, h - .6) ** 1.5 * (1 + abs(x) * 9); R0 = .154 / 2.2; y2 = -.0755 - .012 * math.sin(min(b, PI)) - R0 * .42 * (1 - math.cos(b)) * .55 + .030 * max(0, h - .7) ** 1.3; z2 = .1068 + R0 * 1.55 * math.sin(min(b, 1.75) * .88) * (1 - .10 * (x / .077) ** 2); wv = .0022 * noise.noise(Vector((x * 45, y * 38, 3.1))) + .0016 * math.sin(x * 95 + y * 30) * h; V.append((x * (1 - .06 * h), y2 + wv - .0005 * sd, z2 + wv * .5))
            F = [(a * N + q, (a + 1) * N + q, (a + 1) * N + (q + 1) % N, a * N + (q + 1) % N) for a in range(m_ - 1) for q in range(N)]; o = mesh_obj('cp_l%d' % sd, V, F if not sd else [f[::-1] for f in F], fo if not sd else M('stuffl', spec=.6), tmp(), True)
            if sd: u0, v0, u1, v1 = SL.uvrect(R_['lid%d' % i]); l = o.data.uv_layers['UVMap']; [setattr(l.data[lp.index], 'uv', (u0 + (u1 - u0) * (.5 - .5 * (lp.vertex_index // N) / (m_ - 1) * .98 * math.cos(2 * PI * (lp.vertex_index % N) / N)), v0 + (v1 - v0) * (.5 + .5 * (lp.vertex_index // N) / (m_ - 1) * .98 * math.sin(2 * PI * (lp.vertex_index % N) / N)))) for lp in o.data.loops]
            k.add(keep(o))
    return k
def cup(i, c, open_=False): return inst(f'cf_cup{i}{int(open_)}', lambda: _cup(i, open_), c, I4)
def _tissue(seed, r=.034, sub=3):
    rg = random.Random(seed); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub + 1, radius=1.); D = [(Vector((rg.gauss(0, 1), rg.gauss(0, 1), rg.gauss(0, 1))).normalized(), rg.uniform(.35, .95)) for _ in range(26)]
    for v in bm.verts:
        p = v.co.copy()
        for n, d in D:
            q = p.dot(n) - d
            if q > 0: p -= n * q * 1.55
        p *= 1 + .30 * noise.noise(p * 2.1 + Vector((seed, 0, 0))) + .16 * abs(noise.noise(p * 5.3)); v.co = Vector((p.x * r * 1.15, p.y * r, max(-.55, p.z) * r * .80 + r * .44))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); k = Kit(); k.add(from_bm('ts', bm, pbr.solid('CF_tis', (.80, .79, .76), .95, 'weave', .05, nor=.4), tmp(), False)); return k
def tissue(i, c): return inst(f'cf_tissue{i}', lambda: _tissue(i, (.046, .034, .055)[i % 3]), c, I4)
def _ash():
    k = Kit(); g = pbr.glass('GL_ash', (.80, .86, .84), .05, 1.5); P = [(0, .004), (.040, .004), (.046, .0), (.054, .002), (.060, .024), (.0585, .028), (.053, .028), (.046, .010), (.040, .0085), (0, .0085)]; o = lathe('as', P, 48, g, tmp())
    for v in o.data.vertices:
        a = math.atan2(v.co.y, v.co.x) % (2 * PI / 3) - PI / 3
        if v.co.z > .02: v.co.z -= .009 * math.exp(-(a / .10) ** 2)
    k.add(o); rg = random.Random(4); ah = pbr.solid('CF_ashh', (.17, .165, .16), .97, 'dust', .05, nor=1.); a = lathe('ah', [(0, .0135), (.020, .0128), (.034, .0105), (.042, .0088)], 24, ah, tmp(), wobble=.12, seed=2)
    for v in a.data.vertices: v.co.z += .0016 * noise.noise(v.co * 220)
    k.add(a); b = butt()
    for i in range(9): t = rg.random() * 6.28; r = rg.uniform(.004, .030); k.add(b, X((r * math.cos(t), r * math.sin(t), .0150 + .0022 * (i % 3)), (PI / 2 + rg.gauss(0, .22), 0, rg.random() * 6.28), (1, 1, rg.uniform(.7, 1.25))))
    k.add(b, X((.050, .006, .0290), (PI / 2 + .20, 0, 1.45), (1, 1, 1.7))); return k
def butt(): return uvr(lathe('bu', [(0, -.013), (.0037, -.013), (.0039, 0), (.0036, .010), (.0030, .013), (0, .0132)], 9, M(), tmp()), lambda p: ((p.z + .013) / .0262, .5 + math.atan2(p.y, p.x) / 6.4), R_['butt'])
def ashtray(c): return inst('cf_ash', _ash, c, I4)
def _butts():
    k = Kit(); b = butt(); rg = random.Random(8)
    for i in range(3): k.add(b, X((rg.gauss(0, .02), rg.gauss(0, .02), .0039), (PI / 2, 0, rg.random() * 6.28), (1, 1, rg.uniform(.7, 1.2))))
    return k
def butts(c): return inst('cf_butts', _butts, c, I4)
def _lighter(i):
    k = Kit(); col = ((.72, .05, .04), (.05, .20, .55), (.75, .55, .04))[i]; g = pbr.solid('CF_lt%d' % i, col, .18, 'scratch', .08, spec=.6); st = M_steel(); k.add(slab('lt', rr(.0245, .0118, .0050, 5), 0, .060, g, .0014), I4); k.add(slab('lt_c', rr(.0205, .0108, .0045, 5, .0015, 0), .0602, .0745, st, (0, .0012))); k.add(cyl('lt_w', .0038, .0060, (-.0065, 0, .0725), (PI / 2, 0, 0), st, .0003, 14)); k.add(bx('lt_b', (.0085, .0085, .0040), (-.0075, 0, .0655), (0, .25, 0), PL('ltb', (.03, .03, .03), .4), .0010, 2)); return Kitrot(k, X((0, 0, .0059), (PI / 2, 0, 0)) @ X((0, 0, -.037)))
def Kitrot(k, M_): q = Kit(); q.merge(k, M_); return q
def lighter(i, c): return inst(f'cf_lighter{i}', lambda: _lighter(i), c, I4)
def _cig(i):
    k = Kit(); w, h, d = .055, .088, .022; o = bx('cg', (w, h, d), (0, 0, d / 2), mat=M(), bev=.0008, seg=2); uvr(o, lambda p: (.5 + p.x / w, .5 + p.y / h), R_['cig%d' % (i + 1)]); k.add(o); return k
def cig(i, c): return inst(f'cf_cig{i}', lambda: _cig(i), c, FLIP)
def _bag(n, open_):
    k = Kit(); w, h = .165, .215; nx, ny = 14, 18; rc = R_[n]; u0, v0, u1, v1 = SL.uvrect(rc); m = M('stuffb', spec=.6); P = {}; V = []; F = []; U = []
    for s in (1, -1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                a, b = i / nx * 2 - 1, j / ny * 2 - 1; pf = max(0, 1 - abs(a) ** 3.2) ** .55 * max(0, 1 - abs(b) ** 5) ** .6 * (.026 if not open_ else .011 + .012 * max(0, b)); wr = .0030 * noise.noise(Vector((a * 7, b * 3 + s * 9, .3))) * (1 - abs(b)) + .0022 * math.sin(a * 26) * abs(b) ** 6; z = s * pf + wr
                if open_ and b > .7: z += s * .016 * (b - .7) / .3 * (1 - a * a)
                V.append((a * w / 2 * (1 - .10 * (1 - abs(b)) ** .5 * (1 if not open_ else .4)), b * h / 2, max(z + .017, .0008 + .0004 * s))); U.append((u0 + (u1 - u0) * i / nx, v0 + (v1 - v0) * j / ny))
    n1 = (nx + 1) * (ny + 1)
    for j in range(ny):
        for i in range(nx): q = (j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i); F.append(q); F.append(tuple(n1 + t for t in q[::-1]))
    k.add(keep(mesh_obj('bg', V, F, m, tmp(), True, [U[t % n1] for f in F for t in f]))); return k
def bag(n, c, open_=False): return inst(f'cf_bag_{n}{int(open_)}', lambda: _bag(n, open_), c, FLIP)
def _pad(i):
    k = Kit(); w, h = .245, .205; o = slab('pd', rr(w, h, .014, 5), 0, .0024, M('stuffp', rough=1.), .0006, 2); k.add(uvr(o, lambda p: (.5 + p.x / w, .5 + p.y / h), R_['pad%d' % (i + 1)])); return k
def pad(i, c): return inst(f'cf_pad{i}', lambda: _pad(i), c, FLIP)
def _pcup():
    k = Kit(); w = pbr.solid('CF_wpap', (.78, .76, .71), .7, 'paper', .2); k.add(band('pc', [(.0265, .001), (.0325, .050), (.0370, .086)], R_['pcup'], 28)); k.add(lathe('pc_r', [(.0370, .086), (.0382, .0868), (.0384, .0882), (.0372, .0890), (.0362, .0880), (.0320, .050), (.0300, .036), (0, .036)], 28, w, tmp())); k.add(lathe('pc_t', [(0, .052), (.0322, .052)], 28, pbr.solid('CF_teaw', (.20, .09, .025), .06, 'scratch', .3, nor=.1), tmp())); return k
def pcup(c): return inst('cf_pcup', _pcup, c, I4)
def _headset():
    """最普通的黑头戴耳机：头梁挂点在原点，往下垂。+Y 朝人"""
    k = Kit(); m = PL('hs', (.016, .016, .017), .42, .14); f = pbr.solid('CF_hsf', (.020, .019, .020), .60, 'leather', .05, nor=.8); r = .082; A = np.linspace(.18, PI - .18, 21); k.add(loft('hs_b', [(r * math.cos(a) * 1.02, 0, r * 1.05 * math.sin(a) - r * 1.05 - .004) for a in A], (.0035, .024), m, 10, 3., (0, 1, 0))); k.add(loft('hs_p', [(r * .955 * math.cos(a), 0, r * 1.0 * math.sin(a) - r * 1.05 - .0045) for a in np.linspace(.75, PI - .75, 13)], [(.004 + .007 * math.sin(PI * i / 12) ** .5, .026) for i in range(13)], f, 10, 2.6, (0, 1, 0)))
    for s in (-1, 1):
        k.add(bx('hs_a', (.005, .016, .052), (s * .0815, 0, -.094), (0, s * .10, 0), m, .0015, 2)); T = X((s * .076, 0, -.132), (0, s * (PI / 2 + .08), 0)); k.add(lathe('hs_c', [(0, .020), (.020, .0195), (.030, .017), (.0345, .012), (.0350, .002), (.033, .0)], 22, m, tmp()), T); k.add(lathe('hs_d', [(0, .0212), (.013, .0210), (.0145, .0195)], 18, pbr.solid('CF_hsd', (.30, .30, .31), .3, 'brushed', .05, metal=1.), tmp()), T); o = lathe('hs_e', [(.0325, .001), (.036, -.003), (.0365, -.010), (.032, -.0155), (.024, -.0150), (.019, -.009), (.0185, -.002), (0, -.002)], 22, f, tmp(), wobble=.02); k.add(o, T)
    k.add(tube('hs_m', spline([(-.084, .020, -.146), (-.082, .050, -.160), (-.070, .085, -.176), (-.050, .108, -.184)], 4), .0021, m, tmp(), 6, sub=1)); k.add(lathe('hs_mf', [(0, -.008), (.0045, -.006), (.0062, 0), (.0045, .006), (0, .008)], 12, pbr.solid('CF_foam', (.012, .012, .012), .98, 'weave', .02), tmp()), X((-.050, .108, -.184), (0, .9, .5))); return k
HS_CORD = (-.078, 0, -.168)      # 线从这里出来，走线在 mod_seats.wires 里
def headset(c): return inst('cf_headset', _headset, c, I4)
def _webcam():
    k = Kit(); m = PL('wc', (.030, .030, .034), .30, .1); k.add(lathe('wc', [(0, -.021), (.012, -.018), (.0195, -.008), (.021, 0), (.0195, .008), (.012, .018), (0, .021)], 20, m, tmp()), X((0, 0, .034))); k.add(cyl('wc_r', .0125, .006, (0, .0190, .034), (-PI / 2, 0, 0), M_steel(), .001, 20)); k.add(cyl('wc_l', .0080, .002, (0, .0225, .034), (-PI / 2, 0, 0), PLg('wcl', (.01, .012, .03), .06), .0005, 16)); k.add(bx('wc_c', (.026, .034, .004), (0, -.006, .002), mat=m, bev=.001)); k.add(bx('wc_n', (.008, .008, .016), (0, 0, .010), mat=m, bev=.001)); k.add(bx('wc_f', (.026, .003, .020), (0, .0105, -.007), mat=m, bev=.001)); k.add(cable('wc_w', [(0, -.018, .030), (.004, -.040, .020), (.010, -.050, -.04), (.02, -.050, -.20), (.03, -.055, -.33)], .0014, M_wire(), 6, 3)); return k
def webcam(c): return inst('cf_webcam', _webcam, c, I4)
def _keys():
    k = Kit(); s = pbr.solid('CF_key', (.55, .50, .38), .30, 'metal', .06, metal=1.); s2 = M_steel(); k.add(tube('ky_r', [(.013 * math.cos(a), .013 * math.sin(a), .0018) for a in np.linspace(0, 2 * PI, 20, endpoint=False)], .0009, s2, tmp(), 6, smooth=False, cyclic=True))
    for i, a in enumerate((.3, .95, 1.7, -.6)): T = X((0, 0, .0012 + i * .0016), (0, .03 * i, a)); mt = s if i % 2 else s2; k.add(slab('ky_h', rr(.021, .021, .0095, 4, 0, -.022), 0, .0018, mt), T); k.add(bx('ky_b', (.0072, .030, .0016), (0, -.046, .0009), mat=mt, bev=.0002, seg=1), T); [k.add(bx('ky_t', (.0022, .0024, .0017), (.0042, -.040 - q * .0052, .0009), mat=mt, bev=0), T) for q in range(4)]
    k.add(loft('ky_l', spline([(-.012, .006, .002), (-.030, .020, .0035), (-.045, .050, .0028), (-.030, .080, .0040), (.0, .085, .0030), (.018, .062, .0045), (.0, .040, .0032), (-.028, .045, .0062)], 4), (.011, .0012), pbr.solid('CF_lan', (.10, .16, .42), .85, 'weave', .03), 6)); return k
def keys(c): return inst('cf_keys', _keys, c, I4)
def _cap():
    """棒球帽，帽檐朝 +Y"""
    k = Kit(); m = pbr.solid('CF_capm', (.045, .060, .10), .9, 'weave', .07, nor=1.2); V = []; F = []; nu, nv = 36, 12
    def dm(a, t, g=1.): r = math.cos(t) ** .72; q = g * (1 + .035 * noise.noise(Vector((math.cos(a) * 2, math.sin(a) * 2, t * 2)))); f = math.sin(a); return (.082 * r * math.cos(a) * q, .096 * r * f * q, .092 * g * math.sin(t) ** .9 * (1 + .12 * f * math.cos(t)) - .020 * math.exp(-((t - 1.) / .3) ** 2) * max(0, -f))
    V = [dm(2 * PI * i / nu, j / nv * PI / 2, 1 - .012 * math.exp(-((2 * PI * i / nu % (PI / 3) - PI / 6) / .05) ** 2)) for j in range(nv + 1) for i in range(nu)]; sm = pbr.solid('CF_capm2', (.028, .037, .062), .9, 'weave', .07, nor=1.2)      # 六片布的拼缝、帽圈
    for z in range(6): k.add(tube('cap_s', [dm(PI / 6 + z * PI / 3, t, .997) for t in np.linspace(.02, 1.5, 12)], .0011, sm, tmp(), 4, smooth=False))
    k.add(tube('cap_r', [dm(a, .16, 1.0) for a in np.linspace(0, 2 * PI, 30, endpoint=False)], .0008, sm, tmp(), 4, smooth=False, cyclic=True))
    F = [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i) for j in range(nv) for i in range(nu)]; o = mesh_obj('cap', V, F, m, tmp(), True); k.add(keep(o)); k.add(lathe('cap_b', [(0, .094), (.006, .0935), (.0075, .091)], 12, m, tmp()))
    V = [];  nu, nv = 18, 5
    for j in range(nv + 1):
        for i in range(nu + 1): a = PI * (i / nu * .80 + .10); q = j / nv; V.append((.081 * math.cos(a) * (1 + .06 * q), .093 * math.sin(a) + .070 * q * math.sin(a) ** .6, .004 + .006 * math.sin(a) + .010 * q * math.sin(a) - .020 * q * (math.cos(a) ** 2)))
    o = mesh_obj('cap_v', V, [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)], m, tmp(), True); solidify(o, .0035, -1); k.add(o); return k
def cap(c): return inst('cf_cap', _cap, c, I4)
def _seeds():
    k = Kit(); rg = random.Random(3); m = pbr.solid('CF_seed', (.12, .095, .075), .8, 'plastic', .03); q = lathe('sd', [(0, -.0065), (.0014, -.003), (.0021, .001), (.0010, .0055), (0, .0068)], 6, m, tmp()); q.scale = (1, .5, 1); w = pbr.solid('CF_seed2', (.60, .54, .44), .8, 'plastic', .03); q2 = lathe('sd2', [(0, -.0065), (.0014, -.003), (.0021, .001), (.0010, .0055), (0, .0068)], 6, w, tmp()); q2.scale = (1, .4, 1)
    for i in range(52): r = abs(rg.gauss(0, .024)); a = rg.random() * 6.28; k.add(q if i % 3 else q2, X((r * math.cos(a) * 1.3, r * math.sin(a), .0012 + max(0, .008 - r * .3) * rg.random()), (PI / 2 + rg.gauss(0, .3), rg.random() * 3, rg.random() * 6.28)))
    return k
def seeds(c): return inst('cf_seeds', _seeds, c, I4)
def _tag(n):
    k = Kit(); k.add(flat('tg', .036, .046, SL.TAG(n), M('stuff'), .0004)); return k
def tag(n, c): return inst(f'cf_tag{n}', lambda: _tag(n), c, FLIP)
def paper(n, w, h, c):
    def mk(): k = Kit(); k.add(flat('pp', w, h, R_[n], M('stuffs'), 0, lambda x, y: (x, y, .0010 + .010 * (max(0, x / w * 2) ** 3) * max(0, y / h * 2) + .0015 * math.sin(x * 40 + y * 25) ** 2), 6, 6)); return k
    return inst('cf_pap_' + n, mk, c, FLIP)
def _mph():
    """直板键盘手机，屏幕朝上，听筒那头 +Y"""
    k = Kit(); w, h, t = .0475, .1080, .0128; P = rr(w, h, .0105, 6); b = PL('mph', (.016, .017, .019), .34, .06); k.add(slab('mp', P, 0, t - .0022, b, (.0028, .0004), 3)); k.add(slab('mp_r', inset(P, -.0003), t - .0050, t - .0028, pbr.solid('CF_mps', (.42, .42, .43), .26, 'brushed', .04, metal=1.), (.0006, .0006), 2)); f = slab('mp_f', inset(P, .0004), t - .0026, t, M('stuffph', spec=.6), (0, .0010), 3); uvr(f, lambda p: (.5 + p.x / w, .5 + p.y / h), R_['mphone']); k.add(f); return k
def phone(c, on=False): return inst('cf_mphone', _mph, c, FLIP)
