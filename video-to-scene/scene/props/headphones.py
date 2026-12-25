"""橘色耳机：全剧最重要的道具。headphones(pose, mic, cord, c) 返回空物体。
pose='stand' 立着，头梁朝上，原点在两只耳罩底下正中（k4）；'flat' 平放，一只圆盘朝上、一只罩面朝上（s9），原点在桌面；
'hang' 挂着，原点在头梁内侧最高点（= 挂点），东西都在原点下面（s8）。mic=True 带麦克风（s1）。
cord：None 按姿势给（stand 不插线，flat 桌上一段，hang 垂下去）；False 不插线（线是可拆的，留个插孔）；True 或点列 [(x,y,z)…]（父物体坐标，第一点会自动接到出线口）"""
from props.kit import *
from props import hpdata as HD
R, AE, TL, ARM = .0780, math.radians(98), math.radians(112), .0435      # 头梁中线半径、半张角、臂的倾角（往里收）、臂长
RC = .0398; SC = X(s=(1.09, 1.09, 1.04))      # 耳壳半径；圆的零件一起放大
OR = (.72, .150, .036)      # 橘色（线性）
def mats():
    return dict(pl=PL('hp_pl', OR, .50), pad=own('hp_pad', M_blk), band=own('hp_band', M_blk), cush=own('hp_cush', M_blk), grey=PL('hp_gy', lin(188, 194, 195), .48), ring=pbr.solid('PR_hp_ring', (.68, .67, .65), .25, 'brushed', .05, metal=1., nor=.4), disc=own('hp_disc', M_blk, coat=.6), cloth=pbr.solid('PR_hp_cloth', (.022, .022, .023), .92, 'weave', .030, nor=1.4), cord=PL('hp_cord', (.60, .085, .018), .42, .08), blk=M_blk(), foam=pbr.solid('PR_hp_foam', (.012, .012, .012), .95, 'leather', .02, nor=2.))
def tear(rc=RC, wn=.0125, top=.0535, n=46):
    """耳壳外轮廓：圆 + 往上收成脖子，中间圆滑过渡"""
    P = []; a0 = math.radians(61); f = .020      # 圆弧从右上 a0 顺时针… 逆时针绕底一圈
    for a in np.linspace(PI - a0, 2 * PI + a0, n): P.append((rc * math.cos(a), rc * math.sin(a)))
    x0, y0 = rc * math.cos(a0), rc * math.sin(a0); tx, ty = -math.sin(a0), math.cos(a0); q = []      # 三次贝塞尔接到脖子
    b0, b1, b2, b3 = (x0, y0), (x0 + tx * .0085, y0 + ty * .0085), (wn, top - .014), (wn, top)
    for t in np.linspace(0, 1, 11)[1:]: q.append(tuple((1 - t) ** 3 * b0[i] + 3 * t * (1 - t) ** 2 * b1[i] + 3 * t * t * (1 - t) * b2[i] + t ** 3 * b3[i] for i in (0, 1)))
    return np.array(P + q + [(-x, y) for x, y in q[::-1]])
def block(name, S, r, mat, e=.0012):
    """沿臂方向（局部 Y）一段段变截面的套：S=[(y, 宽, 厚, 厚度中心z)…] 从下往上，两头圆边"""
    R = []; ring = lambda y, w, d, z, q: R.append([(a, y, z + b) for a, b in rr(w - 2 * q, d - 2 * q, max(.0004, r - q), 5)])
    for a in np.linspace(0, PI / 2, 4): ring(S[0][0] + e * (1 - math.sin(a)) * 0 + e * (1 - math.cos(PI / 2 - a)) * 0 + e * (1 - math.cos(a)) , *S[0][1:], e * (1 - math.sin(a)))
    for y, w, d, z in S[1:-1]: ring(y, w, d, z, 0.)
    for a in np.linspace(0, PI / 2, 4): ring(S[-1][0] - e * (1 - math.sin(a)), *S[-1][1:], e * (1 - math.cos(a)))
    return skin(name, R, mat, (True, True))
def grooved(S, ys, w=.0005, dp=.00045):
    """在段表里插几道细槽"""
    A = np.array(S); f = lambda y: [float(np.interp(y, A[:, 0], A[:, i])) for i in (1, 2, 3)]; o = list(S)
    for y in ys:
        for dy, q in ((-w, 0), (-w * .7, dp), (w * .7, dp), (w, 0)): a = f(y + dy); o.append((y + dy, a[0] - 2 * q, a[1] - 2 * q, a[2]))
    return sorted(o)
def pad(m):
    """耳垫：一圈皮圈，外侧有缝线凹槽，从缝线往两边压着短褶（褶的位置跟贴图对齐）"""
    nu, nv = 104, 20; V = []; W = lambda x, y, z: noise.noise(Vector((x, y, z)))
    for i, (cs, sn, r0, z0) in enumerate(HD.pad_prof(nv)):
        ring = []; t = i / (nv - 1); out = max(0., cs)
        for j in range(nu):
            u = j / nu; p = 2 * PI * u; d = 0.
            if out > .15:
                for a, wd, dp, ln, sk in HD.PLEAT: q = (u - a + .5) % 1 - .5; d += dp * math.exp(-(q * 2 * PI / wd * 1.9) ** 2) * math.exp(-((HD.SEAM - sn) / (.45 + .7 * ln)) ** 2 if sn < HD.SEAM else -((sn - HD.SEAM) / .3) ** 2)
            cx, cy = math.cos(p), math.sin(p); r = r0 + .0005 * W(cx * 2.2, cy * 2.2, t * 3) - .0011 * min(1.2, d) * out - .0010 * math.exp(-((sn - HD.SEAM) / .09) ** 2) * (cs > 0) + .0005 * math.exp(-((sn - HD.SEAM + .28) / .16) ** 2) * (cs > 0); ov = 1 + .04 * math.cos(2 * p); ring.append((r * cx / ov, r * cy * ov, z0 + .0005 * W(cx * 1.6 + 5, cy * 1.6, 1.) - .0007 * max(0., -sn) * (.5 + W(cx * 3, cy * 3, 9.))))
        V.append(ring)
    return skin('hp_pad', V, m['pad'], (False, False), True, '01')
def cup(m, plug=False, mic=False, ang=-PI / 2, jack=True, pr=0., boom=0.):
    """一只耳罩，局部坐标：+Z 朝外，+Y 沿臂向上，原点在臂平面。ang 是出线口的方位"""
    k = Kit(); k.add(slab('hp_yoke', tear(), -.0035, .0098, m['pl'], (.0010, .0036), 5))
    k.add(lathe('hp_body', [(.0325, .000), (.0365, -.0040), (.0374, -.0047), (.0377, -.0056), (.0377, -.0072), (.0372, -.0080), (.0352, -.0082), (.0350, -.0092), (.0300, -.0095)], 64, m['pl'], tmp()), SC)
    k.add(lathe('hp_step', [(.0295, .0080), (.0295, .0102), (.0289, .0109), (.0278, .0111), (.0258, .0111), (.0256, .0095)], 64, m['pl'], tmp()), SC)
    k.add(lathe('hp_lip', [(.0259, .0100), (.0259, .0121), (.0255, .0128), (.0248, .0130), (.0238, .0128), (.0229, .0121), (.0225, .0113)], 64, m['ring'], tmp()), SC)
    d = lathe('hp_disc', [(0, .01225), (.0060, .01222), (.0120, .01210), (.0180, .01185), (.0212, .01160), (.0224, .0113), (.0227, .0104)], 56, m['disc'], tmp()); uvp(d, .046); k.add(d, SC); k.add(pad(m), X((0, 0, 0), (0, 0, pr)))
    k.add(lathe('hp_cloth', [(.0235, -.0170), (.0208, -.0155), (.0192, -.0143), (.0120, -.0131), (0, -.0128)], 40, m['cloth'], tmp()), SC @ X(s=(1.04, 1.04, 1.)))
    # 铰链块、滑杆
    k.add(block('hp_hinge', grooved([(.0440, .0232, .0112, .0018), (.0462, .0262, .0130, .0017), (.0530, .0272, .0136, .0016), (.0585, .0262, .0128, .0016), (.0622, .0216, .0098, .0014)], (.0486,)), .0030, m['pl'], .0010)); k.add(cyl('hp_dot', .0036, .0006, (0, .0545, .0081), mat=m['pl'], bev=.0002, seg=24)); k.add(screw('hp_sc', .0019, M_screw()), X((0, .0545, .0086)))
    k.add(cyl('hp_pin', .0017, .0258, (-.0129, .0452, .0018), (0, PI / 2, 0), M_screw(), .0003, 14))
    k.add(slab('hp_slide', rr(.0170, .0230, .001, 2, 0, .0710), -.0012, .0036, m['pl'], .0007, 2)); k.add(bx('hp_steel', (.0080, .0215, .0010), (0, .0710, .0036), mat=M_steel(), bev=.0002, seg=2))
    for i in range(4): k.add(bx('hp_nt', (.0046, .0006, .0003), (0, .0652 + i * .0036, .0041), mat=M_black(), bev=0))
    k.add(cable('hp_link', [(.0100, .0520, -.0010), (.0106, .0600, -.0022), (.0112, .0680, -.0030), (.0106, .0760, -.0022), (.0100, .0840, -.0010)], .0008, M_wire(), 8, 4))
    q = X(((RC + .0003) * math.cos(ang), (RC + .0003) * math.sin(ang), .0022), (0, 0, ang + PI / 2))
    if plug: k.add([lathe('hp_sr0', [(.0038, -.002), (.0038, .0035), (.0034, .0040), (0, .0041)], 20, m['blk'], tmp()), lathe('hp_sr', [(.0030, .0035), (.0030, .0070), (.0024, .0074), (.0024, .0084), (.0028, .0088), (.0028, .0102), (.0022, .0106), (.0022, .0116), (.0026, .0120), (.0026, .0134), (.0019, .0138), (.0019, .0148), (.0013, .0152)], 18, m['cord'], tmp())], q @ X((0, .001, 0), (PI / 2, 0, 0)))
    elif jack: k.add([lathe('hp_jk', [(.0030, -.002), (.0030, .0006), (.0026, .0009), (.0019, .0009), (.0018, -.001)], 20, M_steel(), tmp()), cyl('hp_jh', .0018, .0012, (0, 0, -.001), mat=M_black(), bev=0, seg=16)], q @ X((0, 0, 0), (PI / 2, 0, 0)))
    if mic:      # 弯杆麦克风，朝局部 -X（装上后在前面）
        q = Matrix.Rotation(-boom, 4, 'Z'); b = [q @ Vector(v) for v in [(-.0362, -.0142, .0040), (-.0415, -.0168, .0042), (-.050, -.0225, .0046), (-.067, -.0335, .0030), (-.088, -.0430, -.0030), (-.106, -.0465, -.0150)]]; k.add(cable('hp_boom', b, .0019, m['blk'], 10)); k.add(cable('hp_boot', b[:3], [.0044, .0036, .0022], m['blk'], 14)); k.add(lathe('hp_pv', [(0, -.0050), (.0046, -.0050), (.0052, -.0044), (.0052, .0044), (.0046, .0050), (0, .0050)], 24, m['blk'], tmp()), X(Vector(b[0]) + (Vector(b[0]) - Vector(b[1])).normalized() * .0002)); fo = lathe('hp_foam', [(max(.0001, .0100 * math.sin(t) ** .92 * (1 + .04 * math.sin(5 * t))), -.0112 * math.cos(t)) for t in np.linspace(0, PI, 15)], 24, m['foam'], tmp(), wobble=.05); dr = Vector(b[-1]) - Vector(b[-2]); k.add(fo, Matrix.Translation(Vector(b[-1]) + dr.normalized() * .006) @ dr.to_track_quat('Z', 'Y').to_matrix().to_4x4())
    return k
def uvp(ob, w):
    """平面投影 UV：局部 XY 对到 0-1，w 是一整张图的宽（米），图心在原点"""
    me = ob.data; l = me.uv_layers['UVMap']
    for lp in me.loops: p = me.vertices[lp.vertex_index].co; l.data[lp.index].uv = (.5 + p.x / w, .5 + p.y / w)
def headband(m):
    k = Kit(); n = 47; th = np.linspace(-AE, AE, n); path = lambda r, e=0.: [(r * math.sin(a), 0, r * math.cos(a)) for a in np.linspace(-AE - e, AE + e, n)]; end = lambda t: min(t, 1 - t)
    # 外壳（皮面硬梁）：略鼓的截面
    w, h = .0150, .0036; prof = np.array([(w * math.copysign(abs(math.cos(a)) ** .45, math.cos(a)), h * math.copysign(abs(math.sin(a)) ** .75, math.sin(a)) ) for a in np.arange(18) * 2 * PI / 18]); s = lambda t: (.86 + .14 * min(1, end(t) * 6) ** .7, 1.)
    k.add(sweep('hp_bandshell', prof, path(R + .0035), m['band'], uv='L', scale=s))
    gw = np.array([(-.0118, 0), (.0118, 0), (.0122, .0008), (.0118, .0017), (.0104, .0023), (.0060, .0028), (0, .0030), (-.0060, .0028), (-.0104, .0023), (-.0118, .0017), (-.0122, .0008)]); k.add(sweep('hp_grey', gw, path(R + .0066, -.09), m['grey'], scale=s))
    # 里面的软垫：厚一点，两头收
    ch = lambda t: min(1., (end(t) * 9) ** .5); rng = np.random.default_rng(5); w2, h2 = .0138, .0062; pr = np.array([(w2 * math.copysign(abs(math.cos(a)) ** .6, math.cos(a)), h2 * math.copysign(abs(math.sin(a)) ** .8, math.sin(a))) for a in np.arange(18) * 2 * PI / 18]); o = sweep('hp_cush', pr, path(R - .0045, -.05), m['cush'], uv='L', scale=lambda t: (.80 + .18 * ch(t), .35 + .65 * ch(t)))
    for v in o.data.vertices:
        q = v.co; a = math.atan2(q.x, q.z); f = sum(math.exp(-((a - c) / .018) ** 2) * g for c, g in fold); q += Vector((math.sin(a), 0, math.cos(a))) * (.0006 * f + .0004 * noise.noise(Vector((a * 6, q.y * 60, 0))))
    k.add(o); return k
fold = [(-1.3 + .137 * i + .04 * math.sin(i * 7.3), .5 + .5 * math.sin(i * 3.1) ** 2) for i in range(20)]
def endcap(m, lr='L'):
    """头梁两端的方套，局部同耳罩坐标（+Y 沿臂向上）"""
    k = Kit(); y = ARM + .0365; k.add(block('hp_cap', grooved([(y - .0132, .0256, .0112, .0010), (y - .0108, .0292, .0148, .0010), (y - .0060, .0318, .0176, .0012), (y + .0040, .0326, .0188, .0013), (y + .0112, .0326, .0190, .0013)], (y - .0066, y + .0082, y + .0066)), .0034, m['pl'], .0013)); k.add(screw('hp_sc2', .0016, M_screw()), X((0, y - .0010, -.0078), (PI + .03, 0, 0))); k.add(label(lr, .0062, .00014, m['pl']), X((0, y + .0040, -.00812), (PI, 0, PI))); return k
def side_frame(sgn, t=None):
    """一侧的臂坐标：原点在耳罩中心，+Z 朝外 +Y 沿臂向上。sgn=+1 在 +X 侧；t 是臂的倾角"""
    t = TL if t is None else t; e = Vector((R * math.sin(AE), 0, R * math.cos(AE))); y = Vector((-math.cos(t), 0, math.sin(t))); z = Vector((y.z, 0, -y.x)); M = Matrix((y.cross(z), y, z)).transposed().to_4x4(); M.translation = e - y * (ARM + .0365 - .008); return M if sgn > 0 else Matrix.Rotation(PI, 4, 'Z') @ M
YAW = dict(stand=(15, 15), flat=(-82, 88), hang=(24, 17))      # 两只耳罩绕臂转的角度（度）：+X 侧、-X 侧
EXIT = dict(stand=-PI / 2 + .92, flat=-PI / 2 + .12, hang=-PI / 2 + .10)      # 出线口方位：立着时往后偏，线不顶着桌面
def assemble(pose, mic, plug):
    m = mats(); k = Kit(); k.merge(headband(m)); A, B = side_frame(1), side_frame(-1); ya, yb = [math.radians(v) for v in YAW[pose]]; ta = AE * .55 + TL * .45; k.merge(endcap(m, 'L'), side_frame(1, ta)); k.merge(endcap(m, 'R'), side_frame(-1, ta)); a = EXIT[pose]
    MA, MB = A @ Matrix.Rotation(ya, 4, 'Y'), B @ Matrix.Rotation(-yb, 4, 'Y'); k.merge(cup(m, plug, mic, a, True, 2.2, math.radians(46 if pose == 'stand' else 20 if pose == 'flat' else 0)), MA); k.merge(cup(m, False, False, jack=False, pr=4.6), MB); d = Vector((math.cos(a), math.sin(a), 0)); return k, MA @ (d * (RC + .0150) + Vector((0, 0, .0022))), (MA.to_3x3() @ d).normalized()
def headphones(pose='stand', c=None, mic=False, cord=None):
    
    if cord is None: cord = pose != 'stand'
    plug = cord is not False; key = f'headphones_{pose}' + ('_mic' if mic else '') + ('' if plug else '_nc'); info = {}
    def make():
        k, ex, ed = assemble(pose, mic, plug)
        if pose == 'stand': q = Kit(); q.L = [(o, M) for o, M in k.L if not o.name.startswith(('hp_foam', 'hp_boo', 'hp_pv', 'hp_sr'))]; G = settle(k, I4, 16, Vector(cloud(q).mean(0))); c0 = cloud(k, G)[:, :2]; G = Matrix.Translation((0, -(c0[:, 1].min() + c0[:, 1].max()) / 2, 0)) @ G
        elif pose == 'hang': G = Matrix.Translation((0, 0, -(R - .0107)))
        else:      # 平放：头梁平面几乎贴桌
            G = Matrix.Rotation(math.radians(-8), 4, 'Y') @ Matrix.Rotation(PI / 2 - math.radians(3), 4, 'X'); G = settle(k, G, 40); c0 = cloud(k, G); G = Matrix.Translation((-(c0[:, 0].min() + c0[:, 0].max()) / 2, -(c0[:, 1].min() + c0[:, 1].max()) / 2, 0)) @ G
        info['G'], info['e'], info['d'] = G, G @ ex, (G.to_3x3() @ ed).normalized(); _I[key] = (FLIP @ info['e'], FLIP.to_3x3() @ info['d']); q = Kit(); q.merge(k, G); return q
    e = inst(key, make, c); p0, d0 = _I[key]; K = c or coll('props')
    if plug:
        if cord is True: pts = {'flat': [(p0 + d0 * .02), (p0.x + d0.x * .06 - .01, p0.y + d0.y * .06, .004), (p0.x + d0.x * .13 - .05, p0.y + d0.y * .10, .0015), (p0.x - .16, p0.y + .02, .0015), (p0.x - .20, p0.y - .10, .0015), (p0.x - .12, p0.y - .22, .0015), (p0.x + .02, p0.y - .27, .0015)], 'hang': [p0 + d0 * .02, (p0.x + d0.x * .05, p0.y + .004, p0.z - .06), (p0.x + .012, p0.y + .006, p0.z - .18), (p0.x + .004, p0.y + .004, p0.z - .34), (p0.x + .016, p0.y + .006, p0.z - .52), (p0.x + .008, p0.y + .008, p0.z - .72)], 'stand': [p0 + d0 * .012, (p0.x + d0.x * .02, p0.y - .02, .0016), (p0.x + .02, p0.y - .07, .0015), (p0.x - .04, p0.y - .10, .0015), (p0.x - .10, p0.y - .06, .0015), (p0.x - .07, p0.y - .02, .0040), (p0.x - .02, p0.y - .05, .0045), (p0.x + .03, p0.y - .12, .0015), (p0.x + .02, p0.y - .18, .0015)]}[pose]
        else: pts = [p0 + d0 * .015] + [Vector(p) for p in cord]
        w = cable('prop_headphones_cord', [p0] + [Vector(p) for p in pts], .00125, mats()['cord'], 6, 10); tmp().objects.unlink(w); link(w, K); parent(w, e)
        t = bpy.data.collections.get('_props_tmp'); t and not t.objects and bpy.data.collections.remove(t)
    return e
_I = {}
