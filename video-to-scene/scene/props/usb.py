"""旧 U 盘。usb(open=False, tape=True, burnt=False, cord=True, c)：平躺在桌上，原点在盘身正下方桌面，长边沿 X，绳孔在 -X 端，接口在 +X 端，标签朝上。
open=True 露出金属接口（插电脑那一场，接口伸出 14.5mm，中线高 5.2mm）；burnt=True 是手心里那只：两个角烧焦、没有胶布（k3）。cord=False 不带绳，想自己摆绳子时用。"""
from props.kit import *
L, W, H = .0520, .0230, .0104; XT = -L / 2 + .0138      # 尾帽和盘身的分缝
def mats():
    T = f'{ROOT}/scene/props/tex/usb_dirt' if tex('usb_dirt') else None
    return dict(shell=pbr.glass('GL_usb', (.36, .63, .79), .07, 1.49, T, .06), tail=pbr.glass('GL_usb_t', (.10, .30, .62), .07, 1.49, T, .06), frame=PL('usb_fr', (.038, .118, .28), .42, .10), pcb=own('usb_pcb', M_blk), tape=own('usb_tape', M_blk), rope=pbr.own('PR_usb_rope', 'props/tex/usb_rope', .0066) if tex('usb_rope') else M_blk(), steel=pbr.solid('PR_usb_st', (.62, .62, .61), .30, 'metal', .045, metal=1., nor=.4), chip=PL('usb_chip', (.50, .72, .70), .5, .08), white=pbr.solid('PR_usb_crk', (.62, .66, .70), .6, 'paper', .02), char=pbr.solid('PR_usb_char', (.010, .009, .008), .75, 'leather', .012, nor=2.))
def ends(xa, xb, R, seam, d=0., e=0., n=8):
    """盘身/尾帽的俯视轮廓往里缩 d：seam 那头（'a' 左 'b' 右）是平的分缝，只缩 e，不倒圆"""
    q, t = max(1e-5, R - d), 1e-5; x0, x1 = (xa + (e if seam == 'a' else d)), (xb - (e if seam == 'b' else d)); return rr(x1 - x0, W - 2 * d, [t if seam == 'b' else q, t if seam == 'a' else q, t if seam == 'a' else q, t if seam == 'b' else q], n, (x0 + x1) / 2)
def cupshell(name, O, z0, z1, wall, r, mat, up=True):
    """半片透明壳：外面圆边，里头掏空；开口在 z0 那头。O(d, e) 给轮廓"""
    s = 1 if up else -1; Z = lambda d: z0 + s * d; h = abs(z1 - z0); R = [(wall + .0006, wall + .0006, h - wall), (wall, wall, h - wall - .0006), (wall, wall, .0), (.0, .0, .0)]; R += [(r * (1 - math.cos(a)), 0., h - r * (1 - math.sin(a))) for a in np.linspace(0, PI / 2, 6)]
    return skin(name, [np.column_stack([O(d, e), np.full(len(O(0, 0)), Z(q))]) for d, e, q in R], mat, (True, True))
def tail(O, hx, hr, z0, z1, r, mat):
    """尾帽：实心，带穿绳孔（孔边也是圆的）"""
    P = O(0, 0); a = np.arctan2(P[:, 1], P[:, 0] - hx); c = lambda q: np.column_stack([hx + q * np.cos(a), q * np.sin(a)]); A = np.linspace(0, PI / 2, 6); r2 = .0012; R = [(O(r * (1 - math.sin(t)), 0), z0 + r * (1 - math.cos(t))) for t in A] + [(O(r * (1 - math.cos(t)), 0), z1 - r * (1 - math.sin(t))) for t in A] + [(c(hr + r2 * (1 - math.sin(t))), z1 - r2 * (1 - math.cos(t))) for t in A] + [(c(hr + r2 * (1 - math.cos(t))), z0 + r2 * (1 - math.sin(t))) for t in A]; R.append(R[0])
    return skin('usb_tail', [np.column_stack([Q, np.full(len(Q), z)]) for Q, z in R], mat, (False, False))
def rope(k, m, h, burnt):
    """红绳：对折穿过孔，打个结，两根尾巴毛了边"""
    x, r = h, .00098; kx, ky = x - .0290, .0180; kz = .0029; d = np.array([-.84, .54]); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    A = [(x + .0004, 0, H * .30), (x + .0006, .0002, H * .75), (x - .0010, .0004, H + .0013), (x - .0052, .0006, H + .0010), (x - .0088, .0016, H * .62), (x - .0140, .0050, .0032), (x - .0205, .0108, .0014), (kx + .0022, ky - .0016, .0022)]
    B = [(x + .0004, 0, H * .72), (x + .0006, -.0006, H * .24), (x - .0010, -.0018, .0014), (x - .0062, -.0030, .0012), (x - .0125, -.0002, .0012), (x - .0190, .0062, .0011), (x - .0240, .0118, .0012), (kx + .0018, ky - .0030, .0016)]
    k.add(cable('usb_ra', A, r, m['rope'], 12, 6)); k.add(cable('usb_rb', B, r, m['rope'], 12, 6)); O = np.array([kx, ky, kz])
    for i, (off, rad, tl, tz) in enumerate(((-.0014, .00185, .30, .2), (.0004, .00215, -.18, -.35), (.0020, .00180, .22, .45))):      # 结：斜着绕三圈，再有一股压过去
        e1 = np.array([n[0], n[1], tl]); e1 /= np.linalg.norm(e1); ax = np.array([d[0], d[1], tz * .5]); ax /= np.linalg.norm(ax); e1 -= ax * e1.dot(ax); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); c = O + ax * off; k.add(tube(f'usb_k{i}', [tuple(c + (e1 * math.cos(t) + e2 * math.sin(t)) * rad + ax * .0005 * math.sin(t)) for t in np.linspace(0, 2 * PI, 10, endpoint=False)], r * 1.02, m['rope'], tmp(), res=10, cyclic=True, sub=3))
    D = np.array([d[0], d[1], 0]); N = np.array([n[0], n[1], 0]); k.add(cable('usb_k9', [tuple(O - D * .0030 - N * .0006 + (0, 0, .0004)), tuple(O - D * .0012 + N * .0002 + (0, 0, .0030)), tuple(O + D * .0010 + N * .0008 + (0, 0, .0031)), tuple(O + D * .0030 + N * .0010 + (0, 0, .0002))], r, m['rope'], 10, 5)); rng = np.random.default_rng(8)
    for s, ln in ((1, .0125), (-1, .0145)):
        p = [O + D * .0026 + N * s * .0008 - (0, 0, .0008), O + D * .0062 + N * s * .0016 - (0, 0, .0017), O + D * (.0062 + ln * .45) + N * s * (.0016 + .0012 * s) - (0, 0, .0018), O + D * (.0062 + ln) + N * s * .0024 - (0, 0, .0017)]; k.add(cable('usb_tl', [tuple(q) for q in p], [r, r, r, r * 1.12], m['rope'], 12, 6)); e = p[-1]; dd = p[-1] - p[-2]; dd /= np.linalg.norm(dd)
        for _ in range(22): v = dd + rng.normal(0, .42, 3); v[2] = abs(v[2]) * .5; v /= np.linalg.norm(v); s0 = e - dd * .0004 + rng.normal(0, .0004, 3) * (1, 1, .6); q = [s0, s0 + v * .0010, s0 + v * rng.uniform(.0016, .0030) + rng.normal(0, .0003, 3)]; k.add(cable('usb_fz', [(a[0], a[1], max(.0002, a[2])) for a in q], [.00016, .00014, .00008], m['rope'], 4, 2))
def make(open_, tape, burnt, cord):
    m = mats(); k = Kit(); x0, x1 = -L / 2, L / 2; g = .00012; ln = x1 - XT; cx = (XT + x1) / 2; r = .0026; mid = H * .46
    P = lambda d, e: ends(XT + g, x1, .0060, 'a', d, e); k.add(cupshell('usb_up', P, mid + .0001, H, .0012, r, m['shell'], True)); k.add(cupshell('usb_dn', P, mid - .0001, 0, .0012, r, m['shell'], False))
    Q = lambda d, e: ends(x0, XT - g, .0092, 'b', d, e); hx = x0 + .0056; k.add(tail(Q, hx, .0019, .0001, H - .0001, r, m['tail']))
    # 里头：深蓝内架开两个窗，窗里是电路板
    F = lambda n, w, h, x, y, z0, z1: k.add(bx(n, (w, h, z1 - z0), (x, y, (z0 + z1) / 2), mat=m['frame'], bev=.0003, seg=2)); zt = H - .0021
    for s in (-1, 1): F('usb_f', ln - .0034, .0023, cx, s * (W / 2 - .0026), .0016, zt)
    for x, w in ((x1 - .0032, .0034), (x1 - .0118, .0016), (XT + .0024, .0026)): F('usb_fx', w, W - .0060, x, 0, .0016, zt - .0004)
    F('usb_ft', .0030, W - .0080, XT - .0030, 0, .0030, H - .0030)
    k.add(uvtop(bx('usb_pcb', (ln - .0040, W - .0064, .0010), (cx, 0, mid + .0004), mat=m['pcb'], bev=.0001, seg=1), ln - .0040, W - .0064, cx, 0)); k.add(bx('usb_ch', (.0110, .0088, .0011), (cx + .0005, .0004, mid + .0014), mat=m['chip'], bev=.0002, seg=1)); k.add(bx('usb_ch2', (.0050, .0050, .0009), (x1 - .0085, -.0022, mid + .0013), mat=m['chip'], bev=.0002, seg=1)); k.add(slab('usb_xt', rr(.0065, .0026, .0012, 4, x1 - .0085, .0040), mid + .0008, mid + .0026, m['steel'], .0004, 2))
    # 接口
    if open_:
        o, i = rr(.0120, .0045, .0005, 3), rr(.0113, .0038, .0003, 3); R = [(o, 0), (o, .0142), (inset(o, .0001), .0145), (i, .0145), (i, .0040)]; T = X((x1 - .0006, 0, H / 2), (PI / 2, 0, PI / 2)); k.add(skin('usb_plug', [np.column_stack([Q, np.full(len(Q), z)]) for Q, z in R], m['steel'], (False, False)), T); k.add(bx('usb_tg', (.0108, .0017, .0100), (0, -.0010, .0085), mat=PL('usb_tg', (.55, .55, .53), .5), bev=.0002, seg=1), T)
        for y in (-.0026, .0026):
            for z in (1, -1): k.add(bx('usb_hl', (.0024, .0021, .0001), (x1 + .0072, y, H / 2 + z * .00226), mat=M_black(), bev=0)); k.add(bx('usb_hr', (.0004, .0021, .0003), (x1 + .0085, y, H / 2 + z * .0022), mat=m['steel'], bev=.0001, seg=1))
        k.add(bx('usb_sm', (.0120, .00012, .00006), (x1 + .0068, .0003, H / 2 + .00226), mat=M_black(), bev=0)); k.add(slab('usb_col', rr(.0150, .0068, .0016, 5), 0, .0012, m['frame'], (0, .0005), 3), X((x1 - .0004, 0, H / 2), (PI / 2, 0, PI / 2)))
    else: k.add(bx('usb_sl', (.0010, .0074, .0026), (x1 - .0004, 0, H * .48), mat=M_black(), bev=.0004, seg=2)); k.add(bx('usb_sl2', (.0010, .0056, .0012), (x1 - .00025, 0, H * .48 + .0002), mat=m['steel'], bev=.0002, seg=2))
    # 裂纹：接口端顶面一道白的闪电纹
    rg = np.random.default_rng(4); jag = lambda q, n=5: [(a[0] + (b[0] - a[0]) * i / n + rg.normal(0, .00016), a[1] + (b[1] - a[1]) * i / n + rg.normal(0, .00016)) for a, b in zip(q, q[1:]) for i in range(n)] + [q[-1]]
    C0 = jag([(x1 - .0021, .0004), (x1 - .0046, -.0002), (x1 - .0070, .0006), (x1 - .0108, .0002)], 6)
    for q, w in ((C0, 1.), (jag([C0[4], (x1 - .0062, -.0013), (x1 - .0080, -.0017)], 4), .7), (jag([C0[9], (x1 - .0084, -.0006), (x1 - .0095, -.0010)], 4), .55), (jag([C0[3], (x1 - .0047, .0014), (x1 - .0060, .0024)], 4), .6), (jag([C0[11], (x1 - .0090, .0016)], 4), .5), (jag([C0[1], (x1 - .0030, -.0010)], 3), .5)): k.add(tube('usb_cr', [(a, b, H - .00001) for a, b in q], list(np.linspace(.000075, .00002, len(q)) * w), m['white'], tmp(), res=5, smooth=False))
    if tape:      # 胶布：绕一圈，两边撕得参差，接头压着翘一点
        n = 88; S = rr(W + .0003, H + .0003, r, 8); d = np.linalg.norm(np.roll(S, -1, 0) - S, axis=1); s = np.concatenate([[0], np.cumsum(d)]); SS = np.vstack([S, S[:1]]); per = s[-1]; w = .0124; X0 = .0012; rng = np.random.default_rng(6); V = []; st = .0040      # 起点放在 +Y 侧面
        e1, e2 = [np.interp(np.arange(n), np.arange(0, n + 2, 2), rng.normal(0, .00009, n // 2 + 1)) + rng.normal(0, .00007, n) for _ in (0, 1)]
        for j in range(9):
            v = j / 8; row = []
            for i in range(n):
                t = i / (n - 1); q = (st + t * (per + .0050)) % per; y, z = np.interp(q, s, SS[:, 0]), np.interp(q, s, SS[:, 1]); lift = .00012 + .00005 * noise.noise(Vector((i * .5, v * 6, 0))) + (.00016 if t * (per + .0050) > per else 0) + .0007 * max(0, (t - .965) / .035) ** 2; rad = np.array([y / (W / 2), z / (H / 2)]); rad /= np.linalg.norm(rad) + 1e-9; sl = (t - .5) * .0012; x = X0 + (v - .5) * w + sl + (e1[i] if j == 0 else e2[i] if j == 8 else 0); row.append((x, y + rad[0] * lift, max(.00005, z + H / 2 + rad[1] * lift)))
            V.append(row)
        V = np.array(V); F = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(8) for i in range(n - 1)]; UV = [(a % n / (n - 1), (a // n) / 8) for f in F for a in f]; o = mesh_obj('usb_tape', V.reshape(-1, 3), F, m['tape'], tmp(), True, UV); solidify(o, .00014, 0); k.add(o)
    if burnt:
        for s, a in ((1, 1.), (-1, .8)):
            b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=4, radius=.0034 * a)
            for v in b.verts: p = v.co * 900 + Vector((s * 5, 0, 0)); q = 1 + .45 * noise.noise(p * .6) + .25 * noise.noise(p * 1.7); v.co = Vector((v.co.x * q * .75, v.co.y * q * .75, v.co.z * q * 1.10))
            k.add(from_bm('usb_char', b, m['char'], tmp(), True), X((x1 - .0024, s * (W / 2 - .0024), H * .54)))
    if cord: rope(k, m, hx, burnt)
    return k
def usb(open=False, tape=True, burnt=False, cord=True, c=None):
    return inst(f'usb_{int(open)}{int(tape)}{int(burnt)}{int(cord)}', lambda: make(open, tape, burnt, cord), c, I4)
