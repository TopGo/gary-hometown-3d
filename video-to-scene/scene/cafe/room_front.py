"""room 的南头：门和门外、收银台、饮料柜、泡面架、立式空调、饮水机、壁扇、钟、灭火器箱、杂物。"""
from cafe.room_kit import *
KX0, KX1, KY0, KY1 = 4.76, 6.62, -.60, .10      # 收银台

# ---------- 小件 ----------
def drink(n, c, r=.03): return pbr.glass('GL_rm_dk_' + n, c, r, 1.33)      # 瓶加里面的水当成一整块有颜色的水
def bottle(key, body, cap, h=.215, r=.032, kind='pet'):
    """一瓶饮料：瓶身 + 一圈标 + 盖。原点在瓶底"""
    if kind == 'can': P = [(0, .003), (r * .72, .0), (r * .80, .002), (r, .012), (r, h - .012), (r * .82, h - .001), (r * .80, h), (r * .78, h - .004), (0, h - .004)]; o = [lathe(N + 'cn', P, 20, M('alu'), C())]; z0, z1 = .013, h - .013
    else: P = [(0, .006), (r * .5, .002), (r * .86, 0), (r, .010), (r, h * .24), (r * .95, h * .26), (r * .95, h * .66), (r, h * .68), (r * .90, h * .76), (r * .52, h * .87), (r * .40, h * .905), (r * .40, h * .95)]; o = [lathe(N + 'bt', P, 18, body, C()), lathe(N + 'bc', [(r * .44, h * .905), (r * .46, h * .91), (r * .46, h * .995), (r * .42, h), (0, h)], 14, M(cap), C())]; z0, z1 = h * .27, h * .655
    s = lathe(N + 'lb', [(r + .0004, z0), (r + .0004, z1)], 20, M('goods'), C(), uv01=True); s.rotation_euler = (0, 0, D90); recuv(s, atlas('goods')[key]); o.append(s); return grp('b_' + key, o)
def cupn(key):
    """桶面：倒锥纸桶 + 印着图的纸盖"""
    s = lathe(N + 'nc', [(.052, .0), (.071, .108)], 28, M('goods'), C(), uv01=True); recuv(s, atlas('goods')[key]); s.rotation_euler = (0, 0, D90 / 1); l = grid(N + 'nl', .146, .146, 1, 1, M('goods'), C(), smooth=False)
    n = 24; V = [(0, 0, .1125)] + [(.0735 * math.cos(6.2832 * i / n), .0735 * math.sin(6.2832 * i / n), .112) for i in range(n)]; F = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]; bpy.data.objects.remove(l); l = mesh_obj(N + 'nl', V, F, M('goods'), C(), False, [(.5 + .5 * V[k][0] / .0735, .5 + .5 * V[k][1] / .0735) for f in F for k in f]); recuv(l, atlas('goods')['lid' + key[-1]])
    return grp('n_' + key, [s, l, lathe(N + 'nr', [(.071, .107), (.0745, .108), (.0750, .1105), (.0745, .1125), (.071, .1125)], 28, M('paperw'), C()), lathe(N + 'nb', [(0, .003), (.050, .003), (.052, 0)], 20, M('paperw'), C())])
def bagp(key, w=.155, h=.21, t=.045, seed=0):
    """零食袋：鼓的，上下封口压平"""
    def f(sg):
        def g(u, v):
            e = min(1, 9 * min(v, 1 - v)) ** .6 * (max(0, 1 - (2 * u - 1) ** 2)) ** .45; z = noise.noise(Vector((u * 4 + seed, v * 5, sg))) * .006 * e; return ((u - .5) * w * (1 - .06 * e), -sg * (t / 2 * e + z), v * h)
        return g
    a, b = [grid(N + 'bg', w, h, 9, 11, M('goods'), C(), f(s)) for s in (1, -1)]; recuv(a, atlas('goods')[key]); recuv(b, atlas('goods')[key]); b.data.flip_normals(); return grp('g_' + key, [a, b])
def carton(key, w, d, h, mat='goods'):
    o = box(N + 'ct', (w, d, h), (0, 0, h / 2), mat=M('goods'), c=C(), bev=.0015); r = atlas('goods')[key]; l = o.data.uv_layers[0].data
    for p in o.data.polygons:
        for k, i in enumerate(p.loop_indices):
            v = o.data.vertices[o.data.loops[i].vertex_index].co; a = (v.x / w * (-1 if p.normal.y > 0 else 1) + .5) if abs(p.normal.y) > .5 else (v.y / d * (1 if p.normal.x > 0 else -1) + .5) if abs(p.normal.x) > .5 else (v.x / w + .5); b = (v.z / h + .5) if abs(p.normal.z) < .5 else (v.y / d + .5) * .3 + .02; l[i].uv = (r[0] + (r[2] - r[0]) * a, r[1] + (r[3] - r[1]) * b)
    o.data.transform(Matrix.Translation((0, 0, h / 2))); o.location = (0, 0, 0); return o      # 原点落在底面中心
def row(ob, pts, jit=.004, yaw=.25, seed=0, base=0.):
    r = random.Random(seed); out = []
    for i, p in enumerate(pts): q = (p[0] + r.uniform(-jit, jit), p[1] + r.uniform(-jit, jit), p[2]); a = (0, 0, base + r.uniform(-yaw, yaw)); out.append(dup(ob, q, a))
    return out

def tagcut(i): r = atlas('goods')['tags']; w = (r[2] - r[0]) / 5; return (r[0] + i * w, r[1], r[0] + (i + 1) * w, r[3])
# ---------- 饮料柜 ----------
def cooler(light):
    X0, X1, Y0, Y1, Z = 3.31, 4.09, -1.57, -1.0, 1.95; m = 'enam'; i0, i1, zf, zt = X0 + .035, X1 - .035, .30, 1.62
    o = [bx('co', X0, Y0, .06, X0 + .03, Y1, Z, m, .008), bx('co', X1 - .03, Y0, .06, X1, Y1, Z, m, .008), bx('co', X0, Y0, .06, X1, Y0 + .02, Z, m, .004), bx('co', X0, Y0, Z - .30, X1, Y1, Z, m, .010), bx('co', X0, Y0, .06, X1, Y1 - .005, zf - .02, m, .008), bx('cob', X0 + .03, Y0 + .04, 0, X1 - .03, Y1 - .04, .07, 'black', .004)] + [bx('cg', X0 + .06, Y1 - .006, .10 + k * .022, X1 - .06, Y1 + .001, .112 + k * .022, 'black', .001) for k in range(7)]; grp('cooler', o)
    st = 3.2; s = label('lightbox', at((X0 + X1) / 2, Y1 + .0015, 1.80, 'S'), .70, .235, mat=emitatlas('lbx', 1.5 if light == 'eve' else 1.)); bx('cof', X0 + .03, Y1 - .002, 1.675, X1 - .03, Y1 + .001, 1.925, 'black', .001)
    fr = [bx('cd', X0 + .012, Y1, zf - .03, X0 + .055, Y1 + .038, zt + .04, 'doorf', .004), bx('cd', X1 - .055, Y1, zf - .03, X1 - .012, Y1 + .038, zt + .04, 'doorf', .004), bx('cd', X0 + .055, Y1, zf - .03, X1 - .055, Y1 + .038, zf + .015, 'doorf', .004), bx('cd', X0 + .055, Y1, zt - .005, X1 - .055, Y1 + .038, zt + .04, 'doorf', .004), bx('ch', X0 + .020, Y1 + .038, .75, X0 + .042, Y1 + .062, 1.20, 'black', .006)]; grp('cdoor', fr); bx('cgl', X0 + .05, Y1 + .012, zf + .01, X1 - .05, Y1 + .024, zt, 'glassd', 0)
    tb = pbr.emit('EM_rm_cool', (.80, .92, 1.), 9. if light == 'eve' else 5.)      # 两边竖灯管
    for x in (i0 + .012, i1 - .012): lathe(N + 'ct', [(.008, zf + .04), (.008, zt - .04)], 10, tb, C(), loc=(x, Y1 - .035, 0))
    l = LT.lamp(N + 'cool', ((X0 + X1) / 2, Y1 + .05, 1.0), 4.5 if light == 'eve' else 3., (.72, .87, 1.), kind='AREA', look=((X0 + X1) / 2, 1.6, .5), sx=.62, sy=1.2); l.visible_camera = l.visible_glossy = l.visible_transmission = False
    for k, x in enumerate((i0 + .03, i1 - .03)): l = LT.lamp(f'{N}cooli{k}', (x, Y1 - .02, .96), 2.1 if light == 'eve' else 1.3, (.80, .92, 1.), kind='AREA', look=((X0 + X1) / 2, Y0 + .1, .96), sx=.05, sy=1.25); l.visible_camera = l.visible_transmission = l.visible_glossy = False
    B = dict(tea=bottle('tea', drink('tea', (.93, .52, .16)), 'white'), ice=bottle('ice', drink('ice', (.80, .30, .10)), 'red'), green=bottle('green', drink('green', (.86, .95, .58)), 'green'), water=bottle('water', drink('water', (.95, .985, .99)), 'blue'), cola=bottle('cola', liq('cola', (26, 10, 8)), 'black'), peach=bottle('peach', liq('peach', (222, 164, 146), .2), 'pink'), can1=bottle('can1', None, None, .124, .029, 'can'), can2=bottle('can2', None, None, .130, .030, 'can')); R_ = random.Random(4)
    SH = [('can1 can1 can1 can1 can2 can2 can2 can2 can1 can1', .24), ('tea tea tea tea tea ice ice ice ice', .26), ('green green green water water water water cola cola', .26), ('ice ice tea tea tea peach peach peach cola', .26), ('water water water water water green green tea', .26)]; z = zt - .02
    for j, (ks, dz) in enumerate(SH):
        z -= dz; bx('sh', i0, Y0 + .03, z - .006, i1, Y1 - .05, z - .002, 'white', .001); [tube(N + 'sw', [(i0, y, z - .001), (i1, y, z - .001)], .0022, M('white'), C(), 5, smooth=False) for y in (Y1 - .05, Y1 - .15)]; bx('pt', i0, Y1 - .050, z - .026, i1, Y1 - .046, z + .006, 'grey', .001); L = ks.split(); n = len(L)
        for a, k in enumerate(L):
            x = X1 - .078 - (X1 - X0 - .156) * a / (n - 1)
            for d in range(3):
                if R_.random() < (.26, .10, .05)[d]: continue
                dup(B[k], (x + R_.uniform(-.003, .003), Y1 - .088 - d * .074 - R_.uniform(0, .010), z), (0, 0, math.pi + R_.uniform(-.75, .75)))
        for q in range(5): g_ = recuv(grid(f'{N}tag{j}{q}', .040, .028, 1, 1, M('goods'), C(), plane='XZ', smooth=False), tagcut((j * 2 + q) % 5)); g_.matrix_world = at(X1 - .12 - q * .135 + .01 * math.sin(j * 3 + q), Y1 - .0445, z - .009, 'S') @ Matrix.Rotation(.04 * math.sin(q * 5 + j), 4, 'Y')
        if j == 2: dup(B['green'], (X0 + .30, Y1 - .085, z + .032), (D90, 0, D90 + .25))      # 倒了一瓶
    paper('addtime', at(X1 - .10, Y1 + .026, 1.43, 'S'), s=.8, rot=-2.)
    paper('energy', Matrix.Translation((X1 + .001, -1.24, 1.45)) @ Matrix.Rotation(D90, 4, 'Z'), rot=1.5); paper('hot', Matrix.Translation((X1 + .001, -1.30, 1.02)) @ Matrix.Rotation(D90, 4, 'Z'), s=.72, rot=-1.2, curl='br'); paper('ticket', Matrix.Translation((X0 - .001, -1.28, 1.35)) @ Matrix.Rotation(-D90, 4, 'Z'), s=.9)
    for i, (x, r) in enumerate(((3.50, .1), (3.86, -.14))): q = dup(carton_n(), (x, -1.30, Z + .001), (0, 0, math.pi + r))
    for b in B.values(): BOT[b.name] = b; TMP.append(b)
    return B
BOT = {}; _ct = {}; TMP = []      # TMP：只当模子用的，摆完删掉
def carton_n():
    if 'c' not in _ct or not _alive(_ct['c']): _ct['c'] = carton('cartonside', .40, .30, .25); TMP.append(_ct['c'])
    return _ct['c']
def _alive(o):
    try: return bool(o.name)
    except ReferenceError: return False

# ---------- 收银台 ----------
def counter(light, B):
    x0, x1, y0, y1 = KX0, KX1, KY0, KY1; kbx('kf', x0, y0, .0, x1, y0 + .020, 1.06); kbx('ke', x0, y0 + .02, .0, x0 + .020, y1, 1.06); kbx('ke2', x1 - .02, y0 + .02, .0, x1, y1, 1.06)
    kbx('ktop', x0 - .03, y0 - .04, 1.062, x1 + .02, y0 + .30, 1.10, .010, seg=4); kbx('kwork', x0 + .02, y0 + .02, .735, x1 - .02, y1, .76, .004); kbx('kback', x0 + .02, y0 + .262, .76, x1 - .02, y0 + .280, 1.062, .002); kbx('kshelf', x0 + .02, y0 + .02, .35, x1 - .02, y1 - .15, .37); bx('kedge', x0 - .032, y0 - .042, 1.066, x1 + .022, y0 - .038, 1.096, 'trim', .002)
    f = lambda x, z, k, **a: paper(k, at(x, y0 - .001, z, 'N'), **a); f(5.12, .70, 'hours', rot=.6, curl='br'); f(5.66, .70, 'id_', rot=-.8, curl='bl'); f(6.22, .68, 'match', s=.72, rot=1., curl='tr')
    # 台面上（面朝门的一边）
    Z = 1.1; jar = lathe(N + 'jar', [(0, .003), (.060, .0), (.066, .006), (.066, .150), (.056, .170), (.056, .182), (.053, .182), (.053, .168), (.063, .148), (.063, .008), (0, .006)], 32, M('acry'), C(), loc=(6.30, -.46, Z)); lathe(N + 'jarl', [(.058, .176), (.060, .178), (.060, .196), (.056, .200), (0, .201)], 28, M('red'), C(), loc=(6.30, -.46, Z)); R_ = random.Random(6); cs = [liq(f'c{i}', c, .15) for i, c in enumerate(((170, 34, 30), (206, 150, 50), (70, 130, 64), (206, 120, 140), (200, 104, 34)))]; balls = [lathe(N + f'cd{i}', [(0, -.0125), (.0085, -.0092), (.0125, 0), (.0085, .0092), (0, .0125)], 10, m, C()) for i, m in enumerate(cs)]
    for i in range(46): a, r_, h = R_.uniform(0, 6.28), .050 * R_.random() ** .5, .020 + (i / 46) * .10; dup(balls[i % 5], (6.30 + r_ * math.cos(a), -.46 + r_ * math.sin(a), Z + h), (R_.uniform(0, 3), 0, 0))
    lp = carton('box2', .125, .115, .095); lp.location = (6.49, -.38, Z); lp.rotation_euler = (0, 0, .12); st = tube(N + 'lpt', [(0, 0, 0), (0, 0, .11)], .0018, M('white'), C(), 6, smooth=False)      # 棒棒糖插座
    for i in range(16): x, y = 6.452 + (i % 4) * .025, -.415 + (i // 4) * .024; a, b = R_.uniform(-.24, .24), R_.uniform(-.24, .24); dup(st, (x, y, Z + .078), (a, b, 0)); q = Matrix.Rotation(b, 4, 'Y') @ Matrix.Rotation(a, 4, 'X') @ Vector((0, 0, .118)); dup(balls[(i * 3) % 5], (x + q.x, y + q.y, Z + .078 + q.z), None, 1.05)
    TMP.extend([st] + balls)
    b1, b2 = carton('box1', .20, .10, .075), carton('box2', .19, .09, .07); b1.location = (5.52, -.42, Z); b1.rotation_euler = (0, 0, .06); dup(b1, (5.525, -.415, Z + .076), (0, 0, -.05)); b2.location = (5.76, -.44, Z); b2.rotation_euler = (0, 0, -.09); dup(b2, (5.755, -.43, Z + .071), (0, 0, .10))
    q = label('bell', at(4.90, -.50, Z + .088, 'N') @ Matrix.Rotation(-.20, 4, 'X'), .12, .16); bl = grp('ring', [lathe(N + 'rg', [(.0, .0), (.036, .0), (.037, .004), (.034, .008)], 32, M('black'), C()), lathe(N + 'rd', [(.0325, .009), (.0335, .011), (.030, .022), (.020, .032), (.006, .037), (0, .037)], 32, M('chrome'), C()), lathe(N + 'rk', [(.003, .036), (.003, .043), (.006, .044), (.006, .047), (0, .048)], 14, M('chrome'), C())]); bl.location = (4.86, -.385, Z); bx('qb', 4.838, -.499, Z, 4.962, -.440, Z + .012, 'acry', .002)
    cup = lathe(N + 'pen', [(0, .003), (.036, 0), (.038, .004), (.038, .098), (.036, .098), (.036, .006), (0, .006)], 24, M('blue'), C(), loc=(6.02, -.46, Z)); [tube(N + 'pn', [(6.02 + .02 * math.cos(a), -.46 + .02 * math.sin(a), Z + .01), (6.02 + .045 * math.cos(a), -.46 + .045 * math.sin(a), Z + .165)], .0040, M(k), C(), 7, smooth=False) for a, k in ((.3, 'black'), (2.1, 'red'), (4., 'blue'))]
    ash = lathe(N + 'ash', [(0, .004), (.050, .0), (.058, .004), (.062, .026), (.056, .028), (.050, .010), (0, .009)], 32, M('glass'), C(), loc=(5.13, -.40, Z + .0195)); bt = tube(N + 'butt', [(0, 0, 0), (.026, 0, 0)], .0038, M('paperw'), C(), 8, smooth=False); bt2 = tube(N + 'butf', [(0, 0, 0), (.014, 0, 0)], .0040, M('amber'), C(), 8, smooth=False)
    for i in range(7): a, x, y = R_.uniform(0, 6.28), 5.13 + R_.uniform(-.028, .028), -.40 + R_.uniform(-.028, .028); dup(bt, (x, y, Z + .0335 + i * .002), (0, R_.uniform(-.2, .1), a)); dup(bt2, (x - .013 * math.cos(a), y - .013 * math.sin(a), Z + .034 + i * .002), (0, 0, a))
    TMP.extend([bt, bt2]); dup(B['tea'], (6.08, -.36, Z), (0, 0, .4)); dup(B['water'], (6.57, -.56, Z), (0, 0, 2.))
    for i, (x, y, r) in enumerate(((5.33, -.52, .3), (5.36, -.50, -.4))): p = grid(N + 'slip', .058, .13, 3, 7, M('paperw'), C(), lambda u, v: ((u - .5) * .058, (v - .5) * .13, .0015 + .012 * (2 * v - 1) ** 2)); place(p, (x, y + .06, Z + .0205 + i * .001), (0, 0, r))
    # 里面：收银的电脑（屏幕朝北）
    from props import lcd as L
    Zw = .76; mo = L.monitor(.44, True, f'{ROOT}/scene/{T}deskscr.jpg', c=C()); place(mo, (5.42, -.16, Zw), (0, 0, .10)); kb = L.keyboard(C()); place(kb, (5.44, .015, Zw), (0, 0, .04)); ms = L.mouse(C()); place(ms, (5.14, .01, Zw), (0, 0, -.1))
    l = LT.lamp(N + 'cscr', (5.42 - .02, -.10, Zw + .28), 1.1, (.72, .84, 1.), kind='AREA', look=(5.40, 1., .95), sx=.40, sy=.24); l.visible_camera = l.visible_glossy = False
    bx('cash', 5.86, -.26, Zw, 6.24, .06, Zw + .10, 'black', .004); bx('cashk', 5.98, .058, Zw + .045, 6.12, .062, Zw + .065, 'chrome', .001); bx('idr', 5.92, -.20, Zw + .10, 6.06, -.02, Zw + .145, 'cream', .010, seg=4); lathe(N + 'mug', [(0, .004), (.036, .0), (.038, .004), (.040, .092), (.0375, .092), (.035, .008), (0, .007)], 28, M('white'), C(), loc=(4.92, -.12, Zw)); nb = [bx('nb', 4.96, -.10, Zw, 5.12, .07, Zw + .014, 'paperw', .001), bx('nbc', 4.958, -.102, Zw + .014, 5.122, .072, Zw + .016, 'red', .0006)]
    calc = grp('calc', [bx('c0', -.06, -.085, 0, .06, .085, .016, 'cream', .004), bx('c1', -.05, .045, .0155, .05, .075, .0175, 'jade', .001)] + [bx('c2', -.049 + i * .0255, -.072 + j * .0235, .0155, -.030 + i * .0255, -.056 + j * .0235, .0195, 'black' if i < 3 else 'red', .0015) for i in range(4) for j in range(4)]); calc.location = (5.74, -.03, Zw); calc.rotation_euler = (0, 0, math.pi - .25)
    tis = grp('tissue', [bx('t0', -.11, -.055, 0, .11, .055, .075, 'blue', .003), bx('t1', -.055, -.014, .074, .055, .014, .0765, 'white', .001)]); tis.location = (4.98, -.17, Zw + .016); tis.rotation_euler = (0, 0, .2); tw = grid(N + 'tw', 1, 1, 10, 10, M('paperw'), C(), lambda u, v: ((u - .5) * (.09 + .05 * v), .010 * math.sin(u * 9) * (.4 + v) + .02 * v * v, .076 + .075 * v * (1 - .5 * (2 * u - 1) ** 2))); put(tw, Matrix.Translation((4.98, -.17, Zw + .016)) @ Matrix.Rotation(.2, 4, 'Z'))
    for i, (x, z, k, r) in enumerate(((5.30, 1.015, 'sticky', .06), (5.66, 1.00, 'pinkn', -.10), (6.10, .98, 'sticky', .04), (6.19, .93, 'pinkn', -.05), (4.95, .97, 'sticky', .1))): q = recuv(grid(N + 'st', .075, .075, 3, 5, M('post'), C(), lambda u, v: ((u - .5) * .075, -.0015 - .012 * (1 - v) ** 2, (v - .5) * .075)), cut('sticky', i % 4, 4, 1)); put(q, Matrix.Translation((x, KY0 + .281, z)) @ Matrix.Rotation(math.pi, 4, 'Z') @ Matrix.Rotation(r, 4, 'Y'))
    cd = [bx('cd', -.043, -.027, i * .0009, .043, .027, (i + 1) * .0009, 'card', 0) for i in range(14)]; [setattr(o, 'rotation_euler', (0, 0, .09 * math.sin(i * 7))) for i, o in enumerate(cd)]; g = grp('cards', cd); g.location = (6.36, -.02, Zw)
    tube(N + 'kc', [(5.42, -.20, Zw + .10), (5.38, -.28, Zw + .03), (5.55, -.30, Zw + .004), (5.80, -.29, Zw + .004), (6.30, -.31, Zw + .01), (6.45, -.30, Zw - .10)], .0032, M('black'), C(), 6); tube(N + 'kc', [(5.44, -.05, Zw + .012), (5.50, -.12, Zw + .004), (5.62, -.22, Zw + .004), (5.72, -.29, Zw + .02)], .0022, M('black'), C(), 6)
    bx('pst', 6.30, -.24, Zw, 6.58, -.185, Zw + .032, 'cream', .005); [bx('psh', 6.325 + i * .045, -.222, Zw + .031, 6.350 + i * .045, -.203, Zw + .0325, 'black', 0) for i in range(5)]; tube(N + 'keys', [(6.17, .063, Zw + .055), (6.17, .075, Zw + .02), (6.172, .072, Zw - .03)], .0010, M('red'), C(), 5)
    ph = grp('phn', [box(N + 'pb', (.046, .106, .015), (0, 0, .0075), mat=M('grey'), c=C(), bev=.005, seg=4), box(N + 'ps', (.034, .030, .001), (0, .026, .0152), mat=M('jade'), c=C(), bev=0)] + [box(N + 'pk', (.0095, .0062, .0016), ((i - 1) * .0125, -.006 - jj * .0095, .0155), mat=M('white'), c=C(), bev=.0006) for i in range(3) for jj in range(4)]); ph.location = (5.93, -.10, Zw + .146); ph.rotation_euler = (0, 0, .4); dup(B['ice'], (4.86, .02, Zw), (0, 0, 1.)); mt = label('mat', Matrix.Translation((5.32, -1.18, .006)) @ Matrix.Rotation(.06, 4, 'Z') @ Matrix.Rotation(-D90, 4, 'X'), 1.05, .62); bx('matb', 4.80, -1.49, .0, 5.84, -.87, .005, 'black', .002).rotation_euler = (0, 0, .06)
    n1 = cupn('noodle3'); n1.location = (6.50, -.06, Zw); n1.rotation_euler = (0, 0, 2.2); [tube(N + 'chop', [(6.50 - .10, -.06 - .03 + .012 * k, Zw + .119 + .001 * k), (6.50 + .13, -.06 + .02 + .010 * k, Zw + .1175)], .0026, M('wood'), C(), 6, smooth=False) for k in range(2)]
    R2 = random.Random(12); coin = lathe(N + 'coin', [(0, 0), (.0118, 0), (.0125, .0004), (.0125, .0014), (.0118, .0018), (0, .0018)], 24, M('chrome'), C()); TMP.append(coin); [dup(coin, (5.60 + R2.gauss(0, .035), -.555 + R2.gauss(0, .012) + .05, 1.1005 + .0004 * i), (0, 0, i)) for i in range(7)]
    for i in range(5): q = grid(N + 'slp', .058, .12, 3, 7, M('paperw'), C(), lambda u, v, i=i: ((u - .5) * .058, (v - .5) * .12, .001 + .010 * (2 * v - 1) ** 2 * (1 + .4 * math.sin(i)))); place(q, (5.66 + R2.uniform(-.06, .10), .055 + R2.uniform(-.02, .02), Zw + .001 + i * .0015), (0, 0, R2.uniform(-1.2, 1.2)))
    nw = [box(N + 'news', (.27, .37, .004), (0, 0, .002 + i * .0045), (0, 0, .05 * math.sin(i * 4)), M('paperw' if i % 2 else 'grey'), C(), .001) for i in range(4)]; g = grp('news', nw); g.location = (5.20, -.45, 1.1); g.rotation_euler = (0, 0, D90 + .12); paper('mist', Matrix.Translation((5.20, -.45, 1.1185)) @ Matrix.Rotation(D90 + .15, 4, 'Z') @ Matrix.Rotation(-D90, 4, 'X'), s=.60, wave=.0006)
    ch = grp('stool', [lathe(N + 'sst', [(0, .0), (.165, .0), (.172, .012), (.170, .040), (.150, .052), (0, .056)], 36, M('black'), C(), loc=(0, 0, .47)), lathe(N + 'ssp', [(.022, .06), (.022, .47)], 16, M('chrome'), C()), lathe(N + 'ssb', [(.21, 0), (.21, .012), (.17, .022), (.03, .05), (.022, .06)], 36, M('chrome'), C())]); ch.location = (5.40, .52, 0)
def noodlerack(B):
    """东墙边的铁丝架：桶面、零食、香烟柜的位置放了纸箱"""
    x0, x1, y0, y1 = 6.64, 6.97, .20, 1.30; w = M('white'); o = [tube(N + 'np', [(x, y, 0), (x, y, 1.62)], .009, w, C(), 8, smooth=False) for x in (x0, x1) for y in (y0, y1)]; Zs = (.12, .52, .90, 1.24, 1.58)
    for z in Zs: o += [tube(N + 'nr', [(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)], .0042, w, C(), 6, smooth=False, cyclic=True)] + [tube(N + 'nw', [(x0 + (x1 - x0) * k / 7, y0, z), (x0 + (x1 - x0) * k / 7, y1, z)], .0020, w, C(), 5, smooth=False) for k in range(1, 7)] + [tube(N + 'nw', [(x0, y0, z + .05), (x0, y1, z + .05)], .0026, w, C(), 5, smooth=False)]
    grp('rack', o); CN = [cupn(f'noodle{i}') for i in (1, 2, 3)]; R_ = random.Random(9)
    for z, ks in ((.90, (0, 0, 0, 1, 1, 2, 2)), (1.24, (1, 1, 0, 0, 0, 0, 2)), (.52, (2, 2, 2, 0, 0, 1, 1))):
        for j, k in enumerate(ks):
            for d in range(2):
                for s in range(2):
                    if (d == 0 and s == 1 and R_.random() < .45) or (s == 0 and d == 0 and R_.random() < .08): 
                        if s == 0: break
                        continue
                    dup(CN[k], (x0 + .085 + d * .155, y0 + .085 + j * .153 + R_.uniform(-.004, .004), z + .004 + s * .113), (0, 0, -D90 + R_.uniform(-.4, .4)))
    TMP.extend(CN); BG = [bagp(k, seed=i) for i, k in enumerate(('chips', 'spicy', 'seeds', 'squid'))]
    for j in range(8):
        for d in range(2): dup(BG[(j // 2) % 4], (x0 + .05 + d * .10 + R_.uniform(-.01, .01), y0 + .08 + j * .135, 1.586), (R_.uniform(-.25, -.05), 0, -D90 + R_.uniform(-.2, .2)))
    TMP.extend(BG); dup(carton_n(), (6.80, .45, .125), (0, 0, D90 + .05)); dup(carton_n(), (6.80, .96, .125), (0, 0, D90 - .04))

# ---------- 门和门外 ----------
def door(light):
    x0, x1, y, Z = 4.6, 6., -1.68, 2.2; o = []
    for a, b, c_, d in ((x0, 0, x0 + .05, Z), (x1 - .05, 0, x1, Z), (x0, Z - .05, x1, Z)): o.append(bx('df', a, y - .06, b, c_, y + .06, d, 'doorf', .003))
    grp('dframe', o); bx('dsill', x0, -1.8, -.02, x1, -1.6, .012, 'steel', .003)
    for s, (a, b, ang) in enumerate(((x0 + .052, (x0 + x1) / 2 - .004, .0), ((x0 + x1) / 2 + .004, x1 - .052, .10))):
        w = b - a; h = Z - .07; q = [bx('dl', 0, -.02, 0, .055, .02, h, 'doorf', .003), bx('dl', w - .055, -.02, 0, w, .02, h, 'doorf', .003), bx('dl', .055, -.02, 0, w - .055, .02, .16, 'doorf', .003), bx('dl', .055, -.02, h - .07, w - .055, .02, h, 'doorf', .003), bx('dg', .05, -.004, .15, w - .05, .004, h - .06, 'glassd', 0)]; hx = w - .10 if s == 0 else .10; q += [tube(N + 'dh', [(hx, sg * .02, .92), (hx, sg * .062, .94), (hx, sg * .062, 1.36), (hx, sg * .02, 1.38)], .011, M('chrome'), C(), 12, sub=5) for sg in (1, -1)]; g = grp(f'dleaf{s}', q, Matrix.Translation((a if s == 0 else b, y, .012)) @ Matrix.Rotation(ang, 4, 'Z') @ (Matrix.Identity(4) if s == 0 else Matrix.Translation((-w, 0, 0)))); mw = g.matrix_world
        for k, x, z, a_ in ((('match', .34, 1.52, dict(s=.72, rot=.8)), ('lost', .16, 1.05, dict(s=.7))) if s == 0 else (('hours', .38, 1.46, dict(rot=-.7)), ('addtime', .54, .98, dict(s=1.1, rot=2.)))): paper(k, mw @ Matrix.Translation((x, .0055, z)) @ Matrix.Rotation(math.pi, 4, 'Z'), **a_)
    e = label('exit_', at(5.30, -1.572, 2.42, 'S'), .36, .15, mat=emitatlas('exit', 1.3)); bx('exb', 5.11, -1.6, 2.335, 5.49, -1.574, 2.505, 'white', .004)
    for s in (0,): l = LT.lamp(N + 'exitl', (5.30, -1.54, 2.42), .5, (.25, 1., .55), kind='AREA', look=(5.3, 0, 2.2), sx=.34, sy=.13); l.visible_camera = l.visible_glossy = False
    for a, b, c_, d in ((-.1, -.1, 4.6, 3.3), (6., -.1, 7.1, 3.3), (4.6, 2.2, 6., 3.3)): bx('fac', a, -1.80, b, c_, -1.606, d, pbr.pbr(N + 'facm', 'plastered_wall_04', 2.4, (.62, .60, .56)), .004)      # 外墙：门洞两侧的厚度也靠它
    bx('sgb', 3.95, -1.95, 2.28, 6.65, -1.80, 2.90, 'red', .01); label('sign', at(5.30, -1.952, 2.59, 'N'), 2.64, .586, mat=emitatlas('sign', .9 if light == 'eve' else .5))      # 店招灯箱
    # 门外：台阶、路面、夜街背景、店招的红光
    mesh_obj(N + 'pave', [(1, -8, -.12), (10, -8, -.12), (10, -1.8, -.12), (1, -1.8, -.12)], [(0, 1, 2, 3)], pbr.pbr(N + 'pavem', 'asphalt_04', 2., (.6, .6, .62), rough=.5), C()); bx('step', 4.2, -2.4, -.13, 6.4, -1.8, -.01, 'grey', .01)
    g = mesh_obj(N + 'street', [(-1.5, -7.6, -1.75), (12.5, -7.6, -1.75), (12.5, -7.6, 5.25), (-1.5, -7.6, 5.25)], [(3, 2, 1, 0)], pbr.emit('EM_rm_street', (1, 1, 1), 1.3 if light == 'eve' else .5, f'{ROOT}/scene/{T}street.jpg'), C(), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)]); g['bg'] = 1
    l = LT.lamp(N + 'neon', (5.3, -2.6, 2.5), 14. if light == 'eve' else 5., (1., .16, .08), kind='AREA', look=(5.3, -2.6, 0), sx=2.4, sy=.15); l.visible_camera = False
    LT.lamp(N + 'streetl', (7.4, -5.5, 4.6), 60. if light == 'eve' else 25., (1., .62, .28), .12)

# ---------- 电器、杂物 ----------
def ac(m4):
    """立式空调：发黄的白塑料柜，上面出风口百叶，中间一块深色面板"""
    W, D, Hh = .50, .33, 1.76; o = [bx('ab', -W / 2, -D, .0, W / 2, 0, Hh, 'enamc', .022, seg=5), bx('ag', -W / 2 + .035, -D - .002, Hh - .34, W / 2 - .035, -D + .01, Hh - .06, 'black', .004), bx('ap', -W / 2 + .05, -D - .004, 1.10, W / 2 - .05, -D + .01, 1.32, 'dome', .008, seg=4), bx('aj', -W / 2 - .001, -D - .001, 1.045, W / 2 + .001, 0, 1.049, 'black', 0), bx('af', -W / 2 + .01, -D + .01, -.01, W / 2 - .01, -.01, .03, 'black', .002)]
    for i in range(11): o.append(box(N + 'al', (.008, .030, .27), (-W / 2 + .05 + i * .040, -D - .001, Hh - .20), (0, 0, .5), M('cream'), C(), .002))
    for i in range(14): o.append(bx('ah', -W / 2 + .05, -D - .002, .22 + i * .046, W / 2 - .05, -D + .006, .236 + i * .046, 'black', .002))
    o += [bx('ad', -.05, -D - .0052, 1.20, .05, -D, 1.24, pbr.emit('EM_rm_aclcd', (.3, 1., .55), .8), .001)]; g = grp('ac', o, m4)
    for i, x in enumerate((-.12, .0, .11)):      # 出风口系的红布条
        t = grid(N + 'rib', .012, .20, 1, 8, M('red'), C(), lambda u, v, k=i: ((u - .5) * .012 + .01 * math.sin(v * 5 + k), -.02 - .10 * (1 - v) ** .8 - .012 * math.sin(v * 7 + k), v * .14)); t.matrix_world = m4 @ Matrix.Translation((x, -D, Hh - .36))
    tube(N + 'apipe', [m4 @ Vector(p) for p in ((.20, -.05, .30), (.30, -.03, .34), (.34, -.02, .8), (.34, -.02, 2.2), (.30, .01, 2.30))], .032, M('cream'), C(), 12)
def dispenser(m4):
    o = [bx('wb', -.155, -.32, .0, .155, 0, .95, 'enam', .016, seg=4), bx('wr', -.12, -.322, .60, .12, -.25, .84, 'black', .006), bx('wt', -.13, -.355, .565, .13, -.31, .590, 'grey', .004), bx('wt1', -.065, -.350, .74, -.035, -.315, .79, 'red', .004), bx('wt2', .035, -.350, .74, .065, -.315, .79, 'blue', .004), lathe(N + 'wj', [(.045, .945), (.055, .97), (.10, .995), (.134, 1.03), (.137, 1.06), (.130, 1.075), (.137, 1.09), (.137, 1.16), (.130, 1.175), (.137, 1.19), (.137, 1.27), (.120, 1.30), (.02, 1.305), (0, 1.300)], 40, M('jug'), C(), loc=(0, -.16, 0)), lathe(N + 'wc', [(.11, .945), (.115, .955), (.08, .965)], 32, M('white'), C(), loc=(0, -.16, 0))]; return grp('water', o, m4)
def fan(m4, yaw=0., on=True):
    """壁扇：底座、弯臂、电机、前后网罩、三片扇叶、拉绳"""
    Fm = Matrix.Translation((0, -.24, .06)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(.18, 4, 'X'); R0 = .20; w = M('grey'); body = [bx('fb', -.05, -.022, -.13, .05, 0, .05, 'cream', .008), tube(N + 'fa', [(0, -.02, -.06), (0, -.09, -.07), (0, -.16, -.04), (0, -.20, .03)], .016, M('cream'), C(), 12)]; hd = [put(lathe(N + 'fm', [(0, -.10), (.045, -.095), (.058, -.07), (.058, -.01), (.040, .0), (.012, .004), (.010, .05), (.0, .05)], 28, M('cream'), C()), Matrix.Rotation(D90, 4, 'X'))]
    def ring(r, y, t=.0022, res=5): return tube(N + 'fr', [(r * math.cos(a), y, r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], t, w, C(), res, smooth=False, cyclic=True)
    hd += [ring(R0, -.045, .0038, 7), ring(.13, -.100, .0018), ring(.045, -.108, .0022)] + [lathe(N + 'fc', [(0, -.004), (.040, -.003), (.044, .003), (0, .004)], 28, M('blue'), C(), loc=(0, -.110, 0), rot=(D90, 0, 0))]
    for i in range(48): a = 2 * math.pi * i / 48; c_, s_ = math.cos(a), math.sin(a); hd.append(tube(N + 'fw', [(.044 * c_, -.108, .044 * s_), (.13 * c_, -.101, .13 * s_), (.185 * c_, -.078, .185 * s_), (R0 * c_, -.045, R0 * s_), (.185 * c_, -.012, .185 * s_), (.06 * c_, .012, .06 * s_)], .0011, w, C(), 4, smooth=False, fill=False))
    for k in range(3):
        def bl(u, v, k=k): r = .030 + .148 * u; a = 2.094 * k + .3 + (v - .5) * (1.25 - .25 * u) + .35 * u; return (r * math.cos(a), -.052 + (v - .5) * .042 * (1 - .4 * u), r * math.sin(a))
        hd.append(solidify(grid(N + 'fbl', 1, 1, 8, 6, liq('blade', (70, 120, 170), .25), C(), bl), .002))
    for o in hd: put(o, Fm)
    g = grp('fan', body + hd, m4); tube(N + 'fcord', [m4 @ Vector(p) for p in ((.03, -.02, -.13), (.032, -.03, -.35), (.03, -.028, -.52))], .0012, M('white'), C(), 5); return g
def clock(m4):
    o = [lathe(N + 'kr', [(0, 0), (.150, 0), (.156, .006), (.156, .030), (.148, .038), (.140, .036), (.137, .026)], 56, M('red'), C(), rot=(D90, 0, 0))]; n = 48; V = [(0, -.024, 0)] + [(.139 * math.sin(6.2832 * i / n), -.024, .139 * math.cos(6.2832 * i / n)) for i in range(n)]; F = [(0, 1 + (i + 1) % n, 1 + i) for i in range(n)][:]; f = mesh_obj(N + 'kf', V, F, M('post'), C(), False, [(.5 + V[k][0] / .278 * .98, .5 + V[k][2] / .278 * .98) for q in F for k in q]); recuv(f, atlas('post')['clockface']); o.append(f)
    for L, w, a, y in ((.072, .0085, 260, .0265), (.108, .0055, 240, .0285), (.115, .0016, 95, .0300)): h = box(N + 'kh', (w, .0012, L + .018), (0, 0, (L - .018) / 2), mat=M('black' if w > .002 else 'red'), c=C(), bev=.0004); put(h, Matrix.Translation((0, -y, 0)) @ Matrix.Rotation(math.radians(a), 4, 'Y')); o.append(h)
    return grp('clock', o, m4)
def bits():
    bx('ext', .03, -.10, .0, .30, .42, .62, 'red', .008); bx('extl', .299, -.08, .56, .303, .40, .605, 'black', .002)      # 灭火器箱
    b = grp('bin', [lathe(N + 'bn', [(0, .004), (.125, .0), (.130, .006), (.160, .34), (.166, .345), (.166, .355), (.155, .352), (.125, .012), (0, .010)], 32, M('trash'), C())]); b.location = (1.42, -1.33, 0)
    s = grid(N + 'bagl', 1, 1, 60, 8, pbr.solid('SH_rm_bagl', (.03, .03, .032), .25, 'plastic', coat=.3), C(), lambda u, v: tuple((.169 + (.006 * math.sin(u * 44) + .008 * noise.noise(Vector((u * 40, v * 2, 0)))) * (v + .3) - .010 * (1 - v)) * q for q in (math.cos(u * 6.2832), math.sin(u * 6.2832))) + (.360 - (.11 + .03 * math.sin(u * 13)) * v + .006 * math.sin(u * 31),)); s.location = b.location      # 套的黑塑料袋，翻在桶沿外
    R_ = random.Random(5); CN = cupn('noodle1'); CN.location = (1.38, -1.30, .30); CN.rotation_euler = (.6, .3, 1.); dup(CN, (1.47, -1.36, .33), (-.5, .7, 2.)); B2 = [o for o in BOT.values() if _alive(o)]
    if B2: dup(B2[1], (1.50, -1.27, .28), (.5, .4, 0)); dup(B2[3], (1.62, -1.40, .031), (D90, 0, .5))
    bk = lathe(N + 'bkt', [(0, .004), (.105, .0), (.110, .005), (.140, .26), (.146, .262), (.146, .27), (.136, .268), (.105, .010), (0, .009)], 36, M('bucket'), C(), loc=(2.92, -1.38, 0)); lathe(N + 'bktw', [(0, .10), (.118, .10)], 32, liq('wat', (70, 66, 58), .06), C(), loc=(2.92, -1.38, 0)); tube(N + 'mop', [(2.94, -1.36, .16), (3.02, -1.50, .9), (3.06, -1.575, 1.42)], .011, M('wood'), C(), 10, smooth=False)
    for i in range(34): a = R_.uniform(0, 6.28); r = R_.uniform(.03, .11); tube(N + 'mp', [(2.94, -1.36, .20), (2.94 + r * .5 * math.cos(a), -1.36 + r * .5 * math.sin(a), .19), (2.93 + r * math.cos(a), -1.37 + r * math.sin(a), .10)], .0045, M('rag'), C(), 5, sub=3)
def build(state, light):
    _ct.clear(); BOT.clear(); TMP.clear(); B = cooler(light); counter(light, B); noodlerack(B); door(light); ac(at(.42, -1.585, 0, 'S', .10)); dispenser(at(.98, -1.585, 0, 'S', -.04)); fan(at(.0, 7.62, 2.30, 'W'), .35); fan(at(7., 3.75, 2.18, 'E'), -.25); clock(at(2.10, -1.599, 2.16, 'S')); bits(); dup(carton_n(), (.22, .0, .625), (0, 0, D90 + .1)); [bpy.data.objects.remove(o) for o in TMP]
