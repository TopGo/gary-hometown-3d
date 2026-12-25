"""room：网吧的屋子。墙地顶、柱梁、灯、海报在这里；门、收银台、饮料柜、空调风扇在 room_front.py。贴图 work/room.py、work/room_post.py。"""
from cafe.room_kit import *
from cafe import blocks as B
WARM = (1., .88, .70)
# 灯盘（中心 x、y，late 还亮不亮）；第一个就是AI 画面正上方那盏
SZ, SY0, SX0 = 2.455, 8.36, 6.10      # 北头和东北角低一截的石膏板吊顶：底面高、南沿 y、东边那条的西沿 x
# 灯盘：(中心 x, y, z, 宽, 长, 亮度, 贴图, late 还亮不亮)。第一个是AI 画面左上那盏长的
PANELS = [(.74, 9.58, SZ, .6, 1.2, 1.35, 'a', 0), (1.65, 6.7, H, .6, .6, .62, 'a', 0), (1.65, 3.1, H, .6, .6, 0, 'off', 0), (1.65, .1, H, .6, .6, .9, 'a', 0), (3.45, 7.3, H, .6, .6, .40, 'b', 0), (3.45, 2.5, H, .6, .6, .85, 'a', 0), (5.25, 7.3, H, .6, .6, .55, 'a', 0), (5.25, 3.7, H, .6, .6, .5, 'b', 0), (5.25, -.5, H, .6, .6, .9, 'a', 1), (6.55, 7.7, SZ, .6, 1.2, .5, 'a', 1)]
DOWN = [(4.33, 9.70, SZ, 38.), (2.55, 5.6, H, 20.), (4.75, 5.6, H, 14.), (.55, 4.3, H, 26.), (.55, 1.9, H, 18.), (6.4, 1.6, H, 20.), (2.4, -1.1, H, 16.), (5.6, 9.5, SZ, 24.)]

def wallgrid(n, side, pl, a0, a1, z0, z1, mat, ta, tw, tz, th, wob=.003, step=.25, flip=False):
    """一片墙面：带一点不平。贴图横向从屋里看从左到右，(ta,tw) 横向起点和宽，(tz,th) 竖向"""
    na, nz = max(1, round((a1 - a0) / step)), max(1, round((z1 - z0) / step)); sg = 1 if side in 'WN' else -1; V, F, UV = [], [], []
    for j in range(nz + 1):
        for i in range(na + 1):
            a, z = a0 + (a1 - a0) * i / na, z0 + (z1 - z0) * j / nz; e = 0 if i in (0, na) or j in (0, nz) else 1; d = noise.noise(Vector((a * 1.3 + hash_(n) % 50, z * 1.3, 2.))) * wob * e
            V.append({'W': (pl + d, a, z), 'E': (pl - d, a, z), 'N': (a, pl - d, z), 'S': (a, pl + d, z)}[side])
    uv = lambda q: (((a0 + (a1 - a0) * (q % (na + 1)) / na) - ta) * sg / tw, (z0 + (z1 - z0) * (q // (na + 1)) / nz - tz) / th)
    for j in range(nz):
        for i in range(na):
            q = [j * (na + 1) + i, j * (na + 1) + i + 1, (j + 1) * (na + 1) + i + 1, (j + 1) * (na + 1) + i]; q = q if side in 'WN' and side != 'W' or side == 'W' else q
            if side in 'ES': q = q[::-1]
            F.append(q); UV += [uv(p) for p in q]
    return mesh_obj(N + n, V, F, M(mat), C(), True, UV)
def dadorun(n, side, pl, a0, a1, off=0.):
    """墙裙一段：贴面板鼓出 8 毫米，上面压条，下面踢脚"""
    sg = 1 if side in 'WS' else -1; p = pl + sg * .008; wallgrid(n, side, p, a0, a1, 0, DZ, 'dado', off, 2.44, 0, DZ, .0015, .4); L = a1 - a0; m = (a0 + a1) / 2
    def bar(k, z, h, d, mat, bev=.004):
        s = (d, L, h) if side in 'WE' else (L, d, h); q = pl + sg * d / 2; o = box(N + n + k, s, (q, m, z) if side in 'WE' else (m, q, z), mat=M(mat), c=C(), bev=bev, seg=3)
        if side in 'NS': return o
        return o
    bar('cap', DZ + .008, .034, .024, 'trim', .008); bar('cap2', DZ - .022, .018, .015, 'trim', .005); bar('sk', .05, .10, .016, 'black', .004)
def shell():
    W3 = 12.2 / 3; UH = H - DZ
    for i in range(3): wallgrid(f'wW{i}', 'W', 0., -1.6 + i * W3, -1.6 + (i + 1) * W3, DZ, H, f'wall_W{i}', -1.6 + i * W3, W3, DZ, UH)
    wallgrid('wN', 'N', 10.6, 0, 7, DZ, H, 'wall_N', 0, 7, DZ, UH)
    for i in range(2): wallgrid(f'wE{i}', 'E', 7., -1.6 + i * 6.1, 4.5 + i * 6.1, DZ, H, f'wall_E{i}', 4.5 + i * 6.1, 6.1, DZ, UH)
    for k, (a0, a1, z0) in enumerate(((0, 4.6, DZ), (4.6, 6., 2.2), (6., 7., DZ))): wallgrid(f'wS{k}', 'S', -1.6, a0, a1, z0, H, 'wall_S', 7, 7, DZ, UH)
    for a, b, s, p, o in ((-1.6, 4.75, 'W', 0., 0), (5.25, 8.35, 'W', 0., .61), (8.65, 10.6, 'W', 0., 1.4), (0, 7, 'N', 10.6, .3), (-1.6, 10.6, 'E', 7., 0), (0, 4.6, 'S', -1.6, 0), (6., 7., 'S', -1.6, 1.)): dadorun(f'da{s}{a:.0f}', s, p, a, b, o)
    # 西墙两根窄柱：前一根灰砖，后一根刷黄漆
    tilebox('pil', 0, 4.75, .13, 5.25, 0, H, 0.); wallgrid('pil2a', 'W', .11, 8.35, 8.65, 0, H, 'wall_W1', 6., 4.07, .2, H + .4); wallgrid('pil2s', 'N', 8.35, 0, .11, 0, H, 'wall_W1', 0, 4.07, .2, H + .4); wallgrid('pil2n', 'S', 8.65, 0, .11, 0, H, 'wall_W1', 0, 4.07, .2, H + .4)
    tilebox('col', 3.55, 5.15, 4.10, 5.70, 0, H, 0., True)
    for x, y in ((3.55, 5.15), (4.10, 5.15), (3.55, 5.70), (4.10, 5.70), (.13, 4.75), (.13, 5.25)):      # 铝护角
        sx = 1 if x in (3.55,) else -1; sy = 1 if y in (5.15, 4.75) else -1; bx('ca', x - .0025 * sx, y - .0025 * sy, .1, x + .020 * sx, y + .0006 * sy, H, 'alu', .0008); bx('cb', x - .0025 * sx, y - .0025 * sy, .1, x + .0006 * sx, y + .020 * sy, H, 'alu', .0008)
    bx('beam', 0, 4.7, 2.45, 7, 5.3, H, 'beam', .012, cuts=0); bx('beamlip', 0, 4.68, 2.45, 7, 4.72, 2.475, 'trim', .006); bx('beamlip2', 0, 5.28, 2.45, 7, 5.32, 2.475, 'trim', .006)
    for a, b, c_, d in ((0, 10.585, 7, 10.6), (0, -1.6, 7, -1.585), (0, -1.6, .015, 10.6), (6.985, -1.6, 7, 10.6)): bx('lcor', a, b, H - .022, c_, d, H, 'grid', .002)      # 顶角收边条
def tilebox(n, x0, y0, x1, y1, z0, z1, u0, col=False):
    """贴柱子的皮：col=True 用整圈展开图，否则四面都用灰砖那一段"""
    V, F, UV = [], [], []; S = [((x0, y1), (x0, y0), 0.), ((x0, y0), (x1, y0), .55), ((x1, y0), (x1, y1), 1.10), ((x1, y1), (x0, y1), 1.65)]
    if not col: S = [((x0, y0), (x1, y0), 0.), ((x1, y0), (x1, y1), 0.), ((x1, y1), (x0, y1), .275)]
    for (ax, ay), (bx_, by), u in S:
        L = math.hypot(bx_ - ax, by - ay)
        for k in range(10): z, y = z0 + (z1 - z0) * k / 10, z0 + (z1 - z0) * (k + 1) / 10; i = len(V); V += [(ax, ay, z), (bx_, by, z), (bx_, by, y), (ax, ay, y)]; F.append((i, i + 1, i + 2, i + 3)); UV += [(u / 2.2, z / 2.75), ((u + L) / 2.2, z / 2.75), ((u + L) / 2.2, y / 2.75), (u / 2.2, y / 2.75)]
    return mesh_obj(N + n, V, F, M('column'), C(), False, UV)
def floor():
    """600 砖一块块铺：每块从 25 块里挑一块、转个方向、歪零点几毫米（反光一块一块断开），缝 3 毫米"""
    R_ = random.Random(3); V, F, UV = [], [], []; g = .0015; ch = .0012
    xs = [0, .35] + [.35 + .6 * i for i in range(1, 12)]; xs = [x for x in xs if x < 7] + [7.]; ys = [-1.6 + .6 * i for i in range(21)] + [10.6]
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            if x1 - x0 < .02 or y1 - y0 < .02: continue
            cx = (x0 + x1) / 2; cy = (y0 + y1) / 2; seat = cy > .2 and any(a < cx < b for a, b in ((.75, 1.75), (1.95, 2.85), (4.15, 5.0), (5.35, 6.3))); u_ = R_.random(); q_ = (R_.randrange(13, 20) if u_ < .50 else R_.randrange(20, 25) if u_ < .60 else R_.randrange(13)) if seat else (R_.randrange(20, 25) if u_ < .14 else R_.randrange(13, 20) if u_ < .24 else R_.randrange(13)); i, j, r = q_ % 5, q_ // 5, R_.randrange(4); tx, ty, dz = R_.gauss(0, .0011), R_.gauss(0, .0011), R_.gauss(0, .0003); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            def p(x, y, z=0.): return (x, y, z + dz + (x - cx) * tx + (y - cy) * ty)
            def uv(x, y):
                a, b = (x - x0) / .6, (y - y0) / .6
                for _ in range(r): a, b = 1 - b, a
                return ((i + min(max(a, .001), .999)) / 5, (j + min(max(b, .001), .999)) / 5)
            O = [(x0 + g, y0 + g), (x1 - g, y0 + g), (x1 - g, y1 - g), (x0 + g, y1 - g)]; I = [(x0 + g + ch, y0 + g + ch), (x1 - g - ch, y0 + g + ch), (x1 - g - ch, y1 - g - ch), (x0 + g + ch, y1 - g - ch)]; k = len(V)
            V += [p(*q) for q in I] + [p(*q, -.0009) for q in O] + [p(*q, -.006) for q in O]; U = [uv(*q) for q in I] + [uv(*q) for q in O] * 2; F.append((k, k + 1, k + 2, k + 3)); UV += U[:4]
            for a in range(4):
                b = (a + 1) % 4
                for q in ((4 + a, 4 + b, b, a), (8 + a, 8 + b, 4 + b, 4 + a)): F.append(tuple(k + t for t in q)); UV += [U[t] for t in q]
    mesh_obj(N + 'floor', V, F, M('tiles'), C(), False, UV)
    mesh_obj(N + 'grout', [(0, -1.6, -.0022), (7, -1.6, -.0022), (7, 10.6, -.0022), (0, 10.6, -.0022)], [(0, 1, 2, 3)], pbr.solid(N + 'groutm', srgb(92, 84, 74), .9, 'dust'), C())
    mesh_obj(N + 'grime', [(0, -1.6, .0022), (7, -1.6, .0022), (7, 10.6, .0022), (0, 10.6, .0022)], [(0, 1, 2, 3)], M('grime'), C(), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    # 地面线槽：弧形铝盖，从西排拉到中间两排，踩扁了一截
    for y, a, b, m in ((4.62, .55, 2.98, 'alu'), (1.45, .55, 2.98, 'grey'), (8.62, 4.05, 6.42, 'grey')):      # 两头都钻进桌子底下，各露一截线
        for e, sg in ((a, -1), (b, 1)): [tube(N + 'ductw', [(e - sg * .05, y + .006 * k, .007), (e + sg * .05, y + .010 * k, .008), (e + sg * (.14 + .02 * k), y + .035 * k + .02, .006), (e + sg * .20, y + .06 * k + .05, .05 + .03 * k), (e + sg * .22, y + .07 * k + .05, .30)], .0035, M('black' if k else 'grey'), C(), 6) for k in (-1, 0, 1)]
        P = [(-.035, 0), (-.030, .0035), (-.018, .0095), (0, .0115), (.018, .0095), (.030, .0035), (.035, 0)]; n = 14; mesh_obj(N + 'duct', [(a + (b - a) * i / n, y + q[0] + .002 * noise.noise(Vector((i * .7, y, 0))), .0022 + q[1] * (1 - .3 * max(0, noise.noise(Vector((i * .9, y * 3, 1)))))) for i in range(n + 1) for q in P], [(i * 7 + k, (i + 1) * 7 + k, (i + 1) * 7 + k + 1, i * 7 + k + 1) for i in range(n) for k in range(6)], M(m), C(), True)
def ceiling(light):
    xs = [0.] + [.15 + .6 * i for i in range(12)] + [7.]; ys = [-1.6] + [-1.4 + .6 * i for i in range(21)]; R_ = random.Random(8); V, F, UV = [], [], []; pan = {(round(p[0], 2), round(p[1], 2)) for p in PANELS}; ret = {(3.45, .1), (3.45, 6.1)}; wet = {(.45, 3.1): 1, (1.05, 3.1): 6, (.45, 4.3): 12, (6.45, 6.7): 11, (2.85, 7.9): 14, (5.85, 1.3): 6, (1.05, 6.7): 1}; soot = {(1.65, 7.9): 3, (5.25, 6.1): 9, (3.45, .7): 3}; hole = (6.45, 2.5)
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            c0 = (round((x0 + x1) / 2, 2), round((y0 + y1) / 2, 2))
            if c0 in pan or c0 in ret or (4.72 < y0 and y1 < 5.28) or y0 > SY0 + .1 or (x0 > SX0 + .1 and y0 > 5.3): continue
            if c0 == hole: continue
            k = wet.get(c0, soot.get(c0)); k = R_.choice([0, 2, 4, 5, 7, 8, 10, 13, 15, 0, 2, 4, 5, 7, 8, 10, 13, 15, 3, 9]) if k is None else k; i, j, r = k % 4, k // 4, R_.randrange(4); sag = R_.uniform(.0005, .004) + (.010 if c0 in wet else 0); dz = R_.uniform(0, .002); b = len(V); n = 4
            for q in range(n + 1):
                for p in range(n + 1): u, v = p / n, q / n; V.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, H + dz - sag * 16 * u * (1 - u) * v * (1 - v)))
            def uv(t):
                a, c = V[t][0] - x0, V[t][1] - y0; a, c = min(a / .6, .999), min(c / .6, .999)
                for _ in range(r): a, c = 1 - c, a
                return ((i + min(max(a, .002), .998)) / 4, (j + min(max(c, .002), .998)) / 4)
            for q in range(n):
                for p in range(n): f = (b + q * (n + 1) + p, b + (q + 1) * (n + 1) + p, b + (q + 1) * (n + 1) + p + 1, b + q * (n + 1) + p + 1); F.append(f); UV += [uv(t) for t in f]
    mesh_obj(N + 'ceil', V, F, M('ceil'), C(), True, UV); o = []
    for x in xs[1:-1]: o += [bx('tb', x - .012, a, H - .0065, x + .012, b, H - .001, 'grid', .0012) for a, b in ((-1.6, 4.7), (5.3, 10.6))]
    for y in ys[1:-1]:
        if not 4.69 < y < 5.31: o.append(bx('tb', 0, y - .012, H - .0060, 7, y + .012, H - .001, 'grid', .0012))
    grp('tbar', o); bx('plenum', 0, -1.6, H + .35, 7, 10.6, H + .36, 'void', 0); hx, hy = hole      # 掀歪了的一块：露出黑洞和线
    t = grid(N + 'askew', .595, .595, 3, 3, M('ceil'), C(), smooth=False); recuv(t, (.5, 0, .75, .25)); place(t, (hx + .13, hy + .06, H + .075), (math.pi + .19, .10, .16)); tube(N + 'hw', [(hx - .1, hy - .3, H + .2), (hx - .08, hy - .05, H + .03), (hx - .02, hy + .1, H - .05), (hx + .05, hy + .2, H + .02), (hx + .1, hy + .4, H + .2)], .0035, M('blue'), C(), 6)
    soffit(); lamps(light); vents(ret)
def soffit():
    """北头横一条、东北角竖一条的石膏板假顶：立面、底面、接缝裂"""
    m = 'soff'; L = 10.6 - SY0
    o = [mesh_obj(N + 'so', [(x, y, SZ + .0025 * noise.noise(Vector((x, y, 0)))) for y in np.linspace(SY0, 10.6, 5) for x in np.linspace(0, 7, 15)], [(j * 15 + i, (j + 1) * 15 + i, (j + 1) * 15 + i + 1, j * 15 + i + 1) for j in range(4) for i in range(14)], M(m), C(), True), bx('sof', 0, SY0 - .012, SZ - .002, SX0, SY0 + .01, H, m, .006), bx('soe', SX0 - .012, 5.3, SZ - .002, SX0 + .01, SY0 + .01, H, m, .006)]
    o.append(mesh_obj(N + 'so2', [(x, y, SZ) for y in (5.3, SY0 + .001) for x in (SX0, 7.)], [(0, 2, 3, 1)], M(m), C()))
    bx('soc', 0, SY0 - .020, SZ - .004, SX0 - .01, SY0 - .010, SZ + .030, 'trim', .003); bx('soc2', SX0 - .020, 5.3, SZ - .004, SX0 - .010, SY0 - .01, SZ + .030, 'trim', .003)
def lamps(light):
    fr = {}; R_ = random.Random(2)
    for i, (x, y, z, w, l_, pw, k, late) in enumerate(PANELS):
        on = pw > 0 and (light == 'eve' or late); k = k if on else 'off'; m = pbr.emit(f'EM_rm_pan_{k}', (1, .97, .92), 8. if light == 'eve' else 2.6, f'{ROOT}/scene/{T}panel_{k}.jpg') if on else pbr.solid(N + 'panoff', srgb(196, 184, 156), .35, 'plastic')
        if (w, l_) not in fr:
            a, b = w / 2, l_ / 2; fr[w, l_] = grp('panfr', [bx('pf', *q, 'white', .003) for q in ((-a, -b, -.022, a, -b + .028, .012), (-a, b - .028, -.022, a, b, .012), (-a, -b + .028, -.022, -a + .028, b - .028, .012), (a - .028, -b + .028, -.022, a, b - .028, .012))]); fr[w, l_].location = (x, y, z - .001)
        else: dup(fr[w, l_], (x, y, z - .001))
        d = grid(f'{N}pan{i}', w - .052, l_ - .052, 1, 1, m, C(), smooth=False); place(d, (x, y, z - .007), (math.pi, 0, 0))
        if on: q = LT.lamp(f'{N}L{i}', (x, y, z - .026), 52. * pw if light == 'eve' else 11. * pw, WARM, kind='AREA', look=(x, y, 0), sx=w - .06, sy=l_ - .06); q.visible_camera = q.visible_glossy = q.visible_transmission = False
    ring = lathe(N + 'dl', [(.074, .0), (.076, -.010), (.071, -.017), (.058, -.016), (.052, -.010), (.050, -.002)], 32, M('white'), C()); on = light == 'eve'; bm = pbr.emit('EM_rm_dl', (1., .84, .58), 60. if on else 0.); disc = lathe(N + 'dlb', [(.0, -.021), (.022, -.019), (.040, -.012), (.050, -.006)], 24, bm, C())
    for i, (x, y, z, pw) in enumerate(DOWN):
        for ob in (ring, disc):
            if i: dup(ob, (x, y, z - .002))
            else: ob.location = (x, y, z - .002)
        if on: l = LT.lamp(f'{N}DL{i}', (x, y, z - .03), pw, (1., .86, .66), .045, 'SPOT', look=(x, y, 0), angle=128, blend=1.); l.visible_camera = False
    if light == 'eve': f = LT.lamp(N + 'fill', (3.6, 4.6, 2.40), 60., (.70, .86, 1.), kind='AREA', look=(3.6, 4.6, 0), sx=5.6, sy=10.); f.visible_camera = f.visible_glossy = f.visible_transmission = False      # 满屋屏幕来回反的冷光：只补暗处，不然阴影全发红
def vents(ret):
    o = [bx('rv', -.30, -.30, -.012, .30, -.268, .004, 'white', .003), bx('rv', -.30, .268, -.012, .30, .30, .004, 'white', .003), bx('rv', -.30, -.268, -.012, -.268, .268, .004, 'white', .003), bx('rv', .268, -.268, -.012, .30, .268, .004, 'white', .003), bx('rvb', -.27, -.27, .05, .27, .27, .055, 'void', 0)]
    for i in range(17): q = box(N + 'rs', (.536, .020, .0014), (0, -.255 + i * .0318, .004), (.75, 0, 0), M('cream'), C(), 0); o.append(q)
    g = grp('retv', o); L = sorted(ret); g.location = (*L[0], H - .002); [dup(g, (*p, H - .002)) for p in L[1:]]
    o = [bx('sv', -.48, -.085, -.010, .48, -.062, .004, 'cream', .003), bx('sv', -.48, .062, -.010, .48, .085, .004, 'cream', .003), bx('sv', -.48, -.062, -.010, -.457, .062, .004, 'cream', .003), bx('sv', .457, -.062, -.010, .48, .062, .004, 'cream', .003), bx('svb', -.46, -.065, .001, .46, .065, .003, 'void', 0)] + [box(N + 'ss', (.914, .026, .0014), (0, y, -.003), (.9, 0, 0), M('cream'), C(), 0) for y in (-.042, -.014, .014, .042)]
    g = grp('supv', o); g.location = (2.05, 9.05, SZ - .004); dup(g, (5.2, 5.95, H - .006)); dup(g, (5.35, 9.05, SZ - .004)); dup(g, (3.5, -.95, H - .006))
    dm = grp('dome', [lathe(N + 'da', [(0, 0), (.062, 0), (.064, -.004), (.062, -.030), (.054, -.036), (.050, -.034)], 32, M('white'), C()), lathe(N + 'db', [(.048 * math.cos(a), -.034 - .046 * math.sin(a)) for a in np.linspace(0, D90, 9)], 32, M('dome'), C())]); dm.location = (2.55, 6.45, H - .004)
    for p in ((4.8, 1.6), (2.5, .3)): dup(dm, (*p, H - .004))
    sp = grp('spr', [lathe(N + 'sa', [(.036, 0), (.034, -.006), (.012, -.010), (.010, -.008)], 20, M('white'), C()), lathe(N + 'sb', [(.008, 0), (.008, -.022), (.004, -.026), (.004, -.040), (.014, -.041), (.015, -.043), (0, -.044)], 14, M('chrome'), C()), box(N + 'sc', (.003, .018, .018), (0, 0, -.032), mat=M('chrome'), c=C(), bev=.001)]); P = [(x, y) for y in (.4, 3.1, 6.7, 9.4) for x in (1.35, 3.75, 6.0)]; sp.location = (*P[0], H - .003); [dup(sp, (*p, (SZ if p[1] > SY0 else H) - .003)) for p in P[1:]]
    sm = lathe(N + 'smk', [(0, -.044), (.026, -.043), (.034, -.036), (.036, -.026), (.050, -.022), (.054, -.012), (.054, 0)], 32, M('cream'), C(), loc=(2.85, 7.6, H - .003)); dup(sm, (4.8, 3.2, H - .003)); dup(sm, (.8, 1.9, H - .003))
def posters():
    W = lambda y, z, k, **a: paper(k, at(.001, y, z, 'W'), **a); NN = lambda x, z, k, **a: paper(k, at(x, 10.599, z, 'N'), **a); E = lambda y, z, k, **a: paper(k, at(6.999, y, z, 'E'), **a); S = lambda x, z, k, **a: paper(k, at(x, -1.599, z, 'S'), **a)
    # AI 画面里看得见的一段：白纸红字、红横条、深色须知板、灰柱上的告示。同一张东西全屋最多两张，价目表只有吧台墙上一张
    W(3.17, 1.74, 'rules_w', curl='br'); W(3.26, 1.285, 'poster_strip', s=.86, rot=-.6, curl='tr', ck=.5); board('rules', at(.002, 4.10, 1.60, 'W'), .74, .44, 7.); W(4.60, 1.80, 'wallet', rot=1.5, curl='bl'); W(4.61, 1.46, 'hot', s=.80, rot=-2.); W(4.585, 2.2, 'newyear', s=.8, curl='b')
    paper('f1', at(.131, 5.0, 1.62, 'W'), rot=.8, curl='tr'); paper('id_', at(.131, 5.02, 1.98, 'W'), rot=-1.2, s=.9); paper('a4a', at(.066, 4.7495, 1.55, 'N'), s=.55)
    W(5.62, 1.86, 'iron', rot=.7, curl='br bl'); W(6.06, 1.72, 'team', rot=-1.4, curl='bl'); W(6.48, 1.90, 'mist', rot=-.8, curl='tr'); W(6.50, 1.46, 'wc', s=.8, rot=.4); W(7.12, 1.92, 'sword', rot=.6, curl='bl', ck=1.3); W(7.02, 1.42, 'lost', rot=3., curl='br'); W(7.24, 1.44, 'rent', rot=-2., curl='bl br'); W(7.92, 2.02, 'minor', s=.9, rot=.4); W(7.90, 1.60, 'dumpling', rot=-1., curl='tr br')
    W(8.98, 1.82, 'fairy', rot=-.5, curl='br'); W(9.60, 1.86, 'topup', rot=-1.4, curl='bl'); W(10.12, 1.90, 'exitmap', rot=.5); W(10.2, 1.5, 'noise_', rot=-1.)
    # B 座头顶、A 座身边
    W(1.66, 1.83, 'catch', rot=-.7, curl='br'); W(2.18, 1.96, 'minor', s=.85, rot=.5); W(2.20, 1.62, 'match', s=.72, rot=1.6, curl='bl br'); W(2.60, 1.60, 'smoke', rot=-2.); W(2.64, 1.98, 'nodl', rot=.6, curl='tr'); W(1.12, 1.98, 'mist', rot=.9, curl='tl'); W(1.12, 1.50, 'fixpc', rot=-1.5, curl='br'); W(.50, 1.82, 'shot', rot=-.4, curl='tr', s=.86); W(-.30, 1.86, 'cal', wave=.004); W(-.74, 1.64, 'bike', rot=1.)
    # 北墙
    NN(5.30, 2.02, 'night', s=.90, rot=.6, curl='bl'); NN(1.50, 2.12, 'rules', s=.42); NN(2.75, 2.00, 'shot', rot=-.5, curl='br', s=.95); NN(2.45, 1.62, 'a4a', rot=1.2, curl='bl'); NN(3.05, 1.58, 'ticket', s=.9, rot=-.8); NN(3.75, 1.86, 'catch', rot=.5, curl='tr br', s=.92); NN(4.55, 1.70, 'nodl', rot=.8); NN(6.10, 1.92, 'fairy', rot=.7, curl='br'); NN(6.55, 1.72, 'f1', rot=-1.)
    # 东墙
    for y, z, k, a in ((9.9, 1.9, 'topup', dict(rot=.6, curl='tl')), (9.35, 1.62, 'lost', dict(rot=-2., curl='br')), (8.70, 1.80, 'strip2', dict(rot=.5)), (7.85, 1.86, 'iron', dict(rot=1., curl='br')), (7.30, 1.70, 'hot', dict(rot=-1.3)), (6.05, 1.80, 'sword', dict(rot=-.8, curl='bl br')), (5.55, 1.62, 'smoke', dict(rot=1.)), (4.55, 1.92, 'dumpling', dict(rot=-.7, curl='tr')), (4.35, 1.56, 'rent', dict(rot=2., curl='bl')), (2.60, 1.80, 'wallet', dict(rot=.8)), (2.20, 1.62, 'team', dict(rot=-1., curl='br')), (1.55, 1.98, 'exitmap', dict(rot=.4))): E(y, z, k, **a)
    price = board('price', at(6.998, -.42, 1.84, 'E'), .60, .84, 3.); paper('rate', at(6.998, .72, 2.18, 'E'), s=.9, rot=.5); E(-1.12, 1.72, 'bike', rot=1.2, curl='bl')
    # 南墙（门这边）
    S(1.55, 1.84, 'ticket', rot=-.6, curl='tr'); S(1.02, 1.66, 'fixpc', rot=1.1, curl='bl br'); S(2.72, 1.70, 'wc', rot=.4); S(4.36, 1.72, 'smoke', rot=.7); S(4.33, 1.38, 'id_', s=.9, rot=-1.); S(6.30, 1.92, 'noise_', rot=.4); S(6.55, 1.55, 'hire', rot=-1.6, curl='br'); S(3.0, 2.42, 'strip2', s=1.5, rot=.3)
    # 方柱：西面三张、南面一张（位置照AI 画面）
    c = lambda y, z, k, **a: paper(k, at(3.549, y, z, 'E'), **a); c(5.34, 1.74, 'poster_strip', s=.26, rot=-1.); c(5.38, 1.50, 'a4b', s=1.15, rot=1.2, curl='br'); c(5.38, 1.20, 'hire', s=.8, rot=-.8); paper('a4b', at(3.845, 5.149, 1.59, 'N'), s=1., rot=1.1, curl='bl', ck=.7)
    paper('noise_', at(4.101, 5.42, 1.66, 'W'), s=.95, rot=-.7, curl='tr'); paper('addtime', at(3.82, 5.701, 1.62, 'S'), s=1.6, rot=-1.2)
def board(k, m4, w, h, tilt=5.):
    """挂墙的亚克力板：黑边框，顶上往外栽，两根绳"""
    o = [box(N + 'bd', (w + .02, .022, h + .02), (0, -.013, 0), mat=M('black'), c=C(), bev=.003)]; g = recuv(grid(N + 'bdf', w, h, 1, 1, M('post'), C(), plane='XZ', smooth=False), atlas('post')[k]); g.location = (0, -.0246, 0); o.append(g); T4 = m4 @ Matrix.Translation((0, 0, -h / 2)) @ Matrix.Rotation(math.radians(tilt), 4, 'X') @ Matrix.Translation((0, 0, h / 2)); g = grp('bd_' + k, o, T4)
    for s in (-1, 1): tube(N + 'bs', [T4 @ Vector((s * w * .36, -.004, h / 2 + .008)), m4 @ Vector((s * w * .30, -.004, h / 2 + .10))], .0012, M('rubber'), C(), 5, smooth=False)
    return g
def trunk():
    """墙上的线槽、插座、报警按钮"""
    for a, b in ((-1.5, 4.74), (5.26, 8.34)): bx('tk', 0, a, 2.60, .022, b, 2.64, 'cream', .003)
    for y in (.1, 3.62, 7.55): bx('tkv', 0, y, 1.225, .016, y + .025, 2.60, 'cream', .003)
    for y in (2.0, 6.7): bx('tkv', 6.984, y, 1.225, 7, y + .025, H, 'cream', .003)
    tube(N + 'cb', [(.012, 5.3, 2.44), (.012, 6.0, 2.41), (.012, 7.0, 2.43), (.012, 8.33, 2.40)], .004, M('black'), C(), 6); tube(N + 'cb', [(6.99, 2.0, 2.44), (6.99, 4.0, 2.40), (6.99, 6.0, 2.43), (6.99, 7.9, 2.41), (6.99, 9.6, 2.42)], .003, M('grey'), C(), 6)
    for i in range(10): num(i, at(.024, .75 + i + .03 * math.sin(i * 7), 1.262, 'W'))
    for i in range(7): num(28 + i, at(6.976, 2.8 + i + .04 * math.sin(i * 5), 1.262, 'E'))
    for y, z in ((.62, .32), (4.4, .30), (7.4, .33)): sock(at(.010, y, z, 'W'))
    for y, z in ((1.7, .34), (5.0, .30), (.75, 1.40)): sock(at(6.988 if z < 1 else 6.998, y, z, 'E'))
    sock(at(3.05, 10.588, .3, 'N'))
    b = grp('alarm', [bx('al', -.045, -.03, -.045, .045, 0, .045, 'red', .006), bx('al2', -.025, -.033, -.018, .025, -.028, .018, 'white', .002)]); b.matrix_world = at(4.38, -1.6, 2.02, 'S')
def num(i, m4):
    g = recuv(grid(f'{N}num{i}', .078, .052, 1, 1, M('post'), C(), plane='XZ', smooth=False), cut('nums', i, 10, 4)); g.matrix_world = m4 @ Matrix.Rotation(math.sin(i * 11) * .05, 4, 'Y')
_sk = []
def sock(m4):
    if not _sk or _sk[0] not in bpy.data.objects:
        o = [box(N + 'sk', (.086, .009, .086), (0, -.0045, 0), mat=M('cream'), c=C(), bev=.003)] + [box(N + 'skh', (w, .001, h), (x, -.0092, z), (0, r, 0), M('black'), C(), 0) for x, z, w, h, r in ((-.0065, .017, .0018, .0075, 0), (.0065, .017, .0018, .0075, 0), (0, -.008, .0018, .008, 0), (-.008, -.022, .0018, .008, -.52), (.008, -.022, .0018, .008, .52))]; g = grp('sock', o, m4); _sk[:] = [g.name]; return
    g = dup(bpy.data.objects[_sk[0]]); g.matrix_world = m4
def netbox():
    """东北角顶下的交换机箱：黑铁盒、一排绿灯、一把网线"""
    m4 = at(6.998, 9.75, 2.12, 'E'); o = [bx('nb', -.24, -.17, -.09, .24, 0, .09, 'black', .003), bx('nbs', -.225, -.174, -.03, .225, -.168, .03, 'grey', .001)]; g_ = pbr.emit('EM_rm_led', (.25, 1., .35), 6.); a_ = pbr.emit('EM_rm_led2', (1., .6, .1), 5.); R_ = random.Random(3)
    for i in range(12): o.append(bx('np', -.20 + i * .033, -.1755, -.022, -.176 + i * .033, -.173, .004, 'black', 0)); o.append(bx('nl', -.194 + i * .033, -.1758, .012, -.190 + i * .033, -.1735, .015, g_ if R_.random() < .75 else a_, 0))
    grp('netbox', o, m4)
    for i in range(9): x = -.19 + i * .040; tube(N + 'nc', [m4 @ Vector(p) for p in ((x, -.175, -.008), (x + .004, -.215 - .01 * R_.random(), -.03), (x * .6 + .06, -.20, -.13 - .05 * R_.random()), (.26 + .006 * i, -.06, -.12 + .02 * R_.random()), (.30 + .004 * i, -.02, .10), (.31 + .004 * i, -.015, .335))], .0028, M(('blue', 'grey', 'yellow', 'blue')[i % 4]), C(), 5)
def build(state, light):
    from cafe import room_front as RF
    C(); shell(); floor(); ceiling(light); posters(); trunk(); netbox(); RF.build(state, light)
