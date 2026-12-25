"""hero 桌上的零碎：橙茶、纯净水、易拉罐、餐巾纸、鼠标垫、腕托、上网卡、小票、料包。每个返回空物体，原点在桌面，局部 +Y 朝人。"""
from cafe.hero_kit import *
PXR = dict(tea=(0, 0, 1024, 310), water=(1024, 0, 1024, 240), pad=(0, 312, 1024, 854), card=(1026, 242, 540, 340), cardb=(1568, 242, 480, 302), slip=(1026, 584, 396, 820), nap=(1424, 584, 624, 624), rest=(0, 1168, 1024, 164), can=(0, 1334, 1020, 480), capw=(1424, 1210, 200, 60), capb=(1640, 1210, 200, 60), foam=(1424, 1274, 300, 300))
def M(**k): return pbr.own('hero_things', T_ + 'things', 1.) if has('things') else pbr.solid('hero_things0', (.5, .5, .5), .5, 'paper')
def M_nap():
    m = pbr.own('SH_hero_nap', T_ + 'things', 1., spec=.2) if has('things') else pbr.solid('SH_hero_nap0', (.85, .85, .82), .9, 'paper'); m['through'] = .28; return m
def uv(n, u, v, e=.004): x, y, w, h = PXR[n]; u, v = min(1 - e, max(e, u)), min(1 - e, max(e, v)); return ((x + w * u) / 2048, 1 - (y + h * (1 - v)) / 2048)
def sheet(name, n, w, h, z, mat=None, nx=1, ny=1, fn=None, th=0., back=None):
    """平放的薄片，正面朝上；fn(x,y)->dz；th 厚度"""
    P = np.zeros((ny + 1, nx + 1, 3)); U = np.zeros((ny + 1, nx + 1, 2)); B = np.zeros_like(U)
    for j in range(ny + 1):
        for i in range(nx + 1): a, b = i / nx, j / ny; x, y = (a - .5) * w, (b - .5) * h; P[j, i] = (x, y, z + (fn(x, y) if fn else 0)); U[j, i] = uv(n, a, b); B[j, i] = uv(back or n, 1 - a if back else a, b)
    o = gridmesh(name, P, U, mat or M()); o['keep'] = 1; q = [o]
    if th: d = gridmesh(name + '_b', P - np.array([0, 0, th]), B, mat or M(), True); d['keep'] = 1; q.append(d)
    return q
def pet(): return pbr.glass('GL_hero_pet', (.985, .99, .985), .015, 1.42)
def wall(name, prof, mat, seg=44, shape=None, loc=None): return rev(name, prof, lambda i, u: (u, i / len(prof)), mat, seg, shape)
def lobes(r, z, a):
    """瓶底五瓣"""
    return r
def bottle_body(k, H, R_, neck, zsh, znk, ribs, fill, tea, lab, ln):
    """透明瓶身双壁 + 里面的水 + 标签套。ribs：[(z, 深)…]；fill 液面高；lab=(z0,z1)"""
    z = list(np.linspace(.006, zsh, 46)); rr_ = lambda q: R_ - sum(d * math.exp(-((q - z0) / .0022) ** 2) for z0, d in ribs)
    P = [(.0, .0045), (.012, .0040), (.0195, .0008), (R_ - .0060, .0), (R_ - .0020, .0014), (R_ - .0003, .0042)] + [(rr_(q), q) for q in z]
    for t in np.linspace(0, 1, 12)[1:]: s = t * t * (3 - 2 * t); P.append((R_ + (neck - R_) * (s * .65 + .35 * t ** 1.6), zsh + (znk - zsh) * t))
    P += [(neck, znk + .004), (neck + .0014, znk + .0045), (neck + .0014, znk + .0062), (neck, znk + .0068), (neck - .0006, H - .004)]
    shp = lambda r, zz, a: r * (1 + .0045 * math.sin(2 * a + zz * 30) * (zz > .01)) + (.0010 * math.cos(5 * a) * math.exp(-(zz / .006) ** 2) if r > .015 else 0)
    th = .00042; I = [(max(0, r - th), zz + (th if r < R_ - .004 and zz < .01 else 0)) for r, zz in P][::-1]; k.add(wall('bt_w', P + I, pet(), 44, shp))
    ins = [(max(0, r - th + .00008), zz + (th * .8 if r < R_ - .004 and zz < .01 else 0)) for r, zz in P if zz < fill - .0005]; rf = np.interp(fill, [q[1] for q in P[5:]], [q[0] for q in P[5:]]) - th; L = ins + [(rf + .00008, fill + .0009), (rf - .0012, fill + .0002), (rf * .8, fill), (0, fill)]; k.add(wall('bt_l', L, tea, 44, shp))
    a, b = lab; q = np.linspace(a, b, 9); k.add(rev('bt_lab', [(rr_(zz) + .00025 - .0001 * (i in (0, 8)), zz) for i, zz in enumerate(q)], lambda i, u: uv(ln, u, i / 8, .001), M(), 64, shp))
def capt(k, n, r, z0, h, seam=True):
    """瓶盖：竖棱、圆边、下面一圈防盗环"""
    N = 72; S = lambda rr2, zz, a: rr2 * (1 - .012 * (math.cos(a * 60) > 0) * (z0 + .0034 < zz < z0 + h - .0018))
    if seam: k.add(rev('cp_r', [(r - .0012, z0 - .0032), (r, z0 - .0030), (r, z0 - .0006), (r - .0012, z0 - .0004)], lambda i, u: uv(n, u, .5), M(), 48))
    k.add(rev('cp', [(r - .0012, z0), (r, z0 + .0003), (r, z0 + .0030), (r * .985, z0 + .0036), (r * .975, z0 + h - .0022), (r * .955, z0 + h - .0010), (r * .90, z0 + h - .0002), (r * .84, z0 + h), (0, z0 + h - .0002)], lambda i, u: uv(n, u, .1 + .09 * i), M(), 120, S))
def bottle_tea(c=None):
    def make():
        k = Kit(); tea = pbr.glass('GL_hero_tea', (.58, .29, .165), .0, 1.33); bottle_body(k, .200, .0325, .0165, .148, .178, [(.030, .0012), (.040, .0012), (.050, .0012), (.060, .0012), (.0765, .0020)], .0790, tea, (.0825, .1445), 'tea'); capt(k, 'capw', .0190, .1870, .0170, False); return k
    return inst('hero_tea', make, c, I4)
def bottle_water(c=None):
    def make():
        k = Kit(); w = pbr.glass('GL_hero_water', (.985, .992, .995), .0, 1.33); bottle_body(k, .216, .0322, .0125, .150, .196, [(.018, .0010), (.030, .0014), (.042, .0014), (.054, .0014), (.066, .0014), (.1370, .0016)], .188, w, (.0760, .1240), 'water'); capt(k, 'capb', .0152, .2045, .0150); return k
    return inst('hero_water', make, c, I4)
def can(c=None):
    def make():
        k = Kit(); R_ = .0331; al = pbr.solid('hero_alu', (.78, .78, .77), .28, 'brushed', .1, metal=1., nor=.4); k.add(rev('cn_b', [(R_ - .002, .0085), (R_, .0110)] + [(R_, q) for q in np.linspace(.014, .100, 9)] + [(R_, .1045)], lambda i, u: uv('can', u, i / 11, .002), M(), 64, lambda r, z, a: r - .0022 * math.exp(-((a - 1.2) / .32) ** 2 - ((z - .062) / .018) ** 2)))
        k.add(rev('cn_t', [(0, .010), (.020, .006), (.0232, .0004), (.0242, 0), (.0252, .0008), (.0300, .0058), (R_ - .002, .0085)], lambda i, u: (u, i / 7), al, 64)); k.add(rev('cn_l', [(R_, .1045), (.0312, .1095), (.0284, .1140), (.0284, .1152), (.0274, .1158), (.0264, .1150), (.0258, .1112), (.0250, .1106), (0, .1110)], lambda i, u: (u, i / 8), al, 64)); k.add(slab('cn_h', rr(.017, .0105, .0052, 8, 0, -.0145), .1108, .1112, M_black())); k.add(slab('cn_tab', rr(.0145, .0235, .0060, 8, 0, .0035), .1118, .1128, al, .0004)); k.add(cyl('cn_rv', .0026, .0022, (0, -.002, .1108), mat=al)); return k
    return inst('hero_can', make, c, I4)
def pad(c=None): return inst('hero_pad', lambda: _pad(), c, I4)
def _pad():
    k = Kit(); f = lambda x, y: .0010 * max(0, x / .12) ** 6 * max(0, -y / .1) ** 3 + .0006 * nz(x * 14, y * 14, 4.); k.add(sheet('pd', 'pad', .240, .200, .0030, None, 24, 20, f)); P = []; n = 24
    for s, (ax, sg) in enumerate(((1, -1), (0, 1), (1, 1), (0, -1))):      # 侧边泡棉
        W, H = .240, .200; A = np.zeros((2, n + 1, 3)); U = np.zeros((2, n + 1, 2))
        for i in range(n + 1):
            t = i / n * 2 - 1; x, y = ((t * W / 2, sg * H / 2) if ax == 1 else (sg * W / 2, t * H / 2)); A[0, i] = (x, y, 0); A[1, i] = (x, y, .0030 + f(x, y)); U[0, i] = uv('foam', i / n, 0); U[1, i] = uv('foam', i / n, .03)
        k.add(gridmesh('pd_e', A, U, M()))
    return k
def rest(c=None):
    """键盘前面那条旧腕托：黑皮面包海绵，中间压塌"""
    def make():
        k = Kit(); n = 44; P = np.zeros((n + 1, 11, 3)); U = np.zeros((n + 1, 11, 2)); L, W = .438, .066
        for i in range(n + 1):
            u = .5 - .5 * math.copysign(abs(math.cos(PI * i / n)) ** .55, math.cos(PI * i / n)); e = min(u, 1 - u) * L; q = 1 - (1 - min(1, e / .012)) ** 2; dip = 1 - .28 * math.exp(-((u - .30) / .13) ** 2) - .22 * math.exp(-((u - .72) / .12) ** 2)
            for j in range(11): v = j / 10; a = PI * v; hh = .0150 * dip * math.sqrt(max(0, q)); y = -math.cos(a) * W / 2 * (.975 + .025 * q); P[i, j] = ((u - .5) * L, y, hh * min(1, math.sin(a) * 1.9) ** .8 + .0005 * nz(u * 40, v * 5) * (0 < j < 10)); U[i, j] = uv('rest', u, v)
        k.add(gridmesh('rs', P, U, M(), True)); return k
    return inst('hero_rest', make, c, I4)
def napkin(i, c=None):
    def make():
        d = np.load(f'{ROOT}/scene/{T_}napkin_{i}.npz'); V, F, Q = d['V'].astype('f8') * ((1.25, 1.25, .55), (1.1, 1.1, .75))[i], d['F'], d['UV']; U = np.array([uv('nap', a, b) for a, b in Q]); k = Kit(); o = mesh_obj('nk', V, F, M_nap(), tmp(), True, U[F.ravel()]); o['keep'] = 1; q = o.modifiers.new('sub', 'SUBSURF'); q.levels = q.render_levels = 1; q.uv_smooth = 'NONE'; k.add(o); return k
    return inst('hero_nap%d' % i, make, c, I4)
def card(back=False, c=None):
    def make(): k = Kit(); n = 'cardb' if back else 'card'; o = slab('cd', rr(.0856, .054, .0032, 5), 0, .00076, M(), .00012, 1); P = o.data; l = P.uv_layers['UVMap']; [setattr(l.data[lp.index], 'uv', uv(n, P.vertices[lp.vertex_index].co.x / .0856 + .5, P.vertices[lp.vertex_index].co.y / .054 + .5)) for lp in P.loops]; k.add(o); return k
    return inst('hero_card%d' % back, make, c, I4)
def slip(c=None):
    f = lambda x, y: .0002 + .0110 * smooth(.012, .060, y) ** 1.6 + .0060 * smooth(.02, .06, -y) ** 2 + .0016 * math.exp(-((y + .002) / .004) ** 2) + .0008 * math.sin(x * 60) * smooth(0, .06, abs(y))
    return inst('hero_slip', lambda: (lambda k: (k.add(sheet('sl', 'slip', .058, .120, .0002, None, 6, 40, f, .00008)), k)[1])(Kit()), c, I4)
def sachet(i, c=None):
    """撕开的料包 0 粉 1 酱 2 菜：两层，口撕歪了，鼓着一点皱"""
    def make():
        k = Kit(); from cafe.hero_bowl import M as MB; rg = np.random.default_rng(i + 5); W, H = .062, .0700; nx, ny = 22, 24; s = rg.uniform(0, 50); A = np.zeros((2, ny + 1, nx + 1, 3)); U = np.zeros((ny + 1, nx + 1, 2)); tear = lambda u: .90 - .10 * u + .02 * math.sin(u * 9 + i) + .012 * nz(u * 14, s)
        for j in range(ny + 1):
            for q in range(nx + 1):
                u, v = q / nx, j / ny * tear(q / nx); x, y = (u - .5) * W, (v - .45) * H; ed = min(u, 1 - u) * W; bot = v * H; puff = (1 - math.exp(-max(0, ed - .004) / .008)) * (1 - math.exp(-max(0, bot - .007) / .010)); cr = (1 - 2 * abs(nz(x * 55 + s, y * 55, 1.))) * .0016 + nz(x * 130, y * 130, s) * .0008; mouth = smooth(.6, .9, v); bend = .0040 * smooth(0, .03, x * (1 if i % 2 else -1)) + .0060 * mouth * smooth(.02, .031, abs(x)) * (i == 1)
                A[0, j, q] = (x, y, .0010 + bend + puff * (.0034 + .0022 * mouth) + cr * (.3 + puff)); A[1, j, q] = (x, y, .0004 + bend + max(0., cr) * .3); a, b = (i + u) / 3, v; U[j, q] = ((1010 + 1030 * a) / 2048, 1 - (1534 + 350 * (1 - b * .985 - .008)) / 2048)
        o = gridmesh('sc_t', A[0], U, MB()); d = gridmesh('sc_b', A[1], U, MB(), True); o['keep'] = d['keep'] = 1; k.add(o); k.add(d); return k
    return inst('hero_sac%d' % i, make, c, I4)
def led(c=None):
    """键盘右上角亮着的小键盘灯和一行小字"""
    def make(): k = Kit(); k.add(cyl('ld', .0017, .0009, (0, 0, -.0003), mat=pbr.emit('EM_hero_kbled', (.012, 1., .10), 5.), seg=14)); k.add(cyl('ldr', .0026, .0004, (0, 0, -.0002), mat=M_black(), seg=16)); [k.add(cyl('ld2', .0012, .0004, (x, 0, -.0002), mat=PL('ledoff', (.05, .07, .05), .25), seg=12)) for x in (-.013, -.026)]; return k
    return inst('hero_led', make, c, I4)
def mic(c=None):
    """耳机上那根黑色弯杆麦和防风棉（flat 姿势自带的麦被压在耳罩底下看不见，这里另做一根，世界坐标）"""
    def make():
        k = Kit(); b = M_blk(); P = [(.6210, 1.9020, .8150), (.6130, 1.8890, .8170), (.6010, 1.8680, .8260), (.5870, 1.8360, .8290), (.5760, 1.8040, .8200), (.5700, 1.7800, .8060)]; k.add(cable('mc_b', P, .0019, b, 10)); k.add(cable('mc_r', P[:3], [.0046, .0038, .0022], b, 14)); d = Vector(P[-1]) - Vector(P[-2]); foam = pbr.solid('PR_hp_foam', (.012, .012, .012), .95, 'leather', .02, nor=2.); o = lathe('mc_f', [(max(.0001, .0104 * math.sin(t) ** .92 * (1 + .04 * math.sin(5 * t))), -.0118 * math.cos(t)) for t in np.linspace(0, PI, 22)], 36, foam, tmp(), wobble=.05); k.add(o, Matrix.Translation(Vector(P[-1]) + d.normalized() * .006) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()); return k
    return inst('hero_mic', make, c, I4)
