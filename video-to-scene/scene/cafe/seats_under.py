"""桌子底下和屏幕后面：黑机箱（有的亮蓝灯）、机箱架、插排、一团团的线、椅背头巾。局部 +Y 朝人，原点在地上。"""
from cafe.seats_kit import *
from cafe.seats_stuff import M, flat, R_
from cafe import seats_chair as CH
def _tower(kind):
    """0 普通黑箱；1 前脸带蓝灯条；2 旧米色"""
    k = Kit(); W, H, D = .182, .415, .43; sd = pbr.solid('CF_tws', (.026, .026, .028) if kind != 2 else lin(172, 160, 130), .55, 'dust', .5, metal=0., nor=.8); fr = PL('twf%d' % (kind == 2), (.017, .017, .019) if kind != 2 else lin(178, 165, 132), .30, .25); y0 = D / 2
    k.add(bx('tw_b', (W, D - .03, H - .012), (0, -.012, H / 2 + .006), mat=sd, bev=.0015, seg=1)); k.add(bx('tw_f', (W + .003, .034, H - .008), (0, y0 - .018, H / 2 + .006), mat=fr, bev=.006, seg=3)); [k.add(bx('tw_ft', (.02, .05, .008), (x, y, .004), mat=M_black(), bev=0)) for x in (-.07, .07) for y in (-.15, .15)]
    for i, z in enumerate((.372, .328)): k.add(bx('tw_od', (.150, .004, .0415), (0, y0 - .0005, z), mat=fr if i or kind == 2 else PL('twg', (.028, .028, .030), .22, .2), bev=.0012, seg=2)); k.add(bx('tw_ol', (.128, .0008, .0012), (0, y0 + .0018, z - .010), mat=M_black(), bev=0)); k.add(bx('tw_ob', (.012, .002, .005), (.058, y0 + .0018, z - .015), mat=fr, bev=.0006, seg=1))
    k.add(bx('tw_fd', (.104, .003, .026), (0, y0, .286), mat=fr, bev=.001, seg=1)); k.add(cyl('tw_pw', .0115, .005, (.0, y0 - .001, .238), (-PI / 2, 0, 0), pbr.solid('CF_btn', (.33, .33, .34), .3, 'brushed', .05, metal=1.), .001, 24)); led = pbr.emit('EM_tw_blue', (.10, .28, 1.), 14.)
    if kind == 1:
        k.add(tube('tw_rg', [(.0145 * math.cos(a), y0 + .0012, .238 + .0145 * math.sin(a)) for a in np.linspace(0, 2 * PI, 28, endpoint=False)], .0011, led, tmp(), 6, smooth=False, cyclic=True))
        for s in (-1, 1): k.add(bx('tw_st', (.0022, .0014, .150), (s * .072, y0 - .0002, .125), mat=led, bev=0))
    else: k.add(cyl('tw_ld', .0017, .002, (.022, y0, .238), (-PI / 2, 0, 0), led if kind == 0 else pbr.emit('EM_tw_g', (.2, 1., .3), 5.), 0, 8))
    for i in range(9): k.add(bx('tw_v', (.118, .0016, .0042), (0, y0 - .0004, .060 + i * .0125), mat=M_black(), bev=0))
    for i in range(2): k.add(bx('tw_us', (.0135, .0016, .0062), (-.022 + i * .022, y0, .205), mat=M_black(), bev=0)); k.add(cyl('tw_au', .0022, .0014, (.028 + i * .012, y0, .205), (-PI / 2, 0, 0), M_black(), 0, 8))
    k.add(bx('tw_bk', (.12, .002, .14), (0, -D / 2 + .002, .30), mat=PL('twio', (.20, .20, .20), .4), bev=0)); k.add(cyl('tw_fan', .044, .003, (0, -D / 2 + .002, .20), (PI / 2, 0, 0), M_black(), 0, 24)); return k
def tower(kind, c): return inst('cf_tower%d' % kind, lambda: _tower(kind), c, I4)
def _shelf():
    from cafe.seats_desk import M_side
    k = Kit(); s = M_side(); k.add(bx('sh', (.235, .44, .016), (0, 0, .092), mat=s, bev=.001, seg=1)); k.add(bx('sh', (.016, .44, .085), (.10, 0, .0425), mat=s, bev=.001, seg=1)); k.add(bx('sh', (.016, .44, .085), (-.10, 0, .0425), mat=s, bev=.001, seg=1)); return k
def shelf(c): return inst('cf_shelf', _shelf, c, I4)
def _strip():
    """挂在桌下横档上的插排，插着四五个头"""
    k = Kit(); w = PL('strip', (.62, .61, .56), .50, .2, 1.); k.add(bx('ps', (.36, .052, .030), (0, 0, 0), mat=w, bev=.004)); rg = random.Random(2)
    for i in range(5):
        x = -.135 + i * .058; k.add(bx('ps_h', (.030, .024, .0006), (x, 0, .0152), mat=M_black(), bev=0))
        if i != 3: k.add(bx('ps_p', (.030, .032, .030), (x, 0, .030), mat=M_blk(), bev=.005)); k.add(cable('ps_w', [(x, .0, .044), (x + .004, .004, .075), (x + .02, .02, .082), (x + rg.uniform(-.05, .05), .030, .03), (x + rg.uniform(-.09, .09), .035, -.10 - rg.random() * .1), (x + rg.uniform(-.1, .1), .02, -.32)], .0032, M_wire(), 5, 2))
    k.add(bx('ps_s', (.014, .020, .006), (.158, 0, .0165), mat=pbr.emit('EM_strip', (1., .10, .03), 2.5), bev=.001)); return k
def strip(c): return inst('cf_strip', _strip, c, I4)
def _nest(seed, n=6, col=True):
    """落地的一团线：几圈盘着，几根从上面垂下来"""
    k = Kit(); rg = random.Random(seed); ms = [M_wire(), M_wire(), PL('wgry', (.32, .32, .31), .5, .1), PL('wblu', (.05, .11, .30), .5, .1), PL('wbei', (.48, .44, .34), .5, .1)]
    for i in range(n):
        m = rg.choice(ms); r0 = rg.uniform(.0024, .0036); x0 = rg.uniform(-.16, .16); P = [(x0 + rg.uniform(-.04, .04), -.02 + rg.uniform(-.02, .02), .70), (x0 + rg.uniform(-.06, .06), rg.uniform(-.03, .02), .45), (x0 + rg.uniform(-.08, .08), rg.uniform(-.03, .05), .18)]; a = rg.random() * 6.28; cx, cy = rg.uniform(-.09, .09), rg.uniform(.03, .13); q = rg.uniform(.05, .11)
        for t in range(rg.randint(7, 13)): a += rg.uniform(.6, 1.0); P.append((cx + q * math.cos(a) * rg.uniform(.75, 1.25) * 1.25, cy + q * math.sin(a) * rg.uniform(.75, 1.2), r0 + .004 * (i % 3) + abs(rg.gauss(0, .006))))
        P.append((rg.choice((-1, 1)) * rg.uniform(.25, .5), rg.uniform(-.02, .10), r0)); k.add(tube('nw', thin(spline(P, 6), .0022), r0, m, tmp(), 5, smooth=False))
    return k
def nest(s, c): return inst('cf_nest%d' % s, lambda: _nest(s), c, I4)
def _back(seed):
    """屏幕后面桌面上的线：两三根绕着，钻进桌面后沿。原点在桌面，显示器底座后方"""
    k = Kit(); rg = random.Random(seed + 40)
    for i in range(3): x = rg.uniform(-.08, .08); P = [(x, .02, .03 + .03 * i), (x + rg.uniform(-.05, .05), -.02, .006), (x + rg.uniform(-.14, .14), -.02 + rg.uniform(-.03, .05), .003), (x + rg.uniform(-.18, .18), .01 + rg.uniform(-.05, .05), .0032 + .003 * i), (x + rg.uniform(-.12, .12), -.06, .003), (x + rg.uniform(-.05, .05), -.115, .003), (x + rg.uniform(-.05, .05), -.135, -.03)]; k.add(cable('bw', P, .0028, M_wire() if i else PL('wgry', (.32, .32, .31), .5, .1), 6, 4))
    k.add(bx('bw_a', (.055, .085, .030), (.13, -.04, .015), (0, 0, .3), M_blk(), .004)); return k
def backwire(s, c): return inst('cf_bkw%d' % s, lambda: _back(s), c, I4)
def _cloth(i):
    """椅背头巾：从背面 .16 高搭过顶，到正面头枕下"""
    k = Kit(); w, nx, ny = .30, 12, 24; u0, v0, u1, v1 = SL.uvrect(R_['cloth%d' % (i + 1)]); hb = SL.BH / 2; t = SL.BT - .028; S = np.linspace(0, 1, ny + 1); a = .185; top = .115; Lf = a + top + a * .82; V = []; U = []; rg = random.Random(i)
    for s in S:
        d = s * Lf
        for q in range(nx + 1):
            x = (q / nx - .5) * w; rp = .0035 * math.sin(x * 46 + i) * (abs(s - .55) * 2) ** 2 + .0020 * noise.noise(Vector((x * 14, s * 5, i)))
            if d < a: y = hb - (a - d); L = np.array([[x, y, t / 2 + float(CH.back_front(np.array([x]), np.array([y]))[0]) + .0042 + rp + .003 * max(0, .04 - d) / .04]])
            elif d < a + top: th = (d - a) / top * PI; L = np.array([[x, hb + .0165 * math.sin(th) + .003 + rp * .3, math.cos(th) * (t / 2 + .005) + (1 - th / PI) * .0 ]])
            else: y = hb - (d - a - top); L = np.array([[x, y, -t / 2 - float(CH.back_back(np.array([x]), np.array([y]))[0]) - .0042 - abs(rp) - .004 * (d - a - top) / a]])
            p = CH.warp_back(L.astype('f8'))[0]; V.append(tuple(p)); U.append((u0 + (u1 - u0) * (q / nx if d < a + top * .5 else 1 - q / nx), v0 + (v1 - v0) * ((d / a if d < a else 1 - (d - a - top) / (a * .82) if d > a + top else 1.) * .98 + .01)))
    F = [(j * (nx + 1) + q, j * (nx + 1) + q + 1, (j + 1) * (nx + 1) + q + 1, (j + 1) * (nx + 1) + q) for j in range(ny) for q in range(nx)]; o = keep(mesh_obj('cl', V, F, M('stuffc', rough=1.), tmp(), True, [U[t_] for f in F for t_ in f])); solidify(o, .0012, 0); k.add(o); return k
def cloth(i, c): return inst('cf_cloth%d' % i, lambda: _cloth(i), c, I4)
def _ports(seed):
    """显示器背后那几根线：从接口垂到桌面，绕半圈，翻过桌子后沿。原点在桌面、显示器正中下方，-Y 是背面；dy 是到桌子后沿的距离"""
    k = Kit(); rg = random.Random(seed + 90)
    for i, (x, z) in enumerate(((-.062, .185), (.026, .185), (.004, .180))): e = (-1, 1, 1)[i] * rg.uniform(.05, .13); P = spline([(x, -.026, z), (x + .002, -.046, z - .012), (x + .4 * e * .2, -.060, z * .45), (x + e * .5, -.062, .010), (x + e, -.075 + rg.uniform(-.01, .01), .0032 + .002 * i), (x + e * .7, -.115, .0032 + .003 * i), (x + e * .2, -.150, .0030), (x, -.200, .0030), (x, -.232, -.004), (x, -.236, -.12)], 8); r = (.0032, .0034, .0022)[i]; k.add(tube('pw', thin(P, .0011), r, M_wire() if i != 1 else PL('wgry', (.32, .32, .31), .5, .1), tmp(), 6, smooth=False))
    return k
def ports(s, c): return inst('cf_ports%d' % s, lambda: _ports(s), c, I4)
