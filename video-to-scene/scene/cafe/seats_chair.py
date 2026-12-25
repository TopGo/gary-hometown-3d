"""网吧高背椅。chair(variant, c=None) → 空物体，原点在椅子正中地面，**+Y 是坐着的人脸朝的方向**（面朝西的座位就 rotation z=+90°，再随机歪一点）。
variant 0 旧但完整 | 1 磨白起裂 | 2 破口露海绵 | 3 深色旧的（弓形钢管脚，不带轮）。第二次起共享网格。坐面高 .455，椅背顶 1.03；HANG = 椅背顶中点（搭衣服用）。"""
from cafe.seats_kit import *
TILT = math.radians(12); Y0, Z0 = -.205, .735      # 靠背中心
def leather(v):
    n = 'chair_' + 'abca'[v]
    if has(n): return pbr.own('CF_' + n + ('_d' if v == 3 else ''), T_ + n, 1., tint=(.30, .26, .28) if v == 3 else None, spec=.45)
    return pbr.solid('CF_lea%d' % v, (lin(92, 34, 32), lin(104, 46, 40), lin(88, 32, 32), lin(34, 26, 27))[v], .42, 'leather', .30, nor=1.)
def M_nyl(): return PL('ch_nyl', (.020, .020, .021), .50, .20)
def M_bar(): return pbr.solid('CF_bar', (.012, .012, .013), .50, 'scratch', .3, nor=.6)
def _uv(R_, flip=1): return lambda x, y: ((R_[0] + flip * x) / SL.CH, (R_[1] + y) / SL.CH)
def _uvs(off): return lambda s, q, r: ((SL.BAND[0] + s - r * SL.BAND[2]) / SL.CH, (SL.BAND[1] + .045 + ((r + off) % 4) * SL.BAND[3] + q * .043) / SL.CH)
def _puff(ds, b, lam): 
    o = 1.
    for d in ds: o = o * (1 - np.exp(-np.abs(d) / lam))
    return b * o
def back_front(x, y):
    e = np.minimum(SL.BW / 2 - np.abs(x), SL.BH / 2 - np.abs(y)).clip(0); sx = np.abs(x) - SL.B_SEAMX; top = y > SL.B_SEAMY[2]; h = _puff([e], .020, .022); inn = np.abs(x) < SL.B_SEAMX
    seam = 1 - np.where(y < SL.B_SEAMY[2] + .004, np.exp(-np.abs(sx) / .012), 0); hy = np.ones_like(x)
    for q in SL.B_SEAMY: hy = hy * (1 - np.where(inn | (q == SL.B_SEAMY[2]), np.exp(-np.abs(y - q) / .013), 0))
    h = h * (.35 + .65 * seam) * (.40 + .60 * hy); h = h + np.where(top, .016 * np.exp(-((y - .215) / .055) ** 2 - (x / .16) ** 4), 0) + np.where(~inn & ~top, .010 * np.exp(-((np.abs(x) - .212) / .030) ** 2), 0) - .008 * np.exp(-(x / .13) ** 2 - ((y + .02) / .12) ** 2); return h
def back_back(x, y): e = np.minimum(SL.BW / 2 - np.abs(x), SL.BH / 2 - np.abs(y)).clip(0); return _puff([e], .007, .03) - .0025 * np.exp(-((y + .10) / .004) ** 2)
def seat_top(x, y):
    e = np.minimum(SL.SW / 2 - np.abs(x), SL.SD / 2 - np.abs(y)).clip(0); inn = np.abs(x) < SL.S_SEAMX; h = _puff([e], .024, .024); s = 1 - np.exp(-np.abs(np.abs(x) - SL.S_SEAMX) / .012); hy = np.ones_like(x)
    for q in SL.S_SEAMY: hy = hy * (1 - np.where(inn, np.exp(-np.abs(y - q) / .013), 0))
    return h * (.35 + .65 * s) * (.42 + .58 * hy) - .017 * np.exp(-((np.abs(x) - .075) / .085) ** 2 - ((y + .03) / .13) ** 2) + np.where(~inn, .006 * np.exp(-((np.abs(x) - .215) / .03) ** 2), 0)
def warp_back(P):
    x, y, z = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(); v = y / SL.BH + .5; x = x * (.93 + .10 * np.sin(np.pi * np.clip(v * .9 + .05, 0, 1)) - .15 * np.clip(v - .72, 0, 1) ** 1.3 * 2.2); z = z + .024 * np.exp(-((v - .28) / .22) ** 2) - .030 * np.clip(v - .55, 0, 1) ** 1.5 + .30 * np.abs(x) ** 2.2 * .9; z = z * 1.
    c, s = math.cos(TILT), math.sin(TILT); return np.stack([-x, Y0 - y * s + z * c, Z0 + y * c + z * s], 1)
def warp_seat(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; f = np.clip((y - .10) / .14, 0, 1); return np.stack([x * (1 - .05 * np.clip(-y / .24, 0, 1)), y + .015, z + .395 - .022 * f ** 2 + .010 * np.clip(y / .24, -1, 1)], 1)
def HANG(): return Vector((0, Y0 - .29 * math.sin(TILT), 1.03))
def castor():
    k = Kit(); m = M_nyl(); W = lathe('cs_w', [(.004, .0030), (.0170, .0030), (.0225, .0042), (.0245, .0075), (.0245, .0165), (.0225, .0190), (.0120, .0205)], 12, m, tmp()); k.add(W, X((0, .016, .0247), (0, PI / 2, 0)), X((0, .016, .0247), (0, -PI / 2, 0))); k.add(loft('cs_h', spline([(0, -.012, .034), (0, -.006, .050), (0, .010, .056), (0, .028, .050), (0, .038, .036)], 2), (.005, .030), m, 8, 3.2, (1, 0, 0))); k.add(cyl('cs_s', .0055, .030, (0, 0, .040), mat=M_steel(), bev=0, seg=8)); return k
PADW = lambda i: math.sin(min(1, min(i, 20 - i) / 5 + .06) * PI / 2) ** .62      # 扶手垫两头收圆
def _make(v):
    k = Kit(); m = leather(v); nl, bar = M_nyl(), M_bar()
    k.add(cushion('ch_back', SL.BW, SL.BH, SL.BT - .028, .085, edgy((SL.B_SEAMX * 2 / SL.BW, -SL.B_SEAMX * 2 / SL.BW), 6, .024, .36), edgy([q * 2 / SL.BH for q in SL.B_SEAMY], 9, .022, .30), back_front, back_back, warp_back, m, _uv(SL.BF), _uv(SL.BR, -1), _uvs(0), 4, .010, M_welt(v)))
    k.add(cushion('ch_seat', SL.SW, SL.SD, SL.STK - .030, .070, edgy((SL.S_SEAMX * 2 / SL.SW, -SL.S_SEAMX * 2 / SL.SW), 6, .024, .30), edgy([q * 2 / SL.SD for q in SL.S_SEAMY], 8, .026, .30), seat_top, lambda x, y: x * 0, warp_seat, m, _uv(SL.ST), _uv(SL.ST), _uvs(2), 4, .010, M_welt(v)))
    k.add(bx('ch_pan', (.40, .38, .014), (0, .01, .352), mat=nl, bev=.004, seg=1))
    bk = lambda yl, d=0.: tuple(warp_back(np.array([[0., yl, -(SL.BT - .028) / 2 - float(back_back(np.array([0.]), np.array([yl]))[0]) - .0036 - d]]))[0]); k.add(loft('ch_j', spline([(0, .06, .338), (0, -.10, .336), (0, -.205, .340), (0, -.2435, .366), (0, -.2475, .420), (0, -.238, .468), bk(-.215, .004), bk(-.170), bk(-.110), bk(-.045), bk(.012)], 3), (.007, .062), bar, 12, 5., (1, 0, 0)))
    for yl, w_, h_ in ((-.030, .150, .105),): p0, p1 = Vector(bk(yl - .03, .003)), Vector(bk(yl + .03, .003)); t_ = (p1 - p0).normalized(); an = math.atan2(-t_.y, t_.z); T = X(tuple((p0 + p1) / 2), (an, 0, 0)); k.add(slab('ch_pl', rr(w_, h_, .016, 5), -.0025, .0025, bar, (.0012, .0012), 2), T @ X((0, 0, 0), (PI / 2, 0, 0))); sc = screw('ch_sc', .0058, M_screw()); k.add(sc, *[T @ X((x, -.0030, z), (PI / 2, 0, 0)) for x in (-.056, .056) for z in (-.034, .034)])
    for s in (-1, 1):      # 扶手：一整圈黑塑料，上面一截是软垫
        k.add(loft('ch_arm', spline([(s * .20, .10, .338), (s * .262, .105, .338), (s * .292, .118, .365), (s * .300, .140, .44), (s * .300, .158, .54), (s * .299, .150, .612), (s * .298, .112, .642), (s * .298, .02, .650), (s * .298, -.09, .648), (s * .298, -.150, .634), (s * .298, -.182, .585), (s * .297, -.186, .50), (s * .292, -.165, .395), (s * .270, -.145, .345), (s * .20, -.14, .338)], 3), (.021, .038), nl, 10, 2.8, (1, 0, 0)))
        k.add(loft('ch_apad', spline([(s * .298, .135, .646), (s * .298, .118, .660), (s * .298, .06, .667), (s * .298, -.06, .667), (s * .298, -.135, .658), (s * .298, -.158, .644)], 4), [(.006 + .048 * PADW(i), .004 + .020 * PADW(i)) for i in range(21)], M_padw() if v == 0 else nl, 14, 2.6))
    if v != 3:
        k.add(bx('ch_mech', (.150, .200, .036), (0, -.01, .322), mat=bar, bev=.006, seg=1)); k.add(cable('ch_lev', [(.06, .03, .322), (.16, .035, .320), (.235, .05, .312), (.262, .055, .310)], .0045, M_steel(), 8, 2)); k.add(loft('ch_levk', [(.235, .05, .312), (.262, .055, .310), (.292, .061, .307)], [(.016, .006), (.022, .007), (.018, .006)], nl, 10))
        k.add(lathe('ch_gas', [(.0, .070), (.030, .070), (.030, .210), (.0275, .214), (.0275, .225), (.0145, .226), (.0145, .310), (0, .310)], 20, bar, tmp())); k.add(lathe('ch_hub', [(0, .062), (.040, .062), (.046, .075), (.046, .118), (.040, .128), (.030, .130)], 24, nl, tmp()))
        leg = loft('ch_leg', [(0, .030, .098), (0, .10, .100), (0, .20, .092), (0, .275, .079), (0, .305, .068)], [(.052, .050), (.046, .040), (.038, .030), (.030, .022), (.022, .014)], nl, 12, 3.4); A = [2 * PI * i / 5 + .31 for i in range(5)]; k.add(leg, *[X((0, 0, 0), (0, 0, a)) for a in A]); cs = castor(); [k.merge(cs, X((-.285 * math.sin(a), .285 * math.cos(a), 0), (0, 0, a + d))) for a, d in zip(A, (.4, 2.0, -1.1, 2.7, .9))]
    else:
        ch = pbr.solid('CF_chr', (.55, .55, .55), .28, 'metal', .3, metal=1., nor=.5)
        for s in (-1, 1): k.add(tube('ch_bow', [(s * .16, -.17, .334), (s * .205, -.10, .334), (s * .225, .10, .332), (s * .230, .18, .318), (s * .232, .222, .26), (s * .235, .232, .12), (s * .237, .225, .035), (s * .238, .19, .013), (s * .240, .0, .0125), (s * .240, -.20, .0125), (s * .225, -.262, .0125), (s * .17, -.285, .0125), (0, -.287, .0125)], .0125, ch, tmp(), 10, sub=3))
    return k
def M_welt(v): return pbr.solid('CF_welt%d' % v, ((.060, .012, .011), (.082, .028, .022), (.058, .012, .012), (.012, .009, .009))[v], .40, 'leather', .06, nor=.6)
def M_padw(): return pbr.solid('CF_padw', (.032, .030, .029), .66, 'dust', .25, nor=1.)
def chair(variant=0, c=None):
    v = variant % 4
    if v in (0, 3): return inst('cafechair_%d' % v, lambda: _make(v), c or coll('seats'), I4)
    e = inst('cafechair_0', lambda: _make(0), c or coll('seats'), I4); e.name = 'PROP_cafechair_%d' % v; a, b = leather(0).name, M_welt(0).name; return reskin(e, lambda m: leather(v) if m.name == a else M_welt(v) if m.name == b else None)      # 1、2 和 0 共用网格，只换皮
