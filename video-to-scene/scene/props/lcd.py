"""液晶和黑色外设：lcd_old() 米色边框旧方屏；monitor(size, on, screen, stand) 黑色宽屏；keyboard()、mouse()、phone()。正面朝 +Y，原点在桌面（手机是背面贴桌、屏幕朝上，+Y 是手机顶）。screen 传贴图绝对路径。"""
from props.kit import *
from props.crt import _screen, lo
def _panel(k, w, h, cz, th, bz, m, scr, chin=0., y=0., r=.006, inner=.0025, m_in=None):
    """屏：外框一圈（bz 边宽，chin 下巴多出的高度）+ 凹进去的屏面。前脸在 y"""
    P = rr(w, h, r, 5, 0, cz); sw, sh, sz = w - 2 * bz, h - 2 * bz - chin, cz + chin / 2; I = lambda d: rr(sw + d, sh + d, .0015, 5, 0, sz); k.add(lofty('lc_bez', rim(y + th, y, P, min(.0030, th * .4), 3) + [(y, I(.0022)), (y + .0006, I(.0010)), (y + inner, I(0))], m)); k.add(glassface('lc_scr', sw + .001, sh + .001, 0, 0, y + inner - .0002, sz, scr, 1, 1)); return P, (sw, sh, sz)
def _old(on, screen):
    m = pbr.own('PR_case_lcd', 'props/tex/old', .5, tint=lin(208, 202, 180)) if tex('old') else M_beige(); k = Kit(); w, h, z0 = .372, .318, .075; cz = z0 + h / 2; P, s = _panel(k, w, h, cz, .024, .021, m, _screen(on, screen, 'lcd'), .012, -.030, .007); k.add(lofty('lo_back', [(-.0058, rri(w, h, .007, .0012, 5, 0, cz)), (.002, rri(w, h, .010, .003, 5, 0, cz)), (.006, rri(w, h, .016, .008, 5, 0, cz)), (.016, rri(w, h, .050, .036, 5, 0, cz)), (.0175, rri(w, h, .052, .040, 5, 0, cz)), (.030, rri(w, h, .070, .052, 5, 0, cz)), (.034, rri(w, h, .074, .058, 5, 0, cz))], m, (False, True)))
    for i in range(5): k.add(bx('lo_b', (.008, .003, .0032), (.080 + i * .014, -.0305, z0 + .012), mat=m, bev=.0008, seg=2))
    k.add(slab('lo_neck', rr(.070, .034, .008, 4), .010, .110, m, .002), X((0, .026, 0))); k.add(lathe('lo_foot', [(0, 0), (.108, 0), (.112, .002), (.112, .006), (.106, .011), (.050, .016), (0, .017)], 56, m, tmp()), X((0, .010, 0), s=(1, .82, 1))); k.add(slots('lo_v', 10, (.120, .0022, .001), .0070, None), X((0, .034, cz + .05), (-PI / 2, 0, 0))); return k
def lcd_old(on=False, screen=None, c=None): return inst(f'lcd_old_{int(on)}_' + (os.path.basename(screen) if screen else ''), lambda: _old(on, screen), c)
def _mon(size, on, screen, led):
    m = PL('mon', (.0145, .0145, .0155), .46); k = Kit(); w = size; h = size * .605; z0 = .128 * size / .5; cz = z0 + h / 2; y = -.022; P = rr(w, h, .005, 5, 0, cz); bz = .007; ch = .017; sw, sh, sz = w - 2 * bz, h - 2 * bz - ch, cz + ch / 2
    _panel(k, w, h, cz, .014, bz, m, _screen(on, screen, 'lcd'), ch, y, .005, .0012); k.add(bx('mo_ch', (w - .001, .0015, .0006), (0, y - .0002, z0 + bz + ch), mat=M_black(), bev=0)); k.add(cyl('mo_led', .0010, .0010, (w / 2 - .020, y + .0002, z0 + .0110), (PI / 2, 0, 0), pbr.emit('EM_mon_led', (.35, .60, 1.), 14.) if led else M_black(), .0002, 10))
    k.add(lofty('mo_back', [(y + .0142, inset(P, .0005)), (y + .0170, inset(P, .0012)), (y + .0178, rri(w, h, .006, .0022, 5, 0, cz)), (y + .0275, rri(w, h, .024, .020, 5, 0, cz)), (y + .0285, rri(w, h, .028, .025, 5, 0, cz))], m, (False, True))); Q = rr(w * .62, h * .56, .012, 5, 0, cz - h * .06); k.add(lofty('mo_hump', [(y + .028, inset(Q, -.004)), (y + .044, Q), (y + .049, inset(Q, .004)), (y + .050, inset(Q, .008))], m, (False, True)))
    k.add(slots('mo_v', 16, (.0030, .010, .0010), .0135, None), X((0, y + .0500, cz + h * .16), (PI / 2, 0, 0)) @ X((0, 0, 0), (0, 0, PI / 2)))
    pz = cz - h * .30; dk = pbr.solid('PR_portst', (.30, .30, .30), .35, 'metal', .06, metal=1., nor=.4); k.add(bx('mo_pp', (.190, .0012, .020), (-.052, y + .0502, pz), mat=PL('mon_pp', (.010, .010, .011), .6), bev=.0004, seg=2))
    for x, ww, hh, col in ((-.062, .0320, .0105, (.02, .035, .16)), (-.104, .0370, .0095, (.24, .24, .23)), (-.015, .0165, .0070, None), (.026, .0270, .0190, None)): k.add(bx('mo_p', (ww, .003, hh), (x, y + .0502, pz), mat=dk if x != .026 else M_black(), bev=.0006, seg=2)); k.add(bx('mo_ph', (ww * .60, .0034, hh * .62), (x, y + .0504, pz), mat=PL('port_%d' % (x * 1000), col, .5, .1) if col else M_black(), bev=.0003, seg=1))
    for x in (-.0745, -.0495): k.add(cyl('mo_st', .0024, .0030, (x, y + .0510, pz), (-PI / 2, 0, 0), dk, .0003, 6))
    k.add(bx('mo_lb', (.070, .0003, .034), (.092, y + .0500, cz + h * .02), mat=pbr.solid('PR_mon_lb', (.24, .24, .23), .45, 'paper', .08), bev=0)); [k.add(bx('mo_lt', (wt, .0002, .0011), (.092 - (.060 - wt) / 2, y + .05022, cz + h * .02 + .011 - i * .0036), mat=M_black(), bev=0)) for i, wt in enumerate((.044, .052, .030, .048, .055, .026))]
    for x in (-.034, .034):
        for z in (-.034, .034): k.add(screw('mo_sc', .0030, M_screw()), X((x, y + .0570, cz - h * .02 + z), (-PI / 2, 0, 0)))
    k.add(slab('mo_neck', rr(.062, .018, .004, 4), .008, cz - z0 + z0 * .75, m, .001), X((0, y + .055, 0))); k.add(bx('mo_plate', (.10, .010, .10), (0, y + .052, cz - h * .02), mat=m, bev=.002)); k.add(slab('mo_foot', rr(.230, .175, .008, 5), 0, .0095, m, (.0008, .0016), 3), X((0, y + .030, 0))); return k
def monitor(size=.50, on=False, screen=None, led=True, c=None):
    """size 屏幕外宽（米）。背面接口在中间偏下：VGA 口中心见 VGA_LOCAL（父物体坐标），自己接线用"""
    return inst(f'monitor_{int(size * 1000)}_{int(on)}{int(led)}_' + (os.path.basename(screen) if screen else ''), lambda: _mon(size, on, screen, led), c)
def VGA_LOCAL(size=.50): h = size * .605; cz = .128 * size / .5 + h / 2; return (.062, -.031, cz - h * .30)      # 口朝 -Y；电源口在 (-.026, -.031, 同高)
def _kb():
    from props import keylay as KL
    m = own('kb_blk', M_blk); k = Kit(); kw, kh = KL.W * KL.U, KL.H * KL.U; w, d = kw + .016, kh + .022; TL = X((0, 0, 0), (math.radians(5), 0, 0)); P = rr(w, d, .006, 5); inn = rr(kw + .003, kh + .003, .002, 5, 0, 0)
    k.add(uvtop(slab('kb_low', P, .002, .013, m, (.003, .0005)), w, d), TL); k.add(uvtop(skin('kb_top', [np.column_stack([Q, np.full(len(Q), z)]) for Q, z in [(P, .0133), (P, .0185), (inset(P, .0009), .0202), (inset(P, .0022), .0208), (inn, .0208), (inset(inn, .0005), .0203), (inset(inn, .0007), .0150)]], m, (False, False)), w, d), TL); k.add(bx('kb_floor', (kw + .002, kh + .002, .001), (0, 0, .0150), mat=M_black(), bev=0), TL)
    fillers(k, m, TL, KL.U, kw, kh, w, d, .0145, .0207)
    k.add(keycaps('kb_keys', KL.layout(), KL.U, m, w, d, .74, .0080, .0160, sculpt=(.0004, .0, .0002, .0008, .0016, .0020), ox=kw / 2, oy=kh / 2), TL @ X((-kw / 2, -kh / 2, 0)))
    for s in (-1, 1): k.add(bx('kb_ft', (.045, .010, .007), (s * .17, .058, .008), mat=m))
    lo(k); k.add(cable('kb_wire', [(-.10, d / 2 - .004, .020), (-.10, d / 2 + .010, .019), (-.095, d / 2 + .035, .006), (-.08, d / 2 + .07, .0022), (-.05, d / 2 + .12, .0022)], .0019, M_wire())); return k
def keyboard(c=None): return inst('keyboard_blk', _kb, c)
def _mouse():
    from props.gamepad import body, cutz
    m = PL('mouse', (.017, .017, .018), .42, .12); lo_ = PL('mouse_lo', (.014, .014, .015), .55, .10); k = Kit(); V, F, N = body('mouse_body'); k.add(cutz('ms_top', V, F, N, .0098, -.02, True, m)); k.add(cutz('ms_low', V, F, N, .0095, -.02, False, lo_, .0010)); k.add(cutz('ms_gap', V - N * .0006, F, N, .0108, -.02, False, M_black(), .0078))
    from mathutils.bvhtree import BVHTree; T = BVHTree.FromPolygons([Vector(v) for v in V], [tuple(f) for f in F]); top = lambda x, y: T.ray_cast(Vector((x, y, .1)), Vector((0, 0, -1)))[0].z
    # 左右键的缝：沿曲面压一条细黑线；滚轮槽和滚轮（线朝 +Y 出去，手掌在 -Y）
    ln = lambda P, r=.00032: k.add(tube('ms_ln', [(x, y, top(x, y) + .00002) for x, y in P], r, M_black(), tmp(), res=6, smooth=False)); ln([(0, y) for y in np.linspace(.0525, .0445, 7)]); ln([(0, y) for y in np.linspace(.0185, .0060, 9)]); ln([(x, .0060 - 5.5 * x * x) for x in np.linspace(-.0262, .0262, 31)])
    zt = top(0, .031); k.add(skin('ms_slot', [[(x, y, top(x, y) + .00010) for x, y in inset(rr(.0088, .0262, .0043, 7, 0, .0315), dd)] for dd in (0, .0014, .0028, .0040)], M_black(), (False, True))); g = bx('ms_gr', (.0062, .0007, .0007), (0, 0, 0), mat=PL('rub', (.024, .024, .025), .8, .05), bev=0); W = X((0, .0315, zt - .0062), (0, PI / 2, 0)); k.add(lathe('ms_wh', [(.0040, -.0032), (.0084, -.0032), (.0092, -.0024), (.0092, .0024), (.0084, .0032), (.0040, .0032)], 40, PL('rub', (.024, .024, .025), .8, .05), tmp()), W); k.add(g, *[W @ X((.0093 * math.cos(a), .0093 * math.sin(a), 0), (0, PI / 2, 0)) @ X((0, 0, 0), (a, 0, 0)) for a in np.linspace(0, 2 * PI, 36, endpoint=False)])
    for y, w in ((.046, .034), (-.047, .030)): k.add(slab('ms_ft', rr(w, .006, .0028, 4, 0, y), 0, .0016, PL('ptfe', (.03, .03, .03), .3), .0004, 2))
    k.add(lathe('ms_sr', [(.0034, 0), (.0034, .003), (.0026, .0034), (.0026, .0048), (.0030, .0052), (.0030, .0066), (.0022, .0070), (.0022, .0084), (.0026, .0088), (.0026, .0100), (.0017, .0106)], 16, M_wire(), tmp()), X((0, .0515, .0085), (-PI / 2, 0, 0))); k.add(cable('ms_wire', [(0, .058, .0085), (.001, .070, .0070), (.003, .086, .0030), (.008, .110, .0018), (.022, .150, .0017), (.045, .185, .0017)], .0016, M_wire())); return k
def mouse(c=None): return inst('mouse_blk', _mouse, c)
def _phone(on, screen, case):
    k = Kit(); W, H, T = .0738, .1580, .0086; b = PLg('mp_body', (.022, .023, .026), .25); P = rr(W, H, .0095, 6); k.add(slab('mp_body', P, .0014, .0014 + T, b, (.002, .0012), 3)); S = rr(W - .0028, H - .0028, .0083, 6); s = slab('mp_glass', S, .0014 + T - .0004, .0014 + T + .0003, _screen(on, screen, 'phone'), (0, .0002), 1); k.add(uvtop(s, W - .0028, H - .0028))
    if case: q = PL('mp_case', lin(128, 138, 145), .72, .10, 1.2); O = inset(P, -.0014); k.add(skin('mp_case', [np.column_stack([Q, np.full(len(Q), z)]) for Q, z in [(inset(P, .004), .0), (inset(O, .0012), .0), (inset(O, .0003), .0005), (O, .0014), (O, .0100), (inset(O, .0004), .0110), (inset(O, .0011), .0113), (inset(P, .0003), .0108), (inset(P, .0002), .0040)]], q, (True, False)))
    k.add(slab('mp_cam', rr(.030, .034, .008, 5), -.0014, .0004, b, .0006), X((-.017, .055, 0))); lo(k); return k
def phone(on=False, screen=None, case=True, c=None):
    """屏幕朝上平放，+Y 是手机顶。要立起来或翻面自己转父物体"""
    return inst(f'mphone_{int(on)}{int(case)}_' + (os.path.basename(screen) if screen else ''), lambda: _phone(on, screen, case), c, I4)
