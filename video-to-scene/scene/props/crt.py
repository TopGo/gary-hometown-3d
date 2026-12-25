"""小时候的老电脑。每个都单独能要：crt_monitor(color, on, screen)、keyboard_old()、tower(kind)、modem()、phone()；crt_pc() 是一整套摆好（显示器坐在卧式机箱上？不，o1 里显示器直接坐桌面，机箱在桌下/旁边）。
正面都朝 +Y（坐在它前面的人在 +Y 那边），原点在桌面。screen 传贴图绝对路径，on=True 才亮。"""
from props.kit import *
COL = dict(beige=lin(184, 166, 129), white=lin(214, 210, 196))
def _case(color): return pbr.own('PR_case_' + color, 'props/tex/old', .5, tint=COL[color]) if tex('old') else pbr.solid('PR_crt_' + color, COL[color], .5, 'plastic', .22, nor=1.)
def _screen(on, screen, kind='crt'):
    screen = screen or f'{ROOT}/scene/props/tex/scr_{"crt" if kind == "crt" else "lcd"}.jpg'
    if on: return pbr.emit(f'EM_{kind}_' + os.path.basename(screen).split('.')[0], (1, 1, 1), 2.2 if kind == 'crt' else 3., screen)
    if kind != 'phone' and tex('scr'): return pbr.own('PR_' + kind + '_off', 'props/tex/scr', 1., tint=dict(crt=(.66, .68, .66), lcd=(.145, .150, .165))[kind], rough=dict(crt=.32, lcd=1.)[kind], nor=0., spec=.9 if kind == 'crt' else .5)
    return PLg(kind + '_off', dict(crt=(.022, .025, .023), lcd=(.0075, .0080, .0088), phone=(.004, .004, .005))[kind], dict(crt=.055, lcd=.30, phone=.07)[kind], spec=.9 if kind == 'crt' else .5)
def _dots(name, nx, nz, sz, px, pz): 
    """小方孔阵"""
    bm = bmesh.new()
    for i in range(nx):
        for j in range(nz): bmesh.ops.create_cube(bm, size=1., matrix=X(((i - (nx - 1) / 2) * px, (j - (nz - 1) / 2) * pz, 0), s=(sz, sz * 1.25, .0012)))
    return from_bm(name, bm, M_black(), tmp())
def _mon(color, on, screen):
    """15 寸：前框、开口内斜边、鼓屏、分件缝、往后收的背壳、散热孔、下巴按钮、电源键、旋转底座"""
    m = _case(color); k = Kit(); W, H, z0 = .372, .352, .074; cz = z0 + H / 2; P = rr(W, H, .014, 6, 0, cz); sw, sh, sz = .306, .264, cz + .006; f = -.200; mf = pbr.own('PR_crtf_' + color, 'props/tex/crt_front', 1., tint=COL[color]) if tex('crt_front') else m; gap = PL('crt_gap', (.05, .042, .030), .7)
    I = lambda d, r: rr(sw + d, sh + d, r, 6, 0, sz); front = rim(f + .083, f, P, .0070, 4)[1:]
    k.add(uvfront(lofty('crt_bez', [(f + .0845, inset(P, .0030)), (f + .0845, inset(P, .0008)), (f + .0838, P)] + front + [(f, I(.0112, .0080)), (f + .0003, I(.0100, .0074)), (f + .0011, I(.0092, .0070)), (f + .0082, I(.0012, .0050)), (f + .0090, I(.0002, .0045)), (f + .020, I(-.0004, .0045))], mf), W, H, 0, cz, f))
    k.add(glassface('crt_glass', sw + .008, sh + .008, .02, .0075, f + .0160, sz, _screen(on, screen), 24, 20))      # 内凹约 9mm，鼓的玻璃
    k.add(lofty('crt_gap', [(f + .0835, inset(P, .0032)), (f + .0885, inset(P, .0032))], gap))
    B = [(f + .0862, inset(P, .0032)), (f + .0862, inset(P, .0014)), (f + .0870, inset(P, .0006)), (f + .150, inset(P, .0016)), (f + .1535, inset(P, .0030)), (f + .1550, inset(P, .0052))]; C1 = rr(.318, .276, .020, 6, 0, cz + .002); C2 = rr(.306, .262, .022, 6, 0, cz + .000); T = rr(.246, .206, .020, 6, 0, cz - .006); k.add(lofty('crt_body', B + [(f + .206, inset(C1, -.002)), (f + .2085, C1), (f + .218, C2), (f + .350, inset(T, -.0006)), (f + .3545, inset(T, .0010)), (f + .357, inset(T, .0050))], m, (False, True)))
    # 背面：小凹坑、接口、铭牌
    yb = f + .357; k.add(bx('crt_rp', (.150, .0012, .052), (.0, yb, cz - .062), mat=M_blk(), bev=.0004, seg=2)); k.add(bx('crt_iec', (.030, .010, .022), (.046, yb - .003, cz - .062), mat=M_black(), bev=.001)); k.add(bx('crt_plate', (.085, .0006, .044), (-.02, yb + .0002, cz + .004), mat=pbr.solid('PR_crt_lbl', (.33, .32, .28), .45, 'paper', .1), bev=.0002, seg=1)); [k.add(bx('crt_lt', (wt, .0003, .0013), (-.02 + (.075 - wt) / 2, yb + .0006, cz + .004 + .015 - i * .0058), mat=gap, bev=0)) for i, wt in enumerate((.040, .066, .052, .070, .030, .058))]; [k.add(screw('crt_scr', .0036, M_screw()), X((x, yb + .0004, cz + z), (-PI / 2, 0, 0))) for x in (-.098, .098) for z in (-.078, .068)]
    # 下巴
    k.add(slab('crt_chin', rr(.286, .070, .006, 4, 0, f + .046), z0 - .024, z0 + .006, m, (.004, .001), 3)); yc = f + .011
    for i in range(6): k.add(bx('crt_bt', (.0080, .004, .0032), (-.066 + i * .0165, yc + .0010, z0 - .0120), mat=m, bev=.0008, seg=2)); k.add(bx('crt_bg', (.0092, .0010, .0044), (-.066 + i * .0165, yc - .0001, z0 - .0120), mat=gap, bev=0)); k.add(bx('crt_ic', (.0030, .0004, .0010), (-.066 + i * .0165, yc - .0001, z0 - .0052), mat=gap, bev=0))
    k.add(bx('crt_pg', (.0252, .001, .0190), (.106, yc - .0001, z0 - .0098), mat=gap, bev=0)); k.add(bx('crt_pw', (.0236, .006, .0174), (.106, yc + .0014, z0 - .0098), mat=m, bev=.0014)); k.add(cyl('crt_led', .0015, .001, (.085, yc + .0004, z0 - .010), (PI / 2, 0, 0), pbr.emit('EM_crt_led', (.25, 1., .3), 3.) if on else PL('led_off', (.05, .12, .05), .3), .0002, 12)); k.add(bx('crt_badge', (.040, .0008, .0052), (-W / 2 + .044, f - .0001, z0 + .0125), mat=PL('badge', (.34, .33, .30), .35), bev=.0003, seg=2))
    for s in (-1, 1):
        k.add(_dots('crt_vent', 6, 13, .0024, .0052, .0062), X((s * (W / 2 - .0007), f + .120, z0 + .068), (PI / 2, 0, s * PI / 2)))
    an = math.atan2(cz + .131 - (cz - .006 + .103), .132)
    k.add(_slotsx('crt_ventT', 24, (.0034, .078, .0024), .0088), X((0, f + .282, cz + .1170), (-an, 0, 0)))
    k.add(lathe('crt_neck', [(.084, .0110), (.086, .0125), (.086, .0165), (.084, .0180), (.079, .0190), (.0775, .0220), (.0775, .0300), (.0800, .0350), (.0880, .0400), (.1030, .0455), (.1170, .0510), (.1200, .0540), (.1190, .0580), (.112, .0680), (.088, .0800), (.050, .0890), (0, .0915)], 64, m, tmp())); k.add(slab('crt_foot', rr(.284, .262, .014, 6), .0015, .0128, m, (.0008, .0036), 4, draft=.003))
    for x in (-1, 1):
        for y in (-1, 1): k.add(cyl('crt_rf', .008, .002, (x * .118, y * .106, 0), mat=M_blk(), seg=16))
    # 两根线从后面垂下来
    k.add(cable('crt_w1', [(.046, yb + .002, cz - .062), (.050, yb + .030, cz - .070), (.058, yb + .044, cz - .115), (.062, yb + .040, .030), (.074, yb + .046, .0060), (.110, yb + .066, .0040)], .0034, M_wire(), 10)); k.add(cable('crt_w2', [(-.056, yb - .004, cz - .060), (-.058, yb + .026, cz - .068), (-.066, yb + .040, cz - .120), (-.070, yb + .038, .028), (-.082, yb + .050, .0058), (-.120, yb + .060, .0040)], .0032, M_wirebeige(), 10)); return k
def _slotsx(name, n, size, pitch):
    bm = bmesh.new()
    for i in range(n): bmesh.ops.create_cube(bm, size=1., matrix=X(((i - (n - 1) / 2) * pitch, 0, 0), s=size))
    return from_bm(name, bm, M_black(), tmp())
def crt_monitor(color='beige', on=False, screen=None, c=None): return inst(f'crt_{color}_{int(on)}_' + (os.path.basename(screen) if screen else ''), lambda: _mon(color, on, screen), c)
def _kbd():
    from props import keylay as KL
    m = own('kb_old', M_beige); k = Kit(); w, d = .468, .178; kw, kh = KL.W * KL.U, KL.H * KL.U; TL = X((0, 0, 0), (math.radians(5.5), 0, 0)); P = rr(w, d, .010, 5)
    k.add(uvtop(slab('kbo_low', P, .002, .016, m, (.003, .001)), w, d), TL); inn = rr(kw + .008, kh + .008, .003, 5, 0, -.006); R = [(P, .0165), (P, .024), (inset(P, .0022), .0275), (inset(P, .0045), .0285), (inn, .0285), (inset(inn, .0008), .0275), (inset(inn, .0012), .0190)]
    k.add(uvtop(skin('kbo_top', [np.column_stack([Q, np.full(len(Q), z)]) for Q, z in R], m, (False, False)), w, d), TL); k.add(bx('kbo_floor', (kw + .006, kh + .006, .001), (0, -.006, .0190), mat=M_black(), bev=0), TL)
    fillers(k, m, TL, KL.U, kw, kh, w, d, .019, .0284, -.006)
    k.add(keycaps('kbo_keys', KL.layout(), KL.U, m, w, d, .68, .0095, .0200, ox=kw / 2, oy=kh / 2 + .006), TL @ X((-kw / 2, -kh / 2 - .006, 0)))
    for i in range(3): k.add(bx('kbo_led', (.004, .002, .0006), (kw / 2 - .062 + i * .021, kh / 2 + .008, .0287), mat=pbr.solid('PR_led_off', (.05, .12, .05), .3, 'scratch', .1), bev=0), TL)
    k.add(bx('kbo_ft', (.06, .012, .006), (-.17, .075, .0065), mat=m)); k.add(bx('kbo_ft2', (.06, .012, .006), (.17, .075, .0065), mat=m)); lo(k); return k
def lo(k):
    """整套落到桌面 z=0"""
    bpy.context.view_layer.update(); z = min(float((np.array([v.co for v in o.data.vertices]) @ np.array((m @ o.matrix_basis).to_3x3()).T)[:, 2].min() + (m @ o.matrix_basis).translation.z) for o, m in k.L); k.L = [(o, X((0, 0, -z)) @ m) for o, m in k.L]
def keyboard_old(c=None): return inst('keyboard_old', _kbd, c)
def _bay(k, n, w, h, x, f, z, m, d=.0011):
    """面板上的一块：四周一圈黑缝，面板比前脸高一点点"""
    k.add(bx(n + 'g', (w + .0012, .0006, h + .0012), (x, f - .0001, z), mat=PL('crt_gap', (.05, .042, .030), .7), bev=0)); k.add(bx(n, (w, .004, h), (x, f - d + .002, z), mat=m, bev=.0008, seg=2))
def _tower(kind):
    m = _case('beige'); k = Kit(); st = pbr.own('PR_tw_side', 'props/tex/old', .5, tint=lin(188, 180, 158), rough=.9) if tex('old') else M_beige()
    if kind == 'desktop':
        w, d, h = .420, .400, .140; k.add(bx('tw_box', (w - .006, d - .03, h - .008), (0, .012, h / 2 + .003), mat=st, bev=.002)); P = rr(w, h - .006, .008, 5, 0, h / 2 + .003); k.add(lofty('tw_front', rim(-d / 2 + .034, -d / 2, P, .006), m, (False, True))); f = -d / 2
        _bay(k, 'tw_cd', .146, .041, .115, f, h - .040, m); _bay(k, 'tw_cdt', .134, .0145, .115, f - .0011, h - .032, m, .0008); _bay(k, 'tw_cdb', .010, .0045, .172, f - .0011, h - .052, m, .0012); _bay(k, 'tw_fd', .102, .024, .115, f, h - .092, m); k.add(bx('tw_fds', (.092, .003, .0035), (.115, f - .0016, h - .090), mat=M_black(), bev=0)); k.add(bx('tw_fdb', (.012, .005, .006), (.150, f - .003, h - .099), mat=m, bev=.0008))
        k.add(cyl('tw_pw', .013, .006, (-.160, f + .001, h / 2 + .02), (PI / 2, 0, 0), m, .0012, 28)); k.add(cyl('tw_rs', .005, .005, (-.160, f + .001, h / 2 - .012), (PI / 2, 0, 0), m, .0008, 20)); k.add(slots('tw_v', 9, (.110, .0028, .0016), .0072, None), X((-.06, f, h / 2 - .02), (PI / 2, 0, 0)))
    else:
        w, d, h = .190, .420, .420; k.add(bx('tw_box', (w - .006, d - .03, h - .010), (0, .012, h / 2 + .004), mat=st, bev=.002)); P = rr(w, h - .006, .010, 5, 0, h / 2 + .003); k.add(lofty('tw_front', rim(-d / 2 + .034, -d / 2, P, .008), m, (False, True))); f = -d / 2
        for i, t in enumerate((0, 1, 1)): z = h - .045 - i * .044; _bay(k, 'tw_cd', .146, .0415, 0, f, z, m); t == 0 and (_bay(k, 'tw_cdt', .134, .0145, 0, f - .0011, z + .008, m, .0008), _bay(k, 'tw_cdb', .010, .0045, .057, f - .0011, z - .012, m, .0012))
        _bay(k, 'tw_fd', .102, .024, 0, f, h - .185, m); k.add(bx('tw_fds', (.092, .003, .0035), (0, f - .0016, h - .183), mat=M_black(), bev=0)); k.add(cyl('tw_pw', .014, .006, (.0, f + .001, .165), (PI / 2, 0, 0), m, .0012, 28)); k.add(cyl('tw_rs', .005, .005, (.045, f + .001, .165), (PI / 2, 0, 0), m, .0008, 20)); k.add(slots('tw_v', 11, (.120, .0032, .0016), .0085, None), X((0, f, .075), (PI / 2, 0, 0)))
    for x in (-1, 1):
        for y in (-1, 1): k.add(cyl('tw_ft', .012, .006, (x * (w / 2 - .03), y * (d / 2 - .05), 0), mat=M_blk(), seg=16))
    return k
def tower(kind='desktop', c=None):
    """kind='desktop' 卧式（显示器可以坐上面，顶面高 .140）| 'tower' 立式"""
    return inst('tower_' + kind, lambda: _tower(kind), c)
def _modem(on):
    k = Kit(); m = pbr.own('PR_mdm', 'props/tex/old', .5, tint=lin(152, 144, 124)) if tex('old') else M_beige(); b = M_blk(); P = rr(.150, .112, .010, 5); k.add(slab('mdm_low', P, .003, .0165, b, (.003, .0004))); k.add(slab('mdm_top', P, .0170, .032, m, (.0004, .005), 4)); k.add(slots('mdm_v', 12, (.040, .0020, .001), .0052, None), X((.012, .012, .0319), (0, 0, PI / 2)))
    g = pbr.emit('EM_mdm', (.75, .85, .12), 4.) if on else pbr.solid('PR_led_off', (.05, .12, .05), .3, 'scratch', .1)
    for i in range(5): k.add(bx('mdm_l', (.0030, .001, .0016), (-.012 + i * .011, -.0562, .010), mat=g if i in (1, 2) else pbr.solid('PR_led_off', (.05, .12, .05), .3, 'scratch', .1), bev=0))
    for x in (-1, 1):
        for y in (-1, 1): k.add(cyl('mdm_f', .006, .0035, (x * .06, y * .042, 0), mat=b, seg=14))
    return k
def modem(on=True, c=None): return inst(f'modem_{int(on)}', lambda: _modem(on), c)
def _phone():
    k = Kit(); b = PL('ph', (.022, .023, .025), .40); W, D = .165, .215; TL = X((0, 0, 0), (math.radians(9), 0, 0)); k.add(slab('ph_base', rr(W, D, .016, 6), .004, .040, b, (.003, .007), 4, draft=.003), TL)
    k.add(bx('ph_lcd', (.070, .024, .0016), (.036, .078, .0402), mat=pbr.solid('PR_ph_lcd', lin(92, 104, 84), .2, 'scratch', .1), bev=.0008), TL); B = bx('ph_key', (.0135, .0092, .0040), (0, 0, .0408), mat=PL('ph_key', (.036, .037, .040), .42, .10), bev=.0016); r = [X((.012 + i * .020, .044 - j * .0155, 0)) for j in range(4) for i in range(3)] + [X((.012 + i * .020, -.026, 0), s=(.8, .55, 1)) for i in range(3)] + [X((.0695, .044 - j * .0155, 0), s=(.55, .6, 1)) for j in range(5)]; k.add(B, *[TL @ q for q in r]); k.add(bx('ph_red', (.017, .0085, .0040), (.050, -.055, .0408), mat=pbr.solid('PR_ph_red', lin(120, 30, 28), .4, 'plastic', .1), bev=.0016), TL)
    # 听筒：两头大中间拱
    n = 23; path = [(-.052, y, .050 + .020 * (1 - (abs(y) / .105) ** 2.2)) for y in np.linspace(-.102, .102, n)]; e = lambda t: abs(2 * t - 1); pr = rr(.044, .024, .010, 5); k.add(sweep('ph_hand', pr, path, b, (1, 0, 0), scale=lambda t: (.72 + .34 * e(t) ** 3, .78 + .45 * e(t) ** 3)), TL)
    for s in (-1, 1): k.add(slab('ph_cup', rr(.046, .048, .016, 6), .030, .058, b, (.004, .006), 4), TL @ X((-.052, s * .084, .004)))
    sp = spring((-.052, -.108, .038), (-.080, .050, .008), .0055, 34, 9, core=None if 0 else (lambda t: np.array([-.052 - .050 * math.sin(t * PI) - .034 * t, -.108 - .040 * math.sin(t * PI * .9) + .150 * t * t, max(.0065, .040 * (1 - t) ** 3)]))); k.add(tube('ph_cord', sp, .0014, M_wire(), tmp(), res=6, smooth=False)); lo(k); return k
def phone(c=None): return inst('phone_desk', _phone, c)
def crt_pc(on=False, screen=None, c=None, box='side'):
    """一整套：显示器居中，键盘在前（+Y），小猫和电话在 -X 侧（看的人的右手边）。box='under' 显示器坐在卧式机箱上，'side' 立式机箱在左手边，None 不要机箱。要自己摆就分别调用。"""
    e = empty('PROP_crt_pc', c=c or coll('props')); m = crt_monitor('beige', on, screen, c); parent(m, e); q = keyboard_old(c); parent(q, e); q.location = (.02, .330, 0); d = modem(True, c); parent(d, e); d.location = (-.36, .16, 0); d.rotation_euler = (0, 0, .25); p = phone(c); parent(p, e); p.location = (-.37, -.08, 0); p.rotation_euler = (0, 0, .30)
    if box: t = tower('desktop' if box == 'under' else 'tower', c); parent(t, e); t.location = (0, 0, 0) if box == 'under' else (.36, -.04, 0); m.location.z = .140 if box == 'under' else 0
    return e
