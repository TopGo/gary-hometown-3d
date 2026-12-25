"""网吧一排排座位：桌、椅、机器、线、杂物（西排前三个座 y<3.25 是 hero 的）。
给 hero 用的（from cafe.mod_seats import chair, screen_mat, screen_path, face, desk）：
  chair(variant 0-3, c=None)  空物体，原点椅子正中地面，+Y = 坐着的人脸朝的方向；西排的人朝西 → rotation z = +90° 左右
  screen_mat(i) / screen_path(i)  0 = A 座的桌面，1 = B 座的游戏大厅（浅蓝亮屏），2 = CRT 上的对局 4:3；整张 0–1 UV
  desk(L, D, v)  一节桌子，桌面 z=.750；西排我从 y=3.25 往北接，桌深 .78（x .02–.80）
另外能用的：seats_stuff（瓶子、面桶、烟灰缸、耳机…）、seats_under（tower/strip/nest 机箱、插排、线团，cloth 椅背头巾）。"""
import random, traceback
from cafe.seats_kit import *
from cafe.seats_chair import chair, HANG
from cafe.seats_screen import screen_mat, screen_path, face, glass_of
from cafe.seats_desk import desk, M_side, panel
from cafe import seats_stuff as ST, seats_under as UN
from props import lcd, crt
from lib import light as LT
W90 = PI / 2
def at(e, x, y, z=0., r=0., t=None): e.location = (x, y, z); e.rotation_euler = t or (0, 0, r); return e
class Row:
    """一排：fx = 靠人那条桌边的 x，s = 人在桌子哪边（+1 东 / -1 西），D 桌深。
    put(e, y, u, d)：座位中心 y，往坐着的人右手边 u，离桌边往里 d；a 是在「正对着人」基础上再转多少"""
    def __init__(s, fx, sd, D): s.fx, s.s, s.D = fx, sd, D; s.r = -W90 if sd > 0 else W90
    def put(s, e, y, u, d, z=.75, a=0., t=None): return at(e, s.fx - s.s * d, y + s.s * u, z, s.r + a, (t[0], t[1], s.r + a) if t else None)
ROWS = dict(W=Row(.80, 1, .78), A=Row(2.75, -1, .73), B=Row(4.25, 1, .73), E=Row(6.20, -1, .78))
# ---- 桌上的东西：每种人一套，(什么, 往右 u, 离桌边 d, 转, 其他)。u 键盘中间是 0，鼠标在 +.30
KITS = dict(
    night=[('green', .44, .20, .6), ('cup2o', -.36, .33, .4), ('tis0', -.27, .22, 1.), ('tis1', -.40, .19, 2.), ('ash', .39, .47, 0), ('cig0', .43, .33, .5), ('lt0', .36, .36, 1.1), ('low', -.42, .52, .3)],
    clean=[('tea', -.34, .42, .8)],
    snack=[('chipso', -.36, .26, .5), ('can', .24, .52, 1.9), ('tis2', -.30, .50, 0), ('seeds', .38, .40, .2)],
    phone=[('chips', .43, .16, -.5), ('phone', -.36, .28, .25), ('keys', .40, .43, .6), ('pcup', -.27, .46, 0)],
    wait=[('cup1', -.37, .34, 2.9), ('green', -.28, .52, 1.4), ('cap', .39, .50, .5), ('card', .37, .30, .4)],
    empty=[('slip', -.33, .30, .5), ('tis1', .33, .50, 0)],
    smoke=[('ash', -.33, .36, 1.), ('cig1', -.42, .27, -.4), ('lt1', -.36, .24, 2.), ('water', .30, .55, 0), ('butts', -.25, .29, .3), ('pcup', .41, .50, 0)],
    messy=[('tea', .27, .57, 2.), ('low', -.40, .56, 1.), ('spicyo', -.37, .27, -.6), ('tis0', -.30, .43, 0), ('tis2', .40, .50, 1.), ('butts', .36, .36, 1.), ('card2', -.44, .42, 1.2)],
    duo=[('green', -.33, .44, .4), ('can', -.41, .39, 1.), ('chips', .40, .52, 2.4), ('tis1', -.36, .24, 0)])
def thing(n, C):
    f = dict(cup1=lambda: ST.cup(1, C), cup2=lambda: ST.cup(2, C), cup1o=lambda: ST.cup(1, C, True), cup2o=lambda: ST.cup(2, C, True), ash=lambda: ST.ashtray(C), cig0=lambda: ST.cig(0, C), cig1=lambda: ST.cig(1, C), lt0=lambda: ST.lighter(0, C), lt1=lambda: ST.lighter(1, C), lt2=lambda: ST.lighter(2, C), tea=lambda: ST.bottle('tea', C), green=lambda: ST.bottle('orange', C), water=lambda: ST.bottle('water', C), low=lambda: ST.bottle('low', C), can=lambda: ST.can(C), chips=lambda: ST.bag('chips', C), chipso=lambda: ST.bag('chips', C, True), spicyo=lambda: ST.bag('spicy', C, True), seeds=lambda: ST.seeds(C), phone=lambda: ST.phone(C), keys=lambda: ST.keys(C), pcup=lambda: ST.pcup(C), cap=lambda: ST.cap(C), butts=lambda: ST.butts(C), card=lambda: ST.paper('card', .0856, .054, C), card2=lambda: ST.paper('card2', .0856, .054, C), slip=lambda: ST.paper('slip', .058, .133, C))
    return f[n]() if n in f else ST.tissue(int(n[3:]), C)
# ---- 每个座位：(机器, 屏幕, 亮度, 哪种人, 椅子, 椅子离桌边, 左右偏, 歪度°, 耳机 h挂屏角/d搁桌上/-, 头巾 0/1/-)
# 机器 l 宽屏 L 黑方屏 k 黑 CRT c 米色 CRT w 白 CRT；屏幕 -1 黑着（关机）
SEATS = dict(
    W=[('k', 5, 1.15, 'night', 0, .26, .06, 14, 'd', None), ('k', 3, 1.15, 'phone', 3, .34, .02, -20, '-', None), ('l', 13, 1.1, 'clean', 2, .14, .02, 4, 'h', None), ('c', 19, .9, 'smoke', 0, .34, .06, 24, 'd', 0), ('l', 9, .8, 'wait', 3, .28, -.03, -12, 'h', None), ('L', 10, .95, 'messy', 1, .46, .10, 48, 'd', 1), ('l', 8, .85, 'empty', 0, .10, 0, -3, 'h', 0)],
    A=[('l', 12, 1.1, 'duo', 1, .34, .05, -20, 'h', None), ('c', 21, 1.1, 'night', 0, .22, -.04, 9, '-', None), ('l', 1, .95, 'snack', 3, .30, -.08, -12, 'd', None), ('l', 20, .95, 'phone', 0, .12, 0, -5, 'h', None), ('l', 27, 1., 'messy', 1, .30, -.06, -26, 'd', None), ('L', 15, .95, 'smoke', 3, .26, .04, 12, 'h', 1), ('l', 8, .8, 'empty', 0, .09, .01, 2, 'h', 0), ('l', 14, 1.0, 'wait', 2, .38, -.05, 28, 'd', None)],
    B=[('l', 6, 1.0, 'clean', 0, .24, .03, -9, 'h', 0), ('l', -1, 0, 'empty', 2, .10, 0, 3, 'h', None), ('w', 4, .9, 'night', 1, .36, .05, 21, 'd', 1), ('l', 11, .95, 'snack', 0, .28, -.04, -15, 'h', None), ('l', 23, .8, 'wait', 1, .44, .08, 40, 'h', 0), ('c', 16, .95, 'smoke', 3, .20, 0, -6, '-', None), ('L', 18, .9, 'duo', 0, .32, -.06, 18, 'd', 1), ('l', 25, .95, 'phone', 2, .26, .03, -11, 'h', None)],
    E=[('l', 17, 1.0, 'messy', 0, .34, .06, -23, 'h', 0), ('L', 26, .95, 'snack', 1, .26, -.02, 10, 'd', None), ('l', 8, .8, 'empty', 0, .09, 0, 0, 'h', 1), ('l', 10, 1.0, 'smoke', 2, .42, .07, 36, 'h', None), ('c', 24, .85, 'clean', 3, .22, .02, -8, 'd', None), ('l', -1, 0, 'broken', 1, .12, -.03, 5, '-', 0), ('l', 22, .9, 'wait', 0, .30, .04, 14, 'h', None)])
WHITE = {21: .68, 1: .66, 5: .72, 6: .55, 13: .60, 18: .60, 20: .66, 23: .62, 24: .62, 25: .85}      # 大白底的页面压暗一点，不然全曝掉
YS = dict(W=SL.W_Y, A=SL.R2_Y, B=SL.R3_Y, E=SL.E_Y)
def lod(e, key, r):
    """离镜头远的键盘鼠标用减过面的同款（也共享网格）"""
    for o in e.children:
        k = 'PR_lod_' + key
        if k not in bpy.data.meshes: t = bpy.data.objects.new('lod', o.data); link(t, tmp()); m = t.modifiers.new('d', 'DECIMATE'); m.ratio = r; bpy.context.view_layer.update(); apply_mods(t); t.data.name = k; bpy.data.objects.remove(t)
        o.data = bpy.data.meshes[k]
    return e
def black_crt(c): b = PL('crtk', (.020, .020, .022), .42, .3); return reskin(crt.crt_monitor('beige', c=c), lambda m: b if m.name.startswith(('PR_case_', 'PR_crtf_', 'PR_crt_beige')) else None)
def black_lcd(c): b = PL('mon', (.0145, .0145, .0155), .46); return reskin(lcd.lcd_old(c=c), lambda m: b if m.name.startswith(('PR_case_', 'PR_beige')) else None)
def Mx(e):
    """空物体（或挂在它下面的）世界矩阵，自己算：搭的时候集合不在视图层里，matrix_world 不更新"""
    m = Matrix.LocRotScale(e.location, e.rotation_euler, None); return Mx(e.parent) @ m if e.parent else m
WIRES = {}
def wire(q, pts, r=.0018, beige=False): WIRES.setdefault(q, []).append(([tuple(p) for p in pts], r, beige))
def cords(q, y, rg, ms, kb, old, hs, kind, du, d0):
    """键盘、鼠标、耳机的线：接着道具自带的线头往后走，绕过底座，从桌子后沿垂下去"""
    R_ = ROWS[q]; D = R_.D; W = lambda u, d, z=.7520: Vector((R_.fx - R_.s * d, y + R_.s * u, z)); J = lambda a=.02: rg.uniform(-a, a); tail = lambda u: [W(u + J(.03), D - .10 + J(.02)), W(u + J(), D - .035, .7525), W(u + J(), D + .003, .742), W(u + J(), D + .004, .60)]
    M_ = Mx(ms); u1 = du + rg.choice((-1, 1)) * rg.uniform(.16, .24); wire(q, [M_ @ Vector(v) for v in ((-.022, -.150, .0017), (-.034, -.170, .0017), (-.045, -.185, .0017), (-.062, -.222, .0017))] + [W(.24 + J(), .42 + J(.03)), W(.21 + J(), .52 + J(.02))] + tail(.17), .0016)
    M_ = Mx(kb); wire(q, [M_ @ Vector(v) for v in (((.06, -.080, .020), (.06, -.100, .018), (.055, -.130, .004), (.04, -.165, .0022)) if old else ((.07, -.155, .0022), (.06, -.176, .0022), (.05, -.193, .0022), (.036, -.230, .0022)))] + [W(-.13 + J(.04), .45 + J(.03)), W(-.19 + J(.03), .55 + J(.03))] + tail(-.14), .0019)
    if hs:
        M_ = Mx(hs); p = M_ @ Vector(ST.HS_CORD); f = -R_.s
        if kind == 'h': uu = (p.y - y) * R_.s; wire(q, [p + Vector((0, 0, .004)), p + Vector((0, 0, -.03)), p + Vector((f * .02, 0, -.12)), p + Vector((f * .05, R_.s * .01, -.20)), Vector((p.x + f * .07, p.y + J(), .757)), Vector((p.x + f * .05, p.y + R_.s * .06, .7522)), Vector((p.x + f * .10, p.y + R_.s * .04, .7525))] + tail(uu * .9), .0017)
        else: d = M_.to_3x3() @ Vector((-.2, 0, -1)); d.z = 0; d.normalize(); wire(q, [p, p + d * .02 + Vector((0, 0, -.004)), Vector((p.x + d.x * .06, p.y + d.y * .06, .756)), Vector((p.x + d.x * .10, p.y + d.y * .10 + .03, .7518)), Vector((p.x + d.x * .07 + f * .03, p.y + d.y * .05 + .09, .7518)), W(-.24 + J(), .30 + J()), W(-.27 + J(), .44 + J())] + tail(-.22), .0017)
def lay_wires(C):
    for q, L in WIRES.items():
        k = Kit(); [k.add(tube('sw', thin(spline(P, 8), .0010 if q in 'WA' else .0020), r, M_wirebeige() if bg else M_wire(), tmp(), 5 if q in 'WA' else 4, smooth=False)) for P, r, bg in L]; o = bpy.data.objects.new('seats_wires_' + q, fuse('cf_wires_' + q, k)); link(o, C)
    WIRES.clear()
def seat(q, i, C, no):
    m, scr, br, kit, cv, pull, side, tw, hs, cl = SEATS[q][i]; R_, y = ROWS[q], YS[q][i]; rg = random.Random(no * 31 + 5); P = R_.put; far = q in 'BE' or i > 2; du = rg.uniform(-.04, .04); a = rg.gauss(0, .06)
    kd, dep, top, hw = dict(l=('lcd', .52, .430, .25), L=('old', .50, .393, .186), k=('crt', .46, .426, .186), c=('crt', .46, .426, .186), w=('crt', .46, .426, .186))[m]
    e = dict(l=lambda: lcd.monitor(.50, led=scr >= 0, c=C), L=lambda: black_lcd(C), k=lambda: black_crt(C), c=lambda: crt.crt_monitor('beige', c=C), w=lambda: reskin(crt.crt_monitor('beige', c=C), lambda m: crt._case('white') if m.name.startswith('PR_case_') else pbr.own('PR_crtf_white', 'props/tex/crt_front', 1., tint=crt.COL['white']) if m.name.startswith('PR_crtf_') else None))[m](); d0 = dep + rg.uniform(-.02, .02); a += dict(W=-.17 if i < 5 else -.05, A=.10 if i in (2, 3, 4) else 0).get(q, 0); P(e, y, du, d0, .75, a)
    if scr >= 0: face(kd, scr, e, br * WHITE.get(scr, 1.), c=C); SCRP[q, i] = (e, kd)
    kb = lcd.keyboard(c=C) if m in 'lLk' else crt.keyboard_old(c=C); ku, kd_ = rg.uniform(-.07, -.01), rg.uniform(.13, .20) if kit != 'empty' else .27; P(kb, y, ku, kd_, .75, rg.gauss(0, .07)); ms = lcd.mouse(c=C); mu, md = .30 + rg.uniform(-.03, .03), rg.uniform(.15, .24); pad = rg.random() < .72; P(ms, y, mu, md, .7524 if pad else .75, rg.gauss(.05, .16))
    if far: lod(kb, 'kbo' if m in 'cw' else 'kb', .20); lod(ms, 'ms', .22)
    if pad: P(ST.pad(no % 2, C), y, .315 + rg.uniform(-.02, .02), .185, .75, rg.gauss(0, .05))
    kd != 'crt' and P(UN.ports(no % 2, C), y, du, R_.D - .234, .75, 0); P(ST.tag(4 + (no - 4) % 28, C), y, -.43, R_.D - .05 if no % 3 else .56, .7506, rg.gauss(0, .06))
    # 桌下：机箱、线
    P(UN.shelf(C), y, .34, .42, 0, 0); P(UN.tower(0 if rg.random() < .45 else 1 if rg.random() < .75 else 2, C), y, .34 + rg.uniform(-.015, .015), .40, .100, rg.gauss(0, .03)); P(UN.nest(no % 3, C), y, -.08, R_.D - .14, 0, 0, (0, 0))
    if i % 2 == 0: P(UN.strip(C), y, .02, R_.D - .055, .50, 0, (-PI / 2, 0))
    # 桌上：人留下的
    for n, u, d, r in KITS.get(kit, ()):
        if n == 'ash' and q == 'E': continue
        P(thing(n, C), y, u + rg.uniform(-.015, .015), d + rg.uniform(-.02, .02), .75, r + rg.uniform(-.4, .4))
    if kit == 'broken': n = ST.paper('note', .21, .149, C); n.parent = e; n.location = (.02, (glass_of(e) or (0, 0, .0215))[2] + .0035, .30); n.rotation_euler = (-PI / 2, 0, PI)
    h = None
    if hs == 'h':
        sd = -1 if no % 3 else 1; h = ST.headset(C); h.parent = e
        if kd == 'lcd': h.location = (sd * (hw - .035), .008, top + .001); h.rotation_euler = (0, sd * .07, PI / 2 + sd * .10)
        elif kd == 'old': h.location = (sd * (hw - .035), .012, top + .001); h.rotation_euler = (0, sd * .07, PI / 2 + sd * .10)
    elif hs == 'd': h = P(ST.headset(C), y, rg.uniform(-.10, .02), .30, .788, rg.uniform(-.5, .5), (PI / 2 - .04, 0))
    if kd == 'crt':      # 显示器自带的两根线只到桌面，接着往后翻过桌子后沿
        M_ = Mx(e)
        for (x0, y0), (x1, y1), r_, bg in (((-.074, -.203), (-.110, -.223), .0034, False), ((.082, -.207), (.120, -.217), .0032, True)): p0, p1 = M_ @ Vector((x0, y0, .0040)), M_ @ Vector((x1, y1, .0036)); t_ = (p1 - p0).normalized() * .035; p2 = p1 + t_; W_ = lambda d, z: Vector((R_.fx - R_.s * d, p2.y + t_.y * .5, z)); wire(q, [p0, p1, p2, W_(max(R_.D - .012, abs(p2.x - R_.fx) + .01), .7532), W_(R_.D + .004, .744), W_(R_.D + .005, .60)], r_, bg)
    cords(q, y, rg, ms, kb, m in 'cw', h, hs, du, d0)
    if kd == 'lcd' and no % 5 == 1: w = ST.webcam(C); w.parent = e; w.location = (.03, .010, top - .001)
    # 椅子
    ch = at(chair(cv, C), R_.fx + R_.s * (pull + .06), y + R_.s * side, 0, R_.r + PI + math.radians(tw))
    if cv in (0, 3) and cl is None and no % 2:
        for o in ch.children: o.scale = (-1, 1, 1)
    if cl is not None: parent(UN.cloth(cl, C), ch)
    return ch
def litter(C):
    """地上：桌底的烟头、纸团、空瓶、一只塑料袋"""
    rg = random.Random(77)
    for q in 'WABE':
        R_ = ROWS[q]
        for i, y in enumerate(YS[q]):
            for _ in range(rg.choice((0, 1, 1, 2))): n = rg.choice(('butts', 'butts', 'tis0', 'tis1', 'butts', 'tis2')); at(thing(n, C), R_.fx + R_.s * rg.uniform(-.30, .55), y + rg.uniform(-.45, .45), .001, rg.uniform(0, 6))
            if rg.random() < .22: at(thing(rg.choice(('low', 'water', 'low')), C), R_.fx - R_.s * rg.uniform(.12, .3), y + rg.uniform(-.3, 0), .032, 0, (PI / 2, 0, rg.uniform(0, 6)))
            if rg.random() < .15: at(thing('can', C), R_.fx - R_.s * rg.uniform(.05, .3), y + rg.uniform(-.3, .2), .001)
            if rg.random() < .15: at(thing('spicyo', C), R_.fx + R_.s * rg.uniform(-.2, .3), y + rg.uniform(-.4, .4), .001, rg.uniform(0, 6))
def screens_light():
    """靠近镜头的几块屏幕真的照亮桌面和椅背（面光，贴在玻璃前面三四厘米，跟着屏幕歪）；远的靠自发光"""
    for q, i, w in (('W', 0, 1.0), ('W', 1, .8), ('W', 2, 1.4), ('W', 3, .6), ('A', 0, .8), ('A', 1, .7), ('A', 2, 1.4), ('A', 3, 1.3)):
        if (q, i) not in SCRP: continue
        e, kd = SCRP[q, i]; m = Mx(e); gw, gh, gy, gz = (.31, .268, .195, .256) if kd == 'crt' else glass_of(e) or (.486, .27, .02, .288); p = m @ Vector((0, gy + .035, gz)); f = m.to_3x3() @ Vector((0, 1, -.28)); col = {3: (.62, .80, 1.), 13: (1., .86, .95), 19: (.80, .60, 1.), 12: (.55, .72, 1.), 21: (.80, .86, 1.), 1: (.70, .86, 1.), 20: (1., .88, .94)}.get(SEATS[q][i][1], (.66, .82, 1.)); LT.lamp(f'seats_scr_{q}{i}', tuple(p), w, col, kind='AREA', look=tuple(p + f), sx=gw * .9, sy=gh * .85)
SCRP = {}
def build(state, light):
    """搭零件时把别的集合先从视图层里摘掉（不然每拼一个零件都要把全场景重算一遍），搭完装回去"""
    C = coll('seats'); WIRES.clear(); tmp(); L = bpy.context.view_layer.layer_collection; off = [c for c in L.children if c.name != '_props_tmp' and not c.exclude]
    for c in off: c.exclude = True
    try: _build(state, light, C)
    finally:
        for c in L.children:
            if c in off or c.name in ('seats', 'LAMPS'): c.exclude = False
def _build(state, light, C):
    def desks(q, Y0, Ls, v0=0):
        R_ = ROWS[q]; y = Y0; back = R_.fx - R_.s * R_.D
        for i, L in enumerate(Ls): at(desk(L, R_.D, (i + v0) % 2, c=C), back, y + L / 2, 0, R_.r); y += L
    desks('W', 3.25, (2, 2, 2, 1.)); desks('A', 1.3, (2, 2, 2, 2), 1); desks('B', 1.3, (1.9, 1.9)); desks('B', 5.75, (1.775, 1.775), 1); desks('E', 2.3, (2, 2, 2, 1), 1)
    dv = panel('seats_div', (.018, 1.998, 1.08), (3.50, 2.3, .54)); tmp().objects.unlink(dv); C.objects.link(dv); tp = box('seats_divt', (.026, 1.998, .014), (3.50, 2.3, 1.086), mat=PL('divt', (.03, .03, .032), .4), c=C, bev=.003, seg=2)
    for i in range(1, 4): dup(dv, (3.50, 2.3 + 2 * i, .54), c=C); dup(tp, (3.50, 2.3 + 2 * i, 1.086), c=C)
    no = 4
    for q in 'WABE':
        for i in range(len(SEATS[q])):
            try: seat(q, i, C, no)
            except Exception: print('NOTE seats', q, i, 'Error'); traceback.print_exc()
            no += 1
    lay_wires(C); litter(C); screens_light()
