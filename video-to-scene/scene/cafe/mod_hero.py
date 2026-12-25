"""镜头跟前的三个座位（西排 y .75 A 座、1.75 B 座、2.75 大头显示器）。泡面桶在 hero_bowl.py，桌子和线在 hero_desk.py，瓶子纸片在 hero_things.py，连帽衫在 hero_cloth.py。"""
import traceback
from cafe.hero_kit import *
from cafe import hero_bowl as HB, hero_desk as HD, hero_things as HT
from props import lcd, crt, headphones
from lib import light as LT
E_ = -PI / 2; ZT = HD.ZT      # 正面朝东
def at(e, x, y, z=ZT, r=0., t=None): e.location = (x, y, z); e.rotation_euler = t or (0, 0, r); return e
def tries(name, f):
    try: return f()
    except Exception: print('NOTE hero', name, '先空着'); traceback.print_exc()
def grey_kb(e):
    """CRT 那台的键盘：同一个旧键盘，换成灰壳"""
    m = pbr.own('hero_kb_grey', 'props/tex/kb_old', 1., tint=(.20, .20, .215))
    for o in e.children:
        for i, sl in enumerate(o.material_slots):
            if sl.material and 'kb' in sl.material.name.lower(): sl.link = 'OBJECT'; sl.material = m
    return e
CH_B = (1.330, 2.085, PI / 2 - .84)      # B 座的椅子：x y 转角（连帽衫照它算）
def screen_b(o, q=1.):
    """B 座的屏：压暗三成、偏冷的网页白蓝（tex/hero/scr_b.jpg）"""
    p = f'{ROOT}/scene/{T_}scr_b.jpg'
    if os.path.exists(p): o.data.materials[0] = pbr.emit('EM_hero_scr', (1, 1, 1), 1.55 * q, p)
    return o
def blue(e):
    """电源灯：换成蓝的，别烧成白点"""
    for o in e.children:
        for sl in o.material_slots:
            if sl.material and sl.material.name.startswith('EM_mon_led'): sl.link = 'OBJECT'; sl.material = pbr.emit('EM_hero_blue', (.004, .035, 1.), 9.)
    return e
def build(state, light):
    C = coll('hero'); HD.desks(C); q_ = .42 if light == 'late' else 1.      # 后半夜曝光拉高，屏幕要跟着暗
    from cafe.mod_seats import chair, face
    # ---- B 座（y 1.75）----
    m = at(lcd.monitor(.50, c=C), .440, 1.745, r=E_ - .05); tries('scr1', lambda: screen_b(face('lcd', 1, m, .85, big=True, c=C), q_)); blue(m); KB = (.567, 1.878, .10); at(lcd.keyboard(C), KB[0], KB[1], r=E_ + KB[2])
    c, s = math.cos(KB[2] + E_), math.sin(KB[2] + E_); loc = lambda x, y: (KB[0] + c * x - s * y, KB[1] + s * x + c * y); at(HT.led(C), *loc(-.178, -.0555), ZT + .0298, t=(-math.radians(5), 0, E_ + KB[2])); at(HT.rest(C), *loc(.006, .112), r=E_ + KB[2] + .02)
    at(HT.pad(C), .590, 2.262, r=E_ + .05 + PI); at(lcd.mouse(C), .626, 2.240, ZT + .0032, r=E_ + .16)
    at(HB.bowl(C), .748, 1.668); at(HT.bottle_tea(C), .560, 2.452, r=.9); tries('nap0', lambda: at(HT.napkin(0, C), .365, 2.375, r=.5)); tries('nap1', lambda: at(HT.napkin(1, C), .560, 1.500, r=2.))
    at(HT.sachet(0, C), .640, 1.475, r=E_ + .5); at(HT.sachet(1, C), .600, 1.415, ZT + .001, r=E_ - .9); at(HT.sachet(2, C), .700, 1.455, ZT + .002, r=E_ + 1.9)
    HP = Matrix.LocRotScale(Vector((.655, 2.015, ZT + .030)), Euler((math.radians(-2), math.radians(6), 2.2 + PI)), None); iv = HP.inverted()      # 耳机线：从耳罩出来搭过键盘，绕到显示器后面
    h = headphones.headphones('flat', cord=[iv @ Vector(p) for p in ((.588, 1.918, .802), (.560, 1.900, .790), (.520, 1.905, .7885), (.478, 1.930, .783), (.445, 1.952, .7555), (.400, 1.955, .7518), (.345, 1.925, .7518), (.300, 1.915, .7518), (.230, 1.960, .7518), (.120, 1.985, .7518))], c=C); h.matrix_basis = HP
    HT.mic(C)
    # ---- CRT 那台（y 2.75）----
    q = at(crt.crt_monitor('white', c=C), .318, 2.735, r=E_ - .12); q.scale = (1.12,) * 3; tries('scr2', lambda: face('crt', 2, q, .75 * q_, big=True, c=C)); grey_kb(at(crt.keyboard_old(C), .672, 2.760, r=E_ + .03)); at(lcd.mouse(C), .655, 3.105, ZT + .002, r=E_ - .1); at(HT.can(C), .47, 3.07, r=2.2)
    # ---- A 座（y .75）----
    m = at(lcd.monitor(.50, c=C), .400, .755, r=E_ + .05); tries('scr0', lambda: (blue(m), face('lcd', 0, m, .8 * q_, big=True, c=C))); at(lcd.keyboard(C), .575, .735, r=E_ + .04); at(lcd.mouse(C), .640, 1.065, ZT + .003, r=E_ - .1)
    at(HT.bottle_water(C), .505, .405, r=2.4); at(HT.card(c=C), .715, .580, r=E_ + .35 + PI); at(HT.slip(C), .655, .420, r=E_ - .25 + PI)
    at(chair(1, C), 1.36, .50, 0, PI / 2 + .75); HC_ = at(chair(0, C), *CH_B[:2], 0, CH_B[2]); at(chair(2, C), 1.02, 2.80, 0, PI / 2 + .12)
    from cafe import hero_cloth as HC; tries('hoodie', lambda: (HC.dress(HC_, at(HC.hoodie(C), *CH_B[:2], 0, CH_B[2])), at(HC.cords(C), *CH_B[:2], 0, CH_B[2])))
    tries('under', lambda: under(C))
    empty('SEAT_B', (1.17, 1.60, 0), (0, 0, PI / 2), C); empty('SEAT_A', (1.10, .75, 0), (0, 0, PI / 2 - .35), C)
    # 屏幕真的照亮桌面
    for x, y, w in ((.47, 1.735, 1.2), (.46, .755, 1.3), (.55, 2.74, .9)): LT.lamp('hero_scr_%d' % (y * 100), (x, y, 1.03), w * q_, (.62, .80, 1.), kind='AREA', look=(x + .6, y, .80), sx=.44, sy=.24)
def under(C):
    """桌底下：机箱、架子、插排、线团，用 seats 的；CRT 座位的烟灰缸打火机也是"""
    from cafe import seats_under as SU, seats_stuff as ST
    for y, kd in ((.98, 0), (1.98, 1), (2.98, 0)): at(SU.shelf(C), .40, y, 0, E_); at(SU.tower(kd, C), .40, y, .100, E_)
    for i, y in enumerate((.60, 1.55, 2.55)): at(SU.nest(i, C), .16, y, 0, E_)
    at(SU.strip(C), .07, 1.50, .58, (E_))
    at(ST.ashtray(C), .56, 3.13, ZT, .3); at(ST.lighter(1, C), .70, 2.42, ZT, .6)
