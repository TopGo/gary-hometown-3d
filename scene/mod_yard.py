"""yard：三面院墙和墙帽、院门、晾衣竿和布、竹匾、洗衣台、水缸、柴堆、鸡笼、农具等院子里的家什。
贴图由 scene/work/yard/*.py 合成；布由 scene/work/yard/laundry.py（自己写的布料求解器）算好存 npz。"""
import bpy, bmesh, math, os
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion, noise
from lib.core import *
from lib import mats
from lib.mats import M, NT, pbr, plain, picture, cloth, leaf, img
T = OWN + '/yard'
rnd = np.random.default_rng
SUNDIR = Vector((-.468, .749, -.469))
_m = {}
def mat(key, fn):
    m = _m.get(key)
    if m is not None:
        try: m.name; return m
        except ReferenceError: pass
    m = fn(); _m[key] = m; return m

# ====================================================================== 小工具
def rotm(rx=0, ry=0, rz=0): return Euler((rx, ry, rz)).to_matrix()
def frame_to(a, b, up=Vector((0, 0, 1))):
    """从 a 指向 b 的局部坐标：X 沿 ab。返回 4x4"""
    a, b = Vector(a), Vector(b); x = (b - a).normalized(); y = up.cross(x)
    if y.length < 1e-4: y = Vector((0, 1, 0)).cross(x)
    y.normalize(); z = x.cross(y); m = Matrix((x, y, z)).transposed().to_4x4(); m.translation = a; return m

class Buf:
    """把很多小零件攒进一个网格（少物体、快）。每个零件记一个随机数（顶点色 rnd），材质按它变深浅。"""
    def __init__(s): s.V = []; s.F = []; s.n = 0; s.mi = []; s.uv = []; s.r = []; s.nd = {}
    def add(s, V, F, mi=0, uv=None, r=0., nd=None):
        V = np.asarray(V, float); s.V.append(V)
        if nd is not None: s.nd[s.n] = np.asarray(nd, 'f4')
        for f in F: s.F.append(tuple(int(i) + s.n for i in f)); s.mi.append(mi)
        nl = sum(len(f) for f in F); s.uv.append(np.asarray(uv, 'f4').reshape(-1, 2) if uv is not None else np.zeros((nl, 2), 'f4')); s.r.append(np.full(len(V), r, 'f4')); s.n += len(V)
    def obj(s, name, mats_, c, smooth=True, angle=35):
        me = bpy.data.meshes.new(name); V = np.concatenate(s.V); me.from_pydata(V.tolist(), [], s.F); me.polygons.foreach_set('material_index', np.array(s.mi, 'i4')); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.concatenate(s.uv).astype('f4').ravel())
        a = me.attributes.new('rnd', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.concatenate(s.r))
        if s.nd: nd = np.zeros(len(V), 'f4'); [nd.__setitem__(slice(k, k + len(v)), v) for k, v in s.nd.items()]; a = me.attributes.new('nd', 'FLOAT', 'POINT'); a.data.foreach_set('value', nd)
        for m in (mats_ if isinstance(mats_, (list, tuple)) else [mats_]): me.materials.append(m)
        me.update(); me.validate()
        if smooth: me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(angle))
        ob = bpy.data.objects.new(name, me); return link(ob, c)

def rod(pts, r, seg=8, cap=True, prof=None, twist=0.):
    """沿折线走的多边形棍子（竹竿、树枝、铁管），返回 V,F,UV。r 可以是每点一个；prof(k)->径向系数。"""
    P = np.asarray(pts, float); n = len(P); r = np.broadcast_to(r, n) if np.ndim(r) == 0 else np.asarray(r); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    up = np.array([0, 0, 1.]) if abs(d[0, 2]) < .9 else np.array([1., 0, 0]); a = np.cross(up, d[0]); a /= np.linalg.norm(a); V = []; UV = []; F = []; L = 0.
    Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    for i in range(n):
        a = a - d[i] * (a @ d[i]); a /= np.linalg.norm(a) + 1e-12; b = np.cross(d[i], a); th = np.arange(seg) / seg * 2 * np.pi + twist * Ls[i]; k = np.array([prof(t) for t in th]) if prof else 1.; V.append(P[i] + (np.cos(th) * k)[:, None] * a * r[i] + (np.sin(th) * k)[:, None] * b * r[i])
    V = np.concatenate(V)
    for i in range(n - 1):
        for k in range(seg):
            k2 = (k + 1) % seg; F.append((i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k)); u0, u1 = k / seg, (k + 1) / seg; UV += [(u0, Ls[i]), (u1, Ls[i]), (u1, Ls[i + 1]), (u0, Ls[i + 1])]
    if cap:
        F.append(tuple(range(seg - 1, -1, -1))); UV += [(.5 + .5 * math.cos(-k), .5 + .5 * math.sin(-k)) for k in range(seg)]; F.append(tuple((n - 1) * seg + k for k in range(seg))); UV += [(.5 + .5 * math.cos(k), .5 + .5 * math.sin(k)) for k in range(seg)]
    return V, F, UV

def hollow_ends(V, F, UV, seg, wall=.26, deep=1.6):
    """把实心端面换成竹壁一圈加往里凹的洞。返回 新 V、F、UV、每顶点节属性增量（洞里 1.0 → 发黑）"""
    V = np.asarray(V, float); n = len(V) // seg; F = list(F[:-2]); UV = list(UV[:-2 * seg]); add = []; nd = []; o = len(V)
    for e, (i, j) in enumerate(((0, 1), (n - 1, n - 2))):
        R_ = V[i * seg:i * seg + seg]; c = R_.mean(0); ax = V[j * seg:j * seg + seg].mean(0) - c; ax /= np.linalg.norm(ax) + 1e-12; r = np.linalg.norm(R_ - c, axis=1).mean(); a1 = c + (R_ - c) * (1 - wall); a2 = a1 * .985 + c * .015 + ax * r * deep; k = o + len(add) * seg if False else o + sum(len(x) for x in add); add += [R_.copy(), a1, a2]; nd += [0.] * seg + [.15] * seg + [.80] * seg
        for u in range(seg):
            w = (u + 1) % seg; q1 = (k + u, k + w, k + seg + w, k + seg + u); q2 = (k + seg + u, k + seg + w, k + 2 * seg + w, k + 2 * seg + u); q1, q2 = (q1[::-1], q2[::-1]) if e == 0 else (q1, q2); F += [q1, q2]; UV += [(.5, .0)] * 8
        t = tuple(k + 2 * seg + u for u in range(seg)); F.append(t if e else t[::-1]); UV += [(.5, 0)] * seg
    return np.concatenate([V] + add), F, UV, np.array(nd)
def bamboo(buf, a, b, r0=.016, r1=None, node=.30, seg=10, bow=.0, seed=0, mi=0, ext=None, stub=0):
    """一根带竹节的竹竿：节处鼓一圈、节下有白粉，整体微弯、上细下粗；stub>0 时节上留几个削剩的枝杈茬。"""
    q = rnd(seed); a, b = np.asarray(a, float), np.asarray(b, float); r1 = r0 * .68 if r1 is None else r1; L = np.linalg.norm(b - a); d = (b - a) / L; side = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); side /= np.linalg.norm(side); up = np.cross(side, d); ph = q.uniform(0, 6.28); bv = side * math.cos(ph) + up * math.sin(ph); bw = -side * math.sin(ph) + up * math.cos(ph)
    s = [0.]; nds = []; x = q.uniform(.05, node); w = max(.006, r0 * .55)
    while x < L - .02: s += [x - 4 * w, x - 1.4 * w, x - .25 * w, x + .3 * w, x + 1.3 * w]; nds.append(x); x += node * q.uniform(.62, 1.38) * (.62 + .85 * x / L)
    s = np.array(sorted(set(np.clip(s + [L], 0, L)))); mids = [m for i in range(len(s) - 1) if s[i + 1] - s[i] > .07 for m in np.linspace(s[i], s[i + 1], 4)[1:-1]]; s2 = np.array(sorted(list(s) + mids)); rr = (r0 + (r1 - r0) * s2 / L) * (1 + .018 * np.sin(s2 * 23 + ph)); k = np.ones(len(s2)); nd = np.zeros(len(s2))
    for c in nds: e = s2 - c; bu = q.uniform(1.06, 1.19); pk = q.choice([1., .92, .80, .66]); wx = q.choice([.5, .34, .12]); k = np.where(np.abs(e) < .5 * w, bu, np.where(np.abs(e) < 1.5 * w, 1 + (bu - 1) * q.uniform(.2, .5), k)); nd = np.where(np.abs(e) < .5 * w, pk, np.where((e < 0) & (e > -4.5 * w), wx, np.where(np.abs(e) < 1.6 * w, .3 * pk, nd)))
    P = a + np.outer(s2, d) + np.outer(bow * np.sin(np.pi * s2 / L) + .22 * bow * np.sin(2.7 * np.pi * s2 / L + ph), bv) + np.outer(.25 * bow * np.sin(2 * np.pi * s2 / L + ph * 2), bw); V, F, UV = rod(P, rr * k, seg); V, F, UV, ne = hollow_ends(V, F, UV, seg); buf.add(V, F, mi, UV, q.random(), np.r_[np.repeat(nd, seg), ne])
    for c in nds[:]:
        if q.random() < stub: i = int(np.argmin(np.abs(s2 - c))); a_ = q.uniform(0, 6.28); o = side * math.cos(a_) + up * math.sin(a_); l = q.uniform(.018, .075); p = P[i]; V, F, UV = rod([p + o * rr[i] * .6, p + o * (rr[i] + l * .5) + d * l * .30, p + o * (rr[i] + l) + d * l * .75], [.0048, .0040, .0034], 6); buf.add(V, F, mi, UV, q.random())
    return P

def wrap(buf, c, axis, r, turns=5, th=.0016, seed=0, mi=0, w=.012):
    """绑扎：绳子或铁丝绕几圈"""
    q = rnd(seed); ax = Vector(axis).normalized(); u = ax.orthogonal().normalized(); v = ax.cross(u); n = turns * 10; P = [Vector(c) + ax * (w * (i / n - .5) + q.normal(0, .0008)) + (u * math.cos(i * .6283) + v * math.sin(i * .6283)) * (r + th * .8 + q.normal(0, .0006)) for i in range(n)]
    V, F, UV = rod([tuple(p) for p in P], th, 5); buf.add(V, F, mi, UV, q.random())

# ====================================================================== 材质
def ypbr(*a, **k):
    """跟公共的 pbr 一样，只是贴图用自己缩过的 1K 版（scene/tex/yard/ph1k）"""
    f = mats._find; mats._find = lambda tex, short: p if os.path.exists(p := f'{T}/ph1k/{tex}_{short}.jpg') else f(tex, short)
    try: return pbr(*a, **k)
    finally: mats._find = f
_OWN = {  # 公共材质里 2K 贴图太重的几样，换成 1K 或纯程序的同色版本
 'wood_plank': lambda: ypbr('yard_plank', 'weathered_brown_planks', 1.8, tint=(.72, .67, .61), sat=.85, rough=(.45, .95), bump=.003, var=.18, ao=.3),
 'wood_grey': lambda: ypbr('yard_grey', 'rough_wood', 1.4, tint=(.88, .83, .76), rough=(.55, 1.), bump=.004, var=.2, ao=.3),
 'iron_rust': lambda: ypbr('yard_rust', 'rusty_metal_04', .8, tint=(.75, .62, .55), rough=(.5, 1.), bump=.0015),
 'concrete_out': lambda: ypbr('yard_conc', 'scuffed_cement', 2.2, tint=(1.0, .99, .97), sat=.4, rough=(.7, 1.), bump=.005, coord='World', var=0, spots=.35),
 'wall_out': lambda: ypbr('yard_wallback', 'white_plaster_rough_01', 2.0, tint=(1.5, 1.5, 1.55), sat=.3, rough=(.8, 1.), bump=0, coord='World', var=0),
 'wood_raw': lambda: ypbr('yard_raw', 'raw_plank_wall', 2.6, tint=(.85, .76, .64), rough=(.5, .95), bump=.001, var=.2),
 'soil': lambda: plain('yard_soil', (.085, .060, .040), .95, spots=.6, scale=22., bump=.004, bump_scale=70.)}
def Y(key): return mat('own_' + key, _OWN[key]) if key in _OWN else M(key)
def rnd_attr(t): x = t.n('ShaderNodeAttribute', {'attribute_name': 'rnd'}); return x.outputs['Fac']
def m_tile():
    """小青瓦：青灰，雨水发黑，背阴处青苔，个别泛白"""
    t = NT('yard_tile'); p = t.coord('World'); o = t.coord('Object'); r = t.objrand()
    base = t.ramp(r, (0., (.050, .054, .056)), (.35, (.085, .088, .088)), (.7, (.115, .115, .110)), (.93, (.16, .155, .14)), (1., (.17, .115, .085)))
    n = t.noise(t.map(o, 1., loc=(0, 0, 0)), 22., 7., .65); n2 = t.noise(p, 2.4, 6., .6); col = t.mix(1., base, t.ramp(n, (.25, .45), (.7, 1.25)), 'MULTIPLY'); col = t.mix(t.rng(n2, .48, .66, 0., .55), col, (.032, .034, .030))
    lich = t.noise(p, 55., 4., .6); col = t.mix(t.math('MULTIPLY', t.rng(lich, .60, .70, 0., 1.), t.rng(n2, .3, .55, .55, 0.)), col, (.30, .31, .27)); nz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]
    r3 = t.math('FRACT', t.math('MULTIPLY', r, 57.3)); hv = t.rng(r3, .84, .90, 0., 1.); mn = t.noise(p, 6.5, 6., .7); ms = t.math('MULTIPLY', t.math('MAXIMUM', t.rng(mn, .50, .66, 0., .85), t.math('MULTIPLY', hv, t.rng(t.noise(o, 34., 5., .7), .34, .52, .1, .95))), t.rng(nz, .2, .8, 0., 1.)); col = t.mix(t.math('MULTIPLY', t.rng(r3, .05, .08, 1., 0.), t.rng(n, .35, .6, .75, .15)), col, (.27, .265, .24)); col = t.mix(ms, col, t.mix(t.noise(p, 90., 3.), (.040, .048, .016), (.095, .100, .034)))
    t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .78, .98), Specular_IOR_Level=.3); t.set(Normal=t.bump(t.math('ADD', n, t.math('MULTIPLY', ms, 1.5)), .0025, .8)); return t.mat
def m_wall(name, i):
    """整面墙的合成贴图：颜色 + 高度凹凸，再叠一层细颗粒"""
    t = NT(f'yard_{name}_{i}'); uv = t.coord('UV'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(f'{T}/{name}_{i}_c.jpg'); x.extension = 'EXTEND'; t.l(uv, x.inputs[0]); h = t.t.nodes.new('ShaderNodeTexImage'); h.image = img(f'{T}/{name}_{i}_h.png', True); h.extension = 'EXTEND'; t.l(uv, h.inputs[0])
    p = t.coord('World'); f = t.noise(p, 95., 5., .65); f2 = t.noise(p, 14., 5., .6); col = t.mix(1., x.outputs[0], t.ramp(f, (.25, .84), (.7, 1.08)), 'MULTIPLY')
    b = t.bump(f, .0016, .7); b = t.bump(f2, .004, .5, b); b = t.bump(h.outputs[0], .017, .9, b); t.set(Base_Color=col, Roughness=t.rng(f2, .3, .7, .82, .98), Specular_IOR_Level=.25, Normal=b); return t.mat
def m_mortar(): return ypbr('yard_mortar', 'white_plaster_rough_01', .9, tint=(.95, .98, 1.05), sat=.3, rough=(.8, 1.), bump=.006, coord='World', spots=.35, var=0)
def m_bamboo(name='yard_bamboo', a=(.345, .250, .118), b=(.215, .158, .080), c=(.405, .325, .185), rough=.42, age=1.):
    """用旧的竹子：灰黄、日晒雨淋发灰，节上发黑、节下一圈白粉，长向纤维纹、霉点、水印。age 0 新 1 旧。"""
    t = NT(name); uv = t.coord('UV'); r = rnd_attr(t); nd = t.n('ShaderNodeAttribute', {'attribute_name': 'nd'}).outputs['Fac']; p = t.coord('World'); col = t.mix(r, a, b); n = t.noise(p, 6., 6., .62); col = t.mix(t.rng(n, .40, .66, 0., .75), col, c); u2 = t.map(uv, (30., 2.2, 1.)); fib = t.noise(u2, 1., 5., .65); fine = t.noise(t.map(uv, (110., 5., 1.)), 1., 3., .6); col = t.mix(1., col, t.ramp(fib, (.28, .62), (.68, 1.12)), 'MULTIPLY'); col = t.mix(1., col, t.ramp(fine, (.3, .86), (.7, 1.05)), 'MULTIPLY')
    wax = t.math('MULTIPLY', t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', nd, .5)), .05, .5, .55, 0.), t.rng(n, .35, .6, .3, 1.)); col = t.mix(wax, col, (.50, .48, .40)); col = t.mix(t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', nd, .80)), .03, .16, .85, 0.), col, (.070, .055, .040)); scr = t.noise(t.map(uv, (46., 1.7, 1.)), 1., 2., .5); col = t.mix(t.math('MULTIPLY', t.rng(scr, .655, .70, 0., .7 * age), t.rng(n, .3, .6, .2, 1.)), col, (.075, .058, .042))
    gr = t.noise(p, 2.7, 6., .7); col = t.mix(t.rng(gr, .42, .68, 0., .70 * age), col, (.140, .126, .100)); mo = t.noise(t.map(uv, (9., 26., 1.)), 1., 6., .74); col = t.mix(t.math('MULTIPLY', t.rng(mo, .56, .66, 0., .75 * age), t.rng(gr, .35, .6, .35, 1.)), col, (.050, .046, .038)); sp = t.noise(p, 130., 3., .6); col = t.mix(t.rng(sp, .64, .70, 0., .5 * age), col, (.04, .035, .03))
    t.set(Base_Color=col, Roughness=t.math('ADD', t.rng(gr, .3, .7, rough - .06, rough + .24), t.math('MULTIPLY', wax, .3), True), Specular_IOR_Level=.42); t.set(Normal=t.bump(fine, .0005, .6, t.bump(mo, .0006, .4))); return t.mat
def m_rope(): return M('rope')
def m_cloth(name, path, trans=.42, weave=.0009, wr=None, rough=.92, thick=None, back=None, dirt=.12, sheen=.08, sat=1.18):
    """晾着的布：颜色 + 透光（中间用 Translucent，太阳从背后来就亮），细皱用高度图和噪声做法线。thick: 厚度图（缝边、双层处更厚、更不透）。"""
    t = NT(name); uv = t.coord('UV'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(path); t.l(uv, x.inputs[0]); col = x.outputs[0]; o = t.coord('Object')
    n = t.noise(o, 3.2, 5., .6); col = t.mix(1., col, t.ramp(n, (.3, 1 - dirt), (.7, 1.)), 'MULTIPLY'); g = t.n('ShaderNodeNewGeometry').outputs['Backfacing']
    if back is not None: col = t.mix(g, col, t.mix(back, col, (.62, .58, .52)))
    b = None
    if wr: h = t.t.nodes.new('ShaderNodeTexImage'); h.image = img(wr, True); t.l(uv, h.inputs[0]); b = t.bump(h.outputs[0], .006, .75)
    w = t.noise(o, 1 / weave / 6., 2., .6); b = t.bump(w, .0003, .35, b); t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=.15, Normal=b)
    if sheen: t.set(Sheen_Weight=sheen, Sheen_Roughness=.6)
    f = trans
    if thick: k = t.t.nodes.new('ShaderNodeTexImage'); k.image = img(thick, True); t.l(uv, k.inputs[0]); f = t.math('MULTIPLY', k.outputs[0], trans)
    t.translucent(t.hsv(col, .5, sat, 1.), f, b); return t.mat

# ====================================================================== 围墙
WT = .2; ZT = 2.1
WALLS = {  # 名字: 起点(站院里面对墙的左端), 方向, 长, 朝院内的法线
 'wall_w': ((-6.4, -9.5), (0, 1), 10.4, (1, 0)), 'wall_e': ((6.4, .9), (0, -1), 10.4, (-1, 0)), 'wall_s': ((6.4, -9.5), (-1, 0), 12.8, (0, 1))}
GATE = (-5.6, -4.3, 2.0)     # x0, x1, 高
def wall_uv_len(name): return WALLS[name][2]
def build_wall(name, C):
    (x0, y0), (dx, dy), L, (nx, ny) = WALLS[name]; z = np.load(f'{T}/{name}.npz'); H = float(z['H']); hm = z['hgt'].astype('f4')[::-1]; spans = z['spans']; hh, hw = hm.shape; st = .02; nu = int(round(L / st)); nv = int(round((ZT + .02) / st)); q = rnd(len(name))
    us = np.linspace(0, L, nu + 1); us[0] = -.07; us[-1] = L + .07; vs = np.linspace(-.02, ZT, nv + 1); U, Vv = np.meshgrid(us, vs); hu = np.clip(U / L * hw - .5, 0, hw - 1); hv = np.clip((Vv + .02) / H * hh - .5, 0, hh - 1); hs = hm[hv.round().astype(int), hu.round().astype(int)]
    lo = np.zeros_like(U)
    for i, u in enumerate(us):
        lo[:, i] = [.016 * noise.noise(Vector((u * .7, v * .9, x0 + 3.1))) + .007 * noise.noise(Vector((u * 2.6, v * 2.2, x0 + 9.))) for v in vs] if i % 3 == 0 else np.nan
    idx = np.arange(0, nu + 1, 3);
    for j in range(nv + 1): lo[j] = np.interp(us, us[idx], lo[j, idx])
    off = (hs - .72) * .022 + lo - .02 * np.clip((Vv - 1.2) / .9, 0, 1) * .3; off[-1] = off[-2]
    P = np.stack([x0 + dx * U + nx * off, y0 + dy * U + ny * off, Vv], -1).reshape(-1, 3); fid = lambda j, i: j * (nu + 1) + i
    for si, (a, b) in enumerate(spans):
        i0, i1 = int(round(a * nu)), int(round(b * nu)); i0 = 0 if si == 0 else pi; pi = i1 if si < len(spans) - 1 else nu; i1 = pi
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(nv)); ii, jj = ii.ravel(), jj.ravel(); keep = np.ones(len(ii), bool)
        if name == 'wall_s': xm = x0 - us[ii] - st / 2; keep = ~((xm > GATE[0] - .02) & (xm < GATE[1] + .02) & (vs[jj] < GATE[2] + .02))
        ii, jj = ii[keep], jj[keep]; Q = np.stack([fid(jj, ii), fid(jj, ii + 1), fid(jj + 1, ii + 1), fid(jj + 1, ii)], 1)
        uvv = np.stack([(U.ravel() / L - a) / (b - a), (Vv.ravel() + .02) / H], 1); used, inv = np.unique(Q, return_inverse=True); inv = inv.reshape(Q.shape)
        mesh_obj(f'{name}_{si}', P[used], inv.tolist(), mat(f'{name}{si}', lambda: m_wall(name, si)), C, True, uvv[Q].reshape(-1, 2))
    # 墙身另外几面（外皮、断面）：远看、挡光用
    ox, oy = -nx * WT, -ny * WT; b = Buf()
    def slab(u0, u1, z0, z1):
        a = np.array([x0 + dx * u0 - nx * .03, y0 + dy * u0 - ny * .03]); c = np.array([x0 + dx * u1 - nx * .03, y0 + dy * u1 - ny * .03]); o = np.array([ox + nx * .03, oy + ny * .03]); Vt = [(*a, z0), (*c, z0), (*(c + o), z0), (*(a + o), z0), (*a, z1), (*c, z1), (*(c + o), z1), (*(a + o), z1)]
        b.add(Vt, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    if name == 'wall_s': g0, g1 = x0 - GATE[1], x0 - GATE[0]; slab(-.2, g0, -.05, ZT); slab(g1, L + .2, -.05, ZT); slab(g0 - .1, g1 + .1, GATE[2], ZT)
    else: slab(0, L, -.05, ZT)
    b.obj(name + '_core', Y('wall_out'), C, False)

def tile_mesh(name, w=.172, l=.175, rise=.036, th=.011, seg=8, seed=0, chip=0., c=None):
    """一片小青瓦：弧片，凸面朝上，长向沿 Y，前端在 -Y。微微一头宽一头窄，带缺角。"""
    q = rnd(seed); R_ = (w * w / 4 + rise * rise) / (2 * rise); a0 = math.asin(w / 2 / R_); V = []; F = []; ny = 3
    for s in (0, 1):
        for j in range(ny + 1):
            for i in range(seg + 1):
                a = -a0 + 2 * a0 * i / seg; rr = R_ - (th if s else 0); k = 1 - .05 * j / ny; y = (j / ny - .5) * l
                if chip and j in (0, ny): e = max(0, abs(i / seg - .5) * 2 - (1 - chip)) / chip; y += (1 if j == 0 else -1) * e * l * .28 * (1 if (i > seg / 2) == (q.random() < 2) else 0)
                V.append((rr * math.sin(a) * k + .0012 * q.normal(), y + .0015 * q.normal(), rr * math.cos(a) - (R_ - rise) + .0008 * q.normal() + .003 * math.sin(j * 1.1 + seed)))
    m = (seg + 1) * (ny + 1); g = lambda s, j, i: s * m + j * (seg + 1) + i
    for j in range(ny):
        for i in range(seg): F += [(g(0, j, i), g(0, j, i + 1), g(0, j + 1, i + 1), g(0, j + 1, i)), (g(1, j, i), g(1, j + 1, i), g(1, j + 1, i + 1), g(1, j, i + 1))]
    for i in range(seg): F += [(g(0, 0, i), g(1, 0, i), g(1, 0, i + 1), g(0, 0, i + 1)), (g(0, ny, i), g(0, ny, i + 1), g(1, ny, i + 1), g(1, ny, i))]
    for j in range(ny): F += [(g(0, j, 0), g(0, j + 1, 0), g(1, j + 1, 0), g(1, j, 0)), (g(0, j, seg), g(1, j, seg), g(1, j + 1, seg), g(0, j + 1, seg))]
    ob = mesh_obj(name, V, F, None, c, True); ob.data.set_sharp_from_angle(angle=math.radians(40)); bev = ob.modifiers.new('b', 'BEVEL'); bev.width = .002; bev.segments = 1; bev.limit_method = 'ANGLE'; bev.angle_limit = math.radians(50); return ob

def build_cap(C):
    """墙帽：两皮挑砖 + 两面坡小青瓦（仰瓦、盖瓦）+ 斜立的瓦脊。每片都有错位，缺几片，脊上掉一段用灰补。"""
    q = rnd(77); tm = mat('tile', m_tile); src = []
    for k in range(7):
        o = tile_mesh(f'cap_tile{k}', w=.172 + .006 * (k % 3), l=.172 + .004 * (k % 4), rise=.034 + .003 * (k % 3), seed=k, chip=(0, 0, .5, 0, .35, 0, .7)[k], c=C); o.data.materials.append(tm); o.data.shade_smooth(); src.append(o)
    for k in range(4):                                                        # 断瓦：少半截、缺一大角，断口参差
        o = tile_mesh(f'cap_broken{k}', w=.174, l=.174, rise=.036, seed=70 + k, c=C); o.data.materials.append(tm); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True); a = (.35, 1.0, -.7, 2.3)[k]; ca, sa = math.cos(a), math.sin(a); cut = (.018, .030, .022, .040)[k]
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if (lambda c: -(c.y * ca + c.x * sa) > cut + .014 * noise.noise(Vector((c.x * 46, c.y * 46, k * 3.1))))(f.calc_center_median())], context='FACES'); bm.to_mesh(o.data); bm.free(); o.data.shade_smooth(); src.append(o)
    pts, rots, scl = [], [], []; brk = []; q5 = rnd(177)
    def put(p, X, Y, Z, s=1.): m = Matrix((X, Y, Z)).transposed(); e = m.to_euler('XYZ'); pts.append(tuple(p)); rots.append((e.x, e.y, e.z)); scl.append(s)
    br = Buf(); mo = Buf(); PITCH = .196; SL = math.radians(27)
    for name, ((x0, y0), (dx, dy), L, (nx, ny)) in WALLS.items():
        D = Vector((dx, dy, 0)); Nn = Vector((nx, ny, 0)); mid = Vector((x0, y0, 0)) - Nn * (WT / 2); a, b = (-.2, L + .2) if name == 'wall_s' else (.0, L)
        zz = lambda u: ZT + .012 * noise.noise(Vector((u * .5, x0, 4.))) + .01 * noise.noise(Vector((u * 1.7, x0, 8.)))
        nn = 24; cv = []; cf = []
        for i in range(nn + 1):
            u = a + (b - a) * i / nn; c = mid + D * u; z0 = zz(u)
            for so, zo in ((-1, -.03), (1, -.03), (1, .125), (-1, .125)): cv.append(c + Nn * so * (WT / 2 + .016) + Vector((0, 0, z0 + zo)))
        for i in range(nn):
            for k in range(4): cf.append((i * 4 + k, i * 4 + (k + 1) % 4, i * 4 + 4 + (k + 1) % 4, i * 4 + 4 + k))
        mo.add(cv, cf)
        for lay, (pr, h) in enumerate(((.025, .055), (.06, .055))):      # 挑砖两皮
            u = a
            while u < b:
                l = .235 * q.uniform(.96, 1.03); hw = WT / 2 + pr + q.normal(0, .004); z0 = zz(u) + lay * .06 + q.normal(0, .002); c = mid + D * (u + l / 2) + Vector((0, 0, z0 + h / 2)); r = q.normal(0, .012); X = D * math.cos(r) + Nn * math.sin(r); Y = Nn * math.cos(r) - D * math.sin(r); V = []
                for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)): V.append(c + X * (sx * (l / 2 - .003)) + Y * (sy * hw) + Vector((0, 0, sz * h / 2 + q.normal(0, .0012))))
                f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
                if Nn.dot(X.cross(Vector((0, 0, 1)))) != 0 and X.cross(Y).z < 0: f = [t[::-1] for t in f]
                br.add(V, f, 0, None, q.random()); u += l + .008
        n = int((b - a) / PITCH); zr = ZT + .12
        for sgn in (1, -1):                                                # 两面坡
            S = Nn * sgn; down = (S * math.cos(SL) - Vector((0, 0, 1)) * math.sin(SL)); up = (S * math.sin(SL) + Vector((0, 0, 1)) * math.cos(SL))
            for i in range(n + 1):
                for kind in (0, 1):                                       # 0 仰瓦 1 盖瓦
                    u = a + (i + (.5 if kind else 0.)) * PITCH + q.normal(0, .005)
                    if u > b: continue
                    for row in range(3 if kind == 0 else 3):
                        miss = q.random()
                        if (kind == 1 and miss < .02 and row == 0) or (sgn < 0 and row == 0 and miss < .03): continue
                        s = .245 - row * .078 + q.normal(0, .005) + (.0 if kind else .012); yaw = q.normal(0, .035) + (q.normal(0, .12) if q.random() < .05 else 0); tilt = .10 + q.normal(0, .02); ev = q5.random(); s += q5.uniform(.018, .055) if ev < .055 else 0; yaw += q5.normal(0, .17) if ev < .085 else 0
                        if row < 2 and .10 < ev < .145: brk.append(len(pts))
                        if kind == 1 and row == 0 and .145 < ev < .165: continue      # 沿坡向下的位置；每片尾巴压在上一片下，前端翘
                        base = mid + D * u + Vector((0, 0, zr + (zz(u) - ZT) + .105)) + down * s; dn = (down * math.cos(tilt) - up * -math.sin(tilt) * 0 - up * 0).normalized(); dn = (down * math.cos(yaw) + D * math.sin(yaw)).normalized(); Zu = up if kind else -up; Y = -dn; Y = (Y - Zu * Y.dot(Zu)).normalized(); X = Y.cross(Zu)
                        lift = (.030 if kind else .012) + row * .010 + (0 if kind else .0); put(base + up * (lift + q.normal(0, .002)), X, Y, Zu, q.uniform(.97, 1.03))
        # 脊：灰泥座 + 斜立瓦
        k = int((b - a) / .12); P = [mid + D * (a + (b - a) * t / k) + Vector((0, 0, zr + (zz(a + (b - a) * t / k) - ZT) + .085)) + Nn * q.normal(0, .004) for t in range(k + 1)]; V, F, UV = rod([tuple(p) for p in P], [.062 * q.uniform(.9, 1.1) for _ in P], 10, True, lambda t: 1.25 if abs(math.cos(t)) > .7 else .85); mo.add(V, F, 0, UV)
        u = a + .02; gaps = [(q.uniform(a + 1, b - 1.), q.uniform(.15, .55)) for _ in range(int(L / 4))]; lean0 = .42 if q.random() < .5 else -.42
        while u < b:
            if any(g < u < g + w for g, w in gaps): u += .03; continue
            lean = lean0 + q.normal(0, .06) + (q.normal(0, .3) if q.random() < .03 else 0); Y = (Vector((0, 0, 1)) * math.cos(lean) + D * math.sin(lean)).normalized(); Zu = (D * math.cos(lean) - Vector((0, 0, 1)) * math.sin(lean)).normalized(); X = Y.cross(Zu); r = q.normal(0, .05); X2 = X * math.cos(r) + Zu * math.sin(r); Z2 = X2.cross(Y)
            put(mid + D * u + Vector((0, 0, zr + (zz(u) - ZT) + .165 + q.normal(0, .007))) + Nn * q.normal(0, .006), X2, Y, Z2, q.uniform(.80, .9)); u += .021 * q.uniform(.8, 1.35)
    br.obj('cap_bricks', mat('capbrick', lambda: ypbr('yard_capbrick', 'white_plaster_rough_01', 1.1, tint=(.62, .66, .70), sat=.25, rough=(.8, 1.), bump=.006, coord='World', spots=.5, var=0)), C, True, 30); mo.obj('cap_mortar', mat('mortar', m_mortar), C)
    ob = scatter('cap_tiles', src, pts, C, rots, scl, 5); pk = rnd(5).integers(0, 7, len(pts)).astype('i4'); pk[np.array(brk, int)] = 7 + rnd(8).integers(0, 4, len(brk)); ob.data.attributes['pick'].data.foreach_set('value', pk); return len(pts)

def build_gate(C):
    """院门：两扇铁皮门的背面（角铁框、横档、插销），红漆褪成粉红，锈。"""
    q = rnd(9); x0, x1, h = GATE; y = -9.56; red = mat('gate_red', lambda: ypbr('yard_gate', 'rusty_painted_metal', 1.5, tint=(1.05, .92, .86), sat=.78, rough=(.35, .9), bump=.002, uv=False, spots=.3, var=.06, grime=(0., .55, (.42, .30, .22), .9)))
    rust = Y('iron_rust'); b = Buf()
    for i, (a, c, s) in enumerate(((x0 + .012, (x0 + x1) / 2 - .006, 1), ((x0 + x1) / 2 + .006, x1 - .012, -1))):
        w = c - a; ang = math.radians((1.6, -1.1)[i]); e = empty(f'gate_{i}', (a if s > 0 else c, y, .045), (0, 0, ang * s), C)
        ob = grid(f'gate_sheet{i}', w, h - .08, 14, 28, red, C, lambda u, v: (s * u * w, .004 * math.sin(u * 7 + v * 5 + i) + .006 * noise.noise(Vector((u * 3 + i, v * 5, 1.))), v * (h - .08))); parent(ob, e); solidify(ob, .0016)
        for (px, pz, sx, sz) in ((.018, (h - .08) / 2, .036, h - .08), (w - .018, (h - .08) / 2, .036, h - .08), (w / 2, .018, w, .036), (w / 2, h - .1, w, .036), (w / 2, .95, w, .034), (w / 2, 1.38, w, .03)):
            o = box('gate_bar', (sx, .030, sz), (s * px, .022, pz), mat=red, c=C, bev=.002, seg=1); parent(o, e)
    for z in (.95,):
        o = tube('gate_bolt', [((x0 + x1) / 2 - .22, y + .062, z + .06), ((x0 + x1) / 2 + .2, y + .060, z + .058)], .008, rust, C); [box('gate_bolt_seat', (.03, .03, .035), ((x0 + x1) / 2 + d, y + .05, z + .058), mat=rust, c=C, bev=.002) for d in (-.17, -.05, .09)]
    for d in (-.09, .1):
        V, F, UV = rod([((x0 + x1) / 2 + d + .035 * math.cos(t), y + .052 + .006 * math.sin(t), 1.16 + .035 * math.sin(t)) for t in np.linspace(0, 6.283, 22)], .004, 6, False); b.add(V, F, 0, UV)
    xm = (x0 + x1) / 2; box('gate_strip', (.038, .005, h - .12), (xm + .006, y + .016, .05 + (h - .08) / 2), (0, 0, .01), red, C, bev=.001, seg=1)
    for i in range(9): a_ = i / 8; V, F, UV = rod([(xm - .085 + .18 * a_ + .009 * math.cos(t), y + .060 + (.008 * math.sin(t) if i % 2 else 0), 1.13 - .07 * math.sin(math.pi * a_) + (0 if i % 2 else .009 * math.sin(t))) for t in np.linspace(0, 6.283, 9)], .0022, 5, False); b.add(V, F, 0, UV)
    box('padlock', (.044, .018, .036), (xm + .012, y + .066, 1.035), (0, .1, .1), mat('lock', lambda: plain('yard_lock', (.30, .22, .10), .4, .85, spots=.4)), C, bev=.005)
    b.obj('gate_rings', rust, C)
    lint = box('gate_lintel', (x1 - x0 + .5, .205, .12), ((x0 + x1) / 2, -9.6, h + .05), mat=Y('concrete_out'), c=C, bev=.008, cuts=3, wobble=.006)
    for x in (x0 + .002, x1 - .002): box('gate_jamb', (.05, .19, h), (x + (-.03 if x < -5 else .03), -9.6, h / 2), mat=Y('concrete_out'), c=C, bev=.01, cuts=4, wobble=.008)
    box('gate_sill', (x1 - x0 + .1, .3, .05), ((x0 + x1) / 2, -9.58, .012), mat=Y('concrete_out'), c=C, bev=.012, cuts=3, wobble=.008)

# ====================================================================== 晾衣竿和布
A = Vector((-4.9, -3.3, 1.75)); B = Vector((-1.9, -3.7, 1.75)); AXV = (B - A).normalized(); PLEN = (B - A).length; NRV = Vector((-AXV.y, AXV.x, 0)); SAG = .028
if NRV.y < 0: NRV = -NRV
def pole_pt(s): t = s / PLEN; return A + AXV * s - Vector((0, 0, 4 * SAG * t * (1 - t)))
def build_line(C):
    bm = mat('bamboo', m_bamboo); b = Buf(); q = rnd(4)
    s = np.linspace(-.42, PLEN + .36, 40); P = [tuple(pole_pt(x)) for x in s]; rr = np.interp(s, [s[0], 2.96, s[-1]], [.0126, .0174, .0205]); nd = np.cumsum([-.33] + [.36 * (1 - .10 * k_ + .004 * k_ * k_) * q.uniform(.78, 1.24) for k_ in range(18)]); nd = nd[nd < PLEN + .33]; s2 = np.sort(np.r_[s, nd - .011, nd - .003, nd + .004, nd + .012]); P = [tuple(pole_pt(x)) for x in s2]; nb_ = np.where((nd > 1.4) & (nd < 3.), 1.04 + .06 * rnd(6).random(len(nd)), 1.05 + .10 * rnd(6).random(len(nd))); r2 = np.interp(s2, s, rr) * np.where(np.min(np.abs(s2[:, None] - nd[None]), 1) < .006, nb_[np.argmin(np.abs(s2[:, None] - nd[None]), 1)], 1.); nd_ = np.where(np.min(np.abs(s2[:, None] - nd[None]), 1) < .006, 1., np.where(np.min(np.where(s2[:, None] < nd[None], nd[None] - s2[:, None], 9.), 1) < .05, .5, 0.)); V, F, UV = rod(P, r2, 14); V, F, UV, ne = hollow_ends(V, F, UV, 14); b.add(V, F, 0, UV, .55, np.r_[np.repeat(nd_, 14), ne])
    # 枝杈茬只留在没搭布的几段，免得从布里戳出来
    for k in [i for i, x in enumerate(nd) if x < -.02 or 1.17 < x < 1.42 or x > 3.0][:6]: c = pole_pt(float(nd[k])); a_ = q.uniform(-2.6, .4); o = NRV * math.cos(a_) + Vector((0, 0, math.sin(a_))); l = q.uniform(.018, .06); V, F, UV = rod([tuple(c + o * .014), tuple(c + o * (.022 + l * .5) + AXV * l * .35), tuple(c + o * (.022 + l) + AXV * l * .8)], [.0055, .0045, .0038], 7); b.add(V, F, 0, UV, .5)
    ro = Buf()
    for k, (sp, sd) in enumerate(((0., 11), (PLEN, 23))):                       # 两副三脚竹叉
        c = pole_pt(sp); top = c + Vector((0, 0, -.045))
        legs = ((NRV * .42 + AXV * (-.10 if k == 0 else .10), .21), (-NRV * .44 + AXV * (-.06 if k == 0 else .04), .19), (AXV * (-.52 if k == 0 else .50) + NRV * .05, .13))
        for j, (foot, over) in enumerate(legs):
            f = Vector((c.x + foot.x, c.y + foot.y, -.01)); d = (top - f).normalized(); side = AXV * (.020 if j == 0 else -.020 if j == 1 else 0) ; e = top + d * over + side; bamboo(b, f + side, e, .0265 - .004 * j + .0015 * k, .0135 - .001 * j, .25, 12, .024 + .010 * j, sd + j, 0, None, .55)
        wrap(ro, top + Vector((0, 0, -.012)), (0, 0, 1), .042, 7, .0028, sd + 5, 0, .05)
    b.obj('line_bamboo', bm, C); ro.obj('line_rope', mat('oldrope', lambda: plain('yard_oldrope', (.185, .140, .085), .95, spots=.5, scale=30., bump=.001, bump_scale=220., dust=.2)), C)

def cloth_obj(name, C, m, sm=1., lean=1.):
    """读布料求解结果：平均形状做基准，模态做形状键，系数逐帧打关键帧（只由帧号决定）"""
    z = np.load(f'{T}/cloth_{name}.npz'); V = z['mean'].astype('f4'); V = z['rest'] + (V - z['rest']) * lean if 'rest' in z else V; F = z['faces']; uv = z['uv']; me = bpy.data.meshes.new('cloth_' + name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f4').ravel()); nl = F.size; k = F.shape[1]; me.loops.add(nl); me.loops.foreach_set('vertex_index', F.astype('i4').ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, nl, k, 'i4')); me.update(calc_edges=True)
    l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', (z['luv'].reshape(-1, 2) if 'luv' in z else uv[F.ravel()]).astype('f4').ravel()); me.materials.append(m); me.shade_smooth(); ob = bpy.data.objects.new('cloth_' + name, me); link(ob, C); ob.shape_key_add(name='Basis'); co = z['coef']; nf = len(co)
    for j, D in enumerate(z['modes'].astype('f4')):
        kb = ob.shape_key_add(name=f'm{j}'); kb.data.foreach_set('co', (V + D).astype('f4').ravel()); kb.slider_min = -2; kb.slider_max = 2
    f0 = int(z['f0']) if 'f0' in z else 1; ad = me.shape_keys.animation_data_create(); ac = bpy.data.actions.new('wind_' + name); ad.action = ac; fcs = action_fcurves(ac, me.shape_keys, ad)
    for j in range(co.shape[1]):
        fc = fcs.new(data_path=f'key_blocks["m{j}"].value'); n = nf; fc.keyframe_points.add(n); xy = np.zeros((n, 2), 'f4'); xy[:, 0] = np.arange(f0, f0 + n); xy[:, 1] = co[:, j] * sm; fc.keyframe_points.foreach_set('co', xy.ravel()); fc.keyframe_points.foreach_set('interpolation', np.ones(n, 'i4')); fc.update()
        if nf < 1350: m_ = fc.modifiers.new('CYCLES'); m_.mode_before = m_.mode_after = 'MIRROR'
    return ob
def action_fcurves(ac, idb, ad):
    """Blender 4.4 以后动作分层分槽"""
    if hasattr(ac, 'layers'):
        slot = ac.slots.new(id_type='KEY', name='k'); lay = ac.layers.new('l'); st = lay.strips.new(type='KEYFRAME'); cb = st.channelbag(slot, ensure=True); ad.action_slot = slot; return cb.fcurves
    return ac.fcurves

WINDK = {'sheet': (.75, .9), 'shirt': (.9, .9), 'vest': (.9, .9), 'towel': (.9, .9)}      # 摆幅、平均歪斜各打几折（1=求解器原样）
def cloth_mat(name, trans, **kw):
    e = lambda x: f'{T}/{name}_{x}' if os.path.exists(f'{T}/{name}_{x}') else None
    return mat('c_' + name, lambda: m_cloth('yard_' + name, e('c.jpg'), trans, wr=e('w.png'), thick=e('t.png'), **kw) if e('c.jpg') else cloth('yard_' + name + '0', (.5, .5, .5), trans=trans))
def build_cloths(C):
    for nm, tr, kw in (('sheet', .22, dict(back=.25, sat=1.08)), ('shirt', .20, dict(back=.15, weave=.0011, dirt=.15, sat=.95)), ('vest', .34, dict(back=.05, dirt=.08, sat=.9)), ('towel', .30, dict(back=.2, weave=.0022, sheen=.3))):
        if os.path.exists(f'{T}/cloth_{nm}.npz'): cloth_obj(nm, C, cloth_mat(nm, tr, **kw), *WINDK[nm])
    # 铁丝衣架（包绿塑料皮），跟 laundry.hanger_axes(-50, -5) 对应
    q = rnd(17); s0 = 1.235; top = pole_pt(s0) - Vector((0, 0, .078)); ca, sa = math.cos(math.radians(-50)), math.sin(math.radians(-50)); tl = math.radians(-5); e1 = (AXV * ca + NRV * sa) * math.cos(tl) - Vector((0, 0, math.sin(tl))); e2 = NRV * ca - AXV * sa; H = lambda x, y, o=0.: tuple(top + e1 * x + Vector((0, 0, y)) + e2 * o); wire = mat('hanger', lambda: plain('yard_hanger', (.045, .17, .15), .4, spots=.3)); b = Buf(); R = .0265
    P = [H(0, .006), H(.002, .030), H(.004, .044)] + [tuple(pole_pt(s0) + NRV * (R * math.cos(a)) + Vector((0, 0, R * math.sin(a)))) for a in np.linspace(-1.35, 3.5, 13)]; V, F, UV = rod(P, .0021, 7); b.add(V, F, 0, UV, .5); V, F, UV = rod([H(0, .008), H(-.075, -.006), H(-.205, -.053), H(-.214, -.062), H(-.205, -.068), H(0, -.074), H(.205, -.068), H(.214, -.062), H(.205, -.053), H(.075, -.006), H(0, .008)], .0021, 7); b.add(V, F, 0, UV, .5); wrap(b, H(.002, .018), (0, 0, 1), .0030, 4, .0016, 3, 0, .018); b.obj('hanger', wire, C)
    # 大号塑料晾衣夹：两片夹口从上面跨过竹竿，把布和竿子一起咬住，把手朝上叉开
    z = np.load(f'{T}/cloth_sheet.npz') if os.path.exists(f'{T}/cloth_sheet.npz') else None
    def clip(sp, m, tilt, seed):
        c = pole_pt(sp); t = Buf(); R0 = .0285; Z = Vector((0, 0, 1)); up = (Z * math.cos(tilt) + NRV * math.sin(tilt)); out = AXV.cross(up); out = out if out.dot(NRV) > 0 else -out; w = .0085
        for sg in (-1, 1):                                                     # 一片：从竿子下侧沿弧面绕上来，过了交点再斜着伸出去当把手
            A_ = [math.radians(x) for x in (-52, -35, -15, 5, 25, 45, 62)]; P = [c + out * sg * R0 * math.cos(a) + up * R0 * math.sin(a) for a in A_]; P += [c + up * (R0 + .012) + out * sg * .002, c + up * (R0 + .030) - out * sg * .012, c + up * (R0 + .052) - out * sg * .021]; V = []; F = []; n = len(P); th = [.0022] * (n - 4) + [.0030] * 4
            for k, p in enumerate(P):
                d = (P[min(n - 1, k + 1)] - P[max(0, k - 1)]).normalized(); nn = d.cross(AXV).normalized(); ww = w * (1. if k < n - 3 else 1.12)
                for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)): V.append(tuple(p + AXV * a * ww + nn * b_ * th[k]))
            for k in range(n - 1):
                for u in range(4): F.append((k * 4 + u, k * 4 + (u + 1) % 4, k * 4 + 4 + (u + 1) % 4, k * 4 + 4 + u))
            F += [(3, 2, 1, 0), tuple((n - 1) * 4 + u for u in range(4))]; t.add(V, F, 0, None, .5)
        k = c + up * (R0 + .012); V, F, UV = rod([tuple(k + AXV * ((i / 40 - .5) * .019) + (up * math.cos(i * .95) + out * math.sin(i * .95)) * .0052) for i in range(41)], .0010, 4); t.add(V, F, 1, UV); o = t.obj('clip', [m, Y('iron_rust')], C, True, 40); bv = o.modifiers.new('b', 'BEVEL'); bv.width = .0009; bv.segments = 1; return o
    cm = [mat('clip_b', lambda: m_oldplastic('yard_clipb', (.075, .165, .270), (.20, .28, .35))), mat('clip_p', lambda: m_oldplastic('yard_clipp', (.42, .130, .150), (.52, .30, .30))), mat('clip_g', lambda: m_oldplastic('yard_clipg', (.090, .230, .150), (.24, .34, .28)))]
    if z is not None and 'sv' in z:
        for i, (u, tl) in enumerate(((.040, .10), (.43, -.14), (.958, .22))): clip(float(np.interp(u, np.linspace(0, 1, len(z['sv'])), z['sv'])), cm[i], tl, 30 + i)
    clip(-.20, cm[1], -.18, 40)

def m_attr_wood(name, fresh, old, bark=False, end=False, rough=.85):
    """木头：rnd 顶点属性决定新旧。end=True 画年轮和径向裂（UV 是离髓心的米数×10）；bark=True 树皮。"""
    t = NT(name); r = rnd_attr(t); p = t.coord('World'); uv = t.coord('UV'); n = t.noise(p, 9., 6., .65); col = t.mix(t.ramp(r, (.1, 0.), (.9, 1.)), fresh, old)
    if end:
        s = t.sep(uv); rad = t.n('ShaderNodeVectorMath', {'operation': 'LENGTH'}, Vector=uv).outputs['Value']; r2 = t.math('FRACT', t.math('MULTIPLY', r, 97.13)); r3 = t.math('FRACT', t.math('MULTIPLY', r, 311.7)); off = t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', r, 61.), Y=t.math('MULTIPLY', r2, 37.)).outputs[0]; uvr = t.n('ShaderNodeVectorMath', {'operation': 'ADD'}, Vector=uv).outputs[0]; t.l(off, uvr.node.inputs[1])
        # 年轮：疏密、深浅每根不同，早材宽晚材窄
        w = t.math('ADD', t.math('MULTIPLY', rad, t.rng(r3, 0, 1, 42., 118.)), t.math('MULTIPLY', t.noise(uvr, 5., 4.), 7.)); saww = t.math('FRACT', t.math('MULTIPLY', w, .159)); ring = t.rng(t.math('POWER', saww, 2.2), 0., 1., 1.06, .62); ang = t.math('ARCTAN2', s[1], s[0])
        # 裂：三成细密放射、三成只有一道大裂、其余没有；锯痕：平行的细道，方向各异
        ck = t.noise(t.n('ShaderNodeCombineXYZ', X=t.math('MULTIPLY', ang, 3.2), Y=t.math('MULTIPLY', r, 40.), Z=t.math('MULTIPLY', rad, .9)).outputs[0], 2.4, 4., .55); fine = t.math('MULTIPLY', t.math('MULTIPLY', t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', ck, .5)), .004, .018, .9, 0.), t.rng(rad, .05, .22, 0., 1.)), t.rng(r2, .28, .32, 1., 0.)); a0 = t.math('SUBTRACT', t.math('MULTIPLY', r3, 1.6), .8); wob = t.math('MULTIPLY', t.math('SUBTRACT', t.noise(uvr, 9., 3.), .5), .35); big = t.math('MULTIPLY', t.math('MULTIPLY', t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', t.math('ADD', ang, wob), a0)), .012, .055, 1., 0.), t.rng(rad, .02, .10, 0., 1.)), t.math('MULTIPLY', t.rng(r2, .28, .32, 0., 1.), t.rng(r2, .60, .64, 1., 0.))); crack = t.math('MAXIMUM', fine, big)
        th = t.math('MULTIPLY', r3, 3.14159); sl = t.math('ADD', t.math('MULTIPLY', s[0], t.math('COSINE', th)), t.math('MULTIPLY', s[1], t.math('SINE', th))); saw = t.math('ADD', t.math('MULTIPLY', t.math('SINE', t.math('ADD', t.math('MULTIPLY', sl, 210.), t.math('MULTIPLY', t.noise(uvr, 3.), 9.))), .5), .5); sk = t.rng(r2, .45, .75, .10, .55); col = t.mix(t.math('MULTIPLY', t.rng(r3, .72, .80, 0., .6), t.rng(r, .25, .5, .4, 1.)), col, (.36, .190, .105)); col = t.mix(t.rng(r2, .90, .94, 0., .75), col, (.060, .056, .048))
        col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=ring, Green=ring, Blue=ring).outputs[0], 'MULTIPLY'); sv = t.math('SUBTRACT', 1.04, t.math('MULTIPLY', t.math('MULTIPLY', saw, sk), .75)); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=sv, Green=sv, Blue=sv).outputs[0], 'MULTIPLY'); col = t.mix(crack, col, (.035, .026, .02)); h = t.math('SUBTRACT', t.math('MULTIPLY', saw, t.math('MULTIPLY', sk, .5)), crack)
    else: fib = t.noise(t.map(p, (4., 60., 60.) if not bark else (14., 34., 34.)), 1., 6., .68); col = t.mix(1., col, t.ramp(fib, (.28, .45 if not bark else .30), (.7, 1.15)), 'MULTIPLY'); h = fib
    col = t.mix(t.rng(n, .45, .72, 0., .6), col, t.mix(1., col, (.45, .42, .38), 'MULTIPLY'))
    if bark: lich = t.noise(p, 26., 5., .7); col = t.mix(t.rng(lich, .60, .72, 0., .5), col, (.20, .21, .17))
    t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, rough - .08, min(1., rough + .1)), Specular_IOR_Level=.25); t.set(Normal=t.bump(h, .006 if bark else .0025, .85)); return t.mat
def woodmats(): return [mat('bark', lambda: m_attr_wood('yard_bark', (.070, .062, .053), (.140, .108, .078), bark=True)), mat('split', lambda: m_attr_wood('yard_split', (.165, .148, .122), (.385, .265, .150))), mat('endg', lambda: m_attr_wood('yard_end', (.185, .165, .135), (.50, .355, .205), end=True))]

def log_piece(buf, cy, cz, r, kind, x0, L, q, ax=0):
    """一根柴：劈开的（髓心在尖上，外弧带皮）、整根小枝、旧木条。端面朝 -X。"""
    ph = q.uniform(0, 6.283); fresh = float(np.clip(q.choice([q.normal(.12, .08), q.normal(.45, .12), q.normal(.86, .10)], p=(.30, .40, .30)), 0, 1))
    if kind == 1: n = 10; a = np.arange(n) / n * 6.283; P = np.stack([np.cos(a), np.sin(a)], 1) * (r * (1 + .07 * q.normal(size=n)))[:, None]; org = np.zeros(2); sm = [0] * n
    elif kind == 0:
        R_ = r * q.uniform(1.45, 1.9); al = q.uniform(.42, .85); na = 6; a = np.linspace(-al, al, na); org = np.array([-r * .92, 0]); arc = org + np.stack([np.cos(a), np.sin(a)], 1) * (R_ * (1 + .035 * q.normal(size=na)))[:, None]; m1 = org * .5 + arc[-1] * .5 + q.normal(0, r * .06, 2); m0 = org * .5 + arc[0] * .5 + q.normal(0, r * .06, 2); tip = org + (r * q.uniform(0, .35), 0); P = np.concatenate([[tip], [m0], arc, [m1]]); sm = [1, 1] + [0] * (na - 1) + [1, 1]; n = len(P); s = np.abs(P).max() / r; P = P / max(1., s * .98); org = org / max(1., s * .98)
    else: w, h = r * q.uniform(.9, 1.3), r * q.uniform(.4, .8); P = np.array([(-w, -h), (0, -h * 1.02), (w, -h), (w, h), (0, h * 1.03), (-w, h)]); org = np.array([0, -r * 3.]); sm = [1] * 6; n = 6
    if ph: c, s = math.cos(ph), math.sin(ph); Rm = np.array([[c, -s], [s, c]]); P = P @ Rm.T; org = org @ Rm.T
    ns = 4; V = []; F = []; UV = []; mi = []; tl = q.normal(0, .38 if (kind == 1 and q.random() < .45) else .10, 2); bend = q.normal(0, .010, 2); tap = q.uniform(.92, 1.05); tw = q.normal(0, .12)
    for j in range(ns + 1):
        t = j / ns; c, s = math.cos(tw * t), math.sin(tw * t); Q = (P @ np.array([[c, s], [-s, c]])) * (1 + (tap - 1) * t) + bend * math.sin(math.pi * t) + q.normal(0, r * .018, P.shape); sk = (P @ tl) if j in (0, ns) else 0; V.append(np.stack([np.full(n, x0 + L * t) + sk, cy + Q[:, 0] + (t - .5) * q.normal(0, .004), cz + Q[:, 1]], 1))
    V = np.concatenate(V)
    for j in range(ns):
        for k in range(n): k2 = (k + 1) % n; F.append((j * n + k, (j + 1) * n + k, (j + 1) * n + k2, j * n + k2)); UV += [(0, 0)] * 4; mi.append(sm[k])
    e = [((p - org) * 10).tolist() for p in P]; ce = P.mean(0); bt = q.uniform(.0035, .0075); sc = np.array([1 - min(.30, (bt if (sm[k] == 0 or sm[k - 1] == 0) else .0012) / (np.linalg.norm(P[k] - ce) + 1e-6)) for k in range(n)]); Pi = ce + (P - ce) * sc[:, None]; V0 = V[:n]; Vi = V0 + np.stack([np.full(n, -.0008) + (V0[:, 0].mean() - V0[:, 0]) * .1, *(V0[:, 1:].mean(0)[:, None] * (1 - sc) + V0[:, 1:].T * sc - V0[:, 1:].T)], 1); k0 = len(V); V = np.concatenate([V, Vi]); ei = [((p - org) * 10).tolist() for p in Pi]
    for k in range(n): k2 = (k + 1) % n; F.append((k, k2, k0 + k2, k0 + k)); UV += [e[k], e[k2], ei[k2], ei[k]]; mi.append(0 if sm[k] == 0 else 2)       # 端面外沿：有皮的那一边露一圈树皮
    F.append(tuple(k0 + k for k in range(n))); UV += ei; mi.append(2); F.append(tuple(ns * n + k for k in range(n - 1, -1, -1))); UV += e[::-1]; mi.append(2)
    if ax: V = np.stack([V[:, 1], V[:, 0], V[:, 2]], 1); F = [f[::-1] for f in F]; UVn = []; i = 0
    if ax:
        for f in F: UVn += UV[i:i + len(f)][::-1]; i += len(f)
        UV = UVn
    o = buf.n; buf.V.append(V); buf.F += [tuple(i + o for i in f) for f in F]; buf.mi += mi; buf.uv.append(np.array(UV, 'f4')); buf.r.append(np.full(len(V), fresh, 'f4')); buf.n += len(V)
    if kind == 0 and not ax and q.random() < .55:                              # 劈口上翘着的木刺
        for _ in range(int(q.integers(1, 5))):
            i = int(q.integers(0, n)); p, p2 = V[i], V[(i + 1) % n]; t = q.random(); b0 = p * (1 - t) + p2 * t; l = q.uniform(.010, .042); w = q.uniform(.0015, .0045); d = np.array([-1., q.normal(0, .25), q.normal(0, .25)]); e = b0 + d * l; sd = (p2 - p) / (np.linalg.norm(p2 - p) + 1e-9) * w; buf.add([b0 - sd + [.012, 0, 0], b0 + sd + [.012, 0, 0], b0 + [.012, 0, .002], e], [(0, 1, 3), (1, 2, 3), (2, 0, 3)], 1, None, fresh)

def log_at(buf, c, yaw, pitch, r, kind, L, q):
    """任意朝向的一根柴"""
    t = Buf(); log_piece(t, 0, 0, r, kind, -L / 2, L, q); R_ = np.array(Euler((q.uniform(0, 6.28), 0, 0)).to_matrix()); M_ = np.array(Euler((0, pitch, yaw)).to_matrix()) @ R_; o = buf.n
    for V in t.V: V = V @ M_.T; V[:, 2] -= V[:, 2].min() if c[2] <= 0 else 0; buf.V.append(V + np.array(c)); 
    buf.F += [tuple(i + o for i in f) for f in t.F]; buf.mi += t.mi; buf.uv += t.uv; buf.r += t.r; buf.n += t.n
def twig(buf, p, d, L, r, q, depth=0, mi=0):
    """一根弯弯扭扭的细枝，带一两个小杈"""
    d = Vector(d).normalized(); n = 6; P = [Vector(p)]; dd = d.copy()
    for i in range(n): dd = (dd + Vector(q.normal(0, .10, 3))).normalized(); P.append(P[-1] + dd * (L / n))
    V, F, UV = rod([tuple(x) for x in P], np.linspace(r, r * .45, n + 1), 5); buf.add(V, F, mi, UV, q.random())
    if depth < 2:
        for _ in range(q.integers(0, 3)): i = q.integers(2, n); s = (dd + Vector(q.normal(0, .55, 3))).normalized(); twig(buf, P[i], s, L * q.uniform(.25, .45), r * .55, q, depth + 1, mi)

def brick(name, loc, rot, C, seed=0, red=False):
    m = mat('brick_r', lambda: ypbr('yard_brick_r', 'rough_plaster_brick_02', .6, tint=(.86, .60, .48), sat=.62, rough=(.8, 1.), bump=.003, var=.18, spots=.35)) if red else mat('brick_g', lambda: ypbr('yard_brick_g', 'rough_plaster_brick_02', .6, tint=(.52, .60, .66), sat=.15, rough=(.8, 1.), bump=.003, var=.18, spots=.35))
    return box(name, (.235, .112, .052), loc, rot, m, C, bev=.006, seg=2, cuts=3, wobble=.006, seed=seed)

def corrug(name, L, D, C, m, pitch=.0635, amp=.0085, seed=0, breaks=()):
    """石棉瓦：波沿 L 方向排，槽沿 D 方向走；breaks=[(u,v,r)] 打掉几块角。"""
    q = rnd(seed); nu = int(L / pitch * 10); nv = 14; U, V_ = np.meshgrid(np.linspace(0, L, nu + 1), np.linspace(0, D, nv + 1)); Z = amp * np.cos(U / pitch * 2 * np.pi) + .012 * np.sin(U * 1.3 + seed) * (V_ / D - .5); P = np.stack([U - L / 2, V_ - D / 2, Z], -1); E = P.copy(); wob = .006 * np.sin(U * 37 + seed) + .004 * np.sin(U * 91.); E[0, :, 1] += wob[0]; E[-1, :, 1] += wob[-1] * 1.4; keep = np.ones((nv, nu), bool); uc, vc = (U[:-1, :-1] + U[1:, 1:]) / 2, (V_[:-1, :-1] + V_[1:, 1:]) / 2
    for bu, bv, br in breaks: keep &= np.hypot((uc - bu), (vc - bv) * 1.2) + .02 * np.sin(uc * 70) + .015 * np.sin(vc * 90) > br
    jj, ii = np.where(keep); f = np.stack([jj * (nu + 1) + ii, jj * (nu + 1) + ii + 1, (jj + 1) * (nu + 1) + ii + 1, (jj + 1) * (nu + 1) + ii], 1); used, inv = np.unique(f, return_inverse=True); ob = mesh_obj(name, E.reshape(-1, 3)[used], inv.reshape(f.shape).tolist(), m, C, True); solidify(ob, .0065); return ob
def m_asbestos():
    t = NT('yard_asbestos'); p = t.coord('Object'); w = t.coord('World'); n = t.noise(p, 5., 7., .65); n2 = t.noise(p, 38., 5., .7); st = t.noise(t.map(p, (16., 1.6, 1.)), 1., 5., .6); col = t.ramp(n, (.28, (.10, .10, .095)), (.5, (.20, .20, .19)), (.75, (.30, .30, .285))); col = t.mix(t.rng(st, .5, .7, 0., .65), col, (.052, .054, .048)); z = t.sep(p)[2]; col = t.mix(t.math('MULTIPLY', t.rng(z, -.008, .002, .8, 0.), t.rng(n, .3, .6, .4, 1.)), col, (.045, .046, .038)); col = t.mix(t.rng(n2, .62, .72, 0., .7), col, (.33, .335, .30)); ms = t.noise(p, 7., 6., .72); col = t.mix(t.rng(ms, .56, .68, 0., .8), col, (.055, .066, .024))
    t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.2); t.set(Normal=t.bump(n2, .0016, .8)); return t.mat

def build_wood(C):
    q = rnd(51); z = np.load(f'{T}/stack_wood.npz'); b = Buf(); Y0 = -4.12
    for (y, h, r), k in zip(z['c'], z['k']):
        L = q.uniform(.40, .52); hid = y > .98 and h > .42; x0 = (5.835 + abs(q.normal(0, .02))) if hid else 5.80 + q.normal(0, .042) + .040 * math.sin(float(y) * 5.1 + float(h) * 4) - (q.uniform(.03, .15) if q.random() < .15 and not hid else 0) + (q.uniform(.03, .09) if q.random() < .20 else 0); log_piece(b, Y0 + float(y), float(h) + .06, float(r) * (1.20 if k == 0 else 1.12), int(k), x0, L, q)
    for y, h, r, k in z['b']: log_piece(b, Y0 + float(y), float(h) + .06, float(r) * 1.12, int(k), 5.955 + q.normal(0, .030), .34, q)      # 后面一层，缝里看得见
    for i in range(16):                                                        # 顶上横七竖八几根、前面掉下来的几根
        if i < 9: log_piece(b, 6.02 + q.uniform(-.12, .12), 1.10 + q.uniform(0, .05), q.uniform(.02, .038), int(q.integers(0, 2)), Y0 + .2 + q.uniform(0, 1.7), q.uniform(.35, .6), q, 1)
        else: log_piece(b, 5.55 + q.uniform(-.18, .08), .03, q.uniform(.022, .034), int(q.integers(0, 2)), Y0 + .1 + (i - 9) * .33 + q.uniform(-.1, .1), q.uniform(.28, .42), q, 1)
    for x, y, zz, yaw, pit, r, k, L in ((5.40, -2.02, 0, .5, 0, .046, 0, .44), (5.27, -2.46, 0, 1.9, 0, .034, 1, .50), (5.50, -2.74, 0, .15, 0, .052, 0, .42), (5.20, -3.52, 0, 2.5, 0, .040, 0, .40), (5.46, -3.86, 0, 1.25, 0, .030, 1, .47), (5.33, -1.72, 0, -.45, 0, .036, 1, .38), (5.12, -2.78, 0, .9, 0, .026, 1, .33), (5.56, -3.34, .20, .15, -.78, .042, 0, .46), (5.60, -2.18, .19, -.2, -.86, .030, 1, .48), (5.44, -3.05, 0, 2.9, 0, .058, 0, .41)): log_at(b, (x, y, zz), yaw, pit, r, k, L, q)      # 滚下来的、斜靠着的
    for (y, h, r) in z['f']: log_piece(b, Y0 + float(y), float(h) + .06, float(r), 1, 5.80 + (q.normal(0, .06) if not (y > .98 and h > .42) else .05), q.uniform(.3, .45), q)
    for s in (0., 2.55): bamboo(b, (5.86, Y0 + s + (-.03 if s == 0 else .03), -.02), (5.90 + q.normal(0, .02), Y0 + s + q.normal(0, .02), 1.32), .021, .017, .28, 9, .006, int(s * 10) + 3, 3)
    for y in (Y0 + .5, Y0 + 1.9): log_piece(b, y, .035, .035, 1, 5.75, .62, q)                                    # 垫木
    b.obj('woodpile', woodmats() + [mat('bamboo', m_bamboo)], C, True, 40)
    tw = Buf()                                                                 # 柴捆：细枝扎成捆立在柴堆头上
    for (cx, cy, lean, n, R_) in ((5.98, -4.36, .16, 62, .15), (6.12, -1.36, .10, 46, .13)):
        for i in range(n): a, d = q.uniform(0, 6.283), R_ * math.sqrt(q.random()); L = q.uniform(1.05, 1.55); p = Vector((cx + d * math.cos(a) * .8, cy + d * math.sin(a), .0)); twig(tw, p, (lean + q.normal(0, .05), q.normal(0, .07) + d * math.sin(a) * .5, 1.), L, q.uniform(.004, .0095), q, 1 if q.random() < .5 else 0)
        for h, rr in ((.38, R_ * .98), (.86, R_ * 1.05)): wrap(tw, (cx + lean * h, cy, h), (lean, 0, 1), rr, 2, .004, int(h * 100), 1, .02)
    for i in range(70): twig(tw, (5.62 + q.normal(0, .14), Y0 + q.uniform(-.3, 2.7), .012), (q.normal(0, 1), q.normal(0, 1), .03), q.uniform(.10, .34), q.uniform(.0015, .004), q, 1)      # 地上碎枝
    tw.obj('brushwood', [woodmats()[0], M('rope')], C)
    am = mat('asb', m_asbestos); o = corrug('asb1', 1.62, .74, C, am, seed=1, breaks=((1.62, 0., .16), (.0, .74, .07))); place(o, (6.0, Y0 + .88, 1.215), (math.radians(2.0), math.radians(-5.5), math.radians(91.5))); o = corrug('asb2', 1.28, .70, C, am, seed=2, breaks=((0., 0., .11),)); place(o, (6.03, Y0 + 2.02, 1.185), (math.radians(-2.6), math.radians(-4.), math.radians(88.)))
    for i, (x, y, zz, r, red) in enumerate(((5.86, Y0 + .32, 1.262, .4, 0), (6.05, Y0 + 1.05, 1.274, 1.7, 1), (5.9, Y0 + 1.50, 1.255, -.2, 0), (6.1, Y0 + 2.32, 1.236, 1.2, 0), (6.08, Y0 + 2.30, 1.290, 1.45, 1))): brick('wood_brick', (x, y, zz), (.03, .09, r), C, i, bool(red))

def build_tarp(C):
    """彩条布：红白蓝条，晒得发白、边上抽丝"""
    if not os.path.exists(f'{T}/cloth_tarp.npz'): return
    z = np.load(f'{T}/cloth_tarp.npz'); uv = z['uv']; F = z['faces']; nu = int(round((np.unique(uv[:, 0].round(5))).size)); nv = len(uv) // nu; P = z['mean'].reshape(nv, nu, 3).astype(float); cu = np.linspace(0, 1, nu); q = rnd(19)
    cut = 1.0 - .10 * cu - .06 * np.sin(cu * 5.) - .035 * np.abs(np.sin(cu * 23.)) - .03 * np.sin(cu * 61 + 1) ** 2 - .10 * np.exp(-((cu - .62) / .012) ** 2) - .06 * np.exp(-((cu - .23) / .02) ** 2) + q.normal(0, .004, nu); vs = np.linspace(0, 1, nv); W2 = np.zeros_like(P); U2 = np.zeros((nv, nu, 2))
    for k in range(nu):                                                        # 下边是撕出来的：每一列按 cut 收短，边缘顺滑不成锯齿
        for a in range(3): W2[:, k, a] = np.interp(vs * min(1, cut[k]), vs, P[:, k, a])
        U2[:, k] = np.stack([np.full(nv, cu[k]), vs * cut[k]], 1)
    ob = mesh_obj('tarp', W2.reshape(-1, 3), F.tolist(), None, C, True, U2.reshape(-1, 2)[F].reshape(-1, 2))
    def m():
        t = NT('yard_tarp'); s = t.sep(t.coord('UV')); p = t.coord('World'); w = t.math('FRACT', t.math('MULTIPLY', s[0], 7.6)); n = t.noise(p, 5., 6., .65); col = t.ramp(w, (0., (.115, .155, .235)), (.30, (.115, .155, .235)), (.305, (.42, .415, .38)), (.52, (.42, .415, .38)), (.525, (.29, .115, .10)), (.70, (.29, .115, .10)), (.705, (.42, .415, .38)), (1., (.42, .415, .38))); col = t.mix(t.rng(n, .3, .7, .20, .60), col, (.33, .315, .28)); col = t.mix(t.rng(t.noise(p, 11., 6., .7), .46, .68, 0., .75), col, (.13, .115, .09)); wv = t.math('MULTIPLY', t.n('ShaderNodeTexWave', {'bands_direction': 'X'}, Vector=t.coord('UV'), Scale=110.).outputs[1], t.n('ShaderNodeTexWave', {'bands_direction': 'Y'}, Vector=t.coord('UV'), Scale=60.).outputs[1]); t.set(Base_Color=col, Roughness=.48, Specular_IOR_Level=.45, Normal=t.bump(wv, .0006, .5, t.bump(t.noise(p, 40., 5., .6), .004, .5))); t.translucent(col, .22); return t.mat
    ob.data.materials.append(mat('tarp', m))
def slat(buf, a, b, w, t, nrm, q, mi=0, bow=.0):
    """一根劈开的竹片，a 到 b，宽 w 厚 t，nrm 是正面朝向"""
    a, b = Vector(a), Vector(b); d = (b - a).normalized(); nn = Vector(nrm); nn = (nn - d * nn.dot(d)).normalized(); s = d.cross(nn); n = 4; V = []; F = []; UV = []
    for i in range(n + 1):
        t_ = i / n; c = a.lerp(b, t_) + nn * bow * math.sin(math.pi * t_)
        for u, h in ((-.5, 0), (-.28, .5), (.28, .5), (.5, 0), (.3, -.5), (-.3, -.5)): V.append(c + s * (u * w) + nn * (h * t))
    for i in range(n):
        for k in range(6): k2 = (k + 1) % 6; F.append((i * 6 + k, i * 6 + k2, (i + 1) * 6 + k2, (i + 1) * 6 + k)); UV += [(k / 6, i * .2), (k2 / 6, i * .2), (k2 / 6, i * .2 + .2), (k / 6, i * .2 + .2)]
    F += [(5, 4, 3, 2, 1, 0), tuple(n * 6 + k for k in range(6))]; UV += [(0, 0)] * 12; buf.add([tuple(v) for v in V], F, mi, UV, q.random())

def build_coop(C):
    """竹木鸡笼：四根旧方木、竹片竖条、旧木板顶盖着油毛毡，顶上压个旧轮胎和砖；地上一只豁口碗、稻草。"""
    q = rnd(61); X0, X1, Y0, Y1 = 5.72, 6.30, -5.60, -4.70; wg = Y('wood_grey'); b = Buf(); bm = mat('bamboo', m_bamboo)
    for x in (X0, X1):
        for y in (Y0, Y1): brick('coop_foot', (x + .02 * q.normal(), y + .02 * q.normal(), .026), (0, 0, q.normal(0, .2)), C, int(q.integers(0, 99)), q.random() < .5); warp(box('coop_post', (.042, .040, .70 if x == X0 else .78), (x, y, .055 + (.35 if x == X0 else .39)), (q.normal(0, .012), q.normal(0, .012), q.normal(0, .1)), wg, C, bev=.004, cuts=4), .006, 3., int(q.integers(0, 99)))
    for z in (.09, .40, .73):
        for x in (X0, X1): warp(box('coop_rail', (.030, Y1 - Y0 + .06, .038), (x, (Y0 + Y1) / 2, z + (.05 if x == X1 and z > .7 else 0) + q.normal(0, .004)), (q.normal(0, .01), 0, q.normal(0, .008)), wg, C, bev=.003, cuts=6), .006, 3., int(q.integers(0, 99)))
        for y in (Y0, Y1): box('coop_rail2', (X1 - X0, .030, .036), ((X0 + X1) / 2, y, z + q.normal(0, .004)), (0, -.05 if z > .7 else 0, q.normal(0, .01)), wg, C, bev=.003)
    box('coop_floor', (X1 - X0 + .04, Y1 - Y0 + .04, .018), ((X0 + X1) / 2, (Y0 + Y1) / 2, .115), mat=Y('wood_plank'), c=C, bev=.003, cuts=3, wobble=.006)
    y = Y0 + .045
    while y < Y1 - .03:
        if not (-5.28 < y < -4.98): slat(b, (X0 - .020, y + q.normal(0, .004), .075 + q.uniform(-.01, .02)), (X0 - .020, y + q.normal(0, .007), .745 + q.uniform(-.02, .02)), .021 * q.uniform(.8, 1.2), .005, (-1, 0, 0), q, bow=q.normal(0, .004))
        y += .050 * q.uniform(.85, 1.25)
    for yy, nx in ((Y0, -1), (Y1, 1)):
        x = X0 + .05
        while x < X1 - .03: slat(b, (x, yy + nx * .018, .08), (x + q.normal(0, .006), yy + nx * .018, .77), .021 * q.uniform(.8, 1.2), .005, (0, nx, 0), q, bow=q.normal(0, .004)); x += .052 * q.uniform(.85, 1.25)
    for zz in (.09, .27, .45, .66): slat(b, (X0 - .034, -5.29, zz), (X0 - .034 - .10 * 0, -4.97, zz + q.normal(0, .006)), .020, .006, (-1, 0, 0), q)             # 小门
    for i in range(6): yy = -5.27 + i * .056; slat(b, (X0 - .028, yy, .085), (X0 - .028, yy + q.normal(0, .004), .68), .018, .005, (-1, 0, 0), q)
    b.obj('coop_slats', bm, C)
    wrap_ = Buf(); [wrap(wrap_, (X0 - .02, yy, zz), (0, .3, 1), .020, 3, .0012, int(zz * 90), 0, .01) for yy, zz in ((-5.29, .2), (-5.29, .58), (-4.97, .42))]; wrap_.obj('coop_wire', Y('iron_rust'), C)
    for i, (dx, w) in enumerate(((-.22, .20), (-.01, .19), (.19, .17))): warp(box('coop_roofb', (w, Y1 - Y0 + .22 + q.uniform(-.05, .05), .016), ((X0 + X1) / 2 + dx, (Y0 + Y1) / 2 + q.normal(0, .02), .793 + (dx + .2) * .105), (q.normal(0, .004), -.105, q.normal(0, .015)), Y('wood_plank'), C, bev=.003, cuts=5), .003, 2., i)
    fm = mat('felt', lambda: plain('yard_felt', (.040, .038, .036), .82, spots=.5, scale=6., bump=.0012, bump_scale=170., dust=.55)); nz = lambda u, v: noise.noise(Vector((u * 3.1, v * 4., 2.)))
    f = grid('coop_felt', 1, 1, 30, 46, fm, C, lambda u, v: ((u - .5) * .74 - (.03 * abs(nz(u, v * 9.)) if u < .05 else 0), (v - .5) * 1.10 + .02 * nz(u * 6, v), .012 * nz(u * 1.3, v * 1.2) + .006 * nz(u * 4, v * 4.5) - (max(0., .10 - u) * 1.9 if u < .10 else 0) * (1 + .4 * nz(9, v * 5.)) + .006)); solidify(f, .003); place(f, ((X0 + X1) / 2 - .01, (Y0 + Y1) / 2, .832), (0, -.105, .02))
    ty = import_model('old_tyre', c=C); th = math.radians(57); ty.matrix_world = Matrix.Translation((5.47, -4.66, .255)) @ Euler((.10, 0, -.45)).to_matrix().to_4x4() @ Euler((0, -th, 0)).to_matrix().to_4x4() @ Matrix.Scale(.58 / .6, 4)      # 半躺着，靠在笼脚上
    brick('coop_brick', (5.86, -4.80, .845), (0, -.1, .5), C, 7, True)
    st = Buf()                                                                 # 稻草：笼里和笼前
    for i in range(330): x, y = (q.uniform(X0 + .03, X1), q.uniform(Y0 + .03, Y1)) if i < 150 else (5.48 + q.normal(0, .15), -5.13 + q.normal(0, .33)); a = q.uniform(0, 6.283); L = q.uniform(.06, .24); zz = .130 + q.uniform(0, .03) if i < 150 else .006 + q.uniform(0, .012); V, F, UV = rod([(x, y, zz), (x + L * .5 * math.cos(a), y + L * .5 * math.sin(a), zz + q.uniform(-.002, .012)), (x + L * math.cos(a + q.normal(0, .25)), y + L * math.sin(a + q.normal(0, .25)), zz)], .0014, 4, False); st.add(V, F, 0, UV, q.random())
    st.obj('coop_straw', mat('straw', lambda: m_bamboo('yard_straw', (.42, .33, .17), (.26, .20, .11), (.48, .41, .24), .7)), C)
    bw = lathe('coop_bowl', [(.0, .006), (.045, .004), (.050, .012), (.085, .040), (.098, .062), (.095, .063), (.080, .040), (.045, .016), (.0, .014)], 40, M('porcelain'), C, loc=(5.44, -4.95, 0), rot=(.05, .03, 0)); 

def handle(buf, a, b, r0, r1, seed, mi=0, bow=.02):
    """锄头把：不直的杂木棍，手磨得发亮"""
    q = rnd(seed); a, b = Vector(a), Vector(b); n = 9; d = b - a; s = d.normalized().orthogonal().normalized(); t2 = d.normalized().cross(s); ph = q.uniform(0, 6.28); P = [a + d * (i / n) + (s * math.cos(ph) + t2 * math.sin(ph)) * bow * math.sin(math.pi * i / n) + (s * q.normal(0, .002) + t2 * q.normal(0, .002)) for i in range(n + 1)]; V, F, UV = rod([tuple(p) for p in P], np.linspace(r0, r1, n + 1) * (1 + .05 * q.normal(size=n + 1)), 9); buf.add(V, F, mi, UV, q.random()); return P

def plate(name, pts, th, C, m, M4, curve=0., sub=5):
    """铁片：二维轮廓挤出厚度，绕纵轴弯一点（锄头、铁锹）"""
    bm = bmesh.new(); vs = [bm.verts.new((x, y, 0)) for x, y in pts]; bm.faces.new(vs); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2); bmesh.ops.triangulate(bm, faces=bm.faces[:]); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2)
    for v in bm.verts: v.co.z = curve * v.co.x ** 2 * 10 + .002 * noise.noise(v.co * 14)
    ob = from_bm(name, bm, m, C, True); solidify(ob, th); bv = ob.modifiers.new('b', 'BEVEL'); bv.width = th * .3; bv.segments = 1; ob.matrix_world = M4; return ob

def build_tools(C):
    """靠墙的农具：锄头两把、四齿耙、铁锹、扁担、竹梯、一捆长竹竿；倚在墙上角度各不相同。"""
    q = rnd(71); b = Buf(); wm = mat('handle', lambda: m_bamboo('yard_handle', (.30, .205, .115), (.20, .145, .09), (.36, .27, .17), .42)); bm = mat('bamboo', m_bamboo); steel = mat('toolsteel', lambda: ypbr('yard_toolsteel', 'rusty_metal_04', .5, tint=(.92, .74, .62), sat=.80, rough=(.42, .95), bump=.0012, var=.1, spots=.3))
    WX = 6.385
    def lean(y0, y1, foot, top, r0, r1, sd, mi=0, bow=.02): return handle(b, (WX - foot, y0, -.035 if y0 < -5 else 0.), (WX - .02 - r1, y1, top), r0, r1, sd, mi, bow)
    # 锄头一：头在下
    P = lean(-4.66, -4.50, .46, 1.34, .0165, .0145, 1); Mx = Matrix.Translation((WX - .465, -4.66, .045)) @ Euler((0, math.radians(18), math.radians(4))).to_matrix().to_4x4(); plate('hoe1', [(-.075, -.06), (.075, -.06), (.088, .15), (.0, .165), (-.088, .15)], .0045, C, steel, Mx @ Euler((math.radians(84), 0, math.radians(90))).to_matrix().to_4x4() @ Matrix.Translation((0, .03, 0)), .12)
    V, F, UV = rod([(WX - .478, -4.66, .05), (WX - .43, -4.65, .13)], .026, 10); b.add(V, F, 2, UV, .5)
    # 四齿耙：头在上，靠着墙
    P = lean(-4.52, -4.80, .56, 1.47, .016, .0150, 2, 0, .03); t = P[-1]
    for k in range(4): o = (k - 1.5) * .052; V, F, UV = rod([(t.x - .005, t.y + o * .35, t.z - .02), (t.x - .06, t.y + o, t.z + .02), (t.x - .14, t.y + o * 1.08, t.z - .01), (t.x - .235, t.y + o * 1.12, t.z - .085)], [.008, .008, .007, .003], 6); b.add(V, F, 2, UV, .5)
    V, F, UV = rod([(t.x + .01, t.y, t.z - .05), (t.x - .012, t.y, t.z + .035)], .024, 10); b.add(V, F, 2, UV, .5)
    # 铁锹：头在下，锹面朝外
    P = lean(-6.70, -6.62, .33, 1.27, .0175, .0165, 3, 0, .008); Mx = Matrix.Translation((WX - .335, -6.70, -.035)) @ Euler((0, math.radians(14.5), 0)).to_matrix().to_4x4() @ Matrix.Translation((-.012, 0, .15)) @ Euler((math.radians(90), 0, math.radians(90))).to_matrix().to_4x4(); plate('spade', [(-.108, .13), (-.112, -.04), (-.085, -.115), (0, -.155), (.085, -.115), (.112, -.04), (.108, .13), (.035, .145), (-.035, .145)], .0025, C, steel, Mx, -.09)
    V, F, UV = rod([(WX - .290, -6.688, .27), (WX - .240, -6.675, .47)], [.024, .021], 10); b.add(V, F, 2, UV, .5)
    # 扁担
    a, e = Vector((WX - .30, -6.58, -.035)), Vector((WX - .02, -6.80, 1.70)); n = 12; V = []; F = []; UV = []; d = (e - a).normalized(); s = Vector((0, 1, 0)); s = (s - d * s.dot(d)).normalized(); u = d.cross(s)
    for i in range(n + 1):
        t = i / n; c = a.lerp(e, t) + u * .035 * math.sin(math.pi * t); w = .033 * (.55 + .45 * math.sin(math.pi * min(1, max(0, t * .92 + .04))) ** .6); h = .0075
        for x, y in ((-w, -h * .4), (-w * .7, h), (w * .7, h), (w, -h * .4), (w * .6, -h), (-w * .6, -h)): V.append(tuple(c + s * x + u * y))
    for i in range(n):
        for k in range(6): k2 = (k + 1) % 6; F.append((i * 6 + k, i * 6 + k2, (i + 1) * 6 + k2, (i + 1) * 6 + k)); UV += [(k / 6, i * .14), (k2 / 6, i * .14), (k2 / 6, i * .14 + .14), (k / 6, i * .14 + .14)]
    F += [(5, 4, 3, 2, 1, 0), tuple(n * 6 + k for k in range(6))]; UV += [(0, 0)] * 12; b.add(V, F, 1, UV, .2)
    # 竹梯：斜搭在柴垛前面，一只脚着地，头搁在石棉瓦边上
    F0, T0 = Vector((5.03, -1.70, .02)), Vector((5.60, -3.70, 1.33)); u = (T0 - F0).normalized(); nn = Vector((-1, 0, 0)); nn = (nn - u * nn.dot(u)).normalized(); w = u.cross(nn); w = w if w.z > 0 else -w; LL = (T0 - F0).length; r = Buf(); W0, W1 = .385, .335
    for i in range(2): bamboo(b, tuple(F0 + w * (W0 * i)), tuple(T0 + w * (W1 * i)), .026, .020, .26, 11, .010, 40 + i, 1)
    for k in range(8):
        t = (.17 + k * .288) / LL; c = F0.lerp(T0, t); ww = W0 + (W1 - W0) * t; bamboo(b, tuple(c - w * .05 + u * q.normal(0, .006)), tuple(c + w * (ww + .05) + u * q.normal(0, .006)), .0140, .0125, .22, 8, .003, 60 + k, 1)
        for i in range(2): wrap(r, tuple(c + w * ww * i), tuple(u), .029, 4, .0016, k * 7 + i, 0, .03)
    r.obj('ladder_tie', Y('iron_rust'), C)
    # 墙角一捆长竹竿（晾衣、搭豇豆架剩的），高过墙头
    for i in range(17): t_ = q.random(); bamboo(b, (5.98 + q.normal(0, .06), -.74 + q.normal(0, .06), 0), (6.30 + q.normal(0, .025), -1.10 + .62 * t_ + q.normal(0, .05), q.choice([q.uniform(1.7, 2.3), q.uniform(2.4, 3.5)])), q.uniform(.009, .021), q.uniform(.0055, .010), .30, 8, q.uniform(.015, .07), 200 + i, 1, None, .25)
    b.obj('tools', [wm, bm, steel], C)

def build_eastjunk(C):
    """旧瓦、旧砖、蛇皮袋、破缸"""
    q = rnd(81); tm = mat('tile', m_tile); src = []
    for k in range(4): o = tile_mesh(f'junk_tile{k}', seed=40 + k, chip=(0, .5, 0, .6)[k], c=C); o.data.materials.append(tm); src.append(o)
    pts, rots, scl = [], [], []
    for row, (y0, n, x, z) in enumerate(((-9.36, 30, 6.22, .085), (-9.32, 24, 6.20, .255), (-9.34, 22, 6.02, .085))):      # 一片挨一片侧立
        y = y0
        for i in range(n): m = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))) @ rotm(0, 0, 0); ln = .20 + q.normal(0, .05); R_ = Euler((ln, q.normal(0, .03), q.normal(0, .04))).to_matrix() @ Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))); e = R_.to_euler('XYZ'); pts.append((x + q.normal(0, .008), y, z + q.normal(0, .003))); rots.append((e.x, e.y, e.z)); scl.append(q.uniform(.97, 1.03)); y += .0195 * q.uniform(.85, 1.3)
    scatter('junk_tiles', src, pts, C, rots, scl, 3)
    for i, (x, y, z, r) in enumerate(((5.98, -8.62, .026, .2), (5.96, -8.58, .079, 1.5), (5.22, -8.52, .026, 2.2), (5.02, -7.72, .022, .7), (5.18, -9.12, .024, 1.1))): brick('junk_brick', (x, y, z), (q.normal(0, .02), q.normal(0, .02), r), C, 20 + i, i % 2 == 0)
    # 蛇皮袋
    bm_ = mat('bag', m_bag); 
    for i, (x, y, rz) in enumerate(((5.44, -7.50, 1.35), (6.00, -8.05, 1.85), (5.52, -8.08, 1.05))):
        if not os.path.exists(f'{T}/cloth_sack{i}.npz'): continue
        z = np.load(f'{T}/cloth_sack{i}.npz'); o = mesh_obj(f'sack{i}', z['mean'], z['faces'].tolist(), bm_, C, True, z['luv'].reshape(-1, 2)); place(o, (x, y, 0), (0, 0, rz)); b = Buf(); wrap(b, tuple(float(v) for v in z['neck']), (.1, .1, 1), float(z['neckr']) + .004, 4, .0032, 90 + i, 0, .018); r = b.obj(f'sack{i}_tie', M('plastic_red') if i == 1 else M('rope'), C); parent(r, o)
    # 破缸：豁了口，靠墙扣着一半
    prof = [(.0, .0), (.17, .0), (.18, .01), (.235, .14), (.285, .32), (.300, .44), (.292, .53), (.300, .545), (.312, .555), (.310, .572), (.290, .575), (.278, .56), (.272, .44), (.262, .32), (.215, .14), (.165, .03), (.0, .025)]; o = lathe('broken_jar', prof, 64, mat('glaze', m_glaze), C, loc=(5.60, -8.98, 0), rot=(.0, .0, 1.0), wobble=.02, seed=4); bm = bmesh.new(); bm.from_mesh(o.data); dl = [f for f in bm.faces if (lambda c: c.z > .30 + .20 * abs(math.atan2(c.y, c.x) - 2.2) + .05 * math.sin(math.atan2(c.y, c.x) * 11))(f.calc_center_median()) and abs(math.atan2(f.calc_center_median().y, f.calc_center_median().x) - 2.2) < 1.15]; bmesh.ops.delete(bm, geom=dl, context='FACES'); bm.to_mesh(o.data); bm.free()

def cone_hat(C, loc, rot):
    """旧斗笠：竹篾编的尖顶，一圈圈箍、放射的竹骨，边上破了一块"""
    n, m = 48, 14; V = []; F = []; UV = []; q = rnd(5); H = .165; zf = lambda t: H * (1 - t) ** 1.15; wm = mat('hatm', lambda: m_bamboo('yard_hat', (.33, .265, .155), (.23, .185, .115), (.42, .36, .24), .6))
    for j in range(m + 1):
        t = j / m
        for i in range(n): a = 6.2832 * i / n; r = .290 * t * (1 - (.05 * max(0, math.cos(a - 2.1)) ** 8 if j == m else 0)); V.append((r * math.cos(a) * (1 + .02 * math.sin(3 * a)), r * math.sin(a), zf(t) + .005 * math.sin(2 * a + 1) * t + (.0018 if (i + j) % 2 else -.0018)))
    for j in range(m):
        for i in range(n): i2 = (i + 1) % n; F.append((j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i)); UV += [(i / n, j * .03), ((i + 1) / n, j * .03), ((i + 1) / n, j * .03 + .03), (i / n, j * .03 + .03)]
    o = mesh_obj('hat', V, F, wm, C, False, UV); solidify(o, .003); b = Buf()
    for t, r in ((1., .0055), (.985, .004), (.80, .0032), (.60, .0030), (.40, .0030), (.21, .0030)): v, f = torus_mesh((0, 0, 0), .290 * t, r, 56, 6); b.add([(x, z, y + zf(t) + .003) for x, y, z in v], [k[::-1] for k in f], 0, None, q.random())
    for k in range(16): a = 6.2832 * k / 16 + .05; P = [(.290 * t * math.cos(a), .290 * t * math.sin(a), zf(t) + .0025) for t in np.linspace(.04, 1., 8)]; v, f, u = rod(P, .0020, 5); b.add(v, f, 0, u, q.random())
    r = b.obj('hat_ribs', wm, C); parent(r, o); place(o, loc, rot); return o
def scoop(C, M4, w=.50, d=.44, h=.105):
    """簸箕：后面圆、三面起边、前口敞着，口沿一道粗竹圈"""
    nu, nv = 46, 40; q = rnd(6); wm = mat('weave', lambda: m_bamboo('yard_weave'))
    def f(u, v):
        X, Y = u * 2 - 1, v * 2 - 1; x, y = X, Y                                 # Y=-1 后背，Y=1 前口
        if Y < 0: x = X * math.sqrt(1 - Y * Y / 2); y = Y * math.sqrt(1 - X * X / 2)
        e = max(abs(X), -Y); k = ss_(e, .66, 1.) ** 1.2 * (1 - .92 * ss_(Y, .05, 1.)); return (x * w / 2 * (1 - .05 * (1 - v)), y * d / 2, h * k + .0014 * (1 if (int(u * nu) + 2 * int(v * nv)) % 4 < 2 else -1) + .006 * math.sin(X * 3) * math.sin(Y * 2))
    o = grid('scoop', 1, 1, nu, nv, wm, C, f, False); solidify(o, .003); b = Buf(); P = [f(0, v) for v in np.linspace(1, 0, 22)] + [f(u, 0) for u in np.linspace(0, 1, 26)[1:]] + [f(1, v) for v in np.linspace(0, 1, 22)[1:]]
    for r, dz in ((.0085, .0), (.0055, -.014)): v_, f_, u_ = rod([(x * 1.01, y * 1.01, z + dz) for x, y, z in P], r, 7); b.add(v_, f_, 0, u_, q.random())
    for i in range(2, len(P) - 2, 2): p = Vector(P[i]); t = (Vector(P[i + 1]) - Vector(P[i - 1])); wrap(b, tuple(p + Vector((0, 0, -.006))), tuple(t), .0105, 2, .0018, i, 0, .008)
    r = b.obj('scoop_rim', wm, C); parent(r, o); o.matrix_world = M4; return o
def build_wallhang(C):
    """挂在东墙钉子上的：斗笠、簸箕、一只红塑料袋；靠墙一卷晒谷的竹簟；柴堆前的劈柴墩和斧头"""
    q = rnd(151); nail = Buf()
    hz = Vector((-.80, -.56, .20)).normalized(); hx = Vector((0, 0, 1)).cross(hz).normalized(); hy = hz.cross(hx); o = cone_hat(C, (0, 0, 0), (0, 0, 0)); o.matrix_world = Matrix.Translation((5.985, -.93, 1.17)) @ Matrix((hx, hy, hz)).transposed().to_4x4(); scoop(C, Matrix.Translation((6.03, -7.30, .885)) @ Euler((.05, -.16, 1.9)).to_matrix().to_4x4())
    for y, z in ((-5.36, 1.72), (-7.02, 1.56), (-3.2, 1.78)): V, F, UV = rod([(6.41, y, z - .006), (6.335, y, z + .004)], .0028, 6); nail.add(V, F, 0, UV)
    nail.obj('nails', Y('iron_rust'), C)
    if os.path.exists(f'{T}/netbag.npz'):                                     # 红尼龙网兜，里头几个柿子；网眼透出后面的墙
        z = np.load(f'{T}/netbag.npz'); e = empty('netbag', (6.300, -7.02, 1.56), (0, 0, math.radians(20)), C); nb = Buf(); q4 = rnd(3); S = z['s'].astype(float)
        for ln in S: V, F, UV = rod(ln, .00105 * q4.uniform(.85, 1.2), 4, False); nb.add(V, F, 0, UV, q4.random())
        for k in range(0, len(S), 2):                                          # 收口以上拧成一股，挂到钉子上
            p0 = S[k][0]; a = q4.uniform(0, 6.28); P = soft([p0, (p0[0] * .5 + .003 * math.cos(a), p0[1] * .5 + .003 * math.sin(a), -.078), (.0035 * math.cos(a + 1.5), .0035 * math.sin(a + 1.5), -.045), (.004 * math.cos(a + 3), .004 * math.sin(a + 3), -.012), (.002, 0, .004)], 4); V, F, UV = rod(P, .0011, 4, False); nb.add(V, F, 0, UV, q4.random())
        wrap(nb, (0, 0, -.098), (0, 0, 1), .0075, 3, .0016, 5, 0, .010); [nb.add(*(lambda R_: (R_[0], R_[1], 0, R_[2]))(rod(soft([(.004 * g, 0, -.095), (.018 * g, .004, -.112), (.024 * g, .006, -.150)], 4), .0013, 4)), .5) for g in (-1, 1)]
        def mn(): t = NT('yard_net'); n = t.noise(t.coord('World'), 60., 4.); t.set(Base_Color=t.mix(t.rng(n, .3, .7, 0., 1.), (.40, .040, .032), (.50, .11, .085)), Roughness=.42, Specular_IOR_Level=.45); return t.mat
        o = nb.obj('netbag_m', mat('net', mn), C); parent(o, e); pm = mat('netfruit', m_kaki); cx = mat('kakileaf', lambda: plain('yard_kakileaf', (.10, .085, .040), .8, spots=.5, scale=60.))
        for k, (x, y, zz, r) in enumerate(z['balls']):
            f = lathe('fruit', [(r * 1.0 * math.sin(a) * (1 + .03 * math.cos(2 * a)), -r * .84 * math.cos(a) - (.10 * r * math.exp(-((math.pi - a) / .35) ** 2))) for a in np.linspace(0, math.pi, 18)], 28, pm, C, loc=(float(x), float(y), float(zz)), rot=(k * 1.1, k * .8 + .3, 0), wobble=.03, seed=k); parent(f, e); c4 = grid('kaki_calyx', 1, 1, 8, 8, cx, C, lambda u, v: (lambda X, Y: (X * r * .62, Y * r * .62, r * .80 - .10 * r - .06 * r * (X * X + Y * Y) + .0012))((u * 2 - 1) * (1 - .55 * abs(v * 2 - 1) ** 1.5), (v * 2 - 1) * (1 - .55 * abs(u * 2 - 1) ** 1.5))); solidify(c4, .0012); parent(c4, f)
    # 竹簟卷
    n = 120; V = []; F = []; UV = []; H = 1.72; q2 = rnd(8)
    for i in range(n + 1):
        a = i / n * 6.2832 * 3.6; r = .070 + .0145 * a / 6.2832 + .004 * math.sin(a * 1.7)
        for j in range(9): t = j / 8; V.append((r * math.cos(a) * (1 + .03 * math.sin(t * 5)), r * math.sin(a), t * H + .006 * math.sin(a * 3) * (j in (0, 8)) + .012 * (a / 22 - .5) * (1 if j == 8 else -1)))
    for i in range(n):
        for j in range(8): F.append((i * 9 + j, i * 9 + 9 + j, i * 9 + 10 + j, i * 9 + j + 1)); UV += [(i * .03, j * .2), (i * .03 + .03, j * .2), (i * .03 + .03, j * .2 + .2), (i * .03, j * .2 + .2)]
    o = mesh_obj('mat_roll', V, F, mat('matroll', m_mat), C, True, UV); solidify(o, .005); place(o, (6.06, -8.40, .0), (-.05, .15, 1.)); b = Buf(); [wrap(b, (0, 0, z), (0, 0, 1), .124, 2, .0035, int(z * 90), 0, .015) for z in (.42, 1.26)]; r = b.obj('mat_rope', M('rope'), C); parent(r, o)
    # 劈柴墩、斧头、木屑
    lg = Buf(); q3 = rnd(12); n = 26; P = np.array([(math.cos(6.2832 * i / n) * .185 * (1 + .05 * math.sin(2 * 6.2832 * i / n + 1) + .02 * q3.normal()), math.sin(6.2832 * i / n) * .175 * (1 + .02 * q3.normal())) for i in range(n)]); V = []; F = []; UV = []; mi = []
    for z, k in ((0, 1.06), (.06, 1.0), (.18, .97), (.30, .98), (.335, .975), (.345, .955)): V += [(x * k, y * k, z) for x, y in P]
    for j in range(5):
        for i in range(n): i2 = (i + 1) % n; F.append((j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i)); UV += [(0, 0)] * 4
    lg.add(V, F, 0, UV, .3); lg.add([(x * .955, y * .955, .345 + .004 * q3.normal()) for x, y in P] + [(.02, .01, .340)], [(i, (i + 1) % n, n) for i in range(n)], 2, [c for i in range(n) for c in ((P[i][0] * 5, P[i][1] * 5), (P[(i + 1) % n][0] * 5, P[(i + 1) % n][1] * 5), (.1, .05))], .35); o = lg.obj('chopblock', woodmats(), C, True, 40); place(o, (5.02, -3.10, -.01), (.01, -.012, .5))
    if os.path.exists(f'{MODEL}/wooden_axe/wooden_axe.gltf'):
        ax = import_model('wooden_axe', c=C); hd = Vector((-.80, -.52, .42)).normalized(); z = -hd; y = (Vector((0, 0, 1)) - z * z.z).normalized(); x = y.cross(z); R_ = Matrix((x, y, z)).transposed(); ax.matrix_world = Matrix.Translation(Vector((5.06, -3.07, .305)) - R_ @ Vector((0, -.178, .36))) @ R_.to_4x4()
    ch = Buf()
    for i in range(130): a, d = q.uniform(0, 6.28), .16 + abs(q.normal(0, .34)); x, y = 5.02 + d * math.cos(a), -3.10 + d * math.sin(a); L_, w_ = q.uniform(.012, .055), q.uniform(.006, .018); slat(ch, (x, y, .006 + q.uniform(0, .012)), (x + L_ * math.cos(a * 7), y + L_ * math.sin(a * 7), .006 + q.uniform(0, .014)), w_, .003, (q.normal(0, .3), q.normal(0, .3), 1), q, 1)
    ch.obj('chips', woodmats(), C)
def shard(name, seed, C):
    """碎瓦片：弧形、断口参差"""
    q = rnd(seed); n = int(q.integers(5, 9)); a = np.sort(q.uniform(0, 6.283, n)); r = q.uniform(.018, .058) * q.uniform(.65, 1.2, n); P = np.stack([r * np.cos(a), r * np.sin(a) * q.uniform(.6, 1.)], 1); P = np.concatenate([[p, (p + P[(i + 1) % n]) / 2 + q.normal(0, .0025, 2)] for i, p in enumerate(P)]); m = len(P); k = q.uniform(2., 5.); V = [(x, y, .010 - k * x * x) for x, y in P] + [(x * .97, y * .97, -k * x * x) for x, y in P] + [(0, 0, .0105), (0, 0, 0)]; F = [(i, (i + 1) % m, 2 * m) for i in range(m)] + [(m + (i + 1) % m, m + i, 2 * m + 1) for i in range(m)] + [(m + i, m + (i + 1) % m, (i + 1) % m, i) for i in range(m)]; o = mesh_obj(name, V, F, mat('tile', m_tile), C, True); o.data.set_sharp_from_angle(angle=math.radians(40)); return o
def halfbrick(loc, rz, C, seed, red):
    q = rnd(seed); o = brick('halfbrick', loc, (q.normal(0, .06), q.normal(0, .06), rz), C, seed, red); L = q.uniform(.02, .07)
    for v in o.data.vertices:
        if v.co.x > .0: k = .03 * noise.noise(Vector((v.co.y * 30, v.co.z * 30, seed))) + .02 * noise.noise(Vector((v.co.y * 70, v.co.z * 60, seed + 4))); v.co.x = min(v.co.x, L * (v.co.x / .1175) + k)
    return o
def film(name, w, h, C, m, seed, amp=.02):
    """揉过的塑料皮、糖纸"""
    q = rnd(seed); a, b, c = q.uniform(0, 50, 3); nz = lambda u, v: noise.noise(Vector((u * 2.6 + a, v * 2.6 + b, c))) + .55 * abs(noise.noise(Vector((u * 7 + b, v * 7 + a, c)))) ; g = grid(name, 1, 1, 22, 18, m, C, lambda u, v: ((u - .5) * w * (1 - .35 * abs(nz(v, 3.))), (v - .5) * h * (1 - .4 * abs(nz(u, 7.))), .006 + amp * max(0., nz(u, v) + .3) + .10 * amp * noise.noise(Vector((u * 21, v * 21, c))))); return g
def build_junk(C):
    """墙脚和院子边上没名字的碎东西：碎瓦、半截砖、烂塑料皮、断绳子、空瓶、玉米芯。避开走路那一条和低头看脚的特写区。"""
    q = rnd(181); src = [shard(f'shard{k}', 500 + k, C) for k in range(12)]; P, R_, S_ = [], [], []
    def free(x, y): return not (-1.3 < x < 1.9 and -5.9 < y < -3.9) and not (-.8 < x < 1.2 and y > -4.) and not (-6.1 < x < -2.4 and -9.2 < y < -5.4)
    def spot():
        while True:
            w = q.random(); x, y = ((6.36 - abs(q.normal(0, .30)), q.uniform(-9.4, -1.1)) if w < .34 else (-6.36 + abs(q.normal(0, .25)), q.uniform(-9.3, -1.0)) if w < .52 else (q.uniform(-4.1, 6.2), -9.46 + abs(q.normal(0, .22))) if w < .72 else (q.uniform(-4.6, 5.2), q.uniform(-8.8, -1.35)))
            if free(x, y): return x, y
    for _ in range(26):                                                       # 三五片一堆：墙帽上掉下来摔碎的
        x, y = spot(); n = int(q.integers(1, 6))
        for _ in range(n): X, Y = x + q.normal(0, .09), y + q.normal(0, .09); X = min(max(X, -6.36), 6.36); P.append((X, Y, gz(X, Y) + .004)); R_.append((q.normal(0, .25), q.normal(0, .25), q.uniform(0, 6.28))); S_.append(q.uniform(.6, 1.35))
    scatter('shards', src, P, C, R_, S_, 4)
    for i, (x, y) in enumerate(((6.15, -5.18), (5.88, -5.92), (4.86, -4.92), (4.30, -5.75), (-5.30, -4.55), (-6.2, -1.2), (3.2, -9.25), (-3.62, -9.3), (4.9, -1.32), (1.9, -8.4), (-4.05, -3.62))): halfbrick((x, y, gz(x, y) + .022), q.uniform(0, 6.28), C, 60 + i, i % 3 != 1)
    fw = mat('film_w', lambda: (lambda t: (t.set(Base_Color=t.mix(t.rng(t.noise(t.coord('World'), 24., 5., .7), .4, .65, 0., 1.), (.46, .46, .43), (.22, .20, .16)), Roughness=.35, Specular_IOR_Level=.5, Normal=t.bump(t.noise(t.coord('Object'), 60., 5., .7), .004, .8)), t.translucent((.5, .5, .46), .45), t.mat)[2])(NT('yard_filmw'))); fk = mat('film_k', lambda: plain('yard_filmk', (.028, .028, .030), .38, spots=.4, scale=20., dust=.65, bump=.003, bump_scale=60.)); fb = mat('film_b', lambda: plain('yard_filmb', (.10, .16, .27), .4, spots=.4, scale=20., dust=.5, bump=.003, bump_scale=60.)); fr = mat('film_r', lambda: plain('yard_filmr', (.33, .07, .05), .32, spots=.5, scale=60., dust=.4, bump=.002, bump_scale=90.))
    for i, (x, y, w, h, m) in enumerate(((5.92, -5.05, .34, .22, fw), (6.18, -6.12, .22, .30, fk), (4.72, -6.35, .16, .11, fr), (-5.05, -4.86, .26, .19, fb), (2.95, -9.15, .42, .26, fw), (-3.1, -9.28, .24, .18, fk), (3.75, -4.35, .09, .06, fr), (-6.05, -2.05, .15, .20, fw), (4.35, -8.35, .30, .20, fw), (5.05, -1.28, .12, .08, fb), (-3.3, -1.45, .07, .05, fr))): place(film('film', w, h, C, m, 700 + i, .035 * max(w, h) / .3), (x, y, gz(x, y)), (0, 0, q.uniform(0, 6.28)))
    sr = [mat('str_r', lambda: plain('yard_strr', (.36, .07, .055), .6, spots=.4, dust=.4)), mat('str_b', lambda: plain('yard_strb', (.09, .17, .30), .6, spots=.4, dust=.4)), mat('oldrope', lambda: plain('yard_oldrope', (.185, .140, .085), .95, spots=.5, scale=30., bump=.001, bump_scale=220., dust=.2)), M('wire_white')]
    for i in range(13):
        x, y = spot(); a = q.uniform(0, 6.28); L = q.uniform(.18, .95); n = 14; pts = []
        for k in range(n): a += q.normal(0, .75); x += L / n * math.cos(a); y += L / n * math.sin(a); x = min(max(x, -6.36), 6.36); pts.append((x, y, gz(x, y) + .003 + abs(q.normal(0, .005))))
        tube('string', pts, q.uniform(.0014, .0032), sr[i % 4], C, 5)
    gg = mat('bottle_g', lambda: (lambda t: (t.set(Base_Color=t.mix(t.rng(t.noise(t.coord('Object'), 16., 6., .7), .42, .66, 0., .75), (.008, .050, .018), (.20, .18, .13)), Roughness=t.rng(t.noise(t.coord('Object'), 16., 6., .7), .42, .66, .06, .75), Specular_IOR_Level=.6, Coat_Weight=.3), t.mat)[1])(NT('yard_bottleg'))); gb = mat('bottle_b', lambda: plain('yard_bottleb', (.055, .022, .008), .14, spots=.4, scale=20., dust=.5, coat=.3)); pet = mat('pet', lambda: (lambda t: (t.set(Base_Color=(.50, .56, .56, 1), Roughness=.10, Specular_IOR_Level=.6, Alpha=.34), t.mat)[1])(NT('yard_pet')))
    beer = [(.0, .004), (.030, .0), (.034, .006), (.0345, .15), (.032, .172), (.020, .205), (.0145, .225), (.0135, .272), (.0150, .276), (.0150, .288), (.0120, .290), (.0105, .280), (.0, .270)]; small_ = [(.0, .002), (.021, .0), (.024, .005), (.024, .062), (.020, .076), (.011, .082), (.011, .098), (.0, .098)]
    for i, (x, y, k, m, rz) in enumerate(((6.16, -4.98, beer, gg, .4), (-6.12, -4.92, beer, gg, 2.2), (5.0, -8.95, beer, gg, 1.2), (3.95, -9.2, small_, gb, .3), (6.22, -1.95, small_, gb, 2.))): r = max(p[0] for p in k); lathe('bottle', k, 28, m, C, loc=(x, y, gz(x, y) + r - .004), rot=(math.pi / 2, .0, rz))
    b = lathe('petbottle', [(.0, .006), (.026, .0), (.032, .012), (.031, .05), (.029, .055), (.032, .06), (.031, .10), (.029, .105), (.032, .11), (.031, .15), (.022, .185), (.013, .20), (.013, .222), (.0, .222)], 36, pet, C)
    for v in b.data.vertices: z = v.co.z; k = math.sin(max(0, min(1, z / .17)) * math.pi); v.co.y *= 1 - .52 * k; v.co.x *= 1 + .16 * k; v.co += Vector((.008 * noise.noise(v.co * 38), .006 * noise.noise(v.co * 44 + Vector((3, 0, 0))), 0))
    place(b, (4.62, -4.12, .018), (math.pi / 2, .25, 1.1))
    cob = Buf()
    for x, y in ((5.72, -4.98), (5.02, -5.32), (-5.72, -4.80), (4.4, -4.7)):
        a = q.uniform(0, 6.28); L = .15; z = gz(x, y) + .016; V, F, UV = rod([(x + L * (t - .5) * math.cos(a), y + L * (t - .5) * math.sin(a), z) for t in np.linspace(0, 1, 16)], .014 * np.sin(np.linspace(.35, 2.9, 16)) ** .4 * (1 + .10 * np.array([1, -1] * 8)), 14); cob.add(V, F, 0, UV, q.random())
    cob.obj('cobs', mat('cob', lambda: plain('yard_cob', (.29, .185, .105), .95, spots=.5, scale=60., bump=.002, bump_scale=240.)), C)
def m_drygrass(): t = NT('yard_drygrass'); r = rnd_attr(t); col = t.ramp(r, (0., (.34, .27, .14)), (.55, (.27, .22, .11)), (.7, (.13, .17, .05)), (1., (.09, .14, .035))); t.set(Base_Color=col, Roughness=.7); t.translucent(col, .35); return t.mat
def build_litter(C):
    """落在高处的柿叶：墙帽、石棉瓦、鸡笼顶、缸盖；墙帽缝里长的枯草"""
    q = rnd(161); P, R_, S_ = [], [], []
    def put(x, y, z, sl=0., az=0.): e = (Euler((0, sl, az)).to_matrix() @ Euler((q.normal(0, .25), q.normal(0, .25), q.uniform(0, 6.28))).to_matrix()).to_euler('XYZ'); P.append((x, y, z)); R_.append(tuple(e)); S_.append(q.uniform(.75, 1.05))
    capz = lambda d: 2.372 - abs(d) * .51 + .012
    for _ in range(46): d = q.uniform(-.19, .19); put(q.uniform(-1.6, 5.6), -9.6 + d, capz(d), .45 * (1 if d > 0 else -1), 1.57)
    for _ in range(26): d = q.uniform(-.19, .19); put(6.5 + d, q.uniform(-9.2, -3.2), capz(d), .45 * (1 if d > 0 else -1), 0)
    for _ in range(9): put(q.uniform(5.72, 6.2), q.uniform(-4.0, -1.6), 1.232, .08)
    for _ in range(8): put(q.uniform(5.75, 6.25), q.uniform(-7.6, -6.85), .83, .10)
    for _ in range(4): put(-5.98 + q.uniform(-.2, .2), -3.40 + q.uniform(-.2, .2), .672)
    for _ in range(3): put(-5.35 + q.uniform(-.4, .4), -1.70 + q.uniform(-.2, .2), .772)
    try:
        import mod_tree; src = mod_tree.fallen_leaves(10)
        for o in src: link(o, C)
        scatter('yard_leaves', src, P, C, R_, S_, 9)
    except Exception as e: print('NOTE yard 没拿到柿叶', repr(e))
    g = Buf()
    for i in range(44):
        w = q.integers(0, 3); d = q.choice([-1, 1]) * q.uniform(.03, .20); x, y = ((q.uniform(-6.3, 6.3), -9.6 + d) if w == 0 else (-6.5 + d, q.uniform(-9.4, -.4)) if w == 1 else (6.5 + d, q.uniform(-9.4, -.4))); z = capz(d) - .045; big = q.random() < .3
        for _ in range(int(q.integers(5, 16))): a = q.uniform(0, 6.28); L = q.uniform(.05, .11) * (1.9 if big else 1); lean = q.uniform(.2, 1.1); V, F, UV = rod([(x + q.normal(0, .008), y + q.normal(0, .008), z), (x + L * .45 * lean * math.cos(a), y + L * .45 * lean * math.sin(a), z + L * .62), (x + L * lean * 1.1 * math.cos(a), y + L * lean * 1.1 * math.sin(a), z + L * (1.0 - .45 * lean))], [.0014, .0011, .0003], 3, False); g.add(V, F, 0, UV, q.random())
    g.obj('cap_grass', mat('drygrass', m_drygrass), C)
def m_pbag():
    """薄红塑料袋：半透、有皱、发亮"""
    t = NT('yard_pbag'); p = t.coord('Object'); n = t.noise(p, 38., 6., .68); col = t.mix(t.rng(t.noise(p, 9., 4.), .3, .7, 0., 1.), (.40, .030, .026), (.52, .075, .055)); b = t.bump(n, .005, .7); t.set(Base_Color=col, Roughness=.30, Specular_IOR_Level=.5, Normal=b); t.translucent((.62, .07, .05), .55, b); return t.mat
def m_kaki():
    """柿子：橙里带黄，果粉发白，几处黑斑"""
    t = NT('yard_kaki'); o = t.coord('Object'); r = t.objrand(); n = t.noise(o, 26., 5., .6); col = t.mix(r, (.44, .150, .022), (.50, .215, .040)); col = t.mix(t.rng(n, .42, .7, 0., .5), col, (.47, .30, .17)); col = t.mix(t.rng(t.noise(o, 70., 4., .7), .64, .70, 0., .8), col, (.045, .028, .018)); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .30, .55), Specular_IOR_Level=.45); return t.mat
def m_mat():
    """晒谷竹簟：细篾人字纹，日晒雨淋成灰黄，边上起毛"""
    t = NT('yard_mat'); uv = t.coord('UV'); p = t.coord('World'); a = t.n('ShaderNodeTexWave', {'bands_direction': 'DIAGONAL'}, Vector=t.map(uv, (30., 30., 1.)), Scale=1., Distortion=.6).outputs[1]; b = t.n('ShaderNodeTexChecker', Vector=uv, Scale=170.).outputs[1]; n = t.noise(p, 5., 6., .65); col = t.mix(t.rng(n, .35, .7, 0., 1.), (.30, .245, .155), (.19, .165, .12)); col = t.mix(1., col, t.mix(b, (.74, .74, .74), (1.05, 1.05, 1.05)), 'MULTIPLY'); col = t.mix(t.rng(a, .3, .7, 0., .3), col, (.12, .09, .055)); sv = t.sep(uv); z = t.sep(p)[2]; st = t.noise(t.map(uv, (3., 46., 1.)), 1., 4., .6); col = t.mix(1., col, t.ramp(st, (.3, .60), (.7, 1.12)), 'MULTIPLY'); w = t.math('ABSOLUTE', t.math('SUBTRACT', t.math('FRACT', t.math('MULTIPLY', sv[1], 2.7)), .5)); col = t.mix(t.rng(w, .010, .028, .7, 0.), col, (.09, .068, .045)); col = t.mix(t.rng(t.math('ADD', z, t.math('MULTIPLY', n, .3)), .12, .42, .75, 0.), col, (.105, .092, .068)); t.set(Base_Color=col, Roughness=.75, Normal=t.bump(st, .0016, .7, t.bump(b, .0010, .7))); return t.mat
def m_bag():
    """蛇皮袋：白塑料扁丝编的，一根根看得见；发黄发灰，印的字褪了一半"""
    t = NT('yard_bag'); uv = t.coord('UV'); p = t.coord('World'); s = t.sep(uv); n = t.noise(p, 6., 6., .65); col = t.mix(t.rng(n, .35, .7, 0., 1.), (.50, .485, .43), (.32, .295, .24))
    if os.path.exists(f'{T}/bag_c.png'): x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(f'{T}/bag_c.png'); t.l(t.map(uv, (-1., -1., 1.), loc=(1., 1., 0.)), x.inputs[0]); col = t.mix(t.math('MULTIPLY', x.outputs['Alpha'], t.rng(n, .3, .68, .92, .55)), col, x.outputs[0])
    fu, fv = t.math('MULTIPLY', s[0], 250.), t.math('MULTIPLY', s[1], 190.); sq = lambda f: t.math('ABSOLUTE', t.math('SUBTRACT', t.math('FRACT', f), .5)); ck = t.math('MODULO', t.math('ADD', t.math('FLOOR', fu), t.math('FLOOR', fv)), 2.); gap = t.math('MAXIMUM', t.rng(sq(fu), .36, .48, 0., 1.), t.rng(sq(fv), .36, .48, 0., 1.)); strand = t.noise(t.n('ShaderNodeCombineXYZ', X=t.math('FLOOR', fu), Y=t.math('FLOOR', t.math('MULTIPLY', fv, .06)), Z=3.).outputs[0], .73, 1.); wv = t.math('SUBTRACT', t.math('ADD', t.math('MULTIPLY', ck, .30), t.math('MULTIPLY', strand, .5)), t.math('MULTIPLY', gap, .8))
    col = t.mix(1., col, t.ramp(wv, (.0, .56), (.45, .92), (.8, 1.08)), 'MULTIPLY'); z = t.sep(p)[2]; col = t.mix(t.rng(t.math('ADD', z, t.math('MULTIPLY', n, .15)), .06, .30, .8, 0.), col, (.13, .105, .075)); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .40, .66), Specular_IOR_Level=.45); t.set(Normal=t.bump(wv, .0012, .7, t.bump(t.noise(p, 28., 5., .6), .006, .6))); return t.mat
def bag_mesh(name, h, r, seed, C, m):
    """装了半袋糠的蛇皮袋：底下摊开、腰里有褶、口子扎住往外翻"""
    q = rnd(seed); nz, na = 46, 72; V = []; F = []; UV = []; neck = h * .86; ph = q.uniform(0, 6.28, 6)
    for j in range(nz + 1):
        t = j / nz; z = h * t; prof = (1.08 * math.sin(min(1, t / .10) * math.pi / 2) if t < .10 else 1.08 - .16 * ((t - .10) / .5) if t < .6 else .92 * (1 - ((t - .6) / .26) ** 1.7 * .80) if t < .86 else .185 + .40 * ((t - .86) / .14) ** 1.2)
        for i in range(na):
            a = 6.2832 * i / na; pinch = max(0, 1 - abs(t - .86) / .22); w = 1 + .05 * math.sin(2 * a + ph[0]) + .025 * math.sin(3 * a + ph[1] + t * 3) + .16 * pinch * math.sin(11 * a + ph[2] + 3 * math.sin(a)) + .05 * pinch * math.sin(23 * a + ph[3]) + .035 * noise.noise(Vector((math.cos(a) * 2.4, math.sin(a) * 2.4, z * 7 + seed))) + .020 * noise.noise(Vector((math.cos(a) * 7, math.sin(a) * 7, z * 22 + seed))); rr = r * prof * w; sx = 1.12 if True else 1; V.append((rr * math.cos(a) * sx + .05 * t * t * math.cos(ph[4]), rr * math.sin(a) * .88 + .05 * t * t * math.sin(ph[4]), z * (1 - .06 * math.cos(a - ph[5]) * t) + .012 * math.sin(5 * a) * (t > .97)))
    for j in range(nz):
        for i in range(na): i2 = (i + 1) % na; F.append((j * na + i, j * na + i2, (j + 1) * na + i2, (j + 1) * na + i)); UV += [(i / na, j / nz), ((i + 1) / na, j / nz), ((i + 1) / na, (j + 1) / nz), (i / na, (j + 1) / nz)]
    ob = mesh_obj(name, V, F, m, C, True, UV); solidify(ob, .0015); b = Buf(); wrap(b, (V[int(.86 * nz) * na][0] - r * .185 * 1.12, V[int(.86 * nz) * na][1], neck), (0, 0, 1), r * .20, 3, .0030, seed, 0, .012); o2 = b.obj(name + '_tie', M('plastic_red') if seed % 2 else M('rope'), C); parent(o2, ob); return ob
def m_glaze(name='yard_glaze', a=(.082, .047, .026), b=(.026, .016, .011), c=(.150, .105, .060)):
    """酱釉：流釉、窑变斑、灰土；釉面亮、磨掉的地方糙"""
    t = NT(name); o = t.coord('Object'); n = t.noise(o, 3.2, 6., .62); run = t.noise(t.map(o, (9., 9., 1.4)), 1., 5., .6); col = t.mix(t.rng(run, .38, .62, 0., 1.), b, a); col = t.mix(t.rng(n, .56, .74, 0., .7), col, c); sp = t.noise(o, 60., 3., .6); col = t.mix(t.rng(sp, .62, .70, 0., .5), col, (.02, .014, .01)); p = t.coord('World'); z = t.sep(p)[2]; d = t.noise(p, 8., 6., .7); f = t.math('MULTIPLY', t.rng(z, .0, .45, .75, .10), t.rng(d, .35, .65, .2, 1.)); col = t.mix(f, col, (.26, .23, .185)); lime = t.math('MULTIPLY', t.rng(t.noise(t.map(o, (13., 13., 2.6)), 1., 6., .66), .56, .80, 0., .42), t.rng(t.sep(o)[2], .25, .62, .15, 1.)); col = t.mix(lime, col, (.30, .285, .25)); f = t.math('ADD', f, t.math('MULTIPLY', lime, .8), True); rr = t.math('ADD', t.rng(n, .3, .7, .16, .38), t.math('MULTIPLY', f, .5), True)
    oz = t.sep(o)[2]; wn = t.math('ADD', oz, t.math('MULTIPLY', t.math('SUBTRACT', t.noise(o, 7., 4.), .5), .035))
    for h_, w_, k_ in ((.505, .012, .60), (.46, .007, .40), (.335, .016, .28)): band = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', wn, h_)), w_ * .35, w_, k_, 0.); band = t.math('MULTIPLY', band, t.rng(t.noise(o, 21., 5., .7), .38, .62, .1, 1.)); col = t.mix(band, col, (.36, .34, .295)); rr = t.math('ADD', rr, t.math('MULTIPLY', band, .5), True)
    mud = t.math('MULTIPLY', t.rng(t.noise(o, 46., 3., .65), .57, .64, 0., 1.), t.rng(z, .05, .34, 1., 0.)); col = t.mix(t.math('MULTIPLY', mud, .85), col, (.20, .155, .105)); rr = t.math('ADD', rr, t.math('MULTIPLY', mud, .6), True); ch = t.n('ShaderNodeAttribute', {'attribute_name': 'chip'}).outputs['Fac']; col = t.mix(t.rng(ch, .3, .7, 0., 1.), col, t.ramp(t.noise(o, 90., 4., .7), (.3, (.20, .125, .085)), (.7, (.31, .215, .155)))); rr = t.math('ADD', rr, t.math('MULTIPLY', ch, .7), True)
    t.set(Base_Color=col, Roughness=rr, Specular_IOR_Level=.5); rib = t.n('ShaderNodeTexWave', {'bands_direction': 'Z', 'wave_profile': 'SIN'}, Vector=o, Scale=9., Distortion=1.2, Detail=2.).outputs[1]; t.set(Normal=t.bump(rib, .0035, .35, t.bump(n, .004, .4))); return t.mat


# ====================================================================== 竹匾、长凳、竹椅
def weave_mesh(name, R=.445, w=.0092, gap=.0010, c=None):
    """二上二下斜纹竹编的匾底：每根竹片一条带子，逐个交叉点上下起伏。"""
    P = w + gap; n = int(R / P); V = []; F = []; UV = []; rn = []; q = rnd(5); k = 0
    for ax in (0, 1):
        for i in range(-n, n + 1):
            y = i * P; hx = math.sqrt(max(0, R * R - y * y)); m = int(hx / P); r = q.random(); wv = w * q.uniform(.86, 1.0)
            if m < 2: continue
            for j in range(-m, m + 1):
                x = j * P; up = ((i + j) % 4 < 2) if ax == 0 else not ((j + i) % 4 < 2); z = (.0009 if up else -.0009) - .010 * (1 - (x * x + y * y) / R / R) + .0004 * q.normal()
                for s in (-.5, .5): V.append((x, y + s * wv, z + (.0002 if s > 0 else 0)) if ax == 0 else (y + s * wv, x, z)); rn.append(r)
                if j > -m: b = k + (j + m) * 2; F.append((b - 2, b, b + 1, b - 1) if ax == 0 else (b - 2, b - 1, b + 1, b)); u0, u1 = (x - P) * 1., x; UV += ([(0, u0), (0, u1), (1, u1), (1, u0)] if ax == 0 else [(0, u0), (1, u0), (1, u1), (0, u1)])
            k += (2 * m + 1) * 2
    ob = mesh_obj(name, V, F, None, c, False, UV); a = ob.data.attributes.new('rnd', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.array(rn, 'f4')); return ob
def build_tray(name, loc, rz, C, tilt=(0, 0)):
    """圆竹匾：斜纹编底、两道竹圈夹边、藤皮缠口。原点在匾底中心。"""
    wm = mat('weave', lambda: m_bamboo('yard_weave', (.335, .245, .130), (.205, .150, .085), (.42, .33, .19), .52)); e = empty(name, loc, (tilt[0], tilt[1], rz), C); w = weave_mesh(name + '_w', c=C); w.data.materials.append(wm); parent(w, e); b = Buf(); q = rnd(int(loc[0] * 100))
    for (R, z0, h, th) in ((.450, -.004, .040, .0035), (.4445, .000, .034, .003), (.4555, .010, .022, .003)):
        n = 72; V = []; F = []; UV = []
        for i in range(n):
            a = 6.2832 * i / n; rr = R * (1 + .008 * math.sin(2 * a + 1) + .003 * math.sin(5 * a)); wz = .003 * math.sin(2 * a + 2.) + .0015 * math.sin(7 * a)
            for dr, dz in ((0, 0), (th, 0), (th, h), (0, h)): V.append(((rr + dr) * math.cos(a), (rr + dr) * math.sin(a), z0 + dz + wz))
        for i in range(n):
            for k in range(4): k2 = (k + 1) % 4; i2 = (i + 1) % n; F.append((i * 4 + k, i2 * 4 + k, i2 * 4 + k2, i * 4 + k2)); UV += [(k / 4, i * .04), (k / 4, i * .04 + .04), (k / 4 + .25, i * .04 + .04), (k / 4 + .25, i * .04)]
        b.add(V, F, 0, UV, q.random())
    n = 84
    for i in range(n):                                                       # 缠口的藤皮
        a = 6.2832 * (i + q.uniform(-.2, .2)) / n; c, s = math.cos(a), math.sin(a); P = [(.4432, .004), (.4432, .034), (.4455, .0385), (.4545, .0388), (.4592, .033), (.4592, .008), (.452, -.005)]; sl = q.uniform(.006, .014); V, F, UV = rod([(r * c - sl * (z / .04 - .5) * s, r * s + sl * (z / .04 - .5) * c, z) for r, z in P], .0017, 5); b.add(V, F, 0, UV, q.random())
    for k in range(3): bamboo(b, (-.42 + .06 * abs(k - 1), (k - 1) * .22, -.017), (.42 - .06 * abs(k - 1), (k - 1) * .22 + .02, -.017), .008, .007, .3, 7, .003, k + 3)          # 底下的竹档
    r = b.obj(name + '_rim', wm, C); parent(r, e); return e
def bench(name, loc, rz, L, C, seed=0):
    """长条凳：厚板面、四条外撇的方腿、横档，坐得发亮、棱角磨圆"""
    m = mat('bench', lambda: ypbr('yard_bench', 'wood_table_worn', .9, tint=(.62, .55, .50), sat=.55, rough=(.40, .85), bump=.002, var=.15, spots=.35, dust=.35)); e = empty(name, loc, (0, 0, rz), C); H = .470; o = box(name + '_top', (L, .135, .036), (0, 0, H + .018), (0, .004, 0), m, C, bev=.010, seg=3, cuts=5, wobble=.004, seed=seed, edge_mat=mat('bench_e', lambda: ypbr('yard_bench_e', 'wood_table_worn', .8, tint=(1.05, .92, .78), sat=.5, rough=(.35, .7), bump=.001, var=.1))); parent(o, e)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a = Vector((sx * (L / 2 - .17), sy * .035, H)); f = Vector((sx * (L / 2 - .10), sy * .130, .0)); d = f - a; o = box(name + '_leg', (.040, .032, d.length), (a + f) / 2, mat=m, c=C, bev=.004, cuts=2, wobble=.002, seed=seed + sx + sy * 2); o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler(); parent(o, e)
        o = box(name + '_str', (.022, .185, .028), (sx * (L / 2 - .128), 0, .20), mat=m, c=C, bev=.003); parent(o, e)
    return e
def chili_mesh(name, seed, C):
    """半干的红辣椒：弯、皱、一边瘪，带干蒂"""
    q = rnd(seed); n = 15; s = 10; t = np.linspace(0, 1, n); b1, b2 = q.normal(0, .22), q.uniform(-.9, .9); ph = q.uniform(0, 6.28, 4); L = .066; ang = b2 * (t - .3) * (t > .0) + b1; dx = np.cos(ang) * L / (n - 1); dy = np.sin(ang) * L / (n - 1); X = np.r_[0, np.cumsum(dx[:-1])]; Y = np.r_[0, np.cumsum(dy[:-1])]; Zc = .004 * np.sin(t * 3 + ph[0]) * q.uniform(-1, 1); r = .0062 * np.clip(np.minimum(t / .05, 1) ** .5, .45, 1) * (1 - t ** 1.7 * .93) * (1 + .06 * np.sin(t * 17 + ph[1])); flat = q.uniform(.55, .85); V = []; F = []; UV = []
    for i in range(n):
        d = np.array([np.cos(ang[i]), np.sin(ang[i])]); nn = np.array([-d[1], d[0]])
        for k in range(s): a = 6.2832 * k / s; w = 1 + .13 * math.sin(3 * a + ph[2] + t[i] * 4) + .10 * math.sin(5 * a + ph[3] - t[i] * 6) + .05 * q.normal(); V.append((X[i] - L * .45 + nn[0] * math.cos(a) * r[i] * w, Y[i] + nn[1] * math.cos(a) * r[i] * w, Zc[i] + math.sin(a) * r[i] * w * flat))
    for i in range(n - 1):
        for k in range(s): k2 = (k + 1) % s; F.append((i * s + k, (i + 1) * s + k, (i + 1) * s + k2, i * s + k2)); UV += [(i / n, k / s)] * 4
    F.append(tuple(range(s))); UV += [(0, 0)] * s; F.append(tuple((n - 1) * s + k for k in range(s - 1, -1, -1))); UV += [(1, 0)] * s; nf = len(F); o0 = len(V)
    sb = q.uniform(-.8, .8); P = [(X[0] - L * .45 + .001, 0, Zc[0]), (X[0] - L * .45 - .005, -.001 * sb, Zc[0]), (X[0] - L * .45 - .014, -.007 * sb, Zc[0] + .002), (X[0] - L * .45 - .023, -.016 * sb, Zc[0] + .003)]; v, f, u = rod(P, [.0052, .0022, .0014, .0017], 6); V += [tuple(x) for x in v]; F += [tuple(i + o0 for i in g) for g in f]; UV += [tuple(x) for x in u]
    ob = mesh_obj(name, V, F, mat('chili', m_chili), C, True, UV); ob.data.materials.append(mat('chilistem', lambda: plain('yard_chilistem', (.16, .125, .045), .7, var=.35, spots=.4, scale=90.))); ob.data.polygons.foreach_set('material_index', np.array([0] * nf + [1] * (len(F) - nf), 'i4')); return ob
def m_chili():
    t = NT('yard_chili'); r = t.objrand(); o = t.coord('Object'); col = t.ramp(r, (0., (.23, .018, .008)), (.20, (.33, .016, .008)), (.42, (.22, .009, .006)), (.66, (.125, .007, .006)), (.88, (.062, .009, .007)), (.95, (.040, .010, .008)), (1., (.36, .080, .014))); n = t.noise(o, 90., 4., .6); col = t.mix(1., col, t.ramp(n, (.3, .55), (.7, 1.18)), 'MULTIPLY')
    t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .26, .52), Specular_IOR_Level=.5, Coat_Weight=.12, Coat_Roughness=.25, Subsurface_Weight=.0); t.set(Normal=t.bump(t.noise(t.map(o, (60., 260., 260.)), 1., 3., .6), .0009, .8)); return t.mat
def radish_mesh(name, seed, C):
    """晒蔫的萝卜条：切成扁长条，边上带皮，蔫了以后皱、扭一点，少数几根卷起来"""
    q = rnd(seed); n = 14; t = np.linspace(0, 1, n); L = .118; curl = seed % 5 == 0; bend = q.normal(0, .55); tw = q.normal(0, .55) * (1.8 if curl else 1); lift = q.uniform(.010, .028) if curl else q.normal(0, .004); w0, h0 = .0078 * q.uniform(.75, 1.25), .0026 * q.uniform(.75, 1.35); ang = bend * (t - .5) + .22 * np.sin(t * 7 + q.uniform(0, 6)); X = np.r_[0, np.cumsum(np.cos(ang[:-1]) * L / (n - 1))] - L * .48; Y = np.r_[0, np.cumsum(np.sin(ang[:-1]) * L / (n - 1))]; Y -= Y.mean(); ph = q.uniform(0, 6, 4); e1 = q.uniform(.3, 1); Z = lift * np.abs(2 * t - 1) ** 2 * np.where(t > .5, 1, e1) + .0018 * np.sin(t * 11 + ph[2]); sec = np.array([(-1, -.75), (-.4, -1), (.45, -1), (1, -.7), (1.04, .55), (.5, 1), (-.4, .95), (-1.03, .6)]); s = len(sec); V = []; F = []; UV = []; tp = q.uniform(.35, .8)
    for i in range(n):
        d = np.array([np.cos(ang[i]), np.sin(ang[i])]); nn = np.array([-d[1], d[0]]); a = tw * (t[i] - .5); c, ss2 = math.cos(a), math.sin(a); k = (1 - tp * max(0, (t[i] - .72) / .28) ** 1.5) * (1 - .5 * max(0, (.10 - t[i]) / .10)) * (1 + .10 * math.sin(t[i] * 13 + ph[0]) + .07 * math.sin(t[i] * 31 + ph[1]))
        for u, v in sec: uu, vv = u * w0 * k, v * h0 * (.7 + .3 * k) * (1 + .22 * q.normal()) - .0012 * (1 - u * u) * (1 if v > 0 else -.3); p, z = uu * c - vv * ss2, uu * ss2 + vv * c; V.append((X[i] + nn[0] * p, Y[i] + nn[1] * p, Z[i] + z))
    for i in range(n - 1):
        for k in range(s): k2 = (k + 1) % s; F.append((i * s + k, (i + 1) * s + k, (i + 1) * s + k2, i * s + k2)); UV += [(i / n, k / s), ((i + 1) / n, k / s), ((i + 1) / n, (k + 1) / s), (i / n, (k + 1) / s)]
    F.append(tuple(range(s))); UV += [(0, .4)] * s; F.append(tuple((n - 1) * s + k for k in range(s - 1, -1, -1))); UV += [(1, .4)] * s; return mesh_obj(name, V, F, mat('radish', m_radish), C, True, UV)
def m_radish():
    t = NT('yard_radish'); r = t.objrand(); o = t.coord('Object'); uv = t.sep(t.coord('UV')); col = t.ramp(r, (0., (.60, .52, .36)), (.4, (.66, .59, .44)), (.75, (.54, .43, .26)), (1., (.42, .30, .16))); n = t.noise(o, 60., 5., .6); col = t.mix(1., col, t.ramp(n, (.3, .74), (.7, 1.04)), 'MULTIPLY'); sk = t.math('MULTIPLY', t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', uv[1], .31)), .05, .09, 1., 0.), t.rng(r, .35, .45, 0., .7)); col = t.mix(sk, col, (.40, .43, .19)); fib = t.noise(t.map(o, (25., 330., 330.)), 1., 3., .6); t.set(Base_Color=col, Roughness=.62, Specular_IOR_Level=.4, Normal=t.bump(fib, .0009, .8)); t.translucent(t.mix(1., col, (1., .85, .55), 'MULTIPLY'), .22); return t.mat
def place_heap(name, src, tray, C, S=1.):
    p = np.load(f'{T}/stack_{name}.npz')['p']; r = np.stack([p[:, 7] * .5, -np.arctan(p[:, 4]), p[:, 3]], 1); ob = scatter('heap_' + name, src, p[:, :3] + np.array([0, 0, .0015]), C, r, p[:, 5] * S, 7); parent(ob, tray); return ob
def build_trays(C):
    q = rnd(91); by = -2.30; bench('bench_a', (3.03, by + .185, 0), math.radians(-7.5), 1.36, C, 1); bench('bench_b', (3.0, by - .205, 0), math.radians(-10.), 1.28, C, 5)
    a = build_tray('tray_a', (2.55, -2.20, .527), .4, C, (.010, -.012)); b = build_tray('tray_b', (3.50, -2.35, .529), 2.1, C, (-.008, .014))
    place_heap('chili', [chili_mesh(f'chili{k}', 300 + k, C) for k in range(12)], a, C); place_heap('radish', [radish_mesh(f'radish{k}', 330 + k, C) for k in range(16)], b, C)
    src = [chili_mesh(f'chilig{k}', 350 + k, C) for k in range(3)]; scatter('chili_floor', src, [(2.2 + q.normal(0, .25), -2.55 + q.normal(0, .3), .006) for _ in range(9)], C, [(q.normal(0, .3), 0, q.uniform(0, 6.28)) for _ in range(9)], None, 3)
def build_chair(C, loc=(1.92, -1.62, 0), rz=2.55):
    """小竹椅：竹竿弯出的架子、劈竹片坐面，坐得发红发亮，扶手没有"""
    e = empty('bchair', loc, (0, 0, rz), C); b = Buf(); bm = mat('oldbamboo', lambda: m_bamboo('yard_oldbamboo', (.285, .190, .105), (.190, .125, .072), (.36, .265, .165), .36, .8)); q = rnd(33); W, D, H, BH = .36, .33, .30, .66; sd = 400
    for sx in (-1, 1):
        x = sx * W / 2; bamboo(b, (x * 1.06, -D / 2 - .012, 0), (x, -D / 2, H + .022), .0135, .013, .16, 9, .001, sd); bamboo(b, (x * 1.05, D / 2 + .035, 0), (x * .94, D / 2 + .055, BH), .0140, .0125, .17, 9, .006, sd + 1); sd += 2
        for z in (.09, .19): bamboo(b, (x * 1.03, -D / 2, z), (x * 1.03, D / 2 + .02, z + q.normal(0, .003)), .0085, .008, .2, 8, 0, sd); sd += 1
        bamboo(b, (x, -D / 2 - .02, H), (x, D / 2 + .05, H), .0125, .012, .2, 9, 0, sd); sd += 1
    for y, z, r in ((-D / 2, H, .0125), (D / 2 + .02, H, .012), (-D / 2, .11, .0085), (D / 2 + .015, .13, .0085), (D / 2 + .047, BH - .035, .0125), (D / 2 + .040, H + .13, .0105)): bamboo(b, (-W / 2 - .012, y, z), (W / 2 + .012, y, z + q.normal(0, .003)), r, r * .95, .18, 9, 0, sd); sd += 1
    x = -W / 2 + .022
    while x < W / 2 - .01: slat(b, (x, -D / 2 - .006, H + .0135), (x + q.normal(0, .002), D / 2 + .03, H + .0135), .024 * q.uniform(.85, 1.1), .0045, (0, 0, 1), q, bow=-.004); x += .0265
    for i in range(6): x = -W / 2 + .045 + i * .054; slat(b, (x, D / 2 + .041, H + .14), (x, D / 2 + .048, BH - .04), .022, .0045, (0, -1, 0), q, bow=.002)
    o = b.obj('bchair_m', bm, C); parent(o, e); return e


# ====================================================================== 西墙：水缸、自行车、洗衣台、花盆；院子中间的零碎
def chip_rim(ob, a0, w, depth, seed):
    """口沿磕掉一块：把那一段的口沿顶点压到断口线以下，断口露胎（顶点属性 chip）"""
    me = ob.data; q = rnd(seed); zt = max(v.co.z for v in me.vertices); at = me.attributes.get('chip') or me.attributes.new('chip', 'FLOAT', 'POINT'); jag = [q.normal(0, .16) for _ in range(40)]
    for v in me.vertices:
        d = (math.atan2(v.co.y, v.co.x) - a0 + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > w: continue
        k = (d / w + 1) * 19; c = depth * max(0, 1 - (d / w) ** 2) ** .55 * (1 + jag[int(k)] * (1 - k % 1) + jag[min(39, int(k) + 1)] * (k % 1)); lim = zt - c
        if v.co.z > lim: at.data[v.index].value = 1.; v.co.z = lim + .003 * q.normal()
    me.update()
def base_ring(C, x, y, r, seed):
    """缸底一圈：常年湿着，地面颜色压深，贴着缸脚长一圈黑绿的苔"""
    def m():
        t = NT('yard_basering'); uv = t.coord('UV'); p = t.coord('World'); n = t.noise(p, 9., 6., .65); n2 = t.noise(p, 34., 5., .7); d = t.sep(uv)[1]; e = t.math('ADD', d, t.math('MULTIPLY', t.math('SUBTRACT', n, .5), .75)); wet = t.rng(e, .25, .85, 1., 0.); ms = t.math('MULTIPLY', t.rng(t.math('ADD', d, t.math('MULTIPLY', t.math('SUBTRACT', n2, .5), .5)), .10, .34, .95, 0.), t.rng(n, .32, .52, .15, 1.)); t.t.nodes.remove(t.bsdf); tr = t.n('ShaderNodeBsdfTransparent', Color=t.mix(wet, (1, 1, 1), (.50, .49, .46))).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=t.mix(t.rng(n2, .3, .7, 0., 1.), (.030, .034, .014), (.085, .090, .038)), Normal=t.bump(n2, .006, .9)).outputs[0]; mx = t.t.nodes.new('ShaderNodeMixShader'); t.l(ms, mx.inputs[0]); t.l(tr, mx.inputs[1]); t.l(df, mx.inputs[2]); t.l(mx.outputs[0], t.out.inputs['Surface']); return t.mat
    n = 64; V = []; F = []; UV = []; q = rnd(seed); w = [.13 + .06 * math.sin(2 * 6.2832 * i / n + seed) + .025 * q.normal() for i in range(n)]
    for i in range(n): a = 6.2832 * i / n; V += [(x + (r - .02) * math.cos(a), y + (r - .02) * math.sin(a), .0050), (x + (r + w[i]) * math.cos(a), y + (r + w[i]) * math.sin(a), .0044)]
    for i in range(n): i2 = (i + 1) % n; F.append((2 * i, 2 * i + 1, 2 * i2 + 1, 2 * i2)); UV += [(i / n, 0), (i / n, 1), ((i + 1) / n, 1), ((i + 1) / n, 0)]
    mesh_obj('base_ring', V, F, mat('basering', m), C, True, UV); g = Buf()
    for k in range(26): a = q.uniform(0, 6.28); L = q.uniform(.02, .07); xx, yy = x + (r + .012) * math.cos(a), y + (r + .012) * math.sin(a); [g.add(*(lambda R_: (R_[0], R_[1], 0, R_[2]))(rod([(xx, yy, 0), (xx + L * .3 * math.cos(b), yy + L * .3 * math.sin(b), L * .7), (xx + L * .8 * math.cos(b), yy + L * .8 * math.sin(b), L * .9)], [.0013, .0011, .0003], 3, False)), q.uniform(.6, 1)) for b in q.uniform(0, 6.28, 4)]
    g.obj('base_grass', mat('drygrass', m_drygrass), C)
def build_vats(C):
    gm = mat('glaze', m_glaze); q = rnd(101); prof = lambda k: [(.0, .012), (.185, .012), (.205, .0), (.215, .012), (.285, .16), (.345, .31), (.372, .43), (.368, .53), (.350, .605), (.345, .625), (.356, .634), (.366, .644), (.374, .658), (.374, .672), (.368, .680), (.358, .685), (.346, .686), (.336, .682), (.328, .672), (.326, .650), (.326, .62), (.342, .53), (.346, .43), (.320, .31), (.262, .17), (.195, .045), (.0, .035)]
    a = lathe('vat_a', [(r * 1.0, z * 1.04) for r, z in prof(0)], 160, gm, C, loc=(-5.93, -2.66, -.012), rot=(0.010, .022, .6), wobble=.030, seed=1); b = lathe('vat_b', [(r * .84, z * .92) for r, z in prof(0)], 144, mat('glaze2', lambda: m_glaze('yard_glaze2', (.062, .044, .032), (.022, .018, .014), (.120, .100, .070))), C, loc=(-5.98, -3.40, -.010), rot=(.025, -.015, 2.6), wobble=.034, seed=7)
    chip_rim(a, .35 - .6, .30, .060, 3); chip_rim(a, 2.9, .10, .022, 4); chip_rim(b, -.9 - 2.6, .16, .032, 5); base_ring(C, -5.93, -2.66, .215, 1); base_ring(C, -5.98, -3.40, .185, 2)
    wt = NT('yard_vatwater'); wt.set(Base_Color=(.020, .026, .018, 1), Roughness=.03, Specular_IOR_Level=.6); wt.set(Normal=wt.bump(wt.noise(wt.coord('Object'), 4., 2.), .004, .15)); w = lathe('vat_water', [(.0, .575), (.338, .575)], 48, wt.mat, C, loc=(-5.93, -2.66, 0))
    for i in range(7): a_ = q.uniform(0, 6.28); d = q.uniform(.05, .28); o = grid('vat_leaf', .03, .018, 3, 3, M('wicker'), C, lambda u, v: ((u - .5) * .045, (v - .5) * .022 * math.sin(math.pi * min(1, u + .08)), .003 * math.sin(u * 5))); place(o, (-5.93 + d * math.cos(a_), -2.66 + d * math.sin(a_), .578), (0, 0, a_ * 2))
    # 小缸上半边木盖、砖、红塑料水瓢
    for i, (dy, w_) in enumerate(((-.17, .155), (-.012, .150), (.142, .150))):
        L = 2 * math.sqrt(max(.02, .345 ** 2 - (abs(dy) + (.03 if i != 1 else 0)) ** 2)); o = warp(box('vat_lid', (L, w_, .017), (-5.98 + q.normal(0, .008), -3.40 + dy, .645 + (.0 if i else .003)), (q.normal(0, .01), q.normal(0, .01), q.normal(0, .02)), Y('wood_plank'), C, bev=.004, cuts=4), .004, 3., i)
    box('vat_lidbar', (.035, .42, .022), (-6.05, -3.41, .664), (0, 0, .05), Y('wood_plank'), C, bev=.004)
    red = M('plastic_red'); ld = lathe('ladle', [(.0, .0), (.045, .002), (.068, .018), (.078, .052), (.080, .070), (.077, .070), (.074, .052), (.064, .021), (.043, .006), (.0, .005)], 32, red, C, loc=(-5.86, -3.36, .656), rot=(.0, .03, .3)); h = tube('ladle_h', [(-5.785, -3.345, .718), (-5.72, -3.33, .728), (-5.63, -3.305, .726)], .0085, red, C)

def build_wash(C):
    """水泥洗衣台：左池右搓板，两个砖墩，自来水管从后面上来；台上搓衣板、肥皂、刷子，盆和铁皮桶。"""
    q = rnd(111); cx, cy, L, D, H = -5.35, -1.70, 1.16, .54, .775; cm = mat('washcem', m_washcem); nx, ny = 150, 90
    def h(u, v):
        x, y = u * L, v * D; e = min(x, L - x, y, D - y); rim = min(1., e / .018); z = H - .010 * (1 - math.sqrt(max(0, 1 - (1 - rim) ** 2)))
        def rr(x0, x1, y0, y1, r): dx = max(x0 + r - x, 0, x - (x1 - r)); dy = max(y0 + r - y, 0, y - (y1 - r)); return r - math.hypot(dx, dy)           # >0 在圆角矩形里
        a = rr(.045, .545, .050, D - .045, .05); b = rr(.590, L - .045, .050, D - .045, .03)
        if a > 0: t = min(1, a / .055); z -= .205 * (1 - (1 - t) ** 2.2) + .012 * (y / D)
        if b > 0: t = min(1, b / .012); z -= t * (.012 + .050 * (y - .05) / (D - .09) * 0 + .045 * (1 - y / D) + .0042 * (1 + math.cos(y / .0145 * 2 * math.pi)) * (1 if .08 < y < D - .10 and b > .03 else 0))
        return (cx - L / 2 + x, cy - D / 2 + y, z + .0015 * noise.noise(Vector((x * 9, y * 9, 1))))
    grid('wash_top', 1, 1, nx, ny, cm, C, h)
    for (sx, sy, x, y) in ((L, .045, 0, -D / 2 + .0225), (L, .045, 0, D / 2 - .0225), (.045, D, -L / 2 + .0225, 0), (.045, D, L / 2 - .0225, 0)): box('wash_side', (sx, sy, .235), (cx + x, cy + y, H - .125), mat=cm, c=C, bev=.010, cuts=4, wobble=.004)
    box('wash_under', (L - .08, D - .08, .02), (cx, cy, H - .235), mat=cm, c=C, bev=0)
    for sx in (-1, 1): o = box('wash_pier', (.24, .44, H - .23), (cx + sx * .40, cy + .01, (H - .23) / 2), (0, 0, q.normal(0, .02)), mat('washpier', lambda: ypbr('yard_pier', 'worn_plaster_wall', 1.3, tint=(.92, .95, .98), sat=.45, rough=(.8, 1.), bump=.008, coord='World', spots=.45, var=0, grime=(0., .42, (.36, .39, .27), .95))), C, bev=.012, cuts=5, wobble=.012, seed=3 + sx)
    # 水管和龙头
    gal = mat('galv', lambda: plain('yard_galv', (.36, .36, .345), .5, .75, spots=.45, scale=14., dust=.3)); brass = mat('brass', lambda: plain('yard_brass', (.42, .29, .12), .34, .9, spots=.4, scale=30.)); px, py = cx - .22, cy + D / 2 + .055
    tube('wash_pipe', [(px + .01, py, -.03), (px, py, .5), (px, py, 1.04), (px, py - .015, 1.075), (px, py - .05, 1.085), (px, py - .10, 1.085)], .0135, gal, C, 10); lathe('tap_body', [(.0, 0), (.017, 0), (.018, .02), (.014, .026), (.014, .05), (.0, .052)], 20, brass, C, loc=(px, py - .145, 1.068)); tube('tap_h', [(px, py - .095, 1.085), (px, py - .19, 1.085), (px, py - .212, 1.072), (px, py - .216, 1.040)], [.0115, .012, .011, .0115], brass, C, 10); tube('tap_t', [(px - .030, py - .145, 1.128), (px + .030, py - .145, 1.128)], .0045, brass, C); tube('tap_s', [(px, py - .145, 1.115), (px, py - .145, 1.13)], .005, brass, C)
    b = Buf(); wrap(b, (px, py, .92), (0, 0, 1), .0145, 7, .004, 3, 0, .05); b.obj('pipe_rag', M('plastic_blue'), C); box('pipe_strap', (.05, .02, .035), (px, py - .01, .62), mat=gal, c=C, bev=.004)
    # 台面：木搓衣板、透明皂、板刷、洗衣粉袋
    ob = grid('washboard', 1, 1, 14, 110, mat('wboard', lambda: ypbr('yard_wboard', 'raw_plank_wall', 1.9, tint=(.62, .55, .46), sat=.6, rough=(.45, .9), bump=.001, var=0, spots=.3)), C, lambda u, v: ((u - .5) * .20, (v - .5) * .50, .0045 * math.cos(v * .50 / .0155 * 6.283 + 1.1 * math.sin(math.pi * u)) if .12 < v < .86 and .07 < u < .93 else .004)); solidify(ob, .016, -1.); place(ob, (cx + .30, cy + .04, H + .035), (math.radians(17), .02, .07))
    box('soap', (.088, .054, .030), (cx + .515, cy - .17, H + .014), (0, 0, .5), mat('soap', lambda: (lambda t: (t.set(Base_Color=(.62, .42, .13, 1), Roughness=.42, Subsurface_Weight=.35, Subsurface_Radius=(.012, .006, .002)), t.mat)[1])(NT('yard_soap'))), C, bev=.012, seg=3); o = box('brush', (.145, .05, .018), (cx + .10 - .55 + .08, cy - .235, H + .045), (.1, .05, 1.3), Y('wood_raw'), C, bev=.006)
    # 盆、桶
    bas = lambda k: [(.0, .004), (.135 * k, .004), (.150 * k, .0), (.158 * k, .010), (.192 * k, .105), (.200 * k, .125), (.212 * k, .130), (.214 * k, .124), (.216 * k, .131), (.212 * k, .137), (.198 * k, .134), (.186 * k, .108), (.150 * k, .016), (.0, .012)]
    lathe('basin_red', bas(1.05), 64, mat('pred', lambda: m_oldplastic('yard_pred', (.36, .052, .045), (.46, .20, .16))), C, loc=(cx - .255, cy + .005, H - .150), rot=(.03, .02, 0)); lathe('basin_red_w', [(.0, .085), (.186, .085)], 40, mat('suds', lambda: (lambda t: (t.set(Base_Color=t.ramp(t.noise(t.coord('Object'), 40., 5., .7), (.42, (.18, .21, .23)), (.6, (.62, .64, .64))), Roughness=.2), t.mat)[1])(NT('yard_suds'))), C, loc=(cx - .255, cy + .005, H - .150))
    lathe('basin_blue', bas(1.16), 64, mat('pblue', lambda: m_oldplastic('yard_pblue', (.080, .150, .285), (.20, .27, .36))), C, loc=(-4.52, -2.02, .0), rot=(0, 0, 1.)); lathe('basin_blue_w', [(.0, .092), (.05, .092), (.10, .092), (.15, .092), (.200, .092)], 64, mat('washwater', m_washwater), C, loc=(-4.52, -2.02, 0))
    bk = [(.0, .012), (.105, .012), (.110, .0), (.114, .004), (.122, .06), (.125, .064), (.124, .070), (.142, .225), (.146, .232), (.147, .240), (.152, .272), (.156, .276), (.153, .281), (.148, .277), (.140, .232), (.116, .06), (.108, .018), (.0, .018)]; o = lathe('bucket', bk, 56, mat('zinc', lambda: plain('yard_zinc', (.33, .345, .35), .42, .8, spots=.5, scale=11., dust=.35, bump=.0004, bump_scale=60.)), C, loc=(-4.86, -2.20, 0), rot=(0, .01, .8)); hd = tube('bucket_h', [(-4.86 + .155 * math.cos(a) * math.cos(.5), -2.20 + .155 * math.cos(a) * math.sin(.5) - .10 * math.sin(a), .262 - .06 * math.sin(a) * 0 + .10 * math.sin(a)) for a in np.linspace(0, math.pi, 13)], .003, Y('iron_rust'), C)
    lathe('bucket_w', [(.0, .19), (.136, .19)], 32, bpy.data.materials.get('yard_vatwater') or M('iron_black'), C, loc=(-4.86, -2.20, 0))
    # 软水管：从龙头下来，随手扔在地上：几个大小不一的扁圈、两处死弯，一段压在蓝盆和凳脚底下，往菜地去
    P = [(px, py - .216, 1.035), (px - .01, py - .215, .98), (px + .05, py - .25, .86), (px + .16, py - .42, .80), (px + .30, py - .60, .74), (px + .42, py - .70, .45), (px + .52, py - .74, .12), (px + .64, py - .70, .012)]
    G = [(-4.78, -2.36), (-4.62, -2.62), (-4.28, -2.80), (-3.93, -2.72), (-3.74, -2.50), (-3.86, -2.30), (-4.20, -2.20), (-4.52, -2.10), (-4.70, -2.22), (-4.60, -2.44), (-4.30, -2.58), (-4.02, -2.55), (-3.95, -2.42), (-4.08, -2.33), (-4.38, -2.36), (-4.46, -2.50), (-4.30, -2.72), (-3.98, -2.90), (-3.66, -2.86), (-3.52, -2.98), (-3.55, -3.16), (-3.46, -3.36), (-3.62, -3.70), (-3.50, -4.02), (-3.58, -4.10), (-3.72, -4.42), (-3.55, -4.78), (-3.62, -5.15)]; lay = [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    P += [(x + q.normal(0, .010), y + q.normal(0, .010), .0095 + .0165 * l) for (x, y), l in zip(G, lay)]; r = [.0088] * len(P); k0 = len(P) - len(G); r[k0 + 24] = .0068; r[k0 + 8] = .0072
    tube('hose', P, r, mat('hose', lambda: plain('yard_hose', (.105, .190, .140), .46, spots=.45, scale=3.4, dust=.65, coat=.05, ao=.4)), C, 8)
def soft(P, m=5):
    """把几个控制点插成光滑曲线"""
    P = np.array([tuple(p) for p in P], float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, len(Q) - 2):
        for t in np.linspace(0, 1, m, endpoint=False): a, b, c, d = Q[i - 1:i + 3]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])
def build_mop(C):
    """拖把头朝上晾在西墙边；墙上两只钉子拉根绳，搭两块抹布"""
    q = rnd(171); b = Buf(); a, e = Vector((-5.93, -2.03, 0)), Vector((-6.335, -2.12, 1.24)); handle(b, a, e, .0135, .0125, 9, 0, .012); d = (e - a).normalized(); wrap(b, tuple(e - d * .02), tuple(d), .020, 6, .0022, 3, 2, .03)
    for i in range(64):
        p = e + Vector((q.normal(0, .012), q.normal(0, .016), q.uniform(-.01, .03))); an = q.uniform(-1.9, 1.9); L = q.uniform(.17, .30); o = Vector((abs(math.cos(an)) * .8 + .05, math.sin(an), 0)); r = q.uniform(.035, .085); P = [p, p + o * r * .7 + Vector((0, 0, .030 + q.uniform(-.01, .015))), p + o * r * 1.25 + Vector((0, 0, -.035)), p + o * (r * 1.15 + q.normal(0, .008)) + Vector((0, 0, -L * .6)), p + o * (r * 1.0 + q.normal(0, .015)) + Vector((q.normal(0, .008), q.normal(0, .008), -L))]; P = [Vector((max(v.x, -6.385), v.y, v.z)) for v in P]; P = soft(P, 6); P[:, :2] += np.outer(np.sin(np.linspace(0, q.uniform(2, 5), len(P)) + q.uniform(0, 6)) * np.linspace(0, 1, len(P)), q.normal(0, .007, 2)); P[:, 0] = np.maximum(P[:, 0], -6.385); V, F, UV = rod(P, np.interp(np.linspace(0, 1, len(P)), [0, .2, .8, 1], [.0042, .0066, .0062, .0044]) * q.uniform(.75, 1.2), 6, True, lambda t: 1. if abs(math.cos(t)) > .5 else .55, 14.); b.add(V, F, 1, UV, q.random())
    def m(): t = NT('yard_mop'); r = rnd_attr(t); p = t.coord('World'); n = t.noise(p, 40., 5., .65); col = t.ramp(r, (0., (.20, .19, .17)), (.45, (.30, .285, .25)), (.7, (.17, .19, .22)), (1., (.27, .20, .17))); col = t.mix(1., col, t.ramp(n, (.3, .55), (.7, 1.1)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=.95, Normal=t.bump(t.noise(p, 260., 3.), .0015, .8)); return t.mat
    b.obj('mop', [mat('handle', lambda: m_bamboo('yard_handle', (.30, .205, .115), (.20, .145, .09), (.36, .27, .17), .42)), mat('mop', m), Y('iron_rust')], C)
    y0, y1 = -1.22, -2.96; L = [(-6.372 + .010 * math.sin(t * 3.14), y0 + (y1 - y0) * t, 1.60 - .05 * t - .10 * 4 * t * (1 - t)) for t in np.linspace(0, 1, 16)]; tube('rag_rope', L, .0021, M('wire_white'), C); nl = Buf(); [nl.add(*(lambda R_: (R_[0], R_[1], 0, R_[2]))(rod([(-6.42, y, z), (-6.36, y, z + .006)], .0026, 6))) for y, z in ((y0, 1.60), (y1, 1.55))]; nl.obj('rag_nails', Y('iron_rust'), C)
    if os.path.exists(f'{T}/cloth_towel.npz'):
        z = np.load(f'{T}/cloth_towel.npz'); X = (z['rest'] if 'rest' in z else z['mean']).astype(float); c = X.mean(0); c[2] = X[:, 2].max() - .008; l = X - c; u, v = l @ np.array(AXV), l @ np.array(NRV); F = z['faces']; uv = z['uv']
        for k, (t, su, sz, col) in enumerate(((.30, .82, .92, ((.30, .27, .22), (.15, .15, .15))), (.63, -.95, .74, ((.17, .21, .25), (.27, .26, .24))))):
            y = y0 + (y1 - y0) * t; zz = 1.60 - .05 * t - .10 * 4 * t * (1 - t); V = np.stack([-6.352 + v * .42, y + u * su, zz + l[:, 2] * sz], 1); V[:, 0] = np.maximum(V[:, 0], -6.388); mesh_obj(f'rag{k}', V, F.tolist(), mat(f'rag{k}', lambda: m_rag(f'yard_rag{k}', *col)), C, True, uv[F].reshape(-1, 2))
def m_rag(name, a, b):
    """抹布：旧衣服剪的，格子洗得快没了，脏"""
    t = NT(name); uv = t.sep(t.coord('UV')); p = t.coord('World'); n = t.noise(p, 14., 6., .66); ck = t.math('MULTIPLY', t.rng(t.math('SINE', t.math('MULTIPLY', uv[0], 60.)), -.2, .2, 0., 1.), .5); ck = t.math('ADD', ck, t.math('MULTIPLY', t.rng(t.math('SINE', t.math('MULTIPLY', uv[1], 110.)), -.2, .2, 0., 1.), .5)); col = t.mix(t.math('MULTIPLY', ck, .55), a, b); col = t.mix(t.rng(n, .42, .7, 0., .7), col, (.11, .10, .085)); t.set(Base_Color=col, Roughness=.95, Normal=t.bump(n, .004, .6)); t.translucent(col, .18); return t.mat
def m_washwater():
    """洗过衣服的水：灰蓝浑浊，一侧浮着连成片的细泡，边缘散成零星小泡"""
    t = NT('yard_washwater'); o = t.coord('Object'); n = t.noise(o, 9., 5., .62); s = t.sep(o); side = t.math('ADD', t.math('MULTIPLY', s[0], 2.2), t.math('MULTIPLY', s[1], 1.6)); f = t.rng(t.math('ADD', n, side), .50, .72, 0., 1.); v = t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}, Vector=o, Scale=150.).outputs['Distance']; v2 = t.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}, Vector=o, Scale=330.).outputs['Distance']; cell = t.math('MULTIPLY', t.rng(v, 0., .10, 1., .45), t.rng(v2, 0., .12, 1., .7)); m = t.math('MULTIPLY', f, cell); col = t.mix(m, (.115, .140, .150), (.56, .59, .60)); t.set(Base_Color=col, Roughness=t.rng(f, 0., 1., .05, .38), Specular_IOR_Level=.5, Normal=t.bump(t.math('MULTIPLY', f, t.math('ADD', v, t.math('MULTIPLY', v2, .5))), .004, .7)); return t.mat
def m_oldplastic(name, a, b):
    """用了多年的塑料盆：晒得发粉发白，满是划痕，盆底一圈污"""
    t = NT(name); o = t.coord('Object'); n = t.noise(o, 6., 6., .62); col = t.mix(t.rng(n, .35, .7, 0., .8), a, b); sc = t.noise(t.map(o, (14., 160., 60.), rot=(.3, .2, .6)), 1., 4., .7); col = t.mix(t.rng(sc, .60, .70, 0., .45), col, tuple(min(.8, x * 1.8 + .08) for x in b)); d = t.noise(o, 19., 6., .7); z = t.sep(o)[2]; col = t.mix(t.math('ADD', t.rng(d, .52, .75, 0., .4), t.rng(z, .0, .05, .35, 0.), True), col, (.12, .105, .085)); t.set(Base_Color=col, Roughness=t.rng(sc, .4, .7, .38, .66), Specular_IOR_Level=.45); t.set(Normal=t.bump(sc, .0004, .6)); return t.mat
def m_washcem():
    t = NT('yard_washcem'); p = t.coord('World'); n = t.noise(p, 5., 7., .65); f = t.noise(p, 70., 5., .7); col = t.mix(t.rng(n, .32, .68, 0., 1.), (.17, .172, .165), (.30, .30, .285)); z = t.sep(p)[2]; ag = t.n('ShaderNodeTexVoronoi', Vector=p, Scale=170.).outputs['Color']; col = t.mix(.22, col, t.hsv(ag, .5, .12, .5)); w = t.noise(p, 3.2, 5., .6); wet = t.math('MULTIPLY', t.rng(w, .42, .60, 0., .85), t.rng(z, .35, .70, .35, 1.)); col = t.mix(wet, col, t.mix(1., col, (.42, .42, .40), 'MULTIPLY')); ms = t.noise(p, 9., 6., .7); col = t.mix(t.math('MULTIPLY', t.rng(ms, .52, .66, 0., .7), t.rng(z, .35, .74, 1., .15)), col, (.055, .068, .028)); t.set(Base_Color=col, Roughness=t.math('SUBTRACT', t.rng(f, .3, .7, .62, .9), t.math('MULTIPLY', wet, .42), True), Specular_IOR_Level=.4, Normal=t.bump(f, .0012, .7)); return t.mat
def build_wet(C):
    """地上的湿印：洗衣台下、衣服滴水的一溜。用透明层把底下的水泥压深、加一点水光，边缘慢慢化开。"""
    def m(name, sc, th, dark):
        t = NT(name); t.t.nodes.remove(t.bsdf); s = t.sep(t.coord('UV')); p = t.coord('World'); n = t.noise(p, sc, 7., .60); n2 = t.noise(p, sc * 6., 4., .6); q4 = lambda x: t.math('MULTIPLY', t.math('MULTIPLY', x, t.math('SUBTRACT', 1., x)), 4.); k = t.math('ADD', t.math('MULTIPLY', t.math('MULTIPLY', q4(s[0]), q4(s[1])), .55), t.math('SUBTRACT', t.math('ADD', t.math('MULTIPLY', n, .85), t.math('MULTIPLY', n2, .15)), .5)); a = t.rng(k, th, th + .30, 0., 1.); g = t.mix(a, (1, 1, 1), dark); tr = t.n('ShaderNodeBsdfTransparent', Color=g).outputs[0]; gl = t.n('ShaderNodeBsdfGlossy', Roughness=t.rng(n2, .3, .7, .10, .34)).outputs[0]; fr = t.n('ShaderNodeFresnel', IOR=1.33).outputs[0]; mx = t.t.nodes.new('ShaderNodeMixShader'); t.l(t.math('MULTIPLY', fr, t.rng(k, th + .10, th + .30, 0., .8)), mx.inputs[0]); t.l(tr, mx.inputs[1]); t.l(gl, mx.inputs[2]); t.l(mx.outputs[0], t.out.inputs['Surface']); return t.mat
    g = grid('wet_wash', 2.3, 1.7, 1, 1, mat('wet1', lambda: m('yard_wet1', 1.9, .16, (.60, .595, .585))), C); place(g, (-5.00, -1.95, .0045), (0, 0, .1)); g = grid('wet_line', 3.0, .8, 1, 1, mat('wet2', lambda: m('yard_wet2', 3.2, .24, (.70, .695, .69))), C); place(g, (-3.3, -3.42, .004), (0, 0, math.atan2(AXV.y, AXV.x)))

def build_bike(C, loc=(-6.13, -4.62, 0), rz=math.radians(-90), lean=.135):
    """旧二八大杠：黑漆掉得斑驳、镀铬生锈、链盒、后架、弹簧皮座、杆闸、双腿撑。局部坐标 +X 向前。"""
    q = rnd(121); e = empty('bike', loc, (0, 0, 0), C); e.matrix_world = Matrix.Translation(loc) @ rotm(0, 0, rz).to_4x4() @ rotm(lean, 0, 0).to_4x4(); blk, chrome, tyre, lea = (mat('bk_blk', lambda: m_bikepaint()), mat('bk_chr', lambda: ypbr('yard_bkchrome', 'rusty_metal_02', .35, tint=(.62, .55, .50), sat=.55, rough=(.25, .85), bump=.0006, var=.1)), mat('bk_tyre', lambda: plain('yard_bktyre', (.045, .042, .038), .85, spots=.4, scale=8., dust=.6)), mat('bk_lea', lambda: plain('yard_bklea', (.060, .034, .022), .45, spots=.5, scale=25., bump=.001, bump_scale=120., dust=.2)))
    b = Buf(); R = .335; ra, fa, bb = (-.490, 0, .356), (.655, 0, .356), (0, 0, .285); st, hb, ht = (-.192, 0, .800), (.497, 0, .745), (.452, 0, .872)
    def T_(p, r, mi=0, seg=8): V, F, UV = rod(p, r, seg); b.add(V, F, mi, UV, q.random())
    for p0, p1, r in ((bb, st, .0143), ((-.185, 0, .782), (.462, 0, .846), .0143), (bb, (.488, 0, .765), .0145), (hb, ht, .0175)): T_([p0, p1], r)
    for s in (-1, 1): T_([(-.02, s * .028, .285), (-.12, s * .036, .300), (ra[0], s * .058, ra[2])], .0095); T_([(-.186, s * .016, .785), (-.24, s * .036, .715), (ra[0], s * .058, ra[2])], .0075); T_([(.500, s * .030, .742), (.520, s * .046, .700), (.560, s * .048, .580), (.610, s * .050, .44), fa and (fa[0], s * .052, fa[2])], [.012, .012, .011, .0095, .0085])
    T_([(.492, -.040, .745), (.492, .040, .745)], .014)
    for cx in (ra[0], fa[0]):                                                 # 轮子
        n = 64; an = np.linspace(0, 6.28319, n + 1)[:-1]; ring = lambda rr, r, mi, sg=8: (lambda V, F: b.add(V, F, mi, [(0, 0)] * (4 * len(F)), q.random()))(*torus_mesh((cx, 0, .356), rr, r, n, sg)); ring(R + .002, .0185, 2, 10); ring(R - .019, .0105, 1, 6); T_([(cx, -.040, .356), (cx, .040, .356)], .017, 1, 12); T_([(cx, -.068, .356), (cx, .068, .356)], .0052, 1, 6)
        for k in range(36): a = 6.28319 * k / 36; s = 1 if k % 2 else -1; o = .55 * (1 if (k // 2) % 2 else -1); T_([(cx + .019 * math.cos(a + o * 2), s * .030, .356 + .019 * math.sin(a + o * 2)), (cx + (R - .021) * math.cos(a), 0, .356 + (R - .021) * math.sin(a))], .0010, 1, 3)
    for cx, a0, a1 in ((ra[0], -.25, 2.62), (fa[0], .55, 3.30)):                 # 挡泥板
        n = 30; V = []; F = []; UV = []; rr = .378
        for i in range(n + 1):
            a = a0 + (a1 - a0) * i / n if cx > 0 else math.pi - a1 + (a1 - a0) * i / n + .38
            for w, d in ((-.030, -.012), (-.020, -.002), (0, .003), (.020, -.002), (.030, -.012)): V.append((cx + (rr + d) * math.cos(a), w, .356 + (rr + d) * math.sin(a)))
        for i in range(n):
            for k in range(4): F.append((i * 5 + k, i * 5 + k + 1, (i + 1) * 5 + k + 1, (i + 1) * 5 + k)); UV += [(0, 0)] * 4
        b.add(V, F, 0, UV, .3)
        for s in (-1, 1): T_([(cx, s * .055, .356), (cx - .33 if cx < 0 else cx + .20, s * .030, .356 + (.17 if cx < 0 else .31))], .0022, 1, 5)
    # 链盒、曲柄、脚蹬
    n = 40; V = []; F = []; out = []
    for i in range(n + 1): t = i / n; x = ra[0] - .02 + (.11 - ra[0] + .02) * t; up = .052 + .062 * ss_(t, .55, .85) ; lo = .050 + .062 * ss_(t, .55, .85); cz = .356 + (.285 - .356) * ss_(t, 0., .95); cap = math.sqrt(max(0, 1 - max(0, (t - .88) / .12) ** 2)) * math.sqrt(max(0, 1 - max(0, (.06 - t) / .06) ** 2)); out.append((x, cz + up * cap, cz - lo * cap))
    for y in (-.052, -.074):
        for x, u, l in out: V += [(x, y, u), (x, y, l)]
    m = 2 * (n + 1)
    for i in range(n): F += [(m + 2 * i, m + 2 * i + 1, m + 2 * i + 3, m + 2 * i + 2), (2 * i, m + 2 * i, m + 2 * i + 2, 2 * i + 2), (2 * i + 1, 2 * i + 3, m + 2 * i + 3, m + 2 * i + 1)]
    b.add(V, F, 0, None, .5); ca = 2.2
    for s in (-1, 1): d = s; T_([(0, s * .078, .285), (d * .165 * math.cos(ca), s * .092, .285 + d * .165 * math.sin(ca))], .0085, 1, 6); px, pz = d * .165 * math.cos(ca), .285 + d * .165 * math.sin(ca); [T_([(px + o, s * .10, pz), (px + o, s * .185, pz)], .010, 2, 6) for o in (-.030, .030)]; T_([(px, s * .092, pz), (px, s * .185, pz)], .005, 1, 6)
    # 车把、杆闸、铃
    T_([(.452, 0, .87), (.432, 0, .955), (.428, 0, .985)], .0112, 1); T_([(.428, 0, .985), (.470, 0, .987)], .012, 1)
    for s in (-1, 1): T_([(.470, 0, .987), (.468, s * .07, .987), (.448, s * .17, 1.000), (.380, s * .262, 1.012), (.250, s * .285, .990), (.165, s * .288, .975)], .0110, 1); T_([(.285, s * .286, .995), (.150, s * .289, .972)], .0155, 2); T_([(.40, s * .235, .985), (.30, s * .262, .955), (.18, s * .268, .945)], .0038, 1, 5); T_([(.41, s * .22, .985), (.44, s * .05, .955), (.462, s * .012, .93), (.50, s * .012, .70)], .0026, 1, 5)
    # 座、座管、弹簧
    T_([(-.186, 0, .79), (-.212, 0, .895)], .0125, 1); V = []; F = []; nu, nv = 16, 12
    for i in range(nu + 1):
        t = i / nu; x = -.375 + .275 * t; w = .100 * (1 - ss_(t, .22, .80)) + .026 - .05 * max(0, .10 - t) * 4; zt = .945 + .022 * (1 - t) ** 2 + .010 * t * t - .012 * math.sin(math.pi * t)
        for j in range(nv + 1): a = -1.45 + 2.9 * j / nv; V.append((x, w * math.sin(a), zt - .048 * (1 - math.cos(a)) * 1.05))
    for i in range(nu):
        for j in range(nv): F.append((i * (nv + 1) + j, i * (nv + 1) + j + 1, (i + 1) * (nv + 1) + j + 1, (i + 1) * (nv + 1) + j))
    b.add(V, F, 3, None, .5)
    for s in (-1, 1): T_([(-.325 + .012 * math.cos(k * .9), s * .055 + .012 * math.sin(k * .9), .880 + .0021 * k) for k in range(28)], .0026, 1, 5); T_([(-.33, s * .055, .88), (-.21, s * .020, .872), (-.12, s * .008, .925)], .0036, 1, 5)
    # 后架、撑脚
    for s in (-1, 1): T_([(-.225, s * .035, .725), (-.30, s * .070, .742), (-.72, s * .072, .742), (-.755, s * .045, .742), (-.76, 0, .742)], .0050, 1, 6); T_([(-.60, s * .072, .742), (ra[0], s * .066, .37)], .0045, 1, 5); T_([(-.44, s * .072, .742), (ra[0], s * .066, .37)], .0045, 1, 5); T_([(ra[0], s * .066, .35), (ra[0] - .10, s * .085, .030), (ra[0] - .145, s * .088, .028)], .0062, 1, 6)
    for x in (-.32, -.42, -.52, -.62, -.71): T_([(x, -.070, .742), (x, .070, .742)], .0040, 1, 5)
    T_([(-.36, -.028, .755), (-.68, -.028, .760), (-.70, 0, .760), (-.68, .028, .760), (-.36, .028, .755)], .0035, 1, 5)
    o = b.obj('bike_m', [blk, chrome, tyre, lea], C, True, 50); parent(o, e); bell = lathe('bell', [(.026, .0), (.026, .006), (.022, .017), (.010, .025), (.0, .026)], 24, chrome, C, loc=(.395, -.215, 1.022)); parent(bell, e); return e
def ss_(x, a, b): t = min(1., max(0., (x - a) / (b - a))); return t * t * (3 - 2 * t)
def torus_mesh(c, R, r, n, s):
    V = []; F = []
    for i in range(n):
        a = 6.28319 * i / n
        for k in range(s): p = 6.28319 * k / s; V.append((c[0] + (R + r * math.cos(p)) * math.cos(a), c[1] + r * math.sin(p), c[2] + (R + r * math.cos(p)) * math.sin(a)))
    for i in range(n):
        for k in range(s): i2, k2 = (i + 1) % n, (k + 1) % s; F.append((i * s + k, i * s + k2, i2 * s + k2, i2 * s + k))
    return V, F
def m_bikepaint():
    t = NT('yard_bikeblk'); o = t.coord('Object'); n = t.noise(o, 16., 6., .66); f = t.rng(n, .56, .64, 0., 1.); col = t.mix(f, (.020, .021, .023), t.ramp(t.noise(o, 60., 4.), (.3, (.10, .042, .02)), (.7, (.20, .095, .045)))); d = t.noise(o, 5., 5., .6); col = t.mix(t.rng(d, .40, .75, 0., .45), col, (.21, .185, .15)); t.set(Base_Color=col, Roughness=t.math('ADD', t.rng(d, .3, .7, .25, .6), t.math('MULTIPLY', f, .35), True), Specular_IOR_Level=.5); return t.mat

def scallion(buf, x, y, z, H, q, n=6):
    """一丛小葱：空心圆叶，往外撇，尖上发黄、有折断的"""
    for i in range(n):
        a = q.uniform(0, 6.28); h = H * q.uniform(.65, 1.12); lean = q.uniform(.04, .26); P = []; brk = q.random() < .14; m = 7; r0 = q.uniform(.0022, .0036)
        for k in range(m + 1):
            t = k / m; out = lean * h * t ** 1.8 + (.35 * h * max(0, t - .6) if brk else 0); up = h * (t - .06 * t * t * lean * 6) - (h * 1.1 * max(0, t - .62) if brk else 0); P.append((x + .012 * math.cos(a) + out * math.cos(a), y + .012 * math.sin(a) + out * math.sin(a), z + up))
        V, F, UV = rod(P, r0 * np.interp(np.linspace(0, 1, m + 1), [0, .15, .6, 1], [.8, 1., .85, .12]), 6); buf.add(V, F, 0, [(u, v / h) for u, v in UV], q.random())
def m_scallion():
    t = NT('yard_scallion'); uv = t.sep(t.coord('UV')); r = rnd_attr(t); col = t.mix(r, (.075, .165, .050), (.125, .225, .065)); col = t.mix(t.rng(uv[1], 0., .16, 1., 0.), col, (.55, .60, .40)); col = t.mix(t.math('MULTIPLY', t.rng(uv[1], .74, 1., 0., 1.), t.rng(r, .25, .7, 0., 1.)), col, (.42, .34, .13)); t.set(Base_Color=col, Roughness=.42, Specular_IOR_Level=.45); t.translucent(t.mix(1., col, (1.3, 1.5, .8), 'MULTIPLY'), .30); return t.mat
def plant(name, idx, loc, rz, s, C):
    """从素材库里挑一株（素材文件里好几株排成一排，不能整组放）"""
    if bpy.data.collections.get('PH_' + name) is None: e = import_model(name, (0, 0, -50), c=C); e.hide_render = True
    ob = sorted([o for o in bpy.data.collections['PH_' + name].objects if o.type == 'MESH'], key=lambda o: o.name)[idx]; n = bpy.data.objects.new('p_' + name, ob.data); link(n, C); return place(n, loc, (0, 0, rz), s)
def build_pots(C):
    q = rnd(131); soil = Y('soil'); sc = Buf()
    def soilcap(x, y, z, r): lathe('pot_soil', [(.0, z + .012), (r * .5, z + .010), (r * .85, z + .004), (r, z - .004)], 24, soil, C, loc=(x, y, 0), wobble=.03, seed=int(x * 100))
    def fill(x, y, z, rx, ry, n, H, m=6):
        for _ in range(n): a, d = q.uniform(0, 6.28), math.sqrt(q.random()); scallion(sc, x + rx * d * math.cos(a), y + ry * d * math.sin(a), z, H * q.uniform(.75, 1.1), q, m)
    # 泡沫箱种葱
    fx, fy, frz = -4.30, -1.47, .10; foam = mat('foam', m_foam); e = empty('foam', (fx, fy, 0), (0, 0, frz), C); L, D, H, th = .50, .33, .25, .024
    for (sx, sy, x, y) in ((L, th, 0, -D / 2 + th / 2), (L, th, 0, D / 2 - th / 2), (th, D - 2 * th, -L / 2 + th / 2, 0), (th, D - 2 * th, L / 2 - th / 2, 0)): o = box('foam_w', (sx, sy, H), (x, y, H / 2), mat=foam, c=C, bev=.006, seg=2, cuts=5, wobble=.006, seed=int(x * 50 + y * 90)); parent(o, e)
    o = box('foam_s', (L - .04, D - .04, .02), (0, 0, H - .055), mat=soil, c=C, bev=0, cuts=8, wobble=.02, seed=4); parent(o, e); fill(fx, fy, H - .050, .19, .105, 26, .27)
    # 搪瓷盆、瓦盆、破脸盆
    en = [(.0, .006), (.095, .006), (.100, .0), (.108, .004), (.150, .070), (.165, .092), (.182, .098), (.188, .103), (.182, .106), (.164, .100), (.147, .076), (.104, .012), (.0, .012)]; em = mat('enamel', m_enamel)
    for x, y, k, n, hh in ((-3.80, -1.38, 1., 15, .22), (-5.55, -4.98, 1.12, 13, .24)): lathe('enamel_basin', [(r * k, z * k) for r, z in en], 56, em, C, loc=(x, y, .0), rot=(.02, .01, q.uniform(0, 6)), wobble=.01, seed=3); soilcap(x, y, .075 * k, .150 * k); fill(x, y, .085 * k, .11 * k, .11 * k, n, hh)
    clay = [(.0, .0), (.62, .0), (.66, .02), (.86, .80), (.88, .86), (1.0, .87), (1.02, .92), (1.0, 1.0), (.90, 1.0), (.86, .92), (.78, .80), (.58, .06), (.0, .05)]; pm = import_model
    for i, (x, y, r, h, pl, s) in enumerate(((-4.78, -1.28, .120, .20, 'periwinkle_plant', .8), (-6.12, -2.12, .105, .17, 'fern_02', .55), (-6.10, -1.86, .125, .21, 'periwinkle_plant', .95), (-6.05, -5.02, .115, .19, None, 0), (-5.88, -5.20, .095, .16, 'shrub_sorrel_01', .8), (-6.18, -5.28, .10, .15, None, 0))):
        lathe(f'pot{i}', [(a * r, b * h) for a, b in clay], 44, M('clay_pot') if i % 3 != 1 else mat('glaze', m_glaze), C, loc=(x, y, 0), rot=(q.normal(0, .02), q.normal(0, .02), q.uniform(0, 6)), wobble=.012, seed=i); soilcap(x, y, h * .84, r * .84)
        if pl and os.path.exists(f'{MODEL}/{pl}/{pl}.gltf'): [plant(pl, k_, (x + q.normal(0, .02), y + q.normal(0, .02), h * .84), q.uniform(0, 6), s * q.uniform(.85, 1.1), C) for k_ in {'periwinkle_plant': (3, 1), 'fern_02': (3,), 'shrub_sorrel_01': (4, 5, 3, 1)}[pl]]
        else: fill(x, y, h * .85, r * .5, r * .5, 5, .20, 5)
    sc.obj('scallions', mat('scallion', m_scallion), C)
def m_foam():
    t = NT('yard_foam'); p = t.coord('World'); n = t.noise(p, 7., 6., .65); v = t.n('ShaderNodeTexVoronoi', Vector=p, Scale=230.).outputs['Distance']; z = t.sep(p)[2]; col = t.mix(t.rng(n, .35, .7, 0., 1.), (.70, .70, .665), (.52, .50, .43)); col = t.mix(t.rng(t.math('ADD', z, t.math('MULTIPLY', n, .12)), .05, .20, .75, 0.), col, (.20, .165, .11)); col = t.mix(t.rng(t.noise(p, 22., 5., .7), .60, .72, 0., .6), col, (.16, .17, .10)); t.set(Base_Color=col, Roughness=.72, Specular_IOR_Level=.4, Normal=t.bump(v, .0014, .7)); t.translucent(col, .06); return t.mat
def m_enamel():
    """白搪瓷盆：蓝边，外壁一圈褪色红花的影子，磕掉瓷的地方发黑发锈"""
    t = NT('yard_enamel'); o = t.coord('Object'); uv = t.sep(t.coord('UV')); n = t.noise(o, 13., 6., .66); col = t.mix(t.rng(t.noise(o, 5., 5.), .35, .7, 0., .7), (.70, .69, .635), (.55, .52, .43)); rim = t.rng(t.math('ABSOLUTE', t.math('SUBTRACT', uv[1], .505)), .035, .045, 1., 0.); col = t.mix(rim, col, (.045, .085, .23)); fl = t.noise(t.map(t.coord('UV'), (13., 9., 1.)), 1., 1., .4); col = t.mix(t.math('MULTIPLY', t.rng(fl, .60, .66, 0., .7), t.math('MULTIPLY', t.rng(uv[1], .24, .28, 0., 1.), t.rng(uv[1], .38, .42, 1., 0.))), col, (.45, .06, .055)); chip = t.rng(n, .635, .66, 0., 1.); col = t.mix(chip, col, t.ramp(t.noise(o, 60., 3.), (.35, (.022, .018, .016)), (.65, (.15, .062, .025)))); t.set(Base_Color=col, Roughness=t.rng(chip, 0., 1., .16, .85), Specular_IOR_Level=.5, Coat_Weight=.2); return t.mat

def build_middle(C):
    """院子中间：小板凳、竹扫帚、倒扣的竹筐、一双塑料拖鞋"""
    q = rnd(141); m = mat('bench', lambda: Y('wood_grey')); e = empty('stool', (-4.02, -2.46, 0), (0, 0, 1.15), C); o = box('stool_top', (.33, .17, .026), (0, 0, .208), (0, .015, 0), m, C, bev=.008, seg=3, cuts=3, wobble=.004, seed=2); parent(o, e)
    for sx in (-1, 1): o = box('stool_leg', (.024, .150, .20), (sx * .115, 0, .100), (0, sx * -.10, 0), m, C, bev=.004, cuts=2, wobble=.003, seed=sx + 5); parent(o, e)
    o = box('stool_bar', (.23, .022, .034), (0, 0, .150), mat=m, c=C, bev=.004); parent(o, e)
    broom(C, (5.24, -4.36, .02), (5.70, -4.28, 1.62), 3); basket(C, (-3.92, -4.98, 0), .235, .33, 7)
    for i, (x, y, r) in enumerate(((-4.62, -2.52, .5), (-4.49, -2.60, .85))): slipper(C, (x, y, .0), r, i)
def broom(C, foot, top, seed):
    """竹扫帚：竹枝扎的大扫把，头朝下，散开、磨歪了"""
    q = rnd(seed); a, b = Vector(foot), Vector(top); d = (b - a).normalized(); bf = Buf(); nk = a + d * .74; bamboo(bf, tuple(nk - d * .16), top, .0145, .0125, .3, 9, .006, seed); s = d.orthogonal().normalized(); s = Vector((-d.y * .2, 1, 0)); s = (s - d * s.dot(d)).normalized(); u = d.cross(s)
    for i in range(120): w = q.normal(0, .42); v = q.normal(0, .16); L = .74 * q.uniform(.72, 1.06) * (1 - .10 * abs(w)); st = nk + s * w * .035 + u * v * .035 + d * q.uniform(-.02, .10); e1 = nk - d * L + s * (w * .30 + .05) + u * v * .22; e1.z = max(e1.z, .004 + q.uniform(0, .01)); mid = st.lerp(e1, .5) + s * w * .02 + Vector(q.normal(0, .010, 3)); V, F, UV = rod([tuple(st), tuple(mid), tuple(e1)], [.0026, .0019, .0008], 4, False); bf.add(V, F, 1, UV, q.random()); [bf.add(*(lambda R_: (R_[0], R_[1], 1, R_[2]))(rod([tuple(mid.lerp(e1, k)), tuple(mid.lerp(e1, min(1, k + .35)) + Vector(q.normal(0, .018, 3)))], [.0013, .0006], 3, False)), q.random()) for k in q.uniform(.0, .75, 3)]
    for k, w in ((0., .030), (.10, .034), (.20, .040)): c = nk - d * k; wrap(bf, tuple(c), tuple(d), w, 4, .0018, seed + int(k * 50), 2, .014)
    bf.obj('broom', [mat('bamboo', m_bamboo), mat('twigb', lambda: m_bamboo('yard_twigb', (.25, .185, .10), (.15, .11, .065), (.32, .25, .15), .65)), Y('iron_rust')], C)
def basket(C, loc, R, H, seed, flip=True):
    """竹箩筐倒扣在地上：竖篾二十四根，横篾一圈圈压一挑一"""
    q = rnd(seed); b = Buf(); ns = 30; rows = 30; pr = lambda t: R * (.80 + .20 * math.sin(min(1, t * 1.25) * math.pi / 2)); wm = mat('weave', lambda: m_bamboo('yard_weave'))
    for i in range(ns): a = 6.2832 * i / ns; P = [(pr(t) * math.cos(a), pr(t) * math.sin(a), H * (1 - t) if flip else H * t) for t in np.linspace(0, 1, 8)]; slat(b, P[0], P[-1], .012, .0016, (math.cos(a), math.sin(a), 0), q)
    for r in range(rows):
        t = (r + .5) / rows; n = ns * 2; V = []; F = []; UV = []; w = H / rows * .92; r0 = q.uniform(0, 1)
        for i in range(n + 1): a = 6.2832 * i / n; o = .0042 * (1 if (i // 1 + (r % 2) * 2) % 4 < 2 else -1) * (0 if i % 2 else 1); rr = pr(t) + o + .003 * math.sin(3 * a + r * .1); z = H * (1 - t) if flip else H * t; V += [(rr * math.cos(a), rr * math.sin(a), z - w / 2 + .0015 * math.sin(a * 5 + r)), (rr * math.cos(a), rr * math.sin(a), z + w / 2 + .0015 * math.sin(a * 5 + r))]
        for i in range(n): F.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1)); UV += [(0, i * .05), (0, i * .05 + .05), (1, i * .05 + .05), (1, i * .05)]
        b.add(V, F, 0, UV, r0)
    for rr, z in ((pr(1.) + .004, .006), (pr(1.) + .002, .020), (pr(0.) - .004, H - .004)): V, F = torus_mesh((0, 0, 0), rr, .006, 48, 7); b.add([(x, z_, z + y) for x, y, z_ in V], F, 0, None, q.random())
    n = 26; V = [(0, 0, H - .012)] + [(pr(0) * .98 * math.cos(6.2832 * i / n), pr(0) * .98 * math.sin(6.2832 * i / n), H - .004) for i in range(n)]; b.add(V, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], 0, None, .4); o = b.obj('basket', wm, C); place(o, loc, (.02, -.015, q.uniform(0, 6))); return o
def slipper(C, loc, rz, k):
    m = mat('slipper', lambda: plain('yard_slipper', (.10, .19, .30), .55, spots=.3, dust=.45)); s = [(-.125, .030), (-.10, .038), (-.04, .036), (.03, .042), (.09, .046), (.125, .036), (.140, .0), (.125, -.036), (.09, -.046), (.03, -.038), (-.04, -.032), (-.10, -.036), (-.125, -.028), (-.135, 0)]; bm = bmesh.new(); f = bm.faces.new([bm.verts.new((x, y * (1 if k else -1), .004)) for x, y in (s if k else s[::-1])]); r = bmesh.ops.extrude_face_region(bm, geom=[f]); bmesh.ops.translate(bm, vec=(0, 0, .020), verts=[v for v in r['geom'] if isinstance(v, bmesh.types.BMVert)]); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); o = from_bm('slipper', bm, m, C, True); bevel(o, .005, 2); place(o, loc, (0, 0, rz)); g = grid('slipper_up', 1, 1, 10, 14, m, C, lambda u, v: (.015 + u * .078, (v - .5) * .098, .020 + .040 * math.sin(math.pi * v) ** .6 * (1 - .25 * u))); solidify(g, .003); parent(g, o)

# ====================================================================== 组装
def safe(fn, *a):
    try: return fn(*a)
    except Exception:
        import traceback; traceback.print_exc(); print('Error yard:', fn.__name__, flush=True)
def gz(x, y):
    """泥地高度，用 ground 模块的；它还没好就按 -3 厘米"""
    try: from mod_ground import ground_z; return float(ground_z(float(x), float(y)))
    except Exception: return -.03 if y < -4.6 else 0.
def seated(fn, C, pts, off=(0, 0)):
    """建完以后整组落到 pts 里最低的地面高度上（泥地不平，东西要坐实）"""
    old = set(o.name for o in C.objects); safe(fn, C); dz = min(gz(x, y) for x, y in pts)
    for o in C.objects:
        if o.name not in old and o.parent is None: o.location.z += dz; o.location.x += off[0]; o.location.y += off[1]
def build():
    C = coll('yard')
    for w in WALLS: safe(build_wall, w, C)
    for f in (build_cap, build_gate, build_line, build_cloths, build_wood, build_tarp, build_trays, build_chair, build_vats, build_wash, build_wet, build_bike, build_pots, build_middle, build_mop, build_litter, build_junk): safe(f, C)
    seated(build_coop, C, ((5.75, -7.5), (5.75, -6.8), (6.2, -7.1)), (0, -2.08)); safe(build_tools, C); seated(build_wallhang, C, ((5.02, -3.1),)); seated(build_eastjunk, C, ((5.9, -8.0), (6.1, -8.6), (5.9, -9.0), (5.7, -7.6)))

