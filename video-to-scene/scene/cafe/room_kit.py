"""room 的小工具：材质、贴纸、合并、朝向。"""
import json
from lib.core import *
from lib import pbr, light as LT
T = 'cafe/tex/room/'; N = 'rm_'; D90 = math.pi / 2; H = 2.75; DZ = 1.20
LOOK = {'W': D90, 'N': 0., 'E': -D90, 'S': math.pi}      # 站在屋里朝这个方向看的那面墙；本地 x 往右、z 往上、−y 朝自己
def at(x, y, z, side, r=0.): return Matrix.Translation((x, y, z)) @ Matrix.Rotation(LOOK[side] + r, 4, 'Z')
_J = {}
def atlas(k):
    if k not in _J: _J[k] = json.load(open(f'{ROOT}/scene/{T}{k}.json'))
    return _J[k]
C = lambda: coll('room')
def srgb(r, g, b): f = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4; return tuple(f(v / 255) for v in (r, g, b))
SOL = dict(doorf=((176, 176, 172), .34, 'scratch'), card=((236, 214, 120), .4, 'plastic'), sticky=((240, 220, 100), .85, 'paper'), pinkn=((240, 160, 170), .85, 'paper'), cream=((214, 206, 184), .45, 'plastic'), white=((222, 220, 212), .4, 'plastic'), grid=((214, 208, 190), .5, 'scratch'), black=((22, 22, 23), .5, 'plastic'), void=((8, 8, 8), .9, 'dust'), rubber=((30, 29, 28), .75, 'dust'), grey=((128, 128, 126), .5, 'plastic'), red=((150, 24, 20), .35, 'scratch'), blue=((40, 92, 160), .4, 'plastic'), green=((40, 120, 70), .4, 'plastic'), yellow=((226, 176, 46), .4, 'plastic'), pink=((226, 120, 150), .4, 'plastic'), amber=((150, 74, 26), .25, 'plastic'), paperw=((228, 224, 212), .8, 'paper'), brownp=((168, 132, 90), .85, 'paper'), rag=((120, 112, 104), .95, 'weave'), bucket=((176, 40, 44), .4, 'plastic'), trash=((60, 78, 110), .45, 'plastic'), jade=((90, 130, 90), .4, 'plastic'))
def M(n):
    if n == 'enam': return pbr.own(N + n, T + 'enamel', 2.)
    if n == 'enamc': return pbr.own(N + n, T + 'enamel', 2., tint=(.92, .88, .76))
    if n == 'soff': return pbr.own(N + n, T + 'soff', 2.4)
    if n.startswith('wall_'): return pbr.own(N + n, T + n, tint=(.838, .878, 1.))      # 黄底饱和降了四分之一
    if n == 'tiles': return pbr.own(N + n, T + n, tint=(.68, .68, .665))
    if n == 'ceil': return pbr.own(N + n, T + n, tint=(.62, .575, .50))
    if n == 'dado': return pbr.own(N + n, T + n, tint=(.90, .94, 1.))
    if n in ('wall_W0', 'wall_W1', 'wall_W2', 'wall_N', 'wall_S', 'wall_E0', 'wall_E1', 'dado', 'tiles', 'ceil', 'column', 'post', 'goods', 'counter'): return pbr.own(N + n, T + n)
    if n == 'postL': return pbr.own('SH_rm_post', T + 'post')
    if n == 'grime': return pbr.own(N + 'grime', T + 'grime', alpha=True, nor=0.)
    if n == 'beam': return pbr.own(N + 'beam', T + 'dado', 2.44, tint=(.60, .56, .58))
    if n == 'trim': return pbr.own(N + 'trim', T + 'dado', 2.44, tint=(.72, .68, .70), nor=.3)
    if n == 'wood': return pbr.pbr(N + 'wood', 'bamboo_veneer', 1.2, (.62, .50, .40), rough=.75)
    if n == 'glass': return pbr.glass('GL_rm', (.93, .97, .95), .02)
    if n == 'glassd': return pbr.glass('GL_rm_door', (.90, .96, .93), .0, dirt=f'{ROOT}/scene/{T}smear', tile=2.)
    if n == 'acry': return pbr.glass('GL_rm_acry', (.96, .97, .97), .05)
    if n == 'jug': m = pbr.solid('SH_rm_jug', srgb(140, 178, 206), .10, 'plastic', coat=.5); m['through'] = .55; return m
    if n == 'steel': return pbr.solid(N + 'steel', srgb(190, 190, 188), .32, 'brushed', .4, metal=1.)
    if n == 'alu': return pbr.solid(N + 'alu', srgb(196, 196, 194), .42, 'brushed', .4, metal=1.)
    if n == 'chrome': return pbr.solid(N + 'chrome', srgb(205, 205, 205), .18, 'metal', .3, metal=1.)
    if n == 'dome': return pbr.solid(N + 'dome', (.012, .012, .014), .06, 'plastic', coat=.4)
    c, r, w = SOL[n]; return pbr.solid(N + n, srgb(*c), r, w)
def liq(n, c, r=.12): return pbr.solid(N + 'lq_' + n, srgb(*c), r, 'plastic', coat=.5)
def recuv(ob, r):      # 把 0–1 的 UV 挤进图集里那一格
    l = ob.data.uv_layers[0].data; a = np.empty(len(l) * 2, 'f'); l.foreach_get('uv', a); a = a.reshape(-1, 2); a[:, 0] = r[0] + (r[2] - r[0]) * a[:, 0]; a[:, 1] = r[1] + (r[3] - r[1]) * a[:, 1]; l.foreach_set('uv', a.ravel()); return ob
def put(ob, m4):
    ob.matrix_world = m4 @ ob.matrix_basis; return ob
def bx(n, x0, y0, z0, x1, y1, z1, mat, bev=.002, c=None, **k):
    o = box(N + n, (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), mat=M(mat) if isinstance(mat, str) else mat, c=c or C(), bev=bev, **k)
    if mat in ('enam', 'enamc'): ubox(o, 2., (hash_(n) % 7 / 7 + x0 * .31, (z0 + z1) / 4))      # 铁壳的脏从地面算起，别半腰上断开
    return o
def kbx(n, x0, y0, z0, x1, y1, z1, bev=.003, **k):
    """吧台的木板：竖面的贴图按离地高度对（踢脚黑印落在 z=0），台面只取上半张干净的"""
    o = bx(n, x0, y0, z0, x1, y1, z1, 'counter', bev, **k); L = o.location; me = o.data; l = me.uv_layers[0].data; h = hash_(n) % 7 / 7
    for p in me.polygons:
        a = [abs(q) for q in p.normal]; ax = a.index(max(a))
        for i in p.loop_indices: v = me.vertices[me.loops[i].vertex_index].co + L; l[i].uv = (v.y / 2 + h, v.z / 1.2) if ax == 0 else (v.x / 2 + h, v.z / 1.2) if ax == 1 else (v.x / 2 + h, .42 + (v.y - y0) / 1.2)
    return o
def grp(n, obs, m4=None):
    bpy.context.view_layer.update(); g = join([o for o in obs if o], N + n)
    if m4 is not None: g.matrix_world = m4
    return g
_n = [0]
def paper(key, m4, s=1., curl=None, wave=.0018, lift=0., rot=0., mat='post', at_='post', nx=7, ny=8, ck=1.):
    """贴一张纸。m4 是墙上的位置（中心），s 缩放，curl 哪几个角翘：'tl tr bl br b'，lift 离墙，rot 歪几度"""
    r = atlas(at_)[key]; w, h = r[4] * s, r[5] * s; _n[0] += 1; i = _n[0]; cu = (curl or '').split(); L = .0012 + (i % 5) * .0005 + lift; sd = i * 3.7
    def f(u, v):
        x, z = (u - .5) * w, (v - .5) * h; d = L + wave * (.5 + .5 * noise.noise(Vector((x * 5 + sd, z * 5, sd)))) * 2
        for q in cu:
            if q == 'b': d += .030 * ck * max(0, 1 - v / .22) ** 2; continue
            a, b = (u if 'l' in q else 1 - u) * w, (v if 'b' in q else 1 - v) * h; t = max(0, 1 - (a + b) / (.32 * min(w, h) + .03)); d += .050 * ck * t ** 1.7 * min(1.4, min(w, h) / .3)
        return (x, -d, z)
    g = recuv(grid(f'{N}p_{key}_{i}', w, h, nx, ny, M(mat), C(), f), r); g.matrix_world = m4 @ Matrix.Rotation(math.radians(rot), 4, 'Y'); return g
def label(key, m4, w, h, at_='post', mat=None, both=False):      # 平板贴图
    g = recuv(grid(f'{N}l_{key}', w, h, 1, 1, mat or M(at_), C(), plane='XZ', smooth=False), atlas(at_)[key]); g.matrix_world = m4; return g
def cut(key, i, nx, ny):      # 图集某一张里再切一格，i 从左上数
    r = atlas('post')[key]; x, y = i % nx, i // nx; w, h = (r[2] - r[0]) / nx, (r[3] - r[1]) / ny; return (r[0] + x * w, r[3] - (y + 1) * h, r[0] + (x + 1) * w, r[3] - y * h)
def emitatlas(name, st, key='post'): return pbr.emit('EM_rm_' + name, (1, 1, 1), st, f'{ROOT}/scene/{T}{key}_base.jpg')
