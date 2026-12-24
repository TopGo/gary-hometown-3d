"""ground：院子的水泥地、泥地、杂草、落叶、菜地。
给别人用：ground_z(x, y) 地面高度（水泥地约 0，泥地 ±4 厘米，菜垄高 0.12）；y_edge(x) 水泥地南边断口的 y。
贴图和网格是 scene/work/ground/ 里的脚本合成的（surf/layout/compose 地面，plants/litter/protos 植物碎屑，place 撒点），这里只负责读进来、上材质、撒实例。"""
from lib.core import *
from lib import mats; from lib.mats import M, NT, pbr, plain
T = OWN + '/ground/'; _C = {}; _MT = {}
def _npz(f, k):
    if (f, k) not in _C: _C[f, k] = np.load(T + f)[k]
    return _C[f, k]
def ground_z(x, y):
    """院子里任意一点的地面高度（米）。x、y 可以是数，也可以是 numpy 数组。"""
    H = _npz('geo.npz', 'height'); s = np.isscalar(x) and np.isscalar(y); u = np.clip((np.asarray(x, 'f8') + 6.6) / .01, 0, H.shape[1] - 1.001); v = np.clip((np.asarray(y, 'f8') + 9.7) / .01, 0, H.shape[0] - 1.001); i = np.floor(u).astype(int); j = np.floor(v).astype(int); a = u - i; b = v - j
    z = H[j, i] * (1 - a) * (1 - b) + H[j, i + 1] * a * (1 - b) + H[j + 1, i] * (1 - a) * b + H[j + 1, i + 1] * a * b; return float(z) if s else z
def y_edge(x): e = _npz('geo.npz', 'edge'); r = np.interp(x, e[:, 0], e[:, 1]); return float(r) if np.isscalar(x) else r
# ---------------------------------------------------------------- 快速建网格
def quick(name, V, loops, starts, mat, c=None, uv=None, col=None, mi=None, smooth=True, loopuv=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, 'f4').ravel()); me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', np.asarray(loops, 'i4')); me.polygons.add(len(starts)); me.polygons.foreach_set('loop_start', np.asarray(starts, 'i4'))
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, 'f4')[loops].ravel())
    if col is not None: me.attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.asarray(col, 'f4').ravel())
    for m in (mat if isinstance(mat, (list, tuple)) else [mat]): me.materials.append(m)
    if mi is not None: me.polygons.foreach_set('material_index', np.asarray(mi, 'i4'))
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.full(len(starts), smooth)); ob = bpy.data.objects.new(name, me)
    return link(ob, c) if c else ob
def sheet(name, A, rect, mat, C, keep=None):
    """规则格子 A[ny,nx,3] → 网格；rect 是贴图对应的世界范围；keep 是 (ny-1,nx-1) 的布尔遮罩"""
    ny, nx = A.shape[:2]; k = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]); F = np.stack([k, k + 1, k + nx + 1, k + nx], -1); F = F[keep] if keep is not None else F.reshape(-1, 4); us = np.unique(F); mp = np.zeros(ny * nx, 'i4'); mp[us] = np.arange(len(us)); V = A.reshape(-1, 3)[us]; x0, x1, y0, y1 = rect
    return quick(name, V, mp[F].ravel(), np.arange(len(F)) * 4, mat, C, np.stack([(V[:, 0] - x0) / (x1 - x0), (V[:, 1] - y0) / (y1 - y0)], -1))
# ---------------------------------------------------------------- 材质
TILE = {'far0n': (-6.6, 0, -5.2, -.7), 'far0s': (-6.6, 0, -9.7, -5.2), 'far1n': (0, 6.6, -5.2, -.7), 'far1s': (0, 6.6, -9.7, -5.2), 'close0': (-1.5, .35, -6., -4.15), 'close1': (.35, 2.2, -6., -4.15), 'door': (-1.5, 2.2, -4.15, -.85)}
def m_tile(nm):
    """一块地面贴图：颜色、粗糙度、细节高度（16 位，±10 毫米）"""
    if nm in _MT: return _MT[nm]
    t = NT('gnd_' + nm); _MT[nm] = t.mat; uv = t.coord('UV'); f = lambda s, d: t.tex(T + nm + s, uv, d, box=False, ext='EXTEND'); col = f('_col.jpg', False)
    if nm == 'far0s':          # 菜垄的陡边：俯视贴图会拉丝，换成三面投影的泥（只管菜地这一块，别的地方会在断口边描出黑边）
        p = t.coord('World'); z = t.sep(t.n('ShaderNodeNewGeometry').outputs['True Normal'])[2]; sd = t.mix(1., t.hsv(t.tex(f'{TEX}/farm_soil/diff.jpg', t.map(p, 1 / 1.3)), .5, .45, 1.), (1.12, 1.22, 1.34), 'MULTIPLY'); col = t.mix(t.rng(z, .72, .90, .92, 0.), col, sd)
    t.set(Base_Color=col, Roughness=f('_rough.jpg', True), Specular_IOR_Level=.4, Normal=t.bump(f('_disp.png', True), .02, 1.)); return t.mat
def _vary(t, col, h=.018, v=.16):
    """每个实例颜色略有不同"""
    r = t.objrand(); r2 = t.math('FRACT', t.math('MULTIPLY', r, 37.7)); return t.n('ShaderNodeHueSaturation', Color=col, Hue=t.rng(r, 0, 1, .5 - h, .5 + h), Saturation=t.rng(r2, 0, 1, .85, 1.1), Value=t.rng(t.math('FRACT', t.math('MULTIPLY', r, 91.3)), 0, 1, 1 - v, 1 + v)).outputs[0]
def m_plant(atlas=False):
    t = NT('gnd_leaf' if atlas else 'gnd_blade'); a = t.n('ShaderNodeAttribute', {'attribute_name': 'Col'}); col = a.outputs['Color']; uv = t.coord('UV')
    if atlas: x = t.tex(T + 'atlas.jpg', uv, box=False); col = t.mix(1., x, col, 'MULTIPLY'); t.set(Normal=t.bump(t.n('ShaderNodeRGBToBW', Color=x).outputs[0], .0009, .7))
    else: s = t.n('ShaderNodeTexWave', {'bands_direction': 'X'}, Vector=uv, Scale=1.6, Distortion=.4).outputs[1]; col = t.mix(1., col, t.ramp(s, (0, .86), (1, 1.06)), 'MULTIPLY')
    col = _vary(t, col); t.set(Base_Color=col, Roughness=t.rng(t.noise(t.coord('Object'), 60., 2.), .3, .7, .40, .62) if not atlas else .54, Specular_IOR_Level=.36); tr = t.mix(1., t.hsv(col, .493, 1.12, 1.55), (1.05, 1.08, .72), 'MULTIPLY'); return t.translucent(tr, t.math('MULTIPLY', a.outputs['Alpha'], 1.)).mat
def m_solid():
    """石子、土块、瓦片、枝条：顶点色加细颗粒"""
    t = NT('gnd_solid'); a = t.n('ShaderNodeAttribute', {'attribute_name': 'Col'}).outputs['Color']; p = t.coord('World'); n = t.noise(p, 420., 4., .7); g = t.noise(p, 1500., 2., .6); col = t.mix(1., _vary(t, a, .01, .2), t.ramp(t.math('ADD', t.math('MULTIPLY', n, .6), t.math('MULTIPLY', g, .4)), (.28, .66), (.52, .98), (.72, 1.3)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=.88, Specular_IOR_Level=.35, Normal=t.bump(n, .0012, .8)); return t.mat
def m_stone():
    """石板、砖、断下来的水泥块：顶点色 × 扫描水泥的细纹，边上带泥"""
    t = NT('gnd_stone'); a = t.n('ShaderNodeAttribute', {'attribute_name': 'Col'}); p = t.coord('Object'); d = f'{TEX}/scuffed_cement/'; x = t.hsv(t.tex(d + 'diff.jpg', t.map(p, 1.6)), .5, .3, 1.); k = t.mix(1., x, (4.6, 4.9, 5.6), 'MULTIPLY'); n = t.noise(p, 55., 6., .7); g = t.noise(p, 420., 3., .7)
    col = t.mix(1., a.outputs['Color'], k, 'MULTIPLY'); col = t.mix(1., col, t.ramp(n, (.25, .62), (.55, 1.), (.8, 1.22)), 'MULTIPLY'); col = t.mix(1., col, t.ramp(g, (.3, .78), (.7, 1.16)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .62, .92), Specular_IOR_Level=.4, Normal=t.bump(t.math('ADD', t.math('MULTIPLY', n, .7), t.math('MULTIPLY', g, .3)), .0022, 1.)); return t.mat
def m_cliff():
    t = NT('gnd_cliff'); p = t.coord('World'); n = t.noise(p, 34., 7., .65); g = t.noise(p, 260., 3., .6); z = t.sep(p)[2]; col = t.mix(t.ramp(n, (.35, 0), (.65, 1)), (.135, .124, .104), (.235, .22, .19)); col = t.mix(1., col, t.ramp(g, (.3, .6), (.7, 1.25)), 'MULTIPLY'); col = t.mix(t.rng(z, -.045, -.012, .85, .0), col, (.115, .092, .066)); t.set(Base_Color=col, Roughness=.93, Normal=t.bump(t.math('ADD', n, t.math('MULTIPLY', g, .4)), .006, 1.)); return t.mat
# ---------------------------------------------------------------- 地面
def ground(C):
    gx = lambda k: _npz('geo.npz', k); A = gx('soil_far').copy(); d = A[..., 1] - y_edge(A[..., 0]); q = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((d - a) / (b - a), 0, 1)); A[..., 2] += .055 * (q(.010, .034) - q(.032, .064)).astype('f4')          # 远处格子粗，泥要多伸进水泥底下三厘米再往下钻，不然边上露一道缝
    cx, cy = (A[:-1, :-1] + A[1:, 1:])[..., 0] / 2, (A[:-1, :-1] + A[1:, 1:])[..., 1] / 2; keep = (cy < y_edge(cx) + .10) & ~((cx > -1.5) & (cx < 2.2) & (cy > -6.))
    for nm in ('far0n', 'far0s', 'far1n', 'far1s'):
        r = TILE[nm]
        k = keep & (cx > r[0]) & (cx < r[1]) & (cy > r[2]) & (cy < r[3]); m = m_tile(nm)
        if k.any(): sheet('soil_' + nm, A, r, m, C, k)
        if nm.endswith('n'): sheet('slab_' + nm, gx('slab_farw' if nm[3] == '0' else 'slab_fare'), r, m, C)
    for nm, k in (('close0', 0), ('close1', 1)):
        r = TILE[nm]; m = m_tile(nm); hf = lambda A: A[:, k * (A.shape[1] // 2):A.shape[1] if k else A.shape[1] // 2 + 1]; A = hf(gx('soil_close')); c = (A[:-1, :-1] + A[1:, 1:]) / 2; sheet('soil_' + nm, A, r, m, C, c[..., 1] < y_edge(c[..., 0]) + .06); sheet('slab_' + nm, hf(gx('slab_close')), r, m, C)
    sheet('slab_door', gx('slab_door'), TILE['door'], m_tile('door'), C); sheet('slab_cliff', gx('cliff')[::-1], (0, 1, 0, 1), m_cliff(), C)
SWAY = {'foxtail': (.034, .8), 'eleusine': (.009, 1.), 'digitaria': (.010, .9), 'scallion': (.020, .9), 'garlic': (.018, .8), 'trifol': (.048, .7), 'pod': (.032, .5), 'luffaleaf': (.05, .7), 'luffaflower': (.05, .9), 'cockscomb': (.012, .7), 'balsam': (.014, .8), 'rose': (.02, .7), 'fern': (.03, .8), 'pakchoi': (.006, .8)}
def sway(ob, amp, f):
    """早上的微风：只看帧号，每株相位不同，一阵一阵"""
    ng = ob.modifiers['scatter'].node_group; N = ng.nodes.new; L = ng.links.new; iop = next(n for n in ng.nodes if n.bl_idname == 'GeometryNodeInstanceOnPoints'); go = next(n for n in ng.nodes if n.bl_idname == 'NodeGroupOutput')
    def mt(op, *a):
        m = N('ShaderNodeMath'); m.operation = op
        for i, v in enumerate(a):
            if hasattr(v, 'node'): L(v, m.inputs[i])
            else: m.inputs[i].default_value = v
        return m.outputs[0]
    sec = N('GeometryNodeInputSceneTime').outputs['Seconds']; sp = N('ShaderNodeSeparateXYZ'); L(N('GeometryNodeInputPosition').outputs[0], sp.inputs[0]); rv = N('FunctionNodeRandomValue'); rv.data_type = 'FLOAT'; vi = [i for i in rv.inputs if i.type == 'VALUE']; vi[0].default_value = 0.; vi[1].default_value = 6.283; r = next(o for o in rv.outputs if o.type == 'VALUE'); x, y = sp.outputs[0], sp.outputs[1]
    w = lambda k, a, b, ph: mt('SINE', mt('ADD', mt('ADD', mt('MULTIPLY', sec, 6.2832 * f * k), mt('MULTIPLY', x, a)), mt('ADD', mt('MULTIPLY', y, b), ph))); g = mt('ADD', .62, mt('MULTIPLY', .5, mt('SINE', mt('ADD', mt('MULTIPLY', sec, 1.45), mt('ADD', mt('MULTIPLY', x, .55), mt('MULTIPLY', y, -.4))))))
    A = mt('MULTIPLY', g, amp); c = N('ShaderNodeCombineXYZ'); L(mt('MULTIPLY', A, mt('ADD', w(1., 2.1, 1.3, r), mt('MULTIPLY', .4, w(2.3, 3., .7, mt('MULTIPLY', r, 3.))))), c.inputs[0]); L(mt('MULTIPLY', A, w(1.31, 1.2, 2.4, mt('MULTIPLY', r, 5.))), c.inputs[1]); e = N('FunctionNodeEulerToRotation'); L(c.outputs[0], e.inputs[0])
    ri = N('GeometryNodeRotateInstances'); L(iop.outputs[0], ri.inputs['Instances']); L(e.outputs[0], ri.inputs['Rotation']); ri.inputs['Local Space'].default_value = True           # 绕每株自己的根转；False 会绕世界原点转，远处的叶子会飞起来
    L(ri.outputs[0], go.inputs[0])
def protos():
    z = np.load(T + 'protos.npz'); ms = [m_plant(), m_plant(True), m_solid()]; st = [m_stone()] * 3; out = {}
    for f in z.files:
        s, i, k = f.split('/'); out.setdefault(s, {}).setdefault(int(i), {})[k] = z[f]
    return {s: [quick(f'gp_{s}_{i:02d}', d['v'], d['l'], d['s'], st if s in ('brick', 'chunk') else ms, None, d['u'], d['c'], d['m'], s not in ('rubble', 'brickbit', 'tile', 'chunk')) for i, d in sorted(v.items())] for s, v in out.items() if s != 'step'}, out['step']
LEAFN = ['m09', 'm11', 'm10', 'm02', 'm08', 'm06', 'm04', 'm00', 'm03', 'm05', 'm07', 'm01']
def m_fallen(nm, MT):
    """枯柿叶：用树模块画的叶脉、焦边、斑的遮罩，颜色换成褐、灰褐、半烂的黑褐。tone 属性给定色号，没有就按实例随机"""
    k = 'fallen_' + nm
    if k in _MT: return _MT[k]
    t = NT('gnd_' + k); _MT[k] = t.mat; uv = t.coord('UV'); vein, agef, rank, nec, _ = MT.packed(t, f'{MT.D}/leaf_{nm}_a.png', uv); hgt, mot, trn, rim, _ = MT.packed(t, f'{MT.D}/leaf_{nm}_b.png', uv); tn = t.n('ShaderNodeAttribute', {'attribute_name': 'tone'}).outputs['Fac']; r = t.objrand(); k = t.math('ADD', tn, t.math('MULTIPLY', r, t.math('LESS_THAN', tn, .0005)))
    k = t.math('ADD', k, t.math('ADD', t.math('MULTIPLY', t.math('SUBTRACT', agef, .5), .30), t.math('MULTIPLY', t.math('SUBTRACT', mot, .5), .28)), True); col = t.ramp(k, (0., (.118, .068, .038)), (.20, (.180, .112, .064)), (.40, (.212, .156, .106)), (.58, (.150, .108, .076)), (.76, (.088, .060, .041)), (.90, (.055, .038, .027)), (1., (.230, .132, .050)))
    col = t.mix(t.math('MULTIPLY', vein, .5), col, t.mix(1., col, (1.6, 1.5, 1.35), 'MULTIPLY')); col = t.mix(t.math('MULTIPLY', MT.step(t, nec, .42, .06), .7), col, (.050, .033, .023)); col = t.mix(t.math('MULTIPLY', MT.step(t, rank, .34, .02), .8), col, (.034, .023, .017)); bk = t.n('ShaderNodeNewGeometry').outputs['Backfacing']; col = t.mix(t.math('MULTIPLY', bk, .7), col, t.mix(.35, t.mix(1., col, (1.35, 1.38, 1.4), 'MULTIPLY'), (.20, .165, .125))); d = t.noise(t.coord('World'), 90., 5., .65); col = t.mix(t.rng(d, .52, .72, 0., .55), col, (.150, .122, .086))      # 沾的泥
    t.set(Base_Color=col, Roughness=t.rng(mot, .2, .8, .58, .80), Specular_IOR_Level=.30, Normal=t.bump(hgt, .0012, .9)); t.translucent(t.mix(1., col, (1.3, .95, .6), 'MULTIPLY'), .10); return t.mat
def leaf_flat(MT, nm, lod, cu, sd):
    """把挂在树上的叶形压平：去掉下垂的大弯，留叶脉的起伏，再给一点干卷；翘起不超过一厘米"""
    z = np.load(f'{MT.D}/leaf_{nm}_{lod}.npz'); v = z['v'].astype('f8').copy(); x, y = v[:, 0], v[:, 1]; A = np.c_[np.ones(len(v)), x, y, x * x, x * y, y * y, y ** 3, x * x * y]; v[:, 2] -= A @ np.linalg.lstsq(A, v[:, 2], rcond=None)[0]; g = np.random.default_rng(900 + sd); c = (y.min() + y.max()) / 2; L = y.max() - y.min(); xm = (x.min() + x.max()) / 2; v[:, 0] -= xm; v[:, 1] -= c; u = v[:, 0] / max(np.abs(v[:, 0]).max(), 1e-6); t = v[:, 1] / L * 2; p = g.uniform(0, 6, 5)
    v[:, 2] = np.clip(v[:, 2], -.003, .003) * .6 + cu * (.0062 * u * u * (1 + .4 * t * np.sin(p[0])) + .0040 * t * t * g.choice([1., 1., -.4]) + .0022 * u * np.sin(t * 3.1 + p[1])) + .0011 * np.sin(u * 3.4 + t * 4.2 + p[2]) * (.5 + cu); v[:, 0] *= 1 - .10 * cu * np.abs(u)
    if g.random() < .38: v[:, 2] *= -1; v[:, 0] *= -1; F = z['f'][:, ::1]       # 背面朝上
    else: F = z['f']
    v[:, 2] -= np.quantile(v[:, 2], .10); return v, F, z['uv'], z['pet'], u, t, p
def fallen(own, C):
    """镜头里的落叶一片片贴着地面铺（颜色、层次、埋多深都在 place.npz 的 leaves 里），返回给远处实例用的低面数叶子"""
    try: import mod_tree as MT; MT.D; MT.packed
    except Exception as e: print('NOTE ground 用自己的落叶：', repr(e)); return own
    for i, (x, y, yw, sc, tn, ly, bu, cu) in enumerate(_npz('place.npz', 'leaves').astype('f8')):
        nm = LEAFN[(i * 5 + 3) % 12]; v, F, uv, pet, u, t, p = leaf_flat(MT, nm, 'hi', cu, i); bright = tn > 1.5; g = np.random.default_rng(300 + i); keep = np.ones(len(F), bool)
        if not bright and g.random() < .5:             # 撕掉一块、缺一角
            for _ in range(g.integers(1, 3)): a = g.uniform(0, 6.28); cx, cy = v[F[:, 0], 0], v[F[:, 0], 1]; s = cx * math.cos(a) + cy * math.sin(a); w = -cx * math.sin(a) + cy * math.cos(a); keep &= s < s.max() - g.uniform(.006, .034) + .0035 * np.sin(w * 420 + p[0]) + .0018 * np.sin(w * 1130 + p[1])
        F = F[keep]; us = np.unique(F[F >= 0]); mp = np.full(len(v), -1); mp[us] = np.arange(len(us)); F = np.where(F >= 0, mp[F], -1); v = v[us] * sc; uv, pet, u, t = uv[us], pet[us], u[us], t[us]; ca, sa = math.cos(yw), math.sin(yw); X = x + v[:, 0] * ca - v[:, 1] * sa; Y = y + v[:, 0] * sa + v[:, 1] * ca; e = .012; G0 = (ground_z(X, Y) * 2 + ground_z(X + e, Y) + ground_z(X - e, Y) + ground_z(X, Y + e) + ground_z(X, Y - e)) / 6; on = y > y_edge(x)
        sk = 0. if on else bu * .0075 * np.clip(.35 + .9 * (u * math.cos(p[3]) + t * math.sin(p[3])), 0, 1.3); Z = G0 + v[:, 2] + .0010 + .0020 * ly + (0 if on else .0012) - sk; q = F[:, 3] >= 0; ln = np.where(q, 4, 3); lp = F.ravel()[F.ravel() >= 0]; mat = (bpy.data.materials.get('leaf_dry_' + nm) or MT.mat_leaf(nm, True)) if bright else m_fallen(nm, MT)
        ob = quick(f'gnd_leaf_{i:02d}', np.c_[X, Y, Z], lp, np.r_[0, np.cumsum(ln)[:-1]], mat, C, uv); MT.attr(ob.data, 'pet', pet); MT.attr(ob.data, 'tone', np.full(len(X), max(.001, tn), 'f4'))
    out = []
    for k in range(12): nm = LEAFN[k]; v, F, uv, pet, *_ = leaf_flat(MT, nm, 'lo', [.2, .6, .9, .1, .4, .7, .3, .8, .5, .15, .3, .5][k], 60 + k); q = F[:, 3] >= 0; ln = np.where(q, 4, 3); ob = quick(f'gp_fallen_{k:02d}', v + [0, 0, .001], F.ravel()[F.ravel() >= 0], np.r_[0, np.cumsum(ln)[:-1]], (bpy.data.materials.get('leaf_dry_' + nm) or MT.mat_leaf(nm, True)) if k >= 10 else m_fallen(nm, MT), None, uv); MT.attr(ob.data, 'pet', pet); out.append(ob)
    return out
def strew(C):
    pr, step = protos(); z = np.load(T + 'place.npz')
    for (x, y, h), r, i in zip(z['step/p'], z['step/r'], z['step/k']):          # 垫脚的石板和砖：顶面颜色就画在地面贴图上，泥和石头接得上
        d = step[int(i)]; close = y + d['v'][:, 1].min() > TILE['close0'][2] and y + d['v'][:, 1].max() < TILE['close0'][3]; ob = quick(f'gnd_step{i}', d['v'], d['l'], d['s'], M('concrete_out'), C); bm = bmesh.new(); bm.from_mesh(ob.data)
        for co, no in (((TILE['close0'][1] - x if close else -x, 0, 0), (1, 0, 0)), ((0, TILE['far0n'][2] - y, 0), (0, 1, 0))): bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no)      # 跨图块的切开，各用各的图
        uv = bm.loops.layers.uv.new('UVMap'); ob.data.materials.clear(); used = []
        for f in bm.faces:
            q = f.calc_center_median(); nm = next(n for n in (('close0', 'close1') if close else ('far0n', 'far0s', 'far1n', 'far1s')) if TILE[n][0] <= q.x + x <= TILE[n][1] and TILE[n][2] <= q.y + y <= TILE[n][3]); a = TILE[nm]; used += [nm] if nm not in used else []; f.material_index = used.index(nm); f.smooth = True
            for l in f.loops: l[uv].uv = ((l.vert.co.x + x - a[0]) / (a[1] - a[0]), (l.vert.co.y + y - a[2]) / (a[3] - a[2]))
        bm.to_mesh(ob.data); bm.free(); [ob.data.materials.append(m_tile(n)) for n in used]; place(ob, (x, y, h), r)
    pr['kaki'] = fallen(pr['kaki'], C)
    for s, obs in pr.items():
        if s + '/p' not in z.files: continue
        ob = scatter('gs_' + s, obs, z[s + '/p'], C, z[s + '/r'], z[s + '/s']); ob.data.attributes['pick'].data.foreach_set('value', z[s + '/k'])
        if s in SWAY: sway(ob, *SWAY[s])
def props(C):
    """破脸盆（种着小葱）、插在地里的小锄头"""
    en = plain('gnd_enamel', (.60, .60, .55), .22, spots=.25, scale=14., coat=.3, dust=.35, ao=.5); x, y = -2.08, -5.72; z = ground_z(x, y) - .012
    b = lathe('gnd_basin', [(.0, .004), (.115, .004), (.128, .010), (.150, .055), (.172, .098), (.192, .104), (.194, .107), (.190, .109), (.170, .103), (.147, .058), (.124, .014), (.0, .010)], 56, en, C, wobble=.018, seed=4, loc=(x, y, z), rot=(.05, -.03, .4))
    rm = lathe('gnd_basin_rim', [(.1915, .1035), (.1955, .107), (.1915, .1105)], 56, plain('gnd_enamel_blue', (.018, .045, .14), .3, spots=.4, scale=20.), C, wobble=.018, seed=4, loc=(x, y, z), rot=(.05, -.03, .4)); r = random.Random(3)
    grid('gnd_basin_soil', .31, .31, 26, 26, M('soil'), C, fn=lambda u, v: ((lambda a, q: (q * math.cos(a), q * math.sin(a), .070 + .010 * noise.noise(Vector((q * 30 * math.cos(a), q * 30 * math.sin(a), 2.))) - .008 * (q / .155) ** 2))(u * 2 * math.pi, v * .156))).matrix_world = Matrix.Identity(4)
    s = bpy.data.objects['gnd_basin_soil']; place(s, (x, y, z), (.05, -.03, .4))
    for i in range(11): a = r.uniform(0, 6.28); q = .11 * math.sqrt(r.random()); o = dup(bpy.data.objects[f'gp_scallion_{i % 7:02d}'], (x + q * math.cos(a), y + q * math.sin(a), z + .068), (r.uniform(-.15, .15), r.uniform(-.15, .15), r.uniform(0, 6)), r.uniform(.75, 1.), C, 'gnd_basin_onion')
    hx, hy = -2.98, -6.80; hz = ground_z(hx, hy); d = Vector((.42, .30, .86)).normalized(); tube('gnd_hoe_handle', [Vector((hx, hy, hz + .035)) + d * t + Vector((.006 * math.sin(t * 5), .005 * math.cos(t * 4), 0)) for t in np.linspace(0, 1.02, 14)], [.0135 + .0015 * math.sin(k) for k in range(13)] + [.0105], plain('gnd_handle', (.150, .112, .074), .55, spots=.5, scale=26., bump=.0008, bump_scale=70., dust=.2), C, res=10)
    bl = box('gnd_hoe_blade', (.105, .004, .165), (0, 0, -.06), mat=M('iron_rust'), c=C, bev=.0015, cuts=4, wobble=.004, seed=2); q = Vector((-.55, -.2, 0)).normalized(); bl.matrix_world = Matrix.Translation((hx - .01, hy - .005, hz + .045)) @ q.to_track_quat('Y', 'Z').to_matrix().to_4x4() @ Matrix.Rotation(.45, 4, 'X') @ Matrix.Translation((0, 0, -.02))
def build():
    C = coll('ground'); ground(C); strew(C); props(C)
