"""材质库。真实感的原则：没有一处是纯色、没有一处粗糙度是常数；颜色别太饱和（反照率 0.04–0.8 之间）；脏在凹处和下部，亮在边角和常摸的地方。"""
import bpy, os, math
from .core import TEX, OWN

_img = {}
def img(path, data=False):
    k = (path, data)
    if k not in _img or _img[k].name not in bpy.data.images:
        im = bpy.data.images.load(path, check_existing=not data)
        im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; _img[k] = im
    return _img[k]

class NT:
    """节点小助手：t=NT('名字'); a=t.n('ShaderNodeTexNoise', Scale=5); t.l(a,'Fac',t.bsdf,'Roughness')"""
    def __init__(s, name):
        s.mat = bpy.data.materials.new(name); s.mat.use_nodes = True; s.t = s.mat.node_tree; s.t.nodes.clear()
        s.out = s.t.nodes.new('ShaderNodeOutputMaterial'); s.bsdf = s.t.nodes.new('ShaderNodeBsdfPrincipled'); s.t.links.new(s.bsdf.outputs[0], s.out.inputs['Surface'])
        s._obj = None
    def n(s, ty, _p=None, **inp):
        x = s.t.nodes.new(ty)
        for k, v in (_p or {}).items(): setattr(x, k, v)
        for k, v in inp.items():
            k = k.replace('_', ' ')
            if hasattr(v, 'node'): s.t.links.new(v, x.inputs[k])
            else: x.inputs[k].default_value = v
        return x
    def l(s, a, b):
        """连线：a 输出 socket，b 输入 socket"""
        s.t.links.new(a, b)
    def set(s, **inp):
        for k, v in inp.items():
            k = k.replace('_', ' ')
            if hasattr(v, 'node'): s.t.links.new(v, s.bsdf.inputs[k])
            else: s.bsdf.inputs[k].default_value = v
        return s
    # 常用小件 -----------------------------------------------------------
    def coord(s, kind='Object'):
        if kind == 'World': return s.n('ShaderNodeNewGeometry').outputs['Position']
        return s.n('ShaderNodeTexCoord').outputs[kind]
    def map(s, vec, scale=1., rot=(0, 0, 0), loc=(0, 0, 0)):
        sc = (scale,) * 3 if isinstance(scale, (int, float)) else scale
        return s.n('ShaderNodeMapping', Vector=vec, Scale=sc, Rotation=rot, Location=loc).outputs[0]
    def noise(s, vec, scale=5., detail=6., rough=.55, dist=0.):
        return s.n('ShaderNodeTexNoise', Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist).outputs[0]
    def ramp(s, fac, *stops):
        """stops: (位置, 灰度 或 (r,g,b))"""
        r = s.n('ShaderNodeValToRGB', Fac=fac); e = r.color_ramp.elements
        while len(e) > len(stops): e.remove(e[-1])
        while len(e) < len(stops): e.new(1.)
        for el, (p, c) in zip(e, stops):
            el.position = p; el.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c[:3], 1)
        return r.outputs[0]
    def mix(s, fac, a, b, mode='MIX'):
        """颜色混合；a、b 可以是颜色元组或 socket"""
        m = s.t.nodes.new('ShaderNodeMix'); m.data_type = 'RGBA'; m.blend_type = mode; m.clamp_factor = True
        for i, v in ((0, fac), (6, a), (7, b)):
            if hasattr(v, 'node'): s.t.links.new(v, m.inputs[i])
            elif i == 0: m.inputs[0].default_value = v
            else: m.inputs[i].default_value = (*v[:3], 1) if hasattr(v, '__len__') else (v, v, v, 1)
        return m.outputs[2]
    def math(s, op, a, b=0., clamp=False):
        m = s.t.nodes.new('ShaderNodeMath'); m.operation = op; m.use_clamp = clamp
        for sock, v in ((m.inputs[0], a), (m.inputs[1], b)):
            if hasattr(v, 'node'): s.t.links.new(v, sock)
            else: sock.default_value = v
        return m.outputs[0]
    def rng(s, v, a0, a1, b0, b1):
        """把 v 从 [a0,a1] 线性映到 [b0,b1]，两头截断"""
        return s.n('ShaderNodeMapRange', Value=v, From_Min=a0, From_Max=a1, To_Min=b0, To_Max=b1).outputs[0]
    def sep(s, vec): return s.n('ShaderNodeSeparateXYZ', Vector=vec).outputs
    def objrand(s): return s.n('ShaderNodeObjectInfo').outputs['Random']
    def hsv(s, col, h=.5, sat=1., v=1.):
        return s.n('ShaderNodeHueSaturation', Color=col, Hue=h, Saturation=sat, Value=v).outputs[0]
    def tex(s, path, vec, data=False, box=True, blend=.25, ext='REPEAT'):
        x = s.t.nodes.new('ShaderNodeTexImage'); x.image = img(path, data); x.extension = ext
        if box: x.projection = 'BOX'; x.projection_blend = blend
        s.t.links.new(vec, x.inputs[0]); return x.outputs[0]
    def bump(s, h, dist=.002, strength=1., normal=None):
        b = s.t.nodes.new('ShaderNodeBump'); b.inputs['Strength'].default_value = strength; b.inputs['Distance'].default_value = dist
        s.t.links.new(h, b.inputs['Height'])
        if normal is not None: s.t.links.new(normal, b.inputs['Normal'])
        return b.outputs[0]
    def translucent(s, col, mix=.4, normal=None):
        """布、纸、叶子的透光：和主材质混合。mix 是透光比例。"""
        tr = s.t.nodes.new('ShaderNodeBsdfTranslucent'); mx = s.t.nodes.new('ShaderNodeMixShader')
        if hasattr(col, 'node'): s.t.links.new(col, tr.inputs[0])
        else: tr.inputs[0].default_value = (*col[:3], 1)
        if normal is not None: s.t.links.new(normal, tr.inputs['Normal'])
        if hasattr(mix, 'node'): s.t.links.new(mix, mx.inputs[0])
        else: mx.inputs[0].default_value = mix
        s.t.links.new(s.bsdf.outputs[0], mx.inputs[1]); s.t.links.new(tr.outputs[0], mx.inputs[2]); s.t.links.new(mx.outputs[0], s.out.inputs['Surface']); return s

def _find(tex, short):
    for e in ('jpg', 'png', 'exr'):
        p = f'{TEX}/{tex}/{short}.{e}'
        if os.path.exists(p): return p
    return None

def pbr(name, tex, size=1.5, tint=None, sat=1., val=1., hue=.5, rough=(0., 1.), bump=.004, coord='Object', uv=False, rot=(0, 0, 0), stretch=(1, 1, 1),
        var=.12, spots=.15, dust=0., grime=None, ao=0., coat=0.):
    """扫描贴图材质（盒式投影，不用展 UV；uv=True 改用 UV）。
    size: 一张贴图铺多少米；tint: 乘色；rough: 把粗糙度重映射到这个区间；bump: 凹凸高度（米）；
    var: 每个物体随机明暗；spots: 大块不均匀明暗；dust: 朝上的面积灰 0–1；grime=(z0,z1,(r,g,b),强度): 世界高度 z0 往上到 z1 渐退的脏；ao: 缝里的脏 0–1"""
    t = NT(name); v = t.coord('UV' if uv else coord); sc = tuple(k / size for k in stretch); m = t.map(v, sc, rot)
    box = not uv
    col = t.tex(_find(tex, 'diff'), m, box=box)
    col = t.hsv(col, hue, sat, val)
    if tint: col = t.mix(1., col, tint, 'MULTIPLY')
    pos = t.coord('World')
    if spots:
        n = t.noise(pos, .9, 5., .6); col = t.mix(1., col, t.ramp(n, (.3, 1 - spots * 1.6), (.7, 1 + 0.)), 'MULTIPLY')
    if var:
        r = t.objrand(); k = t.rng(r, 0, 1, 1 - var, 1 + var); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
    p = _find(tex, 'rough'); ro = t.tex(p, m, True, box) if p else t.noise(pos, 6.)
    ro = t.rng(ro, 0, 1, rough[0], rough[1])
    rn = t.noise(pos, 3.1, 4.); ro = t.math('ADD', ro, t.rng(rn, .3, .7, -.08, .08), True)
    if ao: col = _ao(t, col, ao)
    if grime:
        z0, z1, gc, gs = grime; z = t.sep(pos)[2]; nz = t.noise(pos, 2.2, 6., .65)
        f = t.rng(t.math('ADD', z, t.rng(nz, .3, .7, -.25 * (z1 - z0), .25 * (z1 - z0))), z0, z1, gs, 0.)
        col = t.mix(f, col, t.mix(1., col, gc, 'MULTIPLY'))
    if dust: col, ro = _dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro)
    d = _find(tex, 'disp')
    if d and bump: t.set(Normal=t.bump(t.tex(d, m, True, box), bump, 1.))
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.25)
    return t.mat

def _dust(t, col, ro, amt, dc=(.45, .41, .35)):
    nz = t.sep(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]; n = t.noise(t.coord('World'), 7., 6., .6)
    f = t.math('MULTIPLY', t.rng(nz, .35, .95, 0., amt), t.rng(n, .3, .65, .35, 1.)); return t.mix(f, col, dc), t.math('ADD', ro, t.math('MULTIPLY', f, .35), True)

def _ao(t, col, amt, dist=.06):
    a = t.n('ShaderNodeAmbientOcclusion', {'samples': 4, 'only_local': False}, Distance=dist).outputs['AO']
    return t.mix(t.rng(a, .35, .95, amt, 0.), col, t.mix(1., col, (.32, .27, .21), 'MULTIPLY'))

def plain(name, color, rough=.5, metal=0., var=.08, spots=.12, scale=4., bump=0., bump_scale=60., dust=0., ao=0., spec=.5, coat=0., sheen=0., trans=0., ior=1.45):
    """单色底材质（搪瓷、塑料、漆、铁），自带明暗斑和粗糙度起伏。"""
    t = NT(name); pos = t.coord('Object'); n = t.noise(pos, scale, 6., .6)
    col = t.mix(1., color, t.ramp(n, (.3, 1 - spots), (.7, 1.)), 'MULTIPLY')
    if var:
        k = t.rng(t.objrand(), 0, 1, 1 - var, 1 + var); col = t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
    ro = t.rng(t.noise(pos, scale * 2.3, 5.), .3, .7, max(0, rough - .1), min(1, rough + .1))
    if ao: col = _ao(t, col, ao)
    if dust: col, ro = _dust(t, col, ro, dust)
    t.set(Base_Color=col, Roughness=ro, Metallic=metal, IOR=ior, Specular_IOR_Level=spec)
    if coat: t.set(Coat_Weight=coat, Coat_Roughness=.12)
    if sheen: t.set(Sheen_Weight=sheen, Sheen_Roughness=.5)
    if trans: t.set(Transmission_Weight=trans)
    if bump: t.set(Normal=t.bump(t.noise(pos, bump_scale, 4.), bump, 1.))
    return t.mat

def picture(name, path, rough=.6, uv=True, alpha=False, trans=0., bump=0., bump_tex=None, spec=.3, age=0.):
    """把一张自己画的图贴在 UV 上（对联、奖状、挂历、门牌、报纸、花布）。trans>0 时纸/布透光；age 加旧黄和斑。"""
    t = NT(name); uvc = t.coord('UV'); x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(path); t.l(uvc, x.inputs[0]); col = x.outputs[0]
    if age:
        n = t.noise(t.coord('Object'), 5., 7., .65); col = t.mix(t.rng(n, .35, .75, 0., age), col, t.mix(1., col, (.78, .62, .38), 'MULTIPLY'))
    t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=spec)
    if alpha: t.set(Alpha=x.outputs['Alpha'])
    if bump: t.set(Normal=t.bump(t.noise(t.coord('Object'), 40., 3.), bump, 1.))
    if trans: t.translucent(col, trans)
    return t.mat

def glass(name='glass', tint=(1, 1, 1), rough=.0, dirt=.15, thin=True):
    """窗玻璃：thin=True 用薄片近似（透明+反射），不会挡住阳光、不出焦散噪点；带一层灰。"""
    t = NT(name); t.t.nodes.remove(t.bsdf)
    lw = t.t.nodes.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; fr = t.math('ADD', .045, t.math('MULTIPLY', .955, t.math('POWER', lw.outputs[1], 5.)), True)   # Schlick，正反面一样；别用 Fresnel 节点，背面会当全反射把窗光挡掉
    tr = t.n('ShaderNodeBsdfTransparent', Color=(*tint, 1)).outputs[0]
    gl = t.n('ShaderNodeBsdfGlossy', Roughness=.02).outputs[0]; df = t.n('ShaderNodeBsdfDiffuse', Color=(.5, .47, .42, 1)).outputs[0]
    def mx(f, a, b):
        m = t.t.nodes.new('ShaderNodeMixShader')
        if hasattr(f, 'node'): t.l(f, m.inputs[0])
        else: m.inputs[0].default_value = f
        t.l(a, m.inputs[1]); t.l(b, m.inputs[2]); return m.outputs[0]
    s1 = mx(t.math('MULTIPLY', fr, 1.6, True), tr, gl); n = t.noise(t.coord('Object'), 6., 8., .7)
    t.l(mx(t.rng(n, .35, .8, dirt * .25, dirt), s1, df), t.out.inputs['Surface']); return t.mat

def liquid_glass(name='tumbler', tint=(1, 1, 1), rough=0.):
    """有厚度的玻璃杯、瓶子（真折射）。"""
    t = NT(name); t.set(Base_Color=(*tint, 1), Roughness=rough, Transmission_Weight=1., IOR=1.5); return t.mat

def cloth(name, color=None, path=None, trans=.35, size=.4, weave=1200., rough=.9, sheen=.15, wrinkle=.0, tex=None):
    """布。color 纯色 / path 自己画的花纹(UV) / tex Poly Haven 织物。trans 透光比例（晾在太阳里的布 0.35–0.5）。"""
    t = NT(name)
    if path: x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(path); t.l(t.coord('UV'), x.inputs[0]); col = x.outputs[0]
    elif tex: col = t.tex(_find(tex, 'diff'), t.map(t.coord('UV'), 1 / size), box=False); col = t.mix(1., col, color, 'MULTIPLY') if color else col
    else: n = t.noise(t.coord('Object'), 8., 6., .6); col = t.mix(1., color, t.ramp(n, (.3, .82), (.7, 1.)), 'MULTIPLY')
    t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=.2, Sheen_Weight=sheen)
    w = t.n('ShaderNodeTexWave', Vector=t.coord('UV'), Scale=weave / 6.28, Distortion=.5).outputs[1]; t.set(Normal=t.bump(w, .0002, .6))
    if trans: t.translucent(col, trans)
    return t.mat

def leaf(name, path=None, color=(.09, .2, .03), trans_color=(.35, .55, .06), trans=.45, rough=.42, uv=True):
    """叶子：正面偏蜡质反光，背光时透出黄绿。path 是带透明通道的叶片贴图。"""
    t = NT(name)
    if path: x = t.t.nodes.new('ShaderNodeTexImage'); x.image = img(path); t.l(t.coord('UV'), x.inputs[0]); col = x.outputs[0]; t.set(Alpha=x.outputs['Alpha'])
    else: col = t.mix(t.objrand(), color, tuple(c * 1.5 for c in color))
    t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=.5); t.translucent(trans_color if path is None else t.mix(.6, col, trans_color), trans); return t.mat

# 老家通用材质（所有模块都从这里取，保证整屋一个调子）-------------------------
_cache = {}
def M(key):
    m = _cache.get(key)
    if m is not None:
        try: m.name; return m
        except ReferenceError: pass
    m = _DEF[key](); _cache[key] = m; return m
_DEF = {
 # 木
 'wood_dark':   lambda: pbr('wood_dark', 'wood_table_worn', 1.1, tint=(.55, .42, .36), sat=.8, rough=(.28, .75), bump=.0015, var=.18, ao=.6),          # 深红褐老漆家具
 'wood_edge':   lambda: pbr('wood_edge', 'wood_table_worn', .8, tint=(1.25, 1.1, .95), sat=.75, rough=(.35, .7), bump=.001, var=.12),                  # 磨掉漆的边角（给 bevel 的 edge_mat）
 'wood_grey':   lambda: pbr('wood_grey', 'rough_wood', 1.4, tint=(.9, .84, .76), rough=(.55, 1.), bump=.004, var=.2, ao=.5),                           # 风化灰木（门、柱、柴、梯子）
 'wood_beam':   lambda: pbr('wood_beam', 'old_planks_02', 1.6, tint=(.6, .48, .38), rough=(.5, 1.), bump=.003, var=.2),                                # 熏黑的梁、椽
 'wood_plank':  lambda: pbr('wood_plank', 'weathered_brown_planks', 1.8, tint=(.8, .72, .64), rough=(.45, .95), bump=.003, var=.18, ao=.4),            # 木板
 'wood_raw':    lambda: pbr('wood_raw', 'raw_plank_wall', 2.6, tint=(.95, .85, .72), rough=(.5, .95), bump=.001, var=.2),                              # 新一点的白木（锅盖、案板、凳）
 'bamboo':      lambda: plain('bamboo', (.42, .29, .13), .42, var=.25, spots=.3, scale=9., bump=.0006, bump_scale=90., ao=.4),                        # 老竹（黄褐、发亮）
 'bamboo_new':  lambda: plain('bamboo_new', (.5, .42, .2), .38, var=.2, spots=.25, scale=7.),                                                          # 偏青黄的竹竿
 'wicker':      lambda: plain('wicker', (.36, .24, .11), .6, var=.2, spots=.35, scale=14., bump=.0008, bump_scale=140., ao=.7),                       # 竹编、篾
 # 金属 / 搪瓷 / 塑料 / 陶
 'iron_black':  lambda: plain('iron_black', (.03, .028, .026), .48, .6, spots=.4, scale=8., bump=.0006, bump_scale=60., dust=.15),                     # 铁锅、火钳
 'iron_rust':   lambda: pbr('iron_rust', 'rusty_metal_04', .8, tint=(.75, .62, .55), rough=(.5, 1.), bump=.0015),                                      # 生锈铁
 'alu':         lambda: plain('alu', (.62, .62, .61), .34, 1., spots=.18, scale=10., bump=.0003, bump_scale=40.),                                      # 铝壶、铝锅
 'steel':       lambda: plain('steel', (.6, .6, .6), .22, 1., spots=.12, scale=9.),
 'enamel_white':lambda: plain('enamel_white', (.74, .72, .66), .16, spots=.1, coat=.4, ao=.35),
 'plastic_red': lambda: plain('plastic_red', (.42, .035, .03), .42, spots=.18, dust=.25, ao=.3),
 'plastic_blue':lambda: plain('plastic_blue', (.03, .12, .35), .42, spots=.18, dust=.25, ao=.3),
 'plastic_green':lambda: plain('plastic_green', (.05, .22, .1), .42, spots=.18, dust=.25, ao=.3),
 'plastic_white':lambda: plain('plastic_white', (.68, .66, .6), .4, spots=.15, dust=.3, ao=.35),
 'glaze_brown': lambda: plain('glaze_brown', (.075, .036, .018), .22, spots=.5, scale=5., coat=.5, dust=.2, ao=.4),                                    # 酱釉缸
 'clay_pot':    lambda: plain('clay_pot', (.33, .16, .09), .85, spots=.4, scale=7., bump=.0008, bump_scale=70., ao=.4),
 'porcelain':   lambda: plain('porcelain', (.72, .71, .67), .12, spots=.05, coat=.3),
 'rubber_black':lambda: plain('rubber_black', (.025, .025, .025), .6, dust=.35),
 'wire_black':  lambda: plain('wire_black', (.03, .03, .03), .55, dust=.2),
 'wire_white':  lambda: plain('wire_white', (.55, .52, .45), .5, dust=.2),
 'rope':        lambda: plain('rope', (.36, .29, .18), .95, spots=.35, scale=30., bump=.0008, bump_scale=220.),
 # 墙地
 'wall_in':     lambda: pbr('wall_in', 'white_plaster_02', 2.4, tint=(1.18, 1.13, 1.02), sat=.7, rough=(.7, 1.), bump=.004, coord='World', var=0, spots=.22, grime=(.1, 1.1, (.62, .55, .45), .75)),
 'wall_out':    lambda: pbr('wall_out', 'worn_mossy_plasterwall', 3., tint=(1.35, 1.32, 1.25), sat=.6, rough=(.75, 1.), bump=.006, coord='World', var=0, spots=.2, grime=(-.1, .9, (.42, .42, .34), .9)),
 'concrete':    lambda: pbr('concrete', 'concrete_floor_worn_001', 2.6, tint=(1.5, 1.44, 1.34), rough=(.3, .85), bump=.003, coord='World', var=0, spots=.3),
 'concrete_out':lambda: pbr('concrete_out', 'scuffed_cement', 2.8, tint=(1.05, 1.03, 1.), sat=.45, rough=(.7, 1.), bump=.005, coord='World', var=0, spots=.3),
 'soil':        lambda: pbr('soil', 'farm_soil', 1.6, tint=(.8, .74, .68), rough=(.85, 1.), bump=.02, coord='World', var=0),
 'glass_win':   lambda: glass('glass_win'),
 'glass_cup':   lambda: liquid_glass('glass_cup'),
}
