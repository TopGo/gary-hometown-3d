"""horizon：围墙外面——邻居瓦房、三层农民楼、电线杆和电线、毛竹、樟树、橘子树、远山。
所有东西离院墙 1.5 米以上。太阳在方位 148°、高 28°，那条线上没有高过 28° 的东西。
树的骨架由 scene/work/horizon/grow.py 长好存成 npz，这里直接读；贴图由 scene/work/horizon/paint.py 画。"""
import bpy, bmesh, math, os, random
import numpy as np
from mathutils import Vector, Matrix, Euler, noise
from lib.core import *
from lib import mats
from lib.mats import NT, img, _find

HD = OWN + '/horizon'
AZ, EL = math.radians(148), math.radians(28)
SUN = Vector((math.sin(AZ) * math.cos(EL), math.cos(AZ) * math.cos(EL), math.sin(EL)))
HAZE_D = 1250.      # 空气透视的特征距离（米），薄雾刚散的早上
V3 = lambda *a: Vector(a)

# ------------------------------------------------------------------ 空气透视
def haze_group():
    g = bpy.data.node_groups.get('HZ_haze')
    if g: return g
    g = bpy.data.node_groups.new('HZ_haze', 'ShaderNodeTree'); I = g.interface
    I.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader'); k = I.new_socket('K', in_out='INPUT', socket_type='NodeSocketFloat'); k.default_value = 1.
    I.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    N = g.nodes.new; L = g.links.new; gi, go = N('NodeGroupInput'), N('NodeGroupOutput')
    def m(op, a, b=0., c=None):
        x = N('ShaderNodeMath'); x.operation = op
        for s, v in zip(x.inputs, (a, b) if c is None else (a, b, c)):
            if hasattr(v, 'node'): L(v, s)
            else: s.default_value = v
        return x.outputs[0]
    cd = N('ShaderNodeCameraData'); lp = N('ShaderNodeLightPath'); geo = N('ShaderNodeNewGeometry')
    f = m('SUBTRACT', 1., m('EXPONENT', m('MULTIPLY', m('MULTIPLY', cd.outputs['View Distance'], gi.outputs['K']), -1. / HAZE_D)))
    f = m('MULTIPLY', f, lp.outputs['Is Camera Ray'])
    dt = N('ShaderNodeVectorMath'); dt.operation = 'DOT_PRODUCT'; L(geo.outputs['Incoming'], dt.inputs[0]); dt.inputs[1].default_value = -SUN     # 视线和太阳的夹角：越朝太阳雾越亮
    c = m('POWER', m('MULTIPLY', m('ADD', dt.outputs['Value'], 1.), .5), 8.)
    cc = N('ShaderNodeCombineColor')                                          # 比同方向的天空略暗、略蓝：远山才看得出来
    for i, (p, q) in enumerate(((.86, .130), (.90, .172), (.935, .230))): L(m('ADD', m('MULTIPLY', c, p), q), cc.inputs[i])
    em = N('ShaderNodeEmission'); L(cc.outputs[0], em.inputs[0]); mx = N('ShaderNodeMixShader'); L(f, mx.inputs[0]); L(gi.outputs['Shader'], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], go.inputs[0])
    return g

def hz(mat, k=1.):
    """给材质的输出套上空气透视。k 是距离倍率（远山建得近，用 k 补）。"""
    t = mat.node_tree; out = next(n for n in t.nodes if n.type == 'OUTPUT_MATERIAL'); s = out.inputs['Surface'].links[0].from_socket
    g = t.nodes.new('ShaderNodeGroup'); g.node_tree = haze_group(); 
    if hasattr(k, 'node'): t.links.new(k, g.inputs['K'])
    else: g.inputs['K'].default_value = k
    t.links.new(s, g.inputs['Shader']); t.links.new(g.outputs[0], out.inputs['Surface'])
    mat.cycles.emission_sampling = 'NONE'; return mat

# ------------------------------------------------------------------ 材质
_c = {}
def H(key):
    m = _c.get(key)
    if m is not None:
        try: m.name; return m
        except ReferenceError: pass
    m = _DEF[key](); _c[key] = m; return m

def _tile(name, base=(.074, .076, .079), moss=.45, lichen=.42, spread=(.68, .90, 1.12, 1.55), wear=.34):
    """小青瓦：每片深浅差很大；瓦口磨白发灰；地衣一粒一粒；背阴处暗绿苔。照丽水老屋顶的照片调的。"""
    t = NT(name); w = t.coord('World'); o = t.coord('Object'); r = t.objrand(); k = t.ramp(r, (0., spread[0]), (.4, spread[1]), (.8, spread[2]), (1., spread[3])); col = t.mix(1., base, k, 'MULTIPLY')
    g = t.noise(t.map(w, 1., loc=(3, 1, 7)), 38., 5., .7); col = t.mix(1., col, t.ramp(g, (.3, .55), (.7, 1.35)), 'MULTIPLY')
    y = t.sep(o)[1]; lip = t.rng(y, .035, .098, 0., 1.); r2 = t.math('FRACT', t.math('MULTIPLY', r, 7.31)); col = t.mix(t.math('MULTIPLY', lip, t.rng(r2, .15, 1., 0., wear)), col, (.235, .23, .21))      # 露在外面的瓦口
    pm = t.noise(w, .75, 6., .65); sp = t.noise(w, 21., 4., .62); f = t.math('MULTIPLY', t.rng(pm, .40, .64, .12, 1.), t.rng(sp, .50, .60, 0., 1.)); col = t.mix(t.math('MULTIPLY', f, lichen), col, (.30, .295, .255))
    n2 = t.noise(t.map(w, 1., loc=(9, 2, 5)), .9, 7., .7, .4); col = t.mix(t.math('MULTIPLY', t.rng(n2, .52, .66, 0., moss), t.rng(sp, .35, .55, 1., .4)), col, (.050, .056, .022))
    t.set(Base_Color=col, Roughness=t.rng(g, .3, .7, .62, .95), Specular_IOR_Level=.4); return hz(t.mat)

def _wallimg(name, tex, fu, fv, coord='World', bump=.03, rough=.9, spec=.25, gain=1., k=1., extra=None):
    """整面墙一张独一份的画（paint.py）。fu/fv: 从坐标分量算 uv，(轴, 乘, 加)。"""
    t = NT(name); s = t.sep(t.coord(coord)); su = t.math('ADD', s[0], s[1]) if fu[0] == 'xy' else s[fu[0]]; uv = t.n('ShaderNodeCombineXYZ', X=t.math('ADD', t.math('MULTIPLY', su, fu[1]), fu[2]), Y=t.math('ADD', t.math('MULTIPLY', s[fv[0]], fv[1]), fv[2])).outputs[0]
    ext = 'EXTEND' if extra is None else extra; col = t.tex(f'{HD}/{tex}_a.jpg', uv, box=False, ext=ext); 
    if gain != 1.: col = t.mix(1., col, gain if hasattr(gain, '__len__') else (gain,) * 3, 'MULTIPLY')
    t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=spec, Normal=t.bump(t.tex(f'{HD}/{tex}_h.png', uv, True, box=False, ext=ext), bump, 1.)); return hz(t.mat, k)

def _plaster(name, tint=(1.5, 1.47, 1.4), size=2.6, top=None, streak=.55, tex='worn_mossy_plasterwall', damp=.5):
    """老白粉墙（程序版）：扫描贴图 + 顶上往下流的黑水痕（top=檐口世界高度）+ 墙脚返潮。"""
    t = NT(name); w = t.coord('World'); col = t.tex(_find(tex, 'diff'), t.map(w, 1 / size)); col = t.hsv(col, .5, .5, 1.); col = t.mix(1., col, tint, 'MULTIPLY')
    col = t.mix(t.rng(t.noise(w, .55, 5., .6), .35, .7, .6, .15), col, (.57, .55, .49)); z = t.sep(w)[2]
    if top:
        s = t.noise(t.map(w, (3.2, 3.2, .22)), 1.6, 5., .6); s2 = t.noise(t.map(w, (9., 9., .5)), 1.5, 4., .6); d = t.math('SUBTRACT', top, z)
        f = t.math('MULTIPLY', t.rng(s, .46, .68, 0., 1.), t.rng(d, .1, 1.9, 1., 0.)); f = t.math('MULTIPLY', t.math('ADD', f, t.math('MULTIPLY', t.rng(s2, .5, .7, 0., .6), t.rng(d, .05, .8, 1., 0.))), streak, True); col = t.mix(f, col, (.085, .086, .08))
    if damp: col = t.mix(t.rng(t.math('ADD', z, t.rng(t.noise(w, 1.7, 6., .6), .3, .7, -.4, .4)), .2, 1.5, damp, 0.), col, (.2, .2, .16))
    t.set(Base_Color=col, Roughness=.92, Specular_IOR_Level=.25); t.set(Normal=t.bump(t.tex(_find(tex, 'disp'), t.map(w, 1 / size), True), .012, 1.)); return hz(t.mat)

def _plain(name, color, rough=.5, metal=0., spots=.2, scale=3., spec=.5, dirt=0., k=1.):
    t = NT(name); w = t.coord('World'); n = t.noise(w, scale, 6., .62); col = t.mix(1., color, t.ramp(n, (.3, 1 - spots), (.7, 1.08)), 'MULTIPLY')
    if dirt: col = t.mix(t.rng(t.noise(t.map(w, (5., 5., .5)), 1.7, 6., .65), .45, .72, 0., dirt), col, (.13, .12, .1))
    t.set(Base_Color=col, Roughness=t.rng(t.noise(w, scale * 2.1, 4.), .3, .7, max(.02, rough - .1), min(1, rough + .1)), Metallic=metal, Specular_IOR_Level=spec); return hz(t.mat, k)

def _leaf(name, stops, trans=(.42, .55, .10), mix=.42, rough=.45, spec=.45, dark=.35, k=1.):
    """远树叶子：每簇、每片颜色不同，透光。UV.x 是每片随机数。"""
    t = NT(name); u = t.sep(t.coord('UV')); r = t.math('FRACT', t.math('ADD', t.math('MULTIPLY', t.objrand(), .75), t.math('MULTIPLY', u[0], .55))); col = t.ramp(r, *stops)
    n = t.noise(t.coord('World'), .55, 4., .6); col = t.mix(1., col, t.ramp(n, (.3, .86 - dark * .86), (.7, 1.)), 'MULTIPLY')
    ye = stops[-1][1]; col = t.mix(t.rng(t.noise(t.map(t.coord('World'), 1., loc=(5, 9, 2)), .42, 4., .6), .54, .72, 0., .62), col, tuple(q * .82 for q in ye)); t.set(Base_Color=col, Roughness=rough, Specular_IOR_Level=spec); t.translucent(t.mix(.55, t.hsv(col, .5, 1.1, 1.9), trans), mix); return hz(t.mat, k)

def _bark(name, tex, tint, size=.9):
    t = NT(name); v = t.map(t.coord('UV'), 1 / size); col = t.mix(1., t.tex(_find(tex, 'diff'), v, box=False), tint, 'MULTIPLY'); t.set(Base_Color=col, Roughness=.9, Specular_IOR_Level=.2); t.set(Normal=t.bump(t.tex(_find(tex, 'disp'), v, True, box=False), .02)); return hz(t.mat)

def _glass(name, tint, rough=.03, curtain=None, dirt=.25):
    """有色玻璃：外面看是一面暗的、有点波浪、蒙了灰的镜子。curtain: 里面拉着的窗帘颜色（隔着玻璃压暗）。"""
    t = NT(name); o = t.coord('Object'); s = t.sep(o); col = (*tint, 1.)
    if curtain:
        x = t.math('ADD', s[0], s[1]); f = t.n('ShaderNodeTexWave', {'bands_direction': 'X'}, Vector=t.n('ShaderNodeCombineXYZ', X=x, Y=t.math('MULTIPLY', s[2], .06)).outputs[0], Scale=2.6, Distortion=2.2, Detail=2., Detail_Scale=.6).outputs[1]; col = t.mix(t.rng(f, .1, .9, .35, 1.), (*tint,), curtain)
    n = t.noise(o, 3.1, 6., .65); col = t.mix(t.rng(n, .45, .8, 0., dirt), col, (.16, .15, .125)); t.set(Base_Color=col, Roughness=t.rng(n, .3, .75, rough, rough + .12), Specular_IOR_Level=.7, IOR=1.55); t.set(Normal=t.bump(t.noise(o, 1.1, 2., .5), .05, .35)); return hz(t.mat)

def _tiles_white(name, a=(.50, .47, .385), b=(.42, .395, .32), joint=(.07, .063, .05), bw=.05, bh=.2, dirt=.7):
    """条形外墙砖（竖贴）：物体坐标，缝发黑，从上往下流的脏，整体发黄发灰。"""
    t = NT(name); o = t.coord('Object'); s = t.sep(o); x = t.math('ADD', s[0], s[1]); v = t.n('ShaderNodeCombineXYZ', X=x, Y=s[2]).outputs[0]
    br = t.n('ShaderNodeTexBrick', {'offset': .0, 'squash': 1.}, Vector=v, Color1=(*a, 1), Color2=(*b, 1), Mortar=(*joint, 1), Scale=1., Mortar_Size=.003, Mortar_Smooth=.4, Bias=-.2, Brick_Width=bw, Row_Height=bh); col = br.outputs[0]
    n = t.noise(t.map(o, (3.4, 3.4, .30)), 1.9, 6., .62); n2 = t.noise(o, .7, 5., .6); f = t.math('MULTIPLY', t.rng(n, .42, .70, 0., 1.), t.rng(n2, .3, .65, .35, 1.)); col = t.mix(t.math('MULTIPLY', f, dirt), col, (.095, .085, .062))
    t.set(Base_Color=col, Roughness=t.rng(n, .3, .7, .3, .6), Specular_IOR_Level=.4); return hz(t.mat)

def _cloth(name, color, trans=.42, pat=None, c2=(.5, .48, .42), tex=None):
    """晾着的旧衣服旧被单：褪色、透光。pat: stripe/check/flower"""
    t = NT(name); uv = t.coord('UV'); s = t.sep(uv); col = color; n = t.noise(uv, 5., 5., .6)
    if tex: col = t.mix(1., t.tex(f'{HD}/{tex}_a.jpg', t.map(uv, 1.), box=False), color, 'MULTIPLY')
    if pat == 'stripe': col = t.mix(t.math('GREATER_THAN', t.math('FRACT', t.math('MULTIPLY', s[0], 9.)), .62), color, c2)
    if pat == 'check': col = t.mix(t.math('MULTIPLY', t.math('ADD', t.math('GREATER_THAN', t.math('FRACT', t.math('MULTIPLY', s[0], 12.)), .5), t.math('GREATER_THAN', t.math('FRACT', t.math('MULTIPLY', s[1], 14.)), .5)), .5), color, c2)
    if pat == 'flower': v = t.n('ShaderNodeTexVoronoi', Vector=uv, Scale=6.5).outputs[0]; col = t.mix(t.rng(v, .22, .30, 1., 0.), color, c2); col = t.mix(t.rng(v, .08, .13, .8, 0.), col, (.45, .35, .1))
    col = t.mix(1., col, t.ramp(n, (.3, .78), (.7, 1.05)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=.95, Specular_IOR_Level=.1); t.translucent(t.hsv(col, .5, 1.1, 1.25), trans); return hz(t.mat)

def _awning(name, color=(.07, .22, .27)):
    """阳光板雨棚：蓝绿半透明，积灰。"""
    t = NT(name); n = t.noise(t.map(t.coord('Object'), (1., 6., 6.)), 1.4, 6., .65); n2 = t.noise(t.map(t.coord('Object'), (7., 1.2, 1.2)), 1.7, 6., .7); col = t.mix(t.rng(n, .32, .7, .15, .85), color, (.17, .165, .13)); col = t.mix(t.rng(n2, .48, .7, 0., .6), col, (.09, .085, .065)); t.set(Base_Color=col, Roughness=.45, Specular_IOR_Level=.5); t.translucent(t.hsv(col, .5, 1.05, 1.7), .6); return hz(t.mat)

_W1 = dict(x=-9.8, yc=-5.8)         # 马头墙的位置，贴图对位要用
_DEF = {
 'tile': lambda: _tile('hz_tile'), 'tile_lo': lambda: _tile('hz_tile_lo', (.021, .022, .023), .6, .12, (.7, .9, 1.1, 1.4), .06),
 'tile_old': lambda: _tile('hz_tile_old', (.098, .096, .090), .30, .55, (.66, .9, 1.15, 1.6), .45), 'tile_old_lo': lambda: _tile('hz_tile_old_lo', (.026, .026, .025), .6, .15, (.7, .9, 1.1, 1.4), .08),
 'tile_red': lambda: _tile('hz_tile_red', (.165, .072, .048), .4, .45, (.72, .9, 1.1, 1.35), .12), 'tile_red_lo': lambda: _tile('hz_tile_red_lo', (.050, .024, .017), .5, .15, (.7, .9, 1.1, 1.3), .05),
 'tile_under': lambda: _plain('hz_tile_under', (.018, .018, .017), .95),
 'plaster': lambda: _wallimg('hz_plaster', 'lime', ('xy', 1 / 8., .13), (2, 1 / 6., .5), 'Object', extra='REPEAT', gain=(.78, .755, .69)),
 'plaster_g': lambda: _wallimg('hz_plaster_g', 'lime', ('xy', -1 / 8., .31), (2, 1 / 6., .53), 'Object', extra='REPEAT', gain=(.78, .755, .69)),
 'plaster_gable': lambda: _wallimg('hz_plaster_gable', 'w1', (1, 1 / 7.6, .5 - _W1['yc'] / 7.6), (2, 1 / 6.4, 0.), bump=.035, gain=(.84, .81, .745)),
 'plaster_far': lambda: _wallimg('hz_plaster_far', 'e1w', ('xy', 1 / 9.4, .2), (2, 1 / 10.4, 0.), 'Object', .02, extra='REPEAT', gain=(.62, .60, .54)),
 'e1w': lambda: _wallimg('hz_e1w', 'e1w', (1, -1 / 9.4, 1.), (2, 1 / 10.4, 0.), 'Object', .025, gain=(.70, .665, .575)),
 'e1s': lambda: _wallimg('hz_e1s', 'e1s', (0, 1 / 10.8, 0.), (2, 1 / 10.4, 0.), 'Object', .012, .42, .4, gain=(.66, .615, .515)),
 'cement': lambda: _plaster('hz_cement', (.85, .82, .74), 3.4, top=9.8, streak=.7, damp=.4),
 'cornice': lambda: _plain('hz_cornice', (.30, .285, .24), .9, spots=.45, scale=2.2, dirt=.75),
 'lime': lambda: _plain('hz_lime', (.40, .385, .335), .92, spots=.5, scale=3.4, dirt=.85),
 'verge': lambda: _plain('hz_verge', (.27, .26, .225), .92, spots=.6, scale=2.6, dirt=.9),
 'tilewhite': lambda: _tiles_white('hz_tilewhite'),
 'maroon': lambda: _tiles_white('hz_maroon', (.12, .042, .034), (.09, .034, .03), (.10, .09, .08), dirt=.5),
 'steel': lambda: _plain('hz_steel', (.50, .50, .485), .33, 1., spots=.25, dirt=.35),
 'alu': lambda: _plain('hz_alu', (.46, .46, .44), .45, .5, spots=.2, dirt=.35),
 'pvc': lambda: _plain('hz_pvc', (.50, .485, .43), .5, spots=.2, dirt=.5),
 'glassblue': lambda: _glass('hz_glassblue', (.008, .022, .036)),
 'glassdark': lambda: _glass('hz_glassdark', (.010, .013, .013), .06),
 'curt_a': lambda: _glass('hz_curt_a', (.012, .03, .045), .04, (.16, .125, .105)),
 'curt_b': lambda: _glass('hz_curt_b', (.012, .03, .045), .04, (.075, .10, .145)),
 'curt_c': lambda: _glass('hz_curt_c', (.012, .03, .045), .04, (.19, .18, .15)),
 'paper': lambda: _plain('hz_paper', (.20, .18, .13), .8, spots=.4, dirt=.3),
 'dark': lambda: _plain('hz_dark', (.010, .010, .010), .95),
 'blueshed': lambda: _awning('hz_blueshed'),
 'acwhite': lambda: _plain('hz_acwhite', (.46, .445, .385), .5, spots=.2, dirt=.55),
 'copper': lambda: _plain('hz_copper', (.30, .125, .065), .45, .8, spots=.4), 'hose': lambda: _plain('hz_hose', (.30, .285, .235), .6, spots=.3, dirt=.5),
 'tape': lambda: _plain('hz_tape', (.47, .44, .355), .75, spots=.3, scale=6., dirt=.6), 'tape2': lambda: _plain('hz_tape2', (.375, .345, .27), .75, spots=.3, scale=6., dirt=.6),
 'fan': lambda: _plain('hz_fan', (.085, .083, .076), .55, spots=.4, dirt=.4),
 'boxgrey': lambda: _plain('hz_boxgrey', (.255, .26, .255), .55, spots=.2, dirt=.55),
 'concrete': lambda: _plain('hz_concrete', (.31, .30, .27), .9, spots=.35, scale=5., dirt=.5),
 'wire': lambda: _plain('hz_wire', (.016, .016, .017), .55),
 'wire_grey': lambda: _plain('hz_wire_grey', (.16, .16, .155), .6),
 'porcelain': lambda: _plain('hz_porcelain', (.42, .39, .33), .2),
 'galv': lambda: _plain('hz_galv', (.30, .305, .30), .55, .6, spots=.35, dirt=.4),
 'rust': lambda: _plain('hz_rust', (.115, .058, .032), .85, spots=.5, scale=6.),
 'wood': lambda: _plain('hz_wood', (.105, .072, .046), .85, spots=.45),
 'tube_dark': lambda: _glass('hz_tube_dark', (.006, .008, .022), .10, dirt=.35),
 'c_red': lambda: _plain('hz_c_red', (.33, .035, .028), .5, dirt=.35), 'c_blue': lambda: _plain('hz_c_blue', (.03, .10, .27), .5, dirt=.35), 'c_green': lambda: _plain('hz_c_green', (.04, .15, .08), .5, dirt=.35),
 'foam': lambda: _plain('hz_foam', (.52, .51, .47), .85, dirt=.6), 'cardboard': lambda: _plain('hz_cardboard', (.26, .17, .095), .9, dirt=.4), 'sack': lambda: _plain('hz_sack', (.42, .42, .38), .7, dirt=.5),
 'cl_quilt': lambda: _cloth('hz_cl_quilt', (.92, .90, .86), .36, tex='plaid'), 'cl_white': lambda: _cloth('hz_cl_white', (.62, .61, .57), .45), 'cl_navy': lambda: _cloth('hz_cl_navy', (.028, .035, .062), .16), 'cl_grey': lambda: _cloth('hz_cl_grey', (.17, .17, .165), .2),
 'cl_stripe': lambda: _cloth('hz_cl_stripe', (.12, .20, .33), .4, 'stripe', (.55, .54, .50)), 'cl_check': lambda: _cloth('hz_cl_check', (.90, .84, .80), .36, tex='floral'), 'cl_pink': lambda: _cloth('hz_cl_pink', (.50, .24, .27), .42), 'cl_green': lambda: _cloth('hz_cl_green', (.12, .22, .17), .3),
 'culm': lambda: _culm(), 'culm_dead': lambda: _plain('hz_culm_dead', (.27, .215, .105), .6, spots=.35),
 'bamboo_dead': lambda: _leaf('hz_bamboo_dead', ((0., (.20, .155, .065)), (.5, (.30, .24, .105)), (1., (.40, .34, .18))), (.62, .48, .2), .42, .6, .25, .25),
 'bamboo_leaf': lambda: _leaf('hz_bamboo_leaf', ((0., (.046, .070, .020)), (.45, (.070, .098, .025)), (.8, (.112, .132, .036)), (1., (.215, .185, .068))), (.40, .45, .12), .40, .5, .32, .40),
 'camphor_leaf': lambda: _leaf('hz_camphor_leaf', ((0., (.022, .043, .011)), (.5, (.038, .070, .015)), (.80, (.075, .112, .022)), (1., (.155, .165, .034))), (.40, .50, .08), .34, .42, .42, .45),
 'hack_leaf': lambda: _leaf('hz_hack_leaf', ((0., (.042, .070, .016)), (.45, (.070, .100, .022)), (.78, (.145, .145, .030)), (1., (.27, .17, .042))), (.52, .47, .1), .40, .5, .35),
 'paul_leaf': lambda: _leaf('hz_paul_leaf', ((0., (.045, .080, .020)), (.55, (.070, .115, .027)), (.85, (.13, .15, .035)), (1., (.24, .175, .055))), (.48, .54, .12), .42, .6, .3),
 'orange_leaf': lambda: _leaf('hz_orange_leaf', ((0., (.018, .040, .010)), (.55, (.028, .060, .013)), (.88, (.055, .092, .018)), (1., (.16, .15, .028))), (.33, .45, .05), .28, .42, .40),
 'osm_leaf': lambda: _leaf('hz_osm_leaf', ((0., (.024, .045, .013)), (.55, (.040, .070, .018)), (.85, (.075, .105, .026)), (1., (.17, .15, .035))), (.36, .45, .07), .30, .42, .4),
 'fir_leaf': lambda: _leaf('hz_fir_leaf', ((0., (.022, .040, .014)), (.6, (.040, .062, .020)), (1., (.105, .092, .032))), (.36, .40, .1), .28, .6, .3),
 'bark_grey': lambda: _bark('hz_bark_grey', 'jolcham_oak_bark_01', (.62, .58, .52)),
 'bark_brown': lambda: _bark('hz_bark_brown', 'japanese_hackberry_bark', (.45, .41, .37)),
 'field': lambda: _field(),
}
def _culm():
    """毛竹竿：黄绿，节下一圈白粉。UV.y 是沿竿的节数。"""
    t = NT('hz_culm'); u = t.sep(t.coord('UV')); fr = t.math('FRACT', u[1]); col = t.mix(t.objrand(), (.085, .125, .043), (.18, .17, .065)); col = t.mix(t.rng(fr, .82, .97, 0., .55), col, (.34, .36, .29)); col = t.mix(t.rng(fr, .0, .05, .7, 0.), col, (.05, .045, .03))
    t.set(Base_Color=col, Roughness=.45); return hz(t.mat)
def _field():
    t = NT('hz_field'); w = t.coord('World'); a = t.tex(_find('leafy_grass', 'diff'), t.map(w, 1 / 3.)); b = t.tex(_find('dirt', 'diff'), t.map(w, 1 / 2.5)); col = t.mix(t.rng(t.noise(w, .25, 6.), .42, .58, 0., 1.), t.mix(1., a, (.55, .75, .4), 'MULTIPLY'), b); t.set(Base_Color=col, Roughness=.95); return hz(t.mat)

# ------------------------------------------------------------------ 建筑用的合并网格
class MB:
    """一栋房子攒成一个网格：box/quad/tube 都往里加，最后 done() 出一个物体。局部坐标，挂在 root 下。"""
    def __init__(s): s.V = []; s.F = []; s.M = []; s.mats = []
    def mi(s, k):
        if k not in s.mats: s.mats.append(k)
        return s.mats.index(k)
    def poly(s, P, k, flip=False):
        n = len(s.V); s.V += [tuple(p) for p in P]; f = tuple(range(n, n + len(P))); s.F.append(f[::-1] if flip else f); s.M.append(s.mi(k))
    def box(s, x0, x1, y0, y1, z0, z1, k, T=None):
        P = [(x, y, z) for z in (z0, z1) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        if T is not None: P = [T @ Vector(p) for p in P]
        n = len(s.V); s.V += [tuple(p) for p in P]; m = s.mi(k)
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)): s.F.append(tuple(n + i for i in f)); s.M.append(m)
    def tube(s, a, b, r, k, seg=6, r2=None, cap=True):
        a, b = Vector(a), Vector(b); d = (b - a).normalized(); u = d.cross(Vector((0, 0, 1)) if abs(d.z) < .9 else Vector((1, 0, 0))).normalized(); w = d.cross(u); n = len(s.V); m = s.mi(k); r2 = r if r2 is None else r2
        for p, rr in ((a, r), (b, r2)):
            for i in range(seg): q = 2 * math.pi * i / seg; s.V.append(tuple(p + (u * math.cos(q) + w * math.sin(q)) * rr))
        for i in range(seg): j = (i + 1) % seg; s.F.append((n + i, n + j, n + seg + j, n + seg + i)); s.M.append(m)
        if cap: s.F.append(tuple(n + i for i in range(seg))[::-1]); s.M.append(m); s.F.append(tuple(n + seg + i for i in range(seg))); s.M.append(m)
    def path(s, pts, r, k, seg=6):
        for a, b in zip(pts, pts[1:]): s.tube(a, b, r, k, seg)
    def lathe(s, prof, c, k, seg=20, ax='z', T=None):
        n = len(s.V); m = s.mi(k); c = Vector(c)
        for r, h in prof:
            for i in range(seg):
                q = 2 * math.pi * i / seg; a, b = r * math.cos(q), r * math.sin(q); p = V3(a, b, h) if ax == 'z' else V3(h, a, b) if ax == 'x' else V3(b, h, a); s.V.append(tuple(c + (T @ p if T is not None else p)))
        for j in range(len(prof) - 1):
            for i in range(seg): i2 = (i + 1) % seg; s.F.append((n + j * seg + i, n + j * seg + i2, n + (j + 1) * seg + i2, n + (j + 1) * seg + i)); s.M.append(m)
    def sweep(s, P, x0, x1, h0, h1, k):
        """沿 (y,z) 折线 P 扫一条矩形截面（x0..x1 宽，法向 h0..h1），连续不断。"""
        P = [np.array(p, float) for p in P]; n = len(s.V); m = s.mi(k)
        for i, p in enumerate(P): d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; d /= np.linalg.norm(d); q = np.array([-d[1], d[0]]); a, b = p + q * h0, p + q * h1; s.V += [(x0, a[0], a[1]), (x1, a[0], a[1]), (x1, b[0], b[1]), (x0, b[0], b[1])]
        for i in range(len(P) - 1):
            for j in range(4): j2 = (j + 1) % 4; s.F.append((n + 4 * i + j, n + 4 * i + j2, n + 4 * i + 4 + j2, n + 4 * i + 4 + j)); s.M.append(m)
        e = n + 4 * (len(P) - 1); s.F += [(n, n + 1, n + 2, n + 3), (e + 3, e + 2, e + 1, e)]; s.M += [m, m]
    def done(s, name, c, root=None, bev=0., smooth=0.):
        me = bpy.data.meshes.new(name); me.from_pydata(s.V, [], s.F); me.update(); me.polygons.foreach_set('material_index', np.array(s.M, 'i'))
        for k in s.mats: me.materials.append(H(k) if isinstance(k, str) else k)
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        if smooth: me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(smooth))
        ob = bpy.data.objects.new(name, me); link(ob, c)
        if root: parent(ob, root)
        if bev: bevel(ob, bev, 1, angle=40)
        return ob

class Face:
    """墙面局部坐标：u 沿墙、n 往外、z 向上。"""
    def __init__(s, mb, o, u, n): s.mb = mb; s.o = Vector(o); s.u = Vector(u).normalized(); s.n = Vector(n).normalized(); s.T = Matrix(((s.u.x, s.n.x, 0, s.o.x), (s.u.y, s.n.y, 0, s.o.y), (0, 0, 1, s.o.z), (0, 0, 0, 1)))
    def p(s, u, n, z): return s.T @ Vector((u, n, z))
    def box(s, u0, u1, n0, n1, z0, z1, k): s.mb.box(u0, u1, n0, n1, z0, z1, k, s.T)
    def tube(s, a, b, r, k, seg=5): s.mb.tube(s.p(*a), s.p(*b), r, k, seg)
    def path(s, pts, r, k, seg=5): s.mb.path([s.p(*q) for q in pts], r, k, seg)
    def wall(s, u0, u1, z0, z1, holes, k, depth=.12, reveal=None):
        us = sorted({u0, u1, *[h[0] for h in holes], *[h[1] for h in holes]}); zs = sorted({z0, z1, *[h[2] for h in holes], *[h[3] for h in holes]})
        for a, b in zip(us, us[1:]):
            for c, d in zip(zs, zs[1:]):
                m = ((a + b) / 2, (c + d) / 2)
                if any(h[0] < m[0] < h[1] and h[2] < m[1] < h[3] for h in holes): continue
                s.mb.poly([s.p(a, 0, c), s.p(b, 0, c), s.p(b, 0, d), s.p(a, 0, d)], k)
        for h in holes:
            for (a, b) in (((h[0], h[2]), (h[1], h[2])), ((h[1], h[2]), (h[1], h[3])), ((h[1], h[3]), (h[0], h[3])), ((h[0], h[3]), (h[0], h[2]))):
                s.mb.poly([s.p(a[0], 0, a[1]), s.p(b[0], 0, b[1]), s.p(b[0], -depth, b[1]), s.p(a[0], -depth, a[1])], reveal or k)

# ------------------------------------------------------------------ 实例化（带风）
def inst(name, src, P, R=None, S=None, c=None, root=None, pick=None, seed=0, sway=0., swayf=.35, sways=.12, flut=0., flutf=1.7, w=None, tilt=0.):
    """src 里的网格随机放到 P 上。sway: 整簇平移摆幅(米)×w；flut: 叶簇抖动角(弧度)；tilt: 整株绕根部晃的角(弧度)。都只由帧号决定。"""
    n = len(P); rng = np.random.default_rng(seed); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', np.asarray(P, 'f').ravel())
    R = np.zeros((n, 3)) if R is None else np.asarray(R); S = np.ones(n) if S is None else np.asarray(S); S = np.repeat(S[:, None], 3, 1) if S.ndim == 1 else S
    pick = rng.integers(0, len(src), n) if pick is None else np.asarray(pick)
    for nm, ty, f, v in (('rot', 'FLOAT_VECTOR', 'vector', R), ('scl', 'FLOAT_VECTOR', 'vector', S), ('pick', 'INT', 'value', pick), ('w', 'FLOAT', 'value', np.ones(n) if w is None else w)):
        a = me.attributes.new(nm, ty, 'POINT'); a.data.foreach_set(f, np.asarray(v).astype('i' if ty == 'INT' else 'f').ravel())
    ob = bpy.data.objects.new(name, me); link(ob, c); sc = bpy.data.collections.new(name + '_src')
    if root: parent(ob, root)
    for i, o in enumerate(src):       # 原型共享网格：每个散布各拿一份空壳物体，名字带序号保证取用顺序
        o2 = bpy.data.objects.new(f'{name}_{i:02d}', o.data); sc.objects.link(o2)
        for m0 in o.modifiers:
            if m0.type == 'NODES': m1 = o2.modifiers.new(m0.name, 'NODES'); m1.node_group = m0.node_group
    ng = bpy.data.node_groups.new(name + '_gn', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes.new; L = ng.links.new; gi = N('NodeGroupInput'); go = N('NodeGroupOutput'); iop = N('GeometryNodeInstanceOnPoints'); ci = N('GeometryNodeCollectionInfo'); ci.inputs[0].default_value = sc; ci.inputs[1].default_value = True; ci.inputs[2].default_value = True
    def att(nm, ty): x = N('GeometryNodeInputNamedAttribute'); x.data_type = ty; x.inputs[0].default_value = nm; return x.outputs[0]
    m2p = N('GeometryNodeMeshToPoints'); L(gi.outputs[0], m2p.inputs['Mesh']); L(m2p.outputs[0], iop.inputs['Points']); L(ci.outputs[0], iop.inputs['Instance']); iop.inputs['Pick Instance'].default_value = True
    e2r = N('FunctionNodeEulerToRotation'); L(att('rot', 'FLOAT_VECTOR'), e2r.inputs[0]); L(e2r.outputs[0], iop.inputs['Rotation']); L(att('scl', 'FLOAT_VECTOR'), iop.inputs['Scale']); L(att('pick', 'INT'), iop.inputs['Instance Index']); g = iop.outputs[0]
    if sway or flut or tilt:
        tm = N('GeometryNodeInputSceneTime').outputs['Seconds']; pos = N('GeometryNodeInputPosition').outputs[0]
        def nz(scale, freq, off):
            x = N('ShaderNodeTexNoise'); x.noise_dimensions = '4D'; x.inputs['Scale'].default_value = scale; x.inputs['Detail'].default_value = 1.5; x.inputs['Roughness'].default_value = .45; mt = N('ShaderNodeMath'); mt.operation = 'MULTIPLY_ADD'; L(tm, mt.inputs[0]); mt.inputs[1].default_value = freq; mt.inputs[2].default_value = off
            L(pos, x.inputs['Vector']); L(mt.outputs[0], x.inputs['W']); sb = N('ShaderNodeVectorMath'); sb.operation = 'SUBTRACT'; L(x.outputs[1], sb.inputs[0]); sb.inputs[1].default_value = (.5, .5, .5); return sb.outputs[0]
        def mul(v, k):
            x = N('ShaderNodeVectorMath'); x.operation = 'SCALE'; L(v, x.inputs[0])
            if hasattr(k, 'node'): L(k, x.inputs['Scale'])
            else: x.inputs['Scale'].default_value = k
            return x.outputs[0]
        if sway: ti = N('GeometryNodeTranslateInstances'); ti.inputs['Local Space'].default_value = False; L(g, ti.inputs[0]); L(mul(mul(nz(sways, swayf, 3.), att('w', 'FLOAT')), sway * 2.5), ti.inputs['Translation']); g = ti.outputs[0]
        if flut or tilt:
            ro = N('GeometryNodeRotateInstances'); ro.inputs['Local Space'].default_value = bool(flut); e2 = N('FunctionNodeEulerToRotation'); L(mul(nz(.09 if tilt else 1.3, swayf if tilt else flutf, 11.), (tilt or flut) * 2.5), e2.inputs[0]); L(g, ro.inputs[0]); L(e2.outputs[0], ro.inputs['Rotation']); g = ro.outputs[0]
    L(g, go.inputs[0]); m = ob.modifiers.new('inst', 'NODES'); m.node_group = ng; return ob

def wave_mod(ob, amp, scale=.8, freq=1.1, axis=(1., 1., .4)):
    """给网格加一层随风的细动：偏移 = 噪声(位置,时间) × 顶点权重 sw。"""
    ng = bpy.data.node_groups.new(ob.name + '_wv', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = ng.nodes.new; L = ng.links.new; gi, go = N('NodeGroupInput'), N('NodeGroupOutput')
    x = N('ShaderNodeTexNoise'); x.noise_dimensions = '4D'; x.inputs['Scale'].default_value = scale; x.inputs['Detail'].default_value = 1.; mt = N('ShaderNodeMath'); mt.operation = 'MULTIPLY'; mt.inputs[1].default_value = freq; L(N('GeometryNodeInputSceneTime').outputs['Seconds'], mt.inputs[0]); L(N('GeometryNodeInputPosition').outputs[0], x.inputs['Vector']); L(mt.outputs[0], x.inputs['W'])
    sb = N('ShaderNodeVectorMath'); sb.operation = 'SUBTRACT'; L(x.outputs[1], sb.inputs[0]); sb.inputs[1].default_value = (.5, .5, .5); ml = N('ShaderNodeVectorMath'); ml.operation = 'MULTIPLY'; L(sb.outputs[0], ml.inputs[0]); ml.inputs[1].default_value = [amp * 2.5 * k for k in axis]; at = N('GeometryNodeInputNamedAttribute'); at.data_type = 'FLOAT'; at.inputs[0].default_value = 'sw'; sc = N('ShaderNodeVectorMath'); sc.operation = 'SCALE'; L(ml.outputs[0], sc.inputs[0]); L(at.outputs[0], sc.inputs['Scale'])
    sp = N('GeometryNodeSetPosition'); L(gi.outputs[0], sp.inputs[0]); L(sc.outputs[0], sp.inputs['Offset']); L(sp.outputs[0], go.inputs[0]); m = ob.modifiers.new('wave', 'NODES'); m.node_group = ng; return ob

# ------------------------------------------------------------------ 小青瓦屋面
def tile_proto(name, w, l, sag, th, mat, up, seg=6, taper=.92, chip=0, seed=0):
    rng = random.Random(seed); V = []; F = []; ys = (-l / 2, l / 2); sg = 1 if up else -1
    for y, k in zip(ys, (taper, 1.)):
        for i in range(seg + 1): a = i / seg * 2 - 1; V.append((a * w / 2 * k, y - (chip * max(0, 1 - abs(a - .6) * 2.5) if y > 0 else 0), sg * sag * (1 - a * a)))
    n = seg + 1
    for i in range(seg): F.append((i, i + 1, n + i + 1, n + i))
    for i in range(n): x, y, z = V[n + i]; V.append((x, y, z - th))        # 低端的断面
    for i in range(seg): F.append((n + i, n + i + 1, 2 * n + i + 1, 2 * n + i))
    ob = mesh_obj(name, V, F, mat, None, True); bpy.context.scene.collection.objects.unlink(ob); return ob
_tp = {}
def tile_set(mat):
    if mat not in _tp: _tp[mat] = [tile_proto(f'hz_t_{mat}_{i}', .150 if up else .185, .2, .056 if up else .040, .014, H(mat if up else mat + '_lo'), up, chip=ch, seed=i) for i, (up, ch) in enumerate(((False, 0), (False, .03), (True, 0), (True, 0), (True, .035)))]
    return _tp[mat]

def tile_slope(name, W, Ln, pitch, root, zr, y0=0., side=1, mat='tile', row=.2, course=.1, c=None, seed=0, sagw=.05, x0=0., patch=None, skip=.004):
    """一面坡：局部 x0..x0+W 沿屋脊，屋脊在 y0、zr，往 side*Y 方向下去，坡长 Ln。patch=(x中心, s中心, 半宽, 半高, 材质) 一片补过的瓦。"""
    rng = np.random.default_rng(seed); src = tile_set(mat) + (tile_set(patch[4]) if patch else []); nx = int(W / row); nc = int(Ln / course); P = []; R = []; K = []; al = math.atan(.014 / course)
    for up in (0, 1):
        for i in range(nx + (0 if up else 1)):
            x = (i + (.5 if up else 0)) * row * W / (nx * row); wob = rng.normal(0, .009); ph = rng.uniform(0, 6); dr = rng.normal(0, .010)
            for j in range(nc + 1):
                if rng.random() < skip: continue
                s = Ln - j * course * Ln / (nc * course) + rng.normal(0, .006) + (rng.normal(0, .02) if j == 0 else 0); xx = x + wob + dr * (s - Ln / 2) + .013 * math.sin(s * 1.1 + ph) + rng.normal(0, .005)
                dz = sagw * 1.5 * noise.noise(Vector((x * .42 + seed * 7, s * .5, seed))) + sagw * .35 * noise.noise(Vector((x * 1.9, s * 1.7, seed + 3))) - sagw * .9 * math.sin(math.pi * min(1, max(0, s / Ln)))
                P.append((x0 + xx, y0 + side * (math.cos(pitch) * s), zr - math.sin(pitch) * s + dz + (.070 if up else .046) + rng.normal(0, .002)))
                slip = rng.random() < .012; a = -(pitch - al) + rng.normal(0, .018) + (rng.normal(0, .12) if slip else 0); R.append((a, rng.normal(0, .035), (0 if side > 0 else math.pi) + rng.normal(0, .028 if not slip else .2)))
                k = rng.choice([2, 3, 4], p=[.47, .44, .09]) if up else rng.choice([0, 1], p=[.9, .1]); K.append(k + (5 if patch and abs(x - patch[0] + .25 * noise.noise(Vector((s * 2, seed, 1)))) < patch[2] and abs(s - patch[1] + .2 * noise.noise(Vector((x * 2, seed, 5)))) < patch[3] else 0))
    return inst(name, src, np.array(P), np.array(R), rng.uniform(.95, 1.06, len(P)), c, root, K, seed)

def ridge(name, W, zr, y, root, c, seed=0, mat='tile', tail=.16, sagr=.05, knob=True):
    """屋脊：白灰座上立瓦挤着斜排，中间塌一点，两头微翘；中间一个白灰墩。"""
    mb = MB(); rng = random.Random(seed); n = int(W / .030); f = lambda x: -sagr * math.sin(math.pi * x / W) + .02 * noise.noise(Vector((x * .8, seed, 2)))
    for i in range(int(W / .5)): a = i * .5 - .05; mb.box(a, min(W + .05, a + .53), y - .085, y + .085, zr - .10 + f(a + .25), zr + .045 + f(a + .25), 'lime')
    for i in range(n):
        x = i / n * W; e = min(x, W - x); up = tail * max(0, 1 - e / .8) ** 2; ln = math.radians(16 if x < W / 2 else -16) + rng.gauss(0, .09); h = .15 + rng.gauss(0, .010)
        if rng.random() < .02: continue
        T = Matrix.Translation((x, y + rng.gauss(0, .006), zr + .035 + up + f(x))) @ Matrix.Rotation(ln, 4, 'Y') @ Matrix.Rotation(rng.gauss(0, .05), 4, 'Z'); mb.box(-.012, .012, -.082, .082, 0, h, mat, T)
    if knob: mb.box(W / 2 - .13, W / 2 + .13, y - .055, y + .055, zr + .03 + f(W / 2), zr + .185 + f(W / 2), 'verge'); return mb.done(name, c, root)

def bungalow(name, loc, yaw, W, D, zr, ze, c, seed=0, wall='plaster', wallg='plaster_g', wins=((.2, .9, 1.4, .9), (.52, .9, 1.4, .9), (.83, .9, 1.4, .9)), over=.55, tile='tile', south=False, patch=None, gwin=None, row=.2):
    """老平房：原点在西南角地面；屋脊沿局部 X。局部 +Y 那面坡（朝我们）真瓦，另一面 south=True 才铺。wins: (位置比例, 宽, 窗台高, 高)。"""
    root = empty(name, loc, (0, 0, yaw), c); mb = MB(); ym = D / 2; pitch = math.atan((zr - ze) / (D / 2 + over)); Ln = (D / 2 + over) / math.cos(pitch); zw = zr - math.tan(pitch) * (D / 2) - .08
    N = Face(mb, (W, D, 0), (-1, 0, 0), (0, 1, 0)); S = Face(mb, (0, 0, 0), (1, 0, 0), (0, -1, 0)); wh = [(W * f - w / 2, W * f + w / 2, z, z + h) for f, w, z, h in wins]; N.wall(0, W, 0, zw, wh, wall); S.wall(0, W, 0, zw, [], wall)
    for i, h in enumerate(wh):
        N.box(h[0], h[1], -.2, -.13, h[2], h[3], ('glassdark', 'dark', 'curt_a')[(i + seed) % 3]); q = (h[0] + h[1]) / 2
        for a in (h[0], q - .02, h[1] - .045): N.box(a, a + .045, -.13, -.06, h[2], h[3], 'wood')
        for z in (h[2], h[2] + (h[3] - h[2]) * .62, h[3] - .045): N.box(h[0], h[1], -.13, -.065, z, z + .04, 'wood')
        N.box(h[0] - .08, h[1] + .08, -.02, .08, h[2] - .07, h[2], 'concrete')
        for a in np.arange(h[0] + .1, h[1] - .05, .12): N.tube((a, -.03, h[2]), (a, -.03, h[3]), .008, 'rust', 4)
    for x in (0, W): mb.poly([(x, 0, 0), (x, D, 0), (x, D, zw), (x, ym, zr - .08), (x, 0, zw)], wallg)
    if gwin:
        gy, gz, gw, gh = ym + gwin[0], gwin[1], gwin[2], gwin[3]
        for x, sg in ((0, -1), (W, 1)):
            bx = lambda n0, n1, y0, y1, z0, z1, k: mb.box(min(x + sg * n0, x + sg * n1), max(x + sg * n0, x + sg * n1), y0, y1, z0, z1, k)
            bx(.0, .012, gy, gy + gw, gz, gz + gh, 'dark'); bx(-.02, .07, gy - .1, gy + gw + .1, gz - .08, gz, 'concrete'); bx(-.02, .13, gy - .14, gy + gw + .14, gz + gh + .05, gz + gh + .10, 'verge')
            for y0, y1, z0, z1 in ((gy - .02, gy + .04, gz, gz + gh), (gy + gw - .04, gy + gw + .02, gz, gz + gh), (gy, gy + gw, gz + gh - .05, gz + gh + .01), (gy, gy + gw, gz, gz + .05), (gy, gy + gw, gz + gh * .5 - .018, gz + gh * .5 + .018)): bx(.0, .04, y0, y1, z0, z1, 'wood')
            for i in range(1, 6): bx(.0, .028, gy + gw * i / 6 - .011, gy + gw * i / 6 + .011, gz, gz + gh, 'wood')
            for i in range(int((gw + .28) / .15) + 1): T = Matrix.Translation((x + sg * .06, gy - .12 + i * .15, gz + gh + .15)) @ Matrix.Rotation(sg * .35, 4, 'Y'); mb.box(-.10, .10, -.055, .055, -.012, .014, 'tile', T)
    ov = .16
    for sd in (1, -1):
        ye = ym + sd * (D / 2 + over); mb.poly([(-ov, ym, zr - .05), (W + ov, ym, zr - .05), (W + ov, ye, ze - .05), (-ov, ye, ze - .05)], 'tile_under'); mb.poly([(-ov, ym, zr - .1), (W + ov, ym, zr - .1), (W + ov, ye, ze - .1), (-ov, ye, ze - .1)], 'wood')
        for x in (-ov, W + ov - .05): T = Matrix.Translation((x, ym, zr - .02)) @ Matrix.Rotation(-sd * pitch, 4, 'X'); mb.box(0, .05, 0 if sd > 0 else -Ln, Ln if sd > 0 else 0, -.085, .0, 'verge', T)
        for x in (-.0, W - .12):                                             # 檩条头从山墙伸出来
            for f in (.02, .34, .68): y = ym + sd * f * D / 2; z = zr - .2 - math.tan(pitch) * f * D / 2; mb.tube((-ov - .04 if x < 1 else W, y, z), (0 if x < 1 else W + ov + .04, y, z), .055, 'wood', 7)
    for i in range(int(W / .26)): x = i * .26 + .1; T = Matrix.Translation((x, D - .05, ze + .02 + math.tan(pitch) * over)) @ Matrix.Rotation(-pitch, 4, 'X'); mb.box(0, .07, 0, over + .02, -.14, -.07, 'wood', T)
    mb.done(name + '_shell', c, root); tile_slope(name + '_tn', W + .26, Ln + .04, pitch, root, zr, ym, 1, tile, row, .1, c, seed, x0=-.13, patch=patch)
    if south: tile_slope(name + '_tss', W + .26, Ln + .04, pitch, root, zr, ym, -1, tile, row, .1, c, seed + 50, x0=-.13)
    else: mb = MB(); mb.poly([(-ov, ym, zr + .04), (W + ov, ym, zr + .04), (W + ov, ym - D / 2 - over, ze + .04), (-ov, ym - D / 2 - over, ze + .04)], 'tile_under'); mb.done(name + '_ts', c, root)
    ridge(name + '_ridge', W + .14, zr + .07, ym, root, c, seed, knob=W > 6); return root

# ------------------------------------------------------------------ 马头墙
W1T = [(-3.55, -2.25, 4.25), (-2.25, -1.08, 5.02), (-1.08, 1.08, 5.80), (1.08, 2.25, 5.02), (2.25, 3.55, 4.25)]      # 和 paint.py 里的 tiers 一致
def matou(name, c, x=_W1['x'], yc=_W1['yc'], seed=3):
    """邻居老屋朝东的马头墙：三叠，兰溪长乐村那种两头翘起的瓦檐。墙面在 x，往西是屋子。"""
    mb = MB(); th = .34; rng = np.random.default_rng(seed); src = tile_set('tile'); P = []; R = []; K = []; xm = x - th / 2
    for a, b, z in W1T: mb.box(x - th, x, yc + a, yc + b, 0, z, 'plaster_gable')
    mb.box(x + .001, x + .012, yc - .26, yc + .24, 3.36, 3.96, 'dark'); mb.box(x - .02, x + .09, yc - .36, yc + .34, 3.29, 3.36, 'concrete')                                        # 高处的小窗，窗台、窗楣
    for q in (-.16, -.04, .08): mb.box(x + .012, x + .03, yc + q, yc + q + .03, 3.36, 3.96, 'wood')
    mb.box(x - .02, x + .17, yc - .42, yc + .40, 4.03, 4.08, 'lime'); 
    for i in range(6): P.append((x + .10, yc - .36 + i * .145, 4.15)); R.append((-.35, rng.normal(0, .05), -math.pi / 2 + rng.normal(0, .06))); K.append(2 + i % 2)
    for a, b, z in W1T:
        top = a == -1.08; ol, or_ = top or a < 0, top or a > 0; lo = yc + a - (.20 if ol else 0.); hi = yc + b + (.20 if or_ else 0.); L = hi - lo
        def rise(y): return (.34 * max(0., 1 - (y - lo) / .85) ** 2.1 if ol else 0.) + (.34 * max(0., 1 - (hi - y) / .85) ** 2.1 if or_ else 0.)
        Q = [(lo + L * i / 48, z + rise(lo + L * i / 48)) for i in range(49)]                      # 叠涩：三道挑砖线，跟着弧线走
        for x0, x1, h0, h1, k in ((xm - .20, xm + .20, -.10, -.045, 'lime'), (xm - .235, xm + .235, -.047, .0, 'cornice'), (xm - .29, xm + .29, .0, .034, 'lime'), (xm - .055, xm + .055, .15, .235, 'cornice')): mb.sweep(Q, x0, x1, h0, h1, k)
        W_ = [q for q in Q if yc + a - .001 <= q[0] <= yc + b + .001]
        for q0, q1 in zip(W_, W_[1:]):                                       # 翘起来的角下面补实
            if max(q0[1], q1[1]) - z > .01: mb.box(x - th + .004, x - .004, q0[0], q1[0] + .001, z - .02, (q0[1] + q1[1]) / 2 - .06, 'plaster_gable')
        for s in (1, -1):                                                    # 两面小坡
            m = int(L / .165)
            for i in range(m + 1):
                for up in (0, 1):
                    yy = lo + (i + (.5 if up else 0)) * L / m
                    if yy > hi: continue
                    sl = math.atan((rise(min(hi, yy + .05)) - rise(max(lo, yy - .05))) / .1)
                    for j in range(4): q = .055 + j * .085 + rng.normal(0, .004); P.append((xm + s * q, yy + rng.normal(0, .005), z + rise(yy) + .195 - q * .46 + (.045 if up else .03))); R.append((-.30 + rng.normal(0, .035), sl * (-1 if s > 0 else 1) + rng.normal(0, .05), (-math.pi / 2 if s > 0 else math.pi / 2) + rng.normal(0, .04))); K.append(rng.choice([2, 3, 4], p=[.48, .44, .08]) if up else 0)
        n = int(L / .027)
        for i in range(n):                                                   # 立瓦脊：一片挤一片
            y = lo + i * L / n; sl = math.atan((rise(min(hi, y + .05)) - rise(max(lo, y - .05))) / .1); T = Matrix.Translation((xm + rng.normal(0, .004), y, z + rise(y) + .215)) @ Matrix.Rotation(sl + math.radians(14) * (-1 if y < (lo + hi) / 2 else 1) + rng.normal(0, .06), 4, 'X'); mb.box(-.08, .08, -.0125, .0125, 0, .135 + rng.normal(0, .006), 'tile', T)
        for s, on, ye in ((-1, ol, lo), (1, or_, hi)):                       # 翘角：几片叠高的瓦头
            if on:
                for k in range(5): T = Matrix.Translation((xm, ye - s * (.02 + .035 * k), z + .34 + .20 + .012 * k)) @ Matrix.Rotation(s * (.75 - .12 * k), 4, 'X'); mb.box(-.075, .075, -.014, .014, 0, .23 - .02 * k, 'tile', T)
    inst(name + '_cop', src, np.array(P), np.array(R), None, c, None, K, seed); mb.done(name, c)
    r = empty(name + '_house', (x - th, yc + 3.1, 0), (0, 0, math.pi), c); mb = MB(); mb.box(0, 9, 0, 6.2, 0, 3.3, 'plaster'); mb.poly([(0, 3.1, 4.95), (9, 3.1, 4.95), (9, -.3, 3.3), (0, -.3, 3.3)], 'tile_under'); mb.poly([(0, 3.1, 4.95), (9, 3.1, 4.95), (9, 6.5, 3.3), (0, 6.5, 3.3)], 'tile_under'); mb.done(name + '_body', c, r); pt = math.atan(1.65 / 3.4)
    tile_slope(name + '_tn', 9., 3.75, pt, r, 5.0, 3.1, -1, 'tile', c=c, seed=9); ridge(name + '_rd', 9., 5.05, 3.1, r, c, 4)
    mb = MB(); q = [(x + .03, yc + 3.4, 3.05), (x + .03, yc + 2.3, 2.96), (x + .035, yc + 1.2, 2.98), (x + .03, yc + .1, 2.90), (x + .035, yc - 1.2, 2.93), (x + .03, yc - 2.4, 2.86), (x + .05, yc - 3.5, 2.95)]; mb.path(q, .011, 'wire', 5); mb.path([(p[0] + .01, p[1], p[2] - .05 - .03 * math.sin(p[1] * 3)) for p in q], .007, 'wire_grey', 4); [mb.box(p[0] - .03, p[0] + .015, p[1] - .015, p[1] + .015, p[2] - .06, p[2] + .02, 'porcelain') for p in q[::2]]; mb.done(name + '_cable', c)

# ------------------------------------------------------------------ 三层农民楼
F2, F3, ZR, WB, EW, ED = 3.55, 6.85, 10.05, 3.7, 10.8, 9.4           # 二层、三层、屋面标高；西边两层那间的宽；总宽、进深
SW = [(.95, 2.75, F2 + .95, F2 + 2.55), (WB + .5, WB + 1.4, F2, F2 + 2.4), (WB + 1.5, WB + 3.1, F2 + .9, F2 + 2.5), (8.3, 10.1, F2 + .95, F2 + 2.55), (WB + .7, WB + 2.5, F3 + .95, F3 + 2.5), (8.3, 10.1, F3 + .95, F3 + 2.5), (.95, 2.75, .95, 2.55), (8.3, 10.1, .95, 2.55), (WB + .8, WB + 2.8, .1, 2.6)]
WW = [(1.3, 2.2, F2 + 1.1, F2 + 2.1), (4.4, 5.0, F2 + 1.5, F2 + 2.1), (6.6, 8.1, F2 + .95, F2 + 2.4), (1.3, 2.2, 1.2, 2.2), (6.6, 8.1, 1., 2.4)]       # 西山墙（u 从北往南），跟 paint.py 一致

def window(F, h, kinds, cage=0., grill=None, d=.11, sill='concrete', frame='alu', awn=False):
    """推拉窗：kinds 每扇玻璃的材质，'open' 是推开的（露出黑屋子）。cage: 外凸防盗窗；grill: 平贴的旧铁栅材质。"""
    u0, u1, z0, z1 = h; w = u1 - u0; zt = z0 + (z1 - z0) * .73; fr = .045; n = len(kinds)
    F.box(u0, u1, -.9, -.88, z0, z1, 'dark')
    for i, k in enumerate(kinds):
        a, b = u0 + w * i / n, u0 + w * (i + 1) / n; dd = d + (.028 if i % 2 else 0)
        if k != 'open': F.box(a, b, -dd - .012, -dd, z0, zt, k)
        F.box(a, b, -d - .012, -d, zt, z1, kinds[(i * 2 + 1) % n] if kinds[(i * 2 + 1) % n] != 'open' else 'glassdark')
        for q in (a, b - .032): F.box(q, q + .032, -dd - .015, -dd + .02, z0, zt, frame)
        F.box(a, b, -dd - .015, -dd + .02, z0, z0 + .05, frame)
    for a in (u0, u1 - fr): F.box(a, a + fr, -d - .05, -d + .05, z0, z1, frame)
    for a in (z0, zt - .02, z1 - fr): F.box(u0, u1, -d - .05, -d + .05, a, a + fr, frame)
    for i in range(1, n): F.box(u0 + w * i / n - .018, u0 + w * i / n + .018, -d - .02, -d + .03, zt, z1, frame)
    if sill: F.box(u0 - .08, u1 + .08, -.02, .075, z0 - .075, z0, sill)
    if grill:
        for a in np.arange(u0 + .03, u1, .105): F.tube((a, .02, z0 - .02), (a, .02, z1 + .02), .0065, grill, 4)
        for a in (z0 + .05, (z0 + z1) / 2, z1 - .05): F.box(u0 - .05, u1 + .05, .012, .018, a - .013, a + .013, grill)
    if cage:
        a, b, zz, zc_ = u0 - .08, u1 + .08, z0 - .1, z1 + .12
        for zc in (zz, zz + .30, z0 + (z1 - z0) * .55, zc_): F.tube((a, cage, zc), (b, cage, zc), .011, 'steel'); F.tube((a, 0, zc), (a, cage, zc), .011, 'steel'); F.tube((b, 0, zc), (b, cage, zc), .011, 'steel')
        m = int((b - a) / .11)
        for i in range(m + 1): q = a + (b - a) * i / m; F.tube((q, cage, zz), (q, cage, zc_), .0085, 'steel', 4)
        for i in range(1, 4): q = cage * i / 4; F.tube((a, q, zz), (a, q, zc_), .0085, 'steel', 4); F.tube((b, q, zz), (b, q, zc_), .0085, 'steel', 4)
        for i in range(5): F.box(a, b, cage * i / 5 + .02, cage * i / 5 + .05, zz - .008, zz, 'steel')
        rng = random.Random(int(u0 * 100 + z0 * 10)); q = a + .12                 # 笼子里搁的东西
        while q < b - .2:
            wd = rng.uniform(.12, .3); k = rng.choice(['foam', 'c_green', 'c_red', 'cardboard', 'dark', 'concrete', None, None])
            if k: F.box(q, q + wd, .08, cage - .08, zz, zz + rng.uniform(.10, .26), k)
            q += wd + rng.uniform(.04, .25)
    if awn:                                                                      # 小雨棚
        for i in range(8): a, b = u0 - .15 + (w + .3) * i / 8, u0 - .15 + (w + .3) * (i + 1) / 8; F.mb.poly([F.p(a, .02, z1 + .42), F.p(b, .02, z1 + .42), F.p(b, .62, z1 + .20), F.p(a, .62, z1 + .20)], 'blueshed')
        for a in (u0 - .1, u1 + .1): F.tube((a, .02, z1 + .1), (a, .6, z1 + .2), .012, 'galv'); F.tube((a, .02, z1 + .42), (a, .62, z1 + .2), .012, 'galv')

def rail(mb, pts, h=1.05, k='steel', gap=.12):
    """不锈钢栏杆，pts 是地面折线。"""
    for a, b in zip(pts, pts[1:]):
        a, b = Vector(a), Vector(b); L = (b - a).length; U = V3(0, 0, 1); mb.tube(a + U * h, b + U * h, .028, k, 8); mb.tube(a + U * (h - .16), b + U * (h - .16), .011, k, 5); mb.tube(a + U * .1, b + U * .1, .011, k, 5); n = int(L / gap)
        for i in range(n + 1): p = a.lerp(b, i / n); big = i % 9 == 0; mb.tube(p, p + U * (h if big else h - .16), .022 if big else .0085, k, 8 if big else 4)

def garment(name, kind, w, h, mat, top, yaw, c, root, seed=0, amp=.022):
    """晾着的一件：top=(x,y,z) 上沿中点，沿 yaw 方向挂。shirt / pants / sheet / towel"""
    rng = random.Random(seed); nx, ny = 26, 22; V = []; UV = []; keep = {}; ph = [rng.uniform(0, 6.28) for _ in range(5)]; fa = rng.uniform(1.6, 3.2)
    def ins(u, v):
        x = abs(u - .5) * 2
        if kind == 'shirt': return x < (.60 - .04 * math.cos(v * 3)) if v > .30 else (x < .60 + .40 * min(1, max(0, (v + .03) / .10)) and not (x < .16 and v < .05)) and not (x > .62 and v > .30)
        if kind == 'pants': return x < .62 + .1 * v if v < .30 else .05 < x < (.72 - .10 * v)
        return True
    for j in range(ny + 1):
        for i in range(nx + 1):
            u, v = i / nx, j / ny; f = .35 + .65 * v; y = .035 * f * math.sin(6.283 * fa * u + ph[0] + v * 1.2) + .016 * f * math.sin(6.283 * 5.3 * u + ph[1] - v) + .02 * v * math.sin(4 * v + ph[2]); sg = -.035 * math.sin(math.pi * ((u * (3 if w > 1 else 1)) % 1)) * (1 - v)
            V.append(((u - .5) * w * (1 - .03 * math.sin(3 * v + ph[3])), y, -v * h * (1 + .02 * math.sin(6 * u + ph[4])) + sg))
    F = []; U = []
    for j in range(ny):
        for i in range(nx):
            if ins((i + .5) / nx, (j + .5) / ny): q = (j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i); F.append(q); U += [((k % (nx + 1)) / nx, (k // (nx + 1)) / ny) for k in q]
    ob = mesh_obj(name, V, F, H(mat), c, True, U); a = ob.data.attributes.new('sw', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.repeat(np.linspace(0, 1, ny + 1) ** 1.3, nx + 1).astype('f')); parent(ob, root); place(ob, top, (0, 0, yaw)); return wave_mod(ob, amp, 1.1, .8, (.3, 1., .15))

def pots(mb, plants, rng, x0, x1, y0, y1, z, n, tall=.45):
    """一溜花盆、泡沫箱，plants 收集叶簇位置。"""
    for i in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1); k = rng.choice(['foam', 'clay', 'c_red', 'dark', 'foam', 'concrete'])
        if k == 'foam': w = rng.uniform(.2, .3); mb.box(x - w, x + w, y - .14, y + .14, z, z + .2, 'foam'); q = 5
        else: r = rng.uniform(.09, .16); mb.lathe([(0, 0), (r * .7, 0), (r, r * 1.7), (r * .9, r * 1.7), (r * .85, r * 1.5), (0, r * 1.5)], (x, y, z), 'rust' if k == 'clay' else k, 12); q = 3
        for _ in range(q): plants.append((x + rng.uniform(-.14, .14), y + rng.uniform(-.08, .08), z + rng.uniform(.18, .22), rng.uniform(.5, 1.25) * tall / .45))

def farmhouse(c, loc=(14.4, .4, 0), yaw=-8.):
    """2000 年代三层楼：南面贴米白条砖（缝黑、发黄），西山墙水泥抹面刷过白、二十年雨水；西边一间两层，上面是晒台。局部原点=西南角。"""
    root = empty('E1', loc, (0, 0, math.radians(yaw)), c); mb = MB(); W, D = EW, ED; rng = random.Random(12); plants = []
    S = Face(mb, (0, 0, 0), (1, 0, 0), (0, -1, 0)); Wt = Face(mb, (0, D, 0), (0, -1, 0), (-1, 0, 0)); W3 = Face(mb, (WB, D, 0), (0, -1, 0), (-1, 0, 0)); E = Face(mb, (W, 0, 0), (0, 1, 0), (1, 0, 0)); Nn = Face(mb, (W, D, 0), (-1, 0, 0), (0, 1, 0))
    S.wall(0, W, 0, F3, [h for h in SW if h[2] < F3], 'e1s', reveal='tilewhite'); S.wall(WB, W, F3, ZR, [h for h in SW if h[2] > F3], 'e1s', reveal='tilewhite'); Wt.wall(0, D, 0, F3, WW, 'e1w', reveal='cement'); w3 = [(5.4, 6.3, F3 + .05, F3 + 2.15), (7.1, 8.5, F3 + .9, F3 + 2.3)]; W3.wall(0, D, F3, ZR, w3, 'e1w', reveal='cement'); E.wall(0, D, 0, ZR, [], 'cement')
    nw = [(1.2, 2.6, z + 1., z + 2.4) for z in (0, F2, F3)] + [(4.4, 5.1, z + 1.5, z + 2.2) for z in (0, F2, F3)] + [(8., 9.4, F2 + 1., F2 + 2.4)]; Nn.wall(0, W - WB, 0, ZR, [h for h in nw if h[1] < W - WB], 'cement'); Nn.wall(W - WB, W, 0, F3, [h for h in nw if h[0] > W - WB], 'cement')
    for h in nw: window(Nn, h, ('glassblue', 'glassdark') if h[1] - h[0] > 1 else ('glassdark',), grill='rust' if h[2] < 3 else None)
    # 南面窗：每扇不一样
    window(S, SW[0], ('curt_a', 'glassblue', 'open', 'curt_a'), .42, awn=True); window(S, SW[1], ('glassdark',), sill=None); window(S, SW[2], ('glassblue', 'curt_c', 'glassdark')); window(S, SW[3], ('glassblue', 'curt_b', 'curt_b', 'glassblue'), .42, awn=True); window(S, SW[4], ('curt_b', 'open', 'glassblue', 'glassdark')); window(S, SW[5], ('glassblue', 'glassblue', 'curt_c', 'open')); window(S, SW[6], ('glassdark', 'curt_a', 'glassdark')); window(S, SW[7], ('glassdark', 'curt_a', 'glassdark')); S.box(SW[8][0], SW[8][1], -.12, -.05, .1, 2.6, 'steel')
    # 西山墙窗：一扇带旧铁栅、窗帘半拉，一扇卫生间糊纸，一扇开着
    window(Wt, WW[0], ('curt_b', 'open')); window(Wt, WW[1], ('paper',)); window(Wt, WW[2], ('glassblue', 'curt_c', 'glassdark'), grill='rust'); window(Wt, WW[3], ('glassdark', 'glassdark')); window(Wt, WW[4], ('glassdark', 'curt_a', 'glassdark')); window(W3, w3[1], ('curt_a', 'glassblue')); W3.box(w3[0][0], w3[0][1], -.1, -.05, w3[0][2], w3[0][3], 'c_green'); W3.box(w3[0][0] + .08, w3[0][1] - .08, -.055, -.04, w3[0][2] + 1.1, w3[0][3] - .15, 'glassdark')
    for i in range(7): a, b = 5.0 + 2. * i / 7, 5.0 + 2. * (i + 1) / 7; mb.poly([W3.p(a, .02, F3 + 2.72), W3.p(b, .02, F3 + 2.72), W3.p(b, 1.25, F3 + 2.38), W3.p(a, 1.25, F3 + 2.38)], 'blueshed')         # 晒台门口的阳光板雨棚
    for a in (5.05, 6.95): W3.tube((a, .02, F3 + 2.72), (a, 1.25, F3 + 2.38), .014, 'galv'); W3.tube((a, .02, F3 + 2.2), (a, 1.15, F3 + 2.38), .012, 'galv')
    for z in (F2, F3): S.box(-.03, W + .03, -.01, .04, z - .32, z, 'maroon')          # 楼板线：一道暗红砖
    mb.box(-.022, .0, 0, .52, 0, F3, 'tilewhite')                                     # 砖只包过墙角半米，再往后就是水泥
    mb.box(0, W, 0, D, F3 - .02, F3, 'cornice'); mb.box(WB - .45, W + .45, -.55, D + .4, ZR, ZR + .15, 'cornice'); mb.box(WB - .1, W + .1, -.2, D + .1, ZR + .15, ZR + .72, 'cornice'); mb.box(WB + .1, W - .1, 0, D - .1, ZR + .66, ZR + .70, 'cornice'); mb.box(5.6, 8.4, 5.2, 8.2, ZR + .7, ZR + 2.5, 'cement'); mb.box(5.4, 8.6, 5.0, 8.4, ZR + 2.5, ZR + 2.62, 'cornice')
    mb.box(0, WB, 0, .12, F3, F3 + .26, 'e1s'); mb.box(0, .12, 0, D, F3, F3 + .26, 'e1w'); mb.box(0, WB, D - .12, D, F3, F3 + .26, 'cement')
    for a, b, q, r in ((-.03, .15, -.03, D + .02), (0, WB, -.03, .15), (0, WB, D - .15, D + .03)): mb.box(a, b, q, r, F3 + .26, F3 + .31, 'cornice')      # 压顶
    rail(mb, [(WB, .06, F3 + .31), (.06, .06, F3 + .31), (.06, D - .06, F3 + .31), (WB, D - .06, F3 + .31)], .72)
    mb.box(WB, W, -1.25, .0, F2 - .16, F2, 'cornice'); mb.box(WB, W, -1.25, -1.13, F2 - .16, F2 + .25, 'tilewhite'); mb.box(WB, WB + .12, -1.25, 0, F2 - .16, F2 + .25, 'tilewhite'); rail(mb, [(WB + .06, 0, F2 + .25), (WB + .06, -1.19, F2 + .25), (W - .06, -1.19, F2 + .25), (W - .06, 0, F2 + .25)], .85)
    mb.box(WB, W, -1.25, .0, F3 - .16, F3 - .02, 'cornice'); mb.box(WB, W, -1.25, -1.15, F3 - .16, F3 + .1, 'tilewhite'); mb.box(WB, WB + .1, -1.25, 0, F3 - .16, F3 + .1, 'tilewhite'); rail(mb, [(WB + .06, 0, F3 + .1), (WB + .06, -1.19, F3 + .1), (W - .06, -1.19, F3 + .1)], .9)
    # 落水管：接头、抱箍、弯头；黑水管；穿墙管
    for y, z1 in ((.72, F3 + .05), (D - .5, F3 + .1)):
        mb.path([(-.02, y, z1), (-.11, y, z1 - .12), (-.085, y, z1 - .35), (-.085, y, 0)], .055, 'pvc', 10)
        for z in np.arange(1., z1 - .4, 1.55): mb.tube((-.085, y, z), (-.085, y, z + .07), .064, 'pvc', 10); mb.box(-.10, 0, y - .07, y + .07, z + .6, z + .62, 'galv')
    mb.path([(WB - .11, .6, ZR), (WB - .11, .6, F3 + .3), (WB - .3, .6, F3 + .12)], .05, 'pvc', 9); Wt.path([(3.55, .03, 0), (3.55, .03, 5.9), (3.6, .035, 6.6), (3.55, .12, F3 + .5)], .016, 'wire', 5); Wt.path([(4.75, .05, F2 + 1.35), (4.75, .05, 1.2), (4.9, .05, .2)], .045, 'pvc', 8); Wt.tube((4.75, -.1, F2 + 1.35), (4.75, .06, F2 + 1.35), .045, 'pvc', 8)
    Wt.box(3.7, 4.05, .0, .13, 5.98, 6.3, 'galv'); Wt.box(3.74, 4.01, .13, .135, 6.02, 6.26, 'dark')                 # 排油烟口
    # 明线：楼板线下拉过去，中间垂下来
    for k, (z, sag, r, m) in enumerate(((F2 - .22, .05, .010, 'wire'), (F2 - .30, .09, .007, 'wire_grey'), (F3 - .42, .06, .007, 'wire'), (F2 + .62, .12, .006, 'wire'))):
        L = [0.1, 2.3, 4.2, 6.1, 8.9]; [Wt.path([(p[0], .03, p[2]) for p in catenary((a, 0, z + .02 * ((i * 7 + k) % 3)), (b, 0, z + .02 * ((i * 7 + 7 + k) % 3)), sag * (.6 + .3 * ((i + k) % 3)), 8)], r, m, 4) for i, (a, b) in enumerate(zip(L, L[1:]))]
    Wt.path([(8.9, .03, F2 - .2), (8.88, .03, 1.9)], .012, 'wire', 5); Wt.box(8.6, 9.1, 0, .16, 1.3, 1.95, 'acwhite')
    # 晒台：太阳能热水器、不锈钢水箱、卫星锅、杂物
    x0, y0, z = .85, 5.7, F3
    for i in range(18): x = x0 + i * .088; mb.tube((x, y0, z + .35), (x, y0 + 1.2, z + 1.55), .026, 'tube_dark', 8)
    mb.lathe([(.0, 0), (.20, 0), (.235, .04), (.24, .3), (.235, 1.80), (.20, 1.84), (0, 1.84)], (x0 - .17, y0 + 1.36, z + 1.68), 'steel', 22, 'x')
    for x in (x0 - .05, x0 + 1.55): mb.path([(x, y0 - .02, z), (x, y0 - .02, z + .32), (x, y0 + 1.36, z + 1.46), (x, y0 + 1.36, z)], .016, 'galv', 5); mb.tube((x, y0 - .02, z + .02), (x, y0 + 1.36, z + .02), .014, 'galv', 5); mb.tube((x, y0 + .7, z + .9), (x, y0 + 1.36, z + .05), .010, 'galv', 5)
    mb.tube((x0 - .05, y0 + 1.36, z + .7), (x0 + 1.55, y0 + 1.36, z + 1.3), .010, 'galv', 5); mb.path([(x0 - .2, y0 + 1.36, z + 1.6), (x0 - .32, y0 + 1.3, z + 1.1), (x0 - .3, y0 + 1.0, z + .1), (.2, y0 + .9, z + .05)], .02, 'c_red', 6)
    mb.lathe([(0, 1.62), (.12, 1.60), (.46, 1.46)] + [(.49 - (.018 if i % 2 else 0), 1.42 - i * .055) for i in range(20)] + [(.44, .32), (0, .30)], (.95, 8.45, z), 'steel', 28)
    for a in range(4): q = math.radians(45 + 90 * a); mb.tube((.95 + .44 * math.cos(q), 8.45 + .44 * math.sin(q), z), (.95 + .4 * math.cos(q), 8.45 + .4 * math.sin(q), z + .36), .02, 'galv', 5)
    mb.path([(.95, 8.45, z + 1.6), (.95, 8.45, z + 1.78), (.5, 8.45, z + 1.78), (.4, 8.45, z + .1)], .014, 'pvc', 5)
    T = Matrix.Rotation(math.radians(48), 4, 'X') @ Matrix.Rotation(math.radians(14), 4, 'Y'); mb.lathe([(r * .1, .55 * (r * .1) ** 2) for r in range(5)] + [(.40, .10), (.30, .06), (.0, .012)], (2.9, .55, z + .95), 'acwhite', 22, T=T.to_3x3()); mb.tube((2.9, .55, z), (2.9, .55, z + .95), .025, 'galv', 6); mb.tube((2.9, .55, z + .9), Vector((2.9, .55, z + .95)) + T.to_3x3() @ V3(0, 0, .42), .008, 'galv', 5)
    pots(mb, plants, rng, .3, .42, .5, 5.4, z, 11, .55); pots(mb, plants, rng, .6, 3.3, .28, .42, z, 7, .5); mb.box(2.2, 3.3, 1.2, 1.7, z, z + .55, 'cardboard'); mb.box(2.3, 3.2, 1.2, 1.65, z + .55, z + .8, 'sack'); mb.box(1.4, 1.9, .9, 1.3, z, z + .4, 'c_blue'); mb.lathe([(0, 0), (.17, 0), (.21, .28), (.2, .28), (.16, .02), (0, .02)], (1.1, 1.5, z), 'c_red', 16)
    for i in range(6): mb.tube((3.45, 1.9 + i * .09, z), (3.62, 1.95 + i * .1, z + 1.9 + .1 * (i % 3)), .02, 'wood', 6)
    # 二层阳台：泡沫箱、盆、拖把、纸箱、旧柜子
    z = F2; pots(mb, plants, rng, WB + .3, 7.4, -1.02, -.95, z + .0, 9, .8); mb.box(WB + .25, WB + .75, -.55, -.1, z, z + .95, 'cardboard'); mb.box(WB + .25, WB + .7, -.5, -.12, z + .95, z + 1.25, 'sack'); mb.box(WB + 3.4, WB + 4.3, -.5, -.05, z, z + 1.1, 'wood'); mb.tube((WB + .12, -1.0, z + .1), (WB + .2, -.7, z + 1.55), .012, 'wood', 6); mb.lathe([(0, -.16), (.08, -.1), (.05, .05), (.0, .08)], (WB + .2, -.7, z + 1.5), 'sack', 8); mb.lathe([(0, 0), (.2, 0), (.24, .16), (.23, .16), (.19, .02), (0, .02)], (5.2, -1.0, z + .25 + .85), 'c_red', 16); pots(mb, plants, rng, WB + .3, W - .4, -1.0, -.9, F3, 10, .6)
    mb.tube((WB + .1, -.85, F3 - .30), (8.2, -.85, F3 - .30), .013, 'steel', 6); [mb.tube((x, -.85, F3 - .30), (x, -.85, F3 - .16), .008, 'steel', 4) for x in (WB + .4, 6., 8.)]
    # 晒台晾衣绳
    zl = F3 + 2.02; mb.tube((.42, .55, F3), (.42, .55, zl + .05), .022, 'galv', 6); mb.tube((.42, 5.25, F3), (.42, 5.25, zl + .05), .022, 'galv', 6); mb.path(catenary((.42, .55, zl), (.42, 5.25, zl), .06, 10), .007, 'wire', 4)
    # 屋顶天线
    mb.tube((8.9, 1.2, ZR + .7), (8.9, 1.2, ZR + 3.1), .018, 'galv', 6); mb.tube((8.3, 1.2, ZR + 2.95), (9.7, 1.2, ZR + 2.95), .010, 'galv', 5); [mb.tube((8.35 + i * .21, 1.2 - .42 + i * .035, ZR + 2.95), (8.35 + i * .21, 1.2 + .42 - i * .035, ZR + 2.95), .006, 'galv', 4) for i in range(7)]
    mb.done('E1_shell', c, root, smooth=32)
    # 衣服
    for i, (k, w, h, m, y) in enumerate((('sheet', 1.75, 1.42, 'cl_quilt', 1.55), ('shirt', .74, .72, 'cl_white', 2.86), ('pants', .46, 1.02, 'cl_navy', 3.46), ('shirt', .78, .74, 'cl_check', 4.08), ('towel', .36, .74, 'cl_stripe', 4.62), ('pants', .44, .98, 'cl_grey', 5.02))): garment(f'E1_cl{i}', k, w, h, m, (.42, y, zl - .05 * math.sin(math.pi * (y - .55) / 4.7)), math.pi / 2 + rng.uniform(-.05, .05), c, root, i)
    for i, (k, w, h, m, x) in enumerate((('shirt', .72, .72, 'cl_pink', 4.35), ('pants', .46, 1.0, 'cl_grey', 4.95), ('shirt', .75, .75, 'cl_stripe', 5.5), ('sheet', 1.1, 1.2, 'cl_green', 6.5), ('shirt', .7, .7, 'cl_white', 7.4))): garment(f'E1_cb{i}', k, w, h, m, (x, -.85, F3 - .33), rng.uniform(-.25, .25), c, root, i + 20)
    P = np.array([p[:3] for p in plants]); inst('E1_plants', [leaf_cluster('hz_pot0', 'orange_leaf', 26, .2, .09, .5, .4, seed=3), leaf_cluster('hz_pot1', 'hack_leaf', 24, .16, .07, .6, .3, seed=4), leaf_cluster('hz_pot2', 'bamboo_leaf', 26, .24, .16, .10, .5, seed=5)], P, np.array([(rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(0, 6.28)) for _ in P]), np.array([p[3] for p in plants]), c, root)
    # 空调外机：支架、百叶、包白布带的管子、滴水管
    ac = MB(); aircon('E1_acA', (-.225, D - 5.8, F2 + .5), -math.pi / 2 + .02, root, c, 0); aircon('E1_acB', (-.225, D - 3.0, F2 + .15), -math.pi / 2 - .03, root, c, 1, .96); aircon('E1_acC', (WB - .225, D - 4.0, F3 + .9), -math.pi / 2, root, c, 1)
    def pipes(F, u, z, top, sd, seed):
        """从阀门出来的一束：先露一小截铜管，再是缠了白胶带的粗管，贴墙歪歪扭扭上去进墙洞；滴水软管和电源线单走。"""
        rg = random.Random(seed); J = lambda q=.014: rg.uniform(-q, q)
        for k in (0, 1): F.path([(u, .23, z + .13 + .07 * k), (u + sd * .035, .23, z + .125 + .07 * k), (u + sd * .075, .21, z + .10 + .05 * k)], .009, 'copper', 6)
        P = [(u + sd * .06, .215, z + .125), (u + sd * .115, .18, z + .055), (u + sd * .175, .10, z + .07), (u + sd * .205, .055, z + .20), (u + sd * (.19 + J()), .045, z + .42), (u + sd * (.205 + J()), .05, z + .42 + (top - .42) * .45), (u + sd * (.19 + J()), .045, z + top - .16), (u + sd * .185, .035, z + top - .03), (u + sd * .18, -.06, z + top + .03)]
        wrapped(F, P, .031, seed); [F.box(u + sd * .19 - .055, u + sd * .19 + .055, .0, .012, zz, zz + .022, 'galv') for zz in (z + .52, z + top - .30)]; F.mb.lathe([(0, .02), (.05, .012), (.066, 0), (.0, -.01)], F.p(u + sd * .182, .008, z + top + .015), 'cornice', 10, T=(F.T.to_3x3() @ Matrix.Rotation(-math.pi / 2, 3, 'X')))
        F.path([F_ for F_ in spline([(u + sd * .03, .20, z + .05), (u + sd * .09, .15, z - .12), (u + sd * .05, .07, z - .42), (u + sd * .085, .05, z - .85), (u + sd * .06, .06, z - 1.5)], 6)], .0095, 'hose', 6); F.path(spline([(u, .26, z + .33), (u + sd * .10, .16, z + .20), (u + sd * .17, .06, z + .27), (u + sd * .235, .03, z + .62), (u + sd * .23, .03, z + top - .1)], 6), .0055, 'wire', 4)
    Wa = Face(ac, (0, D, 0), (0, -1, 0), (-1, 0, 0)); pipes(Wa, 6.21, F2 + .5, 1.42, 1, 1); pipes(Wa, 3.40, F2 + .15, 1.66, 1, 2); pipes(Face(ac, (WB, D, 0), (0, -1, 0), (-1, 0, 0)), 4.41, F3 + .9, .85, 1, 3); ac.done('E1_ac', c, root, smooth=50); return root

def spline(P, n=8):
    """Catmull-Rom 加密"""
    P = [np.array(p, float) for p in P]; Q = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; O = []
    for i in range(1, len(Q) - 2):
        for k in range(n): t = k / n; O.append(.5 * (2 * Q[i] + (Q[i + 1] - Q[i - 1]) * t + (2 * Q[i - 1] - 5 * Q[i] + 4 * Q[i + 1] - Q[i + 2]) * t * t + (3 * Q[i] - Q[i - 1] - 3 * Q[i + 1] + Q[i + 2]) * t ** 3))
    return [tuple(p) for p in O + [P[-1]]]

def wrapped(F, P, r, seed=0):
    """缠胶带的保温管：一圈压一圈，圈边略鼓、颜色深浅交替，粗细不匀。"""
    rg = random.Random(seed); Q = np.array(spline(P, 24)); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); st = np.arange(0, L[-1], .019); C = np.stack([np.interp(st, L, Q[:, i]) for i in range(3)], 1); R = [r * (1 + .10 * noise.noise(Vector((q * 3.1, seed, 1))) + rg.uniform(-.025, .025)) for q in st]
    for i in range(len(C) - 1): k = i % 2; F.mb.tube(F.p(*C[i]), F.p(*C[i + 1]), R[i] * (1.05 if k else .985), 'tape' if k else 'tape2', 9, R[i + 1] * (1.0 if k else .97), cap=False)

_acm = {}
def aircon(name, loc, rz, root, c, tone=0, s=1.):
    """Poly Haven exterior_aircon_unit 里没生锈的那台（自带网罩、黑扇叶、阀门、支架），材质重调：塑料壳发黄、挂灰、边上有锈。"""
    if 'me' not in _acm or _acm['me'].name not in bpy.data.meshes:
        old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f'{MODEL}/exterior_aircon_unit/exterior_aircon_unit.gltf'); new = [o for o in bpy.data.objects if o not in old]      # 自己导一份：house_out 会把公共集合里的本色那台拿掉
        _acm.clear(); _acm['me'] = [o for o in new if o.type == 'MESH' and 'rusted' not in o.name][0].data.copy(); [bpy.data.objects.remove(o) for o in new]; T_ = f'{MODEL}/exterior_aircon_unit/textures/exterior_aircon_unit_'
        for q, (tint, dirt) in enumerate((((1.13, .975, .635), .55), ((1.0, .855, .54), .75))):
            t = NT(f'hz_ac_body{q}'); uv = t.coord('UV'); o = t.coord('Object'); col = t.tex(T_ + '01_diff_1k.jpg', uv, box=False); ru = t.tex(T_ + 'rusted_01_diff_1k.jpg', uv, box=False); n0 = t.noise(o, 5.5, 5., .65); col = t.mix(t.rng(n0, .46, .62, 0., .8), col, ru); col = t.mix(1., col, tint, 'MULTIPLY')
            n = t.noise(t.map(o, (7., 7., .9)), 2.2, 6., .65); z = t.sep(o)[2]; col = t.mix(t.math('MULTIPLY', t.rng(n, .40, .68, 0., 1.), dirt), col, (.105, .085, .055)); col = t.mix(t.rng(z, .0, .16, .45, 0.), col, (.12, .08, .045))
            t.set(Base_Color=col, Roughness=.62, Specular_IOR_Level=.35, Normal=t.n('ShaderNodeNormalMap', Color=t.tex(T_ + '01_nor_gl_1k.jpg', uv, True, box=False), Strength=1.).outputs[0]); _acm['b%d' % q] = hz(t.mat)
            t = NT(f'hz_ac_net{q}'); a = t.tex(T_ + '01_opacity_1k.jpg', t.coord('UV'), True, box=False); t.set(Base_Color=(*[x * y for x, y in zip((.20, .185, .15), tint)], 1.), Roughness=.6, Alpha=a); _acm['n%d' % q] = hz(t.mat)
    me = _acm['me'].copy(); nm = [m.name if m else '' for m in me.materials]
    for i, x in enumerate(nm): me.materials[i] = _acm[('n' if '_02' in x else 'b') + str(tone)]
    ob = bpy.data.objects.new(name, me); link(ob, c); parent(ob, root); place(ob, loc, (0, 0, rz), s); fan = MB(); rg = random.Random(name); a0 = rg.uniform(0, 6)          # 网罩后面的三片扇叶
    for k in range(3):
        P = [];
        for e, y in ((0., -.052), (.33, -.046), (.66, -.036), (1., -.024)): P.append([(-.11 + r * math.cos(a0 + k * 2.094 + e * 1.15 + sk), y, .325 + r * math.sin(a0 + k * 2.094 + e * 1.15 + sk)) for r, sk in ((.045, 0.), (.12, .10), (.192, .30))])
        for i in range(3):
            for j in range(2): fan.poly([P[i][j], P[i][j + 1], P[i + 1][j + 1], P[i + 1][j]], 'fan')
    fan.tube((-.11, -.060, .325), (-.11, -.02, .325), .048, 'fan', 14); return fan.done(name + '_fan', c, ob)

def boxhouse(name, loc, yaw, W, D, n, c, wall='plaster_far', roof='flat', seed=0):
    """远处的楼：盒子加窗格，平顶带水箱或红/灰瓦坡顶。"""
    r = empty(name, loc, (0, 0, yaw), c); mb = MB(); rng = random.Random(seed); H_ = 3.2 * n
    for F, L in ((Face(mb, (0, 0, 0), (1, 0, 0), (0, -1, 0)), W), (Face(mb, (0, D, 0), (0, -1, 0), (-1, 0, 0)), D), (Face(mb, (W, 0, 0), (0, 1, 0), (1, 0, 0)), D), (Face(mb, (W, D, 0), (-1, 0, 0), (0, 1, 0)), W)):
        m = max(2, int(L / 3.1)); hs = [(L * (i + .5) / m - w, L * (i + .5) / m + w, 3.2 * f + 1., 3.2 * f + 2.45) for f in range(n) for i in range(m) for w in [rng.choice([.45, .75, .9])] if rng.random() < .85]; F.wall(0, L, 0, H_, hs, wall)
        for h in hs: F.box(h[0], h[1], -.14, -.1, h[2], h[3], rng.choice(['glassblue', 'glassdark', 'curt_a', 'curt_c'])); F.box((h[0] + h[1]) / 2 - .03, (h[0] + h[1]) / 2 + .03, -.1, -.05, h[2], h[3], 'alu')
        for f in range(1, n + 1): F.box(-.05, L + .05, -.02, .06, 3.2 * f - .22, 3.2 * f, 'cornice')
    if roof == 'flat': mb.box(-.3, W + .3, -.3, D + .3, H_, H_ + .14, 'cornice'); mb.box(0, W, 0, D, H_ + .1, H_ + .8, wall); mb.lathe([(0, 1.6), (.5, 1.4), (.5, .3), (0, .3)], (W * .3, D * .5, H_ + .7), 'steel', 14); mb.box(W * .5, W * .85, D * .3, D * .8, H_ + .5, H_ + 2.9, wall)
    else:
        k = 'tile_red' if roof == 'red' else 'tile'; o = .5
        for a, b in ((-1, 0), (1, 1)): y = D / 2 + a * (D / 2 + o); mb.poly([(-o, y, H_ - .1), (W + o, y, H_ - .1), (W + o, D / 2, H_ + D * .27), (-o, D / 2, H_ + D * .27)], k)
        for x in (0, W): mb.poly([(x, 0, H_), (x, D, H_), (x, D / 2, H_ + D * .27)], wall)
    mb.done(name + '_m', c, r); return r

# ------------------------------------------------------------------ 电线杆和电线
def pole(name, x, y, h, c, yaw=0., seed=0, lamp=False, coil=4.35, drops=()):
    """水泥电杆：横担、瓷瓶、抱箍、分线盒、杆号牌；富余的光缆盘在十字预留架上（四道扎带，上下各有引线贴杆走）。
    返回 (瓷瓶脖子的世界坐标列表, 取杆上任意局部点的函数)。"""
    rg = random.Random(seed); r = empty(name, (x, y, 0), (math.radians(rg.uniform(-1.2, 1.2)), math.radians(rg.uniform(-1.6, 1.6)), yaw), c); mb = MB(); mb.tube((0, 0, -.3), (0, 0, h), .128, 'concrete', 18, .078); top = []
    band = lambda z, k='galv', t=.022: mb.lathe([(.118 - .0066 * z, -t), (.136 - .0066 * z, -t), (.136 - .0066 * z, t), (.118 - .0066 * z, t)], (0, 0, z), k, 16)
    for z, w, tl in ((h - .32, .78, .02), (h - .98, .55, -.03)):
        T = Matrix.Translation((0, .1, z)) @ Matrix.Rotation(tl, 4, 'Y'); mb.box(-w, w, -.03, .03, -.028, .028, 'galv', T); band(z, t=.035); band(z - .42)
        for q in (-1, 1): mb.tube((q * w * .6, .1, z - .02), (0, .1, z - .42), .011, 'galv', 4)
        for q in (-.94, -.35, .35, .94) if w > .6 else (-.9, .9):
            p = T @ V3(q * w, 0, .03); mb.lathe([(0, -.09), (.012, -.09), (.012, .0), (.036, .0), (.040, .022), (.058, .045), (.040, .072), (.034, .090), (.052, .104), (.052, .122), (.022, .136), (0, .138)], p, 'porcelain', 12); nk = p + V3(0, .036, .086); top.append(nk)
            mb.path([p + V3(.040 * math.cos(t), .040 * math.sin(t), .086) for t in np.linspace(0, 6.283, 9)], .0055, 'wire', 4); mb.tube(nk + V3(-.11, 0, -.004), nk + V3(.11, 0, -.004), .0085, 'wire', 5)        # 绑线、包带
    if coil:
        zc, R0, yc = coil, .235, .175; band(zc + .02, t=.03); mb.box(-.03, .03, .08, .15, zc - .03, zc + .05, 'galv')
        for q in (math.pi / 4, -math.pi / 4): T = Matrix.Translation((0, .150, zc)) @ Matrix.Rotation(q, 4, 'Y'); mb.box(-.31, .31, -.005, .005, -.016, .016, 'galv', T); [mb.box(e - .008, e + .008, .0, .085, -.016, .016, 'galv', T) for e in (-.302, .302)]
        for k in range(13):                                                                          # 缆圈：一匝一匝叠着，两三匝松的
            loose = k in (4, 9); R = R0 + rg.uniform(-.016, .016) + (.022 if loose else 0); dy = yc + rg.uniform(-.022, .022); dz = -.028 if loose else 0; p0 = rg.uniform(0, 6.28); cx, cz = rg.uniform(-.006, .006), rg.uniform(-.006, .006)
            mb.path([(cx + R * math.cos(t) * (1 + .02 * math.sin(2 * t + p0)), dy + .008 * math.sin(3 * t + p0), zc + cz + dz * (1 - math.sin(t)) * .5 + R * math.sin(t) * (1 + .02 * math.cos(3 * t + p0))) for t in np.linspace(0, 6.283, 27)], .0062 if k % 3 else .0080, 'wire', 5)
        for t in (.785, 2.356, 3.927, 5.498, 1.571): p = V3(R0 * math.cos(t), yc, zc + R0 * math.sin(t)); d = V3(-math.sin(t), 0, math.cos(t)); mb.tube(p - d * .013, p + d * .013, .036, 'wire_grey' if t < 5 else 'galv', 9); mb.tube(p + V3(0, .034, 0), p + V3(.012, .075, -.018), .0028, 'wire_grey', 4)                         # 扎带，留着尾巴
        for k, (dx, r_) in enumerate(((.012, .0085), (-.026, .0062))):                               # 上引线：从吊线上下来贴着杆进盘；下引线：出盘到分线盒
            mb.path([(dx - .05, .135, 5.60 - .15 * k), (dx - .02, .150, 5.45 - .15 * k), (dx, .128, 5.2), (dx, .125, 4.95), (dx + .03, .15, zc + .42), (dx + .10, yc, zc + .30), (R0 * .82, yc, zc + .14), (R0, yc, zc - .02)], r_, 'wire', 5); mb.path([(-R0, yc, zc + .02), (-R0 * .80, yc, zc - .16), (-.10 + dx, .165, zc - .32), (dx - .01, .140, zc - .46), (dx, .132, 3.70), (dx, .155, 3.38)], r_, 'wire', 5)
        for z in (5.05, 4.86, zc - .52, 3.72): band(z, t=.008)
        mb.box(-.13, .13, .115, .225, 3.02, 3.38, 'boxgrey'); mb.box(-.138, .138, .112, .24, 3.375, 3.392, 'boxgrey'); mb.box(-.118, .118, .225, .229, 3.035, 3.36, 'boxgrey'); mb.box(.085, .10, .229, .236, 3.17, 3.21, 'dark'); mb.box(-.07, .03, .229, .2305, 3.24, 3.31, 'foam'); mb.box(-.06, .02, .2305, .231, 3.285, 3.30, 'c_red'); [mb.tube((q, .17, 3.02), (q + .01, .15, 2.86), .009, 'wire', 5) for q in (-.08, -.03, .05)]; band(3.32, t=.012); band(3.02, t=.012); mb.box(-.10, .12, -.24, -.12, 3.5, 3.78, 'dark')
        for z in (5.72, 5.55, 5.40): band(z, t=.02); mb.box(-.012, .012, .09, .165, z - .012, z + .012, 'galv'); mb.box(-.045, .045, .150, .172, z - .022, z + .018, 'galv')                          # 吊线抱箍和夹板
    mb.box(-.11, .11, .125, .13, 2.55, 2.72, 'c_blue'); mb.box(-.10, .10, .130, .132, 2.60, 2.67, 'foam')
    if lamp: band(5.28); band(5.12); mb.path([(0, -.10, 5.12), (.0, -.13, 5.3), (.0, -.55, 5.62), (.0, -1.25, 5.80)], .022, 'galv', 7); mb.box(-.10, .10, -1.72, -1.2, 5.77, 5.86, 'galv'); mb.box(-.08, .08, -1.66, -1.3, 5.75, 5.77, 'porcelain')
    Mi = (Matrix.Translation((x, y, 0)) @ r.rotation_euler.to_matrix().to_4x4()).inverted()
    for p in drops:                                                              # 别的模块拉过来的线头：给一道抱箍、一段角铁、一只小瓷瓶
        q = Mi @ Vector(p); band(q.z - .045, t=.02); mb.box(min(0, q.x) - .02, max(0, q.x) + .02, .07, q.y + .02, q.z - .055, q.z - .035, 'galv'); mb.lathe([(0, -.040), (.024, -.040), (.032, -.018), (.018, 0), (.032, .018), (.024, .036), (0, .036)], q, 'porcelain', 10)
    mb.done(name + '_m', c, r, smooth=35); M4 = Matrix.Translation((x, y, 0)) @ r.rotation_euler.to_matrix().to_4x4(); return [M4 @ p for p in top], (lambda *q: M4 @ Vector(q))

def bracket(mb, p, n):
    """墙上的进户线支架：角铁加两只小瓷瓶。p 世界坐标，n 墙的外法向。"""
    p, n = Vector(p), Vector(n).normalized(); mb.tube(p - n * .22, p + n * .02, .014, 'galv', 5); mb.tube(p - n * .20 + V3(0, 0, -.18), p, .010, 'galv', 4); mb.lathe([(0, -.045), (.028, -.045), (.036, -.02), (.022, 0), (.036, .02), (.028, .045), (0, .045)], p + V3(0, 0, .05), 'porcelain', 10)

def wires(name, A, B, c, sag=.45, r=.007, seed=0, mat='wire'):
    rng = random.Random(seed)
    for i, (a, b) in enumerate(zip(A, B)): tube(f'{name}_{i}', catenary(a, b, sag * rng.uniform(.8, 1.3), 24), r, H(mat), c, 4)

# ------------------------------------------------------------------ 毛竹
def bamboo_mesh(name, Ht, seed, dens=1., dead=False):
    """一株毛竹：上半截越来越弯，竹梢往 +X 一边垂下来；枝从节上成对出，叶子一把一把往下耷。dead=枯黄的，叶子掉了一多半。"""
    rng = np.random.default_rng(seed); nn = 36; s = np.linspace(0, 1, nn + 1); th = math.radians(rng.uniform(1, 5)) + math.radians(rng.uniform(84, 128)) * np.clip((s - .40) / .60, 0, 1) ** 2.; az = .12 * np.cumsum(rng.normal(0, .5, nn + 1)) * s
    dl = Ht * 1.2 / nn; d = np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], 1); C = np.concatenate([[[0, 0, 0]], np.cumsum(d[:-1] * dl, 0)]); r = .052 * (1 - s) ** .8 + .004
    V = []; F = []; UV = []; MI = []; sd = 7; a = np.arange(sd) / sd * 2 * math.pi
    for i in range(nn + 1): u = np.array([-d[i][1], d[i][0], 0.]) if abs(d[i][2]) < .999 else np.array([1., 0, 0]); u /= np.linalg.norm(u) + 1e-9; w = np.cross(d[i], u); V += list(C[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    for i in range(nn):
        for k in range(sd): k2 = (k + 1) % sd; F.append((i * sd + k, i * sd + k2, (i + 1) * sd + k2, (i + 1) * sd + k)); UV += [(k / sd, i), (k / sd, i), (k / sd, i + .999), (k / sd, i + .999)]; MI.append(0)
    LB = []; LT = []
    for i in range(int(nn * .30), nn + 1):
        f = (i / nn - .30) / .70; Lb = 1.5 * (math.sin(math.pi * min(1, f * .72 + .16)) ** .75) * (1 - .30 * f)
        for q in range(2 if f < .6 else 3):
            ba = az[i] + (i % 2) * math.pi + q * (1.0 if q < 2 else 2.4) + rng.normal(0, .4) + (math.pi / 2 if f > .75 else 0); el = math.radians(rng.uniform(30, 60) * (1 - .6 * f)); p = C[i].copy(); dd = np.array([math.cos(ba) * math.cos(el), math.sin(ba) * math.cos(el), math.sin(el)]); L = Lb * rng.uniform(.7, 1.25); m = 7; pts = [p]
            for k in range(m): dd = dd + np.array([0, 0, -.12 - .055 * k]) + rng.normal(0, .07, 3); dd /= np.linalg.norm(dd); p = p + dd * L / m; pts.append(p)
            pts = np.array(pts)
            for k in range(m): e = pts[k + 1] - pts[k]; o = np.cross(e, [0, 0, 1.]); o = o / (np.linalg.norm(o) + 1e-9) * .005 * (1 - k / m * .7); n0 = len(V); V += [pts[k] - o, pts[k] + o, pts[k + 1] + o, pts[k + 1] - o]; F.append((n0, n0 + 1, n0 + 2, n0 + 3)); UV += [(0, .5)] * 4; MI.append(0)
            for k in range(1, m + 1):
                t0 = pts[k] - pts[k - 1]; t0 = t0 / np.linalg.norm(t0)
                for _ in range(int(rng.poisson(max(.6, 3.9 + 1.3 * f - 2.9 * f ** 3) * dens))): b = pts[k] + rng.normal(0, .03, 3); td = t0 + rng.normal(0, .6, 3) + np.array([0, 0, -.30]); td /= np.linalg.norm(td); tl = rng.uniform(.14, .32); g = (np.arange(6) + 1.) / 6; LB.append(b + td * tl * g[:, None]); LT.append(np.repeat(td[None], 6, 0))
    B = np.concatenate(LB); T = np.concatenate(LT); n = len(B); dr = T * .75 + rng.normal(0, .5, (n, 3)) + np.array([0, 0, -.45]); dr /= np.linalg.norm(dr, axis=1, keepdims=True); up = np.array([0, 0, 1.]) + rng.normal(0, .5, (n, 3)); sd_ = np.cross(dr, up); sd_ /= np.linalg.norm(sd_, axis=1, keepdims=True) + 1e-9
    ll = rng.uniform(.095, .175, n)[:, None]; lw = ll * .092; n0 = len(V); Q = np.stack([B, B + dr * ll * .35 + sd_ * lw, B + dr * ll, B + dr * ll * .35 - sd_ * lw], 1).reshape(-1, 3); V = np.concatenate([np.array(V), Q]); rr = np.repeat(rng.random(n), 4)
    me = bpy.data.meshes.new(name); nf0 = len(F); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f').ravel()); lp = np.concatenate([np.array(F, 'i').ravel(), n0 + np.arange(4 * n, dtype='i')]); me.loops.add(len(lp)); me.loops.foreach_set('vertex_index', lp); me.polygons.add(nf0 + n); me.polygons.foreach_set('loop_start', np.arange(nf0 + n, dtype='i') * 4); me.polygons.foreach_set('material_index', np.concatenate([np.array(MI, 'i'), np.ones(n, 'i')])); me.update(calc_edges=True)
    l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.concatenate([np.array(UV, 'f'), np.stack([rr, np.full(4 * n, .5)], 1).astype('f')]).ravel()); a = me.attributes.new('sw', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.clip(V[:, 2] / Ht, 0, 1).astype('f') ** 2); me.materials.append(H('culm_dead' if dead else 'culm')); me.materials.append(H('bamboo_dead' if dead else 'bamboo_leaf')); return bpy.data.objects.new(name, me)

_bam = []
def bamboo(name, pts, c, seed=0, s=(.85, 1.12), lean=None, spread=.55, tilt=.052, dead=.09, tip=0.):
    """一丛竹子。lean: 竹梢统一往哪边倒（方位弧度，数学角），spread 散开的程度；dead 枯黄的比例；tip 整株往 lean 方向先斜多少弧度。"""
    if not _bam: _bam[:] = [bamboo_mesh(f'hz_bam{i}', h, 100 + i) for i, h in enumerate((10., 11.2, 8.6, 10.6, 9.4, 7.6, 10.2, 9.))] + [bamboo_mesh('hz_bamd0', 9.6, 120, .42, True), bamboo_mesh('hz_bamd1', 8., 121, .28, True)]
    rng = np.random.default_rng(seed); n = len(pts); P = np.array([(*p[:2], p[2] if len(p) > 2 else 0) for p in pts], float); yw = rng.uniform(0, 6.283, n) if lean is None else lean + rng.normal(0, spread, n)
    tl = np.abs(rng.normal(tip, .045, n)); E = [(Matrix.Rotation(yw[i], 3, 'Z') @ Matrix.Rotation(tl[i], 3, 'Y')).to_euler() for i in range(n)]; pk = np.where(rng.random(n) < dead, 8 + rng.integers(0, 2, n), rng.integers(0, 8, n)); return inst(name, _bam, P, np.array([(e.x, e.y, e.z) for e in E]), rng.uniform(*s, n), c, pick=pk, seed=seed, tilt=tilt, swayf=.40)

# ------------------------------------------------------------------ 树
def leaf_cluster(name, mat, n=34, R=.34, ll=.085, asp=.45, droop=.15, seg=2, seed=0, fold=.12, tw=5, flat=0.):
    """一簇叶子：几根小枝带互生叶，朝 +Z 长。每片叶子 UV.x 存一个随机数。flat>0 压扁（杉、水杉的羽状枝）。"""
    rng = np.random.default_rng(seed); V = []; F = []; UV = []
    for t in range(tw):
        a = t * 2.4 + rng.uniform(-.4, .4); e = rng.uniform(.25, 1.25); d = np.array([math.cos(a) * math.sin(e), math.sin(a) * math.sin(e) * (1 - flat), math.cos(e)]); d /= np.linalg.norm(d); L = R * rng.uniform(.75, 1.2); m = max(2, n // tw)
        for i in range(m):
            f = (i + 1) / m; b = d * L * f + np.array([0, 0, -droop * L * f * f]) + rng.normal(0, .012, 3); ang = i * 2.4 + rng.uniform(-.5, .5); u = np.cross(d, [.3, .2, 1.]); u /= np.linalg.norm(u); w = np.cross(d, u); q = d * .55 + (u * math.cos(ang) + w * math.sin(ang)) + np.array([0, 0, .1 - droop]); q /= np.linalg.norm(q)
            s = np.cross(q, np.array([0, 0, 1.]) + rng.normal(0, .35, 3)); s /= np.linalg.norm(s) + 1e-9; nn = np.cross(s, q); l = ll * rng.uniform(.7, 1.25); hw = l * asp / 2; r = rng.random(); st = np.linspace(0, 1, seg + 1 if seg > 2 else 3); n0 = len(V)
            wd = [0, 1, 0] if seg <= 2 else [0, .85, .95, 0] if seg == 3 else list(np.sin(np.pi * st ** .85))
            V.append(b); rows = []
            for k in range(1, len(st) - 1):
                c0 = b + q * l * st[k] - nn * (droop * l * .6 * st[k] ** 2); rows.append(len(V)); V += [c0 + s * hw * wd[k] + nn * hw * fold * 2, c0, c0 - s * hw * wd[k] + nn * hw * fold * 2]
            tip = len(V); V.append(b + q * l - nn * droop * l * .7); fs = [(n0, rows[0] + 1, rows[0]), (n0, rows[0] + 2, rows[0] + 1)]
            for x, y in zip(rows, rows[1:]): fs += [(x, x + 1, y + 1, y), (x + 1, x + 2, y + 2, y + 1)]
            fs += [(rows[-1], rows[-1] + 1, tip), (rows[-1] + 1, rows[-1] + 2, tip)]
            for g in fs: F.append(g); UV += [(r, .5)] * len(g)
    ob = mesh_obj(name, V, F, H(mat), None, True, UV); bpy.context.scene.collection.objects.unlink(ob); return ob

KIND = {  # 骨架 npz, 叶材质, 树皮, 叶簇参数
 'camphor1': ('camphor_leaf', 'bark_brown', dict(n=74, R=.42, ll=.084, asp=.50, droop=.12, tw=6)),
 'camphor2': ('camphor_leaf', 'bark_brown', dict(n=62, R=.36, ll=.080, asp=.50, droop=.12)),
 'camphor3': ('camphor_leaf', 'bark_brown', dict(n=84, R=.46, ll=.082, asp=.50, droop=.12, tw=6)),
 'hackberry': ('hack_leaf', 'bark_grey', dict(n=52, R=.40, ll=.076, asp=.55, droop=.35)),
 'paulownia': ('paul_leaf', 'bark_grey', dict(n=20, R=.55, ll=.24, asp=.88, droop=.45, tw=4, seg=3)),
 'osmanthus': ('osm_leaf', 'bark_grey', dict(n=40, R=.20, ll=.075, asp=.40, droop=.25, seg=2)),
 'orange': ('orange_leaf', 'bark_brown', dict(n=42, R=.19, ll=.066, asp=.46, droop=.22, seg=3)),
 'fir': ('fir_leaf', 'bark_brown', dict(n=80, R=.60, ll=.19, asp=.20, droop=.18, tw=6, flat=.6)),
}
_tr = {}
def breeze(ob, amp, seed):
    """整棵绕根部轻摆：只驱动物体旋转（简单表达式，只看帧号），叶子网格和实例都不重算。amp 弧度。"""
    rg = random.Random(seed * 13 + 5); b = ob.rotation_euler.copy()
    for i in (0, 1):
        w1, w2 = 6.283 * rg.uniform(.22, .36) / 30, 6.283 * rg.uniform(.55, .85) / 30; d = ob.driver_add('rotation_euler', i).driver; d.type = 'SCRIPTED'; d.expression = f'{b[i]:.5f}+{amp:.5f}*(sin(frame*{w1:.5f}+{rg.uniform(0, 6.28):.3f})+0.45*sin(frame*{w2:.5f}+{rg.uniform(0, 6.28):.3f}))'

def tree(name, kind, loc, yaw=0., s=1., c=None, sway=0., seed=0, move=0.):
    lm, bk, cp = KIND[kind]
    if kind not in _tr:
        d = np.load(f"{HD}/tree_{'orange' if kind == 'osmanthus' else kind}.npz"); me = bpy.data.meshes.new('hz_' + kind); me.from_pydata(d['V'].tolist(), [], d['F'].tolist()); me.update(); uv = me.uv_layers.new(name='UVMap'); li = np.zeros(len(me.loops), 'i'); me.loops.foreach_get('vertex_index', li); uv.data.foreach_set('uv', d['UV'][li].astype('f').ravel()); me.shade_smooth(); me.materials.append(H(bk)); C, D = d['C'], d['D']; n = len(C)
        yw = np.random.default_rng(3).uniform(0, 6.283, n); tl = np.arccos(np.clip(D[:, 2], -1, 1)); az = np.arctan2(D[:, 1], D[:, 0]); ca, sa, cb, sb, cg, sg = np.cos(az), np.sin(az), np.cos(tl), np.sin(tl), np.cos(yw), np.sin(yw)
        # Rz(az) Ry(tl) Rz(yw) → XYZ 欧拉
        r20, r21, r22 = -sb * cg, sb * sg, cb; r10, r00 = sa * cb * cg + ca * sg, ca * cb * cg - sa * sg; E = np.stack([np.arctan2(r21, r22), np.arcsin(np.clip(-r20, -1, 1)), np.arctan2(r10, r00)], 1)
        _tr[kind] = (me, C, E, d['S'], [leaf_cluster(f'hz_{kind}_cl{i}', lm, seed=i * 7 + 1, **cp) for i in range(5)])
    me, C, E, S, src = _tr[kind]; r = empty(name, loc, (0, 0, yaw), c); r.scale = (s, s, s) if isinstance(s, (int, float)) else s; b = bpy.data.objects.new(name + '_wood', me); link(b, c); parent(b, r)
    if move: breeze(r, move, seed)
    return inst(name + '_lv', src, C, E, S, c, r, seed=seed, sway=sway, w=np.clip(C[:, 2] / C[:, 2].max(), 0, 1) ** 1.4, flut=.10 if sway else 0.)

def oranges(name, loc, yaw, c, n=120, seed=5, s=1.):
    """十月上旬的橘子：多半青黄，几个转橙。挂在树冠外壳上。"""
    d = np.load(f'{HD}/tree_orange.npz'); C = d['C']; rng = np.random.default_rng(seed); ctr = C.mean(0); q = C - ctr; rr = np.linalg.norm(q / np.array([1, 1, .85]), axis=1); p = rr ** 3 * (C[:, 2] > 1.3); k = rng.choice(len(C), n, replace=False, p=p / p.sum()); P = C[k] + q[k] / np.linalg.norm(q[k], axis=1, keepdims=True) * .10 + np.array([0, 0, -.06])
    t = NT('hz_orange'); q = t.ramp(t.objrand(), (0., (.13, .15, .018)), (.35, (.30, .23, .018)), (.7, (.52, .23, .012)), (1., (.60, .17, .010))); t.set(Base_Color=q, Roughness=.40, Normal=t.bump(t.noise(t.coord('Object'), 260., 2.), .0008)); hz(t.mat)
    o = lathe('hz_orange', [(.0, -.026), (.018, -.0245), (.03, -.014), (.034, 0), (.031, .013), (.019, .024), (.0, .0265)], 14, t.mat); bpy.context.scene.collection.objects.unlink(o); e = empty(name, loc, (0, 0, yaw), c); e.scale = (s, s, s); return inst(name + '_f', [o], P, rng.uniform(-.5, .5, (n, 3)), rng.uniform(.75, 1.12, n), c, e, seed=seed)

# ------------------------------------------------------------------ 地和远山
def terrain(c):
    f = H('field'); Z = -.12
    for i, (x0, x1, y0, y1) in enumerate(((-420, 420, -420, -9.78), (-420, -6.68, -9.78, 420), (6.68, 420, -9.78, 420), (-6.68, 6.68, 6.9, 420))): mesh_obj(f'hz_ground{i}', [(x0, y0, Z), (x1, y0, Z), (x1, y1, Z), (x0, y1, Z)], [(0, 1, 2, 3)], f, c)

def mist_k(t, k, low, zs):
    """雾的上下渐变：山脚 k×(1+low)，往上每 zs 米淡下去；再加一点横着飘的不匀。"""
    w = t.coord('World'); z = t.sep(w)[2]; e = t.math('EXPONENT', t.math('MULTIPLY', z, -1. / zs)); n = t.noise(t.map(w, (.0016, .0016, .006)), 2.2, 4., .55); return t.math('MULTIPLY', t.math('MULTIPLY', t.math('ADD', t.math('MULTIPLY', e, low), 1.), k), t.rng(n, .3, .7, .80, 1.22))

def forest_mat(name, a, b, mist):
    """山上的树：明暗一团一团，整棵颜色不同，套空气透视（mist=(k, 山脚加重, 高度)）。"""
    t = NT(name); o = t.coord('Object'); w = t.coord('World'); col = t.mix(t.objrand(), a, b); n = t.noise(o, 6.5, 5., .7); col = t.mix(1., col, t.ramp(n, (.32, .30), (.66, 1.5)), 'MULTIPLY'); m = t.noise(w, .012, 3.); col = t.mix(1., col, t.ramp(m, (.3, .75), (.7, 1.25)), 'MULTIPLY'); t.set(Base_Color=col, Roughness=1., Specular_IOR_Level=.05, Normal=t.bump(n, .22, 1.)); t.translucent(t.hsv(col, .5, 1.1, 1.4), .22); return hz(t.mat, mist_k(t, *mist))

def crown_blob(name, mat, kind, seed):
    """远山上的一棵树（几百面）：阔叶=菜花状圆团，竹=一蓬往外翻的羽毛，杉=尖塔。单位高约 1。"""
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=4 if kind == 'broad' else 3, radius=1.); of = Vector((seed * 3.7, seed * 1.9, seed * 5.3))
    for v in bm.verts:
        p = v.co.normalized(); q = p * 1.7 + of; n1 = noise.noise(q); n2 = noise.noise(q * 2.6); n3 = noise.noise(q * 6.)
        if kind == 'broad': r = 1 + .42 * n1 + .30 * n2 + .20 * n3; v.co = Vector((p.x * .42 * r, p.y * .42 * r, .50 + p.z * .46 * r))
        elif kind == 'bamboo': u = (p.z + 1) / 2; w = .13 + .34 * math.sin(math.pi * min(1, u * .82 + .08)) ** 1.3; r = 1 + .55 * n1 + .45 * n2 + .3 * n3; v.co = Vector((p.x * w * r + .16 * u * u, p.y * w * r, u * (1 + .22 * n2)))
        else: u = (p.z + 1) / 2; w = .20 * (1 - u) ** .75 + .012; r = 1 + .45 * n2 + .55 * n3; v.co = Vector((p.x * w * r, p.y * w * r, u * 1.05))
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.shade_smooth(); me.materials.append(mat); return bpy.data.objects.new(name, me)

def hills(name, R, prof, mist, seed, c, trees=0, size=(7., 12.), rough=1., depth=.45, col=(.035, .055, .024), n=420, crest=.0, tone=1.):
    """一道远山：极坐标起伏带。R 距离，prof [(方位角, 从院子里看的仰角度数)…] 山脊线，mist=(空气透视倍率, 山脚加重, 高度)。
    满坡种树，crest 是专门种在山脊附近的比例：山脊线是树冠的毛边，不是一条光滑曲线。"""
    m = 16; pa, pe = np.array(prof, float).T; A = np.radians(np.linspace(pa[0], pa[-1], n + 1)); u = np.degrees(A); G = np.zeros((m + 1, n + 1, 3)); qc = .806; rc = R * (1 + depth * qc); nz = lambda a, f, k: noise.noise(Vector((a * f, seed, k)))
    i0 = np.clip(np.searchsorted(pa, u) - 1, 0, len(pa) - 2); f = (u - pa[i0]) / (pa[i0 + 1] - pa[i0]); f = f * f * (3 - 2 * f); el = pe[i0] * (1 - f) + pe[i0 + 1] * f
    el = el + np.array([1.5 * nz(a, 6.1, 4) + rough * (1.1 * (.32 - abs(nz(a, 13., 6))) + .75 * nz(a, 19., 8) + .45 * (.3 - abs(nz(a, 37., 3))) + .30 * nz(a, 61., 2) + .16 * nz(a, 140., 5)) for a in A]); Pf = np.tan(np.radians(np.maximum(el, 1.5))) * rc + 1.6
    for j in range(m + 1):
        q = j / m; ang = q * math.pi * .62
        for i, a in enumerate(A): gu = noise.noise(Vector((a * R * .016, q * 1.3, seed))); r = R * (1 + depth * q) + R * .07 * gu * (1 - q); z = Pf[i] * math.sin(min(ang, math.pi)) ** 1.05 * (1 + .16 * gu * max(0., 1 - q / qc)); G[j, i] = (r * math.sin(a), r * math.cos(a), z - 1.)
    V = G.reshape(-1, 3); F = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)]
    t = NT(name + '_m'); w = t.coord('World'); a = t.noise(w, 14. / R * 3, 8., .7); b = t.noise(w, 90. / R * 3, 6., .75); cc = t.mix(1., t.mix(1., tuple(q * tone for q in col), t.ramp(a, (.35, .45), (.65, 1.5)), 'MULTIPLY'), t.ramp(b, (.35, .40), (.65, 1.6)), 'MULTIPLY'); t.set(Base_Color=cc, Roughness=1., Specular_IOR_Level=.05, Normal=t.bump(b, R * .012, 1.)); hz(t.mat, mist_k(t, *mist)); mesh_obj(name, V.tolist(), F, t.mat, c, True)
    if trees:
        rng = np.random.default_rng(seed); u = rng.random(trees) * (n - 1e-3); v = np.where(rng.random(trees) < crest, qc + rng.normal(-.012, .032, trees), (rng.random(trees) ** .8) * .92); v = np.clip(v, 0, .97) * (m - 1e-3); i, j = u.astype(int), v.astype(int); fu, fv = (u - i)[:, None], (v - j)[:, None]; P = (G[j, i] * (1 - fu) + G[j, i + 1] * fu) * (1 - fv) + (G[j + 1, i] * (1 - fu) + G[j + 1, i + 1] * fu) * fv
        T3 = lambda q: tuple(x * tone for x in q); mt = [forest_mat(name + '_br', T3((.022, .040, .014)), T3((.055, .078, .022)), mist), forest_mat(name + '_bb', T3((.075, .110, .027)), T3((.135, .155, .040)), mist), forest_mat(name + '_fi', T3((.012, .025, .012)), T3((.027, .043, .020)), mist)]
        src = [crown_blob(f'{name}_b{q}', mt[0], 'broad', q + seed) for q in range(4)] + [crown_blob(f'{name}_c{q}', mt[1], 'bamboo', q + seed + 9) for q in range(3)] + [crown_blob(f'{name}_d{q}', mt[2], 'fir', q + seed + 20) for q in range(2)]
        zn = np.array([noise.noise(Vector((p[0] * .011, p[1] * .011, seed))) + .5 * noise.noise(Vector((p[0] * .03, p[1] * .03, seed + 2))) for p in P]); r1 = rng.random(trees); kd = np.where(zn > .16 - .2 * (r1 - .5), 1, np.where(zn < -.26 + .3 * (r1 - .5), 2, 0)); pk = np.where(kd == 0, rng.integers(0, 4, trees), np.where(kd == 1, 4 + rng.integers(0, 3, trees), 7 + rng.integers(0, 2, trees))); up_ = v > .45 * m; kd = np.where(up_, 0, np.where(kd == 2, 0, kd)); pk = np.where(up_ | (pk > 6), pk % 4, pk); sz = rng.uniform(*size, trees) * np.where(up_, .62, 1.) * np.where((rng.random(trees) < .12) & ~up_, 1.35, 1.); wd = np.where(kd == 2, 1.3, rng.uniform(.95, 1.45, trees))
        inst(name + '_trees', src, P, np.stack([rng.normal(0, .06, trees), rng.normal(0, .06, trees), rng.uniform(0, 6.28, trees)], 1), np.stack([sz * wd, sz * wd, sz], 1), c, None, pk, seed)

# ------------------------------------------------------------------ 总装
def build():
    _c.clear(); _tp.clear(); _tr.clear(); _bam.clear(); _acm.clear(); C = coll('horizon'); rng = np.random.default_rng(7); rad = math.radians
    terrain(C)
    hills('hill_near', 300, [(48, 3), (75, 4), (100, 5), (125, 4), (150, 4.5), (172, 5.5), (186, 7.5), (200, 9.5), (216, 8), (236, 10), (262, 7), (294, 5)], (.80, 1.6, 26.), 3, C, 5600, (7., 12.), crest=.25)
    hills('hill_mid', 520, [(44, 5), (70, 7), (92, 9.5), (112, 8), (135, 7), (155, 9), (172, 12.5), (184, 14.5), (198, 12), (214, 13.5), (232, 11.5), (255, 13), (298, 8)], (1.10, 1.7, 55.), 11, C, 16000, (8., 14.), .9, crest=.52)
    hills('hill_far', 860, [(40, 8), (66, 11), (84, 13), (103, 15.5), (122, 12), (142, 12.5), (160, 16), (176, 18.5), (190, 16.5), (206, 18), (222, 15.5), (244, 17), (270, 13), (302, 9)], (1.95, 1.3, 110.), 23, C, 15000, (4.2, 8.2), 1.25, col=(.030, .048, .030), n=900, crest=.55)
    # 南面：两进老平房、一面朝我们的小山墙、一栋两层旧屋、一间盖红瓦的杂屋；西南再一座
    bungalow('S2', (-4.4, -26.4, .1), rad(-4), 7.0, 6.6, 5.35, 3.05, C, 2, patch=(5.2, 2.4, 1.1, .9, 'tile_red')); bungalow('S2b', (2.75, -26.7, .05), rad(-3), 4.6, 6.0, 4.75, 2.85, C, 6, tile='tile_old', wins=((.4, .9, 1.4, .9),))
    bungalow('S2g', (-.55, -21.2, 0), rad(86), 4.6, 4.3, 4.65, 2.95, C, 4, wins=(), gwin=(-.35, 2.95, .62, .72), tile='tile_old', south=True)
    bungalow('S3', (8.4, -22.2, 0), rad(6), 9.4, 6.4, 6.55, 4.75, C, 3, wins=((.18, .95, 3.1, 1.15), (.50, .95, 3.1, 1.15), (.82, .95, 3.1, 1.15), (.35, .9, 1., .9)), gwin=(-.3, 4.6, .6, .6)); bungalow('S4', (2.1, -16.2, 0), rad(3), 4.4, 3.1, 3.55, 2.65, C, 5, over=.35, tile='tile_red', wins=((.6, .6, 1.7, .5),), row=.22)
    bungalow('S1', (-18.4, -23.6, 0), rad(3), 11., 6.4, 5.35, 3.05, C, 1, gwin=(-.3, 3.7, .55, .6))
    matou('W1', C); farmhouse(C); gr = [leaf_cluster(f'hz_weed{i}', ('bamboo_leaf', 'hack_leaf', 'hack_leaf')[i], 26, (.15, .11, .2)[i], (.15, .05, .17)[i], (.055, .5, .05)[i], (.5, .3, .8)[i], seed=60 + i, tw=7) for i in range(3)]
    G = [(-4.4 + rng.uniform(0, 7) * math.cos(-.07), -23.1 + rng.uniform(-.1, .1) + .0, 5.5) for _ in range(9)] + [(rng.uniform(-18, -8), -20.0 + rng.uniform(-.1, .15), 5.5) for _ in range(12)] + [(rng.uniform(-17.5, -8), -16.75 + rng.uniform(-.1, .1), 3.15) for _ in range(16)] + [(rng.uniform(2.4, 6.2), -14.45 + rng.uniform(-.15, .1), 3.62) for _ in range(5)] + [(-9.97 + rng.uniform(-.1, .1), rng.uniform(-9.2, -2.4), z) for z in ()]
    inst('roof_weeds', gr, np.array(G), np.stack([rng.normal(0, .3, len(G)), rng.normal(0, .3, len(G)), rng.uniform(0, 6.28, len(G))], 1), rng.uniform(.5, 1.3, len(G)), C, seed=3)
    mb = MB(); mb.tube((14.6, -18.0, 6.2), (14.6, -18.0, 8.5), .017, 'galv', 6); mb.tube((14.0, -18.1, 8.35), (15.5, -17.9, 8.35), .009, 'galv', 5); [mb.tube((14.1 + i * .22, -18.1 + i * .03 - .4 + i * .03, 8.35), (14.1 + i * .22, -18.1 + i * .03 + .4 - i * .03, 8.35), .005, 'galv', 4) for i in range(7)]        # S3 屋顶的电视天线
    mb.box(-10.4, -9.85, -21.0, -20.5, 4.4, 6.0, 'lime'); mb.box(-10.47, -9.78, -21.07, -20.43, 5.95, 6.05, 'verge'); mb.box(-10.3, -9.95, -20.9, -20.6, 6.05, 6.25, 'dark'); mb.box(-10.45, -9.80, -21.05, -20.45, 6.25, 6.31, 'tile'); mb.done('roof_bits', C)
    # 远一层的村子
    boxhouse('V1', (-24., -50., 0), rad(8), 10., 9., 3, C, seed=1); boxhouse('V2', (-9., -62., 0), rad(-6), 11., 9., 2, C, roof='red', seed=2); boxhouse('V3', (17., -52., 0), rad(4), 9.5, 9., 3, C, 'cement', seed=3); boxhouse('V4', (38., -30., 0), rad(-12), 10., 9., 3, C, seed=4); boxhouse('V5', (44., -2., 0), rad(-5), 10., 10., 4, C, 'cement', seed=5); boxhouse('V6', (-44., -34., 0), rad(14), 11., 9., 3, C, roof='red', seed=6); boxhouse('V7', (-40., -8., 0), rad(3), 10., 9., 2, C, roof='grey', seed=7); boxhouse('V8', (30., -48., 0), rad(-20), 10., 8., 2, C, roof='red', seed=8)
    # 电线杆：高低压接在瓷瓶上，三道通信缆夹在杆身抱箍上，各家进户线有支架
    a, pa = pole('P1', -3.4, -14.9, 7.7, C, rad(8), 1, lamp=True); b, pb = pole('P2', 12.6, -13.4, 7.6, C, rad(-6), 2, coil=4.55, drops=((12.50, -13.28, 6.05), (12.55, -13.28, 5.91))); far = [Vector(p) + V3(-24, -3, .3) for p in a]; far2 = [Vector(p) + V3(23, 7, .2) for p in b]; mb = MB()
    wires('w1', a, b, C, .62, .0078, 1); wires('w2', far, a, C, .85, .0078, 2); wires('w3', b, far2, C, .8, .0078, 3); T1 = lambda z, dx=0.: pa(dx, .165, z); T2 = lambda z, dx=0.: pb(dx, .165, z)
    wires('w4', [T1(5.72), T1(5.55), T1(5.40)], [T2(5.72), T2(5.55), T2(5.40)], C, 1.05, .0125, 4); wires('w4b', [T1(5.72) + V3(-24, -3, .1), T1(5.40) + V3(-24, -3, .1)], [T1(5.72), T1(5.40)], C, 1.15, .0115, 7); wires('w4c', [T2(5.72), T2(5.55)], [T2(5.72) + V3(23, 7, .1), T2(5.55) + V3(23, 7, .1)], C, 1.1, .0115, 12)
    e1, e2 = V3(18.6, -1.38, 6.40), V3(14.42, .02, 6.05); w1, g2 = V3(-9.58, -8.8, 3.75), V3(-2.40, -16.28, 4.12); bracket(mb, e1, (.14, -1, 0)); bracket(mb, e2, (-1, .14, 0)); bracket(mb, w1, (1, 0, 0)); bracket(mb, g2, (.07, 1, 0)); mb.done('hz_brackets', C, smooth=35)
    wires('w5', [b[4], b[5]], [e1 + V3(-.03, 0, .05), e1 + V3(.03, 0, .05)], C, .42, .0068, 5); wires('w5b', [T2(5.55)], [e2 + V3(0, 0, .05)], C, .6, .006, 9, 'wire_grey'); wires('w6', [a[4], a[5]], [Vector((-5.95, -.80, 2.80)), Vector((-5.88, -.80, 2.78))], C, .55, .0062, 6); wires('w6b', [T1(5.40)], [Vector((-5.7, -.82, 2.76))], C, .72, .0045, 8, 'wire_grey')
    wires('w7', [a[4]], [w1 + V3(0, 0, .05)], C, .4, .0062, 10); wires('w8', [a[5]], [g2 + V3(0, 0, .05)], C, .14, .0062, 11)
    # 竹子：梢头往一边成片垂；近墙的矮竹从墙后挤出来，枯黄的夹在里面
    clump = lambda n, cx, cy, sx, sy: [(cx + rng.normal(0, sx), cy + rng.normal(0, sy)) for _ in range(n)]
    pts = [(rng.uniform(-13.5, -4.6), rng.uniform(-40, -30.)) for _ in range(62)] + clump(16, -7., -29.6, 1.3, .5); bamboo('bam_s', pts, C, 1, lean=.9, spread=.7)
    bamboo('bam_sw', clump(26, -13.1, -13.2, 1.15, .75) + clump(9, -11.4, -12.1, .5, .4), C, 2, (.66, .95), lean=.75, spread=.6, tip=.05)
    bamboo('bam_lane', [(min(-7.4, x), min(-11.35, y)) for x, y in clump(17, -9.1, -11.9, 1.05, .35)], C, 5, (.44, .66), lean=1.45, spread=.65, tip=.10, dead=.14)
    bamboo('bam_n', clump(15, -3.6, 13.0, 1.3, .9) + clump(6, .2, 13.8, .5, .5) + clump(7, -6.6, 12.2, .7, .5), C, 3, (.80, 1.04), lean=-.9, spread=.8, tip=.03); bamboo('bam_n2', clump(9, -4.9, 10.9, 1.2, .4) + clump(4, 2.4, 11.2, .5, .3), C, 6, (.60, .78), lean=-1.3, spread=.7, tip=.07, dead=.2)
    bamboo('bam_se', [(rng.uniform(20, 34), rng.uniform(-36, -28)) for _ in range(48)], C, 4, (.85, 1.1), lean=2.4, spread=.7)
    # 树
    tree('T_s1', 'camphor1', (10.2, -31., 0), .6, 1., C, seed=1, move=.0034); tree('T_s2', 'hackberry', (-15.0, -29.5, 0), 2., 1.05, C, seed=2); tree('T_s3', 'camphor2', (-8.6, -30.5, 0), .5, 1., C, seed=9); tree('T_e1', 'camphor2', (15.4, -9.4, 0), 1.1, 1.04, C, seed=3, move=.0036); tree('T_e2', 'hackberry', (27.5, -5.4, 0), 1., .95, C, seed=7)
    tree('T_n1', 'camphor3', (6.9, 14.0, 0), 2.7, .98, C, seed=4, move=.0034); tree('T_n2', 'hackberry', (-9.9, 14.4, 0), .4, 1.02, C, seed=5, move=.0042); tree('T_n3', 'camphor2', (13.2, 13., 0), 4., 1.05, C, seed=6); tree('T_n4', 'fir', (-14.2, 21., 0), 0., 1., C, seed=10); tree('T_n5', 'camphor1', (-5.6, 24., 0), 1.4, 1.12, C, seed=11); tree('T_n6', 'hackberry', (2.9, 12.6, 0), 3.3, .78, C, seed=12, move=.0045)
    tree('T_or', 'orange', (-8.25, -3.6, 0), .3, 1., C, .03, 8); oranges('T_or_f', (-8.25, -3.6, 0), .3, C)
    # 墙根外的杂树：桂花、枇杷一类，刚好冒过墙头，把墙顶那条直线打断
    for i, (x, y, k, q, yw) in enumerate(((-1.1, -12.2, 'osmanthus', (1.25, .80, .97), 1.), (.7, -12.7, 'osmanthus', (.75, 1.0, .80), 2.6), (1.9, -12.3, 'hackberry', (.20, .24, .33), .7), (6.7, -11.7, 'osmanthus', (1.35, .9, 1.02), .3), (9.2, -12.4, 'osmanthus', (1.1, 1.5, 1.28), 4.), (10.6, -11.3, 'hackberry', (.30, .34, .42), 2.2), (8.7, -6.9, 'osmanthus', (.95, 1.3, .90), 5.), (9.3, -4.3, 'hackberry', (.22, .28, .34), 1.9), (-6.5, -16.4, 'osmanthus', (1.5, 1.0, 1.12), 3.), (-7.9, -15.6, 'hackberry', (.24, .30, .40), 5.1), (-11.6, -1.2, 'osmanthus', (1.2, 1.5, 1.4), .8), (-11.9, .8, 'hackberry', (.5, .45, .55), 1.4))): tree(f'T_sh{i}', k, (x, y, 0), yw, q, C, 0., 40 + i, move=.0060)
    for i, (x, y, k, s) in enumerate(((-34, -44, 'camphor1', 1.1), (-22, -56, 'hackberry', 1.2), (-4, -66, 'camphor2', 1.4), (10, -58, 'camphor1', 1.15), (25, -44, 'hackberry', 1.1), (36, -42, 'camphor1', 1.1), (46, -18, 'camphor2', 1.35), (54, 6, 'camphor1', 1.2), (-36, -24, 'camphor2', 1.3), (-33, -14, 'hackberry', 1.1), (-30, 8, 'camphor1', 1.), (-1.5, -49, 'fir', 1.05), (1.6, -51.5, 'fir', .92), (22.5, -57, 'fir', 1.1), (-29, -38, 'fir', 1.), (31, -14, 'fir', .95), (-27, -20, 'fir', .85))): tree(f'T_far{i}', k, (x, y, 0), i * 1.7, s, C, seed=20 + i)
    return C
