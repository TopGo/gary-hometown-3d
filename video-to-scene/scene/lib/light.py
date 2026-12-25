"""天光、太阳、屋里灯。三处场景共用；每处的具体数写在 scene/<处>/lights.py 的 LIGHTS 里。"""
import bpy, math, os
from mathutils import Vector, Matrix
from .core import ROOT, link, coll
def sun_dir(az, el): a, e = math.radians(az), math.radians(el); return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
def setup(cfg):
    """cfg: sun=(方位, 高度角, 强度, 颜色, 视直径度)；sky=dict(hdri=名字, rot=度, see=镜头看见的倍率, fill=照明倍率) 或 dict(top=色, low=色, see=, fill=)"""
    s = bpy.context.scene
    if cfg.get('sun'):
        az, el, en, col, ang = cfg['sun']; l = bpy.data.lights.new('SUN', 'SUN'); l.energy = en; l.color = col; l.angle = math.radians(ang); o = bpy.data.objects.new('SUN', l); link(o); d = sun_dir(az, el); o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); o.location = d * 30
    if cfg.get('disc'):      # 镜头里看得见的太阳圆盘：(方位, 高度角, 视直径度, 亮度, 颜色)；只给镜头和反光看
        az, el, dia, st, col = cfg['disc']; d = sun_dir(az, el); me = bpy.data.meshes.new('SUNDISC'); n = 48; rr = 900 * math.tan(math.radians(dia / 2)); me.from_pydata([(rr * math.cos(6.28318 * i / n), rr * math.sin(6.28318 * i / n), 0) for i in range(n)], [], [tuple(range(n))]); m = bpy.data.materials.new('EM_sundisc'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (0, 0, 0, 1); b.inputs['Emission Color'].default_value = (*col, 1); b.inputs['Emission Strength'].default_value = st; me.materials.append(m); o = bpy.data.objects.new('SUNDISC', me); link(o); o.location = d * 900; o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); o.visible_diffuse = o.visible_shadow = False; o['noexport'] = 1
    k = cfg['sky']; w = bpy.data.worlds.new('SKY'); s.world = w; w.use_nodes = True; t = w.node_tree; t.nodes.clear(); N = t.nodes.new; L = t.links.new
    out, bg, tc = N('ShaderNodeOutputWorld'), N('ShaderNodeBackground'), N('ShaderNodeTexCoord')
    if k.get('hdri'):
        p = next(f'{ROOT}/../assets/ph/hdri/{k["hdri"]}{r}.{e}' for r in ('_4k', '_2k', '_1k') for e in ('exr', 'hdr') if os.path.exists(f'{ROOT}/../assets/ph/hdri/{k["hdri"]}{r}.{e}'))
        mp, env = N('ShaderNodeMapping'), N('ShaderNodeTexEnvironment'); env.image = bpy.data.images.load(p, check_existing=True); mp.inputs['Rotation'].default_value = (0, 0, math.radians(k.get('rot', 0))); L(tc.outputs['Generated'], mp.inputs[0]); L(mp.outputs[0], env.inputs[0]); c = env.outputs[0]
        cl = N('ShaderNodeMix'); cl.data_type = 'RGBA'; cl.blend_type = 'DARKEN'; cl.inputs[0].default_value = 1.; cap = k.get('cap', 6.); cl.inputs[7].default_value = (cap, cap, cap, 1); L(c, cl.inputs[6]); c = cl.outputs[2]
    else:
        sp, rp = N('ShaderNodeSeparateXYZ'), N('ShaderNodeValToRGB'); L(tc.outputs['Generated'], sp.inputs[0]); L(sp.outputs[2], rp.inputs[0]); e = rp.color_ramp.elements; e[0].position = 0.; e[0].color = (*k['low'], 1); e[1].position = k.get('at', .35); e[1].color = (*k['top'], 1); c = rp.outputs[0]
    for pw, st, col in k.get('halo', []):      # 太阳周围的光晕：离太阳越近越亮
        vm, mp_, pwn, sc = N('ShaderNodeVectorMath'), N('ShaderNodeMath'), N('ShaderNodeMath'), N('ShaderNodeVectorMath'); vm.operation = 'DOT_PRODUCT'; vm.inputs[1].default_value = sun_dir(*cfg['disc'][:2]); L(tc.outputs['Generated'], vm.inputs[0]); mp_.operation = 'MAXIMUM'; mp_.inputs[1].default_value = 0.; L(vm.outputs['Value'], mp_.inputs[0]); pwn.operation = 'POWER'; pwn.inputs[1].default_value = pw; L(mp_.outputs[0], pwn.inputs[0])
        sc.operation = 'SCALE'; sc.inputs[0].default_value = tuple(st * x for x in col); L(pwn.outputs[0], sc.inputs['Scale']); ad = N('ShaderNodeVectorMath'); ad.operation = 'ADD'; L(c, ad.inputs[0]); L(sc.outputs[0], ad.inputs[1]); c = ad.outputs[0]
    if k.get('tint'): m = N('ShaderNodeMix'); m.data_type = 'RGBA'; m.blend_type = 'MULTIPLY'; m.inputs[0].default_value = 1.; m.inputs[7].default_value = (*k['tint'], 1); L(c, m.inputs[6]); c = m.outputs[2]
    lp, see, st = N('ShaderNodeLightPath'), N('ShaderNodeMath'), N('ShaderNodeMapRange'); see.operation = 'MAXIMUM'; L(lp.outputs['Is Camera Ray'], see.inputs[0]); L(lp.outputs['Is Glossy Ray'], see.inputs[1]); s2 = N('ShaderNodeMath'); s2.operation = 'MAXIMUM'; L(see.outputs[0], s2.inputs[0]); L(lp.outputs['Is Transmission Ray'], s2.inputs[1]); see = s2      # 隔着玻璃看见的天也算「看见」
    if k.get('fillcol'): m = N('ShaderNodeMix'); m.data_type = 'RGBA'; m.inputs[6].default_value = (*k['fillcol'], 1); L(see.outputs[0], m.inputs[0]); L(c, m.inputs[7]); c = m.outputs[2]      # 照明用的天光单独一个颜色，镜头看见的天不变
    L(c, bg.inputs[0]); L(bg.outputs[0], out.inputs[0])
    st.inputs['To Min'].default_value = k.get('fill', 1.); st.inputs['To Max'].default_value = k.get('see', 1.); L(see.outputs[0], st.inputs['Value']); L(st.outputs[0], bg.inputs[1]); w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024
def fills(cfg):
    """看不见的补光面（门窗外、天井里）：cfg['fills']=[(名字, 位置, 照向, 宽, 高, 瓦, 颜色)]。只照亮，不进镜头、不进玻璃倒影。"""
    for n, loc, look, sx, sy, w, col in cfg.get('fills', []):
        o = lamp('LT_fill_' + n, loc, w, col, kind='AREA', look=look, sx=sx, sy=sy); o.visible_camera = o.visible_glossy = o.visible_transmission = False
def portal(name, loc, rot, sx, sy):
    """窗口光门户，面朝屋里；减噪用，不进导出"""
    l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE'; l.size = sx; l.size_y = sy; l.cycles.is_portal = True; o = bpy.data.objects.new(name, l); link(o); o.location = loc; o.rotation_euler = rot; return o
def lamp(name, loc, watt, color=(1, .72, .42), size=.03, kind='POINT', look=None, angle=120, blend=.6, sx=None, sy=None):
    """屋里的灯。kind POINT/SPOT/AREA；look 是照向的点。自发光的灯泡面片另外用 pbr.emit 做，记得让它 visible_shadow=False 或把灯放在灯泡外面。"""
    l = bpy.data.lights.new(name, kind); l.energy = watt; l.color = color
    if kind == 'AREA': l.shape = 'RECTANGLE'; l.size = sx or size; l.size_y = sy or size
    else: l.shadow_soft_size = size
    if kind == 'SPOT': l.spot_size = math.radians(angle); l.spot_blend = blend
    o = bpy.data.objects.new(name, l); link(o, coll('LAMPS')); o.location = loc
    if look is not None: o.rotation_euler = (Vector(loc) - Vector(look)).to_track_quat('Z', 'Y').to_euler()
    return o
