"""总装：搭某一处的模块 + 灯光 + 机位。build_set('apt', state, light, mods)。每处在 scene/<处>/ 下：DESIGN.md、lights.py（LIGHTS、MODS、PORTALS）、cams.json、mod_*.py（build(state, light)）。"""
import bpy, sys, os, json, math, time, importlib, traceback
R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[1])
if R + '/scene' not in sys.path: sys.path.insert(0, R + '/scene')
from lib import core as K, light as LT, pbr
def cams(st): return json.load(open(f'{R}/scene/{st}/cams.json'))
def build_set(st, state, light, mods=None, keep_going=True, flat=True):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    pbr.reset(); C = importlib.import_module(f'{st}.lights'); LT.setup(C.LIGHTS[light]); LT.fills(C.LIGHTS[light]); os.environ['V2S_LIGHT'] = light; lm = C.LIGHTS[light].get('as', light)      # 'as'：同一种光的变体，模块按原名搭，个别地方看 V2S_LIGHT
    for p in getattr(C, 'PORTALS', []): LT.portal(*p)
    for m in mods or C.MODS:
        t = time.time(); n0 = len(bpy.data.objects)
        try: importlib.import_module(f'{st}.mod_{m}').build(state, lm); print(f'BUILD {m} {time.time() - t:.1f}s {len(bpy.data.objects) - n0} objects', flush=True)
        except Exception:
            print('BUILD', m, 'Error', flush=True); traceback.print_exc()
            if not keep_going: raise
    for (x0, y0, z0, x1, y1, z1), dens in C.LIGHTS[light].get('haze', []):      # 空气里的灰：只在渲染里有，不导出（虚幻里用体积雾）
        o = K.box('HAZE', (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), bev=0); m = bpy.data.materials.new('HAZE'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); v = nt.nodes.new('ShaderNodeVolumeScatter'); v.inputs['Density'].default_value = dens; v.inputs['Anisotropy'].default_value = .55; nt.links.new(v.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs['Volume']); o.data.materials.append(m); o['noexport'] = 1
    if flat: t = time.time(); K.flatten(); print(f'NOTE flatten {time.time() - t:.1f}s', flush=True)
    return C
def stats(top=12):
    """面数、贴图量、每个集合占多少；返回 dict"""
    seen = {}; inst = 0
    for o in bpy.context.scene.objects:
        if o.type == 'MESH': seen.setdefault(o.data.name, [0, o.name]); seen[o.data.name][0] += 1
    def tri(me): return sum(len(p.vertices) - 2 for p in me.polygons)
    T = {k: tri(bpy.data.meshes[k]) for k in seen}; uniq = sum(T.values()); allt = sum(T[k] * v[0] for k, v in seen.items()); px = 0; ims = set()
    for m in bpy.data.materials:
        if m.users and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image: ims.add(n.image.name)
    for i in ims: w, h = bpy.data.images[i].size; px += w * h
    big = sorted(((T[k] * v[0], v[0], v[1]) for k, v in seen.items()), reverse=True)[:top]
    return dict(objects=sum(v[0] for v in seen.values()), meshes=len(seen), tris_unique=uniq, tris_total=allt, images=len(ims), tex_mb_rgba8=round(px * 4 * 1.33 / 1e6), tex_mb_bc7=round(px * 1.33 / 1e6), top=big)
def camera(c, name='CAM'):
    cam = bpy.data.cameras.new(name); cam.sensor_width = 36; cam.angle = math.radians(c.get('fov', 60)); cam.clip_start = .02; cam.clip_end = 2000; o = bpy.data.objects.new(name, cam); K.link(o); P, L = K.Vector(c['p']), K.Vector(c['look']); o.location = P
    o.rotation_euler = ((L - P).to_track_quat('-Z', 'Y').to_matrix().to_4x4() @ K.Matrix.Rotation(math.radians(c.get('roll', 0)), 4, 'Z')).to_euler()
    if c.get('fstop'): cam.dof.use_dof = True; cam.dof.aperture_fstop = c['fstop'] / max(.3, c.get('dofk', 1.)); cam.dof.focus_distance = c.get('focus') or (L - P).length
    bpy.context.scene.camera = o; return o
def settings(spp=64, res=(960, 540)):
    s = bpy.context.scene; r = s.render; c = s.cycles; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = res; r.resolution_percentage = 100; c.samples = spp; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'; c.denoising_use_gpu = True
    c.max_bounces = 10; c.diffuse_bounces = 6; c.glossy_bounces = 4; c.transmission_bounces = 8; c.transparent_max_bounces = 24; c.sample_clamp_indirect = 8; c.caustics_reflective = c.caustics_refractive = False; c.use_adaptive_sampling = True; c.adaptive_threshold = .02; c.blur_glossy = .5; c.use_light_tree = True
def gpu():
    if os.environ.get('V2S_DEVICE', '').upper() == 'CPU': bpy.context.scene.cycles.device = 'CPU'; print('NOTE device CPU', flush=True); return 'CPU'
    p = bpy.context.preferences.addons['cycles'].preferences
    if sys.platform == 'darwin' and hasattr(p, 'kernel_optimization_level'): p.kernel_optimization_level = 'OFF'
    for ty in (('METAL',) if sys.platform == 'darwin' else ('OPTIX', 'CUDA')):
        try:
            p.compute_device_type = ty; p.get_devices()
            if any(d.type == ty for d in p.devices):
                for d in p.devices: d.use = d.type == ty
                bpy.context.scene.cycles.device = 'GPU'; print('NOTE device', ty, flush=True); return ty
        except Exception as e: print('NOTE no', ty, e, flush=True)
def render(path, exr=True):
    r = bpy.context.scene.render; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.exr_codec = 'DWAA'; r.use_file_extension = False; r.filepath = os.path.abspath(path); t = time.time(); bpy.ops.render.render(write_still=True); print(f'RENDER {time.time() - t:.1f}s', flush=True)
