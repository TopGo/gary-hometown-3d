"""总装：搭全部模块 + 镜头动画 + 渲染设置。在 Blender 里 import 后调 assemble()。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, os, json, math, time, importlib, traceback
R = ROOT_DIR
if R + '/scene' not in sys.path: sys.path.insert(0, R + '/scene')
from lib import core as K, light, mats
MODS = ['house_in', 'house_out', 'hall', 'kitchen', 'ground', 'tree', 'yard', 'horizon', 'body']
def camera(shutter=None):
    d = json.load(open(R + '/scene/camera.json')); s = bpy.context.scene; cam = bpy.data.cameras.new('PHONE'); cam.sensor_width = 36; cam.clip_start = .02; cam.clip_end = 3000
    o = bpy.data.objects.new('PHONE', cam); K.link(o); s.camera = o; o.rotation_mode = 'QUATERNION'; s.render.fps = 30; s.frame_start = 1; s.frame_end = len(d['frames']); cam.angle = math.radians(d['frames'][0]['fov'])
    act = bpy.data.actions.new('PHONE'); o.animation_data_create(); o.animation_data.action = act; F = d['frames']; n = len(F)
    for path, key, m in (('location', 'p', 3), ('rotation_quaternion', 'q', 4)):
        for i in range(m):
            fc = act.fcurve_ensure_for_datablock(o, path, index=i); fc.keyframe_points.add(n); co = []
            for k, f in enumerate(F): co += [k + 1, f[key][i]]
            fc.keyframe_points.foreach_set('co', co); fc.keyframe_points.foreach_set('interpolation', [bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value] * n); fc.update()
    fp = R + '/post/focus.json'
    if os.path.exists(fp):      # 手机主摄的轻微景深：每帧对焦距离
        try:
            fo = json.load(open(fp)); cam.dof.use_dof = True; cam.dof.aperture_fstop = fo.get('fstop', 6.5); cam.dof.aperture_blades = 0
            for k, v in enumerate(fo['focus'][:n]): cam.dof.focus_distance = v; cam.dof.keyframe_insert('focus_distance', frame=k + 1)
        except Exception as e: print('NOTE focus.json', e, flush=True)
    if shutter:     # 每帧快门（占一帧的比例），室外短室内长；再加手机果冻效应：逐行读出约占一帧的 0.18
        r = s.render; RO = .18; s.cycles.rolling_shutter_type = 'TOP'
        for k in range(0, len(shutter), 3):
            e = float(shutter[k]); r.motion_blur_shutter = min(1., e + RO); s.cycles.rolling_shutter_duration = max(.01, e / (e + RO)); r.keyframe_insert('motion_blur_shutter', frame=k + 1); s.keyframe_insert('cycles.rolling_shutter_duration', frame=k + 1)
    return o
def settings(spp=96, res=(1920, 1080), blur=True):
    s = bpy.context.scene; r = s.render; c = s.cycles; r.engine = 'CYCLES'; c.device = 'GPU'; r.resolution_x, r.resolution_y = res; c.samples = spp; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'; c.denoising_use_gpu = True
    c.max_bounces = 10; c.diffuse_bounces = 6; c.glossy_bounces = 4; c.transmission_bounces = 8; c.transparent_max_bounces = 24; c.sample_clamp_indirect = 10; c.caustics_reflective = c.caustics_refractive = False; c.use_adaptive_sampling = True; c.adaptive_threshold = .01; c.blur_glossy = .5
    r.use_motion_blur = blur; r.motion_blur_shutter = .5; r.motion_blur_position = 'CENTER'; c.use_light_tree = True; r.use_persistent_data = True; r.film_transparent = False
def assemble(mods=None, spp=96, res=(1920, 1080), blur=True, sun=3.7, skip=()):
    s = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    light.setup(sun=sun); rep = {}
    for m in (mods or MODS):
        if m in skip or not os.path.exists(f'{R}/scene/mod_{m}.py'): print('NOTE 没有模块', m, flush=True); continue
        t = time.time(); n0 = len(bpy.data.objects)
        try: importlib.import_module('mod_' + m).build(); rep[m] = (round(time.time() - t, 1), len(bpy.data.objects) - n0); print(f'BUILD {m} {rep[m][0]}s {rep[m][1]} objects', flush=True)
        except Exception: print('BUILD', m, 'Error', flush=True); traceback.print_exc()
    sh = None
    if os.path.exists(R + '/post/shutter.json'):
        try: sh = json.load(open(R + '/post/shutter.json')); sh = sh['shutter'] if isinstance(sh, dict) else sh
        except Exception as e: print('NOTE shutter.json', e)
    settings(spp, res, blur); camera(sh); return rep
