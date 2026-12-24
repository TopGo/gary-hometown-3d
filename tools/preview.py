"""预览：在 Blender 里搭指定模块、放机位、渲一张 jpg（自动曝光 + 简单手机色调）。由 ./bl preview 调用。"""
import bpy, sys, argparse, math, time, os, importlib, traceback
R = os.environ.get('HOMETOWN_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/scene', R + '/tools']
ap = argparse.ArgumentParser(prog='./bl preview')
ap.add_argument('--mods', default=''); ap.add_argument('--blend', default=''); ap.add_argument('--cam', default='0,-4,1.55'); ap.add_argument('--look', default='0,0,1.3'); ap.add_argument('--fov', type=float, default=74)
ap.add_argument('--res', default='960x540'); ap.add_argument('--spp', type=int, default=48); ap.add_argument('--out', required=True); ap.add_argument('--ev', type=float, default=0.)
ap.add_argument('--light', default='day', help='day | soft（只有天光，看形体）'); ap.add_argument('--ground', type=int, default=-1); ap.add_argument('--frame', type=int, default=1); ap.add_argument('--save', default='')
ap.add_argument('--roll', type=float, default=0.); ap.add_argument('--exr', default=''); ap.add_argument('--clay', action='store_true'); ap.add_argument('--cpu', action='store_true')
_v = sys.argv[sys.argv.index('--') + 1:]; _v = [f'{x}={_v[i + 1]}' if x in ('--cam', '--look', '--ev', '--roll') else x for i, x in enumerate(_v) if i == 0 or _v[i - 1] not in ('--cam', '--look', '--ev', '--roll')]   # 负数开头的参数
a = ap.parse_args(_v); t0 = time.time()
from lib import core as K, light, mats
s = bpy.context.scene
if not a.blend:
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    light.setup(sun=0.0 if a.light == 'soft' else 3.7)
    for m in [x for x in a.mods.split(',') if x]:
        t = time.time(); mod = importlib.import_module('mod_' + m); mod.build(); print(f'BUILD {m} {time.time() - t:.1f}s', flush=True)
    if a.ground == 1 or (a.ground < 0 and 'house' not in a.mods and 'ground' not in a.mods): K.box('tmp_ground', (40, 40, .1), (0, 0, -.05), mat=mats.M('concrete_out'), bev=0)
s.frame_set(a.frame)
cam = bpy.data.cameras.new('PV'); cam.sensor_width = 36; cam.angle = math.radians(a.fov); cam.clip_start = .01; o = bpy.data.objects.new('PV', cam); K.link(o); s.camera = o
v = lambda x: K.Vector([float(k) for k in x.split(',')])
o.location = v(a.cam); q = (v(a.look) - v(a.cam)).to_track_quat('-Z', 'Y'); o.rotation_euler = (q.to_matrix().to_4x4() @ K.Matrix.Rotation(math.radians(a.roll), 4, 'Z')).to_euler()
r = s.render; r.engine = 'CYCLES'; c = s.cycles; r.resolution_x, r.resolution_y = map(int, a.res.split('x')); c.samples = a.spp; c.use_denoising = True; c.max_bounces = 10; c.diffuse_bounces = 5; c.transparent_max_bounces = 24
c.sample_clamp_indirect = 12; c.caustics_reflective = c.caustics_refractive = False; c.use_adaptive_sampling = True; c.adaptive_threshold = .02
if not a.cpu:
    p = bpy.context.preferences.addons['cycles'].preferences
    if sys.platform == 'darwin' and hasattr(p, 'kernel_optimization_level'): p.kernel_optimization_level = 'OFF'
    for ty in (('METAL',) if sys.platform == 'darwin' else ('OPTIX', 'CUDA')):
        try:
            p.compute_device_type = ty; p.get_devices()
            if any(d.type == ty for d in p.devices):
                for d in p.devices: d.use = d.type == ty
                c.device = 'GPU'; print('NOTE device', ty, flush=True); break
        except Exception as e: print('NOTE no', ty, e, flush=True)
if a.clay: 
    m = mats.plain('clay_ov', (.6, .6, .6), .8, spots=0, var=0); s.view_layers[0].material_override = m
tris = 0
for ob in s.objects:
    if ob.type == 'MESH': tris += len(ob.data.polygons)
print('OBJECTS', len(s.objects), 'POLYS(base)', tris, flush=True)
if a.save: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; tmp = a.exr or f'/tmp/pv_{os.getpid()}.exr'; r.filepath = os.path.abspath(tmp); r.use_file_extension = False
t = time.time(); bpy.ops.render.render(write_still=True); print(f'RENDER {time.time() - t:.1f}s  TOTAL {time.time() - t0:.1f}s', flush=True)
print('EXR', tmp, flush=True)
