"""云端：总装后渲一组帧（或自由机位），输出 EXR；--save 把 .blend（贴图打包）存回存储桶 scenes/。由 rp.py / farm 调用。
shots.py -- --exr OUT.exr [--mods a,b] [--frames 1,60,300] [--res 960x540] [--spp 64] [--save name.blend] [--skip x,y] [--noblur]"""
import bpy, sys, os, argparse, time, math
R = os.environ.get('HOMETOWN_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/scene', R + '/tools']
ap = argparse.ArgumentParser(); ap.add_argument('--exr', required=True); ap.add_argument('--mods', default=''); ap.add_argument('--skip', default=''); ap.add_argument('--frames', default='1'); ap.add_argument('--res', default='960x540'); ap.add_argument('--spp', type=int, default=64); ap.add_argument('--save', default=''); ap.add_argument('--noblur', action='store_true'); ap.add_argument('--out', default=''); ap.add_argument('--ev', default='0'); ap.add_argument('--adaptive', type=float, default=-1); ap.add_argument('--clay', action='store_true'); ap.add_argument('--cams', default='', help='自由机位表 json：{帧号: {p, look, fov, focus, frame, fstop, az, el, sun}}，--frames 里写表里的帧号')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:]); import assemble as A
A.assemble([m for m in a.mods.split(',') if m] or None, a.spp, tuple(map(int, a.res.split('x'))), not a.noblur, skip=a.skip.split(',')); s = bpy.context.scene
p = bpy.context.preferences.addons['cycles'].preferences
for ty in (('METAL',) if sys.platform == 'darwin' else ('OPTIX', 'CUDA')):
    try:
        p.compute_device_type = ty; p.get_devices()
        if any(d.type == ty for d in p.devices):
            for d in p.devices: d.use = d.type == ty
            print('NOTE device', ty, flush=True); break
    except Exception as e: print('NOTE no', ty, e)
if a.save:
    os.makedirs(f'{R}/save', exist_ok=True); t = time.time(); bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=f'{R}/save/{a.save}', compress=True); print(f'NOTE saved {a.save} {os.path.getsize(f"{R}/save/{a.save}") / 1e6:.0f}MB {time.time() - t:.0f}s', flush=True)
if a.clay:
    from lib import mats; s.view_layers[0].material_override = mats.plain('clay_ov', (.62, .61, .59), .85, spots=0, var=0)
r = s.render; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.exr_codec = 'DWAA'; r.use_file_extension = False; fr = [int(x) for x in a.frames.split(',') if x]
if a.adaptive >= 0: s.cycles.use_adaptive_sampling = a.adaptive > 0; s.cycles.adaptive_threshold = a.adaptive or .01
CM = __import__('json').load(open(f'{R}/{a.cams}')) if a.cams else {}
def static(c):
    from lib import core as K
    cam = bpy.data.cameras.new('ANG'); cam.sensor_width = 36; cam.angle = math.radians(c.get('fov', 60)); cam.clip_start = .02; cam.clip_end = 3000; o = bpy.data.objects.new('ANG', cam); K.link(o); P, L = K.Vector(c['p']), K.Vector(c['look']); o.location = P; o.rotation_euler = (L - P).to_track_quat('-Z', 'Y').to_euler()
    cam.dof.use_dof = True; cam.dof.aperture_fstop = c.get('fstop', 4.); cam.dof.focus_distance = c.get('focus') or (L - P).length; s.camera = o; r.motion_blur_shutter = .3
    if c.get('night'):     # 晚上：关太阳、天压到只剩一点蓝，点亮屋里两只灯泡
        bpy.data.objects['SUN'].data.energy = 0.; nt = s.world.node_tree; bg = nt.nodes['Background']
        for i in (0, 1):
            for l in list(bg.inputs[i].links): nt.links.remove(l)
        bg.inputs[0].default_value = (.18, .28, .55, 1); bg.inputs[1].default_value = .004
        m = bpy.data.materials.new('bulb_on'); m.use_nodes = True; n = m.node_tree.nodes; n.clear(); e = n.new('ShaderNodeEmission'); e.inputs[0].default_value = (1., .58, .26, 1); e.inputs[1].default_value = 60.; m.node_tree.links.new(e.outputs[0], n.new('ShaderNodeOutputMaterial').inputs[0])
        for ob in s.objects:
            if ob.name.startswith('hi_bulb_') and ob.type == 'MESH': ob.data.materials.clear(); ob.data.materials.append(m); ob.visible_shadow = False
        for i, L in enumerate(((-.06, 3.34, 2.29), (-3.86, 2.93, 1.88))):
            if 'BULB%d' % i not in bpy.data.objects: l = bpy.data.lights.new('BULB%d' % i, 'POINT'); l.energy = 9.; l.color = (1., .60, .30); l.shadow_soft_size = .03; b = bpy.data.objects.new('BULB%d' % i, l); K.link(b); b.location = L
for f in fr:
    if str(f) in CM: s.frame_set(CM[str(f)].get('frame', 60)); static(CM[str(f)])
    t = time.time(); str(f) in CM or s.frame_set(f); s.cycles.seed = f; r.filepath = a.exr if len(fr) == 1 else a.exr.replace('.exr', f'_{f:05d}.exr'); bpy.ops.render.render(write_still=True); print(f'RENDER f{f} {time.time() - t:.1f}s', flush=True)
