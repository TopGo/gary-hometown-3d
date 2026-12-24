"""在 Blender 里跑：按任务 json 渲若干帧。args: res_x res_y samples exr(bool) denoise blur engine cam 等。"""
import bpy, sys, json, time, os
T = json.load(open(sys.argv[sys.argv.index('--') + 1])); A = T.get('args', {}); s = bpy.context.scene; r = s.render; c = s.cycles
p = bpy.context.preferences.addons['cycles'].preferences; ok = None
for ty in (A.get('device'),) if A.get('device') else ('OPTIX', 'CUDA', 'METAL'):
    try:
        p.compute_device_type = ty; p.get_devices(); g = [d for d in p.devices if d.type == ty]
        if g:
            for d in p.devices: d.use = (d.type == ty)
            ok = ty; break
    except Exception as e: print('no', ty, e)
print('DEVICE', ok, [d.name for d in p.devices if d.use], flush=True)
r.engine = 'CYCLES'; c.device = 'GPU' if ok else 'CPU'
if 'res_x' in A: r.resolution_x, r.resolution_y = A['res_x'], A['res_y']
r.resolution_percentage = A.get('pct', 100)
if 'samples' in A: c.samples = A['samples']
if 'adaptive' in A: c.use_adaptive_sampling = A['adaptive'] > 0; c.adaptive_threshold = A['adaptive'] or .01   # 屋里的帧必须 adaptive=0：自适应会在暗处提前收工，逐帧忽明忽暗
if 'minspp' in A: c.adaptive_min_samples = A['minspp']
if 'blur' in A: r.use_motion_blur = bool(A['blur'])
if 'denoise' in A: c.use_denoising = bool(A['denoise'])
if A.get('exr', True):
    r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.exr_codec = A.get('codec', 'DWAA')
else: r.image_settings.file_format = 'PNG'
r.use_persistent_data = len(T['frames']) > 1; ext = 'exr' if A.get('exr', True) else 'png'
for f in T['frames']:
    t = time.time(); s.frame_set(f); 
    if A.get('seed_by_frame', True): c.seed = f
    r.filepath = f"{T['outdir']}/{A.get('prefix', 'f')}{f:05d}.tmp"; r.use_file_extension = True; bpy.ops.render.render(write_still=True)
    src = r.filepath + '.' + ext
    if not os.path.exists(src): src = [x for x in (T['outdir'] + '/' + y for y in os.listdir(T['outdir'])) if '.tmp' in x][0]
    os.replace(src, f"{T['outdir']}/{A.get('prefix', 'f')}{f:05d}.{ext}"); print(f'FRAME {f} {time.time() - t:.1f}s', flush=True)
