"""布料先模拟好，存 npz（v 顶点 f 四边形 uv 每 loop），build 时直接读。./bl run scene/work/kitchen/sim_cloth.py [名字…]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, sys, math, os, time, numpy as np, random
from mathutils import Vector, noise
OUT = ROOT_DIR + '/scene/tex/kitchen/'; want = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def reset():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
def sheet(w, h, nx, ny, fn):
    V = [fn((i / nx - .5) * w, (j / ny - .5) * h) for j in range(ny + 1) for i in range(nx + 1)]; F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    me = bpy.data.meshes.new('c'); me.from_pydata(V, [], F); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.array([((k % (nx + 1)) / nx, (k // (nx + 1)) / ny) for f in F for k in f], 'f').ravel()); ob = bpy.data.objects.new('c', me); bpy.context.scene.collection.objects.link(ob); return ob
def collide(ob, t=.004, fr=12.): ob.modifiers.new('col', 'COLLISION'); ob.collision.thickness_outer = t; ob.collision.cloth_friction = fr; return ob
def boxo(size, loc, bev=.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.object; o.scale = size; bpy.ops.object.transform_apply(scale=True)
    if bev: m = o.modifiers.new('b', 'BEVEL'); m.width = bev; m.segments = 4; bpy.ops.object.modifier_apply(modifier='b')
    return o
def cloth(ob, mass=.25, bend=.3, tension=12., self_=True, pin=None, air=1.5, q=5, damp=6., dist=.004, pressure=None, shrink=0.):
    m = ob.modifiers.new('cl', 'CLOTH'); s = m.settings; s.quality = q; s.mass = mass; s.tension_stiffness = tension; s.compression_stiffness = tension; s.shear_stiffness = tension * .4; s.bending_stiffness = bend; s.air_damping = air; s.tension_damping = damp; s.compression_damping = damp; s.shear_damping = damp; s.bending_damping = .5
    if pin: g = ob.vertex_groups.new(name='pin'); [g.add([i], w, 'REPLACE') for i, w in pin.items()]; s.vertex_group_mass = 'pin'; s.pin_stiffness = 1.
    if shrink: s.shrink_min = shrink
    c = m.collision_settings; c.use_collision = True; c.distance_min = dist; c.use_self_collision = self_; c.self_distance_min = dist; c.collision_quality = 2; return m
def run(ob, n, name, cb=None):
    s = bpy.context.scene; s.frame_start = 1; s.frame_end = n; ob.modifiers['cl'].point_cache.frame_end = n; t = time.time()
    for f in range(1, n + 1):
        s.frame_set(f)
        if cb: cb(f)
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); me = ev.to_mesh(); V = np.zeros(len(me.vertices) * 3, 'f'); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3); M = np.array(ob.matrix_world); V = V @ M[:3, :3].T + M[:3, 3]; F = np.array([p.vertices[:] for p in ob.data.polygons]); UV = np.zeros(len(ob.data.loops) * 2, 'f'); ob.data.uv_layers[0].data.foreach_get('uv', UV)
    np.savez_compressed(OUT + name + '.npz', v=V.astype('f4'), f=F.astype('i4'), uv=UV.reshape(-1, 2)); print('SIM', name, len(V), V.min(0).round(3), V.max(0).round(3), f'{time.time() - t:.1f}s', flush=True)
def nz(x, y, k): return noise.noise(Vector((x, y, k * 7.3)))
def rag():
    """团在台面上的抹布：先横向挤皱、竖向打乱，再让它塌下来"""
    reset(); collide(boxo((2, 2, .1), (0, 0, -.05), 0), .003, 30.); o = sheet(.40, .30, 40, 30, lambda x, y: (x * .46 + .020 * nz(x * 7, y * 7, 1), y * .52 + .020 * nz(x * 7, y * 7, 2), .052 + .036 * math.sin(x * 34 + 2.2 * nz(y * 6, 0, 5)) + .022 * nz(x * 12, y * 10, 3))); cloth(o, .22, .18, 10., dist=.003, q=6); run(o, 42, 'cl_rag')
def towel():
    """搭在台沿上的毛巾：一半在台面，一半垂下来。台沿在 y=0，台面 z=0 往 +y"""
    reset(); collide(boxo((2, 1., .06), (0, .5, -.03), .022), .003, 40.); collide(boxo((2, .9, .6), (0, .5 + .05, -.36), 0), .003, 20.); o = sheet(.30, .56, 26, 48, lambda x, y: (x * .80 + .012 * nz(x * 8, y * 4, 1) + .02 * nz(y * 3, 0, 4), y * .97 - .055, .030 + .016 * nz(x * 14, y * 3, 2) + .012 * math.sin(x * 60))); n_ = 27 * 48; cloth(o, .26, .35, 12., pin={n_ + i: 1. for i in range(0, 27, 2)}, dist=.0035); run(o, 48, 'cl_towel')
def apron():
    """挂在钉子上的围裙：墙在 x=0，朝 +x；钉子 (0.02,0,0)"""
    reset(); collide(boxo((.1, 2, 3), (-.05, 0, -1), 0), .003, 8.); W, H = .62, .80; nx, ny = 34, 44
    def f(x, y):
        t = (y / H + .5); s = 1 - t; g = .10 + .62 * min(1, s * 2.0) ** .8; return (.03 + .035 * (1 - abs(x / W) * 1.2) + .05 * math.sin(x * 26 + s * 2) * min(1, s * 3 + .15), x * g * (1.0 if s > .02 else .6), -.10 - s * H * .97)
    o = sheet(W, H, nx, ny, f); top = ny * (nx + 1); pin = {top + i: 1. for i in (0, 1, 2, nx - 2, nx - 1, nx, nx // 2 - 1, nx // 2, nx // 2 + 1)}; cloth(o, .30, .6, 14., pin=pin, dist=.004, air=2.); run(o, 50, 'cl_apron')
def hangrag():
    """挂在钩子上的一块布：一点吊着"""
    reset(); collide(boxo((.1, 2, 3), (-.05, 0, -1), 0), .003, 8.); W, H = .32, .44; nx, ny = 24, 33
    def f(x, y): d = math.hypot(x - W * .1, y - H * .5); return (.02 + .02 * math.sin(math.atan2(y - H * .5, x) * 9) * min(1, d * 9), (x - W * .1) * (.22 + .35 * d), -d * .96)
    o = sheet(W, H, nx, ny, f); top = ny * (nx + 1) + int(nx * .6); cloth(o, .26, .35, 12., pin={top: 1., top + 1: 1., top - 1: 1.}, dist=.0035); run(o, 45, 'cl_hangrag')
def bag():
    """挂着的塑料袋：里头两三个土豆，两只提手挂在一个钩上。钩在原点"""
    reset(); rnd = random.Random(3)
    for p, r in (((.01, .02, -.355), .046), ((-.02, -.035, -.350), .042), ((.005, -.005, -.295), .040)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=r, location=p); collide(bpy.context.object, .003, 6.)
    na, nh = 48, 38; V = []; F = []; UV = []; R = .115
    for j in range(nh + 1):
        t = j / nh; z = -.42 + t * .40; k = 1. if t < .62 else 1 - .93 * ((t - .62) / .38) ** .8; b = min(1, (t / .10) ** .5) if t < .10 else 1.
        for i in range(na):
            a = 2 * math.pi * i / na; V.append((R * math.cos(a) * k * b * .62 + .004 * nz(math.cos(a) * 6, t * 9, 2), R * math.sin(a) * k * b + .004 * nz(math.sin(a) * 6, t * 9, 5), z))
    for j in range(nh):
        for i in range(na): k = (i + 1) % na; F.append((j * na + i, j * na + k, (j + 1) * na + k, (j + 1) * na + i)); UV += [(i / na, j / nh), ((i + 1) / na, j / nh), ((i + 1) / na, (j + 1) / nh), (i / na, (j + 1) / nh)]
    me = bpy.data.meshes.new('bag'); me.from_pydata(V, [], F); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.array(UV, 'f').ravel()); o = bpy.data.objects.new('bag', me); bpy.context.scene.collection.objects.link(o)
    pin = {nh * na + i: 1. for i in range(na)}; pin.update({(nh - 1) * na + i: .6 for i in range(na)}); cloth(o, .05, .05, 18., pin=pin, dist=.002, air=3., damp=10.); run(o, 45, 'cl_bag')
for f in (rag, towel, apron, hangrag, bag):
    if not want or f.__name__ in want:
        try: f()
        except Exception as e: import traceback; traceback.print_exc()
