"""离线模拟，把结果写进 scene/tex/hall/*.npz，build 时直接读网格。./bl run scene/work/hall/sims.py [pile bag tv sew fanbag]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, time, math, random, bpy, bmesh
import numpy as np
R = ROOT_DIR; sys.path[:0] = [R + '/scene']
from lib.core import *
import mod_hall as H
rad = math.radians
args = [a for a in sys.argv[sys.argv.index('--') + 1:]] if '--' in sys.argv else []; ZIP = None; OUT = OWN + '/hall/'
if '--exr' in args: k = args.index('--exr'); ZIP = args[k + 1]; args = args[:k] + args[k + 2:]; OUT = ZIP + '_d/'; os.makedirs(OUT, exist_ok=True)      # 云端跑：结果打成 zip 放到 --exr 给的位置
want = args or ['pile', 'bag', 'tv', 'sew', 'fanbag']
def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    s = bpy.context.scene
    if s.rigidbody_world: bpy.ops.rigidbody.world_remove()
    H.C = coll('hall')
def cloth_run(ob, frames, mass=.1, tension=15, bend=.05, air=1., q=8, dist=.0015, selfd=.0015, pin=None, tstep=1., damp=.6, fric=8.):
    m = ob.modifiers.new('cloth', 'CLOTH'); s = m.settings; s.quality = q; s.mass = mass; s.tension_stiffness = tension; s.compression_stiffness = tension; s.shear_stiffness = tension * .6; s.bending_stiffness = bend; s.bending_model = 'ANGULAR'; s.air_damping = air; s.time_scale = tstep; s.tension_damping = damp; s.compression_damping = damp; s.shear_damping = damp; s.bending_damping = .5
    c = m.collision_settings; c.collision_quality = 4; c.distance_min = dist; c.use_self_collision = True; c.self_distance_min = selfd; c.self_friction = 4.; c.friction = fric if hasattr(c, 'friction') else 0
    if pin is not None: g = ob.vertex_groups.new(name='pin'); g.add([int(i) for i in pin], 1., 'REPLACE'); s.vertex_group_mass = 'pin'
    m.point_cache.frame_start = 1; m.point_cache.frame_end = frames; sc = bpy.context.scene; sc.frame_start = 1; sc.frame_end = frames
    for f in range(1, frames + 1): sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); e = ob.evaluated_get(dg); me = e.to_mesh(); V = np.array([ob.matrix_world @ v.co for v in me.vertices], 'f4'); F = np.array([tuple(p.vertices) if len(p.vertices) == 4 else (*p.vertices, p.vertices[-1]) for p in me.polygons], 'i4'); e.to_mesh_clear(); return V, F
def collider(ob, thick=.0015, fric=8.):
    m = ob.modifiers.new('col', 'COLLISION'); ob.collision.thickness_outer = thick; ob.collision.thickness_inner = .01; ob.collision.cloth_friction = fric; ob.collision.damping = .4; return ob
def floor(z=0.): return collider(box('floor', (3, 3, .1), (0, 0, z - .05), bev=0))

def pile():
    """瓜子花生倒进碟子里（刚体）"""
    clear(); sc = bpy.context.scene; bpy.ops.rigidbody.world_add(); w = sc.rigidbody_world; w.substeps_per_frame = 30; w.solver_iterations = 30; w.point_cache.frame_end = 200; sc.frame_end = 200
    di = H.dish('dish', .083, .021, (0, 0, 0), c=(.6, .6, .6), seed=5); S, Pn, Sh, hs, kr = H.seed_src(); fl = box('fl', (1, 1, .02), (0, 0, -.0101), bev=0)
    def rb(o, ty, shape, mass=.001, fr=.7, m=.0002): bpy.context.view_layer.objects.active = o; [q.select_set(False) for q in bpy.context.selected_objects]; o.select_set(True); bpy.ops.rigidbody.object_add(type=ty); b = o.rigid_body; b.collision_shape = shape; b.mass = mass; b.friction = fr; b.use_margin = True; b.collision_margin = m; b.restitution = .05; b.linear_damping = .2; b.angular_damping = .4
    rb(di, 'PASSIVE', 'MESH'); rb(fl, 'PASSIVE', 'BOX'); r = random.Random(3); L = {'seed': [], 'pea': [], 'ker': []}
    for o in S + Pn + Sh + [hs, kr]: o.location = (0, 0, -5)
    n = 0
    for kind, src, cnt in (('seed', S, 190), ('pea', Pn, 26), ('ker', [kr], 5), ('seed', S, 40)):
        for i in range(cnt):
            k = len(L[kind]); a = r.uniform(0, 6.28); d = .040 * math.sqrt(r.random()); o = dup(src[k % len(src)], (d * math.cos(a), d * math.sin(a), .035 + n * .0011), (r.uniform(0, 6), r.uniform(0, 6), r.uniform(0, 6))); L[kind].append(o); rb(o, 'ACTIVE', 'CONVEX_HULL', .0002 if kind == 'seed' else .002); n += 1 if kind == 'seed' else 4
    t = time.time()
    for f in range(1, 201): sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); out = {}; tot = 0
    for kind, l in L.items():
        P = []; Q = []
        for o in l:
            mw = o.evaluated_get(dg).matrix_world; p = mw.translation; ok = math.hypot(p.x, p.y) < .079 and p.z > .002; tot += ok; P.append(tuple(p) if ok else (0, 0, -9)); Q.append(tuple(mw.to_quaternion()))
        out[kind + '_p'] = np.array(P, 'f4'); out[kind + '_q'] = np.array(Q, 'f4')
    np.savez(OUT + 'pile.npz', **out); print('PILE', tot, 'kept', 'zmax', max(p[2] for k in out if k.endswith('_p') for p in out[k]), round(time.time() - t), 's', flush=True)

def bag():
    """背心袋装橘子：先用小球堆叠算橘子位置，再让袋子塌下来"""
    clear(); r = random.Random(8); rad_ = np.array([.031, .032, .030, .029, .030, .031, .029]); n = len(rad_); P = np.array([[r.uniform(-.05, .05), r.uniform(-.05, .05), .05 + .05 * i] for i in range(n)])
    for it in range(6000):
        P[:, 2] -= .0004; P[:, :2] *= .9992
        for _ in range(4):
            for i in range(n):
                for j in range(i + 1, n):
                    d = P[j] - P[i]; L = np.linalg.norm(d); m = rad_[i] * .95 + rad_[j] * .95
                    if L < m: c = d / (L + 1e-9) * (m - L) / 2; P[i] -= c; P[j] += c
            P[:, 2] = np.maximum(P[:, 2], rad_ * .86)
    print('oranges', P.round(3).tolist(), flush=True)
    for i in range(n): o = lathe('ob', [(max(.0003, rad_[i] * math.sin(a)), -rad_[i] * .88 * math.cos(a)) for a in np.linspace(.01, math.pi - .01, 14)], 20, None, None, True, tuple(P[i])); collider(o, .0012, 4)
    floor()
    # 袋子：底封口的扁筒，上面两只提手；从底部中心往外展开再竖起来
    N, HT = 72, .275; V = []; F = []; rows = 56; R0 = .098
    def pos(a, s):          # s: 沿袋壁的长度 0..（底面 R0 + 高）
        if s < R0: q = s / R0; return (s * math.cos(a) * 1.12, s * math.sin(a) * .92, .0022)
        z = s - R0; k = 1 - .10 * z / HT; return (R0 * k * math.cos(a) * 1.12 * (1 + .03 * math.sin(3 * a)), R0 * k * math.sin(a) * .92 * (1 + .05 * math.sin(5 * a + 1)), .0022 + z)
    V.append((0, 0, .0022)); S = np.linspace(.012, R0 + HT, rows)
    for s in S:
        for k in range(N): V.append(pos(2 * math.pi * k / N, s))
    F += [(0, 1 + k, 1 + (k + 1) % N) for k in range(N)]
    for i in range(rows - 1):
        for k in range(N):
            z = S[i] - R0; a = 2 * math.pi * (k + .5) / N; hand = min(abs(math.sin(a) - 1), abs(math.sin(a) + 1))   # 提手只留 ±y 两边
            if z > HT * .70 and not (abs(math.cos(a)) < .50): continue
            if z > HT * .70 and abs(math.cos(a)) < .20 and z < HT * .97 and False: continue
            F.append((1 + i * N + k, 1 + i * N + (k + 1) % N, 1 + (i + 1) * N + (k + 1) % N, 1 + (i + 1) * N + k))
    b = mesh_obj('bag', V, F); bm = bmesh.new(); bm.from_mesh(b.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.to_mesh(b.data); bm.free(); t = time.time()
    for v in b.data.vertices: v.co += Vector((r.uniform(-1, 1), r.uniform(-1, 1), 0)) * .0008 + Vector((.018, .010, 0)) * max(0, v.co.z - .10) / .18
    V, F = cloth_run(b, 90, mass=.02, tension=12, bend=.012, air=.6, q=10, dist=.0012, selfd=.0014)
    Fl = [tuple(p.vertices) for p in b.data.polygons]; F = np.array([f if len(f) == 4 else (*f, f[-1]) for f in Fl], 'i4'); np.savez(OUT + 'bag.npz', v=V, f=F, op=P.astype('f4'), r=rad_.astype('f4')); print('BAG', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)

def drape(name, boxes, cw, ch, center, z, frames=70, nx=70, ny=70, rot=0., mass=.15, bend=.08, air=1.):
    """一块布落在几个方块上。boxes: (size, loc)"""
    clear(); floor(-3)
    for i, (sz, lo) in enumerate(boxes): o = box(f'c{i}', sz, lo, bev=0); m = o.modifiers.new('b', 'BEVEL'); m.width = .012; m.segments = 2; collider(o, .002, 12)
    g = grid(name, cw, ch, nx, ny); g.location = (*center, z); g.rotation_euler = (0, 0, rot); bpy.context.view_layer.update()
    for v in g.data.vertices: v.co.z += .002 * noise.noise(v.co * 9)
    uv = np.array([l.uv for l in g.data.uv_layers[0].data], 'f4'); t = time.time(); V, F = cloth_run(g, frames, mass=mass, tension=20, bend=bend, air=air, q=7, dist=.002, selfd=.003); np.savez(OUT + name + '.npz', v=V, f=F, uv=uv); print(name.upper(), V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def tv(): drape('tvcloth', [((.524, .075, .436), (0, -.1625, .218)), ((.512, .12, .428), (0, -.07, .214)), ((.44, .08, .37), (0, .03, .185)), ((.35, .15, .315), (0, .13, .1575))], .80, .50, (.012, .062), .447, 70, 78, 50, rad(-3))      # 前框高、后壳往后收
def sew(): drape('sewcloth', [((.86, .42, .03), (0, 0, .015)), ((.30, .15, .17), (-.03, .02, .115)), ((.09, .14, .27), (.18, .02, .165))], 1.18, .86, (.02, -.03), .33, 80, 96, 70, rad(3))
def fanbag():
    """落地扇的塑料套：罩在圆盘上，下口收拢用绳扎在杆上"""
    clear(); d = lathe('disc', [(.0005, -.09), (.12, -.085), (.205, -.03), (.215, 0), (.205, .03), (.12, .06), (.0005, .07)], 32, None, None, True, (0, 0, 0), (rad(90), 0, 0)); collider(d, .002, 3); p = lathe('pole', [(.0005, -.75), (.020, -.75), (.020, -.1), (.0005, -.1)], 12); collider(p, .002, 3); V = []; F = []; N = 72; rows = 60
    for i in range(rows):
        s = i / (rows - 1); z = .262 - .70 * s; k = min(1, (s / .10) ** .5) if s < .1 else 1.; w = .270 * k * (1 - .60 * max(0, (s - .62) / .38) ** 1.1); h = .150 * k * (1 - .55 * max(0, (s - .62) / .38))
        for q in range(N): a = 2 * math.pi * q / N; V.append((w * math.cos(a), h * math.sin(a) * (1 + .05 * math.sin(a * 7)), z))
    for i in range(rows - 1): F += [(i * N + q, i * N + (q + 1) % N, (i + 1) * N + (q + 1) % N, (i + 1) * N + q) for q in range(N)]
    F.append(tuple(range(N))[::-1]); b = mesh_obj('fb', V, [f for f in F if len(f) == 4]); t = time.time(); V, F = cloth_run(b, 60, mass=.03, tension=14, bend=.02, air=.8, q=8, dist=.002, selfd=.002); np.savez(OUT + 'fanbag.npz', v=V, f=F); print('FANBAG', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def rag():
    """抹布：竖着掉到桌上皱成一团"""
    clear(); floor(0); g = grid('rag', .27, .24, 54, 48, plane='XZ')
    for v in g.data.vertices: q = v.co * 9; v.co += Vector((noise.noise(q) * .010, noise.noise(q + Vector((5, 1, 0))) * .035 + .02 * math.sin(v.co.x * 28), .135 + noise.noise(q + Vector((0, 7, 0))) * .01))
    uv = np.array([l.uv for l in g.data.uv_layers[0].data], 'f4'); t = time.time(); V, F = cloth_run(g, 75, mass=.12, tension=10, bend=.25, air=1., q=9, dist=.0016, selfd=.0022); V[:, 0] -= V[:, 0].mean(); V[:, 1] -= V[:, 1].mean(); np.savez(OUT + 'rag.npz', v=V, f=F, uv=uv); print('RAG', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def coat():
    """搭在长凳上的旧格子外套：对折的一块厚布从上面落下来"""
    clear(); floor(-.46); o = box('bn', (1.3, .137, .034), (0, 0, -.017), bev=0); m = o.modifiers.new('b', 'BEVEL'); m.width = .006; m.segments = 2; collider(o, .002, 25); g = grid('coat', .52, .80, 58, 88); g.rotation_euler = (0, 0, rad(7)); g.location = (.02, .035, .05); bpy.context.view_layer.update()
    for v in g.data.vertices: q = v.co * 6; v.co.z += .022 * noise.noise(q) + .012 * math.sin(v.co.x * 24 + 3 * v.co.y)
    uv = np.array([l.uv for l in g.data.uv_layers[0].data], 'f4'); t = time.time(); V, F = cloth_run(g, 70, mass=.35, tension=14, bend=.7, air=1., q=8, dist=.002, selfd=.004, fric=25.); np.savez(OUT + 'coat.npz', v=V, f=F, uv=uv); print('COAT', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def poncho():
    """雨披：上沿中间一小段挂在钉子上，其余自己垂下来，贴着墙。局部 y=0 是墙面，-y 朝屋里，z=0 是钉子"""
    clear(); wl = box('wall', (3, .10, 4), (0, .05, -1), bev=0); collider(wl, .002, 10); W, HH = 1.02, 1.00; g = grid('poncho', W, HH, 78, 76, plane='XZ')
    for v in g.data.vertices: q = v.co * 5; v.co = Vector((v.co.x * .80, -.045 + .030 * math.sin(v.co.x * 21 + .6) + .012 * noise.noise(q), v.co.z - HH / 2))
    pin = [i for i, v in enumerate(g.data.vertices) if v.co.z > -.012 and abs(v.co.x) < .030]
    uv = np.array([l.uv for l in g.data.uv_layers[0].data], 'f4'); t = time.time(); V, F = cloth_run(g, 110, mass=.30, tension=16, bend=.30, air=1., q=8, dist=.002, selfd=.003, pin=pin); np.savez(OUT + 'poncho.npz', v=V, f=F, uv=uv); print('PONCHO', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def bag2():
    """敞着口塌下去的塑料袋：袋口往外翻倒，看得见里面的橘子"""
    clear(); r = random.Random(21); rad_ = np.array([.031, .032, .030, .029, .030, .031, .029, .030]); n = len(rad_); P = np.array([[r.uniform(-.05, .05), r.uniform(-.05, .05), .05 + .05 * i] for i in range(n)])
    for it in range(5000):
        P[:, 2] -= .0004; P[:, 0] *= .9995; P[:, 1] *= .9990
        for _ in range(4):
            for i in range(n):
                for j in range(i + 1, n):
                    d = P[j] - P[i]; L = np.linalg.norm(d); m = rad_[i] * .95 + rad_[j] * .95
                    if L < m: c = d / (L + 1e-9) * (m - L) / 2; P[i] -= c; P[j] += c
            P[:, 2] = np.maximum(P[:, 2], rad_ * .86)
    print('oranges', P.round(3).tolist(), flush=True)
    for i in range(n): o = lathe('ob', [(max(.0003, rad_[i] * math.sin(a)), -rad_[i] * .88 * math.cos(a)) for a in np.linspace(.01, math.pi - .01, 14)], 20, None, None, True, tuple(P[i])); collider(o, .0010, 5)
    floor(); N, HT, rows, R0 = 84, .185, 46, .098; V = [(0, 0, .0022)]; F = []; S = np.linspace(.012, R0 + HT, rows); ex = 1.0 + .5 * (np.ptp(P[:, 0]) - np.ptp(P[:, 1]))
    def pos(a, s):
        if s < R0: return (s * math.cos(a) * 1.15, s * math.sin(a) * 1.0, .0022)
        z = s - R0; t = z / HT; k = 1 + .10 * math.sin(t * 2.2) + .55 * max(0, t - .45) ** 1.3 * (1.0 + .5 * math.sin(a * 2 + .7)); return (R0 * k * math.cos(a) * 1.15 * (1 + .02 * math.sin(7 * a)), R0 * k * math.sin(a) * (1 + .03 * math.sin(5 * a + 1)), .0022 + z * (1 - .22 * max(0, t - .4)))
    for s in S:
        for k in range(N): V.append(pos(2 * math.pi * k / N, s))
    F += [(0, 1 + k, 1 + (k + 1) % N) for k in range(N)]
    for i in range(rows - 1):
        for k in range(N):
            z = S[i] - R0; a = 2 * math.pi * (k + .5) / N
            if z > HT * .66 and abs(math.cos(a)) > .62: continue          # 两头低、两边是提手
            if z > HT * .74 and abs(math.cos(a)) < .30: continue          # 提手中间的孔
            F.append((1 + i * N + k, 1 + i * N + (k + 1) % N, 1 + (i + 1) * N + (k + 1) % N, 1 + (i + 1) * N + k))
    b = mesh_obj('bag', V, F); bm = bmesh.new(); bm.from_mesh(b.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.to_mesh(b.data); bm.free(); t = time.time()
    for v in b.data.vertices: v.co += Vector((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-.3, .3))) * .0010
    V, F = cloth_run(b, 80, mass=.02, tension=12, bend=.02, air=.6, q=10, dist=.0011, selfd=.0014); np.savez(OUT + 'bag.npz', v=V, f=F, op=P.astype('f4'), r=rad_.astype('f4')); print('BAG2', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def ybag():
    """空饲料袋软塌塌搭在方凳上，一头垂到地"""
    clear(); floor(-.44); o = box('st', (.30, .30, .024), (0, 0, -.012), bev=0); m = o.modifiers.new('b', 'BEVEL'); m.width = .006; m.segments = 2; collider(o, .002, 20); g = grid('ybag', .50, .82, 60, 98); g.rotation_euler = (0, 0, rad(24)); g.location = (.05, -.10, .06); bpy.context.view_layer.update()
    for v in g.data.vertices: q = v.co * 5; v.co.z += .050 * noise.noise(q) + .018 * noise.noise(q * 3.1) + .02 * math.sin(v.co.x * 19 + 4 * v.co.y)
    uv = np.array([l.uv for l in g.data.uv_layers[0].data], 'f4'); t = time.time(); V, F = cloth_run(g, 75, mass=.12, tension=22, bend=1.6, air=1., q=8, dist=.002, selfd=.004, fric=18.); np.savez(OUT + 'ybag.npz', v=V, f=F, uv=uv); print('YBAG', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def crump():
    """揉过的空塑料袋"""
    clear(); floor(0); g = grid('crump', .24, .26, 60, 64, plane='XZ')
    for v in g.data.vertices: q = v.co * 12 + Vector((3, 1, 8)); v.co += Vector((noise.noise(q) * .022, noise.noise(q + Vector((5, 1, 0))) * .060 + .03 * math.sin(v.co.x * 40), .145 + noise.noise(q + Vector((0, 7, 0))) * .018))
    t = time.time(); V, F = cloth_run(g, 60, mass=.02, tension=12, bend=.10, air=.5, q=9, dist=.0014, selfd=.0016); V[:, 0] -= V[:, 0].mean(); V[:, 1] -= V[:, 1].mean(); np.savez(OUT + 'crump.npz', v=V, f=F); print('CRUMP', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def jacket():
    """挂在钉子上的旧布褂：前后片缝成筒、前襟开着、两只袖子、翻领。后领中间几个点钉住，其余自己垂。局部 y=0 墙面，-y 朝屋里，z=0 钉子。
    存：布网格、uv（米）、前襟扣子的顶点号、口袋位置用的前片顶点网格"""
    clear(); wl = box('wall', (3, .10, 4), (0, .05, -1), bev=0); collider(wl, .003, 12); nl = lathe('nail', [(.0005, 0), (.006, 0), (.006, .05), (.0005, .05)], 10, None, None, True, (0, 0, .004), (rad(90), 0, 0)); collider(nl, .002, 12)
    HW, LEN, dz = .270, .700, .0140; nz = int(LEN / dz); nx = 19; dx = HW / nx; ka = 16      # 半宽、衣长、竖格数、半边横格数、袖窿占几行
    V = []; UV = []; F = []
    def add(p, uv): V.append(p); UV.append(uv); return len(V) - 1
    def zt(x): a = abs(x); return -.050 * max(0, (a - .070) / (HW - .070))                    # 肩斜
    def shape(x, j, front):
        z = zt(x) + (-(j * dz)) * (1 + zt(x) / LEN * -1); a = abs(x)
        if a < .070 and j < 6: z -= (.055 if front else .012) * (1 - (a / .070) ** 2) * (1 - j / 6)
        w = 1 + .06 * (j / nz) - .035 * math.sin(math.pi * min(1, j / (nz * .8))); return x * w, z
    B = {}; Fr = {}
    for j in range(nz + 1):
        for i in range(-nx, nx + 1): x, z = shape(i * dx, j, False); B[i, j] = add((x, -.012 - .010 * math.cos(x * 5), z), (i * dx + .3, 1 - j * dz))
    neck = int(round(.070 / dx))
    for j in range(nz + 1):
        for sd in (-1, 1):
            for i in range(0, nx + 1):
                ii = i * sd; x, z = shape(ii * dx, j, True)
                if i == nx and j > ka: Fr[sd, i, j] = B[ii, j]; continue                       # 侧缝缝上
                if j == 0 and i >= neck: Fr[sd, i, j] = B[ii, j]; continue                    # 肩缝缝上
                Fr[sd, i, j] = add((x + sd * (.004 - .012 * (i == 0) * 1), -.034 - .030 * math.cos(x * 5) * min(1, .3 + j / 8), z), (ii * dx + .9, 1 - j * dz))
    for j in range(nz):
        for i in range(-nx, nx): F.append((B[i, j], B[i + 1, j], B[i + 1, j + 1], B[i, j + 1]))
        for sd in (-1, 1):
            for i in range(nx): q = (Fr[sd, i, j], Fr[sd, i + 1, j], Fr[sd, i + 1, j + 1], Fr[sd, i, j + 1]); F.append(q if sd < 0 else q[::-1])
    for sd in (-1, 1):       # 袖子：袖窿一圈往外往下长出去
        lp = [Fr[sd, nx, j] for j in range(ka + 1)] + [B[sd * nx, j] for j in range(ka, 0, -1)]; n = len(lp); c0 = np.mean([V[k] for k in lp], 0); d = Vector((sd * math.cos(rad(48)), -.06, -math.sin(rad(48)))).normalized(); SL = .54; m = 38; prev = lp
        for r in range(1, m + 1):
            t = r / m; ring = []; e1 = Vector((0, -1, 0)); e2 = d.cross(e1).normalized(); R = .112 * (1 - .42 * t ** .8)
            for k in range(n):
                p0 = Vector(V[lp[k]]); a = 2 * math.pi * (k + .5) / n; tgt = Vector(c0) + d * (SL * t) + (e1 * math.sin(a) * .50 - e2 * math.cos(a) * -1.0 * (1 if sd > 0 else -1) * (1 if sd > 0 else -1)) * R; w = min(1, t * 6); p = (p0 + d * (SL * t)) * (1 - w) + tgt * w; p.y = min(p.y, -.006); ring.append(add(tuple(p), (1.6 + sd * .3 + k / n * .42, 1 - t * SL)))
            for k in range(n): k2 = (k + 1) % n; q = (prev[k], prev[k2], ring[k2], ring[k]); F.append(q if sd > 0 else q[::-1])
            prev = ring
    # 翻领：领口一圈往上长三格再往外翻
    nb = [B[i, 0] for i in range(-neck, neck + 1)]; lp = [Fr[-1, i, 0] for i in range(0, neck)] + nb + [Fr[1, i, 0] for i in range(neck - 1, -1, -1)]; prev = lp; cn = np.mean([V[k] for k in lp], 0)
    for r in range(1, 8):
        ring = []
        for k in lp: p = Vector(V[k]); o = Vector((p.x - cn[0], p.y - cn[1], 0)); o = o.normalized() if o.length > 1e-5 else Vector((0, -1, 0)); h = [0, .013, .026, .037, .033, .021, .009, -.003][r]; ou = [0, .000, .001, .004, .014, .020, .024, .027][r]; q = p + Vector((0, 0, h)) + o * ou; q.y = min(q.y, -.004); ring.append(add(tuple(q), (2.6 + p.x, 1 - r * .013)))
        for k in range(len(lp) - 1): F.append((prev[k], prev[k + 1], ring[k + 1], ring[k]))
        prev = ring
    me = bpy.data.meshes.new('jk'); me.from_pydata(V, [], F); me.update(); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.array([UV[k] for f in F for k in f], 'f').ravel()); b = bpy.data.objects.new('jk', me); link(b); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); r = random.Random(4)
    for v in me.vertices: v.co += Vector((r.uniform(-1, 1), r.uniform(-1, 0), r.uniform(-1, 1))) * .0012
    pin = [B[i, 0] for i in (-1, 0, 1)]; t = time.time(); uv = np.array([UV[k] for f in F for k in f], 'f4'); n0 = len(me.vertices); V2, F2 = cloth_run(b, 130, mass=.32, tension=22, bend=.9, air=1., q=9, dist=.0022, selfd=.0040, pin=pin, fric=15.)
    uvl = np.array([l.uv for l in me.uv_layers[0].data], 'f4'); but = [Fr[-1, 1, j] for j in (4, 14, 24, 34, 44)]; pk = np.array([[Fr[sd, i, j] for i in range(6, 15)] for sd in (-1, 1) for j in range(30, 41)]).reshape(2, 11, 9); np.savez(OUT + 'jacket.npz', v=V2, f=F2, uv=uvl, but=np.array(but), pocket=pk); print('JACKET', n0, V2.min(0), V2.max(0), round(time.time() - t), 's', flush=True)
def fanbag2():
    """风扇套：比风扇头大一号的塑料袋，顶上塌着褶，下口拿绳子一把收拢扎在杆上（扎口钉住，做成一圈细褶）"""
    clear(); d = lathe('disc', [(.0005, -.10), (.05, -.098), (.12, -.060), (.205, -.030), (.215, .004), (.205, .034), (.12, .062), (.0005, .070)], 36, None, None, True, (0, 0, 0), (rad(82), 0, 0)); collider(d, .002, 4); p = lathe('pole', [(.0005, -.75), (.016, -.75), (.016, -.02), (.0005, -.02)], 14, None, None, True, (0, .045, 0)); collider(p, .002, 4); V = []; F = []; N = 132; rows = 92; r = random.Random(5)
    for i in range(rows):
        s = i / (rows - 1); z = .285 - .66 * s
        for q in range(N):
            a = 2 * math.pi * q / N; k = min(1, (s / .16) ** .5) if s < .16 else 1.; lo = max(0, (s - .46) / .54); w, h = .272 * k, .155 * k; rf = .020 + .010 * math.sin(a * 22) + .005 * math.sin(a * 9 + 1); x = w * math.cos(a) * (1 - lo ** 1.1) + rf * math.cos(a) * lo ** 1.1; y = h * math.sin(a) * (1 - lo ** 1.1) + (rf * math.sin(a) + .045) * lo ** 1.1; rip = .012 * math.sin(a * 11 + 3 * s) * min(1, s * 5) * (1 - lo * .4); V.append((x + rip * math.cos(a), y + rip * math.sin(a), z))
    for i in range(rows - 1): F += [(i * N + q, i * N + (q + 1) % N, (i + 1) * N + (q + 1) % N, (i + 1) * N + q) for q in range(N)]
    b = mesh_obj('fb', V, F); 
    for v in b.data.vertices: v.co += Vector((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-1, 1))) * .0016
    pin = list(range((rows - 1) * N, rows * N)) + list(range((rows - 2) * N, (rows - 1) * N)); t = time.time(); V, F = cloth_run(b, 70, mass=.03, tension=16, bend=.05, air=.8, q=8, dist=.0018, selfd=.0022, pin=pin); 
    # 扎口下面再接一截散开的袋口
    ring = V[-N:]; c = ring.mean(0); ex = []; m = 9
    for j in range(1, m + 1): t_ = j / m; ex.append(np.column_stack([c[0] + (ring[:, 0] - c[0]) * (1 + 1.5 * t_ + .5 * t_ * np.sin(np.arange(N) * .9)), c[1] + (ring[:, 1] - c[1]) * (1 + 1.3 * t_ + .5 * t_ * np.cos(np.arange(N) * .7)), ring[:, 2] - .060 * t_ - .012 * t_ * np.sin(np.arange(N) * .35)]))
    n0 = len(V); base = [np.arange(n0 - N, n0)] + [np.arange(N) + n0 + j * N for j in range(m)]; V = np.vstack([V] + ex).astype('f4'); F2 = [(base[j][q], base[j][(q + 1) % N], base[j + 1][(q + 1) % N], base[j + 1][q]) for j in range(m) for q in range(N)]; F = np.vstack([F, np.array(F2, 'i4')]); np.savez(OUT + 'fanbag2.npz', v=V, f=F); print('FANBAG2', V.min(0), V.max(0), round(time.time() - t), 's', flush=True)
def jacket2():
    """挂在钉子上的旧布褂：前后片缝成筒、前襟开着、两只袖子、翻领。后领中间几个点钉住，其余自己垂。局部 y=0 墙面，-y 朝屋里，z=0 钉子。
    存：布网格、uv（米）、前襟扣子的顶点号、口袋位置用的前片顶点网格"""
    clear(); wl = box('wall', (3, .10, 4), (0, .05, -1), bev=0); collider(wl, .003, 12); hv = [(-.205, -.040, -.047), (-.12, -.043, -.024), (-.05, -.044, -.004), (0, -.044, .004), (.05, -.044, -.004), (.12, -.043, -.024), (.205, -.040, -.047)]; hg = [collider(box('hg', ((Vector(q) - Vector(p)).length + .012, .012, .016), (Vector(p) + Vector(q)) / 2 - Vector((0, 0, .012)), (0, -math.atan2(q[2] - p[2], q[0] - p[0]), 0), bev=0), .002, 14) for p, q in zip(hv, hv[1:])]
    HW, LEN, dz = .270, .700, .0140; nz = int(LEN / dz); nx = 19; dx = HW / nx; ka = 16      # 半宽、衣长、竖格数、半边横格数、袖窿占几行
    V = []; UV = []; F = []
    def add(p, uv): V.append(p); UV.append(uv); return len(V) - 1
    def zt(x): a = abs(x); return -.050 * max(0, (a - .070) / (HW - .070))                    # 肩斜
    def shape(x, j, front):
        z = zt(x) + (-(j * dz)) * (1 + zt(x) / LEN * -1); a = abs(x)
        if a < .070 and j < 6: z -= (.055 if front else .012) * (1 - (a / .070) ** 2) * (1 - j / 6)
        z -= (.030 * (x < 0) * front + .018 * math.sin(x * 16 + 1)) * max(0, j / nz - .6) / .4; w = 1 + .06 * (j / nz) - .035 * math.sin(math.pi * min(1, j / (nz * .8))); return x * w, z
    B = {}; Fr = {}
    for j in range(nz + 1):
        for i in range(-nx, nx + 1): x, z = shape(i * dx, j, False); B[i, j] = add((x, -.030 - .004 * math.cos(x * 5), z), (i * dx + .3, 1 - j * dz))
    neck = int(round(.070 / dx))
    for j in range(nz + 1):
        for sd in (-1, 1):
            for i in range(0, nx + 1):
                ii = i * sd; x, z = shape(ii * dx, j, True)
                if i == nx and j > ka: Fr[sd, i, j] = B[ii, j]; continue                       # 侧缝缝上
                if j == 0 and i >= neck: Fr[sd, i, j] = B[ii, j]; continue                    # 肩缝缝上
                Fr[sd, i, j] = add((x + sd * (.004 - .012 * (i == 0) * 1), -.056 - .022 * math.cos(x * 5) * min(1, .3 + j / 8), z), (ii * dx + .9, 1 - j * dz))
    for j in range(nz):
        for i in range(-nx, nx): F.append((B[i, j], B[i + 1, j], B[i + 1, j + 1], B[i, j + 1]))
        for sd in (-1, 1):
            for i in range(nx): q = (Fr[sd, i, j], Fr[sd, i + 1, j], Fr[sd, i + 1, j + 1], Fr[sd, i, j + 1]); F.append(q if sd < 0 else q[::-1])
    for sd in (-1, 1):       # 袖子：袖窿一圈往外往下长出去
        lp = [Fr[sd, nx, j] for j in range(ka + 1)] + [B[sd * nx, j] for j in range(ka, 0, -1)]; n = len(lp); c0 = np.mean([V[k] for k in lp], 0); d = Vector((sd * math.cos(rad(66)), -.05, -math.sin(rad(66)))).normalized(); SL = .54; m = 38; prev = lp
        for r in range(1, m + 1):
            t = r / m; ring = []; e1 = Vector((0, -1, 0)); e2 = d.cross(e1).normalized(); R = .112 * (1 - .42 * t ** .8)
            for k in range(n):
                p0 = Vector(V[lp[k]]); a = 2 * math.pi * (k + .5) / n; tgt = Vector(c0) + d * (SL * t) + (e1 * math.sin(a) * .50 - e2 * math.cos(a) * -1.0 * (1 if sd > 0 else -1) * (1 if sd > 0 else -1)) * R; w = min(1, t * 6); p = (p0 + d * (SL * t)) * (1 - w) + tgt * w; p.y = min(p.y, -.010); ring.append(add(tuple(p), (1.6 + sd * .3 + k / n * .42, 1 - t * SL)))
            for k in range(n): k2 = (k + 1) % n; q = (prev[k], prev[k2], ring[k2], ring[k]); F.append(q if sd > 0 else q[::-1])
            prev = ring
    # 翻领：领口一圈往上长三格再往外翻
    nb = [B[i, 0] for i in range(-neck, neck + 1)]; lp = [Fr[-1, i, 0] for i in range(0, neck)] + nb + [Fr[1, i, 0] for i in range(neck - 1, -1, -1)]; prev = lp; cn = np.mean([V[k] for k in lp], 0)
    for r in range(1, 8):
        ring = []
        for k in lp: p = Vector(V[k]); o = Vector((p.x - cn[0], p.y - cn[1], 0)); o = o.normalized() if o.length > 1e-5 else Vector((0, -1, 0)); h = [0, .013, .026, .037, .033, .021, .009, -.003][r]; ou = [0, .000, .001, .004, .014, .020, .024, .027][r]; q = p + Vector((0, 0, h)) + o * ou; q.y = min(q.y, -.004); ring.append(add(tuple(q), (2.6 + p.x, 1 - r * .013)))
        for k in range(len(lp) - 1): F.append((prev[k], prev[k + 1], ring[k + 1], ring[k]))
        prev = ring
    me = bpy.data.meshes.new('jk'); me.from_pydata(V, [], F); me.update(); l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.array([UV[k] for f in F for k in f], 'f').ravel()); b = bpy.data.objects.new('jk', me); link(b); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); r = random.Random(4)
    for v in me.vertices: v.co += Vector((r.uniform(-1, 1), r.uniform(-1, 0), r.uniform(-1, 1))) * .0012
    pin = [B[i, 0] for i in range(-nx + 5, nx - 4)]; t = time.time(); uv = np.array([UV[k] for f in F for k in f], 'f4'); n0 = len(me.vertices); V2, F2 = cloth_run(b, 100, mass=.32, tension=22, bend=.9, air=1., q=9, dist=.0022, selfd=.0040, pin=pin, fric=15.)
    uvl = np.array([l.uv for l in me.uv_layers[0].data], 'f4'); but = [Fr[-1, 1, j] for j in (4, 14, 24, 34, 44)]; pk = np.array([[Fr[sd, i, j] for i in range(6, 15)] for sd in (-1, 1) for j in range(30, 41)]).reshape(2, 11, 9); np.savez(OUT + 'jacket2.npz', v=V2, f=F2, uv=uvl, but=np.array(but), pocket=pk); print('JACKET2', n0, V2.min(0), V2.max(0), round(time.time() - t), 's', flush=True)
for w in want:
    try: globals()[w]()
    except Exception as e: import traceback; traceback.print_exc(); print('FAIL', w, e, flush=True)

if ZIP:
    import zipfile
    with zipfile.ZipFile(ZIP, 'w') as z:
        for f in os.listdir(OUT): z.write(OUT + f, f)
