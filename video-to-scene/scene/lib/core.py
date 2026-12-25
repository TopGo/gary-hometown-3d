"""公共建模库。所有网格都自动带按米算的 UV（用材质上的 tile），能直接导 glTF。单位米，+X 东、+Y 北（往屋里）、+Z 上。所有模块只用这里的函数和 bpy/bmesh/numpy。"""
import bpy, bmesh, math, random, os, sys
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion, noise

ROOT = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[2])
MODEL = ROOT + '/../assets/ph/model'      # Poly Haven 模型（CC0），用仓库根目录的 tools/ph.py 下

# ---------- 集合 / 链接 ----------
def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c

def link(ob, c=None):
    c = c or bpy.context.scene.collection
    if ob.name not in c.objects: c.objects.link(ob)
    return ob

def place(ob, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    ob.location = loc; ob.rotation_euler = rot
    ob.scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale
    return ob

def parent(child, par):
    child.parent = par; child.matrix_parent_inverse = Matrix.Identity(4); return child

def empty(name, loc=(0, 0, 0), rot=(0, 0, 0), c=None):
    e = bpy.data.objects.new(name, None); e.empty_display_size = .1
    link(e, c); return place(e, loc, rot)

# ---------- 网格 ----------
def mesh_obj(name, verts, faces, mat=None, c=None, smooth=False, uvs=None):
    """verts: Nx3, faces: list of index tuples, uvs: 每个 loop 一对 (u,v)，顺序同 faces 展开"""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); me.update()
    if uvs is not None:
        l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uvs, 'f').ravel())
    if smooth: me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    if mat: me.materials.append(mat)
    if uvs is None: ubox(ob)
    return link(ob, c)

def ubox(ob, tile=None, off=None, rot=0., swap=False):
    """按面朝向投影 UV：贴图一张铺 tile 米（默认取材质的 tile）。每个物体自动错开一点，免得一排东西花纹一样。swap=True 把纹理转 90°（木纹顺着长边）。"""
    me = ob.data; n = len(me.loops)
    if not n: return ob
    if tile is None: tile = [(m.get('tile', 1.) if m else 1.) for m in me.materials] or [1.]
    else: tile = [tile]
    if off is None: h = hash_(ob.name); off = ((h % 97) / 97., (h // 97 % 89) / 89.)
    co = np.empty(len(me.vertices) * 3, 'f'); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); vi = np.empty(n, 'i'); me.loops.foreach_get('vertex_index', vi)
    nf = len(me.polygons); no = np.empty(nf * 3, 'f'); me.polygons.foreach_get('normal', no); no = no.reshape(-1, 3); tot = np.empty(nf, 'i'); me.polygons.foreach_get('loop_total', tot); mi = np.empty(nf, 'i'); me.polygons.foreach_get('material_index', mi)
    ax = np.repeat(np.argmax(np.abs(no) + np.array([0, 0, 1e-4]), 1), tot); sg = np.repeat(np.sign(no[np.arange(nf), np.argmax(np.abs(no), 1)]), tot); T = np.repeat(np.array([tile[min(i, len(tile) - 1)] or 1. for i in mi], 'f'), tot); p = co[vi]
    u = np.where(ax == 0, p[:, 1] * sg, np.where(ax == 1, -p[:, 0] * sg, p[:, 0])); v = np.where(ax == 2, p[:, 1], p[:, 2])
    if swap: u, v = v, -u
    if rot: u, v = u * math.cos(rot) - v * math.sin(rot), u * math.sin(rot) + v * math.cos(rot)
    l = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.stack([u / T + off[0], v / T + off[1]], 1).astype('f').ravel()); return ob

def hash_(s):
    h = 5381
    for ch in s: h = (h * 33 + ord(ch)) & 0x7fffffff
    return h

def uv_planar(ob, axis='Z', rect=None):
    """整个物体从一个方向平铺一张图（0–1）：海报、屏幕、标签。rect=(u0,v0,u1,v1) 只取图的一块。"""
    me = ob.data; co = np.array([v.co for v in me.vertices]); i, j = {'Z': (0, 1), 'Y': (0, 2), 'X': (1, 2)}[axis]; a, b = co.min(0), co.max(0); r = rect or (0, 0, 1, 1); l = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap')
    for lp in me.loops: c = co[lp.vertex_index]; l.data[lp.index].uv = (r[0] + (r[2] - r[0]) * (c[i] - a[i]) / max(1e-6, b[i] - a[i]), r[1] + (r[3] - r[1]) * (c[j] - a[j]) / max(1e-6, b[j] - a[j]))
    return ob

def from_bm(name, bm, mat=None, c=None, smooth=False, uv=True):
    has = len(bm.loops.layers.uv) > 0; me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    if smooth: me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    for m in ([mat] if mat and not isinstance(mat, (list, tuple)) else (mat or [])): me.materials.append(m)
    if uv and not has: ubox(ob)
    return link(ob, c)

def bevel(ob, w=.004, seg=2, edge_mat=None, angle=35, harden=True):
    """倒角。真实物体没有刀刃一样的边；edge_mat 传一个磨损材质，倒角面就自动用它（边角磨白/磨亮）。"""
    m = ob.modifiers.new('bevel', 'BEVEL'); m.width = w; m.segments = seg
    m.limit_method = 'ANGLE'; m.angle_limit = math.radians(angle); m.harden_normals = harden
    if edge_mat is not None:
        ob.data.materials.append(edge_mat); m.material = len(ob.data.materials) - 1
    ob.data.shade_smooth(); return ob

def box(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, c=None, bev=.004, seg=2, edge_mat=None, cuts=0, wobble=0., seed=0, swap=None):
    """长方体，loc 是中心。cuts>0 时细分，再用 wobble（米）让表面不平、边不直。swap=True 贴图转 90°。"""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.)
    if cuts: bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    for v in bm.verts: v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if wobble: jitter(bm, wobble, seed=seed)
    ob = from_bm(name, bm, mat, c); place(ob, loc, rot)
    if swap: ubox(ob, swap=True)
    if bev: bevel(ob, min(bev, min(size) * .45), seg, edge_mat)
    return ob

def jitter(bm, amp, scale=3., seed=0):
    off = Vector((seed * 7.13, seed * 3.7, seed * 1.9))
    for v in bm.verts:
        p = v.co * scale + off
        v.co += Vector((noise.noise(p), noise.noise(p + Vector((31, 0, 0))), noise.noise(p + Vector((0, 57, 0))))) * amp

def warp(ob, amp=.004, scale=2., seed=0):
    """整体低频变形：老木头、老墙没有绝对直的。网格要够密才有效。"""
    off = Vector((seed * 5.1, seed * 2.3, seed * 8.7))
    for v in ob.data.vertices:
        p = v.co * scale + off
        v.co += Vector((noise.noise(p), noise.noise(p + Vector((31, 0, 0))), noise.noise(p + Vector((0, 57, 0))))) * amp
    ob.data.update(); return ob

def lathe(name, prof, seg=48, mat=None, c=None, smooth=True, loc=(0, 0, 0), rot=(0, 0, 0), wobble=0., seed=0, cap=False, uv01=False):
    """车削体：prof=[(半径,高),...] 从下到上（或沿轮廓走）。碗、缸、瓶、盆、锅都用它，记得给壁厚（外轮廓走到口沿再折回内壁）。带 UV：u 绕圈 v 沿轮廓；默认按米铺（绕圈取整圈），uv01=True 整张图绕一圈（瓶子标签）。"""
    n = len(prof); V = []; F = []; UV = []
    L = [0.]
    for a, b in zip(prof, prof[1:]): L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    for (r, z) in prof:
        for k in range(seg):
            a = 2 * math.pi * k / seg; rr = r
            if wobble: rr = r * (1 + wobble * noise.noise(Vector((math.cos(a) * 1.3 + seed, math.sin(a) * 1.3, z * 2.))))
            V.append((rr * math.cos(a), rr * math.sin(a), z))
    for i in range(n - 1):
        for k in range(seg):
            k2 = (k + 1) % seg; F.append((i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k))
            u0, u1 = k / seg, (k + 1) / seg; v0, v1 = L[i] / (L[-1] or 1), L[i + 1] / (L[-1] or 1)
            UV += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    if cap:
        F.append(tuple(range(seg - 1, -1, -1))); UV += [(0, 0)] * seg
        F.append(tuple((n - 1) * seg + k for k in range(seg))); UV += [(0, 1)] * seg
    if not uv01:
        tl = (mat.get('tile', 1.) if mat else 1.) or 1.; ku = max(1, round(2 * math.pi * max(p[0] for p in prof) / tl)); kv = (L[-1] or 1) / tl; UV = [(u * ku, v * kv) for u, v in UV]
    ob = mesh_obj(name, V, F, mat, c, smooth, UV); 
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
    if smooth: ob.data.shade_smooth()
    return place(ob, loc, rot)

def tube(name, pts, r=.004, mat=None, c=None, res=8, smooth=True, taper=None, cyclic=False, fill=True, sub=4):
    """沿点列走的圆管（电线、绳子、铁栏杆、水管），直接出网格带 UV。r 可以是数或每点一个半径。smooth=True 用样条过每个点，sub 是每段细分几节。"""
    P = np.array([tuple(p) for p in pts], 'f8'); n = len(P); R_ = np.full(n, float(r)) if not hasattr(r, '__len__') else np.array(r, 'f8')
    if smooth and n > 2:
        Q = []; RR = []; rngs = range(n if cyclic else n - 1)
        for i in rngs:
            g = (lambda k: P[k % n]) if cyclic else (lambda k: P[min(max(k, 0), n - 1)]); p0, p1, p2, p3 = g(i - 1), g(i), g(i + 1), g(i + 2)
            for t in np.linspace(0, 1, sub, endpoint=False): Q.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)); RR.append(R_[i % n] * (1 - t) + R_[(i + 1) % n] * t)
        if not cyclic: Q.append(P[-1]); RR.append(R_[-1])
        P = np.array(Q); R_ = np.array(RR); n = len(P)
    if taper: R_ = R_ * np.linspace(1, taper, n)
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    if not cyclic: T[0] = P[1] - P[0]; T[-1] = P[-1] - P[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12; up = np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0]); N = np.cross(T[0], up); N /= np.linalg.norm(N); V = []; U = []; ll = 0.
    for i in range(n):
        if i: N = N - T[i] * N.dot(T[i]); N /= np.linalg.norm(N) + 1e-12; ll += np.linalg.norm(P[i] - P[i - 1])
        B = np.cross(T[i], N); U.append(ll)
        for k in range(res): a = 2 * math.pi * k / res; V.append(P[i] + (N * math.cos(a) + B * math.sin(a)) * R_[i])
    F = []; UV = []; tl = (mat.get('tile', 1.) if mat else 1.) or 1.; cu = max(1, round(2 * math.pi * float(R_.mean()) / tl)) if tl < .5 else 2 * math.pi * float(R_.mean()) / tl; m = n if cyclic else n - 1
    for i in range(m):
        j = (i + 1) % n; v0 = U[i] / tl; v1 = (U[j] if j else ll + np.linalg.norm(P[0] - P[-1])) / tl
        for k in range(res): k2 = (k + 1) % res; F.append((i * res + k, i * res + k2, j * res + k2, j * res + k)); u0, u1 = cu * k / res, cu * (k + 1) / res; UV += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    if fill and not cyclic: F += [tuple(range(res - 1, -1, -1)), tuple((n - 1) * res + k for k in range(res))]; UV += [(.5 + .1 * math.cos(6.283 * k / res), .5 + .1 * math.sin(6.283 * k / res)) for k in range(res)] * 2
    return mesh_obj(name, V, F, mat, c, True, UV)

def catenary(a, b, sag=.1, n=16):
    a, b = Vector(a), Vector(b)
    return [a.lerp(b, t) - Vector((0, 0, 4 * sag * t * (1 - t))) for t in np.linspace(0, 1, n)]

def grid(name, w, h, nx, ny, mat=None, c=None, fn=None, smooth=True, plane='XY', tile=None):
    """带 UV 的网格面（布、纸、地面）。fn(u,v)->(x,y,z) 自定形状；默认平铺。UV 默认整张 0–1（纸、照片）；布料传 tile=mat['tile'] 就按米铺。"""
    V = []; UVv = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            u, v = i / nx, j / ny
            if fn: p = fn(u, v)
            elif plane == 'XY': p = ((u - .5) * w, (v - .5) * h, 0)
            else: p = ((u - .5) * w, 0, (v - .5) * h)
            V.append(p); UVv.append((u, v))
    F = []; UV = []
    for j in range(ny):
        for i in range(nx):
            q = (j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
            F.append(q); UV += [UVv[k] for k in q]
    if tile: UV = [(u * w / tile, v * h / tile) for u, v in UV]
    return mesh_obj(name, V, F, mat, c, smooth, UV)

def solidify(ob, t=.002, offset=0.):
    m = ob.modifiers.new('solid', 'SOLIDIFY'); m.thickness = t; m.offset = offset; return ob

def subsurf(ob, lv=2):
    m = ob.modifiers.new('sub', 'SUBSURF'); m.levels = lv; m.render_levels = lv; ob.data.shade_smooth(); return ob

def dup(ob, loc=None, rot=None, scale=None, c=None, name=None):
    """同一网格的复制（共享数据，省显存）。重复的东西一律用它。"""
    o = ob.copy(); o.name = name or ob.name
    for cc in list(o.users_collection): cc.objects.unlink(o)
    link(o, c or (ob.users_collection[0] if ob.users_collection else None))
    if loc is not None: o.location = loc
    if rot is not None: o.rotation_euler = rot
    if scale is not None: o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale
    return o

def join(obs, name):
    dg = bpy.context.evaluated_depsgraph_get(); obs = [o for o in obs if o]
    bm = bmesh.new(); mats = []; 
    for o in obs:
        ev = o.evaluated_get(dg); me = bpy.data.meshes.new_from_object(ev); me.transform(o.matrix_world)
        idx = []
        for m in me.materials:
            if m not in mats: mats.append(m)
            idx.append(mats.index(m))
        n0 = len(bm.faces); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        for f in bm.faces[n0:]: f.material_index = idx[f.material_index] if f.material_index < len(idx) else 0
        bpy.data.meshes.remove(me)
    c = obs[0].users_collection[0] if obs[0].users_collection else None
    out = from_bm(name, bm, mats, c)
    for o in obs: bpy.data.objects.remove(o, do_unlink=True)
    return out

def import_model(name, loc=(0, 0, 0), rot=(0, 0, 0), scale=1., c=None):
    """导入 Poly Haven 模型（assets/ph/model/<name>/<name>.gltf），返回根空物体。第二次起用链接复制，不重复占显存。"""
    key = 'PH_' + name; src = bpy.data.collections.get(key)
    if src is None:
        before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f'{MODEL}/{name}/{name}.gltf')
        new = [o for o in bpy.data.objects if o not in before]; src = bpy.data.collections.new(key)
        for o in new:
            for cc in list(o.users_collection): cc.objects.unlink(o)
            src.objects.link(o)
    e = bpy.data.objects.new(name, None); e.instance_type = 'COLLECTION'; e.instance_collection = src
    link(e, c); return place(e, loc, rot, scale)

def scatter(name, src_objs, pts, c=None, rots=None, scales=None, seed=0):
    """把 src_objs 随机摆到 pts（Nx3），每个都是共享网格的复制（UE 里就是实例）。上千个可以，上万个先并成一丛一丛的再摆。src_objs 用完会从场景里拿掉。"""
    n = len(pts); rng = np.random.default_rng(seed); pk = rng.integers(0, len(src_objs), n); C = c or bpy.context.scene.collection; out = []
    for i in range(n):
        s = src_objs[pk[i]]; o = bpy.data.objects.new(f'{name}_{i:04d}', s.data); C.objects.link(o); o.location = pts[i]
        if s.modifiers: raise ValueError(name + '：散布的源物体先 apply_mods')
        if rots is not None: o.rotation_euler = rots[i]
        if scales is not None: o.scale = (float(scales[i]),) * 3
        out.append(o)
    for s in src_objs: bpy.data.objects.remove(s)
    return out

def apply_mods(ob):
    """把修改器烘进网格"""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); me.name = ob.data.name; ob.modifiers.clear(); ob.data = me; return ob

def flatten():
    """收尾：所有修改器烘进网格；原来共享网格又有一样修改器的，烘完还共享。总装最后自动跑，模块里不用管。"""
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); done = {}
    for ob in [o for o in bpy.data.objects if o.type == 'MESH' and o.modifiers]:
        k = (ob.data.name, tuple((m.type,) + tuple(str(getattr(m, p.identifier)) for p in m.bl_rna.properties if p.identifier not in ('rna_type', 'name', 'execution_time', 'persistent_uid') and p.type != 'COLLECTION') for m in ob.modifiers))
        if k not in done: done[k] = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); done[k].name = ob.data.name
        ob['_flat'] = done[k].name
    for ob in [o for o in bpy.data.objects if o.type == 'MESH' and o.modifiers]: ob.modifiers.clear(); ob.data = bpy.data.meshes[ob['_flat']]; del ob['_flat']
