"""公共建模库。单位米，+X 东、+Y 北（往屋里）、+Z 上。所有模块只用这里的函数和 bpy/bmesh/numpy。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import bpy, bmesh, math, random, os, sys
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion, noise

ROOT = ROOT_DIR
TEX = ROOT + '/assets/ph/tex'          # Poly Haven 贴图（CC0）
MODEL = ROOT + '/assets/ph/model'      # Poly Haven 模型（CC0）
OWN = ROOT + '/scene/tex'              # 我们自己画/合成的贴图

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
    return link(ob, c)

def from_bm(name, bm, mat=None, c=None, smooth=False):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    if smooth: me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    for m in ([mat] if mat and not isinstance(mat, (list, tuple)) else (mat or [])): me.materials.append(m)
    return link(ob, c)

def bevel(ob, w=.004, seg=2, edge_mat=None, angle=35, harden=True):
    """倒角。真实物体没有刀刃一样的边；edge_mat 传一个磨损材质，倒角面就自动用它（边角磨白/磨亮）。"""
    m = ob.modifiers.new('bevel', 'BEVEL'); m.width = w; m.segments = seg
    m.limit_method = 'ANGLE'; m.angle_limit = math.radians(angle); m.harden_normals = harden
    if edge_mat is not None:
        ob.data.materials.append(edge_mat); m.material = len(ob.data.materials) - 1
    ob.data.shade_smooth(); return ob

def box(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, c=None, bev=.004, seg=2, edge_mat=None, cuts=0, wobble=0., seed=0):
    """长方体，loc 是中心。cuts>0 时细分，再用 wobble（米）让表面不平、边不直。"""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.)
    if cuts: bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    for v in bm.verts: v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if wobble: jitter(bm, wobble, seed=seed)
    ob = from_bm(name, bm, mat, c); place(ob, loc, rot)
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

def lathe(name, prof, seg=48, mat=None, c=None, smooth=True, loc=(0, 0, 0), rot=(0, 0, 0), wobble=0., seed=0, cap=False):
    """车削体：prof=[(半径,高),...] 从下到上（或沿轮廓走）。碗、缸、瓶、盆、锅都用它，记得给壁厚（外轮廓走到口沿再折回内壁）。带 UV：u 绕圈 v 沿轮廓。"""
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
    ob = mesh_obj(name, V, F, mat, c, smooth, UV); 
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
    if smooth: ob.data.shade_smooth()
    return place(ob, loc, rot)

def tube(name, pts, r=.004, mat=None, c=None, res=6, smooth=True, taper=None, cyclic=False, fill=True):
    """沿点列走的圆管（电线、绳子、竹篾、藤、水管）。r 可以是数或每点一个半径。"""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 1.; cu.bevel_resolution = max(0, res // 2 - 1); cu.use_fill_caps = fill
    cu.resolution_u = 6
    if smooth:
        s = cu.splines.new('NURBS'); s.points.add(len(pts) - 1)
        for i, p in enumerate(pts): s.points[i].co = (*p, 1.); s.points[i].radius = r[i] if hasattr(r, '__len__') else r
        s.use_endpoint_u = not cyclic; s.order_u = min(4, len(pts)); s.use_cyclic_u = cyclic
    else:
        s = cu.splines.new('POLY'); s.points.add(len(pts) - 1)
        for i, p in enumerate(pts): s.points[i].co = (*p, 1.); s.points[i].radius = r[i] if hasattr(r, '__len__') else r
        s.use_cyclic_u = cyclic
    ob = bpy.data.objects.new(name, cu)
    if mat: cu.materials.append(mat)
    return link(ob, c)

def catenary(a, b, sag=.1, n=16):
    a, b = Vector(a), Vector(b)
    return [a.lerp(b, t) - Vector((0, 0, 4 * sag * t * (1 - t))) for t in np.linspace(0, 1, n)]

def grid(name, w, h, nx, ny, mat=None, c=None, fn=None, smooth=True, plane='XY'):
    """带 UV 的网格面（布、纸、地面）。fn(u,v)->(x,y,z) 自定形状；默认平铺。"""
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
    """把 src_objs 里的网格随机放到 pts（Nx3）上，用几何节点实例化；几千上万个也不占内存。rots: Nx3 欧拉角，scales: N。返回物体。"""
    n = len(pts); rng = np.random.default_rng(seed)
    me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', np.asarray(pts, 'f').ravel())
    rots = np.zeros((n, 3)) if rots is None else np.asarray(rots); scales = np.ones(n) if scales is None else np.asarray(scales)
    a = me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', rots.astype('f').ravel())
    a = me.attributes.new('scl', 'FLOAT', 'POINT'); a.data.foreach_set('value', scales.astype('f'))
    a = me.attributes.new('pick', 'INT', 'POINT'); a.data.foreach_set('value', rng.integers(0, max(1, len(src_objs)), n).astype('i'))
    ob = bpy.data.objects.new(name, me); link(ob, c)
    sc = bpy.data.collections.new(name + '_src')
    for o in src_objs:
        for cc in list(o.users_collection): cc.objects.unlink(o)
        sc.objects.link(o); o.location = (0, 0, 0)
    ng = bpy.data.node_groups.new(name + '_gn', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput'); iop = N.new('GeometryNodeInstanceOnPoints'); ci = N.new('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = sc; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    def att(nm, ty):
        x = N.new('GeometryNodeInputNamedAttribute'); x.data_type = ty; x.inputs['Name'].default_value = nm; return x
    ar, asx, ap = att('rot', 'FLOAT_VECTOR'), att('scl', 'FLOAT'), att('pick', 'INT')
    m2p = N.new('GeometryNodeMeshToPoints'); L.new(gi.outputs[0], m2p.inputs['Mesh'])
    L.new(m2p.outputs[0], iop.inputs['Points']); L.new(ci.outputs[0], iop.inputs['Instance']); iop.inputs['Pick Instance'].default_value = True
    e2r = N.new('FunctionNodeEulerToRotation'); L.new(ar.outputs[0], e2r.inputs[0]); L.new(e2r.outputs[0], iop.inputs['Rotation'])
    L.new(asx.outputs[0], iop.inputs['Scale']); L.new(ap.outputs[0], iop.inputs['Instance Index']); L.new(iop.outputs[0], go.inputs[0])
    m = ob.modifiers.new('scatter', 'NODES'); m.node_group = ng; return ob
