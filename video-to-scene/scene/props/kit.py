"""props 共用小工具：零件拼成一个网格（法线按面积加权，圆角不发虚），同一件东西第二次起共享网格。
每件道具：父物体是空物体，原点 = 接触桌面的中心，+Y = 正面（屏幕朝向 / 用它的人坐的那一边），单位米。"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector, Matrix, Euler, noise
from lib.core import *
from lib import pbr
PI = math.pi; mm = .001; _P = {}
I4 = Matrix.Identity(4); FLIP = Matrix.Rotation(PI, 4, 'Z')      # 建模时正面朝 -Y（x 向右，好想），出厂转 180° 变成正面朝 +Y
def X(loc=(0, 0, 0), rot=(0, 0, 0), s=(1, 1, 1)): return Matrix.LocRotScale(Vector(loc), Euler(rot), Vector((s,) * 3 if isinstance(s, (int, float)) else s))
def tmp(): return coll('_props_tmp')
def lin(r, g, b): f = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4; return tuple(f(v / 255) for v in (r, g, b))      # sRGB 0-255 -> 线性
class Kit:
    """收零件：k.add(物体, 矩阵…)；同一个零件可以给好几个矩阵（重复件）。"""
    def __init__(s): s.L = []
    def add(s, ob, *Ms):
        if isinstance(ob, (list, tuple)): [s.add(o, *Ms) for o in ob]; return ob
        for M in (Ms or (I4,)): s.L.append((ob, M))
        return ob
    def merge(s, k, M=I4): s.L += [(o, M @ m) for o, m in k.L]
def fuse(name, kit, M=I4, angle=50):
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); dg.update(); bm = bmesh.new(); mats = []; ev = {}; obs = []; sm = bm.faces.layers.int.new('sm'); nl = bm.verts.layers.float_vector.new('nrm')
    for o, m in kit.L:
        if o not in obs: obs.append(o)
        if o.name not in ev: ev[o.name] = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        me = ev[o.name]; os.environ.get('PROP_COUNT') and print('PART', name, o.name, sum(len(f.vertices) - 2 for f in me.polygons)); T = M @ m @ o.matrix_basis; idx = []
        for q in me.materials:
            if q not in mats: mats.append(q)
            idx.append(mats.index(q))
        n0, v0 = len(bm.faces), len(bm.verts); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table(); bmesh.ops.transform(bm, matrix=T, verts=bm.verts[v0:]); fs = bm.faces[n0:]
        if o.get('sm'):
            Q = T.to_3x3().inverted().transposed()
            for v in bm.verts[v0:]: v[nl] = (Q @ v[nl]).normalized()
        for f in fs: f.material_index = idx[min(f.material_index, len(idx) - 1)] if idx else 0; f.smooth = True; f[sm] = 1 if o.get('sm') else 0
        if not o.get('keep'): bmesh.ops.recalc_face_normals(bm, faces=fs)
        elif T.determinant() < 0: bmesh.ops.reverse_faces(bm, faces=fs)
    for l in list(bm.loops.layers.uv)[1:]: bm.loops.layers.uv.remove(l)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for q in mats: me.materials.append(q)
    me.set_sharp_from_angle(angle=math.radians(angle)); ob = bpy.data.objects.new(name, me); link(ob, tmp()); w = ob.modifiers.new('wn', 'WEIGHTED_NORMAL'); w.mode = 'FACE_AREA'; w.weight = 60; w.keep_sharp = True
    dg.update(); bpy.context.view_layer.update(); out = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()), preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get()); out.name = 'PR_' + name
    at = out.attributes.get('sm'); n = len(out.loops); flag = np.zeros(len(out.polygons), 'i')      # 有机曲面（手柄、鼠标）用逐点平滑法线，别按面积加权
    if at: at.data.foreach_get('value', flag)
    if flag.any():
        cn = np.empty(n * 3, 'f'); out.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3); vn = np.empty(len(out.vertices) * 3, 'f'); out.attributes['nrm'].data.foreach_get('vector', vn); vn = vn.reshape(-1, 3); vi = np.empty(n, 'i'); out.loops.foreach_get('vertex_index', vi); tot = np.empty(len(out.polygons), 'i'); out.polygons.foreach_get('loop_total', tot); fn = np.empty(len(out.polygons) * 3, 'f'); out.polygons.foreach_get('normal', fn); fn = np.repeat(fn.reshape(-1, 3), tot, 0); mk = (np.repeat(flag, tot) > 0) & ((vn[vi] * fn).sum(1) > .35); cn[mk] = vn[vi[mk]]; out.normals_split_custom_set(cn.tolist())
    if out.attributes.get('nrm'): out.attributes.remove(out.attributes['nrm'])
    at = out.attributes.get('sm')
    if at: out.attributes.remove(out.attributes['sm'])
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    for m in ev.values(): bpy.data.meshes.remove(m)
    for o in obs: d = o.data; bpy.data.objects.remove(o); d.users == 0 and bpy.data.meshes.remove(d)
    return out
def cloud(k, M=I4, step=1):
    bpy.context.view_layer.update(); P = []
    for o, m in k.L: T = np.array(M @ m @ o.matrix_basis); v = np.empty(len(o.data.vertices) * 3, 'f'); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3)[::step]; P.append(v @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(P)
def settle(k, M=I4, limit=30., com=None):
    """让东西真的落稳在桌上：在凸包里找重心压得住、又离现在姿势最近的那个面，转过去贴到 z=0。返回新矩阵"""
    P = cloud(k, M); C = Vector(P.mean(0)) if com is None else com; bm = bmesh.new(); [bm.verts.new(p) for p in P[:: max(1, len(P) // 6000)]]; h = bmesh.ops.convex_hull(bm, input=bm.verts); bm.normal_update(); best = None
    for f in [g for g in h['geom'] if isinstance(g, bmesh.types.BMFace)]:
        n = f.normal; a = n.angle(Vector((0, 0, -1)), 9.)
        if a > math.radians(limit) or (best and a >= best[0]): continue
        q = C - n * (C - f.verts[0].co).dot(n); vs = [v.co for v in f.verts]
        if all((vs[(i + 1) % len(vs)] - vs[i]).cross(q - vs[i]).dot(n) >= -1e-9 for i in range(len(vs))): best = (a, n.copy())
    bm.free()
    if best is None: print('NOTE settle 没找到稳的面'); G = M
    else: G = best[1].rotation_difference(Vector((0, 0, -1))).to_matrix().to_4x4() @ M
    return Matrix.Translation((0, 0, -float(cloud(k, G)[:, 2].min()))) @ G
def inst(key, make, c=None, M=FLIP):
    """make() 返回 Kit 或 {部件名: Kit}（要单独动的部件分开）。返回空物体，网格挂在下面。"""
    try: ms = {k: (m, m.name)[0] for k, m in _P[key].items()}
    except (KeyError, ReferenceError):
        r = make(); r = r if isinstance(r, dict) else {'': r}; ms = _P[key] = {k: fuse(key + ('_' + k if k else ''), v, M) for k, v in r.items()}
    c = c or coll('props'); e = empty('PROP_' + key, c=c)
    for k, m in ms.items(): o = bpy.data.objects.new('prop_' + key + ('_' + k if k else ''), m); link(o, c); parent(o, e)
    t = bpy.data.collections.get('_props_tmp')
    if t and not t.objects: bpy.data.collections.remove(t)
    return e
# ---------- 形状 ----------
def rr(w, h, r, n=5, cx=0., cy=0.):
    """圆角矩形轮廓，逆时针；r 可给四个角 [右上, 左上, 左下, 右下]"""
    R = [r] * 4 if not hasattr(r, '__len__') else r; P = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        q = max(1e-5, min(R[k], w / 2 - 1e-6, h / 2 - 1e-6)); ox, oy = cx + sx * (w / 2 - q), cy + sy * (h / 2 - q)
        for i in range(n + 1): a = PI / 2 * (k + i / n); P.append((ox + q * math.cos(a), oy + q * math.sin(a)))
    return np.array(P)
def circ(r, n=48, cx=0., cy=0.): a = np.arange(n) * 2 * PI / n; return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
def inset(P, d):
    """轮廓往里缩 d（顶点法线法，d 别超过最小圆角）"""
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P; a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12); b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12); na, nb = np.stack([-a[:, 1], a[:, 0]], 1), np.stack([-b[:, 1], b[:, 0]], 1); n = na + nb; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; return P + n * (d / np.maximum(.35, (n * na).sum(1)))[:, None]
def skin(name, rings, mat=None, cap=(True, True), closed=True, uv=None, tile=None):
    """一圈圈点（每圈点数相同）蒙皮。uv='01' 时 u 绕圈 0-1、v 沿路径 0-1；默认按米铺。rings: M×N×3"""
    A = np.asarray(rings, 'f8'); m, n = A.shape[:2]; tl = tile or (mat.get('tile', 1.) if mat else 1.) or 1.; k = n if closed else n - 1; seg = np.linalg.norm(np.roll(A, -1, 1) - A, axis=2); per = np.concatenate([np.zeros((m, 1)), np.cumsum(seg, 1)], 1); mid = per[int(per[:, k].argmax())]; dv = np.linalg.norm(A[1:] - A[:-1], axis=2).mean(1); V = np.concatenate([[0], np.cumsum(dv)]); U = mid / tl; W = V / tl
    if uv == '01': U = mid / mid[k]; W = V / (V[-1] or 1)
    F, UV = [], []
    for i in range(m - 1):
        for j in range(k): j2 = (j + 1) % n; F.append((i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j)); UV += [(U[j], W[i]), (U[j + 1], W[i]), (U[j + 1], W[i + 1]), (U[j], W[i + 1])]
    for c, i in ((cap[0], 0), (cap[1], m - 1)):
        if not c: continue
        R = A[i]; o = R.mean(0); nn = np.zeros(3)
        for j in range(n): nn += np.cross(R[j] - o, R[(j + 1) % n] - o)
        nn /= np.linalg.norm(nn) + 1e-12; ax = int(np.argmax(np.abs(nn))); u, v = [(1, 2), (0, 2), (0, 1)][ax]; ids = range(n) if i else range(n - 1, -1, -1); F.append(tuple(i * n + j for j in ids)); UV += [(R[j][u] / tl, R[j][v] / tl) for j in ids]
    return mesh_obj(name, A.reshape(-1, 3), F, mat, tmp(), True, UV)
def slab(name, P, z0, z1, mat=None, r=(0., 0.), n=3, off=None, cap=(True, True), draft=0.):
    """平面轮廓拉成有圆边的板。r=(下边圆角, 上边圆角)；draft 拔模：往上每边收多少；off=(dx,dy) 顶面相对底面错开"""
    r = r if hasattr(r, '__len__') else (r, r); L = []
    if r[0] > 0: L += [(r[0] * (1 - math.sin(a)), z0 + r[0] * (1 - math.cos(a))) for a in np.linspace(0, PI / 2, n + 1)]
    else: L.append((0, z0))
    if r[1] > 0: L += [(r[1] * (1 - math.cos(a)), z1 - r[1] * (1 - math.sin(a))) for a in np.linspace(0, PI / 2, n + 1)]
    else: L.append((0, z1))
    O = off or (0, 0); R = []
    for d, z in L: t = (z - z0) / (z1 - z0); Q = inset(P, d + draft * t) if d + draft * t > 1e-9 else P; R.append(np.column_stack([Q[:, 0] + O[0] * t, Q[:, 1] + O[1] * t, np.full(len(Q), z)]))
    return skin(name, R, mat, cap)
def sweep(name, prof, path, mat=None, up=(0, 1, 0), closed_prof=True, cap=(True, True), uv=None, scale=None, cyclic=False):
    """截面 prof（N×2 逆时针：x 沿 up 方向，y 沿 T×up）沿 path（M×3）扫。scale(t)->(sx,sy)；uv='L' 是 u 沿路径、v 绕截面，都 0-1"""
    Pth = np.asarray(path, 'f8'); m = len(Pth); T = np.gradient(Pth, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.asarray(up, 'f8'); R = []
    for i in range(m): N = np.cross(T[i], S); N /= np.linalg.norm(N); sx, sy = scale(i / (m - 1)) if scale else (1, 1); R.append(Pth[i] + np.outer(prof[:, 0] * sx, S) + np.outer(prof[:, 1] * sy, N))
    ob = skin(name, R, mat, cap, closed_prof, '01' if uv == 'L' else uv)
    if uv == 'L':
        l = ob.data.uv_layers['UVMap']; q = np.empty(len(l.data) * 2, 'f'); l.data.foreach_get('uv', q); q = q.reshape(-1, 2)[:, ::-1]; l.data.foreach_set('uv', q.ravel())
    return ob
def bx(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bev=.001, seg=3): return box(name, size, loc, rot, mat, tmp(), bev, seg)
def cyl(name, r, h, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bev=.0004, seg=32, r2=None):
    r2 = r if r2 is None else r2; b = min(bev, h * .45, r * .45); return lathe(name, [(0, 0), (r - b, 0), (r - b * .3, b * .3), (r, b), (r2, h - b), (r2 - b * .3, h - b * .3), (r2 - b, h), (0, h)], seg, mat, tmp(), loc=loc, rot=rot)
def screw(name, r=.0022, mat=None):
    """十字螺丝头，朝 +Z，底面在 z=0"""
    h = r * .45; a = lathe(name, [(0, 0), (r, 0), (r, h * .5), (r * .8, h * .9), (r * .5, h), (0, h)], 16, mat, tmp()); d = M_black(); b = [bx(name + '_x', (r * 1.15, r * .26, h * .3), (0, 0, h), (0, 0, k), d, 0) for k in (0, PI / 2)]; return [a] + b
def cable(name, pts, r, mat, res=8, sub=5): return tube(name, pts, r, mat, tmp(), res=res, sub=sub)
def spring(p0, p1, r=.006, turns=20, seg=10, sag=0., core=None):
    """电话弹簧线的点列"""
    p0, p1 = np.array(p0, 'f8'), np.array(p1, 'f8'); n = turns * seg; P = []; T = None
    path = (lambda t: p0 + (p1 - p0) * t - np.array([0, 0, 4 * sag * t * (1 - t)])) if core is None else core
    for i in range(n + 1):
        t = i / n; e = 1e-3; d = path(min(1, t + e)) - path(max(0, t - e)); d /= np.linalg.norm(d); u = np.array([0, 0, 1.]); u = u - d * u.dot(d); u /= np.linalg.norm(u) + 1e-9; v = np.cross(d, u); a = 2 * PI * i / seg; k = min(1, t * 12, (1 - t) * 12); P.append(path(t) + (u * math.cos(a) + v * math.sin(a)) * r * k)
    return P
def label(txt, size, h=.00012, mat=None, font=None):
    """凸起的小字（模具字），平躺朝 +Z，中心在原点"""
    cu = bpy.data.curves.new('lb', 'FONT'); cu.body = txt; cu.size = size; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.extrude = h; cu.resolution_u = 2; o = bpy.data.objects.new('lb', cu); link(o, tmp()); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); bpy.data.curves.remove(cu); me.materials.clear(); me.materials.append(mat); ob = bpy.data.objects.new('lb_' + txt, me); link(ob, tmp()); ubox(ob); return ob
# ---------- 常用材质 ----------
def PL(name, color, rough=.52, tile=.16, nor=1., **k):
    """细颗粒哑光塑料（自己画的 pl 底纹染色）；PLg：亮面塑料，带指纹和灰"""
    return pbr.own('PR_' + name, 'props/tex/pl', tile, tint=color, rough=rough / .50, nor=nor, **k)
def PLg(name, color, rough=.14, tile=.12, **k): return pbr.own('PR_' + name, 'props/tex/gl', tile, tint=color, rough=min(1.9, rough / .16), nor=.6, **k)
def M_black(): return pbr.solid('PR_hole', (.006, .006, .007), .8, 'dust')
def M_steel(): return pbr.solid('PR_steel', (.60, .60, .60), .30, 'brushed', .12, metal=1., nor=.6)
def M_chrome(): return pbr.solid('PR_chrome', (.72, .72, .73), .16, 'metal', .3, metal=1., nor=.3)
def M_screw(): return pbr.solid('PR_screw', (.33, .33, .34), .38, 'metal', .06, metal=1., nor=.5)
def M_blk(): return PL('blk', (.018, .018, .019), .55)
def M_wire(): return PL('wire', (.015, .015, .016), .45, .10)
def M_beige(): return pbr.own('PR_case_beige', 'props/tex/old', .5, tint=lin(184, 166, 129)) if tex('old') else PL('beige', lin(203, 188, 152), .52)
def M_wirebeige(): return pbr.solid('PR_wireb', lin(190, 178, 148), .5, 'plastic', .2)
def tex(name): return os.path.exists(f'{ROOT}/scene/props/tex/{name}_base.jpg') or os.path.exists(f'{ROOT}/scene/props/tex/{name}_base.png')
def rri(w, h, r, d, n=5, cx=0., cy=0.): return rr(w - 2 * d, h - 2 * d, max(.0004, r - d), n, cx, cy)      # 圆角矩形往里缩 d，缩过圆角也不打结
def lofty(name, L, mat=None, cap=(False, False), uv=None):
    """沿 Y 走的一串 XZ 轮廓：[(y, P)…]，P 点数相同。屏幕壳、机箱面板用。"""
    A = [np.column_stack([P[:, 0], np.full(len(P), y), P[:, 1]]) for y, P in L]; return skin(name, A, mat, cap, True, uv)
def rim(y0, y1, P, r, n=4, front=True):
    """从 y0 的直边走到 y1 的圆边（front：y1 那头收圆）"""
    return [(y0, P)] + [(y1 + (y0 - y1) / abs(y0 - y1) * r * (1 - math.sin(a)), inset(P, r * (1 - math.cos(a)))) for a in np.linspace(0, PI / 2, n + 1)]
def keep(ob): ob['keep'] = 1; return ob      # 单面片：法线照建的来，别自动翻
def glassface(name, w, h, r, bulge, y, cz, mat, nx=20, ny=16, uv=(0, 0, 1, 1)):
    """带鼓度的屏面，朝 -Y。四角磨圆由外框盖住"""
    return keep(grid(name, w, h, nx, ny, mat, tmp(), lambda u, v: ((u - .5) * w, y - bulge * (1 - ((u - .5) * 2) ** 2 * .55 - ((v - .5) * 2) ** 2 * .45), cz + (v - .5) * h)))
def uvfront(ob, w, h, cx=0., cz=0., y0=0.):
    """正面（朝 -Y）投影到 0–1；侧面往里摊开"""
    me = ob.data; l = me.uv_layers['UVMap']
    for f in me.polygons:
        n = f.normal; ex = ez = 0.
        if abs(n.y) < .5: ex, ez = (-math.copysign(1, n.x), 0) if abs(n.x) > abs(n.z) else (0, -math.copysign(1, n.z))
        for i in f.loop_indices: p = me.vertices[me.loops[i].vertex_index].co; d = abs(p.y - y0); l.data[i].uv = (.5 + (p.x - cx + ex * d) / w, .5 + (p.z - cz + ez * d) / h)
    return ob
def slots(name, n, size, pitch, M, mat=None, along=0):
    """一排散热缝（黑色浅块贴面），size=(长,宽,深)；沿局部 Y 排"""
    bm = bmesh.new()
    for i in range(n): bmesh.ops.create_cube(bm, size=1., matrix=X((0, (i - (n - 1) / 2) * pitch, 0), s=size))
    return from_bm(name, bm, mat or M_black(), tmp())
def keycaps(name, lay, U, mat, w0, h0, top=.72, hgt=.0085, z0=0., sculpt=(0., 0., .0008, .0018, .0030, .0036), tilt=(6, 4, 0, -4, -8, -10), gap=.0010, stepx=0., ox=0., oy=0., dish=.0007, base_z=None):
    """一整盘键帽并成一个网格；UV 是整盘俯视投影（w0×h0 米对 0–1，中心 ox,oy），键面的字画在一张图上"""
    V, F, UV = [], [], []
    for (x, y, w, h, r, a, b) in lay:
        cx, cy = (x + w / 2) * U, (y + h / 2) * U; W2, H2 = w * U / 2 - gap / 2, h * U / 2 - gap / 2; ins = U * (1 - top) / 2; z1 = z0 + hgt + sculpt[r]; tl = math.tan(math.radians(tilt[r])); base = (x * U, y * U)
        L = [(0., 0., .0012), (.0004, .0006, .0012), (ins * .80, hgt * .90, .0022), (ins * .93, hgt * .97, .0026), (ins * 1.12, hgt, .0030)]; rings = []
        for d, dz, cr in L:
            P = rr(2 * (W2 - d), 2 * (H2 - d), cr, 2); t = dz / hgt; Z = z0 + dz + (sculpt[r] + (P[:, 1] * tl)) * t; rings.append(np.column_stack([P[:, 0] + cx, P[:, 1] + cy + ins * .15 * t, Z]))
        n = len(rings[0]); v0 = len(V)
        for R in rings: V += [tuple(p) for p in R]
        q = [(v0 + i * n + j, v0 + i * n + (j + 1) % n, v0 + (i + 1) * n + (j + 1) % n, v0 + (i + 1) * n + j) for i in range(len(rings) - 1) for j in range(n)]
        c = rings[-1].mean(0); inn = c + (rings[-1] - c) * (.55, .55, 1); inn[:, 2] -= dish; V += [tuple(p) for p in inn]; o = v0 + (len(rings) - 1) * n; i2 = o + n; q += [(o + j, o + (j + 1) % n, i2 + (j + 1) % n, i2 + j) for j in range(n)]; q.append(tuple(i2 + j for j in range(n))); F += q
    for f in F: UV += [(.5 + (V[i][0] - ox) / w0, .5 + (V[i][1] - oy) / h0) for i in f]
    return mesh_obj(name, V, F, mat, tmp(), True, UV)
GAPS = [(0, 15, 5, 5.35), (15.25, 18.25, 5, 5.35), (18.5, 22.5, 5, 6.35), (1, 2, 5.35, 6.35), (6, 6.5, 5.35, 6.35), (10.5, 11, 5.35, 6.35), (15, 15.25, 0, 6.35), (18.25, 18.5, 0, 6.35), (15.25, 18.25, 2, 3), (15.25, 16.25, 1, 2), (17.25, 18.25, 1, 2)]      # 键区之间的面板（U）
def fillers(k, mat, M, U, kw, kh, w, d, z0, z1, oy=0.):
    for (a, b, c, e) in GAPS: g = .0004; k.add(uvtop(bx('kb_fill', ((b - a) * U + (0 if b - a < .4 else -g), (e - c) * U + (0 if e - c < .4 else -g), z1 - z0), ((a + b) / 2 * U - kw / 2, (c + e) / 2 * U - kh / 2 + oy, (z0 + z1) / 2), mat=mat, bev=.0006, seg=2), w, d), M)
def uvtop(ob, w0, h0, ox=0., oy=0.):
    """俯视投影到 0–1"""
    me = ob.data; l = me.uv_layers['UVMap']; mb = ob.matrix_basis
    zt = max((mb @ v.co).z for v in me.vertices)
    for f in me.polygons:
        n = mb.to_3x3() @ f.normal; ex = ey = 0.
        if abs(n.z) < .5: ex, ey = (-math.copysign(1, n.x), 0) if abs(n.x) > abs(n.y) else (0, -math.copysign(1, n.y))      # 侧面摊开，免得拉成条
        for i in f.loop_indices: p = mb @ me.vertices[me.loops[i].vertex_index].co; d = zt - p.z; l.data[i].uv = (.5 + (p.x - ox + ex * d) / w0, .5 + (p.y - oy + ey * d) / h0)
    return ob
def own(n, alt, **k): return pbr.own('PR_' + n, 'props/tex/' + n, 1., **k) if tex(n) else alt()
