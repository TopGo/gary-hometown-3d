"""hero 自己的小工具：都建立在 props.kit 上"""
from props.kit import *
from props.kit import _P
T_ = 'cafe/tex/hero/'
def has(n): return os.path.exists(f'{ROOT}/scene/{T_}{n}_base.jpg')
def nz(x, y, z=0.): return noise.noise(Vector((x, y, z)))
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def uvmesh(name, V, F, UV, mat, sm=True): return mesh_obj(name, V, F, mat, tmp(), sm, UV)
def gridmesh(name, P, uv, mat, flip=False, closed=False):
    """P: M×N×3，uv: M×N×2（每个点一对；closed 时 N 方向首尾要重复一列）"""
    P = np.asarray(P, 'f8'); m, n = P.shape[:2]; uv = np.asarray(uv, 'f8').reshape(-1, 2); F = []
    for i in range(m - 1):
        for j in range(n - 1): f = (i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j); F.append(f[::-1] if flip else f)
    return mesh_obj(name, P.reshape(-1, 3), F, mat, tmp(), True, uv[np.array(F).ravel()])
def rev(name, prof, uvf, mat, seg=96, shape=None, flip=False, a0=0.):
    """绕 z 转一圈；uvf(i, u01) -> (u,v)；shape(r, z, a) -> r 改形"""
    a = a0 + np.linspace(0, 2 * PI, seg + 1); P = np.zeros((len(prof), seg + 1, 3)); U = np.zeros((len(prof), seg + 1, 2))
    for i, (r, z) in enumerate(prof):
        for j, q in enumerate(a): rr_ = shape(r, z, q) if shape else r; P[i, j] = (rr_ * math.cos(q), rr_ * math.sin(q), z); U[i, j] = uvf(i, j / seg)
    P[:, -1] = P[:, 0]; ob = gridmesh(name, P, U, mat, flip); ob['keep'] = 1; return weld(ob)
def weld(ob, d=1e-6):
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d); bm.to_mesh(ob.data); bm.free(); ob.data.shade_smooth(); return ob
def strip(name, path, W, Th, mat, uv, up=(0, 0, 1), camber=None, n=12, pw=3., cap=True):
    """沿 path 扫的扁条：W/Th 每点宽厚（全宽），camber 每点横向拱多少（米，两边高为正）。uv=(u0,v0,u1,v1)：u 沿路径、v 横向"""
    P = np.asarray(path, 'f8'); m = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u_ = np.asarray(up, 'f8'); a = 2 * PI * np.arange(n) / n; cx = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / pw); cy = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / pw); V = []; U = []; F = []; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); L /= L[-1]; UV = []
    for i in range(m):
        S = np.cross(u_, T[i]); S /= np.linalg.norm(S); N = np.cross(T[i], S); c = camber[i] if camber is not None else 0.
        for q in range(n): V.append(P[i] + S * cx[q] * W[i] / 2 + N * (cy[q] * Th[i] / 2 + c * cx[q] ** 2)); U.append((uv[0] + (uv[2] - uv[0]) * L[i], uv[1] + (uv[3] - uv[1]) * (.5 + .5 * cx[q])))
    for i in range(m - 1):
        for q in range(n): q2 = (q + 1) % n; F.append((i * n + q, i * n + q2, (i + 1) * n + q2, (i + 1) * n + q))
    if cap: F += [tuple(range(n - 1, -1, -1)), tuple((m - 1) * n + q for q in range(n))]
    for f in F: UV += [U[k] for k in f]
    return mesh_obj(name, V, F, mat, tmp(), True, UV)
def basis(o, x, z):
    """原点 o，局部 +X 朝 x，+Z 尽量朝 z"""
    x = Vector(x).normalized(); y = Vector(z).cross(x).normalized(); z = x.cross(y); return Matrix(((x.x, y.x, z.x, o[0]), (x.y, y.y, z.y, o[1]), (x.z, y.z, z.z, o[2]), (0, 0, 0, 1)))
def round_n(ob, NR):
    """给网格挂上现成的圆滑法线（细管只有六棱，也能看成圆的）"""
    at = ob.data.attributes.new('nrm', 'FLOAT_VECTOR', 'POINT'); at.data.foreach_set('vector', np.asarray(NR, 'f').ravel()); ob['sm'] = 1; return ob
