"""seats 自己的建模小工具：软包垫子、放样。零件拼合用 props.kit 的 Kit / fuse / inst（同一件东西第二次起共享网格）。"""
import sys
from props.kit import *
from cafe import seats_layout as SL
T_ = 'cafe/tex/seats/'
def has(n): return os.path.exists(f'{ROOT}/scene/{T_}{n}_base.jpg') or os.path.exists(f'{ROOT}/scene/{T_}{n}_base.png')
def dense(cuts, n, w=.012):
    """-1…1 的分格，在 cuts 附近加密（缝要够细才像缝）"""
    P = set(np.round(np.linspace(-1, 1, n), 4))
    for c in cuts: P |= {round(c + d * w, 4) for d in (-1.6, -.7, 0, .7, 1.6)}
    P = sorted(p for p in P if -1 <= p <= 1); out = [P[0]]
    for p in P[1:]:
        if p - out[-1] > w * .45 or p in (1,): out.append(p)
    return np.array(out)
def edgy(cuts, n, w, r):
    """缝附近加密，两头圆角范围 r 里也加密：外轮廓不出折线"""
    P = {round(float(v), 4) for v in np.linspace(-1 + r, 1 - r, n)} | {round(s * (1 - r * (1 - t)), 4) for s in (-1, 1) for t in (0, .22, .42, .60, .75, .88, 1.)} | {round(c + d * w, 4) for c in cuts for d in (-1.6, -.7, 0, .7, 1.6)}; P = sorted(p for p in P if -1 <= p <= 1); K = [c + d * w for c in cuts for d in (-1.6, -.7, 0, .7, 1.6)]; out = [P[0]]
    for p in P[1:-1]:
        if p - out[-1] > .014 and (1 - p) > .014: out.append(p)
    return np.array(out + [1.])
def thin(P, tol=.0005):
    """样条细分后按误差抽稀：弯的地方留点，直的地方一段到底"""
    P = np.asarray(P, 'f8'); keep_ = np.zeros(len(P), bool); keep_[[0, -1]] = True; st = [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; L = np.linalg.norm(d) + 1e-9; q = P[a + 1:b] - P[a]; e = np.linalg.norm(q - np.outer(q @ d / L, d / L), axis=1); i = int(e.argmax())
        if e[i] > tol: keep_[a + 1 + i] = True; st += [(a, a + 1 + i), (a + 1 + i, b)]
    return P[keep_]
def ring(a, b, w, h, r, k=3.):
    """方格 (a,b) → 圆角矩形：外圈是圆角，越往里越接近直格"""
    m = np.maximum(np.abs(a), np.abs(b)); R_ = r * m ** k + 1e-9; hw, hh = m * w / 2, m * h / 2; x, y = a * w / 2, b * h / 2; sx, sy = np.sign(x) + (x == 0), np.sign(y) + (y == 0); ax, ay = np.abs(x), np.abs(y); vx = np.abs(a) >= np.abs(b); d = np.where(vx, hh - ay, hw - ax); c = d < R_; t = np.where(c, d / R_, 1); th = math.pi / 4 * (1 - t); cx = np.where(vx, hw - R_ + R_ * np.cos(th), hw - R_ + R_ * np.sin(th)); cy = np.where(vx, hh - R_ + R_ * np.sin(th), hh - R_ + R_ * np.cos(th)); return np.where(c, sx * cx, x), np.where(c, sy * cy, y)
def cushion(name, w, h, t, r, A, B, front, back, warp, mat, uvf, uvb, uvs, seg=5, bulge=.006, welt=None, wr=.0034):
    """软包垫子（闭合网格）：front(x,y)/back(x,y) 是高出边线的量；warp((N,3) 局部坐标)→(N,3) 世界坐标；uvf(x,y)、uvb(x,y) 面料平面坐标→uv；uvs(s,q) 侧边条 s 米 q -1…1→uv。welt 传材质就在两圈边线上滚包边。"""
    na, nb = len(A), len(B); a, b = np.meshgrid(A, B); x, y = ring(a, b, w, h, r); X0, Y0 = x.ravel(), y.ravel(); n = na * nb; F0 = np.stack([X0, Y0, t / 2 + front(X0, Y0)], 1); B0 = np.stack([X0, Y0, -t / 2 - back(X0, Y0)], 1)
    idx = lambda j, i: j * na + i; loop = [idx(0, i) for i in range(na)] + [idx(j, na - 1) for j in range(1, nb)] + [idx(nb - 1, i) for i in range(na - 2, -1, -1)] + [idx(j, 0) for j in range(nb - 2, 0, -1)]; m = len(loop); P = np.stack([X0[loop], Y0[loop]], 1); tn = np.roll(P, -1, 0) - np.roll(P, 1, 0); nn = np.stack([tn[:, 1], -tn[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))])
    V = [F0, B0]; rows = [np.array(loop)]
    for k in range(1, seg): q = 1 - 2 * k / seg; V.append(np.concatenate([P + nn * bulge * (1 - q * q), np.full((m, 1), q * t / 2)], 1)); rows.append(2 * n + (k - 1) * m + np.arange(m))
    rows.append(n + np.array(loop)); V = warp(np.concatenate(V)); F = []; U = []; uf = np.stack(uvf(X0, Y0), 1); ub = np.stack(uvb(X0, Y0), 1)
    for j in range(nb - 1):
        for i in range(na - 1): q = [idx(j, i), idx(j, i + 1), idx(j + 1, i + 1), idx(j + 1, i)]; F.append(q); U += [uf[k] for k in q]; F.append([n + k for k in q[::-1]]); U += [ub[k] for k in q[::-1]]
    for k in range(seg):
        for i in range(m):
            i2 = (i + 1) % m; F.append([rows[k][i], rows[k + 1][i], rows[k + 1][i2], rows[k][i2]]); s0, s1 = L[i], L[i + 1]; q0, q1 = 1 - 2 * k / seg, 1 - 2 * (k + 1) / seg; r0 = int((s0 + s1) / 2 / SL.BAND[2]); U += [uvs(s0, q0, r0), uvs(s0, q1, r0), uvs(s1, q1, r0), uvs(s1, q0, r0)]
    o = [mesh_obj(name, V, F, mat, tmp(), True, U)]
    if welt: st = 1; o += [tube(name + '_welt', thin(np.vstack([V[rw], V[rw[:1]]]), .0007)[:-1], wr, welt, tmp(), res=5, cyclic=True, smooth=False) for rw in (rows[0], rows[-1])]
    return o
def loft(name, path, wh, mat, n=16, e=3.2, up=(0, 0, 1)):
    """沿 path 放样超椭圆截面；wh 是每点 (宽,高)，或一个 (宽,高)"""
    P = np.array(path, 'f8'); wh = [wh] * len(P) if not hasattr(wh[0], '__len__') else wh; T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = np.array(up, 'f8'); V = []; m = len(P)
    for i in range(m):
        s = np.cross(T[i], up); s /= np.linalg.norm(s); h = np.cross(s, T[i])
        for k in range(n): a = 2 * PI * k / n; ca, sa = math.cos(a), math.sin(a); V.append(P[i] + s * wh[i][0] / 2 * math.copysign(abs(ca) ** (2 / e), ca) + h * wh[i][1] / 2 * math.copysign(abs(sa) ** (2 / e), sa))
    return mesh_obj(name, V, [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(m - 1) for k in range(n)] + [tuple(range(n - 1, -1, -1)), tuple((m - 1) * n + k for k in range(n))], mat, tmp(), True)
def spline(P, sub=5):
    P = np.array(P, 'f8'); n = len(P); g = lambda k: P[min(max(k, 0), n - 1)]; Q = [.5 * (2 * g(i) + (g(i + 1) - g(i - 1)) * t + (2 * g(i - 1) - 5 * g(i) + 4 * g(i + 1) - g(i + 2)) * t * t + (3 * g(i) - g(i - 1) - 3 * g(i + 1) + g(i + 2)) * t ** 3) for i in range(n - 1) for t in np.linspace(0, 1, sub, endpoint=False)]; return np.array(Q + [P[-1]])
def reskin(e, f):
    """同一份网格换一身材质：材质挂在物体上（虚幻里就是实例的材质覆盖），网格照样共享。f(旧材质)→新材质或 None"""
    for o in e.children:
        if o.type != 'MESH': continue
        for i, m in enumerate(o.data.materials):
            q = f(m) if m else None
            if q: o.material_slots[i].link = 'OBJECT'; o.material_slots[i].material = q
    return e
