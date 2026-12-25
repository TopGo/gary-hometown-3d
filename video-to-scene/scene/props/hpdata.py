"""耳机的公用数（建模和画贴图都要，不依赖 Blender）"""
import numpy as np, math
PI = math.pi
_r = np.random.default_rng(3); PLEAT = []; _a = .02
while _a < 1.: PLEAT.append((_a, float(_r.uniform(.05, .10)), float(_r.uniform(.25, 1.)), float(_r.uniform(.6, 1.)), float(_r.normal(0, .004)))); _a += float(_r.uniform(.012, .034))      # (绕圈位置 0-1, 宽(弧度), 深, 长, 斜)
RO, RI, Z0, Z1 = .0458, .0220, -.0088, -.0312
def pad_prof(nv):
    """耳垫截面，从背面外沿绕外侧到罩面再到内孔：[(cos, sin, 半径, z)]"""
    cr, w, h, zc = (RO + RI) / 2, (RO - RI) / 2, (Z0 - Z1) / 2, (Z0 + Z1) / 2; o = []
    for t in np.linspace(0, 1, nv): s = PI / 2 * 1.02 - t * PI * 1.62; c, n = math.cos(s), math.sin(s); o.append((c, n, cr + w * math.copysign(abs(c) ** .74, c), zc + h * math.copysign(abs(n) ** .74, n)))
    return o
def v_of(sn_side):
    """外侧某个 sin 值在贴图上的 v（按弧长）"""
    P = np.array(pad_prof(400)); d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(P[:, 2]), np.diff(P[:, 3])))]); d /= d[-1]; k = next(i for i in range(400) if P[i, 0] > 0 and P[i, 1] <= sn_side); return float(d[k])
SEAM = .42      # 缝线在外侧的位置（sin）
