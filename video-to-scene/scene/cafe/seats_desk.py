"""网吧长桌：desk(L, D, v) 一节。局部坐标：X 沿着一排、+Y 朝人、原点在靠墙那边的地上正中。桌面 z .722–.750，前沿圆边在 y=D。"""
from cafe.seats_kit import *
TW, TD, TE = 2.0, .78, .06      # 贴图盖 2.0 × (.78 桌面 + .06 前沿)
def wood(v):
    n = 'desk_' + 'ab'[v % 2]
    return pbr.own('CF_' + n, T_ + n, 1.) if has(n) else pbr.pbr('CF_dw', 'bamboo_veneer', .9, (.62, .50, .40), rough=.8)
def M_side(): return pbr.own('CF_dside', T_ + 'desk_s', 1.1) if has('desk_s') else pbr.pbr('CF_dside', 'bamboo_veneer', .9, (.40, .30, .24), rough=.9)
def panel(name, size, loc, bev=.0012, z0=0.):
    """立板：贴图下边对准地面（z0 是板下沿离地多高），左右居中"""
    o = bx(name, size, loc, mat=M_side(), bev=bev, seg=1); return ubox(o, off=(.5, (size[2] / 2 + z0) / 1.1))
def _desk(L, D, v, panels):
    k = Kit(); m = wood(v); own_ = has('desk_' + 'ab'[v % 2]); zt, zb = .750, .722; r = .011; P = [(.0, zb), (.0, zt)] + [(D * t, zt) for t in (.25, .5, .75)] + [(D - r + r * math.sin(a), zt - r + r * math.cos(a)) for a in np.linspace(0, PI / 2, 5)] + [(D, zb + .006), (D - .005, zb), (.0, zb)]; P = np.array(P); S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) - (zt - zb); nx = 12; V = []; F = []; U = []; np_ = len(P)
    for i in range(nx + 1):
        x = (i / nx - .5) * L
        for y, z in P: V.append((x, y, z - .0025 * (1 - (2 * i / nx - 1) ** 2) * (y / D)))
    vv = lambda j: (S[j] + TD - D) / (TD + TE)
    for i in range(nx):
        for j in range(np_ - 1):
            F.append((i * np_ + j, (i + 1) * np_ + j, (i + 1) * np_ + j + 1, i * np_ + j + 1)); U += [(q / nx * L / TW, min(.999, max(.001, vv(t)))) if own_ else (q / nx * L, S[t]) for q, t in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
    n0 = nx * np_; F += [tuple(range(np_ - 1)), tuple(n0 + t for t in range(np_ - 2, -1, -1))]; U += [(.004, min(.999, max(.001, vv(t)))) for t in range(np_ - 1)] + [(.996 * L / TW, min(.999, max(.001, vv(t)))) for t in range(np_ - 2, -1, -1)]; k.add(mesh_obj('dk_top', V, F, m, tmp(), True, U)); s = M_side()
    for x in panels: k.add(panel('dk_pn', (.018, D - .10, .722), (x, (D - .10) / 2 + .01, .361)))
    k.add(panel('dk_bk', (L - .02, .012, .46), (0, .018, .492), 0, .26)); k.add(bx('dk_rl', (L - .02, .018, .060), (0, D - .16, .691), mat=s, bev=.001, seg=1)); return k
def desk(L, D, v=0, panels=None, c=None):
    panels = tuple(panels) if panels is not None else (-L / 2 + .01, L / 2 - .01); return inst('cafedesk_%d_%d_%d_%d' % (L * 1000, D * 1000, v, hash(panels) % 9973), lambda: _desk(L, D, v, panels), c or coll('seats'), I4)
