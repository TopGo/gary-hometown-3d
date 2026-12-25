"""搭在 B 座椅背上的深灰连帽衫：网格是先算好的（work/hero_simhood.py → tex/hero/hoodie.npz），这里加细、加厚、装拉链和抽绳。坐标 = 椅子局部，直接跟椅子用同一个位置和转角。"""
from cafe.hero_kit import *
def M_hood(): return pbr.own('hero_hoodie', T_ + 'hoodie', 1., sheen=.06, spec=.2) if has('hoodie') else pbr.solid('hero_hoodie0', (.038, .035, .035), .95, 'weave', .06, nor=1.)
def fair(P, FL, FC, it=2, k=.45):
    """抹掉格子大小的碎皱，大褶子留着"""
    st = np.concatenate([[0], np.cumsum(FC)[:-1]]); E = []
    for a, n in zip(st, FC): f = FL[a:a + n]; E += [(f[i], f[(i + 1) % n]) for i in range(n)]
    E = np.sort(np.array(E), 1); E, c = np.unique(E, axis=0, return_counts=True); bd = np.zeros(len(P), bool); bd[E[c == 1].ravel()] = True; cnt = np.bincount(E.ravel(), minlength=len(P))
    for i in range(it):
        for w in (k, -k * .92): S = np.zeros_like(P); np.add.at(S, E[:, 0], P[E[:, 1]]); np.add.at(S, E[:, 1], P[E[:, 0]]); D = S / cnt[:, None] - P; D[bd] *= .4; P = P + D * w
    return P
def hoodie(c=None, name='hoodie'):
    def make():
        d = np.load(f'{ROOT}/scene/{T_}{name}.npz'); P = d['V'].astype('f8'); FL, FC = d['FL'], d['FC']; st = np.concatenate([[0], np.cumsum(FC)[:-1]]); F = [tuple(int(q) for q in FL[a:a + n]) for a, n in zip(st, FC)]; UV = d['UV'].astype('f8') / 1.5; k = Kit(); m = M_hood(); o = mesh_obj('hd', P, F, m, tmp(), True, UV); me = o.data; N = np.array([v.normal for v in me.vertices]); up = P[:, 1].mean()
        s = o.modifiers.new('sub', 'SUBSURF'); s.levels = s.render_levels = 1; s.uv_smooth = 'NONE'; w = o.modifiers.new('sol', 'SOLIDIFY'); w.thickness = .0028; w.offset = 0; w.use_rim_only = True; o['keep'] = 1; k.add(o)
        metal = pbr.solid('hero_zip', (.10, .10, .105), .34, 'metal', .05, metal=1., nor=.6); tape = PL('hero_tape', (.012, .012, .013), .8, .05)
        for ids, sg in ((d['zipR'], 1), (d['zipL'], -1)):      # 拉链：布带 + 一颗颗牙
            L = P[ids]; col = P[d['colR' if sg > 0 else 'colL']]; out = L - col; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9; Q = L + out * .0035; k.add(tube('zp_t', Q, .0022, tape, tmp(), res=5, sub=2, smooth=True)); seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); T = np.arange(.01, seg[-1] - .06, .0036); tk = bx('zp_k', (.0042, .0019, .0026), (0, 0, 0), mat=metal, bev=.0004, seg=1); Ms = []
            for t in T: p = np.array([np.interp(t, seg, Q[:, a]) for a in range(3)]); p2 = np.array([np.interp(t + .003, seg, Q[:, a]) for a in range(3)]); o_ = np.array([np.interp(t, seg, out[:, a]) for a in range(3)]); Ms.append(basis(p + o_ * .0022, o_, np.cross(p2 - p, o_)))
            k.add(tk, *Ms)
        # 拉头：停在右襟底下
        L = P[d['zipR']]; p = L[3]; dn = Vector(L[2] - L[4]).normalized(); q = basis(p + N[d['zipR'][3]] * .002, dn, N[d['zipR'][3]]); k.add(bx('zp_s', (.011, .0085, .0045), (0, 0, .001), mat=metal, bev=.0012), q); k.add(slab('zp_p', rr(.026, .0062, .0028, 5, .018, 0), .0035, .0048, metal, .0004), q)
        return k
    return inst('hero_' + name, make, c, I4)
def cords(c=None, name='hoodie'):
    """两根抽绳：从帽口下面的气眼出来，贴着前襟垂下去，末端打了个结"""
    def make():
        d = np.load(f'{ROOT}/scene/{T_}{name}.npz'); P = d['V'].astype('f8'); k = Kit(); m = pbr.solid('hero_cord', (.030, .028, .028), .85, 'knit', .012, nor=1.2); st = pbr.solid('hero_eye', (.35, .35, .35), .3, 'metal', .05, metal=1.)
        for a, b, n, sg in (('colR', 'zipR', 17, 1), ('colL', 'zipL', 13, -1)):
            A = P[d[a]][::-1]; B = P[d[b]][::-1]; ctr = A * .8 + B * .2; T = np.gradient(ctr, axis=0); W = np.gradient(A - B, axis=0) * 0 + (A - B); N = np.cross(T, W); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; f = np.sign((N @ np.array((0, 1., .2))).mean()) or 1; Q = ctr[1:n] + N[1:n] * f * .0058; Q[:, 0] += .004 * np.sin(np.arange(len(Q)) * .6 + sg); k.add(tube('cd', Q, .0023, m, tmp(), res=8, sub=4)); e = Q[-1]; dv = Vector(Q[-1] - Q[-2]).normalized(); o = lathe('cd_k', [(0, -.007), (.0036, -.0055), (.0048, -.001), (.0042, .004), (.0022, .007), (0, .0072)], 12, m, tmp()); k.add(o, Matrix.Translation(Vector(e)) @ dv.to_track_quat('Z', 'Y').to_matrix().to_4x4()); k.add(tube('cd_e', [e, e + np.array(dv) * .016 + np.array((0, .001, 0))], .0020, m, tmp(), res=8, smooth=False)); k.add(lathe('cd_y', [(.0030, 0), (.0052, .0004), (.0056, .0012), (.0046, .0020), (.0030, .0014)], 20, st, tmp()), basis(Q[0] - N[1] * f * .003, T[1] / np.linalg.norm(T[1]), N[1] * f))
        return k
    return inst('hero_cords_' + name, make, c, I4)
def dress(ch, hd):
    """椅背被衣服盖住的地方朝靠背芯子里缩一点（只改这一把的网格），布就不会被包边戳穿"""
    from mathutils.bvhtree import BVHTree
    from cafe import seats_chair as SC
    o = ch.children[0]; me = o.data.copy(); me.name = 'hero_chair_dressed'; h = hd.children[0].data; T = BVHTree.FromPolygons([v.co.copy() for v in h.vertices], [tuple(p.vertices) for p in h.polygons]); n = len(me.vertices); k = np.zeros(n); D = [None] * n
    for i, v in enumerate(me.vertices):
        x, y, z = v.co; yc = SC.Y0 - math.tan(SC.TILT) * (z - SC.Z0)
        if z < .44 or abs(x) > .272 or abs(y - yc) > .13: continue
        d = Vector((x - math.copysign(max(0, abs(x) - .10), x), y - yc, max(0, z - .93))); d = d if d.length > 1e-5 else Vector((0, 1, 0)); d.normalize(); D[i] = d; k[i] = T.ray_cast(v.co - d * .022, d, .06)[0] is not None
    e = np.array([tuple(q.vertices) for q in me.edges]); c = np.maximum(1, np.bincount(e.ravel(), minlength=n))
    for _ in range(2): s = np.zeros(n); np.add.at(s, e[:, 0], k[e[:, 1]]); np.add.at(s, e[:, 1], k[e[:, 0]]); k = k * .5 + .5 * s / c
    for i, v in enumerate(me.vertices):
        if D[i] is not None: v.co = v.co - D[i] * (.015 * min(1., k[i] * 1.3))
    me.update(); o.data = me; print('NOTE dressed', int((k > .5).sum()), '/', n); return ch
