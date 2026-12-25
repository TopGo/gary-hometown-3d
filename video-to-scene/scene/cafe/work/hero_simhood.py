"""深灰连帽衫搭在 B 座的椅背上：椅子像穿着它（肩在椅背顶、帽子垂在后面、袖子挂两边、前襟敞开）。
./v2s run scene/cafe/work/hero_simhood.py -- 帧数 输出名 → tex/hero/<输出名>.npz。坐标 = 椅子局部（+Y 朝前、原点地面）。"""
import sys, os, math, builtins; R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[3])
def print(*a, **k): os.makedirs(R + '/out', exist_ok=True); f = open(R + '/out/hoodie.log', 'a'); builtins.print(*a, file=f); f.close()

sys.path.insert(0, R + '/scene')
import bpy; import numpy as np; from mathutils import noise, Vector
argv = [a for a in sys.argv[sys.argv.index('--') + 1:] if a != '--'] if '--' in sys.argv else []; FR = int(argv[0]) if argv else 110; OUT = argv[1] if len(argv) > 1 else 'hoodie'
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
from lib.core import *; from cafe import seats_chair as CH
k = CH._make(0); bpy.context.view_layer.update(); keep = ('ch_back', 'ch_arm', 'ch_apad', 'ch_seat', 'ch_j'); dg = bpy.context.evaluated_depsgraph_get(); cols = []
for o, m in list(k.L):
    if o.name.startswith(keep): me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); me.transform(m @ o.matrix_basis); q = bpy.data.objects.new('COL_' + o.name, me); bpy.context.scene.collection.objects.link(q); cols.append(q)
for o in [o for o in bpy.data.objects if not o.name.startswith('COL_')]: bpy.data.objects.remove(o)
def solid_union(name, keys, vox=.0115, grow=.003):
    """碰撞用的替身：几块零件并成一个没有夹层的实心壳（原零件互相穿插，布会从夹层漏进去）"""
    sel = [q for q in cols if q.name[4:].startswith(keys)]; bm = bmesh.new(); [bm.from_mesh(q.data) for q in sel]; me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('PX_' + name, me); bpy.context.scene.collection.objects.link(o); r = o.modifiers.new('r', 'REMESH'); r.mode = 'VOXEL'; r.voxel_size = vox; d = o.modifiers.new('d', 'DISPLACE'); d.strength = grow; d.mid_level = 0.; bpy.context.view_layer.update(); g = bpy.context.evaluated_depsgraph_get(); m2 = bpy.data.meshes.new_from_object(o.evaluated_get(g)); o.modifiers.clear(); o.data = m2; return o
PX = [solid_union('back', ('ch_back', 'ch_j')), solid_union('arms', ('ch_arm', 'ch_apad')), solid_union('seat', ('ch_seat',))]
for q in cols: bpy.data.objects.remove(q)
cols = PX
for q in cols: q.modifiers.new('c', 'COLLISION'); q.collision.thickness_outer = .005; q.collision.thickness_inner = .20; q.collision.cloth_friction = 18; q.collision.damping = .4; print('COL', q.name, len(q.data.polygons))
# ---- 版型（米）：x 左右，y 前后（+前），z 上下，下摆 z=0
LEN, UA, WD, SH, NK, DP = .665, .425, .290, .252, .088, .130; RB, RA, NS, NN = 27, 15, 13, 6; NF = NS + NN      # 半边列数：领口 NN + 肩 NS
def xc(i):      # 半边第 i 列（0 中线 … NF 侧边）在胸围处占宽的比例
    return NK * i / NN if i <= NN else NK + (1 - NK / 1.) * 0 + (i - NN) / NS
def X_at(i, z, w): return NK * i / NN if i <= NN else NK + (w - NK) * (i - NN) / NS
def width(j): return (WD - .022 * max(0, 1 - j / 4)) if j <= RB else WD - (WD - SH) * ((j - RB) / RA) ** .7
def top(ax, front):
    if ax <= NK: return LEN - ((.080 if front else .018) * math.sqrt(max(0, 1 - (ax / NK) ** 2)))
    return LEN - .048 * (ax - NK) / (SH - NK)
def zrow(j, tp): return UA * j / RB if j <= RB else UA + (tp - UA) * (j - RB) / RA
V, I0, F, UVF, idx = [], [], [], [], {}
def vert(key, rest, init=None):
    if key not in idx: idx[key] = len(V); V.append(tuple(rest)); I0.append(tuple(init if init is not None else rest))
    return idx[key]
def quad(a, b, c, d, ua, ub, uc, ud): F.append((a, b, c, d)); UVF.append((ua, ub, uc, ud))
def body(front, sgs):
    G = {}; U = {}
    for sg in sgs:
        for j in range(RB + RA + 1):
            w = width(j); r = max(0, (j - RB) / RA)
            for i in range(NF + 1):
                ax = X_at(i, 0, w); tp = top(X_at(i, 0, SH) if j > RB else ax, front) if j > RB else LEN; z = zrow(j, tp); e = .070 * math.sin(math.pi * min(1, r)) ** .8 if j > RB else 0.; D = DP * (1 if j <= RB else math.sqrt(max(0, 1 - r ** 3.5))) * (.92 + .08 * min(1, j / 8)); y = e + max(0, D - e) * math.sqrt(max(0, 1 - (ax / w) ** 5)) if D > e else e * (1 - r ** 6) + 0 * D
                if j == RB + RA: y = (.030 if front else -.045) * (1 if i <= NN else max(0, 1 - (i - NN) / 5)) if i < NN else 0.
                x = sg * ax; yy = y if front else -y
                if j == RB + RA and i < NN: yy = (.085 * math.sqrt(max(0, 1 - (ax / NK) ** 2)) if front else -.055 * math.sqrt(max(0, 1 - (ax / NK) ** 2)))
                side = i == NF and j <= RB; tops = j == RB + RA and i >= NN
                key = ('s', sg, j) if side else ('t', sg, i) if tops else ('f' if front else 'b', sg if (i or front) else 0, j, i)
                x_i = x + (sg * .045 * (1 - i / NF) * min(1, (RB + RA - j) / 8) if front else 0.); G[sg, j, i] = vert(key, (x, yy, z), (x_i, yy, z)); U[sg, j, i] = (sg * ax, z)
        for j in range(RB + RA):
            for i in range(NF):
                a, b, c, d = (sg, j, i), (sg, j, i + 1), (sg, j + 1, i + 1), (sg, j + 1, i); q = [a, b, c, d] if (sg > 0) != front else [d, c, b, a]; uo = (.29, 0) if not front else ((.60, 0) if sg < 0 else (.90, 0)); uf = lambda t: (uo[0] + (U[t][0] if not front else (abs(U[t][0]) if sg > 0 else .285 - abs(U[t][0]))), uo[1] + U[t][1] + .005); quad(*[G[t] for t in q], *[uf(t) for t in q])
    return G
GB = body(False, (1, -1)); GF = body(True, (1, -1))
# ---- 袖子
SL, NC = .560, 38; SV = {}
for sg in (1, -1):
    ring0 = [GF[sg, RB + r, NF] for r in range(RA + 1)] + [GB[sg, RB + r, NF] for r in range(RA - 1, 0, -1)]; n = len(ring0); P0 = np.array([V[q] for q in ring0]); C0 = P0.mean(0); d = np.array((sg * math.sin(math.radians(20)), -.34 if sg < 0 else -.30, -math.cos(math.radians(20)))); d /= np.linalg.norm(d); e2 = np.array((0, 1., 0)) - d * d[1]; e2 /= np.linalg.norm(e2); e1 = np.cross(e2, d) * sg; e1 = e1 if e1[2] > 0 or e1[0] * sg > 0 else -e1
    ang = [-math.pi / 2 + math.pi * r / RA for r in range(RA + 1)] + [math.pi / 2 + math.pi * r / RA for r in range(1, RA)]; prev = ring0; SV[sg, 0] = ring0; per = np.linalg.norm(np.roll(P0, -1, 0) - P0, axis=1); cu = np.concatenate([[0], np.cumsum(per)])
    for kk in range(1, NC + 1):
        t = kk / NC; R_ = (.092 * (1 - t) + .062 * t) if kk < NC - 5 else (.0445 if kk > NC - 5 else .054); C_ = C0 + d * SL * t + np.array((0, 0, 0)); cur = []; bl = min(1, t / .14); bl = bl * bl * (3 - 2 * bl)
        for a in range(n): p = C_ + (e1 * math.sin(ang[a]) + e2 * math.cos(ang[a])) * R_; q0 = P0[a] + d * SL * t; cur.append(vert(('sl', sg, kk, a), q0 * (1 - bl) + p * bl))
        for a in range(n):
            b = (a + 1) % n; f = [prev[a], prev[b], cur[b], cur[a]]; ox = 0 if sg > 0 else .59; u = lambda kk_, a_: (ox + SL * kk_ / NC + .004, .705 + .42 * a_ / n); uu = [u(kk - 1, a), u(kk - 1, a + 1), u(kk, a + 1), u(kk, a)]
            if sg > 0: f, uu = f[::-1], uu[::-1]
            quad(*f, *uu)
        prev = cur; SV[sg, kk] = cur
# ---- 帽子：先按戴着的样子量尺寸（rest），再翻到椅背后面（init）
HN = [GF[1, RB + RA, i] for i in range(0, NN + 1)] + [GB[1, RB + RA, i] for i in range(NN - 1, -1, -1)] + [GB[-1, RB + RA, i] for i in range(1, NN + 1)] + [GF[-1, RB + RA, i] for i in range(NN - 1, -1, -1)]; M = len(HN); mid = (M - 1) / 2; HH, NB = .345, 23; prev = HN; HV = {0: HN}
for b in range(1, NB + 1):
    t = b / NB; cur = []
    for a in range(M):
        s = abs(a - mid) / mid; sg = 1 if a < mid else -1; p0 = np.array(V[HN[a]]); y1 = -.105 - .035 * math.sin(math.pi * t * .8) + .245 * s ** .95 * (1 - .10 * t); x1 = sg * .098 * (1 - (1 - min(1, s * 1.6)) ** 3) * (1 - t ** 4) * (1 + .15 * math.sin(math.pi * t)); z1 = LEN - .012 + HH * t * (1 - .06 * s) - .040 * t ** 6 * (1 - s) ** 2; w = min(1, t / .30); w = w * w * (3 - 2 * w); rest = p0 * (1 - w) + np.array((x1, y1, z1)) * w + np.array((0, 0, HH * t * .3 * (1 - w)))
        th = math.radians(172) * min(1, t / .34) * (1 - .14 * s); pv = np.array((0, -.075, LEN)); r = rest - pv; q = np.array((r[0] * (1 + .25 * t), r[1] * math.cos(th) - r[2] * math.sin(th), r[1] * math.sin(th) + r[2] * math.cos(th))) + pv; q[1] -= .010 * min(1, t * 4)
        key = ('h', b, a) if b < NB else ('h', b, min(a, M - 1 - a)); cur.append(vert(key, rest, q))
    for a in range(M - 1):
        f = [prev[a], prev[a + 1], cur[a + 1], cur[a]]
        if len(set(f)) < 3: continue
        hf = a >= mid; u = lambda b_, a_: (1.205 + .285 * abs(a_ - mid) / mid, .003 + (.345 if hf else 0) + .335 * b_ / NB); quad(*f, u(b - 1, a), u(b - 1, a + 1), u(b, a + 1), u(b, a))
    prev = cur; HV[b] = cur
F = [tuple(dict.fromkeys(f)) if len(set(f)) < 4 else f for f in F]; V = np.array(V, 'f8'); I0 = np.array(I0, 'f8'); s_, c_ = math.sin(CH.TILT), math.cos(CH.TILT); Ub, Nb = np.array((0, -s_, c_)), np.array((0, c_, s_)); TOP = np.array((0, CH.Y0 - .2925 * s_, CH.Z0 + .2925 * c_)) + Ub * .335 + Nb * .004      # 先悬在椅背上方，松手落下去套住
def world(P, tw=math.radians(3.0), dx=.012): x = P[:, 0] * math.cos(tw) + (P[:, 2] - LEN) * math.sin(tw) + dx; z = -P[:, 0] * math.sin(tw) + (P[:, 2] - LEN) * math.cos(tw); return TOP + np.outer(x, (1, 0, 0)) + np.outer(P[:, 1], Nb) + np.outer(z, Ub)
bodyv = np.array([k[0] in 'fbst' for k in sorted(idx, key=idx.get)]); zz = I0[:, 2]; sq = np.clip((.40 - zz) / .10, 0, 1); sq = sq * sq * (3 - 2 * sq)
I0[bodyv, 0] *= (1 + .10 * np.clip((.10 - zz) / .1, 0, 1))[bodyv]; bk = bodyv & (I0[:, 1] < 0); I0[bk, 1] *= 1.22; fr = bodyv & (I0[:, 1] > 0); I0[fr, 1] *= 1.06      # 从高处整件落下来，下摆自己绕开扶手
W0 = world(I0); print('HOOD', len(V), len(F), W0.min(0).round(3), W0.max(0).round(3), flush=True)
me = bpy.data.meshes.new('cloth'); me.from_pydata([tuple(v) for v in V], [], F); me.update(); ob = bpy.data.objects.new('cloth', me); bpy.context.scene.collection.objects.link(ob); k0 = ob.shape_key_add(name='rest'); k1 = ob.shape_key_add(name='init'); k1.data.foreach_set('co', W0.astype('f').ravel()); k1.value = 1.; k2 = ob.shape_key_add(name='low'); k2.data.foreach_set('co', (W0 - Ub * (.335 - .024)).astype('f').ravel()); k2.value = 0.
for kk_, a_, b_ in ((k1, 1., 0.), (k2, 0., 1.)):      # 肩线用钉子带着落到椅背顶上，之后一直轻轻拎着，免得滑下去
    kk_.value = a_; kk_.keyframe_insert('value', frame=1); kk_.value = b_; kk_.keyframe_insert('value', frame=16)
pin = ob.vertex_groups.new(name='pin')
for key, i in idx.items():
    if (key[0] == 't' and key[2] <= NN + 7) or (key[0] == 'b' and key[1] == RB + RA and abs(key[3]) <= NN): pin.add([i], .85, 'REPLACE')
cl = ob.modifiers.new('cloth', 'CLOTH'); s = cl.settings; s.quality = 7; s.mass = .42; s.air_damping = 1.2; s.tension_stiffness = s.compression_stiffness = 18; s.shear_stiffness = 5; s.bending_stiffness = .7; s.tension_damping = s.compression_damping = 14; s.shear_damping = 8; s.bending_damping = 1.; s.vertex_group_mass = 'pin'; s.pin_stiffness = 1.; s.rest_shape_key = k0
q = cl.collision_settings; q.collision_quality = 4; q.distance_min = .005; q.use_self_collision = True; q.self_distance_min = .0050; q.self_friction = 8; sc = bpy.context.scene; sc.frame_end = FR; cl.point_cache.frame_end = FR
def save(tag=''):
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); P = np.array([v.co for v in e.data.vertices]); E = {}; nl = sum(len(f) for f in F); fl = np.array([x for f in F for x in f], 'i4'); fc = np.array([len(f) for f in F], 'i4'); uv = np.array([p for f, u in zip(F, UVF) for p in u[:len(f)]], 'f4')
    np.savez_compressed(f'{R}/scene/cafe/tex/hero/{OUT}{tag}.npz', V=P.astype('f4'), FL=fl, FC=fc, UV=uv, zipR=np.array([GF[1, j, 0] for j in range(RB + RA + 1)]), zipL=np.array([GF[-1, j, 0] for j in range(RB + RA + 1)]), colR=np.array([GF[1, j, 2] for j in range(RB + RA + 1)]), colL=np.array([GF[-1, j, 2] for j in range(RB + RA + 1)]), hoodR=np.array([HV[b][0] for b in range(NB + 1)]), hoodL=np.array([HV[b][M - 1] for b in range(NB + 1)])); print('f', sc.frame_current, P.min(0).round(3), P.max(0).round(3), flush=True)
from mathutils.bvhtree import BVHTree
K_ = sorted(idx, key=idx.get)
def check():
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); P = [v.co.copy() for v in e.data.vertices]
    for q in cols:
        T = BVHTree.FromPolygons([v.co.copy() for v in q.data.vertices], [tuple(p.vertices) for p in q.data.polygons]); n = []
        for i, p in enumerate(P):
            co, no, _, ds = T.find_nearest(p, .05)
            if co is not None and (p - co).dot(no) < -.0005: n.append(i)
        if n: A = np.array([P[i] for i in n]); print('IN', q.name, len(n), A.min(0).round(3), A.max(0).round(3), [K_[i] for i in n[:3]], flush=True)
import time; t0 = time.time()
for f in range(1, FR + 1):
    sc.frame_set(f)
    if f == 1: check()
    if f in (1, 5) or f % 20 == 0: print('t %.0f' % (time.time() - t0), end=' '); save()
save()
check()
def fair_push(P):
    E_ = np.array([(a, b) for f in F for a, b in zip(f, f[1:] + f[:1])]); E_ = np.unique(np.sort(E_, 1), axis=0); cnt = np.bincount(E_.ravel(), minlength=len(P)); T = [BVHTree.FromPolygons([v.co.copy() for v in q.data.vertices], [tuple(p.vertices) for p in q.data.polygons]) for q in cols]
    for it in range(6):
        for w in ((.45, -.42) if it < 5 else ()): S = np.zeros_like(P); np.add.at(S, E_[:, 0], P[E_[:, 1]]); np.add.at(S, E_[:, 1], P[E_[:, 0]]); P = P + (S / cnt[:, None] - P) * w * (1. if it < 2 else .6)
        for t in T:
            for i in range(len(P)):
                co, no, _, ds = t.find_nearest(Vector(P[i]), .09)
                if co is None: continue
                d = Vector(P[i]) - co; sd = ds if d.dot(no) >= 0 else -ds
                if sd < .003: P[i] = np.array(co + no * .003)
    return P
d_ = dict(np.load(f'{R}/scene/cafe/tex/hero/{OUT}.npz')); d_['V'] = fair_push(d_['V'].astype('f8')).astype('f4'); np.savez_compressed(f'{R}/scene/cafe/tex/hero/{OUT}.npz', **d_); print('DONE')
