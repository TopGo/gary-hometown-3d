"""body：拍的人自己的腿、裤子、解放鞋、走路动作，和只投影不入镜的上半身。
走路：按 camera.json（手机和骨盆）+ steps.json（落脚表）现算脚、膝、胯，全部关键帧写进骨架；脚着地时一毫米不滑。
步态部分是纯 numpy，离线脚本（scene/work/body/）也 import 这里，保证布料模拟和渲染用同一套动作。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import os, json, math
import numpy as np
ROOT = ROOT_DIR; SC = ROOT + '/scene'; TB = SC + '/tex/body'
A = np.array
# ---------- 尺寸（米；人高约 1.72） ----------
LT, LS = .425, .415                     # 大腿、小腿
HIPW = .088                             # 髋关节离中线
ANK = A([0, .052, .098])                # 踝关节在鞋内坐标
HEEL, BALL, HC = .010, .196, .037       # 鞋跟后缘着地点、前掌弯折轴、落脚表里“鞋跟中点”
SHO = A([.168, -.005, 1.415]); LUA, LFA = .285, .262     # 肩、上臂、前臂（到握手机处）
def _ss(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)
def _mj(u): u = np.clip(u, 0, 1); return u ** 3 * (10 - 15 * u + 6 * u * u)
def _nrm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def ground_h(x, y):
    """脚底下的高度：屋里 .15、门槛 .28、阶沿 .12、院子 0"""
    return np.where(y > .13, .15, np.where(y > .03, .28, np.where(y > 0, .15, np.where(y > -.9, .12, 0.))))
def rotz(a): c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)
def rotx(a): c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)
def roty(a): c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
def rt(R, t): M = np.zeros(R.shape[:-2] + (4, 4)); M[..., :3, :3] = R; M[..., :3, 3] = t; M[..., 3, 3] = 1; return M
def ap(M, p): return np.einsum('...ij,...j->...i', M[..., :3, :3], np.broadcast_to(p, M.shape[:-2] + (3,))) + M[..., :3, 3]
def inv(M): R = np.swapaxes(M[..., :3, :3], -1, -2); return rt(R, -np.einsum('...ij,...j->...i', R, M[..., :3, 3]))
def qmat(q): w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0); return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1), np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
def mquat(R):
    R = np.asarray(R); t = np.stack([1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2], 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2], 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]], -1); k = t.argmax(-1)
    a, b, c = R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]; d, e, f = R[..., 1, 0] + R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 2, 1] + R[..., 1, 2]
    Q = np.stack([np.stack([t[..., 0], a, b, c], -1), np.stack([a, t[..., 1], d, e], -1), np.stack([b, d, t[..., 2], f], -1), np.stack([c, e, f, t[..., 3]], -1)], -2); q = _nrm(np.take_along_axis(Q, k[..., None, None], -2)[..., 0, :])
    for i in range(1, len(q)): 
        if (q[i] * q[i - 1]).sum() < 0: q[i] = -q[i]
    return q
def _smooth(x, n): w = np.hanning(n + 2)[1:-1]; w /= w.sum(); p = [(n // 2, n // 2)] + [(0, 0)] * (x.ndim - 1); X = np.pad(x, p, mode='edge'); return np.apply_along_axis(lambda c: np.convolve(c, w, 'valid'), 0, X)
def fix_steps(S, t=None, cam=None, fw=None):
    """落脚表微调：①走路时双脚同时着地的时间按真人 0.13 秒；②别踩在门槛上；③低头拍脚那一段，两脚往前挪到画面里（鞋尖离手机正下方 L 0.19、R 0.13 米）。着地时刻不动。"""
    S = [dict(s, p=list(s['p'])) for s in sorted(S, key=lambda s: s['t1'])]
    for i, s in enumerate(S):
        if i > 1:
            o = [q for q in S[:i] if q['foot'] != s['foot']]; me = [q for q in S[:i] if q['foot'] == s['foot']]
            if o and me and .15 < s['t0'] - o[-1]['t1'] < .26 and o[-1]['t1'] > me[-1]['t1']: s['t0'] = o[-1]['t1'] + .125
        d = A([-math.sin(s['yaw']), math.cos(s['yaw'])]); y0, y1 = sorted((s['p'][1] - d[1] * HC, s['p'][1] + d[1] * (.281 - HC)))
        if y1 > .03 and y0 < .13: s['p'][1] += (.015 - y1) if (s['p'][1] < .02) else (.145 - y0)
    if t is not None:
        dn = np.degrees(np.arcsin(np.clip(fw[:, 2], -1, 1))) < -62; dn &= t > 12
        if dn.any():
            ta, tb = t[dn][0], t[dn][-1]; tm = (ta + tb) / 2 + .25; pc = A([np.interp(tm, t, cam[:, k]) for k in (0, 1)])
            for sd, want in (('L', .195), ('R', .135)):
                c = [s for s in S if s['foot'] == sd and s['t1'] < tb - .5]
                if c and c[-1]['t1'] > ta - 1.2: s = c[-1]; d = A([-math.sin(s['yaw']), math.cos(s['yaw'])]); f = _nrm(A([d[0] * .3, d[1]])); tip = A(s['p'][:2]) + d * (.281 - HC); mv = float(np.clip(want - (tip - pc) @ f, 0, .15)); s['p'][0] += f[0] * mv; s['p'][1] += f[1] * mv
    return S
# ---------- 脚 ----------
def _foot_pose(pt, yaw, pitch, bend, pivot):
    """鞋坐标系→世界。pivot：'ball' 前掌着地、脚跟抬起 pitch（弧度）；'heel' 脚跟着地、脚尖翘 -pitch。"""
    y = BALL if pivot == 'ball' else HEEL; Rz = rotz(yaw); p0 = pt - np.einsum('...ij,j->...i', Rz, A([0, HC, 0])); R = Rz @ rotx(-pitch); return rt(R, p0 + np.einsum('...ij,j->...i', Rz, A([0, y, 0])) - np.einsum('...ij,j->...i', R, A([0, y, 0])))
def feet(t, steps):
    """每只脚在每个时刻 t 的 (后脚矩阵, 前掌弯折角)"""
    out = {}
    for sd in 'LR':
        S = sorted([s for s in steps if s['foot'] == sd], key=lambda s: s['t1']); n = len(t); M = np.zeros((n, 4, 4)); bend = np.zeros(n); air = np.zeros(n); sgn = 1 if sd == 'R' else -1
        P = [A(s['p'], float) for s in S]; Y = [s['yaw'] for s in S]
        def k_of(i): return float(np.clip((np.linalg.norm((P[i + 1] - P[i])[:2]) - .10) / .50, 0, 1)) if 0 <= i < len(S) - 1 else 0.
        for i in range(len(S)):
            t1 = S[i]['t1'] if i else -9; t2 = S[i + 1]['t0'] if i + 1 < len(S) else 1e9; k_in, k_out = k_of(i - 1), k_of(i); hs = math.radians(4 + 15 * k_in) if i else 0.; off = math.radians(13 + 33 * k_out); up = P[i + 1][2] - P[i][2] if i + 1 < len(S) else 0.
            q = (t >= t1) & (t <= t2); tq = t[q]; dl = .075 + .05 * k_in; rise = .20 + .14 * k_out
            a = hs * (1 - _ss((tq - t1) / dl)) if i else 0 * tq; b = off * np.clip((tq - (t2 - rise)) / rise, 0, 1) ** 1.8 if i + 1 < len(S) else 0 * tq       # 脚尖翘起放平 / 脚跟抬起
            Yw = np.full(len(tq), Y[i]); m1 = _foot_pose(P[i], Yw, -a, 0, 'heel'); m2 = _foot_pose(P[i], Yw, b, 0, 'ball'); M[q] = np.where((b > 1e-6)[:, None, None], m2, m1); bend[q] = b
            if i + 1 >= len(S): continue
            t3 = S[i + 1]['t1']; q = (t > t2) & (t < t3); u = (t[q] - t2) / (t3 - t2)
            if not len(u): continue
            hs2 = math.radians(4 + 15 * k_out); A0 = _foot_pose(P[i], A([Y[i]]), A([off]), 0, 'ball')[0]; B0 = _foot_pose(P[i + 1], A([Y[i + 1]]), A([-hs2]), 0, 'heel')[0]; dy = math.remainder(Y[i + 1] - Y[i], 2 * math.pi)
            def pose(u, amp):
                e = _mj(u) * .65 + _ss(u) * .35; yaw = Y[i] + dy * e; mid = math.radians(12 + 14 * k_out); pk = np.interp(u, [0, .08, .22, .45, .7, .9, 1], [off, off * 1.10, off * .92, mid, -hs2 * .45, -hs2 * 1.15, -hs2]); pk = np.where(u < 1, pk, -hs2); roll = sgn * math.radians(4) * np.sin(math.pi * u); R = rotz(yaw) @ rotx(-pk) @ roty(roll); o = A0[:3, 3] + (B0[:3, 3] - A0[:3, 3]) * e[:, None]; o = o + np.stack([0 * u, 0 * u, amp + 0 * u], -1)
                return rt(R, o)
            uu = np.linspace(0, 1, 121); bd = lambda u: off * np.clip(1 - u / .34, 0, 1) ** 1.4; X0 = pose(uu, 0.); Rt_ = X0[:, :3, :3] @ rotx(bd(uu)); pv = ap(X0, A([0, BALL, 0.])); c = []; thr = []
            for y_ in (0, .05, .1, .15, BALL, .235, .278):
                for x_ in (-.04, .04):
                    X = ap(X0, A([x_, y_, 0.])) if y_ <= BALL else pv + np.einsum('nij,j->ni', Rt_, A([x_, y_ - BALL, 0.])); c.append(X[:, 2] - ground_h(X[:, 0], X[:, 1])); thr.append(np.where((X[:, 1] > -.03) & (X[:, 1] < .19) & (abs(P[i + 1][1] - P[i][1]) > .2), .035, .010 + .014 * k_out))
            nd = (A(thr) * np.minimum(1, np.minimum(uu, 1 - uu) / .15) - A(c)).max(0); nd = np.clip(nd, 0, None); nd[0] = nd[-1] = 0; w = 13; ex = np.max(np.stack([np.roll(np.pad(nd, w), k)[w:-w] for k in range(-w + 4, w - 3)]), 0); hk = np.hanning(2 * w + 3)[1:-1]; hk /= hk.sum(); lift = np.convolve(np.pad(ex, w), hk, 'valid')[:121] * np.clip(np.minimum(uu, 1 - uu) / .06, 0, 1) ** .7 + .006 * np.sin(math.pi * uu)
            M[q] = pose(u, np.interp(u, uu, lift)); bend[q] = bd(u); air[q] = 1
        out[sd] = (M, bend, air)
    return out
def ik(a, c, l1, l2, pole):
    """两节骨：返回中间关节。pole 是中间关节大致朝向。"""
    d = c - a; L = np.linalg.norm(d, axis=-1, keepdims=True); L2 = np.clip(L, abs(l1 - l2) + 1e-4, (l1 + l2) * .9995); u = d / L; x = (l1 * l1 - l2 * l2 + L2 * L2) / (2 * L2); h = np.sqrt(np.clip(l1 * l1 - x * x, 0, None)); p = pole - (pole * u).sum(-1, keepdims=True) * u; return a + u * x + _nrm(p) * h
def frame(o, z, y):
    """原点 o、z 轴方向、y 参考方向 → 4x4"""
    z = _nrm(z); x = _nrm(np.cross(y, z)); y = np.cross(z, x); return rt(np.stack([x, y, z], -1), o)
def gait(path=None, fps=None, sub=1, cam=None, steps=None):
    """返回每帧（或每 1/sub 帧）的骨骼矩阵。时间 t=帧号-1 / fps。"""
    d = path or SC; C = cam or json.load(open(d + '/camera.json')); S = steps or json.load(open(d + '/steps.json')); S = S['steps'] if isinstance(S, dict) else S; F = C['frames']; f0 = C.get('fps', 30); n = len(F); T = np.arange(n) / f0; t = np.arange((n - 1) * sub + 1) / (f0 * sub)
    ip = lambda k, m: np.stack([np.interp(t, T, [np.atleast_1d(f[k])[j] for f in F]) for j in range(m)], -1)
    P = ip('p', 3); q = _nrm(ip('q', 4)); Rc = qmat(q); fw = -Rc[..., 2]; rg, upc = Rc[..., 0], Rc[..., 1]
    if 'b' in F[0]: b = ip('b', 3); yw = np.interp(t, T, np.unwrap([f['byaw'] for f in F])); sit = np.interp(t, T, [f.get('sit', 0) for f in F])
    else: a = np.unwrap(np.arctan2(fw[:, 1], fw[:, 0])); yw = _smooth(a, 31 * sub | 1) - math.pi / 2; b = np.stack([P[:, 0] + np.sin(yw) * .27, P[:, 1] - np.cos(yw) * .27, ground_h(P[:, 0], P[:, 1])], -1); sit = np.clip((1.45 - (P[:, 2] - b[:, 2])) / .3, 0, 1)
    S = fix_steps(S, t, P, fw); ft = feet(t, S); Fm = {k: v[0] for k, v in ft.items()}; bend = {k: v[1] for k, v in ft.items()}; air = {k: v[2] for k, v in ft.items()}
    # 重心压在着地的那只脚上；站着不动时慢慢换一次脚
    w = _smooth(air['L'] - air['R'], int(.42 * f0 * sub) | 1); lat = w * .030; both = _smooth(((air['L'] + air['R']) == 0).astype(float), int(.8 * f0 * sub) | 1); lat = lat + both * .014 * np.sin(2 * math.pi * t / 4.6 + .9) * (1 - sit); Rb = rotz(yw); fwb = Rb[..., 1]; rgb = Rb[..., 0]
    swing = _smooth(np.einsum('ij,ij->i', ap(Fm['L'], ANK) - ap(Fm['R'], ANK), fwb), 5 * sub | 1); py = yw - np.clip(swing, -.5, .5) * .16 * (1 - sit); Rp = rotz(py)         # 骨盆跟着步子扭
    ahead = np.einsum('ij,ij->i', _smooth(P[:, :2], int(.5 * f0 * sub) | 1) - b[:, :2], fwb[:, :2]); hip0 = b.copy(); hip0[:, :2] += rgb[:, :2] * lat[:, None] - fwb[:, :2] * (np.clip(.172 - ahead, 0, .2) * (1 - sit))[:, None]; hh = .932 - .010 * np.abs(lat) / .03; hip0[:, 2] = b[:, 2] + hh * (1 - sit) + (.46 + .085) * sit; hip0[:, :2] -= fwb[:, :2] * (.02 * sit)[:, None]
    lim = np.full(len(t), 9.)
    for sd, sg in (('L', -1), ('R', 1)):
        h = hip0 + Rp[..., 0] * sg * HIPW; a = ap(Fm[sd], ANK); r = np.hypot(h[:, 0] - a[:, 0], h[:, 1] - a[:, 1]); lim = np.minimum(lim, a[:, 2] + np.sqrt(np.clip(((LT + LS) * .995) ** 2 - r * r, .01, None)))
    z = np.minimum(hip0[:, 2], lim); m = 7 * sub | 1; z = np.minimum(_smooth(z, m), lim); hip0[:, 2] = z
    G = dict(t=t, fps=f0 * sub, n=len(t), cam=rt(Rc, P), sit=sit, bend=bend, air=air, yaw=yw); G['pelvis'] = rt(Rp, hip0)
    for sd, sg in (('L', -1), ('R', 1)):
        h = hip0 + Rp[..., 0] * sg * HIPW; a = ap(Fm[sd], ANK); fy = Fm[sd][:, :3, 1].copy(); fy[:, 2] = 0; pole = _nrm(_nrm(fy) * .7 + Rp[..., 1] * .5 + Rp[..., 0] * sg * .10); pole = pole + A([0, 0, .35]) * sit[:, None]; k = ik(h, a, LT, LS, pole); G['foot' + sd] = Fm[sd]; B = Fm[sd]; tb = np.zeros((len(t), 4, 4)); R = B[:, :3, :3] @ rotx(bend[sd]); piv = ap(B, A([0, BALL, .012])); G['toe' + sd] = rt(R, piv - np.einsum('nij,j->ni', R, A([0, BALL, .012])))
        G['thigh' + sd] = frame(k, h - k, pole); G['shin' + sd] = frame(a, k - a, pole); G['hip' + sd], G['knee' + sd], G['ank' + sd] = h, k, a       # 大腿架在膝上朝胯，小腿架在踝上朝膝
    # 上半身
    lean = np.clip((P[:, :2] - hip0[:, :2] * 1.0), -9, 9); reach = np.einsum('ij,ij->i', lean, fwb[:, :2]); back = _smooth(np.clip(.27 - reach, -.1, .3), 9 * sub | 1); th = -back / .55 * .8 + .05 + .10 * sit; Rt = Rb @ rotx(-th * 1.0) ; Rt = rotz(yw + np.clip(swing, -.5, .5) * .10) @ rotx(-th)
    bz = 0 * t; tor = hip0 + A([0, 0, 1.]) * bz[:, None]; G['torso'] = rt(Rt, tor); hw = .905       # 躯干局部坐标：原点在骨盆中点，z 向上
    nk = ap(G['torso'], A([0, .012, 1.475 - hw])); look = _nrm(P - rg * 0 - (nk + A([0, 0, .13]))); pit = np.arcsin(np.clip(look[:, 2], -.9, .9)); hy = np.arctan2(fw[:, 1], fw[:, 0]) - math.pi / 2; hy = yw + np.clip(np.angle(np.exp(1j * (hy - yw))), -1.1, 1.1) * .8; G['head'] = rt(rotz(hy) @ rotx(np.clip(pit * .8, -.8, .4)), nk)
    G['phone'] = rt(np.stack([rg, fw, upc], -1), P + rg * .052 - upc * .016 - fw * .006)                                       # x 横、y 朝前、z 上
    for sd, sg in (('L', -1), ('R', 1)):
        s_ = ap(G['torso'], SHO * A([sg, 1, 1]) - A([0, 0, hw])); g = ap(G['phone'], A([sg * .082, -.018, -.020])); wd = _nrm(rgb * sg * .55 - A([0, 0, 1.]) - fwb * .15); e = ik(s_, g, LUA, LFA, wd); G['uarm' + sd] = frame(e, s_ - e, fwb); G['farm' + sd] = frame(g, e - g, fwb); G['elb' + sd] = e; G['sho' + sd] = s_; G['grip' + sd] = g
    return G
UP = ('torso', 'head', 'uarmL', 'uarmR', 'farmL', 'farmR', 'phone')
def rest_upper():
    """上半身的标准姿态：面朝 +y 站直，手机在身前 .27、高 1.52。proxy.py 按它捏形，bones() 按它求变形。"""
    f = dict(p=[-.052, .27, 1.536], q=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0], fov=74., b=[0, 0, 0], byaw=0., sit=0.); st = [dict(foot=s, t0=-1., t1=-.9, p=[x, -.02, 0.], yaw=y) for s, x, y in (('L', -.09, .1), ('R', .09, -.1))]; g = gait(cam=dict(fps=30, frames=[f, f, f]), steps=st); return g
# ====================================================== Blender 部分 ======================================================
try: import bpy
except ImportError: bpy = None
if bpy:
    from lib.core import coll, link
    from lib import mats
    from lib.mats import NT, _find
REST_ANK = ANK; REST_KNEE = ANK + A([0, 0, LS]); REST_HIP = ANK + A([0, 0, LS + LT])
def bones(G):
    """骨名 → 每帧变形矩阵（静止姿态 → 世界）。腿和鞋的静止姿态都在鞋坐标系里（腿直立在踝上）；上半身静止姿态见 proxy。"""
    I = np.eye(3); D = {}
    for s in 'LR':
        D['foot' + s] = G['foot' + s]; D['toe' + s] = G['toe' + s]; D['shin' + s] = G['shin' + s] @ inv(rt(I, REST_ANK)); D['thigh' + s] = G['thigh' + s] @ inv(rt(I, REST_KNEE))
    g = rest_upper()
    for k in UP: D[k] = G[k] @ inv(g[k][:1])
    return D
def leg_weights(V):
    """裤子的蒙皮权重：大腿 / 小腿 / 鞋"""
    z = V[:, 2]; wt = _ss((z - REST_KNEE[2] + .07) / .14); wf = _ss((.150 - z) / .11) * .85; return dict(thigh=wt, shin=(1 - wt) * (1 - wf), foot=wf * (1 - wt))
def mk_mesh(name, V, F, mats_, M=None, UV=None, C=None, attrs=None, smooth=True, wrap=False):
    """numpy → 网格；F 里第 3、4 个点相同的当三角形"""
    me = bpy.data.meshes.new(name); V = np.asarray(V, 'f4'); F = np.asarray(F, 'i4'); tri = F[:, 2] == F[:, 3]; cnt = np.where(tri, 3, 4); keep = np.ones(F.shape, bool); keep[tri, 3] = False; li = F[keep]; st = np.r_[0, np.cumsum(cnt)[:-1]]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(len(li)); me.loops.foreach_set('vertex_index', li); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', st.astype('i4'))
    if M is not None: me.polygons.foreach_set('material_index', np.asarray(M, 'i4'))
    if UV is not None:
        fu = np.asarray(UV, 'f4')[F].copy()       # 面×4×2；筒形展开跨接缝的面，把两边接起来
        if wrap: bad = (fu[..., 0].max(1) - fu[..., 0].min(1)) > .5; fu[..., 0] = np.where(bad[:, None] & (fu[..., 0] < .5), fu[..., 0] + 1, fu[..., 0])
        u = me.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', fu[keep].ravel())
    a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', V.ravel())
    for k, v in (attrs or {}).items(): a = me.attributes.new(k, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(v, 'f4'))
    for m in mats_: me.materials.append(m)
    me.update(calc_edges=True); me.validate()
    if smooth: me.shade_smooth()
    return link(bpy.data.objects.new(name, me), C)
def skin(ob, arm, W):
    for b, w in W.items():
        g = ob.vertex_groups.new(name=b); w = np.asarray(w, float); q = np.round(np.clip(w, 0, 1) * 200).astype(int)
        for v in np.unique(q):
            if v: g.add(np.nonzero(q == v)[0].tolist(), v / 200., 'REPLACE')
    m = ob.modifiers.new('arm', 'ARMATURE'); m.object = arm; m.use_vertex_groups = True; m.use_bone_envelopes = False; return ob
def armature(D, C, name='BODY_RIG', start=1):
    """所有骨头静止时都是单位矩阵，直接把变形矩阵写成关键帧。"""
    ad = bpy.data.armatures.new(name); ob = bpy.data.objects.new(name, ad); link(ob, C); vl = bpy.context.view_layer; vl.objects.active = ob; bpy.ops.object.mode_set(mode='EDIT')
    for b in D: e = ad.edit_bones.new(b); e.head = (0, 0, 0); e.tail = (0, .1, 0); e.roll = 0
    bpy.ops.object.mode_set(mode='OBJECT'); ob.hide_render = False; act = bpy.data.actions.new(name); ob.animation_data_create(); ob.animation_data.action = act; lin = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value
    for b, M in D.items():
        pb = ob.pose.bones[b]; pb.rotation_mode = 'QUATERNION'; n = len(M); q = mquat(M[:, :3, :3]); fr = np.arange(n) + start
        for path, X in ((f'pose.bones["{b}"].location', M[:, :3, 3]), (f'pose.bones["{b}"].rotation_quaternion', q)):
            for i in range(X.shape[1]):
                fc = act.fcurve_ensure_for_datablock(ob, path, index=i); fc.keyframe_points.add(n); co = np.empty((n, 2), 'f4'); co[:, 0] = fr; co[:, 1] = X[:, i]; fc.keyframe_points.foreach_set('co', co.ravel()); fc.keyframe_points.foreach_set('interpolation', [lin] * n); fc.update()
    return ob
# ---------- 材质（坐标一律用 rest 属性：鞋/腿自己的坐标，跟着走，不会在布上游走） ----------
def _rest(t): x = t.n('ShaderNodeAttribute', {'attribute_name': 'rest'}); return x.outputs['Vector']
def _att(t, k): return t.n('ShaderNodeAttribute', {'attribute_name': k}).outputs['Fac']
def _lum(t, col, k): return t.mix(1., col, (k, k, k), 'MULTIPLY')
def _dirt(t, col, ro, p, dust=(.235, .200, .155), mud=(.105, .076, .050), amt=1., z0=.010, z1=.050, spot=1.):
    """鞋上的灰和泥：贴着围条、皱褶里、朝下部位重；零星干泥点。dirt 属性是离线算好的（皱褶/接缝/贴围条的积灰）"""
    z = t.sep(p)[2]; big = t.noise(p, 26., 5., .55); mid = t.noise(p, 95., 6., .62); fine = t.noise(p, 420., 4., .6); low = t.rng(z, z0, z1, 1., 0.); acc = _att(t, 'dirt')
    f = t.math('ADD', t.math('ADD', t.math('MULTIPLY', low, .34), t.math('MULTIPLY', acc, .42)), t.math('ADD', t.math('MULTIPLY', big, .55), t.math('MULTIPLY', mid, .38))); f = t.rng(f, .50, 1.18, .03 * amt, .80 * amt); f = t.math('MULTIPLY', f, t.rng(fine, .28, .72, .62, 1.12), True); col = t.mix(f, col, dust)
    v = t.n('ShaderNodeTexVoronoi', Vector=t.map(p, 92.), Randomness=1.); d = t.math('ADD', v.outputs['Distance'], t.math('MULTIPLY', t.math('SUBTRACT', t.noise(p, 380., 4., .6), .5), .42)); cell = t.sep(v.outputs['Color']); r_ = t.rng(cell[1], 0., 1., .10, .30); sp = t.math('MULTIPLY', t.rng(t.math('SUBTRACT', d, r_), -.035, .025, 1., 0.), t.rng(t.math('ADD', cell[0], t.math('MULTIPLY', low, .10)), .93, .94, 0., spot)); mc = t.mix(t.rng(cell[2], .2, .8, 0., 1.), mud, tuple(k * 1.9 for k in mud)); col = t.mix(t.math('MULTIPLY', sp, .92), col, mc)
    return col, t.math('ADD', ro, t.math('MULTIPLY', f, .32), True), t.math('ADD', t.math('MULTIPLY', sp, 1.2), t.math('MULTIPLY', f, t.rng(fine, .3, .7, .1, .5)))
def _wear(t, p, col, sd, k=1.):
    """左右脚各自的白灰、划痕、泥渍（俯视投影，scene/work/body/paint_shoes.py 画的）"""
    x = t.t.nodes.new('ShaderNodeTexImage'); x.image = mats.img(f'{TB}/shoe_{sd}_wear.png'); x.image.alpha_mode = 'CHANNEL_PACKED'; x.extension = 'CLIP'; t.l(t.map(p, (1 / .130, 1 / .130, 1.), (0, 0, 0), (.5, -.155 / .130, 0.)), x.inputs[0]); return t.mix(t.math('MULTIPLY', x.outputs['Alpha'], k), col, x.outputs['Color'])
def _weave(t, uv, sc):
    """平纹帆布：经纬线一上一下"""
    a = t.n('ShaderNodeTexWave', {'bands_direction': 'X'}, Vector=uv, Scale=sc, Distortion=.6, Detail=1.).outputs[1]; b = t.n('ShaderNodeTexWave', {'bands_direction': 'Y'}, Vector=uv, Scale=sc, Distortion=.6, Detail=1.).outputs[1]; return t.math('MULTIPLY', t.math('ADD', a, b), .5)
def m_canvas(sd='L'):
    """草绿帆布：洗旧了、发灰发黄，棱上磨白，褶里积灰"""
    t = NT('body_canvas_' + sd); p = _rest(t); uv = t.coord('UV'); n = t.noise(p, 30., 7., .62); n2 = t.noise(p, 11., 4., .5); col = t.mix(t.rng(n, .3, .7, 0., 1.), (.0500, .0530, .0265), (.0830, .0830, .0430)); col = t.mix(t.rng(n2, .40, .72, 0., .50), col, (.112, .104, .060)); slub = t.noise(t.map(uv, (60., 900., 1.)), 1., 3.); slub2 = t.noise(t.map(uv, (900., 60., 1.)), 1., 3.); col = _lum2(t, col, t.rng(t.math('ADD', slub, slub2), .75, 1.25, .84, 1.16))
    w = _weave(t, uv, 330.); col = _lum2(t, col, t.rng(w, .15, .85, .90, 1.05)); col = t.mix(t.math('MULTIPLY', _att(t, 'wear'), t.rng(t.noise(p, 180., 5.), .35, .65, .2, .75)), col, (.215, .205, .145))
    tide = t.noise(p, 15., 5., .55, .5); r = t.math('SUBTRACT', tide, .57); col = t.mix(t.math('MULTIPLY', t.rng(r, -.002, .004, 0., 1.), t.rng(r, .004, .05, .22, 0.)), col, (.17, .155, .115)); col, ro, h = _dirt(t, col, .93, p); col = _wear(t, p, col, sd, .9)
    t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.18); t.set(Normal=t.bump(t.math('ADD', t.math('MULTIPLY', w, .45), h), .0007, .75)); return t.mat
def _lum2(t, col, k): return t.mix(1., col, t.n('ShaderNodeCombineColor', Red=k, Green=k, Blue=k).outputs[0], 'MULTIPLY')
def m_rubber(name, dust=1., base=.012, bs=300., spot=1., sd='L'):
    """黑胶：发灰发乌，刮痕发白，棱上磨亮"""
    t = NT(name + '_' + sd); p = _rest(t); n = t.noise(p, 34., 7., .62); col = t.mix(t.rng(n, .3, .72, 0., 1.), (base, base * .97, base * .92), (base * 2.3, base * 2.2, base * 2.0)); ro = t.rng(t.noise(p, 60., 5.), .3, .7, .42, .70); col, ro, h = _dirt(t, col, ro, p, dust=(.175, .150, .118), amt=dust, z0=.002, z1=.040, spot=spot)
    sc = t.math('MULTIPLY', t.rng(t.noise(t.map(p, (1300., 70., 260.), (0, 0, .5)), 1., 3.), .62, .70, 0., 1.), t.rng(t.noise(p, 45., 4.), .46, .62, 0., .62)); col = t.mix(sc, col, (.125, .116, .100)); sm = t.math('MULTIPLY', t.rng(t.noise(t.map(p, (38., 90., 60.), (0, 0, -.4)), 1., 5., .6), .46, .70, 0., .50 * dust), t.rng(t.noise(p, 520., 3.), .3, .7, .45, 1.)); col = t.mix(sm, col, (.150, .126, .096)); col = _wear(t, p, col, sd); t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.38); t.set(Normal=t.bump(t.math('ADD', t.math('MULTIPLY', t.noise(p, bs, 4.), .35), h), .0006, .7)); return t.mat
def m_lace():
    t = NT('body_lace'); p = _rest(t); uv = t.coord('UV'); w = t.n('ShaderNodeTexWave', {'bands_direction': 'DIAGONAL'}, Vector=uv, Scale=260., Distortion=.6).outputs[1]; col = t.mix(t.rng(t.noise(p, 70., 6.), .3, .7, 0., 1.), (.088, .090, .048), (.175, .165, .105)); col = _lum2(t, col, t.rng(w, .1, .9, .62, 1.08)); col, ro, h = _dirt(t, col, .92, p, amt=.8, spot=.4); t.set(Base_Color=col, Roughness=ro, Specular_IOR_Level=.18); t.set(Normal=t.bump(w, .0004, .8)); return t.mat
def m_simple(name, col, rough, metal=0., amt=.5):
    t = NT(name); p = _rest(t); c = t.mix(t.rng(t.noise(p, 60., 6., .6), .3, .7, 0., .6), col, tuple(k * .40 for k in col)); c, ro, h = _dirt(t, c, rough, p, amt=amt, spot=.3); t.set(Base_Color=c, Roughness=ro, Metallic=metal); return t.mat
def m_pants(sd):
    """洗旧的藏青棉布工装裤：颜色、褪白的折痕、车线、裤脚的泥都画在贴图里（scene/work/body/paint_pants.py），这里只补粗糙度和凹凸"""
    t = NT('body_pants_' + sd); uv = t.coord('UV'); col = t.tex(f'{TB}/pants_{sd}_col.jpg', uv, box=False, ext='MIRROR'); h = t.tex(f'{TB}/pants_{sd}_hgt.png', uv, True, box=False, ext='MIRROR'); p = _rest(t)
    t.set(Base_Color=col, Roughness=t.rng(t.noise(p, 25., 4.), .3, .7, .86, .97), Specular_IOR_Level=.10, Normal=t.bump(h, .004, 1.)); return t.mat
def m_fray():
    t = NT('body_fray'); p = _rest(t); t.set(Base_Color=t.mix(t.rng(t.noise(p, 160., 3.), .3, .7, 0., 1.), (.12, .125, .135), (.30, .27, .22)), Roughness=.95, Specular_IOR_Level=.1); return t.mat
def m_flat(name, col, rough): t = NT(name); t.set(Base_Color=t.mix(t.rng(t.noise(_rest(t), 9., 5.), .3, .7, 0., 1.), col, tuple(k * .7 for k in col)), Roughness=rough); return t.mat
def shape_keys(ob, V, P, S, cf, start=1):
    """主成分形状键 + 每帧权重（布料模拟的动态褶皱），在骨骼变形之前起作用"""
    ob.shape_key_add(name='Basis', from_mix=False); me = ob.data; n = len(cf); act = bpy.data.actions.new(ob.name + '_folds'); lin = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value
    for i in range(len(P)):
        k = ob.shape_key_add(name=f'pc{i:02d}', from_mix=False); k.data.foreach_set('co', (V + P[i].astype('f4') * S[i]).ravel()); k.slider_min = -2.; k.slider_max = 2.; k.value = 0.
    sk = me.shape_keys; sk.animation_data_create(); sk.animation_data.action = act; keep = np.ones(n, bool); keep[1:-1] = np.any((np.abs(cf[1:-1] - cf[:-2]) > 1e-6) | (np.abs(cf[1:-1] - cf[2:]) > 1e-6), 1); fr = (np.arange(n) + start)[keep]; m = len(fr)
    for i in range(len(P)): fc = act.fcurve_ensure_for_datablock(sk, f'key_blocks["pc{i:02d}"].value'); fc.keyframe_points.add(m); co = np.empty((m, 2), 'f4'); co[:, 0] = fr; co[:, 1] = cf[keep, i]; fc.keyframe_points.foreach_set('co', co.ravel()); fc.keyframe_points.foreach_set('interpolation', [lin] * m); fc.update()
def pants(f, s, rig, mp, C):
    d = np.load(f); V = d['V']; nc = int(d['nc']); zl = np.repeat(d['zl'], nc); lw = leg_weights(np.c_[0 * zl, 0 * zl, zl]); ob = mk_mesh('pants_' + s, V, d['F'], [mp], None, d['UV'], C, wrap=True); skin(ob, rig, {k + s: w for k, w in lw.items()})
    if len(d['P']): shape_keys(ob, V, d['P'], d['S'], d['cf'])
    m = ob.modifiers.new('sub', 'SUBSURF'); m.levels = m.render_levels = 1; m.boundary_smooth = 'PRESERVE_CORNERS'; g = ob.vertex_groups.new(name='hem'); hh = np.repeat(d['h'], nc); g.add(np.nonzero(hh < .017)[0].tolist(), 1., 'REPLACE'); g.add(np.nonzero(hh >= .017)[0].tolist(), .45, 'REPLACE'); m = ob.modifiers.new('thick', 'SOLIDIFY'); m.thickness = .0022; m.offset = -1; m.vertex_group = 'hem'
    H = d['fH']; fr = mk_mesh('fray_' + s, d['fV'], d['fF'], [m_fray()], None, None, C); skin(fr, rig, {k + s: w[H] for k, w in lw.items()})
    if len(d['P']): shape_keys(fr, d['fV'], d['P'][:, H], d['S'], d['cf'])
    return ob
def shoe_mats(sd): return [m_canvas(sd), m_rubber('body_rubber', sd=sd), m_rubber('body_foxing', 1.15, .012, 340., 1., sd), m_lace(), m_simple('body_eyelet', (.42, .42, .38), .42, .85, .5), m_simple('body_stitch', (.20, .195, .125), .9), m_simple('body_lining', (.15, .145, .10), .95), m_rubber('body_outsole', 1.3, .012, sd=sd)]
def build(path=None, only=None):
    C = coll('body'); G = gait(path); D = bones(G); rig = armature(D, C)
    for s in 'LR':
        d = np.load(f'{TB}/shoe_{s}.npz'); V = d['V']; ob = mk_mesh('shoe_' + s, V, d['F'], shoe_mats(s), d['M'], d['UV'], C, dict(dirt=d['A'], wear=d['W']) if 'W' in d else None); wt = _ss((V[:, 1] - (BALL - .022)) / .044); skin(ob, rig, {'toe' + s: wt, 'foot' + s: 1 - wt})
        pants(f'{TB}/pants_{s}.npz', s, rig, m_pants(s), C)
    d = np.load(TB + '/proxy.npz'); ob = mk_mesh('body_shadow', d['V'], d['F'], [m_flat('body_jacket', (.055, .058, .06), .9), m_flat('body_skin', (.42, .27, .19), .5), m_flat('body_hair', (.012, .010, .009), .45), m_flat('body_phone', (.02, .02, .022), .25)], d['M'], None, C); skin(ob, rig, {str(k): d['W'][i] for i, k in enumerate(d['names'])}); ob.visible_camera = False
    return C
