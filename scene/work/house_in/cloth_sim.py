"""门洞布帘：位置约束布料模拟（numpy + KD 树自碰撞），一次算好存 curtain.npz。竖向不拉长、有自碰撞；布条把中段往钉子边勒成一道腰，上鼓下散。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, math, sys, time
from scipy.spatial import cKDTree
t0 = time.time(); rng = np.random.default_rng(7); W, H = .86, 1.235; NU, NV = 97, 141; du, dv = W / (NU - 1), H / (NV - 1); zt = 2.192; X0 = -2.050
# 顶边：挂在竿上的一圈圈褶，宽窄不一；弧长等于布宽
n = 9; w = rng.uniform(.55, 1.6, n); w[2] *= 1.5; w[6] *= .55; tt = np.concatenate([[0], np.cumsum(w) / w.sum()]); A = rng.uniform(.65, 1.3, n + 1) * np.array([(-1) ** i for i in range(n + 1)]); s = np.linspace(0, 1, 4001)
def fold(s): k = np.clip(np.searchsorted(tt, s, side='right') - 1, 0, n - 1); e = (s - tt[k]) / (tt[k + 1] - tt[k]); e = e * e * (3 - 2 * e); return A[k] + (A[k + 1] - A[k]) * e
def curve(a, wd=.270): y = 1.222 + wd * (s + .018 * np.sin(s * 23)); x = X0 + a * fold(s); return x, y, np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
lo, hi = .001, .12
for _ in range(40): a = (lo + hi) / 2; x, y, L = curve(a); lo, hi = (a, hi) if L[-1] < W else (lo, a)
u = np.linspace(0, W, NU); tx, ty = np.interp(u, L, x), np.interp(u, L, y); print('褶深', round(a, 4))
P = np.zeros((NV, NU, 3)); P[..., 0] = tx; P[..., 1] = ty; P[..., 2] = zt - np.arange(NV)[:, None] * dv; P += rng.normal(0, .0006, P.shape); P[0, :, 0] = tx; P[0, :, 1] = ty
pin = np.zeros((NV, NU), bool); pin[0] = True; Q = P.copy(); top = P[0].copy()
# 静止长度略有不匀（旧布缩水、起皱）
def smooth(a, k): 
    from scipy.ndimage import gaussian_filter; b = gaussian_filter(a, k, mode='nearest'); return b / (b.std() + 1e-9)
ru = du * (1 + .012 * smooth(rng.normal(size=(NV, NU - 1)), 2.2)); rv = dv * (1 + .008 * smooth(rng.normal(size=(NV - 1, NU)), 2.2)); rd = math.hypot(du, dv)
def solve(P, i, j, r, k, one=False):
    """i,j: 切片对。k 刚度"""
    a, b = P[i], P[j]; d = b - a; l = np.sqrt((d ** 2).sum(-1)) + 1e-9; wa = (~pin[i]).astype(float); wb = (~pin[j]).astype(float); ws = wa + wb; ws[ws == 0] = 1; c = (l - r) * k / ws
    if one: c = np.minimum(c, 0)
    g = d / l[..., None] * c[..., None]; P[i] = a + g * wa[..., None]; P[j] = b - g * wb[..., None]
S = np.s_; U = [((S[:, o:NU - 1:2]), (S[:, o + 1:NU:2]), ru[:, o::2]) for o in (0, 1)]; V = [((S[o:NV - 1:2, :]), (S[o + 1:NV:2, :]), rv[o::2, :]) for o in (0, 1)]
D = [(S[o:NV - 1:2, p:NU - 1:2], S[o + 1:NV:2, p + 1:NU:2]) for o in (0, 1) for p in (0, 1)] + [(S[o:NV - 1:2, p + 1:NU:2], S[o + 1:NV:2, p:NU - 1:2]) for o in (0, 1) for p in (0, 1)]
def fit(i, j): a = P[i].shape[:2]; b = P[j].shape[:2]; return a == b
D = [(i, j) for i, j in D if fit(i, j)]
B = [(S[:, o:NU - 3:1][0], None) for o in ()]
row = np.arange(NV)[:, None] * np.ones((1, NU)); vt = .515; bt = np.exp(-((row / (NV - 1) - vt) / .013) ** 2); jt = int(round(vt * (NV - 1))); band = np.abs(np.arange(NV) - jt) <= 1
cx, cy = -2.052, 1.268; ztie = zt - vt * H + .040; lra = np.arange(NV)[:, None] * dv * 1.004
dt = 1 / 60.; N = int(sys.argv[1]) if len(sys.argv) > 1 else 420; vel = np.zeros_like(P); thick = .0052; uvd = np.stack(np.meshgrid(np.arange(NU), np.arange(NV)), -1).reshape(-1, 2)
for f in range(N):
    q = min(1, f / 170.); q = q * q * (3 - 2 * q); old = P.copy(); vel *= .972 if f < N - 120 else .93; vel[..., 2] -= 9.8 * dt * .55; vel[..., 1] += .10 * dt * math.sin(f * .05); P = P + vel * dt * (~pin)[..., None]
    pairs = None
    if f % 2 == 0 or f > N - 30: T = cKDTree(P.reshape(-1, 3)); pr = T.query_pairs(thick * 1.15, output_type='ndarray'); dd = np.abs(uvd[pr[:, 0]] - uvd[pr[:, 1]]); pr = pr[(dd[:, 0] > 2) | (dd[:, 1] > 2)]
    for it in range(14):
        for i, j, r in U: solve(P, i, j, r, .95)
        for i, j, r in V: solve(P, i, j, r, .98)
        for i, j in D: solve(P, i, j, rd, .22)
        solve(P, S[:, :NU - 2], S[:, 2:], 2 * du, .045); solve(P, S[:NV - 2, :], S[2:, :], 2 * dv, .05); solve(P, S[:, :NU - 4], S[:, 4:], 4 * du, .012)
        # 不拉长：每点离竿子的距离不超过布长
        d = P - top[None]; l = np.sqrt((d ** 2).sum(-1)) + 1e-9; k = np.minimum(1, lra / l); P = np.where(pin[..., None], P, top[None] + d * k[..., None])
        # 布条：把中段几行往钉子边收进一个椭圆
        if q > 0:
            ax, ay = .026 + (1 - q) * .05, .040 + (1 - q) * .16; ccy = cy + (1 - q) * .09; b_ = P[band]; ex, ey = (b_[..., 0] - cx) / ax, (b_[..., 1] - ccy) / ay; rr = np.sqrt(ex ** 2 + ey ** 2) + 1e-9; kk = np.where(rr > 1, 1 / rr, 1.); b_[..., 0] = cx + ex * kk * ax; b_[..., 1] = ccy + ey * kk * ay; b_[..., 2] += (ztie - (np.arange(NV)[band][:, None] - jt) * dv * .7 - b_[..., 2]) * .10 * q; P[band] = b_
        if it % 3 == 2 and len(pr):          # 自碰撞
            F = P.reshape(-1, 3); a, b = pr[:, 0], pr[:, 1]; d = F[b] - F[a]; l = np.sqrt((d ** 2).sum(-1)) + 1e-9; m = l < thick; a, b, d, l = a[m], b[m], d[m], l[m]; g = d / l[:, None] * ((thick - l) * .5 * .7)[:, None]; acc = np.zeros_like(F); cnt = np.zeros(len(F)); np.add.at(acc, a, -g); np.add.at(acc, b, g); np.add.at(cnt, a, 1); np.add.at(cnt, b, 1); F = F + acc / np.maximum(cnt, 1)[:, None] * 1.5; P = F.reshape(P.shape)
        P[..., 0] = np.maximum(P[..., 0], -2.0955); P[0] = top                                     # 墙面
    vel = (P - old) / dt; sp = np.sqrt((vel ** 2).sum(-1)); vel *= np.minimum(1, 2.2 / (sp + 1e-9))[..., None]
    if f % 60 == 0: print(f, 'v', round(float(sp.mean()), 4), 'zmin', round(float(P[..., 2].min()), 3), 'y', np.round([P[-1, :, 1].min(), P[-1, :, 1].max()], 3), 'x', np.round([P[-1, :, 0].min(), P[-1, :, 0].max()], 3), round(time.time() - t0, 1), 's', flush=True)
b_ = P[jt]; print('腰', np.round([np.ptp(b_[:, 0]), np.ptp(b_[:, 1]), b_[:, 2].mean()], 4)); np.savez_compressed(ROOT_DIR + '/scene/tex/house_in/curtain.npz', P=P.astype('f4'), jt=jt); print('done', round(time.time() - t0, 1), 's')
