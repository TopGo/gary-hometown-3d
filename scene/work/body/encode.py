"""模拟结果 → 骨骼局部空间 → 主成分形状键：scene/tex/body/pants_{L,R}.npz。encode.py f_L.npz f_R.npz [K]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT_DIR + '/scene'); import mod_body as B
def faces(nr, nc): i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc), indexing='ij'); return np.stack([i * nc + j, i * nc + (j + 1) % nc, (i + 1) * nc + (j + 1) % nc, (i + 1) * nc + j], -1).reshape(-1, 4)
def knee_folds(g, h, C, side):
    """穿久了留在膝弯的褶：从膝窝往两侧放射、绕到前面变浅，几道横的把轮廓打破。g: nr×nc×3 静止姿态；返回沿法线的位移（米）"""
    r = np.random.default_rng(71 if side == 'L' else 88); nr, nc = g.shape[:2]; U = np.arange(nc) / nc; z = g[..., 2].mean(1); hk = float(np.interp(B.REST_KNEE[2], z, h)); d = np.zeros((nr, nc)); T = np.linspace(0, 2 * np.pi, nc, endpoint=False)
    for sg in (1, -1):
        t = np.clip(((sg * (U - .75)) % 1) / .5, 0, 1); off = -.155
        while off < .150:
            A_ = r.uniform(.0030, .0066) * (1.15 - 2.2 * abs(off)); w = r.uniform(.0065, .0105); sl = off * r.uniform(.25, .75) + r.normal(0, .008); t1 = r.uniform(.50, 1.05); hc = hk + off + sl * t ** 1.4 + .0045 * np.sin(t * r.uniform(4, 9) + r.uniform(0, 6)) + .0025 * np.sin(t * r.uniform(12, 20) + r.uniform(0, 6)); en = np.clip(t / .10, 0, 1) * (1 - (1 - r.uniform(.10, .38)) * B._ss((t - t1 * .62) / .38)) * (1 + .35 * np.sin(t * r.uniform(6, 13) + r.uniform(0, 6))); wl = w * (1 + .3 * np.sin(t * 7 + r.uniform(0, 6))); x = h[:, None] - hc[None]
            d += A_ * en[None] * (np.exp(-(x / wl) ** 2) - .62 * np.exp(-((x + 1.55 * wl) / (.62 * wl)) ** 2)); off += r.uniform(.021, .040)
    for _ in range(9):       # 小腿正面零散的斜褶
        u0, h0, an, L_, A_, w = r.uniform(.02, .48), r.uniform(.17, .46), r.normal(.35, .45) * (1 if r.random() < .5 else -1), r.uniform(.03, .065), r.uniform(.0016, .0034), r.uniform(.005, .0085); du = (((U - u0 + .5) % 1) - .5)[None] * C[:, None]; dh = h[:, None] - h0; a_ = du * np.cos(an) + dh * np.sin(an); b_ = -du * np.sin(an) + dh * np.cos(an) + a_ ** 2 * r.normal(0, 4); d += A_ * np.exp(-(a_ / L_) ** 2) * (np.exp(-(b_ / w) ** 2) - .5 * np.exp(-((b_ + 1.6 * w) / (.65 * w)) ** 2))
    return d * B._ss((.80 - h) / .06)[:, None] * B._ss((h - .10) / .05)[:, None]
RNG = (476, 569)          # 只有这几帧腿在画面里（见 vis.py），别处用站定时的褶
def enc(f, side, K, G, D, out=None):
    out = out or f'{B.TB}/pants_{side}.npz'
    d = np.load(f); X = d['X'].astype('f8'); nr, nc, h = int(d['nr']), int(d['nc']), d['h']; i0 = int(round(float(d['t0']) * 30)); N = nr * nc; a0, a1 = max(i0, RNG[0]), min(i0 + len(X), RNG[1])
    if a1 > a0: X = X[a0 - i0:a1 - i0]; i0 = a0
    n = len(X)
    zl = h * ((B.LS + .372 + .040) / h[-1]) - .040 + B.ANK[2]; W = B.leg_weights(np.repeat(np.c_[0 * zl, 0 * zl, zl], nc, 0)); fr = np.arange(i0, i0 + n)
    M = sum(w[None, :, None, None] * D[b + side][fr][:, None, :3] for b, w in W.items())       # n×N×3×4
    Y = np.linalg.solve(M[..., :3], (X - M[..., 3])[..., None])[..., 0]; g_ = Y[int(np.clip(530 - i0, 0, n - 1))].reshape(nr, nc, 3); tu = np.roll(g_, -1, 1) - np.roll(g_, 1, 1); tv = np.gradient(g_, axis=0); nn_ = np.cross(tu, tv); nn_ /= np.linalg.norm(nn_, axis=-1, keepdims=True); nn_ *= np.sign((nn_ * (g_ - g_.mean(1, keepdims=True))).sum(-1).mean()); Y = Y + (nn_ * knee_folds(g_, h, d['C'], side)[..., None]).reshape(1, N, 3)
    mu = Y.mean(0); R = (Y - mu).reshape(n, -1); K = min(K, n - 1)
    if K > 0:
        C = R @ R.T; ev, U = np.linalg.eigh(C); U = U[:, ::-1][:, :K]; Pc = U.T @ R; amp = np.abs(U).max(0) + 1e-9; cf = U / amp; Pc = Pc * amp[:, None]; err = np.abs(cf @ Pc - R).reshape(n, N, 3); er = np.linalg.norm(err, axis=-1); print(side, 'K', K, '误差 mm: 平均 %.2f 95%% %.2f 最大 %.2f' % (er.mean() * 1e3, np.percentile(er, 95) * 1e3, er.max() * 1e3))
    else: cf = np.zeros((n, 0)); Pc = np.zeros((0, 3 * N))
    if K > 0:       # 站定那几帧把布的微颤抹掉（手机里看不出来的细抖，单帧看会像在爬）
        ff = np.arange(i0, i0 + n) + 1; kr = np.exp(-.5 * (np.arange(-7, 8) / 2.4) ** 2); kr /= kr.sum(); sm = np.stack([np.convolve(np.pad(cf[:, k], 7, mode='edge'), kr, 'valid') for k in range(K)], 1); w_ = (B._ss((ff - 514) / 7.) * (1 - B._ss((ff - 550) / 5.)))[:, None]; cf = cf * (1 - w_) + sm * w_
    total = G['n']; full = np.zeros((total, cf.shape[1])); full[fr] = cf; rest = cf[int(np.clip(round(17.8 * 30) - i0, 0, n - 1))]; full[:i0] = cf[0]; full[i0 + n:] = cf[-1]
    for k in range(20):        # 模拟段以外慢慢过渡到站定时的褶
        a = (k + 1) / 20.; a = a * a * (3 - 2 * a)
        if i0 - 1 - k >= 0: full[i0 - 1 - k] = cf[0] * (1 - a) + rest * a
        if i0 + n + k < total: full[i0 + n + k] = cf[-1] * (1 - a) + rest * a
    full[:max(0, i0 - 20)] = rest; full[i0 + n + 20:] = rest
    j = np.arange(nc) / nc; UV = np.stack(np.broadcast_arrays(j[None], h[:, None] / .90), -1).reshape(-1, 2); F = faces(nr, nc);
    # 凸棱图：站定几帧的平均弯曲（朝外为正），给贴图画洗白的折痕
    st = Y[int(np.clip(515 - i0, 0, n - 1)):int(np.clip(550 - i0, 1, n))].mean(0).reshape(nr, nc, 3); rg_ = 0
    for q in (1, 2):
        L1 = np.roll(st, q, 1) + np.roll(st, -q, 1) - 2 * st; pad = np.concatenate([st[:1]] * q + [st] + [st[-1:]] * q); L2 = pad[2 * q:] + pad[:-2 * q] - 2 * st; tu = np.roll(st, -1, 1) - np.roll(st, 1, 1); tv = np.gradient(st, axis=0); nn = np.cross(tu, tv); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); c = st - st.mean(1, keepdims=True); nn *= np.sign((nn * c).sum(-1).mean()); hc = (d['C'] / nc)[:, None]; hr = np.gradient(h)[:, None]; k1 = -(L1 * nn).sum(-1) / (q * hc) ** 2; k2 = -(L2 * nn).sum(-1) / (q * hr) ** 2; k1 = k1 - 2 * np.pi / d['C'][:, None]; rg_ = rg_ + np.where(np.abs(k1) > np.abs(k2), k1, k2) * .5
    ridge = np.clip(rg_ / 95., -1.5, 1.5)
    # 裤脚磨毛的线头：长在裤脚边上，跟着宿主点走
    r = np.random.default_rng(11 if side == 'L' else 12); nf = 520; mu_ = mu.reshape(nr, nc, 3); hj = r.integers(0, nc, nf); hv = hj; p0 = mu_[0, hj] + (mu_[0, (hj + 1) % nc] - mu_[0, hj]) * r.uniform(0, 1, (nf, 1)); dn = mu_[0, hj] - mu_[2, hj]; dn /= np.linalg.norm(dn, axis=1, keepdims=True); tg = mu_[0, (hj + 1) % nc] - mu_[0, hj - 1]; tg /= np.linalg.norm(tg, axis=1, keepdims=True); nm = np.cross(tg, dn); ln = .0022 + .0024 * r.pareto(2.6, nf); ln = np.minimum(ln, .024); dr = dn * r.uniform(.4, 1.2, (nf, 1)) + tg * r.normal(0, .55, (nf, 1)) + nm * r.normal(0, .5, (nf, 1)); dr /= np.linalg.norm(dr, axis=1, keepdims=True); cu = r.normal(0, .5, (nf, 3)); fV = []; fF = []; rad_ = r.uniform(.00011, .00024, nf)
    for q in range(nf):
        e1 = np.cross(dr[q], [.3, .5, .8]); e1 /= np.linalg.norm(e1); e2 = np.cross(dr[q], e1); o = len(fV) * 1
        for a_ in (0, .35, .7, 1.): c = p0[q] - dn[q] * .0008 + dr[q] * ln[q] * a_ + cu[q] * ln[q] * a_ * a_ * .6; [fV.append(c + rad_[q] * (1 - .5 * a_) * (np.cos(g) * e1 + np.sin(g) * e2)) for g in (0, 2.094, 4.189)]
        for k in range(3): [fF.append((o + 3 * k + g, o + 3 * k + (g + 1) % 3, o + 3 * k + 3 + (g + 1) % 3, o + 3 * k + 3 + g)) for g in range(3)]
    fH = np.repeat(hv, 12); F = F if side == 'R' else F[:, ::-1]
    sc = np.abs(Pc).max(1) if len(Pc) else np.zeros(0); np.savez_compressed(out, V=mu.astype('f4'), F=F.astype('i4'), UV=UV.astype('f4'), P=(Pc / (sc[:, None] + 1e-12)).reshape(-1, N, 3).astype('f2'), S=sc.astype('f4'), cf=full.astype('f4'), nr=nr, nc=nc, h=h, C=d['C'], zl=zl.astype('f4'), ridge=ridge.astype('f4'), fV=np.array(fV, 'f4'), fF=np.array(fF, 'i4'), fH=fH.astype('i4')); print('写', side, os.path.getsize(out) // 1024, 'KB', '帧', i0, '–', i0 + n)
if __name__ == '__main__':
    G = B.gait(); D = B.bones(G); K = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 40
    for f in sys.argv[1:]:
        if f.endswith('.npz'): enc(f, 'L' if '_L' in f else 'R', K, G, D, (B.TB + '/test_' + os.path.basename(f)) if '--test' in sys.argv else None)
