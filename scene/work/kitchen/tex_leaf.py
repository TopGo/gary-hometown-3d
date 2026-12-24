"""青菜叶：三个变体横排（新鲜 / 有虫洞 / 蔫黄）。v 从根到尖，u 横贯叶宽。颜色带透明通道（虫洞、缺边），另出高度"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kt_paint import *
from scipy.spatial import cKDTree
W, H = 512, 1024; cols = []; hs = []
for k in range(3):
    r = np.random.default_rng(40 + k); X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(1, 0, H)); a = np.abs(X); v = Y; n1 = spec(H, W, 512, 3., 2.2, seed=k * 9 + 1); n2 = spec(H, W, 512, 24., 1.8, seed=k * 9 + 2); wx = X + .035 * n1 * 1.
    blade = ss(v + .022 * n1, .40, .50)
    # 主脉、侧脉（弯着往上、近边相连）、网脉
    mid = np.exp(-(wx / (.012 + .16 * (1 - ss(v, .40, .98)) ** 1.3)) ** 2)
    sv = np.zeros((H, W), 'f4')
    for sgn in (-1, 1):
        for i in range(8):
            v0 = .43 + i * .066 + r.uniform(-.014, .014); sl = r.uniform(.17, .26) * (1 - .35 * i / 8); vc = v0 + sl * a ** 1.0 + .10 * a ** 2.4 + .010 * n1; w = (.0085 * (1 - .72 * a)) * (1 + .25 * n2); sv = np.maximum(sv, np.exp(-((v - vc) / w) ** 2) * (np.sign(X) == sgn) * (1 - .35 * a))
    P = np.stack([r.uniform(-1.1, 1.1, 620), r.uniform(.38, 1.03, 620) * 2.6], 1); d, _ = cKDTree(P).query(np.stack([(X + .02 * n2).ravel(), (v * 2.6 + .02 * n1).ravel()], 1), k=2); e = (d[:, 1] - d[:, 0]).reshape(H, W).astype('f4'); net = np.exp(-(e / .012) ** 2); dome = ss(e, .0, .07)
    g0 = [(.040, .098, .020), (.046, .098, .022), (.110, .125, .030)][k]; g1 = [(.078, .150, .032), (.085, .145, .034), (.190, .185, .045)][k]; c = lerp(np.ones((H, W, 3), 'f4') * np.array(g0, 'f4'), np.ones((H, W, 3), 'f4') * np.array(g1, 'f4'), np.clip(.5 + .28 * n1 + .16 * n2, 0, 1)); c *= (.80 + .28 * dome)[..., None]
    c = lerp(c, np.ones_like(c) * np.array([.145, .215, .075], 'f4'), net * .42); c = lerp(c, np.ones_like(c) * np.array([.270, .345, .150], 'f4'), sv * .80); c = lerp(c, np.ones_like(c) * np.array([.42, .48, .29], 'f4'), mid * .92)
    # 叶柄
    fi = spec(H, W, 512, 9., 1.5, seed=k * 9 + 3, ax=6., ay=.12); p = np.ones((H, W, 3), 'f4') * np.array([.47, .52, .36], 'f4') * (1 + .10 * fi + .05 * n2)[..., None]; p = lerp(p, np.ones_like(p) * np.array([.27, .37, .16], 'f4'), ss(v, .20, .46) * .75 + .18 * ss(a, .55, 1.)); mud = np.clip(ss(.13 + .045 * n1 - v, 0, .10) * (.55 + .30 * n2) + ss(n2 + .6 * n1, 1.7, 2.3) * ss(.36 - v, 0, .2) * .8, 0, 1); p = lerp(p, np.ones_like(p) * np.array([.105, .072, .043], 'f4'), mud); c = lerp(p, c, blade)
    # 蔫边、黄斑、焦点
    ed = 1 - a - .5 * ss(v, .90, 1.) * 0; wl = ss(.16 + (.05, .10, .30)[k] + .10 * n1 - ed, 0, .16) * blade * (.35, .55, .95)[k]; c = lerp(c, np.ones_like(c) * np.array([.26, .225, .060], 'f4'), np.clip(wl, 0, 1)); br = ss(.045 + .05 * n2 + .03 * n1 - ed, 0, .03) * blade * (.4, .7, 1.)[k]; c = lerp(c, np.ones_like(c) * np.array([.105, .062, .026], 'f4'), np.clip(br, 0, 1)); sp = ss(spec(H, W, 512, 14., 2., seed=k * 9 + 5), 2.0, 2.4) * blade; c = lerp(c, np.ones_like(c) * np.array([.17, .13, .045], 'f4'), sp * .8)
    A = np.ones((H, W), 'f4'); hb = np.zeros((H, W), 'f4')
    for _ in range((3, 10, 6)[k]):                       # 虫洞
        x0, v0 = r.uniform(-.82, .82), r.uniform(.52, .95); q = np.hypot((X - x0) / r.uniform(.03, .10), (v - v0) / r.uniform(.008, .023)) + .28 * n2; A *= ss(q, .92, 1.02); hb = np.maximum(hb, 1 - ss(q, 1.0, 1.45))
    c = lerp(c, np.ones_like(c) * np.array([.12, .085, .032], 'f4'), hb * .75 * (A > .5)); cut = .030 + .030 * n2 + .035 * n1 + (.0, .03, .05)[k]; A *= np.where(blade > .3, ss(ed - np.clip(cut, .004, .16), 0, .010), 1.)
    h_ = blade * (dome * .55 - net * .25 - sv * .55 + mid * .7) + (1 - blade) * (.18 * fi); cols.append(np.dstack([srgb(c), A])); hs.append(h_)
C = np.hstack(cols); Hh = blur(np.hstack(hs), 1.2); cv2.imwrite(f'{OUT}/leaf_col.png', (C[..., [2, 1, 0, 3]] * 255).clip(0, 255).astype('u1')); cv2.imwrite(f'{OUT}/leaf_h.png', ((Hh - Hh.min()) / (Hh.max() - Hh.min()) * 65535).astype('u2')); bg = C[..., 3:] * C[..., :3] + (1 - C[..., 3:]) * .75; cv2.imwrite('/tmp/leaf.jpg', (bg[..., ::-1] * 255).clip(0, 255).astype('u1')); print('leaf', C.shape)
