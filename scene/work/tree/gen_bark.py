"""树皮（可平铺，盖 0.32 米）：竖长方块状龟裂。bark_c.png 颜色；bark_h.png R 高低 G 裂缝 B 地衣/苔 """
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from PIL import Image
O = ROOT_DIR + '/scene/tex/tree'; N = 2048; rng = np.random.default_rng(77)
def pn(cx, cy, octv=5, rough=.55, seed=None):
    """周期噪声：横 cx 格、竖 cy 格"""
    r = np.random.default_rng(seed) if seed is not None else rng; out = np.zeros((N, N), 'f4'); a = 1.
    for o in range(octv):
        gx, gy = cx * 2 ** o, cy * 2 ** o
        if max(gx, gy) > N // 2: break
        g = r.uniform(-1, 1, (gy, gx)).astype('f4'); g = np.pad(g, 3, mode='wrap'); M = np.float32([[gx / N, 0, 3 + .5 * gx / N], [0, gy / N, 3 + .5 * gy / N]]); out += a * cv2.warpAffine(g, M, (N, N), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); a *= rough
    return out / 1.4
def tile_voro(nx, ny, jx, jy, warp, wx, wy):
    """竖列砖块的周期 Voronoi：每列各自错开。返回到边的距离（格宽单位）、格子号、这条边有多“竖”(0–1)"""
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny)); co = rng.uniform(0, 1, nx); s = np.stack([gx.ravel() + .0, gy.ravel() + co[gx.ravel()]], 1) + np.stack([rng.uniform(-jx, jx, nx * ny), rng.uniform(-jy, jy, nx * ny)], 1); ids = np.arange(len(s)); S = np.vstack([s + [dx * nx, dy * ny] for dx in (-1, 0, 1) for dy in (-1, 0, 1)]); I = np.tile(ids, 9); keep = (S[:, 0] > -2) & (S[:, 0] < nx + 2) & (S[:, 1] > -2) & (S[:, 1] < ny + 2); S, I = S[keep], I[keep]
    yy, xx = np.mgrid[0:N, 0:N].astype('f4'); u = (xx + .5) / N * nx + wx * warp; v = (yy + .5) / N * ny + wy * warp; d, i = cKDTree(S).query(np.stack([u.ravel(), v.ravel()], 1), k=2, workers=2); p, q = S[i[:, 0]], S[i[:, 1]]; r = p - q; L = np.linalg.norm(r, axis=1) + 1e-9; e = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * L)
    return e.reshape(N, N).astype('f4'), I[i[:, 0]].reshape(N, N), (np.abs(r[:, 0]) / L).reshape(N, N).astype('f4')
w1, w2 = pn(5, 4, 5, .6), pn(5, 4, 5, .6); f1 = pn(24, 16, 5, .6); f2 = pn(9, 5, 5, .55); f3 = pn(60, 40, 4, .6)
e1, c1, o1 = tile_voro(19, 11, .20, .34, .42, w1, w2)              # 大块：约 1.7×2.9 厘米，一列一列
e2, c2, o2 = tile_voro(27, 30, .34, .40, .7, w2, w1)               # 块内再裂的横纹
rv = rng.uniform(0, 1, 5000); wid = (.045 + .11 * o1 ** 2) * (1 + .75 * f2 + .5 * f1); cr1 = np.clip(1 - e1 / np.maximum(wid, .02), 0, 1); cr2 = np.clip(1 - e2 / (.085 + .05 * f1), 0, 1) * (rv[c1] > .30)
crack = np.maximum(cr1, .62 * cr2)
plate = 1 - np.exp(-(e1 / .16) ** 1.2); lvl = rv[c1] * .35 + rv[c2 + 900] * .18; ter = np.floor((f1 * .5 + .5 + .4 * f3) * 4) / 4           # 一层层剥落的台阶
h = .52 * plate + lvl * plate + .10 * ter * plate + .07 * f3 * plate + .05 * f1 - .50 * cr1 ** .8 - .26 * cr2; h = (h - np.percentile(h, .3)) / (np.percentile(h, 99.7) - np.percentile(h, .3)); h = np.clip(h, 0, 1)
col = np.zeros((N, N, 3), 'f4') + np.array([.112, .100, .090], 'f4'); t = np.clip(rv[c1 + 300] * .6 + rv[c2 + 1700] * .3 + .25 * f1, 0, 1)[..., None]
col = col * (.62 + .75 * t); red = np.clip((rv[c2 + 2500] - .84) * 6, 0, 1) * plate; tan = np.clip((rv[c1 + 3300] + .35 * f1 - .74) * 5, 0, 1) * plate; col = col * (1 - .75 * tan[..., None]) + np.array([.27, .235, .195], 'f4') * .75 * tan[..., None]; col = col * (1 - .55 * red[..., None]) + np.array([.165, .098, .070], 'f4') * .55 * red[..., None]
lic = np.clip((pn(7, 7, 6, .62) - .42) * 4.5, 0, 1) * np.clip(plate * 1.3 - .2 + .3 * f3, 0, 1); lic2 = np.clip((pn(18, 18, 5, .6) - .52) * 6, 0, 1) * plate; col = col * (1 - .60 * lic[..., None]) + np.array([.31, .315, .275], 'f4') * .60 * lic[..., None]; col = col * (1 - .7 * lic2[..., None]) + np.array([.40, .42, .36], 'f4') * .7 * lic2[..., None]
mos = np.clip((pn(6, 5, 6, .6) + .55 * crack - .28) * 3, 0, 1); col = col * (1 - .42 * mos[..., None]) + np.array([.050, .062, .026], 'f4') * .42 * mos[..., None]
col *= (.80 + .32 * h)[..., None] * (1 + .16 * f3)[..., None]; col = col * (1 - .86 * np.clip(crack * 1.25, 0, 1)[..., None]) + np.array([.018, .015, .012], 'f4') * .86 * np.clip(crack * 1.25, 0, 1)[..., None]; col = np.clip(col, 0, 1)
sr = np.where(col <= .0031308, 12.92 * col, 1.055 * col ** (1 / 2.4) - .055); Image.fromarray((sr[::-1] * 255 + .5).astype('u1')).save(f'{O}/bark_c.png')
Image.fromarray((np.stack([h, crack, np.maximum(lic, lic2)], 2)[::-1] * 255 + .5).astype('u1')).resize((1024, 1024), Image.BOX).save(f'{O}/bark_h.png'); print('bark', h.mean().round(3), col.mean((0, 1)).round(3))
cv2.imwrite(ROOT_DIR + '/scene/shots/tree/_bark.jpg', cv2.resize(np.hstack([(sr[::-1, :, ::-1] * 255).astype('u1'), np.repeat((h[::-1, :, None] * 255).astype('u1'), 3, 2)]), (2000, 1000), interpolation=cv2.INTER_AREA))
