"""hero 小贴图图集 bits（1024×512）：上半 1024×256 面条（v 越高越白，越低越吃进红汤；u 循环）｜ 左下 512×256 叉子（u 沿长，左=叉齿）｜ 右下 8 个 128×128 色块：葱绿 深绿 胡萝卜 牛肉粒 辣椒 白葱芯 蛋黄 锯末棕"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
t = Tex(1.024, .512, 1000, (.5, .5, .5), .4, seed=2); X, Y = t.X * 1000, t.Y * 1000      # 直接当像素用，Y 朝上
def lp(a, b, k): return np.array(a, 'f4') + (np.array(b, 'f4') - np.array(a, 'f4')) * C(k)[..., None]
v = C((Y - 256) / 256); n = (t.noise(18, 4) + t.noise(18, 4)[:, ::-1]) / 2; n2 = t.noise(70, 3); q = C(v * .82 + (n - .5) * .85); c = np.where((q < .4)[..., None], lp((.74, .41, .13), (.89, .66, .33), q / .4), lp((.89, .66, .33), (.945, .815, .545), (q - .4) / .5)); m = (Y >= 256)
t.base[m] = c[m]; t.base[m] *= (1 + (n2[m] - .5) * .10)[:, None]; t.rough[m] = (.20 + .16 * n)[m]; t.hei += m * (n2 - .5) * .15
k = (X < 512) & (Y < 256); u = X / 512; st = C(1.25 - np.hypot((u - .46) * 9, (Y - 128) / 70) + (n - .5) * 1.1) * .8 + C((.24 - u) * 8) * n * .55 + C(1 - np.abs(u - .30) * 14) * C(n * 2 - 1); fk = lp((.930, .890, .625), (.93, .60, .20), C(st)); t.base[k] = fk[k] * (1 + (n2[k] - .5) * .04)[:, None]; t.rough[k] = (.30 + .10 * n2)[k]
P = [(.36, .56, .16), (.13, .26, .08), (.86, .40, .10), (.36, .19, .10), (.58, .06, .03), (.82, .88, .66), (.93, .74, .30), (.52, .40, .28)]
for i, p in enumerate(P): x0, y0 = 512 + (i % 4) * 128, 128 - (i // 4) * 128; s = (X >= x0) & (X < x0 + 128) & (Y >= y0) & (Y < y0 + 128); t.base[s] = np.array(p, 'f4') * (1 + (n2[s] - .5) * .7 + (n[s] - .5) * .5)[:, None]; t.rough[s] = .28; t.hei[s] += (n2[s] - .5) * .5
t.base = C(t.base).astype('f4'); t.rough = t.rough.astype('f4'); t.hei = t.hei.astype('f4'); t.save('cafe/tex/hero/bits')
