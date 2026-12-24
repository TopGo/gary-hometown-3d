"""叶片图集 4×4 格、每格 512：不带透明，轮廓由网格给。列=号%4，行=号//4（从下往上数）。
0 车前 1 老车前 2 蒲公英 3 一年蓬 4 酢浆 5 天胡荽 6 斑地锦 7 青菜叶 8 青菜外叶 9 萝卜/蒜旁杂叶 10 豇豆叶 11 丝瓜叶 12–14 柿子落叶 15 竹叶/枯叶"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from surf import *
S = 512; v, u = np.meshgrid(1 - (np.arange(S) + .5) / S, (np.arange(S) + .5) / S, indexing='ij'); x = ((u - .5) / .47).astype('f4'); y = ((v - .03) / .94).astype('f4')
def N(f, o=4, k=0): return fbm(Reg.pts(u + k * 3.1, v + k * 1.7, 1 / S), f, o, k)
def mx(a, b, m): return mixc(np.broadcast_to(np.asarray(a, 'f4'), (S, S, 3)), np.broadcast_to(np.asarray(b, 'f4'), (S, S, 3)), m)
def line(d, w): return np.exp(-(d / w) ** 2)
def pinnate(n, a, c, w, asp=1., k=0, warp=.012):
    """羽状脉：n 条，a 斜率，c 往叶尖弯"""
    xx = x + warp * 3 * N(4, 2, k); yy = y + warp * N(5, 2, k + 1); ax = np.abs(xx); ph = (yy - a * ax - c * ax ** 2 + .04 * np.sign(xx)) * n; d = np.abs(ph - np.round(ph)) / n; return line(d, w * (1.2 - .8 * ax)), line(np.abs(xx) / asp, .022 * (1.35 - y))
def net(f, k=0, w=.06): f1, f2, i, _, _ = cells(Reg.pts(u + .01 * N(9, 2, k + 5), v + .01 * N(9, 2, k + 6), 1 / S), f, k); return ss(w, 0, f2 - f1), i
def paint(base, dark, vein, sec, mid, tert, k, blot=.5, yel=0., yc=(.17, .15, .03)):
    n1, n2, n3 = N(2.2, 4, k), N(9, 4, k + 2), N(40, 3, k + 3); c = mx(base, dark, ss(-.5, .7, n1 + .4 * n2) * blot); c = c * (1 + .10 * n3 + .06 * n2)[..., None]; e = ss(.55, 1., np.abs(x)) + ss(.75, 1., y) * .8
    if yel: c = mixc(c, np.asarray(yc, 'f4') * (1 + .25 * n2)[..., None], np.clip(ss(.2, .9, e + .5 * n1 + .25 * n2) * yel, 0, 1))
    c = c * (1 - .16 * tert)[..., None]; return mixc(c, np.asarray(vein, 'f4') * (1 + .1 * n3)[..., None], np.clip(sec * .62 + mid * .85, 0, 1))
def spots(c, f, p, col, k, r=.35, rim=None, ys=1.):
    f1, f2, i, _, _ = cells(Reg.pts(u, v * ys, 1 / S), f, k); rr = r * (.4 + .6 * np.mod(i * 7919, 1)); m = ss(rr + .08, rr - .05, f1 + .12 * N(24, 2, k)) * (i < p)
    if rim is not None: c = mixc(c, np.asarray(rim, 'f4') * np.ones_like(c), ss(rr + .22, rr + .05, f1) * (i < p) * .7)
    return mixc(c, np.asarray(col, 'f4') * (1 + .2 * N(30, 2, k + 1))[..., None], m)
def parallel(ks, k): sh = np.maximum(np.sin(np.pi * np.clip(y * .96 + .02, 0, 1) ** .72), 0) ** .85 * .9 + .03; return sum(line((x / sh - c + .02 * N(3, 2, k)), .035) for c in ks)
C = {}
par = parallel((-.72, -.38, .38, .72), 3); t3, _ = net(26, 3); m0 = line(np.abs(x), .03); C[0] = paint((.058, .108, .024), (.036, .080, .018), (.125, .175, .065), par, m0, t3, 10)
C[1] = spots(paint((.095, .128, .028), (.060, .100, .022), (.19, .20, .09), par, m0, t3, 20, yel=.75), 7, .16, (.10, .055, .025), 21, .3, (.22, .17, .05))
s, m = pinnate(7, .30, -.05, .012, k=30); t3, _ = net(22, 4); C[2] = paint((.062, .112, .024), (.040, .082, .018), (.19, .20, .11), s * .8, m * 1.3, t3, 30)
s, m = pinnate(8, .42, .05, .013, k=40); t3, _ = net(24, 5); C[3] = paint((.088, .140, .042), (.058, .108, .030), (.17, .21, .095), s, m, t3, 40)
s, m = pinnate(5, .5, .1, .014, k=50); C[4] = paint((.070, .125, .022), (.046, .092, .017), (.12, .17, .05), s * .4, m * .8, t3 * .3, 50)
an = np.arctan2(v - .5, u - .5); rd = np.hypot(u - .5, v - .5) / .47; ph = (an + .1 * N(4, 2, 60)) / (2 * np.pi) * 7; d = np.abs(ph - np.round(ph)) / 7 * 2 * np.pi * rd; C[5] = paint((.066, .128, .026), (.042, .092, .019), (.13, .19, .07), line(d, .03) * (rd < .92), line(rd, .06), net(20, 6)[0], 60)
s, m = pinnate(6, .5, 0, .012, k=70); C[6] = paint((.050, .088, .028), (.034, .066, .022), (.10, .11, .05), s * .3, m * .5, t3 * .2, 70); C[6] = mixc(C[6], np.array([.085, .030, .034], 'f4') * np.ones_like(C[6]), ss(.42, .15, np.hypot(x * .8, (y - .48) * 2.2)) * .8)
s, m = pinnate(6, .55, .30, .020, k=80, warp=.02); t3, ci = net(18, 7, .10); C[7] = paint((.050, .108, .022), (.034, .082, .017), (.17, .23, .11), s * .9, line(np.abs(x), .10 * (1.15 - y)), t3 * 1.3, 80); s, m = pinnate(6, .5, .35, .022, k=90, warp=.02); C[8] = spots(paint((.080, .130, .028), (.050, .100, .020), (.21, .25, .13), s * .9, line(np.abs(x), .11 * (1.15 - y)), t3, 90, yel=.6), 9, .10, (.13, .10, .04), 91, .22)
s, m = pinnate(9, .5, .2, .015, k=100); t3, _ = net(26, 8); C[9] = paint((.066, .118, .028), (.044, .088, .020), (.16, .20, .09), s, m * 1.2, t3, 100)
s, m = pinnate(5, .75, .25, .014, k=110); C[10] = paint((.052, .104, .020), (.034, .076, .016), (.12, .17, .05), s, m, net(20, 9)[0], 110, yel=.25)
an = np.arctan2(x * .5, y - .06); rd = np.hypot(x * .5, y - .06); d = np.min([np.abs(np.sin(an - q)) * rd + (np.cos(an - q) < 0) for q in (-2.0, -1.25, -.62, 0, .62, 1.25, 2.0)], 0); s2, _ = pinnate(9, .6, .1, .010, k=121); C[11] = spots(paint((.058, .108, .022), (.038, .080, .017), (.15, .19, .07), s2 * .45, line(d, .012), net(22, 10)[0] * 1.2, 120, yel=.45), 8, .14, (.20, .15, .06), 122, .25)
def kaki(k, a, b, c, dead, sp, green=0.):
    """柿子落叶：橙红、黄、褐一块一块，叶脉处颜色慢半拍，细网脉，少量黑斑"""
    s, m = pinnate(7.0, .30, .12, .0075, k=k); t3, ci = net(17, k, .09); t4, c4 = net(41, k + 1, .12); n1, n2, n3 = N(1.7, 4, k), N(6, 4, k + 1), N(34, 3, k + 2); q = mx(a, b, ss(-.35, .55, n1 + .3 * n2)); q = mixc(q, np.asarray(c, 'f4') * np.ones_like(q), ss(.05, .8, N(2.6, 4, k + 3) + .35 * np.abs(x) + .25 * y)); q = q * (1 + .14 * n2 + .08 * n3 + .20 * (ci - .5) + .10 * (c4 - .5))[..., None]
    if green: q = mixc(q, np.array([.13, .15, .035], 'f4') * (1 + .2 * n2)[..., None], ss(.25, .7, N(2.1, 4, k + 9) - .25 * np.abs(x) + .2) * green)
    vc = np.asarray(b, 'f4') * .85 + np.array([.05, .055, .005], 'f4'); q = mixc(q, vc * np.ones_like(q), np.clip(s * .62 + m * .9 + t3 * .16 + t4 * .08, 0, 1)); q = mixc(q, np.array([.095, .050, .026], 'f4') * (1 + .3 * n3)[..., None], np.clip(ss(1. - dead, 1.35 - dead, .55 * np.abs(x) ** 2 + .3 * y ** 3 + .45 * n1 + .35 * N(5, 4, k + 4)), 0, 1)); q = spots(q, 6, sp, (.060, .028, .016), k + 5, .24, (.11, .035, .02), ys=1.8); return spots(q, 15, sp * .8, (.050, .024, .014), k + 6, .24, ys=1.8)
C[12] = kaki(200, (.300, .070, .024), (.355, .145, .042), (.205, .034, .018), .42, .10); C[13] = kaki(220, (.355, .195, .052), (.340, .245, .075), (.30, .085, .026), .55, .13, .6); C[14] = kaki(240, (.175, .098, .052), (.235, .145, .076), (.110, .058, .034), .80, .14)
s = np.abs(np.mod((x + .04 * N(2, 2, 260)) * 9, 1) - .5); C[15] = mx((.36, .285, .165), (.24, .175, .095), ss(-.4, .6, N(2.5, 4, 261))) * (.86 + .28 * s + .08 * N(30, 2, 262))[..., None]; C[15] = mixc(C[15], np.array([.42, .35, .22], 'f4') * np.ones_like(C[15]), line(np.abs(x), .05) * .6); C[15] = spots(C[15], 10, .18, (.10, .062, .034), 263, .28)
A = np.zeros((2048, 2048, 3), 'f4')
for k, c in C.items(): i, j = k % 4, k // 4; A[2048 - (j + 1) * 512:2048 - j * 512, i * 512:(i + 1) * 512] = c
if __name__ == '__main__':
    from PIL import Image; o = np.clip(srgb(np.nan_to_num(A)), 0, 1); Image.fromarray((o * 255 + .5).astype('u1')).save(sys.argv[1], quality=94, subsampling=0); print('atlas', o.shape)
