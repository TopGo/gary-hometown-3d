"""椅子、桌子的专属贴图。.venv/bin/python scene/cafe/work/seats_tex.py chair_a|chair_b|chair_c|desk_a|desk_b"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
from cafe import seats_layout as SL
def cells(t, size, stretch=1., seed=0):
    """碎裂的小格：返回 (到格边距离 米, 每格一个随机数)"""
    g = np.random.default_rng(seed); H, W = t.H, int(t.W * stretch); n = int(t.w * t.h * stretch / size ** 2); z = np.full((H, W), 255, 'u1'); z[g.integers(0, H, n), g.integers(0, W, n)] = 0; _, lb = cv2.distanceTransformWithLabels(z, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); e = ((lb != np.roll(lb, 1, 0)) | (lb != np.roll(lb, 1, 1))).astype('u1'); d = cv2.distanceTransform(1 - e, cv2.DIST_L2, 5); r = g.random(lb.max() + 1).astype('f4')[lb]; return cv2.resize(d, (t.W, H), interpolation=cv2.INTER_LINEAR) / t.ppm, cv2.resize(r, (t.W, H), interpolation=cv2.INTER_NEAREST)
def chair(v):
    col = dict(a=(.262, .118, .104), b=(.300, .145, .122), c=(.245, .102, .094))[v]; W_ = dict(a=.10, b=.62, c=.40)[v]; t = Tex(SL.CH, SL.CH, 1651, seed=ord(v)); t.pbr('grunge_leather', .15, col, .8, .38); t.rough = C(t.rough * .84); t.blotch(.16, 5); t.blotch(.08, 25); X, Y = t.X, t.Y; g = t.rng
    wn = t.noise(26, 4, .6); fine = t.noise(110, 3, .6)
    def face(R_, sx, sy, w, h, kind):
        nonlocal t
        x, y = X - R_[0], Y - R_[1]; M = (np.abs(x) < R_[2] / 2 + .012) & (np.abs(y) < R_[3] / 2 + .012); e = np.minimum(w / 2 - np.abs(x), h / 2 - np.abs(y)).clip(0)
        inn = np.abs(x) < sx; S = []      # 每条缝 (到缝距离, 沿缝走的方向是不是 x)
        if kind != 'back': S.append((np.where(y < sy[-1] if kind == 'bf' else True, np.abs(np.abs(x) - sx), 9.), 0)); S += [(np.where(inn | (kind == 'bf' and q == sy[-1]), np.abs(y - q), 9.), 1) for q in sy]
        else: S.append((np.abs(y + .10), 1))
        S.append((e + .0045, 2)); wx = t.noise(30, 3, .55, (4., .35)) - .5; wy = t.noise(30, 3, .55, (.35, 4.)) - .5      # 垂直于缝的抽褶
        for d, ax in S:
            dd = np.where(M, d, 9.); w1 = wx if ax == 1 else wy if ax == 0 else np.where(w / 2 - np.abs(x) < h / 2 - np.abs(y), wy, wx); k = np.exp(-dd / .028) * (dd < .5); t.hei += w1 * k * 1.7; t.mix(C(-w1 * 2.2) * k, (.62, .5, .5), .5, mul=True)
            ln = C(1.6 - dd / .0011); t.mix(ln, (.22, .16, .16), .9, .85, -1.0, mul=True); t.mix(np.exp(-dd / .006) * (dd < .5) * (.4 + .8 * wn), (.55, .47, .45), .55, .8, mul=True)
            if ax < 2: s = (x if ax == 1 else y); st = C(1.5 - np.abs(dd - .0042) / .00055) * (((s / .0052) % 1) < .68); t.mix(st, (.46, .25, .22), .75, .7, .18)
        return x, y, M, e
    bx_, by_, bm, be = face(SL.BF, SL.B_SEAMX, SL.B_SEAMY, SL.BW, SL.BH, 'bf'); sx_, sy_, sm, se = face(SL.ST, SL.S_SEAMX, SL.S_SEAMY, SL.SW, SL.SD, 'st'); rx, ry, rm, re_ = face(SL.BR, 0, (), SL.BW, SL.BH, 'back'); band = (X > SL.BAND[0] - .01) & (Y < .50)
    # 大褶子：坐垫坐出来的、靠背腰上的
    for i in range(46):
        if i % 2: x0, y0 = SL.ST[0] + g.normal(0, .11), SL.ST[1] + g.normal(-.02, .10)
        else: x0, y0 = SL.BF[0] + g.normal(0, .11), SL.BF[1] + g.normal(-.10, .10)
        a = g.normal(0, .5) + (0 if g.random() < .8 else 1.5); l = g.uniform(.03, .13); b = g.normal(0, .25); P = [(x0 + (q - .5) * l * np.cos(a + b * q), y0 + (q - .5) * l * np.sin(a + b * q)) for q in np.linspace(0, 1, 9)]; m = t._line(P, 1); m = np.maximum(m * .7, cv2.GaussianBlur(m, (0, 0), 2.2) * 3.) ; t.mix(C(m) * (.4 + .8 * wn), (.55, .46, .45), .75, .62, -.35, mul=True)
    # 磨损：坐垫前沿、两侧、靠背两边鼓起的地方、头枕顶
    wr = np.where(sm, np.exp(-((SL.SD / 2 - sy_) / .035) ** 2) * .95 + np.exp(-(se / .014) ** 2) * .55 + np.exp(-((np.abs(sx_) - .215) / .026) ** 2) * .5 + np.exp(-((np.abs(sx_) - .08) / .07) ** 2 - ((sy_ + .02) / .13) ** 2) * .42, 0); wr = np.maximum(wr, np.where(bm, np.exp(-(be / .012) ** 2) * .6 + np.exp(-((np.abs(bx_) - .213) / .024) ** 2) * np.exp(-((by_ + .08) / .13) ** 2) * .62 + np.exp(-((by_ - .245) / .04) ** 2 - (bx_ / .13) ** 2) * .62 + np.exp(-(bx_ / .12) ** 2 - ((by_ + .06) / .1) ** 2) * .25, 0)); wr = np.maximum(wr, np.where(rm, np.exp(-(re_ / .013) ** 2) * .7 + np.exp(-((ry - .20) / .03) ** 2) * .25, 0)); bq = ((Y - SL.BAND[1]) % SL.BAND[3]) - .045; wr = np.maximum(wr, np.where(band, .35 + .35 * np.exp(-((np.abs(bq) - .036) / .01) ** 2), 0)); big = t.noise(7, 5, .55); lo_ = C(t.noise(2.6, 3, .5) * 2.6 - .75); wm = C(wr * (.25 + 1.2 * big) * (.65 + .7 * wn) * (.45 + .75 * lo_))
    t.mix(C(wm * 1.3), tuple(C(np.array(col) * 1.55 + .05)), .62 * (W_ + .25), .36); t.mix(C(wm * 1.5 - .55), tuple(C(np.array(col) * 1.4 + .16)), .7 * W_, .52)      # 磨浅发亮
    if v != 'a' or 1:      # 起裂、掉皮：小格子之间露出底布，有的格子整块掉了
        d1, r1 = cells(t, .0062, 1., 3); d2, r2 = cells(t, .0034, 1., 4); k = C((wm - (.72 - .46 * W_)) * 4.5); ck = C(1.1 - d2 / (.00014 + .0003 * k)) * (k > .05); t.mix(ck * C(k * 1.4), tuple(C(np.array(col) * .55)), .55, .85, -.12, mul=False); rag = t.noise(42, 5, .66); pl = C((wm * (.80 + .70 * W_) - .92 - .75 * (rag - .5) + .22 * (r1 - .5) * (d1 > .0002)) * 16); lip = np.exp(-((wm * (.80 + .70 * W_) - .92 - .75 * (rag - .5) + .03) / .035) ** 2) * (wm > .1); t.mix(lip, tuple(C(np.array(col) * 1.5 + .10)), .55, .7, .25); off = pl      # 掉皮：一片一片的，边上翘起一圈浅的
        off = cv2.GaussianBlur(off.astype('f4'), (0, 0), .8); wv = .5 + .5 * np.sin(X * 2 * np.pi / .0013) * np.sin(Y * 2 * np.pi / .0013); cl = np.array((.66, .585, .50)) * (.80 + .26 * wv[..., None] + .10 * (fine[..., None] - .5)); t.base = t.base * (1 - off[..., None]) + (cl * (1 - .35 * C(big * 1.3 - .4)[..., None])) * off[..., None]; t.rough = t.rough * (1 - off) + .92 * off; t.hei -= off * .35
    if v == 'c':      # 破口露海绵
        for (x0, y0, r, sq) in ((SL.ST[0] + .115, SL.ST[1] + .186, .052, 1.9), (SL.ST[0] - .19, SL.ST[1] - .03, .030, .55), (SL.BF[0] - .205, SL.BF[1] - .06, .030, .4), (SL.BR[0] + .06, SL.BR[1] + .235, .026, 2.2), (.95, .165, .030, 1.4)):
            u, w = (X - x0) / sq ** .5, (Y - y0) * sq ** .5; q = np.hypot(u, w) / r + (t.noise(28, 5, .62) - .5) * 1.15; h = C((1 - q) * 9); rim = np.exp(-((q - 1.03) / .09) ** 2); fo = np.array((.74, .615, .40)) * (.62 + .60 * t.noise(150, 3, .7)[..., None]) * (1 - .5 * C(q * 1.5 - .55)[..., None]); t.mix(rim, (.70, .60, .52), .8, .9, .7); t.base = t.base * (1 - h[..., None]) + fo * h[..., None]; t.rough = t.rough * (1 - h) + .97 * h; t.hei -= h * (2.6 - 1.4 * t.noise(90, 3, .7))
            for _ in range(9): a = g.uniform(0, 6.28); P = [(x0 + np.cos(a) * r * sq ** .5 * f_, y0 + np.sin(a) * r / sq ** .5 * f_ + g.normal(0, .0015)) for f_ in np.linspace(.75, 1.55 + g.random() * .5, 7)]; t.mix(t._line(P, 1.4), (.20, .13, .12), .8, .8, -.5)
        P = [(SL.ST[0] - .10 + i * .012, SL.ST[1] + .118 + .004 * np.sin(i * .9)) for i in range(11)]; m = t._line(P, 5); t.mix(m, (.72, .58, .34), .95, .95, -1.6); t.mix(cv2.GaussianBlur(m, (0, 0), 5) * 1.4, (.5, .4, .38), .5, mul=True)
    # 烟头烫的、油头蹭的、灰、圆珠笔
    for _ in range(dict(a=2, b=5, c=6)[v]):
        x0, y0 = (SL.ST[0] + g.uniform(-.2, .2), SL.ST[1] + g.uniform(-.1, .2)) if g.random() < .7 else (SL.BF[0] + g.uniform(-.2, .2), SL.BF[1] + g.uniform(-.2, .1)); q = np.hypot(X - x0, Y - y0) / .0036 + (fine - .5) * .5; t.mix(C(1.6 - q), (.16, .10, .08), .95, .9, -.6); t.mix(C(.9 - q) * 2, (.62, .50, .30), .8, .95)
    t.mix(np.where(bm, np.exp(-(bx_ / .11) ** 2 - ((by_ - .20) / .06) ** 2), 0) * (.4 + .8 * big), (.55, .50, .47), .55, .30, mul=True); t.mix(np.where(sm, np.exp(-se / .02), 0) * (.3 + .8 * wn), (.6, .54, .5), .35, .8, mul=True); t.mix(np.where(rm, np.exp(-(ry + .3) / .10), 0) * (.3 + .9 * big), (.52, .47, .44), .30, .9); t.scuff(26, (SL.BR[1] - .28, SL.BR[1] + .28), .09, (.62, .52, .50), .32, (SL.BR[0] - .24, SL.BR[0] + .2)); t.scuff(16, (.02, .5), .10, (.60, .50, .48), .35, (SL.BAND[0], 1.2))
    if v == 'b': P = [(SL.BR[0] + .06 + .022 * np.cos(a) * a / 3, SL.BR[1] + .10 + .016 * np.sin(a) * a / 3) for a in np.linspace(0, 9, 40)]; t.mix(t._line(P, 1.5), (.75, .72, .70), .5); t.text(SL.BR[0] - .10, SL.BR[1] + .15, '阿杰到此', 'shouzha', .022, (.72, .70, .68), .1, alpha=.55)
    if v == 'c': t.text(SL.BR[0] - .02, SL.BR[1] + .05, '别抢我机子', 'shouzha', .017, (.10, .10, .22), -.12, alpha=.7)
    t.save('cafe/tex/seats/chair_' + v)
def side():
    """侧板、背板、隔板：便宜的深一号贴面，下半截全是鞋印和拖把水；左右能接上"""
    t = Tex(1.1, 1.1, 1024, seed=21); col = (.475, .325, .200); t.pbr('oak_veneer_01', 1.1, col, 1.2, .35); t.rough = C(.50 + (t.rough - t.rough.mean()) * .8); Y, g = t.Y, t.rng; big, mid, fin = t.noise(3, 5, .55), t.noise(14, 5, .6), t.noise(80, 4, .65)
    t.blotch(.14, 2.); t.mix(C(mid * 1.7 - .9), (.60, .52, .44), .40, .65, mul=True); t.mix(np.exp(-Y / .10) * (.45 + .8 * mid), (.42, .37, .32), .70, .8, mul=True); t.mix(np.exp(-Y / .030) * (.4 + .9 * fin), (.34, .30, .27), .7, .85, mul=True); t.mix(np.exp(-((Y - .05 - .03 * big) / .006) ** 2) * mid, (.55, .5, .45), .5, mul=True); sw = C(np.exp(-Y / .018) * 1.6 * big - .25); t.mix(sw, (.66, .55, .41), .75, .95, .6)
    t.scuff(110, (.03, .36), .10, (.16, .13, .12), .55, (.1, .98)); t.scuff(40, (.03, .5), .16, (.74, .66, .56), .35, (.1, .92)); t.scuff(24, (.4, 1.05), .2, (.70, .60, .48), .25, (.1, .88))
    for i in range(7): x, y = g.uniform(.15, .95), g.uniform(.07, .32); a = g.normal(.2, .5); u, w = (t.X - x) * np.cos(a) + (Y - y) * np.sin(a), -(t.X - x) * np.sin(a) + (Y - y) * np.cos(a); m = C(1.3 - np.hypot(u / .055, w / .024)) * (np.sin(u * 900) > -.2) * (.3 + .8 * mid); t.mix(m, (.30, .27, .24), .45, .8, mul=True)      # 半个鞋印
    for i in range(9): t.drip(g.uniform(.1, 1.), g.uniform(.4, .75), g.uniform(.1, .35), .004, (.55, .44, .34), .5)
    t.tape(.33, .62, .07, .02, .05, .6); t.tape(.80, .55, .02, .05, .2, .5); t.save('cafe/tex/seats/desk_s')
def desk(v):
    if v == 's': return side()
    s = dict(a=5, b=9)[v]; t = Tex(2.0, .84, 1024, seed=s); D = .78; col = np.array(dict(a=(.690, .490, .290), b=(.670, .470, .275))[v]); X, Y, g = t.X, t.Y, t.rng; q = Tex(.84, 2.0, 1024, seed=s).pbr('oak_veneer_01', 1.05, tuple(col), 1.05, .3, off=(.3 * s, .1)); t.base, t.rough, t.nor = (np.rot90(a_).copy() for a_ in (q.base, q.rough, q.nor)); t.nor = np.dstack([-t.nor[..., 1], t.nor[..., 0], t.nor[..., 2]])
    t.rough = C(.40 + (t.rough - t.rough.mean()) * .8); fi2 = t.noise(120, 4, .7, (.05, 1.)); t.base = C(t.base * (1 + .08 * (fi2 - .5) + .07 * (t.noise(1.5, 3, .5, (.4, 1.)) - .5))[..., None])      # 印刷木纹贴面
    big, mid, fin = t.noise(3.2, 5, .55), t.noise(13, 5, .6), t.noise(70, 4, .65); fr = D - Y      # 离前沿多远
    # 小臂磨白的一条、键盘前油亮、背后积灰
    arm = np.exp(-(np.maximum(fr, 0) / .060) ** 2); seat = .55 + .45 * np.cos((X - .5) * 2 * np.pi); wm = C(arm * (.35 + .5 * seat + .5 * big) * (.55 + .8 * mid)); t.mix(wm, tuple(C(col * .75 + .24)), .55, .55); t.mix(C(wm * 1.8 - .95) * (.5 + .7 * fin), (.80, .74, .66), .75, .75, -.05); t.mix(np.exp(-((fr - .17) / .10) ** 2) * (.3 + .8 * big), (.86, .80, .72), .35, .30, mul=True); dst = np.exp(-Y / .10) * (.4 + .8 * mid); t.mix(dst, (.50, .46, .41), .50, .88)
    gr = C(mid * 1.6 - .75) * (.3 + big); t.mix(gr, (.68, .58, .47), .34, .62, mul=True); t.mix(C(t.noise(5, 6, .7) * 2.4 - 1.65), (.62, .52, .42), .38, .55, mul=True)
    e = fr + .0; ed = C((Y - D + .004) * 400); t.mix(ed, (.60, .42, .26), .55, .45); t.mix(ed * C(t.noise(18, 5, .65, (.5, 1.)) * 2.6 - 1.35 + .5 * (seat - .5)), (.74, .64, .50), .65, .7, -.15); chip = C(t.noise(6, 6, .72, (.6, 1.)) * 7 - 5.75) * np.exp(-((Y - D - .006) / .016) ** 2); pb = np.array((.66, .52, .36)) * (.84 + .32 * t.noise(150, 3, .7)[..., None]); k = C(chip * 1.4)[..., None]; t.base = t.base * (1 - k) + pb * k; t.rough = np.maximum(t.rough, k[..., 0] * .95); t.hei -= k[..., 0] * .9; t.mix(np.exp(-(chip - .35) ** 2 / .02) * (chip > .1), (.35, .25, .18), .5, mul=True)      # 封边条：磨掉、崩口露刨花板
    for i in range(11):      # 杯子圈、面汤圈
        x, y, r = g.uniform(.05, 1.95), g.uniform(.12, .62), g.choice([.031, .033, .046, .052]); q = np.hypot(X - x, Y - y); a = np.arctan2(Y - y, X - x); br = C(.55 + .7 * np.sin(a * g.integers(1, 3) + g.random() * 6) + .5 * (mid - .5)); t.mix(np.exp(-((q - r) / .0016) ** 2) * br, g.choice([(.52, .36, .22), (.60, .48, .36), (.45, .30, .20)]), g.uniform(.35, .8), .35, mul=True)
        if i % 4 == 0: t.mix(C((r - q) * 200) * .5 * (.5 + mid), (.82, .72, .6), .5, .4, mul=True)
    for i in range(5):      # 烟头烫：长条焦印，多在前沿
        x = g.uniform(.03, 1.97); y = D - abs(g.normal(.012, .03)) if g.random() < .7 else g.uniform(.2, .7); l, w, a = g.choice([.001, .003, .010, .020]), g.uniform(.0024, .0040), g.normal(1.3, .6); k0 = g.uniform(.45, 1); u = (X - x) * np.cos(a) + (Y - y) * np.sin(a); z = -(X - x) * np.sin(a) + (Y - y) * np.cos(a); q = np.hypot(np.maximum(np.abs(u) - l / 2, 0), z) / w + (fin - .5) * .7; t.mix(C(2.1 - q), (.55, .36, .20), .7, mul=True); t.mix(C(1.25 - q), (.13, .085, .055), .93 * k0, .85, -.35)
    for i in range(5): t.stain(g.uniform(.1, 1.9), g.uniform(.15, .7), g.uniform(.03, .08), g.choice([(.66, .50, .34), (.75, .64, .5)]), g.uniform(.25, .5))
    t.scuff(60, (.08, .77), .12, (.86, .78, .68), .30); t.scuff(26, (.1, .77), .22, (.34, .25, .18), .30)
    for i in range(26): x, y = g.uniform(0, 2), g.uniform(.05, .77); a = g.uniform(0, 6.3); l = g.uniform(.01, .07); t.mix(t._line([(x, y), (x + l * .5 * np.cos(a), y + l * .5 * np.sin(a) + .002), (x + l * np.cos(a), y + l * np.sin(a))], 1), (.90, .82, .70), .7, .6, -.12)
    if v == 'a': t.tape(1.32, .70, .05, .018, .1, .5); t.text(.42, .60, '老六欠我两块', 'shouzha', .012, (.16, .17, .36), .06, alpha=.6); t.text(1.60, .66, 'QAQ', 'shouzha', .014, (.2, .12, .1), -.1, alpha=.55)
    else:
        for i in range(5): P = [(1.18 + .028 * np.sin(a) * (1 - .0 * a), .655 + .022 * np.cos(a)) for a in (2 * i * 2 * np.pi / 5 / 1. * 1., 2 * (i + 1) * 2 * np.pi / 5)]; t.mix(t._line(P, 1.4), (.15, .16, .34), .6)
        t.tape(.30, .64, .045, .016, -.2, .5); t.text(1.52, .70, '下次早点来', 'shouzha', .012, (.18, .18, .34), -.04, alpha=.6)
    t.mix(C(fin * 3 - 2.45) * (.3 + big), (.42, .33, .25), .42, .8); t.save('cafe/tex/seats/desk_' + v)
if __name__ == '__main__':
    for a in sys.argv[1:]: k, v = a.split('_'); globals()[k](v); print(a, 'ok', flush=True)
