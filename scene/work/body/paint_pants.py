"""裤腿贴图：洗旧的藏青棉布工装裤。横向 U = 绕圈（0=外侧缝，.25=正前，.5=内侧缝，.75=后面），纵向 V = 离裤脚 h/HT。
折痕发白的位置来自布料模拟站定时的真实凸棱（encode 时存的 ridge 图），所以发白和褶对得上。输出 col.jpg（颜色）、hgt.png（16 位高度）。"""
import numpy as np, cv2, sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__)); TB = os.path.normpath(HERE + '/../../tex/body'); HT = .90; N = 2048
def lin2s(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
TW = dict(L=.150, R=.135)          # 洗久了裤腿会拧：外侧缝往前转了几厘米
def make(side, seed):
    rg = np.random.default_rng(seed); d = np.load(f'{TB}/pants_{side}.npz'); C0 = float(np.interp(.25, d['h'], d['C'])); du = C0 / N; dv = HT / N
    fu, fv = np.fft.rfftfreq(N, du), np.fft.fftfreq(N, dv); FU, FV = np.meshgrid(fu, fv)
    def fbm(lam0, lam1, slope=1.0, au=1., av=1.):        # 波长 lam0…lam1（米）的随机场；au/av 拉长
        f = np.hypot(FU * au, FV * av); a = np.where((f > 1 / lam0) & (f < 1 / lam1), np.maximum(f, 1e-6) ** -(slope + 1), 0); z = np.fft.irfft2((rg.normal(size=f.shape) + 1j * rg.normal(size=f.shape)) * a, s=(N, N)); return (z / z.std()).astype('f4')
    U = (np.arange(N) + .5) / N; h = ((np.arange(N) + .5) / N * HT).astype('f4'); Cc = np.interp(h, d['h'], d['C']).astype('f4'); tw_ = TW[side]; uo = ((U - tw_ + .5) % 1 - .5)[None] * Cc[:, None]; ui = ((U - tw_ - .5 + .5) % 1 - .5)[None] * Cc[:, None]; uf = ((U - .25 + .5) % 1 - .5)[None] * Cc[:, None]; ub = ((U - .75 + .5) % 1 - .5)[None] * Cc[:, None]; H = np.broadcast_to(h[:, None], (N, N))       # 离外侧缝 / 内侧缝 / 正前 / 正后的弧长
    uo, ui, uf, ub = [q.astype('f4') for q in (uo, ui, uf, ub)]
    # 模拟出来的凸棱、凹沟（列绕圈、行沿腿）→ 贴图分辨率
    R = d['ridge']; nr, nc = R.shape; yi = np.interp(h, d['h'], np.arange(nr)); xi = U * nc; R2 = np.concatenate([R, R[:, :2]], 1).astype('f4'); mx, my = np.meshgrid(xi.astype('f4'), yi.astype('f4')); rid = cv2.remap(R2, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); rid = cv2.GaussianBlur(rid, (0, 0), 3); pos_, neg = np.clip(rid, 0, None), np.clip(-rid, 0, None)
    n1, n2, n3, n4 = fbm(.20, .03), fbm(.05, .004), fbm(.012, .001, .6), fbm(.004, .0006, .2)
    # 细折痕：随机场零线附近的窄棱
    def lines(lam, w, mask, au=1., av=1.): f = fbm(lam, lam / 6, 1.6, au, av); g = np.hypot(np.gradient(f, axis=1) / du, np.gradient(f, axis=0) / dv); return np.exp(-(f / (g * w + 1e-6)) ** 2) * mask
    ank = np.exp(-((H - .10) / .085) ** 2); knee = np.exp(-((H - .60) / .11) ** 2); back = np.exp(-(ub / .07) ** 2)
    m1 = ss(.1, 1.2, fbm(.06, .015)) ; cr = lines(.055, .0011, m1 * (.35 + .9 * ank + .5 * knee), 1.7, .8) + .7 * lines(.030, .0008, ss(.2, 1.3, fbm(.05, .012)) * (.25 + .8 * ank + .6 * knee * back), 1.5, .8); cr = np.clip(cr, 0, 1.2)
    # ---- 褪色 ----
    F = .20 + .055 * n1 + .060 * n2 + .045 * n3 + .13 * np.exp(-(uf / .065) ** 2) * ss(.12, .30, H) + .46 * np.exp(-(uf / .075) ** 2) * np.exp(-((H - .60) / .13) ** 2) * ss(-.7, 1.5, fbm(.085, .018, 1.4)) * (.75 + .25 * n2) + .06 * fbm(.6, .02, .9, 1., .08)
    F += .36 * np.clip(pos_, 0, 1.3) ** 1.15 * (.70 + .30 * n2 + .12 * n3) + .46 * cr * (.8 + .3 * n3); F -= .15 * np.clip(neg, 0, 1.5)
    hgt = .00022 * cr + .00010 * n2 + .00004 * n3
    # 外侧缝：包缝压双线；内侧缝同样；缝子一鼓一鼓的
    stm = np.zeros((N, N), 'f4'); wob = cv2.GaussianBlur(fbm(.5, .02).astype('f4'), (0, 0), 8)[:, :1] * .0006
    def seam(u, s, amp):
        nonlocal F, hgt, stm
        x = u * s + wob; ph = np.cumsum(1 / np.interp(np.arange(N), np.linspace(0, N, 24), rg.uniform(.0085, .0150, 24))) * dv; pk = .5 + .5 * np.sin(2 * math.pi * (ph[:, None] + x * 22)); pk = pk ** 1.6 * np.exp(-((x - .005) / .0085) ** 2); lay = ss(-.0012, .0000, x) * (1 - ss(.0098, .0110, x)); hgt += lay * .00055 + pk * .00062 * amp; F += lay * .07 + amp * .55 * pk * (.7 + .4 * n2) * lay + .20 * amp * pk * (1 - lay) + .30 * np.exp(-((x - .0002) / .0009) ** 2) + .16 * np.exp(-((x - .0104) / .0009) ** 2)
        for x0 in (.0022, .0083):
            q = (H / .0031 + rg.uniform()) % 1; dash = ss(.02, .14, q) * (1 - ss(.80, .93, q)); ln = np.exp(-((x - x0) / .00036) ** 2); stm[:] = np.maximum(stm, ln * dash); hgt += -.00030 * np.exp(-((x - x0) / .00085) ** 2) + .00042 * ln * dash
    seam(uo, 1., 1.0); seam(ui, -1., .8)
    # 裤脚：折边 1.7 厘米、压一道线，斜着一棱一棱（洗出来的麻花纹）
    hs = .0165 + .0006 * cv2.GaussianBlur(fbm(.3, .03).astype('f4'), (0, 0), 6)[:1]; hem = 1 - ss(-.0006, .0010, H - hs - .0012); hw = Cc[0]; nrp = int(hw / .0118); jit = np.interp(U, np.linspace(0, 1, 40), np.cumsum(rg.normal(0, .06, 40)), period=None)[None]; rp = .5 + .5 * np.sin(2 * math.pi * (U[None] * nrp + jit * 3 + H / .021)); rp = rp ** 1.7 * hem; hgt += hem * .00070 + rp * .00075; F += hem * .05 + .60 * rp * (.65 + .45 * n2) - .10 * hem * (1 - rp)
    q = (U[None] * int(hw / .0031)) % 1; dash = ss(.02, .14, q) * (1 - ss(.80, .93, q)); ln = np.exp(-((H - hs) / .00042) ** 2); stm = np.maximum(stm, ln * dash); hgt += -.00035 * np.exp(-((H - hs) / .0009) ** 2) + .00045 * ln * dash
    edge = np.exp(-(H / (.0017 + .0007 * np.clip(n2, -1, 2))) ** 2); F += 1.0 * edge * (.7 + .3 * n3) + .25 * np.exp(-((H - hs - .0016) / .0008) ** 2)
    F = np.clip(F, 0, 1.25)
    # ---- 布纹：斜纹 + 粗细不匀的纱 ----
    tw = np.sin(2 * math.pi * (U[None] * round(Cc[0] / .00098) + H / .00155) + .9 * fbm(.02, .002)); ysl = fbm(.10, .0006, .15, 1., .02); xsl = fbm(.10, .0006, .15, .02, 1.); hgt += .000045 * tw
    # 右腿多半在自己身子的影子里，又蹭过灰，底色亮一档，背光处才看得出布纹（手机后期会把 0.008 以下压成死黑）
    K = dict(L=((.0275, .0305, .0340), (.0390, .0430, .0475), (.0760, .0820, .0875), .13), R=((.0450, .0476, .0502), (.0605, .0637, .0668), (.1000, .1050, .1090), .24))[side]; base, fade, white = [np.array(q, 'f4') for q in K[:3]]; f1 = np.clip(F / .62, 0, 1)[..., None]; f2 = np.clip((F - .62) / .60, 0, 1)[..., None]; col = base * (1 - f1) + fade * f1; col = col * (1 - f2) + white * f2
    n5 = fbm(.0055, .0011, .1); col *= (1 + .17 * tw * (1 - .4 * f1[..., 0]) + .15 * ysl + .11 * xsl + .10 * n4 + .16 * n5)[..., None]; col *= (1 + .05 * n1)[..., None]; warm = ss(-.6, 2., fbm(.25, .03))[..., None] * .12; col = col * (1 - warm) + col * np.array([1.10, 1.0, .86], 'f4') * warm
    st = np.array([.125, .108, .078], 'f4') * (1 + .25 * n3[..., None]); wear = ss(-.4, 1.8, fbm(.05, .004))[..., None]; col = col * (1 - stm[..., None] * (.92 - .45 * wear)) + st * stm[..., None] * (.92 - .45 * wear); shd = np.exp(-((H - hs - .0008) / .0008) ** 2) * .25; col *= (1 - shd)[..., None]
    # ---- 灰和泥 ----
    dustf = ss(-.2, 1.9, .55 * n1 + .5 * n2 + .35 * n3 + 1.35 * np.exp(-H / .055) + .35 * back * np.exp(-H / .10) - .55); dust = np.array([.092, .080, .063], 'f4') * (1.75 if side == 'R' else 1.); lint = ss(.9, 2.6, .6 * n4 + .75 * n5 + .35 * n2); a = np.clip(dustf * (K[3] + .46 * np.exp(-H / .035) + .10 * np.exp(-H / .14)) + .34 * lint, 0, .8)[..., None]; col = col * (1 - a) + dust * a
    h0 = .010 + .024 * back + .010 * np.clip(fbm(.18, .05), -1, 2) + .004 * n2; mud = ss(-.25, .35, (h0 - H) / .010 + .55 * n2 + .45 * n3); mc = np.array([.115, .091, .065], 'f4')[None, None] * (1 + .22 * n2 + .18 * n3)[..., None]; wet = ss(.4, 1.6, fbm(.05, .006))[..., None]; mc = mc * (1 - .45 * wet); am = (mud * (.62 + .25 * np.clip(n3, -1, 1)))[..., None]; am = np.clip(am, 0, .92); col = col * (1 - am) + mc * am; hgt += .00045 * mud * np.clip(.5 + .4 * n3 + .3 * n4, 0, 1.5)
    spl = np.zeros((N, N), 'f4')
    def drop(u0, h0_, r, el=1., an=0.):
        cx, cy = u0 % 1 * N, h0_ / HT * N; R_ = int(r * 2.2 / du) + 3; y0, y1 = max(0, int(cy) - R_), min(N, int(cy) + R_); 
        if y1 <= y0: return
        xs = np.arange(int(cx) - R_, int(cx) + R_); X, Y = np.meshgrid((xs - cx) * du, (np.arange(y0, y1) - cy) * dv); a_, b_ = X * math.cos(an) + Y * math.sin(an), (-X * math.sin(an) + Y * math.cos(an)) / el; ph = np.arctan2(b_, a_); rr = r * (1 + .16 * np.sin(ph * 3 + rg.uniform(0, 6)) + .10 * np.sin(ph * 5 + rg.uniform(0, 6)) + .07 * np.sin(ph * 9 + rg.uniform(0, 6))); m_ = 1 - ss(-.00035, .00035, np.hypot(a_, b_) - rr); ix = xs % N; spl[y0:y1, ix] = np.maximum(spl[y0:y1, ix], m_ * rg.uniform(.45, 1.))
    for _ in range(80): drop(.75 + rg.normal(0, .11), abs(rg.normal(0, .13)) + .015, .0006 + .0022 * rg.pareto(3.2), rg.uniform(1, 1.7), rg.normal(1.57, .5))
    for _ in range(26): drop(.25 + rg.normal(0, .16), abs(rg.normal(0, .12)) + .012, .0005 + .0016 * rg.pareto(3.2), rg.uniform(1, 1.5), rg.uniform(0, 3.1))
    sc = np.array([.180, .146, .104], 'f4') * (1 + .2 * n3[..., None]); al = (spl * .85)[..., None]; col = col * (1 - al) + sc * al; hgt += .0003 * spl
    hgt = np.clip((hgt + .001) / .004, 0, 1); cv2.imwrite(f'{TB}/pants_{side}_col.jpg', (lin2s(col)[::-1, :, ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 94]); cv2.imwrite(f'{TB}/pants_{side}_hgt.png', (hgt[::-1] * 65535).astype('u2')); print(side, 'col 平均', col.mean((0, 1)).round(3), 'F', np.percentile(F, [5, 50, 95]).round(2), 'hgt', np.percentile(hgt, [1, 50, 99]).round(3))
if __name__ == '__main__':
    for s, k in (('L', 21), ('R', 34)):
        if len(sys.argv) < 2 or s in sys.argv[1]: make(s, k)
