"""两只鞋各自的磨损：俯视投影的一张 RGBA（x −.065…+.065，y .155….285），盖在胶头、围条、鞋面上。右脚白灰重、划痕多；左脚划痕少，有一块泥渍和一块深色水印。"""
import numpy as np, cv2, os, math
TB = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + '/../../tex/body'); N = 1024; PX = .130 / N
def lin2s(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def make(side, seed):
    r = np.random.default_rng(seed); f = np.hypot(*np.meshgrid(np.fft.rfftfreq(N, PX), np.fft.fftfreq(N, PX)))
    def fbm(l0, l1, sl=1.): a = np.where((f > 1 / l0) & (f < 1 / l1), np.maximum(f, 1e-6) ** -(sl + 1), 0); z = np.fft.irfft2((r.normal(size=f.shape) + 1j * r.normal(size=f.shape)) * a, s=(N, N)); return (z / z.std()).astype('f4')
    X, Y = np.meshgrid((np.arange(N) + .5) * PX - .065, .155 + (np.arange(N) + .5) * PX); C = np.zeros((N, N, 3), 'f4'); Al = np.zeros((N, N), 'f4'); fine = fbm(.004, .0004, .2); mid = fbm(.02, .002)
    def over(col, a):
        nonlocal C, Al
        a = np.clip(a, 0, 1).astype('f4'); o = a + Al * (1 - a); C[:] = np.where(o[..., None] > 1e-5, (np.asarray(col, 'f4') * a[..., None] + C * (Al * (1 - a))[..., None]) / np.maximum(o, 1e-5)[..., None], C); Al[:] = o
    def blob(x, y, rx, ry, an=0.): c, s = math.cos(an), math.sin(an); u, v = (X - x) * c + (Y - y) * s, -(X - x) * s + (Y - y) * c; return np.exp(-(u / rx) ** 2 - (v / ry) ** 2)
    def scratches(n, xs, ys, ln, an, w, al):
        m = np.zeros((N * 2, N * 2), 'f4')
        for _ in range(n):
            x, y, L, a = r.uniform(*xs), r.uniform(*ys), r.uniform(*ln), r.normal(*an); k = r.normal(0, 14); t = np.linspace(-.5, .5, 14) * L; px = x + t * math.sin(a) + k * t * t * math.cos(a); py = y + t * math.cos(a) - k * t * t * math.sin(a); wt = r.uniform(*w); aa = r.uniform(*al)
            for i in range(13): tp = 1 - abs((i + .5) / 13 * 2 - 1) ** 3; q = np.zeros_like(m) if False else None; cv2.line(m, (int((px[i] + .065) / PX * 2), int((py[i] - .155) / PX * 2)), (int((px[i + 1] + .065) / PX * 2), int((py[i + 1] - .155) / PX * 2)), float(aa * (.35 + .65 * tp)), max(1, int(round(wt / PX * 2))), cv2.LINE_AA)
        return cv2.resize(m, (N, N), interpolation=cv2.INTER_AREA) * np.clip(.75 + .45 * fine, .15, 1)
    sg = 1 if side == 'R' else -1      # 外侧方向
    if side == 'R':
        big = fbm(.05, .008, 1.4); soft = ss(-1.6, 2.0, .55 * big + .35 * mid + .45 * fine); over((.245, .232, .205), soft * (.42 * blob(.010, .264, .030, .014, .25) + .26 * blob(-.022, .250, .018, .011, -.5) + .10 * ss(.236, .250, Y)))
        over((.150, .120, .085), .55 * blob(.036, .236, .010, .007, .6) * ss(-.6, .6, mid) + .30 * blob(.026, .222, .020, .008, .3) * ss(-.5, 1., mid + .3 * fine))
        over((.230, .215, .180), .20 * blob(-.012, .226, .024, .010, -.2) * ss(-.4, 1.4, mid + .4 * fine))
        over((.300, .288, .262), scratches(15, (-.032, .034), (.240, .276), (.006, .022), (.35, .50), (.00022, .00050), (.25, .75)) * ss(.236, .240, Y)); over((.330, .316, .288), scratches(5, (-.026, .030), (.246, .272), (.010, .024), (.55, .35), (.00065, .00105), (.50, .85)) * ss(.236, .240, Y)); over((.290, .278, .252), scratches(11, (.010, .030), (.250, .266), (.005, .013), (1.05, .10), (.00020, .00040), (.25, .65)))
    else:
        over((.215, .185, .140), .34 * blob(-.004, .270, .030, .008) * ss(-.4, 1.2, mid + .4 * fine) + .45 * blob(.030, .246, .013, .009, -.7) * ss(-.3, .9, mid))
        over((.030, .029, .018), .42 * blob(-.022, .206, .013, .011, .4) * ss(-1., .3, mid)); over((.17, .155, .11), .30 * (np.exp(-((blob(-.022, .206, .0145, .0125, .4) - .37) / .05) ** 2)) * ss(-.8, 1., mid))
        over((.34, .33, .30), scratches(6, (-.028, .030), (.244, .274), (.005, .016), (-.6, .35), (.00022, .00045), (.25, .65)) * ss(.236, .240, Y))
    im = np.concatenate([lin2s(C)[..., ::-1], Al[..., None]], -1)[::-1]; cv2.imwrite(f'{TB}/shoe_{side}_wear.png', (np.clip(im, 0, 1) * 255 + .5).astype('u1')); print(side, 'alpha 平均 %.3f 最大 %.2f' % (Al.mean(), Al.max()))
for s, k in (('R', 5), ('L', 9)): make(s, k)
