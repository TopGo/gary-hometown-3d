"""props 通用底纹：pl（细颗粒塑料，近白，拿去染色）、finger（亮面塑料：指纹、灰、细划痕，近白）"""
import sys, pathlib; _S = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(_S), str(_S / 'props'), str(_S / 'props/work')]
from lib.paint import *
def fingerprint(t, x, y, r=.008, ang=0., amt=.5, rough=.34):
    """一枚指纹：椭圆里弯的纹路，只动粗糙度和一点点灰"""
    c, q = np.cos(ang), np.sin(ang); u, v = (t.X - x) * c + (t.Y - y) * q, -(t.X - x) * q + (t.Y - y) * c; d = np.hypot(u / r, v / (r * 1.35)); w = .5 + .5 * np.sin((np.hypot(u, (v + r * .5) * .62) + .0004 * t.noise(260, 2)) / .00046 * 6.283 / 1.0); m = C((1 - d) * 3) * (.35 + .65 * w) * C(t.noise(170, 3) * 1.6 - .2); return t.mix(m, None, amt, rough=rough)
def grime(t, f, lo=.45, fine=22.):
    """软边的脏：大块慢慢过渡，里头再碎；别用硬阈值，会变成迷彩"""
    a = C((t.noise(f, 3, .42) - lo) / (1 - lo)) ** 1.6; return a * (.45 + .75 * t.noise(f * fine, 3, .55)) * (.6 + .6 * t.noise(f * 4, 3, .5))
def specks(t, n, r=(.00008, .0003), color=(.6, .57, .5), amt=.7, hei=.01):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n): cv2.circle(m, (int(t.rng.uniform(0, t.W) * 16), int(t.rng.uniform(0, t.H) * 16)), int(max(.5, t.rng.uniform(*r) * t.ppm) * 16), float(t.rng.uniform(.3, 1)), -1, cv2.LINE_AA, 4)
    return t.mix(m, color, amt, rough=.9, hei=hei)
def hairs(t, n, l=(.002, .009), color=(.62, .6, .55), amt=.6):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n):
        x, y, a = t.rng.uniform(0, t.w), t.rng.uniform(0, t.h), t.rng.uniform(0, 6.28); L = t.rng.uniform(*l); P = [(x, y)]
        for _ in range(8): a += t.rng.normal(0, .35); x += np.cos(a) * L / 8; y += np.sin(a) * L / 8; P.append((x, y))
        m = np.maximum(m, t._line(P, 1, t.rng.uniform(.3, .9)))
    return t.mix(m, color, amt, rough=.9)
def scratches(t, n, l=(.004, .03), dark=False, amt=.35, w=1, hei=-.004, rough=.6, curve=.06):
    m = np.zeros((t.H, t.W), 'f4')
    for _ in range(n):
        x, y, a = t.rng.uniform(0, t.w), t.rng.uniform(0, t.h), t.rng.uniform(0, 6.28); L = t.rng.uniform(*l); P = [(x, y)]
        for _ in range(7): a += t.rng.normal(0, curve); x += np.cos(a) * L / 7; y += np.sin(a) * L / 7; P.append((x, y))
        m = np.maximum(m, t._line(P, w, t.rng.uniform(.2, 1)))
    m *= .3 + .7 * t.noise(120, 2); return t.mix(m, (.35, .33, .3) if dark else (1, 1, 1), amt, rough=rough, hei=hei)
if __name__ == '__main__':
    t = Tex(.16, .16, 12800, (.955, .953, .948), .52, 1); t.blotch(.025, 14); g = t.noise(3300, 1, .3); t.hei += (g - .5) * .011 + (t.noise(900, 2) - .5) * .006
    oil = C((t.noise(28, 3, .45) - .56) * 4); t.mix(oil, (.95, .94, .92), .35, rough=.36, mul=True); t.mix(grime(t, 40), (.84, .80, .74), .22, rough=.62, mul=True)
    scratches(t, 90, (.003, .02), amt=.10, rough=.62); scratches(t, 40, (.002, .012), True, .16, rough=.6); specks(t, 260, (.00004, .00014), (.42, .38, .33), .55); t.save('props/tex/pl')
    t = Tex(.12, .12, 8500, (.96, .96, .96), .13, 2); t.mix(C((t.noise(30, 4) - .45) * 2.4), None, .8, rough=.24); [fingerprint(t, *t.rng.uniform(.005, .115, 2), t.rng.uniform(.006, .009), t.rng.uniform(0, 3), .9, .36) for _ in range(13)]
    scratches(t, 130, (.003, .03), amt=.10, rough=.4, hei=-.002); specks(t, 420, (.00004, .00012), (1, 1, 1), .5, .004); hairs(t, 12, (.002, .006), (1, 1, 1), .35); t.save('props/tex/gl')
