"""第一人称走一圈的镜头。scene/<处>/walk.json: {"state","light","fov","fps","sec","keys":[[秒,x,y,z, 看x,看y,看z],…],"hand":1}。
`./v2s walkmap cafe` 画俯视路线图检查，顺便报走多快、转多快（走超过 1.5 米每秒、转超过 90 度每秒，看着就不像人）；Blender 里 import 后 frames(d) 拿每帧 (p, look, roll)。"""
import json, sys, os, numpy as np
R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[1])
def smooth(a, s):
    k = np.exp(-.5 * (np.arange(-int(4 * s), int(4 * s) + 1) / s) ** 2); k /= k.sum(); n = len(k) // 2; return np.stack([np.convolve(np.pad(a[:, i], n, mode='edge'), k, 'valid') for i in range(a.shape[1])], 1)
def pink(n, fps, lo, hi, amp, rng, dim=3, slope=1.):
    """人手抖动：lo–hi 赫兹之间按 1/f^slope 衰减的随机晃动，标准差 = amp"""
    m = n + 4 * int(fps); f = np.fft.rfftfreq(m, 1 / fps); k = np.where((f >= lo) & (f <= hi), 1 / np.maximum(f, 1e-3) ** slope, 0); x = np.fft.irfft(np.fft.rfft(rng.normal(size=(m, dim)), axis=0) * k[:, None], n=m, axis=0); return (x / x.std(0) * amp)[2 * int(fps):2 * int(fps) + n]
def frames(d):
    """每帧 (位置, 看向的点, 歪头度数)。hand=1 是正常人手持手机走路，0 是稳定器。步频、落脚的顿、走走停停、转头转过一点再拉回来都在里面。"""
    K = np.array(d['keys'], float); fps = d['fps']; n = int(round(d['sec'] * fps)); t = np.arange(n) / fps; rng = np.random.default_rng(d.get('seed', 5)); H = d.get('hand', 1.); st = d.get('step', .62)
    P = np.stack([np.interp(t, K[:, 0], K[:, i]) for i in (1, 2, 3)], 1); L = np.stack([np.interp(t, K[:, 0], K[:, i]) for i in (4, 5, 6)], 1); P = smooth(P, fps * d.get('smooth', .45)); D = L - P; D /= np.linalg.norm(D, axis=1, keepdims=True)
    A = np.unwrap(np.arctan2(D[:, 0], D[:, 1])); E = np.arcsin(np.clip(D[:, 2], -1, 1)); g = smooth(np.stack([A, E], 1), fps * d.get('turn', .32)); v = np.gradient(g, axis=0) * fps; lag = smooth(v, fps * .16); g = g + H * .07 * (lag - np.roll(lag, int(.28 * fps), 0)) * (np.arange(n) > .28 * fps)[:, None]      # 转头先冲过去一点再收回
    sp = np.linalg.norm(np.gradient(P[:, :2], axis=0), axis=1) * fps; w = np.clip(sp / .55, 0, 1); ph = np.cumsum(sp) / fps / st * np.pi      # ph 每过 π 是一步
    foot = np.abs(np.sin(ph)); jolt = np.exp(-((np.mod(ph, np.pi)) / .55)) * w      # 落脚那一下
    i2 = np.interp(np.arange(n) + H * .9 * np.sin(2 * ph) * w, np.arange(n), np.arange(n)); P = np.stack([np.interp(i2, np.arange(n), P[:, i]) for i in range(3)], 1)      # 一步快一步慢
    R_ = np.stack([np.cos(g[:, 0]), -np.sin(g[:, 0]), np.zeros(n)], 1); F_ = np.stack([np.sin(g[:, 0]), np.cos(g[:, 0]), np.zeros(n)], 1); side = np.sin(ph)
    P = P + H * (np.stack([np.zeros(n), np.zeros(n), (.022 * (foot - .6) - .008 * jolt) * w], 1) + R_ * (.016 * side * w)[:, None] + pink(n, fps, .15, 1.6, .0045, rng) + pink(n, fps, 2., 7., .0007, rng, slope=.6))
    r = pink(n, fps, .15, 2.2, 1., rng, 3, 1.1); q = pink(n, fps, 3., 9., 1., rng, 3, .5); rad = np.radians
    yaw = g[:, 0] + H * rad(.42 * r[:, 0] + .10 * q[:, 0] * (.5 + w) + .30 * side * w); pit = g[:, 1] + H * rad(.38 * r[:, 1] + .10 * q[:, 1] * (.5 + w) - .34 * jolt); roll = H * (.55 * r[:, 2] + .08 * q[:, 2] + .55 * np.sin(ph + .5) * w)
    Q = np.stack([np.sin(yaw) * np.cos(pit), np.cos(yaw) * np.cos(pit), np.sin(pit)], 1); return P, P + Q * 2, roll
if __name__ == '__main__':
    import cv2; st = sys.argv[1]; d = json.load(open(f'{R}/scene/{st}/{sys.argv[2] if len(sys.argv) > 2 else "walk"}.json')); P, L, r = frames(d); sys.path.insert(0, R + '/scene'); b = __import__(st + '.blocks', fromlist=['x']); k = d.get('ppm', 110); ox, oy = d.get('origin', [-.5, -.5]); im = np.full((900, 1300, 3), 255, 'u1'); q = lambda x, y: (int((x - ox) * k), int(900 - (y - oy) * k))
    for A, c in ((b.SHELL, (180, 180, 180)), ({n: v[0] for n, v in b.FURN.items() if d['state'] in v[1].split()}, (200, 150, 90))):
        for n, (x0, y0, z0, x1, y1, z1) in A.items():
            if n in ('floor', 'ceil', 'body', 'eave'): continue
            cv2.rectangle(im, q(x0, y0), q(x1, y1), c, 1); cv2.putText(im, n, q(x0, y0), 0, .3, c, 1)
    for i in range(len(P)):
        cv2.circle(im, q(*P[i][:2]), 1, (0, 0, 255), -1)
        if i % d['fps'] == 0: cv2.line(im, q(*P[i][:2]), q(*(P[i] + (L[i] - P[i]) * .25)[:2]), (0, 0, 255), 2); cv2.putText(im, str(i // d['fps']), q(*P[i][:2]), 0, .5, (0, 0, 0), 1)
    os.makedirs(f'{R}/out', exist_ok=True); cv2.imwrite(f'{R}/out/walkmap_{st}.jpg', im); print(f'{R}/out/walkmap_{st}.jpg','最快', np.round(np.max(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)) * d['fps'], 2), 'm/s  转头最快', np.round(np.degrees(np.max(np.linalg.norm(np.diff((L - P) / 2, axis=0), axis=1))) * d['fps']), '度/秒')
