"""一秒一帧的路线联系表：pathsheet.py <exr目录> out.jpg [每几帧] [起] [止] [列] [宽]"""
import sys, os, glob, re; sys.path.insert(0, os.path.dirname(__file__))
import exr, numpy as np, cv2; from tonemap import tm
d, out = sys.argv[1:3]; st, a, b, cols, w = [int(x) for x in (sys.argv[3:] + ['30', '1', '99999', '6', '320'][len(sys.argv) - 3:])]
fs = {int(re.search(r'f(\d{5})', f).group(1)): f for f in glob.glob(d + '/f*.exr')}; ks = sorted(k for k in fs if a <= k <= b); pick = []; nxt = a
for k in ks:
    if k >= nxt: pick.append(k); nxt = nxt + st if k < nxt + st else k + st
ims = []
for k in pick:
    im = (tm(exr.read(fs[k])) * 255).astype('u1')[..., ::-1]; im = cv2.resize(im, (w, im.shape[0] * w // im.shape[1]), interpolation=cv2.INTER_AREA).copy(); cv2.putText(im, f'{k} {(k - 1) / 30:.1f}s', (4, 14), 0, .45, (0, 0, 0), 3); cv2.putText(im, f'{k} {(k - 1) / 30:.1f}s', (4, 14), 0, .45, (0, 255, 255), 1); ims.append(im)
h = ims[0].shape[0]; R = -(-len(ims) // cols); S = np.zeros((R * h, cols * w, 3), 'u1')
for i, im in enumerate(ims): S[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = im
cv2.imwrite(out, S, [1, 88]); print(out, len(ims), S.shape)
