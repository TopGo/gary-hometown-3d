"""叶子颜色构成：hue.py 图...   只看有颜色的像素（S>25%, V>12%），按色相分段占比；sky=天空(亮且低饱和或蓝)占比"""
import sys, os, cv2, numpy as np; sys.path.insert(0, os.path.dirname(__file__)); from stats import load
print(f"{'':34s} sky%  | 红橙<20° 橙黄20-45 黄45-60 黄绿60-75 绿75-100 深绿100-160 | 叶面 S50 V50 V90  纯色S>95%")
for p in sys.argv[1:]:
    im = load(p); h = cv2.cvtColor(im.astype('f4') / 255, cv2.COLOR_BGR2HSV); H, S, V = h[..., 0], h[..., 1], h[..., 2]; sky = ((V > .72) & (S < .25)) | ((H > 185) & (H < 260) & (V > .45)); L = (S > .25) & (V > .12) & (H < 165) & ~sky; n = max(L.sum(), 1); b = [0, 20, 45, 60, 75, 100, 165]
    q = [((H >= a) & (H < c) & L).sum() / n * 100 for a, c in zip(b, b[1:])]; print(f"{os.path.basename(p)[:34]:34s} {sky.mean()*100:4.0f}  | " + '  '.join(f'{v:6.1f}' for v in q) + f"   | {np.median(S[L])*100:3.0f} {np.median(V[L])*100:3.0f} {np.percentile(V[L],90)*100:3.0f}   {(S[L]>.95).mean()*100:4.1f}")
