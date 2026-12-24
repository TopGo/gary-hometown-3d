"""显示值里的明暗差：ratio.py 图 名:x0,y0,x1,y1 ...（长边 1400 坐标） 第一块当基准；给 sRGB 解码后的档差（相机曲线没去，只能同口径比）"""
import sys, cv2, numpy as np
im = cv2.imread(sys.argv[1]); h, w = im.shape[:2]; s = 1400 / max(h, w); im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA); x = im.astype('f4')[..., ::-1] / 255; L = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); lab = cv2.cvtColor(im.astype('f4') / 255, cv2.COLOR_BGR2LAB); r = None
for a in sys.argv[2:]:
    n, b = a.split(':'); x0, y0, x1, y1 = [int(v) for v in b.split(',')]; Y = np.median(L[y0:y1, x0:x1] @ [.2126, .7152, .0722]); c = im[y0:y1, x0:x1].reshape(-1, 3).mean(0)[::-1]; q = lab[y0:y1, x0:x1].reshape(-1, 3).mean(0); r = r or Y; print(f'  {n:10s} RGB({c[0]:3.0f},{c[1]:3.0f},{c[2]:3.0f}) L*{q[0]:3.0f} a*{q[1]:+5.1f} b*{q[2]:+5.1f}  {np.log2(Y / r):+5.2f} 档')
