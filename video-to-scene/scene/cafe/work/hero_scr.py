"""B 座的屏幕：拿 seats 画的 scr_01 压成AI 画面那种网页的白蓝、偏冷、不艳 → tex/hero/scr_b.jpg"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
a = cv2.imread(f'{R}/scene/cafe/tex/seats/scr_01.jpg').astype('f4') / 255; a = a[..., ::-1]; g = a.mean(2, keepdims=True); s = a.max(2, keepdims=True) - a.min(2, keepdims=True); warm = C((a[..., :1] - a[..., 2:]) * 3); k = .62 - .22 * warm; b = g + (a - g) * k; b = b * np.array((.80, .925, 1.), 'f4'); hi = C((b.mean(2, keepdims=True) - .55) / .45); b = b * (1 - .16 * hi); h, w = b.shape[:2]; y = np.linspace(0, 1, h)[:, None, None]; b = b * (1.02 - .10 * y); cv2.imwrite(f'{R}/scene/cafe/tex/hero/scr_b.jpg', (C(b)[..., ::-1] * 255 + .5).astype('u1'), Q); print(b.mean((0, 1)))
