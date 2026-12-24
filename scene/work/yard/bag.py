"""蛇皮袋上褪了色的印字（内容中性，不是真品牌）：bag_c.png，带透明通道"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
O = ROOT_DIR + '/scene/tex/yard/'; H = '/System/Library/Fonts/STHeiti Medium.ttc'; W, h = 1536, 768; im = Image.new('RGBA', (W, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); F = lambda s: ImageFont.truetype(H, s); R, G = (150, 40, 34, 255), (38, 92, 58, 255)
for cx in (384, 1152):
    d.rounded_rectangle((cx - 230, 170, cx + 230, 640), 18, outline=G, width=9); d.text((cx, 270), '配合饲料', font=F(100), fill=R, anchor='mm'); d.text((cx, 372), '仔猪 · 育肥猪', font=F(44), fill=G, anchor='mm')
    for a in np.linspace(-1.1, 1.1, 9): x, y = cx + 95 * np.sin(a), 520 - 78 * np.cos(a); d.ellipse((x - 11, y - 20, x + 11, y + 20), fill=(188, 146, 52, 255))
    d.line((cx, 560, cx, 450), fill=G, width=8); d.text((cx, 605), '净重 40 公斤', font=F(46), fill=R, anchor='mm')
a = np.array(im).astype('f4'); r = np.random.default_rng(3); n = cv2.resize(r.random((26, 52)).astype('f4'), (W, h), interpolation=cv2.INTER_CUBIC) * .6 + cv2.resize(r.random((192, 384)).astype('f4'), (W, h), interpolation=cv2.INTER_CUBIC) * .4; a[..., 3] *= np.clip((n - .12) * 2.4, .22, 1.); yy, xx = np.mgrid[0:h, 0:W]; a[..., 3] *= .80 + .20 * (((xx // 3) + (yy // 3)) % 2); cv2.imwrite(O + 'bag_c.png', np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3]]).clip(0, 255).astype('u1')); print('bag ok')
