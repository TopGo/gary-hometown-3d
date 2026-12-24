"""把院子里用到的 Poly Haven 扫描贴图缩成 1K、8 位灰度，存到自己的贴图目录（离镜头都在三米以外，够用；显存省九成）"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, os, glob, numpy as np
R = ROOT_DIR; O = R + '/scene/tex/yard/ph1k'; os.makedirs(O, exist_ok=True)
for t in ('rusty_painted_metal', 'white_plaster_rough_01', 'wood_table_worn', 'worn_plaster_wall', 'raw_plank_wall', 'rusty_metal_04', 'rusty_metal_02', 'rough_plaster_brick_02', 'weathered_brown_planks', 'rough_wood', 'scuffed_cement'):
    for k in ('diff', 'rough', 'disp'):
        f = [x for e in ('jpg', 'png') for x in glob.glob(f'{R}/assets/ph/tex/{t}/{k}.{e}')]
        if not f: continue
        im = cv2.imread(f[0], cv2.IMREAD_UNCHANGED).astype('f4'); im /= 65535. if im.max() > 255 else 255.
        if k != 'diff' and im.ndim == 3: im = im[..., 0]
        im = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA)
        if k == 'disp': lo, hi = np.percentile(im, .1), np.percentile(im, 99.9); im = np.clip((im - lo) / (hi - lo), 0, 1)
        cv2.imwrite(f'{O}/{t}_{k}.jpg', (im[..., :3] if im.ndim == 3 else im) * 255, [cv2.IMWRITE_JPEG_QUALITY, 93])
print(len(os.listdir(O)))
