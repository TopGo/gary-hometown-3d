"""云端跑：下载扫描图 → 转 npy → 合成。bake_run.py [--what test|all] [--rect x0,x1,y0,y1 --w 宽] --exr 输出.zip"""
import sys, os, time, zipfile, json, urllib.request, threading; from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); T0 = time.time(); import numpy as np
W = '/tmp/w/gscan2'; os.makedirs(W, exist_ok=True); os.environ['GSCAN'] = W
import argparse; ap = argparse.ArgumentParser(); ap.add_argument('--what', default='test'); ap.add_argument('--rect', default='-1.3,1.9,-5.8,-4.0'); ap.add_argument('--w', type=int, default=1600); ap.add_argument('--job', default='geo'); ap.add_argument('--exr'); a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
import OpenImageIO as oiio
UA = {'User-Agent': 'Mozilla/5.0'}
N = 'forest_ground_04 brown_mud_dry grass_path_3 dirt forest_ground_06 farm_soil concrete_floor_02 scuffed_cement granular_concrete dirty_concrete concrete_floor_worn_02 concrete_moss'.split()
def area(im, s):
    f = im.shape[0] // s; return im[:s * f, :s * f].reshape(s, f, s, f, -1).mean((1, 3)).squeeze()
def fetch(n):
    if os.path.exists(f'{W}/{n}.ok'): return
    try: os.mkdir(f'{W}/{n}.lock')
    except FileExistsError:                     # 同一台机器上别的任务正在下
        for _ in range(240):
            if os.path.exists(f'{W}/{n}.ok'): return
            time.sleep(.5)
    fs = json.loads(urllib.request.urlopen(urllib.request.Request(f'https://api.polyhaven.com/files/{n}', headers=UA), timeout=60).read())
    for k, s in (('Diffuse', 'diff'), ('Displacement', 'disp')):
        g = fs[k]['4k'] if '4k' in fs[k] else fs[k]['2k']; e = 'png' if s == 'disp' and 'png' in g else 'jpg'; p = f'{W}/{n}_{s}.{e}'; open(p, 'wb').write(urllib.request.urlopen(urllib.request.Request(g[e]['url'], headers=UA), timeout=120).read())
        im = oiio.ImageInput.open(p); d = im.read_image(0, 0, 0, 3 if s == 'diff' else 1, 'uint8' if s == 'diff' else 'uint16'); im.close(); d = np.asarray(d)
        if s == 'disp': d = d.reshape(d.shape[0], d.shape[1]); f = d.astype('f4'); m, q = f.mean(), f.std() + 1e-6
        for z in (2048, 1024, 512, 256):
            o = area(d.astype('f4'), z) if d.shape[0] != z else d.astype('f4'); np.save(f'{W}/{n}_{s}_{z}.npy', np.clip(o + .5, 0, 255).astype('u1') if s == 'diff' else np.clip((o - m) / q * 4000 + 32768, 0, 65535).astype('u2'))
        os.remove(p)
    open(f'{W}/{n}.ok', 'w').close()
with ThreadPoolExecutor(6) as ex: list(ex.map(fetch, N))
print('取图', round(time.time() - T0, 1), 's  核', os.cpu_count(), flush=True)
from surf import *; from compose import *
def save(z, name, a, q=93):
    a = np.ascontiguousarray(a); a = a[..., None] if a.ndim == 2 else a; p = f'/tmp/w/{os.getpid()}_{name}'; o = oiio.ImageOutput.create(p); sp = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], 'uint16' if a.dtype == np.uint16 else 'uint8'); sp.attribute('oiio:ColorSpace', 'Linear' if a.shape[2] == 1 else 'sRGB')
    if name.endswith('.jpg'): sp.attribute('compression', f'jpeg:{q}')
    o.open(p, sp); o.write_image(a); o.close(); z.write(p, name); os.remove(p)
u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype('u1')
nt = max(2, os.cpu_count() - 1); z = zipfile.ZipFile(a.exr, 'w', zipfile.ZIP_STORED)
if a.what == 'test':
    x0, x1, y0, y1 = [float(k) for k in a.rect.split(',')]; r = Reg(x0, x1, y0, y1, a.w, int(round(a.w * (y1 - y0) / (x1 - x0)))); o = blocks(r, nt=nt); save(z, 'col.jpg', u8(srgb(o['col']))); save(z, 'lit.jpg', u8(srgb(relit(o['col'], o['h'], r.px) * 1.5))); print('h', o['h'].min(), o['h'].max())
else:
    import bake_out; bake_out.run(z, save, u8, nt, a.job)
z.close(); print('完成', round(time.time() - T0, 1), 's', flush=True)
