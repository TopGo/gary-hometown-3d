#!/usr/bin/env python3
"""把自己的 Blender 脚本（离线模拟、体检）交给云端工作机跑：cloudrun.py 脚本.py 参数… -> 结果解到 scene/tex/hall/（脚本把文件打成 zip 写到 --exr 路径）。用总控的 rp.py 传快照和排队。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, json, hashlib, time, uuid, io, zipfile, urllib.error
R = ROOT_DIR; sys.path.insert(0, R + '/tools'); import rp
def run(script, args, dest=None, extra=()):
    rp.snapshot(); db = json.load(open(rp.S + '/md5.json')); snap = {r: v[1] for r, v in db.items() if r != '_up'}; d = open(script, 'rb').read(); m = hashlib.md5(d).hexdigest(); rp.put('blob/' + m, d); name = 'scene/_job_' + os.path.basename(script); snap[name] = m
    for dst, src in extra: d_ = open(src, 'rb').read(); m_ = hashlib.md5(d_).hexdigest(); rp.put('blob/' + m_, d_); snap[dst] = m_
    b = json.dumps(snap, sort_keys=True).encode(); h = hashlib.md5(b).hexdigest(); rp.put(f'snap/{h}.json', b); i = f'{int(time.time() * 1000)}_hallsim_{uuid.uuid4().hex[:5]}'
    rp.put(f'pvq/{i}.json', json.dumps({'kind': 'preview', 'id': i, 'job': 'pv', 'snap': f'snap/{h}.json', 'script': name, 'argv': args}).encode()); t = time.time()
    while time.time() - t < 1500:
        time.sleep(2)
        try: log = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
        except urllib.error.HTTPError: pass
    else: print('超时'); return
    print('\n'.join(l for l in log.splitlines() if l.strip() and 'WARNING' not in l)[-9000:])
    try: z = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q(f"pv/{i}.exr")}?alt=media').read()
    except urllib.error.HTTPError: print('没有结果文件'); return
    dest = dest or R + '/scene/tex/hall'
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        for n in f.namelist():
            if '/' in n or n.startswith('.'): continue
            open(f'{dest}/{n}', 'wb').write(f.read(n)); print('取回', n, len(f.read(n)))
    print(f'共 {time.time() - t:.0f}s')
if __name__ == '__main__':
    a = sys.argv[1:]; ex = []
    if '--with' in a: k = a.index('--with'); ex = [tuple(x.split('=', 1)) for x in a[k + 1].split(',')]; a = a[:k] + a[k + 2:]
    run(a[0], a[1:], None, ex)          # --with scene/mod_hall.py=本地候选文件
