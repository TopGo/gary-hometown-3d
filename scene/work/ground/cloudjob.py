#!/usr/bin/env python3
"""把一个只用 numpy 的脚本交给云端工作机跑（和 ./bl cloud 同一条队列、同一个快照），取回它写的 zip。
cloudjob.py 输出目录 脚本.py 参数…     脚本最后两个参数是 --exr 输出路径，把结果打成 zip 写到那里。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, shutil, json, time, uuid, zipfile, io, urllib.error, glob
R = ROOT_DIR; sys.path.insert(0, R + '/tools'); import rp
H = os.path.dirname(os.path.abspath(__file__)); BK = R + '/scene/tex/ground/_bake'; os.makedirs(BK, exist_ok=True)
for f in glob.glob(H + '/*.py'):
    if os.path.basename(f) in ('cloudjob.py', 'check.py', 'prep.py'): continue
    d = BK + '/' + os.path.basename(f)
    if not os.path.exists(d) or open(d).read() != open(f).read(): shutil.copyfile(f, d)
out, script, argv = sys.argv[1], sys.argv[2], sys.argv[3:]; t0 = time.time(); snap = rp.snapshot(); i = f'{int(time.time() * 1000)}_gbake_{uuid.uuid4().hex[:5]}'
rp.put(f'pvq/{i}.json', json.dumps({'kind': 'preview', 'id': i, 'job': 'pv', 'snap': snap, 'script': 'scene/tex/ground/_bake/' + script, 'argv': argv}).encode()); print('已提交', i, f'{time.time() - t0:.0f}s', flush=True)
while True:
    time.sleep(2)
    try: log = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
    except urllib.error.HTTPError: pass
    if time.time() - t0 > 1500: print('等太久'); sys.exit(4)
print('\n'.join(l for l in log.splitlines() if l.strip() and not l.startswith(('Blender 5', 'Read prefs')))[-3500:])
try: d = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q(f"pv/{i}.exr")}?alt=media').read()
except urllib.error.HTTPError: print('没有结果'); sys.exit(3)
os.makedirs(out, exist_ok=True); z = zipfile.ZipFile(io.BytesIO(d)); z.extractall(out); print([(n.filename, n.file_size) for n in z.infolist()], f'共 {time.time() - t0:.0f}s')
