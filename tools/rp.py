#!/usr/bin/env python3
"""云端预览客户端：把本地 scene/ tools/ assets/ 的当前快照交给云端显卡搭场景渲一张，取回 jpg。参数和 ./bl preview 一样。由 ./bl cloud、./bl cloudshots、./bl sh 调用。"""
import sys, os, json, hashlib, time, urllib.request, urllib.error, urllib.parse, subprocess, fcntl, uuid
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + '/cloud'); import config as C
C.check(); B, G = C.BUCKET, C.GCLOUD; API = 'https://storage.googleapis.com'; S = R + '/cloud/.sync'; os.makedirs(S, exist_ok=True)
q = lambda s: urllib.parse.quote(s, safe='')
def tok():
    p = S + '/token'
    with open(S + '/token.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(p) or time.time() - os.path.getmtime(p) > 600:
            t = subprocess.run([G, 'auth', 'print-access-token'], capture_output=True, text=True, check=True).stdout.strip(); fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600); os.write(fd, t.encode()); os.close(fd)
    return open(p).read()
def req(m, u, data=None, tries=5):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, data=data, method=m, headers={'Authorization': 'Bearer ' + tok(), 'Content-Type': 'application/octet-stream'}), timeout=300)
        except urllib.error.HTTPError as e:
            if e.code == 404: raise
            if e.code == 401:      # 令牌过期：删掉缓存马上重取
                try:
                    if time.time() - os.path.getmtime(S + '/token') > 20: os.remove(S + '/token')
                except OSError: pass
            err = e
        except Exception as e: err = e
        time.sleep(1 + 2 * k)
    raise err
def put(o, d): req('POST', f'{API}/upload/storage/v1/b/{B}/o?uploadType=media&name={q(o)}', d)
def snapshot(mods=None):
    db = S + '/md5.json'
    with open(S + '/sync.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); old = json.load(open(db)) if os.path.exists(db) else {}; up = set(old.get('_up', [])); snap = {}; new = {}
        for top in ('scene', 'tools', 'post', 'assets/ph'):
            for d, ds, fs in os.walk(f'{R}/{top}'):
                ds[:] = [x for x in ds if x not in ('shots', 'notes', '__pycache__', 'work', 'src', 'briefs', 'raw', 'samples') and not x.startswith('.')]
                for f in fs:
                    if f.startswith('.') or f.endswith(('.part', '.blend1', '.orig', '.psd', '.log', '.md')): continue
                    p = f'{d}/{f}'; st = os.stat(p); r = os.path.relpath(p, R); k = [st.st_mtime_ns, st.st_size]
                    if r in old and old[r][0] == k: m = old[r][1]
                    else: m = hashlib.md5(open(p, 'rb').read()).hexdigest()
                    new[r] = [k, m]; snap[r] = m
        for r in ('audio/mix.wav',):      # 合声音用的定稿混音
            if os.path.exists(f'{R}/{r}'): snap[r] = hashlib.md5(open(f'{R}/{r}', 'rb').read()).hexdigest()
        todo = {m: r for r, m in snap.items() if m not in up}
        if todo:
            if sum(os.path.getsize(f'{R}/{r}') for r in todo.values()) > 5e7: print(f'首次上传 {len(todo)} 个文件…', file=sys.stderr)
            with ThreadPoolExecutor(12) as ex: list(ex.map(lambda mr: put('blob/' + mr[0], open(f'{R}/{mr[1]}', 'rb').read()), todo.items()))
            up |= set(todo)
        new['_up'] = sorted(up); json.dump(new, open(db + '.tmp', 'w')); os.replace(db + '.tmp', db)
    b = json.dumps(snap, sort_keys=True).encode(); h = hashlib.md5(b).hexdigest(); 
    if not os.path.exists(f'{S}/snap_{h}'): put(f'snap/{h}.json', b); open(f'{S}/snap_{h}', 'w').close()
    return f'snap/{h}.json'
def main(argv):
    out = argv[argv.index('--out') + 1]; ev = argv[argv.index('--ev') + 1] if '--ev' in argv else '0'; keep = None
    if '--exr' in argv: i = argv.index('--exr'); keep = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    t0 = time.time(); snap = snapshot(); who = (argv[argv.index('--mods') + 1] if '--mods' in argv else 'x').split(',')[-1]; i = f'{int(time.time() * 1000)}_{who}_{uuid.uuid4().hex[:5]}'
    put(f'pvq/{i}.json', json.dumps({'kind': 'preview', 'id': i, 'job': 'pv', 'snap': snap, 'script': 'tools/preview.py', 'argv': argv}).encode())
    w = 0
    while True:
        time.sleep(1.5); w += 1
        try: log = req('GET', f'{API}/storage/v1/b/{B}/o/{q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
        except urllib.error.HTTPError: pass
        if w % 60 == 0: print(f'等云端 {w * 1.5:.0f}s…', file=sys.stderr)
        if w * 1.5 > 540: print('等了 9 分钟还没出图：看 cloud/farm.py ls 有没有工作机在跑，或改用 ./bl preview（本机排队）'); sys.exit(4)
    bad = [l for l in log.splitlines() if l.startswith(('BUILD', 'OBJECTS', 'RENDER', 'SYNC', 'AGENT', 'NOTE')) or 'Error' in l or 'Traceback' in l or l.strip().startswith('File "')]
    print('\n'.join(bad[:30]))
    try: d = req('GET', f'{API}/storage/v1/b/{B}/o/{q(f"pv/{i}.exr")}?alt=media').read()
    except urllib.error.HTTPError: print('没出图，日志末尾：\n' + '\n'.join(log.splitlines()[-25:])); sys.exit(3)
    e = keep or f'/tmp/rp_{i}.exr'; os.makedirs(os.path.dirname(os.path.abspath(e)), exist_ok=True); open(e, 'wb').write(d); subprocess.run([sys.executable, R + '/tools/tonemap.py', e, out, ev], check=True)
    if not keep: os.remove(e)
    print(f'共 {time.time() - t0:.0f}s')
def shots(argv):
    """总装后渲一组帧：shots --frames 1,60,300 --out 目录 [--mods …] [--res 960x540] [--spp 64] [--save 名.blend]；出 EXR 和 jpg 到目录。--split N 拆成 N 个任务并行"""
    d = argv[argv.index('--out') + 1]; os.makedirs(d, exist_ok=True); fr = argv[argv.index('--frames') + 1].split(','); n = int(argv[argv.index('--split') + 1]) if '--split' in argv else 1; ev = argv[argv.index('--ev') + 1] if '--ev' in argv else '0'
    rest = [x for i, x in enumerate(argv) if x not in ('--out', '--frames', '--split') and (i == 0 or argv[i - 1] not in ('--out', '--frames', '--split'))]; snap = snapshot(); ids = []; t0 = time.time()
    for k in range(min(n, len(fr))):
        f = fr[k::n]; i = f'{int(time.time() * 1000)}_shots{k}_{uuid.uuid4().hex[:5]}'; ids.append((i, f))
        put(f'pvq/{i}.json', json.dumps({'kind': 'preview', 'id': i, 'job': 'pv', 'snap': snap, 'script': 'tools/shots.py', 'argv': rest + ['--frames', ','.join(f)]}).encode())
    def one(x):
        i, f = x
        while time.time() - t0 < 3000:
            time.sleep(2)
            try: log = req('GET', f'{API}/storage/v1/b/{B}/o/{q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
            except urllib.error.HTTPError: pass
        else: return i + ' 超时'
        for k in f:
            o = f'pv/{i}.exr' if len(f) == 1 else f'pv/{i}_{int(k):05d}.exr'
            try: e = f'{d}/f{int(k):05d}.exr'; open(e, 'wb').write(req('GET', f'{API}/storage/v1/b/{B}/o/{q(o)}?alt=media').read()); subprocess.run([sys.executable, R + '/tools/tonemap.py', e, e[:-4] + '.jpg', ev], check=True, stdout=subprocess.DEVNULL)
            except urllib.error.HTTPError: print('缺', k)
        open(f'{d}/{i}.log', 'w').write(log); return '\n'.join([l for l in log.splitlines() if l.startswith(('BUILD', 'NOTE', 'RENDER', 'SYNC', 'AGENT')) or 'Error' in l or l.strip().startswith('File "')][:60]) or log[-1500:]
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(one, ids): print(r, flush=True)
    print(f'共 {time.time() - t0:.0f}s →', d)
def sh(argv):
    """在云端机器上跑一条命令：sh '命令' [本地目录]。命令里 $OUT 是产物目录（跑完取回），$GS pull out/xx/ $DATA/xx 拉存储桶里的渲染帧，$DATA 在同一台机器上会留着"""
    cmd = argv[0]; d = argv[1] if len(argv) > 1 else f'{R}/render/sh'; i = f'{int(time.time() * 1000)}_sh_{uuid.uuid4().hex[:5]}'; t0 = time.time()
    put(f'pvq/{i}.json', json.dumps({'kind': 'sh', 'id': i, 'job': 'pv', 'snap': snapshot(), 'cmd': cmd}).encode())
    while True:
        time.sleep(2)
        try: log = req('GET', f'{API}/storage/v1/b/{B}/o/{q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
        except urllib.error.HTTPError: pass
    print(log[-4000:]); os.makedirs(d, exist_ok=True); its = json.load(req('GET', f'{API}/storage/v1/b/{B}/o?prefix={q(f"pv/{i}/")}&maxResults=1000')).get('items', [])
    def one(x): p = f"{d}/{x['name'][len(f'pv/{i}/'):]}"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(req('GET', f"{API}/storage/v1/b/{B}/o/{q(x['name'])}?alt=media").read()); return p
    with ThreadPoolExecutor(8) as ex: print('\n'.join(ex.map(one, its)))
    print(f'共 {time.time() - t0:.0f}s')
if __name__ == '__main__' and sys.argv[1:2] == ['sh']: sh(sys.argv[2:]); sys.exit()
if __name__ == '__main__': shots(sys.argv[2:]) if sys.argv[1:2] == ['shots'] else main(sys.argv[1:])
