"""云端渲染代理。从 gs://桶/pvq/ 领任务（删掉队列对象=领到，天然互斥），跑 Blender，结果传回 out/<job>/。
任务 json：{"job":"名字","blend":"scenes/x.blend","script":"code/render_task.py","frames":[1,2,3],"args":{...}}
blend 可以是 .blend，也可以是 .tar（解开后第一个 .blend）。空闲 IDLE 秒没活就退出，机器自动释放。"""
import os, sys, json, time, subprocess, urllib.request, urllib.error, urllib.parse, socket, threading, glob, shutil
B = os.environ['BUCKET']; IDLE = int(os.environ.get('IDLE', '900')); QUEUE = os.environ.get('QUEUE', 'pvq')
os.environ['LD_LIBRARY_PATH'] = '/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:' + os.environ.get('LD_LIBRARY_PATH', '')   # Vertex 把显卡驱动库挂在这里，不加 Blender 认不到显卡
API = 'https://storage.googleapis.com'; _t = [0, '']; W = '/tmp/w'; os.makedirs(W, exist_ok=True)
NAME = os.environ.get('CLOUD_ML_JOB_ID', socket.gethostname()) + '-' + os.environ.get('WNAME', '')
def tok():
    if time.time() > _t[0]:
        r = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token', headers={'Metadata-Flavor': 'Google'})
        d = json.load(urllib.request.urlopen(r, timeout=20)); _t[0] = time.time() + d['expires_in'] - 300; _t[1] = d['access_token']
    return _t[1]
def req(m, u, data=None, h=None, tries=5):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, data=data, method=m, headers={'Authorization': 'Bearer ' + tok(), **(h or {})}), timeout=300)
        except urllib.error.HTTPError as e:
            if e.code in (404, 412): raise
            err = e
        except Exception as e: err = e
        time.sleep(1.5 * 2 ** k)
    raise err
q = lambda s: urllib.parse.quote(s, safe='')
def ls(p):
    out = []; pt = ''
    while True:
        d = json.load(req('GET', f'{API}/storage/v1/b/{B}/o?prefix={q(p)}&maxResults=1000' + (f'&pageToken={pt}' if pt else ''))); out += d.get('items', []); pt = d.get('nextPageToken')
        if not pt: return out
def get(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.{threading.get_ident()}.{time.time_ns()}.part'
    with req('GET', f'{API}/storage/v1/b/{B}/o/{q(o)}?alt=media') as r, open(tmp, 'wb') as f: shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, p); return p
def put(o, data): 
    if isinstance(data, str) and os.path.exists(data): data = open(data, 'rb').read()
    elif isinstance(data, str): data = data.encode()
    req('POST', f'{API}/upload/storage/v1/b/{B}/o?uploadType=media&name={q(o)}', data, {'Content-Type': 'application/octet-stream'})
def meta(o): return json.load(req('GET', f'{API}/storage/v1/b/{B}/o/{q(o)}'))
CL = threading.Lock()
def cached(o):
    with CL: return _cached(o)
def _cached(o):
    g = meta(o)['generation']; p = f'{W}/{g}_{os.path.basename(o)}'
    if not os.path.exists(p): t = time.time(); get(o, p); print('fetched', o, round(os.path.getsize(p) / 1e6), 'MB', round(time.time() - t, 1), 's', flush=True)
    if p.endswith('.tar'):
        d = p[:-4]
        if not os.path.isdir(d): os.makedirs(d); subprocess.check_call(['tar', '-xf', p, '-C', d])
        return sorted(glob.glob(d + '/**/*.blend', recursive=True))[0]
    return p
def _vram():
    for b in ('/usr/local/nvidia/bin/nvidia-smi', 'nvidia-smi'):
        try: return int(subprocess.run([b, '--query-gpu=memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.split()[0]) / 1024
        except Exception: pass
    return 40 if os.cpu_count() >= 12 else 15
HVY = [0]; HMAX = max(1, int(_vram() // 13)); HL = threading.Lock()      # 搭满整个场景的一个进程要近 10 GB 显存：T4 一次 1 个，A100 一次 3 个
def claim():
    for it in sorted(ls(QUEUE + '/'), key=lambda x: x['name']):
        if not it['name'].endswith('.json'): continue
        try:
            task = json.load(req('GET', f"{API}/storage/v1/b/{B}/o/{q(it['name'])}?alt=media"))
            if not task.get('kind') or 'shots' in task.get('script', ''):      # 整个场景的活，分辨率再低也占满贴图显存
                with HL:
                    if HVY[0] >= HMAX: continue
                    HVY[0] += 1; task['_heavy'] = True
            try: req('DELETE', f"{API}/storage/v1/b/{B}/o/{q(it['name'])}?ifGenerationMatch={it['generation']}")
            except Exception:
                if task.get('_heavy'):
                    with HL: HVY[0] -= 1
                raise
            task['_name'] = it['name']; return task
        except urllib.error.HTTPError: continue
    return None
def blob(md5):
    p = f'{W}/blob/{md5}'
    if not os.path.exists(p): get('blob/' + md5, p + f'.{threading.get_ident()}'); os.replace(p + f'.{threading.get_ident()}', p)
    return p
def preview(task):
    """按文件快照搭一个临时工程目录，在 Blender 里搭场景渲一张，传回 exr。"""
    from concurrent.futures import ThreadPoolExecutor
    tn = task['id']; root = f'{W}/root/{tn}'; t0 = time.time(); snap = json.load(req('GET', f'{API}/storage/v1/b/{B}/o/{q(task["snap"])}?alt=media'))
    with ThreadPoolExecutor(24) as ex: list(ex.map(blob, set(snap.values())))
    for d in {os.path.dirname(r) for r in snap}: os.makedirs(f'{root}/{d}', exist_ok=True)
    for r, m in snap.items():
        for k in range(4):
            try: os.link(f'{W}/blob/{m}', f'{root}/{r}'); break
            except FileNotFoundError: time.sleep(.5 * k); blob(m)
        else: raise FileNotFoundError(r)
    t1 = time.time(); out = f'{W}/{tn}.exr'; lg = f'{W}/{tn}.log'; env = {**os.environ, 'HOMETOWN_ROOT': root}
    with open(lg, 'w') as f:
        try: rc = subprocess.run(['/opt/blender/blender', '-b', '--factory-startup', '--python-exit-code', '3', '-P', f'{root}/{task["script"]}', '--'] + task['argv'] + ['--exr', out], stdout=f, stderr=subprocess.STDOUT, env=env, timeout=1500).returncode
        except subprocess.TimeoutExpired: rc = 124
    open(lg, 'a').write(f'\nSYNC {t1 - t0:.1f}s ALL {time.time() - t0:.1f}s on {NAME}\n')
    for x in sorted(glob.glob(f'{W}/{tn}*.exr')): put(f'pv/{os.path.basename(x)}', x); os.remove(x)
    for x in sorted(glob.glob(f'{root}/save/*')): put(f'scenes/{os.path.basename(x)}', x)
    put(f'pv/{tn}.log', lg); shutil.rmtree(root, ignore_errors=True)
    print(tn, 'preview rc', rc, round(time.time() - t0, 1), 's', flush=True)
VL = threading.Lock()
def venv():
    """后期用的 Python 环境（opencv、OpenEXR、静态 ffmpeg），第一次用时装"""
    with VL:
        if not os.path.exists('/tmp/venv/ok'):
            t = time.time(); subprocess.check_call('apt-get update -qq && apt-get install -y -qq python3-venv python3-pip > /tmp/apt.log 2>&1 && python3 -m venv /tmp/venv && /tmp/venv/bin/pip install -q numpy scipy opencv-python-headless OpenEXR pillow imageio-ffmpeg soundfile && ln -sf $(/tmp/venv/bin/python -c "import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())") /tmp/venv/bin/ffmpeg && touch /tmp/venv/ok', shell=True); print('venv', round(time.time() - t), 's', flush=True)
def shell(task):
    """在工程快照里跑一条命令；产物写到 $OUT 目录，跑完传回 pv/<id>/"""
    from concurrent.futures import ThreadPoolExecutor
    tn = task['id']; root = f'{W}/root/{tn}'; t0 = time.time(); snap = json.load(req('GET', f'{API}/storage/v1/b/{B}/o/{q(task["snap"])}?alt=media')); keep = tuple(task.get('need', ['scene/', 'tools/', 'post/', 'audio/'])); snap = {r: m for r, m in snap.items() if r.startswith(keep)}
    venv()
    with ThreadPoolExecutor(24) as ex: list(ex.map(blob, set(snap.values())))
    for d in {os.path.dirname(r) for r in snap}: os.makedirs(f'{root}/{d}', exist_ok=True)
    for r, m in snap.items(): shutil.copy(f'{W}/blob/{m}', f'{root}/{r}')
    out = f'{root}/OUT'; os.makedirs(out); lg = f'{W}/{tn}.log'; env = {**os.environ, 'HOMETOWN_ROOT': root, 'OUT': out, 'PATH': '/tmp/venv/bin:' + os.environ['PATH'], 'GS': f'python3 /tmp/agent.py', 'DATA': f'{W}/data'}; os.makedirs(f'{W}/data', exist_ok=True)
    with open(lg, 'w') as f:
        try: rc = subprocess.run(['bash', '-c', task['cmd']], cwd=root, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=7200).returncode
        except subprocess.TimeoutExpired: rc = 124
    open(lg, 'a').write(f'\nSH rc={rc} ALL {time.time() - t0:.1f}s on {NAME}\n'); fs = [x for x in glob.glob(out + '/**/*', recursive=True) if os.path.isfile(x)]
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda x: put(f'pv/{tn}/{os.path.relpath(x, out)}', x), fs))
    put(f'pv/{tn}.log', lg); shutil.rmtree(root, ignore_errors=True); print(tn, 'sh rc', rc, round(time.time() - t0, 1), 's', len(fs), 'files', flush=True)
def run(task):
    if task.get('kind') == 'preview': return preview(task)
    if task.get('kind') == 'sh': return shell(task)
    job = task['job']; tn = os.path.basename(task['_name'])[:-5]
    ex = 'exr' if task.get('args', {}).get('exr', True) else 'png'; have = {x['name'] for x in ls(f'out/{job}/')}      # 已经有的帧不重渲
    task['frames'] = [f for f in task['frames'] if f"out/{job}/{task.get('args', {}).get('prefix', 'f')}{f:05d}.{ex}" not in have]
    if not task['frames']: put(f'status/{job}/{tn}.running', json.dumps({'by': NAME, **task})); put(f'status/{job}/{tn}.done', '{"skip":1}'); return
    od = f'{W}/out_{tn}'; shutil.rmtree(od, ignore_errors=True); os.makedirs(od)
    put(f'status/{job}/{tn}.running', json.dumps({'by': NAME, 't': time.time(), **task}))
    t0 = time.time(); blend = cached(task['blend']) if task.get('blend') else None; sc = cached(task['script'])
    tf = f'{W}/{tn}.json'; json.dump({**task, 'outdir': od}, open(tf, 'w'))
    log = open(f'{W}/{tn}.log', 'w'); cmd = ['/opt/blender/blender', '-b'] + ([blend] if blend else ['--factory-startup']) + ['--python-exit-code', '3', '-P', sc, '--', tf]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT); done = set()
    def ship():
        for f in sorted(glob.glob(od + '/*')):
            if f.endswith('.part') or '.tmp' in f or f in done: continue
            s = os.path.getsize(f); 
            if p.poll() is None and time.time() - os.path.getmtime(f) < 1.5: continue
            put(f'out/{job}/{os.path.basename(f)}', f); done.add(f)
    k = 0
    while p.poll() is None:
        time.sleep(2); ship(); k += 1
        if k % 10 == 0:
            try: put(f'live/{tn}.log', subprocess.run(f"tail -c 6000 {W}/{tn}.log; /usr/local/nvidia/bin/nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout or ' ')
            except Exception: pass
    ship(); log.close(); put(f'logs/{job}/{tn}.log', f'{W}/{tn}.log'); st = 'done' if p.returncode == 0 else f'failed'
    put(f'status/{job}/{tn}.{st}', json.dumps({'by': NAME, 'rc': p.returncode, 'sec': round(time.time() - t0, 1), 'files': len(done)})); print(tn, st, round(time.time() - t0, 1), 's', len(done), 'files', flush=True)
LAST = [time.time()]; BUSY = [0]; HOLD = [False]
def loop(k):
    while True:
        if HOLD[0]: time.sleep(2); continue
        try: t = claim()
        except Exception as e: print('claim err', e, flush=True); time.sleep(5); continue
        if t:
            BUSY[0] += 1
            try: run(t)
            except Exception as e:
                import traceback; tb = traceback.format_exc(); print('task err', tb.replace('\n', ' | '), flush=True)
                try: put(f"pv/{t['id']}.log", 'AGENT ERROR ' + repr(e) + ' ' + str(getattr(e, 'filename', '')) + ' ' + NAME + '\n' + tb) if t.get('kind') == 'preview' else put(f"status/{t['job']}/{os.path.basename(t['_name'])[:-5]}.failed", repr(e))
                except Exception: pass
            if t.get('_heavy'):
                with HL: HVY[0] -= 1
            BUSY[0] -= 1; LAST[0] = time.time()
        else: time.sleep(1.5)
def main():
    print('HMAX', HMAX, subprocess.run('/usr/local/nvidia/bin/nvidia-smi; nproc; free -g | head -2; ldconfig -p | grep -iE "optix|cuda.so" ; ls /usr/local/nvidia/lib64 2>/dev/null | grep -iE "optix|rtcore" | head; echo LD=$LD_LIBRARY_PATH', shell=True, capture_output=True, text=True).stdout, flush=True)
    os.makedirs(f'{W}/blob', exist_ok=True); n = int(os.environ.get('PAR', '1'))
    for k in range(n): threading.Thread(target=loop, args=(k,), daemon=True).start()
    A = os.environ.get('AGENT', 'code/agent.py'); g0 = meta(A)['generation']; k = 0
    while time.time() - LAST[0] < IDLE or BUSY[0]:
        time.sleep(5); k += 1
        if k % 6 == 0:
            try:
                if any(x['name'].split('/')[-1] in ('all', os.environ.get('WNAME', '?')) for x in ls('ctl/stop/')):
                    HOLD[0] = True
                    if not BUSY[0]: print('收到停机，退出', flush=True); return
                    continue
                if meta(A)['generation'] != g0:
                    HOLD[0] = True
                    if not BUSY[0]: get(A, '/tmp/agent.py'); print('agent 更新，重启', flush=True); os.execv(sys.executable, [sys.executable, '-u', '/tmp/agent.py'] + sys.argv[1:])
            except Exception as e: print('upd', e, flush=True)
    print('idle, exit', flush=True)
if len(sys.argv) > 3 and sys.argv[1] in ('pull', 'push'):      # agent.py pull <前缀> <目录> | push <目录> <前缀>
    from concurrent.futures import ThreadPoolExecutor
    if sys.argv[1] == 'pull':
        pre, d = sys.argv[2], sys.argv[3]; os.makedirs(d, exist_ok=True); it = [x for x in ls(pre) if not (os.path.exists(f"{d}/{x['name'][len(pre):].lstrip('/')}") and os.path.getsize(f"{d}/{x['name'][len(pre):].lstrip('/')}") == int(x['size']))]
        with ThreadPoolExecutor(24) as ex: list(ex.map(lambda x: get(x['name'], f"{d}/{x['name'][len(pre):].lstrip('/')}"), it)); print('pulled', len(it))
    else:
        d, pre = sys.argv[2], sys.argv[3]; fs = [x for x in glob.glob(d + '/**/*', recursive=True) if os.path.isfile(x)]
        with ThreadPoolExecutor(24) as ex: list(ex.map(lambda x: put(f"{pre.rstrip('/')}/{os.path.relpath(x, d)}", x), fs)); print('pushed', len(fs))
else: main()
