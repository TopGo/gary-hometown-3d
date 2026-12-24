#!/usr/bin/env python3
"""云端渲染农场（Vertex AI 自定义训练，抢占式显卡）。
  farm.py up t4 us-central1 [n] [同时跑几个] [空闲秒]    起 n 个工作机（空闲自动退出释放）
  farm.py ls                         看在跑的工作机
  farm.py down [名字|all]            取消（正在渲的那一帧作废）
  farm.py drain [名字|all]           让它们做完手上的再退出
  farm.py cost                       按机时估算花了多少钱
  farm.py push scenes/x.blend 本地文件   传场景
  farm.py job <名字> <blend> <frames a-b[:step] 或 1,2,3> [chunk=8] key=val ...   排渲染任务
  farm.py wait <名字> <张数> [秒]     等到 out/<名字>/ 有这么多文件（或有失败），返回；最多等 540 秒
  farm.py fill <名字> <blend> <frames> key=val ...   只补还没渲出来的帧
  farm.py retry <名字>                失败的任务重新排队
  farm.py pull <名字> [目录]          取回结果（已经有的不重下）
"""
import subprocess, sys, json, time, os, re, urllib.request, urllib.parse, urllib.error, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import config as C
R, P, B, G, IMG, REG = C.ROOT, C.PROJECT, C.BUCKET, C.GCLOUD, C.IMAGE, C.REGIONS
MACH = {'a100': ('a2-highgpu-1g', 'NVIDIA_TESLA_A100'), 't4': ('n1-standard-8', 'NVIDIA_TESLA_T4'), 'v100': ('n1-standard-8', 'NVIDIA_TESLA_V100')}
def sh(*a, check=True):
    r = subprocess.run(a, capture_output=True, text=True)
    if check and r.returncode: raise SystemExit((r.stderr or r.stdout)[-1500:])
    return r.stdout.strip()
_tk = [0, '']
def tok():
    if time.time() > _tk[0]: _tk[1] = sh(G, 'auth', 'print-access-token'); _tk[0] = time.time() + 600
    return _tk[1]
def api(m, u, body=None):
    r = urllib.request.Request(u, data=json.dumps(body).encode() if body is not None else None, method=m, headers={'Authorization': 'Bearer ' + tok(), 'Content-Type': 'application/json', 'x-goog-user-project': P})
    try: return json.loads(urllib.request.urlopen(r, timeout=60).read() or b'{}')
    except urllib.error.HTTPError as e: raise SystemExit(f'{e.code} {e.read().decode()[:800]}')
def jobs(region, states='JOB_STATE_RUNNING JOB_STATE_PENDING JOB_STATE_QUEUED'.split()):
    f = urllib.parse.quote(' OR '.join(f'state="{s}"' for s in states)); d = api('GET', f'https://{region}-aiplatform.googleapis.com/v1/projects/{P}/locations/{region}/customJobs?filter={f}&pageSize=100')
    return [j for j in d.get('customJobs', []) if j['displayName'].startswith(C.TAG)]
def up(kind, region, n=1, par=None, idle=1200, hours=10, spot=True, queue='pvq'):
    par = par or (3 if kind == 'a100' else 1)
    mt, acc = MACH[kind]
    for k in range(int(n)):
        nm = f"{C.TAG}-{kind}-{region}-{time.strftime('%d%H%M%S')}-{k}"
        body = {'displayName': nm, 'jobSpec': {'workerPoolSpecs': [{'machineSpec': {'machineType': mt, 'acceleratorType': acc, 'acceleratorCount': 1}, 'replicaCount': 1, 'diskSpec': {'bootDiskType': 'pd-ssd', 'bootDiskSizeGb': 100},
                'containerSpec': {'imageUri': IMG, 'env': [{'name': 'IDLE', 'value': str(idle)}, {'name': 'BUCKET', 'value': B}, {'name': 'WNAME', 'value': nm}, {'name': 'PAR', 'value': str(par)}, {'name': 'QUEUE', 'value': queue}]}}], 'scheduling': {'timeout': f'{int(hours * 3600)}s', **({'strategy': 'SPOT'} if spot else {})}}}
        j = api('POST', f'https://{region}-aiplatform.googleapis.com/v1/projects/{P}/locations/{region}/customJobs', body); print(nm, j['name'].split('/')[-1], j.get('state'))
def lsj():
    for r in REG:
        for j in jobs(r): print(r, j['displayName'], j['name'].split('/')[-1], j['state'], j.get('startTime', '-'))
def down(which='all'):
    for r in REG:
        for j in jobs(r):
            if which == 'all' or which in j['displayName']: api('POST', f"https://{r}-aiplatform.googleapis.com/v1/{j['name']}:cancel", {}); print('cancel', j['displayName'])
def drain(which='all'):
    """让工作机做完手上的活再退出（比 down 稳）。which 是工作机名字里的一段，或 all"""
    for r in REG:
        for j in jobs(r):
            if which == 'all' or which in j['displayName']: put('ctl/stop/' + j['displayName'], b'1'); print('drain', j['displayName'])
def put(o, data): urllib.request.urlopen(urllib.request.Request(f"https://storage.googleapis.com/upload/storage/v1/b/{B}/o?uploadType=media&name={urllib.parse.quote(o, safe='')}", data=data, method='POST', headers={'Authorization': 'Bearer ' + tok(), 'Content-Type': 'application/octet-stream'}), timeout=60)
def frames(s):
    if ',' in s: return [int(x) for x in s.split(',')]
    a = s.split(':'); st = int(a[1]) if len(a) > 1 else 1; x = a[0].split('-'); return list(range(int(x[0]), int(x[-1]) + 1, st))
def cp(a, b): return sh(G, 'storage', 'cp', '-q', a, b)
def job(name, blend, fr, *kv):
    kv = dict(x.split('=', 1) for x in kv); ch = int(kv.pop('chunk', 8)); script = kv.pop('script', 'code/render_task.py'); pri = kv.pop('pri', '5'); args = {k: (json.loads(v) if v[:1] in '-0123456789[{tfn"' else v) for k, v in kv.items()}
    F = frames(fr) if isinstance(fr, str) else fr; d = tempfile.mkdtemp(); 
    for i in range(0, len(F), ch):
        json.dump({'job': name, 'blend': blend, 'script': script, 'frames': F[i:i + ch], 'args': args}, open(f'{d}/{pri}_{name}_{F[i]:05d}.json', 'w'))
    sh(G, 'storage', 'cp', '-q', d + '/*.json', f'gs://{B}/pvq/'); print(name, len(F), 'frames', (len(F) + ch - 1) // ch, 'tasks')
def fill(name, blend, fr, *kv):
    """补帧：查 out/<名字>/ 里缺哪些帧，重新排队（抢占、失败之后用）"""
    have = {int(re.search(r'(\d{5})\.', x).group(1)) for x in count(f'out/{name}/') if re.search(r'(\d{5})\.', x)}; F = [f for f in frames(fr) if f not in have]; print('缺', len(F))
    if F: job(name, blend, F, *kv)
def rd(o): return urllib.request.urlopen(urllib.request.Request(f"https://storage.googleapis.com/storage/v1/b/{B}/o/{urllib.parse.quote(o, safe='')}?alt=media", headers={'Authorization': 'Bearer ' + tok()}), timeout=60).read()
def rm(o):
    try: urllib.request.urlopen(urllib.request.Request(f"https://storage.googleapis.com/storage/v1/b/{B}/o/{urllib.parse.quote(o, safe='')}", method='DELETE', headers={'Authorization': 'Bearer ' + tok()}), timeout=60)
    except urllib.error.HTTPError: pass
def retry(name):
    """把失败的任务按原参数重新排队（只补没渲出来的帧）"""
    have = {int(re.search(r'(\d{5})\.', x).group(1)) for x in count(f'out/{name}/')}; n = 0
    for f in [x for x in count(f'status/{name}/') if x.endswith('.failed')]:
        t = json.loads(rd(f[:-7] + '.running')); fr = [k for k in t['frames'] if k not in have]; rm(f)
        if fr: put(f"pvq/{f.split('/')[-1][:-7]}r.json", json.dumps({k: t[k] for k in ('job', 'blend', 'script', 'args')} | {'frames': fr}).encode()); n += len(fr)
    print('重排', n, '帧')
def count(prefix):
    n = []; pt = ''
    while True:
        d = api('GET', f'https://storage.googleapis.com/storage/v1/b/{B}/o?prefix={urllib.parse.quote(prefix, safe="")}&fields=items(name),nextPageToken&maxResults=1000' + (f'&pageToken={pt}' if pt else '')); n += [i['name'] for i in d.get('items', [])]; pt = d.get('nextPageToken')
        if not pt: return n
def wait(name, n, sec=540):
    t = time.time(); n = int(n); last = -1
    while time.time() - t < float(sec):
        o = count(f'out/{name}/'); f = [x for x in count(f'status/{name}/') if x.endswith('.failed')]
        if len(o) != last: print(time.strftime('%H:%M:%S'), len(o), '/', n, flush=True); last = len(o)
        if f: print('FAILED', f[:5]); return
        if len(o) >= n: print('done'); return
        time.sleep(6)
    print('timeout')
def pull(name, d=None):
    d = d or f'{R}/render/{name}'; os.makedirs(d, exist_ok=True); sh(G, 'storage', 'rsync', '-r', f'gs://{B}/out/{name}', d); print(d, len(os.listdir(d)))
PRICE = {'a100': 1.7603 + 12 * .01897 + 85 * .00254 + .44 + 12 * .00474 + 85 * .00064, 't4': .21 + 8 * .0095 + 30 * .0013 + .0525 + .04, 'v100': 1.4843 + 8 * .0095 + 30 * .0013 + .372 + .04}   # 抢占目录价 + 管理费，美元/小时
def cost(quiet=False):
    from datetime import datetime, timezone; tot = 0; now = datetime.now(timezone.utc); pr = lambda x: datetime.fromisoformat(x.replace('Z', '+00:00')[:26].rstrip('+0:') + '+00:00' if '.' in x else x.replace('Z', '+00:00'))
    for r in REG:
        for j in jobs(r, 'JOB_STATE_RUNNING JOB_STATE_SUCCEEDED JOB_STATE_FAILED JOB_STATE_CANCELLED JOB_STATE_CANCELLING'.split()):
            if not j.get('startTime'): continue
            a = pr(j['startTime']); b = pr(j['endTime']) if j.get('endTime') else now; h = max(0, (b - a).total_seconds() / 3600); k = j['displayName'].split('-')[1]; c = h * PRICE[k]; tot += c
            if not quiet: print(f"{r:16s} {k:5s} {j['state'][10:]:10s} {h:5.2f}h  ${c:.2f}")
    print(f'合计 ${tot:.2f}（算力估算，不含存储和流量）'); return tot
if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: raise SystemExit(__doc__)
    C.check()
    {'up': up, 'retry': retry, 'fill': fill, 'drain': drain, 'cost': cost, 'ls': lsj, 'down': down, 'job': job, 'wait': wait, 'pull': pull, 'push': lambda o, f: print(cp(f, f'gs://{B}/{o}') or o), 'log': lambda n: print(sh(G, 'storage', 'cat', f'gs://{B}/logs/{n}/*'))}[a[0]](*a[1:])
