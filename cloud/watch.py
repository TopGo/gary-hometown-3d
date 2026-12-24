"""看守一遍：补起掉了的 T4、把死掉的工作机手里的帧重新排队、重排失败任务。watch.py <作业名> [需要的总帧数] [--noup]"""
import sys, json, re, time; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import farm; farm.C.check()
from concurrent.futures import ThreadPoolExecutor
n = sys.argv[1]; need = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
farm.tok()
with ThreadPoolExecutor(10) as ex: A = [j for l in ex.map(farm.jobs, farm.REG) for j in l]
act = {j['displayName'] for j in A}; have = {int(re.search(r'(\d{5})\.', x).group(1)) for x in farm.count(f'out/{n}/')}
if '--noup' not in sys.argv and len(have) < (need or 10 ** 9):
    for r in farm.REG:
        if not any(f'{farm.C.TAG}-t4-{r}-' in a for a in act): print('补机器', r); farm.up('t4', r)
st = farm.count(f'status/{n}/'); end = {x.rsplit('.', 1)[0] for x in st if x.endswith(('.done', '.failed'))}; Q = {x.split('/')[-1][:-5] for x in farm.count('pvq/')}
lost = 0
for x in [x for x in st if x.endswith('.running') and x[:-8] not in end]:
    t = json.loads(farm.rd(x)); w = re.search(farm.C.TAG + r'-[\w-]+', t['by']); w = w.group(0) if w else ''
    if w in act: continue
    fr = [k for k in t['frames'] if k not in have]; nm = x.split('/')[-1][:-8]; farm.put(x[:-8] + '.done', b'{"lost":1}')
    if fr and nm + 'x' not in Q: farm.put(f'pvq/{nm}x.json', json.dumps({k: t[k] for k in ('job', 'blend', 'script', 'args')} | {'frames': fr}).encode()); lost += len(fr)
print(time.strftime('%H:%M:%S'), '工作机', len(act), '出图', len(have), '找回', lost, '帧', end='  '); farm.retry(n)
