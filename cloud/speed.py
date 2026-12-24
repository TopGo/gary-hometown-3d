"""正片速度统计：speed.py <作业名>"""
import sys, re, json, urllib.parse, urllib.request; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import farm; farm.C.check()
from concurrent.futures import ThreadPoolExecutor
n = sys.argv[1]
def rd(o):
    try: return urllib.request.urlopen(urllib.request.Request(f'https://storage.googleapis.com/storage/v1/b/{farm.B}/o/{urllib.parse.quote(o, safe="")}?alt=media', headers={'Authorization': 'Bearer ' + farm.tok()}), timeout=30).read().decode(errors='replace')
    except Exception: return ''
farm.tok(); st = farm.count(f'status/{n}/'); run = [x for x in st if x.endswith('.running')]; done = {x.rsplit('.', 1)[0] for x in st if x.endswith('.done')}; fail = [x for x in st if x.endswith('.failed')]; T = {}
with ThreadPoolExecutor(16) as ex: J = list(ex.map(rd, run)); L = list(ex.map(rd, [f"live/{x.split('/')[-1][:-8]}.log" for x in run]))
for x, j, l in zip(run, J, L):
    by = json.loads(j)['by'] if j else '?'; m = re.search(farm.C.TAG + r'-(\w+)-([\w-]+?)-\d{8}', by); k = (m.group(1), m.group(2)) if m else ('?', '?'); fr = [float(v) for v in re.findall(r'FRAME \d+ ([\d.]+)s', l)]; T.setdefault(k, []).append((x.split('/')[-1][:-8], fr, 'OOM' if 'out of memory' in l else '', x.rsplit('.', 1)[0] in done))
for k in sorted(T): print(*k, ' | '.join(f"{a[-5:]}{'✓' if d else ''}{o}: " + ','.join(f'{v:.0f}' for v in f) for a, f, o, d in T[k]))
print('出图', len(farm.count(f'out/{n}/')), '排队', len([x for x in farm.count('pvq/') if n in x]), '失败', len(fail), fail[:4])
