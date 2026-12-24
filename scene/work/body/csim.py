"""把裤腿模拟放到云端工作机的 CPU 上跑（本机太挤）。csim.py 标签 [L|R|LR] 开始 结束 key=val …  → <标签>_L.npz / <标签>_R.npz。key 前加 L: 或 R: 只给一条腿"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, json, time, uuid, urllib.error, os, shutil
sys.path.insert(0, ROOT_DIR + '/tools'); import rp
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); D = rp.R + '/scene/tex/body/sim'
os.makedirs(D, exist_ok=True)      # 只在跑模拟时放进快照，跑完可以删
for f in ('sim.py', 'shoe_sdf.npz', 'libcloth.so'):
    if open(f'{HERE}/{f}', 'rb').read() != (open(f'{D}/{f}', 'rb').read() if os.path.exists(f'{D}/{f}') else b''): shutil.copy(f'{HERE}/{f}', f'{D}/{f}')
def main(tag, sides, t0, t1, kv):
    snap = rp.snapshot(); ids = {}; T = time.time()
    for s in sides:
        i = f'{int(time.time() * 1000)}_bodysim{s}_{uuid.uuid4().hex[:5]}'; nm = f'body_{tag}_{s}_{i[-5:]}.npz'; a = [k[2:] if k[:2] == s + ':' else k for k in kv if k[1:2] != ':' or k[0] == s]
        rp.put(f'pvq/{i}.json', json.dumps({'kind': 'preview', 'id': i, 'job': 'pv', 'snap': snap, 'script': 'scene/tex/body/sim/sim.py', 'argv': [s, t0, t1, nm] + a}).encode()); ids[s] = (i, nm)
    def one(s):
        i, nm = ids[s]
        while time.time() - T < 1500:
            time.sleep(4)
            try: log = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q(f"pv/{i}.log")}?alt=media').read().decode(errors='replace'); break
            except urllib.error.HTTPError: pass
        else: return s + ' 超时'
        open(f'{HERE}/{tag}_{s}.log', 'w').write(log)
        try: d = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q("scenes/" + nm)}?alt=media').read(); open(f'{HERE}/{tag}_{s}.npz', 'wb').write(d); return f'{s} {len(d) >> 20}MB\n' + '\n'.join(log.splitlines()[-5:])
        except urllib.error.HTTPError: return s + ' 没有结果\n' + '\n'.join(log.splitlines()[-25:])
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(one, sides): print(r, flush=True)
    print(f'共 {time.time() - T:.0f}s')
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
