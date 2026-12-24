"""取回云端合成的贴图：scenes/hi__<名>_{c.jpg,r.jpg,h.png} -> scene/tex/house_in/"""
import sys, os; sys.path.insert(0, os.path.abspath(__file__).rsplit('/scene/', 1)[0] + '/tools'); import rp, urllib.error
from concurrent.futures import ThreadPoolExecutor
T = rp.R + '/scene/tex/house_in/'; SUB = {'floor': ['floor_a', 'floor_b'], 'whall': ['whalla', 'whallb'], 'wkit': ['wkita', 'wkitb']}
def one(n):
    try: d = rp.req('GET', f'{rp.API}/storage/v1/b/{rp.B}/o/{rp.q("scenes/hi__" + n)}?alt=media').read()
    except urllib.error.HTTPError as e: return n, 'missing', e.code
    open(T + n + '.part', 'wb').write(d); os.replace(T + n + '.part', T + n); return n, len(d)
with ThreadPoolExecutor(6) as ex:
    for x in ex.map(one, [f'{s}_{e}' for j in sys.argv[1:] for s in SUB.get(j, [j]) for e in ('c.jpg', 'r.jpg', 'h.png')] + [f'{j}_m.npz' for j in sys.argv[1:] if j in ('whall',)]): print(*x)
