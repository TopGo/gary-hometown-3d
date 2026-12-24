"""把排队里某前缀的任务先挪开（hold），或放回来（back）。hold.py hold 2_final2 | hold.py back"""
import sys, urllib.parse, urllib.request, urllib.error; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import farm; farm.C.check()
from concurrent.futures import ThreadPoolExecutor
farm.tok(); Q = lambda x: urllib.parse.quote(x, safe='')
def mv(o, d):
    b = farm.rd(o); farm.put(d, b)
    try: urllib.request.urlopen(urllib.request.Request(f'https://storage.googleapis.com/storage/v1/b/{farm.B}/o/{Q(o)}', method='DELETE', headers={'Authorization': 'Bearer ' + farm.tok()}), timeout=30); return 1
    except urllib.error.HTTPError: farm.rm(d); return 0      # 已经被领走了，把副本撤掉
def safe(o, d):
    try: return mv(o, d)
    except urllib.error.HTTPError: return 0
if sys.argv[1] == 'hold': L = [(x, 'hold/' + x.split('/')[-1]) for x in farm.count('pvq/') if x.split('/')[-1].startswith(sys.argv[2])]
else: L = [(x, 'pvq/' + x.split('/')[-1]) for x in farm.count('hold/')]
with ThreadPoolExecutor(12) as ex: print(sys.argv[1], sum(ex.map(lambda a: safe(*a), L)), '/', len(L))
