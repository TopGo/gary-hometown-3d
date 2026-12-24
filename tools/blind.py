"""做盲测包：blind.py <轮次> ours:图1 ours:图2 ref:图3 real:图4 …  统一裁成 1280x720、同样的 jpg 质量、去掉元数据、随机改名打乱。
图在 review/blind_<轮次>/，答案在 review/keys/blind_<轮次>.json（不给受试者看）。"""
import sys, os, json, random, hashlib
from PIL import Image
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'review'); n = sys.argv[1]; items = [x.split(':', 1) for x in sys.argv[2:]]; rnd = random.Random(hashlib.md5(('blind' + n).encode()).hexdigest()); rnd.shuffle(items)
d = f'{R}/blind_{n}'; os.makedirs(d, exist_ok=True); os.makedirs(f'{R}/keys', exist_ok=True); key = {}
for i, (k, p) in enumerate(items):
    im = Image.open(p).convert('RGB'); W, H = 1280, 720; s = max(W / im.width, H / im.height); im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS); x, y = (im.width - W) // 2, (im.height - H) // 2; im = im.crop((x, y, x + W, y + H))
    nm = f'{i + 1:02d}.jpg'; im.save(f'{d}/{nm}', quality=86); key[nm] = [k, p]
json.dump(key, open(f'{R}/keys/blind_{n}.json', 'w'), ensure_ascii=False, indent=1); print(d, len(items))
