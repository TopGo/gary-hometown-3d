"""网吧屏幕：28 块虚构画面 → tex/seats/scr.jpg（4 列 × 7 行，每格 512×288）；0–2 另存大图 scr_00..02.jpg（1280×720）给 hero。跑法 .venv/bin/python scene/cafe/work/seats_scr.py [只看哪几块]"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
import math, random
from PIL import ImageFilter
W, H, S = 1280, 720, 1; OUT = f'{R}/scene/cafe/tex/seats'
_f = {}
def F(sz, k='hei'): return _f.setdefault((sz, k), ImageFont.truetype(FONT[k], sz))
def hx(c): return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) if isinstance(c, str) else c
def ns(seed, w=W, h=H, f=4, oct=5, p=.55):
    g = np.random.default_rng(seed); o = np.zeros((h, w), 'f4'); a = 1
    for i in range(oct): n = f * 2 ** i; o += a * cv2.resize(g.random((max(2, int(n * h / w) + 2), n + 2)).astype('f4'), (w, h), interpolation=cv2.INTER_CUBIC); a *= p
    return (o - o.min()) / (o.max() - o.min())
class Scr:
    def __init__(s, top='1b3a6b', bot=None, seed=0):
        a, b = np.array(hx(top), 'f4'), np.array(hx(bot or top), 'f4'); t = np.linspace(0, 1, H)[:, None, None]; CUR[0] = s; s.im = Image.fromarray(np.broadcast_to(a * (1 - t) + b * t, (H, W, 3)).astype('u1').copy()); s.r = random.Random(seed); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def arr(s, a): s.im = Image.fromarray(np.clip(a, 0, 255).astype('u1')); s.d = ImageDraw.Draw(s.im, 'RGBA'); return s
    def np(s): return np.asarray(s.im, 'f4').copy()
    def box(s, x, y, w, h, c, r=0, o=None, a=255, lw=1): s.d.rounded_rectangle([x, y, x + w, y + h], r, fill=(*hx(c), a) if c else None, outline=(*hx(o), 255) if o else None, width=lw)
    def grad(s, x, y, w, h, a, b, r=0):
        a, b = np.array(hx(a), 'f4'), np.array(hx(b), 'f4'); t = np.linspace(0, 1, h)[:, None, None]; g = Image.fromarray((np.broadcast_to(a * (1 - t) + b * t, (h, w, 3))).astype('u1').copy()); m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255); s.im.paste(g, (x, y), m)
    def t(s, x, y, tx, sz=16, c='222222', k='hei', o=None, a=255, mid=False):
        if mid: x -= F(sz, k).getlength(tx) / 2
        s.d.text((x, y), tx, font=F(sz, k), fill=(*hx(c), a), stroke_width=2 if o else 0, stroke_fill=hx(o) if o else None)
    def win(s, x, y, w, h, title, c='3a7bd5', bg='ffffff'):
        s.box(x + 5, y + 6, w, h, '000000', 6, a=70); s.box(x, y, w, h, bg, 5, o='1d4f94'); s.grad(x, y, w, 26, 'cfe3fa', c, 5); s.t(x + 9, y + 5, title, 14, '0b2a55')
        for i, q in enumerate(('d9e8fa', 'd9e8fa', 'e0533d')): s.box(x + w - 66 + i * 21, y + 5, 17, 15, q, 2, o='4b6fa0')
    def bar(s, c=('4d8fe0', '1c4d9c'), wins=('聊天', '网页')):      # 任务栏
        s.grad(0, H - 34, W, 34, *c); s.d.ellipse([6, H - 38, 44, H], fill=(60, 170, 90, 255), outline=(230, 250, 235, 255), width=2); s.d.ellipse([18, H - 27, 32, H - 13], fill=(235, 250, 240, 255))
        for i, w in enumerate(wins): s.grad(60 + i * 150, H - 30, 142, 26, '7fb2ee', '3a74c4', 3); s.t(88 + i * 150, H - 25, w, 13, 'ffffff'); s.box(66 + i * 150, H - 25, 15, 15, s.r.choice(['f0b030', 'e05a40', '5ac070', '90d0f0']), 3)
        s.box(W - 150, H - 34, 150, 34, '1a6fc4', a=120); s.t(W - 58, H - 25, '20:%02d' % s.r.randint(36, 44), 14, 'ffffff')
        for i in range(4): s.box(W - 140 + i * 19, H - 25, 13, 13, s.r.choice(['f5c542', '7ad07a', 'e06a5a', 'e8f2ff']), 4)
    def icons(s, n=11, x=22, y=20):
        nm = ['我的电脑', '回收站', '影音', '游戏菜单', '接住', '聊天', '浏览器', '下载', '斗牌大厅', '小说', '新建文件夹', '音乐', '呼叫网管', '截图']
        for i in range(n): X, Y = x + (i // 7) * 92, y + (i % 7) * 90; c = s.r.choice(['f0b040', '5a9ae0', '70c080', 'e07050', 'c0d8f0', '9a78d0']); s.grad(X + 14, Y, 44, 44, 'ffffff', c, 9); s.box(X + 24, Y + 12, 24, 20, c, 4, a=200); s.t(X + 36, Y + 49, nm[i % 14], 13, 'ffffff', o='202830', mid=True)
    def widget(s, x=W - 236, y=18):      # 计费小窗
        s.box(x, y, 214, 86, '10284a', 6, o='6fa8e8', a=215); s.t(x + 12, y + 8, '会员 0%d8 号机' % s.r.randint(1, 4), 15, 'ffe08a'); s.t(x + 12, y + 33, '已上机 %d 小时 %02d 分' % (s.r.randint(0, 5), s.r.randint(3, 58)), 14, 'e8f2ff'); s.t(x + 12, y + 57, '余额 %d.%d 元' % (s.r.randint(1, 18), s.r.randint(0, 9)), 14, '9fe0a8')
def hills(seed, sky=('4a90d8', 'cfe8f8'), g=('5a9a3a', '2f6a28'), night=False):
    """壁纸：天、云、几层山坡"""
    s = Scr(*sky, seed); a = s.np(); n = ns(seed, f=3, oct=6); yy = np.linspace(0, 1, H)[:, None]; c = np.clip((n - .52) * 4, 0, 1) * np.clip(1 - yy * 1.3, 0, 1); a = a * (1 - c[..., None] * .8) + 250 * c[..., None] * .8; xx = np.linspace(0, 1, W); rg = np.random.default_rng(seed)
    for k in range(4):
        y = .52 + .11 * k + .05 * np.sin(xx * (3 + 2 * k) + rg.random() * 6) + .02 * np.sin(xx * 17 + rg.random() * 6); m = np.clip((yy - y[None]) * H / 2, 0, 1)[..., None]; q = k / 3; cc = np.array(hx(g[0])) * (1 - q) + np.array(hx(g[1])) * q; tx = ns(seed + k + 9, f=20, oct=4)[..., None]; a = a * (1 - m) + cc * (.75 + .5 * tx) * m
    return s.arr(a)
def star(d, x, y, r, c=(255, 214, 70, 255), rot=0., o=None):
    P = [(x + (r if i % 2 == 0 else r * .45) * math.sin(rot + i * math.pi / 5), y - (r if i % 2 == 0 else r * .45) * math.cos(rot + i * math.pi / 5)) for i in range(10)]; d.polygon(P, fill=c, outline=o)
def sprite(s, x, y, size, draw):
    """在透明小图上画（坐标 -1…1，左上角打光、边缘暗一点、底下有软影子），贴到屏幕上：不再是一块平色"""
    n = 256; im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im); q = lambda *P: [(n / 2 + a * n / 2 if i % 2 == 0 else n / 2 + a * n / 2) for i, a in enumerate(P)]; draw(d, q); a = np.asarray(im, 'f4').copy(); al = a[..., 3] / 255; g = cv2.GaussianBlur(al, (0, 0), 9); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5); lum = np.clip(1.02 + (gx * .7 + gy) * .55, .55, 1.5); lu = a[..., :3].mean(2); g2 = cv2.GaussianBlur(lu * al, (0, 0), 4); e = np.clip((cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=5)) / 900, -.18, .18); a[..., :3] = np.clip(a[..., :3] * (lum + e)[..., None] + 26 * np.clip(lum - 1.12, 0, 1)[..., None], 0, 255)
    w = int(size * 2); sp = Image.fromarray(a.astype('u1')).resize((w, w), Image.LANCZOS); sh = Image.new('RGBA', (w * 2, w * 2), (0, 0, 0, 0)); ImageDraw.Draw(sh).ellipse([w * .55, w * 1.18, w * 1.55, w * 1.52], fill=(0, 0, 0, 120)); sh = sh.filter(ImageFilter.GaussianBlur(max(1, w * .035))); s.im.paste(sh, (int(x - w), int(y - w)), sh); s.im.paste(sp, (int(x - w / 2), int(y - w / 2)), sp); s.d = ImageDraw.Draw(s.im, 'RGBA'); return s.d
def dude(d, x, y, c, k=1.):      # 圆头圆身的小人，朝镜头三分之一侧
    s = CUR[0]; dk = tuple(int(v * .62) for v in c); r = random.Random(int(x * 7 + y)); hair = r.choice([(44, 32, 30), (70, 44, 28), (30, 30, 40)])
    def draw(g, q):
        g.ellipse(q(-.44, .52, -.08, .80), fill=(46, 48, 62, 255)); g.ellipse(q(.06, .52, .42, .80), fill=(46, 48, 62, 255)); g.rounded_rectangle(q(-.42, -.04, .42, .66), 46, fill=(*c, 255)); g.rounded_rectangle(q(-.42, .34, .42, .50), 10, fill=(*dk, 255)); g.ellipse(q(-.70, .06, -.36, .40), fill=(*c, 255)); g.ellipse(q(.40, -.14, .78, .22), fill=(*c, 255)); g.ellipse(q(.56, -.30, .84, -.02), fill=(244, 206, 172, 255)); g.ellipse(q(-.74, .20, -.48, .46), fill=(244, 206, 172, 255))
        g.ellipse(q(-.52, -.86, .52, .10), fill=(248, 212, 180, 255)); g.pieslice(q(-.57, -.95, .57, .12), 170, 362, fill=(*hair, 255)); g.polygon(q(-.52, -.44, -.30, -.18, -.14, -.42, .10, -.20, .28, -.44, .54, -.22, .54, -.60, -.52, -.60), fill=(*hair, 255)); g.ellipse(q(-.24, -.26, -.10, -.06), fill=(34, 26, 30, 255)); g.ellipse(q(.14, -.26, .28, -.06), fill=(34, 26, 30, 255)); g.ellipse(q(-.40, -.12, -.22, -.02), fill=(244, 160, 140, 160)); g.ellipse(q(.26, -.12, .44, -.02), fill=(244, 160, 140, 160))
    return sprite(s, x, y, 36 * k, draw)
CUR = [None]
def beast(s, x, y, k, c):
    def draw(g, q):
        dk = tuple(int(v * .6) for v in c); g.polygon(q(-.5, -.45, -.72, -.98, -.18, -.6), fill=(226, 214, 184, 255)); g.polygon(q(.5, -.45, .72, -.98, .18, -.6), fill=(226, 214, 184, 255)); g.ellipse(q(-.78, .2, -.3, .9), fill=(*dk, 255)); g.ellipse(q(.3, .2, .78, .9), fill=(*dk, 255)); g.ellipse(q(-.74, -.66, .74, .82), fill=(*c, 255)); g.ellipse(q(-.42, .02, .42, .74), fill=tuple(min(255, int(v * 1.3) + 20) for v in c) + (255,))
        for a in (-1, 1): g.ellipse(q(*sorted((a * .16, a * .50))[:1], -.36, sorted((a * .16, a * .50))[1], -.02), fill=(255, 236, 120, 255)); g.ellipse(q(sorted((a * .24, a * .38))[0], -.28, sorted((a * .24, a * .38))[1], -.08), fill=(40, 16, 10, 255))
        g.polygon(q(-.26, .10, .26, .10, .12, .28, .0, .16, -.12, .28), fill=(250, 246, 236, 255))
    return sprite(s, x, y, k, draw)
def match(seed=2, field=('4f9a52', '2f7a48'), line='d8f0d0', sc=(7, 6)):
    """《接住》：俯视场地，两个小人隔着场地接一颗星"""
    s = Scr('243a5a', '182844', seed); a = s.np(); n = ns(seed, f=8, oct=5)[..., None]; yy, xx = np.mgrid[0:H, 0:W]; f = ((xx > 90) & (xx < W - 90) & (yy > 84) & (yy < H - 70))[..., None]; st = (((xx - 90) // 92) % 2)[..., None]; c0, c1 = np.array(hx(field[0]), 'f4'), np.array(hx(field[1]), 'f4'); lt = (1.18 - .45 * np.hypot((xx - 560) / W, (yy - 280) / H))[..., None]; fi = ns(seed + 3, f=90, oct=3)[..., None]; a = np.where(f, (c0 * st + c1 * (1 - st)) * (.72 + .28 * n + .28 * fi) * lt, a * (.7 + .6 * n)); s.arr(a); d = s.d
    d.rectangle([110, 104, W - 110, H - 90], outline=(*hx(line), 220), width=4); d.line([W / 2, 104, W / 2, H - 90], fill=(*hx(line), 220), width=4); d.ellipse([W / 2 - 84, H / 2 - 74, W / 2 + 84, H / 2 + 94], outline=(*hx(line), 200), width=4)
    for i in range(26): x = s.r.randint(0, W); y = s.r.choice([s.r.randint(20, 78), s.r.randint(H - 62, H - 10)]); q = s.r.choice([(52, 110, 60), (70, 130, 60), (150, 90, 70)]); [d.ellipse([x - 18 + j * 3, y - 14 + j * 2, x + 18 - j * 5, y + 14 - j * 5], fill=(*(min(255, int(v * (.7 + .16 * j))) for v in q), 255)) for j in range(4)]
    d = dude(d, 320 + s.r.randint(-60, 60), 330 + s.r.randint(-90, 90), (232, 122, 40), 1.5); d = dude(d, 960 + s.r.randint(-60, 60), 400 + s.r.randint(-90, 90), (70, 130, 220), 1.5); x, y = 640 + s.r.randint(-120, 120), 300 + s.r.randint(-60, 60)
    for i in range(9): star(d, x - i * 20, y + i * i * 1.6, 25 - i * 2.4, (255, 220, 90, 255 - i * 27), i * .3)
    star(d, x, y, 34, (255, 226, 96, 255), .2, (180, 110, 20, 255)); s.box(W / 2 - 150, 8, 300, 62, '101a30', 14, o='ffd860', a=220, lw=3); s.t(W / 2, 14, f'{sc[0]} : {sc[1]}', 42, 'fff2c0', mid=True)
    for i, (x, c, nme) in enumerate(((24, 'e87a28', '在路上'), (W - 264, '4682dc', '别跑那么快'))): s.box(x, 12, 240, 52, '0c1424', 8, a=190); s.box(x + 6, 18, 40, 40, c, 6); s.t(x + 54, 16, nme, 18, 'ffffff'); s.box(x + 54, 42, 176, 13, '303a50', 6); s.box(x + 54, 42, s.r.randint(70, 170), 13, '66d070', 6)
    s.box(20, H - 150, 330, 134, '000000', 6, a=120)
    for i, (q, c) in enumerate((('在路上：接住了没', 'ffc890'), ('别跑那么快：差一点！', 'a8d0ff'), ('在路上：你迟到了', 'ffc890'), ('系统：还剩 40 秒', 'f5e070'))): s.t(32, H - 142 + i * 30, q, 19, c)
    for i in range(4): s.box(W - 330 + i * 78, H - 84, 68, 68, '18243c', 10, o='8fb0e0', lw=2); star(s.d, W - 296 + i * 78, H - 50, 22, (*hx(s.r.choice(['ffd050', '70d0ff', 'ff8a70', '9be080'])), 255), i)
    return s
def lobby(seed=1, dark=False):
    """《接住》大厅：浅蓝底，房间列表、好友、聊天、红按钮"""
    s = Scr('dff0fb' if not dark else '1d2c4c', '9fcdf0' if not dark else '101a30', seed); tx = '1c3a60' if not dark else 'd8e6ff'; pn = 'f6fbff' if not dark else '22345a'
    s.grad(0, 0, W, 62, '6fb8ee', '2f7cc8'); star(s.d, 44, 32, 24, (255, 220, 80, 255), .1, (190, 110, 20, 255)); s.t(78, 12, '接住', 34, 'ffffff', 'xing', o='1f5a9a'); 
    for i, q in enumerate(('大厅', '房间', '商店', '背包', '排行')): s.grad(210 + i * 112, 14, 100, 36, 'ffffff' if i == 1 else '9bd0f5', 'cfe8fa' if i == 1 else '4a94d8', 8); s.t(260 + i * 112, 22, q, 19, '1c4a80' if i == 1 else 'ffffff', mid=True)
    s.box(W - 262, 10, 250, 42, '1f5a9a', 8, a=170); s.t(W - 250, 20, '在路上  Lv.17   星星 2,340', 16, 'fff0b8'); s.box(16, 74, 860, 424, pn, 8, o='78b4e4'); s.grad(16, 74, 860, 32, 'cfe6f8', '9ccaf0', 6)
    for x, q in ((36, '房号'), (120, '房间名'), (520, '场地'), (650, '人数'), (760, '状态')): s.t(x, 81, q, 17, '1c4a80')
    nm = ['来个会接的', '新手慢慢玩', '等一个人', '随便打两把', '老地方', '十点前下机', '输了请吃泡面', '别挂机', '认真的来', '就差你了', '雨天场', '练习']; mp = ['操场', '天台', '雨棚', '站台', '后院']
    for i in range(12):
        y = 108 + i * 32; s.box(18, y, 856, 31, ('eaf5fd' if i % 2 else 'ffffff') if not dark else ('263a62' if i % 2 else '1e2f52')); f = s.r.random() < .4
        if i == 2: s.box(18, y, 856, 31, 'ffe9a8')
        q = tx if i != 2 else '1c3a60'; s.t(38, y + 7, '%03d' % (s.r.randint(1, 400)), 16, q); s.t(120, y + 7, nm[i], 17, q); s.t(520, y + 7, s.r.choice(mp), 16, q); s.t(655, y + 7, '2/2' if f else '1/2', 16, q); s.box(756, y + 5, 96, 21, 'e0604c' if f else '58b868', 5); s.t(804, y + 7, '进行中' if f else '等待中', 14, 'ffffff', mid=True)
    s.box(890, 74, 374, 250, pn, 8, o='78b4e4'); s.grad(890, 74, 374, 30, 'cfe6f8', '9ccaf0', 6); s.t(904, 80, '好友 6/23', 16, '1c4a80')
    for i, q in enumerate(('别跑那么快', '阿吉不吃辣', '半糖去冰', '老周', '南门小卖部', '九月')): s.box(904, 112 + i * 34, 28, 28, s.r.choice(['f0a050', '70b0e8', 'e88090', '80c890', 'b0a0e0']), 6); s.t(942, 116 + i * 34, q, 17, tx); s.box(1196, 120 + i * 34, 12, 12, '50c060' if i < 4 else '9aa6b4', 6)
    s.box(16, 508, 860, 168, pn, 8, o='78b4e4')
    for i, (q, c) in enumerate((('【系统】今晚八点到十点，星星双倍', 'd04030'), ('别跑那么快：你到哪了', '2a62a8'), ('在路上：马上马上', '1c3a60'), ('半糖去冰：002 房来人', '1c3a60'), ('别跑那么快：你迟到了！', '2a62a8'))): s.t(30, 516 + i * 26, q, 17, c if not dark else 'e0e8f8')
    s.box(24, 646, 700, 25, 'ffffff', 4, o='90b8dc'); s.grad(734, 646, 132, 25, 'ffd070', 'f0a030', 5); s.t(800, 649, '发送', 15, '703808', mid=True)
    s.grad(890, 336, 374, 160, 'ffe6c0', 'ffc27a', 8); s.t(908, 348, '每日任务', 20, 'a04818'); s.t(908, 380, '接住 30 颗星    21/30', 16, '703818'); s.box(908, 406, 336, 14, 'e8b070', 7); s.box(908, 406, 234, 14, 'e8603a', 7); [star(s.d, 930 + i * 52, 456, 20, (255, 214, 70, 255) if i < 4 else (214, 180, 140, 255), 0, (170, 90, 20, 255)) for i in range(6)]
    s.grad(890, 508, 374, 78, 'ff8a68', 'd8402c', 10); s.t(1077, 526, '快 速 开 始', 32, 'ffffff', o='902010', mid=True); s.grad(890, 598, 180, 74, '9ad86a', '4a9a34', 10); s.t(980, 620, '创建房间', 24, 'ffffff', mid=True); s.grad(1084, 598, 180, 74, '8cc6f4', '3a80cc', 10); s.t(1174, 620, '加入', 24, 'ffffff', mid=True); s.bar(wins=('接住', '聊天')); return s
def desktop(seed, sky, g, n=11): s = hills(seed, sky, g); s.icons(n); s.widget(); s.bar(wins=()); return s
def mine():
    """A 座的桌面：海边、一颗流星；刚上机"""
    s = Scr('16305c', '6aa8c8', 11); a = s.np(); yy, xx = np.mgrid[0:H, 0:W]; hz = 430; g = np.random.default_rng(4); st = np.zeros((H, W), 'f4')
    for _ in range(170): x, y = g.integers(0, W), int(g.random() ** 1.4 * 330); st[y, x] = g.uniform(.3, 1)
    a += (cv2.GaussianBlur(st, (0, 0), 1.1) * 900)[..., None]; c = np.clip((ns(6, f=3, oct=6) - .5) * 3, 0, 1) * np.exp(-((yy - 330) / 110.) ** 2); a = a * (1 - .5 * c[..., None]) + np.array([225, 190, 180]) * .5 * c[..., None]; t = np.clip((xx - 640) / 330., 0, 1); d = np.abs(yy - (250 - (xx - 640) * .5)); a += (np.exp(-(d / (1.2 + 3 * t)) ** 2) * t * ((xx > 640) & (xx < 972)))[..., None] * np.array([255, 235, 190])
    w = ns(9, f=14, oct=5); w = cv2.resize(w[::1, :], (W, H)); sea = np.array([26, 74, 104]) * (.7 + .7 * w[..., None]) + np.exp(-((yy - hz) / 60.) ** 2)[..., None] * np.array([90, 96, 90]); m = np.clip((yy - hz) / 2., 0, 1)[..., None]; a = a * (1 - m) + sea * m; s.arr(a); s.d.polygon([(0, 452), (180, 400), (330, 410), (460, 440), (520, 452)], fill=(18, 34, 50, 255)); s.d.polygon([(780, 470), (880, 470), (862, 492), (798, 492)], fill=(30, 26, 30, 255)); s.d.polygon([(828, 466), (828, 392), (872, 462)], fill=(236, 226, 206, 255)); s.icons(12); s.box(W - 236, 18, 214, 86, '10284a', 6, o='6fa8e8', a=215); [s.t(W - 224, 26 + i * 25, q, 15, c_) for i, (q, c_) in enumerate((('临时卡   01 号机', 'ffe08a'), ('已上机 0 小时 23 分', 'e8f2ff'), ('余额 2.7 元', '9fe0a8')))]; s.bar(wins=()); s.box(W - 62, H - 28, 50, 20, '1a6fc4'); s.t(W - 58, H - 25, '20:40', 14, 'ffffff'); return s
def rpg(seed):
    s = hills(seed, ('6a4a8a', 'f0b080'), ('4a5a3a', '2a3828')); d = s.d
    for i, c in enumerate(((200, 80, 70), (90, 140, 210), (230, 190, 90))): x, y = 860 + i * 90, 330 + i * 66; d = dude(d, x, y, c, 2.); s.box(x - 40, y - 86, 80, 9, '301818', 4); s.box(x - 40, y - 86, s.r.randint(30, 78), 9, 'e05040', 4)
    for i in range(4): x, y = 200 + (i % 2) * 170, 300 + i * 66; d = beast(s, x, y, 78, [(74, 122, 92), (96, 104, 150), (122, 96, 70), (84, 130, 80)][i])
    s.t(640, 200, '-368', 54, 'ffe060', o='802010', mid=True); s.box(880, 520, 380, 180, '1c1430', 10, o='d0a860', a=230, lw=3)
    for i, q in enumerate(('攻击', '法术', '道具', '防御', '召唤', '逃跑')): s.grad(896 + (i % 3) * 120, 536 + (i // 3) * 78, 108, 64, 'd8b878', '8a6030', 8); s.t(950 + (i % 3) * 120, 554 + (i // 3) * 78, q, 24, '2a1408', mid=True)
    s.box(16, 540, 420, 160, '1c1430', 10, o='d0a860', a=210, lw=2)
    for i, q in enumerate(('山魈使出了滚石', '小满受到 126 点伤害', '小满使出了流火', '山魈受到 368 点伤害')): s.t(32, 552 + i * 34, q, 20, 'f0e0c0')
    s.t(640, 18, '第 12 回合   剩 21 秒', 26, 'fff0c0', o='30204a', mid=True); return s
def chat(seed, sky=('7ab8e8', 'e8f4fc')):
    s = hills(seed, sky, ('78b058', '3a7a3a')); s.icons(9)
    for k, (x, y, w, h, nme) in enumerate(((210, 60, 560, 470, '半糖去冰'), (560, 170, 560, 470, '高二三班同学群'))):
        s.win(x, y, w, h, nme); s.box(x + 1, y + 27, w - 150, h - 150, 'f4faff'); yy = y + 40
        for i, q in enumerate(('在吗', '你今天来不来上网', '来 我坐 14 号', '等我十分钟', '给我带瓶水', '好 冰的？', '嗯 快点 开了')):
            r = s.r.random() < .45; w2 = F(16).getlength(q) + 22; X = x + (w - 165 - w2 if r else 14); s.box(X, yy, w2, 28, 'c0e8a0' if r else 'dcecfa', 8); s.t(X + 11, yy + 5, q, 16, '203040'); yy += 40
        s.box(x + w - 142, y + 34, 130, 170, 'cfe4f6', 4, o='a0c0dc'); s.box(x + w - 118, y + 60, 82, 82, s.r.choice(['f0a060', '80b8e0', 'e89098']), 8); s.box(x + 6, y + h - 112, w - 160, 74, 'ffffff', 0, o='a0c0dc'); s.grad(x + w - 240, y + h - 34, 80, 26, 'e0f0fc', '9cc8ec', 4); s.t(x + w - 200, y + h - 30, '发送', 15, '1c4a80', mid=True)
    s.bar(wins=('半糖去冰', '高二三班…')); return s
def web(seed, c='c8402c', kind='news'):
    s = Scr('eef1f5', 'eef1f5', seed); s.grad(0, 0, W, 66, 'd8e6f6', 'a8c6e8'); s.box(90, 34, 760, 25, 'ffffff', 4, o='8aa8c8'); s.t(100, 38, 'www.xiaocheng-bbs.example', 15, '405060'); s.box(8, 5, 230, 27, 'f6fafe', 5); s.t(20, 10, '小城论坛_首页', 14, '304050')
    for i in range(3): s.d.ellipse([10 + i * 26, 36, 32 + i * 26, 58], fill=(110, 160, 215, 255))
    s.box(60, 66, 1160, 654, 'ffffff'); s.grad(60, 72, 1160, 70, c, tuple(int(q * .7) for q in hx(c))); s.t(86, 84, {'news': '小城论坛', 'shop': '好东西集市', 'vid': '看电影'}[kind], 38, 'ffffff', 'xing'); s.box(700, 90, 360, 32, 'ffffff', 3); s.box(1066, 90, 90, 32, 'f0c050', 3); s.t(1111, 96, '搜索', 17, '603010', mid=True)
    if kind == 'news':
        L = ['城南那家砂锅还开着吗', '求推荐便宜的耳机', '出一辆九成新单车', '昨晚停电的举手', '有没有一起打《接住》的', '补课老师求介绍', '这个冬天真冷啊', '谁捡到一串钥匙', '河边的灯修好了', '中午吃什么', '大桥头堵了两小时']
        for i, q in enumerate(L): y = 156 + i * 46; s.box(76, y, 52, 32, 'eaf0f8', 3); s.t(102, y + 7, str(s.r.randint(3, 380)), 16, '7090b0', mid=True); s.t(144, y + 5, q, 20, '2050a8'); s.t(700, y + 8, s.r.choice(['老周', '半糖去冰', '九月', '南门小卖部']), 15, '8090a0'); s.d.line([76, y + 40, 850, y + 40], fill=(225, 230, 238, 255))
        for k in range(2): s.arr(_thumb(s.np(), 876, 156 + k * 270, 330, 180, seed + k)); s.t(880, 344 + k * 270, ('周末河边钓鱼', '新开的网咖')[k], 18, '333333')
    else:
        for i in range(8 if kind == 'shop' else 10):
            n = 4 if kind == 'shop' else 5; w = 1130 // n; X, Y = 76 + (i % n) * w, 160 + (i // n) * 280; hh = 200 if kind == 'shop' else 130; s.arr(_thumb(s.np(), X, Y, w - 16, hh, seed * 7 + i)); s.t(X + 2, Y + hh + 8, s.r.choice(['加绒卫衣 包邮', '七彩键盘', '毛绒拖鞋', '保温杯', '旧手机']) if kind == 'shop' else s.r.choice(['第 12 集', '搞笑合集', '山里的一天', '修车记']), 17, '333333'); s.t(X + 2, Y + hh + 34, ('¥ %d' % s.r.randint(9, 99)) if kind == 'shop' else '%d 万次' % s.r.randint(1, 60), 18, 'd04020')
    s.bar(wins=('小城论坛', '聊天')); return s
def _thumb(a, x, y, w, h, seed):
    """缩略图：几种像照片的小景（傍晚、河边、桌上的东西、人的背影）"""
    g = random.Random(seed); k = seed % 5; sky = [('f0b070', 'f8e0b0'), ('8ab0d0', 'dce8ec'), ('d8c8b0', 'c8b498'), ('304060', '906a70'), ('b8c8b0', 'e8e8d8')][k]; t = np.linspace(0, 1, h)[:, None, None]; c0, c1 = np.array(hx(sky[0]), 'f4'), np.array(hx(sky[1]), 'f4'); im = Image.fromarray(np.clip((c0 * (1 - t) + c1 * t) * (.88 + .2 * ns(seed, w, h, 4, 5)[..., None]), 0, 255).astype('u1')); d = ImageDraw.Draw(im); q = lambda v: tuple(int(v_ * g.uniform(.8, 1.15)) for v_ in v)
    if k in (0, 1, 3):
        for j in range(3): y0 = h * (.50 + .15 * j); d.polygon([(0, h)] + [(X, y0 + h * .06 * math.sin(X / w * g.uniform(4, 12) + j * 2)) for X in range(0, w + 8, 8)] + [(w, h)], fill=q([(110, 100, 80), (84, 92, 70), (50, 56, 48)][j]))
        if k != 1: X = w * g.uniform(.3, .7); d.ellipse([X - h * .09, h * .60, X + h * .09, h * .60 + h * .2], fill=(40, 32, 30)); d.rounded_rectangle([X - h * .16, h * .78, X + h * .16, h * 1.2], int(h * .08), fill=q((120, 60, 50)))
    else:
        d.rectangle([0, h * .68, w, h], fill=q((150, 116, 84)))
        for j in range(g.randint(2, 4)): X = w * g.uniform(.12, .8); W2, H2 = h * g.uniform(.16, .36), h * g.uniform(.25, .5); d.rounded_rectangle([X, h * .82 - H2, X + W2, h * .84], int(h * .05), fill=q(g.choice([(176, 60, 50), (60, 90, 130), (220, 210, 190), (90, 120, 80), (60, 56, 60)])))
    a[y:y + h, x:x + w] = cv2.GaussianBlur(np.asarray(im, 'f4'), (0, 0), 1.2); return a
def video(seed):
    s = hills(seed, ('28406a', 'f0a060'), ('3a3038', '141018')); a = s.np(); yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot(xx - 820, yy - 330); a += np.exp(-(r / 60) ** 2)[..., None] * np.array([255, 220, 160]) + np.exp(-(r / 260))[..., None] * np.array([120, 70, 30]); a[:78] = 6; a[H - 78:] = 6; s.arr(a); d = s.d
    for x, h in ((420, 190), (500, 170)): d.ellipse([x - 20, 520 - h - 34, x + 20, 520 - h + 8], fill=(16, 12, 16, 255)); d.rounded_rectangle([x - 32, 520 - h, x + 32, 600], 14, fill=(16, 12, 16, 255))
    s.t(640, 566, '— 那我们明年还来吗？', 30, 'ffffff', o='101010', mid=True); s.grad(0, H - 46, W, 46, '40444c', '181a20'); s.box(130, H - 28, 900, 7, '5a606c', 3); s.box(130, H - 28, 390, 7, '58a8f0', 3); s.d.polygon([(26, H - 36), (26, H - 12), (48, H - 24)], fill=(230, 235, 240, 255)); s.t(1050, H - 34, '00:41:07 / 1:36:20', 15, 'c8ccd4'); return s
def lock(seed):
    s = Scr('0e3c8a', '061838', seed); a = s.np(); n = ns(seed, f=3, oct=3)[..., None]; yy, xx = np.mgrid[0:H, 0:W]
    for k in range(5): a += np.exp(-((yy - 360 - 160 * np.sin(xx / 300 + k * .7) - k * 24) / 14.) ** 2)[..., None] * np.array([40, 110, 190])
    s.arr(a * (.8 + .4 * n)); s.t(640, 90, '流 星 网 吧', 58, 'ffffff', 'xing', o='0a2a60', mid=True); s.box(420, 230, 440, 270, 'e8f2fc', 12, o='88b8f0', a=235, lw=3); s.t(640, 250, '请登录', 28, '1a4488', mid=True)
    for i, q in enumerate(('卡号', '密码')): s.t(450, 312 + i * 54, q, 22, '1a3a68'); s.box(520, 308 + i * 54, 300, 36, 'ffffff', 4, o='7098c8')
    s.grad(520, 424, 136, 46, '70b0f0', '2a68b8', 6); s.t(588, 434, '上机', 24, 'ffffff', mid=True); s.grad(684, 424, 136, 46, 'e0e8f0', 'a8b8c8', 6); s.t(752, 434, '取消', 24, '304050', mid=True); s.t(640, 560, '本机空闲    办卡请到吧台    未成年人禁止上机', 24, 'ffe890', mid=True); s.t(640, 620, '20:41', 44, 'ffffff', mid=True); return s
def cards(seed):
    s = Scr('1f7a4a', '0f4a30', seed); a = s.np() * (.8 + .4 * ns(seed, f=30, oct=3)[..., None]); s.arr(a); s.d.ellipse([200, 130, 1080, 560], outline=(220, 200, 110, 160), width=5)
    def card(x, y, v, q, k=1.): w, h = 78 * k, 110 * k; s.box(x, y, w, h, 'fbfaf4', 7, o='606060'); c = 'c83028' if q in '♥♦' else '202020'; s.t(x + 7, y + 4, v, int(28 * k), c, 'en'); s.d.ellipse([x + w * .42, y + h * .45, x + w * .82, y + h * .75], fill=(*hx(c), 255))
    V = '3 4 5 6 7 8 9 10 J Q K A 2'.split()
    for i, v in enumerate(sorted((s.r.randrange(13) for _ in range(16)), reverse=True)): card(230 + i * 46, 580, V[v], s.r.choice('♥♦♠♣'), 1.15)
    for i in range(5): card(480 + i * 58, 300, V[4 + i], '♥♠'[i % 2])
    for x in (40, 1130): s.box(x, 220, 110, 130, '123a28', 10, o='d8c070'); s.d.ellipse([x + 25, 232, x + 85, 292], fill=(240, 190, 140, 255)); s.t(x + 55, 306, s.r.choice(['老周', '九月']), 20, 'fff0c0', mid=True)
    s.t(640, 440, '不要      要不起', 26, 'ffe070', mid=True); s.box(0, 0, W, 40, '0a2a1c', a=200); s.t(16, 8, '斗牌大厅  3 倍场   底分 200', 20, 'f0e0a0'); return s
def mmo(seed):
    s = Scr('8ab0c8', '6a8a50', seed); a = s.np(); n = ns(seed, f=6, oct=6)[..., None]; yy = np.linspace(0, 1, H)[:, None, None]; g = np.array([92, 120, 60]) * (.5 + n); m = np.clip((yy - .36) * 30, 0, 1); a = a * (1 - m) + g * m; s.arr(a); d = s.d
    for i in range(9): x = s.r.randint(0, W); y = s.r.randint(240, 360); k = (y - 180) / 100; d.polygon([(x, y - 170 * k), (x - 50 * k, y), (x + 50 * k, y)], fill=(30 + i * 4, 70 + i * 5, 44, 255))
    d.polygon([(560, 260), (760, 260), (760, 140), (660, 70), (560, 140)], fill=(120, 104, 96, 255)); d.rectangle([640, 190, 680, 260], fill=(40, 30, 28, 255)); d = dude(d, 640, 440, (150, 60, 170), 2.4)
    for i in range(4): d = dude(d, s.r.randint(200, 1080), s.r.randint(340, 560), (s.r.randint(60, 220), s.r.randint(60, 160), 80), 1.6); 
    s.box(10, 10, 300, 90, '181818', 8, o='c0a050', a=200); s.box(96, 34, 200, 16, '58c050', 4); s.box(96, 58, 160, 14, '4080e0', 4); s.d.ellipse([18, 16, 88, 90], fill=(180, 120, 90, 255), outline=(220, 190, 100, 255), width=4); s.d.ellipse([1090, 10, 1270, 190], fill=(70, 100, 60, 255), outline=(220, 190, 100, 255), width=6); s.box(330, 640, 620, 70, '181818', 8, o='c0a050', a=220)
    for i in range(10): s.grad(342 + i * 60, 648, 52, 52, *s.r.choice([('f09040', '702010'), ('60b0f0', '103070'), ('90e070', '205020'), ('d080f0', '401060')]), 6)
    s.box(10, 520, 300, 190, '000000', 6, a=130); [s.t(20, 528 + i * 26, q, 17, c) for i, (q, c) in enumerate((('[世界] 收铁矿', 'f0e0a0'), ('[世界] 下副本来个奶', 'f0e0a0'), ('[队伍] 等我抽根烟', '90d0f0'), ('[队伍] 快点', '90d0f0'), ('[系统] 你获得了 旧靴子', 'a0f090'), ('[世界] 收铁矿', 'f0e0a0')))]; return s
def dance(seed):
    s = Scr('2a0a4a', '0a0420', seed); a = s.np(); yy, xx = np.mgrid[0:H, 0:W]; rg = np.random.default_rng(seed)
    for k in range(9): x0 = rg.integers(0, W); a += np.exp(-(((xx - x0) + (yy - 300) * rg.normal(0, .8)) / 26.) ** 2)[..., None] * (rg.random(3) * 130) * np.clip(1 - yy / H, 0, 1)[..., None]
    s.arr(a); d = s.d
    for i in range(3): x = 400 + i * 240; d.ellipse([x - 70, 590, x + 70, 630], fill=(180, 60, 200, 110)); d.ellipse([x - 26, 250, x + 26, 304], fill=(250, 210, 180, 255)); d.polygon([(x - 44, 310), (x + 44, 310), (x + 30, 450), (x - 30, 450)], fill=((240, 80, 140, 255), (90, 200, 240, 255), (250, 200, 60, 255))[i]); d.line([x - 40, 320, x - 90, 380 - i * 60], fill=(250, 210, 180, 255), width=16); d.line([x + 40, 320, x + 96, 270 + i * 50], fill=(250, 210, 180, 255), width=16); d.line([x - 14, 450, x - 40, 610], fill=(60, 60, 90, 255), width=24); d.line([x + 14, 450, x + 36, 610], fill=(60, 60, 90, 255), width=24)
    s.box(340, 640, 600, 60, '000000', 30, a=150)
    for i in range(8): x = 380 + i * 74; c = s.r.choice(['ff6090', '60d0ff', 'ffe060', '80f080']); s.d.regular_polygon((x, 670, 24), 3, rotation=s.r.choice([0, 90, 180, 270]), fill=hx(c))
    s.t(640, 40, 'PERFECT  x 27', 56, 'fff0a0', 'en', o='c02080', mid=True); return s
def race(seed):
    s = Scr('4aa0e0', 'f0e0c0', seed); a = s.np(); yy, xx = np.mgrid[0:H, 0:W]; n = ns(seed, f=16, oct=4); t = np.clip((yy - 300) / 420, 1e-3, 1); c = 640 + 160 * (1 - t) ** 2; wd = 30 + 640 * t; g = yy > 300; z = 1 / t; st = (np.floor(z * 5) % 2) == 0; rd = np.abs(xx - c) < wd; kb = np.abs(np.abs(xx - c) - wd) < 6 + 34 * t; ln = (np.abs(xx - c) < 2 + 9 * t) & st
    col = np.where(st[..., None], np.array([96, 150, 70]), np.array([84, 136, 60])) * (.7 + .6 * n[..., None]); col = np.where(rd[..., None], np.array([92, 92, 98]) * (.85 + .3 * n[..., None]), col); col = np.where(kb[..., None], np.where(st[..., None], np.array([220, 60, 50]), np.array([240, 240, 236])), col); col = np.where(ln[..., None], np.array([240, 236, 220]), col); s.arr(np.where(g[..., None], col, a)); d = s.d
    for x, y, k, cc in ((640, 610, 1.6, (232, 96, 40)), (760, 400, .6, (60, 110, 220)), (640, 360, .35, (240, 210, 60))): d.rounded_rectangle([x - 90 * k, y - 50 * k, x + 90 * k, y + 30 * k], 16 * k, fill=(*cc, 255)); d.rounded_rectangle([x - 60 * k, y - 84 * k, x + 60 * k, y - 40 * k], 14 * k, fill=(30, 40, 60, 255)); [d.rectangle([x + q * 78 * k - 16 * k, y + 14 * k, x + q * 78 * k + 16 * k, y + 50 * k], fill=(20, 20, 22, 255)) for q in (-1, 1)]; d.rectangle([x - 80 * k, y - 28 * k, x - 50 * k, y - 14 * k], fill=(255, 80, 60, 255)); d.rectangle([x + 50 * k, y - 28 * k, x + 80 * k, y - 14 * k], fill=(255, 80, 60, 255))
    s.t(30, 20, '2 / 8', 54, 'ffffff', 'en', o='203050'); s.t(1000, 24, '1:07.42', 44, 'ffe060', 'en', o='203050'); s.t(1020, 640, '168 km/h', 46, 'ffffff', 'en', o='203050'); return s
def farm(seed):
    s = Scr('78b050', '5a9040', seed); a = s.np() * (.75 + .5 * ns(seed, f=12, oct=5)[..., None]); s.arr(a); d = s.d
    for i in range(24):
        cx, cy = 340 + (i % 6) * 104 - (i // 6) * 60, 210 + (i // 6) * 92 + (i % 6) * 14; d.polygon([(cx, cy - 34), (cx + 62, cy), (cx, cy + 34), (cx - 62, cy)], fill=(124, 82, 48, 255), outline=(84, 54, 30, 255)); c = s.r.choice([(240, 90, 60), (250, 200, 60), (110, 200, 70), (180, 100, 200), None])
        if c: [d.ellipse([cx + q * 20 - 12, cy - 30 - abs(q) * -6, cx + q * 20 + 12, cy - 6 - abs(q) * -6], fill=(*c, 255), outline=(40, 80, 30, 255)) for q in (-1, 0, 1)]
    d.polygon([(960, 120), (1160, 120), (1190, 200), (930, 200)], fill=(200, 80, 60, 255)); d.rectangle([960, 200, 1160, 320], fill=(236, 214, 170, 255)); d.rectangle([1030, 240, 1090, 320], fill=(120, 80, 50, 255)); s.box(0, 0, W, 50, '6a4a28', a=220); s.t(20, 10, '小满的菜地   Lv.22    金币 18,420', 26, 'ffeeb0'); s.box(360, 630, 560, 76, '7a5428', 14, o='e0c080', a=230, lw=3)
    for i in range(6): s.grad(378 + i * 90, 642, 74, 54, 'ffeec0', 'd0a050', 10); s.t(415 + i * 90, 656, '锄水肥收偷卖'[i], 26, '60300c', mid=True)
    return s
def music(seed):
    s = hills(seed, ('182848', '4a5a90'), ('283858', '101828')); s.icons(6); s.win(330, 90, 640, 520, '听歌', '304058', '1a2234')
    for i, q in enumerate(('路灯下的单车', '第七个夏天', '河对岸', '不着急', '小卖部门口', '雨停在八点', '旧操场', '你先走')): s.box(344, 126 + i * 40, 250, 36, '2c3a58' if i != 5 else '4a78c0', 4); s.t(358, 133 + i * 40, q, 18, 'dce6f8')
    for i, q in enumerate(('雨停在八点', '我还没有走远', '你说等一等', '等到路灯都亮了', '桌上的面还热着')): s.t(785, 170 + i * 50, q, 26 if i == 2 else 20, 'ffd880' if i == 2 else '90a0c0', mid=True)
    s.box(350, 520, 600, 8, '40506c', 4); s.box(350, 520, 260, 8, '60b0ff', 4); s.d.ellipse([620, 544, 668, 592], fill=(96, 176, 255, 255)); s.widget(); s.bar(wins=('听歌', '聊天')); return s
def gems(seed):
    s = Scr('3a2060', '181030', seed); s.arr(s.np() * (.7 + .6 * ns(seed, f=5)[..., None])); C6 = ['f05050', '50b0f0', '60d060', 'f8d040', 'c060e0', 'f09030']; s.box(350, 60, 600, 600, '20143c', 12, o='c0a0f0', a=220, lw=4)
    for i in range(64): x, y = 362 + (i % 8) * 73, 72 + (i // 8) * 73; c = s.r.choice(C6); s.box(x, y, 68, 68, '342458' if (i + i // 8) % 2 else '2a1c4a', 6); s.d.regular_polygon((x + 34, y + 34, 27), {'f05050': 6, '50b0f0': 4, '60d060': 8, 'f8d040': 5, 'c060e0': 3, 'f09030': 7}[c], fill=hx(c), outline=(255, 255, 255)); s.d.ellipse([x + 20, y + 14, x + 34, y + 26], fill=(255, 255, 255, 130))
    s.t(170, 120, '第 36 关', 36, 'ffe8a0', mid=True); s.t(170, 220, '48,200', 48, 'ffffff', 'en', mid=True); s.t(170, 330, '剩 9 步', 34, 'ffb0a0', mid=True); return s
def result(seed):
    s = match(seed, ('3a5a9a', '2a4a84'), 'c0d8ff'); s.im = Image.blend(s.im, Image.new('RGB', (W, H), (10, 14, 30)), .5); s.d = ImageDraw.Draw(s.im, 'RGBA'); s.box(320, 150, 640, 420, 'f4f0e0', 18, o='e8a040', lw=6); s.t(640, 176, '接住了！', 64, 'd86a20', 'xing', mid=True); [star(s.d, 520 + i * 120, 320, 46, (255, 210, 60, 255), 0, (190, 110, 20, 255)) for i in range(3)]; s.t(640, 400, '12 颗    最长连接 7', 30, '604020', mid=True); s.grad(380, 470, 240, 66, '9ad86a', '4a9a34', 12); s.t(500, 486, '再来一局', 30, 'ffffff', mid=True); s.grad(660, 470, 240, 66, 'c8ccd4', '8890a0', 12); s.t(780, 486, '退出', 30, 'ffffff', mid=True); return s
def nosig(seed): s = Scr('050608', '030304', seed); s.box(500, 300, 280, 110, '1838a0', 0, o='a0b8f0', lw=2); s.t(640, 340, '无信号输入', 28, 'ffffff', mid=True); return s
def novel(seed):
    s = Scr('cfe4c8', 'c6dcc0', seed); s.grad(0, 0, W, 60, 'd8e6f6', 'a8c6e8'); s.box(90, 28, 760, 25, 'ffffff', 4, o='8aa8c8'); s.box(140, 60, 1000, 626, 'dcecd4'); s.t(640, 84, '第二百一十七章  渡口', 32, '304030', mid=True); q = '船靠岸的时候天已经黑透了，岸上只有一盏灯。他把斗笠往下压了压，没有急着起身。撑船的老人也不催，坐在船尾慢慢地装烟。风从上游下来，带着一点烧草的味道。过了很久他才问，这里往北走，还有几天的路。老人说，那要看你急不急。'
    for i in range(14): s.t(180, 146 + i * 38, ('　　' if i % 5 == 0 else '') + ''.join(q[(i * 17 + j) % len(q)] for j in range(36 if i % 5 != 4 else 14)), 25, '3a4a38', 'song')
    s.bar(wins=('渡口', '聊天')); return s
def plat(seed):
    s = hills(seed, ('70c8f0', 'e0f4ff'), ('60b050', '3a8038')); d = s.d
    for x, y, n in ((0, 600, 9), (560, 600, 6), (980, 520, 5), (360, 430, 3), (700, 330, 4)):
        for i in range(n): X = x + i * 60; d.rectangle([X, y, X + 59, y + 59], fill=(168, 104, 56, 255), outline=(110, 64, 30, 255)); d.rectangle([X, y, X + 59, y + 16], fill=(96, 190, 70, 255))
    for i in range(6): star(d, 720 + i * 44, 280, 17, (255, 214, 60, 255), 0, (180, 110, 20, 255))
    d = dude(d, 420, 390, (232, 122, 40), 1.6); d.ellipse([1040, 470, 1110, 520], fill=(130, 70, 160, 255)); s.t(24, 16, '★ x 38      第六关', 34, 'ffffff', o='305070'); return s
def strat(seed):
    s = Scr('4a78a8', '386490', seed); n = ns(seed, f=4, oct=5); a = s.np(); L = n > .5; c = np.where((n > .68)[..., None], np.array([128, 110, 84]), np.array([104, 140, 74])) * (.7 + .6 * ns(seed + 1, f=20)[..., None]); s.arr(np.where(L[..., None], c, a)); d = s.d
    for i in range(24): x, y = s.r.randint(60, W - 60), s.r.randint(80, H - 160); q = s.r.choice([(210, 60, 50), (60, 100, 210)]); d.rectangle([x - 14, y - 12, x + 14, y + 12], fill=(*q, 255), outline=(20, 20, 20, 255)); d.polygon([(x - 18, y - 12), (x, y - 28), (x + 18, y - 12)], fill=(230, 220, 190, 255))
    s.box(0, H - 140, W, 140, '3a2c20', o='b08a50', lw=4); s.box(16, H - 126, 190, 112, '4a7848', 4, o='b08a50'); [s.grad(780 + (i % 6) * 78, H - 126 + (i // 6) * 58, 70, 50, 'c0a070', '705030', 5) for i in range(12)]; s.box(0, 0, W, 34, '3a2c20'); s.t(20, 6, '粮 820    木 1,340    铁 260    人口 87/120', 20, 'f0dca0'); return s
def load(seed):
    s = hills(seed, ('1a2a5a', 'e07a60'), ('3a2a4a', '140e20')); d = s.d; star(d, 860, 200, 60, (255, 220, 100, 255), .2, (255, 240, 180, 255)); d = dude(d, 380, 470, (232, 122, 40), 3.); d = dude(d, 640, 500, (70, 130, 220), 3.); s.t(640, 60, '接 住', 110, 'ffffff', 'xing', o='30204a', mid=True); s.box(240, 640, 800, 22, '101020', 11, o='ffffff', lw=2); s.box(243, 643, 520, 16, 'ffc040', 8); s.t(640, 600, '小提示：星星落地前两秒会闪', 22, 'fff0d0', o='201830', mid=True); return s
def doc(seed):
    s = Scr('9ab0c8', '9ab0c8', seed); s.grad(0, 0, W, 90, 'e4eefa', 'b8cfea'); s.t(12, 6, '年终总结（改3）.doc', 15, '304058'); [s.box(14 + i * 34, 34, 26, 22, s.r.choice(['f0c060', '80b0e0', 'e08070', '90c890', 'ffffff']), 3) for i in range(24)]; s.box(230, 100, 820, 590, 'ffffff', o='708090'); s.t(640, 130, '年终总结', 34, '202020', 'song', mid=True)
    for i in range(12): s.t(300, 200 + i * 36, ['　　今年以来，在各位领导和同事的帮助下，本人认真', '完成了仓库的收发和登记工作，全年没有出过大的差错。', '现将一年的工作情况总结如下：', '　　一、上半年重新整理了三号库的货架，按类别贴了标', '签，找东西比以前快了一半还多。', '　　二、七月发大水的时候，和老周两个人连夜把一楼的', '货搬到了二楼，保住了大部分。', '　　三、学会了用电脑做表，以后不用手抄了。', '　　不足之处：有时候脾气急，和司机师傅吵过两次架，', '明年一定改正。', '　　明年的打算：', '　　'][i], 24, '303030', 'song')
    s.bar(wins=('年终总结', '小城论坛')); return s
L = [mine, lambda: lobby(1), lambda: match(2), lambda: match(31, ('4a86a8', '3a7498'), 'e0f4ff', (3, 5)), lambda: rpg(4), lambda: chat(5), lambda: web(6), lambda: video(7), lambda: lock(8), lambda: desktop(23, ('f0a868', 'fce8c8'), ('a86a3a', '5a3820'), 14), lambda: cards(10), lambda: mmo(12), lambda: lobby(13, True), lambda: web(14, 'e87830', 'shop'), lambda: dance(15), lambda: race(16),
     lambda: farm(17), lambda: music(18), lambda: web(19, '3a78c8', 'vid'), lambda: gems(20), lambda: chat(21, ('e8b8c8', 'fcf0f4')), lambda: result(22), lambda: nosig(23), lambda: novel(24), lambda: doc(25), lambda: plat(26), lambda: strat(27), lambda: load(28)]
def post(a, i, k=1.):
    """像拍下来的屏幕：扫描线、偏色、角上暗、轻微糊"""
    g = np.random.default_rng(i); a = a.astype('f4') / 255; h, w = a.shape[:2]; a = cv2.GaussianBlur(a, (0, 0), .7 * k); tint = np.array([1, 1, 1]) + g.normal(0, .03, 3) + np.array([-.045, .0, .03]); a = a * tint; yy, xx = np.mgrid[0:h, 0:w]; a *= (1 - .05 * (np.sin(yy * 2 * np.pi / max(3, 3 * k)) * .5 + .5))[..., None]; r = ((xx / w - .5) ** 2 + (yy / h - .5) ** 2); a *= (1 - .45 * r)[..., None]; a = .012 + a * .985; return (np.clip(a, 0, 1) * 255).astype('u1')
if __name__ == '__main__':
    pick = [int(q) for q in sys.argv[1:]] or range(len(L)); p = f'{OUT}/scr.png' ; at = f'{OUT}/scr.jpg'; A = cv2.imread(at)[..., ::-1].copy() if os.path.exists(at) and len(sys.argv) > 1 else np.zeros((2048, 2048, 3), 'u1')
    for i in pick:
        im = L[i]().im; x, y = (i % 4) * 512, (i // 4) * 288; A[y:y + 288, x:x + 512] = post(np.asarray(im.resize((512, 288), Image.LANCZOS)), i, .6)
        if i < 3: b = im if i != 2 else im.crop((160, 0, 1120, 720)); cv2.imwrite(f'{OUT}/scr_{i:02d}.jpg', post(np.asarray(b), i)[..., ::-1], Q)
    cv2.imwrite(at, A[..., ::-1], Q); print('ok')
