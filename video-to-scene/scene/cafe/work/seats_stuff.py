"""杂物图集 tex/seats/stuff_{base,orm,nor}.jpg：全部虚构的牌子。.venv/bin/python scene/cafe/work/seats_stuff.py"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
from cafe import seats_layout as SL
from seats_scr import Scr, F, hx, ns
import random, math
N = 2048; base = np.full((N, N, 3), .5, 'f4'); rough = np.full((N, N), .5, 'f4'); hei = np.zeros((N, N), 'f4'); rg = np.random.default_rng(3); PI = math.pi
class P(Scr):
    """在 2 倍大小上画，缩回去"""
    def __init__(s, name, top, bot=None):
        s.name = name; s.x, s.y, s.w, s.h = SL.ST_[name]; s.W, s.H = s.w * 2, s.h * 2; a, b = np.array(hx(top), 'f4'), np.array(hx(bot or top), 'f4'); t = np.linspace(0, 1, s.H)[:, None, None]; s.im = Image.fromarray(np.broadcast_to(a * (1 - t) + b * t, (s.H, s.W, 3)).astype('u1').copy()); s.r = random.Random(hash(name) % 99); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def put(s, r=.4, wear=.12, worn=(.8, .78, .74), h=None):
        a = np.asarray(s.im.resize((s.w, s.h), Image.LANCZOS), 'f4') / 255; n = ns(len(s.name) * 7 + s.x, s.w, s.h, 6, 6)[..., None]; f = ns(s.y + 5, s.w, s.h, 60, 3)[..., None]; a = a * (1 - .16 * n * wear * 4) + 0; k = np.clip((n - .74) * 6, 0, 1) * np.clip(f * 2 - .7, 0, 1) * wear * 3; a = a * (1 - k) + np.array(worn) * k; q = np.s_[s.y:s.y + s.h, s.x:s.x + s.w]; base[q] = np.clip(a, 0, 1); rough[q] = np.clip(r + .25 * (n[..., 0] - .5) + .1 * (f[..., 0] - .5), .05, 1)
        if h is not None: hei[q] = h
        return q
    def tx(s, x, y, t, sz, c, k='hei', o=None, mid=True, ow=6):
        f = F(sz, k); x -= f.getlength(t) / 2 if mid else 0; s.d.text((x, y), t, font=f, fill=(*hx(c), 255), stroke_width=ow if o else 0, stroke_fill=hx(o) if o else None)
    def bars(s, x, y, w, h):
        s.d.rectangle([x, y, x + w, y + h], fill=(255, 255, 255, 255)); q = x + 6
        while q < x + w - 8: k = s.r.choice([2, 3, 5, 7]); s.d.rectangle([q, y + 5, q + k, y + h - 16], fill=(20, 20, 20, 255)); q += k + s.r.choice([2, 4, 6])
    def small(s, x, y, w, n, c, sz=16): [s.d.text((x, y + i * sz * 1.35), ''.join(s.r.choice('配料水白砂糖茶叶净含量保质期十二个月请置于阴凉处生产日期见瓶口') for _ in range(int(w / sz))), font=F(sz), fill=(*hx(c), 230)) for i in range(n)]
def leaf(d, x, y, r, a, c): P_ = [(x + r * t * math.cos(a) + s * r * .28 * math.sin(PI * t) * -math.sin(a), y + r * t * math.sin(a) + s * r * .28 * math.sin(PI * t) * math.cos(a)) for s, ts in ((1, np.linspace(0, 1, 12)), (-1, np.linspace(1, 0, 12))) for t in ts]; d.polygon(P_, fill=(*hx(c), 255))
# 瓶标
p = P('tea', 'f0c23a', 'e89a1c'); [p.d.ellipse([x - 150, 60, x + 150, 360], fill=(200, 60, 30, 255)) for x in (330, 970)]; [p.tx(x, 110, '橙茶', 130, 'fff4d0', 'xing') for x in (330, 970)]; [p.tx(x, 400, '山 北 茶 饮', 44, '7a2010') for x in (330, 970)]; [leaf(p.d, x, 430, 150, a, '5a8a30') for x in (150, 790) for a in (-2.2, -1.2)]; p.small(560, 120, 200, 12, '6a2810'); p.bars(1130, 350, 130, 120); p.d.rectangle([0, 510, 1280, 580], fill=(190, 50, 26, 255)); p.tx(640, 516, '500 毫升     常温饮用     摇一摇更好喝', 40, 'ffe8b0'); p.put(.32, .10)
p = P('orange', '2f8a3c', '1c5a28'); [p.d.polygon([(x - 200, 470), (x - 60, 200), (x + 10, 300), (x + 90, 150), (x + 230, 470)], fill=(120, 180, 90, 255)) for x in (330, 970)]; [p.tx(x, 60, '绿 坡', 150, 'ffffff', 'xing', '14401c') for x in (330, 970)]; [p.tx(x, 250, '低糖绿茶', 60, 'f8f0a0', o='14401c') for x in (330, 970)]; p.small(560, 100, 170, 10, 'd8f0d0'); p.bars(1140, 380, 120, 110); p.d.rectangle([0, 500, 1280, 580], fill=(240, 220, 90, 255)); p.tx(640, 510, '净含量 500 毫升', 44, '20501c'); p.put(.32, .10)
p = P('water', 'e8f4fc', 'a8d4f0'); [p.d.polygon([(x - 260, 460), (x - 90, 170), (x - 10, 290), (x + 70, 130), (x + 270, 460)], fill=(70, 140, 200, 255)) for x in (330, 970)]; [p.d.polygon([(x + 70, 130), (x + 24, 210), (x + 70, 196), (x + 118, 212)], fill=(255, 255, 255, 255)) for x in (330, 970)]; [p.tx(x, 330, '泉 上 村', 100, 'ffffff', 'xing', '1c5a94') for x in (330, 970)]; p.d.rectangle([0, 0, 1280, 60], fill=(30, 90, 160, 255)); p.tx(640, 6, '饮用天然水   555 ml   饮用天然水   555 ml', 40, 'ffffff'); p.small(570, 150, 150, 9, '1c4a7a'); p.put(.30, .06)
p = P('can', '16181e', '30343e'); [p.d.polygon([(x - 150, 440), (x + 30, 190), (x - 20, 330), (x + 160, 300), (x - 30, 560), (x + 10, 420)], fill=(240, 80, 40, 255)) for x in (330, 970)]; [p.tx(x, 70, '夜 猫', 130, 'ffd040', 'xing', 'a02010') for x in (330, 970)]; [p.tx(x, 580, '维生素能量饮料  250ml', 40, 'e0e4ec') for x in (330, 970)]; p.small(570, 200, 150, 12, 'a0a8b8'); p.bars(1130, 480, 130, 130); q = p.put(.24, .14)
# 面桶
def cup(n, c0, c1, brand, taste, dish, bowl):
    p = P(n, c0, c1); W, H = p.W, p.H
    for x in (480, 1460):
        p.d.ellipse([x + 60, 150, x + 420, 510], fill=(*hx(bowl), 255), outline=(255, 240, 200, 255), width=12)
        for i in range(60): a, r = p.r.random() * 6.28, p.r.random() * 130; X, Y = x + 240 + r * math.cos(a), 330 + r * math.sin(a); b = p.r.random() * 6.28; p.d.arc([X - 50, Y - 30, X + 50, Y + 30], math.degrees(b), math.degrees(b) + 170, fill=(246, 214, 130, 255), width=9)
        for i in range(9): X, Y = x + 240 + p.r.randint(-120, 120), 330 + p.r.randint(-110, 110); p.d.rounded_rectangle([X - 30, Y - 20, X + 30, Y + 20], 9, fill=(*hx(dish), 255), outline=(90, 40, 20, 255), width=3)
        for i in range(22): X, Y = x + 240 + p.r.randint(-140, 140), 330 + p.r.randint(-130, 130); p.d.ellipse([X - 8, Y - 6, X + 8, Y + 6], fill=(90, 160, 60, 255))
        p.tx(x - 150, 60, brand, 120, 'fff0c0', 'xing', '501008'); p.d.rounded_rectangle([x - 330, 230, x + 20, 330], 20, fill=(255, 220, 90, 255)); p.tx(x - 155, 240, taste, 72, '801810'); p.tx(x - 155, 360, '大 桶 装', 64, 'ffffff', o='501008'); p.tx(x - 155, 460, '图片仅供参考', 26, 'ffe0c0')
    p.d.rectangle([0, H - 80, W, H], fill=(255, 220, 90, 255)); p.tx(W / 2, H - 70, '开盖  ·  加调料  ·  冲开水  ·  焖三分钟      开盖  ·  加调料  ·  冲开水  ·  焖三分钟', 44, '801810'); p.d.rectangle([0, 0, W, 26], fill=(250, 250, 246, 255)); p.small(900, 150, 190, 14, 'ffe8c8'); p.put(.55, .10)
cup('cup1', 'c8281c', '8e140e', '老灶台', '红烧牛肉', '8a4020', 'b04818'); cup('cup2', '3a7a34', '1e4a20', '巷口面', '爽口酸菜', 'a8a040', 'c8902c')
for n, c, t, u in (('lid1', 'c8281c', '老灶台', '红烧牛肉面'), ('lid2', '3a7a34', '巷口面', '爽口酸菜面')):
    p = P(n, 'f0ece0'); W = p.W; p.d.ellipse([14, 14, W - 14, W - 14], fill=(*hx(c), 255)); p.d.ellipse([60, 60, W - 60, W - 60], outline=(255, 220, 90, 255), width=10); p.tx(W / 2, 130, t, 130, 'fff0c0', 'xing', '401008'); p.tx(W / 2, 300, u, 70, 'ffe070'); p.tx(W / 2, 410, '沿虚线揭开', 36, 'ffffff'); h = ns(5 + len(t), p.w, p.w, 10, 4) * .6; p.put(.42, .10, h=h)
def bag(n, c0, c1, t, u, c2):
    p = P(n, c0, c1); W, H = p.W, p.H; p.d.polygon([(0, 330), (W, 200), (W, 560), (0, 690)], fill=(*hx(c2), 255)); p.tx(W / 2, 330, t, 200, 'ffffff', 'xing', '401808', ow=12); p.tx(W / 2, 150, u, 62, 'fff0b0'); 
    for i in range(16): X, Y = p.r.randint(60, W - 60), p.r.randint(690, H - 130); p.d.ellipse([X - 66, Y - 44, X + 66, Y + 44], fill=(244, 200, 90, 255) if n == 'chips' else (190, 60, 24, 255), outline=(190, 130, 40, 255) if n == 'chips' else (110, 24, 10, 255), width=6)
    for y in (0, H - 70): p.d.rectangle([0, y, W, y + 70], fill=(*hx(c1), 255)); [p.d.line([x, y, x, y + 70], fill=(255, 255, 255, 40), width=4) for x in range(0, W, 14)]
    p.tx(W / 2, H - 120, '净含量 70 克', 34, 'ffffff'); h = (ns(9, p.w, p.h, 9, 5) - .5) * 5.; p.put(.24, .10, h=h)
bag('chips', 'f0b020', 'c04818', '脆 薯', '原切番茄味', 'c8281c'); bag('spicy', 'b81c14', '58100c', '南门辣', '五毛钱的快乐', 'e89018')
for n, c, t, c2 in (('cig1', 'b02420', '渡口', 'e8c860'), ('cig2', 'e8e4d8', '江城', '2a4a8a')):
    p = P(n, c, c); W, H = p.W, p.H; p.d.rectangle([0, 150, W, 162], fill=(*hx(c2), 255)); p.tx(W / 2, 210, t, 110, c2, 'xing'); p.d.arc([60, 340, W - 60, 460], 180, 360, fill=(*hx(c2), 255), width=8); p.d.rectangle([0, H - 110, W, H], fill=(245, 245, 240, 255)); p.tx(W / 2, H - 92, '吸烟有害健康', 38, '202020'); p.tx(W / 2, H - 46, '尽早戒烟', 32, '202020'); p.put(.30, .12)
# 鼠标垫：磨花的
for n, s0 in (('pad1', 3), ('pad2', 8)):
    p = P(n, '14161c', '0c0e14'); W, H = p.W, p.H; a = np.asarray(p.im, 'f4').copy(); k = ns(s0, W, H, 3, 6)[..., None]; yy, xx = np.mgrid[0:H, 0:W]; g = np.exp(-((xx - W * .68) ** 2 + (yy - H * .42) ** 2) / (2 * (W * .24) ** 2))[..., None]; a += (np.array([150, 60, 26]) if n == 'pad1' else np.array([30, 70, 130])) * g * (k * 1.4); a += np.exp(-np.abs(k - .5) / .012) * g * 60; p.im = Image.fromarray(np.clip(a, 0, 255).astype('u1')); p.d = ImageDraw.Draw(p.im, 'RGBA')
    p.tx(W * .30, H * .70, '流星网吧' if n == 'pad1' else '疾 风', 100, 'b0b4bc', 'xing'); q = p.put(.88, .25, (.30, .29, .28)); X, Y = np.meshgrid(np.linspace(0, 1, p.w), np.linspace(0, 1, p.h)); w = np.exp(-((X - .5) / .22) ** 2 - ((Y - .55) / .25) ** 2) * (.5 + .6 * ns(2, p.w, p.h, 9, 4)); base[q] = base[q] * (1 - w[..., None] * .55) + np.array([.20, .19, .185]) * w[..., None] * .55; rough[q] -= .3 * w; ed = np.minimum.reduce([X, 1 - X, Y, 1 - Y]) < .012; base[q] = np.where((ed & (ns(4, p.w, p.h, 40, 2) > .3))[..., None], np.array([.09, .09, .10]), base[q])
# 椅背头巾：洗旧的印花布
for n, c, c2, t in (('cloth1', '641c1c', 'b89868', '流星网吧'), ('cloth2', 'd8d2c4', '9a2a26', '流星网吧')):
    p = P(n, c); W, H = p.W, p.H; p.tx(W / 2, H * .30, t, 150, c2, 'xing'); p.tx(W / 2, H * .30 + 190, 'LIUXING  NET', 62, c2, 'en'); p.d.rectangle([24, 24, W - 24, H - 24], outline=(*hx(c2), 255), width=5); yy, xx = np.mgrid[0:p.h, 0:p.w]; wv = np.sin(xx * PI / 1.5) * .5 + np.sin(yy * PI / 1.5) * .5; f = ns(3, p.w, p.h, 5, 5)
    q = p.put(.92, .30, (.5, .34, .30) if n == 'cloth1' else (.80, .77, .70), h=wv * .12 + (ns(8, p.w, p.h, 7, 3) - .5) * 2.4); base[q] *= (.90 + .12 * wv[..., None] * .5) * (1 - .30 * np.clip(f * 2 - 1, 0, 1)[..., None] * np.array([.7, .9, 1.])); g = np.exp(-((xx / p.w - .5) / .22) ** 2 - ((yy / p.h - .62) / .20) ** 2)[..., None]; base[q] *= 1 - g * np.array([.18, .24, .32]) * (.5 + .8 * f[..., None])
p = P('note', 'f4f0e2'); p.tx(p.W / 2, 90, '此机已坏', 150, '202028', 'shouzha'); p.tx(p.W / 2, 300, '别再重启了！', 84, 'b02018', 'shouzha'); p.tx(p.W * .72, 420, '网管', 54, '202028', 'shouzha'); p.put(.85, .10, h=(ns(3, p.w, p.h, 3, 3) - .5) * 2)
p = P('slip', 'f4f2ea'); p.tx(170, 30, '流星网吧', 40, '303030'); [p.tx(30, 110 + i * 56, t, 30, '404040', mid=False) for i, t in enumerate(('机号  014', '会员  临时卡', '上机  18:52', '押金  10.00', '泡面  4.50', '橙茶  3.00', '- - - - - - - - -', '合计  17.50', '谢谢光临'))]; p.put(.8, .1)
p = P('pcup', 'f4f4f0'); W, H = p.W, p.H; xs = np.linspace(0, W, 200); [p.d.line([(x, H * (.45 + .12 * k) + 40 * math.sin(x / W * 4 * PI + k)) for x in xs], fill=(60 + 40 * k, 120 + 30 * k, 190, 255), width=26 - 6 * k) for k in range(3)]; p.put(.6, .06)
for n, c, t in (('card', '2a5aa8', '临时上网卡'), ('card2', 'c87820', '会员卡')): p = P(n, c, '102040'); p.tx(p.W / 2, 40, '流星网吧', 60, 'ffffff', 'xing'); p.tx(p.W / 2, 130, t, 44, 'ffe8a0'); p.put(.3, .15)
p = P('butt', 'f2f0ea'); W, H = p.W, p.H; p.d.rectangle([0, 0, W * .5, H], fill=(214, 150, 84, 255)); [p.d.ellipse([x, y, x + 5, y + 4], fill=(240, 200, 140, 255)) for x, y in [(p.r.randint(0, int(W * .48)), p.r.randint(0, H)) for _ in range(160)]]; p.d.rectangle([W * .90, 0, W, H], fill=(60, 56, 54, 255)); p.d.rectangle([W * .84, 0, W * .90, H], fill=(150, 130, 110, 255)); p.put(.85, .1)
p = P('foil', 'c8c8c6', 'b0b0ae'); p.put(.30, .1, h=(ns(6, p.w, p.h, 14, 5) - .5) * 3)
# 直板键盘机的正面（2010 年前后的样子，屏幕黑着）
p = P('mphone', '1c1e24', '121318'); W, H = p.W, p.H; p.d.rounded_rectangle([22, 60, W - 22, 372], 14, fill=(6, 8, 10, 255), outline=(70, 74, 82, 255), width=3); p.d.polygon([(30, 70), (170, 70), (60, 360), (30, 360)], fill=(24, 28, 34, 255)); p.d.rounded_rectangle([130, 26, 210, 38], 6, fill=(4, 4, 5, 255)); hm = np.zeros((H, W), 'f4')
def key(x, y, w, h, t1, t2='', c='3a3e48', tc='e8ecf2'): p.d.rounded_rectangle([x, y, x + w, y + h], 12, fill=(*hx(c), 255), outline=(10, 10, 12, 255), width=3); p.tx(x + w * .36 if t2 else x + w / 2, y + h / 2 - 17, t1, 30, tc, 'en'); t2 and p.tx(x + w * .74, y + h / 2 - 9, t2, 16, 'a8b0bc', 'en'); cv2.rectangle(hm, (int(x + 5), int(y + 5)), (int(x + w - 5), int(y + h - 5)), 1., -1)
key(22, 390, 84, 44, '', c='30343c'); key(W - 106, 390, 84, 44, '', c='30343c'); key(22, 442, 84, 44, '', c='1f6a34'); key(W - 106, 442, 84, 44, '', c='8a2420'); p.d.rounded_rectangle([120, 392, W - 120, 486], 22, fill=(150, 154, 160, 255), outline=(40, 42, 46, 255), width=4); p.d.rounded_rectangle([142, 412, W - 142, 466], 14, fill=(60, 64, 72, 255))
for i, (a_, b_) in enumerate((('1', ''), ('2', 'abc'), ('3', 'def'), ('4', 'ghi'), ('5', 'jkl'), ('6', 'mno'), ('7', 'pqrs'), ('8', 'tuv'), ('9', 'wxyz'), ('*', '+'), ('0', '_'), ('#', ''))): key(22 + (i % 3) * 101, 500 + (i // 3) * 66, 94, 58, a_, b_)
q = p.put(.34, .16, (.42, .42, .42), h=cv2.GaussianBlur(cv2.resize(hm, (p.w, p.h), interpolation=cv2.INTER_AREA), (0, 0), 1.2) * .7); rough[q][int(p.h * .08):int(p.h * .47), 12:-12] = .12
for i in range(4, 32):
    x, y, w, h = SL.TAG(i); im = Image.new('RGB', (w * 3, h * 3), (244, 240, 226)); d = ImageDraw.Draw(im); d.rectangle([6, 6, w * 3 - 7, h * 3 - 7], outline=(180, 40, 30), width=7); d.text((w * 1.5, 150), '%02d' % i, font=F(170, 'en'), fill=(190, 36, 28), anchor='mm'); d.text((w * 1.5, 262), '号 机', font=F(40), fill=(60, 60, 60), anchor='mm'); a = np.asarray(im.resize((w, h), Image.LANCZOS), 'f4') / 255; k = np.clip((ns(i, w, h, 3, 5) - .60) * 5, 0, 1)[..., None]; base[y:y + h, x:x + w] = a * (1 - k * .5) + np.array([.62, .55, .44]) * k * .5; rough[y:y + h, x:x + w] = .42
t = Tex(1., 1., 2048); t.base, t.rough, t.hei = base, rough, hei; t.save('cafe/tex/seats/stuff', 1.); print('stuff ok')
