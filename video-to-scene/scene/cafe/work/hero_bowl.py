"""hero 泡面桶的贴图图集 bowl（2048²）：.venv/bin/python scene/cafe/work/hero_bowl.py
像素分区（左上角 x,y,w,h）：外壁 0,0,2048,480 ｜ 内壁 0,480,2048,400 ｜ 盖子里面 4,888,1000,1000 ｜ 汤面 1010,888,640,640 ｜ 盖子外面 1656,888,388,388 ｜ 料包 1010,1534,1030,350
外壁图：左→右绕一圈（0.43 米），上边是口沿。"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'scene'))
from lib.paint import *
A = Tex(2.048, 2.048, 1000, (.5, .5, .5), .5)
def put(t, x, y, w, h):
    f = lambda a: cv2.resize(a.astype('f4'), (w, h), interpolation=cv2.INTER_AREA); s = np.s_[y:y + h, x:x + w]; A.base[s] = C(f(t.base)); A.rough[s] = C(f(t.rough)); A.metal[s] = C(f(t.metal)); A.hei[s] = f(t.hei) * (w / t.w) / 1000
RED = (.72, .045, .055); YEL = (.93, .74, .10); CRM = (.97, .93, .82)
def logo(t, cx, cy, s, sub=True):
    """呼噜噜：白字黑影"""
    for dx, dy, col in ((.018, -.022, (.06, .02, .02)), (.008, -.010, (.06, .02, .02)), (0, 0, (.98, .97, .94))):
        for i, (ch, k, ry) in enumerate((('呼', 1.12, .02), ('噜', .92, -.05), ('噜', 1.0, .07))):
            w = 2 if col[0] < .5 else 1
            for ex in ((0, 0), (.006, 0), (0, .006), (.006, .006))[:4 if w == 2 else 3]: t.text(cx + s * (-1.45 + i * .96 + dx + ex[0]), cy + s * (.55 + ry + dy + ex[1]), ch, 'xing', s * k, col, .05, jitter=0, alpha=1.)
def band(t, x0, y0, x1, y1, col, amt=1., soft=9000): t.mix(C((t.X - x0) * soft) * C((x1 - t.X) * soft) * C((t.Y - y0) * soft) * C((y1 - t.Y) * soft), col, amt)
def bars(t, x, y, w, h, seed=3):
    band(t, x - .002, y - .0035, x + w + .002, y + h + .001, (.96, .96, .94)); r = np.random.default_rng(seed); q = x
    while q < x + w - .0006: b = r.choice([.00033, .00033, .00066, .001]); band(t, q, y, min(q + b, x + w), y + h, (.05, .05, .05)); q += b + r.choice([.00033, .00066, .00066, .001])
    t.text(x, y - .0002, '6 900417 208840', 'en', .0026, (.05, .05, .05), jitter=0)
def food(t, cx, cy, r):
    """包装上的面碗照片：用我们自己渲的面（out/food.png，圆图），没有就先画一团"""
    import os; p = f'{R}/out/food.png'
    d = np.hypot(t.X - cx, (t.Y - cy)) / r
    if os.path.exists(p): t.image(p, cx - r, cy - r, 2 * r, 2 * r)
    else: t.mix(C((1 - d) * 40), (.72, .33, .08)); t.mix(C((.9 - d) * 20) * (np.sin(t.X * 3000 + 6 * t.noise(60, 2)) > 0), (.93, .75, .42))
def face(t, x):
    """正面一幅（宽 .115）"""
    d = np.hypot((t.X - x) / .062, (t.Y - .036) / .052); t.mix(C((1 - d) * 3) * .9, (.86, .20, .06), .8); food(t, x + .012, .022, .029); logo(t, x + .002, .076, .025)
    s = C((t.Y - .0500 - (t.X - x) * .10) * 9000) * C((.0600 + (t.X - x) * .10 - t.Y) * 9000) * C((t.X - x + .046) * 9000) * C((x + .046 - t.X) * 9000); t.mix(s, YEL); t.text(x - .034, .0580, '红 烧 牛 肉 味', 'hei', .0072, (.45, .02, .02), .08, jitter=0, spacing=1); t.text(x - .052, .036, '料\n足', 'li', .009, (.99, .95, .80), jitter=.01); t.text(x + .036, .0135, '图案仅供参考', 'hei', .0019, CRM, jitter=0); t.text(x - .054, .0085, '净含量：112克 面饼 85克', 'hei', .0030, CRM, jitter=0)
def wrap():
    t = Tex(.43, .100, 4763, RED, .30, seed=5); t.mix(C(t.Y / .1) * .35, (.86, .10, .06)); t.mix(C((.018 - t.Y) / .018), (.42, .02, .03), .6)
    band(t, 0, .0935, .43, .0955, YEL); band(t, 0, .0965, .43, .0972, CRM); face(t, .075); face(t, .290)
    # 黄底说明一块：配料表、做法、条码
    band(t, .143, .004, .226, .0915, YEL); band(t, .1445, .0055, .2245, .090, (.96, .80, .20)); ink = (.20, .06, .03); t.text(.147, .0885, '呼噜噜桶面  红烧牛肉味', 'hei', .0042, ink, jitter=0)
    t.text(.147, .0828, '配料：面饼（小麦粉、棕榈油、淀粉、食用盐、葱汁）\n酱包（牛油、豆瓣酱、牛肉、姜、蒜、八角、食用香精）\n粉包（食用盐、味精、白砂糖、辣椒粉、胡椒粉）\n菜包（脱水葱、脱水胡萝卜、脱水卷心菜、牛肉粒）\n贮存条件：阴凉干燥处，避免阳光直射\n保质期：六个月    生产日期：见桶底\n过敏提示：含有小麦、大豆制品', 'hei', .0021, ink, jitter=0, spacing=1.42)
    for i, s in enumerate(('撕开', '放料', '加水', '等着')): x = .149 + i * .0185; band(t, x, .037, x + .0165, .0555, CRM); t.text(x + .0010, .0549, str(i + 1), 'en', .0038, (.70, .05, .05), jitter=0); t.text(x + .0040, .0425, s, 'hei', .0036, ink, jitter=0); t.mix(C(1.2 - np.abs(np.hypot(t.X - x - .0085, t.Y - .0475) - .0033) / .0004), (.70, .08, .05)); t.mix(C((.0004 - np.abs(t.X - x - .0085 - .0012 * i + .0015)) * 9000) * (np.abs(t.Y - .0495) < .0036), (.70, .08, .05))
    t.text(.149, .0345, '面要泡三分钟，人不要迟到。', 'kai', .0050, (.60, .04, .04), jitter=0); t.text(.147, .0268, '客服：周一至周五 9:00—17:30\n小心烫手  请勿微波加热', 'hei', .0024, ink, jitter=0, spacing=1.4); bars(t, .190, .010, .031, .013)
    band(t, .358, .004, .424, .0915, (.80, .06, .06)); t.text(.361, .0885, '营养成分表', 'hei', .0045, CRM, jitter=0)
    for i, (a, b, c) in enumerate((('项目', '每份', 'NRV%'), ('能量', '1986千焦', '24%'), ('蛋白质', '9.6克', '16%'), ('脂肪', '21.4克', '36%'), ('碳水化合物', '60.2克', '20%'), ('钠', '2218毫克', '111%'))): y = .0805 - i * .0052; band(t, .360, y - .0044, .422, y - .0042, CRM); [t.text(xx, y, q, 'hei', .0030, CRM, jitter=0) for xx, q in ((.3615, a), (.386, b), (.408, c))]
    t.text(.361, .044, '注水线在桶内壁', 'hei', .0032, CRM, jitter=0); t.text(.361, .036, '呼噜噜食品有限公司\n出品', 'hei', .0032, CRM, jitter=0, spacing=1.4); t.mix(C((.0052 - np.abs(t.X - .412)) * 9000) * C((.0052 - np.abs(t.Y - .016)) * 9000), CRM); t.text(.4078, .0205, '桶', 'li', .0080, (.75, .05, .05), jitter=0)
    # 旧：手指印、油点、口沿下磨白、接缝
    n = t.noise(30, 4); t.rough += (n - .5) * .16; t.mix(C((n - .6) * 3), (.80, .72, .70), .10); m = C(1 - np.abs(t.X - .4285) / .0004); t.mix(m, (.94, .90, .86), .85, hei=.12); t.mix(C((.0014 - t.Y) / .0014) * C(t.noise(80, 3) * 2.2 - .5), (.95, .92, .88), .8, rough=.7)
    for _ in range(46): x, y = t.rng.uniform(0, .43), t.rng.uniform(.03, .098); t.mix(C(1.4 - np.hypot(t.X - x, (t.Y - y) * .7) / t.rng.uniform(.0003, .0011)), (.80, .36, .08), .6, rough=.12)
    t.drip(.262, .094, .040, .0009, (.75, .35, .12), .8); t.drip(.2645, .094, .018, .0007, (.75, .35, .12), .7); return t
def inner():
    """内壁：白色淋膜纸，汤泡过的地方染黄，口沿下干净；油星子、辣椒末、葱花贴着。图上边是口沿，下边是桶底；汤面在 .070"""
    t = Tex(.43, .100, 4763, (.945, .930, .895), .30, seed=9); y = t.Y; w = (t.noise(14, 4) - .5) * .010 + (t.noise(3, 3, stretch=(1, .3)) - .5) * .014; f = C((.0945 + w - y) / .014); t.mix(f, (.965, .840, .590), .50); t.mix(C((.0840 + w * 1.2 - y) / .009), (.94, .70, .36), .45); t.mix(C((.0772 + w * .22 - y) / .0030), (.78, .36, .11), .85)
    e = np.exp(-((y - .091 - w) / .0016) ** 2) * C(t.noise(20, 3) * 1.6 - .5); t.mix(e, (.94, .76, .48), .28); t.rough = t.rough - .12 * f
    for x0 in t.rng.uniform(0, .43, 11): t.drip(x0, t.rng.uniform(.078, .094), t.rng.uniform(.008, .022), t.rng.uniform(.0010, .0030), (.97, .80, .52), .40)
    for _ in range(95): x, q = t.rng.uniform(0, .43), .076 + abs(t.rng.normal(0, .011)); r = float(np.exp(t.rng.normal(np.log(.00042), .45))); a = t.rng.uniform(0, 3.14); u, v = (t.X - x) * np.cos(a) + (y - q) * np.sin(a), -(t.X - x) * np.sin(a) + (y - q) * np.cos(a); t.mix(C(1.6 - np.hypot(u * t.rng.uniform(.35, 1), v) / r), ((.90, .52, .16) if t.rng.random() < .72 else (.60, .16, .05)), t.rng.uniform(.4, .9), rough=.12, hei=.05)
    q = int(.09 * t.W); k = np.linspace(0, 1, q)[None, :] ** 1.5      # 头尾对上，桶里看不到接缝
    for A_ in (t.base, t.rough, t.hei): f = A_[:, :q][:, ::-1].copy(); kk = k[..., None] if A_.ndim == 3 else k; A_[:, -q:] = A_[:, -q:] * (1 - kk) + f * kk
    return t
def lid_in():
    """盖子里面：铝箔复一层白膜，热封圈一圈压纹，蒸汽水珠干了的印，几处汤点"""
    t = Tex(.150, .150, 6600, (.90, .90, .895), .19, seed=4); d = np.hypot(t.X - .075, t.Y - .075); a = np.arctan2(t.Y - .075, t.X - .075); t.metal[:] = .97; n = t.noise(60, 4, .6); t.rough += (n - .5) * .06; t.base = C(t.base * (1 + (t.noise(7, 3)[..., None] - .5) * .06)); s = C(1.4 - np.abs(d - .0665) / .0021); t.mix(s, (.89, .885, .87), .65, rough=.42); t.metal = t.metal * (1 - .35 * s); t.hei += s * .05 + np.sin(a * 200) * C(1.2 - np.abs(d - .0665) / .0016) * .02 + C(1.3 - np.abs(d - .0640) / .0004) * -.05
    t.hei += (t.noise(14, 3) - .5) * .5; g = np.random.default_rng(31)      # 揉过的直折痕：一侧亮一侧暗
    for _ in range(75):
        x, y, q = g.uniform(0, .15), g.uniform(0, .15), g.uniform(0, 3.14); l = g.uniform(.008, .055); u, v = (t.X - x) * np.cos(q) + (t.Y - y) * np.sin(q), -(t.X - x) * np.sin(q) + (t.Y - y) * np.cos(q); e = C((l / 2 - np.abs(u)) / (l * .3)); h = g.uniform(.05, .26) * g.choice((-1, 1)); t.hei += e * h * np.exp(-np.abs(v) / g.uniform(.0004, .0022)); t.mix(e * np.exp(-(v / .00016) ** 2), (.95, .95, .94), .30)
    t.mix(C((n - .74) * 4), (.88, .85, .78), .10)
    for _ in range(34): r0 = .062 * np.sqrt(t.rng.random()); q = t.rng.uniform(0, 6.28); x, y = .075 + r0 * np.cos(q), .075 + r0 * np.sin(q); r = float(np.exp(t.rng.normal(np.log(.0006), .5))); m = C(1.5 - np.hypot(t.X - x, (t.Y - y) * t.rng.uniform(.6, 1)) / r); t.mix(m, (.80, .46, .15), t.rng.uniform(.3, .75), rough=.12); t.metal = t.metal * (1 - .7 * m)
    for x, y, r, k in ((.098, .066, .0085, .42), (.088, .058, .0045, .5), (.052, .096, .0050, .4)): m = t.blob(x, y, r, 14, .7) * C(t.noise(120, 3) * 1.8 - .3); t.mix(m, (.86, .58, .24), k, rough=.12); t.metal = t.metal * (1 - .6 * m)
    return t
def lid_out():
    t = Tex(.150, .150, 2600, RED, .32, seed=6); t.mix(C((.075 - np.hypot(t.X - .075, t.Y - .075)) / .075), (.88, .16, .06), .7); d = np.hypot(t.X - .075, t.Y - .075); t.mix(C(1.5 - np.abs(d - .0645) / .0011), YEL); food(t, .075, .052, .034); logo(t, .078, .108, .029); t.text(.043, .089, '红烧牛肉味', 'hei', .0110, (.98, .88, .40), jitter=0); t.text(.058, .022, '撕开至此处', 'hei', .0045, CRM, jitter=0); t.hei += (t.noise(20, 3) - .5) * .4; t.rough += (t.noise(30, 3) - .5) * .15; return t
def soup():
    """汤面：红亮的油，油花一圈圈，底下透出深褐；面渣、辣椒末"""
    t = Tex(.130, .130, 4900, (.46, .170, .045), .05, seed=8); n = t.noise(25, 4); m = t.noise(70, 3); t.mix(n, (.56, .215, .050), .75); t.mix(C((m - .5) * 2), (.33, .095, .022), .45); g = np.random.default_rng(3)
    for _ in range(520):
        r = float(np.exp(g.normal(np.log(.0013), .60))); x, y = g.uniform(0, .13), g.uniform(0, .13); d = np.hypot(t.X - x, t.Y - y) / r
        if r > .0036: continue
        t.mix(C((1 - d) * r * 5000), (.86, .40, .07), .55); t.mix(C(1.2 - np.abs(d - 1) * r / .00022), (.97, .66, .24), .60); t.mix(C(1.2 - np.abs(d - 1.10) * r / .00022), (.33, .08, .015), .35); t.hei += C(1 - d * d) * min(r * 90, .22)
    for _ in range(150): x, y = g.uniform(0, .13), g.uniform(0, .13); a = g.uniform(0, 3.14); u, v = (t.X - x) * np.cos(a) + (t.Y - y) * np.sin(a), -(t.X - x) * np.sin(a) + (t.Y - y) * np.cos(a); q = g.uniform(.0003, .0010); t.mix(C(1.6 - np.hypot(u / q / 1.6, v / q)), ((.42, .03, .015) if g.random() < .6 else (.80, .55, .22)), .9, rough=.25, hei=.12)
    t.hei += (t.noise(35, 3) - .5) * .25; return t
def sachets():
    """撕开的料包：左 粉包（银底红字） 中 酱包（透明带红油） 右 菜包（绿）；每个 .070×.0793 → 整块 .21×.0714"""
    t = Tex(.210, .0714, 4900, (.80, .80, .80), .30, seed=12)
    for i, (bg, tx, sub, me) in enumerate((((.86, .86, .86), '粉包', '浓香', .75), ((.62, .12, .04), '酱包', '红烧牛肉', .25), ((.18, .46, .16), '菜包', '脱水蔬菜', .15))):
        x = i * .07; band(t, x, 0, x + .07, .0714, bg); m = (t.X >= x) & (t.X < x + .07); t.metal[m] = me; band(t, x + .010, .020, x + .060, .052, ((.76, .06, .06) if i == 0 else (.96, .80, .20))); t.text(x + .014, .050, '呼噜噜', 'xing', .010, (.98, .96, .92) if i == 0 else (.55, .04, .03), jitter=0); t.text(x + .014, .036, tx, 'hei', .0105, (.98, .96, .92) if i == 0 else (.55, .04, .03), jitter=0); t.text(x + .040, .034, sub, 'hei', .0040, (.98, .96, .92) if i == 0 else (.55, .04, .03), jitter=0)
        for y0 in (.0045, .067): q = (np.abs(t.Y - y0) < .0040) & m; t.hei += q * np.sin(t.X * 5200) * .05; t.mix(q * 1., (.90, .90, .88), .35, rough=.35)
    t.hei += (t.noise(35, 4) - .5) * .8; k = C(1 - np.abs(t.noise(40, 2) - .5) * 24); t.mix(k, (.95, .95, .93), .25, hei=.06); t.mix(C((t.noise(20, 3) - .62) * 5), (.80, .30, .06), .5, rough=.12); return t
put(wrap(), 0, 0, 2048, 480); put(inner(), 0, 480, 2048, 400); put(lid_in(), 4, 888, 1000, 1000); put(soup(), 1010, 888, 640, 640); put(lid_out(), 1656, 888, 388, 388); put(sachets(), 1010, 1534, 1030, 350); A.save('cafe/tex/hero/bowl')
