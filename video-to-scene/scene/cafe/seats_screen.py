"""网吧屏幕。图集 tex/seats/scr.jpg（4 列×7 行，28 块，编号从左到右、从上到下；目录见 work/seats_scr.py 末尾的 L）。
给 hero：screen_mat(i) 返回第 i 块的自发光材质（0–2 有 1280×720 单张大图：0 A 座的桌面、1 B 座的游戏大厅、2 CRT 4:3 对局；UV 是整张 0–1）；screen_path(i) 是大图路径，可以直接 lcd.monitor(on=True, screen=screen_path(1))。
face(kind, i, par, k) 给 props 的显示器（on=False 建的）前面贴一块亮屏面片，kind 'lcd'|'crt'|'old'，网格只有几十个面，机身照样共享。"""
from cafe.seats_kit import *
STR = dict(lcd=2.3, old=1.9, crt=1.7)
def screen_path(i): p = f'{ROOT}/scene/{T_}scr_{i:02d}.jpg'; return p if os.path.exists(p) else None
def rect(i): x, y = (i % 4) * 512, (i // 4) * 288; return (x + 1.5) / 2048, 1 - (y + 286.5) / 2048, (x + 510.5) / 2048, 1 - (y + 1.5) / 2048
def screen_mat(i, strength=None):
    p = screen_path(i); return pbr.emit('EM_cafe_scr%02d' % i, (1, 1, 1), strength or (STR['crt'] if i == 2 else STR['lcd']), p) if p else atlas_mat(strength or STR['lcd'])
def atlas_mat(s): return pbr.emit('EM_cafe_atlas_%d' % round(s * 10), (1, 1, 1), s, f'{ROOT}/scene/{T_}scr.jpg')
def glass_of(e):
    """量道具里那块黑屏的大小位置：宽、高、前面贴片的 y、中心 z"""
    for o in e.children:
        if o.type != 'MESH': continue
        me = o.data; ix = [i for i, m in enumerate(me.materials) if m and '_off' in m.name and 'led' not in m.name]
        if not ix: continue
        vs = {v for p in me.polygons if p.material_index in ix for v in p.vertices}
        if vs: co = np.array([me.vertices[v].co for v in vs]); a, b = co.min(0), co.max(0); return b[0] - a[0], b[2] - a[2], b[1] + .0004, (a[2] + b[2]) / 2
def face(kind, i, par, k=1., big=False, c=None):
    """k 亮度倍数；big=True 用单张大图（只有 0–2）"""
    m = screen_mat(i, STR[kind] * k) if big and screen_path(i) else atlas_mat(round(STR[kind] * k, 1)); u0, v0, u1, v1 = (0, 0, 1, 1) if big and screen_path(i) else rect(i)
    if kind == 'crt' and not big: d = (u1 - u0) / 8; u0 += d; u1 -= d      # 4:3 只取中间
    w, h, y, z, b, n = dict(lcd=(.486, .2715, .0211, .28775, 0, 1), old=(.330, .264, .0278, .240, 0, 1), crt=(.310, .268, .1835, .256, .0075, 10))[kind]
    if kind != 'crt': w, h, y, z = glass_of(par) or (w, h, y, z)      # 道具的边框改了也跟着走
    V = []; F = []; U = []
    for j in range(n + 1):
        for q in range(n + 1): a, e = q / n * 2 - 1, j / n * 2 - 1; V.append((-a * w / 2, y + b * (1 - a * a) * (1 - e * e) if b else y, z + e * h / 2))
    if b: V = [(x, .1840 + b * (1 - (x / w * 2) ** 2 * .5 - ((zz - z) / h * 2) ** 2 * .5) + .0008, zz) for x, _, zz in V]
    for j in range(n):
        for q in range(n): f = (j * (n + 1) + q, j * (n + 1) + q + 1, (j + 1) * (n + 1) + q + 1, (j + 1) * (n + 1) + q); F.append(f); U += [(u0 + (u1 - u0) * (t % (n + 1)) / n, v0 + (v1 - v0) * (t // (n + 1)) / n) for t in f]
    o = mesh_obj(f'seats_scr_{i:02d}', V, F, m, c or coll('seats'), n > 1, U); parent(o, par); return o
