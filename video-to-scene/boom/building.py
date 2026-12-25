"""要炸的那栋楼，拆成碎块。只用 numpy，刚体、烟火、渲染三边共用同一份几何，对得上全靠它。

一栋四层红砖楼，中间一段（大约十五米宽）整段垮，两边留下撕开的断面。单位米，外墙皮在 y=0，往屋里是 +y，地面 z=0。

分层是真的分层：外墙的红砖按「四皮一丁」一块块砌，先归进四十厘米左右的碎块，碎块再归进一米多的整片。
炸的时候整片整片地走，落地磕碎了才散成碎块，这样看着才重；一开始就碎成渣，看着就像积木。

frags() 返回：c 中心、h 半尺寸、k 种类、pan 属于哪一片、fl 第几层；BC、BH 是每块砖的中心和半尺寸，BF 是这块砖跟着哪个碎块（-1 不动）。
种类：0 外墙砖  1 圈梁  2 楼板  3 屋里的墙  4 北墙  5 楼梯  6 家具  7 挑檐和屋面

换成你自己的楼：改下面这几个数和 windows()、frags() 里的墙位置，其余文件不用动。"""
import numpy as np

COURSE = 2.9 / 46                       # 一皮砖连灰缝的高
FLOORS = (0.75, 3.65, 6.55, 9.45)       # 每层楼面的高度
TOP = 12.35
LEVELS = (*FLOORS, TOP)
SPAN = (-11.2, 8.6, 0.95, 12.35)        # 用真砖码的外墙范围：x0 x1 z0 z1
LEFT, RIGHT = -9.45, 6.15               # 垮掉的那一段
KINDS = ("外墙", "圈梁", "楼板", "内墙", "北墙", "楼梯", "家具", "屋面")
_table = np.random.default_rng(77).random((24, 401, 397), dtype="f4")


def hashed(a, b, k):
    """给两个整数一个固定的随机数，砖缝的错动每次都一样"""
    return _table[k % 24][np.asarray(a).astype("i4") % 401, np.asarray(b).astype("i4") % 397]


def soft_noise(x, y, seed=0):
    """平滑噪声，-1…1"""
    g = np.random.default_rng(seed).random((64, 64)) * 2 - 1
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    at = lambda i, j: g[(xi + i) % 64, (yi + j) % 64]
    return (at(0, 0) * (1 - fx) + at(1, 0) * fx) * (1 - fy) + (at(0, 1) * (1 - fx) + at(1, 1) * fx) * fy


def windows():
    """外墙上的洞：名字 → x0 z0 x1 z1"""
    holes = {}
    for i, z in enumerate(FLOORS):
        for x in (-10.6, -7.4, -4.0, 4.0, 7.4):
            holes[f"w{i + 1}_{x}"] = (x - 0.6, z + 0.9, x + 0.6, z + 2.45)
    for i in range(3):
        holes[f"stair{i}"] = (-0.75, FLOORS[i] + 2.2, 0.75, FLOORS[i] + 3.5)
    holes["door"] = (-0.65, 0.0, 0.65, 2.05)
    return holes


def tear(z, side):
    """撕口：左右两条参差的边，side -1 左、1 右"""
    z = np.asarray(z)
    n = soft_noise(z * 0.55 + 3 * side, z * 0 + side * 5.0, 31) * 0.75 + soft_noise(z * 1.9, z * 0 + side, 32) * 0.35
    return (LEFT - 0.35 + n) if side < 0 else (RIGHT + 0.55 + n)


def facade():
    """外墙每块砖。四皮里一皮丁砖（通厚），其余顺砖两层。返回中心、半尺寸、是不是朝外那层"""
    x0, x1, z0, z1 = SPAN
    holes = list(windows().values())
    belts = [(z - (0.26 if z < 12 else 0.30), z) for z in LEVELS[1:]]      # 圈梁的位置不砌砖
    centers, halves, outer = [], [], []
    for r in range(int(z0 / COURSE), int(np.ceil(z1 / COURSE))):
        a, b = max(z0, r * COURSE), min(z1, (r + 1) * COURSE)
        middle, hidden = (a + b) / 2, False
        for p, q in belts:
            if p < middle < q:
                hidden = True
            elif a < p < b:
                b = p
            elif a < q < b:
                a = q
        if hidden or b - a < 0.012:
            continue
        header = r % 4 == 0
        width = 0.125 if header else 0.25
        shift = (0.0 if header else (0.1875 if r % 2 == 0 else 0.0625)) + (float(hashed(r, 0, 1)) - 0.5) * 0.016
        for y0, y1 in ((0.0, 0.24),) if header else ((0.0, 0.12), (0.12, 0.24)):
            offset = shift + (0.11 if not header and y0 > 0 else 0.0)
            for c in range(int(np.floor((x0 + offset) / width)), int(np.ceil((x1 + offset) / width))):
                pieces = [(max(x0, c * width - offset), min(x1, (c + 1) * width - offset))]
                for hx0, hz0, hx1, hz1 in holes:
                    if min(b, hz1) - max(a, hz0) < (b - a) * 0.5:
                        continue
                    pieces = [q for s in pieces for q in (((s[0], min(s[1], hx0)), (max(s[0], hx1), s[1])) if s[1] > hx0 and s[0] < hx1 else (s,)) if q[1] - q[0] > 0.012]
                for s in pieces:
                    if s[1] - s[0] > 0.012:
                        centers.append(((s[0] + s[1]) / 2, (y0 + y1) / 2, (a + b) / 2))
                        halves.append(((s[1] - s[0]) / 2, (y1 - y0) / 2, (b - a) / 2))
                        outer.append(y0 == 0)
    return np.array(centers, "f4"), np.array(halves, "f4"), np.array(outer)


def nearest(points, sites, stretch=(1.0, 1.0)):
    out = np.empty(len(points), "i4")
    for i in range(0, len(points), 4000):
        out[i:i + 4000] = (((points[i:i + 4000, None] - sites[None]) * stretch) ** 2).sum(2).argmin(1)
    return out


FURNITURE = (("bed", -7.9, 2.4, 0.26, (0.46, 0.98, 0.25)), ("wardrobe", -6.45, 2.95, 0.98, (0.27, 0.50, 0.96)), ("desk", -7.4, 0.75, 0.40, (0.55, 0.29, 0.39)),
             ("sofa", -4.9, 2.9, 0.40, (0.85, 0.38, 0.39)), ("table", -4.0, 1.6, 0.40, (0.44, 0.44, 0.39)), ("fridge", -4.9, 4.9, 0.74, (0.28, 0.28, 0.73)),
             ("desk", 4.05, 0.62, 0.40, (0.92, 0.32, 0.38)), ("bed", 5.45, 2.4, 0.27, (0.46, 0.98, 0.25)))


def frags(seed=7):
    rng = np.random.default_rng(seed)
    rows, panels = [], [0]

    def add(center, half, kind, panel, floor):
        rows.append((center, half, kind, panel, floor))
        return len(rows) - 1

    def panel():
        panels[0] += 1
        return panels[0] - 1

    # 外墙：砖 → 碎块（四十厘米上下）→ 片（一米多）
    BC, BH, outer = facade()
    falling = (BC[:, 0] > tear(BC[:, 2], -1)) & (BC[:, 0] < tear(BC[:, 2], 1))
    grid = np.stack(np.meshgrid(np.arange(SPAN[0], SPAN[1], 0.44), np.arange(SPAN[2], SPAN[3], 0.36)), -1).reshape(-1, 2)
    grid += rng.uniform(-0.17, 0.17, grid.shape)
    chunk = np.where(falling, nearest(BC[:, [0, 2]] + rng.normal(0, 0.03, (len(BC), 2)), grid), -1)
    BF = np.full(len(BC), -1)
    sites = np.stack([rng.uniform(SPAN[0], SPAN[1], 72), rng.uniform(SPAN[2], SPAN[3], 72)], 1)
    known = {}
    for u in np.unique(chunk[chunk >= 0]):
        i = np.where(chunk == u)[0]
        area = (4 * BH[i, 0] * BH[i, 2])[outer[i]].sum() + 1e-4
        lo, hi = (BC[i] - BH[i]).min(0), (BC[i] + BH[i]).max(0)
        weight = BH[i].prod(1)
        center = (BC[i] * weight[:, None]).sum(0) / weight.sum()
        shrink = min(1.0, np.sqrt(area / max(1e-4, (hi[0] - lo[0]) * (hi[2] - lo[2])))) * 0.90      # 碰撞盒比外接盒小一圈，免得一放手就互相顶飞
        floor = max(0, int(np.searchsorted(LEVELS, center[2]) - 1))
        key = (int(((sites - center[[0, 2]]) ** 2 * (1, 1.2)).sum(1).argmin()), floor)
        if key not in known:
            known[key] = panel()
        BF[i] = add(tuple(center), (max(0.03, (hi[0] - lo[0]) / 2 * shrink), 0.115, max(0.025, (hi[2] - lo[2]) / 2 * shrink)), 0, known[key], floor)

    for level, z in enumerate(LEVELS[1:], 1):
        half = 0.13 if z < 12 else 0.15      # 圈梁，断成几截
        x = float(tear(z, -1))
        while x < tear(z, 1) - 0.2:
            p = panel()
            for _ in range(rng.integers(2, 4)):
                w = rng.uniform(0.45, 0.85)
                add((x + w / 2, 0.12, z - half), (w / 2 - 0.004, 0.115, half - 0.004), 1, p, level)
                x += w
        for x in np.arange(LEFT + 0.3, RIGHT - 0.05, 0.6):      # 楼板：南北两跨预制板，每块断成两三截
            if -1.75 < x < 1.6:
                continue      # 楼梯间
            for y0, y1 in ((0.10, 3.62), (3.66, 8.10)):
                cuts = [y0, *sorted(rng.uniform(y0 + 0.8, y1 - 0.8, rng.integers(1, 3))), y1]
                p = panel()
                for u, v in zip(cuts, cuts[1:]):
                    if v - u > 0.1:
                        add((x + 0.3, (u + v) / 2, z - 0.09), (0.294, (v - u) / 2 - 0.003, 0.06), 2 if z < 12 else 7, p, level)

    def wall(axis, at, a0, a1, thick, kind, width, tall=0.88):
        """一道屋里的墙，每层三排；axis 0 是南北向的横墙，1 是东西向的纵墙"""
        for floor, z0 in enumerate(FLOORS):
            n = max(1, round((a1 - a0) / width))
            w, group = (a1 - a0) / n, {}
            for i in range(n):
                for j in range(3):
                    g = (i // 2, 0 if j < 2 else 1)
                    if g not in group:
                        group[g] = panel()
                    along, z = a0 + (i + 0.5) * w, z0 + (j + 0.5) * tall
                    if axis == 0:
                        add((at, along, z), (thick / 2, w / 2 - 0.006, tall / 2 - 0.006), kind, group[g], floor)
                    else:
                        add((along, at, z), (w / 2 - 0.006, thick / 2, tall / 2 - 0.006), kind, group[g], floor)

    for x in (-9.0, -6.06, -1.60, 1.60):
        wall(0, x, 0.26, 7.96, 0.22, 3, 0.96)
    wall(1, 3.64, -8.86, 6.0, 0.20, 3, 0.93)
    wall(1, 8.10, -9.1, 6.1, 0.22, 4, 1.0)
    for floor, z in enumerate(FLOORS):      # 楼梯：两跑、两个平台
        add((0, 4.44, z - 0.08), (1.46, 0.73, 0.07), 5, panel(), floor)
        if floor < 3:
            add((0, 0.89, z + 1.36), (1.46, 0.64, 0.07), 5, panel(), floor)
            for side, za, zb, ya, yb in ((-0.80, z, z + 1.45, 3.70, 1.54), (0.80, z + 1.45, z + 2.9, 1.54, 3.70)):
                p = panel()
                for t in (0.25, 0.75):
                    add((side, ya + (yb - ya) * t, za + (zb - za) * t - 0.10), (0.66, 0.56, 0.09), 5, p, floor)
    x = LEFT - 0.2
    while x < RIGHT + 0.5:      # 挑檐
        w = rng.uniform(0.7, 1.3)
        add((x + w / 2, -0.27, TOP + 0.08), (w / 2 - 0.005, 0.27, 0.075), 7, panel(), 4)
        x += w
    names = []
    for floor in range(1, 4):      # 一楼是空房子
        for name, x, y, z, half in FURNITURE:
            names.append((name, add((x + rng.uniform(-0.1, 0.1), y, FLOORS[floor] + z + 0.01), half, 6, panel(), floor)))
    c, h, k, p, f = (np.array([r[i] for r in rows]) for i in range(5))
    return dict(c=c.astype("f4"), h=h.astype("f4"), k=k.astype("i1"), pan=p.astype("i4"), fl=f.astype("i1"), BC=BC, BH=BH, BO=outer, BF=BF, furniture=names)


if __name__ == "__main__":
    G = frags()
    print(len(G["c"]), "个碎块：", "  ".join(f"{n} {c}" for n, c in zip(KINDS, np.bincount(G["k"], minlength=8))))
    print(G["pan"].max() + 1, "片；外墙砖", len(G["BC"]), "块，会塌的", int((G["BF"] >= 0).sum()))
