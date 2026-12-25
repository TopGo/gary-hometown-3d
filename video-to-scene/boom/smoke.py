"""火、烟、灰浪和小颗粒：跟着刚体的结果算流体（NVIDIA Warp，要 N 卡才快）。

  python boom/smoke.py out/boom/rigid.npz out/boom/smoke --dx 0.15 --sec 9
  没有 N 卡也能跑，用 --dx 0.6 --sec 2 看个大概，粗得很，只够确认流程是通的

这里的「燃料」是给解算器用的一个数，只管画面上火有多大、烧多久，跟真实的气体没有关系。

画面像不像，差在这几件事上：
  火很短      亮起来到最大只有零点几秒，马上被自己的烟盖住。火球挂在半空烧两三秒，就成好莱坞汽油弹了
  灰跟着砖    每块碎块按表面积和速度往外带灰，刚松手那一下最多；落地再按冲量扬一次
  灰浪从底下来 楼板往下压，屋里的空气从一楼挤出去，把灰贴着地推向镜头。这一股是单独加的，不加的话烟只会往上冒
  灰会沉      灰比空气重，往下走；火和热烟往上走

存：v00000.bin…  每帧的体积（温度、火焰、黑烟、灰），read() 读回来
    parts.npz    碎碴、玻璃、火星、纸片的轨迹，配音要用玻璃落地的时刻
    lights.npy   每帧最亮的那几团火在哪、多亮，渲染时在那里放灯"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import building as B

SOOT_MAX, DUST_MAX = 4.0, 6.0


def read(path):
    """读一帧 → 头（形状、角点、格子多大、秒）和 4×X×Y×Z：温度、火焰、黑烟、灰"""
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:4], "little")
    head = json.loads(raw[4:4 + n])
    q = (np.frombuffer(zlib.decompress(raw[4 + n:]), "u1").reshape(head["shape"]).astype("f4") / 255) ** 2
    q[2] *= SOOT_MAX
    q[3] *= DUST_MAX
    return head, q


class Yard:
    """院子和楼：格子、固体、碎块带灰、挤出来的风"""
    LOW, HIGH = (-18.0, -25.0, -0.2), (15.0, 11.0, 17.5)

    def __init__(self, rigid, dx, seed):
        import fluid
        import warp as wp

        self.wp, self.fl, self.dx = wp, fluid, dx
        self.rng = np.random.default_rng(seed)
        r = np.load(rigid)
        self.P, self.kind, self.c0, self.h, self.fps = r["P"], r["kind"], r["c0"], r["h"], float(r["fps"])
        self.ev = r["ev"][np.argsort(r["ev"][:, 0])]
        self.S = fluid.Fluid(self.LOW, self.HIGH, dx)
        print("格子", self.S.n, f"{np.prod(self.S.n) / 1e6:.2f} 百万个，在", self.S.dev, "上算", flush=True)
        moved = np.linalg.norm(self.P - self.c0[None], axis=2)
        first = lambda far: np.where((moved > far).any(0), (moved > far).argmax(0) / self.fps, 1e9)
        self.leaves, self.loose = first(0.35), first(0.22)      # 什么时候算挪开了、什么时候开始掉灰
        self.volume, self.area = 8 * self.h.prod(1), (8 * self.h.prod(1)) ** (2 / 3)
        self.dusty = np.array((1.5, 0.6, 0.8, 1.6, 1.3, 0.7, 0.2, 0.8))[self.kind]      # 砖和抹灰的墙灰大，家具几乎没有
        self.cell = dx**3
        self.last, self.count, self.wind = self.pose(0.0), 0, None
        self.solids()
        self.heap()

    def pose(self, t):
        f = min(max(t, 0) * self.fps, len(self.P) - 1.001)
        i = int(f)
        return self.P[i] + (self.P[i + 1] - self.P[i]) * (f - i)

    def box(self, x0, y0, z0, x1, y1, z1):
        X, Y, Z = self.grid
        return (X > x0) & (X < x1) & (Y > y0) & (Y < y1) & (Z > z0) & (Z < z1)

    def solids(self):
        """每个格子几秒之后变空：地和两边没塌的楼永远是实的；要塌的那段先是实的，碎块挪开了就空"""
        from scipy.spatial import cKDTree

        self.grid = np.meshgrid(*self.S.centers(), indexing="ij")
        forever, gone = 1e9, -1.0
        solid = np.where(self.grid[2] < 0, forever, gone)
        solid[self.box(-27, 0, 0, -9.6, 8.2, 12.5)] = forever
        solid[self.box(6.4, 0, 0, 27, 8.2, 12.5)] = forever
        falls = self.box(-9.6, 0, 0, 6.4, 8.25, 12.5)
        where = np.argwhere(falls) * self.dx + np.array(self.LOW) + self.dx / 2
        built = self.kind <= 5
        solid[falls] = np.minimum(self.leaves[built][cKDTree(self.c0[built]).query(where, workers=-1)[1]], 30.0)
        self.room = self.box(-9.4, 0.24, 0.75, 6.2, 8.0, 3.45)      # 一楼屋里从头就是空的，火从这里起
        solid[self.room] = gone
        solid[self.box(-9.6, 0, 0, 6.4, 8.25, 0.75)] = forever
        for x0, z0, x1, z1 in B.windows().values():
            if z1 < 3.5:
                hole = self.box(x0, -0.1, z0, x1, 0.3, z1)
                solid[hole] = np.minimum(solid[hole], 0.088)      # 玻璃碎的时刻
        self.solid = np.round(solid, 2)
        self.S.set_solid(self.solid)

    def cloud(self, size, seed):
        from scipy.ndimage import zoom

        small = np.random.default_rng(seed).random([int(n * self.dx / size) + 3 for n in self.S.n]).astype("f4")
        big = zoom(small, [n / (m - 1) for n, m in zip(self.S.n, small.shape)], order=1)[tuple(slice(0, n) for n in self.S.n)]
        return np.pad(big, [(0, n - m) for n, m in zip(self.S.n, big.shape)], mode="edge")

    def fuel(self, amount):
        """一楼里头放上一团一团不均匀的燃料，从 (-4, 3, 2) 往外一圈圈点着。返回每个格子点着的时刻"""
        wp, (X, Y, Z) = self.wp, self.grid
        lumps = self.cloud(0.9, 1) * 0.6 + self.cloud(0.4, 2) * 0.4
        away = np.sqrt((X + 4) ** 2 + (Y - 3) ** 2 + (Z - 2) ** 2)
        lit = np.where(self.room, 0.02 + 0.17 * (away / 9) ** 0.85 + (lumps - 0.5) * 0.05, 1e9)
        q = np.zeros((*self.S.n, 4), "f4")
        q[..., 1] = np.where(self.room, amount * np.clip(-0.1 + 2 * lumps, 0.05, 1.5) * np.where(X < 1, 1.0, 0.55), 0)
        self.S.q = wp.array(q, dtype=wp.vec4, device=self.S.dev)
        return wp.array(lit.astype("f4"), dtype=float, device=self.S.dev)

    def heap(self):
        """塌完以后废墟堆多高，几处余火就烧在上面"""
        self.fires = np.array([(-6.8, 0.6), (-4.2, 1.6), (-2.6, -0.4), (0.6, 1.2), (3.4, 0.2), (-5.4, 4.2)])
        self.strength = np.array((1.3, 1.6, 0.7, 0.8, 0.6, 1.2))
        end = self.P[-1]
        near = [np.linalg.norm(end[:, :2] - f, axis=1) < 0.7 for f in self.fires]
        self.height = np.array([end[n, 2].max() if n.any() else 0.0 for n in near])

    def sources(self, S, dt):
        """每一步往空气里加东西：碎块带的灰、落地扬的灰、冲击波扫起来的浮土、楼板裂开漏的灰、废墟里的火"""
        t, rng, V = S.t, self.rng, self.cell
        now, before = self.pose(t), self.last
        self.last = now
        v = (now - before) / dt
        speed, age = np.linalg.norm(v, axis=1), t - self.loose
        moving = (age > 0) & (speed > 0.8)
        rows = []

        def emit(a, b, amount, radius, what):      # what：温度、燃料、黑烟、灰
            n = len(a)
            rows.append((a, b, np.broadcast_to(amount, n), np.broadcast_to(radius, n), np.tile(np.array(what, "f4"), (n, 1))))

        jitter = rng.normal(0, 0.25, now.shape) * self.h
        shed = 0.55 * np.where(self.loose < 0.95, 0.16, 0.9) * self.dusty * self.area * (np.exp(-np.maximum(age, 0) / 0.35) * 1.6 + 0.55) * np.minimum(speed / 5, 1.8)
        emit(before + jitter, now + jitter, np.where(moving, shed, 0) * dt / V, 0.16, (0, 0, 0.02, 1))
        landed = self.ev[(self.ev[:, 0] <= t) & (self.ev[:, 0] > t - dt)]
        if len(landed):
            some = landed if len(landed) < 700 else landed[rng.choice(len(landed), 700, replace=False)]
            x = some[:, 1:4] + rng.normal(0, 1, (len(some), 3)) * (0.35, 0.35, 0.10)
            emit(x, x + (0, 0, 0.25), np.where(some[:, 0] < 1.1, 0.25, 1) * np.minimum(some[:, 4], 900) * 1.5e-4 / V * len(landed) / len(some), 0.32, (0, 0, 0.01, 1))
        if 0.09 < t < 0.26:
            x = np.stack([rng.uniform(-9.2, 6, 500), np.full(500, -0.15), rng.uniform(0.9, 3.4, 500)], 1)
            emit(x, x - (0, 0.5, 0), 0.035 * dt / V, 0.10, (0, 0, 0.03, 1))
        if 0.10 < t < 0.9:
            r, a = 2 + 34 * (t - 0.10) ** 0.82, rng.uniform(np.pi, 2 * np.pi, 500)
            x = np.stack([-1.5 + r * np.cos(a) * 1.3, r * np.sin(a), np.full(500, 0.12)], 1)
            emit(x, x + (0, 0, 0.15), 0.014 * np.exp(-(t - 0.10) / 0.45) * dt / V, 0.15, (0, 0, 0, 1))
        if 0.5 < t < 1.3:
            x = np.stack([rng.uniform(-9, 0, 160), rng.uniform(0.1, 7.5, 160), rng.choice((3.45, 6.4, 9.3), 160)], 1)
            emit(x, x - (0, 0, 0.4), 0.03 * dt / V, 0.10, (0, 0, 0, 1))
        if 0.55 < t < 2.9:      # 一楼里头还在烧，火光从灰里透出来
            spots = np.array([(-7.6, 1.6, 0.95), (-4.6, 2.2, 0.95), (-2.8, 0.9, 0.95), (2.8, 1.8, 0.95), (4.6, 1.2, 0.95), (-5.5, 5.5, 0.95)])
            x = (spots[:, None] + rng.normal(0, 1, (6, 60, 3)) * (0.45, 0.35, 0.12)).reshape(-1, 3)
            flicker = 0.75 * min(1, (t - 0.55) / 0.3) * dt / V * (0.7 + 0.3 * np.sin(t * 9 + np.arange(6)))
            emit(x, x + (0, 0, 0.4), np.repeat(flicker / 60, 60), 0.12, (2.2, 0, 0.12, 0))
        if t > 2.6:
            a, r = rng.uniform(0, 2 * np.pi, (6, 40)), np.sqrt(rng.random((6, 40))) * (0.35 + 0.3 * self.strength[:, None])
            x = (np.c_[self.fires, self.height + 0.05][:, None] + np.stack([np.cos(a) * r, np.sin(a) * r, rng.random((6, 40)) * 0.3], 2)).reshape(-1, 3)
            flicker = self.strength * (0.65 + 0.35 * np.sin(t * np.array((7, 9, 11, 13, 8, 10)) + np.arange(6))) * min(1, (t - 2.6) / 2) * 0.425 * dt / V
            emit(x, x + (0, 0, 0.3), np.repeat(flicker / 40, 40), 0.09, (2.2, 0, 0.22, 0))

        wp = self.wp
        gpu = lambda a, kind: wp.array(np.asarray(a, "f4"), dtype=kind, device=S.dev)
        a, b, amount, radius, what = (np.concatenate([r[i] for r in rows]) for i in range(5))
        self.count += 1
        S.go(self.fl.splat, len(a), [gpu(a, wp.vec3), gpu(b, wp.vec3), gpu(amount, float), gpu(radius, float), gpu(what, wp.vec4), S.org, S.dx, 100 + self.count, S.rel, t, S.q])
        # 飞着的碎块拖着空气一起走
        eight = np.array([(u, v_, w) for u in (-0.6, 0.6) for v_ in (-0.6, 0.6) for w in (-0.6, 0.6)])
        corner = lambda x: (x[:, None] + eight[None] * self.h[:, None]).reshape(-1, 3)
        S.go(self.fl.push, len(now) * 8, [gpu(corner(before), wp.vec3), gpu(corner(now), wp.vec3), gpu(np.repeat(np.where(moving, np.minimum(0.5, self.area * 0.5), 0), 8), float), S.org, S.dx, dt, *S.U])
        # 楼板压下来，屋里的空气从底下挤出去
        falling = np.clip(-v[:, 2], 0, 14) * self.volume * np.isin(self.kind, (0, 2, 3)) * moving
        flow, self.wind = falling.sum() * 5.2, None
        if flow > 1:
            share = falling / falling.sum()
            x = (now[:, 0] * share).sum()
            wide = np.sqrt((share * (now[:, 0] - x) ** 2).sum()) + 1
            X, Y, Z = S.centers()
            gx, gy, gz = np.exp(-(((X - x) / (1.4 * wide)) ** 2)), ((Y > -0.8) & (Y < 7.5)).astype(float), np.exp(-np.maximum(Z - 0.4, 0) / 1.5) * (Z > 0)
            self.wind = (gx, gy, gz, flow / max(1e-6, gx.sum() * gy.sum() * gz.sum() * V))

    def blow(self, S, dt):
        if self.wind:
            gpu = lambda a: self.wp.array(np.asarray(a, "f4"), dtype=float, device=S.dev)
            S.go(self.fl.squeeze, S.n, [*map(gpu, self.wind[:3]), float(min(self.wind[3], 6.0)), 0.30, dt, S.rel, S.t, S.dv, S.q])

    def particles(self):
        """0 碎碴  1 玻璃  2 火星  3 纸片。每颗：位置、速度、什么时候出现、阻力、弹性、飘不飘、种类、大小"""
        rng, rows = self.rng, []

        def add(x, v, born, drag, bounce, drift, kind, size):
            n = len(x)
            rows.append([np.asarray(x, "f4"), np.asarray(v, "f4")] + [np.broadcast_to(np.asarray(a, "f4"), n) for a in (born, drag, bounce, drift, kind, size)])

        speed = np.gradient(self.P, 1 / self.fps, axis=0)
        n, last = 16000, len(self.P)
        some = np.where((self.loose < 6) & (self.kind < 6))[0]
        i = rng.choice(some, n, p=self.area[some] / self.area[some].sum())
        born = np.minimum(self.loose[i] + rng.exponential(0.45, n), last / self.fps - 0.1)
        f, size = (born * self.fps).astype(int), np.clip(rng.lognormal(-4.0, 0.7, n), 0.006, 0.14)
        add(self.P[f, i] + (rng.random((n, 3)) * 2 - 1) * self.h[i], speed[np.minimum(f + 2, last - 1), i] * rng.uniform(0.6, 1.2, (n, 1)) + rng.normal(0, 1, (n, 3)), born, 0.3 + size * 60, 0.25, 0.1, 0, size)
        panes = {**B.windows(), **{f"far{f}{x}": (x - 0.6, z + 0.9, x + 0.6, z + 2.45) for f, z in enumerate(B.FLOORS) for x in (-25.4, -22, -14, 10.6, 14, 22.0)}}
        panes.pop("door")
        for x0, z0, x1, z1 in panes.values():      # 整栋楼的玻璃一起碎，离得远的晚一点点
            away, blown = np.hypot((x0 + x1) / 2 + 3, (z0 + z1) / 2 - 2), z1 < 3.5 and -9 < (x0 + x1) / 2 < 6
            m = 520 if blown else int(420 * np.clip(1.2 - away / 34, 0.35, 1))
            size = np.clip(rng.lognormal(-3.35, 0.6, m), 0.012, 0.17)
            out = 14 if blown else 5.5 * np.clip(1.3 - away / 26, 0.25, 1)
            add(np.stack([rng.uniform(x0, x1, m), np.full(m, 0.08), rng.uniform(z0, z1, m)], 1), np.stack([rng.normal(0, 2.5 if blown else 1.2, m), -out * np.exp(rng.normal(0, 0.45, m)), rng.normal(0.3, 1, m)], 1),
                0.088 + away / 340 + rng.random(m) * 0.03 + (rng.random(m) < 0.25) * rng.random(m) * 1.6, 0.45 + size * 5, 0.3, 0.2, 1, size)
        n = 3600
        late, f = rng.random(n) < 0.55, rng.integers(0, 6, n)
        x = np.where(late[:, None], np.c_[self.fires[f] + rng.normal(0, 0.4, (n, 2)), self.height[f] + 0.3], np.stack([rng.uniform(-9, 5.5, n), rng.uniform(0.2, 3, n), rng.uniform(1, 3.2, n)], 1))
        v = np.stack([rng.normal(0, 2, n), np.where(late, rng.normal(0, 0.4, n), -14 * rng.random(n)), np.where(late, 1.5, rng.normal(5, 4, n))], 1)
        add(x, v, np.where(late, 3 + rng.random(n) * 12, 0.13 + rng.exponential(0.12, n)), 0.05 + 0.22 * rng.random(n) ** 2, 0.2, 1.3, 2, 0.003 + 0.006 * rng.random(n) ** 3)
        n = 420
        x = np.stack([rng.uniform(-9, 6, n), rng.uniform(0.3, 7, n), rng.uniform(1, 12, n)], 1)
        add(x, np.stack([rng.normal(0, 2, n), -5 * rng.random(n), rng.normal(1, 1.5, n)], 1), np.where(x[:, 2] < 3.4, 0.13, 1.4 + 0.12 * np.abs(x[:, 0] + 4) + rng.random(n)), 0.10 + 0.09 * rng.random(n), 0.05, 1.5, 3, 0.10 + 0.14 * rng.random(n))
        return [np.concatenate([r[i] for r in rows]) for i in range(8)]


def mood(t):
    """每一刻的脾气：前半秒是火，之后是灰。全是对着参考片一版版试出来的数，换个场景要重调"""
    return dict(
        ex=0.0 if t < 0.085 else 1.95 * min(1, (t - 0.085) / 0.03),      # 烧的时候往外胀多少；外墙还没破之前先憋着
        tb=(300 * np.exp(-max(0, t - 0.15) / 0.35) if t > 0.10 else 0) + (62 if 1.2 < t < 5.5 else 9),      # 乱流：没有它，烟像一坨棉花
        tf=0.5, eps=0.32,
        kr=0.5 if t < 0.47 else min(12.0, 0.5 + (t - 0.47) * 26) if t < 1.2 else 3.0, kc=0.08 if t < 0.6 else 0.4,      # 凉得多快：0.47 秒以后猛凉，火球就收了
        soot=0.20 if t < 1.2 else 0.12, buoy=115.0 if t < 0.62 else 14.0,
        wd=1.1 if t < 1.2 else 2.6 if t < 6 else 1.2, ws=-0.2 if t < 1 else -1.3,      # 灰往下沉、黑烟往上走
        decS=0.10, decD=0.03 if t < 6 else 0.13, drag=0.035 if t < 0.2 else 0.06 if t < 1.2 else 0.012, wind=(0.25 * min(1, t / 4), 0, 0))


class Recorder:
    def __init__(self, yard, folder):
        self.y, self.folder, self.lights = yard, Path(folder), []

    def save(self, i):
        S, dx = self.y.S, self.y.dx
        q, flame = S.q.numpy(), S.fl.numpy()
        solid = self.y.solid > S.t
        out = np.stack([q[..., 0], np.clip(flame, 0, 1), np.clip(q[..., 2] / SOOT_MAX, 0, 1), np.clip(q[..., 3] / DUST_MAX, 0, 1)])
        seen = ((out[0] > 0.03) | (out[1] > 0.02) | (out[2] > 0.0012) | (out[3] > 0.0008)) & ~solid
        self.lamps(np.where(solid, 0, np.clip((q[..., 0] - 0.36) / 0.64, 0, 1) ** 3), np.where(solid, 0, flame))
        cut = []
        for axis in range(3):      # 只存有东西的那一块
            line = np.where(seen.any(tuple(a for a in range(3) if a != axis)))[0]
            cut.append(slice(max(0, line[0] - 1), min(S.n[axis], line[-1] + 2)) if len(line) else slice(0, 2))
        cut = tuple(cut)
        data = (np.sqrt(np.clip(out[(slice(None), *cut)] * seen[cut][None], 0, 1)) * 255 + 0.5).astype("u1")
        head = json.dumps(dict(shape=data.shape, lo=[self.y.LOW[a] + cut[a].start * dx for a in range(3)], dx=dx, t=S.t)).encode()
        path = self.folder / f"v{i:05d}.bin"
        part = path.with_suffix(".part")
        part.write_bytes(len(head).to_bytes(4, "little") + head + zlib.compress(data.tobytes(), 1))
        os.replace(part, path)
        S.fl.zero_()
        return path.stat().st_size / 1e6

    def lamps(self, hot, flame):
        """把火归到八十厘米的大格子里，记最亮的九十格：位置、亮度、蓝白闪光多少、橙火多少"""
        b, dx = max(1, round(0.8 / self.y.dx)), self.y.dx
        n = [s // b for s in hot.shape]
        block = lambda a: a[:n[0] * b, :n[1] * b, :n[2] * b].reshape(n[0], b, n[1], b, n[2], b).sum((1, 3, 5)) * dx**3
        total, blue, orange = block(hot + flame * 0.35).ravel(), block(flame).ravel(), block(hot).ravel()
        top = np.argsort(total)[::-1][:90]
        top = top[total[top] > 2e-4]
        at = (np.stack(np.unravel_index(top, n), 1) + 0.5) * b * dx + np.array(self.y.LOW)
        self.lights.append(np.concatenate([at, total[top, None], blue[top, None], orange[top, None]], 1).astype("f4").reshape(-1, 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rigid")
    ap.add_argument("out")
    ap.add_argument("--dx", type=float, default=0.15, help="格子多大（米）。0.15 是 T4 上跑正片用的")
    ap.add_argument("--sec", type=float, default=9.0)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    yard = Yard(a.rigid, a.dx, a.seed)
    S, wp, record, amount = yard.S, yard.wp, Recorder(yard, folder), 0.32
    lit = yard.fuel(amount)
    S.post = yard.blow
    grains = yard.particles()
    gpu = lambda x, kind: wp.array(np.asarray(x, "f4"), dtype=kind, device=S.dev)
    x, v, rule = gpu(grains[0], wp.vec3), gpu(grains[1], wp.vec3), gpu(np.stack(grains[2:6], 1), wp.vec4)
    times = np.arange(0, a.sec + 1e-6, 1 / a.fps)
    tracks, speeds, steps, clock = [], [], 0, time.time()
    for i, goal in enumerate(times):
        while S.t < goal - 1e-6:
            left = goal - S.t
            dt = min(left, 2.5 * a.dx / max(S.umax(), 2.0), 1 / 48 if S.t > 0.8 else (0.004 if S.t > 0.05 else 0.008))
            if left - dt < dt * 0.5:
                dt = left if left < dt * 1.3 else left / 2
            S.step(dt, yard.sources, tarr=lit, tau=0.045, y0=amount, **mood(S.t))
            steps += 1
            S.go(yard.fl.parts, len(grains[0]), [x, v, rule, S.t, dt, S.org, S.dx, *S.U, S.rel, 7000 + steps])
        size = record.save(i)
        tracks.append(x.numpy().copy())      # 在处理器上算的时候 numpy() 拿到的是同一块内存，不拷就全是最后一帧
        speeds.append(v.numpy().copy())
        if i % 12 == 0:
            print(f"第 {i} 帧  {S.t:.2f} 秒  走了 {steps} 步  最快 {S.umax():.0f} 米/秒  {size:.1f} MB  用时 {time.time() - clock:.0f} 秒", flush=True)
    np.savez(folder / "parts.npz", x=np.array(tracks), v=np.array(speeds), born=grains[2], ty=grains[6].astype("i1"), sz=grains[7], tm=times)
    np.save(folder / "lights.npy", np.array(record.lights + [None], dtype=object)[:-1], allow_pickle=True)
    print("完：", folder, len(times), "帧，", round(time.time() - clock), "秒")


if __name__ == "__main__":
    main()
