"""碎块怎么掉：刚体模拟（PyBullet，用处理器跑，不要显卡）。

  python boom/rigid.py out/boom/rigid.npz [秒数，默认 9]

t=0 是一楼里头亮起来那一下。顺序照真楼垮的样子排：
  0.09 秒   一楼外墙先被顶出来（只有一楼是「炸」的，楼上是没了支撑自己掉）
  0.4 秒起  楼板往下坐，还没断，整面墙跟着歪
  1.2 秒    从左边一头开始放手，像拉拉链一样往右一串塌过去，外墙比里头的楼板晚一口气
落地的冲量够大，整片才碎成小块。每次碰撞的时刻、位置、多重都记下来，配音就照这张表放。

存：P、Q 每块碎块每帧的位置和朝向（四元数 xyzw），ev 碰撞表（秒、x、y、z、冲量）。"""
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parent))
import building as B

FPS, HZ = 60, 240
DT = 1 / HZ
SAG = 1.18                                                              # 楼板真正断开的时刻
DENSITY = np.array((1800, 2400, 1450, 1700, 1700, 2200, 300, 1900.0))   # 按种类，公斤每立方米。家具是空心的，所以轻
MARGIN = 0.006                                                          # 碰撞盒比看见的小 6 毫米，一开始不会互相咬住


def unzip_time(x):
    """塌到这个 x 的时刻：从 x=-4.6 往两边传，往右慢"""
    return SAG + 0.115 * abs(x + 4.6) ** 1.03 * (1.0 if x > -4.6 else 0.75)


class Collapse:
    def __init__(self, seed=19):
        self.rng = np.random.default_rng(seed)
        g = B.frags()
        self.c, self.h, self.k, self.pan, self.fl = g["c"].astype(float), g["h"].astype(float), g["k"].astype(int), g["pan"], g["fl"].astype(int)
        self.mass = 8 * self.h.prod(1) * DENSITY[self.k]
        self.bodies, self.info = {}, {}
        p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=14, enableConeFriction=0, contactBreakingThreshold=0.01, erp=0.12, contactERP=0.12)
        for box in ((-40, -40, -0.6, 40, 40, 0), (-9.5, 0.2, -0.5, 6.2, 8.2, 0.70), (-27, 0, 0, -10.9, 8.2, 12.3), (7.7, 0, 0, 27, 8.2, 12.3), (-9.5, -0.05, 0, -1.2, 0.2, 0.93), (1.2, -0.05, 0, 6.3, 0.2, 0.93)):
            self.fixed(*box)      # 地面、一楼地台、两边没塌的楼、墙脚
        for panel in np.unique(self.pan):
            self.plan(np.where(self.pan == panel)[0])
        self.held = set(self.bodies)
        self.start = {b: p.getBasePositionAndOrientation(b)[0] for b in self.bodies}
        self.released, self.events, self.broken = {}, [], 0

    def fixed(self, x0, y0, z0, x1, y1, z1):
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))
        body = p.createMultiBody(0, shape, -1, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        p.changeDynamics(body, -1, lateralFriction=0.75, restitution=0.05)

    def make(self, ids, position=None, turn=(0, 0, 0, 1), v=(0, 0, 0), w=(0, 0, 0), local=None):
        """几个碎块粘成一个刚体"""
        m = self.mass[ids]
        center = (self.c[ids] * m[:, None]).sum(0) / m.sum()
        local = self.c[ids] - center if local is None else local
        halves = [[max(0.012, x - MARGIN) for x in self.h[i]] for i in ids]
        if len(ids) == 1:
            shape, local = p.createCollisionShape(p.GEOM_BOX, halfExtents=halves[0]), np.zeros((1, 3))
        else:
            shape = p.createCollisionShapeArray(shapeTypes=[p.GEOM_BOX] * len(ids), halfExtents=halves, collisionFramePositions=np.asarray(local).tolist())
        body = p.createMultiBody(float(m.sum()), shape, -1, [float(x) for x in (center if position is None else position)], turn)
        p.changeDynamics(body, -1, lateralFriction=0.62, restitution=0.06, linearDamping=0.015, angularDamping=0.06, activationState=p.ACTIVATION_STATE_ENABLE_SLEEPING)
        p.resetBaseVelocity(body, [float(x) for x in v], [float(x) for x in w])
        self.bodies[body] = (np.array(ids), np.asarray(local, float))
        return body

    def plan(self, ids):
        """一片什么时候放手、放手时带多少速度"""
        rng, center = self.rng, self.c[ids].mean(0)
        kind, floor, r = np.bincount(self.k[ids]).argmax(), np.bincount(self.fl[ids]).argmax(), rng.random()
        plan = dict(kind=kind, floor=floor, c=center, m=float(self.mass[ids].sum()), blast=0.0, v=(0, 0, 0), w=tuple(rng.normal(0, 0.06, 3)))
        ground = center[2] < 3.40
        if ground and kind == 0:
            plan.update(at=0.088 + 0.003 * abs(center[0] + 3.0), blast=1.0 if center[0] < 1.6 else 0.8)
        elif ground and kind in (3, 4):
            plan.update(at=0.16 + 0.5 * r + 0.03 * abs(center[0] + 4), v=(rng.normal(0, 1.2), 1.9 if kind == 4 else rng.normal(-1.0, 1.3), 0.2))
        elif kind == 5 and floor == 0:
            plan.update(at=unzip_time(0) - 0.1)
        else:
            late = {0: 0.10, 1: 0.05, 4: 0.06, 7: 0.08}.get(kind, 0.0)
            plan.update(at=unzip_time(center[0]) + 0.022 * floor + 0.05 * r + late)
            if kind in (0, 1):      # 外墙别整整齐齐一起掉：有的地方先松
                loose = lambda u, w, seed: B.soft_noise(np.array([center[0] * u]), np.array([center[2] * w]), seed)[0]
                plan["at"] += 0.07 * floor * (loose(0.5, 0.35, 9) + 0.3)
                plan.update(v=(rng.normal(0, 0.12), -0.10 - 0.55 * max(0.0, loose(0.4, 0.4, 12)) * (floor + 1) * 0.5, 0.0), w=(0.10 + 0.16 * r, 0, rng.normal(0, 0.05)))
        body = self.make(ids)
        self.info[body] = plan
        p.changeDynamics(body, -1, mass=0)      # 放手之前是钉死的

    def let_go(self, t, step):
        for b in list(self.held):
            d = self.info[b]
            if d["at"] <= t:
                self.held.discard(b)
                self.released[b] = t
                p.changeDynamics(b, -1, mass=d["m"])
                v, w = d["v"], d["w"]
                if d["blast"]:
                    r = self.rng.normal(0, 1, 3)
                    v = (0.20 * (d["c"][0] + 2) + r[0] * 0.8, -9.5 * d["blast"] * (1 + 0.25 * r[1]), 1.1 + r[2] * 0.9)
                    w = tuple(r * 1.4)
                p.resetBaseVelocity(b, [float(x) for x in v], [float(x) for x in w])
            elif t > 0.42 and step % 2 == 0 and d["c"][2] > 3.3:      # 还没断：慢慢往下坐，中间坐得多
                drop = 0.16 * np.clip((t - 0.42) / (SAG - 0.42), 0, 1) ** 1.8 * np.exp(-((d["c"][0] + 4.4) / 3.6) ** 2)
                x, y, z = self.start[b]
                p.resetBasePositionAndOrientation(b, (x, y, z - drop), p.getQuaternionFromEuler((0, drop / 16 * np.sign(d["c"][0] + 4.4), 0)))

    def hold_up(self, t):
        """刚放手那一秒，下面被压碎的东西还顶着一点劲：先慢后快，不是一放手就自由落体"""
        for b, since in list(self.released.items()):
            e = t - since
            if b not in self.bodies or e > 1.0:
                del self.released[b]
            elif self.info[b]["floor"] >= 1 and not self.info[b]["blast"]:
                p.applyExternalForce(b, -1, (0, 0, self.info[b]["m"] * 9.81 * 1.24 * (1 - e) ** 1.5), p.getBasePositionAndOrientation(b)[0], p.WORLD_FRAME)

    def contacts(self, t):
        hit = {}
        for q in p.getContactPoints():
            impulse = q[9] * DT
            if impulse <= 0:
                continue
            for b in (q[1], q[2]):
                if b in self.bodies:
                    hit[b] = hit.get(b, 0) + impulse
            if impulse > 25:
                self.events.append((t, *q[5], impulse))
        for b, impulse in hit.items():
            ids, local = self.bodies.get(b, ((), None))
            if b not in self.held and len(ids) > 1 and impulse / self.info[b]["m"] > (3.4 if len(ids) > 6 else 3.9):
                self.shatter(b)

    def calm(self):
        """塌下来的东西不会往天上飞。碎块互相卡住的时候解算器偶尔会把一块弹起来，按住"""
        for b in self.bodies:
            if b not in self.held and not self.info[b]["blast"]:
                v, w = p.getBaseVelocity(b)
                if v[2] > 1.5:
                    p.resetBaseVelocity(b, (v[0] * 0.8, v[1] * 0.8, 1.5), [x * 0.8 for x in w])

    def shatter(self, b):
        ids, local = self.bodies.pop(b)
        plan = self.info.pop(b)
        x, q = p.getBasePositionAndOrientation(b)
        v, w = map(np.array, p.getBaseVelocity(b))
        turn = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
        p.removeBody(b)
        self.broken += 1
        seeds = local[self.rng.choice(len(local), min(len(local), max(2, int(np.ceil(len(ids) / 3)))), replace=False)]
        group = np.linalg.norm(local[:, None] - seeds[None], axis=2).argmin(1)
        for u in np.unique(group):
            g = np.where(group == u)[0]
            m = self.mass[ids[g]]
            at = (local[g] * m[:, None]).sum(0) / m.sum()
            arm = turn @ at
            piece = self.make(ids[g], np.array(x) + arm, q, v + np.cross(w, arm) + self.rng.normal(0, 0.18, 3), w + self.rng.normal(0, 0.5, 3), local[g] - at)
            self.info[piece] = dict(plan, m=float(m.sum()), blast=0.0)

    def run(self, seconds):
        frames = int(seconds * FPS) + 1
        P, Q = np.zeros((frames, len(self.c), 3), "f4"), np.zeros((frames, len(self.c), 4), "f4")
        clock = time.time()
        for step in range(int(seconds * HZ) + 1):
            t = step * DT
            if step % (HZ // FPS) == 0:
                i = step // (HZ // FPS)
                for b, (ids, local) in self.bodies.items():
                    x, q = map(np.array, p.getBasePositionAndOrientation(b))
                    u = q[:3]
                    P[i, ids] = x + local + 2 * np.cross(u, np.cross(u, local) + q[3] * local)
                    Q[i, ids] = q
            self.let_go(t, step)
            if step % 2 == 0 and t > SAG - 0.1:
                self.hold_up(t)
            p.stepSimulation()
            if step % 4 == 0 and t > 0.1:
                self.contacts(t)
                self.calm()
            if step % HZ == 0:
                print(f"t={t:.0f} 秒  刚体 {len(self.bodies)}  磕碎 {self.broken} 片  碰撞 {len(self.events)} 次  算了 {time.time() - clock:.0f} 秒", flush=True)
        return P, Q


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    sim = Collapse()
    print(len(sim.c), "个碎块，", len(sim.bodies), "片", flush=True)
    P, Q = sim.run(float(sys.argv[2]) if len(sys.argv) > 2 else 9.0)
    np.savez(target, P=P, Q=Q, fps=FPS, c0=sim.c.astype("f4"), h=sim.h.astype("f4"), kind=sim.k.astype("i1"), fl=sim.fl.astype("i1"), ev=np.array(sim.events, "f4").reshape(-1, 5))
    print("写好", target, P.shape)
