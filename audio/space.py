"""把声音摆进场景：手机走的路、大门和灶间门洞、空气、两只麦克风、房间混响。

做法：每 10 毫秒算一次「声源到手机」的来向、路程和 8 个频点上的增益，再把声源拆成 8 条频带，
每条频带乘上自己随时间变化的音量，最后左右两只麦克风各按到达早晚错开一点点。
坐标跟场景一样：米，+X 东，+Y 北（往屋里），+Z 上。
"""
import json

import numpy as np
from scipy import fft, ndimage, signal

from toolbox import PROJECT, RATE, drop_in, gain, glide

STEP = RATE // 100                                                   # 10 毫秒一格
POINTS = np.array([90, 180, 360, 710, 1400, 2800, 5600, 11200.0])    # 8 个频点，中间按对数频率连线
SOUND = 343.0

DOOR_Y = 0.12                                                        # 门槛中线：比它大就是在屋里
KITCHEN_X = -2.19                                                    # 堂屋和灶间的隔墙
HALL = ((-2.10, 2.10), (0.24, 6.36), (0.15, 3.6))
KITCHEN = ((-5.76, -2.28), (0.24, 6.36), (0.15, 3.5))
WALLS = dict(east=6.4, west=-6.4, south=-9.5)                        # 院墙内皮
# 两个洞口：在哪条轴上、位置、左右边、上下边
FRONT_DOOR = dict(axis=1, at=DOOR_Y, side=(-0.72, 0.72), height=(0.28, 2.38))
INNER_DOOR = dict(axis=0, at=KITCHEN_X, side=(1.27, 2.13), height=(0.15, 2.12))
DECAY = dict(hall=[0.82, 0.79, 0.74, 0.66, 0.58, 0.48, 0.35, 0.22],  # 每个频点的混响时间，秒
             kitchen=[0.61, 0.58, 0.53, 0.48, 0.43, 0.36, 0.27, 0.18],
             yard=[0.35, 0.35, 0.37, 0.41, 0.40, 0.33, 0.22, 0.13])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def zone_of(p):
    if p[1] < DOOR_Y:
        return "yard"
    return "hall" if p[0] > KITCHEN_X else "kitchen"


class Phone:
    """从 scene/camera.json 读手机每一刻的位置、朝向和拿手机的人"""

    def __init__(self, path=PROJECT / "scene" / "camera.json"):
        shot = json.loads(path.read_text(encoding="utf-8"))
        frames = shot["frames"]
        self.fps = shot["fps"]
        self.seconds = len(frames) / self.fps
        self.samples = int(round(self.seconds * RATE))
        self.time = np.arange(self.samples // STEP + 2) * STEP / RATE
        stamps = np.arange(len(frames)) / self.fps
        sample = lambda rows: np.stack([np.interp(self.time, stamps, c) for c in np.asarray(rows, float).T], axis=1)
        w, x, y, z = unit(np.array([f["q"] for f in frames], float)).T
        right = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=1)
        ahead = np.stack([-2 * (x * z + y * w), -2 * (y * z - x * w), 2 * (x * x + y * y) - 1], axis=1)
        self.place, self.right, self.ahead = sample([f["p"] for f in frames]), unit(sample(right)), unit(sample(ahead))
        self.body = sample([f["b"] for f in frames])
        self.sitting = np.interp(self.time, stamps, [f.get("sit", 0) for f in frames])
        self.pitch = np.degrees(np.arcsin(np.clip(self.ahead[:, 2], -1, 1)))
        self.heading = np.degrees(np.unwrap(np.arctan2(self.ahead[:, 0], self.ahead[:, 1])))        # 北 0，东 90
        self.indoors = self.place[:, 1] >= DOOR_Y

    def when(self, curve, value, rising, after=0.0, otherwise=None):
        """curve 在 after 秒以后第一次越过 value 的时刻"""
        above = curve > value if rising else curve < value
        turn = np.flatnonzero(above[1:] & ~above[:-1] & (self.time[1:] > after))
        if not len(turn):
            return otherwise
        i = turn[0]
        part = (value - curve[i]) / (curve[i + 1] - curve[i])
        return float(self.time[i] + part * (self.time[i + 1] - self.time[i]))

    def tick(self, seconds):
        return int(np.clip(round(seconds * RATE / STEP), 0, len(self.time) - 1))


# ---------------------------------------------------------------- 路上发生的事
def through(opening, source, ears):
    """绕过一个洞口：返回声音看上去从洞口哪一点来、总路程、每个频点的增益。
    直线穿得过去就几乎不减；要拐弯时，多走的路越长、频率越高，减得越多（菲涅耳数那套近似）。"""
    axis, other = opening["axis"], 1 - opening["axis"]
    source = np.broadcast_to(np.asarray(source, float), ears.shape)
    run = ears[:, axis] - source[:, axis]
    run = np.where(np.abs(run) < 1e-3, 1e-3, run)
    where = source + np.clip((opening["at"] - source[:, axis]) / run, 0, 1)[:, None] * (ears - source)
    edge = np.empty_like(ears)
    edge[:, axis] = opening["at"]
    edge[:, other] = np.clip(where[:, other], *opening["side"])
    edge[:, 2] = np.clip(where[:, 2], *opening["height"])
    length = np.linalg.norm(source - edge, axis=1) + np.linalg.norm(ears - edge, axis=1)
    detour = np.maximum(length - np.linalg.norm(source - ears, axis=1), 0)
    inside = np.min([where[:, other] - opening["side"][0], opening["side"][1] - where[:, other],
                     where[:, 2] - opening["height"][0], opening["height"][1] - where[:, 2]], axis=0)
    around = np.minimum(10 * np.log10(3 + 40 * detour[:, None] * POINTS / SOUND), 26)
    straight = 4.8 * np.exp(-np.maximum(inside, 0)[:, None] / 0.22 * np.sqrt(POINTS / 1000))
    return edge, length, gain(-np.where(inside[:, None] < 0, around, straight))


def air(length):
    """潮湿早晨的空气吸收"""
    return gain(-0.00105 * (POINTS / 1000) ** 1.75 * np.minimum(length, 150)[:, None])


def arrive(phone, position, part=slice(None), zone=None):
    """声源到手机：来向、路程、8 个频点的增益（不含距离衰减）"""
    ears, indoors = phone.place[part], phone.indoors[part]
    position = np.broadcast_to(np.asarray(position, float), ears.shape)
    zone = zone or zone_of(position[0])
    toward = position - ears
    length = np.linalg.norm(toward, axis=1)
    colour = np.ones((len(ears), len(POINTS)))
    blocked = {"yard": indoors, "hall": ~indoors, "kitchen": np.ones(len(ears), bool)}[zone]
    if blocked.any():
        opening = INNER_DOOR if zone == "kitchen" else FRONT_DOOR
        edge, far, loss = through(opening, position[blocked], ears[blocked])
        lead = edge - ears[blocked]
        near = np.clip(np.linalg.norm(lead, axis=1) / 0.5, 0, 1)[:, None]          # 走到洞口里时，来向慢慢换回直线
        toward[blocked] = unit(lead) * near + unit(toward[blocked]) * (1 - near)
        length[blocked], colour[blocked] = far, loss
    if zone == "kitchen" and (~indoors).any():                                     # 灶间的声音传到院子要过两道门
        edge, _, loss = through(FRONT_DOOR, np.array([-2.0, 1.7, 1.4]), ears[~indoors])
        toward[~indoors] = edge - ears[~indoors]
        colour[~indoors] *= loss * gain(-3)
    if zone == "yard":                                                             # 院子的声音进屋变闷，离门越远越闷
        deep = glide(ears[:, 1] - DOOR_Y, 0.1, 3.2)[:, None]
        colour = colour * gain(-(1.5 + 7.5 * glide(POINTS, 700, 4200)) * deep)
    return unit(toward), length, colour * air(length)


# ---------------------------------------------------------------- 手机的两只麦克风
SPREAD = np.radians(62)                                              # 两只麦克风各朝外偏 62 度
OMNI = 0.86 - 0.32 * glide(POINTS, 250, 4500)                        # 低频几乎不分方向，高频偏向自己那一侧
APART = 0.14                                                         # 横着拿，相距 14 厘米


def pick_up(right, ahead, toward):
    """每只麦克风在每个频点的灵敏度 (格, 频点, 2)，和它比中心早到多少个样本 (格, 2)"""
    x, z = np.sum(toward * right, axis=1), np.sum(toward * ahead, axis=1)
    sides = np.array([-1.0, 1.0])
    facing = x[:, None] * sides * np.sin(SPREAD) + z[:, None] * np.cos(SPREAD)
    ears = OMNI[None, :, None] + (1 - OMNI)[None, :, None] * facing[:, None, :]
    return ears, x[:, None] * sides * (APART / 2) / SOUND * RATE


def split(x, only=None):
    """拆成 8 条频带，加起来还是原来的声音。频带是对数频率上的三角形，
    所以每条频带乘一个增益，就等于沿频率连线的一条均衡曲线。"""
    size = fft.next_fast_len(len(x) + 4096, real=True)
    where = np.interp(np.log2(np.maximum(fft.rfftfreq(size, 1 / RATE), 1)), np.log2(POINTS), np.arange(len(POINTS)))
    spectrum = fft.rfft(np.asarray(x, np.float32), size)
    for k in range(len(POINTS)) if only is None else [only]:
        yield fft.irfft(spectrum * np.maximum(1 - np.abs(where - k), 0).astype(np.float32), size)[:len(x)]


def render(phone, x, first, toward, colour):
    """单声道 x 从第 first 个样本开始响。toward、colour 是 span(first, len(x)) 那几格的来向和增益。返回立体声"""
    part = span(phone, first, len(x))
    ears, early = pick_up(phone.right[part], phone.ahead[part], toward)
    volume = ears * colour[:, :, None]
    ticks = np.arange(part.start, part.stop) * STEP - first
    now = np.arange(len(x))
    out = np.zeros((len(x), 2), np.float32)
    for k, band in enumerate(split(x)):
        for side in (0, 1):
            out[:, side] += band * np.interp(now, ticks, volume[:, k, side]).astype(np.float32)
    for side in (0, 1):
        out[:, side] = ndimage.map_coordinates(out[:, side], [now + np.interp(now, ticks, early[:, side])], order=3, mode="nearest")
    return out


def span(phone, first, count):
    """这段声音盖住哪几格"""
    a = int(np.clip(first // STEP, 0, len(phone.time) - 2))
    b = int(np.clip((first + count) // STEP + 2, a + 2, len(phone.time)))
    return slice(a, b)


# ---------------------------------------------------------------- 房间
def tail(decay, seconds, seed, quiet=0.006, width=0.75):
    """混响的尾巴：噪声分频带按各自的时间衰减。低频两只麦克风几乎一样，高频才散开"""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    out = np.zeros((n, 2))
    shared = list(split(rng.standard_normal(n)))
    own = [list(split(rng.standard_normal(n))) for _ in (0, 1)]
    for k, rt in enumerate(decay):
        apart = np.sqrt(width) * glide(POINTS[k], 200, 1500)
        for side in (0, 1):
            out[:, side] += (own[side][k] * apart + shared[k] * np.sqrt(1 - apart ** 2)) * 10 ** (-3 * t / rt)
    out *= glide(t, 0.4 * quiet, 4 * quiet)[:, None]
    return out / np.sqrt(np.sum(out ** 2) / 2)


def shoebox(room, source, ears, right, ahead, decay, seed, early=0.085, seconds=1.0):
    """按房间的真实尺寸算墙面反射（镜像声源法），80 毫秒以后换成噪声尾巴。不含直达声，总能量归一"""
    rng = np.random.default_rng(seed)
    low, size = np.array(room)[:, 0], np.ptp(np.array(room), axis=1)
    surface = 2 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2])
    n = int(seconds * RATE)
    reach = [int(np.ceil(SOUND * early / s / 2)) + 1 for s in size]
    grid = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in reach], [0, 1], [0, 1], [0, 1], indexing="ij"), axis=-1).reshape(-1, 6)
    cell, flip = grid[:, :3], grid[:, 3:]
    bounces = np.abs(2 * cell - flip).sum(axis=1)
    image = low + 2 * cell * size + np.where(flip == 1, -1, 1) * (np.asarray(source) - low)
    image = image + rng.normal(0, 0.09, image.shape) * np.sqrt(bounces)[:, None]                 # 老屋的墙不平，反射点散一点
    path = image - np.asarray(ears)
    length = np.linalg.norm(path, axis=1)
    use = (bounces > 0) & (length < SOUND * early * 1.1)
    path, length, bounces = path[use], length[use], bounces[use]
    sign = np.where(rng.random(len(length)) < 0.3 * (bounces > 1), -1, 1)
    sense, ahead_of = pick_up(np.broadcast_to(right, path.shape), np.broadcast_to(ahead, path.shape), path / length[:, None])
    direct = np.linalg.norm(np.asarray(source) - np.asarray(ears)) / SOUND * RATE
    out = np.zeros((n, 2))
    for side in (0, 1):
        when = np.clip(length / SOUND * RATE - ahead_of[:, side] - direct + 24, 0, n - 2)
        whole = when.astype(int)
        for k, rt in enumerate(decay):
            absorb = 1 - np.exp(-0.161 * size.prod() / (surface * rt))                           # 从混响时间倒推墙面吸声
            hit = (1 - absorb) ** (bounces / 2) / length * sign * sense[:, k, side]
            pulses = np.bincount(whole, hit * (1 - (when - whole)), n) + np.bincount(whole + 1, hit * (when - whole), n)
            out[:, side] += next(split(pulses, k))
    out[int((early + 0.02) * RATE):] = 0
    late = tail(decay, seconds, seed + 50, quiet=0.001)
    a, b = int(0.6 * early * RATE), int(0.78 * early * RATE)
    late *= np.sqrt(np.mean(out[a:b] ** 2) / np.mean(late[a:b] ** 2))
    swap = glide(np.arange(n) / RATE, 0.62 * early, 0.92 * early)[:, None]
    out = out * (1 - swap) + late * swap
    return out / np.sqrt(np.sum(out ** 2) / 2)


class Rooms:
    """堂屋、灶间、院子三处的混响。沿路取几个点各算一组响应，手机离哪个点近就多用哪一组"""
    HALL_SPOTS = [(0.1, 4.7), (1.0, 3.2), (0.2, 1.0), (-1.3, 1.65)]

    def __init__(self, phone):
        self.phone, self.fed = phone, {}
        x, y = phone.place[:, 0], phone.place[:, 1]
        near = lambda px, py: int(np.argmin(np.hypot(x - px, y - py) + 9 * ~phone.indoors))
        pose = lambda px, py: (phone.right[near(px, py)], phone.ahead[near(px, py)])
        self.answers = dict(
            hall=[shoebox(HALL, (px + 0.1, py - 0.25, 0.17), (px, py, 1.62), *pose(px, py), DECAY["hall"], 20 + k)
                  for k, (px, py) in enumerate(self.HALL_SPOTS)],
            kitchen=[shoebox(KITCHEN, (-5.0, 3.0, 0.8), (-2.0, 1.75, 1.62), *pose(-2.0, 1.75), DECAY["kitchen"], 29)],
            yard=[tail(DECAY["yard"], 0.7, 13, quiet=0.03)])
        close = np.exp(-np.array([(x - px) ** 2 + (y - py) ** 2 for px, py in self.HALL_SPOTS]) / 0.9 ** 2) + 1e-6
        close /= np.sqrt(np.sum(close ** 2, axis=0))
        leak = lambda d, area=3.4: np.sqrt(area / (area + 2 * np.pi * d * d))                      # 隔着门洞听隔壁的混响
        out, deep, west = np.maximum(DOOR_Y - y, 0), np.maximum(y - DOOR_Y, 0), np.maximum(x - KITCHEN_X, 0)
        heard = dict(hall=np.where(phone.indoors, 1 - 0.35 * glide(x, -1.5, -2.15), 0.7 * leak(out)),
                     kitchen=np.where(phone.indoors, 0.9 * leak(west, 1.8), 0),
                     yard=np.where(phone.indoors, 0.12 * leak(deep), 1))
        self.heard = {k: np.clip(signal.savgol_filter(v, 25, 2), 0, 1.2) for k, v in heard.items()}
        self.share = dict(hall=close, kitchen=np.ones((1, len(x))), yard=np.ones((1, len(x))))

    def feed(self, room, layer, x, first, level):
        drop_in(self.fed.setdefault((room, layer), np.zeros(self.phone.samples + RATE, np.float32)), x, first, level)

    def answer(self, room, layer):
        n, dry = self.phone.samples, self.fed[room, layer]
        now = np.arange(n) / RATE
        out = np.zeros((n, 2), np.float32)
        for share, response in zip(self.share[room], self.answers[room]):
            volume = np.interp(now, self.phone.time, share * self.heard[room]).astype(np.float32)
            for side in (0, 1):
                out[:, side] += signal.oaconvolve(dry, response[:, side].astype(np.float32))[:n] * volume
        return out
