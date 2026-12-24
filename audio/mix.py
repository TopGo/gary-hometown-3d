#!/usr/bin/env python3
"""江南老家的现场声：没有配乐，没有人说话，听起来要像手机当场录下来的。

  python audio/fetch.py && python audio/cuts.py     先把素材备好（只做一次）
  python audio/mix.py                               出 audio/mix.wav（48k 立体声，长度跟镜头走）
  python audio/mix.py --layers                      同时把每一层单独存到 audio/layers/
  python audio/mix.py --only steps,leaves           只混这几层
  python audio/mix.py --plain                       不过手机那一步，听干净的

时间和位置都从 scene/camera.json、scene/steps.json 读，镜头改了重跑一遍就对上。
音量写的是「离声源 1 米处大约多少分贝」，接近真实声压级，想调哪样就改哪样的数字，加 3 明显响一点。
"""
import argparse
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
from scipy import ndimage, signal

from space import DOOR_Y, STEP, WALLS, Phone, Rooms, air, arrive, render, span, unit, zone_of
from toolbox import (HERE, PROJECT, RATE, as_bed, as_event, cloud_noise, cut, decibel, drop_in, fade, gain, glide,
                     lufs, read, running_level, sprinkle, tile, tone, weighted)

LOUDNESS = -18                 # 成品响度，LUFS
WET = dict(hall=0.145, kitchen=0.22, from_yard=0.13)      # 1 米处直达声为 1 时混响有多大；最后一个是院子的声音漫进屋里的比例


class Mix:
    def __init__(self, only=None):
        self.phone, self.rooms = Phone(), None
        self.rooms = Rooms(self.phone)
        self.only, self.layers, self.jobs, self.cues = only, {}, [], []
        listing = HERE / "clips" / "clips.json"
        if not listing.exists():
            raise SystemExit("还没有素材：先跑 python audio/fetch.py，再跑 python audio/cuts.py")
        self.index = json.loads(listing.read_text(encoding="utf-8"))
        self.loaded, self.missing = {}, set()
        self.rng = np.random.default_rng(1016)

    # ------------------------------------------------------------ 素材
    def clip(self, name):
        """取一段素材，响度已经归一。没有就返回 None，那一层自动空着"""
        if name not in self.index:
            self.missing.add(name)
            return None
        if name not in self.loaded:
            x = read(HERE / "clips" / f"{name}.flac", stereo=soundfile.info(HERE / "clips" / f"{name}.flac").channels == 2)
            about = self.index[name]
            if about["kind"] == "walk":
                level = running_level(weighted(x), 0.05)
                hits = np.array([level[int(m * RATE):int((m + 0.2) * RATE)].max() for m in about["marks"]])
                x, about["force"] = x / np.median(hits), hits / np.median(hits)
            else:
                x = as_bed(x) if about["kind"] == "bed" else as_event(x)
            self.loaded[name] = x.astype(np.float32)
        return self.loaded[name]

    # ------------------------------------------------------------ 往里放
    def wants(self, layer):
        return self.only is None or layer in self.only

    def queue(self, layer, first, make):
        if self.wants(layer):
            self.jobs.append((layer, first, make))

    def cue(self, layer, what, t, position, level):
        self.cues.append(dict(layer=layer, what=what, t=round(float(t), 3), at=np.round(np.ravel(position)[:3], 2).tolist(), db=round(float(level), 1)))

    def reverb(self, layer, x, first, position, level, seconds=None, wet=1.0):
        """这个声音会激起哪间屋子的混响"""
        if not self.wants(layer):
            return
        zone, loud = zone_of(position), float(gain(level - 94)) * wet
        if zone == "hall":
            self.rooms.feed("hall", layer, x, first, loud * WET["hall"])
        elif zone == "kitchen":
            self.rooms.feed("kitchen", layer, x, first, loud * WET["kitchen"])
            self.rooms.feed("hall", layer, x, first, loud * WET["kitchen"] * 0.35)
        else:
            to_door = max(1.0, float(np.linalg.norm(np.asarray(position) - [0, 0, 1.3])))
            self.rooms.feed("hall", layer, cut(x, high=4500, order=1), first, loud / to_door * WET["from_yard"])
            if seconds is not None:
                away = max(3.0, float(np.linalg.norm(np.asarray(position) - self.phone.place[self.phone.tick(seconds)])))
                self.rooms.feed("yard", layer, x, first, loud / away * 0.2)

    def place(self, layer, what, x, first, position, level, seconds=None, wet=1.0):
        position = np.asarray(position, float)
        part = span(self.phone, first, len(x))

        def make():
            toward, length, colour = arrive(self.phone, position, part)
            return render(self.phone, x * float(gain(level - 94)), first, toward, colour / np.maximum(length, 0.35)[:, None])

        self.queue(layer, first, make)
        self.reverb(layer, x, first, position, level, seconds, wet)
        self.cue(layer, what, 0 if seconds is None else seconds, position, level)

    def once(self, layer, what, x, t, position, level, lead=0.0):
        """响一下的声音，x 的第 lead 秒对准片子的第 t 秒"""
        if x is None:
            return
        first = int(round((t - lead) * RATE))
        if first + len(x) > 0 and first < self.phone.samples:
            self.place(layer, what, x, first, position, level, seconds=t)

    def echo_off_walls(self, layer, x, t, position, level, lead=0.0):
        """在院子里：老屋门面和三面围墙各弹回来一次"""
        here = self.phone.place[self.phone.tick(t)]
        if zone_of(position) != "yard" or zone_of(here) != "yard":
            return
        px, py, pz = position
        for mirror, loss, dull in [((px, -py, pz), 3, 7000), ((2 * WALLS["east"] - px, py, pz), 8, 3500),
                                   ((2 * WALLS["west"] - px, py, pz), 8, 3500), ((px, 2 * WALLS["south"] - py, pz), 8, 3500)]:
            mirror = np.array(mirror)
            far = np.linalg.norm(mirror - here)
            first = int(round((t - lead + (far - np.linalg.norm(np.asarray(position) - here)) / 343) * RATE))
            part = span(self.phone, first, len(x))
            soft = cut(x, high=dull, order=1) * float(gain(level - 94 - loss) / max(far, 0.5))
            self.queue(layer, first, lambda m=mirror, s=soft, f=first, p=part:
                       render(self.phone, s, f, unit(m - self.phone.place[p]), np.ones((p.stop - p.start, 8))))

    def steady(self, layer, what, name, position, level, skip=0.0, swell=None, curve=None, grains=False):
        """一直响着的声源。swell 是每 10 毫秒一个的音量倍数"""
        x = self.clip(name) if isinstance(name, str) else name
        if x is None or not self.wants(layer):
            return
        n = self.phone.samples
        x = (sprinkle if grains else tile)(x, skip, n)
        if curve:
            x = tone(x, curve)
        if swell is not None:
            x = x * self.every_sample(swell)
        self.place(layer, what, x, 0, position, level)

    def surround(self, layer, what, name, skip, facing, level, spread, centre=None, curve=None):
        """整段立体声实录当四周的环境：左右声道钉在世界方位上，手机转身时它们不跟着转"""
        x = self.clip(name)
        if x is None or not self.wants(layer):
            return
        n = self.phone.samples
        pair = [tile(x[:, c], skip, n) for c in (0, 1)]
        pair = [tone(p, curve) for p in pair] if curve else pair
        voices = [(pair[0], facing - spread, 0), (pair[1], facing + spread, 0)]
        if centre is not None:
            voices.append(((pair[0] + pair[1]) * 0.7, facing, centre))
        for y, bearing, trim in voices:
            a, loud = np.radians(bearing), float(gain(level + trim - 3 - 94))
            spot = np.array([np.sin(a) * 45, np.cos(a) * 45, 7.0])

            def make(y=y, spot=spot, loud=loud):
                toward, length, colour = arrive(self.phone, spot, zone="yard")
                return render(self.phone, y * loud, 0, toward, colour / air(length))

            self.queue(layer, 0, make)
            self.rooms.feed("hall", layer, cut(y, high=4500, order=1), 0, loud * WET["from_yard"] * 0.8)
        self.cue(layer, what, 0, (0, 0, 0), level)

    def on_the_phone(self, layer, what, x, t, level, sides=(1.0, 1.0)):
        """不经过空间、直接到麦克风的：手碰机身、风吹麦克风、分不出方向的低频"""
        if x is None or not self.wants(layer):
            return
        x = x if x.ndim == 2 else x[:, None] * np.array(sides, np.float32)
        self.queue(layer, int(t * RATE), lambda: x * float(gain(level - 94)))
        self.cue(layer, what, t, (0, 0, 0), level)

    def every_sample(self, curve):
        return np.interp(np.arange(self.phone.samples) / RATE, self.phone.time, curve).astype(np.float32)

    # ------------------------------------------------------------ 渲染
    def run(self):
        n = self.phone.samples
        jobs = self.jobs + [(layer, 0, lambda r=room, l=layer: self.rooms.answer(r, l)) for room, layer in self.rooms.fed if self.wants(layer)]
        with ThreadPoolExecutor(4) as pool:
            for (layer, first, _), piece in zip(jobs, pool.map(lambda job: job[2](), jobs)):
                drop_in(self.layers.setdefault(layer, np.zeros((n, 2), np.float32)), piece, first)
        return self.layers


# ================================================================ 这条片子里有什么
def moments(p):
    """从镜头里认出几个关键时刻，后面的声音都挂在它们上面"""
    y, m = p.place[:, 1], {}
    m["rise"] = p.when(p.sitting, 0.97, False, 0, 3.3)
    m["stand"] = p.when(p.sitting, 0.05, False, 0, 4.4)
    m["out"] = p.when(y, DOOR_Y, False, m["stand"], 10.0)
    m["yard"] = p.when(y, -1.0, False, m["out"], 13.0)
    m["back"] = p.when(y, DOOR_Y, True, m["yard"], 38.3)
    m["feet"] = p.when(p.pitch, -50, False, m["out"] + 2, 16.0)
    m["feet_end"] = p.when(p.pitch, -50, True, m["feet"], 18.9)
    m["tree"] = p.when(p.pitch, 8, True, m["feet_end"], 19.4)
    m["turn"] = p.when(p.pitch, 8, False, m["tree"] + 2, 26.6)
    home = (p.heading - p.heading[p.tick(m["back"] - 1)] + 180) % 360 - 180
    facing = np.flatnonzero((p.time > m["turn"]) & (np.abs(home) < 8))
    m["front"] = float(p.time[facing[0]]) if len(facing) else m["turn"] + 3
    m["kitchen"] = p.when(p.place[:, 0], -1.5, False, m["back"], 42.0)
    return m


# 每种地面垫几层脚步录音，(素材, 比主层低多少分贝)
GROUND = {"floor": (57, "屋里水泥地", [("walk_floor", 0), ("walk_dust", -2.5)]),
          "stone": (60, "阶沿石板", [("walk_yard", 0)]),
          "concrete": (61, "院子水泥地", [("walk_yard", 0), ("walk_dust", -9)]),
          "grass": (65, "泥草地", [("walk_grass", 0), ("walk_leaf", -5)])}


def ground_at(y):
    if y > DOOR_Y:
        return "floor"
    if y > -0.9:
        return "stone"
    return "concrete" if y > -4.55 else "grass"


def footsteps(mix):
    """真人连续走路的录音，按 steps.json 的落脚时间重新排"""
    used, last_of, last = {}, {}, None

    def next_step(name):
        """顺着原录音取下一步；走完一遍从头再来时快慢变一点点，免得一模一样"""
        x = mix.clip(name)
        if x is None:
            return None
        about, k = mix.index[name], used.get(name, 0)
        used[name] = k + 1
        marks, lead = about["marks"], about["lead"]
        i = k % len(marks)
        until = marks[i + 1] - 0.65 * lead if i + 1 < len(marks) else len(x) / RATE
        a, b = max(0.0, marks[i] - lead), min(until, marks[i] + 0.70)
        piece = x[int(a * RATE):int(b * RATE)]
        level = running_level(cut(piece, low=200), 0.012)
        look = max(0, int((marks[i] - a - 0.05) * RATE))
        near = level[look:look + int(0.17 * RATE)]
        firm = (look + int(np.argmax(near >= 0.7 * near.max()))) / RATE             # 响到七成算踩实
        if k >= len(marks):
            pace = 1000 + int(mix.rng.integers(-35, 36))
            piece, firm = signal.resample_poly(piece, pace, 1000).astype(np.float32), firm * pace / 1000
        return piece, firm, about["force"][i]

    steps = json.loads((PROJECT / "scene" / "steps.json").read_text(encoding="utf-8"))
    for i, s in enumerate(steps):
        p, t = np.array(s["p"], float), s["t1"]
        if t > 0:
            stride = np.linalg.norm(p[:2] - last_of.get(s["foot"], p)[:2])
            pace = float(np.clip(stride / 1.05, 0, 1))
            level, name, layers = GROUND[ground_at(p[1])]
            level += -8 * (1 - pace) ** 1.3 + mix.rng.normal(0, 0.7)                 # 迈得小就轻
            if last is not None:
                level += 2.5 * ((last[1] - DOOR_Y) * (p[1] - DOOR_Y) < 0)            # 跨门槛重一点
                level += 1.5 if p[2] - last[2] < -0.05 else 0.5 if p[2] - last[2] > 0.02 else 0
            if -4.55 < p[1] < -4.2:
                layers = layers + [("walk_leaf", -11)]
            room = (steps[i + 1]["t1"] if i + 1 < len(steps) else t + 9) - t
            for k, (clip, trim) in enumerate(layers):
                got = next_step(clip)
                if got is None:
                    continue
                piece, firm, force = got
                size = max(min(len(piece), int((room + firm - 0.03) * RATE)), int(0.18 * RATE))
                piece = fade(piece[:size], 0.025, 0.05) * force ** -0.55
                piece = cut(piece, high=3800 + 9000 * pace, order=1) if pace < 0.6 else piece
                mix.once("steps", name if k == 0 else f"{name}（垫的一层）", piece, t, p + [0, 0, 0.03], level + trim, firm)
                mix.echo_off_walls("steps", piece, t, p + [0, 0, 0.03], level + trim, firm)
        last_of[s["foot"]] = last = p


def the_person(mix, m):
    """起身时长凳吱呀、衣裤摩擦、手碰手机壳"""
    p = mix.phone
    bench = (p.body[0, 0], p.body[0, 1], 0.60)
    mix.once("person", "长凳吱呀", mix.clip("creak_0"), m["rise"] + 0.12, bench, 46)
    mix.once("person", "长凳弹回", mix.clip("creak_1"), m["rise"] + 0.95, bench, 40)
    clothes = mix.clip("clothes")
    if clothes is not None and mix.wants("person"):
        pace = np.hypot(np.gradient(p.body[:, 0], p.time), np.gradient(p.body[:, 1], p.time))
        moving = signal.savgol_filter(np.clip(pace / 0.95, 0, 1.1) * 0.55 + np.abs(np.gradient(p.sitting, p.time)) * 1.1, 31, 2).clip(0, 1.3)
        chest = p.body[:, :3] + [0, 0, 0.95] - p.place
        close = np.repeat(1 / np.maximum(np.linalg.norm(chest, axis=1), 0.35)[:, None], 8, axis=1)
        rub = tile(clothes, 0.5, p.samples) * mix.every_sample(moving) * float(gain(32 - 94))
        mix.queue("person", 0, lambda: render(p, rub, 0, unit(chest), close))
        mix.cue("person", "衣裤摩擦", m["rise"], (0, 0, 0), 32)
    touches = [(0.12, 48, 0.8), (m["rise"] + 0.35, 48, -0.6), (m["yard"] + 2.6, 44, 0.5), (m["feet"] - 0.5, 45, 0.7),
               (m["turn"] + 0.5, 45, -0.7), (m["back"] + 0.9, 43, 0.4), (p.seconds - 0.42, 49, 0.8)]
    for i, (t, level, lean) in enumerate(touches):                                   # lean：偏左还是偏右
        mix.on_the_phone("phone", "手碰机身", mix.clip(f"knock_{i % 5}"), t, level, (1 - 0.4 * max(0, lean), 1 - 0.4 * max(0, -lean)))


def indoors(mix, m):
    """座钟、灶膛炭火、锅边水汽、滴水。位置照 hall、kitchen 两个模块"""
    fire, pot, jar = (-4.75, 4.15, 0.38), (-4.72, 3.22, 1.12), (-5.37, 2.28, 0.72)
    mix.steady("clock", "条案上的座钟", "clock", (-0.02, 6.12, 1.28), 34, skip=0.3)
    mix.steady("kitchen", "灶膛炭火噼啪", "embers", fire, 45, skip=2.0, grains=True)
    mix.steady("kitchen", "灶膛火苗", "flame", fire, 33, curve={60: -10, 300: 0}, grains=True)
    mix.steady("kitchen", "蒸笼边的水汽", "simmer", pot, 40, skip=1.0, curve={300: -8, 900: 0, 9000: -4}, grains=True)
    mix.once("kitchen", "滴水", mix.clip("drip_0"), m["kitchen"] + 1.35, jar, 51)
    mix.once("kitchen", "滴水", mix.clip("drip_1"), m["kitchen"] + 3.05, jar, 47)


def gust(p, position):
    """跟 scene/mod_tree.py 同一条阵风曲线：风往西北走，每秒 2.4 米"""
    along = position[0] * -0.3556 + position[1] * 0.9346
    phase = (p.time + 1 / p.fps - along / 2.4) * 0.23 + 11.3
    strength = np.clip((cloud_noise(phase) - 0.32) / (0.70 - 0.32), 0, 1)
    return 0.30 + 1.05 * strength ** 2 * (3 - 2 * strength)


def laundry_speed(p):
    """被单每一帧动得多快（yard 模块存的布料形变），用来带扑动声；没有那个文件就用阵风代替"""
    source = PROJECT / "scene" / "tex" / "yard" / "cloth_sheet.npz"
    if not source.exists():
        return np.clip(gust(p, (-2.6, -3.6)) - 0.7, 0, 1)
    with np.load(source) as z:
        weights, shapes, first = z["coef"].astype(float), z["modes"][:, ::7].astype(float), int(z["f0"])
    shapes = shapes.reshape(weights.shape[1], -1)
    spread = shapes @ shapes.T / (shapes.shape[1] / 3)
    frames = np.arange(int(p.seconds * p.fps)) + 1 - first
    there_and_back = (len(weights) - 1) - np.abs(np.mod(frames, 2 * (len(weights) - 1)) - (len(weights) - 1))      # 布的动作来回播放
    change = np.gradient(weights[there_and_back], 1 / p.fps, axis=0)
    speed = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", change, spread, change), 0))
    return np.interp(p.time, np.arange(len(speed)) / p.fps, speed)


def wind(mix):
    p = mix.phone

    def crisp(name, amount=0.6):
        """把叶片互相拍打的细碎脆响提出来一点，免得一片沙沙声听成海浪"""
        x = mix.clip(name)
        if x is None:
            return None
        top = cut(x, low=900)
        edge = running_level(top, 0.005) / np.maximum(running_level(top, 0.18), 1e-6)
        return as_bed(x * np.clip(edge, 0.25, 4) ** amount)

    def flutter(seed, rate=1.1):
        """每根枝条自己的快慢：同一阵风里各枝先后响起来"""
        return np.clip(1 + 3.75 * (cloud_noise(p.time * rate + seed * 17.3 + 31, 2.0, 0.6) - 0.5), 0.15, 2.4)

    # 小风用细碎的一段，大风换成整枝都响的一段，按阵风强弱混
    boughs = [((1.2, -5.9, 2.9), 51, ("leaf_garden2", 3), ("leaf_garden", 1)), ((2.9, -6.2, 3.2), 50, ("leaf_near2", 1), ("leaf_near", 1)),
              ((3.4, -7.2, 3.9), 49, ("leaf_poplar", 14), ("leaf_garden2", 9)), ((1.4, -7.4, 3.8), 49, ("leaf_garden", 5), ("leaf_poplar", 2)),
              ((2.2, -6.6, 4.6), 47, ("leaf_poplar", 22), ("leaf_near2", 4)), ((2.1, -8.2, 4.0), 44, ("leaf_calm", 4), ("leaf_gust", 2))]
    for i, (where, level, calm, storm) in enumerate(boughs):
        g = gust(p, where) * flutter(i)
        strong = glide(g, 0.55, 1.2)
        mix.steady("leaves", "柿子树叶（小风）", crisp(calm[0]), where, level - 3, calm[1], (g / 0.9) ** 1.3 * np.sqrt(1 - strong), grains=True)
        mix.steady("leaves", "柿子树叶（阵风）", crisp(storm[0]), where, level + 4, storm[1], (g / 1.1) ** 1.7 * np.sqrt(strong), grains=True)
    for i, (name, skip, where, level) in enumerate([("leaf_near2", 0, (1.2, -5.7, 2.2), 46), ("leaf_garden", 6, (0.9, -6.2, 2.6), 45)]):
        mix.steady("leaves", "手边那两根低枝", crisp(name), where, level, skip, (gust(p, where) * flutter(20 + i, 1.6)) ** 1.7,
                   {300: -12, 1500: 0, 12000: -2}, grains=True)
    for name, skip, where, level in [("bamboo", 2, (-5, -17, 6), 60), ("leaf_gust", 7, (9.5, -14, 7), 55), ("leaf_calm2", 5, (-10, -2, 5), 53)]:
        mix.steady("leaves", "墙外竹子和樟树", name, where, level, skip, gust(p, where) ** 1.5, {200: -24, 500: -10, 1000: 0, 5000: -4, 12000: -10}, grains=True)

    speed = np.clip(signal.savgol_filter(laundry_speed(p), 15, 2), 0, None)
    speed = speed / max(np.percentile(speed, 97), 1e-9)
    mix.steady("laundry", "晾的被单", "laundry", (-2.6, -3.6, 1.3), 49, 1.0, np.clip(speed - 0.35, 0, 1.2) ** 1.5, grains=True)

    # 风直接扑到麦克风上的低频：只在屋外，阵风大的时候偶尔来一下
    a, b = mix.clip("wind_a"), mix.clip("wind_b")
    if a is not None and b is not None and mix.wants("wind"):
        slots = np.arange(0, p.seconds + 1, 0.25)
        bursts = np.interp(p.time, slots, np.random.default_rng(5).gamma(0.8, 1.0, len(slots)))
        bursts = signal.savgol_filter(bursts, 45, 2).clip(0, 3)
        volume = glide(p.place[:, 1], DOOR_Y - 0.1, -1.6) * np.clip(gust(p, p.place.T) - 0.5, 0, 1) ** 1.6 * bursts
        n = p.samples
        both = np.stack([0.6 * tile(a, 1, n) + 0.8 * tile(b, 2, n), 0.6 * tile(a, 1, n) + 0.8 * tile(a, 3, n)], axis=1)
        mix.on_the_phone("wind", "风吹麦克风", both * mix.every_sample(volume)[:, None], 0, 49)


def the_village(mix, m):
    """院子的空气：乡下小村清晨的实录；进屋后只剩从门洞漫进来的"""
    p = mix.phone
    crow = mix.index.get("village", {}).get("rooster", 14.7)                         # 公鸡那一声对在刚跨出门之后
    mix.surround("air", "村子清晨", "village", crow - (m["out"] + 1.55), 180, 45, 75, centre=-13)
    mix.surround("air", "屋后同一个村子", "village_b", 4, 0, 40, 70, curve={70: 0, 3000: -1, 9000: -6})
    mix.surround("air", "更远处", "village_c", 0, 180, 37, 40, curve={70: 3, 400: 0, 2000: -4, 9000: -8})
    for name, skip, level in [("rumble_a", 0, 45), ("rumble_b", 4, 42)]:
        x = mix.clip(name)
        if x is None:
            continue
        near, far = tile(x, skip, p.samples), tile(x, skip + 11, p.samples)
        volume = ndimage.gaussian_filter1d(np.where(p.indoors, gain(-10), 1.0), 12)
        wide = np.stack([near * 0.93 + far * 0.37, near * 0.93 - far * 0.37], axis=1)
        mix.on_the_phone("air", "远处低频", wide * mix.every_sample(volume)[:, None], 0, level)


def animals(mix, m):
    """画面里没做鸟，近处的麻雀都放在东墙外看不见的地方"""
    p, eaves, bushes = mix.phone, (9.0, -0.8, 4.2), (9.5, -5.6, 3.6)
    quiet = 1 - 0.45 * glide(p.time, m["tree"] - 1, m["tree"] + 1.5) * (1 - glide(p.time, m["turn"] - 1.5, m["turn"] + 1))
    mix.steady("birds", "西南邻居屋顶一群麻雀", "sparrows", (-8.0, -11.5, 4.4), 60, 2.0, quiet)      # 人走到树下，麻雀收声

    def chatter(start, count, gap, seed):
        return start + np.cumsum(np.random.default_rng(seed).gamma(3, gap / 3, count))

    for where, level, times in [(eaves, 70, chatter(m["out"] + 0.9, 7, 0.9, 2)), (bushes, 69, chatter(m["feet_end"] - 1, 9, 1.05, 3)),
                                (eaves, 70, chatter(m["turn"] + 1.2, 10, 0.85, 4)), (bushes, 67, chatter(m["front"] + 0.5, 5, 0.9, 5))]:
        for i, t in enumerate(times):
            x = mix.clip(f"sparrow_{int((i * 3 + where[0] * 7) % 8)}")
            if x is not None:
                x = signal.resample_poly(x, 1000 + int(mix.rng.integers(-45, 46)), 1000).astype(np.float32)
            mix.once("birds", "麻雀单叫", x, t, np.array(where) + mix.rng.normal(0, 0.12, 3), level + mix.rng.normal(0, 2))
    for i, (t, where, level) in enumerate([(m["yard"] + 2.2, (6, -15, 6), 74), (m["tree"] + 1.4, (-4, -16, 7), 76),
                                           (m["tree"] + 5.2, (6, -15, 6), 74), (m["front"] + 1.6, (9, -9, 6), 75)]):
        mix.once("birds", "白头鹎", mix.clip(f"bulbul_{i}"), t, where, level)
    mix.steady("birds", "菜地蟋蟀", "cricket", (-4.6, -6.8, 0.1), 41)
    mix.once("far", "更远一家的公鸡", mix.clip("rooster"), 1.2, (-38, -52, 2), 90)
    mix.once("far", "很远的狗叫", mix.clip("dog"), m["turn"] + 2.3, (70, -60, 1), 88)


# ================================================================ 最后过一遍手机
def recorded_by_phone(x):
    """麦克风底噪（合成的，约 24 分贝）-> 手机的频响 -> 自动增益"""
    rng, n = np.random.default_rng(3), len(x)
    hiss = rng.standard_normal((n, 2)) * 0.85 + rng.standard_normal((n, 1)) * 0.5
    hiss = tone(hiss.astype(np.float32), {40: -6, 100: 0, 400: 0, 2000: -1, 6000: 1, 14000: 0, 20000: -20})
    x = x + as_bed(hiss) * np.float32(gain(24 - 94) * np.sqrt(0.5) * np.sqrt(2))
    x = tone(cut(x, low=48), {45: -3, 90: 0, 1000: 0, 3000: 1, 6000: 2, 10000: 1, 13500: -1.5, 15200: -5, 16200: -50, 18000: -80})
    wanted = np.clip(0.25 * (44 - 94 - decibel(running_level(weighted(x), 0.35))), -8, 10)[::STEP]
    level, ride = float(np.median(wanted[:60])), np.empty(len(wanted))
    for i, w in enumerate(wanted):                                                   # 声音大了 0.3 秒压下去，安静时三秒慢慢提上来
        level += (w - level) * (1 - np.exp(-0.01 / (0.28 if w < level else 3.2)))
        ride[i] = level
    return (x * gain(np.interp(np.arange(n), np.arange(len(ride)) * STEP, ride))[:, None]).astype(np.float32)


def hold_peaks(x, ceiling):
    """峰值限幅：先用 60 毫秒的慢窗口压掉一半，再用 4 毫秒的快窗口收干净，提前动手所以不会咔哒"""
    for seconds, share in ((0.06, 0.5), (0.004, 1.0)):
        dense = signal.resample_poly(x, 2, 1, axis=0)
        peak = ndimage.maximum_filter1d(np.abs(dense).max(axis=1), 3)[::2][:len(x)]
        over = np.minimum(decibel(ceiling) - decibel(peak), 0) * share
        width = int(seconds * RATE) | 1
        x = x * gain(ndimage.uniform_filter1d(ndimage.minimum_filter1d(over, width), width))[:, None]
    return x.astype(np.float32)


def through_aac(x, rate="160k"):
    """压成 AAC 再解开，留下手机视频那点压缩味。没有 ffmpeg 就跳过"""
    if not shutil.which("ffmpeg"):
        return x
    with tempfile.TemporaryDirectory() as d:
        before, small, after = (str(Path(d) / n) for n in ("a.wav", "b.m4a", "c.wav"))
        soundfile.write(before, x, RATE, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", before, "-c:a", "aac", "-b:a", rate, small], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", small, "-c:a", "pcm_f32le", after], check=True)
        y = read(after, stereo=True)
    a, b = 5 * RATE, 7 * RATE                                                        # 编解码可能整体挪几百个样本，对回来
    if len(x) > b + RATE:
        match = signal.correlate(y[a - 3000:b + 3000].mean(axis=1), x[a:b].mean(axis=1), "valid", method="fft")
        y = np.roll(y, 3000 - int(np.argmax(match)), axis=0)
    out = np.zeros_like(x)
    drop_in(out, y, 0)
    return out


def master(x):
    x = recorded_by_phone(x)
    for _ in range(3):
        x = hold_peaks(x * float(gain(LOUDNESS - lufs(x))), 0.80)
    x = through_aac(x)
    return hold_peaks(x * float(gain(LOUDNESS - lufs(x))), 0.86)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--only", help="只混这几层，逗号隔开")
    ask.add_argument("--layers", action="store_true", help="把每一层单独存出来")
    ask.add_argument("--plain", action="store_true", help="不过手机那一步")
    ask.add_argument("--out", default=str(HERE / "mix.wav"))
    want = ask.parse_args()
    began = time.time()
    mix = Mix(set(want.only.split(",")) if want.only else None)
    m = moments(mix.phone)
    footsteps(mix)
    the_person(mix, m)
    indoors(mix, m)
    wind(mix)
    the_village(mix, m)
    animals(mix, m)
    layers = mix.run()
    if want.layers:
        (HERE / "layers").mkdir(exist_ok=True)
        for name, x in layers.items():
            soundfile.write(HERE / "layers" / f"{name}.wav", x, RATE, subtype="FLOAT")
    x = sum(layers.values())
    x = fade(x if want.plain else master(x), 0.004, 0.012)
    soundfile.write(want.out, np.clip(x, -1, 1), RATE, subtype="PCM_24")
    (HERE / "cues.json").write_text(json.dumps(dict(moments=m, cues=sorted(mix.cues, key=lambda c: c["t"])), ensure_ascii=False, indent=1), encoding="utf-8")
    if mix.missing:
        print("少了这些素材，对应的声音是空的：", "、".join(sorted(mix.missing)))
    print(f"{want.out}  {len(x) / RATE:.2f} 秒  {lufs(x):.1f} LUFS  峰值 {decibel(np.abs(x).max()):.1f} dB  用时 {time.time() - began:.0f} 秒")


if __name__ == "__main__":
    main()
