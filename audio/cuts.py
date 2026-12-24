#!/usr/bin/env python3
"""从 audio/raw/ 里剪出混音要用的片段，写进 audio/clips/（FLAC）和 clips.json。换素材才要重跑，镜头改了不用。

  python audio/cuts.py             全部
  python audio/cuts.py clock fire  只重剪这几段

表里的秒数都是对着频谱图一段段挑出来的。缺哪个原始文件，就跳过用到它的片段，混音时会自动少那一层。
"""
import json
import sys

import numpy as np
import soundfile

from toolbox import (HERE, RATE, as_bed, cut, decibel, denoise, fade, gain, read, remove_hum,
                     running_level, tone, weighted)

RAW, CLIPS = HERE / "raw", HERE / "clips"

# 走路：整段连续的录音都留着，步子之间鞋底和衣服的杂音才自然。
# marks 是每一步踩实的时刻（对着波形量的，秒），lead 是踩实之前留多长（草要先有拨草声）。
WALKS = {
    "walk_floor": dict(src="fs219673", low=80, lead=0.07,
                       tone={80: 0, 420: 0, 620: -5, 850: -4, 1200: -1, 1800: 1, 3500: 2, 20000: 0},
                       marks=[0.1388, 0.6839, 1.2325, 1.7646, 2.3573, 2.9079, 3.4202, 3.9545, 4.3861, 4.859, 5.3188, 5.7967, 6.307,
                              6.7611, 7.2465, 7.7977]),
    "walk_yard": dict(src="fs321543", low=80, lead=0.07, parts=[(0.5, 5.7), (22.3, 25.6)],
                      marks=[0.836, 1.3731, 1.936, 2.5231, 3.0983, 3.6567, 4.2006, 4.774, 5.5861, 6.119, 6.7919, 7.419, 8.0176]),
    "walk_dust": dict(src="fs431893", low=250, lead=0.07,
                      marks=[0.1911, 0.69, 1.4695, 1.9688, 2.6197, 3.2824, 4.0411, 4.5309, 5.1977, 5.7812, 6.4143, 7.0072]),
    "walk_grass": dict(src="fs429802", low=90, lead=0.14,
                       marks=[0.5834, 1.3321, 2.0379, 2.7167, 3.4401, 4.1504, 4.8644, 5.5635, 6.2654, 6.9409, 7.6419]),
    "walk_leaf": dict(src="ia24545", low=350, lead=0.20, parts=[(154, 182.5)],
                      marks=[1.3696, 2.032, 2.6048, 3.4291, 4.2031, 4.9649, 5.8377, 6.4689, 7.4125, 8.3481, 9.1954, 9.7378, 10.2917,
                             10.9819, 11.5419, 12.6306, 13.3354, 15.178, 16.4093, 17.378, 17.9693, 18.9773, 20.0387, 20.8782, 21.8381,
                             22.6442, 23.5188, 24.1524, 24.6721, 25.3615, 26.4389, 28.2887]),
}

HUM = [398.4, 442.4, 471.7, 596.2, 798.3, 993.2, 1210, 1992]        # 树下那段录音里远处工厂的嗡声
DISTANT = {30: 0, 260: 0, 520: -14, 1200: -40, 20000: -70}          # 只留低频

# 连续的声音。steady 把风的大起伏压平（起伏由混音按柿子树的阵风重新加），tame 把贴着话筒的个别叫声压下去。
BEDS = {
    # 院子的底子：台湾云林一个小村清晨的实录，公鸡、斑鸠、麻雀、白头鹎都是原来就在里面的；rooster 是公鸡叫在片段里的第几秒
    "village": dict(src="ia50561", span=(86.0, 144.0), low=70, stereo=True, tame=(4, 0.7), rooster=14.7),
    "village_b": dict(src="ia50561", span=(150.0, 212.0), low=70, stereo=True, tame=(4, 0.7)),
    "village_c": dict(src="ia65388", span=(452.0, 512.0), low=70, stereo=True, tame=(4, 0.7)),
    # 宁波城郊两段手机录音的低频：真手机录的东西，200 赫兹以下总有一层远处的轰轰声，没有它就像在录音棚里
    "rumble_a": dict(src="inat1312580", span=(0.3, 49.3), low=38, tone=DISTANT),
    "rumble_b": dict(src="inat1317137", span=(0.3, 27.3), low=38, tone=DISTANT),
    "sparrows": dict(src="ia53428", span=(44.5, 96.0), low=1700, tame=(5, 0.6)),
    "leaf_calm": dict(src="ia24545", span=(216.5, 234.5), low=300, hum=HUM, steady=(0.9, 0.85)),
    "leaf_gust": dict(src="ia24545", span=(236.2, 250.5), low=180, hum=HUM, steady=(0.9, 0.85)),
    "leaf_calm2": dict(src="ia24545", span=(372.0, 398.0), low=300, hum=HUM, steady=(0.9, 0.85)),
    "bamboo": dict(src="ia73853", span=(60.8, 69.5), low=250, steady=(1.5, 0.6)),
    "leaf_poplar": dict(src="ia43165", span=(11.0, 41.0), low=600, steady=(2.5, 0.6)),
    "leaf_garden": dict(src="ia72006", span=(9.2, 20.3), low=500, steady=(1.2, 0.7), tame=(5, 0.7)),
    "leaf_garden2": dict(src="ia72006", span=(48.8, 67.5), low=500, steady=(1.2, 0.7), tame=(5, 0.7)),
    "leaf_near": dict(src="fs368453", span=(3.4, 8.5), low=500, steady=(0.8, 0.85)),
    "leaf_near2": dict(src="fs362253", span=(1.0, 8.6), low=500, steady=(1.2, 0.6)),
    "clock": dict(src="fs81973", span=(0.1, 17.0), low=420, denoise=14),
    "embers": dict(src="fs418274", span=(0.9, 17.8), low=250, tame=(9, 0.5)),
    "flame": dict(src="fs325179", span=(0.2, 9.8), low=60),
    "simmer": dict(src="fs147252", span=(0.2, 7.0), low=500),
    "wind_a": dict(src="fs152980", span=(0.2, 5.4), low=25),
    "wind_b": dict(src="fs382591", span=(0.2, 15.0), low=25),
    "laundry": dict(src="fs280205", span=(0.2, 9.3), low=70),
    "cricket": dict(src="inat25769", span=(0.3, 19.5), low=3000, denoise=12),
    "clothes": dict(src="fs97171", span=(0.3, 9.0), low=120),
}

# 一下一下的声音：(原始文件, 起, 止, 低切, 高切, 去底噪多少分贝, 淡入, 淡出)
EVENTS = {
    "rooster": ("ia24537", 195.1, 197.15, 380, 5500, 16, 0.03, 0.08),
    "dog": ("fs54545", 4.05, 7.35, 250, 4500, 16, 0.03, 0.08),
    "drip_0": ("fs377329", 2.9, 3.6, 400, 12000, 16, 0.004, 0.1),
    "drip_1": ("fs377329", 5.05, 5.8, 400, 12000, 16, 0.004, 0.1),
    "creak_0": ("fs159645", 1.0, 1.95, 260, 9000, 0, 0.02, 0.12),
    "creak_1": ("fs159645", 2.42, 2.62, 180, 9000, 0, 0.004, 0.05),
}
for i, (a, b) in enumerate([(0.35, 0.8), (1.15, 1.65), (2.2, 2.95), (3.25, 3.75), (4.05, 4.55), (4.85, 5.4), (5.7, 6.2), (6.5, 7.0)]):
    EVENTS[f"sparrow_{i}"] = ("inat1913285", a, b, 1800, 11000, 16, 0.03, 0.08)
for i, (a, b) in enumerate([(9.7, 13.2), (15.3, 19.0), (20.6, 24.0), (27.0, 30.5)]):
    EVENTS[f"bulbul_{i}"] = ("inat1426515", a, b, 1100, 9000, 16, 0.03, 0.08)
for i, (f, a, b) in enumerate([("inat1319672", 0.36, 0.50), ("inat1319672", 1.18, 1.56), ("inat1502363", 0.47, 0.62),
                               ("inat1334408", 1.39, 1.52), ("inat1545087", 30.05, 30.22)]):
    EVENTS[f"knock_{i}"] = (f, a, b, 90, 9000, 12, 0.006, 0.04)       # 手碰到手机机身


def _mono(x):
    return x if x.ndim == 1 else x.mean(axis=1)


def _ride(x, volume):
    return (x * (volume if x.ndim == 1 else volume[:, None])).astype(np.float32)


def flatten(x, seconds, amount):
    level = running_level(cut(_mono(x), low=700), seconds)
    return _ride(x, (np.median(level) / np.maximum(level, 1e-7)) ** amount)


def tame(x, over, ratio, seconds=0.12):
    level = decibel(running_level(weighted(_mono(x)), seconds))
    usual = 10 * np.log10(np.mean(10 ** (level / 10)))
    return _ride(x, gain(-ratio * np.maximum(level - usual - over, 0)))


def make_walk(d):
    source = RAW / f"{d['src']}.wav"
    parts = [read(source, *p) for p in d.get("parts", [(0, None)])]
    x = np.concatenate([fade(p, 0.02, 0.05) for p in parts]) if "parts" in d and len(parts) > 1 else parts[0]
    x = cut(x, low=d["low"])
    return tone(x, d["tone"]) if "tone" in d else x


def make_bed(d):
    x = cut(read(RAW / f"{d['src']}.wav", *d["span"], stereo=d.get("stereo", False)), low=d["low"])
    if "hum" in d:
        x = remove_hum(x, d["hum"])
    if "denoise" in d:
        x = denoise(x, d["denoise"])
    if "steady" in d:
        x = flatten(x, *d["steady"])
    if "tone" in d:
        x = tone(x, d["tone"])
    if "tame" in d:
        x = tame(x, *d["tame"])
    return as_bed(x)


def make_event(row):
    name, a, b, low, high, depth, head, tail = row
    before = min(0.4, a)                                             # 前后多读一点再处理，免得滤波在边上留痕
    x = cut(read(RAW / f"{name}.wav", a - before, b + 0.4), low, high, order=3)
    if depth:
        x = denoise(x, depth, window=512 if b - a < 0.3 else 1024)
    first = int(before * RATE)
    return fade(x[first:first + int((b - a) * RATE)], head, tail)


def main(only):
    CLIPS.mkdir(exist_ok=True)
    listing = CLIPS / "clips.json"
    index = json.loads(listing.read_text(encoding="utf-8")) if only and listing.exists() else {}
    jobs = [(n, "walk", d["src"], make_walk, d) for n, d in WALKS.items()]
    jobs += [(n, "bed", d["src"], make_bed, d) for n, d in BEDS.items()]
    jobs += [(n, "event", row[0], make_event, row) for n, row in EVENTS.items()]
    for name, kind, source, make, recipe in jobs:
        if only and name not in only:
            continue
        if not (RAW / f"{source}.wav").exists():
            print(f"跳过 {name}：没有 raw/{source}.wav")
            continue
        x = make(recipe)
        soundfile.write(CLIPS / f"{name}.flac", x / (np.abs(x).max() + 1e-9) * 0.97, RATE, subtype="PCM_24")
        index[name] = dict(kind=kind, source=source, seconds=round(len(x) / RATE, 2))
        if kind == "walk":
            index[name].update(marks=recipe["marks"], lead=recipe["lead"])
        if "rooster" in (recipe if kind == "bed" else {}):
            index[name]["rooster"] = recipe["rooster"]
    listing.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(index), "段片段，来自", len({v["source"] for v in index.values()}), "个原始文件")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
