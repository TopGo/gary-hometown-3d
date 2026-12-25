#!/usr/bin/env python3
"""给爆炸配声音：每一声碎响都放在模拟里那块东西真落地的时刻。

  python boom/sound.py fetch                                                     先下录音（21 段，全是 CC0，清单 sources.csv）
  python boom/sound.py mix out/boom/rigid.npz out/boom/smoke out/boom/mix.wav    混一条；没算烟火就少一层玻璃雨

次序是耳朵的次序，不是眼睛的：
  炸前一瞬先静      静了才显得响
  冲击              几条录音叠在一起，再垫一声往下滑的低音
  耳朵闷掉          高频一下子没了，留一点耳鸣，几秒里慢慢回来
  碎块和玻璃        从刚体的碰撞表、玻璃的轨迹里取时刻，按远近衰减、按声音走过来的时间延后
  远处              闷响滚过去，零星的碎石，狗叫
最后压到 −3 dB 以下，别伤耳机。"""
import csv
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
SR, BEFORE = 48000, 1.5      # 炸之前留多少秒，跟 render.py 一致
EAR, RIGHT = np.array((-1.5, -16.5, 1.6)), np.array((1.0, 0, 0))
SOUND_SPEED = 343.0


def rows():
    with open(HERE / "sources.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch():
    RAW.mkdir(exist_ok=True)

    def one(row):
        target = RAW / f"{row['编号']}.wav"
        if not target.exists():
            part = target.with_suffix(".part")
            request = urllib.request.Request(row["下载"], headers={"User-Agent": "hometown-3d-fetch/1.0"})
            part.write_bytes(urllib.request.urlopen(request, timeout=180).read())
            part.replace(target)
        return row["编号"], row["用在"], target.stat().st_size / 1e6

    with ThreadPoolExecutor(4) as pool:
        for number, use, size in pool.map(one, rows()):
            print(f"{number}  {use}  {size:.1f} MB", flush=True)


class Mixer:
    def __init__(self, seconds, seed=8):
        from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

        self.butter, self.sosfilt, self.convolve, self.resample = butter, sosfilt, fftconvolve, resample_poly
        self.rng = np.random.default_rng(seed)
        self.n = int(seconds * SR)
        self.layers = {k: np.zeros((self.n + 4 * SR, 2)) for k in ("before", "blast", "debris", "far")}
        self.by_use = {}
        for row in rows():
            self.by_use.setdefault(row["用在"], []).append(row["编号"])

    def load(self, number, rate=1.0):
        """读一条，变成单声道 48k，响度顶到 1；rate 小于 1 是放慢，声音也跟着变低变大"""
        import soundfile

        x, sr = soundfile.read(RAW / f"{number}.wav", always_2d=True)
        x = x.mean(1) / (np.abs(x).max() + 1e-9)
        up, down = SR, int(sr * rate)
        g = np.gcd(up, down)
        x = self.resample(x, up // g, down // g)
        return x / (np.abs(x).max() + 1e-9)

    def band(self, x, low=None, high=None):
        for edge, kind in ((low, "highpass"), (high, "lowpass")):
            if edge:
                x = self.sosfilt(self.butter(2, min(edge, SR * 0.47), kind, fs=SR, output="sos"), x, axis=0)
        return x

    @staticmethod
    def fade(x, head=0.002, tail=0.1):
        x = x.copy()
        a, b = min(int(head * SR), len(x) // 2), min(int(tail * SR), len(x) // 2)
        x[:a] *= np.linspace(0, 1, a)
        x[len(x) - b:] *= np.linspace(1, 0, b)
        return x

    @staticmethod
    def from_hit(x, level=0.3):
        """掐掉响之前那段空白"""
        return x[max(0, int(np.argmax(np.abs(x) > level * np.abs(x).max())) - 100):]

    def put(self, layer, x, t, db=0.0, pan=0.0):
        i = int((t + BEFORE) * SR)
        if i < 0:
            x, i = x[-i:], 0
        bus = self.layers[layer]
        x = x[:max(0, len(bus) - i)]
        angle = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        bus[i:i + len(x)] += x[:, None] * 10 ** (db / 20) * 1.2 * np.array((np.cos(angle), np.sin(angle)))

    def looped(self, x, seconds):
        cross = int(min(0.5 * SR, len(x) // 3))
        ramp, y = np.sqrt(np.linspace(0, 1, cross)), x.copy()
        while len(y) < seconds * SR:
            y = np.concatenate([y[:-cross], y[-cross:] * ramp[::-1] + x[:cross] * ramp, x[cross:]])
        return y[:int(seconds * SR)]

    def pieces(self, use, level=0.15, length=0.32):
        """从一条录音里切出一粒一粒的响声"""
        out = []
        for number in self.by_use[use]:
            x = self.load(number)
            loud = np.sqrt(np.convolve(x**2, np.ones(240) / 240, "same"))
            i, gate = 0, max(level * loud.max(), 1.5 * np.median(loud))
            while i < len(loud) - 2400:
                if loud[i] > gate:
                    g = self.fade(x[max(0, i - 120):i + int(length * SR)], 0.001, length * 0.6)
                    out.append(g / (np.abs(g).max() + 1e-9))
                    i += int((length * 0.5 + 0.05) * SR)
                else:
                    i += 60
        return out

    def at_place(self, layer, x, t, where, db):
        """在院子里某个地方响：越远越小、越晚听见"""
        away = np.asarray(where) - EAR
        d = np.linalg.norm(away)
        self.put(layer, x, t + d / SOUND_SPEED, db - 20 * np.log10(max(1, d / 3)), float(np.clip(away @ RIGHT / (d + 0.3) * 0.9, -0.9, 0.9)))

    def stretch(self, x, low, high):
        s = self.rng.uniform(low, high)
        return np.interp(np.arange(0, len(x) - 1, s), np.arange(len(x)), x)


def debris(m, events, most=900):
    """碰撞表里挑最响的，12 毫秒里最多三声，不然糊成一片白噪声"""
    stones = m.pieces("砖石")
    events = events[(events[:, 0] > 0.15)]
    kept, crowd = [], {}
    for e in events[np.argsort(-events[:, 4])]:
        slot = int(e[0] / 0.012)
        if crowd.get(slot, 0) < 3:
            crowd[slot] = crowd.get(slot, 0) + 1
            kept.append(e)
        if len(kept) == most:
            break
    if not kept:
        return 0
    loud = np.percentile([e[4] for e in kept], 95)
    for e in kept:
        k = float(np.clip(e[4] / loud, 0.02, 1.6))
        big = 1.25 - 0.35 * min(1, k)      # 重的放慢一点，听着就大
        m.at_place("debris", m.band(m.stretch(stones[m.rng.integers(len(stones))], 0.72 * big, 1.25 * big), 60, 1800 + 9000 * min(1, k)), e[0], e[1:4], -1 + 15 * np.log10(k))
    return len(kept)


def glass_rain(m, folder, most=1100):
    """每片玻璃从半空变成贴地的那一刻，响一声"""
    path = Path(folder) / "parts.npz"
    if not path.exists():
        return 0
    p, bits = np.load(path), m.pieces("玻璃", 0.12, 0.22)
    i = np.where((p["ty"] == 1) & (p["sz"] > 0.010))[0]
    high = p["x"][:, i, 2] > 0.13
    frame, which = np.where(high[:-1] & ~high[1:] & (p["tm"][1:, None] > 0.1))
    for n in m.rng.permutation(len(frame))[:most]:
        j = i[which[n]]
        t = p["tm"][frame[n]] + m.rng.random() * (p["tm"][1] - p["tm"][0])
        m.at_place("debris", m.band(m.stretch(bits[m.rng.integers(len(bits))], 0.8, 1.7), 900), t, p["x"][frame[n] + 1, j], -8 + 12 * np.log10(p["sz"][j] / 0.03) + m.rng.normal(0, 2.5))
    return min(most, len(frame))


def blast(m, t=0.128):
    for number, db, pan, low in zip(m.by_use["爆响"], (1, -3, -2, -1), (0, -0.1, 0.1, 0), (30, None, 90, None)):
        m.put("blast", m.fade(m.band(m.from_hit(m.load(number)), low), 0.0005, 0.5), t, db, pan)
    m.put("blast", m.fade(m.band(m.from_hit(m.load(m.by_use["低频"][0])), 24, 160), 0.001, 0.6), t, 1.5)
    x = np.arange(int(1.3 * SR)) / SR      # 往下滑的一声低音：64 赫兹掉到 30
    m.put("blast", m.fade(np.sin(2 * np.pi * (30 * x + 34 * (1 - np.exp(-9 * x)) / 9)) * np.exp(-3.6 * x), 0.004, 0.2), t, -1)
    for number, at, rate, db, pan in ((m.by_use["楼板开裂"][0], 0.55, 0.30, -12, -0.3), (m.by_use["楼板开裂"][1], 0.72, 0.28, -14, -0.1), (m.by_use["木头断裂"][0], 0.95, 0.45, -11, -0.35)):
        m.put("debris", m.fade(m.band(m.from_hit(m.load(number, rate), 0.25)[:int(1.4 * SR)], 45, 1800), 0.01, 0.5), at, db, pan)      # 楼板撑不住之前先呻吟
    m.put("blast", m.fade(m.band(m.from_hit(m.load(m.by_use["垮塌轰隆"][0])), 28, 2600), 0.02, 3.0), 0.16, -4)
    for number, at, rate, db, pan in zip(m.by_use["砖石"] * 2, (1.45, 1.75, 2.35, 2.1, 2.9, 3.25), (0.62, 0.55, 0.5, 0.7, 0.48, 0.55), (-1, -2, -1, -3, -2, -3), (-0.35, -0.3, 0.1, -0.1, 0.3, 0.35)):
        m.put("debris", m.fade(m.band(m.from_hit(m.load(number, rate))[:int(3.2 * SR)], 35, 6500), 0.02, 1.4), at, db, pan)


def ears(m, x, t):
    """爆响之后 0.16 秒起高频掉光，五秒慢慢回来；加一点耳鸣"""
    steps = [m.band(x, None, c) for c in (320, 900, 2200, 5200)] + [x]
    open_ = np.clip((t - 0.42) / 5, 0, 1) ** 0.9 * 4
    open_ = np.where(t < 0.42, np.clip(4 - (t - 0.16) / 0.26 * 4, 0, 4), open_)
    y = sum(s * np.clip(1 - np.abs(open_ - i), 0, 1)[:, None] for i, s in enumerate(steps))
    ring = sum(k * np.sin(2 * np.pi * f * t + p) for f, k, p in ((4130, 0.5, 0), (4138, 0.35, 1), (6270, 0.28, 2)))
    return y + (ring * np.where(t < 0.16, 0, np.minimum(1, (t - 0.16) / 0.35) * np.exp(-np.maximum(0, t - 0.6) / 3)) * 0.026)[:, None]


def limit(x, ceiling):
    from scipy.ndimage import maximum_filter1d

    peak = maximum_filter1d(np.abs(x).max(1), int(0.008 * SR))
    want, gain, g, back = np.minimum(1, ceiling / (peak + 1e-9)), np.empty(len(x)), 1.0, np.exp(-48 / (0.18 * SR))
    for i in range(0, len(x), 48):
        g = min(want[i:i + 48].min(), 1 - (1 - g) * back)
        gain[i:i + 48] = g
    k = int(0.004 * SR)
    return x * np.convolve(np.pad(gain, k, "edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")[:, None]


def mix(rigid, smoke, out):
    import soundfile

    r = np.load(rigid)
    seconds = BEFORE + (len(r["P"]) - 1) / float(r["fps"])
    m = Mixer(seconds)
    m.put("before", m.fade(m.band(m.looped(m.load(m.by_use["夜里的底噪"][0]), seconds), 60, 6000), 0.3, 0.3), -BEFORE, -30)
    blast(m)
    print("碎块", debris(m, r["ev"]), "声，玻璃", glass_rain(m, smoke), "声")
    after = max(1.0, seconds - BEFORE - 3)
    for use, at, db, pan, low, high in (("大火闷响", 2.5, -23, -0.2, 45, 2600), ("余火噼啪", 3.0, -29, -0.2, 700, 9000)):
        m.put("far", m.fade(m.band(m.looped(m.load(m.by_use[use][0]), after), low, high), 1.5, 1.0), at, db, pan)
    for use, at, db, pan in (("狗叫", 5.5, -33, -0.7), ("远处狗叫", 6.8, -31, 0.5)):
        m.put("far", m.fade(m.band(m.load(m.by_use[use][0])[:5 * SR], 250, 2200), 0.05, 0.4), at, db, pan)

    t = np.arange(m.n + 4 * SR) / SR - BEFORE
    tail = m.rng.normal(0, 1, (int(2.6 * SR), 2)) * np.exp(-np.linspace(0, 6.9, int(2.6 * SR)))[:, None]      # 院子的回声
    tail = m.band(tail, 60, 2600)
    tail /= np.sqrt((tail**2).sum(0))
    loud = m.layers["blast"] + m.layers["debris"] * 0.8
    echo = np.stack([m.convolve(loud[:, i], tail[:, i])[:len(loud)] for i in (0, 1)], 1)
    hush = np.where(t < -0.17, 1.0, np.where(t < 0.085, 0.04, 0.0))[:, None]
    x = ears(m, m.layers["before"] * hush + m.layers["blast"] + m.layers["debris"] + echo * 0.6 + m.layers["far"], t)[:m.n]
    x = limit(np.tanh(m.band(x, 26) * 0.95) / 1.05, 10 ** (-3 / 20))
    x[-int(0.35 * SR):] *= np.linspace(1, 0, int(0.35 * SR))[:, None]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(out, x, SR, subtype="PCM_24")
    print("写好", out, f"{len(x) / SR:.1f} 秒，最响 {20 * np.log10(np.abs(x).max()):.1f} dB")


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"]:
        fetch()
    elif sys.argv[1:2] == ["mix"] and len(sys.argv) == 5:
        mix(*sys.argv[2:])
    else:
        sys.exit(__doc__)
