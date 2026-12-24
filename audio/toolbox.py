"""声音的基本工具：读写、滤波、均衡、响度、去底噪、铺长、阵风曲线。只依赖 numpy、scipy、soundfile、pyloudnorm。

约定：采样率一律 48 kHz；单声道是 (n,) 的 float32，立体声是 (n, 2)；频率单位赫兹，时间单位秒。
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile
from scipy import fft, ndimage, signal

RATE = 48000
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


# ---------------------------------------------------------------- 分贝和过渡
def gain(d):
    """分贝 -> 倍数"""
    return np.power(10.0, np.asarray(d, dtype=float) / 20)


def decibel(a, floor=1e-9):
    """倍数 -> 分贝"""
    return 20 * np.log10(np.maximum(np.abs(a), floor))


def glide(x, a, b):
    """x 从 a 走到 b 的过程里，由 0 平滑变成 1。a 可以比 b 大。"""
    part = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * part)


# ---------------------------------------------------------------- 读
def read(path, start=0.0, stop=None, stereo=False):
    """读一段录音，去直流，转成 48 kHz。stereo=False 时混成单声道。"""
    with soundfile.SoundFile(str(path)) as f:
        native = f.samplerate
        f.seek(int(start * native))
        count = -1 if stop is None else int((stop - start) * native)
        data = f.read(count, dtype="float32", always_2d=True)
    data = data - data.mean(axis=0)
    if native != RATE:
        ratio = Fraction(RATE, native)
        data = signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=0)
    data = data if stereo else data.mean(axis=1)
    return data.astype(np.float32)


# ---------------------------------------------------------------- 滤波和均衡（都不改变相位，对得准的声音不会被挪动）
def cut(x, low=None, high=None, order=2):
    """低切到 low，高切到 high，哪个不要就不写"""
    for edge, kind in ((low, "highpass"), (high, "lowpass")):
        if edge:
            sections = signal.butter(order, edge, kind, fs=RATE, output="sos")
            x = signal.sosfiltfilt(sections, x, axis=0)
    return np.asarray(x, dtype=np.float32)


def shape_spectrum(x, curve):
    """在频域里按 curve(频率数组) 给的倍数改频谱"""
    n = len(x)
    size = fft.next_fast_len(n + RATE // 4, real=True)
    weights = curve(fft.rfftfreq(size, 1 / RATE))
    if x.ndim == 2:
        weights = weights[:, None]
    y = fft.irfft(fft.rfft(x, size, axis=0) * weights, size, axis=0)
    return y[:n].astype(np.float32)


def tone(x, points):
    """均衡：points 是 {频率: 分贝}，中间按对数频率连线"""
    hz = np.log2(np.array(sorted(points), dtype=float))
    db = np.array([points[k] for k in sorted(points)], dtype=float)
    return shape_spectrum(x, lambda f: gain(np.interp(np.log2(np.maximum(f, 1.0)), hz, db)))


def remove_hum(x, tones, width=12, depth=24):
    """把几根持续的单音（工厂、变压器的嗡声）压下去"""
    def curve(f):
        dip = np.zeros_like(f)
        for t in tones:
            dip = np.maximum(dip, 1 / (1 + ((f - t) / width) ** 6))
        return gain(-depth * dip)
    return shape_spectrum(x, curve)


# ---------------------------------------------------------------- 响度
_stages = [(f.b * f.passband_gain, f.a) for f in pyloudnorm.Meter(RATE)._filters.values()]


def weighted(x):
    """BS.1770 的听感加权，系数直接用 pyloudnorm 里的"""
    for b, a in _stages:
        x = signal.lfilter(b, a, x, axis=0)
    return x


def running_level(x, seconds):
    """每个样本附近 seconds 秒里的有效值（两次滑动平均，窗口是个三角形）"""
    power = np.square(np.asarray(x, dtype=float))
    if power.ndim == 2:
        power = power.mean(axis=1)
    width = max(3, int(seconds * RATE / 2))
    for _ in range(2):
        power = ndimage.uniform_filter1d(power, width, mode="constant")
    return np.sqrt(np.maximum(power, 0) + 1e-16)


def as_bed(x):
    """连续的声音：整段的加权响度调成 1"""
    return (x / np.sqrt(np.mean(np.square(weighted(x))) + 1e-16)).astype(np.float32)


def as_event(x, seconds=0.05):
    """一下一下的声音：最响的那 50 毫秒调成 1"""
    room = np.pad(x, RATE // 20)
    return (x / (running_level(weighted(room), seconds).max() + 1e-12)).astype(np.float32)


def lufs(x):
    return pyloudnorm.Meter(RATE).integrated_loudness(np.asarray(x, dtype=float))


# ---------------------------------------------------------------- 剪接
def fade(x, head=0.004, tail=0.03):
    x = np.array(x, dtype=np.float32)
    for seconds, side in ((head, 0), (tail, 1)):
        n = min(int(seconds * RATE), len(x) // 2)
        if n < 1:
            continue
        slope = glide(np.arange(n), 0, n).astype(np.float32)
        if x.ndim == 2:
            slope = slope[:, None]
        if side == 0:
            x[:n] *= slope
        else:
            x[-n:] *= slope[::-1]
    return x


def drop_in(track, piece, at, level=1.0):
    """把 piece 叠到 track 的第 at 个样本处，超出两头的部分扔掉"""
    a, b = max(0, at), min(len(track), at + len(piece))
    if b > a:
        track[a:b] += piece[a - at:b - at] * level


def _with_slopes(piece, lap):
    piece = np.array(piece, dtype=np.float32)
    slope = np.sin(np.linspace(0, np.pi / 2, lap)).astype(np.float32)
    piece[:lap] *= slope
    piece[-lap:] *= slope[::-1]
    return piece


def tile(x, skip, length, overlap=2.0):
    """把一段录音一块接一块铺满 length 个样本，接头处等功率叠 overlap 秒；从录音的第 skip 秒听起"""
    lap = int(min(overlap * RATE, len(x) // 3))
    stride = len(x) - lap
    block = _with_slopes(x, lap)
    track = np.zeros(length, np.float32)
    first = -(int(skip * RATE) % stride)
    for at in range(first - stride, length, stride):
        drop_in(track, block, at)
    return track


def sprinkle(x, skip, length, shortest=0.9, longest=2.1, overlap=0.22, seed=0):
    """短素材铺很久会听出循环。树叶、火、水汽这种沙沙声，改成随机抓一小片一小片接起来。"""
    rng = np.random.default_rng(seed + int(skip * 1000))
    lap = int(overlap * RATE)
    track = np.zeros(length, np.float32)
    at, previous = 0, None
    while at < length:
        size = min(int(rng.uniform(shortest, longest) * RATE) + lap, len(x) - 1)
        spots = rng.integers(0, len(x) - size, 8)
        if previous is not None:                       # 挑一处离上一片最远的，免得挨着重复
            spots = sorted(spots, key=lambda s: -min(abs(int(s) - previous), RATE))
        previous = int(spots[0])
        drop_in(track, _with_slopes(x[previous:previous + size], lap), at)
        at += size - lap
    return track


# ---------------------------------------------------------------- 去底噪
def denoise(x, depth=18, margin=9, quantile=0.25, window=1024):
    """维纳式去底噪：每个频率取较安静的时刻当底噪，比底噪高得不多的格子最多压 depth 分贝"""
    frames = signal.ShortTimeFFT(signal.windows.hann(window, sym=False), hop=window // 4, fs=RATE)
    spectrum = frames.stft(np.asarray(x, dtype=float))
    power = np.square(np.abs(spectrum))
    floor = np.quantile(power, quantile, axis=1, keepdims=True) * gain(margin) ** 2
    keep = np.square(power / (power + floor + 1e-20))
    keep = ndimage.gaussian_filter(keep, (0.8, 1.0))
    y = frames.istft(spectrum * np.maximum(keep, gain(-depth)), k1=len(x))
    return y.astype(np.float32)


# ---------------------------------------------------------------- 阵风：跟柿子树用同一条噪声曲线
# Blender 噪声节点的一维 Perlin 噪声和它用的 Jenkins 哈希，按 Cycles（Apache-2.0）里的算法用 numpy 写的，
# 这样声音里的一阵风和画面里树叶的一阵风逐点对得上。
def _scramble(key):
    word = np.uint64(0xFFFFFFFF)

    def roll(v, k):
        return ((v << np.uint64(k)) | (v >> np.uint64(32 - k))) & word

    base = np.uint64((0xDEADBEEF + (1 << 2) + 13) & 0xFFFFFFFF)
    b = np.full(np.shape(key), base)
    c = b.copy()
    a = (b + (np.asarray(key, np.int64) & 0xFFFFFFFF).astype(np.uint64)) & word
    for step, shift in zip("cabcabc", (14, 11, 25, 16, 4, 14, 24)):
        if step == "c":
            c = ((c ^ b) - roll(b, shift)) & word
        elif step == "a":
            a = ((a ^ c) - roll(c, shift)) & word
        else:
            b = ((b ^ a) - roll(a, shift)) & word
    return c


def _slope(cell, offset):
    h = (_scramble(cell) & np.uint64(15)).astype(int)
    return np.where(h & 8, -1.0, 1.0) * (1 + (h & 7)) * offset


def perlin(p):
    cell = np.floor(p)
    f = p - cell
    cell = cell.astype(np.int64)
    blend = f ** 3 * (f * (f * 6 - 15) + 10)
    left, right = _slope(cell, f), _slope(cell + 1, f - 1)
    return 0.25 * (left + (right - left) * blend)


def cloud_noise(p, detail=1.5, roughness=0.55, lacunarity=2.0):
    """Blender 噪声节点的分形叠加（归一化到 0–1），detail 可以带小数"""
    p = np.asarray(p, dtype=float)
    whole = int(detail)
    total, weight, amp, freq = np.zeros_like(p), 0.0, 1.0, 1.0
    for _ in range(whole + 1):
        total = total + amp * perlin(p * freq)
        weight += amp
        amp, freq = amp * roughness, freq * lacunarity
    lower = 0.5 + 0.5 * total / weight
    rest = detail - whole
    if rest <= 0:
        return lower
    upper = 0.5 + 0.5 * (total + amp * perlin(p * freq)) / (weight + amp)
    return lower + (upper - lower) * rest
