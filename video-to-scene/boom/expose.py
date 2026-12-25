#!/usr/bin/env python3
"""爆炸那段的曝光和调色：像眼睛和手机一样慢半拍。炸的那几帧冲白，压下来，灯灭了再慢慢适应黑。

  python boom/expose.py out/boom/frames out/boom/boom.mp4            一整段压成视频（帧号要连着）
  python boom/expose.py out/boom/frames out/boom/look --only 38,62   只看几帧，出 jpg；前面的帧也会过一遍，曝光才对"""
import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import exr

FPS, BEFORE = 24, 1.5
LUMA = np.array((0.2126, 0.7152, 0.0722), "f4")
TINT = np.array((0.95, 0.99, 1.09), "f4")      # 夜里偏一点冷
KEY, BRIGHTEST, DARKEST = 0.30, 2.6, -2.4      # 目标亮度；最多提亮、压暗几档
DOWN, UP = 0.055, 0.42                          # 压暗只要 0.055 秒，提亮要慢得多


def wanted(x, t):
    """这一帧想要的曝光（档），中间看得重一点"""
    small = np.minimum(cv2.resize(x, (96, 54), interpolation=cv2.INTER_AREA) @ LUMA, 60)
    w = np.exp(-(np.linspace(-1, 1, 96)[None] ** 2 + np.linspace(-1, 1, 54)[:, None] ** 2) * 0.8)
    stops = float(np.clip(math.log2(KEY / max(float((small * w).sum() / w.sum()), 1e-5)), DARKEST, BRIGHTEST))
    if t > 0.3:      # 灯全灭了，眼睛慢慢适应黑
        stops = min(stops + 1.1 * min(1, (t - 0.3) / 0.8), BRIGHTEST + 0.75 * min(1, (t - 0.3) / 1.2))
    return stops


def film(x):
    x = np.maximum(x, 0)
    y = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-9), 1 / 2.4) - 0.055)


def finish(x, stops, t, rng):
    h, w = x.shape[:2]
    y = x * 2**stops * TINT
    hot = cv2.resize(np.clip(y - 1.1, 0, 14), (w // 2, h // 2), interpolation=cv2.INTER_AREA)      # 过曝的地方往外溢一圈光
    for size, k in ((w / 640, 0.30), (w / 170, 0.16), (w / 48, 0.075), (w / 14, 0.030)):
        y = y + k * cv2.resize(cv2.GaussianBlur(hot, (0, 0), size / 2), (w, h))
    y[..., 1] *= 1 - 0.13 * np.clip((y.max(-1) - 0.8) / 4, 0, 1)      # 火过曝了别发绿
    if t > 0.12:      # 灰糊上来：远处发白发黄，几秒散
        veil = 0.019 * min(1, (t - 0.12) / 0.5) * (0.35 + 0.65 * math.exp(-max(0, t - 1.2) / 3.5))
        y = y * (1 - 3 * veil) + veil * np.array((1.0, 0.90, 0.78), "f4") * (0.25 + min(1.2, float(y.mean())))
    split = 1.8e-3 * math.exp(-max(0, t) / 0.25) * (t > 0) + 2.5e-4      # 冲击那一下红蓝错开一点
    zoom = lambda s: cv2.warpAffine(y, np.float32([[1 + s, 0, -s * w / 2], [0, 1 + s, -s * h / 2]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    y = np.stack([zoom(split)[..., 0], y[..., 1], zoom(-split)[..., 2]], -1)
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-h / w, h / w, h))
    y = y * (1 - 0.26 * (xx**2 + yy**2) ** 1.1)[..., None].astype("f4")
    grey = (y @ LUMA)[..., None]
    z = film(y * 0.85 + grey * 0.15)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype("f4"), (0, 0), max(0.45, w / 2600))
    z = z + (grain * (0.010 + 0.020 * np.exp(-(((z @ LUMA) - 0.28) / 0.25) ** 2)))[..., None]
    return (np.clip(z, 0, 1) * 255 + rng.random((h, w, 1))).clip(0, 255).astype("u1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--ev", type=float, default=0.0)
    a = ap.parse_args()
    files = sorted(Path(a.frames).glob("f*.exr"))
    if not files:
        sys.exit(f"{a.frames} 里没有 EXR")
    only = {int(n) for n in a.only.split(",") if n}
    still = bool(only) or not a.out.endswith(".mp4")
    stops, before, encoder, rng = BRIGHTEST, None, None, np.random.default_rng(5)
    for path in files:
        n = int(re.search(r"f(\d+)", path.name).group(1))
        x = np.nan_to_num(exr.read(path), posinf=500.0).clip(0, 500)
        t = (n - 1) / FPS - BEFORE
        goal, passed = wanted(x, t), (n - before if before else 1) / FPS
        stops += (goal - stops) * (1 - math.exp(-passed / (DOWN if goal < stops else UP)))
        before = n
        if only and n not in only:
            continue
        img = finish(x, stops + a.ev, t, rng)
        if still:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(a.out) / f"{n:05d}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
            continue
        if encoder is None:
            h, w = img.shape[:2]
            encoder = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        encoder.stdin.write(img.tobytes())
    if encoder:
        encoder.stdin.close()
        if encoder.wait():
            sys.exit("ffmpeg 没压成")
    print("好了", a.out)


if __name__ == "__main__":
    main()
