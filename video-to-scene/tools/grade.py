#!/usr/bin/env python3
"""调色：渲出来的线性 EXR → 像相机拍的 jpg、mp4。

  python tools/grade.py still out/a.exr out/a.jpg --set cafe --cam s1_cafe [--ev 0.3] [--match examples/cafe_ai.jpg]
  python tools/grade.py film  out/walk out/walk.mp4 --set cafe --fps 24 [--key 0.38]

做的事按顺序：白平衡、很轻的泛光、暗角、胶片感曲线、饱和、一点锐化和颗粒。
--key    成片平均多亮（0–1），机位写了就用机位的；--match 直接对到一张参考图的平均亮度
每处场景自己的口味写在 scene/<处>/look.json：wb 白平衡，sat 饱和，white 比中灰亮几档算白（越小高光越开），lift 抬黑。
整条片子的曝光是慢慢跟的，像手机，不会一帧亮一帧暗。"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import exr

LUMA = np.array([0.2126, 0.7152, 0.0722], "f4")
LOOK = {}


def luma(x):
    return (x @ LUMA)[..., None]


def smoothstep(t):
    return t * t * (3 - 2 * t)


def curve(x):
    """对数空间的 S 曲线。中灰 0.18 落在 0.42 上下，高光慢慢滚下来，越亮越往白里褪"""
    grey = np.maximum(luma(x), 1e-6)
    hot = np.clip((np.log2(grey / 0.18) - 1.8) / 4.2, 0, 1) ** 1.5
    stops = np.log2(np.maximum(x + (grey - x) * hot * 0.55, 1e-6) / 0.18)
    white = LOOK.get("white", 3.5)
    if white != 3.5:      # 只改亮部的斜率，暗部不动
        stops = stops + (4.5 / (white + 1) - 1) * 0.4 * np.logaddexp(0, (stops + 1) / 0.4)
    t = np.clip((stops + 7) / 10.5, 0, 1)
    t = t * 0.26 + smoothstep(t) * 0.74
    y = np.clip((t - 0.035) / 0.95, 0, 1) ** 1.28
    grey = luma(y)
    return np.clip(grey + (y - grey) * (0.62 + 0.50 * smoothstep(np.clip(grey / 0.30, 0, 1))), 0, 1)


def bloom(x, amount=0.045):
    h, w = x.shape[:2]
    small = cv2.resize(np.minimum(x, 12.0), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = sum(a * cv2.GaussianBlur(small, (0, 0), r * w / 1920) for a, r in ((0.6, 5), (0.3, 16), (0.1, 45)))
    return x * (1 - amount) + cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR) * amount


def finish(x, gain, seed=0, grain=0.011):
    h, w = x.shape[:2]
    x = np.nan_to_num(x).astype("f4") * np.array(LOOK.get("wb", [1, 1, 1]), "f4")
    x = bloom(x * gain)
    yy, xx = np.mgrid[0:h, 0:w].astype("f4")
    edge = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w * w / 4 + h * h / 4)
    y = curve(x * (1 - 0.22 * edge)[..., None]).astype("f4")
    y = np.clip(luma(y) * (1 - LOOK.get("sat", 1.0)) + y * LOOK.get("sat", 1.0), 0, 1).astype("f4")
    y = y + (y - cv2.GaussianBlur(y, (0, 0), 1.1 * w / 1920)) * 0.28
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(h, w, 1)).astype("f4") * 0.75 + rng.normal(size=(h, w, 3)).astype("f4") * 0.4
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
    strength = grain * 1.8 * (1.15 - np.clip(y @ LUMA, 0, 1))[..., None]      # 暗处颗粒重一点
    lift = LOOK.get("lift", 0.0)
    return np.clip(y * (1 - lift) + lift + noise * strength, 0, 1)


def auto_gain(x, key):
    """二分找曝光，让调完色的平均亮度正好是 key"""
    small, lo, hi = np.nan_to_num(x)[::6, ::6], 1e-4, 1e4
    for _ in range(36):
        gain = (lo * hi) ** 0.5
        if float(np.mean(curve(small * gain) @ LUMA)) < key:
            lo = gain
        else:
            hi = gain
    return gain


def to_bgr8(y):
    return (y[..., ::-1] * 255 + 0.5).astype("u1")


def still(a):
    x = exr.read(a.source)
    key = float(np.mean(cv2.cvtColor(cv2.imread(a.match), cv2.COLOR_BGR2GRAY)) / 255) if a.match else a.key
    img = to_bgr8(finish(x, auto_gain(x, key) * 2**a.ev, 1))
    Path(a.out).resolve().parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("图", a.out)
    if a.match:
        h, w = img.shape[:2]
        side = str(Path(a.out).with_suffix("")) + "_side.jpg"
        cv2.imwrite(side, np.hstack([cv2.resize(cv2.imread(a.match), (w, h), interpolation=cv2.INTER_AREA), img]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("并排", side, "左：AI 画面  右：三维")


def exposure_track(files, key, fps, settle=0.9, follow=0.75):
    """隔六帧测一次光，抹平 settle 秒；follow 是跟得有多紧，1 是每个地方都一样亮，0 是全程锁死"""
    marks = list(range(0, len(files), 6))
    with ThreadPoolExecutor(3) as pool:
        measured = np.log(list(pool.map(lambda i: auto_gain(exr.read(files[i]), key), marks)))
    track = np.interp(np.arange(len(files)), marks, measured)
    s = fps * settle
    kernel = np.exp(-0.5 * (np.arange(-int(3 * s), int(3 * s) + 1) / s) ** 2)
    kernel /= kernel.sum()
    track = np.convolve(np.pad(track, len(kernel) // 2, mode="edge"), kernel, "valid")
    return np.exp(track.mean() + (track - track.mean()) * follow)


def film(a):
    files = sorted(glob.glob(os.path.join(a.source, "*.exr")))
    if not files:
        sys.exit(f"{a.source} 里没有 EXR")
    gains = exposure_track(files, a.key, a.fps) * 2**a.ev
    h, w = exr.read(files[0]).shape[:2]
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-",
               "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    with ThreadPoolExecutor(3) as pool:
        for start in range(0, len(files), 12):
            batch = range(start, min(len(files), start + 12))
            for img in pool.map(lambda i: to_bgr8(finish(exr.read(files[i]), gains[i], i)), batch):
                encoder.stdin.write(img.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        sys.exit("ffmpeg 没压成")
    print("视频", a.out, len(files), "帧")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("still", "film"))
    ap.add_argument("source")
    ap.add_argument("out")
    for name in ("set", "cam", "match"):
        ap.add_argument("--" + name, default="")
    ap.add_argument("--key", type=float)
    ap.add_argument("--ev", type=float, default=0.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--crf", type=int, default=17)
    a = ap.parse_args()
    if a.set:
        place = ROOT / "scene" / a.set
        if (place / "look.json").exists():
            LOOK.update(json.load(open(place / "look.json", encoding="utf-8")))
        cam = json.load(open(place / "cams.json", encoding="utf-8")).get(a.cam, {})
        LOOK.update(cam.get("look_extra", {}))      # 个别机位要单独调，就写在机位里
        a.key = a.key or cam.get("key")
        if not a.match and not a.key and cam.get("still") and a.what == "still":
            a.match = str(ROOT / cam["still"])
    a.key = a.key or 0.40
    (still if a.what == "still" else film)(a)


if __name__ == "__main__":
    main()
