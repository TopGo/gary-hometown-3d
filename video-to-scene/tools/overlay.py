#!/usr/bin/env python3
"""把坐标表的线框叠到 AI 画面上，看机位和尺寸对不对。

  python tools/overlay.py cafe s1_cafe                         用 cams.json 里的机位
  python tools/overlay.py cafe s1_cafe p=.8,1.0,1.1 fov=60     临时改几个数试试，不存
  python tools/overlay.py cafe s1_cafe --out out/x.jpg

黄线：屋子  青线：门窗  绿线：柱子、梁  橙线：家具。线跟画面里的边重合就是对上了。"""
import importlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]
import pinhole

NEAR = 0.05


def draw_line(img, cam, a, b, color, thick):
    a, b = pinhole.to_camera(cam, [a, b])
    if a[2] < NEAR and b[2] < NEAR:
        return
    if a[2] < NEAR:
        a = a + (b - a) * (NEAR - a[2]) / (b[2] - a[2])
    if b[2] < NEAR:
        b = b + (a - b) * (NEAR - b[2]) / (a[2] - b[2])
    h, w = img.shape[:2]
    f = w / 2 / np.tan(np.radians(cam["fov"]) / 2)
    ends = [(int(np.clip(w / 2 + f * q[0] / q[2], -9000, 9000)), int(np.clip(h / 2 - f * q[1] / q[2], -9000, 9000))) for q in (a, b)]
    cv2.line(img, *ends, color, thick, cv2.LINE_AA)


def draw_box(img, cam, box, color, thick=1, name=None):
    lo, hi = box[:3], box[3:]
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    for i in range(8):
        for j in range(i + 1, 8):
            if sum(corners[i][k] != corners[j][k] for k in range(3)) == 1:
                draw_line(img, cam, corners[i], corners[j], color, thick)
    middle = np.add(lo, hi) / 2
    if name and pinhole.to_camera(cam, [middle])[0, 2] > 0.2:
        x, y = pinhole.to_pixels(cam, [middle], img.shape[1::-1])[0]
        if 0 < x < img.shape[1] and 0 < y < img.shape[0]:
            cv2.putText(img, name, (int(x), int(y)), 0, 0.42, color, 1, cv2.LINE_AA)


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    place, name = args[:2]
    cam = json.load(open(ROOT / f"scene/{place}/cams.json", encoding="utf-8"))[name]
    for item in args[2:]:
        key, value = item.split("=")
        cam[key] = [float(v) for v in value.split(",")] if "," in value else float(value)
    table = importlib.import_module(place + ".blocks")

    img = cv2.imread(str(ROOT / cam["still"]))
    img = (cv2.resize(img, (1280, 1280 * img.shape[0] // img.shape[1]), interpolation=cv2.INTER_AREA) * 0.75).astype("u1")
    for room in table.ROOMS:
        draw_box(img, cam, room, (0, 235, 255), 2)
    for key, box in table.OPEN.items():
        draw_box(img, cam, box, (255, 255, 0), 2, key)
    for key in ("beam", "col"):
        if key in table.SHELL:
            draw_box(img, cam, table.SHELL[key], (120, 255, 120), 2, key)
    for key, (box, states) in table.FURN.items():
        if cam["state"] in states.split():
            draw_box(img, cam, box, (0, 160, 255), 1, key)
    out = Path(out or ROOT / f"out/overlay_{name}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(out, {k: cam[k] for k in ("p", "look", "fov")})


if __name__ == "__main__":
    main()
