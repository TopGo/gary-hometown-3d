#!/usr/bin/env python3
"""查闪：一帧亮一帧暗，眼睛很敏感，单看静帧又看不出来。python tools/flick.py out/walk.mp4

把画面切成小格，看每格亮度「前一帧、这一帧、后一帧」是不是突然跳了一下又跳回去。
镜头转得快的那几帧，亮的屏幕从格子里扫过去，本来就会跳得很大，不算闪。要看的是镜头慢的时候：
整帧跳变超过 2，或者同一个格子连着几帧来回跳，就去看原图，多半是采样不够，或者自适应采样没关。"""
import sys

import cv2
import numpy as np

video, frames = cv2.VideoCapture(sys.argv[1]), []
while True:
    ok, frame = video.read()
    if not ok:
        break
    frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype("f4"))
x = np.array(frames)
jump = lambda a: np.abs(a[2:] - 2 * a[1:-1] + a[:-2])
whole = x.mean((1, 2))
print(f"{len(x)} 帧，整帧亮度 {whole.min():.0f} 到 {whole.max():.0f}，整帧最大跳变 {jump(whole).max():.2f}，在第 {int(jump(whole).argmax()) + 2} 帧")
cells = jump(x.reshape(len(x), 9, 10, 16, 10).mean((2, 4)))
print(f"小格跳变 99 分位 {np.percentile(cells, 99):.2f}")
for f, r, c in zip(*np.unravel_index(np.argsort(-cells.ravel())[:6], cells.shape)):
    print(f"  第 {f + 2} 帧  第 {r + 1} 行第 {c + 1} 列  跳了 {cells[f, r, c]:.1f}")
