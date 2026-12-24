"""EXR 序列 → 快速预览 mp4（自动曝光带延迟）。quickvid.py <exr目录> out.mp4 [fps]"""
import sys, os, glob, subprocess, re; sys.path.insert(0, os.path.dirname(__file__))
import exr, numpy as np
from concurrent.futures import ThreadPoolExecutor
d, out = sys.argv[1], sys.argv[2]; fps = sys.argv[3] if len(sys.argv) > 3 else '15'; fs = sorted(glob.glob(d + '/*.exr')); X = list(ThreadPoolExecutor(4).map(lambda f: exr.read(f, 'f2'), fs)); H, W = X[0].shape[:2]
yy, xx = np.mgrid[0:H, 0:W]; w = np.exp(-(((xx / W - .5) / .33) ** 2 + ((yy / H - .52) / .33) ** 2)) + .15; w /= w.sum(); L = np.array([.2126, .7152, .0722])
ev = np.array([np.sum(np.log(np.clip(x.astype('f4') @ L, 2e-3, 6)) * w) for x in X]); a = 1 - np.exp(-1 / (float(fps) * .35)); s = ev[0]; E = []
for e in ev: s += a * (e - s); E.append(s)
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', fps, '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
for x, e in zip(X, E):
    x = x.astype('f4') * .19 / np.exp(e); y = np.clip((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0, 1) ** (1 / 2.2); p.stdin.write((y * 255 + .5).astype('u1').tobytes())
p.stdin.close(); p.wait(); print(out, len(fs), 'frames')
