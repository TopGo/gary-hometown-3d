"""把 .blend 里的帧一张张渲成 EXR，已经有的跳过，所以断了重跑就接着渲。由 ./v2s render 调用。

  ./v2s render out/cafe_walk.blend out/walk 1-240 [--res 1920x1080] [--spp 128]
  帧号可以写 1-240、1-240:10（隔十帧）、1,60,120

长片别在自己电脑上渲：把这个 .blend 交给仓库根目录的 cloud/，拆到几台显卡上（见 docs/云渲染.md）。"""
import argparse
import os
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]
ap = argparse.ArgumentParser(prog="./v2s render", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("blend")
ap.add_argument("folder")
ap.add_argument("frames")
ap.add_argument("--res", default="960x540")
ap.add_argument("--spp", type=int, default=64)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])


def numbers(text):
    if "," in text:
        return [int(x) for x in text.split(",")]
    span, _, step = text.partition(":")
    first, _, final = span.partition("-")
    return list(range(int(first), int(final or first) + 1, int(step or 1)))


bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
import assemble as A

A.gpu()
scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = map(int, a.res.split("x"))
scene.cycles.samples = a.spp
scene.cycles.use_adaptive_sampling = False      # 开着的话暗处会提前收工，一帧亮一帧暗
scene.render.image_settings.file_format, scene.render.image_settings.color_depth = "OPEN_EXR", "16"
scene.render.use_persistent_data = True
folder = Path(a.folder).resolve()
folder.mkdir(parents=True, exist_ok=True)
for n in numbers(a.frames):
    done = folder / f"f{n:05d}.exr"
    if done.exists():
        continue
    t = time.time()
    scene.frame_set(n)
    scene.cycles.seed = n
    part = folder / f".part_{n:05d}.exr"
    scene.render.filepath = str(part)
    bpy.ops.render.render(write_still=True)
    part.replace(done)
    print(f"FRAME {n} {time.time() - t:.1f}s", flush=True)
