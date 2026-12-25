"""在 Blender 里搭一处场景，渲一张。由 ./v2s preview 调用。

  --set cafe            哪一处（scene/ 下的文件夹名）
  --cam s1_cafe         cams.json 里的机位；也可以直接写坐标 --cam 1.7,5.2,1.6 --look 1.2,2.2,1.0 --fov 68
  --light eve           哪种光；--mods room,seats 只搭这几个模块；--mods block 只看方块粗模
  --res 640x360 --spp 32
  --clay                素模，只看形体
  --stats               打印面数和贴图量
  --save out/x.blend    顺便存一份工程"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]
import assemble as A

# 坐标会以负号开头，argparse 会当成参数名，先粘成 --cam=-1,2,3
raw, argv, i = sys.argv[sys.argv.index("--") + 1:], [], 0
while i < len(raw):
    if raw[i] in ("--cam", "--look", "--ev", "--roll") and i + 1 < len(raw):
        argv.append(f"{raw[i]}={raw[i + 1]}")
        i += 2
    else:
        argv.append(raw[i])
        i += 1
ap = argparse.ArgumentParser(prog="./v2s preview", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name, default in (("set", "cafe"), ("cam", "s1_cafe"), ("look", ""), ("state", ""), ("light", ""), ("mods", ""), ("res", "960x540"), ("save", ""), ("exr", "")):
    ap.add_argument("--" + name, default=default)
for name in ("fov", "roll", "fstop", "focus"):
    ap.add_argument("--" + name, type=float)
ap.add_argument("--spp", type=int, default=64)
ap.add_argument("--clay", action="store_true")
ap.add_argument("--stats", action="store_true")
a, _ = ap.parse_known_args(argv)


def numbers(text):
    return [float(x) for x in text.split(",")]


cam = {"state": "day", "light": "eve", "fov": 65}
if "," in a.cam:
    cam["p"] = numbers(a.cam)
else:
    cam.update(A.cams(a.set)[a.cam])
if a.look:
    cam["look"] = numbers(a.look)
cam.update({k: v for k in ("fov", "roll", "fstop", "focus") if (v := getattr(a, k)) is not None})
state, light = a.state or cam["state"], a.light or cam["light"]
print("NOTE", a.set, state, light, cam, flush=True)

mods = [m for m in a.mods.split(",") if m]
if mods == ["block"]:      # 粗模里没有灯，换成均匀的天光
    importlib.import_module(a.set + ".lights").LIGHTS[light] = {"sky": {"top": (0.8, 0.85, 1), "low": (1, 1, 1), "see": 1, "fill": 1.5}}
A.build_set(a.set, state, light, mods or None)
if a.stats:
    print("NOTE stats", json.dumps(A.stats(), ensure_ascii=False), flush=True)
if a.save:
    os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
A.camera(cam)
A.settings(a.spp, tuple(map(int, a.res.split("x"))))
A.gpu()
A.pbr.render_fix()
if a.clay:
    clay = bpy.data.materials.new("clay")
    clay.use_nodes = True
    shader = clay.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    shader.inputs["Roughness"].default_value = 0.8
    bpy.context.scene.view_layers[0].material_override = clay
A.render(a.exr or str(ROOT / "out/preview.exr"))
