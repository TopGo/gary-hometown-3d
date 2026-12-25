"""回导检查：把导出的 .glb 装进一个空场景，照一起导出的灯表把灯摆回去，同一个机位再渲一张，跟原图比。贴图、颜色、透明丢没丢，一眼就看出来。

  ./v2s run tools/roundtrip.py --glb out/cafe.glb --cam s1_cafe --exr out/rt.exr
  ./v2s grade still out/rt.exr out/rt.jpg --set cafe --cam s1_cafe"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parent.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]
import assemble as A

ap = argparse.ArgumentParser()
for name, default in (("glb", "out/cafe.glb"), ("set", "cafe"), ("cam", "s1_cafe"), ("exr", "out/rt.exr"), ("res", "960x540"), ("spp", "64")):
    ap.add_argument("--" + name, default=default)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
bpy.ops.import_scene.gltf(filepath=os.path.abspath(a.glb))
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
print("NOTE 导进来", len(meshes), "个网格物体，", len({o.data.name for o in meshes}), "份网格，", len(bpy.data.materials), "种材质，", len(bpy.data.images), "张贴图", flush=True)
cam = A.cams(a.set)[a.cam]
A.LT.setup(dict(importlib.import_module(a.set + ".lights").LIGHTS[cam["light"]], sun=None))      # 天光；太阳在灯表里
for row in json.load(open(os.path.splitext(a.glb)[0] + ".lights.json", encoding="utf-8")):
    lamp = bpy.data.lights.new(row["name"], row["type"])
    lamp.energy, lamp.color = row["watt"], row["color"]
    if row["type"] == "AREA":
        lamp.shape, lamp.size, lamp.size_y = "RECTANGLE", *row["size"]
    elif row["type"] == "SUN":
        lamp.angle = row["angle"]
    else:
        lamp.shadow_soft_size = row["radius"]
    if row["type"] == "SPOT":
        lamp.spot_size, lamp.spot_blend = row["cone"], row["blend"]
    o = bpy.data.objects.new(row["name"], lamp)
    bpy.context.scene.collection.objects.link(o)
    o.matrix_world = Matrix(row["matrix"])
    o.visible_camera, o.visible_glossy = row["camera"], row["glossy"]
A.camera(cam)
A.settings(int(a.spp), tuple(map(int, a.res.split("x"))))
A.gpu()
A.pbr.render_fix()
A.render(os.path.abspath(a.exr))
