#!/usr/bin/env python3
"""不开 Blender，直接读 .glb 的头，看能不能进引擎：python tools/glbcheck.py out/cafe.glb

看什么：缺 UV、缺材质的网格应该一个都没有；「唯一三角面」远小于「摆放后」，说明一样的东西共用了一份网格；
贴图边长都是 2 的幂；绘制段几千还行，上万就要合并或者走 Nanite。"""
import collections
import io
import json
import struct
import sys

from PIL import Image

with open(sys.argv[1], "rb") as f:
    f.read(12)
    n, _ = struct.unpack("<II", f.read(8))
    g = json.loads(f.read(n))
    f.read(8)
    start = f.tell()

    def triangles(p):
        return g["accessors"][p["indices"] if "indices" in p else p["attributes"]["POSITION"]]["count"] // 3

    meshes = [sum(map(triangles, m["primitives"])) for m in g["meshes"]]
    used = collections.Counter(x["mesh"] for x in g["nodes"] if "mesh" in x)
    print(f"网格 {len(meshes)} 份，摆了 {sum(used.values())} 次；唯一三角面 {sum(meshes):,}，摆放后 {sum(meshes[k] * v for k, v in used.items()):,}")
    print("绘制段（网格 × 材质）", sum(len(g["meshes"][k]["primitives"]) * v for k, v in used.items()))
    bare = [m["name"] for m in g["meshes"] if any("TEXCOORD_0" not in p["attributes"] for p in m["primitives"])]
    naked = [m["name"] for m in g["meshes"] if any("material" not in p for p in m["primitives"])]
    print("没有 UV 的网格", bare[:10] or "没有", "；没有材质的网格", naked[:10] or "没有")
    pixels, sides = 0, collections.Counter()
    for image in g.get("images", []):
        view = g["bufferViews"][image["bufferView"]]
        f.seek(start + view.get("byteOffset", 0))
        w, h = Image.open(io.BytesIO(f.read(view["byteLength"]))).size
        pixels += w * h
        sides[max(w, h)] += 1
        if w & (w - 1) or h & (h - 1):
            print("  不是 2 的幂：", image.get("name"), w, h)
    print(f"材质 {len(g['materials'])} 种，贴图 {len(g.get('images', []))} 张，最长边 {dict(sorted(sides.items()))}，压成 BC7 大约占显存 {pixels * 1.33 / 1e6:.0f} MB")
    print("用到的扩展", g.get("extensionsUsed"), "；带透明的材质", sum(m.get("alphaMode", "OPAQUE") != "OPAQUE" for m in g["materials"]))
