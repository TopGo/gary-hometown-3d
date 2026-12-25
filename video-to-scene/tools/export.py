"""导出 glTF，给虚幻、Unity、Godot、网页三维用。由 ./v2s export 调用：./v2s export out/cafe.glb [--set cafe] [--light eve]

带得走：网格、共享实例、标准 PBR 贴图、标座位的空物体。
带不走：灯。glTF 没有面光，点光的亮度换算也对不上，所以另外存一张灯表 cafe.lights.json（种类、位置、朝向、瓦数、颜色、大小），
进引擎以后照着重摆。玻璃的影子、布的透光是只在渲染时加的小手脚，也不在文件里。"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]


def power_of_two():
    """引擎里非 2 的幂的贴图没有多级贴图，也不能流送。UV 是 0–1 的，缩放贴图不影响对位"""
    changed = 0
    for im in bpy.data.images:
        w, h = im.size
        if not w or not im.users or im.source != "FILE" or im.name.lower().endswith((".exr", ".hdr")):
            continue
        near = [min(2048, 2 ** round(math.log2(v))) for v in (w, h)]
        if near != [w, h]:
            im.scale(*near)
            im.pack()
            changed += 1
    return changed


def lamp_table():
    """场景里每盏灯一行。matrix 是 4×4 摆放矩阵（Blender 坐标，Z 朝上，灯朝自己的 -Z 照）"""
    rows = []
    for o in bpy.context.scene.objects:
        if o.type != "LIGHT" or getattr(o.data.cycles, "is_portal", False):
            continue
        d = o.data
        row = {"name": o.name, "type": d.type, "watt": round(d.energy, 4), "color": [round(c, 4) for c in d.color], "matrix": [[round(v, 5) for v in r] for r in o.matrix_world], "camera": o.visible_camera, "glossy": o.visible_glossy}
        if d.type == "AREA":
            row["size"] = [round(d.size, 4), round(d.size_y, 4)]
        elif d.type == "SUN":
            row["angle"] = round(d.angle, 5)
        else:
            row["radius"] = round(d.shadow_soft_size, 4)
        if d.type == "SPOT":
            row["cone"], row["blend"] = round(d.spot_size, 4), round(d.spot_blend, 4)
        rows.append(row)
    return rows


def run(path):
    t = time.time()
    bpy.context.view_layer.update()
    lamps = lamp_table()
    Path(path).with_suffix(".lights.json").write_text(json.dumps(lamps, ensure_ascii=False, indent=1), encoding="utf-8")
    print("NOTE 灯表", len(lamps), "盏", flush=True)
    print("NOTE 贴图改成 2 的幂：", power_of_two(), "张", flush=True)
    keep = []
    for o in bpy.context.scene.objects:
        o.select_set(o.type in ("MESH", "EMPTY") and not o.get("noexport"))
        keep += [o] if o.select_get() else []
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_apply=False, export_animations=False,
                              export_cameras=False, export_lights=False, export_image_format="AUTO", export_jpeg_quality=90, export_yup=True, export_extras=False)
    print(f"NOTE 导出 {Path(path).name} {os.path.getsize(path) / 1e6:.0f} MB，{len(keep)} 个物体，{time.time() - t:.0f} 秒", flush=True)


if __name__ == "__main__":
    import assemble as A

    ap = argparse.ArgumentParser(prog="./v2s export")
    ap.add_argument("out")
    ap.add_argument("--set", default="cafe")
    ap.add_argument("--state", default="day")
    ap.add_argument("--light", default="eve")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    target = Path(a.out).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    A.build_set(a.set, a.state, a.light, keep_going=False)
    run(target)
