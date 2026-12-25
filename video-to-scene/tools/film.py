"""在 Blender 里把一处搭好、放上镜头，存成 .blend 交给渲染。由 ./v2s film 调用。

  --walk walk --save out/cafe_walk.blend                 走一圈，路线写在 scene/<处>/walk.json
  --cams s1_cafe,w1_enter --save out/cafe_stills.blend   一组静帧，每个机位占一帧（光必须一样）"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT / "scene"), str(ROOT / "tools")]
import assemble as A
import walk

V = A.K.Vector
ap = argparse.ArgumentParser(prog="./v2s film", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name, default in (("set", "cafe"), ("walk", ""), ("cams", ""), ("save", "out/film.blend")):
    ap.add_argument("--" + name, default=default)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
table = A.cams(a.set)
names = [n for n in a.cams.split(",") if n]
plan = json.load(open(ROOT / f"scene/{a.set}/{a.walk}.json", encoding="utf-8")) if a.walk else table[names[0]]
A.build_set(a.set, plan["state"], plan["light"], keep_going=False)
scene = bpy.context.scene

lens = bpy.data.cameras.new("CAM")
lens.sensor_width, lens.clip_start, lens.clip_end = 36, 0.02, 2000
lens.dof.use_dof = True
eye = bpy.data.objects.new("CAM", lens)
A.K.link(eye)
eye.rotation_mode = "QUATERNION"
scene.camera = eye
A.settings(128, (1920, 1080))
last = None


def key(frame, p, look, roll, fov, focus, fstop):
    global last
    p, look = V(p), V(look)
    turn = ((look - p).to_track_quat("-Z", "Y").to_matrix().to_4x4() @ A.K.Matrix.Rotation(math.radians(roll), 4, "Z")).to_quaternion()
    if last is not None and turn.dot(last) < 0:
        turn.negate()      # 同一个朝向有正负两种写法，不统一的话两帧之间会转一整圈
    last = turn.copy()
    eye.location, eye.rotation_quaternion = p, turn
    lens.angle, lens.dof.focus_distance, lens.dof.aperture_fstop = math.radians(fov), focus, fstop
    for what, path in ((eye, "location"), (eye, "rotation_quaternion"), (lens, "lens"), (lens.dof, "focus_distance"), (lens.dof, "aperture_fstop")):
        what.keyframe_insert(path, frame=frame)


def focus_track(eyes, looks, fps):
    """自动对焦：朝画面中间打六条光线，取第三近的，再抹平，免得焦点在前后景之间来回跳"""
    depth = bpy.context.evaluated_depsgraph_get()
    found = []
    for p, look in zip(eyes, looks):
        ahead = (V(look) - V(p)).normalized()
        side = ahead.cross(V((0, 0, 1))).normalized()
        hits = [scene.ray_cast(depth, V(p), (ahead + side * dx + V((0, 0, dz))).normalized()) for dx in (-0.12, 0, 0.12) for dz in (-0.08, 0.03)]
        found.append(sorted((h[1] - V(p)).length if h[0] else 30.0 for h in hits)[2])
    return np.exp(walk.smooth(np.log(np.clip(found, 0.4, 30))[:, None], fps * 0.35)[:, 0])


if a.walk:
    eyes, looks, rolls = walk.frames(plan)
    scene.frame_start, scene.frame_end, scene.render.fps = 1, len(eyes), plan["fps"]
    for i, d in enumerate(focus_track(eyes, looks, plan["fps"])):
        key(i + 1, eyes[i], looks[i], rolls[i], plan["fov"], float(d), plan.get("fstop", 5.6))
    scene.render.use_motion_blur, scene.render.motion_blur_shutter = True, plan.get("shutter", 0.45)
else:
    scene.frame_start, scene.frame_end = 1, len(names)
    for i, n in enumerate(names):
        c = table[n]
        key(i + 1, c["p"], c["look"], c.get("roll", 0), c["fov"], c.get("focus") or (V(c["look"]) - V(c["p"])).length, c.get("fstop", 8))
A.pbr.render_fix()
target = Path(a.save).resolve()
target.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.file.pack_all()
for im in bpy.data.images:      # 贴图已经打包在文件里，路径只留名字，不把你电脑上的目录带出去
    if im.packed_file:
        im.filepath_raw = "//" + os.path.basename(im.filepath_raw)
        for inside in im.packed_files:
            inside.filepath = "//" + os.path.basename(inside.filepath)
for library in list(bpy.data.libraries):      # Blender 自带画笔库的链接，也带着安装路径
    bpy.data.libraries.remove(library)
scene.render.filepath = "//"
bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True)
print(f"NOTE 存好 {target.name} {target.stat().st_size / 1e6:.0f} MB，第 {scene.frame_start} 到 {scene.frame_end} 帧", flush=True)
