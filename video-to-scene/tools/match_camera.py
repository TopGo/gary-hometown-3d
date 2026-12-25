#!/usr/bin/env python3
"""从一张画面反推机位：你告诉它「这个点在屋里是哪、在画面上是第几个像素」，它算出相机在哪、朝哪看、多宽的镜头。

  python tools/match_camera.py examples/cafe_match.json            算，打印每个点差多少像素
  python tools/match_camera.py examples/cafe_match.json --draw out/match.jpg     顺便把点画出来：绿圈是你点的，红叉是算出来的
  python tools/match_camera.py examples/cafe_match.json --drop     每次扔掉一个点重算，看机位稳不稳

点有两种：
  fixed    屋里不会动的：墙角、窗框、柱子、墙裙线。坐标直接写进坐标系。某个方向看不准就写 null，比如墙角只知道左右，不知道高低。
  objects  会动但知道真尺寸的：显示器、键盘、桶面。写它自己身上的点（往前、往左、离地高，米），位置和朝向跟相机一起算。
           AI 画面里没有真尺寸，拿这些东西当尺子，屋子多大才定得下来。

合格的标准：近处的东西差在画面宽度的 2% 以内，远处的墙角、柱子 3% 以内。个别点差得很远又怎么都压不下来，多半是 AI 把那个东西画歪了，
把它的 weight 调小，别为了它把整个机位带偏。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import pinhole

SOFT = 0.012      # 误差以画面宽度的 1.2% 为一个单位，再大就按「可能点错了」慢慢放轻


def load(path):
    task = json.load(open(path, encoding="utf-8"))
    img = cv2.imread(str(ROOT / task["image"]))
    task["size"] = img.shape[1::-1]
    return task, img


def pack(task):
    """要解的数排成一列：眼睛 xyz、yaw、pitch、roll、fov，然后每样东西的 x、y、转角"""
    g = task["guess"]
    yaw, pitch, roll = pinhole.angles(g)
    q = [*g["p"], yaw, pitch, roll, np.radians(g["fov"])]
    for o in task.get("objects", []):
        q += [*o["at"], np.radians(o.get("turn", 0))]
    return np.array(q, float)


def camera(q):
    front, _, _ = pinhole.axes(q[3], q[4], 0)
    return {"p": np.asarray(q[:3]), "look": np.asarray(q[:3]) + front * 2, "fov": np.degrees(q[6]), "roll": np.degrees(q[5])}


def world(task, q):
    """所有点的名字、三维坐标、画面像素、权重"""
    rows = [(p["name"], p["xyz"], p["px"], p.get("weight", 1.0)) for p in task.get("fixed", [])]
    for i, o in enumerate(task.get("objects", [])):
        x, y, a = q[7 + 3 * i:10 + 3 * i]
        c, s = np.cos(a), np.sin(a)
        for k, (local, px) in enumerate(o["points"]):
            f, l, z = local
            rows.append((f"{o['name']}.{k + 1}", [x + c * f - s * l, y + s * f + c * l, o.get("z", 0) + z], px, o.get("weight", 1.0)))
    return rows


def errors(task, q):
    rows = world(task, q)
    seen = pinhole.to_pixels(camera(q), [r[1] for r in rows], task["size"])
    want = np.array([[np.nan if v is None else v for v in r[2]] for r in rows], float)
    return rows, seen, np.nan_to_num(seen - want)


def solve(task):
    q0 = pack(task)
    w = task["size"][0]
    sigma = task.get("trust", {})      # 初值信多少：眼睛位置 ±米、视角 ±度、歪头 ±度、东西的位置 ±米、朝向 ±度
    s_p, s_fov, s_roll = sigma.get("p", 0.4), np.radians(sigma.get("fov", 5)), np.radians(sigma.get("roll", 2))
    s_at, s_turn = sigma.get("at", 0.15), np.radians(sigma.get("turn", 12))

    def residual(q):
        rows, _, e = errors(task, q)
        weights = np.array([r[3] for r in rows])[:, None]
        r = [(e / (w * SOFT) * weights).ravel(), (q[:3] - q0[:3]) / s_p * 0.3, [(q[6] - q0[6]) / s_fov * 0.3, q[5] / s_roll * 0.3]]
        for i in range(len(task.get("objects", []))):
            k = 7 + 3 * i
            r += [(q[k:k + 2] - q0[k:k + 2]) / s_at * 0.3, [(q[k + 2] - q0[k + 2]) / s_turn * 0.3]]
        return np.concatenate([np.ravel(x) for x in r])

    return least_squares(residual, q0, loss="soft_l1").x


def show(task, q):
    cam, w = camera(q), task["size"][0]
    rows, _, e = errors(task, q)
    print("机位（贴进 cams.json）：")
    print(json.dumps({"p": np.round(cam["p"], 3).tolist(), "look": np.round(cam["look"], 3).tolist(), "fov": round(float(cam["fov"]), 1), "roll": round(float(cam["roll"]), 1)}))
    for i, o in enumerate(task.get("objects", [])):
        x, y, a = q[7 + 3 * i:10 + 3 * i]
        print(f"  {o['name']}：x {x:.3f}  y {y:.3f}  转 {np.degrees(a):.1f} 度")
    print("每个点差多少（占画面宽度的百分之几）：")
    size = np.linalg.norm(e, axis=1) / w * 100
    for row, one, pct in zip(rows, e, size):
        print(f"  {row[0]:<14s} 左右 {one[0]:+6.0f}  上下 {one[1]:+6.0f} 像素   {pct:.1f}%{'   ← 看看是不是点错了，或者 AI 画歪了' if pct > 4 else ''}")
    print(f"中位数 {np.median(size):.1f}%，最大 {size.max():.1f}%")


def draw(task, img, q, out):
    rows, seen, _ = errors(task, q)
    for row, at in zip(rows, seen):
        u, v = [at[k] if row[2][k] is None else row[2][k] for k in (0, 1)]
        cv2.line(img, (int(u), int(v)), (int(at[0]), int(at[1])), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, (int(u), int(v)), 7, (80, 255, 80), 2, cv2.LINE_AA)
        cv2.drawMarker(img, (int(at[0]), int(at[1])), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 13, 2, cv2.LINE_AA)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(out)


def drop_test(task):
    print("扔掉一个点重算：")
    places = []
    for i in range(len(task.get("fixed", []))):
        cam = camera(solve({**task, "fixed": task["fixed"][:i] + task["fixed"][i + 1:]}))
        places.append(cam["p"])
        print(f"  不要 {task['fixed'][i]['name']:<14s} 眼睛在 {np.round(cam['p'], 2).tolist()}  视角 {cam['fov']:.1f}")
    print(f"眼睛位置来回晃了 {np.ptp(places, axis=0).max() * 100:.0f} 厘米。超过 30 厘米就是点不够，或者点全挤在一起")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    task, img = load(sys.argv[1])
    q = solve(task)
    show(task, q)
    if "--draw" in sys.argv:
        draw(task, img, q, sys.argv[sys.argv.index("--draw") + 1])
    if "--drop" in sys.argv:
        drop_test(task)


if __name__ == "__main__":
    main()
