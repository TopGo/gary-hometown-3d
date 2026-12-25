"""针孔相机：三维坐标（米，+X 东 +Y 北 +Z 上）投到画面像素。match_camera.py 和 overlay.py 共用。

机位写成 {"p": 眼睛位置, "look": 看向的点, "fov": 横向视角（度）, "roll": 歪头（度）}，跟 Blender 里 assemble.camera() 是同一套。"""
import numpy as np


def axes(yaw, pitch, roll):
    """朝向 → 前、右、上三个单位向量。yaw 从正北往东转，pitch 抬头为正"""
    front = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.cross(front, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, front)
    c, s = np.cos(roll), np.sin(roll)
    return front, right * c + up * s, up * c - right * s


def angles(cam):
    d = np.subtract(cam["look"], cam["p"]).astype(float)
    return np.arctan2(d[0], d[1]), np.arctan2(d[2], np.hypot(d[0], d[1])), np.radians(cam.get("roll", 0))


def to_camera(cam, points):
    """→ N×3：右、上、前方距离"""
    front, right, up = axes(*angles(cam))
    d = np.asarray(points, float) - np.asarray(cam["p"], float)
    return np.stack([d @ right, d @ up, d @ front], -1)


def to_pixels(cam, points, size, near=0.02):
    w, h = size
    q = to_camera(cam, points)
    f = w / 2 / np.tan(np.radians(cam["fov"]) / 2)
    z = np.maximum(q[..., 2], near)
    return np.stack([w / 2 + f * q[..., 0] / z, h / 2 - f * q[..., 1] / z], -1)
