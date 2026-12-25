"""把刚体、烟火、小颗粒放进 Blender 渲出来。由 ./v2s run 调用：

  ./v2s run boom/render.py --rigid out/boom/rigid.npz --smoke out/boom/smoke --frames 1-240 --res 640x360 --spp 32 --out out/boom/frames
  --no-smoke      只看碎块塌得对不对，不用先算烟火
  --step 24       隔 24 帧渲一张，看节奏

这里的楼是现搭的一栋简单红砖楼，材质从 Poly Haven 的贴图来（没下就用纯色）。片子里那条用的是真场景，换法在 boom/README.md。
看的人站在院子里，楼一炸往后退，最后被灰扑到。第 1 帧是炸之前 1.5 秒。"""
import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["V2S_ROOT"] = str(ROOT)
sys.path[:0] = [str(HERE), str(ROOT / "scene")]
import building as B
from smoke import read

FPS, BEFORE = 24, 1.5
D = bpy.data
ap = argparse.ArgumentParser(prog="./v2s run boom/render.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rigid", required=True)
ap.add_argument("--smoke", default="")
ap.add_argument("--no-smoke", action="store_true")
ap.add_argument("--frames", default="1-240")
ap.add_argument("--step", type=int, default=1)
ap.add_argument("--res", default="640x360")
ap.add_argument("--spp", type=int, default=32)
ap.add_argument("--out", default="out/boom/frames")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])


# ---------- 小工具
def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def curve(t, *points):
    return float(np.interp(t, [p[0] for p in points], [p[1] for p in points]))


def rotate(q, v):
    """四元数 xyzw 转一批向量：q 是 …×4，v 是 …×3"""
    u = q[..., :3]
    return v + 2 * np.cross(u, np.cross(u, v) + q[..., 3:] * v)


def brickwork(name):
    """两边没塌的楼用的砖墙：Blender 自带的砖纹，只为渲染，不导出"""
    m = D.materials.new(name)
    m.use_nodes = True
    nodes, link = m.node_tree.nodes, m.node_tree.links.new
    where, turn, brick = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexBrick")
    turn.inputs["Rotation"].default_value = (math.radians(-90), 0, 0)      # 砖纹在 xy 平面上，把墙的 xz 转过去
    for key, value in (("Color1", (0.36, 0.13, 0.08, 1)), ("Color2", (0.25, 0.085, 0.05, 1)), ("Mortar", (0.30, 0.27, 0.23, 1)), ("Scale", 1.0), ("Mortar Size", 0.005), ("Brick Width", 0.25), ("Row Height", B.COURSE)):
        brick.inputs[key].default_value = value
    link(where.outputs["Object"], turn.inputs[0])
    link(turn.outputs[0], brick.inputs["Vector"])
    link(brick.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.93
    return m


def material(name, color, rough=0.9, picture=None, tile=1.0, emit=0.0):
    """有贴图用贴图，没有就用颜色。贴图是 Poly Haven 的名字，放在 assets/ph/tex/ 或 assets/pbr/"""
    m = D.materials.new(name)
    m.use_nodes = True
    nodes, link = m.node_tree.nodes, m.node_tree.links.new
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = rough
    if emit:
        shader.inputs["Emission Color"].default_value = (*color, 1)
        shader.inputs["Emission Strength"].default_value = emit
    found = [p for p in (ROOT / f"assets/pbr/{picture}_base.jpg", ROOT / f"assets/ph/tex/{picture}/diff.jpg", ROOT.parent / f"assets/ph/tex/{picture}/diff.jpg") if picture and p.exists()]
    if found:
        image, where, scale, tint = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeMix")
        image.image, image.projection, image.projection_blend = D.images.load(str(found[0]), check_existing=True), "BOX", 0.2
        scale.inputs["Scale"].default_value = (1 / tile,) * 3
        tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
        tint.inputs[0].default_value, tint.inputs[7].default_value = 1.0, (*[min(1, c * 2.2) for c in color], 1)
        link(where.outputs["Object"], scale.inputs[0])
        link(scale.outputs[0], image.inputs[0])
        link(image.outputs[0], tint.inputs[6])
        link(tint.outputs[2], shader.inputs["Base Color"])
    return m


def box(name, x0, y0, z0, x1, y1, z1, mat):
    me = D.meshes.new(name)
    me.from_pydata([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], [], CUBE_FACES)
    me.materials.append(mat)
    o = D.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


CUBE = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], "f4")
CUBE_FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


class Swarm:
    """几万个小盒子并成一张网格，每帧直接改顶点。动态模糊靠网格上的 velocity 属性：Cycles 认得它，不用打关键帧"""

    def __init__(self, name, shapes, materials, which):
        n, k = shapes.shape[:2]
        self.shapes, self.k = shapes, k
        faces = np.array(CUBE_FACES if k == 8 else [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
        loops = (faces[None] + (np.arange(n) * k)[:, None, None]).ravel()
        me = self.me = D.meshes.new(name)
        me.vertices.add(n * k)
        me.loops.add(len(loops))
        me.polygons.add(n * len(faces))
        me.loops.foreach_set("vertex_index", loops)
        me.polygons.foreach_set("loop_start", np.arange(n * len(faces)) * 4)
        for m in materials:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.repeat(which, len(faces)).astype("i4"))
        me.vertices.foreach_set("co", shapes.astype("f4").ravel())
        me.update(calc_edges=True)
        me.shade_flat()
        me.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
        self.o = D.objects.new(name, me)
        bpy.context.scene.collection.objects.link(self.o)

    def pose(self, at, turn, velocity, scale=None):
        x = self.shapes if scale is None else self.shapes * scale[:, None, None]
        self.me.vertices.foreach_set("co", (rotate(turn[:, None], x) + at[:, None]).astype("f4").ravel())
        self.me.attributes["velocity"].data.foreach_set("vector", np.repeat(velocity, self.k, 0).astype("f4").ravel())
        self.me.update()


# ---------- 楼：会动的砖跟着碎块，不动的留在原地
clock = time.time()
for o in list(D.objects):
    D.objects.remove(o)
R, G = np.load(a.rigid), B.frags()
assert len(G["c"]) == len(R["c0"]), "building.py 改过了，刚体要重算"
rng = np.random.default_rng(12)
bricks = [material("brick_a", (0.36, 0.13, 0.08), 0.92, "red_brick_03", 1.2), material("brick_b", (0.27, 0.09, 0.055), 0.94, "red_brick_03", 0.9), material("mortar", (0.42, 0.39, 0.34), 0.95, "plastered_wall_04", 1.0)]
paint = [material("wall_white", (0.52, 0.50, 0.44), 0.9, "plastered_wall_04", 2.0), material("wall_green", (0.30, 0.40, 0.30), 0.85, "plastered_wall_04", 2.0)]
cement, wood, inside = material("cement", (0.34, 0.33, 0.30), 0.93, "plastered_wall_04", 1.4), material("wood", (0.20, 0.11, 0.06), 0.6), material("inside", (0.05, 0.045, 0.04), 1.0)

BC, BH, BF = G["BC"], G["BH"], G["BF"]
tone = rng.choice(3, len(BC), p=(0.58, 0.36, 0.06))
still, moving = np.where(BF < 0)[0], np.where(BF >= 0)[0]
upright = lambda n: np.tile(np.array([0, 0, 0, 1.0]), (n, 1))
rest = Swarm("bricks_still", CUBE[None] * (BH[still] - 0.0004)[:, None], bricks, tone[still])
rest.pose(BC[still], upright(len(still)), np.zeros((len(still), 3)))
loose = Swarm("bricks_moving", CUBE[None] * (BH[moving] - 0.0004)[:, None], bricks, tone[moving])
other = np.where(G["k"] > 0)[0]      # 楼板、圈梁、内墙、家具
kinds = G["k"][other]
slabs = Swarm("slabs", CUBE[None] * (G["h"][other] - 0.002)[:, None], [cement, wood, *paint], np.where(kinds == 6, 1, np.where(np.isin(kinds, (3, 4)), 2 + G["fl"][other] % 2, 0)))
whole = brickwork("brick_wall")
for x0, x1 in ((-27.0, -11.2), (8.6, 27.0)):      # 两边没塌的楼
    box("side", x0, 0.0, 0, x1, 8.2, B.TOP, whole)
box("plinth", -27, -0.06, 0, 27, 0.24, 0.95, cement)
for z in B.LEVELS[:-1]:
    box("floor_left", -11.2, 0.25, z - 0.12, float(B.tear(z, -1)), 8.0, z, cement)
    box("floor_right", float(B.tear(z, 1)), 0.25, z - 0.12, 8.6, 8.0, z, cement)
glass = D.materials.new("glass_dark")
glass.use_nodes = True
glass.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.012, 0.016, 0.022, 1)
glass.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.06
panes = [(box(f"pane_{n}", x0, 0.09, z0, x1, 0.12, z1, glass)) for n, (x0, z0, x1, z1) in B.windows().items()]
for i, z in enumerate(B.FLOORS):      # 两边没塌的楼，窗户贴上去就行
    for x in (-25.4, -22, -18, -14, 11, 14.5, 18, 22):
        box("pane_far", x - 0.6, -0.01, z + 0.9, x + 0.6, 0.02, z + 2.45, glass)
ground = box("ground", -60, -60, -0.3, 60, 60, 0.0, material("ground", (0.17, 0.155, 0.135), 0.95, "asphalt_04", 3.0))

# ---------- 小颗粒
burning = not a.no_smoke and a.smoke
grains = []
if burning:
    T = np.load(Path(a.smoke) / "parts.npz")
    X, V, born, sort, size, times = T["x"], T["v"], T["born"], T["ty"], T["sz"], T["tm"]
    spin = rng.normal(0, 1, (len(sort), 3))
    spin /= np.linalg.norm(spin, axis=1)[:, None]
    rate, phase, life = rng.uniform(4, 26, len(sort)) * np.array((1, 0.9, 0, 0.35))[sort], rng.uniform(0, 6.28, len(sort)), rng.gamma(2.2, 0.45, len(sort)) + 0.15
    clear = material("shard", (0.55, 0.62, 0.60), 0.05)
    spark = material("spark", (1.0, 0.24, 0.035), 1.0, emit=22.0)
    looks = {0: (bricks + [paint[0]], (0.5, 0.5, 0.5)), 1: ([clear], (0.5, 0.42, 0.02)), 2: ([spark], (0.5, 0.5, 0.5)), 3: ([material("paper", (0.60, 0.57, 0.50))], (0.36, 0.5, 0.004))}
    for k, (mats, shape) in looks.items():
        i = np.where(sort == k)[0]
        body = CUBE[None] * np.array(shape) * size[i][:, None, None] * rng.uniform(0.6, 1.3, (len(i), 1, 3))
        grains.append((k, i, Swarm(f"grain_{k}", body, mats, rng.integers(0, len(mats), len(i)))))


def pose_grains(t):
    f = min(max(t, 0) / (times[1] - times[0]), len(X) - 1.001)
    n, k = int(f), f - int(f)
    for kind, i, swarm in grains:
        at = X[n][i] + (X[n + 1][i] - X[n][i]) * k
        half = (phase[i] + rate[i] * np.maximum(0, t - born[i])) / 2
        flat = (at[:, 2] < 0.03) & (np.linalg.norm(V[n + 1][i], axis=1) < 0.3) & (kind != 0)
        half = np.where(flat, 0, half)
        at[t < born[i], 2] = -50      # 还没出现的藏到地底下
        fade = np.clip(1.15 - (t - born[i]) / life[i], 0, 1) ** 0.7 if kind == 2 else None
        swarm.pose(at, np.concatenate([spin[i] * np.sin(half)[:, None], np.cos(half)[:, None]], 1), np.where(at[:, 2:] < -9, 0, V[n + 1][i]), fade)


def pose_building(t):
    P, Q, fps = R["P"], R["Q"], float(R["fps"])
    f = min(max(t, 0) * fps, len(P) - 1.001)
    n, k = int(f), f - int(f)
    at = P[n] + (P[n + 1] - P[n]) * k
    q = Q[n] * (1 - k) + Q[n + 1] * k * np.where((Q[n] * Q[n + 1]).sum(1) < 0, -1, 1)[:, None]
    q /= np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]
    v = (P[n + 1] - P[n]) * fps if t > 0 else np.zeros_like(at)
    slabs.pose(at[other], q[other], v[other])
    owner = BF[moving]
    arm = BC[moving] - R["c0"][owner]
    loose.pose(at[owner] + rotate(q[owner], arm), q[owner], v[owner])


# ---------- 烟火：每帧现写一个 .vdb
def smoke_material():
    m = D.materials.new("smoke")
    m.use_nodes = True
    nodes, link = m.node_tree.nodes, m.node_tree.links.new
    nodes.clear()

    def math_node(kind, x, y):
        n = nodes.new("ShaderNodeMath")
        n.operation = kind
        for i, v in enumerate((x, y)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                link(v, n.inputs[i])
        return n

    grid = {}
    for name in ("heat", "flame", "soot", "dust"):
        n = nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        grid[name] = n.outputs["Fac"]
    dials, parts = {}, []
    for name, amount, color, dark in (("dust", 1.5, (0.70, 0.61, 0.51), (0.80, 0.74, 0.66)), ("soot", 1.8, (0.075, 0.068, 0.062), (0.05, 0.045, 0.04))):
        dials[name] = math_node("MULTIPLY", grid[name], amount)
        for kind, c in (("ShaderNodeVolumeScatter", color), ("ShaderNodeVolumeAbsorption", dark)):
            n = nodes.new(kind)
            n.inputs["Color"].default_value = (*c, 1)
            link(dials[name].outputs[0], n.inputs["Density"])
            parts.append(n)
    hot = math_node("DIVIDE", math_node("MAXIMUM", math_node("SUBTRACT", grid["heat"], 0.36).outputs[0], 0.0).outputs[0], 0.64)      # 不够热的不发光，不然整团灰都是暗红的
    body, fire, flash = nodes.new("ShaderNodeBlackbody"), nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeEmission")
    link(math_node("ADD", math_node("MULTIPLY", hot.outputs[0], 1300.0).outputs[0], 1150.0).outputs[0], body.inputs[0])
    link(body.outputs[0], fire.inputs[0])
    link(math_node("MULTIPLY", math_node("POWER", hot.outputs[0], 2.4).outputs[0], 34.0).outputs[0], fire.inputs[1])
    flash.inputs[0].default_value = (0.72, 0.74, 1.0, 1)      # 刚点着那几帧是蓝白的
    dials["flash"] = math_node("MULTIPLY", grid["flame"], 11.0)
    link(dials["flash"].outputs[0], flash.inputs[1])
    total = parts[0].outputs[0]
    for n in (*parts[1:], fire, flash):
        add = nodes.new("ShaderNodeAddShader")
        link(total, add.inputs[0])
        link(n.outputs[0], add.inputs[1])
        total = add.outputs[0]
    link(total, nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    return m, dials


cloud, scratch = None, tempfile.TemporaryDirectory(prefix="boom_")
fires = []
if burning:
    haze, dial = smoke_material()
    lamps = np.load(Path(a.smoke) / "lights.npy", allow_pickle=True)
    for i in range(14):
        lamp = D.lights.new(f"fire_{i}", "POINT")
        lamp.shadow_soft_size = 0.28
        o = D.objects.new(f"fire_{i}", lamp)
        o.visible_camera = False
        bpy.context.scene.collection.objects.link(o)
        fires.append(o)


def set_smoke(t):
    global cloud
    import openvdb as vdb

    if cloud is not None:
        old = cloud.data
        D.objects.remove(cloud)
        D.volumes.remove(old)
        cloud = None
    if t < 0:
        return
    i = min(int(round(t / (times[1] - times[0]))), len(times) - 1)
    head, q = read(Path(a.smoke) / f"v{i:05d}.bin")
    grids = []
    for name, data in zip(("heat", "flame", "soot", "dust"), q):
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(data), tolerance=0.0015 if name in ("soot", "dust") else 0.01)
        g.transform = vdb.createLinearTransform(voxelSize=head["dx"])
        g.transform.postTranslate([v + head["dx"] / 2 for v in head["lo"]])
        g.name, g.gridClass = name, vdb.GridClass.FOG_VOLUME
        grids.append(g)
    path = f"{scratch.name}/{i}.vdb"
    vdb.write(path, grids=grids)
    volume = D.volumes.new("smoke")
    volume.filepath = path
    volume.grids.load()
    volume.materials.append(haze)
    cloud = D.objects.new("smoke", volume)
    bpy.context.scene.collection.objects.link(cloud)
    # 灰先糊住整栋楼，再薄下来露出塌了的样子。解算器不会替你留镜头，这条曲线是导演
    dial["dust"].inputs[1].default_value = 1.5 * curve(t, (0.9, 0.8), (1.4, 0.40), (2.7, 0.36), (3.6, 0.62), (4.6, 1.0), (7.4, 1.0), (9.5, 0.42))
    dial["soot"].inputs[1].default_value = 1.8 * curve(t, (0.5, 1.0), (1.0, 0.5), (6.0, 0.5), (9.0, 0.7))
    dial["flash"].inputs[1].default_value = 11.0 * (1.0 if t < 0.12 else max(0.06, 1 - (t - 0.12) / 0.08))


def set_fires(t):
    """体积自己发的光照不远、噪点又多，所以在最亮的几团火那里放真灯"""
    rows = np.array(lamps[min(int(round(max(t, 0) * FPS)), len(lamps) - 1)], float) if t >= 0 else np.zeros((0, 6))
    glow, spots = curve(t, (0.6, 1.0), (0.9, 3.0), (9.0, 3.2)), []
    while len(rows) and len(spots) < len(fires):
        near = np.linalg.norm(rows[:, :3] - rows[0, :3], axis=1) < (0.75 if len(spots) < 9 else 1.6)
        w = rows[near, 3]
        spots.append(((rows[near, :3] * w[:, None]).sum(0) / w.sum(), rows[near, 4].sum(), rows[near, 5].sum()))
        rows = rows[~near]
    for i, o in enumerate(fires):
        o.data.energy = 0
        if i < len(spots):
            at, blue, orange = spots[i]
            c = np.array((1, 0.74, 0.50)) * blue * 0.55 + np.array((1, 0.47, 0.17)) * orange
            o.location, o.data.energy, o.data.color = at, 5200 * c.max() * glow, tuple(c / max(c.max(), 1e-9))


# ---------- 夜里的院子：一盏钠灯、一片月色，炸了灯就灭
def lamp(name, kind, at, look, watt, color, **more):
    d = D.lights.new(name, kind)
    d.energy, d.color = watt, color
    for k, v in more.items():
        setattr(d, k, v)
    o = D.objects.new(name, d)
    o.location = at
    o.rotation_euler = (Vector(at) - Vector(look)).to_track_quat("Z", "Y").to_euler()
    o.visible_camera = False
    bpy.context.scene.collection.objects.link(o)
    return o


street = lamp("street", "SPOT", (-14.5, -23, 7.6), (-3.5, 0, 4), 3800, (1, 0.60, 0.26), spot_size=math.radians(104), spot_blend=0.9, shadow_soft_size=0.10)
lamp("moon", "AREA", (14, -44, 34), (-2, 0, 5), 3600, (0.42, 0.58, 1.0), size=7)
sky = D.worlds.new("night")
bpy.context.scene.world = sky
sky.use_nodes = True
sky.node_tree.nodes["Background"].inputs[0].default_value = (0.006, 0.009, 0.018, 1)


# ---------- 镜头：站在院子里抬头看，一步步往后退
EYES = [(-1.5, (-1.1, -13.7, 1.6), (0.8, 0, 6.3), 0), (0.1, (-1.15, -13.85, 1.6), (-1.6, 0, 4.9), 0), (0.45, (-1.2, -14.6, 1.45), (-1.8, 0, 4.6), 2.5), (1.1, (-1.3, -15.3, 1.55), (-2.2, 0, 5.4), 0.5), (1.9, (-1.4, -15.8, 1.6), (-2.6, 0, 6.0), -1),
        (2.8, (-1.5, -16.6, 1.6), (-1.4, 0, 5.6), 1.5), (3.6, (-1.6, -17.5, 1.55), (-0.8, 0, 5.0), -2), (4.3, (-1.7, -18.2, 1.5), (-1.0, 0, 4.6), 2), (5.4, (-1.85, -18.9, 1.0), (-1.6, -8, 4.5), 9), (8.5, (-1.85, -18.9, 1.2), (-1.8, 0, 4.0), 3)]


def drift(t, seed):
    return sum(math.sin(t * w * 2 * math.pi + seed * 3.1 + w * 7) * k for w, k in ((0.23, 0.5), (0.51, 0.3), (1.13, 0.16), (2.3, 0.07)))


def jolt(t, since, amount, fade, rate, phase=0.0):
    return 0.0 if t < since else amount * math.exp(-(t - since) / fade) * math.sin((t - since) * rate * 2 * math.pi + phase)


def eye_at(t):
    row = lambda i: np.concatenate([EYES[i][1], EYES[i][2], [EYES[i][3]]])
    i = max(0, min(len(EYES) - 2, sum(t >= e[0] for e in EYES) - 1))
    k = smoothstep((t - EYES[i][0]) / (EYES[i + 1][0] - EYES[i][0]))
    v = row(i) * (1 - k) + row(i + 1) * k
    p, look, roll = Vector(v[:3]), Vector(v[3:6]), v[6]
    scared = 1.0 if t < 0.1 else 1 + 2 * math.exp(-(t - 0.1) / 2.5)
    p += Vector((drift(t, 1) * 0.015, drift(t, 2) * 0.012, drift(t, 3) * 0.013)) * scared
    look += Vector((drift(t, 4) * 0.16, 0, drift(t, 5) * 0.13)) * scared
    if 0.3 < t < 4.7:      # 倒退着走
        step = t * 2.3 * math.pi
        p += Vector((math.sin(step) * 0.02, 0, (abs(math.sin(step)) - 0.5) * 0.045))
        look += Vector((math.sin(step + 0.7) * 0.12, 0, -abs(math.sin(step)) * 0.12))
    for since, k in ((0.13, 1.0), (1.9, 0.16), (2.5, 0.22), (3.0, 0.26), (3.5, 0.24)):      # 先是冲击，后面是大块落地传过来的震
        look += Vector((jolt(t, since, 0.75, 0.17, 9.3, 1.2), 0, jolt(t, since, 0.90, 0.16, 11.1, 0.4))) * k
    return p, look, math.radians(roll) + drift(t, 6) * 0.010


import assemble as A

lens = D.cameras.new("CAM")
lens.sensor_width, lens.angle, lens.clip_start, lens.clip_end = 36, math.radians(78), 0.02, 500
eye = D.objects.new("CAM", lens)
bpy.context.scene.collection.objects.link(eye)
eye.rotation_mode = "QUATERNION"
scene = bpy.context.scene
scene.camera = eye
first, _, final = a.frames.partition("-")
wanted = range(int(first), int(final or first) + 1, a.step)
last = None
for f in range(wanted[0] - 1, wanted[-1] + 2):
    p, look, roll = eye_at((f - 1) / FPS - BEFORE)
    q = ((look - p).to_track_quat("-Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")).to_quaternion()
    if last is not None and q.dot(last) < 0:
        q.negate()
    last = q.copy()
    eye.location, eye.rotation_quaternion = p, q
    eye.keyframe_insert("location", frame=f)
    eye.keyframe_insert("rotation_quaternion", frame=f)

A.settings(a.spp, tuple(map(int, a.res.split("x"))))
A.gpu()
c = scene.cycles
c.volume_bounces, c.max_bounces, c.adaptive_threshold = 1, 7, 0.03
scene.render.fps, scene.render.use_motion_blur, scene.render.motion_blur_shutter = FPS, True, 0.5
folder = Path(a.out).resolve()
folder.mkdir(parents=True, exist_ok=True)
print(f"NOTE 搭好了，{time.time() - clock:.0f} 秒", flush=True)
for f in wanted:
    done = folder / f"f{f:05d}.exr"
    if done.exists():
        continue
    start, t = time.time(), (f - 1) / FPS - BEFORE
    scene.frame_set(f)
    pose_building(t)
    for o in panes:
        o.hide_render = t >= 0.088
    street.data.energy = 3800 * (1 if t < 0.088 else 0 if t < 0.10 else 0.55 if t < 0.13 else 0)
    if burning:
        pose_grains(t)
        set_smoke(t)
        set_fires(t)
    c.seed = f
    A.render(folder / ".part.exr")
    (folder / ".part.exr").replace(done)
    print(f"FRAME {f}  {t:+.2f} 秒  用时 {time.time() - start:.1f} 秒", flush=True)
