"""餐巾纸：先压皱再松开落在桌上。./v2s run scene/cafe/work/hero_simnap.py → tex/hero/napkin_{0,1}.npz"""
import sys, os, math; R = os.environ.get('V2S_ROOT') or str(__import__('pathlib').Path(__file__).resolve().parents[3]); sys.path.insert(0, R + '/scene')
import bpy; import numpy as np; from mathutils import noise, Vector
def run(idx, seed, sq, amp, peak, FR=70, N=52, S=.20):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    rg = np.random.default_rng(seed); u = np.linspace(0, 1, N + 1); X, Y = np.meshgrid(u, u); x, y = (X.ravel() - .5) * S, (Y.ravel() - .5) * S; F = [(j * (N + 1) + i, j * (N + 1) + i + 1, (j + 1) * (N + 1) + i + 1, (j + 1) * (N + 1) + i) for j in range(N) for i in range(N)]
    P = np.column_stack([x, y, 0 * x]); q = P.copy()
    for _ in range(9):      # 一次次沿随便一条线折起来
        a = rg.uniform(0, 2 * math.pi); n = np.array([math.cos(a), math.sin(a), 0]); c = q[rg.integers(len(q))] * .75; d = (q - c) @ n; k = np.clip(d / .012, 0, 1); an = rg.uniform(.35, 1.15) * rg.choice((-1, 1)); ax = np.cross(n, (0, 0, 1.)); r = q - c; th = (an * k)[:, None]; rot = r * np.cos(th) + np.cross(ax, r) * np.sin(th) + ax * (r @ ax)[:, None] * (1 - np.cos(th)); q = np.where(d[:, None] > 0, c + rot, q)
    q = q * (sq, sq, .75); nz = np.array([noise.noise(Vector((a * 38 + seed, b * 38, 0))) for a, b in zip(x, y)]); q[:, 2] += nz * amp
    if peak: d = np.hypot(x - peak[0], y - peak[1]); q[:, 2] += .060 * np.exp(-(d / .030) ** 2)
    q[:, 2] += .012 - q[:, 2].min(); me = bpy.data.meshes.new('n'); me.from_pydata([tuple(p) for p in P], [], F); ob = bpy.data.objects.new('n', me); bpy.context.scene.collection.objects.link(ob); k0 = ob.shape_key_add(name='rest'); k1 = ob.shape_key_add(name='i'); k1.data.foreach_set('co', q.astype('f').ravel()); k1.value = 1.
    bpy.ops.mesh.primitive_plane_add(size=2); g = bpy.context.object; g.modifiers.new('c', 'COLLISION'); g.collision.thickness_outer = .001; g.collision.cloth_friction = 25
    cl = ob.modifiers.new('cloth', 'CLOTH'); s = cl.settings; s.quality = 8; s.mass = .02; s.air_damping = 4.; s.tension_stiffness = s.compression_stiffness = 12; s.shear_stiffness = 8; s.bending_stiffness = .35; s.tension_damping = s.compression_damping = 15; s.shear_damping = 10; s.bending_damping = .6; s.rest_shape_key = k0; c_ = cl.collision_settings; c_.collision_quality = 3; c_.distance_min = .0015; c_.use_self_collision = True; c_.self_distance_min = .0016; c_.self_friction = 12
    s.use_internal_springs = False; sc = bpy.context.scene; sc.frame_end = FR; cl.point_cache.frame_end = FR
    for f in range(1, FR + 1): sc.frame_set(f)
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); V = np.array([v.co for v in e.data.vertices]); print('NAP', idx, V.min(0).round(3), V.max(0).round(3)); V[:, 2] -= np.percentile(V[:, 2], 1) - .0006; V[:, :2] -= V[:, :2].mean(0); V[:, 2] = np.maximum(V[:, 2], .0004)
    np.savez_compressed(f'{R}/scene/cafe/tex/hero/napkin_{idx}.npz', V=V.astype('f4'), F=np.array(F, 'i4'), UV=np.column_stack([X.ravel(), Y.ravel()]).astype('f4'))
W = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['0', '1']
if '0' in W: run(0, 4, .62, .030, (-.045, .03))
if '1' in W: run(1, 11, .50, .040, None, FR=45, N=36)
