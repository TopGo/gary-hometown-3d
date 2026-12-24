"""生成全部原型 → scene/tex/ground/protos.npz（每个种类若干株）。protos.py [只要这些种类]"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import sys, os, time, zlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plants import *; import litter as K
OUT = ROOT_DIR + '/scene/tex/ground/protos.npz'
S = {'turf': (9, lambda r, i: turf(r, int(r.integers(26, 44)), dry=[.10, .14, .18, .22, .28, .34, .42, .5, .12][i])), 'turfdry': (5, lambda r, i: turf(r, 26, dry=.95, L=(.015, .05))), 'straw': (7, lambda r, i: straw(r, int(r.integers(7, 16)))),
     'eleusine': (9, lambda r, i: eleusine(r, r.uniform(.75, 1.15), heads=[0, .2, .45][i % 3], dry=[.1, .3, .7][(i // 3) % 3])), 'digitaria': (8, lambda r, i: digitaria(r, r.uniform(.7, 1.05), heads=[0, .3, .6][i % 3], dry=[.1, .3, .6][(i // 3) % 3])),
     'foxtail': (6, lambda r, i: foxtail(r, r.uniform(.85, 1.1))), 'plantago': (7, lambda r, i: plantago(r, r.uniform(.7, 1.1))), 'dandelion': (5, lambda r, i: dandelion(r, r.uniform(.7, 1.05))), 'fleabane': (5, lambda r, i: fleabane(r, r.uniform(.7, 1.1))),
     'oxalis': (7, lambda r, i: oxalis(r, r.uniform(.85, 1.1))), 'spurge': (6, lambda r, i: spurge(r, r.uniform(.8, 1.15))), 'pennywort': (6, lambda r, i: pennywort(r, r.uniform(.8, 1.1))), 'sprout': (12, lambda r, i: sprout(r)), 'runner': (6, lambda r, i: runner(r, r.uniform(.16, .42))),
     'pebble': (12, lambda r, i: K.pebble(r)), 'clod': (10, lambda r, i: K.clod(r)), 'rubble': (9, lambda r, i: K.rubble(r)), 'tile': (7, lambda r, i: K.shard(r, r.uniform(.016, .040), r.uniform(.006, .009))), 'brickbit': (6, lambda r, i: K.rock(r, 1., 2, 9, .6, (.27, .125, .082), .05)),
     'kaki': (12, lambda r, i: K.kaki_leaf(r)), 'bamboo': (8, lambda r, i: K.dry_leaf(r)), 'dryleaf': (5, lambda r, i: K.dry_leaf(r, False)), 'twig': (9, lambda r, i: K.twig(r)), 'calyx': (3, lambda r, i: K.calyx(r)), 'shell': (6, lambda r, i: K.seedshell(r)), 'paper': (7, lambda r, i: K.paperbit(r)), 'butt': (3, lambda r, i: K.butt(r)), 'feather': (2, lambda r, i: K.feather(r)), 'splat': (3, lambda r, i: K.splat(r)), 'leafbit': (14, lambda r, i: K.leafbit(r)), 'crumb': (16, lambda r, i: K.crumb(r)),
     'chunk': (6, lambda r, i: K.plate(r, [.17, .13, .10, .19, .085, .12][i], [.12, .085, .075, .11, .06, .07][i], .040, (.150, .140, .118), rag=.060, chips=3, mud=.95, edge=.0055, top=.0030, dish=0, angular=[5, 5, 4, 6, 5, 4][i]))}
import layout as Y0
def _step(r, i):
    x, y, a, L, W, k = Y0.STEPS[i]
    P = Y0.STEP_OUT[i] - [x, y]; sl = 'slab' in k; return K.plate(r, L, W, .055, (.2, .2, .2), edge=.0075 if sl else .0060, top=.0022 if sl else .0014, dish=.004 if sl else .002, outline=P)
S['step'] = (len(Y0.STEPS), _step)
import veg as VG
S.update({'pakchoi': (9, lambda r, i: VG.pakchoi(r, r.uniform(.8, 1.15), [.4, 1.5, 3.][i % 3])), 'scallion': (7, lambda r, i: VG.scallion(r, r.uniform(.85, 1.1))), 'garlic': (6, lambda r, i: VG.garlic(r, r.uniform(.85, 1.1))), 'trifol': (10, lambda r, i: VG.trifol(r, r.uniform(.065, .095), 10, [0, 0, .1, .15, .3, .5, .75, 1., .05, .2][i], r.uniform(.05, .10))), 'pod': (6, lambda r, i: VG.pod(r)),
          'luffaleaf': (8, lambda r, i: VG.luffa_leaf(r, r.uniform(.06, .10))), 'luffaflower': (2, lambda r, i: VG.luffa_flower(r)), 'luffa': (3, lambda r, i: VG.luffa_fruit(r, [.29, .225, .15][i])), 'cockscomb': (4, lambda r, i: VG.cockscomb(r, r.uniform(.9, 1.1), [2, 1, 3, 0][i])), 'balsam': (5, lambda r, i: VG.balsam(r, r.uniform(.85, 1.1))), 'rose': (2, lambda r, i: VG.rose(r, 1.)), 'fern': (6, lambda r, i: VG.fern(r, r.uniform(.7, 1.1)))})
def _tr(r, i): g, l, p = VG.trellis(r); EXTRA['trellis_leaf'], EXTRA['trellis_pod'] = l, p; return g
def _wv(r, i): g, l, f = VG.wallvine(r); EXTRA['wall_leaf'], EXTRA['wall_fruit'] = l, f; return g
EXTRA = {}; S['trellis'] = (1, _tr); S['wallvine'] = (1, _wv)
S['brick'] = (7, lambda r, i: K.plate(r, .235 if i < 5 else .13, .112, .052, [(.180, .100, .074), (.200, .118, .088), (.165, .092, .068), (.118, .115, .108), (.135, .130, .120), (.180, .102, .076), (.12, .117, .108)][i], corner=18., rag=.012, mud=.75, chips=2 + i % 3, edge=.0065, top=.0013, dish=.002))
if __name__ == '__main__':
    t0 = time.time(); want = sys.argv[1:]; old = dict(np.load(OUT)) if want and os.path.exists(OUT) else {}; o = {k: v for k, v in old.items() if k.split('/')[0] not in want}; tot = 0
    for nm, (n, f) in S.items():
        if want and nm not in want: continue
        c = 0
        for i in range(n):
            g = f(np.random.default_rng(zlib.crc32(nm.encode()) + i * 101), i).out(); c += len(g['s'])
            for k, a in g.items(): o[f'{nm}/{i}/{k}'] = a.astype('f2') if k == 'u' else a
        tot += c; print(f'{nm:10s} {n} 株 {c} 面', flush=True)
    if EXTRA: X = OUT.replace('protos', 'extra'); EXTRA = {**(dict(np.load(X)) if os.path.exists(X) else {}), **EXTRA}; np.savez_compressed(X, **EXTRA)
    np.savez_compressed(OUT, **o); print('合计', tot, '面', round(os.path.getsize(OUT) / 1e6, 1), 'MB', round(time.time() - t0, 1), 's')
