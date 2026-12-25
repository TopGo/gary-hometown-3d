"""粗模：全部用方块占位，给大家对位置用。不盖顶，靠天光照亮。"""
from lib.core import *
from lib import pbr
def build(state, light):
    from cafe import blocks as B
    C = coll('block'); w = pbr.solid('bk_w', (.72, .71, .68), .8, 'dust'); f = pbr.solid('bk_f', (.35, .22, .14), .5, 'dust'); g = pbr.solid('bk_g', (.45, .45, .47), .6)
    for n, (x0, y0, z0, x1, y1, z1) in B.SHELL.items():
        if n != 'ceil': box('bk_' + n, (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), mat=f if n == 'floor' else w, c=C, bev=0)
    for n, ((x0, y0, z0, x1, y1, z1), s) in B.FURN.items():
        if state in s.split(): box('bk_' + n, (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), mat=g, c=C, bev=.01)
