"""道具台的光：side 侧窗天光加一点太阳（默认）| warm 台灯夜 | soft 匀光"""
import math
MODS = ['studio']; PORTALS = []
LIGHTS = {'side': dict(sun=(250, 34, 3.2, (1., .90, .78), 1.2), sky=dict(top=(.35, .48, .75), low=(.80, .82, .85), at=.5, see=.6, fill=.9)), 'warm': dict(sun=(300, 40, 1.6, (1., .72, .45), 4.), sky=dict(top=(.03, .035, .05), low=(.03, .025, .02), at=.3, see=1., fill=1.)), 'soft': dict(sun=None, sky=dict(top=(.8, .85, 1), low=(1, 1, 1), see=1, fill=1.2))}
