"""网吧的模块清单和光。eve 晚上营业，顶灯暖黄 | late 后半夜，顶灯关了大半，屏幕光为主。"""
MODS = ['room', 'seats', 'hero']
DARK = dict(top=(.01, .012, .02), low=(.02, .02, .025), see=1., fill=.4)
LIGHTS = {'eve': dict(sun=None, sky=DARK), 'late': dict(sun=None, sky=DARK)}
PORTALS = []
