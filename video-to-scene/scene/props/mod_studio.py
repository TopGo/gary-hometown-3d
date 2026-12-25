"""小台子：一块旧木桌面 + 侧光，专门看道具。state 选摆哪几样。"""
from props.kit import *
def build(state, light):
    from props import headphones as HP, usb as US, gamepad as GP, crt as CR, lcd as LC
    C = coll('studio'); box('st_table', (2.4, 1.6, .03), (0, 0, -.015), mat=pbr.pbr('st_wood', 'bamboo_veneer', 1.2), c=C, bev=.002); box('st_wall', (4, .05, 2.4), (0, 1.2, .9), mat=pbr.pbr('st_wall', 'plastered_wall_04', 2.), c=C, bev=0)
    def at(e, x=0, y=0, z=0, rz=0, rx=0, ry=0): e.location = (x, y, z); e.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz)); return e
    S = lambda *a: state in a      # 台子上人坐在 -Y 边，所以道具默认都转 180°
    if S('hp', 'all'): at(HP.headphones('stand'), -.24, 0, 0, 180 - 25); at(HP.headphones('flat'), .16, .0, 0, 180); r = box('st_rail', (.30, .035, .03), (.60, .10, .52), mat=M_blk(), c=C, bev=.012); at(HP.headphones('hang'), .60, .10, .535, 180 - 20)
    if S('mic', 'all'): at(HP.headphones('stand', mic=True), 0 if state == 'mic' else -.60, 0, 0, 180 - 35)
    if S('usb', 'all'): z = 0 if state == 'usb' else .45; at(US.usb(), 0, -z, 0, 200); at(US.usb(open=True), .10, .02 - z, 0, 170); at(US.usb(tape=False, burnt=True), -.10, .03 - z, 0, 240)
    if S('pad', 'all'): z = 0 if state == 'pad' else .55; at(GP.gamepad('bw'), -.12, -z, 0, 180); at(GP.gamepad('black'), .12, -z, 0, 150)
    if S('crt'): at(CR.crt_pc(), 0, .1, 0, 180)
    if S('crtw'): at(CR.crt_monitor('white'), 0, .1, 0, 180); at(CR.crt_monitor('beige', True), .5, .1, 0, 20); at(CR.tower('desktop'), -.5, .2, 0, 200)
    if S('lcd', 'black'): at(LC.monitor(), 0, .12, 0, 180); at(LC.keyboard(), 0, -.16, 0, 180); at(LC.mouse(), .30, -.16, 0, 180); at(LC.phone(), -.32, -.16, 0, 20); at(LC.lcd_old(), .56, .15, 0, 160); at(LC.monitor(), -.62, .15, 0, 25)
    if S('kb'): at(CR.keyboard_old(), 0, 0, 0, 180)
    if S('kb2'): at(LC.keyboard(), 0, 0, 0, 180); at(LC.mouse(), .30, -.02, 0, 185)
    if S('count'): [at(f(), i * .5) for i, f in enumerate((lambda: HP.headphones('stand'), lambda: HP.headphones('stand', mic=True), lambda: US.usb(open=True), GP.gamepad, CR.crt_monitor, CR.keyboard_old, CR.tower, lambda: CR.tower('tower'), CR.modem, CR.phone, LC.lcd_old, LC.monitor, LC.keyboard, LC.mouse, LC.phone))]
