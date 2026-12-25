"""全尺寸键盘的键位（建模和画贴图共用，不依赖 Blender）。单位 1U=19.05mm；返回 [(x, y, w, h, 行号, 上排字, 主字)…]，x 从左 0 起，y 从下 0 起（空格那排 0，功能键那排 5.25+）。"""
U = .01905
def layout():
    K = []
    def row(y, r, x, items):
        for it in items:
            if isinstance(it, (int, float)): x += it; continue
            t, w = it if isinstance(it, tuple) else (it, 1.); a, b = ('|', '\\') if t == '||\\' else (t.split('|') + [''])[:2] if '|' in t else ('', t); K.append((x, y, w, 1., r, a, b)); x += w
        return x
    row(5.35, 5, 0, ['Esc', 1, 'F1', 'F2', 'F3', 'F4', .5, 'F5', 'F6', 'F7', 'F8', .5, 'F9', 'F10', 'F11', 'F12', .25, 'PrtSc', 'ScrLk', 'Pause'])
    row(4, 4, 0, ['~|`', '!|1', '@|2', '#|3', '$|4', '%|5', '^|6', '&|7', '*|8', '(|9', ')|0', '_|-', '+|=', ('Back', 2), .25, 'Ins', 'Home', 'PgUp', .25, 'Num', '/', '*', '-'])
    row(3, 3, 0, [('Tab', 1.5), *'QWERTYUIOP', '{|[', '}|]', ('||\\', 1.5), .25, 'Del', 'End', 'PgDn', .25, 'Home|7', '^|8', 'PgUp|9'])
    row(2, 2, 0, [('Caps', 1.75), *'ASDFGHJKL', ':|;', '"|\'', ('Enter', 2.25), 3.5, '<|4', '5', '>|6'])
    row(1, 1, 0, [('Shift', 2.25), *'ZXCVBNM', '<|,', '>|.', '?|/', ('Shift', 2.75), 1.25, '↑', 1.25, 'End|1', 'v|2', 'PgDn|3'])
    row(0, 0, 0, [('Ctrl', 1.25), ('Win', 1.25), ('Alt', 1.25), ('', 6.25), ('Alt', 1.25), ('Win', 1.25), ('Menu', 1.25), ('Ctrl', 1.25), .25, '←', '↓', '→', .25, ('Ins|0', 2), 'Del|.'])
    K.append((21.5, 2, 1., 2., 3, '', '+')); K.append((21.5, 0, 1., 2., 1, '', 'Enter')); return K
W, H = 22.5, 6.35      # 键区总宽高（U）
