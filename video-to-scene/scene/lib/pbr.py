"""材质库：只有标准 PBR 贴图材质，直接能导 glTF / 进 UE。
规矩：Principled BSDF + 图片贴图（base / orm / nor）+ 常数，别的节点一律不用（程序噪声、ColorRamp、几何节点输入都搬不走）。
颜色要变化就画进贴图；墙和大件用 tools/paint.py 画一张专属贴图。渲染专用的小手脚（玻璃透影子、布透光）只在 render_fix() 里加，不进导出文件。
名字前缀有含义：GL_ 玻璃（影子放行）  SH_ 薄纱、灯罩、纸（透光）  LF_ 叶子（透光+镂空）  EM_ 自发光"""
import bpy, os
from .core import ROOT
PBR = ROOT + '/assets/pbr'
_im = {}; _mt = {}
def img(path, data=False):
    k = (path, data)
    if k in _im:
        try: _im[k].name; return _im[k]
        except ReferenceError: pass
    if not os.path.exists(path): raise FileNotFoundError(path)
    im = bpy.data.images.load(path, check_existing=not data); im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; _im[k] = im; return im
def _new(name, tile=1.):
    m = bpy.data.materials.new(name); m.use_nodes = True; m['tile'] = tile; t = m.node_tree; b = t.nodes['Principled BSDF']; return m, t, b
def _tex(t, im, interp='Linear', ext='REPEAT'):
    n = t.nodes.new('ShaderNodeTexImage'); n.image = im; n.interpolation = interp; n.extension = ext; return n
def _find(prefix, kind):
    for e in ('jpg', 'png'):
        if os.path.exists(f'{prefix}_{kind}.{e}'): return f'{prefix}_{kind}.{e}'
def _rgb(c): return (*c[:3], 1.) if hasattr(c, '__len__') else (c, c, c, 1.)
def pbr(name, prefix, tile=1., tint=None, rough=1., metal=1., nor=1., alpha=False, ext='REPEAT', emit=0., coat=0., sheen=0., spec=.5):
    """prefix：贴图路径前缀，后面自动接 _base/_orm/_nor；只写名字就去 assets/pbr 找。tile：一张贴图铺多少米（ubox 用它算 UV）。
    tint：乘在 base 上的颜色（线性值，>1 也行但会被夹到 1）；rough/metal：乘在 orm 上的系数；alpha=True 用 base 的透明通道镂空。同名只建一次。"""
    if name in _mt:
        try: _mt[name].name; return _mt[name]
        except ReferenceError: pass
    p = prefix if '/' in prefix else f'{PBR}/{prefix}'; m, t, b = _new(name, tile); L = t.links.new; bi = _tex(t, img(_find(p, 'base')), ext=ext)
    if tint is None: L(bi.outputs[0], b.inputs['Base Color'])
    else:
        x = t.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; x.inputs[0].default_value = 1.; x.inputs[7].default_value = _rgb(tint); L(bi.outputs[0], x.inputs[6]); L(x.outputs[2], b.inputs['Base Color'])
    o = _find(p, 'orm')
    if o:
        oi = _tex(t, img(o, True), ext=ext); s = t.nodes.new('ShaderNodeSeparateColor'); L(oi.outputs[0], s.inputs[0])
        for ch, k, inp in ((1, rough, 'Roughness'), (2, metal, 'Metallic')):
            if k == 1.: L(s.outputs[ch], b.inputs[inp])
            elif k == 0.: b.inputs[inp].default_value = 0.
            else: q = t.nodes.new('ShaderNodeMath'); q.operation = 'MULTIPLY'; q.use_clamp = True; q.inputs[1].default_value = k; L(s.outputs[ch], q.inputs[0]); L(q.outputs[0], b.inputs[inp])
    else: b.inputs['Roughness'].default_value = min(1., .7 * rough)
    n = _find(p, 'nor')
    if n and nor: ni = _tex(t, img(n, True), ext=ext); nm = t.nodes.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = nor; L(ni.outputs[0], nm.inputs['Color']); L(nm.outputs[0], b.inputs['Normal'])
    if alpha: L(bi.outputs[1], b.inputs['Alpha'])
    if emit: L(bi.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = emit
    b.inputs['Coat Weight'].default_value = coat; b.inputs['Sheen Weight'].default_value = sheen; b.inputs['Specular IOR Level'].default_value = spec
    _mt[name] = m; return m
def solid(name, color, rough=.5, wear='plastic', tile=.35, metal=0., nor=.5, **k):
    """单色的东西也别纯平：颜色乘在一张磨损底纹上。wear: plastic 哑光塑料 | scratch 亮面烤漆 | dust 落灰 | brushed 拉丝 | metal 旧钢镀铬 | weave 平布 | knit 针织 | leather 皮 | paper 纸。
    rough 是想要的平均粗糙度；金属用 wear='brushed'/'metal' 且 metal=1。"""
    avg = dict(plastic=.52, scratch=.46, dust=.72, brushed=.39, metal=.42, weave=.91, knit=.95, leather=.52, paper=.86)[wear]
    return pbr(name, 'grunge_' + wear, tile, color, min(1.9, rough / avg), metal, nor, **k)
def own(name, sub, tile=1., **k):
    """自己画的贴图：sub 是 scene/ 下的前缀，比如 'apt/tex/shell/wall_w'"""
    return pbr(name, f'{ROOT}/scene/{sub}', tile, **k)
def glass(name='GL_clear', tint=(.97, .985, .975), rough=.0, ior=1.45, dirt=None, tile=1.):
    """玻璃、透明塑料。要有厚度（box 或双壁 lathe），别用单面片。dirt：贴图前缀，用它的 orm 做脏手印（粗糙度）。"""
    if name in _mt:
        try: _mt[name].name; return _mt[name]
        except ReferenceError: pass
    m, t, b = _new(name, tile); b.inputs['Base Color'].default_value = _rgb(tint); b.inputs['Roughness'].default_value = rough; b.inputs['IOR'].default_value = ior; b.inputs['Transmission Weight'].default_value = 1.
    if dirt:
        p = dirt if '/' in dirt else f'{PBR}/{dirt}'; oi = _tex(t, img(_find(p, 'orm'), True)); s = t.nodes.new('ShaderNodeSeparateColor'); t.links.new(oi.outputs[0], s.inputs[0]); t.links.new(s.outputs[1], b.inputs['Roughness'])
    _mt[name] = m; return m
def emit(name, color=(1, 1, 1), strength=5., image=None):
    """自发光：屏幕、灯管、灯泡。image 是贴图绝对路径（屏幕内容）。真正照亮屋子的灯另外放灯光物体，别指望小灯泡面片。"""
    if name in _mt:
        try: _mt[name].name; return _mt[name]
        except ReferenceError: pass
    m, t, b = _new(name); b.inputs['Base Color'].default_value = (.02, .02, .02, 1); b.inputs['Roughness'].default_value = .25; b.inputs['Emission Color'].default_value = _rgb(color); b.inputs['Emission Strength'].default_value = strength
    if image: n = _tex(t, img(image), ext='EXTEND'); t.links.new(n.outputs[0], b.inputs['Emission Color'])
    _mt[name] = m; return m
def reset(): _mt.clear(); _im.clear()
# ---------- 只在渲染时加，不导出 ----------
def render_fix():
    """GL_：影子光线直接穿过去（Cycles 关了焦散，不这样玻璃会挡住太阳）；SH_/LF_：加一层透光。"""
    for m in bpy.data.materials:
        if not m.use_nodes or m.get('fixed'): continue
        t = m.node_tree; b = t.nodes.get('Principled BSDF'); o = next((n for n in t.nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if not b or not o: continue
        L = t.links.new
        if m.name.startswith('GL_'):
            lp = t.nodes.new('ShaderNodeLightPath'); tr = t.nodes.new('ShaderNodeBsdfTransparent'); c = b.inputs['Base Color'].default_value; tr.inputs[0].default_value = tuple(x * .95 for x in c[:3]) + (1,); mx = t.nodes.new('ShaderNodeMixShader')
            mm = t.nodes.new('ShaderNodeMath'); mm.operation = 'MAXIMUM'; L(lp.outputs['Is Shadow Ray'], mm.inputs[0]); L(lp.outputs['Is Diffuse Ray'], mm.inputs[1]); L(mm.outputs[0], mx.inputs[0]); L(b.outputs[0], mx.inputs[1]); L(tr.outputs[0], mx.inputs[2]); L(mx.outputs[0], o.inputs[0]); m['fixed'] = 1
        elif m.name.startswith(('SH_', 'LF_')):
            tl = t.nodes.new('ShaderNodeBsdfTranslucent'); s = b.inputs['Base Color']
            if s.is_linked: L(s.links[0].from_socket, tl.inputs[0])
            else: tl.inputs[0].default_value = s.default_value
            mx = t.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = m.get('through', .45); L(b.outputs[0], mx.inputs[1]); L(tl.outputs[0], mx.inputs[2]); src = mx.outputs[0]
            if b.inputs['Alpha'].is_linked:      # 镂空也要作用到透光那层
                tr = t.nodes.new('ShaderNodeBsdfTransparent'); m2 = t.nodes.new('ShaderNodeMixShader'); L(b.inputs['Alpha'].links[0].from_socket, m2.inputs[0]); L(tr.outputs[0], m2.inputs[1]); L(src, m2.inputs[2]); src = m2.outputs[0]; t.links.remove(b.inputs['Alpha'].links[0]); b.inputs['Alpha'].default_value = 1.
            elif b.inputs['Alpha'].default_value < 1:
                tr = t.nodes.new('ShaderNodeBsdfTransparent'); m2 = t.nodes.new('ShaderNodeMixShader'); m2.inputs[0].default_value = b.inputs['Alpha'].default_value; L(tr.outputs[0], m2.inputs[1]); L(src, m2.inputs[2]); src = m2.outputs[0]; b.inputs['Alpha'].default_value = 1.
            L(src, o.inputs[0]); m['fixed'] = 1
