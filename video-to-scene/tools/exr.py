"""EXR 读写（线性浮点 RGB，numpy HxWx3）。"""
import OpenEXR, Imath, numpy as np
def read(p, dtype='f4'):
    with OpenEXR.File(str(p)) as f:
        ch = f.channels()
        if 'RGB' in ch: return np.asarray(ch['RGB'].pixels, dtype)
        if 'RGBA' in ch: return np.asarray(ch['RGBA'].pixels, dtype)[..., :3]
        ks = {k.split('.')[-1]: k for k in ch}; return np.stack([np.asarray(ch[ks[c]].pixels, dtype) for c in 'RGB'], -1)
def write(p, a):
    with OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB': np.ascontiguousarray(a.astype('f2'))}) as f: f.write(str(p))
