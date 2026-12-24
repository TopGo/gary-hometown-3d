"""EXR -> jpg 预览：自动曝光 + 近似手机曲线。tonemap.py in.exr out.jpg [ev]"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import exr, numpy as np, cv2
def tm(x, ev=0., key=.20):
    Y = x @ np.array([.2126, .7152, .0722], 'f4'); lo = np.exp(np.mean(np.log(np.clip(Y, 1e-4, np.percentile(Y, 95)) + 1e-4))); x = x * key / lo * 2 ** ev
    a, b, c, d, e = 2.51, .03, 2.43, .59, .14; y = np.clip((x * .8 * (a * x * .8 + b)) / (x * .8 * (c * x * .8 + d) + e), 0, 1)
    return np.where(y <= .0031308, 12.92 * y, 1.055 * np.power(np.clip(y, 1e-6, 1), 1 / 2.4) - .055)
if __name__ == '__main__':
    x = exr.read(sys.argv[1]); os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    cv2.imwrite(sys.argv[2], (tm(x, float(sys.argv[3]) if len(sys.argv) > 3 else 0.)[..., ::-1] * 255 + .5).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 92]); print('IMG', sys.argv[2])
