#!/usr/bin/env python3
"""拼联系表：sheet.py out.jpg cols width img1 img2 ...  每格左上角写文件名"""
import sys
from PIL import Image, ImageDraw, ImageFont
out, cols, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
files = sys.argv[4:]
ims = []
for f in files:
    im = Image.open(f).convert("RGB")
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lab = f.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    try:
        fnt = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(14, w // 28))
    except Exception:
        fnt = None
    d.rectangle([4, 4, 10 + d.textlength(lab, font=fnt), 10 + (w // 24)], fill=(0, 0, 0))
    d.text((7, 5), lab, fill=(255, 255, 0), font=fnt)
    ims.append(im)
h = max(i.height for i in ims)
rows = (len(ims) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
for k, im in enumerate(ims):
    sheet.paste(im, ((k % cols) * w, (k // cols) * h))
sheet.save(out, quality=88)
print(out, sheet.size)
