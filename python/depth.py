"""Depth estimation with MiDaS W8A8 on the NPU.   python3 depth.py image.jpg  → depth.png"""
import sys

import numpy as np
from PIL import Image

from common import dequantize, quantize, read_meta, run

dlc, inp, (out,) = read_meta("../models/midas-qnn_dlc-w8a8")

# preprocess: plain resize to 256×256, RGB 0..1, NHWC, quantize (zero_point = 24)
im = Image.open(sys.argv[1]).convert("RGB")
x = quantize(np.asarray(im.resize((256, 256), Image.BILINEAR), np.float32)[None] / 255, inp)

# NPU → dequantize → relative inverse depth (larger = closer)
q = np.frombuffer(run(dlc, x)[0], np.uint8).reshape(256, 256)
d = dequantize(q, out)
d = (255 * (d - d.min()) / (d.max() - d.min())).astype(np.uint8)
Image.fromarray(d).resize(im.size, Image.BILINEAR).save("depth.png")
print("wrote depth.png")
