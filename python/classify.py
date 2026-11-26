"""Image classification with MobileNet-V3 W8A8 on the NPU.   python3 classify.py image.jpg"""
import sys

import numpy as np
from PIL import Image

from common import dequantize, quantize, read_meta, run

M = "../models/mobilenet_v3_large-qnn_dlc-w8a8"
dlc, inp, (out,) = read_meta(M)
labels = open(f"{M}/labels.txt").read().splitlines()

# preprocess: short side to 256, center crop 224×224, RGB 0..1, NHWC, quantize
im = Image.open(sys.argv[1]).convert("RGB")
k = 256 / min(im.size)
im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
l, t = (im.width - 224) // 2, (im.height - 224) // 2
x = quantize(np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32)[None] / 255, inp)

# NPU → dequantize logits → softmax
q = np.frombuffer(run(dlc, x)[0], np.uint8)
z = dequantize(q, out)
p = np.exp(z - z.max())
p /= p.sum()
for i in np.argsort(-p)[:5]:
    print(f"{p[i]:.3f}  {labels[i]}")
