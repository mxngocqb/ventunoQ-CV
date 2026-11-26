"""Semantic segmentation with DeepLabV3+ W8A8 on the NPU.   python3 segment.py image.jpg  → segment.png"""
import sys

import numpy as np
from PIL import Image

from common import quantize, read_meta, run

M = "../models/deeplabv3_plus_mobilenet-qnn_dlc-w8a8"
dlc, inp, _ = read_meta(M)
labels = open(f"{M}/labels.txt").read().splitlines()

# preprocess: plain resize to 520×520, RGB 0..1, NHWC, quantize
im = Image.open(sys.argv[1]).convert("RGB")
x = quantize(np.asarray(im.resize((520, 520), Image.BILINEAR), np.float32)[None] / 255, inp)

# NPU → mask of class indices (ArgMax is inside the model), scaled to the image with nearest
m = np.frombuffer(run(dlc, x)[0], np.uint8).reshape(520, 520)
m = np.asarray(Image.fromarray(m).resize(im.size, Image.NEAREST))
colors = (np.arange(21)[:, None] * [37, 91, 151] % 256).astype(np.uint8)    # one color per class
img = np.asarray(im)
overlay = np.where(m[..., None] > 0, (img * 0.5 + colors[m] * 0.5).astype(np.uint8), img)
Image.fromarray(overlay).save("segment.png")
print("wrote segment.png · classes found:", ", ".join(labels[c] for c in np.unique(m) if c > 0))
