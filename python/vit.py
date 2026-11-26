"""Image classification with MobileViT-S W8A8 (own export, part 4) on the NPU.   python3 vit.py image.jpg
In float32 [1,3,256,256] NCHW, BGR 0..1 · out logits float32 [1,1000]."""
import sys

import numpy as np
from PIL import Image

from common import run

labels = open("../models/mobilenet_v3_large-qnn_dlc-w8a8/labels.txt").read().splitlines()   # ImageNet, same order

# preprocess: short side to 288, center crop 256×256, /255, RGB → BGR, NHWC → NCHW
im = Image.open(sys.argv[1]).convert("RGB")
k = 288 / min(im.size)
im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
l, t = (im.width - 256) // 2, (im.height - 256) // 2
x = np.asarray(im.crop((l, t, l + 256, t + 256)), np.float32) / 255
x = x[:, :, ::-1].transpose(2, 0, 1)[None].copy()

# NPU → float32 logits (unquantized I/O) → softmax
z = np.frombuffer(run("../models/mobilevit_w8a8.dlc", x)[0], np.float32)
p = np.exp(z - z.max())
p /= p.sum()
for i in np.argsort(-p)[:5]:
    print(f"{p[i]:.3f}  {labels[i]}")
