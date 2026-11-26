"""Object detection with YOLO26n W8A8 (DLC from lesson 5) on the NPU.   python3 detect.py image.jpg  → detect.png
Float32 I/O (no I/O quantization): images [1,3,640,640] NCHW · boxes [1,4,8400] (cx,cy,w,h) · scores [1,80,8400]."""
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import run

DLC = "../models/yolo26n_W8A8_min-max_qnn_dlc.dlc"
COCO = open("../models/coco.txt").read().splitlines()

# preprocess: letterbox 640 (keep aspect, gray 114 padding), /255, NCHW float32
im = Image.open(sys.argv[1]).convert("RGB")
r = 640 / max(im.size)
w, h = round(im.width * r), round(im.height * r)
pad = ((640 - w) // 2, (640 - h) // 2)
canvas = Image.new("RGB", (640, 640), (114, 114, 114))
canvas.paste(im.resize((w, h), Image.BILINEAR), pad)
x = (np.asarray(canvas, np.float32) / 255).transpose(2, 0, 1)[None].copy()

# NPU → two float32 outputs; tell boxes (4×8400) and scores (80×8400) apart by size
outs = sorted((np.frombuffer(b, np.float32) for b in run(DLC, x)), key=len)
boxes, scores = outs[0].reshape(4, 8400), outs[1].reshape(80, 8400)

# postprocess: best class per anchor, keep > 0.25, (cx,cy,w,h) → (x1,y1,x2,y2), NMS, back to the original image
cls, conf = scores.argmax(0), scores.max(0)
m = conf > 0.25
cx, cy, bw, bh = boxes[:, m]
xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
cls, conf = cls[m], conf[m]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


keep = []
for i in np.argsort(-conf):
    if all(cls[j] != cls[i] or iou(xyxy[i], xyxy[j]) < 0.45 for j in keep):
        keep.append(i)

draw = ImageDraw.Draw(im)
for i in keep:
    x1, y1, x2, y2 = (xyxy[i] - [pad[0], pad[1], pad[0], pad[1]]) / r
    draw.rectangle([x1, y1, x2, y2], outline=(255, 107, 26), width=3)
    draw.text((x1 + 4, y1 + 2), f"{COCO[cls[i]]} {conf[i]:.2f}", fill=(255, 255, 255))
    print(f"{COCO[cls[i]]:12s} {conf[i]:.2f}  ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
im.save("detect.png")
