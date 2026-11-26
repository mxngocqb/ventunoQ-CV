/* Object detection with YOLO26n W8A8 (DLC from lesson 5) on the NPU.   ./detect image.jpg
 * Float32 I/O: images [1,3,640,640] NCHW · boxes [1,4,8400] (cx,cy,w,h) · scores [1,80,8400]. */
#include "image.h"
#include "qnn.h"

#define N 8400

static float iou(const float* a, const float* b) {
  float w = fmaxf(0, fminf(a[2], b[2]) - fmaxf(a[0], b[0])), h = fmaxf(0, fminf(a[3], b[3]) - fmaxf(a[1], b[1]));
  return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
}

int main(int argc, char** argv) {
  Model m;
  model_open(&m, "../models/yolo26n_W8A8_min-max_qnn_dlc.dlc");

  /* preprocess: letterbox 640 (keep aspect, pad 114/255), NHWC → NCHW */
  int w, h;
  unsigned char* img = stbi_load(argv[1], &w, &h, NULL, 3);
  float r = 640.f / (w > h ? w : h);
  int nw = w * r + 0.5f, nh = h * r + 0.5f, px = (640 - nw) / 2, py = (640 - nh) / 2;
  static float t[640 * 640 * 3], x[3 * 640 * 640];
  resize(img, w, h, 0, 0, w, h, nw, nh, t);
  for (int c = 0; c < 3; c++)
    for (int y = 0; y < 640; y++)
      for (int i = 0; i < 640; i++) {
        int in = y >= py && y < py + nh && i >= px && i < px + nw;
        x[(c * 640 + y) * 640 + i] = in ? t[((y - py) * nw + i - px) * 3 + c] : 114.f / 255;
      }

  model_input(&m, x);
  double ms = model_run(&m);       /* median of 50 runs */
  static float o0[80 * N], o1[80 * N];   /* two outputs: tell boxes (4·N) and scores (80·N) apart by size */
  model_output(&m, 0, o0), model_output(&m, 1, o1);
  float *box = num_elements(&m.out[0]) == 4 * N ? o0 : o1, *score = box == o0 ? o1 : o0;

  /* postprocess: best class per anchor, keep > 0.25, convert to (x1,y1,x2,y2), NMS IoU 0.45 */
  static float boxes[N][4], conf[N];
  static int cls[N], n = 0, keep[N], nk = 0;
  for (int j = 0; j < N; j++) {
    int k = 0;
    for (int c = 1; c < 80; c++) k = score[c * N + j] > score[k * N + j] ? c : k;
    if (score[k * N + j] < 0.25f) continue;
    float cx = box[j], cy = box[N + j], bw = box[2 * N + j], bh = box[3 * N + j];
    boxes[n][0] = cx - bw / 2, boxes[n][1] = cy - bh / 2, boxes[n][2] = cx + bw / 2, boxes[n][3] = cy + bh / 2;
    conf[n] = score[k * N + j], cls[n++] = k;
  }
  for (;;) {   /* repeatedly take the best remaining box, drop same-class boxes that overlap it */
    int b = -1;
    for (int i = 0; i < n; i++) if (conf[i] > 0 && (b < 0 || conf[i] > conf[b])) b = i;
    if (b < 0) break;
    keep[nk++] = b;
    for (int i = 0; i < n; i++) if (i != b && cls[i] == cls[b] && iou(boxes[i], boxes[b]) > 0.45f) conf[i] = 0;
    conf[b] = -conf[b];   /* mark as kept, keep the value for printing */
  }

  char names[80][32];
  FILE* f = fopen("../models/coco.txt", "r");
  for (int i = 0; i < 80 && fgets(names[i], 32, f); i++) names[i][strcspn(names[i], "\n")] = 0;
  for (int k = 0; k < nk; k++) {   /* remove padding, divide by r: back to original image coordinates */
    float* b = boxes[keep[k]];
    printf("%-12s %.2f  (%.0f, %.0f, %.0f, %.0f)\n", names[cls[keep[k]]], -conf[keep[k]],
           (b[0] - px) / r, (b[1] - py) / r, (b[2] - px) / r, (b[3] - py) / r);
  }
  printf("%d objects · NPU: %.3f ms\n", nk, ms);
  model_close(&m);
}
