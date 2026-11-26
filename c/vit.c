/* Image classification with MobileViT-S W8A8 (own export, part 4) on the NPU.   ./vit image.jpg
 * In float32 [1,3,256,256] NCHW, BGR 0..1 · out logits float32 [1,1000]. */
#include "image.h"
#include "qnn.h"

int main(int argc, char** argv) {
  Model m;
  model_open(&m, "../models/mobilevit_w8a8.dlc");

  /* preprocess: short side to 288 then center crop 256, /255 (NHWC RGB) → NCHW BGR */
  int w, h;
  unsigned char* img = stbi_load(argv[1], &w, &h, NULL, 3);
  int c = (w < h ? w : h) * 256 / 288;
  static float t[256 * 256 * 3], x[3 * 256 * 256], z[1000];
  resize(img, w, h, (w - c) / 2, (h - c) / 2, c, c, 256, 256, t);
  for (int k = 0; k < 3; k++)
    for (int i = 0; i < 256 * 256; i++) x[k * 256 * 256 + i] = t[i * 3 + 2 - k];   /* BGR channel k = RGB channel 2−k */

  model_input(&m, x);
  double ms = model_run(&m);       /* median of 50 runs */
  model_output(&m, 0, z);

  float mx = z[0], sum = 0;        /* softmax */
  for (int i = 0; i < 1000; i++) mx = z[i] > mx ? z[i] : mx;
  for (int i = 0; i < 1000; i++) sum += z[i] = expf(z[i] - mx);

  char labels[1000][64];           /* ImageNet labels, same order as MobileNet-V3 */
  FILE* f = fopen("../models/mobilenet_v3_large-qnn_dlc-w8a8/labels.txt", "r");
  for (int i = 0; i < 1000 && fgets(labels[i], 64, f); i++) labels[i][strcspn(labels[i], "\n")] = 0;
  for (int k = 0; k < 5; k++) {
    int b = 0;
    for (int i = 1; i < 1000; i++) b = z[i] > z[b] ? i : b;
    printf("%.3f  %s\n", z[b] / sum, labels[b]);
    z[b] = -1;
  }
  printf("NPU: %.3f ms\n", ms);
  model_close(&m);
}
