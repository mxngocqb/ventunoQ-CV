/* Semantic segmentation with DeepLabV3+ W8A8 on the NPU.   ./segment image.jpg  → segment.png */
#include "image.h"
#include "qnn.h"

#define S 520

int main(int argc, char** argv) {
  Model m;
  model_open(&m, "../models/deeplabv3_plus_mobilenet-qnn_dlc-w8a8/deeplabv3_plus_mobilenet.dlc");

  int w, h;   /* preprocess: plain resize to 520×520, RGB 0..1, NHWC */
  unsigned char* img = stbi_load(argv[1], &w, &h, NULL, 3);
  static float x[S * S * 3], mask[S * S];
  resize(img, w, h, 0, 0, w, h, S, S, x);

  model_input(&m, x);
  double ms = model_run(&m);       /* median of 50 runs */
  model_output(&m, 0, mask);       /* class index 0..20 (ArgMax is inside the model) */

  /* color overlay on the original image; nearest lookup (never interpolate class indices) */
  for (int y = 0; y < h; y++)
    for (int x0 = 0; x0 < w; x0++) {
      int c = (int)mask[(y * S / h) * S + x0 * S / w];
      unsigned char* p = img + (y * w + x0) * 3;
      if (c) p[0] = (p[0] + c * 37 % 256) / 2, p[1] = (p[1] + c * 91 % 256) / 2, p[2] = (p[2] + c * 151 % 256) / 2;
    }
  stbi_write_png("segment.png", w, h, 3, img, w * 3);
  printf("wrote segment.png · NPU: %.3f ms\n", ms);
  model_close(&m);
}
