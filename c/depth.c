/* Depth estimation with MiDaS W8A8 on the NPU.   ./depth image.jpg  → depth.png */
#include "image.h"
#include "qnn.h"

int main(int argc, char** argv) {
  Model m;
  model_open(&m, "../models/midas-qnn_dlc-w8a8/midas.dlc");

  int w, h;   /* preprocess: plain resize to 256×256, RGB 0..1, NHWC */
  unsigned char* img = stbi_load(argv[1], &w, &h, NULL, 3);
  static float x[256 * 256 * 3], d[256 * 256];
  resize(img, w, h, 0, 0, w, h, 256, 256, x);

  model_input(&m, x);              /* quantize: zero_point = 24 is in the tensor's offset */
  double ms = model_run(&m);       /* median of 50 runs */
  model_output(&m, 0, d);          /* relative inverse depth: larger = closer */

  float lo = d[0], hi = d[0];      /* normalize to 0..255 for a grayscale image */
  for (int i = 0; i < 256 * 256; i++) lo = d[i] < lo ? d[i] : lo, hi = d[i] > hi ? d[i] : hi;
  static unsigned char g[256 * 256];
  for (int i = 0; i < 256 * 256; i++) g[i] = 255 * (d[i] - lo) / (hi - lo);
  stbi_write_png("depth.png", 256, 256, 1, g, 256);
  printf("wrote depth.png · depth %.0f..%.0f · NPU: %.3f ms\n", lo, hi, ms);
  model_close(&m);
}
