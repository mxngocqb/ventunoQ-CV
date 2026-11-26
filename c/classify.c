/* Image classification with MobileNet-V3 W8A8 on the NPU.   ./classify image.jpg */
#include "image.h"
#include "qnn.h"

#define M "../models/mobilenet_v3_large-qnn_dlc-w8a8/"

int main(int argc, char** argv) {
  Model m;
  model_open(&m, M "mobilenet_v3_large.dlc");

  /* preprocess: short side to 256 then center crop 224 ≡ centered square of side min·224/256, resized to 224×224 */
  int w, h;
  unsigned char* img = stbi_load(argv[1], &w, &h, NULL, 3);
  int c = (w < h ? w : h) * 224 / 256;
  static float x[224 * 224 * 3], z[1000];
  resize(img, w, h, (w - c) / 2, (h - c) / 2, c, c, 224, 224, x);

  model_input(&m, x);              /* quantize with the input tensor's scale/offset */
  double ms = model_run(&m);       /* median of 50 runs */
  model_output(&m, 0, z);          /* dequantized logits */

  float mx = z[0], sum = 0;        /* softmax */
  for (int i = 0; i < 1000; i++) mx = z[i] > mx ? z[i] : mx;
  for (int i = 0; i < 1000; i++) sum += z[i] = expf(z[i] - mx);

  char labels[1000][64];
  FILE* f = fopen(M "labels.txt", "r");
  for (int i = 0; i < 1000 && fgets(labels[i], 64, f); i++) labels[i][strcspn(labels[i], "\n")] = 0;
  for (int k = 0; k < 5; k++) {    /* top 5 */
    int b = 0;
    for (int i = 1; i < 1000; i++) b = z[i] > z[b] ? i : b;
    printf("%.3f  %s\n", z[b] / sum, labels[b]);
    z[b] = -1;
  }
  printf("NPU: %.3f ms\n", ms);
  model_close(&m);
}
