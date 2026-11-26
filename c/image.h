/* image.h: read images (stb_image), bilinear resize to float 0..1, write PNG (stb_image_write). */
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image.h"
#include "third_party/stb_image_write.h"

/* take region (x0, y0, cw, ch) of an RGB w×h image, bilinear resize to W×H, divide by 255, write NHWC into out */
static void resize(const unsigned char* img, int w, int h, int x0, int y0, int cw, int ch, int W, int H, float* out) {
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float sx = x0 + (x + 0.5f) * cw / W - 0.5f, sy = y0 + (y + 0.5f) * ch / H - 0.5f;
      int ax = sx < 0 ? 0 : (int)sx, ay = sy < 0 ? 0 : (int)sy;
      int bx = ax + 1 < w ? ax + 1 : ax, by = ay + 1 < h ? ay + 1 : ay;
      float fx = sx - ax, fy = sy - ay;
      if (fx < 0) fx = 0;
      if (fy < 0) fy = 0;
      for (int c = 0; c < 3; c++) {
        float p = (1 - fx) * (1 - fy) * img[(ay * w + ax) * 3 + c] + fx * (1 - fy) * img[(ay * w + bx) * 3 + c] +
                  (1 - fx) * fy * img[(by * w + ax) * 3 + c] + fx * fy * img[(by * w + bx) * 3 + c];
        out[(y * W + x) * 3 + c] = p / 255;
      }
    }
}
