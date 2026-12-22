// Sea3D-RP2040 - pixel packing, dithering and texture sampling (all inlined into the rasterizer).
// SPDX-License-Identifier: MIT
#pragma once
#include "types.h"

namespace s3d {

extern const uint8_t kBayer4[16];   // 0..15

template <ColorFormat CF> struct PixelTraits;
template <> struct PixelTraits<RGB565> { typedef uint16_t T; };
template <> struct PixelTraits<RGB332> { typedef uint8_t T; };
template <> struct PixelTraits<RGB222> { typedef uint8_t T; };
template <> struct PixelTraits<L8> { typedef uint8_t T; };

template <DepthFormat DF> struct DepthTraits { typedef uint8_t T; enum { SHIFT = 8 }; };
template <> struct DepthTraits<DEPTH_16> { typedef uint16_t T; enum { SHIFT = 0 }; };

static S3D_INLINE int clamp255(int v) { return v > 255 ? 255 : v; }

// r,g,b >= 0 (may exceed 255: over-bright light is clamped here)
template <ColorFormat CF, bool DITHER>
static S3D_INLINE typename PixelTraits<CF>::T packPixel(int r, int g, int b, int x, int y) {
  r = clamp255(r); g = clamp255(g); b = clamp255(b);
  if (CF == RGB565) {
    if (DITHER) { int d = kBayer4[((y & 3) << 2) | (x & 3)]; r = clamp255(r + (d >> 1)); g = clamp255(g + (d >> 2)); b = clamp255(b + (d >> 1)); }
    return (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
  } else if (CF == RGB332) {
    if (DITHER) { int d = kBayer4[((y & 3) << 2) | (x & 3)]; r = clamp255(r + (d << 1)); g = clamp255(g + (d << 1)); b = clamp255(b + (d << 2)); }
    return (uint8_t)((r & 0xE0) | ((g & 0xE0) >> 3) | (b >> 6));
  } else if (CF == RGB222) {
    if (DITHER) { int d = kBayer4[((y & 3) << 2) | (x & 3)] << 2; r = clamp255(r + d); g = clamp255(g + d); b = clamp255(b + d); }
    else { r = clamp255(r + 32); g = clamp255(g + 32); b = clamp255(b + 32); }   // round to nearest level
    return (uint8_t)(((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6));
  } else {
    int l = (r * 77 + g * 150 + b * 29) >> 8;
    return (uint8_t)l;
  }
}

// Runtime packer (clear colours, callbacks).
static inline uint32_t packColor(ColorFormat f, int r, int g, int b) {
  switch (f) {
    case RGB565: return packPixel<RGB565, false>(r, g, b, 0, 0);
    case RGB332: return packPixel<RGB332, false>(r, g, b, 0, 0);
    case RGB222: return packPixel<RGB222, false>(r, g, b, 0, 0);
    default: return packPixel<L8, false>(r, g, b, 0, 0);
  }
}
// Expand a framebuffer pixel back to 8-bit channels.
static inline Rgb unpackColor(ColorFormat f, uint32_t p) {
  switch (f) {
    case RGB565: return Rgb{(int)((p >> 8) & 0xF8), (int)((p >> 3) & 0xFC), (int)((p << 3) & 0xF8)};
    case RGB332: return Rgb{(int)(p & 0xE0), (int)((p << 3) & 0xE0), (int)((p << 6) & 0xC0)};
    case RGB222: return Rgb{(int)(((p >> 4) & 3) * 85), (int)(((p >> 2) & 3) * 85), (int)((p & 3) * 85)};
    default: return Rgb{(int)p, (int)p, (int)p};
  }
}

// Texel by index (row-major), expanded to 8-bit channels.
template <TexFormat TF>
static S3D_INLINE Rgb fetchTexel(const void* data, uint32_t idx) {
  if (TF == TEX_RGB565) {
    uint32_t c = ((const uint16_t*)data)[idx];
    return Rgb{(int)((c >> 8) & 0xF8), (int)((c >> 3) & 0xFC), (int)((c << 3) & 0xF8)};
  } else if (TF == TEX_RGB332) {
    uint32_t c = ((const uint8_t*)data)[idx];
    return Rgb{(int)(c & 0xE0), (int)((c << 3) & 0xE0), (int)((c << 6) & 0xC0)};
  } else {
    int c = ((const uint8_t*)data)[idx];
    return Rgb{c, c, c};
  }
}

// u, v: texel coordinates in Q8 (repeat wrapping).
template <TexFormat TF>
static S3D_INLINE Rgb sampleNearest(const Texture* t, int u, int v) {
  uint32_t idx = ((uint32_t)((v >> 8) & (t->height - 1)) << t->log2w) | (uint32_t)((u >> 8) & (t->width - 1));
  if (TF == TEX_RGB565) {
    uint32_t c = ((const uint16_t*)t->data)[idx];
    return Rgb{(int)((c >> 8) & 0xF8), (int)((c >> 3) & 0xFC), (int)((c << 3) & 0xF8)};
  } else if (TF == TEX_RGB332) {
    uint32_t c = ((const uint8_t*)t->data)[idx];
    return Rgb{(int)(c & 0xE0), (int)((c << 3) & 0xE0), (int)((c << 6) & 0xC0)};
  } else {
    int c = ((const uint8_t*)t->data)[idx];
    return Rgb{c, c, c};
  }
}

}  // namespace s3d
