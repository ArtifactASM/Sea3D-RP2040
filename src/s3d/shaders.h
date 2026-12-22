// Sea3D-RP2040 - built-in fragment shaders.
//
// A shader is a struct with:
//   enum : uint32_t { NEEDS = NEED_UV | NEED_LIGHT_RGB | ... };   // varyings it reads
//   enum : int { TEXEL = 0 or 1 };                                 // 1: the rasterizer computes f.texel
//   static S3D_INLINE Rgb shade(const Frag& f);                    // returns 0..255 per channel (may exceed 255)
// It is compiled into the rasterizer loop of the pipeline that uses it (no call per pixel).
// SPDX-License-Identifier: MIT
#pragma once
#include "raster.h"

namespace s3d {

enum ShaderFlags : uint32_t {
  SHADE_LIGHT = 1u << 0,       // multiply by the grey light intensity
  SHADE_LIGHT_RGB = 1u << 1,   // multiply by the coloured light
  SHADE_FOG = 1u << 2,         // blend toward the fog colour
  SHADE_TINT = 1u << 3,        // multiply the texel by the material colour
};

static S3D_INLINE Rgb applyFog(Rgb c, const Frag& f) {
  const FogParams* p = f.fogp;
  int k = f.fog;   // 0..16384
  if (k <= 0) return c;
  if (k > 16384) k = 16384;
  c.r += ((p->r - c.r) * k) >> 14;
  c.g += ((p->g - c.g) * k) >> 14;
  c.b += ((p->b - c.b) * k) >> 14;
  return c;
}

namespace shader {

// Texture (or material colour if TF == TEX_NONE), optionally lit and fogged.
template <TexFormat TF, uint32_t FLAGS = SHADE_LIGHT_RGB>
struct Standard {
  enum : uint32_t {
    NEEDS = (TF != TEX_NONE ? NEED_UV : 0u) | ((FLAGS & SHADE_LIGHT_RGB) ? NEED_LIGHT_RGB : 0u) |
            ((FLAGS & SHADE_LIGHT) ? NEED_LIGHT : 0u) | ((FLAGS & SHADE_FOG) ? NEED_FOG : 0u)
  };
  enum : int { TEXEL = TF != TEX_NONE };   // ask the rasterizer for f.texel
  static S3D_INLINE Rgb shade(const Frag& f) {
    Rgb c;
    if (TF != TEX_NONE) {
      c = fetchTexel<TF>(f.texData, f.texel);
      if (FLAGS & SHADE_TINT) { c.r = c.r * f.mat->r >> 8; c.g = c.g * f.mat->g >> 8; c.b = c.b * f.mat->b >> 8; }
    } else {
      c = Rgb{f.mat->r, f.mat->g, f.mat->b};
    }
    if (FLAGS & (SHADE_LIGHT | SHADE_LIGHT_RGB)) { c.r = c.r * f.lr >> 14; c.g = c.g * f.lg >> 14; c.b = c.b * f.lb >> 14; }
    if (FLAGS & SHADE_FOG) c = applyFog(c, f);
    return c;
  }
};

// Debug views
struct ShowUV {   // texture coordinates as red/green
  enum : uint32_t { NEEDS = NEED_UV };
  enum : int { TEXEL = 0 };
  static S3D_INLINE Rgb shade(const Frag& f) { return Rgb{(f.u >> 8) & 255, (f.v >> 8) & 255, 96}; }
};
struct ShowLight {   // Gouraud light only
  enum : uint32_t { NEEDS = NEED_LIGHT_RGB };
  enum : int { TEXEL = 0 };
  static S3D_INLINE Rgb shade(const Frag& f) { return Rgb{f.lr >> 6, f.lg >> 6, f.lb >> 6}; }
};

}  // namespace shader
}  // namespace s3d
