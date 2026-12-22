// Sea3D-RP2040 - pipeline objects.
//
// Like a Vulkan pipeline, everything that shapes the per-pixel loop is fixed when the pipeline type is declared:
//   s3d::Pipeline<s3d::RGB565, s3d::DEPTH_16, s3d::shader::Standard<s3d::TEX_RGB565>, s3d::OPT_PERSPECTIVE> pipe;
// The compiler then generates one specialised rasterizer (placed in SRAM) for that combination only.
// Cull mode stays a runtime field.
// SPDX-License-Identifier: MIT
#pragma once
#include "shaders.h"

namespace s3d {

struct PipelineState {
  RasterFn raster;
  uint32_t needs;
  ColorFormat colorFormat;
  DepthFormat depthFormat;
  CullMode cull = CULL_BACK;
  bool needsTexture = false;   // the shader samples the material texture
};

template <ColorFormat CF, DepthFormat DF, class SH, uint32_t OPT = 0>
struct Pipeline : PipelineState {
  Pipeline() {
    raster = &Raster<CF, DF, SH, OPT>::draw;
    needs = SH::NEEDS;
    colorFormat = CF;
    depthFormat = DF;
    needsTexture = SH::TEXEL != 0;
  }
};

}  // namespace s3d
