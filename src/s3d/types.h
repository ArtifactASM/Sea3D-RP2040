// Sea3D-RP2040 - formats, resources and scene parameters.
// SPDX-License-Identifier: MIT
#pragma once
#include "config.h"
#include "math.h"

namespace s3d {

// ---------------- formats ----------------
enum ColorFormat : uint8_t {
  RGB565 = 0,   // 16 bpp, native format of most SPI TFTs
  RGB332 = 1,   // 8 bpp
  RGB222 = 2,   // 6 bits in one byte (0..63), no dithering needed for flat-shaded looks
  L8 = 3,       // 8-bit grey
};
enum DepthFormat : uint8_t {
  DEPTH_NONE = 0,
  DEPTH_8 = 1,    // 1/z quantised on 8 bits: 1 byte per pixel, coarse (use nearZ >= 0.3 m)
  DEPTH_16 = 2,   // 1/z on 16 bits
};
enum TexFormat : uint8_t { TEX_NONE = 0, TEX_RGB565 = 1, TEX_RGB332 = 2, TEX_L8 = 3 };
enum CullMode : uint8_t { CULL_NONE = 0, CULL_BACK = 1, CULL_FRONT = 2 };

static inline int colorBytes(ColorFormat f) { return f == RGB565 ? 2 : 1; }
static inline int depthBytes(DepthFormat f) { return f == DEPTH_16 ? 2 : (f == DEPTH_8 ? 1 : 0); }

// Shader requirements (Shader::NEEDS) and pipeline options (Pipeline<..., OPT>).
enum : uint32_t {
  NEED_UV = 1u << 0,          // interpolate texture coordinates (texels, Q8)
  NEED_LIGHT = 1u << 1,       // interpolate one light intensity (Gouraud, grey)
  NEED_LIGHT_RGB = 1u << 2,   // interpolate coloured light (3 channels)
  NEED_FOG = 1u << 3,         // interpolate the fog factor
  OPT_PERSPECTIVE = 1u << 8,  // perspective-correct texturing (adaptive: only where depth varies across the triangle)
  OPT_DITHER = 1u << 9,       // 4x4 ordered dithering when packing to the framebuffer format
  OPT_NO_DEPTH_WRITE = 1u << 10,
};

struct Rgb {
  int r, g, b;
};

// ---------------- resources (usually const, in flash) ----------------
// Vertex: position quantised to int16 inside the mesh bounding box, UV in Q12 (4096 = 1.0, so -8..8),
// normal as int8 (length 127).
struct Vertex {
  int16_t x, y, z;
  int16_t u, v;
  int8_t nx, ny, nz, pad;
};

// Meshlet: a cluster of <= S3D_MAX_MESHLET_VERTICES vertices and <= 255 triangles with 8-bit local indices.
// The bounding sphere and the normal cone allow culling a whole cluster (frustum, back-facing, band rows).
struct Meshlet {
  uint32_t firstVertex;   // index into Mesh::vertices
  uint32_t firstIndex;    // byte offset into Mesh::indices (3 bytes per triangle)
  int16_t center[3];      // bounding sphere, quantised units
  uint16_t radius;
  int8_t cone[4];         // axis xyz (length 127) + cos(half-angle) * 127; cone[3] <= 0: no cone culling
  uint8_t vertexCount;
  uint8_t triangleCount;
  uint8_t pad[2];
};

struct Mesh {
  const Vertex* vertices;
  const uint8_t* indices;
  const Meshlet* meshlets;
  uint32_t vertexCount;
  uint32_t triangleCount;
  uint16_t meshletCount;
  uint16_t flags;
  float scale;        // model position = q * scale + offset
  float offset[3];
  float radius;       // bounding sphere around offset (model units)
};

// Power-of-two texture, row-major, repeat wrapping.
struct Texture {
  const void* data;
  uint16_t width, height;
  uint8_t log2w, log2h;
  TexFormat format;
  uint8_t pad;
};

struct Material {
  const Texture* texture;   // may be null
  uint8_t r, g, b;          // base colour (used by untextured shaders, or as tint)
  uint8_t pad;
};

// ---------------- scene parameters ----------------
struct DirectionalLight {
  Vec3 direction;   // direction the light travels (e.g. {0,-1,0} = from above)
  float r, g, b;    // intensity per channel (1.0 = white)
};
struct PointLight {
  Vec3 position;
  float r, g, b;
};
struct Lighting {
  float ambient[3] = {0.15f, 0.15f, 0.18f};
  DirectionalLight directional[S3D_MAX_DIR_LIGHTS];
  uint8_t directionalCount = 0;
  PointLight point[S3D_MAX_POINT_LIGHTS];
  uint8_t pointCount = 0;
  float attenuation = 0.15f;   // point lights: I = (N.L) * colour / (1 + attenuation * d^2), d in metres
};
struct Fog {
  float start = 6.0f, end = 30.0f;   // metres along the view axis
  uint8_t r = 120, g = 140, b = 170;
};

// A horizontal slice of the render target, handed to present callbacks and band callbacks.
struct Band {
  void* color;          // rows * width pixels (colorBytes(format) each)
  void* depth;          // may be null
  uint16_t y0, rows;    // first target row and number of rows
  uint16_t width, height;   // full render target size
  ColorFormat format;
  DepthFormat depthFormat;
  uint8_t core;         // core that rendered it
  uint8_t last;         // 1 for the last band of the frame presented
  uint32_t frame;
};

struct FrameStats {
  uint32_t frame;
  uint32_t frameUs;       // whole submit()
  uint32_t prepUs;        // per-frame preparation (matrices, meshlet culling)
  uint32_t renderUs[2];   // busy time rendering bands, per core
  uint32_t presentUs;     // time spent in the present callback (core 0)
  uint32_t bands;
  uint32_t meshlets, meshletsCulled;   // cluster tests (frame level)
  uint32_t vertices;                   // vertices transformed (all bands)
  uint32_t vertexAttribs;              // of which lit/textured (used by a visible triangle)
  uint32_t triangles, trianglesDrawn, trianglesClipped;   // after culling / rasterized (non-empty) / through the clipper
  uint32_t pixels;                     // pixels tested (before depth test)
  uint32_t vertexUs;                   // time in the vertex stage (both cores)
  uint32_t errors;                     // ERR_* bits (frame rendered incompletely)
};

enum : uint32_t {
  ERR_ARENA = 1,             // per-frame arena too small: raise S3D_ARENA_BYTES (nothing drawn)
  ERR_COMMANDS = 2,          // command buffer full: use a larger CommandBuffer<N>
  ERR_PIPELINE_FORMAT = 4,   // a draw used a pipeline whose colour/depth format differs from the device
  ERR_NO_TEXTURE = 8,        // a textured pipeline drew a material without texture (draw skipped)
};

}  // namespace s3d
