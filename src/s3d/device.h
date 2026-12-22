// Sea3D-RP2040 - command lists and the device that executes them band by band, on one or both cores.
//
//   s3d::Device gpu;                      // owns no pixel memory: you hand it the band buffers
//   s3d::CommandBuffer<32> cmd;           // recorded every frame (or once and re-submitted)
//   cmd.reset(); cmd.clear(...); cmd.setCamera(cam); cmd.bindPipeline(pipe); cmd.draw(mesh, mat, model);
//   gpu.submit(cmd, presentFn, user);     // renders all bands, calls presentFn(band) for each one
//
// The render target can be taller than the memory you give it: it is rendered in horizontal bands of
// `bandRows` rows, each band re-executing the command list (meshlets outside the band are skipped).
// SPDX-License-Identifier: MIT
#pragma once
#include "pipeline.h"

namespace s3d {

typedef void (*BandFn)(const Band& band, void* user);
typedef void (*PresentFn)(const Band& band, void* user);

enum CmdType : uint8_t { CMD_CLEAR = 1, CMD_CAMERA, CMD_LIGHTING, CMD_FOG, CMD_PIPELINE, CMD_DRAW, CMD_CALLBACK };

struct Command {
  uint8_t type;
  union {
    struct { uint8_t top[3], bottom[3]; } clear;
    struct { float v[15]; } camera;   // position, right, up, forward, fovY, nearZ, farZ
    const Lighting* lighting;
    const Fog* fog;
    const PipelineState* pipeline;
    struct { const Mesh* mesh; const Material* material; float m[3][4]; } draw;
    struct { BandFn fn; void* user; } callback;
  };
};

class CommandList {
 public:
  CommandList(Command* storage, uint16_t capacity) : cmds_(storage), cap_(capacity) {}
  void reset() { n_ = 0; overflow_ = false; }
  // Fill the colour buffer (the depth buffer is always cleared at the start of each band).
  void clear(uint8_t r, uint8_t g, uint8_t b) { clearGradient(r, g, b, r, g, b); }
  void clearGradient(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1, uint8_t g1, uint8_t b1);
  void setCamera(const Camera& cam);
  void setLighting(const Lighting& l);   // kept by pointer until submit() returns
  void setFog(const Fog* fog);           // nullptr disables fog
  void bindPipeline(const PipelineState& p);
  void draw(const Mesh& mesh, const Material& material, const Mat34& model);
  void callback(BandFn fn, void* user = nullptr);   // called for every band, in command order (HUD, sprites...)

  uint16_t size() const { return n_; }
  bool overflowed() const { return overflow_; }
  const Command& operator[](int i) const { return cmds_[i]; }

 private:
  Command* push(uint8_t type);
  Command* cmds_;
  uint16_t cap_;
  uint16_t n_ = 0;
  bool overflow_ = false;
};

template <int N>
class CommandBuffer : public CommandList {
 public:
  CommandBuffer() : CommandList(store_, N) {}
 private:
  Command store_[N];
};

struct DeviceConfig {
  uint16_t width = 160, height = 128;   // render target (<= 512 x 512)
  ColorFormat colorFormat = RGB565;
  DepthFormat depthFormat = DEPTH_16;
  uint16_t bandRows = 0;                // rows per band, 0 = whole target in one band
  uint8_t buffers = 1;                  // band buffers; 2 lets core 1 render while core 0 presents
  bool useCore1 = false;                // core 1 renders bands: call serviceCore1() from loop1()
};

namespace detail {

enum : uint32_t { F_L = 1, F_R = 2, F_T = 4, F_B = 8, F_NEAR = 16, F_FAR = 32, F_CLIP = 64 };

// transformed vertex in the per-core cache (the RV part is what the rasterizer reads)
struct CVert {
  RV r;
  int32_t vx, vy, vz;   // view space, metres Q12 (x right, y up, z forward)
  uint32_t flags;
};

struct ViewPrep {
  float P[3], R[3][3];   // camera position, rows = right, up, forward
  float f, cx, cy, nearZ, farZ, invNx, invNy;
  int32_t fq, fi, cxq, cyq, cxi, cyi, nearQ, farQ, kd, nxI, nyI;
  int W, H;
};
struct LightPrep {
  int32_t amb[3];
  uint8_t nd, np;
  int16_t dir[S3D_MAX_DIR_LIGHTS][3];    // toward the light, view space, Q14
  int16_t dcol[S3D_MAX_DIR_LIGHTS][3];   // Q8
  int32_t ppos[S3D_MAX_POINT_LIGHTS][3]; // view space, Q12
  int16_t pcol[S3D_MAX_POINT_LIGHTS][3]; // Q8
};
struct FogPrep {
  int32_t startQ, rangeQ8, recip;
  FogParams col;
};
struct alignas(4) MLInfo {
  int16_t y0, y1;   // screen rows touched; y0 > y1: culled for the whole frame
};
struct Item {
  uint8_t type;
  uint8_t sh, log2u, log2v;
  uint32_t needs;
  const PipelineState* pipe;
  const Mesh* mesh;
  const Material* mat;
  const ViewPrep* view;
  const LightPrep* light;
  const FogPrep* fog;
  MLInfo* ml;
  int32_t M[9], T[3];
  int16_t Nm[9];
  int16_t y0, y1;
  float radScale;   // meshlet radius (quantised units) -> metres Q8
  uint32_t radQ16;  // meshlet radius (quantised units) -> metres Q12, as a Q16 factor
  uint8_t clearTop[3], clearBot[3];
  BandFn fn;
  void* user;
};

struct CoreState {
  CVert cache[S3D_MAX_MESHLET_VERTICES];
  // meshlet data double buffer, filled by DMA while the previous meshlet is processed
  alignas(4) uint8_t vbuf[2][S3D_MAX_MESHLET_VERTICES * sizeof(Vertex) + 8];   // +8: word-aligned DMA span
  alignas(4) uint8_t ibuf[2][256 * 3 + 8];
  const Vertex* srcV[2];
  const uint8_t* srcI[2];
  uint8_t pending[2];
  int8_t dmaV = -1, dmaI = -1;   // DMA channels of this core (-1: copy-free direct reads)
  const Vertex* curV;            // data of the meshlet being processed
  const uint8_t* curI;
  RasterCtx rc;
  uint8_t need[S3D_MAX_MESHLET_VERTICES];   // vertex used by a surviving triangle
  uint8_t keep[256];                         // surviving triangles of the current meshlet
  uint32_t busyUs, verts, tris, trisClipped, pixels, drawn, vertUs, attrs;
  int32_t rowMin, rowMax;   // exact rows of the last transformed meshlet
};

}  // namespace detail

class Device {
 public:
  static size_t bufferBytes(const DeviceConfig& c);   // one band buffer: colour + depth
  static size_t memoryBytes(const DeviceConfig& c) { return bufferBytes(c) * (c.buffers ? c.buffers : 1); }

  bool begin(const DeviceConfig& c, void* memory, size_t bytes);
  // Render one frame. present(band) is called on core 0 for every band, possibly out of order when
  // two cores render. Returns when every band has been presented.
  void submit(const CommandList& cmds, PresentFn present = nullptr, void* user = nullptr);
  // Call repeatedly from loop1() when DeviceConfig::useCore1 is set.
  void serviceCore1();

  const FrameStats& stats() const { return stats_; }
  const DeviceConfig& config() const { return cfg_; }
  uint16_t bandCount() const { return nbands_; }

 private:
  bool prepare(const CommandList& cmds);
  bool claim(int& buf, int& band);
  void finishBand(int buf);
  void renderBand(int band, int buf, int core);
  void drawItem(const detail::Item& it, detail::CoreState& cs, int y0, int y1);
  void vertexStage(const detail::Item& it, const Meshlet& m, detail::CoreState& cs, int y0, int y1);
  void attributeStage(const detail::Item& it, const Meshlet& m, detail::CoreState& cs);
  int cullMeshlets(detail::Item& it, bool coneCull);
  void fetchStart(detail::CoreState& cs, const Meshlet& ml, const Mesh& mesh, int slot);
  void fetchWait(detail::CoreState& cs, int slot);
  void clipTriangle(const detail::Item& it, const detail::CVert* v0, const detail::CVert* v1, const detail::CVert* v2,
                    detail::CoreState& cs);
  void buildLightLut(float k);
  void* arenaAlloc(size_t n);

  DeviceConfig cfg_;
  uint8_t* mem_ = nullptr;
  size_t bufBytes_ = 0;
  uint16_t nbands_ = 1;
  uint8_t nbuf_ = 1;
  alignas(8) uint8_t arena_[S3D_ARENA_BYTES];
  size_t arenaUsed_ = 0;
  detail::Item* items_ = nullptr;
  uint16_t nitems_ = 0;
  detail::CoreState core_[2];
  FrameStats stats_ = {};
  uint32_t frame_ = 0, time_ = 0;
  float lutK_ = -1.0f;

  // band scheduling shared by both cores
  volatile int32_t nextBand_ = 0, presented_ = 0;
  volatile uint8_t bufState_[S3D_MAX_BUFFERS] = {};
  volatile int16_t bufBand_[S3D_MAX_BUFFERS] = {};
  volatile uint8_t bufCore_[S3D_MAX_BUFFERS] = {};
  volatile bool active_ = false;
  volatile bool core1Busy_ = false;
  void* lock_ = nullptr;
  PresentFn presentFn_ = nullptr;
};

}  // namespace s3d
