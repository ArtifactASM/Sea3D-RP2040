// Sea3D-RP2040 - device: frame preparation, vertex stage, clipping, band scheduling.
// SPDX-License-Identifier: MIT
#include "device.h"
#include <math.h>
#if S3D_RP2040 && S3D_PREFETCH
#include "hardware/dma.h"
#include "hardware/regs/addressmap.h"
#endif

#if !S3D_RP2040
#include <chrono>
uint32_t s3dMicros() {
  static auto t0 = std::chrono::steady_clock::now();
  return (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}
#endif

namespace s3d {
using namespace detail;

const uint8_t kBayer4[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
static uint16_t s_lutG[256];   // point light: (1/d) / (1 + k d^2), Q12, indexed by exponent/mantissa of d^2

#if S3D_RP2040 && defined(S3D_PROFILE)
#include "hardware/structs/systick.h"
static S3D_INLINE uint32_t cyc() { return systick_hw->cvr; }   // counts down, 24 bits
uint32_t g_prof[8];
#define PROF_BEGIN(n) uint32_t _p##n = cyc()
#define PROF_END(n, slot) g_prof[slot] += (_p##n - cyc()) & 0xFFFFFF
#else
#define PROF_BEGIN(n)
#define PROF_END(n, slot)
#endif

#if S3D_RP2040
static inline uint32_t lockAcquire(void* l) { return spin_lock_blocking((spin_lock_t*)l); }
static inline void lockRelease(void* l, uint32_t s) { spin_unlock((spin_lock_t*)l, s); }
#else
static inline uint32_t lockAcquire(void*) { return 0; }
static inline void lockRelease(void*, uint32_t) {}
#endif

// ======================= command list =======================
Command* CommandList::push(uint8_t type) {
  if (n_ >= cap_) { overflow_ = true; return nullptr; }
  Command* c = &cmds_[n_++];
  c->type = type;
  return c;
}
void CommandList::clearGradient(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1, uint8_t g1, uint8_t b1) {
  Command* c = push(CMD_CLEAR);
  if (!c) return;
  c->clear.top[0] = r0; c->clear.top[1] = g0; c->clear.top[2] = b0;
  c->clear.bottom[0] = r1; c->clear.bottom[1] = g1; c->clear.bottom[2] = b1;
}
void CommandList::setCamera(const Camera& k) {
  Command* c = push(CMD_CAMERA);
  if (!c) return;
  float* v = c->camera.v;
  v[0] = k.position.x; v[1] = k.position.y; v[2] = k.position.z;
  v[3] = k.right.x; v[4] = k.right.y; v[5] = k.right.z;
  v[6] = k.up.x; v[7] = k.up.y; v[8] = k.up.z;
  v[9] = k.forward.x; v[10] = k.forward.y; v[11] = k.forward.z;
  v[12] = k.fovY; v[13] = k.nearZ; v[14] = k.farZ;
}
void CommandList::setLighting(const Lighting& l) { Command* c = push(CMD_LIGHTING); if (c) c->lighting = &l; }
void CommandList::setFog(const Fog* f) { Command* c = push(CMD_FOG); if (c) c->fog = f; }
void CommandList::bindPipeline(const PipelineState& p) { Command* c = push(CMD_PIPELINE); if (c) c->pipeline = &p; }
void CommandList::draw(const Mesh& mesh, const Material& mat, const Mat34& model) {
  Command* c = push(CMD_DRAW);
  if (!c) return;
  c->draw.mesh = &mesh; c->draw.material = &mat;
  memcpy(c->draw.m, model.m, sizeof(c->draw.m));
}
void CommandList::callback(BandFn fn, void* user) {
  Command* c = push(CMD_CALLBACK);
  if (!c) return;
  c->callback.fn = fn; c->callback.user = user;
}

// ======================= device setup =======================
static inline size_t align4(size_t n) { return (n + 3) & ~(size_t)3; }

size_t Device::bufferBytes(const DeviceConfig& c) {
  int rows = (c.bandRows == 0 || c.bandRows > c.height) ? c.height : c.bandRows;
  return align4((size_t)c.width * rows * colorBytes(c.colorFormat)) + align4((size_t)c.width * rows * depthBytes(c.depthFormat));
}

bool Device::begin(const DeviceConfig& c, void* memory, size_t bytes) {
  cfg_ = c;
  if (c.width == 0 || c.height == 0 || c.width > S3D_MAX_TARGET || c.height > S3D_MAX_TARGET) return false;
  if (cfg_.bandRows == 0 || cfg_.bandRows > cfg_.height) cfg_.bandRows = cfg_.height;
  nbuf_ = cfg_.buffers == 0 ? 1 : (cfg_.buffers > S3D_MAX_BUFFERS ? S3D_MAX_BUFFERS : cfg_.buffers);
  cfg_.buffers = nbuf_;
  bufBytes_ = bufferBytes(cfg_);
  if (!memory || bytes < bufBytes_ * nbuf_) return false;
  mem_ = (uint8_t*)memory;
  nbands_ = (cfg_.height + cfg_.bandRows - 1) / cfg_.bandRows;
#if S3D_RP2040
  if (!lock_) lock_ = (void*)spin_lock_init(spin_lock_claim_unused(true));
#if S3D_PREFETCH
  for (int c = 0; c < 2; c++) {   // two DMA channels per core (vertices, indices); none left: direct reads
    if (core_[c].dmaV < 0) core_[c].dmaV = (int8_t)dma_claim_unused_channel(false);
    if (core_[c].dmaI < 0) core_[c].dmaI = (int8_t)dma_claim_unused_channel(false);
  }
#endif
#endif
  buildLightLut(0.15f);
  return true;
}

void* Device::arenaAlloc(size_t n) {
  n = (n + 7) & ~(size_t)7;   // 8: pointers and floats on every platform
  if (arenaUsed_ + n > sizeof(arena_)) return nullptr;
  void* p = arena_ + arenaUsed_;
  arenaUsed_ += n;
  return p;
}

void Device::buildLightLut(float k) {
  lutK_ = k;
  for (int i = 0; i < 256; i++) {
    int e = (i >> 4) + 10, m = i & 15;
    float d2 = (1.0f + (m + 0.5f) / 16.0f) * ldexpf(1.0f, e) / 65536.0f;   // m^2
    float g = (1.0f / sqrtf(d2)) / (1.0f + k * d2) * 4096.0f;
    s_lutG[i] = g > 32767.0f ? 32767 : (uint16_t)g;
  }
}

// ======================= frame preparation (core 0, floats, once per draw) =======================
static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int32_t fx(float v, float s) {   // float -> fixed with clamping
  float r = v * s;
  if (r > 1.0e9f) r = 1.0e9f;
  if (r < -1.0e9f) r = -1.0e9f;
  return (int32_t)lroundf(r);
}

// Screen rows touched by a view-space sphere; false if it is outside the frustum.
static bool sphereRows(const ViewPrep& v, float x, float y, float z, float r, int16_t& y0, int16_t& y1) {
  if (z + r < v.nearZ || z - r > v.farZ) return false;
  const float nx = v.invNx, ny = v.invNy;
  if ((v.f * x + v.cx * z) * nx < -r) return false;    // left
  if ((-v.f * x + v.cx * z) * nx < -r) return false;   // right
  if ((-v.f * y + v.cy * z) * ny < -r) return false;   // top
  if ((v.f * y + v.cy * z) * ny < -r) return false;    // bottom
  if (z - r <= v.nearZ * 0.5f) { y0 = 0; y1 = (int16_t)(v.H - 1); return true; }
  float za = z - r, zb = z + r;
  float top = (y + r) / ((y + r) > 0 ? za : zb);
  float bot = (y - r) / ((y - r) > 0 ? zb : za);
  float sTop = v.cy - v.f * top, sBot = v.cy - v.f * bot;
  int a = (int)floorf(sTop) - 1, b = (int)ceilf(sBot) + 1;
  if (b < 0 || a >= v.H) return false;
  y0 = (int16_t)(a < 0 ? 0 : a);
  y1 = (int16_t)(b > v.H - 1 ? v.H - 1 : b);
  return true;
}

// Rows touched by a view-space sphere (metres Q12), integer version of sphereRows with a 2 px margin.
static S3D_INLINE bool sphereRowsQ(const ViewPrep& v, int32_t x, int32_t y, int32_t z, int32_t r, int16_t& y0, int16_t& y1) {
  if (z + r < v.nearQ || z - r > v.farQ) return false;
  const bool touchesNear = z - r <= (v.nearQ >> 1);
  while ((uint32_t)(x + (1 << 19)) >= (1u << 20) || (uint32_t)(y + (1 << 19)) >= (1u << 20) || (uint32_t)(z + (1 << 19)) >= (1u << 20) ||
         r >= (1 << 19)) {
    x >>= 1; y >>= 1; z >>= 1; r >>= 1;
  }
  const int32_t fi = v.fi, cx = v.cxi, cy = v.cyi;
  if (fi * x + cx * z < -r * v.nxI - 2 * z) return false;    // left
  if (-fi * x + cx * z < -r * v.nxI - 2 * z) return false;   // right
  if (-fi * y + cy * z < -r * v.nyI - 2 * z) return false;   // top
  if (fi * y + cy * z < -r * v.nyI - 2 * z) return false;    // bottom
  if (touchesNear) { y0 = 0; y1 = (int16_t)(v.H - 1); return true; }
  const int32_t za = z - r, zb = z + r;
  const int32_t yt = y + r, yb = y - r;
  int32_t sTop = cy - s3dDiv(yt * fi, yt > 0 ? za : zb);
  int32_t sBot = cy - s3dDiv(yb * fi, yb > 0 ? zb : za);
  int32_t a = sTop - 2, b = sBot + 2;
  if (b < 0 || a >= v.H) return false;
  y0 = (int16_t)(a < 0 ? 0 : a);
  y1 = (int16_t)(b > v.H - 1 ? v.H - 1 : b);
  return true;
}

// Per-meshlet visibility for one draw: frustum, screen rows and normal cone. Returns the number culled.
S3D_RAM int Device::cullMeshlets(Item& it, bool coneCull) {
  const ViewPrep& V = *it.view;
  const Mesh& mesh = *it.mesh;
  const int sh = it.sh;
  int culled = 0;
  for (int m = 0; m < mesh.meshletCount; m++) {
    const Meshlet& ml = mesh.meshlets[m];
    MLInfo& mi = it.ml[m];
    mi.y0 = 1; mi.y1 = 0;
    const int32_t qx = ml.center[0], qy = ml.center[1], qz = ml.center[2];
    const int32_t cx = ((it.M[0] * qx + it.M[1] * qy + it.M[2] * qz) >> sh) + it.T[0];
    const int32_t cy = ((it.M[3] * qx + it.M[4] * qy + it.M[5] * qz) >> sh) + it.T[1];
    const int32_t cz = ((it.M[6] * qx + it.M[7] * qy + it.M[8] * qz) >> sh) + it.T[2];
    const int32_t r = (int32_t)(((uint64_t)(ml.radius + 2) * it.radQ16) >> 16);
    int16_t a, b;
    if (!sphereRowsQ(V, cx, cy, cz, r, a, b)) { culled++; continue; }
    if (coneCull && ml.cone[3] > 0) {
      // every triangle faces away when P*cos(a) - Q*sin(a) > r, with P = axis.c and Q = |c x axis|
      const int32_t ax = (it.Nm[0] * ml.cone[0] + it.Nm[1] * ml.cone[1] + it.Nm[2] * ml.cone[2]) >> 14;   // Q7
      const int32_t ay = (it.Nm[3] * ml.cone[0] + it.Nm[4] * ml.cone[1] + it.Nm[5] * ml.cone[2]) >> 14;
      const int32_t az = (it.Nm[6] * ml.cone[0] + it.Nm[7] * ml.cone[1] + it.Nm[8] * ml.cone[2]) >> 14;
      const int32_t ca = ml.cone[3];                                                                      // Q7
      const int32_t x6 = cx >> 6, y6 = cy >> 6, z6 = cz >> 6;                                            // Q6
      if ((uint32_t)(x6 + 8191) <= 16382u && (uint32_t)(y6 + 8191) <= 16382u && (uint32_t)(z6 + 8191) <= 16382u) {
        const int32_t P6 = (ax * x6 + ay * y6 + az * z6) >> 7;
        const int32_t lhs = ((P6 * ca) >> 7) - (r >> 6);
        if (lhs > 0) {
          int32_t Q2 = x6 * x6 + y6 * y6 + z6 * z6 - P6 * P6;
          if (Q2 < 0) Q2 = 0;
          if ((int64_t)lhs * lhs * 16129 > (int64_t)Q2 * (16129 - ca * ca)) { culled++; continue; }
        }
      }
    }
    mi.y0 = a; mi.y1 = b;
  }
  return culled;
}

bool Device::prepare(const CommandList& cmds) {
  arenaUsed_ = 0;
  nitems_ = 0;
  items_ = (Item*)arenaAlloc(sizeof(Item) * (cmds.size() ? cmds.size() : 1));
  if (!items_) return false;
  ViewPrep* view = nullptr;
  LightPrep* light = nullptr;
  FogPrep* fog = nullptr;
  const Lighting* lsrc = nullptr;
  const Fog* fsrc = nullptr;
  bool lightDirty = true, fogDirty = true;
  const PipelineState* pipe = nullptr;

  for (int ci = 0; ci < cmds.size(); ci++) {
    const Command& c = cmds[ci];
    switch (c.type) {
      case CMD_CAMERA: {
        view = (ViewPrep*)arenaAlloc(sizeof(ViewPrep));
        if (!view) return false;
        const float* k = c.camera.v;
        for (int i = 0; i < 3; i++) { view->P[i] = k[i]; view->R[0][i] = k[3 + i]; view->R[1][i] = k[6 + i]; view->R[2][i] = k[9 + i]; }
        view->W = cfg_.width; view->H = cfg_.height;
        view->f = (cfg_.height * 0.5f) / tanf(k[12] * 0.5f);
        view->cx = cfg_.width * 0.5f; view->cy = cfg_.height * 0.5f;
        view->nearZ = k[13] < 0.01f ? 0.01f : (k[13] > 4.0f ? 4.0f : k[13]);
        view->farZ = k[14] > 120.0f ? 120.0f : k[14];
        view->fq = (int32_t)lroundf(view->f * 16.0f);
        view->fi = (int32_t)lroundf(view->f);
        view->cxq = cfg_.width * 8; view->cyq = cfg_.height * 8;
        view->cxi = cfg_.width / 2; view->cyi = cfg_.height / 2;
        view->nearQ = (int32_t)(view->nearZ * 4096.0f);
        view->farQ = (int32_t)(view->farZ * 4096.0f);
        view->kd = view->nearQ * 65535;
        view->invNx = 1.0f / sqrtf(view->f * view->f + view->cx * view->cx);
        view->invNy = 1.0f / sqrtf(view->f * view->f + view->cy * view->cy);
        view->nxI = (int32_t)ceilf(sqrtf((float)(view->fi * view->fi + view->cxi * view->cxi)));
        view->nyI = (int32_t)ceilf(sqrtf((float)(view->fi * view->fi + view->cyi * view->cyi)));
        lightDirty = fogDirty = true;
        break;
      }
      case CMD_LIGHTING: lsrc = c.lighting; lightDirty = true; break;
      case CMD_FOG: fsrc = c.fog; fogDirty = true; break;
      case CMD_PIPELINE: pipe = c.pipeline; break;
      case CMD_CLEAR: {
        Item& it = items_[nitems_++];
        it.type = CMD_CLEAR;
        memcpy(it.clearTop, c.clear.top, 3);
        memcpy(it.clearBot, c.clear.bottom, 3);
        break;
      }
      case CMD_CALLBACK: {
        Item& it = items_[nitems_++];
        it.type = CMD_CALLBACK;
        it.fn = c.callback.fn; it.user = c.callback.user;
        break;
      }
      case CMD_DRAW: {
        if (!view || !pipe) break;
        if (pipe->colorFormat != cfg_.colorFormat || (pipe->depthFormat != DEPTH_NONE && pipe->depthFormat != cfg_.depthFormat)) {
          stats_.errors |= ERR_PIPELINE_FORMAT;   // pipeline compiled for another framebuffer format
          break;
        }
        const Mesh& mesh = *c.draw.mesh;
        if (pipe->needsTexture && !c.draw.material->texture) {
          stats_.errors |= ERR_NO_TEXTURE;   // textured shader with a material that has no texture
          break;
        }
        // ---- lights in view space ----
        if (lightDirty) {
          lightDirty = false;
          light = (LightPrep*)arenaAlloc(sizeof(LightPrep));
          if (!light) return false;
          memset(light, 0, sizeof(LightPrep));
          if (!lsrc) {
            light->amb[0] = light->amb[1] = light->amb[2] = 16384;   // no lighting set: full bright
          } else {
            for (int i = 0; i < 3; i++) light->amb[i] = clampi(fx(lsrc->ambient[i], 16384.0f), 0, 32767);
            light->nd = lsrc->directionalCount > S3D_MAX_DIR_LIGHTS ? S3D_MAX_DIR_LIGHTS : lsrc->directionalCount;
            for (int j = 0; j < light->nd; j++) {
              const DirectionalLight& d = lsrc->directional[j];
              Vec3 t = normalize(Vec3{-d.direction.x, -d.direction.y, -d.direction.z});
              for (int i = 0; i < 3; i++) light->dir[j][i] = (int16_t)fx(view->R[i][0] * t.x + view->R[i][1] * t.y + view->R[i][2] * t.z, 16384.0f);
              light->dcol[j][0] = (int16_t)clampi(fx(d.r, 256.0f), 0, 1023);
              light->dcol[j][1] = (int16_t)clampi(fx(d.g, 256.0f), 0, 1023);
              light->dcol[j][2] = (int16_t)clampi(fx(d.b, 256.0f), 0, 1023);
            }
            light->np = lsrc->pointCount > S3D_MAX_POINT_LIGHTS ? S3D_MAX_POINT_LIGHTS : lsrc->pointCount;
            for (int j = 0; j < light->np; j++) {
              const PointLight& p = lsrc->point[j];
              float d[3] = {p.position.x - view->P[0], p.position.y - view->P[1], p.position.z - view->P[2]};
              for (int i = 0; i < 3; i++)
                light->ppos[j][i] = clampi(fx(view->R[i][0] * d[0] + view->R[i][1] * d[1] + view->R[i][2] * d[2], 4096.0f), -(1 << 22), 1 << 22);
              light->pcol[j][0] = (int16_t)clampi(fx(p.r, 256.0f), 0, 1023);
              light->pcol[j][1] = (int16_t)clampi(fx(p.g, 256.0f), 0, 1023);
              light->pcol[j][2] = (int16_t)clampi(fx(p.b, 256.0f), 0, 1023);
            }
            if (lsrc->attenuation != lutK_) buildLightLut(lsrc->attenuation);
          }
        }
        if (fogDirty) {
          fogDirty = false;
          fog = nullptr;
          if (fsrc) {
            fog = (FogPrep*)arenaAlloc(sizeof(FogPrep));
            if (!fog) return false;
            fog->startQ = fx(fsrc->start, 4096.0f);
            fog->rangeQ8 = clampi(fx(fsrc->end - fsrc->start, 256.0f), 1, 1 << 16);
            fog->recip = (1 << 24) / fog->rangeQ8;
            fog->col.r = fsrc->r; fog->col.g = fsrc->g; fog->col.b = fsrc->b;
          }
        }
        // ---- model -> view, fixed point ----
        float A[3][3], Tv[3];
        const float(*Mw)[4] = c.draw.m;
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) A[i][j] = view->R[i][0] * Mw[0][j] + view->R[i][1] * Mw[1][j] + view->R[i][2] * Mw[2][j];
        for (int i = 0; i < 3; i++) {
          float t = 0;
          for (int k = 0; k < 3; k++) t += view->R[i][k] * (Mw[k][3] - view->P[k]);
          Tv[i] = A[i][0] * mesh.offset[0] + A[i][1] * mesh.offset[1] + A[i][2] * mesh.offset[2] + t;
        }
        float detA = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                     A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        float sA = cbrtf(fabsf(detA));
        if (sA <= 0) break;
        float maxabs = 0;
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) { float v = fabsf(A[i][j] * mesh.scale) * 4096.0f; if (v > maxabs) maxabs = v; }
        int sh = 0;
        while (sh < 30 && maxabs * ldexpf(1.0f, sh + 1) <= 16384.0f) sh++;
        Item& it = items_[nitems_];
        it.type = CMD_DRAW;
        it.sh = (uint8_t)sh;
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) {
            it.M[i * 3 + j] = (int32_t)lroundf(A[i][j] * mesh.scale * 4096.0f * ldexpf(1.0f, sh));
            it.Nm[i * 3 + j] = (int16_t)clampi(fx(A[i][j] / sA, 16384.0f), -32767, 32767);
          }
        for (int i = 0; i < 3; i++) it.T[i] = clampi(fx(Tv[i], 4096.0f), -(1 << 30), 1 << 30);
        it.pipe = pipe; it.mesh = &mesh; it.mat = c.draw.material; it.view = view; it.light = light; it.fog = fog;
        it.needs = pipe->needs;
        const Texture* tex = it.mat ? it.mat->texture : nullptr;
        it.log2u = tex ? tex->log2w : 8;
        it.log2v = tex ? tex->log2h : 8;
        it.radScale = mesh.scale * sA * 256.0f;
        // ---- whole mesh culling ----
        stats_.meshlets += mesh.meshletCount;
        if (!sphereRows(*view, Tv[0], Tv[1], Tv[2], mesh.radius * sA, it.y0, it.y1)) { stats_.meshletsCulled += mesh.meshletCount; break; }
        // ---- per meshlet culling: frustum, rows, normal cone (integer, in SRAM) ----
        it.ml = (MLInfo*)arenaAlloc(sizeof(MLInfo) * mesh.meshletCount);
        if (!it.ml) return false;
        {
          float rq = mesh.scale * sA * 4096.0f * 65536.0f;
          it.radQ16 = rq > 4.0e9f ? 4000000000u : (uint32_t)rq;
        }
        stats_.meshletsCulled += cullMeshlets(it, pipe->cull == CULL_BACK);
        nitems_++;
        break;
      }
      default: break;
    }
  }
  return true;
}

// ======================= vertex stage (per meshlet, per band, per core) =======================
static S3D_INLINE int lutIndex(int32_t d2) {   // d2 in [1024, 2^26)
  int e = 10;
  int32_t q = d2 >> 10;
  if (q >= 256) { e += 8; q >>= 8; }
  if (q >= 16) { e += 4; q >>= 4; }
  if (q >= 4) { e += 2; q >>= 2; }
  if (q >= 2) e++;
  return ((e - 10) << 4) | ((d2 >> (e - 4)) & 15);
}

// Stage 1: positions, screen projection, depth and clip/reject codes for every vertex of the meshlet.
S3D_RAM void Device::vertexStage(const Item& it, const Meshlet& m, CoreState& cs, int y0, int y1) {
  const ViewPrep& V = *it.view;
  const Vertex* src = cs.curV;   // SRAM copy (prefetched) or the mesh itself
  const int n = m.vertexCount;
  const int32_t M0 = it.M[0], M1 = it.M[1], M2 = it.M[2], M3 = it.M[3], M4 = it.M[4], M5 = it.M[5], M6 = it.M[6], M7 = it.M[7], M8 = it.M[8];
  const int sh = it.sh;
  const int fi = V.fi, cxi = V.cxi, cyi = V.cyi, W = V.W, H = V.H, G = S3D_GUARD_PX;
  const int32_t topLim = y0 * 16 + 8, botLim = (y1 - 1) * 16 + 8, rightLim = (W - 1) * 16 + 8;
  cs.verts += n;
  int32_t minY = 0x7fffffff, maxY = -0x7fffffff;
  bool exact = true;   // every vertex projected: [minY, maxY] bounds all the meshlet's pixels
  const int32_t T0 = it.T[0], T1 = it.T[1], T2 = it.T[2];
  const int32_t nearQ = V.nearQ, farQ = V.farQ, fq = V.fq, cxq = V.cxq, cyq = V.cyq, kd = V.kd;
  const int32_t gL = -G * 16, gR = (W + G) * 16, gT = -G * 16, gB = (H + G) * 16;
  for (int i = 0; i < n; i++) {
    const Vertex* sp = src + i;   // read the 3 coordinates in place (no struct copy)
    const int32_t px = sp->x, py = sp->y, pz = sp->z;
    CVert& o = cs.cache[i];
    int32_t vx = ((M0 * px + M1 * py + M2 * pz) >> sh) + T0;
    int32_t vy = ((M3 * px + M4 * py + M5 * pz) >> sh) + T1;
    int32_t vz = ((M6 * px + M7 * py + M8 * pz) >> sh) + T2;
    o.vx = vx; o.vy = vy; o.vz = vz;
    uint32_t fl = 0;
    if (vz > farQ) fl |= F_FAR;
    // fast path: in front of the near plane and within +-63 degrees -> project directly.
    // The three divisions are interleaved with other work to hide the divider latency.
    int32_t ax = vx < 0 ? -vx : vx, ay = vy < 0 ? -vy : vy;
    if (vz >= nearQ && ax <= 2 * vz && ay <= 2 * vz && vz < (1 << 22)) {
      int32_t nx = vx, ny = vy, nz = vz;
      if (nz >= (1 << 17)) { int k = nz >= (1 << 20) ? 5 : (nz >= (1 << 19) ? 3 : 1); while ((nz >> k) >= (1 << 17)) k++; nx >>= k; ny >>= k; nz >>= k; }
      s3dDivStart(nx * fq, nz);
      const int32_t nyf = ny * fq;
      int32_t X = cxq + s3dDivResult();
      s3dDivStart(nyf, nz);
      if (X < 8) fl |= F_L;
      if (X > rightLim) fl |= F_R;
      const bool xOut = X < gL || X > gR;
      int32_t Y = cyq - s3dDivResult();
      if (xOut || Y < gT || Y > gB) goto slow;
      s3dDivStart(kd, vz);
      o.r.X = X; o.r.Y = Y;
      if (Y < minY) minY = Y;
      if (Y > maxY) maxY = Y;
      if (Y < topLim) fl |= F_T;
      if (Y > botLim) fl |= F_B;
      int32_t d = s3dDivResult();
      o.r.a[A_DEPTH] = d > 65535 ? 65535 : d;
      goto attrs;
    }
  slow:
    fl &= F_FAR;
    if (vz < nearQ) fl |= F_NEAR | F_CLIP;
    {
    // plane tests (no division): scale down huge coordinates so the products fit
    int32_t tx = vx, ty = vy, tz = vz;
    while ((uint32_t)(tx + (1 << 19)) >= (1u << 20) || (uint32_t)(ty + (1 << 19)) >= (1u << 20) || (uint32_t)(tz + (1 << 19)) >= (1u << 20)) {
      tx >>= 1; ty >>= 1; tz >>= 1;
    }
    int32_t fxp = fi * tx, fyp = fi * ty;
    if (fxp + (cxi + G) * tz < 0 || fxp + (cxi - W - G) * tz > 0 || fyp - (cyi + G) * tz > 0 || fyp - (cyi - H - G) * tz < 0) fl |= F_CLIP;
    if (fl & F_CLIP) {   // conservative side codes from the planes (2 px margin)
      exact = false;
      if (fxp + (cxi + 2) * tz < 0) fl |= F_L;
      if (fxp + (cxi - W - 2) * tz > 0) fl |= F_R;
      if (fyp - (cyi - y0 + 2) * tz > 0) fl |= F_T;
      if (fyp - (cyi - y1 - 2) * tz < 0) fl |= F_B;
    } else {             // project: exact screen position in 1/16 px
      int32_t nx = vx, ny = vy, nz = vz;
      while (nz >= (1 << 17)) { nx >>= 1; ny >>= 1; nz >>= 1; }
      int32_t X = V.cxq + s3dDiv(nx * V.fq, nz);
      int32_t Y = V.cyq - s3dDiv(ny * V.fq, nz);
      o.r.X = X; o.r.Y = Y;
      if (Y < minY) minY = Y;
      if (Y > maxY) maxY = Y;
      if (X < 8) fl |= F_L;
      if (X > rightLim) fl |= F_R;
      if (Y < topLim) fl |= F_T;
      if (Y > botLim) fl |= F_B;
      int32_t d = s3dDiv(V.kd, vz);
      o.r.a[A_DEPTH] = d > 65535 ? 65535 : d;
    }
    }
  attrs:
    o.flags = fl;
  }
  if (exact && n) { cs.rowMin = (minY >> 4) - 1; cs.rowMax = (maxY >> 4) + 1; }
  else { cs.rowMin = -32768; cs.rowMax = 32767; }
}

// Stage 2: texture coordinates, lighting and fog, only for vertices used by triangles that survived
// culling in this band (back faces and triangles outside the band cost no lighting).
S3D_RAM void Device::attributeStage(const Item& it, const Meshlet& m, CoreState& cs) {
  const Vertex* src = cs.curV;
  const int n = m.vertexCount;
  const int32_t M0 = it.M[0], M1 = it.M[1], M2 = it.M[2], M3 = it.M[3], M4 = it.M[4], M5 = it.M[5], M6 = it.M[6], M7 = it.M[7], M8 = it.M[8];
  const int sh = it.sh;
  const uint32_t needs = it.needs;
  const bool wantUV = needs & NEED_UV, wantL = needs & (NEED_LIGHT | NEED_LIGHT_RGB), wantFog = (needs & NEED_FOG) && it.fog;
  if (!(needs & (NEED_UV | NEED_LIGHT | NEED_LIGHT_RGB | NEED_FOG))) return;
  const LightPrep* L = it.light;
  const uint8_t* need = cs.need;
  // Lights for this meshlet. Point lights that are far compared to the meshlet size are turned into
  // directional lights for the whole meshlet (direction + attenuation computed once at its centre), so each
  // vertex only pays one dot product for them. Close lights stay exact, per vertex.
  int32_t ldir[S3D_MAX_DIR_LIGHTS + S3D_MAX_POINT_LIGHTS][3], lcol[S3D_MAX_DIR_LIGHTS + S3D_MAX_POINT_LIGHTS][3];
  uint8_t exact[S3D_MAX_POINT_LIGHTS];
  int nld = 0, nex = 0;
  if (wantL) {
    for (int j = 0; j < L->nd; j++, nld++)
      for (int k = 0; k < 3; k++) { ldir[nld][k] = L->dir[j][k]; lcol[nld][k] = L->dcol[j][k]; }
    if (L->np) {
      int32_t cx = ((M0 * m.center[0] + M1 * m.center[1] + M2 * m.center[2]) >> sh) + it.T[0];
      int32_t cy = ((M3 * m.center[0] + M4 * m.center[1] + M5 * m.center[2]) >> sh) + it.T[1];
      int32_t cz = ((M6 * m.center[0] + M7 * m.center[1] + M8 * m.center[2]) >> sh) + it.T[2];
      int32_t r8 = (int32_t)(m.radius * it.radScale) + 1;   // metres Q8
      if (r8 > 8191) r8 = 8191;
      for (int j = 0; j < L->np; j++) {
        int32_t dx = (L->ppos[j][0] - cx) >> 4, dy = (L->ppos[j][1] - cy) >> 4, dz = (L->ppos[j][2] - cz) >> 4;
        if ((uint32_t)(dx + 8191) > 16382u || (uint32_t)(dy + 8191) > 16382u || (uint32_t)(dz + 8191) > 16382u) continue;   // > 32 m
        int32_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= (1 << 26)) continue;
        if (d2 > 16 * r8 * r8) {   // light farther than 4 meshlet radii
          int32_t g = s_lutG[lutIndex(d2 < 1024 ? 1024 : d2)];
          ldir[nld][0] = (dx * g) >> 6; ldir[nld][1] = (dy * g) >> 6; ldir[nld][2] = (dz * g) >> 6;
          for (int k = 0; k < 3; k++) lcol[nld][k] = L->pcol[j][k];
          nld++;
        } else {
          exact[nex++] = (uint8_t)j;
        }
      }
    }
  }
  // directional lights in model space (dot(dir, Nm n) = dot(Nm^T dir, n)): no per-vertex normal transform
  for (int j = 0; j < nld; j++) {
    int32_t a = ldir[j][0], b = ldir[j][1], c = ldir[j][2];
    for (int k = 0; k < 3; k++) ldir[j][k] = (it.Nm[k] * a + it.Nm[3 + k] * b + it.Nm[6 + k] * c) >> 14;
  }
  const int32_t ambR = wantL ? L->amb[0] : 0, ambG = wantL ? L->amb[1] : 0, ambB = wantL ? L->amb[2] : 0;
  for (int i = 0; i < n; i++) {
    if (!need[i]) continue;
    cs.attrs++;
    const Vertex& s = src[i];
    CVert& o = cs.cache[i];
    const int32_t vx = o.vx, vy = o.vy, vz = o.vz;
    (void)vy;
    if (wantUV) {
      o.r.a[A_U] = ((int32_t)s.u * (1 << it.log2u)) >> 4;
      o.r.a[A_V] = ((int32_t)s.v * (1 << it.log2v)) >> 4;
    }
    if (wantL) {
      const int32_t mnx = s.nx, mny = s.ny, mnz = s.nz;
      int32_t lr = ambR, lg = ambG, lb = ambB;
      for (int j = 0; j < nld; j++) {
        int32_t dp = (ldir[j][0] * mnx + ldir[j][1] * mny + ldir[j][2] * mnz) >> 7;   // Q14
        if (dp > 0) { lr += (dp * lcol[j][0]) >> 8; lg += (dp * lcol[j][1]) >> 8; lb += (dp * lcol[j][2]) >> 8; }
      }
      int32_t nvx = 0, nvy = 0, nvz = 0;
      if (nex) {
        nvx = (it.Nm[0] * mnx + it.Nm[1] * mny + it.Nm[2] * mnz) >> 14;   // view space, Q7
        nvy = (it.Nm[3] * mnx + it.Nm[4] * mny + it.Nm[5] * mnz) >> 14;
        nvz = (it.Nm[6] * mnx + it.Nm[7] * mny + it.Nm[8] * mnz) >> 14;
      }
      for (int e = 0; e < nex; e++) {
        const int j = exact[e];
        int32_t dx = (L->ppos[j][0] - vx) >> 4, dy = (L->ppos[j][1] - vy) >> 4, dz = (L->ppos[j][2] - vz) >> 4;   // Q8 m
        if ((uint32_t)(dx + 8191) > 16382u || (uint32_t)(dy + 8191) > 16382u || (uint32_t)(dz + 8191) > 16382u) continue;   // > 32 m
        int32_t nl = nvx * dx + nvy * dy + nvz * dz;   // Q15
        if (nl <= 0) continue;
        int32_t d2 = dx * dx + dy * dy + dz * dz;      // Q16 m^2
        if (d2 >= (1 << 26)) continue;
        if (d2 < 1024) d2 = 1024;
        int32_t inten = ((nl >> 7) * (int32_t)s_lutG[lutIndex(d2)]) >> 6;   // Q14
        lr += (inten * L->pcol[j][0]) >> 8; lg += (inten * L->pcol[j][1]) >> 8; lb += (inten * L->pcol[j][2]) >> 8;
      }
      if (lr > 32767) lr = 32767;
      if (lg > 32767) lg = 32767;
      if (lb > 32767) lb = 32767;
      if (needs & NEED_LIGHT_RGB) { o.r.a[A_LR] = lr; o.r.a[A_LG] = lg; o.r.a[A_LB] = lb; }
      else o.r.a[A_LR] = (lr * 77 + lg * 150 + lb * 29) >> 8;
    }
    if (wantFog) {
      const FogPrep& F = *it.fog;
      int32_t t = (vz - F.startQ) >> 4;
      o.r.a[A_FOG] = t <= 0 ? 0 : (t >= F.rangeQ8 ? 16384 : (t * F.recip) >> 10);
    } else if (needs & NEED_FOG) {
      o.r.a[A_FOG] = 0;   // fog-capable pipeline with fog switched off: no fog
    }
  }
}

// ======================= clipping (rare: near plane or outside the guard band) =======================
struct FV {
  float x, y, z;
  float a[A_COUNT];
};

static int clipPoly(const FV* in, int n, FV* out, float a, float b, float c) {   // keep a*x + b*y + c*z >= 0
  int m = 0;
  for (int i = 0; i < n; i++) {
    const FV& P = in[i];
    const FV& Q = in[(i + 1) % n];
    float dp = a * P.x + b * P.y + c * P.z, dq = a * Q.x + b * Q.y + c * Q.z;
    if (dp >= 0) out[m++] = P;
    if ((dp >= 0) != (dq >= 0)) {
      float t = dp / (dp - dq);
      FV& r = out[m++];
      r.x = P.x + (Q.x - P.x) * t; r.y = P.y + (Q.y - P.y) * t; r.z = P.z + (Q.z - P.z) * t;
      for (int k = 0; k < A_COUNT; k++) r.a[k] = P.a[k] + (Q.a[k] - P.a[k]) * t;
    }
  }
  return m;
}

void Device::clipTriangle(const Item& it, const CVert* v0, const CVert* v1, const CVert* v2, CoreState& cs) {
  const ViewPrep& V = *it.view;
  cs.trisClipped++;
  FV A[9], B[9];
  const CVert* src[3] = {v0, v1, v2};
  for (int j = 0; j < 3; j++) {
    A[j].x = src[j]->vx * (1.0f / 4096.0f); A[j].y = src[j]->vy * (1.0f / 4096.0f); A[j].z = src[j]->vz * (1.0f / 4096.0f);
    for (int k = 0; k < A_COUNT; k++) A[j].a[k] = (float)src[j]->r.a[k];
  }
  const float f = V.f, cx = V.cx, cy = V.cy, G = (float)S3D_GUARD_PX - 1.0f;
  // near plane z >= near: clip z' = z - near >= 0
  for (int j = 0; j < 3; j++) A[j].z -= V.nearZ;
  int n = clipPoly(A, 3, B, 0, 0, 1.0f);
  for (int j = 0; j < n; j++) B[j].z += V.nearZ;
  if (n < 3) return;
  n = clipPoly(B, n, A, f, 0, cx + G); if (n < 3) return;
  n = clipPoly(A, n, B, -f, 0, (V.W + G) - cx); if (n < 3) return;
  n = clipPoly(B, n, A, 0, -f, cy + G); if (n < 3) return;
  n = clipPoly(A, n, B, 0, f, (V.H + G) - cy); if (n < 3) return;
  RV R[9];
  for (int j = 0; j < n; j++) {
    float iz = 1.0f / B[j].z;
    R[j].X = (int32_t)lroundf((cx + f * B[j].x * iz) * 16.0f);
    R[j].Y = (int32_t)lroundf((cy - f * B[j].y * iz) * 16.0f);
    for (int k = 0; k < A_COUNT; k++) R[j].a[k] = (int32_t)lroundf(B[j].a[k]);
    float d = (float)V.kd / (B[j].z * 4096.0f);
    R[j].a[A_DEPTH] = d > 65535.0f ? 65535 : (int32_t)d;
  }
  const CullMode cull = it.pipe->cull;
  for (int j = 1; j + 1 < n; j++) {
    int32_t det = (R[j].X - R[0].X) * (R[j + 1].Y - R[0].Y) - (R[j + 1].X - R[0].X) * (R[j].Y - R[0].Y);
    if (det == 0 || (cull == CULL_BACK && det > 0) || (cull == CULL_FRONT && det < 0)) continue;
    it.pipe->raster(&R[0], &R[j], &R[j + 1], cs.rc);
  }
}

// ======================= meshlet prefetch =======================
// While a meshlet is processed, DMA copies the next one's vertices and indices from flash into SRAM.
// The reads use the XIP "no allocate" alias with 32-bit transfers: geometry streams through without evicting
// texture lines from the 16 KB cache (measured ~2 % faster than the cached alias on an 18k-triangle model).
S3D_RAM void Device::fetchStart(CoreState& cs, const Meshlet& ml, const Mesh& mesh, int slot) {
  const Vertex* vs = mesh.vertices + ml.firstVertex;
  const uint8_t* is = mesh.indices + ml.firstIndex;
#if S3D_RP2040 && S3D_PREFETCH
  const uintptr_t va = (uintptr_t)vs, ia = (uintptr_t)is;
  if (cs.dmaV >= 0 && cs.dmaI >= 0 && (va >> 24) == (XIP_BASE >> 24) && (ia >> 24) == (XIP_BASE >> 24)) {
    // 32-bit transfers over the word-aligned span (one flash access per word, not per byte)
    const uintptr_t v0 = va & ~(uintptr_t)3, v1 = (va + ml.vertexCount * sizeof(Vertex) + 3) & ~(uintptr_t)3;
    const uintptr_t i0 = ia & ~(uintptr_t)3, i1 = (ia + ml.triangleCount * 3 + 3) & ~(uintptr_t)3;
    dma_channel_config cv = dma_channel_get_default_config(cs.dmaV);
    channel_config_set_transfer_data_size(&cv, DMA_SIZE_32);
    channel_config_set_read_increment(&cv, true);
    channel_config_set_write_increment(&cv, true);
    dma_channel_configure(cs.dmaV, &cv, cs.vbuf[slot], (const void*)(v0 - XIP_BASE + XIP_NOALLOC_BASE), (v1 - v0) >> 2, true);
    dma_channel_config ci = dma_channel_get_default_config(cs.dmaI);
    channel_config_set_transfer_data_size(&ci, DMA_SIZE_32);
    channel_config_set_read_increment(&ci, true);
    channel_config_set_write_increment(&ci, true);
    dma_channel_configure(cs.dmaI, &ci, cs.ibuf[slot], (const void*)(i0 - XIP_BASE + XIP_NOALLOC_BASE), (i1 - i0) >> 2, true);
    cs.srcV[slot] = (const Vertex*)(cs.vbuf[slot] + (va - v0));
    cs.srcI[slot] = cs.ibuf[slot] + (ia - i0);
    cs.pending[slot] = 1;
    return;
  }
#endif
  cs.srcV[slot] = vs;   // already in SRAM (or no DMA channel): read in place
  cs.srcI[slot] = is;
  cs.pending[slot] = 0;
}

S3D_RAM void Device::fetchWait(CoreState& cs, int slot) {
#if S3D_RP2040 && S3D_PREFETCH
  if (cs.pending[slot]) {
    dma_channel_wait_for_finish_blocking(cs.dmaV);
    dma_channel_wait_for_finish_blocking(cs.dmaI);
    cs.pending[slot] = 0;
  }
#else
  (void)cs; (void)slot;
#endif
}

// ======================= per band execution =======================
S3D_RAM void Device::drawItem(const Item& it, CoreState& cs, int y0, int y1) {
  if (it.y1 < y0 || it.y0 >= y1) return;
  const Mesh& mesh = *it.mesh;
  RasterCtx& rc = cs.rc;
  rc.tex = it.mat ? it.mat->texture : nullptr;
  rc.mat = it.mat;
  static const FogParams noFog = {0, 0, 0};
  rc.fog = it.fog ? &it.fog->col : &noFog;   // shaders may read it even when fog is off
  const RasterFn raster = it.pipe->raster;
  const CullMode cull = it.pipe->cull;
  PROF_BEGIN(d);
  const int nml = mesh.meshletCount;
  // next meshlet of this draw that touches the band
  auto nextVisible = [&](int m) {
    for (; m < nml; m++) {
      const MLInfo mi = it.ml[m];
      if (!(mi.y0 > mi.y1 || mi.y1 < y0 || mi.y0 >= y1)) break;
    }
    return m;
  };
  int slot = 0;
  int m = nextVisible(0);
  Meshlet ml, nextMl;
  if (m < nml) { ml = mesh.meshlets[m]; fetchStart(cs, ml, mesh, slot); }
  for (; m < nml; ) {
    const MLInfo mi = it.ml[m];
    fetchWait(cs, slot);
    cs.curV = cs.srcV[slot];
    cs.curI = cs.srcI[slot];
    const int nm = nextVisible(m + 1);   // start copying the next meshlet while this one is processed
    if (nm < nml) { nextMl = mesh.meshlets[nm]; fetchStart(cs, nextMl, mesh, slot ^ 1); }
    struct Advance {   // move to the prefetched meshlet whatever path leaves this iteration
      int& m; int nm; int& slot; Meshlet& ml; Meshlet& nextMl;
      ~Advance() { m = nm; slot ^= 1; ml = nextMl; }
    } adv{m, nm, slot, ml, nextMl};
    uint32_t tv = s3dMicros();
    vertexStage(it, ml, cs, y0, y1);
    cs.vertUs += s3dMicros() - tv;
    if (cs.rowMin > mi.y0 || cs.rowMax < mi.y1) {
      // Tighten the meshlet's row range for the next bands of this frame (the bounding sphere is
      // conservative). One 32-bit store, so the other core always reads a consistent pair.
      MLInfo tight;
      tight.y0 = (int16_t)(cs.rowMin > mi.y0 ? cs.rowMin : mi.y0);
      tight.y1 = (int16_t)(cs.rowMax < mi.y1 ? cs.rowMax : mi.y1);
      it.ml[m] = tight;
      if (tight.y1 < y0 || tight.y0 >= y1) continue;
    }
    const uint8_t* const ix0 = cs.curI;
    const CVert* cache = cs.cache;
    // pass 1: reject / cull triangles, remember the survivors and the vertices they use
    uint8_t* need = cs.need;
    memset(need, 0, ml.vertexCount);
    int nk = 0;
    const uint8_t* ix = ix0;
    for (int t = 0; t < ml.triangleCount; t++, ix += 3) {
      const int i0 = ix[0], i1 = ix[1], i2 = ix[2];
      const CVert* c0 = &cache[i0];
      const CVert* c1 = &cache[i1];
      const CVert* c2 = &cache[i2];
      if (c0->flags & c1->flags & c2->flags & (F_L | F_R | F_T | F_B | F_NEAR | F_FAR)) continue;
      if (!((c0->flags | c1->flags | c2->flags) & F_CLIP)) {
        int32_t det = (c1->r.X - c0->r.X) * (c2->r.Y - c0->r.Y) - (c2->r.X - c0->r.X) * (c1->r.Y - c0->r.Y);
        if (det == 0 || (cull == CULL_BACK && det > 0) || (cull == CULL_FRONT && det < 0)) continue;
      }
      cs.keep[nk++] = (uint8_t)t;
      need[i0] = need[i1] = need[i2] = 1;
    }
    if (!nk) continue;
    tv = s3dMicros();
    attributeStage(it, ml, cs);
    cs.vertUs += s3dMicros() - tv;
    // pass 2: rasterize the survivors
    cs.tris += nk;
    for (int k = 0; k < nk; k++) {
      ix = ix0 + 3 * cs.keep[k];
      const CVert* c0 = &cache[ix[0]];
      const CVert* c1 = &cache[ix[1]];
      const CVert* c2 = &cache[ix[2]];
      if ((c0->flags | c1->flags | c2->flags) & F_CLIP) { clipTriangle(it, c0, c1, c2, cs); continue; }
      PROF_BEGIN(r);
      raster(&c0->r, &c1->r, &c2->r, rc);
      PROF_END(r, 0);
    }
  }
  PROF_END(d, 1);
}

static void fillRows(uint8_t* color, ColorFormat fmt, int width, int y0, int rows, int H, const uint8_t* top, const uint8_t* bot) {
  bool flat = top[0] == bot[0] && top[1] == bot[1] && top[2] == bot[2];
  for (int r = 0; r < rows; r++) {
    int y = y0 + r;
    uint32_t c;
    if (flat) c = packColor(fmt, top[0], top[1], top[2]);
    else {
      int t = H > 1 ? (y * 256) / (H - 1) : 0;
      c = packColor(fmt, top[0] + (((bot[0] - top[0]) * t) >> 8), top[1] + (((bot[1] - top[1]) * t) >> 8), top[2] + (((bot[2] - top[2]) * t) >> 8));
    }
    if (fmt == RGB565) {
      uint16_t* p = (uint16_t*)color + (size_t)r * width;
      uint32_t c2 = c | (c << 16);
      int i = 0;
      if (((uintptr_t)p & 2) && width) { p[0] = (uint16_t)c; i = 1; }
      uint32_t* q = (uint32_t*)(p + i);
      int n2 = (width - i) >> 1;
      for (int k = 0; k < n2; k++) q[k] = c2;
      if ((width - i) & 1) p[width - 1] = (uint16_t)c;
    } else {
      memset(color + (size_t)r * width, (int)c, width);
    }
  }
}

void Device::renderBand(int band, int buf, int core) {
  uint32_t t0 = s3dMicros();
  CoreState& cs = core_[core];
  const int W = cfg_.width;
  const int y0 = band * cfg_.bandRows;
  const int y1 = (y0 + cfg_.bandRows > cfg_.height) ? cfg_.height : y0 + cfg_.bandRows;
  const int rows = y1 - y0;
  uint8_t* color = mem_ + (size_t)buf * bufBytes_;
  uint8_t* depth = color + align4((size_t)W * cfg_.bandRows * colorBytes(cfg_.colorFormat));
  if (cfg_.depthFormat != DEPTH_NONE) memset(depth, 0, (size_t)W * rows * depthBytes(cfg_.depthFormat));
  RasterCtx& rc = cs.rc;
  rc.color = color; rc.depth = depth; rc.width = W; rc.y0 = y0; rc.y1 = y1; rc.time = time_;
  rc.pixels = 0; rc.tris = 0;
  Band b;
  b.color = color; b.depth = cfg_.depthFormat != DEPTH_NONE ? depth : nullptr;
  b.y0 = (uint16_t)y0; b.rows = (uint16_t)rows; b.width = (uint16_t)W; b.height = cfg_.height;
  b.format = cfg_.colorFormat; b.depthFormat = cfg_.depthFormat; b.core = (uint8_t)core; b.last = 0; b.frame = frame_;
  for (int i = 0; i < nitems_; i++) {
    const Item& it = items_[i];
    switch (it.type) {
      case CMD_CLEAR: fillRows(color, cfg_.colorFormat, W, y0, rows, cfg_.height, it.clearTop, it.clearBot); break;
      case CMD_CALLBACK: if (it.fn) it.fn(b, it.user); break;
      case CMD_DRAW: drawItem(it, cs, y0, y1); break;
      default: break;
    }
  }
  cs.pixels += rc.pixels;
  cs.drawn += rc.tris;
  cs.busyUs += s3dMicros() - t0;
  bufBand_[buf] = (int16_t)band;
  bufCore_[buf] = (uint8_t)core;
}

// ======================= scheduling =======================
bool Device::claim(int& buf, int& band) {
  uint32_t s = lockAcquire(lock_);
  bool ok = false;
  if (nextBand_ < nbands_) {
    for (int i = 0; i < nbuf_; i++) {
      if (bufState_[i] == 0) { bufState_[i] = 1; buf = i; band = nextBand_++; ok = true; break; }
    }
  }
  lockRelease(lock_, s);
  return ok;
}

// A rendered band waits for core 0 to present it; without a present callback its buffer is free at once,
// so each core keeps rendering into its own buffer without waiting for the other.
void Device::finishBand(int buf) {
  if (presentFn_) { bufState_[buf] = 2; return; }
  uint32_t s = lockAcquire(lock_);
  bufState_[buf] = 0;
  presented_ = presented_ + 1;
  lockRelease(lock_, s);
}

void Device::serviceCore1() {
  if (!active_) return;
  core1Busy_ = true;
  S3D_DMB();
  int buf, band;
  while (active_ && claim(buf, band)) {
    renderBand(band, buf, 1);
    S3D_DMB();
    finishBand(buf);
  }
  S3D_DMB();
  core1Busy_ = false;
}

void Device::submit(const CommandList& cmds, PresentFn present, void* user) {
  if (!mem_) return;
  uint32_t t0 = s3dMicros();
  frame_++;
  time_ = t0 / 1000;
  memset(&stats_, 0, sizeof(stats_));
  for (int c = 0; c < 2; c++) { core_[c].busyUs = core_[c].verts = core_[c].tris = core_[c].trisClipped = core_[c].pixels = core_[c].drawn = core_[c].vertUs = core_[c].attrs = 0; }
  if (cmds.overflowed()) stats_.errors |= ERR_COMMANDS;
  if (!prepare(cmds)) { nitems_ = 0; stats_.errors |= ERR_ARENA; }
  uint32_t t1 = s3dMicros();
  presentFn_ = present;
  for (int i = 0; i < nbuf_; i++) bufState_[i] = 0;
  S3D_DMB();
  presented_ = 0;
  nextBand_ = 0;
  S3D_DMB();
  active_ = cfg_.useCore1 && S3D_RP2040;
  uint32_t presentUs = 0;
  while (presented_ < nbands_) {
    int ready = -1;
    for (int i = 0; i < nbuf_; i++)
      if (bufState_[i] == 2 && (ready < 0 || bufBand_[i] < bufBand_[ready])) ready = i;
    if (ready >= 0) {
      if (present) {
        const int W = cfg_.width, band = bufBand_[ready];
        const int y0 = band * cfg_.bandRows;
        const int y1 = (y0 + cfg_.bandRows > cfg_.height) ? cfg_.height : y0 + cfg_.bandRows;
        uint8_t* color = mem_ + (size_t)ready * bufBytes_;
        Band b;
        b.color = color;
        b.depth = cfg_.depthFormat != DEPTH_NONE ? color + align4((size_t)W * cfg_.bandRows * colorBytes(cfg_.colorFormat)) : nullptr;
        b.y0 = (uint16_t)y0; b.rows = (uint16_t)(y1 - y0); b.width = (uint16_t)W; b.height = cfg_.height;
        b.format = cfg_.colorFormat; b.depthFormat = cfg_.depthFormat; b.core = bufCore_[ready];
        b.last = presented_ == nbands_ - 1; b.frame = frame_;
        uint32_t tp = s3dMicros();
        present(b, user);
        presentUs += s3dMicros() - tp;
      }
      S3D_DMB();
      bufState_[ready] = 0;
      presented_ = presented_ + 1;
      continue;
    }
    int buf, band;
    if (claim(buf, band)) {
      renderBand(band, buf, 0);
      S3D_DMB();
      finishBand(buf);
    }
  }
  active_ = false;
  S3D_DMB();
  while (core1Busy_) {}
  stats_.frame = frame_;
  stats_.prepUs = t1 - t0;
  stats_.presentUs = presentUs;
  stats_.bands = nbands_;
  for (int c = 0; c < 2; c++) {
    stats_.renderUs[c] = core_[c].busyUs;
    stats_.vertices += core_[c].verts;
    stats_.triangles += core_[c].tris;
    stats_.trianglesClipped += core_[c].trisClipped;
    stats_.pixels += core_[c].pixels;
    stats_.vertexUs += core_[c].vertUs;
    stats_.vertexAttribs += core_[c].attrs;
  }
  stats_.trianglesDrawn = core_[0].drawn + core_[1].drawn;
  stats_.frameUs = s3dMicros() - t0;
}

}  // namespace s3d
