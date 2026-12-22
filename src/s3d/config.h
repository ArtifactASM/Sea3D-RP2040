// Sea3D-RP2040 - compile-time configuration and platform glue.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(ARDUINO_ARCH_RP2040) || defined(PICO_ON_DEVICE)
  #define S3D_RP2040 1
  #include "pico.h"
  #include "pico/platform.h"
  #include "hardware/sync.h"
  #include "hardware/timer.h"
  // Hot code (rasterizer, vertex stage) runs from SRAM: no XIP cache misses on the inner loops.
  #define S3D_RAM __attribute__((section(".time_critical.s3d"), noinline))
  #define S3D_CORE() ((int)get_core_num())
  static inline uint32_t s3dMicros() { return time_us_32(); }
  #define S3D_DMB() __dmb()
#else
  // Host build (PC preview / unit tests): single core, no special sections.
  #define S3D_RP2040 0
  #define S3D_RAM __attribute__((noinline))
  #define S3D_CORE() 0
  uint32_t s3dMicros();
  #define S3D_DMB() __sync_synchronize()
#endif

#define S3D_INLINE inline __attribute__((always_inline))

// Integer division. On the RP2040 the hardware divider is driven inline (about 12 cycles): the C '/' operator
// calls a helper that lives in flash, and the XIP cache is constantly evicted by vertex/texture fetches.
// (Interrupt handlers that divide save and restore the divider state, so this is safe from thread code.)
#if S3D_RP2040
#include "hardware/divider.h"
static S3D_INLINE int32_t s3dDiv(int32_t a, int32_t b) { return hw_divider_s32_quotient_inlined(a, b); }
static S3D_INLINE uint32_t s3dUDiv(uint32_t a, uint32_t b) { return hw_divider_u32_quotient_inlined(a, b); }
// Split form: start a division, do other work for ~8 cycles, then read the quotient (hides the latency).
static S3D_INLINE void s3dDivStart(int32_t a, int32_t b) { hw_divider_divmod_s32_start(a, b); }
static S3D_INLINE int32_t s3dDivResult() { hw_divider_wait_ready(); return (int32_t)sio_hw->div_quotient; }
#else
static S3D_INLINE int32_t s3dDiv(int32_t a, int32_t b) { return a / b; }
static S3D_INLINE uint32_t s3dUDiv(uint32_t a, uint32_t b) { return a / b; }
static int32_t s3dDivQ_;
static S3D_INLINE void s3dDivStart(int32_t a, int32_t b) { s3dDivQ_ = a / b; }
static S3D_INLINE int32_t s3dDivResult() { return s3dDivQ_; }
#endif

// ---- Limits (override with -D or before including Sea3D.h) ----
#ifndef S3D_MAX_MESHLET_VERTICES
#define S3D_MAX_MESHLET_VERTICES 128   // vertex cache entries per core (52 bytes each)
#endif
#ifndef S3D_MAX_DIR_LIGHTS
#define S3D_MAX_DIR_LIGHTS 4
#endif
#ifndef S3D_MAX_POINT_LIGHTS
#define S3D_MAX_POINT_LIGHTS 4
#endif
#ifndef S3D_ARENA_BYTES
#define S3D_ARENA_BYTES 8192           // per-frame scratch: prepared draws + per-meshlet culling info
#endif
#ifndef S3D_MAX_BUFFERS
#define S3D_MAX_BUFFERS 4              // band buffers in flight
#endif

#ifndef S3D_PREFETCH
#define S3D_PREFETCH 1                 // DMA-prefetch the next meshlet (vertices + indices) from flash into SRAM
#endif

#define S3D_GUARD_PX 128               // guard band: triangles inside [-128, W+128] skip the clipper
#define S3D_MAX_TARGET 512             // max render target width/height (fixed-point ranges depend on it)
#define S3D_FRAC 4                     // fractional bits of the interpolated attributes (per pixel step)
