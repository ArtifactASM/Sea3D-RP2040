// Sea3D-RP2040 - triangle rasterizer (integer only), instantiated per pipeline.
//
// Coordinates: X, Y in 1/16 pixel (Q4). Pixel (x, y) is covered when its centre (16x+8, 16y+8) is inside the
// triangle, using the top-left fill rule (shared edges are drawn exactly once).
// Attributes are interpolated with plane equations evaluated in integers: per pixel only additions.
// SPDX-License-Identifier: MIT
#pragma once
#include "pixel.h"
#if defined(S3D_PROFILE) && S3D_RP2040
#include "hardware/structs/systick.h"
#endif

namespace s3d {

// Attribute slots of a rasterizer vertex.
enum { A_DEPTH = 0, A_U, A_V, A_LR, A_LG, A_LB, A_FOG, A_COUNT };

// Rasterizer vertex: screen position + attributes.
//  depth: 1/z scaled to 0..65535 (65535 at nearZ); u,v: texels Q8; light: Q14 (16384 = 1.0, max 32767); fog: Q14.
struct RV {
  int32_t X, Y;
  int32_t a[A_COUNT];
};

// Everything a fragment shader can read.
struct Frag {
  int x, y;           // target pixel
  int u, v;           // texels, Q8 (NEED_UV)
  int lr, lg, lb;     // light, Q14 (NEED_LIGHT: lr == lg == lb)
  int fog;            // 0..16384 (NEED_FOG)
  uint32_t texel;     // index of the texel at (u, v) in the bound texture (shaders with TEXEL = 1)
  const void* texData;
  const Texture* tex;
  const struct Material* mat;
  const struct FogParams* fogp;
  uint32_t time;      // ms at submit()
};

struct FogParams {
  int r, g, b;
};

// Per core, per band, per draw state handed to the rasterizer.
struct RasterCtx {
  uint8_t* color;       // band colour rows (width pixels each)
  uint8_t* depth;       // band depth rows
  int width;            // target width
  int y0, y1;           // band rows [y0, y1)
  const Texture* tex;
  const Material* mat;
  const FogParams* fog;
  uint32_t time;
  uint32_t pixels;      // stats
  uint32_t tris;
};

typedef void (*RasterFn)(const RV*, const RV*, const RV*, RasterCtx&);

// n * 2^(S3D_FRAC+4) / det (det > 0), clamped to +-2^26 (only extreme slivers reach the clamp).
static S3D_INLINE int32_t gradDiv(int32_t n, int32_t det) {
  int32_t an = n < 0 ? -n : n;
  int32_t g;
  if (an < (1 << 23)) {
    g = s3dDiv(n * 256, det);
  } else {
    int s = 1;
    while ((an >> s) >= (1 << 23)) s++;
    int32_t ds = det >> s;
    if (ds == 0) return n < 0 ? -(1 << 26) : (1 << 26);
    g = s3dDiv((n >> s) * 256, ds);
  }
  if (g > (1 << 26)) g = 1 << 26;
  else if (g < -(1 << 26)) g = -(1 << 26);
  return g;
}
static inline int32_t gradDiv64(int64_t n, int32_t det) {
  int64_t an = n < 0 ? -n : n;
  int s = 0;
  while ((an >> s) >= (1 << 23)) s++;
  int32_t ds = det >> s;
  if (ds == 0) return n < 0 ? -(1 << 26) : (1 << 26);
  int32_t g = s3dDiv((int32_t)(n >> s) * 256, ds);
  if (g > (1 << 26)) g = 1 << 26;
  else if (g < -(1 << 26)) g = -(1 << 26);
  return g;
}

// Restrict [nmin, nmax] to the pixels where e + dx * n >= 0. Returns false if the row is empty.
static S3D_INLINE bool edgeSpan(int32_t e, int32_t dx, int& nmin, int& nmax) {
  if (dx > 0) {
    if (e < 0) { int q = (int)s3dDiv(dx - 1 - e, dx); if (q > nmin) nmin = q; }
  } else if (dx < 0) {
    if (e < 0) return false;
    int q = (int)s3dDiv(e, -dx);
    if (q < nmax) nmax = q;
  } else if (e < 0) {
    return false;
  }
  return true;
}

// Edge a -> b: value at (px, py) with the top-left bias, and its steps per pixel in x and per row in y.
static S3D_INLINE void edgeSetup(int32_t xa, int32_t ya, int32_t xb, int32_t yb, int32_t px, int32_t py, int32_t& e, int32_t& ex, int32_t& ey) {
  int32_t Ax = xb - xa, Ay = yb - ya;
  e = Ax * (py - ya) - Ay * (px - xa);
  if (!((Ay < 0) || (Ay == 0 && Ax > 0))) e -= 1;
  ex = -Ay * 16;
  ey = Ax * 16;
}

template <ColorFormat CF, DepthFormat DF, class SH, uint32_t OPT>
struct Raster {
  typedef typename PixelTraits<CF>::T Pix;
  typedef typename DepthTraits<DF>::T Dep;
  enum : uint32_t { N = SH::NEEDS };
  static constexpr bool DEP = DF != DEPTH_NONE;
  static constexpr bool UV = (N & NEED_UV) != 0;
  static constexpr bool LRGB = (N & NEED_LIGHT_RGB) != 0;
  static constexpr bool LMONO = (N & NEED_LIGHT) != 0 && !LRGB;
  static constexpr bool FOG = (N & NEED_FOG) != 0;
  static constexpr bool PERSP = UV && (OPT & OPT_PERSPECTIVE) != 0;
  static constexpr bool DITH = (OPT & OPT_DITHER) != 0;
  static constexpr bool ZW = (OPT & OPT_NO_DEPTH_WRITE) == 0;
  // active attribute slots, in order
  static constexpr int I_D = 0;
  static constexpr int I_U = I_D + (DEP ? 1 : 0);
  static constexpr int I_V = I_U + (UV ? 1 : 0);
  static constexpr int I_W = I_V + (UV ? 1 : 0);
  static constexpr int I_L = I_W + (PERSP ? 1 : 0);
  static constexpr int I_F = I_L + (LRGB ? 3 : (LMONO ? 1 : 0));
  static constexpr int K = I_F + (FOG ? 1 : 0);
  static constexpr int KA = K > 0 ? K : 1;

  // Texture parameters copied once per triangle (the compiler cannot assume pixel stores leave them unchanged).
  struct Tex {
    const void* data;
    int32_t wm, hm, sh;
  };

  template <bool P>
  static S3D_INLINE void span(Pix* cp, Dep* zp, int xs, int y, int len, const int32_t* acc, const int32_t* gx, Frag& f, const Tex& tx) {
    // attributes in named locals: lets the compiler keep the hot ones in registers
    int32_t z = DEP ? acc[I_D] : 0, gz = DEP ? gx[I_D] : 0;
    int32_t u = UV ? acc[I_U] : 0, gu = UV ? gx[I_U] : 0;
    int32_t v = UV ? acc[I_V] : 0, gv = UV ? gx[I_V] : 0;
    int32_t w = PERSP ? acc[I_W] : 0, gw = PERSP ? gx[I_W] : 0;
    int32_t l0 = (LMONO || LRGB) ? acc[I_L] : 0, g0 = (LMONO || LRGB) ? gx[I_L] : 0;
    int32_t l1 = LRGB ? acc[I_L + 1] : 0, g1 = LRGB ? gx[I_L + 1] : 0;
    int32_t l2 = LRGB ? acc[I_L + 2] : 0, g2 = LRGB ? gx[I_L + 2] : 0;
    int32_t fg = FOG ? acc[I_F] : 0, gf = FOG ? gx[I_F] : 0;
    Pix* const end = cp + len;
    int x = xs;
    for (; cp < end; cp++, x++) {
      bool vis = true;
      if (DEP) {
        int32_t zz = z >> (S3D_FRAC + DepthTraits<DF>::SHIFT);
        if (zz < 0) zz = 0;
        if (DF == DEPTH_16) { if (zz > 65535) zz = 65535; } else { if (zz > 255) zz = 255; }
        if ((uint32_t)zz < *zp) vis = false;
        else if (ZW) *zp = (Dep)zz;
      }
      if (vis) {
        f.x = x;
        if (UV) {
          int tu, tv;
          if (P) {
            int32_t ww = w >> 4; if (ww < 1) ww = 1;   // Q13
            tu = (int)s3dDiv(u << 9, ww);
            tv = (int)s3dDiv(v << 9, ww);
          } else {
            tu = u >> S3D_FRAC;
            tv = v >> S3D_FRAC;
          }
          f.u = tu; f.v = tv;
          if (SH::TEXEL) f.texel = (uint32_t)(((tv >> 8) & tx.hm) << tx.sh) | (uint32_t)((tu >> 8) & tx.wm);
        }
        if (LMONO) f.lr = f.lg = f.lb = l0 >> S3D_FRAC;
        if (LRGB) { f.lr = l0 >> S3D_FRAC; f.lg = l1 >> S3D_FRAC; f.lb = l2 >> S3D_FRAC; }
        if (FOG) f.fog = fg >> S3D_FRAC;
        Rgb c = SH::shade(f);
        *cp = packPixel<CF, DITH>(c.r, c.g, c.b, x, y);
      }
      if (DEP) { z += gz; zp++; }
      if (UV) { u += gu; v += gv; }
      if (PERSP) w += gw;
      if (LMONO || LRGB) l0 += g0;
      if (LRGB) { l1 += g1; l2 += g2; }
      if (FOG) fg += gf;
    }
  }

  static S3D_RAM void draw(const RV* p0, const RV* p1, const RV* p2, RasterCtx& rc) {
    int32_t X0 = p0->X, Y0 = p0->Y, X1 = p1->X, Y1 = p1->Y, X2 = p2->X, Y2 = p2->Y;
    int32_t det = (X1 - X0) * (Y2 - Y0) - (X2 - X0) * (Y1 - Y0);
    if (det == 0) return;
    if (det < 0) {   // make the winding positive
      const RV* t = p1; p1 = p2; p2 = t;
      X1 = p1->X; Y1 = p1->Y; X2 = p2->X; Y2 = p2->Y;
      det = -det;
    }
    // ---- bounding box (pixel centres), clipped to the band ----
    int32_t mnX = X0 < X1 ? (X0 < X2 ? X0 : X2) : (X1 < X2 ? X1 : X2);
    int32_t mxX = X0 > X1 ? (X0 > X2 ? X0 : X2) : (X1 > X2 ? X1 : X2);
    int32_t mnY = Y0 < Y1 ? (Y0 < Y2 ? Y0 : Y2) : (Y1 < Y2 ? Y1 : Y2);
    int32_t mxY = Y0 > Y1 ? (Y0 > Y2 ? Y0 : Y2) : (Y1 > Y2 ? Y1 : Y2);
    int bx0 = (mnX + 7) >> 4, bx1 = (mxX - 8) >> 4, by0 = (mnY + 7) >> 4, by1 = (mxY - 8) >> 4;
    if (bx0 < 0) bx0 = 0;
    if (bx1 > rc.width - 1) bx1 = rc.width - 1;
    if (by0 < rc.y0) by0 = rc.y0;
    if (by1 > rc.y1 - 1) by1 = rc.y1 - 1;
    if (bx0 > bx1 || by0 > by1) return;
    rc.tris++;
#if defined(S3D_PROFILE) && S3D_RP2040
    extern uint32_t g_prof[8];
    uint32_t _t0 = systick_hw->cvr;
#endif

    // ---- attributes at the 3 vertices ----
    int32_t a0[KA], a1[KA], a2[KA];
    bool persp = false;
    {
      int32_t ub = 0, vb = 0;
      if (UV && rc.tex) {   // remove whole texture repeats so the values stay small (wrapping is preserved)
        int32_t u0 = p0->a[A_U], u1 = p1->a[A_U], u2 = p2->a[A_U];
        int32_t v0 = p0->a[A_V], v1 = p1->a[A_V], v2 = p2->a[A_V];
        int32_t mu = u0 < u1 ? (u0 < u2 ? u0 : u2) : (u1 < u2 ? u1 : u2);
        int32_t mv = v0 < v1 ? (v0 < v2 ? v0 : v2) : (v1 < v2 ? v1 : v2);
        ub = mu & ~(((int32_t)rc.tex->width << 8) - 1);
        vb = mv & ~(((int32_t)rc.tex->height << 8) - 1);
      }
      const RV* pv[3] = {p0, p1, p2};
      int32_t* av[3] = {a0, a1, a2};
      int32_t dmax = 1, dmin = 0x7fffffff;
      if (PERSP) {
        for (int j = 0; j < 3; j++) { int32_t d = pv[j]->a[A_DEPTH]; if (d > dmax) dmax = d; if (d < dmin) dmin = d; }
        persp = dmax * 32 > dmin * 33;   // > 3 % depth change across the triangle
      }
      for (int j = 0; j < 3; j++) {
        const RV* p = pv[j];
        int32_t* a = av[j];
        if (DEP) a[I_D] = p->a[A_DEPTH];
        if (UV) {
          int32_t u = p->a[A_U] - ub, v = p->a[A_V] - vb;
          if (PERSP) {
            int32_t w = persp ? (int32_t)s3dUDiv((uint32_t)p->a[A_DEPTH] << 13, (uint32_t)dmax) : 8192;   // Q13
            if (persp) { u = (int32_t)(((int64_t)u * w) >> 13); v = (int32_t)(((int64_t)v * w) >> 13); }
            a[I_W] = w;
          }
          a[I_U] = u;
          a[I_V] = v;
        }
        if (LMONO) a[I_L] = p->a[A_LR];
        if (LRGB) { a[I_L] = p->a[A_LR]; a[I_L + 1] = p->a[A_LG]; a[I_L + 2] = p->a[A_LB]; }
        if (FOG) a[I_F] = p->a[A_FOG];
      }
    }

    // ---- gradients (per pixel, Q4) ----
    int32_t dX1 = X1 - X0, dY1 = Y1 - Y0, dX2 = X2 - X0, dY2 = Y2 - Y0;
    int32_t gx[KA], gy[KA], ref[KA];
    bool small = (mxX - mnX) <= 1024 && (mxY - mnY) <= 1024;   // <= 64 px: 32-bit products are safe
    int xr = X0 >> 4, yr = Y0 >> 4;                            // reference pixel: the one holding vertex 0
    int32_t ox = (xr * 16 + 8) - X0, oy = (yr * 16 + 8) - Y0;  // |ox|, |oy| <= 8
#pragma GCC unroll 8
    for (int k = 0; k < K; k++) {
      int32_t d1 = a1[k] - a0[k], d2 = a2[k] - a0[k];
      if (small) {
        gx[k] = gradDiv(d1 * dY2 - d2 * dY1, det);
        gy[k] = gradDiv(d2 * dX1 - d1 * dX2, det);
      } else {
        gx[k] = gradDiv64((int64_t)d1 * dY2 - (int64_t)d2 * dY1, det);
        gy[k] = gradDiv64((int64_t)d2 * dX1 - (int64_t)d1 * dX2, det);
      }
      ref[k] = (a0[k] << S3D_FRAC) + ((gx[k] * ox + gy[k] * oy) >> 4);
    }

    // ---- edge functions (inside: e >= 0 with the top-left bias), at the centre of (bx0, by0) ----
    const int32_t px = bx0 * 16 + 8, py = by0 * 16 + 8;
    int32_t ex[3], ey[3], e[3];
    edgeSetup(X1, Y1, X2, Y2, px, py, e[0], ex[0], ey[0]);   // edge 1 -> 2 (opposite vertex 0)
    edgeSetup(X2, Y2, X0, Y0, px, py, e[1], ex[1], ey[1]);   // edge 2 -> 0
    edgeSetup(X0, Y0, X1, Y1, px, py, e[2], ex[2], ey[2]);   // edge 0 -> 1

#if defined(S3D_PROFILE) && S3D_RP2040
    g_prof[2] += (_t0 - systick_hw->cvr) & 0xFFFFFF;
    _t0 = systick_hw->cvr;
#endif
    Tex tx = {nullptr, 0, 0, 0};
    if (UV && rc.tex) { tx.data = rc.tex->data; tx.wm = rc.tex->width - 1; tx.hm = rc.tex->height - 1; tx.sh = rc.tex->log2w; }
    Frag f;
    f.texData = tx.data;
    f.texel = 0;
    f.tex = rc.tex; f.mat = rc.mat; f.fogp = rc.fog; f.time = rc.time;
    f.u = f.v = 0; f.lr = f.lg = f.lb = 16384; f.fog = 0;
    const int nspan = bx1 - bx0;
    int32_t acc[KA];
    for (int y = by0; y <= by1; y++, e[0] += ey[0], e[1] += ey[1], e[2] += ey[2]) {
      int nmin = 0, nmax = nspan;
      if (!edgeSpan(e[0], ex[0], nmin, nmax)) continue;
      if (!edgeSpan(e[1], ex[1], nmin, nmax)) continue;
      if (!edgeSpan(e[2], ex[2], nmin, nmax)) continue;
      if (nmin > nmax) continue;
      int xs = bx0 + nmin, len = nmax - nmin + 1;
      // wrap-around arithmetic: intermediate products may overflow, the final value (inside the triangle) does not
      uint32_t dyp = (uint32_t)(y - yr), dxp = (uint32_t)(xs - xr);
#pragma GCC unroll 8
      for (int k = 0; k < K; k++) acc[k] = (int32_t)((uint32_t)ref[k] + (uint32_t)gy[k] * dyp + (uint32_t)gx[k] * dxp);
      f.y = y;
      size_t row = (size_t)(y - rc.y0) * rc.width + xs;
      Pix* cp = (Pix*)rc.color + row;
      Dep* zp = DEP ? (Dep*)rc.depth + row : nullptr;
      rc.pixels += len;
      if (PERSP && persp) span<true>(cp, zp, xs, y, len, acc, gx, f, tx);
      else span<false>(cp, zp, xs, y, len, acc, gx, f, tx);
    }
#if defined(S3D_PROFILE) && S3D_RP2040
    g_prof[3] += (_t0 - systick_hw->cvr) & 0xFFFFFF;
#endif
  }
};

}  // namespace s3d
