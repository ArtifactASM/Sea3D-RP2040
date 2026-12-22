// Sea3D-RP2040 - small float math used once per draw / per frame (never per vertex or per pixel).
// World convention: right-handed, +Y up, the camera looks down -Z by default (same as OpenGL, Blender OBJ export).
// SPDX-License-Identifier: MIT
#pragma once
#include "config.h"
#include <math.h>

namespace s3d {

struct Vec3 {
  float x, y, z;
};
static inline Vec3 vec3(float x, float y, float z) { return Vec3{x, y, z}; }
static inline Vec3 operator+(Vec3 a, Vec3 b) { return Vec3{a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 operator-(Vec3 a, Vec3 b) { return Vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 operator*(Vec3 a, float s) { return Vec3{a.x * s, a.y * s, a.z * s}; }
static inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross(Vec3 a, Vec3 b) { return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float length(Vec3 a) { return sqrtf(dot(a, a)); }
static inline Vec3 normalize(Vec3 a) { float l = length(a); return l > 0 ? a * (1.0f / l) : Vec3{0, 0, 0}; }

// Affine 3x4 matrix (rotation/scale + translation). p' = M * [p, 1].
struct Mat34 {
  float m[3][4];

  static Mat34 identity() { Mat34 r = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}; return r; }
  static Mat34 translation(float x, float y, float z) { Mat34 r = identity(); r.m[0][3] = x; r.m[1][3] = y; r.m[2][3] = z; return r; }
  static Mat34 scaling(float s) { Mat34 r = identity(); r.m[0][0] = r.m[1][1] = r.m[2][2] = s; return r; }
  static Mat34 rotationX(float a) { float c = cosf(a), s = sinf(a); Mat34 r = {{{1, 0, 0, 0}, {0, c, -s, 0}, {0, s, c, 0}}}; return r; }
  static Mat34 rotationY(float a) { float c = cosf(a), s = sinf(a); Mat34 r = {{{c, 0, s, 0}, {0, 1, 0, 0}, {-s, 0, c, 0}}}; return r; }
  static Mat34 rotationZ(float a) { float c = cosf(a), s = sinf(a); Mat34 r = {{{c, -s, 0, 0}, {s, c, 0, 0}, {0, 0, 1, 0}}}; return r; }

  Mat34 operator*(const Mat34& b) const {
    Mat34 r;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 4; j++) r.m[i][j] = m[i][0] * b.m[0][j] + m[i][1] * b.m[1][j] + m[i][2] * b.m[2][j];
      r.m[i][3] += m[i][3];
    }
    return r;
  }
  Vec3 transformPoint(Vec3 p) const {
    return Vec3{m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3], m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
                m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
  }
  Vec3 transformDir(Vec3 p) const {
    return Vec3{m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z, m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z, m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z};
  }
};

// Perspective camera. Only the basis + position + vertical field of view are used by the renderer.
struct Camera {
  Vec3 position{0, 0, 3};
  Vec3 right{1, 0, 0}, up{0, 1, 0}, forward{0, 0, -1};
  float fovY = 1.0472f;   // radians (60 deg)
  float nearZ = 0.1f;     // metres; with an 8-bit depth buffer prefer 0.3..0.5
  float farZ = 100.0f;    // metres (<= 120)

  void lookAt(Vec3 eye, Vec3 target, Vec3 worldUp = Vec3{0, 1, 0}) {
    position = eye;
    forward = normalize(target - eye);
    right = normalize(cross(forward, worldUp));
    up = cross(right, forward);
  }
  // yaw = 0 looks toward -Z, positive yaw turns right; pitch > 0 looks up.
  void setYawPitch(Vec3 eye, float yaw, float pitch) {
    position = eye;
    float cp = cosf(pitch);
    forward = Vec3{sinf(yaw) * cp, sinf(pitch), -cosf(yaw) * cp};
    right = normalize(cross(forward, Vec3{0, 1, 0}));
    up = cross(right, forward);
  }
};

}  // namespace s3d
