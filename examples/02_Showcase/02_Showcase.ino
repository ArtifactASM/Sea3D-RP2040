// Sea3D-RP2040 - Showcase: 320x240 RGB565, 16-bit depth, rendered in 60-row bands by both cores and
// streamed over USB to tools/s3d_viewer.py (pygame window, keyboard + mouse sent back to the board).
//
//   python3 tools/s3d_viewer.py --port /dev/ttyACM0
//
// Keys: WASD/QE move, arrows or left-drag look, Shift fast | 0-4 point lights | p perspective correction
//       f fog | c cull mode | o pause animation | b RLE compression | n present on/off (render-only timing)
//       m use core 1 on/off | r reset camera | h help
//
// Board: any RP2040 (tested on Arduino Nano RP2040 Connect, arduino-pico core, 133-176 MHz).
// SPDX-License-Identifier: MIT
#include <Sea3D.h>
#include "knot.h"
#include "floorgrid.h"
#include "crate.h"

using namespace s3d;

// ---------------- render target: 320x240 in bands of 60 rows, 2 band buffers (one per core) ----------------
static const uint16_t W = 320, H = 240, BAND = 60;
alignas(4) static uint8_t gpuMemory[2 * (W * BAND * 2 + W * BAND * 2)];   // 2 x (colour RGB565 + depth 16)
static DeviceConfig cfg;
static Device gpu;
static CommandBuffer<32> cmd;
static StreamLink link(Serial);

// ---------------- pipelines: one specialised rasterizer each ----------------
typedef shader::Standard<TEX_RGB565, SHADE_LIGHT_RGB | SHADE_FOG> LitTextured;
typedef shader::Standard<TEX_NONE, 0> Unlit;
static Pipeline<RGB565, DEPTH_16, LitTextured, OPT_PERSPECTIVE> pipePersp;
static Pipeline<RGB565, DEPTH_16, LitTextured> pipeAffine;
static Pipeline<RGB565, DEPTH_16, Unlit> pipeUnlit;

// ---------------- scene ----------------
static Material matKnot = {&knot_texture, 255, 255, 255, 0};
static Material matFloor = {&floorgrid_texture, 255, 255, 255, 0};
static Material matCrate = {&crate_texture, 255, 255, 255, 0};
static Material matLamp[4] = {{nullptr, 255, 120, 90, 0}, {nullptr, 110, 255, 140, 0}, {nullptr, 120, 150, 255, 0}, {nullptr, 255, 230, 150, 0}};
static const float lampCol[4][3] = {{2.4f, 0.8f, 0.5f}, {0.6f, 2.2f, 0.8f}, {0.6f, 0.9f, 2.6f}, {2.0f, 1.8f, 1.1f}};
static Lighting lighting;
static Fog fog;

static Vec3 camPos;
static float camYaw, camPitch;
static int nLights = 3;
static bool persp = true, fogOn = true, paused = false, presentOn = true, cullBack = true, useCore1 = true, rle = true;
static uint32_t animMs = 0, lastMs = 0;

static void resetCamera() { camPos = vec3(0, 1.6f, 6.0f); camYaw = 0; camPitch = -0.18f; }

static void configure() {
  cfg.width = W; cfg.height = H;
  cfg.colorFormat = RGB565; cfg.depthFormat = DEPTH_16;
  cfg.bandRows = BAND; cfg.buffers = 2; cfg.useCore1 = useCore1;
  gpu.begin(cfg, gpuMemory, sizeof(gpuMemory));
}

static void help() {
  link.sendText("keys: WASD/QE move, arrows/drag look, Shift fast | 0-4 lights | p perspective | f fog | c cull | "
                "o pause | b RLE | n present | m core1 | r reset");
}

void setup() {
  Serial.begin(115200);
  link.setConnectedCheck([] { return (bool)Serial; });
  configure();
  resetCamera();
  lighting.ambient[0] = 0.16f; lighting.ambient[1] = 0.16f; lighting.ambient[2] = 0.2f;
  lighting.directionalCount = 1;
  lighting.directional[0] = DirectionalLight{normalize(vec3(-0.4f, -1.0f, -0.5f)), 0.55f, 0.55f, 0.5f};
  lighting.attenuation = 0.12f;
  fog.start = 7; fog.end = 26; fog.r = 120; fog.g = 140; fog.b = 170;
  lastMs = millis();
}

static void handleInput(float dt) {
  int k;
  while ((k = link.poll()) != 0) {
    if (k >= '0' && k <= '4') nLights = k - '0';
    else if (k == 'p') persp = !persp;
    else if (k == 'f') fogOn = !fogOn;
    else if (k == 'o') paused = !paused;
    else if (k == 'b') { rle = !rle; link.setCompression(rle ? COMPRESS_RLE : COMPRESS_NONE); }
    else if (k == 'n') presentOn = !presentOn;
    else if (k == 'c') cullBack = !cullBack;
    else if (k == 'm') { useCore1 = !useCore1; configure(); }
    else if (k == 'r') resetCamera();
    else if (k == 'h') help();
  }
  const Input& in = link.input();
  int32_t mdx, mdy, wheel;
  link.takeMotion(mdx, mdy, wheel);
  float speed = (in.keys & KEY_SHIFT) ? 6.0f : 2.0f;
  float turn = 1.6f * dt;
  if (in.keys & KEY_LEFT) camYaw -= turn;
  if (in.keys & KEY_RIGHT) camYaw += turn;
  if (in.keys & KEY_UP) camPitch += turn;
  if (in.keys & KEY_DOWN) camPitch -= turn;
  camYaw += mdx * 0.006f;
  camPitch -= mdy * 0.006f;
  if (camPitch > 1.4f) camPitch = 1.4f;
  if (camPitch < -1.4f) camPitch = -1.4f;
  Vec3 fwd = vec3(sinf(camYaw), 0, -cosf(camYaw)), right = vec3(cosf(camYaw), 0, sinf(camYaw));
  float s = speed * dt;
  if (in.keys & KEY_W) camPos = camPos + fwd * s;
  if (in.keys & KEY_S) camPos = camPos - fwd * s;
  if (in.keys & KEY_D) camPos = camPos + right * s;
  if (in.keys & KEY_A) camPos = camPos - right * s;
  if (in.keys & KEY_E) camPos.y += s;
  if (in.keys & KEY_Q) camPos.y -= s;
}

void loop() {
  uint32_t now = millis();
  float dt = (now - lastMs) * 0.001f;
  lastMs = now;
  if (dt > 0.2f) dt = 0.2f;
  handleInput(dt);
  if (!paused) animMs += (uint32_t)(dt * 1000);
  float t = animMs * 0.001f;

  // point lights orbiting the knot
  lighting.pointCount = nLights;
  for (int i = 0; i < nLights; i++) {
    float a = t * (0.6f + 0.25f * i) + i * 1.57f, r = 2.3f + 0.3f * i;
    lighting.point[i] = PointLight{vec3(r * cosf(a), 0.4f + 0.9f * sinf(t * 0.7f + i), r * sinf(a)), lampCol[i][0], lampCol[i][1], lampCol[i][2]};
  }
  Camera cam;
  cam.setYawPitch(camPos, camYaw, camPitch);
  cam.nearZ = 0.1f;
  cam.farZ = 60.0f;
  PipelineState& lit = persp ? (PipelineState&)pipePersp : (PipelineState&)pipeAffine;
  lit.cull = cullBack ? CULL_BACK : CULL_NONE;

  cmd.reset();
  cmd.clearGradient(18, 26, 52, 120, 140, 170);
  cmd.setCamera(cam);
  cmd.setLighting(lighting);
  cmd.setFog(fogOn ? &fog : nullptr);
  cmd.bindPipeline(lit);
  cmd.draw(floorgrid_mesh, matFloor, Mat34::translation(0, -0.9f, 0));
  cmd.draw(knot_mesh, matKnot, Mat34::translation(0, 0.6f, 0) * Mat34::rotationY(t * 0.5f) * Mat34::rotationX(0.5f));
  cmd.draw(crate_mesh, matCrate, Mat34::translation(2.6f, -0.4f, -1.0f) * Mat34::rotationY(t * 0.8f) * Mat34::scaling(0.5f));
  cmd.draw(crate_mesh, matCrate, Mat34::translation(-3.0f, -0.55f, 0.8f) * Mat34::rotationY(-0.4f) * Mat34::scaling(0.35f));
  cmd.bindPipeline(pipeUnlit);
  for (int i = 0; i < nLights; i++) {
    const Vec3& p = lighting.point[i].position;
    cmd.draw(crate_mesh, matLamp[i], Mat34::translation(p.x, p.y, p.z) * Mat34::scaling(0.06f));
  }

  gpu.submit(cmd, presentOn ? StreamLink::presentCallback : nullptr, &link);

  char extra[128];
  snprintf(extra, sizeof(extra), "\"lights\":%d,\"persp\":%d,\"fog\":%d,\"present\":%d,\"rle\":%d,\"core1\":%d,\"cull\":%d,\"mhz\":%lu",
           nLights, persp, fogOn, presentOn, rle, useCore1, cullBack, (unsigned long)(rp2040.f_cpu() / 1000000));
  link.sendStats(gpu.stats(), extra);
}

// core 1: renders bands whenever core 0 submits a frame
void setup1() {}
void loop1() { gpu.serviceCore1(); }
