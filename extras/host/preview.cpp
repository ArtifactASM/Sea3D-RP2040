// Host preview: renders the showcase scene on the PC with the exact same code as the RP2040 (single core).
//   g++ -O2 -std=c++17 -I../../src preview.cpp ../../src/s3d/device.cpp -o preview && ./preview out.ppm [w h bandRows]
// SPDX-License-Identifier: MIT
#include <Sea3D.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "../../examples/02_Showcase/knot.h"
#include "../../examples/02_Showcase/floorgrid.h"
#include "../../examples/02_Showcase/crate.h"

using namespace s3d;
static std::vector<uint16_t> fb;
static int W = 320, H = 240;
static void present(const Band& b, void*) {
  memcpy(&fb[(size_t)b.y0 * W], b.color, (size_t)b.rows * W * 2);
}

int main(int argc, char** argv) {
  const char* out = argc > 1 ? argv[1] : "out.ppm";
  if (argc > 3) { W = atoi(argv[2]); H = atoi(argv[3]); }
  int bandRows = argc > 4 ? atoi(argv[4]) : 40;
  float t = argc > 5 ? atof(argv[5]) : 1.0f;
  fb.assign((size_t)W * H, 0);
  DeviceConfig cfg; cfg.width = W; cfg.height = H; cfg.colorFormat = RGB565; cfg.depthFormat = DEPTH_16; cfg.bandRows = bandRows; cfg.buffers = 1;
  std::vector<uint8_t> mem(Device::memoryBytes(cfg));
  static Device gpu;
  if (!gpu.begin(cfg, mem.data(), mem.size())) { printf("begin failed\n"); return 1; }
  static Pipeline<RGB565, DEPTH_16, shader::Standard<TEX_RGB565, SHADE_LIGHT_RGB | SHADE_FOG>, OPT_PERSPECTIVE> pipe;
  Material mk{&knot_texture, 255, 255, 255, 0}, mf{&floorgrid_texture, 255, 255, 255, 0}, mc{&crate_texture, 255, 255, 255, 0};
  Lighting L; L.ambient[0] = L.ambient[1] = L.ambient[2] = 0.18f;
  L.directionalCount = 1; L.directional[0] = DirectionalLight{normalize(vec3(-0.4f, -1.0f, -0.5f)), 0.7f, 0.7f, 0.65f};
  L.pointCount = 2;
  L.point[0] = PointLight{vec3(2.2f * cosf(t), 1.2f, 2.2f * sinf(t)), 2.5f, 0.6f, 0.4f};
  L.point[1] = PointLight{vec3(-2.0f, 0.6f, 1.5f), 0.4f, 0.8f, 2.5f};
  Fog fog;
  Camera cam; cam.lookAt(vec3(0, 2.0f, 5.5f), vec3(0, 0.6f, 0)); cam.nearZ = 0.1f;
  static CommandBuffer<16> cmd;
  cmd.reset();
  cmd.clearGradient(20, 30, 60, 120, 140, 170);
  cmd.setCamera(cam); cmd.setLighting(L); cmd.setFog(&fog);
  cmd.bindPipeline(pipe);
  cmd.draw(floorgrid_mesh, mf, Mat34::translation(0, -0.6f, 0));
  cmd.draw(knot_mesh, mk, Mat34::translation(0, 0.7f, 0) * Mat34::rotationY(t * 0.7f) * Mat34::rotationX(0.4f));
  cmd.draw(crate_mesh, mc, Mat34::translation(2.4f, -0.1f, -0.6f) * Mat34::rotationY(t) * Mat34::scaling(0.5f));
  gpu.submit(cmd, present, nullptr);
  const FrameStats& s = gpu.stats();
  printf("frame %u us prep %u render %u | meshlets %u culled %u | verts %u tris %u drawn %u clipped %u pixels %u\n", s.frameUs, s.prepUs, s.renderUs[0],
         s.meshlets, s.meshletsCulled, s.vertices, s.triangles, s.trianglesDrawn, s.trianglesClipped, s.pixels);
  FILE* f = fopen(out, "wb");
  fprintf(f, "P6\n%d %d\n255\n", W, H);
  for (size_t i = 0; i < fb.size(); i++) { uint16_t c = fb[i]; uint8_t p[3] = {(uint8_t)((c >> 8) & 0xF8), (uint8_t)((c >> 3) & 0xFC), (uint8_t)((c << 3) & 0xF8)}; fwrite(p, 1, 3, f); }
  fclose(f);
  return 0;
}
