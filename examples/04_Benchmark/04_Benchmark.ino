// Sea3D-RP2040 - Benchmark: cost per pixel, per triangle and per vertex for several pipelines.
// Open the Serial Monitor (115200) and send any character to run it again. Single core, no present.
// SPDX-License-Identifier: MIT
#include <Sea3D.h>
#include "knot.h"

using namespace s3d;

static const uint16_t W = 320, H = 240, BAND = 40;
alignas(4) static uint8_t gpuMemory[W * BAND * 2 * 2];
static Device gpu;
static CommandBuffer<16> cmd;

// full-screen quad (built in RAM)
static Vertex quadV[4];
static const uint8_t quadI[6] = {0, 1, 2, 0, 2, 3};
static Meshlet quadM[1];
static Mesh quad;
static uint16_t checker[64 * 64];
static Texture checkerTex = {checker, 64, 64, 6, 6, TEX_RGB565, 0};

typedef shader::Standard<TEX_NONE, 0> Flat;
typedef shader::Standard<TEX_RGB565, 0> Tex;
typedef shader::Standard<TEX_RGB565, SHADE_LIGHT> TexLit;
typedef shader::Standard<TEX_RGB565, SHADE_LIGHT_RGB> TexLitRgb;
typedef shader::Standard<TEX_RGB565, SHADE_LIGHT_RGB | SHADE_FOG> TexLitRgbFog;
static Pipeline<RGB565, DEPTH_16, Flat> pFlat;
static Pipeline<RGB565, DEPTH_NONE, Flat> pFlatNoZ;
static Pipeline<RGB565, DEPTH_16, Tex> pTex;
static Pipeline<RGB565, DEPTH_16, TexLit> pTexLit;
static Pipeline<RGB565, DEPTH_16, TexLitRgb> pTexLitRgb;
static Pipeline<RGB565, DEPTH_16, TexLitRgbFog> pFull;
static Pipeline<RGB565, DEPTH_16, TexLitRgbFog, OPT_PERSPECTIVE> pFullPersp;

static void buildQuad() {
  const int16_t P[4][2] = {{-32767, -32767}, {32767, -32767}, {32767, 32767}, {-32767, 32767}};
  for (int i = 0; i < 4; i++) {
    quadV[i] = Vertex{P[i][0], P[i][1], 0, (int16_t)(P[i][0] > 0 ? 4 * 4096 : 0), (int16_t)(P[i][1] > 0 ? 0 : 3 * 4096), 0, 0, 127, 0};
  }
  quadM[0] = Meshlet{0, 0, {0, 0, 0}, 46341, {0, 0, 0, 0}, 4, 2, {0, 0}};
  quad = Mesh{quadV, quadI, quadM, 4, 2, 1, 0, 1.0f / 32767.0f, {0, 0, 0}, 1.4143f};
  for (int y = 0; y < 64; y++)
    for (int x = 0; x < 64; x++) checker[y * 64 + x] = ((x >> 3) ^ (y >> 3)) & 1 ? 0xFFFF : 0x39E7;
}

static Material mat = {&checkerTex, 255, 200, 120, 0};
static Material matKnot = {&knot_texture, 255, 255, 255, 0};
static Lighting lighting;
static Fog fog;

static float run(PipelineState& p, const Mesh& m, const Material& mt, const Mat34& model, int frames, bool lights, FrameStats* out) {
  Camera cam;
  cam.lookAt(vec3(0, 0, 3.0f), vec3(0, 0, 0));
  uint32_t total = 0;
  for (int f = 0; f < frames; f++) {
    cmd.reset();
    cmd.clear(0, 0, 0);
    cmd.setCamera(cam);
    if (lights) cmd.setLighting(lighting);
    cmd.setFog(&fog);
    cmd.bindPipeline(p);
    cmd.draw(m, mt, model);
    gpu.submit(cmd);
    total += gpu.stats().renderUs[0];
  }
  if (out) *out = gpu.stats();
  return total / (float)frames;
}

static void report(const char* name, PipelineState& p, const Mesh& m, const Material& mt, const Mat34& model, bool lights) {
  FrameStats st;
  float us = run(p, m, mt, model, 8, lights, &st);
  float cyc = us * (rp2040.f_cpu() / 1e6f);
  float vcyc = st.vertexUs * (rp2040.f_cpu() / 1e6f);
  Serial.printf("%-28s %7.2f ms (vtx %5.2f)  px %6lu  tris %5lu/%5lu  verts %5lu -> %6.1f cyc/px %6.0f cyc/vert %7.0f cyc/tri(excl vtx)\n",
                name, us / 1000.0f, st.vertexUs / 1000.0f, (unsigned long)st.pixels, (unsigned long)st.trianglesDrawn, (unsigned long)st.triangles,
                (unsigned long)st.vertices, st.pixels ? cyc / st.pixels : 0.0f, st.vertices ? vcyc / st.vertices : 0.0f,
                st.trianglesDrawn ? (cyc - vcyc) / st.trianglesDrawn : 0.0f);

}

static void bench() {
  Serial.printf("\nSea3D-RP2040 %s benchmark @ %lu MHz, %dx%d RGB565, bands of %d rows, core 0 only\n", SEA3D_VERSION,
                (unsigned long)(rp2040.f_cpu() / 1000000), W, H, BAND);
  Mat34 big = Mat34::scaling(2.5f);   // covers the whole screen
  Serial.println("-- full screen quad (2 triangles): per pixel cost");
  report("clear only (empty draw)", pFlat, quad, mat, Mat34::translation(0, 0, 50), false);
  report("flat colour, no depth", pFlatNoZ, quad, mat, big, false);
  report("flat colour, depth16", pFlat, quad, mat, big, false);
  report("texture", pTex, quad, mat, big, false);
  report("texture x light", pTexLit, quad, mat, big, true);
  report("texture x rgb light", pTexLitRgb, quad, mat, big, true);
  report("texture x rgb light + fog", pFull, quad, mat, big, true);
  report("same + perspective (flat-on)", pFullPersp, quad, mat, big, true);
  report("same + perspective (tilted)", pFullPersp, quad, mat, Mat34::rotationX(-1.2f) * Mat34::scaling(6.0f), true);
  Serial.println("-- torus knot (3840 triangles): per triangle cost");
  Mat34 km = Mat34::rotationX(0.5f) * Mat34::scaling(1.0f);
  report("knot texture", pTex, knot_mesh, matKnot, km, false);
  report("knot texture x rgb light", pTexLitRgb, knot_mesh, matKnot, km, true);
  report("knot full + perspective", pFullPersp, knot_mesh, matKnot, km, true);
  Mat34 far = Mat34::translation(0, 0, -20) * km;
  report("knot far away (tiny tris)", pTexLitRgb, knot_mesh, matKnot, far, true);
  // same with the mesh and the texture copied to SRAM: shows the cost of XIP flash reads
  static Vertex* rv = nullptr; static uint8_t* ri = nullptr; static Meshlet* rm = nullptr; static uint16_t* rt = nullptr;
  static Mesh ramKnot; static Texture ramTex; static Material ramMat;
  if (!rv) {
    rv = (Vertex*)malloc(sizeof(knot_vertices)); ri = (uint8_t*)malloc(sizeof(knot_indices)); rm = (Meshlet*)malloc(sizeof(knot_meshlets));
    rt = (uint16_t*)malloc(sizeof(knot_texels));
    if (!rv || !ri || !rm || !rt) { Serial.println("malloc failed"); return; }
    memcpy(rv, knot_vertices, sizeof(knot_vertices)); memcpy(ri, knot_indices, sizeof(knot_indices));
    memcpy(rm, knot_meshlets, sizeof(knot_meshlets)); memcpy(rt, knot_texels, sizeof(knot_texels));
    ramKnot = knot_mesh; ramKnot.vertices = rv; ramKnot.indices = ri; ramKnot.meshlets = rm;
    ramTex = knot_texture; ramTex.data = rt; ramMat = matKnot; ramMat.texture = &ramTex;
  }
  report("RAM knot texture", pTex, ramKnot, ramMat, km, false);
  report("RAM knot texture x rgb light", pTexLitRgb, ramKnot, ramMat, km, true);
  report("RAM knot far away", pTexLitRgb, ramKnot, ramMat, far, true);
  Serial.println("done");
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  buildQuad();
  DeviceConfig cfg;
  cfg.width = W; cfg.height = H; cfg.colorFormat = RGB565; cfg.depthFormat = DEPTH_16; cfg.bandRows = BAND; cfg.buffers = 1;
  gpu.begin(cfg, gpuMemory, sizeof(gpuMemory));
  lighting.ambient[0] = lighting.ambient[1] = lighting.ambient[2] = 0.2f;
  lighting.directionalCount = 1;
  lighting.directional[0] = DirectionalLight{normalize(vec3(-0.3f, -0.5f, -1.0f)), 0.8f, 0.8f, 0.8f};
  lighting.pointCount = 2;
  lighting.point[0] = PointLight{vec3(1, 1, 1.5f), 2, 1, 0.5f};
  lighting.point[1] = PointLight{vec3(-1, -0.5f, 1.5f), 0.5f, 1, 2};
  fog.start = 1; fog.end = 30;
  delay(500);
  bench();
}

void loop() {
  if (Serial.available()) { while (Serial.available()) Serial.read(); bench(); }
}
