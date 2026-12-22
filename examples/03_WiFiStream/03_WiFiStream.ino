// Sea3D-RP2040 - Wi-Fi stream: the board serves a minimal web page that shows the rendered frames.
// Same packets as the USB link, carried by an HTTP response; input comes back through small HTTP requests.
// Board: Arduino Nano RP2040 Connect (WiFiNINA). Put your network in arduino_secrets.h, open the Serial
// Monitor to read the IP address, then browse to http://<ip>/
// SPDX-License-Identifier: MIT
#include <WiFiNINA.h>
#include <Sea3D.h>
#include "arduino_secrets.h"
#include "page.h"
#include "knot.h"

using namespace s3d;

static const uint16_t W = 160, H = 120;
alignas(4) static uint8_t gpuMemory[W * H * 2 * 2];
static Device gpu;
static CommandBuffer<12> cmd;
static Pipeline<RGB565, DEPTH_16, shader::Standard<TEX_RGB565, SHADE_LIGHT_RGB>> pipeline;
static Material matKnot = {&knot_texture, 255, 255, 255, 0};
static Lighting lighting;

static WiFiServer server(80);
static WiFiClient viewer;          // the open /stream response
static StreamLink link(Serial);    // retargeted to the viewer socket
static float yaw = 0, pitch = 0.3f, dist = 4.0f;
static int nLights = 2;

static int queryInt(const String& q, const char* key, int def) {
  int i = q.indexOf(key);
  return i < 0 ? def : q.substring(i + strlen(key)).toInt();
}

static void handleHttp() {
  WiFiClient c = server.available();
  if (!c) return;
  String line = c.readStringUntil('\n');          // "GET /path HTTP/1.1"
  while (c.connected()) {                         // skip the headers
    String h = c.readStringUntil('\n');
    if (h.length() <= 1) break;
  }
  int a = line.indexOf(' '), b = line.indexOf(' ', a + 1);
  String path = (a > 0 && b > a) ? line.substring(a + 1, b) : String("/");
  if (path == "/stream") {
    c.print("HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
    if (viewer) viewer.stop();
    viewer = c;
    link.setStream(viewer);
    return;
  }
  if (path.startsWith("/in?")) {
    Input& in = link.input();
    in.keys = queryInt(path, "k=", 0);
    in.mouseDx += queryInt(path, "x=", 0);
    in.mouseDy += queryInt(path, "y=", 0);
    c.print("HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
  } else if (path.startsWith("/key?c=")) {
    char k = path.charAt(7);
    if (k >= '0' && k <= '4') nLights = k - '0';
    c.print("HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
  } else {
    c.print("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n");
    const char* p = PAGE;
    size_t n = strlen(PAGE);
    while (n) { size_t k = c.write((const uint8_t*)p, n > 1024 ? 1024 : n); if (!k) break; p += k; n -= k; }
  }
  c.stop();
}

void setup() {
  Serial.begin(115200);
  DeviceConfig cfg;
  cfg.width = W; cfg.height = H; cfg.colorFormat = RGB565; cfg.depthFormat = DEPTH_16;
  gpu.begin(cfg, gpuMemory, sizeof(gpuMemory));
  lighting.ambient[0] = lighting.ambient[1] = lighting.ambient[2] = 0.2f;
  lighting.directionalCount = 1;
  lighting.directional[0] = DirectionalLight{normalize(vec3(-0.4f, -1.0f, -0.6f)), 0.6f, 0.6f, 0.6f};
  while (WiFi.begin(SECRET_SSID, SECRET_PASS) != WL_CONNECTED) {
    Serial.println("Wi-Fi: retrying...");
    delay(2000);
  }
  server.begin();
  Serial.print("Open http://");
  Serial.print(WiFi.localIP());
  Serial.println("/");
}

void loop() {
  handleHttp();
  if (!viewer || !viewer.connected()) { delay(2); return; }
  // orbit camera from the page input
  Input& in = link.input();
  int32_t mdx, mdy, wheel;
  link.takeMotion(mdx, mdy, wheel);
  yaw += mdx * 0.01f + ((in.keys & KEY_D) ? 0.05f : 0) - ((in.keys & KEY_A) ? 0.05f : 0);
  pitch += mdy * 0.01f;
  if (in.keys & KEY_W) dist -= 0.08f;
  if (in.keys & KEY_S) dist += 0.08f;
  if (dist < 1.5f) dist = 1.5f;
  float t = millis() * 0.001f;
  lighting.pointCount = nLights;
  for (int i = 0; i < nLights; i++) {
    float an = t * (0.8f + 0.3f * i) + i * 3.14f;
    lighting.point[i] = PointLight{vec3(2.2f * cosf(an), 0.8f, 2.2f * sinf(an)), i ? 0.5f : 2.2f, 1.0f, i ? 2.2f : 0.6f};
  }
  Camera cam;
  cam.lookAt(vec3(dist * sinf(yaw) * cosf(pitch), dist * sinf(pitch), dist * cosf(yaw) * cosf(pitch)), vec3(0, 0, 0));
  cmd.reset();
  cmd.clearGradient(16, 18, 30, 60, 70, 100);
  cmd.setCamera(cam);
  cmd.setLighting(lighting);
  cmd.bindPipeline(pipeline);
  cmd.draw(knot_mesh, matKnot, Mat34::rotationY(t * 0.4f) * Mat34::rotationX(0.5f));
  gpu.submit(cmd, StreamLink::presentCallback, &link);
  static uint8_t n = 0;
  if (++n % 8 == 0) {
    char extra[24];
    snprintf(extra, sizeof(extra), "\"mhz\":%lu", (unsigned long)(rp2040.f_cpu() / 1000000));
    link.sendStats(gpu.stats(), extra);
  }
  if (link.failed()) viewer.stop();   // the page went away
}
