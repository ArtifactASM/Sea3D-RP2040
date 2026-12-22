// Sea3D-RP2040 - frame link implementation.
// SPDX-License-Identifier: MIT
#ifdef ARDUINO
#include "link.h"
#include <stdio.h>

namespace s3d {

void StreamLink::put(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  while (n) {
    size_t k = sizeof(stage_) - stageN_;
    if (k > n) k = n;
    memcpy(stage_ + stageN_, b, k);
    stageN_ += k; b += k; n -= k;
    if (stageN_ == sizeof(stage_)) flush();
  }
}
// Some streams (TCP clients) accept fewer bytes than asked: retry until everything is out or 1 s passes.
bool StreamLink::writeAll(const uint8_t* p, size_t n) {
  if (failed_) {
    if (millis() - failMs_ < 1000) return false;   // retry once per second
    failed_ = false;
  }
  uint32_t t0 = millis();
  while (n) {
    size_t k = s_->write(p, n);
    if (k == 0) {
      if (millis() - t0 > 1000) { failed_ = true; failMs_ = millis(); return false; }
      yield();
      continue;
    }
    p += k; n -= k; bytes_ += k;
  }
  return true;
}
void StreamLink::flush() {
  if (stageN_) { writeAll(stage_, stageN_); stageN_ = 0; }
}

void StreamLink::header(uint8_t type, uint8_t fmt, uint16_t frame, uint16_t y0, uint16_t rows, uint16_t w, uint16_t h, uint16_t flags, uint32_t len) {
  uint8_t hd[20] = {'S', '3', type, fmt};
  uint16_t v[6] = {frame, y0, rows, w, h, flags};
  for (int i = 0; i < 6; i++) { hd[4 + 2 * i] = v[i] & 255; hd[5 + 2 * i] = v[i] >> 8; }
  hd[16] = len & 255; hd[17] = (len >> 8) & 255; hd[18] = (len >> 16) & 255; hd[19] = len >> 24;
  put(hd, 20);
}

template <typename T>
static void rle(StreamLink& L, const T* p, int n, void (StreamLink::*put)(const void*, size_t)) {
  int i = 0;
  while (i < n) {
    int run = 1;
    while (i + run < n && run < 130 && p[i + run] == p[i]) run++;
    if (run >= 3) {
      uint8_t c = (uint8_t)(run + 125);
      (L.*put)(&c, 1);
      (L.*put)(&p[i], sizeof(T));
      i += run;
      continue;
    }
    int lit = 0;   // literal block until a run of 3 starts
    while (i + lit < n && lit < 128) {
      if (i + lit + 2 < n && p[i + lit] == p[i + lit + 1] && p[i + lit] == p[i + lit + 2]) break;
      lit++;
    }
    uint8_t c = (uint8_t)(lit - 1);
    (L.*put)(&c, 1);
    (L.*put)(&p[i], lit * sizeof(T));
    i += lit;
  }
}

void StreamLink::present(const Band& b) {
  if (!connected()) return;
  int n = b.width * b.rows;
  uint16_t flags = b.last ? 1 : 0;
  if (comp_ == COMPRESS_RLE) {
    header(1, b.format | (COMPRESS_RLE << 4), (uint16_t)b.frame, b.y0, b.rows, b.width, b.height, flags, 0xFFFFFFFFu);
    if (b.format == RGB565) rle<uint16_t>(*this, (const uint16_t*)b.color, n, &StreamLink::put);
    else rle<uint8_t>(*this, (const uint8_t*)b.color, n, &StreamLink::put);
    flush();
  } else {
    uint32_t len = (uint32_t)n * colorBytes(b.format);
    header(1, b.format, (uint16_t)b.frame, b.y0, b.rows, b.width, b.height, flags, len);
    flush();
    writeAll((const uint8_t*)b.color, len);
  }
}

void StreamLink::sendText(const char* text) {
  if (!connected()) return;
  uint32_t len = strlen(text);
  header(2, 0, 0, 0, 0, 0, 0, 0, len);
  put(text, len);
  flush();
}

void StreamLink::sendStats(const FrameStats& st, const char* extra) {
  char buf[400];
  snprintf(buf, sizeof(buf),
           "{\"frame\":%lu,\"frameUs\":%lu,\"prepUs\":%lu,\"r0\":%lu,\"r1\":%lu,\"presentUs\":%lu,\"bands\":%lu,"
           "\"meshlets\":%lu,\"mlCulled\":%lu,\"verts\":%lu,\"lit\":%lu,\"vertexUs\":%lu,\"tris\":%lu,\"drawn\":%lu,\"clipped\":%lu,\"pixels\":%lu,\"errors\":%lu%s%s}",
           (unsigned long)st.frame, (unsigned long)st.frameUs, (unsigned long)st.prepUs, (unsigned long)st.renderUs[0],
           (unsigned long)st.renderUs[1], (unsigned long)st.presentUs, (unsigned long)st.bands, (unsigned long)st.meshlets,
           (unsigned long)st.meshletsCulled, (unsigned long)st.vertices, (unsigned long)st.vertexAttribs, (unsigned long)st.vertexUs, (unsigned long)st.triangles, (unsigned long)st.trianglesDrawn,
           (unsigned long)st.trianglesClipped, (unsigned long)st.pixels, (unsigned long)st.errors, extra ? "," : "", extra ? extra : "");
  sendText(buf);
}

int StreamLink::poll() {
  while (s_->available()) {
    int c = s_->read();
    if (c < 0) break;
    if (rxn_ == 0) {
      if (c == 'I' || c == 'K') rx_[rxn_++] = (uint8_t)c;
      continue;
    }
    rx_[rxn_++] = (uint8_t)c;
    if (rx_[0] == 'K' && rxn_ == 2) { rxn_ = 0; return rx_[1]; }
    if (rx_[0] == 'I' && rxn_ == 12) {
      rxn_ = 0;
      in_.keys = rx_[1] | (rx_[2] << 8) | (rx_[3] << 16) | ((uint32_t)rx_[4] << 24);
      in_.mouseDx += (int16_t)(rx_[5] | (rx_[6] << 8));
      in_.mouseDy += (int16_t)(rx_[7] | (rx_[8] << 8));
      in_.wheel += (int8_t)rx_[9];
      in_.buttons = rx_[10];
    }
  }
  return 0;
}

}  // namespace s3d
#endif
