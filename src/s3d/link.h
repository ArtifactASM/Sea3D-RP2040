// Sea3D-RP2040 - frame link: sends bands over any byte stream (USB serial, TCP client...) and receives input.
//
// Device -> host packet (little endian):
//   'S' '3' | type u8 | fmt u8 (low nibble ColorFormat, high nibble compression) | frame u16 | y0 u16 | rows u16
//   | width u16 | height u16 | flags u16 (bit0 = last band of the frame) | length u32 | payload
//   type 1 = band pixels (length 0xFFFFFFFF for RLE: decode until rows*width pixels), type 2 = UTF-8 text (JSON stats)
//   RLE (PackBits on pixels): c < 128 -> c+1 literal pixels follow; c >= 128 -> next pixel repeated c-125 times.
// Host -> device:
//   'I' keys u32 | mouseDx i16 | mouseDy i16 | wheel i8 | buttons u8 | pad u8  (12 bytes, held state + motion)
//   'K' c                                                                    (key press event, ASCII)
// SPDX-License-Identifier: MIT
#pragma once
#include "types.h"

#ifdef ARDUINO
#include <Arduino.h>

namespace s3d {

enum Compression : uint8_t { COMPRESS_NONE = 0, COMPRESS_RLE = 1 };

// Bits of Input::keys (as sent by tools/s3d_viewer.py)
enum : uint32_t {
  KEY_W = 1u << 0, KEY_A = 1u << 1, KEY_S = 1u << 2, KEY_D = 1u << 3, KEY_Q = 1u << 4, KEY_E = 1u << 5,
  KEY_UP = 1u << 6, KEY_DOWN = 1u << 7, KEY_LEFT = 1u << 8, KEY_RIGHT = 1u << 9,
  KEY_SHIFT = 1u << 10, KEY_SPACE = 1u << 11, KEY_CTRL = 1u << 12,
};

struct Input {
  uint32_t keys = 0;
  int32_t mouseDx = 0, mouseDy = 0, wheel = 0;   // accumulated since the last takeMotion()
  uint8_t buttons = 0;
};

class StreamLink {
 public:
  explicit StreamLink(Stream& s) : s_(&s) {}
  void setStream(Stream& s) { s_ = &s; rxn_ = 0; failed_ = false; stageN_ = 0; }   // e.g. a new TCP client
  void setCompression(Compression c) { comp_ = c; }
  void setConnectedCheck(bool (*fn)()) { connected_ = fn; }   // e.g. [] { return (bool)Serial; }
  bool connected() const { return !connected_ || connected_(); }

  void present(const Band& b);                       // send one band
  static void presentCallback(const Band& b, void* self) { ((StreamLink*)self)->present(b); }
  void sendText(const char* text);                   // type 2 packet
  void sendStats(const FrameStats& st, const char* extraJson = nullptr);

  // Read incoming bytes. Returns the next key press (ASCII) or 0.
  int poll();
  Input& input() { return in_; }
  void takeMotion(int32_t& dx, int32_t& dy, int32_t& wheel) { dx = in_.mouseDx; dy = in_.mouseDy; wheel = in_.wheel; in_.mouseDx = in_.mouseDy = in_.wheel = 0; }

  uint32_t bytesSent() const { return bytes_; }
  bool failed() const { return failed_; }   // a write timed out (client gone)

 private:
  void header(uint8_t type, uint8_t fmt, uint16_t frame, uint16_t y0, uint16_t rows, uint16_t w, uint16_t h, uint16_t flags, uint32_t len);
  void put(const void* p, size_t n);
  void flush();
  bool writeAll(const uint8_t* p, size_t n);
  Stream* s_;
  Compression comp_ = COMPRESS_RLE;
  bool (*connected_)() = nullptr;
  Input in_;
  uint8_t rx_[16];
  uint8_t rxn_ = 0;
  uint8_t stage_[512];
  uint16_t stageN_ = 0;
  uint32_t bytes_ = 0;
  bool failed_ = false;
  uint32_t failMs_ = 0;
};

}  // namespace s3d
#endif
