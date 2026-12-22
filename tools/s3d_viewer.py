#!/usr/bin/env python3
"""s3d_viewer - display the frames a Sea3D-RP2040 sketch sends over USB serial, and send keyboard/mouse back.

    python3 s3d_viewer.py                                # window (pygame), finds the board by itself
    python3 s3d_viewer.py --port /dev/ttyACM0            # or a given port (COM3 on Windows)
    python3 s3d_viewer.py --headless --frames 60 --save last.png --send "4p"   # no window: stats + screenshot

Controls (forwarded to the sketch): WASD/QE move, arrows or left-drag look, wheel = speed, Shift = fast,
any other key is sent as a key press (the example sketches print their key list at start).
F12 saves a screenshot, Esc quits. If the board resets or is re-uploaded, the viewer waits and reconnects.

Requires: pyserial, numpy, pygame (window mode only).
SPDX-License-Identifier: MIT
"""
import argparse
import json
import os
import struct
import sys
import threading
import time

import numpy as np
import serial

KEYS = ["w", "a", "s", "d", "q", "e", "up", "down", "left", "right", "shift", "space", "ctrl"]


def decode_pixels(fmt, raw, n):
    if fmt == 0:   # RGB565
        c = np.frombuffer(raw, dtype="<u2", count=n).astype(np.uint32)
        r = (c >> 8) & 0xF8; g = (c >> 3) & 0xFC; b = (c << 3) & 0xF8
    else:
        c = np.frombuffer(raw, dtype=np.uint8, count=n).astype(np.uint32)
        if fmt == 1:   # RGB332
            r = c & 0xE0; g = (c << 3) & 0xE0; b = (c << 6) & 0xC0
        elif fmt == 2:   # RGB222
            r = ((c >> 4) & 3) * 85; g = ((c >> 2) & 3) * 85; b = (c & 3) * 85
        else:
            r = g = b = c
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def rle_decode(buf, pos, n, unit):
    """Decode n pixels of PackBits starting at buf[pos]. Returns (bytes, new_pos) or None if incomplete."""
    out = bytearray()
    need = n * unit
    L = len(buf)
    while len(out) < need:
        if pos >= L:
            return None
        c = buf[pos]
        pos += 1
        if c < 128:
            k = (c + 1) * unit
            if pos + k > L:
                return None
            out += buf[pos:pos + k]
            pos += k
        else:
            if pos + unit > L:
                return None
            out += buf[pos:pos + unit] * (c - 125)
            pos += unit
    return bytes(out[:need]), pos


def find_port(requested):
    """The requested port, or the first USB serial port found ('auto')."""
    import glob
    if requested != "auto":
        return requested if os.path.exists(requested) or not requested.startswith("/dev/") else None
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            if p.vid in (0x2E8A, 0x2341):   # Raspberry Pi, Arduino
                return p.device
    except Exception:
        pass
    c = sorted(glob.glob("/dev/ttyACM*")) + sorted(glob.glob("/dev/ttyUSB*"))
    return c[0] if c else None


class Receiver(threading.Thread):
    def __init__(self, port, baud=115200):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.ser = None
        self.status = "searching for the board..."
        self.buf = bytearray()
        self.frame = None          # composed RGB frame (H, W, 3)
        self.ready = None          # last complete frame
        self.ready_id = 0
        self.stats = {}
        self.text_log = []
        self.bytes = 0
        self.frames = 0
        self.lock = threading.Lock()
        self.running = True
        self.errors = 0
        self.connect()

    def connect(self):
        dev = find_port(self.port)
        if dev is None:
            return False
        try:
            self.ser = serial.Serial(dev, self.baud, timeout=0.05)
        except (serial.SerialException, OSError):
            self.ser = None
            return False
        self.buf.clear()
        self.status = "connected to " + dev
        return True

    def drop(self, why):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.status = "board disconnected (%s), waiting for it..." % why

    def run(self):
        while self.running:
            if self.ser is None:   # board reset, re-uploaded or unplugged: wait until it comes back
                if not self.connect():
                    time.sleep(0.5)
                continue
            try:
                d = self.ser.read(self.ser.in_waiting or 1)
            except (serial.SerialException, OSError) as e:
                self.drop(type(e).__name__)
                continue
            if d:
                self.bytes += len(d)
                self.buf += d
                self.parse()

    def parse(self):
        b = self.buf
        while True:
            i = b.find(b"S3")
            if i < 0:
                del b[:max(0, len(b) - 1)]
                return
            if i > 0:
                del b[:i]
            if len(b) < 20:
                return
            typ, fmt = b[2], b[3]
            frame, y0, rows, w, h, flags = struct.unpack_from("<6H", b, 4)
            length = struct.unpack_from("<I", b, 16)[0]
            if typ not in (1, 2) or (typ == 1 and (w == 0 or w > 1024 or h > 1024 or y0 + rows > h)):
                self.errors += 1
                del b[:2]
                continue
            if typ == 2:
                if len(b) < 20 + length:
                    return
                txt = bytes(b[20:20 + length]).decode("utf-8", "replace")
                del b[:20 + length]
                try:
                    self.stats = json.loads(txt)
                except ValueError:
                    self.text_log.append(txt)
                continue
            cf, comp = fmt & 15, fmt >> 4
            unit = 2 if cf == 0 else 1
            n = w * rows
            if comp == 1:
                r = rle_decode(b, 20, n, unit)
                if r is None:
                    return
                raw, end = r
            else:
                if len(b) < 20 + length:
                    return
                raw, end = bytes(b[20:20 + length]), 20 + length
            del b[:end]
            px = decode_pixels(cf, raw, n).reshape(rows, w, 3)
            with self.lock:
                if self.frame is None or self.frame.shape[:2] != (h, w):
                    self.frame = np.zeros((h, w, 3), np.uint8)
                self.frame[y0:y0 + rows] = px
                if flags & 1:
                    self.ready = self.frame.copy()
                    self.ready_id += 1
                    self.frames += 1

    def write(self, data):
        if self.ser is None:
            return
        try:
            self.ser.write(data)
        except (serial.SerialException, OSError) as e:
            self.drop(type(e).__name__)

    def send_input(self, keys, dx, dy, wheel, buttons):
        self.write(b"I" + struct.pack("<IhhbBB", keys, max(-32768, min(32767, dx)), max(-32768, min(32767, dy)),
                                      max(-128, min(127, wheel)), buttons, 0))

    def send_key(self, ch):
        self.write(b"K" + ch.encode()[:1])


def hud_lines(st, fps, kbs, rx):
    if rx.ser is None:
        return [rx.status]
    if not st:
        return [rx.status + ", waiting for stats..."]
    ms = lambda k: st.get(k, 0) / 1000.0
    L = ["device %.1f ms/frame (%.1f fps)  prep %.1f  core0 %.1f  core1 %.1f  present %.1f" %
         (ms("frameUs"), 1e6 / max(1, st.get("frameUs", 1)), ms("prepUs"), ms("r0"), ms("r1"), ms("presentUs")),
         "tris %d drawn %d clipped %d  verts %d lit %d (%.1f ms)  meshlets %d culled %d  px %d  bands %d" %
         (st.get("tris", 0), st.get("drawn", 0), st.get("clipped", 0), st.get("verts", 0), st.get("lit", 0), ms("vertexUs"), st.get("meshlets", 0),
          st.get("mlCulled", 0), st.get("pixels", 0), st.get("bands", 0)),
         "host %.1f fps  %.0f KB/s  decode errors %d" % (fps, kbs, rx.errors)]
    extra = {k: v for k, v in st.items() if k not in ("frame", "frameUs", "prepUs", "r0", "r1", "presentUs", "bands", "meshlets",
                                                      "mlCulled", "verts", "lit", "vertexUs", "tris", "drawn", "clipped", "pixels")}
    if extra:
        L.append("  ".join("%s=%s" % kv for kv in extra.items()))
    return L


def headless(rx, a):
    t0 = time.time()
    for ch in a.send:
        rx.send_key(ch)
        time.sleep(0.05)
    start_frames, start_bytes, t1 = rx.frames, rx.bytes, time.time()
    acc = []
    last_frame_stats = None
    # stop after N frames, or N stats packets when the sketch does not present (render-only timing)
    while rx.frames - start_frames < a.frames and len(acc) < a.frames and time.time() - t0 < a.timeout:
        time.sleep(0.002)
        if rx.stats and rx.stats is not last_frame_stats:
            last_frame_stats = rx.stats
            acc.append(rx.stats)
    dt = time.time() - t1
    n = rx.frames - start_frames
    print("frames %d in %.2f s -> %.2f fps over the link, %.0f KB/s, decode errors %d" %
          (n, dt, n / max(dt, 1e-6), (rx.bytes - start_bytes) / 1024.0 / max(dt, 1e-6), rx.errors))
    if acc:
        keys = sorted(set(k for s in acc for k in s if isinstance(s.get(k), (int, float))))
        avg = {k: sum(s.get(k, 0) for s in acc) / len(acc) for k in keys}
        print("device averages over %d stats packets:" % len(acc))
        print("  " + "\n  ".join(hud_lines({k: int(v) for k, v in avg.items()}, n / max(dt, 1e-6), 0, rx)[:2]))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(avg, f, indent=1)
    for t in rx.text_log[-5:]:
        print("text:", t)
    if a.save and rx.ready is not None:
        from PIL import Image
        img = Image.fromarray(rx.ready)
        if a.scale > 1:
            img = img.resize((img.width * a.scale, img.height * a.scale), Image.NEAREST)
        img.save(a.save)
        print("saved", a.save)


def window(rx, a):
    import pygame
    pygame.init()
    pygame.display.set_caption("Sea3D-RP2040 viewer")
    W, H = 320 * a.scale, 240 * a.scale
    screen = pygame.display.set_mode((W, H + 64), pygame.RESIZABLE)
    font = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()
    keymap = {pygame.K_w: 0, pygame.K_a: 1, pygame.K_s: 2, pygame.K_d: 3, pygame.K_q: 4, pygame.K_e: 5, pygame.K_UP: 6,
              pygame.K_DOWN: 7, pygame.K_LEFT: 8, pygame.K_RIGHT: 9, pygame.K_LSHIFT: 10, pygame.K_RSHIFT: 10,
              pygame.K_SPACE: 11, pygame.K_LCTRL: 12, pygame.K_RCTRL: 12}
    last_id, fps, kbs, t_fps, f_cnt, b_cnt = 0, 0.0, 0.0, time.time(), 0, 0
    surf = None
    dx = dy = wheel = 0
    dragging = False
    last_send = 0
    shot = 0
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                rx.running = False
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_F12 and rx.ready is not None:
                    from PIL import Image
                    shot += 1
                    Image.fromarray(rx.ready).save("s3d_shot_%03d.png" % shot)
                elif ev.key not in keymap and ev.unicode and ev.unicode.isprintable():
                    rx.send_key(ev.unicode)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                dx += ev.rel[0]; dy += ev.rel[1]
            elif ev.type == pygame.MOUSEWHEEL:
                wheel += ev.y
            elif ev.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode((ev.w, ev.h), pygame.RESIZABLE)
        now = time.time()
        if now - last_send > 1 / 60:
            pressed = pygame.key.get_pressed()
            bits = 0
            for k, bit in keymap.items():
                if pressed[k]:
                    bits |= 1 << bit
            rx.send_input(bits, dx, dy, wheel, 1 if dragging else 0)
            dx = dy = wheel = 0
            last_send = now
        if rx.ready_id != last_id:
            last_id = rx.ready_id
            f_cnt += 1
            img = rx.ready
            surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        if now - t_fps >= 1.0:
            fps = f_cnt / (now - t_fps); kbs = (rx.bytes - b_cnt) / 1024.0 / (now - t_fps)
            f_cnt, b_cnt, t_fps = 0, rx.bytes, now
        screen.fill((16, 16, 20))
        sw, sh = screen.get_size()
        if surf is not None:
            iw, ih = surf.get_size()
            k = max(1, min((sw) // iw, (sh - 64) // ih))
            scaled = pygame.transform.scale(surf, (iw * k, ih * k))
            screen.blit(scaled, ((sw - iw * k) // 2, 0))
        for i, line in enumerate(hud_lines(rx.stats, fps, kbs, rx)):
            screen.blit(font.render(line, True, (220, 220, 220)), (6, sh - 62 + i * 15))
        pygame.display.flip()
        clock.tick(120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto", help="serial port, or 'auto' (first RP2040 / Arduino board found)")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--save", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--send", default="", help="key presses sent at start (headless)")
    a = ap.parse_args()
    rx = Receiver(a.port)
    rx.start()
    try:
        if a.headless:
            headless(rx, a)
        else:
            window(rx, a)
    finally:
        rx.running = False
        time.sleep(0.1)


if __name__ == "__main__":
    main()
