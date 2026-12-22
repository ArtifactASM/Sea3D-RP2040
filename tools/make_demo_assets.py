#!/usr/bin/env python3
"""Generate the procedural (CC0) assets used by the examples: cube, torus knot, floor grid + textures.

    python3 make_demo_assets.py      # writes the headers next to each example

SPDX-License-Identifier: MIT
"""
import math
import os
import obj2s3d as conv

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")


def rgb565(r, g, b):
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


def tex_crate(n=64):
    d = []
    for y in range(n):
        for x in range(n):
            border = x < 4 or y < 4 or x >= n - 4 or y >= n - 4
            diag = abs(x - y) < 3 or abs(x - (n - 1 - y)) < 3
            grain = ((x * 7 + (y // 8) * 13) % 11) * 3
            if border or diag:
                c = (150 + grain, 105 + grain // 2, 55)
            else:
                c = (205 + grain // 2, 160 + grain // 2, 95)
            d.append(rgb565(*[min(255, v) for v in c]))
    return (n, n, d)


def tex_knot(n=128):
    d = []
    for y in range(n):
        for x in range(n):
            u, v = x / n, y / n
            stripe = int(u * 16) & 1
            ring = 0.5 + 0.5 * math.cos(v * 2 * math.pi * 3)
            r = int(60 + 180 * ring) if stripe else int(240 - 120 * ring)
            g = int(90 + 120 * (1 - ring))
            b = int(200 if stripe else 90 + 100 * ring)
            d.append(rgb565(min(255, r), min(255, g), min(255, b)))
    return (n, n, d)


def tex_floor(n=64):
    d = []
    for y in range(n):
        for x in range(n):
            chk = ((x // (n // 2)) + (y // (n // 2))) & 1
            line = (x % (n // 2)) < 1 or (y % (n // 2)) < 1
            c = (70, 75, 85) if chk else (150, 155, 165)
            if line:
                c = (40, 40, 48)
            d.append(rgb565(*c))
    return (n, n, d)


def cube():
    pos, uv, nrm, faces = [], [(0, 0), (1, 0), (1, 1), (0, 1)], [], []
    # each face: normal, u axis, v axis (CCW seen from outside)
    F = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
         ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
         ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    for n, u, v in F:
        nrm.append(n)
        ni = len(nrm) - 1
        base = len(pos)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append(tuple(n[i] + su * u[i] + sv * v[i] for i in range(3)))
        # uv: v flipped by build(), so give OBJ-style (0 at bottom)
        faces.append(((base, 0, ni), (base + 1, 1, ni), (base + 2, 2, ni)))
        faces.append(((base, 0, ni), (base + 2, 2, ni), (base + 3, 3, ni)))
    return pos, uv, nrm, faces


def torus_knot(p=2, q=3, segs=160, sides=12, R=1.0, r=0.28, tube=0.22):
    def curve(t):
        a = t * 2 * math.pi
        rr = R + r * 3 * math.cos(q * a) * 0.5
        return (rr * math.cos(p * a), rr * math.sin(p * a), r * 3 * math.sin(q * a) * 0.5)
    pos, uv, nrm, faces = [], [], [], []
    for i in range(segs + 1):
        t = i / segs
        c = curve(t)
        c2 = curve(t + 1e-3)
        T = conv.norm(conv.sub(c2, c))
        B = conv.norm(conv.cross(T, (0, 0, 1)))
        N = conv.cross(B, T)
        for j in range(sides + 1):
            s = j / sides * 2 * math.pi
            d = tuple(math.cos(s) * N[k] + math.sin(s) * B[k] for k in range(3))
            pos.append(tuple(c[k] + tube * d[k] for k in range(3)))
            nrm.append(d)
            uv.append((i / segs * 4, j / sides))
    W = sides + 1
    for i in range(segs):
        for j in range(sides):
            a, b, c, d = i * W + j, (i + 1) * W + j, (i + 1) * W + j + 1, i * W + j + 1
            faces.append(((a, a, a), (c, c, c), (b, b, b)))
            faces.append(((a, a, a), (d, d, d), (c, c, c)))
    return pos, uv, nrm, faces


def floor(n=12, size=24.0, rep=6):
    pos, uv, nrm, faces = [], [], [(0, 1, 0)], []
    for j in range(n + 1):
        for i in range(n + 1):
            x = -size / 2 + size * i / n
            z = -size / 2 + size * j / n
            pos.append((x, 0.0, z))
            uv.append((i / n * rep, j / n * rep))
    W = n + 1
    for j in range(n):
        for i in range(n):
            a, b, c, d = j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i
            # CCW seen from above (+Y): a -> d -> c
            faces.append(((a, a, 0), (d, d, 0), (c, c, 0)))
            faces.append(((a, a, 0), (c, c, 0), (b, b, 0)))
    return pos, uv, nrm, faces


def emit(folder, name, geo, tex):
    os.makedirs(folder, exist_ok=True)
    m = conv.build(*geo)
    out = os.path.join(folder, name + ".h")
    conv.write_header(out, name, m, tex, "rgb565", "make_demo_assets.py (procedural, CC0)")
    print(out, m["ntris"], "tris", len(m["meshlets"]), "meshlets")


if __name__ == "__main__":
    emit(os.path.join(EX, "01_HelloCube"), "cube", cube(), tex_crate())
    sc = os.path.join(EX, "02_Showcase")
    emit(sc, "knot", torus_knot(), tex_knot())
    emit(sc, "floorgrid", floor(), tex_floor())
    emit(sc, "crate", cube(), tex_crate())
    ws = os.path.join(EX, "03_WiFiStream")
    emit(ws, "knot", torus_knot(segs=120, sides=10), tex_knot(64))
