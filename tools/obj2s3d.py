#!/usr/bin/env python3
"""obj2s3d - convert a Wavefront OBJ (+ texture) into a Sea3D-RP2040 header.

The mesh is split into meshlets (clusters of <= 128 vertices / <= 255 triangles with 8-bit local indices),
each with a bounding sphere and a normal cone so the renderer can cull whole clusters. Positions are
quantised to int16 inside the bounding box, UVs to Q12, normals to int8. Everything lands in flash.

    python3 obj2s3d.py model.obj -o model.h --name model --texture tex.png --tex-size 256 --tex-format rgb565

SPDX-License-Identifier: MIT
"""
import argparse
import math
import os
import sys


# ---------------------------------------------------------------- OBJ loading
def load_obj(path):
    pos, uv, nrm, faces = [], [], [], []
    mtllib = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                pos.append(tuple(float(x) for x in t[1:4]))
            elif t[0] == "vt":
                uv.append((float(t[1]), float(t[2]) if len(t) > 2 else 0.0))
            elif t[0] == "vn":
                nrm.append(tuple(float(x) for x in t[1:4]))
            elif t[0] == "f":
                poly = []
                for c in t[1:]:
                    p = c.split("/")
                    def idx(s, n):
                        if s == "" or s is None:
                            return -1
                        i = int(s)
                        return i - 1 if i > 0 else n + i
                    pi = idx(p[0], len(pos))
                    ti = idx(p[1], len(uv)) if len(p) > 1 else -1
                    ni = idx(p[2], len(nrm)) if len(p) > 2 else -1
                    poly.append((pi, ti, ni))
                for i in range(1, len(poly) - 1):   # fan triangulation
                    faces.append((poly[0], poly[i], poly[i + 1]))
            elif t[0] == "mtllib":
                mtllib = line.split(None, 1)[1].strip()
    return pos, uv, nrm, faces, mtllib


def find_texture_in_mtl(objpath, mtllib):
    if not mtllib:
        return None
    p = os.path.join(os.path.dirname(objpath), mtllib)
    if not os.path.exists(p):
        return None
    with open(p, errors="replace") as f:
        for line in f:
            t = line.split(None, 1)
            if t and t[0] == "map_Kd" and len(t) > 1:
                tex = t[1].strip().split()[-1]
                cand = os.path.join(os.path.dirname(p), tex)
                return cand if os.path.exists(cand) else None
    return None


# ---------------------------------------------------------------- geometry helpers
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def norm(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 0 else (0.0, 0.0, 0.0)


def build_meshlets(tris, verts, vpos, max_verts, max_tris):
    """Greedy clusters that stay compact in space and in normal direction.

    Triangles are adjacent when they share a *position* (UV seams split vertices but not the surface).
    Candidates are scored by new vertices, distance to the cluster centre and normal deviation;
    a disconnected part is joined only if it is close, and new clusters are seeded in Morton order.
    """
    import numpy as np
    P = np.array([v[0] for v in verts], dtype=np.float64)
    T = np.array(tris, dtype=np.int64)
    C = P[T].mean(axis=1)
    Nf = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ln = np.linalg.norm(Nf, axis=1)
    Nf = Nf / np.where(ln > 0, ln, 1)[:, None]
    ext = float(np.max(P.max(axis=0) - P.min(axis=0))) or 1.0
    # Morton order of the triangle centroids: seeds sweep the model locally
    q = ((C - C.min(axis=0)) / ext * 1023).astype(np.int64).clip(0, 1023)
    def spread(x):
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        x = (x | (x << 2)) & 0x09249249
        return x
    order = np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2), kind="stable")
    p2t = {}
    for ti, t in enumerate(tris):
        for v in t:
            p2t.setdefault(vpos[v], []).append(ti)
    used = np.zeros(len(tris), dtype=bool)
    meshlets = []
    optr = 0
    while True:
        while optr < len(order) and used[order[optr]]:
            optr += 1
        if optr >= len(order):
            break
        local, mtris, frontier = {}, [], set()
        csum = np.zeros(3); nsum = np.zeros(3)
        def add(ti):
            used[ti] = True
            mtris.append(ti)
            frontier.discard(ti)
            nonlocal csum, nsum
            csum = csum + C[ti]; nsum = nsum + Nf[ti]
            for v in tris[ti]:
                if v not in local:
                    local[v] = len(local)
                for nt in p2t[vpos[v]]:
                    if not used[nt]:
                        frontier.add(nt)
        add(int(order[optr]))
        while len(mtris) < max_tris:
            cen = csum / len(mtris)
            rad = max(float(np.max(np.linalg.norm(C[mtris] - cen, axis=1))), ext * 0.01)
            nav = nsum / (np.linalg.norm(nsum) or 1)
            best, bscore, bnew = None, 1e30, 0
            for ti in frontier:
                new = sum(1 for v in tris[ti] if v not in local)
                if len(local) + new > max_verts:
                    continue
                d = float(np.linalg.norm(C[ti] - cen)) / rad
                score = new + 1.5 * d + 1.0 * (1.0 - float(Nf[ti] @ nav))
                if score < bscore:
                    best, bscore, bnew = ti, score, new
            if best is None:
                # nothing adjacent fits: join the closest unused triangle only if it is near
                free = np.flatnonzero(~used)
                if not len(free):
                    break
                dd = np.linalg.norm(C[free] - cen, axis=1)
                k = int(np.argmin(dd))
                ti = int(free[k])
                new = sum(1 for v in tris[ti] if v not in local)
                if dd[k] > max(1.5 * rad, ext * 0.03) or len(local) + new > max_verts:
                    break
                best = ti
            add(best)
        meshlets.append((list(local.keys()), mtris, dict(local)))
    return meshlets


def build(pos, uv, nrm, faces, max_verts=128, max_tris=255, flip_v=True, height=None, smooth=True):
    """Return a dict with quantised vertices, local indices and meshlets."""
    # optional rescale so the model is `height` units tall
    if height:
        ys = [p[1] for p in pos]
        k = height / (max(ys) - min(ys))
        pos = [(p[0] * k, p[1] * k, p[2] * k) for p in pos]
    # face normals (from the winding: counter-clockwise = front)
    fn = []
    for f in faces:
        a, b, c = pos[f[0][0]], pos[f[1][0]], pos[f[2][0]]
        fn.append(cross(sub(b, a), sub(c, a)))
    # computed smooth normals per position when the OBJ has none
    pn = None
    if not nrm or any(v[2] < 0 for f in faces for v in f):
        acc = [[0.0, 0.0, 0.0] for _ in pos]
        for f, n in zip(faces, fn):
            for v in f:
                a = acc[v[0]]
                a[0] += n[0]; a[1] += n[1]; a[2] += n[2]
        pn = [norm(a) for a in acc]
    # unique vertices
    key2id, verts, tris, vpos, pkey = {}, [], [], [], {}   # vpos: same id for identical positions
    for f in faces:
        ids = []
        for (pi, ti, ni) in f:
            k = (pi, ti, ni if pn is None else -1)
            if k not in key2id:
                p = pos[pi]
                t = uv[ti] if ti >= 0 and ti < len(uv) else (0.0, 0.0)
                n = norm(nrm[ni]) if pn is None else pn[pi]
                key2id[k] = len(verts)
                verts.append((p, (t[0], 1.0 - t[1] if flip_v else t[1]), n))
                vpos.append(pkey.setdefault((round(p[0], 6), round(p[1], 6), round(p[2], 6)), len(pkey)))
            ids.append(key2id[k])
        if ids[0] != ids[1] and ids[1] != ids[2] and ids[0] != ids[2]:
            tris.append(tuple(ids))
    # quantisation
    mn = [min(v[0][i] for v in verts) for i in range(3)]
    mx = [max(v[0][i] for v in verts) for i in range(3)]
    center = [(mn[i] + mx[i]) / 2 for i in range(3)]
    half = max((mx[i] - mn[i]) / 2 for i in range(3)) or 1.0
    scale = half / 32767.0
    q = [tuple(int(round((v[0][i] - center[i]) / scale)) for i in range(3)) for v in verts]
    radius = max(math.sqrt(sum((v[0][i] - center[i]) ** 2 for i in range(3))) for v in verts)

    # ---- meshlets: spatially compact clusters ----
    meshlets = build_meshlets(tris, verts, vpos, max_verts, max_tris)

    # ---- output arrays ----
    out_v, out_i, out_m = [], [], []
    tri_normals = [norm(n) for n in (cross(sub(verts[t[1]][0], verts[t[0]][0]), sub(verts[t[2]][0], verts[t[0]][0])) for t in tris)]
    for gverts, mtris, local in meshlets:
        first_v = len(out_v)
        first_i = len(out_i)
        for g in gverts:
            p, t, n = verts[g]
            qu = max(-32768, min(32767, int(round(t[0] * 4096))))
            qv = max(-32768, min(32767, int(round(t[1] * 4096))))
            out_v.append((q[g][0], q[g][1], q[g][2], qu, qv, int(round(n[0] * 127)), int(round(n[1] * 127)), int(round(n[2] * 127))))
        for ti in mtris:
            out_i.extend(local[v] for v in tris[ti])
        # bounding sphere in quantised units
        pts = [q[g] for g in gverts]
        c = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in range(3)]
        c = [int(round(x)) for x in c]
        r = max(math.sqrt(sum((p[i] - c[i]) ** 2 for i in range(3))) for p in pts)
        r = min(65535, int(math.ceil(r)) + 1)
        # normal cone from the face normals
        ns = [tri_normals[ti] for ti in mtris if tri_normals[ti] != (0.0, 0.0, 0.0)]
        cone = (0, 0, 0, 0)
        if ns:
            a = norm((sum(n[0] for n in ns), sum(n[1] for n in ns), sum(n[2] for n in ns)))
            if a != (0.0, 0.0, 0.0):
                cut = min(dot(n, a) for n in ns)
                if cut > 0.05:
                    cone = (int(round(a[0] * 127)), int(round(a[1] * 127)), int(round(a[2] * 127)), int(math.floor(cut * 127)) - 1)
        out_m.append((first_v, first_i, c, r, cone, len(gverts), len(mtris)))
    return dict(vertices=out_v, indices=out_i, meshlets=out_m, scale=scale, offset=center, radius=radius,
                ntris=len(tris), nunique=len(verts))


# ---------------------------------------------------------------- textures
def convert_texture(path, size, fmt):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w = h = size
    if size == 0:
        w, h = im.size
    for d in (w, h):
        if d & (d - 1):
            raise SystemExit("texture size must be a power of two")
    im = im.resize((w, h), Image.LANCZOS)
    px = list(im.getdata())
    if fmt == "rgb565":
        data = [((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3) for r, g, b in px]
    elif fmt == "rgb332":
        data = [(r & 0xE0) | ((g & 0xE0) >> 3) | (b >> 6) for r, g, b in px]
    else:
        data = [(r * 77 + g * 150 + b * 29) >> 8 for r, g, b in px]
    return w, h, data


# ---------------------------------------------------------------- header output
def cf(x):
    s = "%.9g" % x
    if "." not in s and "e" not in s and "n" not in s:
        s += ".0"
    return s + "f"


def write_header(out, name, m, tex=None, tex_fmt="rgb565", source=""):
    L = []
    L.append("// Generated by obj2s3d.py%s - do not edit." % (" from " + source if source else ""))
    L.append("// %d triangles, %d unique vertices -> %d stored vertices in %d meshlets" %
             (m["ntris"], m["nunique"], len(m["vertices"]), len(m["meshlets"])))
    L.append("#pragma once")
    L.append("#include <Sea3D.h>")
    L.append("")
    L.append("static const s3d::Vertex %s_vertices[] = {" % name)
    for v in m["vertices"]:
        L.append("  {%d,%d,%d,%d,%d,%d,%d,%d,0}," % v)
    L.append("};")
    L.append("static const uint8_t %s_indices[] = {" % name)
    idx = m["indices"]
    for i in range(0, len(idx), 24):
        L.append("  " + ",".join(str(x) for x in idx[i:i + 24]) + ",")
    L.append("};")
    L.append("static const s3d::Meshlet %s_meshlets[] = {" % name)
    for (fv, fi, c, r, cone, vc, tc) in m["meshlets"]:
        L.append("  {%d,%d,{%d,%d,%d},%d,{%d,%d,%d,%d},%d,%d,{0,0}}," % (fv, fi, c[0], c[1], c[2], r, cone[0], cone[1], cone[2], cone[3], vc, tc))
    L.append("};")
    L.append("static const s3d::Mesh %s_mesh = {%s_vertices, %s_indices, %s_meshlets, %d, %d, %d, 0, %s, {%s, %s, %s}, %s};" %
             (name, name, name, name, len(m["vertices"]), m["ntris"], len(m["meshlets"]), cf(m["scale"]),
              cf(m["offset"][0]), cf(m["offset"][1]), cf(m["offset"][2]), cf(m["radius"])))
    if tex:
        w, h, data = tex
        ctype = "uint16_t" if tex_fmt == "rgb565" else "uint8_t"
        enum = {"rgb565": "TEX_RGB565", "rgb332": "TEX_RGB332", "l8": "TEX_L8"}[tex_fmt]
        L.append("")
        L.append("static const %s %s_texels[] = {" % (ctype, name))
        for i in range(0, len(data), 32):
            L.append("  " + ",".join(("0x%04X" if ctype == "uint16_t" else "0x%02X") % x for x in data[i:i + 32]) + ",")
        L.append("};")
        L.append("static const s3d::Texture %s_texture = {%s_texels, %d, %d, %d, %d, s3d::%s, 0};" %
                 (name, name, w, h, int(math.log2(w)), int(math.log2(h)), enum))
    L.append("")
    with open(out, "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obj")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", default=None, help="C identifier prefix (default: file name)")
    ap.add_argument("--texture", default=None, help="texture image (default: map_Kd from the .mtl)")
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--tex-size", type=int, default=128, help="power of two; 0 keeps the image size")
    ap.add_argument("--tex-format", choices=["rgb565", "rgb332", "l8"], default="rgb565")
    ap.add_argument("--height", type=float, default=None, help="rescale the model to this height")
    ap.add_argument("--max-verts", type=int, default=128)
    ap.add_argument("--max-tris", type=int, default=255)
    ap.add_argument("--no-flip-v", action="store_true")
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.obj))[0].replace("-", "_").replace(".", "_")
    pos, uv, nrm, faces, mtllib = load_obj(a.obj)
    if not faces:
        sys.exit("no faces in " + a.obj)
    m = build(pos, uv, nrm, faces, a.max_verts, min(255, a.max_tris), not a.no_flip_v, a.height)
    tex = None
    if not a.no_texture:
        tpath = a.texture or find_texture_in_mtl(a.obj, mtllib)
        if tpath:
            tex = convert_texture(tpath, a.tex_size, a.tex_format)
    write_header(a.out, name, m, tex, a.tex_format, os.path.basename(a.obj))
    vb = len(m["vertices"]) * 14
    print("%s: %d tris, %d meshlets, %d vertices (%.2fx dup), flash: mesh %.1f KB%s" %
          (a.out, m["ntris"], len(m["meshlets"]), len(m["vertices"]), len(m["vertices"]) / max(1, m["nunique"]),
           (vb + len(m["indices"]) + len(m["meshlets"]) * 24) / 1024.0,
           (", texture %dx%d %s %.1f KB" % (tex[0], tex[1], a.tex_format, tex[0] * tex[1] * (2 if a.tex_format == "rgb565" else 1) / 1024.0)) if tex else ""))


if __name__ == "__main__":
    main()
