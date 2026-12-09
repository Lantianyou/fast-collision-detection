#!/usr/bin/env python3
"""
Benchmark NVIDIA Newton's Warp GPU TriMeshCollisionDetector (BVH refit & rebuild)
on the built-in Suite v2 trajectories or frames exported by the CUDA benchmark.

Usage (on a CUDA machine / Google Colab):
    pip install warp-lang git+https://github.com/newton-physics/newton.git
    python3 python/bench_newton_cuda.py

Score raw Newton output with the CUDA benchmark:
    bash scripts/build_cuda.sh
    .build/cuda/fcd-bench-cuda --export-frames frames.bin
    python3 python/bench_newton_cuda.py --frames frames.bin --mode refit --pairs-out pairs.bin
    .build/cuda/fcd-bench-cuda --score-pairs pairs.bin --label "Newton refit" --json newton.json

Repeat with --mode rebuild for the rebuild baseline. The peak counts report
the capacity needed per vertex and per edge to retain all entries.
"""

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import struct
import numpy as np
import warp as wp
import newton
from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector


# =========================================================================
# Exact 9 Suite v2 Procedural Trajectories (historical copy; the canonical scenes now live in
# bench/scenes.hpp and Sources/fcd-bench/SuiteScenes.swift — prefer --frames for Suite v3 runs)
# =========================================================================

def make_two_layer_cloth(grid_n: int, size: float = 0.6, gap: float = 0.0045):
    u = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32) * size
    uu, vv = np.meshgrid(u, u, indexing="xy")
    layer0 = np.stack([uu.ravel(), np.zeros(grid_n * grid_n, dtype=np.float32), vv.ravel()], axis=1)
    layer1 = np.stack([uu.ravel(), np.full(grid_n * grid_n, gap, dtype=np.float32), vv.ravel()], axis=1)
    pos = np.concatenate([layer0, layer1], axis=0)

    faces = []
    vpl = grid_n * grid_n
    for layer in range(2):
        off = layer * vpl
        for j in range(grid_n - 1):
            for i in range(grid_n - 1):
                a = off + j * grid_n + i
                b = a + 1
                c = a + grid_n
                d = c + 1
                faces.extend([a, c, b, b, c, d])
    return pos, np.array(faces, dtype=np.int32).reshape(-1, 3)


def make_single_layer_cloth(grid_n: int, size: float = 0.6):
    u = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32) * size
    uu, vv = np.meshgrid(u, u, indexing="xy")
    pos = np.stack([uu.ravel(), np.zeros(grid_n * grid_n, dtype=np.float32), vv.ravel()], axis=1)
    faces = []
    for j in range(grid_n - 1):
        for i in range(grid_n - 1):
            a = j * grid_n + i
            b = a + 1
            c = a + grid_n
            d = c + 1
            faces.extend([a, c, b, b, c, d])
    return pos, np.array(faces, dtype=np.int32).reshape(-1, 3)


def make_scenarios():
    dt = np.float32(1.0 / 300.0)
    r8, f8 = make_two_layer_cloth(64, 0.6, 0.0045)
    r_fold, f_fold = make_single_layer_cloth(90, 0.6)
    r32, f32 = make_two_layer_cloth(128, 0.6, 0.0045)
    r_fold32, f_fold32 = make_single_layer_cloth(180, 0.6)
    r_coarse, f_coarse = make_two_layer_cloth(24, 0.6, 0.0035)

    def make_shear(base, grid_n, speed_x=0.15, wave_a=0.0032, wx=12.0, wt=18.0, wz=10.0, az=0.08, fz=6.0):
        n = grid_n * grid_n
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            for layer, sign in ((0, 1.0), (1, -1.0)):
                sl = slice(layer * n, (layer + 1) * n)
                x, y, z = base[sl, 0], base[sl, 1], base[sl, 2]
                out[sl, 0] = x + sign * speed_x * t
                out[sl, 1] = y + wave_a * np.sin(wx * x + wt * t * sign) * np.cos(wz * z)
                out[sl, 2] = z + sign * az * np.sin(fz * t)
            return out
        return fn

    def make_impact(base, grid_n):
        n = grid_n * grid_n
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            drop = max(0.0, 0.016 - 0.35 * float(t))
            sl = slice(n, 2 * n)
            x, y, z = base[sl, 0], base[sl, 1], base[sl, 2]
            out[sl, 1] = y + drop + 0.0022 * np.sin(14.0 * x + 22.0 * t) * np.cos(10.0 * z)
            return out
        return fn

    def make_fold(base):
        def fn(step):
            t = np.float32(step) * dt
            out = base.copy()
            bend_r = np.float32(0.0022)
            slide = np.float32(0.06 * math.sin(10.0 * float(t)))
            x, z = base[:, 0], base[:, 2]
            m_left = x < -bend_r
            m_mid = (~m_left) & (x <= bend_r)
            m_right = x > bend_r
            out[m_left, 0] = -x[m_left] - bend_r
            out[m_left, 1] = 0.0
            ang = ((x[m_mid] + bend_r) / (2.0 * bend_r)) * np.pi
            out[m_mid, 0] = -np.sin(ang) * bend_r
            out[m_mid, 1] = (1.0 - np.cos(ang)) * bend_r
            out[m_right, 0] = (x[m_right] - bend_r) + slide
            out[m_right, 1] = 2.0 * bend_r + 0.0018 * np.sin(14.0 * x[m_right] + 16.0 * t) * np.cos(10.0 * z[m_right])
            out[:, 2] = z
            return out
        return fn

    r_rot_base, f_rot = make_two_layer_cloth(64, 0.42, 0.0032)
    cos_a, sin_a = np.float32(0.70710678), np.float32(0.70710678)
    cos_b, sin_b = np.float32(0.86602540), np.float32(0.5)
    def rot_pts(pts):
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        x1 = x * cos_a - y * sin_a
        y1 = x * sin_a + y * cos_a
        y2 = y1 * cos_b - z * sin_b
        z2 = y1 * sin_b + z * cos_b
        return np.stack([x1, y2, z2], axis=1)
    r_rot = rot_pts(r_rot_base)
    def make_rot(step):
        t = np.float32(step) * dt
        n = 64 * 64
        loc = r_rot_base.copy()
        for layer, sign in ((0, 1.0), (1, -1.0)):
            sl = slice(layer * n, (layer + 1) * n)
            bx, by, bz = r_rot_base[sl, 0], r_rot_base[sl, 1], r_rot_base[sl, 2]
            loc[sl, 0] = bx + sign * 0.24 * t
            loc[sl, 1] = by + 0.0022 * np.sin(18.0 * bx + 26.0 * t * sign) * np.cos(14.0 * bz)
            loc[sl, 2] = bz - sign * 0.16 * t
        return rot_pts(loc)

    def make_twist(step):
        t = np.float32(step) * dt
        x, z = r_fold[:, 0], r_fold[:, 2]
        twist_rate = np.float32(14.0 * float(t))
        u = (x + 0.3) / 0.15
        pleat = np.clip(np.floor(u).astype(np.int32), 0, 3)
        frac = u - pleat
        local_x = np.where((pleat & 1) == 0, frac - 0.5, 0.5 - frac) * 0.14
        local_y = (pleat.astype(np.float32) - 1.5) * 0.0038 + 0.0012 * np.sin(20.0 * z + 15.0 * t)
        ang = twist_rate * (z / 0.3)
        c, s = np.cos(ang), np.sin(ang)
        pinch = 1.0 - 0.18 * (1.0 - (z / 0.3) ** 2) * min(1.0, float(t) * 10.0)
        return np.stack([(c * local_x - s * local_y) * pinch, (s * local_x + c * local_y) * pinch, z], axis=1).astype(np.float32)

    def make_coarse(step):
        t = np.float32(step) * dt
        n = 24 * 24
        c45, s45 = np.float32(0.70710678), np.float32(0.70710678)
        out = r_coarse.copy()
        x0, y0, z0 = r_coarse[:n, 0], r_coarse[:n, 1], r_coarse[:n, 2]
        out[:n, 0] = x0 + 0.18 * t
        out[:n, 1] = y0 + 0.0016 * np.sin(10.0 * x0 + 16.0 * t)
        out[:n, 2] = z0
        x1, y1, z1 = r_coarse[n:, 0], r_coarse[n:, 1], r_coarse[n:, 2]
        rx = c45 * x1 - s45 * z1
        rz = s45 * x1 + c45 * z1
        out[n:, 0] = rx - 0.18 * t
        out[n:, 1] = y1 + 0.0016 * np.cos(10.0 * rz - 16.0 * t)
        out[n:, 2] = rz
        return out

    return [
        ("8K Two-Layer Shear",    r8,       f8,       0.0075, 30, make_shear(r8, 64)),
        ("8K Folding Impact",     r8,       f8,       0.0075, 30, make_impact(r8, 64)),
        ("8K Single-Layer Fold",  r_fold,   f_fold,   0.0075, 30, make_fold(r_fold)),
        ("8K Rotated Crossing",   r_rot,    f_rot,    0.0050, 30, make_rot),
        ("32K Two-Layer Shear",   r32,      f32,      0.0075, 25, make_shear(r32, 128)),
        ("32K Single-Layer Fold", r_fold32, f_fold32, 0.0075, 25, make_fold(r_fold32)),
        ("8K Tight Twist",        r_fold,   f_fold,   0.0075, 30, make_twist),
        ("8K Fast Flick",         r8,       f8,       0.0075, 30, make_shear(r8, 64, speed_x=1.2, wave_a=0.0030, wx=16.0, wt=65.0, wz=12.0, az=0.45, fz=28.0)),
        ("Coarse X-Crossing",     r_coarse, f_coarse, 0.0075, 30, make_coarse),
    ]


def build_newton_model(rest_pos: np.ndarray, faces: np.ndarray):
    builder = newton.ModelBuilder()
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[tuple(p) for p in rest_pos.tolist()],
        indices=faces.ravel().tolist(),
        density=0.2,
    )
    return builder.finalize(device="cuda")


def read_frames(path):
    # The binary formats are documented in cuda/bench/main.cpp.
    def array(source, dtype, *shape):
        count = math.prod(shape)
        values = np.fromfile(source, dtype=dtype, count=count)
        if values.size != count:
            raise ValueError("Truncated frame file")
        return values.reshape(shape)

    with open(path, "rb") as source:
        if source.read(8) != b"FCD-FRM1":
            raise ValueError("Invalid frame file header")
        for _ in range(array(source, "<u4", 1).item()):
            size = array(source, "<u4", 1).item()
            name = array(source, "u1", size).tobytes().decode()
            nv, nf, ne, steps = map(int, array(source, "<u4", 4))
            radius = array(source, "<f4", 1).item()
            rest = array(source, "<f4", nv, 3)
            faces = array(source, "<i4", nf, 3)
            edges = array(source, "<i4", ne, 2)
            frames = array(source, "<f4", steps, nv, 3)
            yield name, rest, faces, radius, steps, frames.__getitem__, edges
        if source.read(1):
            raise ValueError("Trailing data in frame file")


def edge_ids(model, edges):
    ids = {tuple(edge): i for i, edge in enumerate(edges.tolist())}
    newton_edges = np.sort(model.edge_indices.numpy()[:, 2:4], axis=1)
    remap = np.array([ids.get(tuple(edge), -1) for edge in newton_edges.tolist()], dtype=np.int64)
    if not np.array_equal(np.sort(remap), np.arange(len(edges))):
        raise ValueError("Newton and FastCollision use different edge sets")
    return remap


def collect_pairs(buffer, counts, capacity, stream, *, undirected=False, remap=None):
    found = counts.numpy()
    stored = np.minimum(found, capacity)
    overflow = int((found - stored).sum())
    peak = int(found.max(initial=0))

    if stream is None and not undirected:
        return int(stored.sum()), overflow, peak

    raw = buffer.numpy().reshape(-1, capacity, 2)
    pairs = raw[np.arange(capacity) < stored[:, None]]
    if np.any(pairs < 0):
        raise ValueError("Uninitialized Newton pair")
    if undirected:
        if remap is not None:
            pairs = remap[pairs]
        a, b = pairs.astype(np.int64, copy=False).T
        # A pair may survive truncation in either direction.
        keys = np.unique((np.minimum(a, b) << 32) | np.maximum(a, b))
        first, second = keys >> 32, keys & 0xFFFFFFFF
    else:
        first, second = pairs.T

    if stream is not None:
        stream.write(struct.pack("<I", len(first)))
        first.astype("<u4").tofile(stream)
        second.astype("<u4").tofile(stream)
    return len(first), overflow, peak


def bench_newton_scene(model, gpu_frames, qr, mode, vt_capacity, ee_capacity, stream, remap):
    det = TriMeshCollisionDetector(
        model,
        record_triangle_contacting_vertices=False,
        vertex_collision_buffer_pre_alloc=vt_capacity,
        edge_collision_buffer_pre_alloc=ee_capacity,
        init_collision_info=True,
    )
    update = det.refit if mode == "refit" else det.rebuild

    def detect(frame):
        update(frame)
        det.vertex_triangle_collision_detection(qr)
        det.edge_edge_collision_detection(qr)

    # Warmup compile + caches.
    det.rebuild(gpu_frames[0])
    det.vertex_triangle_collision_detection(qr)
    det.edge_edge_collision_detection(qr)
    wp.synchronize()

    run_avgs = []
    for _ in range(3):
        det.rebuild(gpu_frames[0])
        wp.synchronize()
        ev_start = wp.Event(enable_timing=True)
        ev_end = wp.Event(enable_timing=True)
        for frame in gpu_frames[:5]:
            detect(frame)

        # Measure steady-state steps [5..steps-1] on the GPU stream.
        wp.record_event(ev_start)
        for frame in gpu_frames[5:]:
            detect(frame)
        wp.record_event(ev_end)
        wp.synchronize()
        run_avgs.append(wp.get_event_elapsed_time(ev_start, ev_end) / (len(gpu_frames) - 5))

    # Replay for quality and overflow statistics outside the timing events.
    totals = np.zeros((2, 3), dtype=np.int64)
    det.rebuild(gpu_frames[0])
    for frame in gpu_frames:
        detect(frame)
        vt = collect_pairs(det.vertex_colliding_triangles, det.vertex_colliding_triangles_count,
                           vt_capacity, stream)
        ee = collect_pairs(det.edge_colliding_edges, det.edge_colliding_edges_count,
                           ee_capacity, stream, undirected=True, remap=remap)
        totals[:, :2] += [vt[:2], ee[:2]]
        totals[:, 2] = np.maximum(totals[:, 2], [vt[2], ee[2]])
    median_ms = sorted(run_avgs)[1]
    if stream is not None:
        stream.write(struct.pack("<d", median_ms))
    return median_ms, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, help="use frames exported by fcd-bench-cuda")
    parser.add_argument("--pairs-out", type=Path, help="write raw pairs for fcd-bench-cuda --score-pairs")
    parser.add_argument("--mode", choices=["refit", "rebuild"],
                        help="run only this BVH mode (default: both, or refit when exporting pairs)")
    parser.add_argument("--vt-capacity", type=int, default=16, help="VT slots per vertex (default: 16)")
    parser.add_argument("--ee-capacity", type=int, default=32, help="directed EE slots per edge (default: 32)")
    args = parser.parse_args()
    if args.vt_capacity < 1 or args.ee_capacity < 1:
        parser.error("capacities must be positive")
    if args.pairs_out:
        if not args.frames:
            parser.error("--pairs-out requires --frames")
        if args.pairs_out.exists() and args.frames.exists() and args.pairs_out.samefile(args.frames):
            parser.error("--pairs-out must differ from --frames")
        args.mode = args.mode or "refit"

    wp.init()
    dev = wp.get_device("cuda")
    source = "exported CUDA frames" if args.frames else "Suite v2"
    print(f"# NVIDIA Newton TriMeshCollisionDetector Benchmark (`{dev.name}`, {source})")
    print("GPU-only stream timing (median of 3 runs, steps >= 5, VT + EE)")
    print(f"Raw output, per-owner capacity {args.vt_capacity} VT / {args.ee_capacity} directed EE")
    print("Hits and overflow are summed across all steps. EE hits are undirected.")
    print("EE overflow and peak are measured before deduplication.\n")
    print("| Scene | Mode | Verts | GPU ms/step | VT hits | EE hits | VT overflow | EE overflow | VT peak/owner | EE peak/owner |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    modes = [args.mode] if args.mode else ["refit", "rebuild"]
    sums = dict.fromkeys(modes, 0.0)
    if args.frames:
        scenes = read_frames(args.frames)
    else:
        scenes = ((*scene, None) for scene in make_scenarios())
    with (open(args.pairs_out, "wb") if args.pairs_out else nullcontext()) as stream:
        if stream is not None:
            stream.write(b"FCD-PR01")
        for name, rest_pos, faces, qr, steps, make_frame, edges in scenes:
            model = build_newton_model(rest_pos, faces)
            if steps <= 5:
                raise ValueError(f"{name}: need more than five frames")
            remap = None
            if stream is not None:
                if not np.array_equal(model.tri_indices.numpy(), faces):
                    raise ValueError(f"{name}: Newton changed triangle ordering")
                remap = edge_ids(model, edges)
            gpu_frames = [wp.array(make_frame(s), dtype=wp.vec3, device="cuda") for s in range(steps)]
            for mode in modes:
                ms, (vt, ee) = bench_newton_scene(
                    model, gpu_frames, qr, mode, args.vt_capacity, args.ee_capacity, stream, remap
                )
                sums[mode] += ms
                print(f"| {name} | {mode} | {len(rest_pos)} | {ms:.4f} | {vt[0]} | {ee[0]} | "
                      f"{vt[1]} | {ee[1]} | {vt[2]} | {ee[2]} |", flush=True)

    for mode, ms in sums.items():
        print(f"\n**Sum GPU ms ({mode})** {ms:.4f} ms")


if __name__ == "__main__":
    main()
