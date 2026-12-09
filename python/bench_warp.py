#!/usr/bin/env python3
"""Compare pure Warp to CUDA on identical Suite v3 inputs and GPU graphs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import statistics

import numpy as np
import warp as wp

from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector
from warp_benchmark import CudaBaseline, ReferenceSuite, pair_keys


def cpu_state():
    """Record the container quota and throttling counters."""
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
        group = Path("/sys/fs/cgroup") / rel
        if not (group / "cpu.max").exists():
            group = Path("/sys/fs/cgroup")
        return {name: (group / name).read_text().strip() for name in ("cpu.max", "cpu.stat") if (group / name).exists()}
    except OSError:
        return {}


def time_detector(detector, frames, repeats):
    """Measure steady-state GPU work with identical graph capture for both backends."""
    for frame in frames:
        detector.encode(frame)
    wp.synchronize()
    if hasattr(detector, "reset"):
        detector.reset()
    with wp.ScopedCapture() as warmup_capture:
        for frame in frames[:5]:
            detector.encode(frame)
    with wp.ScopedCapture() as capture:
        for frame in frames[5:]:
            detector.encode(frame)
    for _ in range(6):
        if hasattr(detector, "reset"):
            detector.reset()
        wp.capture_launch(warmup_capture.graph)
        wp.capture_launch(capture.graph)
    wp.synchronize()
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    samples = []
    for _ in range(3):
        elapsed = 0.0
        for _ in range(repeats):
            if hasattr(detector, "reset"):
                detector.reset()
            wp.capture_launch(warmup_capture.graph)
            wp.record_event(start)
            wp.capture_launch(capture.graph)
            wp.record_event(end)
            wp.synchronize()
            elapsed += wp.get_event_elapsed_time(start, end)
        samples.append(elapsed / (repeats * (len(frames) - 5)))
    return statistics.median(samples), samples


def time_first_frame(detector, frame):
    """Measure the first detection after reset with compilation already complete."""
    detector.reset()
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    with wp.ScopedCapture() as capture:
        wp.record_event(start)
        detector.encode(frame)
        wp.record_event(end)
    samples = []
    for _ in range(5):
        detector.reset()
        wp.capture_launch(capture.graph)
        wp.synchronize()
        samples.append(wp.get_event_elapsed_time(start, end))
    return statistics.median(samples)


def check_pairs(vt, ee, faces, edges, vertex_count):
    """Count illegal indices, incident pairs, duplicates, and noncanonical edges."""
    if (np.any(vt < 0) or np.any(ee < 0) or np.any(vt[:, 0] >= vertex_count)
            or np.any(vt[:, 1] >= len(faces)) or np.any(ee >= len(edges))):
        raise ValueError("Out-of-range output pair")
    invalid = int(np.count_nonzero(np.any(faces[vt[:, 1]] == vt[:, 0, None], axis=1)))
    first, second = edges[ee[:, 0]], edges[ee[:, 1]]
    invalid += int(np.count_nonzero(np.any(first[:, :, None] == second[:, None, :], axis=(1, 2))))
    invalid += int(np.count_nonzero(ee[:, 0] >= ee[:, 1]))
    invalid += len(vt) - len(np.unique(pair_keys(vt))) + len(ee) - len(np.unique(pair_keys(ee)))
    return invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="*", type=int, default=list(range(12)))
    parser.add_argument("--backends", nargs="+", choices=("warp", "meshlet-warp", "st-knn", "bvh8"), default=["warp", "st-knn", "bvh8"])
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("--repeats must be positive")
    if not arguments.scenes or any(index < 0 or index >= 12 for index in arguments.scenes):
        parser.error("--scenes must select Suite v3 indices 0 through 11")
    wp.init()
    suite = ReferenceSuite()
    root = Path(__file__).resolve().parents[1]
    sources = ["python/fast_collision_warp.py", "python/warp_collision_base.py", "python/warp_geometry.py",
               "cuda/bench/main.cpp", "cuda/bench/oracle.hpp", "bench/scenes.hpp", ".build/cuda/libFastCollisionCUDA.so"]
    report = {"device": wp.get_device("cuda").name, "warp": wp.__version__, "cpu_before": cpu_state(),
              "python": platform.python_version(), "measured_at": datetime.now(timezone.utc).isoformat(),
              "sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources},
              "timing": "median of 3, GPU graphs, steps >= 5, identical full trajectory per backend",
              "first_frame_timing": "median of 5 reset runs; GPU graph events; excludes compilation and construction",
              "scenes": []}
    print("| Scene | Backend | ms/step | VT crit | EE crit | VT top4 | EE top4 | Bloat | Invalid |", flush=True)
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for index in arguments.scenes:
        name, rest, faces, radius, frames, eval_steps = suite.scene(index)
        gpu_frames = [wp.array(frame, dtype=wp.vec3, device="cuda") for frame in frames]
        checker = suite.checker(rest, faces)
        detectors = {}
        for backend in arguments.backends:
            if backend == "warp":
                detectors[backend] = WarpCollisionDetector(rest, faces, radius)
            elif backend == "meshlet-warp":
                detectors[backend] = WarpMeshletCollisionDetector(rest, faces, radius)
            else:
                detectors[backend] = CudaBaseline(rest, faces, radius, backend=backend)
            np.testing.assert_array_equal(detectors[backend].edges, checker.edges)
        quality = {backend: [] for backend in detectors}
        invalid = {backend: 0 for backend in detectors}
        windows = {backend: ([], []) for backend in detectors}
        if not arguments.skip_quality:
            for step, frame in enumerate(gpu_frames):
                if step in eval_steps:
                    checker.evaluate(frames[step], radius)
                for backend, detector in detectors.items():
                    detector.encode(frame)
                    vt, ee = detector.pairs()
                    invalid[backend] += check_pairs(vt, ee, faces, checker.edges, len(rest))
                    vt_window, ee_window = windows[backend]
                    vt_window.append(pair_keys(vt))
                    ee_window.append(pair_keys(ee))
                    del vt_window[:-3]
                    del ee_window[:-3]
                    if step in eval_steps:
                        score = checker.score(np.concatenate(vt_window), np.concatenate(ee_window))
                        score[4] = (len(vt) + len(ee)) / max(1.0, score[4])
                        single = checker.score(pair_keys(vt), pair_keys(ee))
                        quality[backend].append(np.r_[score, single[:4]])
        for backend, detector in detectors.items():
            milliseconds, samples = time_detector(detector, gpu_frames, arguments.repeats)
            row = {"scene": name, "backend": backend, "gpu_ms": milliseconds, "samples_ms": samples,
                   "first_frame_gpu_ms": time_first_frame(detector, gpu_frames[0]),
                   "quality_checked": not arguments.skip_quality, "invalid": None if arguments.skip_quality else invalid[backend]}
            if quality[backend]:
                means = np.mean(quality[backend], axis=0)
                row.update(dict(zip(("vt_crit", "ee_crit", "vt_top4", "ee_top4", "bloat", "vt_crit_1step", "ee_crit_1step", "vt_top4_1step", "ee_top4_1step"), means.tolist())))
                print(f"| {name} | {backend} | {milliseconds:.4f} | {means[0]:.4%} | {means[1]:.4%} | {means[2]:.4%} | {means[3]:.4%} | {means[4]:.3f} | {invalid[backend]} |", flush=True)
            else:
                print(f"| {name} | {backend} | {milliseconds:.4f} |", flush=True)
            report["scenes"].append(row)
        checker.close()
        del detectors, gpu_frames
    report["cpu_after"] = cpu_state()
    for backend in arguments.backends:
        total = sum(row["gpu_ms"] for row in report["scenes"] if row["backend"] == backend)
        print(f"TOTAL {backend}: {total:.6f} ms", flush=True)
    if arguments.json:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
