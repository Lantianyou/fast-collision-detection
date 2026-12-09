#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
# SuiteScenes.swift is the canonical Suite v3 scene source shared with the fcd-bench harness.
swiftc -O -parse-as-library "$ROOT_DIR/Sources/fcd-bench/SuiteScenes.swift" "$ROOT_DIR/baselines/metal_rt/MetalRtBaseline.swift" -o /tmp/bench_metal_rt
/tmp/bench_metal_rt
