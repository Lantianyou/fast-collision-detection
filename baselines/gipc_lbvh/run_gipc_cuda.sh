#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
GIPC_DIR="${GIPC_DIR:-/tmp/GPU_IPC}"

if [[ ! -d "$GIPC_DIR/GPU_IPC" ]]; then
    echo "Cloning upstream KemengHuang/GPU_IPC (MPL-2.0) into $GIPC_DIR ..."
    git clone --depth 1 https://github.com/KemengHuang/GPU_IPC.git "$GIPC_DIR"
fi

ARCH="${FCD_CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
    SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')"
    ARCH="sm_${SM}"
fi

EIGEN_INC=""
for d in /usr/include/eigen3 /usr/local/include/eigen3 /tmp/eigen; do
    if [[ -f "$d/Eigen/Eigen" ]]; then
        EIGEN_INC="$d"
        break
    fi
done
if [[ -z "$EIGEN_INC" ]]; then
    echo "Eigen3 headers not found; cloning Eigen 3.4 headers into /tmp/eigen ..."
    git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git /tmp/eigen
    EIGEN_INC="/tmp/eigen"
fi

echo "Building upstream GIPC Morton LBVH reference benchmark ($ARCH, Eigen=$EIGEN_INC) ..."
nvcc -O3 -std=c++17 -arch="$ARCH" \
    -I"$GIPC_DIR/GPU_IPC" \
    -I"$EIGEN_INC" \
    "$ROOT_DIR/baselines/gipc_lbvh/bench_gipc_lbvh.cu" \
    "$ROOT_DIR/core/src/collision_mesh.cpp" \
    "$GIPC_DIR/GPU_IPC/mlbvh.cu" \
    "$GIPC_DIR/GPU_IPC/cuda_cub_wrappers.cu" \
    -o /tmp/bench_gipc_lbvh

# Extra arguments are forwarded: `--pairs-out <path>` writes an FCD-PR01 stream for
# `fcd-bench-cuda --score-pairs`, `--pair-capacity <n>` overrides upstream's buffer sizing.
/tmp/bench_gipc_lbvh "$@"
