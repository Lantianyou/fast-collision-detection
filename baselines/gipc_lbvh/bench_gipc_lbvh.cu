// Standalone reference benchmark for upstream GIPC Morton LBVH (KemengHuang/GPU_IPC, MPL-2.0).
// Compiles directly against upstream GPU_IPC/mlbvh.cu and GPU_IPC/cuda_cub_wrappers.cu with ZERO
// modifications to upstream code, running the canonical Suite v3 cloth self-collision trajectories
// from bench/scenes.hpp (the same scenes the FastCollision scoreboard harness runs).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "mlbvh.cuh"


// Suite v3 benchmark scenes: canonical copy lives in bench/scenes.hpp (shared with the CUDA
// scoreboard harness and, through warp_oracle.cpp, with python/bench_warp.py).
#include "../../bench/scenes.hpp"

static std::vector<uint2> extractUniqueEdges(const std::vector<uint32_t>& faces) {
    std::vector<uint2> edges;
    std::unordered_map<uint64_t, uint32_t> seen;
    const size_t fCount = faces.size() / 3;
    edges.reserve(fCount * 2);
    seen.reserve(fCount * 3);
    for (size_t f = 0; f < fCount; ++f) {
        const uint32_t tri[3] = {faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]};
        for (int k = 0; k < 3; ++k) {
            uint32_t a = tri[k], b = tri[(k + 1) % 3];
            if (a > b) std::swap(a, b);
            const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
            if (seen.emplace(key, static_cast<uint32_t>(edges.size())).second) {
                edges.push_back(make_uint2(a, b));
            }
        }
    }
    return edges;
}

int main() {
    const auto scenarios = makeScenarios();

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("# Upstream GIPC Morton LBVH Reference Benchmark (`%s`)\n", prop.name);
    std::printf("Source: KemengHuang/GPU_IPC (`mlbvh.cu`, MPL-2.0, unmodified) | Suite v3 (%zu scenes)\n\n",
                scenarios.size());
    std::printf("| Scene | V / F / E | Construct ms | Query ms | Total ms/step | Emitted Pairs |\n");
    std::printf("|---|---:|---:|---:|---:|---:|\n");

    double sumConstruct = 0.0, sumQuery = 0.0, sumTotal = 0.0;

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev2);

    for (const auto& sc : scenarios) {
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        const auto hEdges = extractUniqueEdges(sc.faces);
        const uint32_t eCount = static_cast<uint32_t>(hEdges.size());

        std::vector<double3> hRest(vCount);
        for (uint32_t i = 0; i < vCount; ++i) {
            hRest[i] = make_double3(sc.restPos[i * 3], sc.restPos[i * 3 + 1], sc.restPos[i * 3 + 2]);
        }
        std::vector<uint3> hFaces(fCount);
        for (uint32_t i = 0; i < fCount; ++i) {
            hFaces[i] = make_uint3(sc.faces[i * 3], sc.faces[i * 3 + 1], sc.faces[i * 3 + 2]);
        }
        std::vector<uint32_t> hSurfVerts(vCount);
        for (uint32_t i = 0; i < vCount; ++i) hSurfVerts[i] = i;
        std::vector<int> hBtype(vCount, 0);

        // Precompute frames on host as double3 (upstream GIPC uses FP64)
        std::vector<std::vector<double3>> frames(sc.steps);
        for (int s = 0; s < sc.steps; ++s) {
            auto fpos = sc.makeFrame(s);
            frames[s].resize(vCount);
            for (uint32_t i = 0; i < vCount; ++i) {
                frames[s][i] = make_double3(fpos[i * 3], fpos[i * 3 + 1], fpos[i * 3 + 2]);
            }
        }

        // Device allocations
        double3* dVerts = nullptr;
        double3* dRest = nullptr;
        uint3* dFaces = nullptr;
        uint2* dEdges = nullptr;
        uint32_t* dSurfVerts = nullptr;
        int* dBtype = nullptr;
        const uint32_t pairCapacity = std::max<uint32_t>(4u * 1024u * 1024u, (vCount + eCount) * 32u);
        int4* dPairs = nullptr;
        int4* dCcdPairs = nullptr;
        int* dMatIdx = nullptr;
        uint32_t* dCpNum = nullptr;

        cudaMalloc(&dVerts, vCount * sizeof(double3));
        cudaMalloc(&dRest, vCount * sizeof(double3));
        cudaMalloc(&dFaces, fCount * sizeof(uint3));
        cudaMalloc(&dEdges, eCount * sizeof(uint2));
        cudaMalloc(&dSurfVerts, vCount * sizeof(uint32_t));
        cudaMalloc(&dBtype, vCount * sizeof(int));
        cudaMalloc(&dPairs, pairCapacity * sizeof(int4));
        cudaMalloc(&dCcdPairs, pairCapacity * sizeof(int4));
        cudaMalloc(&dMatIdx, pairCapacity * sizeof(int));
        cudaMalloc(&dCpNum, 8 * sizeof(uint32_t));

        cudaMemcpy(dRest, hRest.data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemcpy(dFaces, hFaces.data(), fCount * sizeof(uint3), cudaMemcpyHostToDevice);
        cudaMemcpy(dEdges, hEdges.data(), eCount * sizeof(uint2), cudaMemcpyHostToDevice);
        cudaMemcpy(dSurfVerts, hSurfVerts.data(), vCount * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dBtype, hBtype.data(), vCount * sizeof(int), cudaMemcpyHostToDevice);

        lbvh_f bvhF;
        lbvh_e bvhE;
        bvhF.init(dBtype, dVerts, dFaces, dSurfVerts, static_cast<int>(fCount), static_cast<int>(vCount));
        bvhE.init(dBtype, dVerts, dRest, dEdges, static_cast<int>(eCount), static_cast<int>(vCount));

        const double dHat = static_cast<double>(sc.queryRadius) * static_cast<double>(sc.queryRadius);

        // Warmup on frame 0
        cudaMemcpy(dVerts, frames[0].data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
        cudaMemset(dCpNum, 0, 8 * sizeof(uint32_t));
        bvhF.Construct();
        bvhE.Construct();
        bvhF.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
        bvhE.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
        cudaDeviceSynchronize();

        // Median of 3 full-trajectory runs (device-only timing, excluding host->device memcpy)
        double medConstruct[3], medQuery[3], medTotal[3];
        uint32_t lastPairs = 0;
        for (int run = 0; run < 3; ++run) {
            double cSum = 0.0, qSum = 0.0;
            for (int s = 0; s < sc.steps; ++s) {
                cudaMemcpy(dVerts, frames[s].data(), vCount * sizeof(double3), cudaMemcpyHostToDevice);
                cudaMemset(dCpNum, 0, 8 * sizeof(uint32_t));
                cudaDeviceSynchronize();

                cudaEventRecord(ev0);
                bvhF.Construct();
                bvhE.Construct();
                cudaEventRecord(ev1);
                bvhF.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
                bvhE.SelfCollitionDetect(dHat, dPairs, dCcdPairs, dCpNum, dMatIdx, pairCapacity);
                cudaEventRecord(ev2);
                cudaEventSynchronize(ev2);

                float cMs = 0.0f, qMs = 0.0f;
                cudaEventElapsedTime(&cMs, ev0, ev1);
                cudaEventElapsedTime(&qMs, ev1, ev2);
                cSum += cMs;
                qSum += qMs;
                if (run == 2 && s == sc.steps - 1) {
                    cudaMemcpy(&lastPairs, dCpNum, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                }
            }
            medConstruct[run] = cSum / sc.steps;
            medQuery[run] = qSum / sc.steps;
            medTotal[run] = (cSum + qSum) / sc.steps;
        }
        std::sort(medConstruct, medConstruct + 3);
        std::sort(medQuery, medQuery + 3);
        std::sort(medTotal, medTotal + 3);

        sumConstruct += medConstruct[1];
        sumQuery += medQuery[1];
        sumTotal += medTotal[1];

        std::printf("| %-21s | %uV / %uF / %uE | %8.3f | %8.3f | **%8.3f** | %u |\n",
                    sc.name.c_str(), vCount, fCount, eCount,
                    medConstruct[1], medQuery[1], medTotal[1], lastPairs);

        cudaFree(dVerts);
        cudaFree(dRest);
        cudaFree(dFaces);
        cudaFree(dEdges);
        cudaFree(dSurfVerts);
        cudaFree(dBtype);
        cudaFree(dPairs);
        cudaFree(dCcdPairs);
        cudaFree(dMatIdx);
        cudaFree(dCpNum);
    }

    std::printf("\n**Sum GPU ms (%zu scenes):** Construct = `%.3f ms`, Query = `%.3f ms`, **Total = `%.3f ms`**\n",
                scenarios.size(), sumConstruct, sumQuery, sumTotal);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    return 0;
}
