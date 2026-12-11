// Standalone reference benchmark for upstream GIPC Morton LBVH (KemengHuang/GPU_IPC, MPL-2.0).
// Compiles directly against upstream GPU_IPC/mlbvh.cu and GPU_IPC/cuda_cub_wrappers.cu with ZERO
// modifications to upstream code, running the canonical Suite v3 cloth self-collision trajectories
// from bench/scenes.hpp (the same scenes the FastCollision scoreboard harness runs).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "mlbvh.cuh"


// Suite v3 benchmark scenes: canonical copy lives in bench/scenes.hpp (shared with the CUDA
// scoreboard harness and, through warp_oracle.cpp, with python/bench_warp.py).
#include "../../bench/scenes.hpp"

// Edge numbering of the frozen oracle's scorer (`fcd-bench-cuda --score-pairs`), so the exported
// EE pairs use the same edge indices the scorer compares against.
#include "../../cuda/src/collision_mesh.hpp"

// FCD-PR01 pair stream (format owned by cuda/bench/main.cpp): the eight magic bytes, then for
// every scene, for every step, a u32 VT count followed by the VT (vertex, face) index arrays and
// a u32 EE count followed by the EE (edge, edge) index arrays, and finally the scene's median GPU
// ms/step as f64. Indices are in the scorer's space: faces in bench/scenes.hpp order, edges in
// fcd::CollisionMesh order. One stream scores one detector configuration.
static void writePairBlock(std::ofstream& out, const std::vector<uint32_t>& first,
                           const std::vector<uint32_t>& second) {
    const uint32_t count = static_cast<uint32_t>(first.size());
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (!count) return;
    out.write(reinterpret_cast<const char*>(first.data()), count * sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(second.data()), count * sizeof(uint32_t));
}

static uint64_t packEdgeKey(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
}

struct Options {
    std::string pairsPath;
    uint32_t pairCapacity = 0;  // 0 keeps the shipped default sizing
};

static bool parseOptions(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = (i + 1 < argc);
        if (arg == "--pairs-out" && hasValue) {
            opt.pairsPath = argv[++i];
        } else if (arg == "--pair-capacity" && hasValue) {
            opt.pairCapacity = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "ERROR: Unknown or incomplete option `%s`.\n", arg.c_str());
            return false;
        }
    }
    return true;
}

struct PairStats {
    std::string name;
    uint32_t capacity = 0;
    uint32_t maxEmitted = 0;
    uint32_t maxOverflow = 0;
    uint32_t lastVt = 0;
    uint32_t lastEe = 0;
    uint32_t unmapped = 0;
};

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

int main(int argc, char** argv) {
    Options opt;
    if (!parseOptions(argc, argv, opt)) return 2;

    const auto scenarios = makeScenarios();

    // Upstream writes into fixed-capacity buffers and silently drops what does not fit, so the
    // stream has to record how much was dropped for the recall numbers to be interpretable.
    const bool capture = !opt.pairsPath.empty();
    const bool reportPairs = capture || opt.pairCapacity != 0;
    std::ofstream pairsOut;
    if (capture) {
        pairsOut.open(opt.pairsPath, std::ios::binary);
        if (!pairsOut) {
            std::fprintf(stderr, "ERROR: Cannot open pair stream `%s`.\n", opt.pairsPath.c_str());
            return 2;
        }
        pairsOut.write("FCD-PR01", 8);
    }
    std::vector<PairStats> pairStats;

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

        // Scorer-space index maps: face vertex triple -> face id, edge endpoints -> edge id.
        const fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);
        std::unordered_map<uint64_t, uint32_t> edgeIndex;
        edgeIndex.reserve(static_cast<size_t>(mesh.edgeCount) * 2u);
        for (uint32_t e = 0; e < mesh.edgeCount; ++e) {
            edgeIndex.emplace(packEdgeKey(mesh.edges[e * 2 + 0], mesh.edges[e * 2 + 1]), e);
        }
        std::map<std::array<uint32_t, 3>, uint32_t> faceIndex;
        for (uint32_t f = 0; f < fCount; ++f) {
            std::array<uint32_t, 3> key{sc.faces[f * 3 + 0], sc.faces[f * 3 + 1], sc.faces[f * 3 + 2]};
            std::sort(key.begin(), key.end());
            faceIndex.emplace(key, f);
        }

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
        const uint32_t pairCapacity = opt.pairCapacity != 0
            ? opt.pairCapacity
            : std::max<uint32_t>(4u * 1024u * 1024u, (vCount + eCount) * 32u);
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
        PairStats stats;
        stats.name = sc.name;
        stats.capacity = pairCapacity;
        std::vector<int4> hostPairs;
        std::vector<uint32_t> vtV, vtF, ee0, ee1;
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

                // Run 0 only, after the timed region: read the pairs back and map them into the
                // scorer's index space. Upstream's CCD pair buffer carries the full primitive
                // ids for both pair types: x < 0 marks a vertex--face pair (-vertex - 1), and four
                // non-negative ids are the two edges' endpoints.
                if (reportPairs && run == 0) {
                    uint32_t counts[8] = {};
                    cudaMemcpy(counts, dCpNum, sizeof(counts), cudaMemcpyDeviceToHost);
                    const uint32_t emitted = counts[0];
                    const uint32_t kept = std::min(emitted, pairCapacity);
                    stats.maxEmitted = std::max(stats.maxEmitted, emitted);
                    stats.maxOverflow = std::max(stats.maxOverflow, emitted - kept);

                    hostPairs.resize(kept);
                    if (kept) {
                        cudaMemcpy(hostPairs.data(), dCcdPairs, kept * sizeof(int4), cudaMemcpyDeviceToHost);
                    }
                    vtV.clear(); vtF.clear(); ee0.clear(); ee1.clear();
                    for (const int4 p : hostPairs) {
                        if (p.x < 0) {
                            std::array<uint32_t, 3> key{static_cast<uint32_t>(p.y), static_cast<uint32_t>(p.z),
                                                        static_cast<uint32_t>(p.w)};
                            std::sort(key.begin(), key.end());
                            const auto it = faceIndex.find(key);
                            if (it == faceIndex.end()) { ++stats.unmapped; continue; }
                            vtV.push_back(static_cast<uint32_t>(-p.x - 1));
                            vtF.push_back(it->second);
                        } else {
                            const auto a = edgeIndex.find(packEdgeKey(static_cast<uint32_t>(p.x), static_cast<uint32_t>(p.y)));
                            const auto b = edgeIndex.find(packEdgeKey(static_cast<uint32_t>(p.z), static_cast<uint32_t>(p.w)));
                            if (a == edgeIndex.end() || b == edgeIndex.end()) { ++stats.unmapped; continue; }
                            ee0.push_back(std::min(a->second, b->second));
                            ee1.push_back(std::max(a->second, b->second));
                        }
                    }
                    stats.lastVt = static_cast<uint32_t>(vtV.size());
                    stats.lastEe = static_cast<uint32_t>(ee0.size());
                    if (capture) {
                        writePairBlock(pairsOut, vtV, vtF);
                        writePairBlock(pairsOut, ee0, ee1);
                    }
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

        if (reportPairs) {
            if (capture) {
                const double sceneMs = medTotal[1];
                pairsOut.write(reinterpret_cast<const char*>(&sceneMs), sizeof(sceneMs));
            }
            pairStats.push_back(stats);
        }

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

    if (reportPairs) {
        std::printf("\n### Pair buffer accounting (upstream drops pairs past the capacity)\n");
        std::printf("| Scene | Capacity | Max emitted | Max overflow | VT (last step) | EE (last step) | Unmapped |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|\n");
        for (const auto& st : pairStats) {
            std::printf("| %-21s | %u | %u | %u | %u | %u | %u |\n", st.name.c_str(), st.capacity,
                        st.maxEmitted, st.maxOverflow, st.lastVt, st.lastEe, st.unmapped);
        }
        if (capture) {
            pairsOut.close();
            if (!pairsOut) {
                std::fprintf(stderr, "ERROR: Failed to write pair stream `%s`.\n", opt.pairsPath.c_str());
                return 2;
            }
            std::printf("\nPair stream written to `%s`; score it with "
                        "`.build/cuda/fcd-bench-cuda --score-pairs %s --label \"GIPC LBVH\"`.\n",
                        opt.pairsPath.c_str(), opt.pairsPath.c_str());
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    return 0;
}
