// Canonical Suite v3 benchmark scenes (12 dynamic over-time trajectories).
//
// SINGLE SOURCE OF TRUTH for the C++ side of the benchmark. Every consumer includes this
// header instead of carrying its own copy of the scene generators:
//
//   * cuda/bench/main.cpp                      (CUDA scoreboard harness)
//   * cuda/bench/warp_oracle.cpp               (includes main.cpp; feeds python/bench_warp.py)
//   * baselines/gipc_lbvh/bench_gipc_lbvh.cu   (upstream GIPC reference baseline)
//
// The Apple Metal harness mirrors these scenes in Sources/fcd-bench/SuiteScenes.swift, which
// is also what the Metal reference baselines (baselines/metal_rt, baselines/bvtt_front) compile.
// Keep the two mirrors 1:1 when editing a scene: the trajectory formulas, the LCG constants and
// the shuffle order below are the contract, not the formatting. Python consumers never port the
// scenes; they read frames exported by `fcd-bench-cuda --export-frames` (see python/warp_benchmark.py).
//
// Pure C++17, no CUDA and no FastCollision dependencies, so it also compiles into host-only
// tooling and unit tests. Scene data is deliberately bit-reproducible: build with
// -ffp-contract=off when comparing fingerprints across compilers.

#ifndef FCD_BENCH_SCENES_HPP
#define FCD_BENCH_SCENES_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct Scenario {
    std::string name;
    std::vector<float> restPos;
    std::vector<uint32_t> faces;
    float queryRadius = 0.0075f;
    int steps = 30;
    std::vector<int> evalSteps;
    std::function<std::vector<float>(int)> makeFrame;
};

inline std::pair<std::vector<float>, std::vector<uint32_t>> makeTwoLayerCloth(
    int gridN, float size = 0.6f, float gap = 0.0045f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    const int vertsPerLayer = gridN * gridN;
    pos.reserve(static_cast<size_t>(vertsPerLayer) * 2 * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 4 * 3);

    for (int layer = 0; layer < 2; ++layer) {
        const float yBase = static_cast<float>(layer) * gap;
        for (int j = 0; j < gridN; ++j) {
            for (int i = 0; i < gridN; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
                const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
                pos.push_back(u * size);
                pos.push_back(yBase);
                pos.push_back(v * size);
            }
        }
        const uint32_t vOff = static_cast<uint32_t>(layer * vertsPerLayer);
        for (int j = 0; j < gridN - 1; ++j) {
            for (int i = 0; i < gridN - 1; ++i) {
                const uint32_t a = vOff + static_cast<uint32_t>(j * gridN + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + static_cast<uint32_t>(gridN);
                const uint32_t d = c + 1u;
                faces.insert(faces.end(), {a, c, b, b, c, d});
            }
        }
    }
    return {std::move(pos), std::move(faces)};
}

inline std::pair<std::vector<float>, std::vector<uint32_t>> makeSingleLayerCloth(
    int gridN, float size = 0.6f
) {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    pos.reserve(static_cast<size_t>(gridN) * gridN * 3);
    faces.reserve(static_cast<size_t>(gridN - 1) * (gridN - 1) * 2 * 3);
    for (int j = 0; j < gridN; ++j) {
        for (int i = 0; i < gridN; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(gridN - 1) - 0.5f;
            const float v = static_cast<float>(j) / static_cast<float>(gridN - 1) - 0.5f;
            pos.push_back(u * size);
            pos.push_back(0.0f);
            pos.push_back(v * size);
        }
    }
    for (int j = 0; j < gridN - 1; ++j) {
        for (int i = 0; i < gridN - 1; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * gridN + i);
            const uint32_t b = a + 1u;
            const uint32_t c = a + static_cast<uint32_t>(gridN);
            const uint32_t d = c + 1u;
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
    return {std::move(pos), std::move(faces)};
}

inline std::vector<Scenario> makeScenarios() {
    const float dt = 1.0f / 300.0f;
    std::vector<Scenario> out;

    // S1: 8K Two-Layer Shear
    const auto mesh_r8 = makeTwoLayerCloth(64, 0.6f, 0.0045f);
    std::vector<float> r8 = mesh_r8.first;
    std::vector<uint32_t> f8 = mesh_r8.second;
    out.push_back(Scenario{
        "8K Two-Layer Shear", r8, f8, 0.0075f, 30, {15, 20, 25, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S2: 8K Folding Impact
    out.push_back(Scenario{
        "8K Folding Impact", r8, f8, 0.0075f, 30, {18, 22, 26, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            const float drop = std::max(0.0f, 0.016f - 0.35f * t);
            for (int idx = 0; idx < n; ++idx) {
                const int v = n + idx;
                const float x = r8[v * 3], z = r8[v * 3 + 2];
                p[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022f * std::sin(14.0f * x + 22.0f * t) * std::cos(10.0f * z);
            }
            return p;
        }
    });

    // S3: 8K Single-Layer Fold (sharp 2.2mm U-crease)
    const auto mesh_rFold = makeSingleLayerCloth(90, 0.6f);
    std::vector<float> rFold = mesh_rFold.first;
    std::vector<uint32_t> fFold = mesh_rFold.second;
    out.push_back(Scenario{
        "8K Single-Layer Fold", rFold, fFold, 0.0075f, 30, {15, 20, 25, 29},
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3];
                const float z = rFold[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S4: 8K Rotated Crossing
    const auto mesh_rRotBase = makeTwoLayerCloth(64, 0.42f, 0.0032f);
    std::vector<float> rRotBase = mesh_rRotBase.first;
    std::vector<uint32_t> fRot = mesh_rRotBase.second;
    const float cosA = 0.70710678f, sinA = 0.70710678f;
    const float cosB = 0.86602540f, sinB = 0.5f;
    auto rotPoint = [cosA, sinA, cosB, sinB](float x, float y, float z, float& ox, float& oy, float& oz) {
        const float x1 = x * cosA - y * sinA;
        const float y1 = x * sinA + y * cosA;
        const float y2 = y1 * cosB - z * sinB;
        const float z2 = y1 * sinB + z * cosB;
        ox = x1; oy = y2; oz = z2;
    };
    std::vector<float> rRot = rRotBase;
    for (size_t v = 0; v < rRotBase.size() / 3; ++v) {
        rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2],
                 rRot[v * 3], rRot[v * 3 + 1], rRot[v * 3 + 2]);
    }
    out.push_back(Scenario{
        "8K Rotated Crossing", rRot, fRot, 0.0050f, 30, {15, 20, 25, 29},
        [rRotBase, rRot, dt, rotPoint](int step) {
            std::vector<float> p = rRot;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2];
                    const float lx = bx + sign * 0.24f * t;
                    const float ly = by + 0.0022f * std::sin(18.0f * bx + 26.0f * t * sign) * std::cos(14.0f * bz);
                    const float lz = bz - sign * 0.16f * t;
                    rotPoint(lx, ly, lz, p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
                }
            }
            return p;
        }
    });

    // S5: 32K Two-Layer Shear
    const auto mesh_r32 = makeTwoLayerCloth(128, 0.6f, 0.0045f);
    std::vector<float> r32 = mesh_r32.first;
    std::vector<uint32_t> f32 = mesh_r32.second;
    out.push_back(Scenario{
        "32K Two-Layer Shear", r32, f32, 0.0075f, 25, {15, 20, 24},
        [r32, dt](int step) {
            std::vector<float> p = r32;
            const float t = static_cast<float>(step) * dt;
            const int n = 128 * 128;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r32[v * 3], z = r32[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 0.15f * t;
                    p[v * 3 + 1] = r32[v * 3 + 1] + 0.0032f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[v * 3 + 2] = z + sign * 0.08f * std::sin(6.0f * t);
                }
            }
            return p;
        }
    });

    // S6: 32K Single-Layer Fold (high-res single-component self-fold & sharp crease test)
    const auto mesh_rFold32 = makeSingleLayerCloth(180, 0.6f);
    std::vector<float> rFold32 = mesh_rFold32.first;
    std::vector<uint32_t> fFold32 = mesh_rFold32.second;
    out.push_back(Scenario{
        "32K Single-Layer Fold", rFold32, fFold32, 0.0075f, 25, {15, 20, 24},
        [rFold32, dt](int step) {
            std::vector<float> p = rFold32;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 180 * 180;
            const float bendR = 0.0022f;
            const float slide = 0.06f * std::sin(10.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold32[v * 3];
                const float z = rFold32[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0f;
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0018f * std::sin(14.0f * x + 16.0f * t) * std::cos(10.0f * z);
                }
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S7: 8K Tight Twist (multi-layer pleated wringing — dense bucket pileup & heavy EE scissoring)
    out.push_back(Scenario{
        "8K Tight Twist", rFold, fFold, 0.0075f, 30, {18, 22, 26, 29},
        [rFold, dt](int step) {
            std::vector<float> p = rFold;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = 90 * 90;
            const float twistRate = 14.0f * t;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rFold[v * 3];
                const float z = rFold[v * 3 + 2];
                const float u = (x + 0.3f) / 0.15f;
                const int pleat = std::min(3, std::max(0, static_cast<int>(std::floor(u))));
                const float frac = u - static_cast<float>(pleat);
                const float localX = (((pleat & 1) == 0) ? (frac - 0.5f) : (0.5f - frac)) * 0.14f;
                const float localY = (static_cast<float>(pleat) - 1.5f) * 0.0038f + 0.0012f * std::sin(20.0f * z + 15.0f * t);
                const float ang = twistRate * (z / 0.3f);
                const float c = std::cos(ang), s = std::sin(ang);
                const float pinch = 1.0f - 0.18f * (1.0f - (z / 0.3f) * (z / 0.3f)) * std::min(1.0f, t * 10.0f);
                p[v * 3 + 0] = (c * localX - s * localY) * pinch;
                p[v * 3 + 1] = (s * localX + c * localY) * pinch;
                p[v * 3 + 2] = z;
            }
            return p;
        }
    });

    // S8: 8K Fast Flick (high relative speed v*dt > queryRadius)
    out.push_back(Scenario{
        "8K Fast Flick", r8, f8, 0.0075f, 30, {15, 20, 25, 29},
        [r8, dt](int step) {
            std::vector<float> p = r8;
            const float t = static_cast<float>(step) * dt;
            const int n = 64 * 64;
            for (int layer = 0; layer < 2; ++layer) {
                const float sign = (layer == 0) ? 1.0f : -1.0f;
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = r8[v * 3], z = r8[v * 3 + 2];
                    p[v * 3 + 0] = x + sign * 1.2f * t;
                    p[v * 3 + 1] = r8[v * 3 + 1] + 0.0030f * std::sin(16.0f * x + 65.0f * t * sign) * std::cos(12.0f * z);
                    p[v * 3 + 2] = z + sign * 0.45f * std::sin(28.0f * t);
                }
            }
            return p;
        }
    });

    // S9: Coarse X-Crossing (avgEdgeLen ~3.5x queryRadius, 45-deg rotated layers)
    const auto mesh_rCoarse = makeTwoLayerCloth(24, 0.6f, 0.0035f);
    std::vector<float> rCoarse = mesh_rCoarse.first;
    std::vector<uint32_t> fCoarse = mesh_rCoarse.second;
    out.push_back(Scenario{
        "Coarse X-Crossing", rCoarse, fCoarse, 0.0075f, 30, {15, 20, 25, 29},
        [rCoarse, dt](int step) {
            std::vector<float> p = rCoarse;
            const float t = static_cast<float>(step) * dt;
            const int n = 24 * 24;
            const float c45 = 0.70710678f, s45 = 0.70710678f;
            for (int layer = 0; layer < 2; ++layer) {
                for (int idx = 0; idx < n; ++idx) {
                    const int v = layer * n + idx;
                    const float x = rCoarse[v * 3], z = rCoarse[v * 3 + 2];
                    if (layer == 0) {
                        p[v * 3 + 0] = x + 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::sin(10.0f * x + 16.0f * t);
                        p[v * 3 + 2] = z;
                    } else {
                        const float rx = c45 * x - s45 * z;
                        const float rz = s45 * x + c45 * z;
                        p[v * 3 + 0] = rx - 0.18f * t;
                        p[v * 3 + 1] = rCoarse[v * 3 + 1] + 0.0016f * std::cos(10.0f * rz - 16.0f * t);
                        p[v * 3 + 2] = rz;
                    }
                }
            }
            return p;
        }
    });

    // Deterministic LCG helper (identical across Swift & C++ for 1:1 Suite v3 parity)
    auto nextRand = [](uint64_t& state) -> uint32_t {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 32);
    };
    auto nextFloat = [&nextRand](uint64_t& state) -> float {
        return static_cast<float>(nextRand(state) >> 8) / static_cast<float>(1u << 24);
    };

    auto makeUnstructuredSheet = [&nextRand, &nextFloat](int nx, int nz, float size, float yBase, uint64_t seed)
        -> std::pair<std::vector<float>, std::vector<uint32_t>> {
        uint64_t rng = seed;
        std::vector<float> pos;
        std::vector<uint32_t> faces;
        pos.reserve(static_cast<size_t>(nx) * nz * 3);
        faces.reserve(static_cast<size_t>(nx - 1) * (nz - 1) * 6);
        const float dx = size / static_cast<float>(nx - 1);
        const float dz = size / static_cast<float>(nz - 1);
        for (int j = 0; j < nz; ++j) {
            const float stagger = ((j & 1) == 1) ? 0.5f * dx : 0.0f;
            for (int i = 0; i < nx; ++i) {
                float x = (static_cast<float>(i) / static_cast<float>(nx - 1) - 0.5f) * size + stagger;
                float z = (static_cast<float>(j) / static_cast<float>(nz - 1) - 0.5f) * size;
                if (i > 0 && i < nx - 1 && j > 0 && j < nz - 1) {
                    x += (nextFloat(rng) - 0.5f) * 0.44f * dx;
                    z += (nextFloat(rng) - 0.5f) * 0.44f * dz;
                }
                pos.push_back(x); pos.push_back(yBase); pos.push_back(z);
            }
        }
        for (int j = 0; j < nz - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                const uint32_t a = static_cast<uint32_t>(j * nx + i);
                const uint32_t b = a + 1u;
                const uint32_t c = a + static_cast<uint32_t>(nx);
                const uint32_t d = c + 1u;
                if ((nextRand(rng) & 1u) == 0u) {
                    faces.insert(faces.end(), {a, c, b, b, c, d});
                } else {
                    faces.insert(faces.end(), {a, c, d, a, d, b});
                }
            }
        }
        return {std::move(pos), std::move(faces)};
    };

    struct ShuffledMesh {
        std::vector<float> pos;
        std::vector<uint32_t> faces;
        std::vector<int> vPerm;
    };
    auto shuffleMesh = [&nextRand](const std::vector<float>& pos, const std::vector<uint32_t>& faces, uint64_t seed)
        -> ShuffledMesh {
        uint64_t rng = seed;
        const int vCnt = static_cast<int>(pos.size() / 3);
        const int fCnt = static_cast<int>(faces.size() / 3);
        std::vector<int> vPerm(vCnt);
        for (int i = 0; i < vCnt; ++i) vPerm[i] = i;
        for (int i = vCnt - 1; i >= 1; --i) {
            const int j = static_cast<int>(nextRand(rng) % static_cast<uint32_t>(i + 1));
            std::swap(vPerm[i], vPerm[j]);
        }
        std::vector<int> oldToNew(vCnt);
        std::vector<float> newPos(pos.size());
        for (int newId = 0; newId < vCnt; ++newId) {
            const int oldId = vPerm[newId];
            oldToNew[oldId] = newId;
            newPos[newId * 3 + 0] = pos[oldId * 3 + 0];
            newPos[newId * 3 + 1] = pos[oldId * 3 + 1];
            newPos[newId * 3 + 2] = pos[oldId * 3 + 2];
        }
        std::vector<int> fPerm(fCnt);
        for (int i = 0; i < fCnt; ++i) fPerm[i] = i;
        for (int i = fCnt - 1; i >= 1; --i) {
            const int j = static_cast<int>(nextRand(rng) % static_cast<uint32_t>(i + 1));
            std::swap(fPerm[i], fPerm[j]);
        }
        std::vector<uint32_t> newFaces(faces.size());
        for (int newF = 0; newF < fCnt; ++newF) {
            const int oldF = fPerm[newF];
            newFaces[newF * 3 + 0] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 0]]);
            newFaces[newF * 3 + 1] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 1]]);
            newFaces[newF * 3 + 2] = static_cast<uint32_t>(oldToNew[faces[oldF * 3 + 2]]);
        }
        return {std::move(newPos), std::move(newFaces), std::move(vPerm)};
    };

    // S10: 10K Unstructured Fold
    const auto mesh_rU10Raw = makeUnstructuredSheet(100, 100, 0.6f, 0.0f, 0x51A00010ULL);
    std::vector<float> rU10Raw = mesh_rU10Raw.first;
    std::vector<uint32_t> fU10Raw = mesh_rU10Raw.second;
    auto u10 = shuffleMesh(rU10Raw, fU10Raw, 0x51A01010ULL);
    auto rU10 = u10.pos;
    out.push_back(Scenario{
        "10K Unstructured Fold", u10.pos, u10.faces, 0.0075f, 30, {15, 20, 25, 29},
        [rU10, dt](int step) {
            std::vector<float> p = rU10;
            const float t = static_cast<float>(step) * dt;
            const int vCnt = static_cast<int>(rU10.size() / 3);
            const float bendR = 0.0024f;
            const float slide = 0.07f * std::sin(11.0f * t);
            const float pi = 3.14159265358979323846f;
            for (int v = 0; v < vCnt; ++v) {
                const float x = rU10[v * 3], z = rU10[v * 3 + 2];
                if (x < -bendR) {
                    p[v * 3 + 0] = -x - bendR;
                    p[v * 3 + 1] = 0.0010f * std::sin(12.0f * x - 14.0f * t) * std::cos(9.0f * z);
                } else if (x <= bendR) {
                    const float ang = ((x + bendR) / (2.0f * bendR)) * pi;
                    p[v * 3 + 0] = -std::sin(ang) * bendR;
                    p[v * 3 + 1] = (1.0f - std::cos(ang)) * bendR;
                } else {
                    p[v * 3 + 0] = (x - bendR) + slide;
                    p[v * 3 + 1] = 2.0f * bendR + 0.0020f * std::sin(15.0f * x + 18.0f * t) * std::cos(11.0f * z);
                }
                p[v * 3 + 2] = z + 0.015f * std::sin(8.0f * t);
            }
            return p;
        }
    });

    // S11: 12K Irregular Sleeve
    {
        const int sleeveNPhi = 120, sleeveNZ = 100;
        const float pi = 3.14159265358979323846f;
        uint64_t rng = 0x51A00011ULL;
        const float radius = 0.055f, length = 0.42f;
        const float dPhi = 2.0f * pi / static_cast<float>(sleeveNPhi);
        const float dZ = length / static_cast<float>(sleeveNZ - 1);
        std::vector<float> rSleeveRaw, sleeveTheta, sleeveZ;
        rSleeveRaw.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ * 3);
        sleeveTheta.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ);
        sleeveZ.reserve(static_cast<size_t>(sleeveNPhi) * sleeveNZ);
        for (int j = 0; j < sleeveNZ; ++j) {
            const float stagger = ((j & 1) == 1) ? 0.5f * dPhi : 0.0f;
            for (int i = 0; i < sleeveNPhi; ++i) {
                float phi = static_cast<float>(i) * dPhi + stagger;
                float z = (static_cast<float>(j) / static_cast<float>(sleeveNZ - 1) - 0.5f) * length;
                if (j > 0 && j < sleeveNZ - 1) {
                    phi += (nextFloat(rng) - 0.5f) * 0.40f * dPhi;
                    z += (nextFloat(rng) - 0.5f) * 0.40f * dZ;
                }
                sleeveTheta.push_back(phi);
                sleeveZ.push_back(z);
                rSleeveRaw.push_back(radius * std::cos(phi));
                rSleeveRaw.push_back(radius * std::sin(phi));
                rSleeveRaw.push_back(z);
            }
        }
        std::vector<uint32_t> fSleeveRaw;
        fSleeveRaw.reserve(static_cast<size_t>(sleeveNPhi) * (sleeveNZ - 1) * 6);
        for (int j = 0; j < sleeveNZ - 1; ++j) {
            for (int i = 0; i < sleeveNPhi; ++i) {
                const int iNext = (i + 1) % sleeveNPhi;
                const uint32_t a = static_cast<uint32_t>(j * sleeveNPhi + i);
                const uint32_t b = static_cast<uint32_t>(j * sleeveNPhi + iNext);
                const uint32_t c = static_cast<uint32_t>((j + 1) * sleeveNPhi + i);
                const uint32_t d = static_cast<uint32_t>((j + 1) * sleeveNPhi + iNext);
                if ((nextRand(rng) & 1u) == 0u) {
                    fSleeveRaw.insert(fSleeveRaw.end(), {a, c, b, b, c, d});
                } else {
                    fSleeveRaw.insert(fSleeveRaw.end(), {a, c, d, a, d, b});
                }
            }
        }
        auto sh = shuffleMesh(rSleeveRaw, fSleeveRaw, 0x51A01011ULL);
        auto rSleeve = sh.pos;
        auto sleevePerm = sh.vPerm;
        out.push_back(Scenario{
            "12K Irregular Sleeve", sh.pos, sh.faces, 0.0075f, 30, {15, 20, 25, 29},
            [rSleeve, sleevePerm, sleeveTheta, sleeveZ, dt](int step) {
                std::vector<float> p = rSleeve;
                const float t = static_cast<float>(step) * dt;
                const int vCnt = static_cast<int>(rSleeve.size() / 3);
                const float collapse = std::min(1.0f, t * 12.0f);
                for (int newV = 0; newV < vCnt; ++newV) {
                    const int oldV = sleevePerm[newV];
                    const float phi0 = sleeveTheta[oldV];
                    const float z0 = sleeveZ[oldV];
                    const float zNorm = z0 / 0.21f;
                    const float phi = phi0 + 5.5f * t * zNorm;
                    const float env = 1.0f - 0.65f * zNorm * zNorm;
                    const float pinchX = 1.0f - 0.92f * collapse * env;
                    const float pinchY = 1.0f + 0.35f * collapse * env;
                    const float ripple = 0.0028f * std::sin(24.0f * z0 + 18.0f * t) * std::cos(3.0f * phi0);
                    const float rx = (0.055f * std::cos(phi0) * pinchX) + ripple * std::cos(phi0);
                    const float ry = (0.055f * std::sin(phi0) * pinchY) + ripple * std::sin(phi0);
                    const float c = std::cos(phi - phi0), s = std::sin(phi - phi0);
                    p[newV * 3 + 0] = c * rx - s * ry;
                    p[newV * 3 + 1] = s * rx + c * ry;
                    p[newV * 3 + 2] = z0 * (1.0f - 0.18f * collapse) + 0.003f * std::sin(2.0f * phi0 + 10.0f * t);
                }
                return p;
            }
        });
    }

    // S12: Coarse-on-Fine Contact (heterogeneous multi-scale unstructured mesh)
    {
        const auto mesh_rCoarseL0 = makeUnstructuredSheet(28, 28, 0.6f, 0.0f, 0x51A00012ULL);
        std::vector<float> rCoarseL0 = mesh_rCoarseL0.first;
        std::vector<uint32_t> fCoarseL0 = mesh_rCoarseL0.second;
        const auto mesh_rFineL1 = makeUnstructuredSheet(90, 90, 0.6f, 0.0038f, 0x51A00013ULL);
        std::vector<float> rFineL1 = mesh_rFineL1.first;
        std::vector<uint32_t> fFineL1 = mesh_rFineL1.second;
        const int coarseVertCount = static_cast<int>(rCoarseL0.size() / 3);
        std::vector<float> rMixedRaw = rCoarseL0;
        rMixedRaw.insert(rMixedRaw.end(), rFineL1.begin(), rFineL1.end());
        std::vector<uint32_t> fMixedRaw = fCoarseL0;
        fMixedRaw.reserve(fCoarseL0.size() + fFineL1.size());
        for (uint32_t idx : fFineL1) fMixedRaw.push_back(idx + static_cast<uint32_t>(coarseVertCount));
        auto sh = shuffleMesh(rMixedRaw, fMixedRaw, 0x51A01012ULL);
        auto rMixed = sh.pos;
        auto mixedPerm = sh.vPerm;
        out.push_back(Scenario{
            "Coarse-on-Fine Contact", sh.pos, sh.faces, 0.0075f, 30, {15, 20, 25, 29},
            [rMixed, mixedPerm, coarseVertCount, dt](int step) {
                std::vector<float> p = rMixed;
                const float t = static_cast<float>(step) * dt;
                const int vCnt = static_cast<int>(rMixed.size() / 3);
                for (int newV = 0; newV < vCnt; ++newV) {
                    const int oldV = mixedPerm[newV];
                    const float sign = (oldV < coarseVertCount) ? 1.0f : -1.0f;
                    const float x = rMixed[newV * 3], z = rMixed[newV * 3 + 2];
                    p[newV * 3 + 0] = x + sign * 0.16f * t;
                    p[newV * 3 + 1] = rMixed[newV * 3 + 1] + 0.0024f * std::sin(12.0f * x + 18.0f * t * sign) * std::cos(10.0f * z);
                    p[newV * 3 + 2] = z + sign * 0.09f * std::sin(7.0f * t);
                }
                return p;
            }
        });
    }

    return out;
}

#endif // FCD_BENCH_SCENES_HPP
