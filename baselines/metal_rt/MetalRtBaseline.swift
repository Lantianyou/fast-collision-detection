// Standalone Reference Baseline: Apple Silicon Hardware Ray-Tracing BVH (MTLAccelerationStructure)
// Uses native Metal 3 Hardware RT refit + bounding-box intersection_query (Wald / Sui et al. RTCD):
//   - VT: zero-length ray at vertex p against qR-inflated face AABBs
//   - EE: segment ray along p0->p1 against qR-inflated edge AABBs
// Zero modifications to FastCollision core; runs the canonical Suite v3 (12 scenes) trajectories from
// Sources/fcd-bench/SuiteScenes.swift, compiled alongside this file by run_metal_rt.sh.

import Foundation
import Metal
import simd

func extractEdges(_ faces: [UInt32]) -> [UInt32] {
    var seen = Set<UInt64>()
    var edges = [UInt32]()
    let fCount = faces.count / 3
    edges.reserveCapacity(fCount * 3)
    for f in 0..<fCount {
        let tri = [faces[f*3], faces[f*3+1], faces[f*3+2]]
        for k in 0..<3 {
            let a = min(tri[k], tri[(k+1)%3]), b = max(tri[k], tri[(k+1)%3])
            let key = (UInt64(a) << 32) | UInt64(b)
            if seen.insert(key).inserted {
                edges.append(a); edges.append(b)
            }
        }
    }
    return edges
}

let metalSource = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RtParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    float queryRadius;
    float queryRadiusSq;
    uint _pad;
};

struct PackedAABB {
    packed_float3 lo;
    packed_float3 hi;
};

inline float3 readV3(device const float* arr, uint i) {
    uint o = i * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline float triDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }
    float denom = 1.0f / (va + vb + vc);
    float3 diff = ap - ab * (vb * denom) - ac * (vc * denom);
    return dot(diff, diff);
}

inline float edgeDistSq(float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2) {
    float3 r = p1 - p2;
    float3 d2 = q2 - p2;
    float e = dot(d2, d2);
    float b = dot(d1, d2);
    float c = dot(d1, r);
    float f = dot(d2, r);
    float3 n = cross(d1, d2);
    float denom = dot(n, n);
    float s = (denom > 1.0e-12f * a * e) ? saturate(dot(cross(d2, r), n) / denom) : 0.0f;
    float tNum = fma(b, s, f);
    float t;
    if (tNum <= 0.0f) { t = 0.0f; s = saturate(-c * invA); }
    else if (tNum >= e) { t = 1.0f; s = saturate((b - c) * invA); }
    else { t = tNum / e; }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

kernel void rt_build_aabbs(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* edges [[buffer(3)]],
    device PackedAABB* faceAABBs [[buffer(4)]],
    device PackedAABB* edgeAABBs [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
    }
    float3 pad = float3(u.queryRadius);
    if (gid < u.faceCount) {
        uint fo = gid * 3u;
        float3 a = readV3(pos, faces[fo]);
        float3 b = readV3(pos, faces[fo + 1u]);
        float3 c = readV3(pos, faces[fo + 2u]);
        faceAABBs[gid].lo = min(a, min(b, c)) - pad;
        faceAABBs[gid].hi = max(a, max(b, c)) + pad;
    }
    if (gid < u.edgeCount) {
        uint eo = gid * 2u;
        float3 a = readV3(pos, edges[eo]);
        float3 b = readV3(pos, edges[eo + 1u]);
        edgeAABBs[gid].lo = min(a, b) - pad;
        edgeAABBs[gid].hi = max(a, b) + pad;
    }
}

kernel void rt_query_vt(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    primitive_acceleration_structure faceAccel [[buffer(3)]],
    device atomic_uint* counters [[buffer(4)]],
    device uint* vtPairV [[buffer(5)]],
    device uint* vtPairF [[buffer(6)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= u.vertexCount) return;
    float3 p = readV3(pos, v);
    ray r;
    r.origin = p;
    r.direction = float3(1.0f, 0.0f, 0.0f);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e-6f;

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::bounding_box);
    ip.accept_any_intersection(false);

    intersection_query<> q;
    q.reset(r, faceAccel, ip);

    uint topId[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float topD2[4] = {u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq};
    uint topCnt = 0u;
    float worstD2 = u.queryRadiusSq;
    uint worstIdx = 0u;

    while (q.next()) {
        uint f = q.get_candidate_primitive_id();
        uint fo = f * 3u;
        uint a = faces[fo], b = faces[fo + 1u], c = faces[fo + 2u];
        if (v == a || v == b || v == c) continue;
        float d2 = triDistSq(readV3(pos, a), readV3(pos, b), readV3(pos, c), p);
        if (d2 < worstD2) {
            if (topCnt < 4u) {
                topId[topCnt] = f; topD2[topCnt] = d2; topCnt++;
                if (topCnt == 4u) {
                    worstIdx = 0u;
                    for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                    worstD2 = topD2[worstIdx];
                }
            } else {
                topId[worstIdx] = f; topD2[worstIdx] = d2;
                worstIdx = 0u;
                for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                worstD2 = topD2[worstIdx];
            }
        }
    }

    if (topCnt > 0u) {
        uint base = atomic_fetch_add_explicit(&counters[0], topCnt, memory_order_relaxed);
        for (uint k = 0u; k < topCnt; k++) {
            if (base + k < u.maxVtPairs) { vtPairV[base + k] = v; vtPairF[base + k] = topId[k]; }
        }
    }
}

kernel void rt_query_ee(
    constant RtParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    primitive_acceleration_structure edgeAccel [[buffer(3)]],
    device atomic_uint* counters [[buffer(4)]],
    device uint* eePair0 [[buffer(5)]],
    device uint* eePair1 [[buffer(6)]],
    uint e [[thread_position_in_grid]]
) {
    if (e >= u.edgeCount) return;
    uint eo = e * 2u;
    uint u0 = edges[eo], u1 = edges[eo + 1u];
    float3 p0 = readV3(pos, u0), p1 = readV3(pos, u1);
    float3 d1 = p1 - p0;
    float aLen2 = dot(d1, d1);
    float len = sqrt(max(aLen2, 1.0e-12f));
    float invA = 1.0f / max(aLen2, 1.0e-12f);

    ray r;
    r.origin = p0;
    r.direction = (aLen2 > 1.0e-12f) ? (d1 / len) : float3(1.0f, 0.0f, 0.0f);
    r.min_distance = 0.0f;
    r.max_distance = max(len, 1.0e-6f);

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::bounding_box);
    ip.accept_any_intersection(false);

    intersection_query<> q;
    q.reset(r, edgeAccel, ip);

    uint topId[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float topD2[4] = {u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq};
    uint topCnt = 0u;
    float worstD2 = u.queryRadiusSq;
    uint worstIdx = 0u;

    while (q.next()) {
        uint oe = q.get_candidate_primitive_id();
        if (oe <= e) continue;
        uint oeo = oe * 2u;
        uint v0 = edges[oeo], v1 = edges[oeo + 1u];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
        float d2 = edgeDistSq(p0, d1, aLen2, invA, readV3(pos, v0), readV3(pos, v1));
        if (d2 < worstD2) {
            if (topCnt < 4u) {
                topId[topCnt] = oe; topD2[topCnt] = d2; topCnt++;
                if (topCnt == 4u) {
                    worstIdx = 0u;
                    for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                    worstD2 = topD2[worstIdx];
                }
            } else {
                topId[worstIdx] = oe; topD2[worstIdx] = d2;
                worstIdx = 0u;
                for (uint k = 1u; k < 4u; k++) if (topD2[k] > topD2[worstIdx]) worstIdx = k;
                worstD2 = topD2[worstIdx];
            }
        }
    }

    if (topCnt > 0u) {
        uint base = atomic_fetch_add_explicit(&counters[1], topCnt, memory_order_relaxed);
        for (uint k = 0u; k < topCnt; k++) {
            if (base + k < u.maxEePairs) { eePair0[base + k] = e; eePair1[base + k] = topId[k]; }
        }
    }
}
"""

struct RtParamsHost {
    var vertexCount: UInt32
    var faceCount: UInt32
    var edgeCount: UInt32
    var maxVtPairs: UInt32
    var maxEePairs: UInt32
    var queryRadius: Float
    var queryRadiusSq: Float
    var pad: UInt32 = 0
}

@main
struct MetalRtBaseline {
    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else {
            fputs("Error: Metal raytracing not supported on this device.\n", stderr)
            exit(1)
        }
        let queue = device.makeCommandQueue()!
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_1
        let lib = try device.makeLibrary(source: metalSource, options: opts)
        let psoAabb = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_build_aabbs")!)
        let psoVt = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_query_vt")!)
        let psoEe = try device.makeComputePipelineState(function: lib.makeFunction(name: "rt_query_ee")!)

        let scenarios = makeScenarios()

        print("# Apple Metal Hardware RT BVH Reference Baseline (`\(device.name)`)")
        print("Method: Native `MTLAccelerationStructure` refit + `intersection_query<>` | Suite v3 (\(scenarios.count) scenes)\n")
        print("| Scene | V / F / E | Refit ms | Query ms | Total ms/step | Emitted VT / EE |")
        print("|---|---:|---:|---:|---:|---:|")

        var sumRefit = 0.0, sumQuery = 0.0, sumTotal = 0.0

        for sc in scenarios {
            let vCount = sc.restPos.count / 3
            let fCount = sc.faces.count / 3
            let edges = extractEdges(sc.faces)
            let eCount = edges.count / 2
            let maxVt = vCount * 4
            let maxEe = eCount * 4

            let bufPos = device.makeBuffer(length: vCount * 12, options: .storageModeShared)!
            let bufFaces = device.makeBuffer(bytes: sc.faces, length: sc.faces.count * 4, options: .storageModeShared)!
            let bufEdges = device.makeBuffer(bytes: edges, length: edges.count * 4, options: .storageModeShared)!
            let bufFaceAABBs = device.makeBuffer(length: fCount * 24, options: .storageModePrivate)!
            let bufEdgeAABBs = device.makeBuffer(length: eCount * 24, options: .storageModePrivate)!
            let bufCounters = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufVtV = device.makeBuffer(length: maxVt * 4, options: .storageModePrivate)!
            let bufVtF = device.makeBuffer(length: maxVt * 4, options: .storageModePrivate)!
            let bufEe0 = device.makeBuffer(length: maxEe * 4, options: .storageModePrivate)!
            let bufEe1 = device.makeBuffer(length: maxEe * 4, options: .storageModePrivate)!

            let fGeom = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
            fGeom.boundingBoxBuffer = bufFaceAABBs
            fGeom.boundingBoxCount = fCount
            fGeom.boundingBoxStride = 24
            let fDesc = MTLPrimitiveAccelerationStructureDescriptor()
            fDesc.geometryDescriptors = [fGeom]
            fDesc.usage = [.refit, .preferFastBuild]

            let eGeom = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
            eGeom.boundingBoxBuffer = bufEdgeAABBs
            eGeom.boundingBoxCount = eCount
            eGeom.boundingBoxStride = 24
            let eDesc = MTLPrimitiveAccelerationStructureDescriptor()
            eDesc.geometryDescriptors = [eGeom]
            eDesc.usage = [.refit, .preferFastBuild]

            let fSizes = device.accelerationStructureSizes(descriptor: fDesc)
            let eSizes = device.accelerationStructureSizes(descriptor: eDesc)
            let fAccel = device.makeAccelerationStructure(size: fSizes.accelerationStructureSize)!
            let eAccel = device.makeAccelerationStructure(size: eSizes.accelerationStructureSize)!
            let buildScratch = device.makeBuffer(length: max(fSizes.buildScratchBufferSize, eSizes.buildScratchBufferSize), options: .storageModePrivate)!
            let refitScratch = device.makeBuffer(length: max(16, max(fSizes.refitScratchBufferSize, eSizes.refitScratchBufferSize)), options: .storageModePrivate)!

            var params = RtParamsHost(
                vertexCount: UInt32(vCount), faceCount: UInt32(fCount), edgeCount: UInt32(eCount),
                maxVtPairs: UInt32(maxVt), maxEePairs: UInt32(maxEe),
                queryRadius: sc.queryRadius, queryRadiusSq: sc.queryRadius * sc.queryRadius
            )

            // Precompute frames
            let frames = (0..<sc.steps).map { sc.makeFrame($0) }

            // Initial build on frame 0
            frames[0].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: vCount * 12) }
            do {
                let cmd = queue.makeCommandBuffer()!
                let enc = cmd.makeComputeCommandEncoder()!
                enc.setComputePipelineState(psoAabb)
                enc.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                enc.setBuffer(bufPos, offset: 0, index: 1)
                enc.setBuffer(bufFaces, offset: 0, index: 2)
                enc.setBuffer(bufEdges, offset: 0, index: 3)
                enc.setBuffer(bufFaceAABBs, offset: 0, index: 4)
                enc.setBuffer(bufEdgeAABBs, offset: 0, index: 5)
                enc.setBuffer(bufCounters, offset: 0, index: 6)
                let maxN = max(fCount, eCount)
                enc.dispatchThreadgroups(MTLSize(width: (maxN + 255) / 256, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                let aEnc = cmd.makeAccelerationStructureCommandEncoder()!
                aEnc.build(accelerationStructure: fAccel, descriptor: fDesc, scratchBuffer: buildScratch, scratchBufferOffset: 0)
                aEnc.build(accelerationStructure: eAccel, descriptor: eDesc, scratchBuffer: buildScratch, scratchBufferOffset: 0)
                aEnc.endEncoding()
                cmd.commit(); cmd.waitUntilCompleted()
            }

            // Median of 3 runs
            var medR = [Double](), medQ = [Double](), medT = [Double]()
            var lastVt: UInt32 = 0, lastEe: UInt32 = 0
            for run in 0..<3 {
                var rSum = 0.0, qSum = 0.0
                for s in 0..<sc.steps {
                    frames[s].withUnsafeBytes { bufPos.contents().copyMemory(from: $0.baseAddress!, byteCount: vCount * 12) }

                    let cmdR = queue.makeCommandBuffer()!
                    let encA = cmdR.makeComputeCommandEncoder()!
                    encA.setComputePipelineState(psoAabb)
                    encA.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encA.setBuffer(bufPos, offset: 0, index: 1)
                    encA.setBuffer(bufFaces, offset: 0, index: 2)
                    encA.setBuffer(bufEdges, offset: 0, index: 3)
                    encA.setBuffer(bufFaceAABBs, offset: 0, index: 4)
                    encA.setBuffer(bufEdgeAABBs, offset: 0, index: 5)
                    encA.setBuffer(bufCounters, offset: 0, index: 6)
                    let maxN = max(fCount, eCount)
                    encA.dispatchThreadgroups(MTLSize(width: (maxN + 255) / 256, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encA.endEncoding()
                    let aEnc = cmdR.makeAccelerationStructureCommandEncoder()!
                    aEnc.refit(sourceAccelerationStructure: fAccel, descriptor: fDesc, destinationAccelerationStructure: fAccel, scratchBuffer: refitScratch, scratchBufferOffset: 0)
                    aEnc.refit(sourceAccelerationStructure: eAccel, descriptor: eDesc, destinationAccelerationStructure: eAccel, scratchBuffer: refitScratch, scratchBufferOffset: 0)
                    aEnc.endEncoding()
                    cmdR.commit(); cmdR.waitUntilCompleted()
                    rSum += (cmdR.gpuEndTime - cmdR.gpuStartTime) * 1000.0

                    let cmdQ = queue.makeCommandBuffer()!
                    let encQ = cmdQ.makeComputeCommandEncoder(dispatchType: .concurrent)!
                    encQ.setComputePipelineState(psoVt)
                    encQ.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encQ.setBuffer(bufPos, offset: 0, index: 1)
                    encQ.setBuffer(bufFaces, offset: 0, index: 2)
                    encQ.setAccelerationStructure(fAccel, bufferIndex: 3)
                    encQ.setBuffer(bufCounters, offset: 0, index: 4)
                    encQ.setBuffer(bufVtV, offset: 0, index: 5)
                    encQ.setBuffer(bufVtF, offset: 0, index: 6)
                    encQ.dispatchThreadgroups(MTLSize(width: (vCount + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                    encQ.setComputePipelineState(psoEe)
                    encQ.setBytes(&params, length: MemoryLayout<RtParamsHost>.stride, index: 0)
                    encQ.setBuffer(bufPos, offset: 0, index: 1)
                    encQ.setBuffer(bufEdges, offset: 0, index: 2)
                    encQ.setAccelerationStructure(eAccel, bufferIndex: 3)
                    encQ.setBuffer(bufCounters, offset: 0, index: 4)
                    encQ.setBuffer(bufEe0, offset: 0, index: 5)
                    encQ.setBuffer(bufEe1, offset: 0, index: 6)
                    encQ.dispatchThreadgroups(MTLSize(width: (eCount + 127) / 128, height: 1, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    encQ.endEncoding()
                    cmdQ.commit(); cmdQ.waitUntilCompleted()
                    qSum += (cmdQ.gpuEndTime - cmdQ.gpuStartTime) * 1000.0

                    if run == 2 && s == sc.steps - 1 {
                        let ptr = bufCounters.contents().bindMemory(to: UInt32.self, capacity: 2)
                        lastVt = ptr[0]; lastEe = ptr[1]
                    }
                }
                medR.append(rSum / Double(sc.steps))
                medQ.append(qSum / Double(sc.steps))
                medT.append((rSum + qSum) / Double(sc.steps))
            }
            medR.sort(); medQ.sort(); medT.sort()
            sumRefit += medR[1]; sumQuery += medQ[1]; sumTotal += medT[1]
            print(String(format: "| %-21s | %dV / %dF / %dE | %8.3f | %8.3f | **%8.3f** | %u / %u |",
                         (sc.name as NSString).utf8String!, vCount, fCount, eCount,
                         medR[1], medQ[1], medT[1], lastVt, lastEe))
        }
        print(String(format: "\n**Sum GPU ms (%d scenes):** Refit = `%.3f ms`, Query = `%.3f ms`, **Total = `%.3f ms`**",
                     scenarios.count, sumRefit, sumQuery, sumTotal))
    }
}
